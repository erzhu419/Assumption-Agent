"""M-CFG wire types, a cold-attempt ledger and the v2.8 checker schedules.

The original spelling of the archived fields is defaults/version_tag. The blind
view has no labels, and keeps the input order of both tables and their columns.
That order fixes the clause IDs in an addition-only RUP certificate.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from types import MappingProxyType

from . import FROZEN_MANIFEST_SHA256

COLD_CAP_UNITS = 50_000
ATTEMPT_CANDIDATE_UNITS = 2
PROOF_SYMBOL_CAP = 16_384
PRIMITIVE_TARIFF_V2_8 = MappingProxyType(dict.fromkeys((
    "table_transition", "tuple_inspect", "literal_inspect", "clause_propagate",
    "conflict_analyze", "proof_symbol", "map_check", "dep_check", "index_op",
    "param_op", "replay_step", "verifier_call", "translation_op", "cache_op",
    "invalidation_op", "fit_op", "core_action_mirror", "failure_charge",
), 1))


def canonical_json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _label(value):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError("expected a nonempty canonical label")
    value.encode("utf-8")


def _integer(value, start, stop):
    if type(value) is not int or not start <= value < stop:
        raise ValueError("out of bounds or non-integer")


def _tuple(values, length=None):
    if type(values) is not tuple or (length is not None and len(values) != length):
        raise ValueError("expected an immutable tuple of the specified size")


def _indices(values, n):
    _tuple(values)
    for index in values:
        _integer(index, 0, n)
    if len(set(values)) != len(values):
        raise ValueError("duplicate option")


def _unmetered(phase, operation, count):
    """Construction and off-score identity checks do not own an attempt."""


@dataclass(frozen=True, slots=True)
class MCFGHardTable:
    table_id: str
    scope: tuple[int, ...]
    forbidden_tuples: tuple[tuple[int, ...], ...]

    def __post_init__(self, *, option_domains=(4,) * 8, charge=_unmetered):
        _tuple(self.scope)
        charge("typed table", "tuple_inspect", 1 + len(self.scope))
        _label(self.table_id)
        _indices(self.scope, len(option_domains))
        _integer(len(self.scope), 1, 5)
        _tuple(self.forbidden_tuples)
        previous = None
        for row in self.forbidden_tuples:
            charge("typed table", "tuple_inspect", 1)
            _tuple(row, len(self.scope))
            increasing = previous is None
            for pos, (i, value) in enumerate(zip(self.scope, row)):
                charge("typed table", "tuple_inspect", 1)
                _integer(value, 0, option_domains[i])
                if not increasing and value != previous[pos]:
                    if value < previous[pos]:
                        raise ValueError("unordered ban")
                    increasing = True
            if not increasing:
                raise ValueError("duplicate ban")
            previous = row


def _validate(instance, charge):
    # The frozen typed header costs three units even on the redacted view.
    charge("typed header", "map_check", 3)
    if type(instance) is MCFGInstance:
        for value in (instance.instance_id, instance.version_tag, instance.family_id):
            _label(value)
    elif type(instance) is not BlindMCFGTarget:
        raise ValueError("expected a typed M-CFG instance")
    domains = instance.option_domains
    _tuple(domains)
    n = len(domains)
    _integer(n, 4, 9)
    _tuple(instance.defaults, n)
    for size, default in zip(domains, instance.defaults):
        charge("typed header", "map_check", 2)
        _integer(size, 2, 5)
        _integer(default, 0, size)
    _tuple(instance.visible_options)
    if instance.visible_options:
        charge("typed header", "map_check", len(instance.visible_options))
    _indices(instance.visible_options, n)
    _tuple(instance.request_pins)
    pinned = set()
    for pin in instance.request_pins:
        charge("typed header", "map_check", 3)
        _tuple(pin, 2)
        i, value = pin
        _integer(i, 0, n)
        _integer(value, 0, domains[i])
        if i in pinned:
            raise ValueError("duplicate pin")
        pinned.add(i)
    _tuple(instance.hard_tables)
    _integer(len(instance.hard_tables), 0, 25)
    names = set()
    for j, table in enumerate(instance.hard_tables):
        if type(table) is not MCFGHardTable:
            raise ValueError("expected a typed hard table")
        table.__post_init__(option_domains=domains, charge=charge)
        if table.table_id in names:
            raise ValueError("duplicate table ID")
        if type(instance) is BlindMCFGTarget and table.table_id != f"t{j}":
            raise ValueError("nonopaque table ID")
        names.add(table.table_id)


@dataclass(frozen=True, slots=True)
class MCFGInstance:
    instance_id: str
    option_domains: tuple[int, ...]
    defaults: tuple[int, ...]
    visible_options: tuple[int, ...]
    request_pins: tuple[tuple[int, int], ...]
    hard_tables: tuple[MCFGHardTable, ...]
    version_tag: str
    family_id: str

    def __post_init__(self):
        _validate(self, _unmetered)

    @property
    def default_values(self):
        return self.defaults

    @property
    def version(self):
        return self.version_tag


@dataclass(frozen=True, slots=True)
class BlindMCFGTarget:
    option_domains: tuple[int, ...]
    default_values: tuple[int, ...]
    visible_options: tuple[int, ...]
    request_pins: tuple[tuple[int, int], ...]
    hard_tables: tuple[MCFGHardTable, ...]

    def __post_init__(self):
        _validate(self, _unmetered)

    @property
    def defaults(self):
        return self.default_values


def strip_to_blind_target(inst: MCFGInstance) -> BlindMCFGTarget:
    if type(inst) is not MCFGInstance:
        raise TypeError("expected the original typed instance")
    tables = tuple(MCFGHardTable(f"t{i}", t.scope, t.forbidden_tuples)
                   for i, t in enumerate(inst.hard_tables))
    return BlindMCFGTarget(inst.option_domains, inst.defaults, inst.visible_options,
                           inst.request_pins, tables)


def canonical_content_digest(inst: MCFGInstance) -> str:
    _validate(inst, _unmetered)
    bans = {tuple(sorted(zip(t.scope, row)))
            for t in inst.hard_tables for row in t.forbidden_tuples}
    key = (inst.option_domains, inst.defaults, sorted(inst.visible_options),
           sorted(inst.request_pins), sorted(bans))
    return hashlib.sha256(canonical_json_bytes(key)).hexdigest()


def canonical_instance_bytes(inst: MCFGInstance) -> bytes:
    if type(inst) is not MCFGInstance:
        raise TypeError("only a complete original instance can be archived")
    return canonical_json_bytes(asdict(inst))


class BudgetExceeded(RuntimeError):
    """A refused operation has no side effects on the paid tape."""

    def __init__(self, reason, op, count):
        self.reason, self.refused_op, self.refused_count = reason, op, count
        super().__init__(f"{reason}: {op} x {count}")


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    verdict: str
    route_trace: list[dict]
    proof_payload: tuple | None
    proof_bytes_sha256: str | None
    op_tape: list[list]
    op_tape_sha256: str
    invoice_1_total_units: int
    invoice_1_by_phase: dict[str, int]
    symbols_spent: int
    within_cap: bool
    cap_binding_reason: dict | None

    def to_dict(self) -> dict:
        # Keep large event lists in place. The proof contains nested tuples.
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.proof_payload is not None:
            result["proof_payload"] = json.loads(canonical_json_bytes(self.proof_payload))
        return result


class OpTape:
    """Append-only, ordered events. Owner distinguishes shared from local work."""

    def __init__(self):
        self._events = []

    @property
    def events(self):
        return tuple(self._events)

    def _append(self, phase, owner, operation, count):
        self._events.append((phase, owner, operation, count))


class MeteredLedger(OpTape):
    def __init__(self):
        super().__init__()
        self._units = self._symbols = 0
        self._phases = Counter()

    @property
    def spent_units(self):
        return self._units

    @property
    def remaining(self):
        return COLD_CAP_UNITS - self._units

    @property
    def spent_symbols(self):
        return self._symbols

    def charge(self, phase, owner, op, count=1):
        if (type(phase) is not str or not phase or type(owner) is not str or not owner
                or type(op) is not str or type(count) is not int or count < 1):
            raise ValueError("invalid debit")
        if op == "ATTEMPT_CANDIDATE":
            if self._events or phase != "dispatch" or count != 1:
                raise ValueError("exactly one initial dispatch is allowed")
            units = ATTEMPT_CANDIDATE_UNITS
        else:
            if op not in PRIMITIVE_TARIFF_V2_8:
                raise ValueError("unknown primitive")
            units = count * PRIMITIVE_TARIFF_V2_8[op]
        symbols = count if op == "proof_symbol" else 0
        if self._symbols + symbols > PROOF_SYMBOL_CAP:
            raise BudgetExceeded("symbol_cap", op, count)
        if units > self.remaining:
            raise BudgetExceeded("unit_cap", op, count)
        self._append(phase, owner, op, count)
        self._phases[phase] += units
        self._units += units
        self._symbols += symbols

    def cnf_charge(self, detail, op, count=1):
        self.charge("cnf", "original_cnf", op, count)

    def rup_charge(self, detail, op, count=1):
        self.charge("verification", "positive_rup", op, count)

    def assignment_charge(self, detail, op, count=1):
        self.charge("verification", "typed_assignment", op, count)

    def finish(self, verdict, route_trace, proof_payload=None, cap_binding_reason=None):
        proof_hash = (None if proof_payload is None else
                      hashlib.sha256(canonical_json_bytes(proof_payload)).hexdigest())
        tape_hash = hashlib.sha256(canonical_json_bytes(self._events)).hexdigest()
        return ExecutionRecord(
            verdict, route_trace, proof_payload, proof_hash,
            [list(event) for event in self._events], tape_hash, self.spent_units, dict(self._phases),
            self.spent_symbols, self.spent_units <= COLD_CAP_UNITS, cap_binding_reason,
        )


def verify_mcfg_assignment(instance, assignment, ledger: MeteredLedger) -> bool:
    """Full typed verification, including emitted symbols, even after a CNF route."""
    ledger.charge("emission", "typed_assignment", "proof_symbol", len(assignment))
    pay = ledger.assignment_charge
    pay("assignment", "verifier_call")
    _validate(instance, pay)
    if type(assignment) is not tuple or len(assignment) != len(instance.option_domains):
        return False
    for value, size in zip(assignment, instance.option_domains):
        pay("assignment", "tuple_inspect")
        if type(value) is not int or not 0 <= value < size:
            return False
    for i, value in instance.request_pins:
        pay("assignment", "tuple_inspect")
        if assignment[i] != value:
            return False
    for table in instance.hard_tables:
        pay("assignment", "index_op", len(table.scope))
        local = tuple(assignment[i] for i in table.scope)
        for ban in table.forbidden_tuples:
            pay("assignment", "tuple_inspect")
            if local == ban:
                return False
    return True


def reconstruct_mcfg_cnf(instance, *, charge=None) -> dict:
    """Emit one-hot, pairwise AMO, pins and first-occurrence bans, in that order."""
    pay = charge or _unmetered
    pay("cnf", "verifier_call", 1)
    _validate(instance, pay)
    tables = instance.hard_tables
    if tables:
        pay("table index", "index_op", len(tables))
    ids, inverse, clauses = {}, [], []
    for i, size in enumerate(instance.option_domains):
        pay("variables", "index_op", size + 1)
        for value in range(size):
            ids[i, value] = len(ids) + 1
    for i, size in enumerate(instance.option_domains):
        pay("inverse dictionary", "index_op", size + 1)
        inverse.extend((i, value) for value in range(size))

    def emit(sign, scope, row):
        pay("cnf", "translation_op", 1 + len(scope))
        clause = tuple(sign * ids[key] for key in zip(scope, row, strict=True))
        pay("inverse", "literal_inspect", len(clause))
        for literal, pair in zip(clause, zip(scope, row)):
            if literal * sign <= 0 or inverse[abs(literal) - 1] != pair:
                raise ValueError("typed rule failed inverse check")
        clauses.append(clause)

    for i, size in enumerate(instance.option_domains):
        pay("domains", "index_op", 1)
        emit(1, (i,) * size, range(size))
        for pair in combinations(range(size), 2):
            emit(-1, (i, i), pair)
    for i, value in instance.request_pins:
        emit(1, (i,), (value,))
    if tables:
        pay("scope index", "index_op", len(tables))
    counts = Counter(t.scope for t in tables)
    seen = set()
    for table in tables:
        pay("table lookup", "index_op", 1)
        scope = table.scope
        for row in table.forbidden_tuples:
            if counts[scope] > 1:
                pay("duplicate check", "index_op", 1)
                if (scope, row) in seen:
                    continue
                seen.add((scope, row))
            emit(-1, scope, row)
    return dict(num_vars=len(ids), var_id=ids, clauses=tuple(clauses),
                bidirectional_verified=True)


def verify_positive_rup_lrat(num_vars, base_clauses, steps, *, charge=None) -> tuple[bool, str]:
    """Check ordered positive hints. There is no propagation between additions."""
    pay = charge or _unmetered
    pay("rup", "verifier_call", 1)
    if (type(num_vars) is not int or not 1 <= num_vars < 2**63
            or type(base_clauses) is not tuple):
        return False, "BASE"

    def validate(clause, trail=None):
        if type(clause) is not tuple:
            return False
        seen = set()
        for lit in clause:
            pay("base validation" if trail is None else "addition validation",
                "literal_inspect", 1)
            if type(lit) is not int or not 1 <= abs(lit) <= num_vars or abs(lit) in seen:
                return False
            seen.add(abs(lit))
            if trail is not None:
                pay("rup", "clause_propagate", 1)
                trail.add(-lit)
        return True

    clauses = []
    for clause in base_clauses:
        pay("base install", "index_op", 1)
        if not validate(clause):
            return False, "BASE"
        clauses.append(clause)
    if type(steps) is not tuple or not steps:
        return False, "MISSING_EMPTY"
    for index, step in enumerate(steps):
        pay("rup", "replay_step", 1)
        if type(step) is not tuple or len(step) != 3:
            return False, "STEP"
        cid, clause, hints = step
        if type(cid) is not int or cid != len(clauses) + 1:
            return False, "CLAUSE_ID"
        trail = set()
        if not validate(clause, trail):
            return False, "CLAUSE"
        if not clause and index + 1 != len(steps):
            return False, "TRAILING_DATA"
        if type(hints) is not tuple or not hints:
            return False, "MISSING_CONFLICT"
        for pos, hint in enumerate(hints):
            pay("rup", "replay_step", 1)
            if type(hint) is not int or not 1 <= hint < cid:
                return False, "HINT_ID"
            pay("hint lookup", "index_op", 1)
            unit = None
            for lit in clauses[hint - 1]:
                pay("hint literals", "literal_inspect", 1)
                if lit in trail:
                    return False, "SATISFIED_HINT"
                if -lit not in trail:
                    if unit is not None:
                        return False, "NON_UNIT"
                    unit = lit
            if pos + 1 == len(hints):
                pay("rup", "conflict_analyze", 1)
                if unit is not None:
                    return False, "NO_CONFLICT"
            elif unit is None:
                return False, "EARLY_CONFLICT"
            else:
                pay("rup", "clause_propagate", 1)
                trail.add(unit)
        pay("addition install", "index_op", 1)
        clauses.append(clause)
    return (True, "OK") if not clauses[-1] else (False, "MISSING_EMPTY")
