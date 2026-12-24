"""Offline archive audit. Only constants cross the solver/verifier boundary.

The second invoice prices the complete recorded tape, then checks its CNF,
replay, assignment and emission subtotals against operations counted from
archived bytes. Search is audited from the tape, never re-executed here.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path

from .types_and_tariff import (
    ATTEMPT_CANDIDATE_UNITS,
    COLD_CAP_UNITS,
    FROZEN_MANIFEST_SHA256,
    PRIMITIVE_TARIFF_V2_8,
    PROOF_SYMBOL_CAP,
)


class VerificationError(ValueError):
    """The message starts with a stable failure code."""


def _check(condition, code):
    if not condition:
        raise VerificationError(code)


def _encode(value):
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False,
                          sort_keys=True, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise VerificationError("INVALID_JSON_VALUE") from exc


def _decode(data, code):
    try:
        result = json.loads(data)
        # This also rejects duplicate keys, invalid Unicode, and NaN.
        _check(_encode(result) == data, code)
        return result
    except (ValueError, TypeError, RecursionError) as exc:
        raise VerificationError(code) from exc


def _label(x):
    return type(x) is str and x and x == x.strip()


def _index(x, size):
    return type(x) is int and 0 <= x < size


def _vector(values, domains):
    return (type(values) is list and len(values) == len(domains)
            and all(_index(v, size) for v, size in zip(values, domains)))


def _indices(values, n):
    return (type(values) is list and all(_index(i, n) for i in values)
            and len(set(values)) == len(values))


def _parse_input(data):
    x = _decode(data, "INPUT_ENCODING")
    _check(type(x) is dict and x.keys() == {
        "instance_id", "version_tag", "family_id", "option_domains", "defaults",
        "visible_options", "request_pins", "hard_tables",
    }, "INPUT_FIELDS")
    _check(all(_label(x[k]) for k in ("instance_id", "version_tag", "family_id")), "LABEL")
    d = x["option_domains"]
    _check(type(d) is list and 4 <= len(d) <= 8
           and all(type(v) is int and 2 <= v <= 4 for v in d), "DOMAINS")
    _check(_vector(x["defaults"], d), "DEFAULTS")
    _check(_indices(x["visible_options"], len(d)), "VISIBLE")
    pins = x["request_pins"]
    _check(type(pins) is list and all(
        type(p) is list and len(p) == 2 and _index(p[0], len(d)) and _index(p[1], d[p[0]])
        for p in pins) and len(dict(pins)) == len(pins), "PINS")
    tables = x["hard_tables"]
    _check(type(tables) is list and len(tables) <= 24, "TABLE_COUNT")
    names = set()
    for table in tables:
        _check(type(table) is dict and table.keys() == {
            "table_id", "scope", "forbidden_tuples"
        }, "TABLE_FIELDS")
        name, scope, bans = table["table_id"], table["scope"], table["forbidden_tuples"]
        _check(_label(name) and name not in names, "TABLE_ID")
        names.add(name)
        _check(_indices(scope, len(d)) and 1 <= len(scope) <= 4, "SCOPE")
        sizes = [d[i] for i in scope]
        _check(type(bans) is list and all(_vector(row, sizes) for row in bans)
               and all(a < b for a, b in zip(bans, bans[1:])), "BAN_ROWS")
    return x


def _semantic_digest(x):
    # Collapse identical conjunctions even when scope order or table splits differ.
    bans = {tuple(sorted(zip(t["scope"], row)))
            for t in x["hard_tables"] for row in t["forbidden_tuples"]}
    content = [x["option_domains"], x["defaults"], sorted(x["visible_options"]),
               sorted(x["request_pins"]), sorted(bans)]
    return sha256(_encode(content)).hexdigest()


def _bound_input(metadata, data):
    _check(type(metadata) is dict and all(_label(metadata.get(key)) for key in (
        "case_id", "family_id", "provenance_class", "denominator_role", "generator_version",
        "ancestry_key", "inclusion_reason", "input_sha256", "canonical_content_digest"
    )), "PROVENANCE")
    seed = metadata.get("public_diagnostic_seed")
    _check((_label(seed) or type(seed) is int)
           and type(metadata.get("surrogate_new_definition")) is bool
           and type(metadata.get("parameters")) is dict, "PROVENANCE")
    _check(type(data) is bytes and sha256(data).hexdigest() == metadata["input_sha256"],
           "INPUT_HASH")
    x = _parse_input(data)
    _check(metadata["canonical_content_digest"] == _semantic_digest(x), "CONTENT_DIGEST")
    for key, expected in (("table_count", len(x["hard_tables"])),
                          ("total_bans", sum(len(t["forbidden_tuples"])
                                             for t in x["hard_tables"]))):
        _check(type(metadata.get(key)) is int and metadata[key] == expected, "TABLE_METADATA")
    return x


def _validation(x):
    n = len(x["option_domains"])
    header = 3 + 2 * n + len(x["visible_options"]) + 3 * len(x["request_pins"])
    cells = sum((1 + len(t["scope"])) * (1 + len(t["forbidden_tuples"]))
                for t in x["hard_tables"])
    return Counter(map_check=header, tuple_inspect=cells)


def _assignment(x, values):
    d, pins = x["option_domains"], x["request_pins"]
    _check(_vector(values, d), "ASSIGNMENT_DOMAIN")
    _check(all(values[i] == v for i, v in pins), "ASSIGNMENT_PIN")
    bill = _validation(x)
    bill.update(verifier_call=1, tuple_inspect=len(d) + len(pins))
    for table in x["hard_tables"]:
        row = [values[i] for i in table["scope"]]
        _check(row not in table["forbidden_tuples"], "ASSIGNMENT_BAN")
        bill.update(index_op=len(row), tuple_inspect=len(table["forbidden_tuples"]))
    return bill


def _original_cnf(x):
    """Reconstruct one-based clause IDs and debit by the sizes of the typed rules."""
    domains, tables = x["option_domains"], x["hard_tables"]
    offsets = [1 + sum(domains[:i]) for i in range(len(domains))]
    clauses = {}
    for start, size in zip(offsets, domains):
        positive = tuple(range(start, start + size))
        clauses[len(clauses) + 1] = positive
        for a, b in combinations(positive, 2):
            clauses[len(clauses) + 1] = (-a, -b)
    for i, v in x["request_pins"]:
        clauses[len(clauses) + 1] = (offsets[i] + v,)

    occurrences = Counter(tuple(t["scope"]) for t in tables)
    duplicate_checks = 0
    seen = set()
    for table in tables:
        scope = tuple(table["scope"])
        for row in table["forbidden_tuples"]:
            clause = tuple(-offsets[i] - v for i, v in zip(scope, row))
            if occurrences[scope] > 1:
                duplicate_checks += 1
                if clause in seen:
                    continue
                seen.add(clause)
            clauses[len(clauses) + 1] = clause

    literals = sum(map(len, clauses.values()))
    bill = _validation(x)
    bill.update(verifier_call=1, translation_op=len(clauses) + literals,
                literal_inspect=literals, index_op=(
                    3 * len(tables) + 3 * len(domains) + 2 * sum(domains) + duplicate_checks))
    return clauses, bill


def _base_bill(clauses):
    return Counter(verifier_call=1, index_op=len(clauses),
                   literal_inspect=sum(map(len, clauses.values())))


def _replay(variables, clauses, additions):
    """Require every named premise, every added clause and a final contradiction."""
    _check(type(additions) is list and additions, "MISSING_EMPTY")
    bill = _base_bill(clauses)
    symbols = 0
    for index, step in enumerate(additions):
        _check(type(step) is list and len(step) == 3, "STEP")
        cid, clause, hints = step
        _check(type(cid) is int and cid == len(clauses) + 1, "CLAUSE_ID")
        _check(type(clause) is list
               and all(type(lit) is int and 1 <= abs(lit) <= variables for lit in clause)
               and len({abs(lit) for lit in clause}) == len(clause), "CLAUSE")
        _check((not clause) == (index == len(additions) - 1), "EMPTY_POSITION")
        _check(type(hints) is list and hints, "MISSING_HINT")
        # The temporary valuation falsifies exactly the proposed clause at entry.
        valuation = {abs(lit): lit < 0 for lit in clause}
        for j, hint in enumerate(hints):
            _check(type(hint) is int and hint in clauses, "HINT_ID")
            premise = clauses[hint]
            open_literals = []
            for lit in premise:
                if abs(lit) not in valuation:
                    open_literals.append(lit)
                else:
                    _check(valuation[abs(lit)] != (lit > 0), "SATISFIED_HINT")
            if j == len(hints) - 1:
                _check(not open_literals, "NO_CONFLICT")
            else:
                _check(len(open_literals) == 1, "NOT_UNIT")
                unit, = open_literals
                valuation[abs(unit)] = unit > 0
            bill["literal_inspect"] += len(premise)
        clauses[cid] = tuple(clause)
        symbols += 1 + len(clause) + len(hints)
        bill.update(index_op=1 + len(hints), replay_step=1 + len(hints),
                    literal_inspect=len(clause), conflict_analyze=1,
                    clause_propagate=len(clause) + len(hints) - 1)
    return bill, symbols


def _floor(x):
    clauses, cnf = _original_cnf(x)
    entry = ATTEMPT_CANDIDATE_UNITS + sum(cnf.values()) + sum(_base_bill(clauses).values())
    # With no pins, one ban covers 1 / product(scope domains) of all tuples.
    # Each supporting hint costs 4 plus its width, including emission.
    tables = x["hard_tables"]
    support = 0
    if tables and not x["request_pins"]:
        support = min((4 + len(t["scope"])) * prod(x["option_domains"][i] for i in t["scope"])
                      for t in tables)
    return entry, entry + support


def verifier_floor(input_bytes: bytes) -> tuple[int, int]:
    """Return mandatory entry and entry plus a ban-support lower bound."""
    return _floor(_parse_input(input_bytes))


def exhaustive_assignment(input_bytes: bytes) -> tuple[int, ...] | None:
    """Off-score exact typed oracle. Never used to award credit."""
    x = _parse_input(input_bytes)
    domains, pins = x["option_domains"], dict(x["request_pins"])
    pending = defaultdict(list)
    for t in x["hard_tables"]:
        scope = t["scope"]
        pending[max(scope)].append((scope, set(map(tuple, t["forbidden_tuples"]))))

    def extend(row):
        i = len(row)
        if i == len(domains):
            return row
        for v in ((pins[i],) if i in pins else range(domains[i])):
            nxt = row + (v,)
            if any(tuple(nxt[j] for j in scope) in bans for scope, bans in pending[i]):
                continue
            result = extend(nxt)
            if result is not None:
                return result
        return None

    return extend(())


_ROUTES = {
    "typed_mrv_sat_search", "four_ary_5block_elim", "ternary_structured_elim",
    "binary_degree_cdcl", "cdcl_jw_restarts", "verifier_floor",
}
_PHASES = {"dispatch", "inspection", "search", "construction",
           "emission", "cnf", "verification"}


def _price_tape(record, credited):
    tape, trace = record.get("op_tape"), record.get("route_trace")
    _check(type(tape) is list and tape, "MISSING_TAPE")
    _check(type(trace) is list and all(type(t) is dict and _label(t.get("route"))
           and t["route"] in _ROUTES and _label(t.get("reason")) for t in trace), "TRACE")
    routes = {t["route"] for t in trace}
    by_phase = Counter()
    ops = defaultdict(Counter)
    owners = defaultdict(set)
    route_starts = Counter()
    for event in tape:
        _check(type(event) is list and len(event) == 4, "TAPE_EVENT")
        phase, owner, op, count = event
        _check(_label(phase) and phase in _PHASES and _label(owner) and _label(op)
               and type(count) is int and count > 0, "TAPE_EVENT")
        if phase == "dispatch":
            _check(op == "ATTEMPT_CANDIDATE" and not by_phase[phase], "DISPATCH")
            units = count * ATTEMPT_CANDIDATE_UNITS
        else:
            _check(op in PRIMITIVE_TARIFF_V2_8, "TARIFF")
            units = count * PRIMITIVE_TARIFF_V2_8[op]
        _check((op == "proof_symbol") == (phase == "emission"), "SYMBOL_PHASE")
        if phase in {"search", "construction"}:
            _check(owner in routes, "ROUTE_OWNER")
        if phase == "search" and op == "param_op" and count == 1:
            route_starts[owner] += 1
        ops[phase][op] += count
        owners[phase].add(owner)
        by_phase[phase] += units

    _check(tape[0] == ["dispatch", "portfolio", "ATTEMPT_CANDIDATE", 1], "DISPATCH")
    _check(_label(record.get("op_tape_sha256"))
           and sha256(_encode(tape)).hexdigest() == record["op_tape_sha256"], "TAPE_HASH")
    total = sum(by_phase.values())
    symbols = ops["emission"]["proof_symbol"]
    _check(total <= COLD_CAP_UNITS and symbols <= PROOF_SYMBOL_CAP, "CAP")
    _check(record.get("within_cap") is True, "WITHIN_CAP")
    _check(type(record.get("invoice_1_total_units")) is int
           and total == record["invoice_1_total_units"], "TOTAL")
    _check(type(record.get("symbols_spent")) is int
           and symbols == record["symbols_spent"], "SYMBOLS")
    billed = record.get("invoice_1_by_phase")
    _check(type(billed) is dict and all(type(v) is int for v in billed.values())
           and billed == dict(by_phase), "PHASE_TOTALS")
    _check(owners["inspection"] == {"scope_index"} and owners["cnf"] <= {"original_cnf"},
           "SHARED_OWNER")
    _check(owners["search"] == routes
           and Counter(t["route"] for t in trace) <= route_starts, "UNBILLED_ROUTE")
    if credited:
        _check(routes and "verifier_floor" not in routes
               and by_phase["search"] and by_phase["construction"]
               and by_phase["verification"] and symbols,
               "MISSING_PHASE")
        expected = "positive_rup" if record["verdict"] == "UNSAT" else "typed_assignment"
        _check(owners["verification"] == {expected}, "VERIFICATION_OWNER")
        emitter = trace[-1]["route"] if record["verdict"] == "UNSAT" else "typed_assignment"
        _check(owners["emission"] == {emitter}, "EMISSION_OWNER")
    return ops, dict(verified=True, credited=credited, invoice_2_total_units=total,
                     invoice_2_by_phase=dict(by_phase), symbols_spent=symbols)


def _check_refusal(x, binding, report, trace):
    _check(type(binding) is dict and _label(binding.get("reason")), "CAP_REASON")
    reason = binding["reason"]
    if trace or "entry_units" in binding or "support_bound_units" in binding:
        entry, bound = _floor(x)
        _check(type(binding.get("entry_units")) is int and binding["entry_units"] == entry
               and type(binding.get("support_bound_units")) is int
               and binding["support_bound_units"] == bound, "FLOOR")
        if reason in ("entry_floor", "support_floor"):
            _check(bound > COLD_CAP_UNITS and len(trace) == 1
                   and trace[0]["route"] == "verifier_floor"
                   and reason == ("entry_floor" if entry > COLD_CAP_UNITS else "support_floor"),
                   "FLOOR_ABORT")
            return
    op, count = binding.get("refused_op"), binding.get("refused_count")
    _check(_label(op) and op in PRIMITIVE_TARIFF_V2_8
           and type(count) is int and count > 0, "REFUSAL")
    if op == "proof_symbol" and report["symbols_spent"] + count > PROOF_SYMBOL_CAP:
        _check(reason == "symbol_cap", "SYMBOL_REFUSAL")
    else:
        next_total = report["invoice_2_total_units"] + count * PRIMITIVE_TARIFF_V2_8[op]
        _check(reason == "unit_cap" and next_total > COLD_CAP_UNITS, "UNIT_REFUSAL")


def verify_record(metadata, input_bytes, proof_bytes, record):
    """Independently replay one terminal record, raising on any discrepancy."""
    x = _bound_input(metadata, input_bytes)
    _check(type(record) is dict
           and record.get("case_id", metadata["case_id"]) == metadata["case_id"]
           and {"proof_payload", "proof_bytes_sha256", "cap_binding_reason"} <= record.keys(),
           "RECORD_FIELDS")
    verdict = record.get("verdict")
    _check(verdict in ("SAT", "UNSAT", "BUDGET_EXHAUSTED", "INVALID_CERTIFICATE"), "VERDICT")
    credited = verdict in ("SAT", "UNSAT")
    ops, report = _price_tape(record, credited)
    binding = record["cap_binding_reason"]
    if not credited:
        _check(proof_bytes is None and record["proof_payload"] is None
               and record["proof_bytes_sha256"] is None, "MISS_WITH_PROOF")
        if verdict == "BUDGET_EXHAUSTED":
            _check(not ops["cnf"] or record["route_trace"], "CNF_WITHOUT_ROUTE")
            _check_refusal(x, binding, report, record["route_trace"])
        else:
            _check(binding is None, "INVALID_WITH_CAP_REASON")
        return report

    _check(binding is None, "CREDIT_WITH_CAP_REASON")
    _check(type(proof_bytes) is bytes
           and sha256(proof_bytes).hexdigest() == record["proof_bytes_sha256"], "PROOF_HASH")
    proof = _decode(proof_bytes, "PROOF_ENCODING")
    _check(_encode(record["proof_payload"]) == proof_bytes, "PROOF_PAYLOAD")
    # A model found via CDCL owes both original reconstruction and the full
    # typed assignment check.
    if verdict == "UNSAT" or ops["cnf"] or any(
        t["route"] in ("binary_degree_cdcl", "cdcl_jw_restarts") for t in record["route_trace"]
    ):
        clauses, cnf = _original_cnf(x)
        _check(ops["cnf"] == cnf, "CNF_DEBITS")
    if verdict == "UNSAT":
        bill, emitted = _replay(sum(x["option_domains"]), clauses, proof)
    else:
        bill, emitted = _assignment(x, proof), len(x["option_domains"])
    _check(ops["verification"] == bill, "VERIFICATION_DEBITS")
    _check(ops["emission"] == Counter(proof_symbol=emitted), "EMISSION_DEBITS")
    return report


def mutation_controls(metadata, input_bytes, proof_bytes, record):
    """Challenge a credited record in memory, including internally re-priced lies."""
    original = verify_record(metadata, input_bytes, proof_bytes, record)
    _check(original["credited"], "MUTATION_NEEDS_CREDIT")
    rejected = {}

    def challenge(name, candidate=record, *, data=input_bytes, proof=proof_bytes, meta=metadata):
        try:
            verify_record(meta, data, proof, candidate)
        except VerificationError:
            rejected[name] = True
        else:
            raise VerificationError(f"MUTATION_ACCEPTED {name}")

    def modified_tape(events, totals):
        return dict(record, op_tape=events, invoice_1_by_phase=totals,
                    invoice_1_total_units=sum(totals.values()),
                    op_tape_sha256=sha256(_encode(events)).hexdigest())

    def edit_debit(phase, delta):
        events = list(record["op_tape"])
        index = next(i for i, event in enumerate(events) if event[0] == phase)
        *labels, count = events[index]
        if count + delta:
            events[index] = [*labels, count + delta]
        else:
            del events[index]
        phases = dict(record["invoice_1_by_phase"])
        phases[phase] += delta
        return modified_tape(events, phases)

    dropped = edit_debit("verification", -1)
    challenge("dropped_debit", dict(record, op_tape=dropped["op_tape"]))
    challenge("repriced_dropped_debit", dropped)
    cheaper = edit_debit("inspection", -1)
    challenge("stale_tape_hash", dict(cheaper, op_tape_sha256=record["op_tape_sha256"]))
    phases = dict(record["invoice_1_by_phase"])
    del phases["search"]
    no_search = [event for event in record["op_tape"] if event[0] != "search"]
    challenge("missing_phase", modified_tape(no_search, phases))
    overrun = COLD_CAP_UNITS + 1 - record["invoice_1_total_units"]
    challenge("over_cap", edit_debit("inspection", overrun))
    challenge("altered_proof_byte", proof=proof_bytes + b" ")
    challenge("altered_input_byte", data=input_bytes + b" ")
    challenge("content_digest", meta=dict(metadata, canonical_content_digest="invalid"))
    challenge("missing_ancestry", meta=dict(metadata, ancestry_key=""))
    challenge("missing_provenance", meta=dict(metadata, provenance_class=""))
    opposite = "UNSAT" if record["verdict"] == "SAT" else "SAT"
    challenge("forged_verdict", dict(record, verdict=opposite))

    def replace_proof(name, changed):
        # Replace both local commitments to exercise semantic replay itself.
        forged = _encode(changed)
        challenge(name, dict(record, proof_payload=changed,
                             proof_bytes_sha256=sha256(forged).hexdigest()), proof=forged)

    changed = json.loads(proof_bytes)
    if record["verdict"] == "SAT":
        changed[0] = -1
        replace_proof("altered_assignment", changed)
    else:
        replace_proof("missing_empty", changed[:-1])
        changed[-1][2][-1] = 0
        replace_proof("altered_hint", changed)
        changed = json.loads(proof_bytes)
        if changed[0][1]:
            changed[0][1][0] = 0
        else:
            changed[0][1].append(1)
        replace_proof("altered_literal", changed)
    return rejected


def _ledger(path, expected_hash):
    """One compact JSON object per line keeps memory bounded by one tape."""
    digest = sha256()
    with path.open("rb") as stream:
        start = stream.readline()
        digest.update(start)
        if start == b"[\n":
            last = False
            for line in stream:
                digest.update(line)
                if line in (b"]", b"]\n"):
                    _check(last and not stream.read(1), "LEDGER_END")
                    break
                _check(not last and line.endswith(b"\n"), "LEDGER_LINE")
                last = not line.endswith(b",\n")
                yield _decode(line[:-1] if last else line[:-2], "LEDGER_ENCODING")
            else:
                raise VerificationError("LEDGER_END")
        else:
            _check(not stream.read(1), "LEDGER_FORMAT")
            rows = _decode(start, "LEDGER_ENCODING")
            _check(type(rows) is list, "LEDGER_FORMAT")
            yield from rows
    _check(digest.hexdigest() == expected_hash, "LEDGER_HASH")


def _audit(path, mutations):
    files = set()
    for file in path.rglob("*"):
        _check(not file.is_symlink(), "ARCHIVE_SYMLINK")
        if not file.is_dir():
            _check(file.is_file(), "ARCHIVE_FILE")
            files.add(file.relative_to(path).as_posix())
    checksums = "archive_manifest_sha256.json"
    hashes = _decode((path / checksums).read_bytes(), "ARCHIVE_INDEX")
    _check(type(hashes) is dict and set(hashes) == files - {checksums, "verification_report.json"},
           "ARCHIVE_INDEX")

    required = {"manifest_v1.json", "outcome_ledger.json", "blind_id_control.json"}

    def read(name):
        required.add(name)
        data = (path / name).read_bytes()
        _check(sha256(data).hexdigest() == hashes.get(name), f"FILE_HASH {name}")
        return data

    manifest = read("manifest_v1.json")
    _check(sha256(manifest).hexdigest() == FROZEN_MANIFEST_SHA256, "MANIFEST_HASH")
    spec = json.loads(manifest)
    primary = spec["primary_cases"]
    metadata = primary + spec["verifier_exclusions"] + spec["sensitivity_catalog"]
    first = {}
    for case in primary:
        first.setdefault(case["family_id"], case["case_id"])
    expected_controls = []
    reports = []
    challenged = set()
    controls = {}
    path_ledger = path / "outcome_ledger.json"
    with closing(_ledger(path_ledger, hashes["outcome_ledger.json"])) as ledger:
        for case, record in zip(metadata, ledger, strict=True):
            key = case["case_id"]
            _check(type(record) is dict and record.get("case_id") == key, f"LEDGER_ORDER {key}")
            data = read(f"inputs/{key}.json")
            verdict = record.get("verdict")
            proof = read(f"proofs/{key}.json") if verdict in ("SAT", "UNSAT") else None
            result = verify_record(case, data, proof, record)
            if case["provenance_class"] == "expected_verifier_exclusion":
                entry, bound = verifier_floor(data)
                _check(verdict == "BUDGET_EXHAUSTED" and bound > COLD_CAP_UNITS, "EXCLUSION")
                reason = record["cap_binding_reason"]["reason"]
                _check(reason in ("entry_floor", "support_floor")
                       and exhaustive_assignment(data) is None, "EXCLUSION")
                result.update(off_score_typed_unsat=True, entry_units=entry,
                              support_bound_units=bound)
            if key == first.get(case["family_id"]):
                expected_controls.append(dict(
                    case_id=key, family_id=case["family_id"], verdict=verdict, identical=True,
                    route_trace=record["route_trace"],
                    proof_bytes_sha256=record["proof_bytes_sha256"],
                    invoice_1_total_units=record["invoice_1_total_units"]))
            if mutations and result["credited"] and verdict not in challenged:
                controls[key] = mutation_controls(case, data, proof, record)
                challenged.add(verdict)
            # Retain the denominator on each receipt, including a verified
            # sensitivity certificate or a verified zero-credit exclusion.
            reports.append(dict(case_id=key, family_id=case["family_id"],
                                provenance_class=case["provenance_class"],
                                denominator_role=case["denominator_role"],
                                ancestry_key=case["ancestry_key"], verdict=verdict, **result))

    _check(read("blind_id_control.json") == _encode(expected_controls), "BLIND_CONTROLS")
    _check(set(hashes) == required, "UNEXPECTED_FILES")
    _check(not mutations or controls, "MUTATION_NEEDS_CREDIT")
    return dict(verified=True, manifest_sha256=FROZEN_MANIFEST_SHA256,
                cases_checked=len(reports), records=reports, mutation_controls=controls)


def verify_archive(archive_dir, *, run_mutation_controls=False):
    """Replay a frozen archive from disk without importing a constructor or solver."""
    try:
        return _audit(Path(archive_dir), run_mutation_controls)
    except VerificationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
        raise VerificationError(f"ARCHIVE_INVALID {exc}") from exc
