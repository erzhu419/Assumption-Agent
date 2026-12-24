"""Additional release checks for the frozen Cycle 42 M-CFG receipts.

The original verifier still owns the second invoice and proof semantics.
This layer separately checks mandatory work and terminal evidence, and
re-executes selected blind attempts as a reproducibility check.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
import tarfile
from tempfile import TemporaryDirectory

ARCHIVE_V1_TAR_SHA256 = "5d3f8f7a1ec92bd8ed5fb71c87fb311032a9e466208debd31d6260fc5e8f435d"
FROZEN_MANIFEST_SHA256 = "7b8bbce3c84d9523e31f7334ff10671d5f4c307a8c77627f31a6ebb2f14ccc67"
OUTCOME_LEDGER_SHA256 = "a29fda5957fdb8692435adf3a0f2085a835dfaffc62d270f07506c707d57a049"
BLIND_ID_CONTROL_SHA256 = "a23b6819d6bf380e522d492e39ffe8beb30301fe7db9ca4755ab71c3f16d959e"
ARCHIVE_MANIFEST_SHA256 = "bbb62561fbf571029e97c6b07d67b4c2bbb0f822d351413f6fc36467c4feed09"
VERIFICATION_REPORT_SHA256 = "73e78638c7f19f229b309dd6c5e59d5a3501c557eb731a9de1b9e6e89ca3e019"
_RECEIPTS = {
    "manifest_v1.json": FROZEN_MANIFEST_SHA256,
    "outcome_ledger.json": OUTCOME_LEDGER_SHA256,
    "blind_id_control.json": BLIND_ID_CONTROL_SHA256,
    "archive_manifest_sha256.json": ARCHIVE_MANIFEST_SHA256,
    "verification_report.json": VERIFICATION_REPORT_SHA256,
}
_UNIT_CAP = 50_000
_SYMBOL_CAP = 16_384
_CDCL = {"binary_degree_cdcl", "cdcl_jw_restarts"}
_TARGETS = {"hard_c40-G1", "mod2-A", "mod2-B"}


class ArchiveAuditError(ValueError):
    """Stable failure code followed by optional record or file context."""

    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code} {detail}".rstrip())


def _check(condition, code, detail=""):
    if not condition:
        raise ArchiveAuditError(code, detail)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _check_digest(path, expected):
    _check(path.is_file() and not path.is_symlink(), "MISSING_RECEIPT", path.name)
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    _check(digest.hexdigest() == expected, "PINNED_SHA256_MISMATCH", path.name)


def _bundle_path(directory):
    raw = directory / "archive_v1"
    tar = directory / "archive_v1.tar.gz"
    _check(not raw.exists() and not raw.is_symlink(), "CONFLICTING_RAW_ARCHIVE")
    _check(not tar.is_symlink(), "ARCHIVE_SYMLINK")
    _check(tar.is_file(), "MISSING_ARCHIVE", tar.name)
    return tar


def _safe_extract_archive_tar(tar_path, dest):
    # Parse exactly the bytes whose digest was checked. Never apply tar metadata.
    data = tar_path.read_bytes()
    _check(sha256(data).hexdigest() == ARCHIVE_V1_TAR_SHA256, "ARCHIVE_SHA256_MISMATCH")
    root = dest / "archive_v1"
    root.mkdir()
    seen = set()
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            _check(name.parts and name.parts[0] == root.name and ".." not in name.parts
                   and "\\" not in member.name and ":" not in member.name
                   and name.as_posix() == member.name, "UNSAFE_TAR_PATH", member.name)
            _check(name not in seen, "DUPLICATE_TAR_MEMBER", member.name)
            seen.add(name)
            target = dest.joinpath(*name.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                _check(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                       and target != root and not member.issparse(), "UNSAFE_TAR_TYPE", member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("xb") as out:
                    copyfileobj(source, out)
    return root


def _verifier():
    name = f"{__package__}.mcfg_diagnostics.independent_verifier"
    try:
        return import_module(name)
    except ImportError as exc:
        if isinstance(exc, ModuleNotFoundError) and exc.name in (name, name.rsplit(".", 1)[0]):
            raise ArchiveAuditError("MISSING_VERIFIER", name) from exc
        raise ArchiveAuditError("VERIFIER_IMPORT_FAILED", exc) from exc


def audit_bundled_archive(directory, *, allow_missing=False):
    """The release entry point only accepts the original compressed bundle."""
    try:
        tar_path = _bundle_path(directory)
        _check_digest(directory / "manifest_v1.json", FROZEN_MANIFEST_SHA256)
        with TemporaryDirectory() as tmp:
            root = _safe_extract_archive_tar(tar_path, Path(tmp))
            result = audit_extracted_archive(root)
        result["archive_v1_tar_sha256"] = ARCHIVE_V1_TAR_SHA256
        return result
    except ArchiveAuditError as exc:
        if allow_missing and exc.code in {"MISSING_ARCHIVE", "MISSING_VERIFIER"}:
            return dict(status="DEV_UNBUNDLED", verified=False, reason=exc.code)
        raise
    except (OSError, tarfile.TarError, EOFError) as exc:
        raise ArchiveAuditError("ARCHIVE_READ_FAILED", exc) from exc


def verify_deterministic_tape_equivalence(input_bytes, record):
    """Compare the complete canonical receipt from a fresh, label-blind attempt."""
    from .mcfg_diagnostics.blind_dispatcher import dispatch
    from .mcfg_diagnostics.types_and_tariff import MCFGHardTable, MCFGInstance, strip_to_blind_target

    x = json.loads(input_bytes)
    tables = tuple(MCFGHardTable(t["table_id"], tuple(t["scope"]),
                                 tuple(map(tuple, t["forbidden_tuples"])))
                   for t in x["hard_tables"])
    instance = MCFGInstance(x["instance_id"], tuple(x["option_domains"]), tuple(x["defaults"]),
                            tuple(x["visible_options"]), tuple(map(tuple, x["request_pins"])),
                            tables, x["version_tag"], x["family_id"])
    fresh = dispatch(strip_to_blind_target(instance)).to_dict()
    case = record.get("case_id", "")
    _check(_encode(record.get("op_tape")) == _encode(fresh.pop("op_tape")),
           "DETERMINISTIC_TAPE_MISMATCH", case)
    for field, value in fresh.items():
        _check(field in record and _encode(record[field]) == _encode(value),
               "DETERMINISTIC_RECEIPT_MISMATCH", f"{case} {field}")
    return True


def _structural_debits(x):
    """Derive the ordered scope index bill from the original presentation."""
    n = len(x["option_domains"])
    yield "tuple_inspect", n + 2
    yield "index_op", 5 * n
    yield "param_op", 6 + 5 * n
    frequency = Counter()
    for table in x["hard_tables"]:
        scope = tuple(table["scope"])
        width = len(scope)
        yield "tuple_inspect", width + 2
        yield "index_op", width + 2
        yield "param_op", 3 + 2 * width
        if width == 2:
            yield "index_op", 2
        if not frequency[scope]:
            yield "index_op", width + 2
        frequency[scope] += 1
    yield "index_op", n

    # Clause positions on repeated scopes require one lookup per row and
    # one insertion per distinct row, even across non-adjacent split tables.
    indexed = defaultdict(set)
    for table in x["hard_tables"]:
        yield "index_op", 3
        yield "param_op", 9
        scope = tuple(table["scope"])
        if frequency[scope] > 1:
            rows = indexed[scope]
            for row in map(tuple, table["forbidden_tuples"]):
                yield "tuple_inspect", 1
                yield "index_op", 1
                if row not in rows:
                    rows.add(row)
                    yield "index_op", 1
    yield "param_op", 4  # Mandatory floor decision immediately after _Index.


def _check_prefix(x, record):
    tape = record["op_tape"]
    case = record["case_id"]
    # The wire owner of the single attempt is "portfolio" in Commit 1.
    _check(tape and tape[0] == ["dispatch", "portfolio", "ATTEMPT_CANDIDATE", 1],
           "DISPATCH_MISMATCH", case)
    spent = 2
    for pos, (op, count) in enumerate(_structural_debits(x), 1):
        if pos == len(tape):
            refusal = record["cap_binding_reason"] or {}
            _check(record["verdict"] == "BUDGET_EXHAUSTED" and not record["route_trace"]
                   and refusal.get("reason") == "unit_cap" and refusal.get("refused_op") == op
                   and refusal.get("refused_count") == count and spent + count > _UNIT_CAP,
                   "STRUCTURAL_PREFIX_TRUNCATED", case)
            return pos
        _check(tape[pos] == ["inspection", "scope_index", op, count],
               "STRUCTURAL_PREFIX_MISMATCH", f"{case} event {pos}")
        spent += count
    return pos + 1


def _check_routes(record, start):
    """Track route transitions, including repeated attempts on the same route."""
    tape, trace, case = record["op_tape"], record["route_trace"], record["case_id"]
    active = None
    selections = 0
    last_selection = emission = None
    cnf_seen = False
    for i in range(start, len(tape)):
        phase, owner, op, count = tape[i]
        if phase in ("search", "construction"):
            if active is None:
                _check(selections < len(trace) and owner == trace[selections]["route"]
                       and (phase, op, count) == ("search", "param_op", 1),
                       "ROUTE_SELECTION_MISMATCH", case)
                last_selection, active = i, owner
                selections += 1
            _check(active == owner and emission is None, "ROUTE_OWNERSHIP", case)
            if op == "failure_charge":
                _check(phase == "search" and count == 1, "ROUTE_FAILURE", case)
                active = None
        elif phase == "inspection":
            # Lazy projections inspect individual rows. A second structural
            # scan would start with another n+2 tuple inspection.
            _check(owner == "scope_index" and (op != "tuple_inspect" or count == 1)
                   and emission is None, "SCOPE_INDEX_OWNERSHIP", case)
        elif phase == "cnf":
            _check(owner == "original_cnf" and active and emission is None, "CNF_OWNERSHIP", case)
            if not cnf_seen:
                _check((op, count) == ("verifier_call", 1), "CNF_START", case)
                cnf_seen = True
            else:
                _check(tape[i-1][0] == "cnf" and op != "verifier_call", "DUPLICATE_CNF", case)
        elif phase == "emission":
            if emission is None:
                emission = i
            _check(active and (i == emission or tape[i-1][0] == "emission"),
                   "EMISSION_ORDER", case)
        elif phase == "verification":
            _check(emission is not None and (tape[i-1][0] == "verification"
                   or (op, count) == ("verifier_call", 1)), "VERIFICATION_ORDER", case)
        else:
            raise ArchiveAuditError("UNEXPECTED_PHASE", case)
    _check(selections == len(trace), "ROUTE_SELECTION_MISMATCH", case)
    return last_selection, emission


def _check_construction(record, verdict, proof, start, emission):
    case, tape = record["case_id"], record["op_tape"]
    _check(start is not None and emission is not None, "MISSING_PROOF_WORK", case)
    route = record["route_trace"][-1]["route"]
    if verdict == "SAT":
        if route == "typed_mrv_sat_search":
            required = [["construction", route, "index_op", len(proof)]]
        else:
            _check(route in _CDCL, "SAT_ROUTE", case)
            _check(4 <= len(proof) <= 8 and all(type(v) is int and 0 <= v < 4 for v in proof),
                   "ASSIGNMENT_VALUES", case)
            required = [["construction", route, "index_op", 1]] * sum(v + 1 for v in proof)
        _check(tape[emission-len(required):emission] == required, "ASSIGNMENT_BUILD", case)
        _check(tape[emission] == ["emission", "typed_assignment", "proof_symbol", len(proof)],
               "ASSIGNMENT_EMISSION", case)
        return

    _check(tape[emission-1] == ["construction", route, "index_op", len(proof)],
           "PROOF_INDEX_BUILD", case)
    for j, (_, clause, hints) in enumerate(proof):
        _check(tape[emission+j] == ["emission", route, "proof_symbol", 1 + len(clause) + len(hints)],
               "PROOF_EMISSION", case)
    if route in _CDCL:
        # A binary-to-JW transition keeps all previously learned clauses.
        actual = [(op, n) for phase, owner, op, n in tape[:emission-1]
                  if phase == "construction" and owner in _CDCL]
        expected = []
        for _, clause, hints in proof:
            expected.extend([("index_op", 1)] * len(hints))
            expected.append(("index_op", 1 + len(clause) + len(hints)))
        _check(actual == expected, "CDCL_PROOF_BUILD", case)
    else:
        # Only the final elimination route supplies the emitted proof. Each
        # hint needs one index operation, each clause one ID and two per literal.
        _check(route in ("four_ary_5block_elim", "ternary_structured_elim"), "UNSAT_ROUTE", case)
        work = [e[2:] for e in tape[start:emission-1] if e[0] == "construction"]
        additions = [b for a, b in zip(work, work[1:]) if a == ["conflict_analyze", 1]]
        _check(work and work[-1][0] == "index_op"
               and additions == [["index_op", 1 + 2 * len(c)] for _, c, _ in proof]
               and sum(n for op, n in work if op == "index_op")
               == sum(len(h) + 1 + 2 * len(c) for _, c, h in proof),
               "ELIMINATION_PROOF_BUILD", case)


def _check_refusal(data, record, verifier):
    case, binding = record["case_id"], record["cap_binding_reason"]
    _check(isinstance(binding, dict), "MISSING_CAP_REASON", case)
    reason = binding.get("reason")
    if record["route_trace"] or reason in ("entry_floor", "support_floor"):
        entry, bound = verifier.verifier_floor(data)
        routes = [t["route"] for t in record["route_trace"]]
        if bound > _UNIT_CAP or reason in ("entry_floor", "support_floor") or "verifier_floor" in routes:
            expected = "entry_floor" if entry > _UNIT_CAP else "support_floor"
            _check(bound > _UNIT_CAP and routes == ["verifier_floor"]
                   and binding == dict(reason=expected, entry_units=entry, support_bound_units=bound)
                   and record["op_tape"][-1] == ["search", "verifier_floor", "failure_charge", 1],
                   "FLOOR_REFUSAL_MISMATCH", case)
            return
        _check(binding.get("entry_units") == entry and binding.get("support_bound_units") == bound,
               "FLOOR_MISMATCH", case)
    op, count = binding.get("refused_op"), binding.get("refused_count")
    _check(op in verifier.PRIMITIVE_TARIFF_V2_8 and type(count) is int and count > 0,
           "INVALID_REFUSAL", case)
    if op == "proof_symbol" and record["symbols_spent"] + count > _SYMBOL_CAP:
        _check(reason == "symbol_cap", "SYMBOL_REFUSAL_MISMATCH", case)
    else:
        cost = count * verifier.PRIMITIVE_TARIFF_V2_8[op]
        _check(reason == "unit_cap" and record["invoice_1_total_units"] + cost > _UNIT_CAP,
               "UNIT_REFUSAL_MISMATCH", case)


def _rejected_proof(x, record, verifier):
    """v1 misses have no proof file. Require separate canonical rejection evidence."""
    evidence = record.get("rejected_proof")
    case = record["case_id"]
    _check(isinstance(evidence, dict) and evidence.get("verdict") in ("SAT", "UNSAT")
           and isinstance(evidence.get("proof_bytes"), str),
           "INVALID_CERTIFICATE_WITHOUT_EVIDENCE", case)
    data = evidence["proof_bytes"].encode("utf-8")
    proof = json.loads(data)
    _check(isinstance(proof, list) and proof and data == _encode(proof)
           and sha256(data).hexdigest() == evidence.get("proof_bytes_sha256"),
           "REJECTED_PROOF_ENCODING", case)
    if evidence["verdict"] == "UNSAT":
        clauses, _ = verifier._original_cnf(x)
    try:
        if evidence["verdict"] == "SAT":
            verifier._assignment(x, proof)
        else:
            verifier._replay(sum(x["option_domains"]), clauses, proof)
    except verifier.VerificationError:
        return evidence["verdict"], proof
    raise ArchiveAuditError("REJECTED_PROOF_IS_VALID", case)


def _audit_record(data, record, verifier, replay):
    x = json.loads(data)
    case = record["case_id"]
    verdict, proof = record["verdict"], record["proof_payload"]
    _check(0 < record["invoice_1_total_units"] <= _UNIT_CAP, "INVOICE_CAP", case)
    if verdict == "BUDGET_EXHAUSTED":
        _check_refusal(data, record, verifier)
    else:
        if verdict == "INVALID_CERTIFICATE":
            verdict, proof = _rejected_proof(x, record, verifier)
        else:
            _check(verdict in ("SAT", "UNSAT") and proof and record["proof_bytes_sha256"],
                   "MISSING_ORIGINAL_PROOF", case)
        _check(record["cap_binding_reason"] is None, "UNEXPECTED_CAP_REASON", case)
    start = _check_prefix(x, record)
    last, emission = _check_routes(record, start)
    if verdict in ("SAT", "UNSAT"):
        _check_construction(record, verdict, proof, last, emission)
    if replay:
        verify_deterministic_tape_equivalence(data, record)
    # Price the two pre-dispatch validations separately from the scored bill.
    header = 3 + 2 * len(x["option_domains"]) + len(x["visible_options"]) + 3 * len(x["request_pins"])
    return header + 2 * sum((1 + len(t["scope"])) * (1 + len(t["forbidden_tuples"]))
                            for t in x["hard_tables"])


def _expect_rejection(code, check, *args):
    try:
        check(*args)
    except ArchiveAuditError as exc:
        _check(exc.code == code, "UNEXPECTED_CONTROL_FAILURE", exc)
        return True
    raise ArchiveAuditError("MUTATION_ACCEPTED", code)


def _mutation_controls(samples, verifier):
    """Attack the record checks directly, without relying on any file digest."""
    rejected = {}
    for name, case, i, phase, count, code in (
        ("repriced_inspection_hard_c40_G1", "hard_c40-G1", 1, "inspection", 10, "STRUCTURAL_PREFIX_MISMATCH"),
        ("repriced_inspection_mod2_A", "mod2-A", 1, "inspection", 10, "STRUCTURAL_PREFIX_MISMATCH"),
        ("repriced_search_mod2_A", "mod2-A", 149, "search", 15, "DETERMINISTIC_TAPE_MISMATCH"),
        ("repriced_construction_mod2_A", "mod2-A", 1461, "construction", 3, "DETERMINISTIC_TAPE_MISMATCH"),
    ):
        data, original = samples[case]
        tape = original["op_tape"].copy()
        _check(tape[i][0] == phase and tape[i][3] == count, "CONTROL_EVENT_MISMATCH", name)
        tape[i] = [*tape[i][:3], count - 1]
        totals = original["invoice_1_by_phase"].copy()
        totals[phase] -= 1
        changed = dict(original, op_tape=tape, op_tape_sha256=sha256(_encode(tape)).hexdigest(),
                       invoice_1_by_phase=totals, invoice_1_total_units=sum(totals.values()))
        rejected[name] = _expect_rejection(code, _audit_record, data, changed, verifier, True)
    data, original = samples["mod2-B"]
    forged = dict(original, verdict="INVALID_CERTIFICATE", cap_binding_reason=None)
    rejected["forged_invalid_certificate_mod2_B"] = _expect_rejection(
        "INVALID_CERTIFICATE_WITHOUT_EVIDENCE", _audit_record, data, forged, verifier, False)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _expect_rejection("MISSING_ARCHIVE", _bundle_path, directory)
        (directory / "archive_v1.tar.gz").touch()
        (directory / "archive_v1").mkdir()
        rejected["missing_or_conflicting_bundle"] = _expect_rejection(
            "CONFLICTING_RAW_ARCHIVE", _bundle_path, directory)
    return rejected


def _records(path):
    # Keep the 129 MB release ledger bounded to a single row at a time.
    # The frozen verifier separately enforces the canonical wire encoding.
    with path.open("rb") as stream:
        first = stream.readline()
        if first == b"[\n":
            for line in stream:
                if line in (b"]", b"]\n"):
                    break
                yield json.loads(line.rstrip(b",\n"))
        else:
            yield from json.loads(first)


def _audit_archive(root, pinned, replay_ids):
    _check(not root.is_symlink() and not (root / "inputs").is_symlink(), "ARCHIVE_SYMLINK")
    for name, digest in _RECEIPTS.items():
        if pinned or name == "manifest_v1.json":
            _check_digest(root / name, digest)
        else:
            _check((root / name).is_file() and not (root / name).is_symlink(), "MISSING_RECEIPT", name)
    spec = json.loads((root / "manifest_v1.json").read_bytes())
    sources = Path(__file__).with_name("mcfg_diagnostics")
    _check((sources / "independent_verifier.py").is_file(), "MISSING_VERIFIER")
    for filename, digest in spec["source_sha256"].items():
        _check_digest(sources / filename, digest)
    verifier = _verifier()

    primary = spec["primary_cases"]
    cases = primary + spec["verifier_exclusions"] + spec["sensitivity_catalog"]
    replay = set(replay_ids or ())
    if pinned or replay_ids is None:
        first = {}
        for row in primary:
            first.setdefault(row["family_id"], row["case_id"])
        replay.update(first.values(), _TARGETS, (r["case_id"] for r in spec["verifier_exclusions"]))
    _check(replay <= {r["case_id"] for r in cases}, "UNKNOWN_REPLAY_ID")

    samples = {}
    mod2 = None
    over_cap = 0
    for i, (metadata, record) in enumerate(zip(cases, _records(root / "outcome_ledger.json"), strict=True)):
        case = metadata["case_id"]
        _check(record["case_id"] == case, "LEDGER_ORDER", case)
        source = root / "inputs" / f"{case}.json"
        _check(source.is_file() and not source.is_symlink(), "MISSING_INPUT", case)
        data = source.read_bytes()
        _check(sha256(data).hexdigest() == metadata["input_sha256"], "INPUT_HASH", case)
        extra = _audit_record(data, record, verifier, case in replay)
        if case in _TARGETS:
            samples[case] = data, record
        if case == "mod2-A":
            mod2 = dict(extra_units=extra, total_units=record["invoice_1_total_units"] + extra)
        if i < len(primary) and record["verdict"] in ("SAT", "UNSAT"):
            total = record["invoice_1_total_units"] + extra
            over_cap += total > _UNIT_CAP

    # The original verifier binds all files to the index, independently checks
    # proof bytes, prices every operation and reconciles both invoices exactly.
    fresh = verifier.verify_archive(root, run_mutation_controls=True)
    _check(fresh["verified"] is True and fresh["manifest_sha256"] == FROZEN_MANIFEST_SHA256
           and fresh["cases_checked"] == len(fresh["records"]) == len(cases) == 207,
           "INCOMPLETE_VERIFICATION")
    _check((root / "verification_report.json").read_bytes() == _encode(fresh),
           "VERIFICATION_REPORT_MISMATCH")
    fresh.update(
        pinned_receipts=dict(_RECEIPTS) if pinned else None,
        stored_report_matches=True, mandatory_records_checked=len(cases),
        dispatcher_replay_ids=sorted(replay),
        audit_mutation_controls=_mutation_controls(samples, verifier) if pinned else {},
        metering_epistemic_boundary=dict(
            independently_rederived=(
                "For all 207 records, archived input bytes determine the initial dispatch and "
                "complete _Index.__init__ scan (up to cap truncation). Independent proof-based "
                "rederivation of original CNF reconstruction, SAT assignment check, UNSAT RUP "
                "replay, proof construction floors and emission applies strictly to the 191 "
                "credited records (132 primary and 59 sensitivity)."),
            proofless_misses=(
                "For the 16 proofless BUDGET_EXHAUSTED misses (13 primary, 2 expected exclusions "
                "and 1 sensitivity), the low-level verifier returns before proof-based debit "
                "reconciliation: 7 misses stop during CNF reconstruction and 7 emit symbols and "
                "enter verification without retaining partial proof payloads (e.g., mod4-B records "
                "994 emission and 12,869 verification units). Partial post-scan work on misses is "
                "authenticated by pinned Commit 1 receipts and deterministic frozen-dispatcher "
                "replay (16 boundary cases in release mode; 3 of the 7 symbol-emitting misses "
                "are in the default release replay set)."),
            tape_checks=(
                "Route selections, shared ownership, terminal evidence and cap refusal arithmetic "
                "are checked against the recorded events. Both invoices agree on every record."),
            dynamic_work=(
                "Intermediate search and construction events, including mod2-A events 149 and "
                "1461, cannot be derived from the final proof alone. The pinned Commit 1 receipts "
                "authenticate the release tapes. Deterministic frozen-dispatcher replay checks "
                "only the listed IDs. Agreement cannot establish completeness of the original meter."),
            blind_input_boundary=(
                "The supplied input is an already validated BlindMCFGTarget. The scored attempt "
                "excludes both pre-dispatch validation scans in strip_to_blind_target(). "
                f"Counting them would add {mod2['extra_units']:,} units on mod2-A "
                f"({mod2['total_units']:,} total) and push {over_cap} credited primary cases "
                "above 50,000 units."),
            counterfactual_validation_bill={"mod2-A": mod2, "credited_primaries_above_50000": over_cap},
        ))
    return fresh


def audit_extracted_archive(path, *, require_pinned_receipts=True, verify_dispatcher_replay_ids=None):
    """Audit an extracted v1 directory. Release replay IDs can only be extended.

    On disposable copies, False disables release receipt pins while retaining the
    frozen manifest, semantic verification, mandatory work and report comparison.
    Use an explicit empty iterable there to omit deterministic replay.
    """
    try:
        return _audit_archive(Path(path), require_pinned_receipts, verify_dispatcher_replay_ids)
    except ArchiveAuditError:
        raise
    except (OSError, ImportError, ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError,
            OverflowError) as exc:
        raise ArchiveAuditError("ARCHIVE_INVALID", exc) from exc
