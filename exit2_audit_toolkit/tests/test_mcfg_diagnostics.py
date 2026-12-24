"""Pre-run controls. Never dispatch a primary or sensitivity input here."""

import ast
import io
import json
import sys
from collections import Counter
from dataclasses import fields, replace
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import pytest

# The checkout is a namespace package. The pytest console script may put only
# this test directory on the import path.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exit2_audit_toolkit.mcfg_diagnostics import (
    FROZEN_MANIFEST_SHA256,
    blind_dispatcher,
    families,
    independent_verifier as audit,
    runner,
    types_and_tariff as m,
)

MANIFEST = ROOT / "exit2_audit_toolkit/data/mcfg_diagnostics_v1/manifest_v1.json"

# Turn 22 scope22() public constructor outputs, sorted and concatenated as
# ASCII hex, then hashed. The two sensitivity fingerprints retain repeats.
# This commits to the whole multiset without calling scope22's solver probes.
PUBLIC_DIGESTS = "180d12886a871a470b6d5ad397d9aa2748dbbcf45d44977de5eb54098a2671b1"
PUBLIC_INPUTS = "d2fb3a0eae8f5cc8c7ecaf5c576d21324c9e110c3e53d1090964e9624b9336d9"
EXTRA_3 = "f8b275460feebc137bfcf2204a474d0a20ecd2bdf6f638b7ac1568d92683165d"
EXTRA_4 = "3dda48d5c98fe871945acab30534406b9b8414df1da75acf886c0b150a446df5"


def fingerprint(strings):
    return sha256("".join(sorted(strings)).encode("ascii")).hexdigest()


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_bytes())


def test_frozen_manifest(manifest):
    data = MANIFEST.read_bytes()
    assert sha256(data).hexdigest() == FROZEN_MANIFEST_SHA256
    assert runner._checked_manifest(data) == manifest
    with pytest.raises(ValueError, match="SHA-256"):
        runner._checked_manifest(data + b" ")
    assert m.canonical_json_bytes(families.build_manifest()) == data
    assert manifest["schema_version"] == "exit2.mcfg_diagnostics.manifest.v1"
    assert manifest["freeze_policy"] == "FROZEN_BEFORE_COSTED_EXECUTION_NO_RESULT_DIRECTED_REPAIR"
    assert manifest["historical_145_status"] == "REPORTED_ONLY_NOT_HISTORICAL_RECEIPTS"
    assert manifest["historical_145"] == dict(status="HISTORICAL_REPORTED_ONLY",
        reported_solved=145, reported_total=145, reported_max_units=48_973)
    assert manifest["cold_cap_units"] == m.COLD_CAP_UNITS == 50_000
    primary = manifest["primary_cases"]
    assert len(primary) == 145
    assert Counter(row["family_id"] for row in primary) == {
        "hard_c40": 7, "planted_sat": 66, "ternary32": 16, "ternary48": 6,
        "trap_4ary_80": 8, "mod2": 2, "mod4": 2, "dual_c40": 2,
        "signed_tetrahedron": 2, "four_regime_parity": 12,
        "regular_4regime_sat_surrogate": 16, "guarded_coloring_surrogate": 6,
    }
    public = [r for r in primary if r["provenance_class"] == "reconstructed_public_constructor"]
    assert len(public) == 123
    assert fingerprint(r["canonical_content_digest"] for r in public) == PUBLIC_DIGESTS
    assert fingerprint(r["input_sha256"] for r in public) == PUBLIC_INPUTS
    assert all(r["denominator_role"] == "primary_diagnostic" for r in primary)
    new = [r for r in primary if r["provenance_class"] == "new_surrogate_cycle42"]
    assert len(new) == 22 and all(r["family_id"].endswith("_surrogate") for r in new)
    outside = manifest["verifier_exclusions"]
    assert [r["case_id"] for r in outside] == ["mod4_13x192_exclusion", "mod4_14x192_exclusion"]
    assert all(r["provenance_class"] == "expected_verifier_exclusion"
               and r["denominator_role"] == "outside_solved_denominator" for r in outside)
    rows = primary + outside + manifest["sensitivity_catalog"]
    assert len({r["case_id"] for r in rows}) == len({r["canonical_content_digest"] for r in rows}) == 207
    for row in rows:
        assert all(row[key] for key in (
            "family_id", "case_id", "provenance_class", "generator_version", "parameters",
            "ancestry_key", "inclusion_reason", "table_count", "total_bans", "input_sha256"))
        assert row["public_diagnostic_seed"] is not None
        assert row["surrogate_new_definition"] is (row["provenance_class"] == "new_surrogate_cycle42")
        assert not {"truth", "label", "expected_verdict", "answer", "witness"} & row.keys()


def test_ancestry_and_undershoots(manifest):
    planted = [r for r in manifest["primary_cases"] if r["family_id"] == "planted_sat"]
    for key in ("declared_instance_id", "declared_family_id", "ancestry_key"):
        assert sorted(Counter(r[key] for r in planted).values()) == [11] * 6
    assert sum(r["table_count_undershoot"] for r in planted) == 55
    for row in planted:
        assert row["ancestry_key"] == f"planted_sat_seed_{row['public_diagnostic_seed']}"
        assert row["actual_tables"] == row["table_count"]
        assert row["table_count_undershoot"] is (row["actual_tables"] < row["requested_tables"])
    for seed in range(6):
        same = [r for r in planted if r["public_diagnostic_seed"] == seed]
        assert len({r["declared_instance_id"] for r in same}) == 1
        assert len({r["canonical_content_digest"] for r in same}) == 11
        assert len({(r["requested_tables"], r["parameters"]["bans_per_prefix"]) for r in same}) == 11


def test_separate_sensitivity_catalog(manifest):
    extra = manifest["sensitivity_catalog"]
    assert len(extra) == 60
    assert all(row["provenance_class"] == "sensitivity_catalog_only"
               and row["denominator_role"] == "separate_sensitivity_catalog"
               and row["exclusion_reason"].startswith("Outside primary 12-family")
               for row in extra)
    ternary = {r["case_id"]: r["canonical_content_digest"]
               for r in extra if r["family_id"] == "planted_sat_3ary"}
    repeated = manifest["sensitivity_deduplication"]
    assert len({r["request_id"] for r in repeated}) == len(repeated) == 48
    assert {r["case_id"] for r in repeated} == set(ternary)
    assert len(ternary) == 30
    assert all(ternary[r["case_id"]] == r["canonical_content_digest"] for r in repeated)
    assert fingerprint(r["canonical_content_digest"] for r in repeated) == EXTRA_3
    primary = {r["case_id"]: r["canonical_content_digest"] for r in manifest["primary_cases"]}
    overlaps = manifest["sensitivity_overlaps"]
    assert len(overlaps) == 6
    for row in overlaps:
        assert primary[row["overlap_with_primary_case_id"]] == row["canonical_content_digest"]
    requests = [r for r in extra if r["family_id"] == "planted_sat_4ary"] + overlaps
    assert len({r["canonical_content_digest"] for r in requests}) == 36
    assert fingerprint(r["canonical_content_digest"] for r in requests) == EXTRA_4


def _check_slices(tables, width, multiplicity):
    # Distinguish values by their full forbidden slices, including guard values.
    slices = [[set() for _ in range(4)] for _ in range(8)]
    for j, table in enumerate(tables):
        assert len(table.scope) == width
        counts = Counter(row[:-1] for row in table.forbidden_tuples)
        assert len(counts) == 4 ** (width-1) and set(counts.values()) == {multiplicity}
        for k, i in enumerate(table.scope):
            for row in table.forbidden_tuples:
                slices[i][row[k]].add((j, row[:k] + row[k+1:]))
    assert all(len(set(map(frozenset, options))) == 4 for options in slices)


def _has_local_model(tables, options):
    # Constructor-only exhaustive property check without any portfolio or billing.
    tests = [(tuple(options.index(i) for i in t.scope), set(t.forbidden_tuples)) for t in tables]
    return any(all(tuple(values[i] for i in indices) not in bans for indices, bans in tests)
               for values in product(range(4), repeat=len(options)))


def test_new_regular_constructor():
    planes = {tuple(i for i in range(8) if (a & i).bit_count() % 2 == b)
              for a in range(1, 8) for b in (0, 1)}
    for regime, seed in product(range(4), range(4)):
        inst, plant = families.build_regular_4regime_sat_surrogate(regime, seed)
        tables = inst.hard_tables
        scopes = {t.scope for t in tables}
        assert len(tables) == len(scopes) == 16 and planes <= scopes
        assert set().union(*(set(s) for s in scopes - planes)) == set(range(8))
        assert Counter(i for t in tables for i in t.scope) == dict.fromkeys(range(8), 8)
        _check_slices(tables, 4, 2)
        assert all((plant[i] - inst.defaults[i] - regime) % 4 in (0, 1) for i in range(4))
        assert all(tuple(plant[i] for i in t.scope) not in t.forbidden_tuples for t in tables)
        assert _has_local_model(tables, tuple(range(8)))


def test_new_guarded_constructor():
    cliques = [(0, 1, 2, 3, 4), (0, 1, 2, 5, 6)]
    expected = {(7, *edge) for clique in cliques for edge in combinations(clique, 2)}
    for regime, seed in product(range(2), range(3)):
        tables = families.build_guarded_coloring_surrogate(regime, seed).hard_tables
        assert len(tables) == 17 and {t.scope for t in tables} == expected
        _check_slices(tables, 3, 1)
        for side, clique in enumerate(cliques):
            block = [t for t in tables if set(t.scope[1:]) <= set(clique)]
            assert len(block) == 10
            assert _has_local_model(block, (7, *clique)) is (side != regime)


def toy(tables=(), *, domains=(2,) * 4, pins=(), visible=None):
    n = len(domains)
    rules = tuple(m.MCFGHardTable(f"private/{i}", scope, tuple(sorted(bans)))
                  for i, (scope, bans) in enumerate(tables))
    return m.MCFGInstance("private-client", domains, (0,) * n,
                          tuple(range(n)) if visible is None else visible,
                          pins, rules, "v_1", "private-stratum")


def mixed():
    return toy([((0, 1), [(0, 0), (1, 2)]), ((0, 1), [(1, 2)]),
                ((0, 1, 2), [(1, 1, 3)])],
               domains=(2, 3, 4, 2), pins=((0, 1),), visible=(0, 3))


def structured(width, *, dense=False, sat=False):
    n = width + 1
    size = 4 if dense else 2
    scopes = list(combinations(range(n), width))
    if width == 3:
        return toy([(s, list(product(range(2), repeat=3)) if i == 0 and not sat else [(1, 1, 1)])
                    for i, s in enumerate(scopes)])
    # Summing all five constraints gives 4 * sum(x) = 1 modulo size.
    rules = [(s, [v for v in product(range(size), repeat=4)
                  if sum(v) % size != int(i == 0 and not sat)]) for i, s in enumerate(scopes)]
    return toy(rules, domains=(size,) * n)


def binary():
    return toy([((0, 1), list(product(range(2), repeat=2)))])


def unary():
    return toy([((2,), [(0,), (1,)])])


def metadata(inst, key="toy"):
    return dict(case_id=key, family_id=key, ancestry_key=key, public_diagnostic_seed=0,
                provenance_class="synthetic_unit", denominator_role="synthetic_unit",
                surrogate_new_definition=False, generator_version="toy.v1", parameters={},
                inclusion_reason="synthetic control",
                input_sha256=sha256(m.canonical_instance_bytes(inst)).hexdigest(),
                canonical_content_digest=m.canonical_content_digest(inst),
                table_count=len(inst.hard_tables),
                total_bans=sum(len(t.forbidden_tuples) for t in inst.hard_tables))


def execute_toy(inst, key="toy"):
    result = blind_dispatcher.dispatch(m.strip_to_blind_target(inst))
    proof = m.canonical_json_bytes(result.proof_payload) if result.proof_payload is not None else None
    return metadata(inst, key), m.canonical_instance_bytes(inst), proof, result.to_dict()


@pytest.mark.parametrize("inst,route,verdict", [
    (binary(), "binary_degree_cdcl", "UNSAT"),
    (mixed(), "binary_degree_cdcl", "SAT"),
    (toy(pins=((2, 1),)), "typed_mrv_sat_search", "SAT"),
    (structured(4), "four_ary_5block_elim", "UNSAT"),
    (structured(4, dense=True), "four_ary_5block_elim", "UNSAT"),
    (structured(3), "ternary_structured_elim", "UNSAT"),
    (unary(), "cdcl_jw_restarts", "UNSAT"),
])
def test_route_and_relabeling(inst, route, verdict):
    target = m.strip_to_blind_target(inst)
    assert {f.name for f in fields(target)} == {
        "option_domains", "default_values", "visible_options", "request_pins", "hard_tables"}
    assert [t.table_id for t in target.hard_tables] == [f"t{i}" for i in range(len(inst.hard_tables))]
    scrambled = runner._scrambled(inst)
    assert target == m.strip_to_blind_target(scrambled)
    assert m.canonical_content_digest(inst) == m.canonical_content_digest(scrambled)
    outcome = blind_dispatcher.dispatch(target)
    assert outcome.verdict == verdict
    assert outcome.route_trace[-1]["route"] == route
    assert outcome.invoice_1_total_units <= 50_000 and outcome.within_cap
    assert runner._blind_control(metadata(inst), inst, outcome)["identical"]
    proof_bytes = m.canonical_json_bytes(outcome.proof_payload)
    bill = audit.verify_record(metadata(inst), m.canonical_instance_bytes(inst),
                               proof_bytes, outcome.to_dict())
    assert bill["verified"] and bill["credited"]
    assert bill["invoice_2_total_units"] == outcome.invoice_1_total_units
    assert bill["invoice_2_by_phase"] == outcome.invoice_1_by_phase
    assert bill["symbols_spent"] == outcome.symbols_spent
    assert outcome.invoice_1_by_phase["dispatch"] == 2
    if verdict == "UNSAT":
        assert outcome.proof_payload[-1][1] == ()
        assert outcome.symbols_spent == sum(1 + len(c) + len(h) for _, c, h in outcome.proof_payload)
    else:
        assert outcome.symbols_spent == len(inst.option_domains)


@pytest.mark.parametrize("width", [3, 4])
def test_failed_local_attempt_is_billed(width):
    case = execute_toy(structured(width, sat=True))
    assert audit.verify_record(*case)["credited"]
    result = case[-1]
    assert result["verdict"] == "SAT"
    assert result["route_trace"][0]["result"] == "local_witness"
    assert result["route_trace"][-1]["route"] == "typed_mrv_sat_search"
    assert any(event[2] == "failure_charge" for event in result["op_tape"])


@pytest.mark.parametrize("inst", [mixed(), binary()])
def test_mutation_controls(inst):
    case = execute_toy(inst)
    rejected = audit.mutation_controls(*case)
    assert {"dropped_debit", "repriced_dropped_debit", "missing_phase", "forged_verdict",
            "altered_proof_byte", "altered_input_byte", "missing_ancestry", "missing_provenance",
            "over_cap", "content_digest"} <= rejected.keys()
    if case[-1]["verdict"] == "SAT":
        assert "altered_assignment" in rejected
    else:
        assert {"altered_hint", "altered_literal", "missing_empty"} <= rejected.keys()
    assert all(rejected.values())


@pytest.mark.parametrize("n,entry,support,reason", [
    (13, 48_143, 50_191, "support_floor"), (14, 51_799, 53_847, "entry_floor")])
def test_expected_verifier_exclusions(manifest, n, entry, support, reason):
    inst = families.build_exclusion(n)
    raw = m.canonical_instance_bytes(inst)
    assert audit.exhaustive_assignment(raw) is None
    assert audit.verifier_floor(raw) == (entry, support)
    assert len({t.scope for t in inst.hard_tables}) == n
    assert all(len(t.forbidden_tuples) == 192 for t in inst.hard_tables)
    outcome = blind_dispatcher.dispatch(m.strip_to_blind_target(inst))
    assert outcome.verdict == "BUDGET_EXHAUSTED" and outcome.proof_payload is None
    assert outcome.cap_binding_reason == dict(reason=reason, entry_units=entry, support_bound_units=support)
    assert 2 < outcome.invoice_1_total_units <= 50_000
    bill = audit.verify_record(manifest["verifier_exclusions"][n-13], raw, None, outcome.to_dict())
    assert not bill["credited"] and bill["verified"]


def test_meter_stops_before_refused_work():
    ledger = m.MeteredLedger()
    for count in (0, -1, True, 0.5):
        with pytest.raises(ValueError):
            ledger.charge("search", "toy", "index_op", count)
    ledger.charge("dispatch", "portfolio", "ATTEMPT_CANDIDATE")
    ledger.charge("search", "toy", "index_op", 49_998)
    paid = ledger.events
    with pytest.raises(m.BudgetExceeded, match="unit_cap"):
        ledger.charge("search", "toy", "index_op")
    assert ledger.spent_units == 50_000 and ledger.events == paid
    symbols = m.MeteredLedger()
    symbols.charge("emission", "toy", "proof_symbol", 16_384)
    with pytest.raises(m.BudgetExceeded, match="symbol_cap"):
        symbols.charge("emission", "toy", "proof_symbol")
    assert symbols.spent_symbols == 16_384


def test_typed_boundary():
    inst = mixed()
    with pytest.raises(TypeError):
        blind_dispatcher.dispatch(inst)
    with pytest.raises(ValueError):
        replace(m.strip_to_blind_target(inst), hard_tables=inst.hard_tables)
    with pytest.raises(ValueError):
        replace(inst, request_pins=((0, 1), (0, 0)))
    with pytest.raises(ValueError):
        m.MCFGHardTable("bad", (1, 2), ((1, 2), (1, 2)))
    with pytest.raises(ValueError):
        replace(inst, defaults=(0, False, 0, 0))
    assert m.canonical_content_digest(inst) == m.canonical_content_digest(
        replace(inst, hard_tables=(inst.hard_tables[2], inst.hard_tables[0])))


@pytest.fixture(scope="module")
def q2():
    try:
        import hegel_dual
    except ImportError:
        pytest.skip("optional frozen Q2 reference unavailable in standalone export")
    from hegel_dual.q2 import metering, solvers, spec, verifiers

    return metering, solvers, spec, verifiers


def reference_instance(spec, inst):
    tables = tuple(spec.MCFGHardTable(t.table_id, t.scope, t.forbidden_tuples)
                   for t in inst.hard_tables)
    return spec.MCFGInstance(inst.instance_id, inst.option_domains, inst.defaults,
                             inst.visible_options, inst.request_pins, tables,
                             inst.version_tag, inst.family_id)


def test_scope22_reference_content_parity(q2):
    # Only the constructors and semantic digest are used on public inputs.
    spec = q2[2]
    digests = []
    for row, inst in families.iter_cases():
        if row["provenance_class"] == "reconstructed_public_constructor":
            digest = spec.semantic_instance_digest(reference_instance(spec, inst))
            assert digest == row["canonical_content_digest"]
            digests.append(digest)
    assert len(set(digests)) == len(digests) == 123
    assert fingerprint(digests) == PUBLIC_DIGESTS


@pytest.mark.parametrize("inst,assignment", [
    (mixed(), (1, 0, 1, 0)),
    (mixed(), (1, 2, 1, 0)),
    (unary(), (0, 0, 1, 0)),
    (binary(), (0, 0, 0, 0)),
    (structured(4), (0,) * 5),
    (toy([((1, 3, 5, 7), [(1, 1, 1, 1), (2, 2, 2, 2)])], domains=(4,) * 8), (0,) * 8),
])
def test_exact_frozen_tariff(q2, inst, assignment):
    metering, solvers, spec, verifiers = q2
    assert m.PRIMITIVE_TARIFF_V2_8 == metering.PRIMITIVE_TARIFF_V2_8
    assert m.ATTEMPT_CANDIDATE_UNITS == 2
    assert m.COLD_CAP_UNITS == metering.COLD_CLIENT_CAP
    assert m.PROOF_SYMBOL_CAP == metering.PROOF_SYMBOL_CAP
    other = reference_instance(spec, inst)
    assert m.canonical_content_digest(inst) == spec.semantic_instance_digest(other)
    assert m.canonical_instance_bytes(inst) == spec.canonical_json(other).encode("utf-8")

    def same_schedule(local, ref, args, ref_args):
        actual, expected = [], []
        left = local(*args, charge=lambda *event: actual.append(event))
        right = ref(*ref_args, charge=lambda *event: expected.append(event))
        assert left == right and actual == expected
        return left, sum(e[2] for e in actual)

    cnf, build_units = same_schedule(m.reconstruct_mcfg_cnf, verifiers.reconstruct_mcfg_cnf,
                                     (inst,), (other,))
    if len(inst.option_domains) == 8:
        # This fixture is used for the eight-option tariff identity only.
        additions = ()
    else:
        result = blind_dispatcher.dispatch(m.strip_to_blind_target(inst))
        additions = result.proof_payload if result.verdict == "UNSAT" else ()
    for proof in ((), additions, ((len(cnf["clauses"]) + 1, (), (0,)),)):
        args = cnf["num_vars"], cnf["clauses"], proof
        (valid, _), units = same_schedule(m.verify_positive_rup_lrat,
                                          verifiers.verify_positive_rup_lrat, args, args)
        assert valid is bool(proof and proof == additions)
        if not proof:
            entry, _ = audit.verifier_floor(m.canonical_instance_bytes(inst))
            assert entry == 2 + build_units + units
    ledger, old = m.MeteredLedger(), metering.MeteredLedger()
    assert m.verify_mcfg_assignment(inst, assignment, ledger) == solvers._assignment_ok(
        other, assignment, old)
    assert [(op, count) for _, _, op, count in ledger.events] == [(e.op, e.count) for e in old.events]
    assert ledger.spent_units == old.spent_units
    assert ledger.spent_symbols == old.spent_symbols
    if len(inst.option_domains) == 8:
        assert ledger.spent_units == 35 + 9 * 1 + 6 * 2 + 8 + 1


def test_paid_binary_fallback_uses_one_cnf():
    edges = [(s, [(c, c) for c in range(4)]) for s in combinations(range(5), 2)]
    case = execute_toy(toy(edges, domains=(4,) * 5))
    outcome = case[-1]
    assert outcome["verdict"] == "UNSAT" and audit.verify_record(*case)["credited"]
    assert [t["route"] for t in outcome["route_trace"]] == ["binary_degree_cdcl", "cdcl_jw_restarts"]
    assert [e for e in outcome["op_tape"] if e[0] == "cnf" and e[2] == "verifier_call"] == [
        ["cnf", "original_cnf", "verifier_call", 1]]


def test_coupled_ternary():
    scopes = [(0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5)]
    tables = [(scope, [v for v in product(range(2), repeat=3) if sum(v) % 2 != int(i == 0)])
              for i, scope in enumerate(scopes)]
    case = execute_toy(toy(tables, domains=(2,) * 6))
    assert case[-1]["route_trace"][-1]["route"] == "ternary_structured_elim"
    assert case[-1]["verdict"] == "UNSAT"
    assert audit.verify_record(*case)["credited"]


def test_in_memory_archive_replay(monkeypatch):
    # Keep the freeze workspace free of archive files. Use the production
    # parser and stream format with a two-case synthetic manifest in memory.
    directory = Path("/unit-fixtures")
    files, rows, records, controls = {}, [], [], []
    for key, inst in (("first", mixed()), ("second", binary())):
        row = metadata(inst, key)
        result = blind_dispatcher.dispatch(m.strip_to_blind_target(inst))
        rows.append(row)
        records.append(dict(case_id=key, **result.to_dict()))
        controls.append(runner._blind_control(row, inst, result))
        files[f"inputs/{key}.json"] = m.canonical_instance_bytes(inst)
        files[f"proofs/{key}.json"] = m.canonical_json_bytes(result.proof_payload)
    doc = dict(primary_cases=rows, verifier_exclusions=[], sensitivity_catalog=[])
    files["manifest_v1.json"] = m.canonical_json_bytes(doc)
    files["blind_id_control.json"] = m.canonical_json_bytes(controls)
    stream = io.BytesIO()
    digest = runner._write_ledger(stream, records)
    files["outcome_ledger.json"] = stream.getvalue()
    assert digest == sha256(stream.getvalue()).hexdigest()
    hashes = {name: sha256(raw).hexdigest() for name, raw in files.items()}
    files["archive_manifest_sha256.json"] = m.canonical_json_bytes(hashes)

    def reader(path, mode="r", **kwargs):
        assert mode == "rb"
        return io.BytesIO(files[path.relative_to(directory).as_posix()])

    with monkeypatch.context() as patch:
        patch.setattr(audit, "FROZEN_MANIFEST_SHA256", hashes["manifest_v1.json"])
        patch.setattr(Path, "open", reader)
        patch.setattr(Path, "rglob", lambda path, pattern: [path / name for name in files])
        patch.setattr(Path, "is_file", lambda path: True)
        patch.setattr(Path, "is_dir", lambda path: False)
        patch.setattr(Path, "is_symlink", lambda path: False)
        report = audit.verify_archive(directory, run_mutation_controls=True)
        assert report["verified"] and report["cases_checked"] == 2
        assert set(report["mutation_controls"]) == {"first", "second"}
        files["proofs/first.json"] += b" "
        with pytest.raises(audit.VerificationError, match="FILE_HASH"):
            audit.verify_archive(directory)


def test_import_isolation():
    package = Path(m.__file__).parent
    for file in package.glob("*.py"):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1
                    if file.stem in ("independent_verifier", "blind_dispatcher"):
                        assert node.module == "types_and_tariff"
                    if file.stem == "independent_verifier":
                        assert all(alias.name.isupper() for alias in node.names)
                    continue
                imports = [node.module]
            elif isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            else:
                continue
            for module in imports:
                assert module.split(".")[0] in sys.stdlib_module_names
                assert module.split(".")[0] != "hegel_dual"
                if file.stem == "blind_dispatcher":
                    assert module not in {"os", "pathlib", "json", "sys", "importlib"}


def test_synthetic_unit_cap_refusal():
    bans = tuple(product(range(4), repeat=4))[:210]
    tables = [(s, bans) for s in list(combinations(range(6), 4))[:9]]
    tables.append(((1, 2), tuple(product(range(4), repeat=2))))
    case = execute_toy(toy(tables, domains=(4,) * 6))
    result = case[-1]
    reason = result["cap_binding_reason"]
    assert result["verdict"] == "BUDGET_EXHAUSTED"
    assert reason["reason"] == "unit_cap" and reason["support_bound_units"] < m.COLD_CAP_UNITS
    assert result["invoice_1_total_units"] <= 50_000
    assert result["invoice_1_total_units"] + reason["refused_count"] > 50_000
    assert not audit.verify_record(*case)["credited"]
    with pytest.raises(audit.VerificationError, match="REFUSAL"):
        audit.verify_record(*case[:-1], dict(result, cap_binding_reason=dict(reason, refused_count=0)))


def test_small_guarded_clique():
    # Five vertices in a two-color representation switched by a sixth option.
    tables = [((5, i, j), [(g, c, c ^ (g * ((i + j) % 2))) for g, c in product(range(2), repeat=2)])
              for i, j in combinations(range(5), 2)]
    case = execute_toy(toy(tables, domains=(2,) * 6))
    assert case[-1]["route_trace"][0]["route"] == "ternary_structured_elim"
    assert case[-1]["verdict"] == "UNSAT" and audit.verify_record(*case)["credited"]
