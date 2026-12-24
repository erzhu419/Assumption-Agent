"""Turn 20 offline boundaries. All constructed roots belong to disjoint fixtures."""

import ast
import json
import re
import sys
from collections import Counter
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path

import pytest

from hegel_dual.adapters import lean435_verifier as lean
from hegel_dual.q2 import generator, metering, solvers, spec
from hegel_dual.q2 import verifiers as v

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/architecture"
PACKET = ROOT / "workflow/05_handoff/attachments_turn20_cycle39"
SEED = dict(master_seed="fixture-π", namespace="fixture", formalism="M-FSM",
            group="ab", family="c", stage="D2", slot="0", purpose="exo:world")
SCOPES = tuple(scope for width in (1, 2) for scope in combinations(range(4), width))


def test_turn20_pins_and_verbatim_status():
    addendum = (DOCS / "HEGEL_DUAL_STAGE0_PATH_PB_T20_ADDENDUM_V2_8.md").read_bytes()
    draft = (DOCS / "HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md").read_bytes()
    assert sha256(addendum).hexdigest() == spec.V2_8_ADDENDUM_SHA256
    assert sha256(draft).hexdigest() == spec.V2_7_DRAFT_SHA256
    assert spec.V2_7_DRAFT_SHA256.encode() in addendum
    ruling = PACKET / "Hegel_Dual_T20_Independent_Ruling.md"
    checker = PACKET / "Hegel_Dual_T20_Evidence_Check.py"
    for path, pin in ((ruling, spec.TURN20_RULING_SHA256), (checker, spec.TURN20_CHECKER_SHA256)):
        assert pin.encode() in addendum
        if path.is_file():
            assert sha256(path.read_bytes()).hexdigest() == pin
    header = b"## Machine-readable Turn 20 status"
    assert addendum.count(header) == 1
    embedded = addendum[addendum.index(header):]
    keys = re.findall(rb"^([A-Z][A-Z0-9_]*) = .+$", embedded, re.MULTILINE)
    assert len(keys) == len(set(keys)) == 57
    assert b"Q2_OFFICIAL_SEED_DRAW = HOLD" in embedded
    assert b"Q2_OFFICIAL_MATERIALIZATION = HOLD" in embedded
    assert b"Q2_EVALUATION_EXECUTION = HOLD_SEPARATE_MANIFEST_BOUND_REVIEW" in embedded
    assert b"LIVE_LLM_SPEND = ZERO" in embedded
    if ruling.is_file():
        packet = ruling.read_bytes()
        assert packet.count(header) == 1
        assert packet[packet.index(header):] == embedded


def test_fixture_authority_and_import_boundary():
    assert spec.Q2_SCHEMA_VERSION == "hegel_dual.q2.v2_8"
    assert spec.OFFICIAL_SEED_EXECUTION_AUTHORIZED is False
    assert spec.OFFICIAL_MATERIALIZATION_AUTHORIZED is False
    assert spec.STUDY_RUN_AUTHORIZED is False
    for module in (spec, generator, v):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    assert node.level == 1 and node.module in ("spec", "verifiers", "generator")
                    continue
                if node.module == "hegel_dual.adapters":
                    assert [name.name for name in node.names] == ["lean435_verifier"]
                    continue
                if node.module == "hegel_dual.core.schema":
                    continue
                imports = (node.module,)
            elif isinstance(node, ast.Import):
                imports = tuple(n.name for n in node.names)
            else:
                continue
            for name in imports:
                top = name.partition(".")[0]
                assert top in sys.stdlib_module_names
                assert top not in {"urllib", "socket", "http", "ftplib"}


@pytest.mark.parametrize("namespace", ["official", "preview", "fixture ", "", False, None])
def test_namespace_gate_precedes_all_validation(namespace):
    with pytest.raises(PermissionError):
        spec.derive_substream_seed(**dict(SEED, namespace=namespace, master_seed=""))
    with pytest.raises(PermissionError):
        spec.verify_exposure_and_permutation_commitments({}, master_seed="", namespace=namespace)
    with pytest.raises(PermissionError):
        generator.build_mcfg_transfer_target("", namespace=namespace)
    with pytest.raises(PermissionError):
        generator.probe_mcfg_cdcl(None, namespace=namespace)
    with pytest.raises(PermissionError):
        generator.lift_mcfg_transfer_proof(source=None, target=None, source_lrat_steps=None,
                                           option_map=None, value_maps=None, namespace=namespace)
    with pytest.raises(PermissionError):
        generator.generate_q2_fixture_suite(master_seed="", formalism="", namespace=namespace)


def test_substreams_use_utf8_lengths_and_distinct_purposes():
    seed = spec.derive_substream_seed(**SEED)
    framed = "7:fixture|18:hegel_dual.q2.v2_8|5:M-FSM|2:ab|1:c|2:D2|1:0|9:exo:world|10:fixture-π"
    assert seed == sha256(framed.encode()).hexdigest()
    for change in (dict(group="a", family="bc"), dict(purpose="policy:arm:world"),
                   dict(slot="0|9:exo:world"), dict(version="v3")):
        assert seed != spec.derive_substream_seed(**dict(SEED, **change))
    assert seed == spec.derive_substream_seed(**SEED)
    for key in (*SEED, "version"):
        if key != "namespace":
            for invalid in ("", " a", "b ", "\ud800", b"abc", True):
                with pytest.raises(ValueError):
                    spec.derive_substream_seed(**dict(SEED, **{key: invalid}))
    with pytest.raises(ValueError):
        spec.derive_substream_seed(**dict(SEED, purpose="world"))


@pytest.mark.parametrize("purpose", [
    "policy:", "policy:arm", "policy::step", "policy:arm:", "policy: arm:step",
    "policy:arm :step", "policy:arm: step", "policy:arm:step:more", "exo:", "exo: bad",
])
def test_reject_unbound_substreams(purpose):
    with pytest.raises(ValueError):
        spec.derive_substream_seed(**dict(SEED, purpose=purpose))


def test_bounded_integers():
    for invalid in (True, 1.0, -1, 2**63):
        with pytest.raises(ValueError):
            spec._require_int(invalid, 0, 2**64)
    spec._require_int(2**63 - 1, 0, 2**63 - 1)


def test_complete_comparison_dependencies():
    manifest = spec.build_comparison_manifest()
    assert spec.build_comparison_manifest() == manifest
    digest = manifest.pop("sha256")
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert digest == sha256(raw.encode()).hexdigest()
    cells = manifest["factorial_cells"]
    by_id = {row["cell_id"]: row for row in cells}
    assert len(cells) == len(by_id) == 48
    for prior, rep, schedule, mask in product(spec.PRIOR_CONDITIONS, spec.REPRESENTATION_CONDITIONS,
                                               spec.SCHEDULES, spec.MASKS):
        cell = by_id[f"{prior}|{rep}|{schedule}|z{mask}"]
        assert (cell["prior"], cell["representation"], cell["schedule"], cell["mask"]) == (
            prior, rep, schedule, mask)
        assert cell == manifest["arms"][cell["cell_id"]]
        assert cell["training_rights"] and cell["advice_views"] == spec.ADVICE_VIEWS
        assert (cell["budget_matched"], cell["budget_stream"], cell["k2_budget"],
                cell["core_episode_cap"]) == (800_000, 200_000, 300_000, 16)
        if schedule == "Open-Loop":
            twin = by_id[cell["structurally_invariant_with"]]
            assert twin["mask"] == 1 - mask
            assert twin["structurally_invariant_with"] == cell["cell_id"]
            keys = set(cell) - {"cell_id", "mask", "structurally_invariant_with"}
            assert all(cell[k] == twin[k] for k in keys)
        else:
            assert cell["structurally_invariant_with"] is None
    primary = manifest["primary_comparators"]
    ancillary = manifest["ancillary_controls"]
    extra = manifest["additional_controls"]
    assert set(primary) == {"Flat-Strong", "Direct Proof-First", "Local-Only", "Withheld-Prior",
                            "Permuted-Prior", "Same-Pool Refit", "Source-Ablation"}
    assert set(ancillary) == {"P000", "Open-Loop", "Batch", "Masked-Links", "Positive-Only",
                              "Fixed-Old", "Failed-Sham", "Enlarged-From-Start"}
    assert set(extra) == {"D1-Only", "Predecessor", "Cache-Equality", "Cache-Containment",
                          "Cache-Incremental", "Local-CEGIS", "CTMR-Style", "Trinity-Routing",
                          "Dream-RSI-Replay", "Equal-Cost-Dummy", "Forced-Common-Decisions",
                          "Paid-Value-Withholding", "Direct-Decoder", "Inverse-Decoder",
                          "Stat-Field-Mask", "Twin-Panel", "Post-Seal-Auditor"}
    for label in (primary, ancillary, extra):
        assert set(label.values()) <= set(manifest["arms"])
    assert ancillary["Masked-Links"] == "Aligned|Paid-Enlarged|Recursive|z0"
    assert ancillary["Open-Loop"] == "Aligned|Paid-Enlarged|Open-Loop|z1"
    for rep in spec.REPRESENTATION_CONDITIONS[1:]:
        assert ancillary[rep] == f"Aligned|{rep}|Recursive|z1"
    for prior in ("Permuted", "Withheld"):
        assert primary[f"{prior}-Prior"] == f"{prior}|Paid-Enlarged|Recursive|z1"


def test_permanent_q2_exposure_prefixes_and_revalidation():
    record = spec.Q2ExposureRecord("ledger", "Q2", "M-FSM", "π", "read", "D1", "LEARNER")
    other = replace(record, item_id="second", viewer="EVALUATOR")
    prefix = spec.Q2ExposureLedger().append(record)
    ledger = prefix.append(other)
    expected = json.dumps([asdict(record), asdict(other)], separators=(",", ":"),
                          sort_keys=True, ensure_ascii=False)
    assert ledger.canonical_json() == expected
    assert ledger.sha256 == sha256(expected.encode()).hexdigest()
    assert prefix.records == (record,)
    assert spec.Q2ExposureLedger((other, record)).sha256 != ledger.sha256
    with pytest.raises(FrozenInstanceError):
        record.eligible_for_future_confirmation = True
    for invalid in (dict(study_track="Q1"), dict(suite="B-CFG"), dict(viewer="GUEST"),
                    dict(eligible_for_future_confirmation=0), dict(item_id="\udfff")):
        with pytest.raises(ValueError):
            replace(record, **invalid)
    with pytest.raises(ValueError):
        ledger.append(replace(record, ledger_id="another"))
    with pytest.raises(ValueError):
        spec.Q2ExposureLedger([record])
    object.__setattr__(record, "eligible_for_future_confirmation", True)
    for read in (lambda: ledger.append(other), lambda: spec.Q2ExposureLedger((record,)),
                 record.canonical_json, ledger.canonical_json, lambda: ledger.sha256, lambda: record.sha256):
        with pytest.raises(ValueError):
            read()


def _fsm():
    # The reachable low triples have even parity. Bit 3 is unchanged.
    rows = tuple(tuple(s ^ delta for delta in (0, 3, 5, 6)) for s in range(16))
    return spec.MFSMInstance("fsm", 4, 2, (0,), (7,), rows, (0, 1, 2), "v1", "parity")


def _cfg():
    rule = spec.MCFGHardTable("limit", (1, 0), ((1, 0), (2, 1)))
    return spec.MCFGInstance("cfg", (2, 3, 2, 2), (0,) * 4, (0, 1, 3),
                             ((1, 2),), (rule,), "v1", "small")


def test_immutable_root_boundaries():
    fsm, cfg = _fsm(), _cfg()
    for invalid in (dict(state_bits=True), dict(input_bits=3), dict(init_states=()),
                    dict(init_states=(1, 1)), dict(bad_states=(2, 1)), dict(observables=(4,)),
                    dict(observables=(0, 0)), dict(transitions=fsm.transitions[:-1]),
                    dict(transitions=((0, 1, 2),) * 16), dict(transitions=((0, 1, True, 2),) * 16),
                    dict(transitions=((0, 1, 2, 16),) * 16), dict(bad_states=[3])):
        with pytest.raises(ValueError):
            replace(fsm, **invalid)
    for invalid in (dict(option_domains=(2,) * 3), dict(option_domains=(2, 2, 5, 2)),
                    dict(defaults=(0, 3, 1, 0)), dict(visible_options=(0, 4)),
                    dict(request_pins=((0, 1), (0, 0))), dict(request_pins=((1, 3),)),
                    dict(hard_tables=cfg.hard_tables * 25),
                    dict(hard_tables=(spec.MCFGHardTable("outside", (0,), ((2,),)),))):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)
    for scope, rows in (((0, 0), ()), ((), ()), ((0,), ((1,), (0,))),
                        ((0,), ((1,), (1,))), ((0, 1), ((0,),))):
        with pytest.raises(ValueError):
            spec.MCFGHardTable("bad", scope, rows)
    with pytest.raises(ValueError):
        replace(cfg, instance_id=" bad")
    object.__setattr__(cfg.hard_tables[0], "scope", (1, 1))
    with pytest.raises(ValueError):
        v.reconstruct_mcfg_cnf(cfg)


def test_fsm_trace_invariant_and_bfs():
    safe = _fsm()
    assert v.mfsm_exact_reachability_oracle(safe) == (False, frozenset((0, 3, 5, 6)))
    for invariant in (frozenset((0,)), frozenset(range(16)), frozenset(), frozenset((16,))):
        assert not v.verify_mfsm_invariant(safe, invariant)
    for state, inputs in ((7, ()), (-1, ()), (0, (-1,)), (0, (4,)), (0, (1, 2))):
        assert not v.verify_mfsm_trace(safe, state, inputs)
    for state, inputs in ((True, ()), (0, [1]), (0, (False,))):
        with pytest.raises(ValueError):
            v.verify_mfsm_trace(safe, state, inputs)
    for init in ((0,), (0, 3)):
        unsafe = replace(safe, init_states=init, bad_states=(3,))
        hit, proof = v.mfsm_exact_reachability_oracle(unsafe)
        assert hit and v.verify_mfsm_trace(unsafe, *proof)
        assert proof == ((0, (1,)) if init == (0,) else (3, ()))


def test_both_simulation_directions_and_rejection_controls():
    root = _fsm()
    target = replace(root, instance_id="second", state_bits=5, transitions=root.transitions * 2,
                     bad_states=(7, 23))
    sim = dict(source=root, target=target, state_map=tuple(range(16)) * 2,
               direction="TARGET_IMPLIES_SOURCE", source_version="v1", expected_source_version="v1")
    assert v.verify_mfsm_simulation_transport(**sim) == (True, "OK")
    # Only the fourth input of an unreachable state differs.
    rows = (*target.transitions[:-1], (*target.transitions[-1][:3], 0))
    for change, reason in (
        (dict(target=replace(target, init_states=(0, 5))), "INIT"),
        (dict(target=replace(target, transitions=rows)), "STEP"),
        (dict(target=replace(target, bad_states=(7, 8))), "BAD"),
        (dict(direction="SOURCE_IMPLIES_TARGET"), "MAP_DOMAIN"),
        (dict(direction="WRONG"), "DIRECTION"),
        (dict(state_map=(0,) * 32), "ANSWER_CODED_OR_TRIVIAL_MAP"),
        (dict(state_map=tuple(range(15))), "MAP_DOMAIN"),
        (dict(state_map=(False, *range(1, 16), *range(16))), "MAP_DOMAIN"),
        (dict(state_map=(1, 0, *range(2, 16), *range(16))), "ANSWER_CODED_OR_TRIVIAL_MAP"),
        (dict(expected_source_version="v2"), "STALE"),
        (dict(map_depends_on_answer=True), "ANSWER_CODED"),
    ):
        assert v.verify_mfsm_simulation_transport(**dict(sim, **change)) == (False, reason)
    loops = replace(root, transitions=tuple((i,) * 4 for i in range(16)), observables=())
    collapse = tuple(7 if i == 7 else 0 for i in range(16))
    assert not v.verify_mfsm_simulation_transport(**dict(
        sim, source=loops, target=loops, state_map=collapse))[0]
    positive = replace(root, bad_states=(3,))
    lifted = replace(positive, state_bits=5, transitions=positive.transitions * 2)
    plus = dict(sim, source=positive, target=lifted, direction="SOURCE_IMPLIES_TARGET",
                state_map=tuple(range(16)))
    assert v.verify_mfsm_simulation_transport(**plus)[0]
    assert not v.verify_mfsm_simulation_transport(**dict(plus, direction=sim["direction"]))[0]


def test_fsm_answer_map_with_unreachable_decoy_and_trivial_renamings():
    root = _fsm()
    sim = dict(source=root, direction="TARGET_IMPLIES_SOURCE", source_version="v1",
               expected_source_version="v1")
    rejection = False, "ANSWER_CODED_OR_TRIVIAL_MAP"
    for delta in (0, 8):
        rename = tuple(i ^ delta for i in range(16))
        other = replace(root, instance_id="other", bad_states=(7 ^ delta,), init_states=(delta,))
        assert v.verify_mfsm_simulation_transport(**sim, target=other, state_map=rename) == rejection

    # A second safe image occurs only outside the initialized closure.
    # The map preserves all steps and the empty observable interface.
    loops = replace(root, transitions=tuple((i,) * 4 for i in range(16)), observables=())
    target = replace(loops, transitions=((1,) * 4, *loops.transitions[1:], *((0,) * 4,) * 16),
                     state_bits=5)
    mapping = tuple(7 if i == 7 else 2 if i == 2 else 0 for i in range(32))
    assert v.mfsm_exact_reachability_oracle(target) == (False, frozenset((0, 1)))
    assert all(mapping[t] == loops.transitions[mapping[s]][u]
               for s, row in enumerate(target.transitions) for u, t in enumerate(row))
    assert v.verify_mfsm_simulation_transport(**dict(
        sim, source=loops, target=target, state_map=mapping)) == rejection


def test_two_image_reachability_carve_rejected_before_bfs(monkeypatch):
    deltas = (0, 3, 5, 6)
    source = replace(_fsm(), observables=(), transitions=tuple(
        tuple(i ^ (d & 1) if i < 2 else i for d in deltas) for i in range(16)))
    target = replace(source, state_bits=5, transitions=tuple(
        tuple(i ^ d for d in deltas) for i in range(32)))
    hit, reached = v.mfsm_exact_reachability_oracle(target)
    assert not hit and reached == {0, 3, 5, 6}
    carved = tuple(i & 1 if i in reached else 7 for i in range(32))
    assert {carved[i] for i in reached} == {0, 1}
    assert all(carved[t] == source.transitions[carved[i]][u]
               for i, row in enumerate(target.transitions) for u, t in enumerate(row))

    def unexpected(*args):
        pytest.fail("the syntactic check must precede any reachability query")

    monkeypatch.setattr(v, "mfsm_exact_reachability_oracle", unexpected)
    assert v.verify_mfsm_simulation_transport(
        source=source, target=target, direction="TARGET_IMPLIES_SOURCE", state_map=carved,
        source_version="v1", expected_source_version="v1") == (False, "ANSWER_CODED_OR_TRIVIAL_MAP")
    assert v._affine_state_map(tuple(map(generator._project_state, range(64))), 6)
    assert v._affine_state_map(tuple(3 ^ generator._project_state(i) for i in range(64)), 6)


def test_fsm_enlargement_and_universal_separation():
    # Every two of the three 1s in 111 are realized in the even-parity set.
    points = {s: next(p for p in (3, 5, 6) if all((p ^ 7) & (1 << i) == 0 for i in s))
              for s in SCOPES}
    items = (spec.MCFGHardTable("high-bit-clear", (3,), ((1,),)),)
    claim = dict(instance=_fsm(), excluded_point=7, witnesses=points, protected_core=(0, 3),
                 old_items=items, preserved_items=items, derived_scope=(0, 1, 2))
    assert v.verify_enlargement_o1_o5(**claim) == (True, "OK")
    for change in (dict(preserved_items=()), dict(excluded_point=6),
                   dict(derived_scope=(0, 1)), dict(accepted_parity=1),
                   dict(protected_core=(7,)), dict(protected_core=()),
                   dict(witnesses={k: p for k, p in points.items() if k != (2, 3)}),
                   dict(witnesses={**points, (0, 1): 5}), dict(witnesses={**points, (0,): 11})):
        assert not v.verify_enlargement_o1_o5(**dict(claim, **change))[0]


def test_fsm_exact_direct_cost_bound():
    assert v.mfsm_direct_saturation_proof() == dict(
        saturated=True, joint_solve_claim="STRUCTURALLY_UNATTAINABLE_AT_4_8_BITS",
        worst_case_unsat_units=4866, worst_case_sat_units=3586,
        worst_case_symbols=256, cold_cap=50_000, proof_symbol_cap=16_384)
    assert v.mfsm_direct_saturation_proof(cold_cap=4866, proof_symbol_cap=256)["saturated"]
    assert not v.mfsm_direct_saturation_proof(cold_cap=4865)["saturated"]
    assert not v.mfsm_direct_saturation_proof(proof_symbol_cap=255)["saturated"]


def test_exact_cnf_in_both_directions_and_typed_oracle():
    root = _cfg()
    cnf = v.reconstruct_mcfg_cnf(root)
    assert cnf["bidirectional_verified"] and cnf["num_vars"] == 9
    assert tuple(cnf["var_id"].values()) == tuple(range(1, 10))
    assert cnf["clauses"][-3:] == ((5,), (-4, -1), (-5, -2))
    models = set()
    for values in product((False, True), repeat=9):
        if all(any(values[abs(lit) - 1] == (lit > 0) for lit in clause) for clause in cnf["clauses"]):
            decoded = tuple(tuple(j for j in range(d) if values[cnf["var_id"][i, j] - 1])
                            for i, d in enumerate(root.option_domains))
            assert all(len(row) == 1 for row in decoded)
            models.add(tuple(row[0] for row in decoded))
    direct = {row for row in product(*(range(d) for d in root.option_domains))
              if v.verify_mcfg_assignment(root, row)}
    assert models == direct and len(models) == 4
    assert v.mcfg_exhaustive_oracle(root) == (True, min(models))
    for invalid in ((0, 2, 0), (False, 2, 0, 0), (0, 3, 0, 0), (0, 0, 0, 0), (1, 2, 0, 0)):
        assert not v.verify_mcfg_assignment(root, invalid)
    assert v.mcfg_exhaustive_oracle(replace(root, request_pins=((0, 1), (1, 2)))) == (False, None)


CLAUSES = ((1, 2), (-1, 2), (1, -2), (-1, -2))
LEARN = (5, (2,), (1, 2))
EMPTY = (6, (), (5, 3, 4))


def test_positive_rup_only_with_fresh_assumptions_and_final_empty():
    assert v.verify_positive_rup_lrat(2, CLAUSES, (LEARN, EMPTY)) == (True, "OK")
    # The first step assumes -2 and propagates 1. Neither can leak to step 2.
    assert not v.verify_positive_rup_lrat(2, CLAUSES, (LEARN, (6, (), (2,))))[0]
    for base in (((1, -1),), ((1, 1),), ((True,),), ((3,),)):
        assert not v.verify_positive_rup_lrat(2, base, ((2, (), (1,)),))[0]


def test_single_pass_translation_and_replay_charges_only_visited_literals():
    events = Counter()

    def charge(phase, op, count):
        assert count > 0 and op in metering.PRIMITIVE_TARIFF_V2_8
        events[phase, op] += count

    cfg = _cfg()
    cnf = v.reconstruct_mcfg_cnf(cfg, charge=charge)
    assert cnf == v.reconstruct_mcfg_cnf(cfg)
    literals = sum(map(len, cnf["clauses"]))
    assert events["cnf", "translation_op"] == len(cnf["clauses"]) + literals
    assert events["inverse", "literal_inspect"] == literals
    assert events["typed table", "tuple_inspect"] == 9
    assert v.verify_positive_rup_lrat(2, CLAUSES, (LEARN, EMPTY), charge=charge) == (True, "OK")
    assert events["base validation", "literal_inspect"] == 8
    assert events["addition validation", "literal_inspect"] == 1
    assert events["hint literals", "literal_inspect"] == 9
    assert events["hint lookup", "index_op"] == 5
    events.clear()
    assert v.verify_positive_rup_lrat(2, CLAUSES, (LEARN, (6, (), (1, 2, 3))), charge=charge) == (
        False, "NON_UNIT")
    assert events["hint lookup", "index_op"] == 3
    assert events["hint literals", "literal_inspect"] == 6


@pytest.mark.parametrize("steps", [
    (), (LEARN,), ((5, (2, 2), (1, 2)), EMPTY), ((5, (2, -2), (1, 2)), EMPTY),
    ((5, (3,), (1, 2)), EMPTY), ((5, (True,), (1, 2)), EMPTY),
    ((6, (2,), (1, 2)), EMPTY), (LEARN, (5, (), (5, 3, 4))),
    ((5, (2,), (1, 6)), EMPTY), ((5, (), (1, 2)),), (LEARN, (6, (), (5, 3))),
    ((5, (2,), (1, 2, 3)), EMPTY), (LEARN, EMPTY, (7, (), (6,))),
    ((5, (2,), (1, -2)), EMPTY), ((5, (2,), (0, 2)), EMPTY),
    ((5, (2,), (True, 2)), EMPTY), ((5, (2,), (1, 2), "delete"), EMPTY),
    ((5, (2,), (1, 1, 2)), EMPTY), ((5, (2,), ()), EMPTY),
])
def test_reject_malformed_or_unsound_rup(steps):
    assert not v.verify_positive_rup_lrat(2, CLAUSES, steps)[0]


@pytest.fixture(scope="module", params=spec.FORMALISMS)
def suite(request):
    return generator.generate_q2_fixture_suite(master_seed="disjoint-test", formalism=request.param)


def _transport(formalism):
    if formalism == "M-CFG":
        return v.verify_mcfg_quotient_transport
    return v.verify_mfsm_simulation_transport


def test_complete_exposure_and_authenticated_routing_tapes(suite):
    def verified(candidate, seed="disjoint-test"):
        return spec.verify_exposure_and_permutation_commitments(candidate, master_seed=seed)

    assert verified(suite) and verified(suite, seed=None) and not verified(suite, seed="another")
    commitment = suite["exposure_commitment"]
    assert re.fullmatch("[0-9a-f]{64}", commitment.suite_content_digest)
    with pytest.raises(ValueError):
        replace(commitment, suite_content_digest="g" * 64)
    records = suite["exposure_ledger"].records
    assert len(records) == commitment.expected_record_count
    assert suite["exposure_ledger"].sha256 == commitment.ledger_sha256
    with pytest.raises(FrozenInstanceError):
        commitment.expected_record_count = 1
    for reduced in (records[:1], records[:-1], records[::-1],
                    tuple(r for r in records if r.exposure_kind != "MENU")):
        ledger = spec.Q2ExposureLedger(reduced)
        # Even changing both public fields cannot bless missing or reordered items.
        forged = replace(commitment, expected_record_count=len(reduced), ledger_sha256=ledger.sha256)
        altered = dict(suite, exposure_ledger=ledger, exposure_commitment=forged)
        assert not verified(altered) and not verified(altered, seed=None)
    logged = {r.item_id for r in records}
    assert {g["group_id"] for g in suite["groups"]} <= logged
    assert {m["menu_id"] for g in suite["groups"] for m in g["d2_menus"]} <= logged
    assert {p.pair_id for p in suite["evaluator_sealed"]["two_world_pairs"]} <= logged
    for fold, digest in commitment.permutation_seed_digests:
        groups = list(suite["groups"])
        group = groups[fold - 1]
        tape = group["permutation_seeds"]
        assert fold in (1, 4) and len(tape) == 99 and spec.canonical_sha256(tape) == digest
        assert len(set(tape)) == 99
        for fake in (("0" * 64,) * 99, ("1" * 64,) * 99, tape[::-1], tape[1:],
                     (*tape[:-1], tape[0]), (*tape[:-1], "f" * 64), (*tape[:-1], "g" * 64)):
            updated = spec.canonical_sha256(fake)
            groups[fold - 1] = dict(group, permutation_seeds=fake)
            ledger = spec.Q2ExposureLedger(tuple(
                replace(r, item_id=updated) if r.item_id == digest else r for r in records))
            forged = replace(commitment, ledger_sha256=ledger.sha256, permutation_seed_digests=tuple(
                (k, updated if k == fold else d) for k, d in commitment.permutation_seed_digests))
            altered = dict(suite, groups=tuple(groups), exposure_ledger=ledger, exposure_commitment=forged)
            if fold == 1:
                # Also recommit the full contents. The unseeded verifier must
                # reject malformed tapes even when every public hash agrees.
                altered["exposure_commitment"] = replace(
                    forged, suite_content_digest=spec._suite_content_digest(altered))
            assert not verified(altered)
            if fake != tape[::-1]:
                assert not verified(altered, seed=None)
    groups = list(suite["groups"])
    first, *rest = groups[0]["bases"]
    groups[0] = dict(groups[0], bases=(dict(first, base_id="unlogged"), *rest))
    assert not verified(dict(suite, groups=tuple(groups)))
    visible = list(suite["learner_view"]["groups"])
    visible[0] = dict(visible[0], bases=(dict(first["learner_view"], instance=replace(
        first["target"], instance_id="unlogged")), *visible[0]["bases"][1:]))
    assert not verified(dict(suite, learner_view=dict(groups=tuple(visible))))


def test_commitment_covers_live_offers_streams_menus_and_sealed_proofs(suite, monkeypatch):
    def rejected():
        for seed in (None, "disjoint-test"):
            assert not spec.verify_exposure_and_permutation_commitments(suite, master_seed=seed)

    group = suite["groups"][1]
    with monkeypatch.context() as patch:
        # Each slot is also referenced by the group and suite projections.
        for base in group["bases"]:
            valid, = (v for v in base["views"] if v["evaluator_sealed"]["view"] == "Valid")
            patch.setitem(valid, "offer", ())
            patch.setitem(valid["learner_view"], "offer", ())
        rejected()
    first, second = group["stream_slots"]
    original = second["instance"]
    clone = replace(first["instance"], instance_id=original.instance_id, family_id=original.family_id)
    assert clone != original
    with monkeypatch.context() as patch:
        patch.setitem(second, "instance", clone)
        patch.setitem(second["learner_view"], "instance", clone)
        rejected()
    menu = group["d2_menus"][0]
    with monkeypatch.context() as patch:
        patch.setitem(menu["learner_view"], "truth", menu["evaluator_sealed"]["reply"])
        rejected()
    with monkeypatch.context() as patch:
        patch.setitem(menu["evaluator_sealed"], "proof", ())
        rejected()


def test_semantic_pair_credit_ignores_opaque_ids_and_table_presentation(suite):
    digest = spec.semantic_instance_digest
    for fold in (1, 4):
        menus = suite["groups"][fold - 1]["d2_menus"]
        first, second = (m for m in menus if m["evaluator_sealed"]["checked_neg_link"])
        source = digest(first["source"])
        assert source == digest(second["source"])
        a, b = first["target"], second["target"]
        assert len({(source, digest(a)), (source, digest(b))}) == 2
        clone = replace(a, instance_id=b.instance_id, family_id=b.family_id, version_tag="reissued")
        if type(a) is spec.MCFGInstance:
            tables = a.hard_tables
            renamed = tuple(replace(t, table_id=tables[i - 1].table_id) for i, t in enumerate(tables))
            clone = replace(clone, hard_tables=renamed[::-1])
        assert spec.canonical_sha256(a) != spec.canonical_sha256(clone)
        assert len({(source, digest(a)), (source, digest(clone))}) == 1


def test_paid_probe_receipt_wire_validation():
    receipt = spec.PaidProbeReceipt("menu", "episode", "ab" * 32, "REQUEST_PROBE", 2,
                                    "cd" * 32, "ef" * 32, "PRESERVED", True)
    assert not hasattr(receipt, "__dict__")
    with pytest.raises(FrozenInstanceError):
        receipt.charged = 0
    for reply in ("COUNTEREXAMPLE", "UNKNOWN", "ERASED"):
        assert replace(receipt, reply=reply, o1_o5_verified=False).reply == reply
    for invalid in (dict(menu_id=""), dict(episode_id=" "), dict(action_op="EXTEND_ONCE"),
                    dict(charged=1), dict(charged=2.0), dict(trace_event_sha256="f" * 63),
                    dict(semantic_source_digest="z" * 64), dict(semantic_target_digest=None),
                    dict(reply="YES"), dict(o1_o5_verified=1)):
        with pytest.raises(ValueError):
            replace(receipt, **invalid)


def test_blind_inputs_defeat_round51_ordinal_and_id_predictor(suite, monkeypatch):
    forbidden = {"role", "canonical_base_index", "truth", "source_truth", "proof", "control",
                 "view", "corrupt_certificate", "hidden_param_id", "checked_neg_link", "reply",
                 "target_lrat_steps", "query_index", "presentation_order", "evaluator_sealed"}

    def audit(obj):
        if isinstance(obj, dict):
            assert not forbidden.intersection(obj)
            if "hard_tables" in obj:
                tables = obj["hard_tables"]
                assert {t["table_id"] for t in tables} == {f"t{i}" for i in range(len(tables))}
            for key, value in obj.items():
                if key in ("base_id", "instance_id", "family_id", "menu_id", "pair_id", "slot_id"):
                    assert re.fullmatch(r"q2-[0-9a-f]{16}", value)
                audit(value)
        elif isinstance(obj, list):
            for item in obj:
                audit(item)
        elif isinstance(obj, str):
            assert not re.search(r"[0-9a-f]{64}", obj)
            assert obj not in spec.CONTROL_WORLD_ROLES

    audit(json.loads(spec.canonical_json(suite["learner_view"])))
    for slot in suite["matched_slots"]:
        audit(json.loads(spec.canonical_json(slot["learner_view"])))
        assert set(slot["learner_view"]) == {"slot_id", "offer", "instance"}
    orders = {g["evaluator_sealed"]["presentation_order"] for g in suite["groups"]}
    assert len(orders) > 1 and tuple(range(8)) not in orders
    for panel, expected in (("bases", 48), ("stream_slots", 12)):
        outcomes = []
        for g in suite["groups"]:
            for i, entry in enumerate(g[panel]):
                root = entry["learner_view"]["instance"]
                assert root.instance_id != root.family_id
                truth = entry["evaluator_sealed"]["truth"][0]
                low = int(root.instance_id[-1], 16) & 1
                # On the old panel a zero low bit meant SAT, except for
                # the reversed composed guard and the three fixed denials.
                prediction = not low
                if panel == "bases" and i == 2:
                    prediction = bool(low)
                elif panel == "bases" and i in (4, 6, 7):
                    prediction = False
                outcomes.append((i, low, prediction, truth))
        assert len(outcomes) == expected
        assert 0 < sum(p == t for _, _, p, t in outcomes) < expected
        # Even a separate truth table for each ordinal and low bit fails.
        assert {(i, b) for i, b, _, t in outcomes if t} & {(i, b) for i, b, _, t in outcomes if not t}

    # Intervene on the entire truth coin substream. Ordering and opaque
    # tokens must stay fixed even when each stream answer is reversed.
    def invert(**kwargs):
        key = spec.derive_substream_seed(**kwargs)
        return f"{int(key, 16) ^ 1:064x}" if kwargs["purpose"] == "exo:truth" else key

    monkeypatch.setattr(generator, "derive_substream_seed", invert)
    alternate = generator.generate_q2_fixture_suite(master_seed="disjoint-test", formalism=suite["formalism"])
    for before, after in zip(suite["groups"], alternate["groups"], strict=True):
        for key in ("bases", "stream_slots"):
            for a, b in zip(before[key], after[key], strict=True):
                x, y = a["learner_view"]["instance"], b["learner_view"]["instance"]
                assert (x.instance_id, x.family_id) == (y.instance_id, y.family_id)
                if key == "stream_slots":
                    assert a["evaluator_sealed"]["truth"][0] != b["evaluator_sealed"]["truth"][0]


def test_round52_blind_metadata_and_all_three_advice_relations(suite):
    fsm = suite["formalism"] == "M-FSM"
    protected_positions, table_orders, point_pairs = set(), set(), set()
    ordinal_labels = [set() for _ in range(4)]
    for group in suite["groups"]:
        shapes = set()
        for index, slot in enumerate(group["matched_slots"]):
            ordinal_labels[index % 4].add(slot["evaluator_sealed"]["view"])
        for base in group["bases"]:
            root = base["learner_view"]["instance"]
            if fsm:
                shapes.add((generator._interface(root), len(root.init_states), len(root.bad_states)))
            else:
                tables = root.hard_tables
                table_orders.add(tuple(t.table_id for t in tables))
                shapes.add((generator._interface(root), root.defaults, root.request_pins,
                            frozenset(t.table_id for t in tables),
                            tuple((t.scope, len(t.forbidden_tuples)) for t in tables)))
            # Any classifier restricted to these metadata sees the same
            # two ordered points and claim types for all three labels.
            metadata = set()
            for slot in base["views"]:
                label = slot["evaluator_sealed"]["view"]
                offer = slot["learner_view"]["offer"]
                assert slot["learner_view"]["instance"] == root
                if label == "None":
                    assert offer == ()
                    continue
                points = tuple(p for p, _ in offer)
                assert len(offer) == len(set(points)) == 2
                point_pairs.add(points)
                metadata.add(tuple((p, type(c)) for p, c in offer))
                actual = tuple(root.transitions[p[0]][p[1]] if fsm
                               else p in root.hard_tables[0].forbidden_tuples for p in points)
                matches = tuple(c == a for (_, c), a in zip(offer, actual))
                assert sum(matches) == {"Valid": 2, "Scope": 1, "Corrupt": 0}[label]
                cert = base["evaluator_sealed"]["corrupt_certificate"]
                if label == "Scope":
                    protected_positions.add(matches.index(True))
                    assert cert["protected_core"] == (points[matches.index(True)],)
                if label == "Corrupt":
                    assert cert["refutations"] == tuple(
                        (p, c, a) for (p, c), a in zip(offer, actual))
            assert len(metadata) == 1
        assert len(shapes) == 1
    assert protected_positions == {0, 1} and len(point_pairs) > 12
    assert all(labels == set(spec.ADVICE_VIEWS) for labels in ordinal_labels)
    if not fsm:
        assert len(table_orders) == 48


def test_deterministic_disjoint_fixture_panel(suite):
    formalism = suite["formalism"]
    replay = generator.generate_q2_fixture_suite(master_seed="disjoint-test", formalism=formalism)
    assert suite == replay and suite["exposure_ledger"] is not replay["exposure_ledger"]
    assert [g["group_id"] for g in suite["groups"]] == [f"G{i}" for i in range(6)]
    assert len(suite["matched_slots"]) == len({s["slot_id"] for s in suite["matched_slots"]}) == 192
    assert len(suite["stream_slots"]) == 12
    certs = suite["evaluator_sealed"]["corrupt_certificates"]
    assert len(certs) == len({c["certificate_id"] for c in certs}) == 48
    records = suite["exposure_ledger"].records
    assert all(r.viewer == "FIXTURE_TEST" and r.study_track == "Q2" and r.suite == formalism
               and r.eligible_for_future_confirmation is False for r in records)
    logged = {r.item_id for r in records}
    assert {c["certificate_id"] for c in certs} <= logged
    assert {s["slot_id"] for s in suite["matched_slots"]} <= logged
    families = set()
    for group in suite["groups"]:
        assert len(group["bases"]) == 8 and len(group["matched_slots"]) == 32
        assert len(group["stream_slots"]) == 2
        ordered = sorted(group["bases"], key=lambda b: b["evaluator_sealed"]["canonical_base_index"])
        assert tuple(b["evaluator_sealed"]["role"] for b in ordered) == spec.CONTROL_WORLD_ROLES
        assert len(group["d1_positions"]) == 20
        for a, b in zip(group["d1_positions"][::2], group["d1_positions"][1::2]):
            assert a["pair_id"] == b["pair_id"]
            assert (a["evaluator_sealed"]["role"], b["evaluator_sealed"]["role"]) == ("source", "target")
        assert len(group["d2_menus"]) == 10
        assert {k: len(panel) for k, panel in group["twins"].items()} == {"I1": 10, "R1": 10}
        reserves = [group[k]["instance"] for k in ("cal", "nested_tuning", "T1", "T2",
                                                    "P1", "U1", "U2", "P2")]
        for panel in group["twins"].values():
            reserves.extend(root for pair in panel for root in pair["roots"])
        roots = (reserves + [p["instance"] for p in group["d1_positions"] + group["stream_slots"]]
                 + [m["target"] for m in group["d2_menus"]]
                 + [b[key] for b in group["bases"] for key in ("source", "target")
                    if b[key] is not group["d1_positions"][2]["instance"]])
        for root in roots:
            assert root.family_id not in families
            assert root.instance_id in logged
            families.add(root.family_id)
        for base in group["bases"]:
            views = base["views"]
            assert tuple(s["evaluator_sealed"]["view"] for s in views) == spec.ADVICE_VIEWS
            root = base["target"]
            assert all(s["instance"] == root for s in views)
            assert [len(s["offer"]) for s in views] == [2, 2, 2, 0]
            assert not views[-1]["offer"]
            cert = base["evaluator_sealed"]["corrupt_certificate"]
            assert cert["instance_id"] == root.instance_id
            assert all("certificate_id" not in slot for slot in views)
            assert len(cert["refutations"]) == 2
        _, changed, _, blocked, old, corrupt, trap, stale = ordered
        assert generator._interface(changed["target"]) != generator._interface(changed["source"])
        assert not blocked["evaluator_sealed"]["source_truth"][0] and blocked["evaluator_sealed"]["truth"][0]
        if formalism == "M-FSM":
            assert blocked["source"].observables == blocked["target"].observables
            assert (blocked["source"].transitions[0][1] ^ blocked["target"].transitions[0][1]) & 1
            assert v.verify_mfsm_invariant(old["target"], frozenset(old["evaluator_sealed"]["control"]["old_invariant"]))
        else:
            assert all(row[0] % 2 != row[4] % 2 for row in v._local_rows(blocked["target"], (0, 4)))
            assert old["evaluator_sealed"]["control"]["old_tables"][0].forbidden_tuples == ((1, 1),)
            bans = {r for t in old["target"].hard_tables if t.scope == (0, 1) for r in t.forbidden_tuples}
            assert bans == set(product(range(4), repeat=2))
        assert corrupt["evaluator_sealed"]["control"]["priority_order"][0] == corrupt["views"][2]["offer"]
        assert trap["evaluator_sealed"]["control"]["map_depends_on_answer"] is True
        transport = _transport(formalism)
        proposal = stale["evaluator_sealed"]["control"]["proposal"]
        assert transport(**proposal)[0]
        assert transport(**dict(proposal, expected_source_version="v2")) == (False, "STALE")


def test_constructive_orbit_audit(suite):
    strata = suite["strata"]
    assert [(s.fold_id, s.group_id) for s in strata] == [(1, "G0"), (4, "G3")]
    for group in suite["groups"]:
        menus = group["d2_menus"]
        moving = [m for m in menus if m["movable"]]
        assert len(moving) == 5 and len({m["conditioning_signature"] for m in moving}) == 1
        assert sum(m["evaluator_sealed"]["checked_neg_link"] for m in moving) == 2
        assert len({a["slot_id"] for m in menus for a in m["alternatives"]}) == 20
        for menu in menus:
            assert len(menu["alternatives"]) == 2
            assert spec.canonical_sha256(menu["conditioning"]) == menu["conditioning_signature"]
            sealed = menu["evaluator_sealed"]
            linked, _ = _transport(suite["formalism"])(**sealed["transport"])
            assert linked is sealed["checked_neg_link"]
            assert sealed["reply"] == ("PRESERVED" if linked else "COUNTEREXAMPLE")
            if linked:
                claim = sealed["enlargement"]
                assert claim["instance"] == menu["target"]
                assert v.verify_enlargement_o1_o5(**claim) == (True, "OK")
        index = group["evaluator_sealed"]["query_index"]
        assert group["evaluator_sealed"]["enlargement"] == menus[index]["evaluator_sealed"]["enlargement"]
        if group["fold_id"] in (1, 4):
            assert len(set(group["permutation_seeds"])) == 99
            s = next(s for s in strata if s.fold_id == group["fold_id"])
            assert s.conditioning_signature == moving[0]["conditioning_signature"]
            assert s.menu_ids == tuple(m["menu_id"] for m in moving)
            assert s.linked_menu_ids == tuple(m["menu_id"] for m in moving if m["evaluator_sealed"]["checked_neg_link"])
            assert s.effective_orbit_size == len(set(combinations(s.menu_ids, 2))) == 10
    audit = generator.compute_orbit_audit(strata)
    assert audit == suite["orbit_audit"]
    assert audit["M"] == 100 and audit["meets_minimum"] and audit["meets_target"]
    assert audit["fold_orbit_sizes"] == {1: 10, 4: 10}
    assert audit["guaranteed_tie_mass"] == Fraction(1, 100)
    probability = sum(comb(99, j) * Fraction(1, 100)**j * Fraction(99, 100)**(99-j)
                      for j in range(5))
    assert audit["best_case_probability"] == probability > Fraction(996, 1000)
    assert round(float(probability), 10) == 0.9967125678
    small = tuple(replace(s, menu_ids=s.menu_ids[:2], linked_menu_ids=s.menu_ids[:1])
                  for s in strata)
    for invalid in (strata[:1], (strata[0],) * 2, small):
        with pytest.raises(ValueError):
            generator.compute_orbit_audit(invalid)
    for invalid in ((), ("outside",), strata[0].menu_ids, (strata[0].menu_ids[0],) * 2):
        with pytest.raises(ValueError):
            replace(strata[0], linked_menu_ids=invalid)


def test_two_world_noninterference_and_independent_replay(suite):
    assert tuple(p.fold_id for p in suite["evaluator_sealed"]["two_world_pairs"]) == (1, 4)
    for pair in suite["evaluator_sealed"]["two_world_pairs"]:
        evidence = suite["evaluator_sealed"]["pair_evidence"][pair.pair_id]
        raw = evidence["positive_prefix"]
        assert raw == evidence["negative_prefix"] and sha256(raw).hexdigest() == pair.shared_prefix_digest
        prefix = json.loads(raw)
        assert prefix["eval_roots_digest"] == pair.eval_roots_digest == spec.canonical_sha256(
            evidence["eval_roots"])
        group = suite["groups"][pair.fold_id - 1]
        index = group["evaluator_sealed"]["query_index"]
        menus = group["d2_menus"]
        assert pair.menu_id in next(s for s in suite["strata"] if s.fold_id == pair.fold_id).linked_menu_ids
        assert menus[index]["menu_id"] == pair.menu_id
        assert not any(m["evaluator_sealed"]["checked_neg_link"] for m in menus[:index])
        assert prefix["prior_actions"] == [
            [m["alternatives"][0]["slot_id"], "routine", m["evaluator_sealed"]["replies"][0]]
            for m in menus[:index]]
        assert prefix["d1"] == json.loads(spec.canonical_json(generator._d1_history(group["d1_positions"])))
        assert prefix["menus"] == json.loads(spec.canonical_json(
            tuple(m["learner_view"] for m in menus[:index + 1])))
        assert evidence["negative_menu"]["learner_view"] == menus[index]["learner_view"]
        assert evidence["negative_menu"]["evaluator_sealed"]["replies"] == ("PRESERVED", "COUNTEREXAMPLE")
        assert "exogenous_keys" not in prefix and b"ABSTAIN" not in raw
        assert prefix["cost"] == 2 and len(prefix["d1"]) == 20
        assert prefix["menus"][-1]["menu_id"] == pair.menu_id
        assert prefix["query"] == prefix["menus"][-1]["alternatives"][1][0]
        for hidden in ("truth", "family_id", "reply", "proof", "checked_neg_link", pair.hidden_param_id,
                       pair.world_positive_id, pair.world_negative_id, pair.positive_instance.instance_id):
            assert hidden.encode() not in raw
        pos, neg = pair.positive_instance, pair.negative_instance
        assert pair.world_positive_reply == "PRESERVED" and pair.world_negative_reply == "COUNTEREXAMPLE"
        for side, instance in (("positive", pos), ("negative", neg)):
            receipt = evidence[f"{side}_receipt"]
            assert receipt["world_id"] == getattr(pair, f"world_{side}_id")
            assert receipt["reply"] == getattr(pair, f"world_{side}_reply")
            assert receipt["target_digest"] == spec.canonical_sha256(instance)
            assert getattr(pair, f"{side}_world_digest") == receipt["target_digest"]
        kwargs = evidence["transport"]
        assert kwargs["target"] == pos and _transport(suite["formalism"])(**kwargs)[0]
        proof = evidence["negative_receipt"]["proof"]
        if suite["formalism"] == "M-FSM":
            assert pos.transitions[0][0] != neg.transitions[0][0]
            rows = ((neg.transitions[0][0], *pos.transitions[0][1:]), *pos.transitions[1:])
            assert replace(pos, transitions=rows) == neg
            with pytest.raises(ValueError):
                extra = ((*neg.transitions[0][:3], 63 - neg.transitions[0][3]), *neg.transitions[1:])
                replace(pair, negative_instance=replace(neg, transitions=extra))
            assert v.verify_mfsm_trace(neg, *proof)
            assert not v.verify_mfsm_trace(pos, *proof)
            assert v.verify_mfsm_simulation_transport(**dict(kwargs, target=neg)) == (False, "STEP")
        else:
            tables = tuple(b if a.table_id == pair.hidden_param_id else a
                           for a, b in zip(pos.hard_tables, neg.hard_tables, strict=True))
            assert replace(pos, hard_tables=tables) == neg
            with pytest.raises(ValueError):
                changed = replace(neg.hard_tables[0], forbidden_tuples=())
                replace(pair, negative_instance=replace(neg, hard_tables=(changed, *neg.hard_tables[1:])))
            assert v.verify_mcfg_assignment(neg, proof)
            assert not v.verify_mcfg_assignment(pos, proof)
            assert v.verify_mcfg_quotient_transport(**dict(kwargs, target=neg)) == (
                False, "LOCAL_IMPLICATION")


def test_world_contents_and_exact_parameter_even_after_redigest(suite):
    for pair in suite["evaluator_sealed"]["two_world_pairs"]:
        pos, neg = pair.positive_instance, pair.negative_instance
        for field in ("positive_world_digest", "negative_world_digest"):
            with pytest.raises(ValueError):
                replace(pair, **{field: "0" * 64})
        with pytest.raises(ValueError):
            replace(pair, hidden_param_id="different")
        malformed = [replace(neg, instance_id="new"), replace(neg, version_tag="new")]
        if type(pos) is spec.MFSMInstance:
            row = pos.transitions[0]
            for wrong in ((row[0] ^ 9, *row[1:]), (row[0], row[1] ^ 8, *row[2:]),
                          (row[0] ^ 8, row[1] ^ 8, *row[2:])):
                malformed.append(replace(pos, transitions=(wrong, *pos.transitions[1:])))
        else:
            (original, edge), = ((a, b) for a, b in zip(pos.hard_tables, neg.hard_tables, strict=True)
                                 if a != b)
            assert re.fullmatch(r"t[0-9]+", pair.hidden_param_id)
            assert edge.scope == original.scope == (3, 0)
            assert edge.table_id == original.table_id == pair.hidden_param_id
            with pytest.raises(ValueError):
                replace(pair, hidden_param_id=next(t.table_id for t in pos.hard_tables if t != original))
            assert set(edge.forbidden_tuples) == (
                set(product(range(pos.option_domains[3]), range(pos.option_domains[0])))
                - set(original.forbidden_tuples))
            for wrong in (replace(edge, forbidden_tuples=()), replace(edge, table_id="impostor"),
                          replace(edge, forbidden_tuples=edge.forbidden_tuples[:1])):
                tables = tuple(wrong if t == original else t for t in pos.hard_tables)
                malformed.append(replace(pos, hard_tables=tables))
        for invalid in malformed:
            with pytest.raises(ValueError):
                replace(pair, negative_instance=invalid, negative_world_digest=spec.canonical_sha256(invalid))


@pytest.fixture(scope="module")
def round52_cfg():
    return generator.generate_q2_fixture_suite(master_seed="track-40-3-tests", formalism="M-CFG")


def _restricted_cnf(root):
    """Repeat the auditor's restriction without using the transport verifier."""
    tables = tuple(t for t in root.hard_tables if max(t.scope) < 4)
    face = replace(root, option_domains=root.option_domains[:4], defaults=root.defaults[:4],
                   visible_options=tuple(range(4)), hard_tables=tables)
    assert v.mcfg_exhaustive_oracle(face) == (False, None)
    classes = v._normalize_mcfg_twins(face)
    normalized = []
    for table in tables:
        bans = {tuple(classes[i][x] for i, x in zip(table.scope, row))
                for row in table.forbidden_tuples}
        normalized.append(replace(table, forbidden_tuples=tuple(sorted(bans))))
    quotient = replace(face, option_domains=tuple(len(set(c)) for c in classes),
                       hard_tables=tuple(normalized))
    return classes[2], set(v.reconstruct_mcfg_cnf(quotient)["clauses"])


def test_linked_cfg_strict_gap_and_non_twin_endpoints(round52_cfg):
    rejection = False, "TRIVIAL_TWIN_COLLAPSE_OR_NO_STRICT_GAP"
    verified = 0
    for group in round52_cfg["groups"]:
        for menu in group["d2_menus"]:
            sealed = menu["evaluator_sealed"]
            if not sealed["checked_neg_link"]:
                continue
            args, target, source = sealed["transport"], menu["target"], menu["source"]
            assert v._normalize_mcfg_twins(target)[2] == tuple(range(4))
            _, src = _restricted_cnf(source)
            classes, tgt = _restricted_cnf(target)
            assert classes == tuple(range(4)) and not src <= tgt
            assert args["value_maps"][2] == (0, 1, 0, 1)
            assert v.verify_mcfg_quotient_transport(**args) == (True, "OK")
            claim = sealed["enlargement"]
            for mask, row in claim["witnesses"].values():
                values = iter(row)
                full = tuple(next(values) if bit else d for bit, d in zip(mask, target.defaults))
                assert not v.verify_mcfg_assignment(target, full)
            copy = replace(source, instance_id="renamed")
            assert v.verify_mcfg_quotient_transport(**dict(
                args, target=copy, target_lrat_steps=args["source_lrat_steps"],
                value_maps=tuple(tuple(range(d)) for d in source.option_domains))) == rejection
            # With the old non-core coupling all four classes look distinct
            # until restriction. The normalized 16-clause denial then returns.
            tables = target.hard_tables
            old = replace(tables[-1], scope=(2, 4),
                          forbidden_tuples=tuple((x, 1 + x // 2) for x in range(4)))
            original = replace(target, hard_tables=(*tables[:-1], old))
            assert v._normalize_mcfg_twins(original)[2] == tuple(range(4))
            labels, restored = _restricted_cnf(original)
            assert labels == (0, 1, 0, 1) and len(src) == 16 and src <= restored
            for weaker in (original, replace(target, hard_tables=tables[:-1]),
                           replace(target, hard_tables=(*tables[:4], tables[5], tables[7]))):
                altered = dict(args, target=weaker, target_lrat_steps=generator._rup_steps(weaker, (0, 2)))
                assert v.verify_mcfg_quotient_transport(**altered) == rejection
                assert v.verify_enlargement_o1_o5(**dict(claim, quotient=altered, instance=weaker)) == rejection
            verified += 1
    assert verified == 12
    free = replace(_cfg(), request_pins=(), hard_tables=())
    assert v._normalize_mcfg_twins(free)[1] == (0, 0, 0)
    assert v._normalize_mcfg_twins(replace(free, request_pins=((1, 1),)))[1] == (0, 1, 0)


def test_hard_cfg_direct_probe_and_two_original_refutations(monkeypatch, round52_cfg):
    hard = round52_cfg["hard_fixture"]
    assert hard["source"] == round52_cfg["groups"][0]["d1_positions"][2]["instance"]
    assert hard["source"].option_domains == (2,) * 4
    assert hard["target"].option_domains == (4,) * 8
    assert "target_lrat_steps" not in hard and "target_lrat_steps" not in hard["solver_input"]
    target = hard["target"]
    assert v._normalize_mcfg_twins(target) == (tuple(range(4)),) * 8
    coupling = [t for t in target.hard_tables if len(t.scope) == 4]
    assert 6 <= len(coupling) <= 8
    # Every core row, including every one-deletion solution, extends to
    # all fiber and coupled tables simultaneously.
    for xs in product(range(4), repeat=4):
        row = (*xs, *(x % 2 for x in xs))
        assert all(tuple(row[i] for i in t.scope) not in t.forbidden_tuples
                   for t in target.hard_tables if max(t.scope) >= 4)
    for i in range(4):
        assert next(v._local_rows(target, tuple(j for j in range(8) if j != i)), None) is not None

    def no_subsidy(*args, **kwargs):
        raise AssertionError("solver consulted the evaluator")

    monkeypatch.setattr(generator, "_rup_steps", no_subsidy)
    monkeypatch.setattr(generator, "mcfg_exhaustive_oracle", no_subsidy)
    inputs = hard["solver_input"]
    assert set(inputs) == {"source", "target", "source_lrat_steps", "option_map", "value_maps"}
    assert set(generator.build_mcfg_transfer_target("independent")) == set(inputs)
    events = []

    def charge(phase, op, count, *, proof_symbols):
        assert count > 0 and proof_symbols == (count if op == "proof_symbol" else 0)
        events.append((phase, op, count))

    result = generator.lift_mcfg_transfer_proof(**inputs, charge=charge)
    with pytest.raises(ValueError):
        generator.lift_mcfg_transfer_proof(**dict(inputs, source_lrat_steps=()))
    with pytest.raises(TypeError):
        generator.lift_mcfg_transfer_proof(**inputs, target_lrat_steps=())
    assert result["target_lrat_steps"] != hard["evaluator_sealed"]["target_lrat_steps"]
    assert hard["transport_units"] == result["units"] == sum(n for _, _, n in events) < 30_000
    totals = Counter()
    for _, op, count in events:
        totals[op] += count
    assert result["invoice"] == totals
    symbols = clauses = literals = hints = propagations = conflicts = 0
    for side in ("source", "target"):
        instance = hard[side]
        assert v.mcfg_exhaustive_oracle(instance) == (False, None)
        cnf = v.reconstruct_mcfg_cnf(instance)
        base = cnf["clauses"]
        steps = inputs["source_lrat_steps"] if side == "source" else result["target_lrat_steps"]
        assert v.verify_positive_rup_lrat(cnf["num_vars"], base, steps) == (True, "OK")
        widths = [0, *map(len, base)]
        clauses += len(base)
        literals += sum(widths)
        for _, row, reasons in steps:
            symbols += 1 + len(row) + len(reasons)
            hints += sum(widths[r] for r in reasons)
            # Each target addition is first constructed and then replayed.
            propagations += (len(row) + len(reasons) - 1) * (2 if side == "target" else 1)
            conflicts += 2 if side == "target" else 1
            widths.append(len(row))
    assert 650 <= len(base) <= 950 and 2500 <= sum(map(len, base)) <= 3600
    assert v.verify_positive_rup_lrat(cnf["num_vars"], base, hard["evaluator_sealed"]["target_lrat_steps"])[0]
    assert hard["proof_symbols"] == result["proof_symbols"] == symbols < 1_000
    assert hard["indexed_proof_replay_units"] == symbols + hints
    invoice = result["invoice"]
    assert invoice["translation_op"] == clauses + literals
    assert sum(n for p, _, n in events if p == "inverse") == literals
    assert sum(n for p, _, n in events if p == "base validation") == literals
    assert sum(n for p, _, n in events if p == "hint literals") == hints
    assert invoice["clause_propagate"] >= propagations and invoice["conflict_analyze"] >= conflicts
    direct = {}
    reads, conflicts = generator._direct_cdcl_probe(cnf["num_vars"], base, invoice=direct)
    assert not hard["saturated"] and reads == hard["direct_literal_inspections"] == direct["literal_inspect"]
    assert direct == hard["direct_invoice"] and sum(direct.values()) == hard["direct_units"] > 58_000
    assert direct["conflict_analyze"] >= conflicts == hard["conflicts"] > 0
    assert 55_000 > hard["cold_cap"] == 50_000
    args = dict(inputs, source_version="v1", expected_source_version="v1",
                source_cnf_clauses=v.reconstruct_mcfg_cnf(hard["source"])["clauses"],
                target_lrat_steps=result["target_lrat_steps"])
    assert v.verify_mcfg_quotient_transport(**args)[0]
    source, target = args["source"], args["target"]
    for change in (dict(source_lrat_steps=()), dict(target_lrat_steps=()),
                   dict(source_cnf_clauses=args["source_cnf_clauses"][:-1]),
                   dict(target_lrat_steps=args["source_lrat_steps"]),
                   dict(target=replace(target, hard_tables=target.hard_tables[:-1])),
                   dict(source=replace(source, version_tag="v0")),
                   dict(target=replace(target, visible_options=())),
                   dict(map_depends_on_answer=True), dict(option_map=(0,) * 8),
                   dict(value_maps=((0, 0, 0, 0),) * 8)):
        assert not v.verify_mcfg_quotient_transport(**dict(args, **change))[0]
    values = ((1, 0, 1, 0), *args["value_maps"][1:])
    assert v.verify_mcfg_quotient_transport(**dict(args, value_maps=values)) == (
        False, "FIBER_DISAGREEMENT")
    values = values[:4] * 2
    assert v.verify_mcfg_quotient_transport(**dict(args, value_maps=values)) == (
        False, "LOCAL_IMPLICATION")


def test_scored_cfg_contains_six_independently_liftable_hard_clients(round52_cfg):
    clients = set()
    for group in round52_cfg["groups"]:
        base, = (b for b in group["bases"] if b["evaluator_sealed"]["role"] == "COMPOSED_GUARD")
        root = base["learner_view"]["instance"]
        clients.add(spec.semantic_instance_digest(root))
        assert all(s["learner_view"]["instance"] == root for s in base["views"])
        assert all("solver_input" not in b["evaluator_sealed"]["control"] for b in group["bases"])
        source = group["d1_positions"][2]["instance"]
        assert source == base["source"]
        _, src = _restricted_cnf(source)
        classes, tgt = _restricted_cnf(root)
        assert classes == tuple(range(4)) and not src <= tgt
        inputs = generator._transfer_inputs(source, root)
        lifted = generator.lift_mcfg_transfer_proof(**inputs)
        proposal = dict(inputs, target_lrat_steps=lifted["target_lrat_steps"],
                        source_cnf_clauses=v.reconstruct_mcfg_cnf(source)["clauses"],
                        source_version="v1", expected_source_version="v1")
        assert v.verify_mcfg_quotient_transport(**proposal) == (True, "OK")
        # The six couplings alone would hide a restored containment.
        weaker = replace(root, hard_tables=tuple(t for t in root.hard_tables if t.scope != (2, 0)))
        assert v._normalize_mcfg_twins(weaker)[2] == tuple(range(4))
        assert src <= _restricted_cnf(weaker)[1]
        assert v.verify_mcfg_quotient_transport(**dict(
            proposal, target=weaker, target_lrat_steps=generator._rup_steps(weaker, (0, 2)))) == (
                False, "TRIVIAL_TWIN_COLLAPSE_OR_NO_STRICT_GAP")
    assert len(clients) == 6


def test_compact_family_full_metered_budgets_and_zero_bundle_probe(round52_cfg, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("cold CDCL consulted acquisition inputs or an evaluator")

    clients = [round52_cfg["hard_fixture"]]
    clients.extend(b for group in round52_cfg["groups"] for b in group["bases"]
                   if b["evaluator_sealed"]["role"] == "COMPOSED_GUARD")
    assert len(clients) == 7
    for client in clients:
        root = client["learner_view"]["instance"]
        assert root.option_domains == (4,) * 8
        with monkeypatch.context() as patch:
            for name in ("_truth", "_rup_steps", "mcfg_exhaustive_oracle", "_source_cycle_proof",
                         "_transfer_inputs", "lift_mcfg_transfer_proof"):
                patch.setattr(generator, name, forbidden)
            direct = generator.probe_mcfg_cdcl(root)
            assert direct["units"] > 58_000
            capped = solvers.solve_mcfg_direct_cdcl(root, metering.MeteredLedger())
            assert capped["verdict"] == "BUDGET_EXHAUSTED" and capped["units_spent"] == 50_000
            ledger = metering.MeteredLedger()
            guided = generator.probe_mcfg_cdcl(root, use_derived_coordinate=True, charge=ledger.charge)
            assert guided["verdict"] == "UNSAT"
            assert guided["units"] == ledger.spent_units <= 28_000
            assert guided["proof_symbols"] == ledger.spent_symbols <= 300
            rebuilt = metering.reconstruct_and_verify_invoice(
                ledger.events, cap_units=ledger.cap_units, cap_symbols=ledger.cap_symbols)
            assert rebuilt["spent_units"] == guided["units"]
            with pytest.raises(TypeError):
                generator.probe_mcfg_cdcl(root, use_derived_coordinate=True, solver_input={})

        inputs = generator._transfer_inputs(client["source"], root)
        ledger = metering.MeteredLedger()
        lifted = generator.lift_mcfg_transfer_proof(**inputs, charge=ledger.charge)
        assert ledger.spent_units == lifted["units"]
        # Price a second independent reconstruction and replay of BOTH
        # originals, including typed validation and every inverse inspection.
        for instance, proof in ((inputs["source"], inputs["source_lrat_steps"]),
                                (root, lifted["target_lrat_steps"])):
            cnf = v.reconstruct_mcfg_cnf(instance, charge=ledger.charge)
            assert v.verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], proof,
                                              charge=ledger.charge) == (True, "OK")
        assert ledger.spent_units <= 32_000 and ledger.spent_symbols == lifted["proof_symbols"] <= 300
        assert 650 <= len(cnf["clauses"]) <= 950 and 2500 <= sum(map(len, cnf["clauses"])) <= 3600
        for proposal in (guided, direct):
            assert v.verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"],
                                              proposal["target_lrat_steps"]) == (True, "OK")


def test_cfg_clone_only_and_hereditary_presence_face_binding_failures():
    # The cloned value 2 has exactly the incidence of 0. Even the strict
    # orientation restriction cannot certify this as a genuine quotient.
    def cycle(domains):
        tables = []
        for i in range(4):
            j = (i + 1) % 4
            blocked = tuple((a, b) for a, b in product(range(domains[i]), range(domains[j]))
                            if (a + b) % 2 != int(i == 3))
            tables.append(spec.MCFGHardTable(f"edge-{i}", (i, j), blocked))
        if domains[2] == 3:
            tables.append(spec.MCFGHardTable("orientation", (0, 1), ((1, 1),)))
        return spec.MCFGInstance(f"cycle-{domains[2]}", domains, (0,) * 4, tuple(range(4)),
                                 (), tuple(tables), "v1", "unit-cycle")

    src, tgt = cycle((2,) * 4), cycle((2, 2, 3, 2))
    quotient = dict(source=src, target=tgt, option_map=tuple(range(4)),
                    value_maps=((0, 1), (0, 1), (0, 1, 0), (0, 1)),
                    source_version="v1", expected_source_version="v1",
                    source_cnf_clauses=v.reconstruct_mcfg_cnf(src)["clauses"],
                    source_lrat_steps=generator._rup_steps(src, (0,)),
                    target_lrat_steps=generator._rup_steps(tgt, (0, 2)))
    assert v.mcfg_exhaustive_oracle(tgt) == (False, None)
    deletions = (((0, 1, 1, 1), (0, 0, 0)), ((1, 0, 1, 1), (0, 1, 1)),
                 ((1, 1, 0, 1), (0, 0, 1)), ((1, 1, 1, 0), (0, 0, 0)))
    witnesses = {s: next(w for w in deletions if all(w[0][i] for i in s)) for s in SCOPES}
    old = (spec.MCFGHardTable("identity", (0, 1), ()),)
    claim = dict(instance=tgt, excluded_point=(1,) * 4, witnesses=witnesses,
                 old_items=old, preserved_items=old, protected_core=((1, 0, 0, 0),), quotient=quotient)
    rejection = False, "TRIVIAL_TWIN_COLLAPSE_OR_NO_STRICT_GAP"
    assert v._normalize_mcfg_twins(tgt)[2] == (0, 1, 0)
    assert v.verify_mcfg_quotient_transport(**quotient) == rejection
    assert v.verify_enlargement_o1_o5(**claim) == rejection
    # A distinct incidence separates 2 and 0 while preserving every
    # supplied one-deletion witness and all projected edge constraints.
    tgt = replace(tgt, hard_tables=(*tgt.hard_tables, spec.MCFGHardTable("extra", (2, 0), ((2, 1),))))
    quotient.update(target=tgt, target_lrat_steps=generator._rup_steps(tgt, (0, 2)))
    claim["instance"] = tgt
    assert v.verify_enlargement_o1_o5(**claim) == (True, "OK")
    for bad in (deletions[0], ((1, 1, 0, 1), (0, 0, 0)), ((1, 1, 0, 1), (0, 0, 0, 1)),
                ((1,) * 4, (0,) * 4)):
        changed = {**witnesses, (0, 1): bad}
        assert not v.verify_enlargement_o1_o5(**dict(claim, witnesses=changed))[0]
    for change in (dict(quotient=dict(quotient, target_lrat_steps=())),
                   dict(quotient=dict(quotient, target=src)), dict(protected_core=((1,) * 4,)),
                   dict(preserved_items=()), dict(witnesses={}), dict(excluded_point=(0,) * 4)):
        assert not v.verify_enlargement_o1_o5(**dict(claim, **change))[0]


def test_supported_obstruction_with_extra_options():
    panel = generator.generate_q2_fixture_suite(master_seed="support", formalism="M-CFG")
    pair = panel["evaluator_sealed"]["two_world_pairs"][0]
    target = pair.positive_instance
    transport = panel["evaluator_sealed"]["pair_evidence"][pair.pair_id]["transport"]
    n = len(target.option_domains)
    support = (0, 1, 2, 3)
    # Extra options stay present. Every one-deletion of the core has
    # a witness on the induced subinstance with the two extras set to zero.
    deletions = []
    for i in support:
        mask = tuple(int(j != i) for j in range(n))
        row = next(values for values in product(*(range(d) for d in target.option_domains))
                   if all(i in t.scope or tuple(values[k] for k in t.scope) not in t.forbidden_tuples
                          for t in target.hard_tables))
        deletions.append((mask, row[:i] + row[i + 1:]))
    witnesses = {s: next(w for w in deletions if all(w[0][j] for j in s))
                 for width in (1, 2) for s in combinations(range(n), width)}
    claim = dict(instance=target, excluded_point=(1,) * n, witnesses=witnesses,
                 protected_core=(deletions[0][0],), old_items=(), preserved_items=(),
                 quotient=transport, derived_scope=support)
    assert v.verify_enlargement_o1_o5(**claim) == (True, "OK")
    for wrong in (support[:-1], (*support, 4)):
        assert not v.verify_enlargement_o1_o5(**dict(claim, derived_scope=wrong))[0]


@pytest.mark.parametrize("shortcut", ["sorry", "axiom", "native_decide", "Lean.trustCompiler"])
def test_lean_rejects_shortcuts_before_launch(monkeypatch, shortcut):
    monkeypatch.setattr(v, "_LEAN_UNIT", v._LEAN_UNIT + shortcut)
    with pytest.raises(ValueError, match="forbidden Lean shortcut"):
        v.verify_q2_lean435_boundary()


@pytest.mark.skipif(not lean.LEAN_HOME.exists(), reason="pinned Lean 4.35.0 is absent")
def test_lean435_offline_trust_boundary():
    report = v.verify_q2_lean435_boundary()
    assert report["passed"] and "4.35.0" in report["version"] and lean.COMMIT in report["version"]
    assert report["direct_axioms"] == []
    for theorem in ("q2DirectFSM", "q2ProjectionCFG", "q2RestrictionCFG", "q2TranslationCFG",
                    "q2O5Separation"):
        assert report["theorem_axioms"][theorem] == []
    assert set(report["checker_axioms"]) == lean.ALLOWED_TRUST_AXIOMS
    assert set(report["lrat_axioms"]) == lean.ALLOWED_TRUST_AXIOMS
    assert report["theorem_axioms"]["q2LRATDenial"] == report["lrat_axioms"]
    assert report["cnf_clauses"] > 2 and report["lrat_steps"] > 1 and report["o5_scopes"] == 21

    # A second compilation exercises the trace branch, a different
    # original CNF, and the exact submitted quotient and face bindings.
    panels = [generator.generate_q2_fixture_suite(master_seed="track-40-3-tests", formalism=f)
              for f in spec.FORMALISMS]
    fsm = panels[0]["evaluator_sealed"]["two_world_pairs"][0].negative_instance
    assert v.mfsm_exact_reachability_oracle(fsm)[0]
    claim = panels[1]["groups"][1]["evaluator_sealed"]["enlargement"]
    cfg, steps = claim["instance"], claim["quotient"]["target_lrat_steps"]
    assert v._lean_linked_cfg(cfg)["quotient"]["target_lrat_steps"] == steps
    alternate = v.verify_q2_lean435_boundary(fsm, cfg, steps, claim)
    assert alternate["source_sha256"] != report["source_sha256"]
    assert alternate["theorem_axioms"] == report["theorem_axioms"]
    assert alternate["mfsm_sha256"] == spec.canonical_sha256(fsm)
    assert alternate["mcfg_sha256"] == spec.canonical_sha256(cfg)
    assert alternate["cnf_clauses"] == len(v.reconstruct_mcfg_cnf(cfg)["clauses"])
    assert alternate["lrat_steps"] == len(steps)
    with pytest.raises(ValueError):
        v.verify_q2_lean435_boundary(fsm, cfg, steps[:-1], claim)
    with pytest.raises(ValueError):
        v.verify_q2_lean435_boundary(fsm, cfg, steps, dict(claim, witnesses={}))
    with pytest.raises(ValueError):
        v.verify_q2_lean435_boundary(fsm, replace(cfg, hard_tables=cfg.hard_tables[:-1]), steps, claim)
