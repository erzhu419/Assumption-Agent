"""Turn 20 offline boundaries. All constructed roots belong to disjoint fixtures."""

import ast
import json
import re
import sys
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path

import pytest

from hegel_dual.adapters import lean435_verifier as lean
from hegel_dual.q2 import generator, spec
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
                    assert node.level == 1 and node.module in ("spec", "verifiers")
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
        generator.generate_q2_fixture_suite(master_seed="", formalism="", namespace=namespace)


def test_substreams_use_utf8_lengths_and_distinct_purposes():
    seed = spec.derive_substream_seed(**SEED)
    framed = "7:fixture|18:hegel_dual.q2.v2_8|5:M-FSM|2:ab|1:c|2:D2|1:0|9:exo:world|10:fixture-π"
    assert seed == sha256(framed.encode()).hexdigest()
    for change in (dict(group="a", family="bc"), dict(purpose="policy:world"),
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
    target = replace(root, instance_id="second")
    sim = dict(source=root, target=target, state_map=tuple(range(16)),
               direction="TARGET_IMPLIES_SOURCE", source_version="v1", expected_source_version="v1")
    assert v.verify_mfsm_simulation_transport(**sim) == (True, "OK")
    # Only the fourth input of an unreachable state differs.
    rows = (*root.transitions[:-1], (*root.transitions[-1][:3], 0))
    for change, reason in (
        (dict(target=replace(target, init_states=(0, 5))), "INIT"),
        (dict(target=replace(target, transitions=rows)), "STEP"),
        (dict(target=replace(target, bad_states=(7, 8))), "BAD"),
        (dict(direction="SOURCE_IMPLIES_TARGET"), "SOURCE_NO_WITNESS"),
        (dict(direction="WRONG"), "DIRECTION"), (dict(state_map=(0,) * 16), "VACUOUS_MAP"),
        (dict(state_map=tuple(range(15))), "MAP_DOMAIN"),
        (dict(state_map=(False, *range(1, 16))), "MAP_DOMAIN"),
        (dict(state_map=(1, 0, *range(2, 16))), "OBSERVABLE"),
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
    plus = dict(sim, source=positive, target=lifted, direction="SOURCE_IMPLIES_TARGET")
    assert v.verify_mfsm_simulation_transport(**plus)[0]
    assert not v.verify_mfsm_simulation_transport(**dict(plus, direction=sim["direction"]))[0]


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


def test_deterministic_disjoint_fixture_panel(suite):
    formalism = suite["formalism"]
    replay = generator.generate_q2_fixture_suite(master_seed="disjoint-test", formalism=formalism)
    assert suite == replay and suite["exposure_ledger"] is not replay["exposure_ledger"]
    assert [g["group_id"] for g in suite["groups"]] == [f"G{i}" for i in range(6)]
    assert len(suite["matched_slots"]) == len({s["slot_id"] for s in suite["matched_slots"]}) == 192
    assert len(suite["stream_slots"]) == 12
    certs = suite["corrupt_certificates"]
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
        assert tuple(b["role"] for b in group["bases"]) == spec.CONTROL_WORLD_ROLES
        assert len(group["d1_positions"]) == 20
        assert [(p["pair_id"], p["role"]) for p in group["d1_positions"]] == list(
            product(range(1, 11), ("source", "target")))
        assert len(group["d2_menus"]) == 10
        assert {k: len(panel) for k, panel in group["twins"].items()} == {"I1": 10, "R1": 10}
        reserves = [group[k]["instance"] for k in ("cal", "nested_tuning", "T1", "T2",
                                                    "P1", "U1", "U2", "P2")]
        for panel in group["twins"].values():
            reserves.extend(root for pair in panel for root in pair["roots"])
        roots = (reserves + [p["instance"] for p in group["d1_positions"] + group["stream_slots"]]
                 + [m["target"] for m in group["d2_menus"]]
                 + [b[key] for b in group["bases"] for key in ("source", "target")])
        for root in roots:
            assert root.family_id not in families
            assert root.instance_id in logged
            families.add(root.family_id)
        for base in group["bases"]:
            views = base["views"]
            assert tuple(s["view"] for s in views) == spec.ADVICE_VIEWS
            root = base["target"]
            assert all(s["instance"] == root for s in views)
            assert views[1]["offer"] == views[0]["offer"] + views[2]["offer"]
            assert not views[-1]["offer"]
            cert = base["corrupt_certificate"]
            assert cert["instance_id"] == root.instance_id
            assert all("certificate_id" not in slot for slot in views)
            pt = cert["point"]
            actual = (root.transitions[pt[0]][pt[1]] if formalism == "M-FSM"
                      else pt in root.hard_tables[0].forbidden_tuples)
            assert actual == cert["actual"] != cert["claimed"]
        _, _, _, blocked, old, corrupt, trap, stale = group["bases"]
        if formalism == "M-FSM":
            assert not set(blocked["source"].observables).intersection(blocked["target"].observables)
            assert v.verify_mfsm_invariant(old["target"], frozenset(old["control"]["old_invariant"]))
        else:
            assert not blocked["target"].visible_options
            assert old["control"]["old_tables"][0].forbidden_tuples == ((1, 1),)
            bans = {r for t in old["target"].hard_tables if t.scope == (0, 1) for r in t.forbidden_tuples}
            assert bans == set(product(range(2), repeat=2))
        assert corrupt["control"]["priority_order"][0] == corrupt["views"][2]["offer"]
        assert trap["control"]["map_depends_on_answer"] is True
        transport = _transport(formalism)
        proposal = stale["control"]["proposal"]
        assert transport(**proposal)[0]
        assert transport(**dict(proposal, expected_source_version="v2")) == (False, "STALE")


def test_constructive_orbit_audit(suite):
    strata = suite["strata"]
    assert [(s.fold_id, s.group_id) for s in strata] == [(1, "G0"), (4, "G3")]
    for group in suite["groups"]:
        menus = group["d2_menus"]
        moving = [m for m in menus if m["movable"]]
        assert len(moving) == 5 and len({m["conditioning_signature"] for m in moving}) == 1
        assert sum(m["checked_neg_link"] for m in moving) == 2
        assert len({a["slot_id"] for m in menus for a in m["alternatives"]}) == 20
        for menu in menus:
            assert len(menu["alternatives"]) == 2
            assert spec.canonical_sha256(menu["conditioning"]) == menu["conditioning_signature"]
            linked, _ = _transport(suite["formalism"])(**menu["transport"])
            assert linked is menu["checked_neg_link"]
            assert menu["reply"] == ("PRESERVED" if linked else "COUNTEREXAMPLE")
        if group["fold_id"] in (1, 4):
            assert len(set(group["permutation_seeds"])) == 99
            s = next(s for s in strata if s.fold_id == group["fold_id"])
            assert s.conditioning_signature == moving[0]["conditioning_signature"]
            assert s.menu_ids == tuple(m["menu_id"] for m in moving)
            assert s.linked_menu_ids == tuple(m["menu_id"] for m in moving if m["checked_neg_link"])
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
    assert tuple(p.fold_id for p in suite["two_world_pairs"]) == (1, 4)
    for pair in suite["two_world_pairs"]:
        evidence = suite["pair_evidence"][pair.pair_id]
        raw = evidence["positive_prefix"]
        assert raw == evidence["negative_prefix"] and sha256(raw).hexdigest() == pair.shared_prefix_digest
        prefix = json.loads(raw)
        assert prefix["eval_roots_digest"] == pair.eval_roots_digest == spec.canonical_sha256(
            evidence["eval_roots"])
        assert prefix["exogenous_keys"] == list(map(spec.canonical_sha256, evidence["exogenous_keys"]))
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
            assert replace(pos, hard_tables=(*pos.hard_tables[:3], neg.hard_tables[3],
                                             *pos.hard_tables[4:])) == neg
            with pytest.raises(ValueError):
                changed = replace(neg.hard_tables[0], forbidden_tuples=())
                replace(pair, negative_instance=replace(neg, hard_tables=(changed, *neg.hard_tables[1:])))
            assert v.verify_mcfg_assignment(neg, proof)
            assert not v.verify_mcfg_assignment(pos, proof)
            assert v.verify_mcfg_quotient_transport(**dict(kwargs, target=neg)) == (
                False, "LOCAL_IMPLICATION")


def test_hard_cfg_direct_probe_and_two_original_refutations():
    fixture = generator.generate_q2_fixture_suite(master_seed="unit-mod4", formalism="M-CFG")
    hard = fixture["hard_fixture"]
    assert hard["source"].option_domains == (2,) * 4
    assert hard["target"].option_domains == (4,) * 8
    assert len(hard["target"].hard_tables) == 24
    assert not hard["saturated"] and hard["direct_literal_inspections"] > 65_000 > hard["cold_cap"]
    assert hard["proof_symbols"] == 232
    assert hard["proof_symbols"] < hard["indexed_proof_replay_units"] < 4500
    for side in ("source", "target"):
        instance = hard[side]
        assert v.mcfg_exhaustive_oracle(instance) == (False, None)
        cnf = v.reconstruct_mcfg_cnf(instance)
        steps = hard[f"{side}_lrat_steps"]
        assert v.verify_positive_rup_lrat(cnf["num_vars"], cnf["clauses"], steps)[0]
    args = {k: hard[k] for k in ("source", "target", "option_map", "value_maps", "source_version",
                                  "expected_source_version", "source_cnf_clauses",
                                  "source_lrat_steps", "target_lrat_steps")}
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


def test_cfg_hereditary_presence_face_and_binding_failures():
    # A deletion-minimal inconsistent cycle. Option 2 projects three values
    # onto two. No old single-option injection covers its larger domain.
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
    pair = panel["two_world_pairs"][0]
    target = pair.positive_instance
    transport = panel["pair_evidence"][pair.pair_id]["transport"]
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
    for theorem in ("q2Direct", "q2Projection", "q2Restriction", "q2Translation"):
        assert report["theorem_axioms"][theorem] == []
    assert set(report["checker_axioms"]) == lean.ALLOWED_TRUST_AXIOMS
    assert set(report["lrat_axioms"]) <= lean.ALLOWED_TRUST_AXIOMS
