"""Prospective v4 protocol, independent of the historical overlay contracts."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math

import pytest

from hegel_contingency import _ed25519_v3 as ed, certification as cert
from hegel_contingency import overlay_screen as screen, overlay_v4 as v4
from hegel_contingency import tree_promotion as promotion, tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import contact_censoring_metadata
from hegel_contingency.contact_adjudication import HarmAtom, extract_contact_profile
from hegel_contingency.receipts import DirectEdgeEvidenceV4, EpisodeCouplingOutcome, build_direct_edge_evidence_v4
from hegel_contingency.seal import PARTS, PolicySeal
import test_selection_v3_geometry as geometry
from test_selection_v3_geometry import reseal
from test_selection_v4_geometry import (
    _crossval, _extract_town13, _replacement_roundtrip, _stage1b_600m_road, archived_stage1b,
    build as build_manifest, sources, stage1b, town_map,
)
import test_turn8_overlay_wiring as historical

matrix = historical.matrix
B, M, B5, P, V = v4.ROSTER_V4
KEY = bytes(range(32))
PUBLIC_KEY = ed.ed25519_public_key_from_seed(KEY).hex()
COHORT = "continuous_gap_delayed"


def _certification_evidence(seal, assignments=None, *, unsafe_benign=False):
    edges = {name: {} for name in ("native_to_candidate", "emergency_to_candidate",
                                    "native_to_b5", "native_to_emergency")}
    rows = {}
    for i in range(10 if assignments is None else len(assignments) // len(cert.REGIMES)):
        for regime in cert.REGIMES:
            episode = f"{i}/{regime}" if assignments is None else f"{i}/{regime}/exogenous"
            identity = None if assignments is None else assignments[episode]
            failure = regime == "E"
            unsafe = unsafe_benign and regime in ("N", "R")
            tick = 4 if failure else None

            def pair(name):
                safe = not unsafe and (name != "native_to_emergency" or not failure)
                edge = build_direct_edge_evidence_v4(
                    strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
                    divergence_kind="policy_command_divergence", actuation_source_tick=1,
                    ref_first_contact_tick=tick, scenario_identity_match=True, observations_match=True,
                    earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1,
                    first_mismatch_tick=1, cand_safe=safe)
                edges[name][episode] = edge.to_dict() if i == 1 else edge
                return cert.PairedEpisodeOutcome(
                    episode, str(i), regime, not (failure or unsafe), safe, name == "native_to_b5" and failure,
                    edge.coupling, rescue_eligible=failure, ref_first_contact_tick=tick)

            rows[episode] = cert.DualReferenceEpisodeOutcome(
                pair("native_to_candidate"), pair("emergency_to_candidate"), pair("native_to_b5"),
                failure, frozenset(), frozenset(), frozenset(), str(i) if identity is None else identity[0],
                seal.digest(), emergency_native_pair=pair("native_to_emergency"), assignment_identity=identity)
    return rows, edges


@pytest.fixture
def certification_panel():
    seal = PolicySeal("S", "d" * 40, tuple((p, "a" * 64) for p in PARTS))
    rows, edges = _certification_evidence(seal)

    def certify():
        return cert.certify_incremental_overlay_policy_v4(
            seal, rows.values(), direct_edges=edges, expected_episode_ids=rows.keys(),
            delta_by_regime=dict.fromkeys(cert.REGIMES, 1.))

    return certify, rows, edges


@pytest.fixture(scope="module")
def direct_certify_v42(_v42_panels):
    from hegel_contingency.cert_cohort_adapter import build_cert_expected_assignment_map

    run, plan, _ = _v42_panels[1][V]
    seal = matrix._recorded_seal(run["arm"], run, plan)
    assignments = build_cert_expected_assignment_map(geometry.source_documents()["cert_cohort_n120_v1"])
    rows, edges = _certification_evidence(seal, assignments)
    assert len(rows) == 2400

    def certify(registration, *, candidate=seal, expected=assignments, **options):
        options.setdefault("protocol_version", promotion.OVERLAY_PROTOCOL_V4_2_VERSION)
        return cert.certify_incremental_overlay_policy_v4(
            candidate, rows.values(), direct_edges=edges, expected_assignment_map=expected,
            delta_by_regime=dict.fromkeys(cert.REGIMES, .05),
            registration=registration, **options)

    return certify


def _retry_history_v42():
    startup = dict(attempt_uid="t0", attempt=0, timestamp_utc="2026-12-28T10:20:30Z",
                   reason="PhysX startup", ticks=0, collisions=0, scene_contacts=0)
    base = dict(root_id=0, regime="N", timing="exogenous", arm=B, follower_cohort=COHORT)
    clean = dict(collisions=[], scene_contacts=[])
    return [
        dict(base, status="FAIL", attempt_uid="interrupted", run=deepcopy(clean)),
        dict(base, status="DISCARDED", **startup),
        dict(base, status="PASS", attempt_uid="final",
             run=dict(clean, physx_t0_retries=1, discarded_retry_attempts=[startup])),
        dict(base, arm=M, status="PASS", attempt_uid="other", run=clean),
    ], {(0, "N", B), (0, "N", M)}


def _producer_records(rows):
    ledger = matrix._AttemptLedgerV4()
    return [ledger.record(row) for row in rows]


def test_v42_attempt_inventory_replays_zero_contact_retries_in_any_shard_order():
    rows, cells = _retry_history_v42()
    manifest = _producer_records(rows)
    accepted, inventory, digest = screen.reconcile_attempt_history_v4(iter(rows), cells, attempt_manifest=manifest)
    assert accepted == {(0, "N", B): rows[2], (0, "N", M): rows[3]}
    assert [item["status"] for item in inventory] == ["PASS", "FAIL", "PASS", "DISCARDED"]
    assert inventory[0]["discarded_retry_attempts"] == ["t0"]
    assert canonical_digest(inventory) == digest
    assert screen.validate_attempt_inventory_v4(json.loads(json.dumps(inventory)), cells)[0, "N", B] == inventory[0]
    compact, second, replay = screen.reconcile_attempt_history_v4(
        ((row["arm"], row) for row in reversed(rows)), cells,
        attempt_manifest=manifest, transform_pass=lambda name, row: row["attempt_uid"])
    assert compact == {(0, "N", B): "final", (0, "N", M): "other"}
    assert second == inventory and replay == digest


@pytest.mark.parametrize("source", ["fail", "discarded", "pass", "run", "retry"])
def test_t17_attempt_declarations_must_match_registration(source):
    rows, cells = _retry_history_v42()
    pins = dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
                registration_digest="8"*64)
    for row in rows:
        matrix._bind_attempt_protocol_v4(row, pins, stamp=True)
    run = rows[2]["run"]
    for source_row in [*rows, run, run["discarded_retry_attempts"][0]]:
        assert pins.items() <= source_row.items()
    clean = deepcopy(rows)
    screen.reconcile_attempt_history_v4(clean, cells, attempt_manifest=_producer_records(clean), **pins)
    targets = {"fail": rows[0], "discarded": rows[1], "pass": rows[2], "run": run,
               "retry": run["discarded_retry_attempts"][0]}
    if source in ("fail", "pass"):
        targets[source]["protocol_version"] = "overlay-protocol-v4/99"
    elif source == "run":
        run["protocol_digest"] = promotion.OVERLAY_PROTOCOL_V4_2_DIGEST
    else:
        targets[source]["registration_digest"] = "7"*64
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="protocol|registration"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_producer_records(rows), **pins)


def test_r2_registered_attempts_require_positive_stamps(tmp_path):
    rows, cells = _retry_history_v42()
    dev = dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
               registration_digest=None)
    raw = _producer_records(rows)
    screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=raw, **dev)
    for stage in matrix._V4_STAGES:
        with pytest.raises(ValueError, match="registration"):
            screen._validate_protocol_declarations_v4(dict(rows[0], root=dict(partition=stage)), **dev)
    path = tmp_path / "resume.jsonl"

    def resume(record, pins):
        path.write_text(matrix.encode_msg(rows[0]))
        matrix._attempt_manifest_path_v4(path).write_text(matrix.encode_msg(record))
        return matrix._completed(path, True, {}, protocol_version="v4", protocol_pins=pins, cohort=COHORT)

    for digest in ("a"*64, "b"*64):
        pins = dict(dev, registration_digest=digest)
        with pytest.raises(screen.InvalidAttemptHistoryV4, match="protocol|registration"):
            screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=raw, **pins)
        with pytest.raises(ValueError, match="protocol|registration"):
            resume(raw[0], pins)

    for row in rows:
        matrix._bind_attempt_protocol_v4(row, pins, stamp=True)
    run = rows[2]["run"]
    run["discarded_retry_metadata"] = deepcopy(run["discarded_retry_attempts"])
    records = _producer_records(rows)
    assert resume(records[0], pins) == (set(), {})
    _, inventory, _ = screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, **pins)
    assert all(pins.items() <= item.items() for item in inventory)
    inventory[0].pop("registration_digest")
    with pytest.raises(ValueError, match="attempt"):
        screen.validate_attempt_inventory_v4(inventory, cells, protocol_pins=pins)

    for row, source in ((rows[0], rows[0]), (rows[1], rows[1]), (rows[2], rows[2]),
                        (rows[2], run), (rows[2], run["discarded_retry_attempts"][0]),
                        (rows[2], run["discarded_retry_metadata"][0])):
        for key, value in pins.items():
            del source[key]
            with pytest.raises(screen.InvalidAttemptHistoryV4, match="protocol|registration"):
                screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_producer_records(rows), **pins)
            with pytest.raises(ValueError, match="protocol|registration"):
                matrix._bind_attempt_protocol_v4(row, pins)
            source[key] = None
            with pytest.raises(screen.InvalidAttemptHistoryV4, match="protocol|registration"):
                screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_producer_records(rows), **pins)
            source[key] = value
    record = records[0]
    for key in (*pins, "sha256"):
        del record[key]
    record["sha256"] = canonical_digest(record)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="attempt_manifest"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, **pins)
    with pytest.raises(ValueError, match="attempt_manifest"):
        resume(record, pins)


def test_r2_dev_attempts_allow_null_registration_and_validate_protocol(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace

    rows, cells = _retry_history_v42()
    pins = dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
                registration_digest=None)
    stream = BytesIO()
    entry = SimpleNamespace(v4_protocol_pins=pins, telemetry_dir=None, out_jsonl=tmp_path / "dev.jsonl",
                            attempt_ledger=matrix._AttemptLedgerV4(), attempt_stream=BytesIO())
    for row in rows:
        matrix._publish_attempt_v4(entry, stream, row, None)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    records = [json.loads(line) for line in entry.attempt_stream.getvalue().splitlines()]
    assert all(pins.items() <= record.items() for record in [*rows, *records, rows[2]["run"],
                                                           rows[2]["run"]["discarded_retry_attempts"][0]])
    screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, **pins)
    rows[2]["run"]["discarded_retry_attempts"][0]["protocol_digest"] = promotion.OVERLAY_PROTOCOL_V4_2_DIGEST
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="protocol"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_producer_records(rows), **pins)


@pytest.mark.parametrize("mutation", ["missing_manifest", "lost_fail", "lost_discarded", "gap", "broken_link",
                                     "renumbered",
                                     "wrong_total", "declared_fail", "wrong_row_digest"])
def test_v42_producer_ledger_prevents_silent_omissions(mutation):
    rows, cells = _retry_history_v42()
    manifest = _producer_records(rows)
    if mutation == "missing_manifest":
        manifest = None
    elif mutation == "lost_fail":
        rows.pop(0)
    elif mutation == "lost_discarded":
        rows[2]["run"].update(physx_t0_retries=0, discarded_retry_attempts=[])
        rows.pop(1)
    elif mutation == "renumbered":
        rows.pop(0)
        _producer_records(rows)  # Make the surviving row chain contiguous again.
    elif mutation == "declared_fail":
        rows[1]["status"] = "FAIL"
        manifest = _producer_records(rows)
    elif mutation == "wrong_row_digest":
        rows[0]["error"] = "modified after acquisition"
    else:
        entry = manifest[1]
        entry.update({"gap": dict(attempt_index=3), "broken_link": dict(previous_attempt_uid=None),
                      "wrong_total": dict(total_attempts_recorded=42)}[mutation])
        entry.pop("sha256")
        entry["sha256"] = canonical_digest(entry)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="producer|mismatched_retained_retry"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=manifest)


@pytest.mark.parametrize("field,value", [
    ("attempt_uid", "bogus"), ("attempt", 1), ("reason", "other"), ("ticks", 1), ("scene_contacts", 1),
    ("collisions", 1), ("timestamp_utc", "2026-12-28T10:20:31Z"), ("frame", 101),
])
def test_v42_discarded_retry_metadata_must_match_independent_attempt(field, value):
    rows, cells = _retry_history_v42()
    run = rows[2]["run"]
    rows[1]["frame"] = run["discarded_retry_attempts"][0]["frame"] = 100
    run["discarded_retry_metadata"] = deepcopy(run["discarded_retry_attempts"])
    screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_producer_records(rows))
    run["discarded_retry_metadata"][0][field] = value
    for manifest in (None, _producer_records(rows)):
        with pytest.raises(screen.InvalidAttemptHistoryV4, match="mismatched_discarded_retry_metadata"):
            screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=manifest)


@pytest.mark.parametrize("status", ["FAIL", "DISCARDED"])
@pytest.mark.parametrize("field", ["collisions", "scene_contacts"])
@pytest.mark.parametrize("count,reason", [(None, "unknown_discarded_attempt_status"),
                                          (1, "contact_bearing_discarded_attempt")])
def test_v42_attempt_history_rejects_unknown_and_contact_bearing_retries(status, field, count, reason):
    rows, cells = _retry_history_v42()
    row = next(row for row in rows if row["status"] == status)
    if count is None:
        del row.get("run", row)[field]
    elif status == "FAIL":
        row["run"][field] = [dict(frame=101)]
    else:
        row[field] = count
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=reason) as err:
        screen.reconcile_attempt_history_v4(rows, cells)
    audit = err.value.attempt_inventory
    assert len(audit) == len(rows) and canonical_digest(audit) == err.value.attempt_inventory_digest
    assert next(item for item in audit if item["status"] == status)[field] == count


@pytest.mark.parametrize("case,reason", [
    ("duplicate_uid", "duplicate_attempt_uid"), ("missing", "missing_PASS"), ("duplicate", "duplicate_PASS"),
    ("omitted", "missing_or_mismatched_retained_retry_attempt"), ("cross_arm", "mismatched_retained_retry"),
    ("unlisted", "unlisted_discarded_attempt"), ("altered", "mismatched_discarded_retry_metadata"),
    ("wrong_count", "PhysX retry count"), ("missing_count", "PhysX retry count"),
])
def test_v42_attempt_history_requires_complete_unique_cells_and_retry_join(case, reason):
    rows, cells = _retry_history_v42()
    _producer_records(rows)
    if case == "duplicate_uid":
        rows[3]["attempt_uid"] = rows[0]["attempt_uid"]
    elif case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows.append(dict(rows[-1], attempt_uid="again"))
    elif case == "omitted":
        rows.pop(1)
    elif case == "cross_arm":
        rows[1]["arm"] = M
    elif case == "unlisted":
        rows[2]["run"].update(physx_t0_retries=0, discarded_retry_attempts=[])
    elif case == "altered":
        rows[1]["reason"] = "unrelated failure"
    elif case == "missing_count":
        del rows[2]["run"]["physx_t0_retries"]
    else:
        rows[2]["run"]["physx_t0_retries"] = 2
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=reason):
        screen.reconcile_attempt_history_v4(rows, cells)


def test_certification_v4_strict_and_unresolved_credits(certification_panel):
    certify, rows, edges = certification_panel
    result = certify()
    assert result.approved and result.b5_retention == 1.
    assert result.exposure_bound.n_coupled_exposed == 10
    assert "0/E" in result.regime_reports["E"].newly_protected
    # An unresolved edge can retain a perfectly valid legacy receipt.
    unresolved = build_direct_edge_evidence_v4(
        strict_receipt=rows["0/E"].emergency_pair.coupling, ref_first_contact_tick=4,
        scenario_identity_match=False, observations_match=True, earlier_scene_contact_mismatch=False,
        prefix_end_applied_frame=1, first_mismatch_tick=1)
    for name, group in edges.items():
        original = group["0/E"]
        group["0/E"] = unresolved
        result = certify()
        assert not result.approved and result.status == "UNRESOLVED"
        assert (name, "0/E") in result.unresolved_edges
        if name == "native_to_candidate":
            assert result.b5_retention == .9
        if name == "emergency_to_candidate":
            assert result.exposure_bound.n_coupling_failures == 1
            assert "0/E" not in result.regime_reports["E"].newly_protected
        del group["0/E"]
        assert not certify().approved
        group["0/E"] = original


def test_certification_v4_common_primary_cannot_establish_exposure_or_inheritance(certification_panel):
    certify, rows, edges = certification_panel
    profile = extract_contact_profile(dict(
        timeline=dict(observation_start_frame=0), actors={"ego": 1, "lead": 2},
        decisions=[{}] * 9, collisions=[dict(frame=4, other_actor_id=2)]))
    raw = EpisodeCouplingOutcome(False, False, None, 5, "observation_mismatch")
    common = build_direct_edge_evidence_v4(
        strict_receipt=raw, ref_contact=profile, cand_contact=profile, scenario_identity_match=True,
        observations_match=True, earlier_scene_contact_mismatch=False, prefix_end_applied_frame=4,
        first_mismatch_tick=5)
    row = rows["0/E"]
    edges["native_to_emergency"]["0/E"] = common
    rows["0/E"] = replace(row, emergency_native_pair=replace(row.emergency_native_pair, coupling=raw))
    # Neither arm was safe, and no inheritance is needed here.
    assert certify().approved
    for name in ("native_to_candidate", "emergency_to_candidate"):
        edges[name]["0/E"] = common
    atoms = frozenset({HarmAtom("0/E", "0", "E", "rear", "secondary_role", 7)})
    pair = replace(row.native_pair, candidate_safe=False, coupling=raw, protected_harm=True)
    rows["0/E"] = replace(rows["0/E"], candidate_native_rescue=False, native_pair=pair,
                          emergency_pair=pair, native_harm_atoms=atoms, m_native_harm_atoms=atoms,
                          incremental_harm_atoms=atoms)
    result = certify()
    assert not result.approved and result.status == "UNRESOLVED"
    assert len(result.common_primary_only_edges) == 3
    assert result.exposure_bound.n_coupling_failures == 1
    assert result.regime_reports["E"].protected_harm_count == 1
    assert result.b5_retention == .9
    assert result.extra_native_harm_atoms == atoms
    assert result.to_dict()["incremental_harm_atoms"][0]["actor_role"] == "rear"


def _row(start=100, contacts=(), ticks=10):
    def decision(i):
        u = dict(brake=0., throttle=.2, steer=0., gear=1)
        return dict(frame=start+i, applied_frame=start+i+1,
                    receipt=dict(u_applied=u, u_selected=dict(u)),
                    observation=dict(ego=dict(speed_mps=13., accel_mps2=0.)))

    run = dict(decisions=[decision(i) for i in range(ticks)], timeline=dict(observation_start_frame=start),
               seed=123, actors=dict(ego=1, lead=2, rear=3, walker=4), scene_contacts=[],
               collisions=[dict(frame=start+t, other_actor_id=a) for t, a in contacts])
    metrics = dict(geometric_completed=True, completed=True, follower_tracking_ok=True,
                   legal=True, script_executed=True, timeout=False)
    return dict(root_id=1, regime="E", timing="exogenous", safe=not contacts, run=run, metrics=metrics)


def _contact(row):
    return extract_contact_profile(row["run"])


def _steps(row):
    return row["run"]["decisions"]


def _delay(row, ticks):
    _steps(row)[0]["launch_control"] = dict(brake=0., throttle=.2, steer=0., gear=1)
    row["run"]["timeline"].update(actuation_delay_ticks=ticks, actuation_delay_s=ticks * .05)


def _brake(row, tick, *, selected=True):
    receipt = _steps(row)[tick]["receipt"]
    receipt["u_applied"]["brake"] = .4
    if selected:
        receipt["u_selected"]["brake"] = .4


def _common_pair():
    ref = _row(100, [(4, 4), (4, 2)])
    cand = _row(300, [(4, 2), (4, 4), (6, 3)])
    _steps(cand)[4]["observation"]["ego"]["speed_mps"] += .001
    return ref, cand


def _production_stress(docs):
    slots = (0, 1, 3, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 17, 19, 20, 21, 22)
    rows = [docs["dev_criticality_v1"]["corridors"][i] for i in slots]
    assert all(r["partition"] == "dev_criticality" for r in rows)
    return v4.critical.build_manifest_criticality_v1(
        rows, excluded_manifest=docs["dev_manifest_v2"], n_dev=18, n_replication=0)


def test_production_stress_pin_reproduces_preselected_open_dev_slots():
    from pathlib import Path

    archive = (Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn15_receipts"
               / "t15_stage1b_pure_xodr_15fam_manifest.json")
    docs = json.loads(archive.read_text())["exclusion_sources"]
    stress = _production_stress(docs)
    assert matrix.dev_stress_manifest_pin(stress) == promotion.OVERLAY_PROTOCOL_V4_2_SPEC["dev_stress_manifest_pin"]
    assert stress["sha256"] == "b6b107526ce25e9e908c11fc9feba3e7c0b1faaac7fbaae012a1ce081bad13d2"


def test_v43_frozen_operating_point_and_only_headline_candidate():
    spec = promotion.OVERLAY_PROTOCOL_V4_3_SPEC
    assert spec["predecessor_digest"] == promotion.OVERLAY_PROTOCOL_V4_2_DIGEST == (
        "4121526e0cd4d0a99e62d20bf7bd1a2f09a6dc889fb9f5ee6c962659f5a04e7e")
    assert promotion.OVERLAY_PROTOCOL_V4_3_DIGEST == canonical_digest(spec) == (
        "52db1e6aeb75e2d8fc0e23a65a455c863a00b1398abed2d9bac0cb8174322a3d")
    assert spec["version"] == "overlay-protocol-v4/3"
    assert spec["selection"]["roster"] == v4.ROSTER_V4_3 == (B, M, B5, P, "V5_full")
    assert spec["selection"]["optional_matched_comparators"] == ("V4.2",)
    assert spec["candidate"] == "V5_full" and spec["parent"] == P
    assert spec["downstream_roster"] == (B, M, B5, "V5_full")
    assert spec["selection"]["alternative_promotable_candidate_count"] == 0
    assert not spec["automatic_stage3"] and not spec["parameter_search_allowed"]
    assert spec["original_benchmark"] == dict(eps_n=.05, eps_r=.05, report_on_every_panel=True,
                                              historical_dev_criticality_status="FAILED_N_BUDGET")
    assert spec["prospective_operating_point"] == dict(eps_n=.055, eps_r=.05, binding_for_v4_3=True,
                                                       provenance="DEV_INFORMED_PRE_HOLDOUT")
    assert set(spec["stage_1b_designs"]) == {"stage_1b_12_2a"}
    assert spec["selection"]["minimum_families"] == 2 and spec["certification_min_net_E"] == 120
    assert spec["certification"] == promotion.OVERLAY_PROTOCOL_V4_2_SPEC["certification"]


def test_v43_matrix_version_dispatch_is_exact(tmp_path):
    version = promotion.OVERLAY_PROTOCOL_V4_3_VERSION
    schema = "overlay-registration-v4/3"
    reg = dict(schema=schema, protocol_version=version)
    path = tmp_path / "reg.json"
    path.write_text(json.dumps(reg))
    assert matrix._overlay_protocol(path, version) == "v4"
    assert matrix._overlay_protocol(dict(protocol_version=version)) == "v4"
    assert matrix._overlay_protocol(dict(schema=schema)) == "v4"
    with pytest.raises(ValueError):
        matrix._overlay_protocol(reg, promotion.OVERLAY_PROTOCOL_V4_2_VERSION)
    for bad in (dict(schema="new"), dict(protocol_version="overlay-protocol-v4/4"),
                dict(schema=schema, protocol_version=promotion.OVERLAY_PROTOCOL_V4_2_VERSION),
                dict(schema="overlay-registration-v4/2", protocol_version=version),
                dict(schema="turn8-overlay-registration/1", protocol_version=version),
                dict(reg, schema="overlay-registration-v4/9"), dict(reg, protocol_version="v3")):
        with pytest.raises(ValueError):
            matrix._overlay_protocol(bad)


def test_t17_cli_preserves_exact_revision_across_preflight_and_aggregation(tmp_path):
    path = tmp_path / "registration.json"
    path.write_text(json.dumps(dict(schema="overlay-registration-v4/3", protocol_version=V43, follower_cohort=COHORT)))
    args = matrix._matrix_parser().parse_args([
        "--protocol-version", V43, "--registration-json", str(path), "--partition", "selection_v4",
        "--manifest-v4", str(tmp_path / "design.json"), "--incremental-overlay", "--preflight-only"])
    matrix._stage_regimes(args)
    assert args.protocol_version == "v4" and args.protocol_version_exact == V43
    assert matrix._registered_preflight_request(args)["protocol_version"] == V43
    assert matrix._aggregation_options(args)["protocol_version"] == V43
    command = matrix._aggregation_command(args, ["shard.jsonl"])
    assert command[command.index("--protocol-version")+1] == V43
    digest = command[command.index("--expected-registration-digest")+1]
    assert digest == canonical_digest(json.loads(path.read_text()))
    path.write_text(json.dumps(dict(schema="overlay-registration-v4/3", protocol_version=V43, follower_cohort="other")))
    with pytest.raises(ValueError, match="registration changed"):
        matrix.aggregate_jsonl([], **matrix._aggregation_options(args))
    path.write_text(json.dumps(dict(schema="overlay-registration-v4/2",
                                    protocol_version=promotion.OVERLAY_PROTOCOL_V4_2_VERSION, follower_cohort=COHORT)))
    with pytest.raises(ValueError):
        matrix._registered_preflight_request(args)
    with pytest.raises(ValueError):
        matrix._stage_regimes(args)


def test_t17_batch_rejects_repeated_policy_and_logical_cell(tmp_path, monkeypatch, worker_backend):
    identities = [(P, "1"*64), (V5, "2"*64)]
    panel = ([0, 2], ["N", "E_R"], ["exogenous"])
    matrix._verify_batch_cells(identities, *panel)
    for duplicate in ((V5, "1"*64), (P, "3"*64)):
        with pytest.raises(ValueError, match="duplicate"):
            matrix._verify_batch_cells([identities[0], duplicate], *panel)
    entries = [dict(label=name, arm=B, out_jsonl=str(tmp_path / (name+".jsonl"))) for name in ("a", "b")]
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps(dict(schema="arm-batch/1", entries=entries)))
    monkeypatch.setattr(matrix, "_same_worker_runtime", lambda _: True)
    monkeypatch.setattr(matrix, "_completed", lambda *a, **kw: pytest.fail("opened a duplicate batch shard"))
    monkeypatch.setattr(matrix, "_connect", lambda args: pytest.fail("connected to CARLA"))
    with pytest.raises(ValueError, match="duplicate resolved policy seal"):
        matrix.main(["--arm-batch-json", str(batch)])


@pytest.mark.parametrize("field", ["sha256", "scenario_sha256", "assignment_map_digest", "root_families_digest"])
def test_t17_dev_stress_checks_every_pin_before_collection(field, tmp_path, monkeypatch):
    pin = dict(promotion.OVERLAY_PROTOCOL_V4_2_SPEC["dev_stress_manifest_pin"])
    monkeypatch.setattr(matrix, "dev_stress_manifest_pin", lambda doc: dict(pin))
    manifest = dict(n_dev=18, n_replication=0)
    matrix._verify_dev_stress_manifest(manifest, required=True)
    path = tmp_path / "stress.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(matrix.criticality, "load_manifest_criticality_v1", lambda *args, **kwargs: manifest)
    pin[field] = "f"*64
    with pytest.raises(ValueError, match="DEV-Stress"):
        matrix.main(["--partition", "dev_stress", "--manifest-criticality-v1", str(path), "--preflight-only"])
    for partition in ("dev_criticality", "dev_stress"):
        with pytest.raises(ValueError, match="DEV-Stress"):
            matrix.aggregate_jsonl([], partition=partition, expected_manifest=path)


@pytest.mark.parametrize("panel", ["discover", "dev_criticality", "dev_stress"])
def test_v43_retry_retention_for_all_dev_inputs(panel, monkeypatch, tmp_path):
    acquired = []
    monkeypatch.setattr(matrix, "_run_matrix", lambda args: acquired.append(args))
    manifest = "--manifest-v2" if panel == "discover" else "--manifest-criticality-v1"
    assert matrix.main(["--preflight-only", "--retain-dev-retries", "--partition", panel,
                        manifest, str(tmp_path / "dev.json")]) == 0
    args, = acquired
    assert args.retain_dev_retries
    assert args.partition == ("discover" if panel == "discover" else "dev_criticality")
    assert getattr(args, "dev_stress", False) == (panel == "dev_stress")


def test_protocol_parity_and_gear_channels():
    assert promotion.OVERLAY_PROTOCOL_V2_DIGEST == "a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c"
    assert promotion.OVERLAY_PROTOCOL_V3_DIGEST == "ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051"
    assert promotion.OVERLAY_PROTOCOL_V4_SPEC["version"] == "overlay-protocol-v4/1"
    assert promotion.OVERLAY_PROTOCOL_V4_DIGEST == "8da8fc898eb26e4f7f40a6b1eeb87e9ce1124a0f6d389fb284977c8180d3e478"
    assert promotion.OVERLAY_PROTOCOL_V4_2_VERSION == "overlay-protocol-v4/2"
    assert "selection-v4-carla-map-crossval/2" in promotion.OVERLAY_PROTOCOL_V4_2_SPEC["geometry"]
    assert promotion.OVERLAY_PROTOCOL_V4_2_DIGEST == canonical_digest(promotion.OVERLAY_PROTOCOL_V4_2_SPEC)
    assert promotion.OVERLAY_PROTOCOL_V4_DIGEST == canonical_digest(promotion.OVERLAY_PROTOCOL_V4_SPEC)
    u = dict(throttle=0., brake=0., steer=0.)
    assert not telemetry.control_diverged(dict(u, gear=1), dict(u, gear=2))
    for other in (u, dict(u, gear=2)):
        assert telemetry.control_diverged_v4(dict(u, gear=1), other) == dict(
            policy_command_diverged=False, physical_applied_diverged=False, transmission_gear_diverged=True)


@pytest.mark.parametrize("kind", [
    "none", "policy_command_divergence", "physical_applied_command_divergence",
    "autonomous_transmission_state_divergence", "observation_divergence", "post_contact_numerical_divergence"])
def test_divergence_classification(kind):
    a, b = _row(), _row(200)
    change = _steps(b)[3]
    if kind.startswith("policy"):
        change["receipt"]["u_selected"]["brake"] = .3
    elif kind.startswith("physical"):
        _brake(b, 3, selected=False)
    elif kind.startswith("autonomous"):
        change["receipt"]["u_applied"]["gear"] = 2
        _brake(b, 4)
        assert matrix._couple_v4(a, b).classification == "UNRESOLVED"
    elif kind.startswith(("observation", "post_contact")):
        change["feedback_state"] = {"gear": 4}
    c = 3 if kind.startswith("post_contact") else 4
    info = telemetry.classify_trace_divergence_v4(_steps(a), _steps(b), common_primary_tick=c)
    assert info["classification"] == kind
    assert info["first_mismatch_tick"] == (None if kind == "none" else 3)
    if kind == "none":
        edge = matrix._couple_v4(a, b)
        assert edge.classification == "STRICT_CAUSAL" and edge.exposure_verified
        assert not edge.rescue_credit_allowed and edge.coupling.reason == "no_divergence"


@pytest.mark.parametrize("d,a,allowed", [(2, 4, True), (3, 4, True), (3, 5, False), (4, 4, False), (4, 5, False)])
def test_strict_clock_boundary(d, a, allowed):
    ref, cand = _row(100, [(4, 2)]), _row(200)
    outcome = EpisodeCouplingOutcome(True, True, d, None, "applied_divergence", a)
    edge = build_direct_edge_evidence_v4(
        strict_receipt=outcome, ref_contact=_contact(ref), cand_contact=_contact(cand),
        divergence_kind="policy_command_divergence", actuation_source_tick=d,
        scenario_identity_match=True, observations_match=True, earlier_scene_contact_mismatch=False,
        prefix_end_applied_frame=a-1, first_mismatch_tick=d)
    assert edge.rescue_credit_allowed is allowed
    assert edge.retention_credit_allowed is allowed
    assert edge.coupling.precedes_contact(4) is allowed
    assert (edge.classification == "STRICT_CAUSAL") is allowed
    if a > d:
        for row in (ref, cand):
            _delay(row, a - d - 1)
        _steps(cand)[d]["receipt"]["u_selected"]["brake"] = .4
        _brake(cand, a-1, selected=False)
        reconstructed = matrix._couple_v4(ref, cand)
        assert reconstructed.rescue_credit_allowed is allowed


def _redigest(data):
    return dict(data, evidence_digest=canonical_digest({k: v for k, v in data.items() if k != "evidence_digest"}))


def test_common_primary_serialization_and_prohibitions():
    ref, cand = _common_pair()
    before = deepcopy(cand)
    edge = matrix._couple_v4(ref, cand)
    assert cand == before
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.primary_verified
    assert edge.common_primary_roles == ("lead", "walker")
    assert edge.common_primary_tick == edge.first_mismatch_tick == 4
    assert edge.strict_receipt["divergence_kind"] == "post_contact_numerical_divergence"
    assert edge.strict_receipt["reason"] != "no_divergence"
    assert _contact(cand).all_roles - _contact(ref).all_roles == {"rear"}
    wire = json.loads(json.dumps(edge.to_dict()))
    assert DirectEdgeEvidenceV4.from_dict(wire) == edge
    assert edge.evidence_digest == _redigest(wire)["evidence_digest"]
    for flag in ("suffix_verified", "rescue_credit_allowed", "retention_credit_allowed", "exposure_verified"):
        assert not getattr(edge, flag)
        with pytest.raises(ValueError):
            DirectEdgeEvidenceV4.from_dict(_redigest(dict(wire, **{flag: True})))
    with pytest.raises(ValueError):
        DirectEdgeEvidenceV4.from_dict(_redigest(dict(wire, strict_receipt=asdict(
            EpisodeCouplingOutcome(True, False, None, None, "no_divergence")))))
    with pytest.raises(ValueError, match="digest"):
        DirectEdgeEvidenceV4.from_dict(dict(wire, first_mismatch_tick=6))
    clone = DirectEdgeEvidenceV4.from_dict(wire)
    wire["strict_receipt"]["reason"] = "no_divergence"
    clone.strict_receipt["reason"] = "no_divergence"
    assert clone == edge
    assert screen.count_evidence_classes_v4([edge, clone.to_dict()]) == dict(
        STRICT_CAUSAL=0, COMMON_PRIMARY_ONLY=2, UNRESOLVED=0)


@pytest.mark.parametrize("mutation", ["missing_collision", "different_frame", "different_roles", "seed",
                                      "feedback", "observation", "gear", "missing_gear", "scene", "c_minus_1"])
def test_common_primary_fails_closed_on_prefix_or_contact_mismatch(mutation):
    ref, cand = _common_pair()
    run, before = cand["run"], _steps(cand)[3]
    if mutation == "missing_collision":
        run["collisions"].clear()
        cand["safe"] = True
    elif mutation == "different_frame":
        run["collisions"][0]["frame"] -= 1
    elif mutation == "different_roles":
        run["collisions"].pop(0)
    elif mutation == "seed":
        run["seed"] += 1
    elif mutation == "feedback":
        before["receipt"]["controller_memory_digest"] = "a"*64
    elif mutation == "observation":
        before["observation"]["ego"]["speed_mps"] = 12.
    elif mutation == "gear":
        before["receipt"]["u_applied"]["gear"] += 1
    elif mutation == "missing_gear":
        del before["receipt"]["u_applied"]["gear"]
    elif mutation == "scene":
        run["scene_contacts"].append(dict(frame=303, actor_id=3, other_actor_id=4))
    else:
        _brake(cand, 3)
    edge = matrix._couple_v4(ref, cand)
    assert edge.classification == "UNRESOLVED"
    assert not any((edge.primary_verified, edge.suffix_verified, edge.rescue_credit_allowed,
                    edge.retention_credit_allowed, edge.exposure_verified))
    with pytest.raises(ValueError):
        DirectEdgeEvidenceV4.from_dict(_redigest(dict(edge.to_dict(), primary_verified=True)))


def test_missing_contact_log_and_unknown_prefix():
    a, b = map(_contact, _common_pair())
    args = dict(strict_receipt=EpisodeCouplingOutcome(False, False, None, 4, "observation_mismatch"),
                ref_contact=a, cand_contact=b, scenario_identity_match=True, observations_match=True,
                earlier_scene_contact_mismatch=False, first_mismatch_tick=4, prefix_end_applied_frame=4)
    for change in (dict(ref_contact=replace(a, raw_events=None)), dict(cand_contact=replace(b, raw_events=None)),
                   dict(first_mismatch_tick=None), dict(prefix_end_applied_frame=3),
                   dict(earlier_scene_contact_mismatch=None), dict(scenario_identity_match=1)):
        assert build_direct_edge_evidence_v4(**dict(args, **change)).classification == "UNRESOLVED"


@pytest.mark.parametrize("after,censored", [(0, True), (39, True), (40, False), (41, False)])
def test_censoring_does_not_change_profile_contract(after, censored):
    profile = _contact(_row(500, [(5, 2)], ticks=5+after))
    original = profile.to_dict()
    info = contact_censoring_metadata(profile, observation_start_frame=500, last_applied_frame=505+after)
    assert info == dict(observed_post_contact_frames=after, right_censored=censored, terminal_frame_contact=not after)
    assert profile.to_dict() == original and not set(original).intersection(info)
    assert not contact_censoring_metadata(_contact(_row()), last_applied_frame=10)["right_censored"]


def test_final_row_requires_exact_completion_and_reports_unmatched_ticks():
    base, trial = _row(ticks=7), _row(ticks=5)
    metrics = trial["metrics"]
    info = telemetry.paired_observed_horizon_burden_diagnostics(base, trial, horizon_ticks=7)
    assert (info["base_ticks"], info["candidate_ticks"], info["paired_ticks"]) == (7, 5, 5)
    assert (info["unmatched_base_ticks"], info["unmatched_candidate_ticks"]) == (2, 0)
    assert info["C_completion"] == info["paired_observed_horizon_burden"] == 0.
    assert info["legacy_profile_burden"] == pytest.approx(2 / 7)
    assert telemetry.reference_motion(trial["run"]).completed is None
    assert matrix._motion_for_burden(trial).completed is True
    for field in ("completed", "timeout", "follower_tracking_ok", "geometric_completed"):
        for value in (None, int(metrics[field])):
            with pytest.raises(ValueError):
                telemetry.reference_motion_from_final_row(dict(trial, metrics=dict(metrics, **{field: value})))
    for field in ("completed", "timeout"):
        for source in (trial, trial["run"]):
            source[field] = not metrics[field]
            with pytest.raises(ValueError):
                telemetry.reference_motion_from_final_row(trial)
            del source[field]
    for change in (dict(completed=False), dict(geometric_completed=False),
                   dict(follower_tracking_ok=False), dict(timeout=True)):
        with pytest.raises(ValueError):
            matrix._couple_v4(base, dict(trial, metrics=dict(metrics, **change)))
    metrics.update(completed=False, follower_tracking_ok=False)
    trial["safe"] = False
    assert telemetry.paired_observed_horizon_burden_diagnostics(base, trial)["C_completion"] == 1.


def test_matrix_cli_and_registration_protocol_detection(tmp_path):
    args = matrix._matrix_parser().parse_args(["--protocol-version", "v4", "--partition", "selection_v4"])
    assert args.protocol_version == "v4"
    path = tmp_path / "registration.json"
    for reg in (dict(schema="overlay-registration-v4/1"), dict(protocol_version="v4"),
                dict(protocol_version=promotion.OVERLAY_PROTOCOL_V4_VERSION)):
        path.write_text(json.dumps(reg))
        assert matrix._overlay_protocol(path) == "v4"
        assert matrix._overlay_protocol(reg, args.protocol_version) == "v4"
        with pytest.raises(ValueError, match="conflicts"):
            matrix._overlay_protocol(reg, "v2")
    assert matrix._overlay_protocol(dict(schema="turn10-overlay-registration-v3/1")) == "v3"
    assert matrix._overlay_protocol(dict(schema="turn8-overlay-registration/1")) == "v2"


def test_registration_rejects_stage_1b_drafts_and_incomplete_geometry(stage1b, qualified):
    manifest = stage1b.manifest
    options = dict(qualified[0], stage="1B")
    reg = v4.build_overlay_registration_v4(manifest, **options)
    unsigned = {k: v for k, v in manifest.items() if k != "sha256"}
    draft = dict(unsigned, dry_run=True)
    # Recompute the outer digest so missing geometry must fail design verification.
    invalid = [draft, unsigned, reseal(dict(draft)), reseal(dict(stage="1B", scenarios=manifest["scenarios"]))]
    for field in ("corridors", "exclusion_proof"):
        invalid.append(reseal({k: v for k, v in unsigned.items() if k != field}))
    for doc in invalid:
        with pytest.raises(ValueError, match="Selection-v4"):
            v4.build_overlay_registration_v4(doc, **options)
        with pytest.raises(ValueError, match="Selection-v4"):
            v4.validate_overlay_registration_v4(reg, doc)


@pytest.mark.parametrize("stage,families", [("1A", 24), ("1B", 15)])
def test_prospective_registration_and_matched_roster(sources, stage, families, stage1b, qualified):
    manifest = build_manifest(sources, stage_mode="stage_1a_24") if stage == "1A" else stage1b.manifest
    names = (*v4.ROSTER_V4, "V4.2", "V5_full")
    options = dict(qualified[0], active_seals={**qualified[0]["active_seals"], **{
        n: canonical_digest(n) for n in names[-2:]}})
    projection = v4.project_selection_manifest_v4(manifest, stage=stage)
    assert projection["family_count"] == families
    assert projection["root_count"] == 4*families
    assert projection["cells_per_arm"] == 16*families
    for change in (dict(eligible_for_reselection=False), dict(scenarios=manifest["scenarios"][:-1]),
                   dict(corridors=[]), dict(schema="fresh-selection-v3/1"), dict(sha256="f"*64)):
        with pytest.raises(ValueError):
            v4.project_selection_manifest_v4(dict(manifest, **change), stage=stage)
    scenarios = deepcopy(manifest["scenarios"])
    scenarios[1]["mechanism"] = scenarios[0]["mechanism"]
    with pytest.raises(ValueError):
        v4.project_selection_manifest_v4(dict(manifest, scenarios=scenarios), stage=stage)
    if stage == "1A":
        with pytest.raises(ValueError, match="geometry replay"):
            v4.build_overlay_registration_v4(manifest, stage=stage, **options)
        return
    reg = v4.build_overlay_registration_v4(manifest, stage=stage, **options)
    assert reg["roster"] == list(names)
    assert v4.validate_overlay_registration_v4(reg, manifest) == reg
    for change in (dict(protocol_digest=promotion.OVERLAY_PROTOCOL_V3_DIGEST), dict(roster=reg["roster"][:-1]),
                   dict(active_seals=dict(reg["active_seals"], B0=reg["active_seals"]["B5"])),
                   dict(selection_public_key="00"*32)):
        with pytest.raises(ValueError):
            v4.validate_overlay_registration_v4(dict(reg, **change))
    missing = v4.adjudicate_stage1_v4(reg, manifest, {})
    assert missing["status"] == "STOP_INVALID_PANEL"
    for key in ("parent_improvement_families", "restored_emergency_safe_families",
                "verified_dual_reference_rescue_families"):
        assert missing[key] == []


def _v42_worker(tmp_path, name):
    """Issue the historical fixture's first feedback brake as a synthetic policy offer."""
    from unittest.mock import patch
    from hegel_contingency.track_s import TrackSPlanner

    propose = TrackSPlanner.propose
    extra = .1 if name == V else 0.
    brake = .2 * v4.ROSTER_V4.index(P if name == V else name) + extra

    def synthetic_offer(planner, observation):
        base = propose(planner, observation)
        return replace(base, brake=brake) if observation.decision_ns == 0 else base

    with patch.object(TrackSPlanner, "propose", synthetic_offer):
        return historical._synthetic_policy(tmp_path, "video_v3_cand0" if name == V else name, added_brake=extra)


def _alternate_v43_tree_files(folder):
    """An executable alternate tree with its own valid support, for substitution tests."""
    leaf = dict(mode="PREP", dv="LIGHT", lat="ZERO", duration="EARLY", gate="STANDARD")
    tree = dict(historical.EMPTY_TREE, library_version="v3", root=dict(leaf=leaf))
    towns = {str(i): f"Town{i%2}" for i in range(4)}
    samples = [dict(root_id=r, category=("tree",), region_id="", point=(200.*int(r), 100.*int(r)))
               for r in towns]
    support = historical.loop._fit_support(tree, samples, towns, "v3")
    return (historical.loop._write(folder / "empty_v3_T1_tree.json", tree),
            historical.loop._write(folder / "empty_v3_T1_support.json", support))


def _v43_worker(name, paths=None, *, brake_tick=0, ticks=None, ego_at=None, empty_route_tick=None):
    """Issue real worker receipts for the frozen policies and long emergency timeout."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from hegel_contingency.track_s import TrackSPlanner

    tree, revision, full = name not in (B, M, B5), name in ("V4.2", V5), name == V5
    arm = "HEGEL_TREE" if tree else name
    if paths is None:
        folder = screen.PROJECT / "docs/hegel_contingency/frozen_v4_3_artifacts"
        paths = (folder / "empty_v3_T1_tree.json", folder / "empty_v3_T1_support.json") if tree else (None, None)
    args = SimpleNamespace(tree_json=paths[0], leaf_support_json=paths[1], prior_model_json=None,
                           library_version={B: "v1", B5: "v2"}.get(name, "v3"),
                           rear_mode="hard_stop_legacy", clean_projection=False,
                           wait_mode="masked_wait", include_lane_geometry=True, revision_yield_bank=revision,
                           enable_owned_revision=revision, enable_protective_handoff=revision,
                           enable_track_memory=full, enable_v5_hidden_physics=full,
                           enable_v5_locus_latch=full, enable_v5_unified_initiation=full)
    config = matrix._policy_config(args, arm)
    seal = matrix.policy_seal(arm, config)
    worker = matrix._tree_worker() if tree else historical.UnifiedPolicyWorkerServer()
    ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="synthetic"))
    ego = historical.v4.logged_tick("B0")["observation"]["ego"]
    ego.update(lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75,
               relative_heading_rad=0., ego_half_length_m=2., ego_half_width_m=1.,
               ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0.,
               geometry_source="map", geometry_valid=True)
    propose = TrackSPlanner.propose
    brake = {V5: .7, P: .6, "V4.2": .5, B: 0., M: .2, B5: .4}[name]

    def synthetic_offer(planner, observation):
        base = propose(planner, observation)
        return replace(base, brake=brake) if observation.decision_ns == brake_tick * 50_000_000 else base

    decisions = []
    start = {B: 1000, M: 2000, B5: 3000}.get(name, 4000)
    with patch.object(TrackSPlanner, "propose", synthetic_offer):
        for i in range(ticks or (310 if name == M else 157)):
            state = dict(ego, **ego_at(i)) if ego_at else ego
            route = [] if i == empty_route_tick else [[10., 0.]]
            step = historical.make_step(i * 50_000_000, state, [], [], [], route, [])
            offer = worker.handle(step)
            receipt = worker.handle(dict(cmd="feedback", applied=dict(offer["u_selected"], gear=1)))
            decisions.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"],
                                  frame=start+i, applied_frame=start+i+1))
    run = dict(ack, config=config, decisions=decisions, actors=dict(ego=1, cross=2, rear=3), include_lane_geometry=True,
               prehistory_s=3.5, follower_cohort=COHORT, versions=dict(client="0.9.15", server="0.9.15"))
    matrix._verify_v43_tree_settings(name, config, receipt_or_seal=run)
    return run, seal, paths


def _v43_workers():
    return {name: _v43_worker(name) for name in v4.ROSTER_V4_3}


def _snapshots_v43(start, ticks, rear_speed):
    """Mirror Episode.tick's timestamp and actor IDs, poses and velocities."""
    def snapshot(i):
        frame, elapsed = start+i, i*matrix.fixtures.DT
        rows = [dict(frame=frame, actor_id=actor, x=13.*elapsed + offset, y=0., z=.5,
                     extent=[2., 1., .8], box_offset=[0., 0., .3],
                     vx=rear_speed if actor == 3 else 13., vy=0., vz=0., yaw=0., pitch=0., roll=0.)
                for actor, offset in enumerate((0., 20., -25.5, 30.), 1) if actor != 3 or rear_speed]
        return dict(frame=frame, timestamp=frame*matrix.fixtures.DT, actors=rows)

    return [snapshot(i) for i in range(ticks+1)]


def _place_terminal_v43(run, root, regime, snapshots, completed):
    """Keep the whole synthetic approach on the registered extended route."""
    role = dict(occ_ped_dart="pedestrian", lead_hard_brake="lead", adj_cut_in="cut_in", occ_cross_emerg="cross")
    actors = {"ego": 1, role[root["mechanism"]]: 2, "van": 4}
    rear = regime in matrix.REAR_DELAYS
    if rear:
        actors["rear"] = 3
    extension = root["upstream_extension"]
    points = list(extension["route"]) + list(root["route"])
    x, y, z = points[9]
    yaw = (list(extension["rotations"]) + list(root["rotations"]))[9][1]
    reference = 5. * len(extension["route"])
    position = reference + (57. if completed else 40.)
    physics = matrix._root_physics(root)
    speed = physics["rear_speed_mps"] if rear else None
    start, ticks = run["decisions"][0]["frame"], len(run["decisions"])
    origin = reference - physics["ego_speed_mps"] * run["prehistory_s"]
    base = start, ticks, speed
    key = root["corridor_uid"], base, origin, position
    if key not in snapshots:
        # Share the non-ego templates in the 12,000-arm certification fixture.
        if base not in snapshots:
            snapshots[base] = _snapshots_v43(*base)
        samples, path, _ = matrix._route_geometry_v43(dict(root=root, run=run))
        snapshots[key] = []
        for i, frame in enumerate(snapshots[base]):
            station = origin + (position - origin) * i / ticks
            _, (px, py, pz) = matrix._ego_station(points, station)
            ego, *others = frame["actors"]
            # Worker packets report zero relative heading, including on curved sections.
            heading = path[matrix._nearest_waypoint_v43(samples, (px, py, pz+.5))].rotation.yaw
            ego = dict(ego, x=px, y=py, z=pz+.5, yaw=heading, vx=physics["ego_speed_mps"])
            if rear:
                distance = 4. + 21.5
                others[1] = dict(others[1], x=px-distance*math.cos(math.radians(heading)),
                                 y=py-distance*math.sin(math.radians(heading)), z=pz+.5, yaw=heading)
            snapshots[key].append(dict(frame, actors=[ego, *others]))
    frames = snapshots[key].copy()
    frames[-1] = deepcopy(frames[-1])
    frames[-1]["actors"][0].update(x=x+position*math.cos(math.radians(yaw)), y=y+position*math.sin(math.radians(yaw)),
                                    z=z+.5, yaw=yaw)
    run.update(actors=actors, reference_m=reference, snapshots=frames, include_lane_geometry=True)


def _worker_episodes(workers, manifest, partition, *, registration=None):
    episodes = {}
    source = "dev_criticality" if partition == "dev_stress" else partition
    v43 = "V5_full" in workers
    if v43:
        pins = v4._attempt_pins(registration or dict(protocol_version=V43), partition)
        # Share one genuine worker transcript per arm and registered cruise speed.
        transcripts = {(name, 13.): run["decisions"][:157] for name, (run, _, _) in workers.items()}
        snapshots = {name: {} for name in workers}
    for root in matrix._partition_roots(manifest, source):
        uid = root["root_id"]
        if partition == "dev_criticality" and uid in screen.FROZEN_CRITICALITY_EXCLUSIONS:
            continue
        for regime in v4._regimes(partition):
            key = f"{uid}/{regime}/exogenous"
            panel = episodes[key] = {}
            for name, (template, seal, _) in workers.items():
                if name == P and partition in v4._STAGES[1:]:
                    continue
                start = template["decisions"][0]["frame"]
                cohort = COHORT
                timeline = dict(observation_start_frame=start, follower_cohort=cohort,
                                rear_response_delay_s=matrix._response_delay(regime, cohort),
                                ego_brake_frame=None, rear_brake_frame=None,
                                rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
                hit = regime == "E" and (name in (B, P) or name == M and (partition != "selection_v4" or uid >= 4))
                run = dict(template, timeline=timeline, seed=matrix.fixtures.SEED + uid, follower_cohort=cohort,
                           source_manifest_digest=manifest["sha256"], snapshots=[dict(frame=start+157)],
                           collisions=[dict(frame=start+75, other_actor_id=2)] if hit else [], scene_contacts=[],
                           **{k: root[k] for k in ("criticality_profile", "criticality_stratum") if k in root})
                metrics = _row()["metrics"]
                if v43:
                    speed = matrix._root_physics(root)["ego_speed_mps"]
                    if (name, speed) not in transcripts:
                        state = dict(speed_mps=speed, speed_limit_mps=speed)
                        transcripts[name, speed] = _v43_worker(name, ticks=157, ego_at=lambda i: state)[0]["decisions"]
                    if name == M and partition == "certification" and key == "0/E/exogenous":
                        assert hit and len(run["decisions"]) == 310
                        metrics.update(geometric_completed=False, completed=False, timeout=True)
                    else:
                        run["decisions"] = transcripts[name, speed]
                    ticks = len(run["decisions"])
                    metrics.update(ticks=ticks, horizon_seconds=ticks * matrix.fixtures.DT)
                    _place_terminal_v43(run, root, regime, snapshots[name], metrics["completed"])
                    timeline["rear_stop_frame"] = None
                    timeline["ego_brake_frame"] = next((d["frame"] for d in run["decisions"]
                                                        if d["receipt"]["u_applied"]["brake"] > .01), None)
                panel[name] = dict(root_id=uid, root=root, mechanism=root["mechanism"], status="PASS",
                                   attempt_uid=f"{partition}/{key}/{name}", regime=regime, timing="exogenous",
                                   safe=not hit, run=run, arm=template["arm"], seal=seal, metrics=metrics)
                if v43:
                    matrix._bind_attempt_protocol_v4(panel[name], pins, stamp=True)
    return episodes


def _panel_manifests(episodes, tmp_path=None, *, previous=()):
    records = []
    for name in next(iter(episodes.values())):
        rows = [row for arm, row in previous if arm == name]
        rows.extend(panel[name] for panel in episodes.values())
        shard = _producer_records(rows)
        records.append(shard)
        if tmp_path:
            path = matrix._attempt_manifest_path_v4(tmp_path / f"{name}.jsonl")
            path.write_text("".join(matrix.encode_msg(record) for record in shard))
    return records


@pytest.fixture(scope="module")
def worker_backend(tmp_path_factory):
    """Share the strict native backend while keeping each protocol's anchors local."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HC_NATIVE_CACHE_DIR", str(tmp_path_factory.mktemp("v4_native")))
        patch.setenv("HC_LATTICE_BACKEND", "c99_lattice_v1")
        patch.setenv("HC_REQUIRE_NATIVE_BACKEND", "1")
        yield


def _cache_worker_traces(patch):
    # Replay identical immutable decision lists once. All clocks, contacts,
    # direct comparisons, attempts and burdens are reconstructed per cell.
    replay, checked = matrix._trace, {}

    def cached(decisions, *args, **kwargs):
        key = id(decisions), args, tuple(kwargs.items())
        if key not in checked:
            checked[key] = decisions, replay(decisions, *args, **kwargs)
        return checked[key][1]

    patch.setattr(matrix, "_trace", cached)


def _qualify_workers(workers, docs, stress, receipt, version):
    seals = {name: matrix._recorded_seal(run["arm"], run, seal).digest()
             for name, (run, seal, _) in workers.items()}
    plan = workers[B][1]
    options = dict(active_seals=seals, selection_public_key=PUBLIC_KEY, executable_commit=plan["code_commit"],
                   native_backend_seal=plan["native_backend"], follower_cohort=COHORT,
                   runtime_dependency_digest=screen.compute_runtime_dependency_digest_v3(screen.PROJECT))
    if version == promotion.OVERLAY_PROTOCOL_V4_3_VERSION:
        options["protocol_version"] = version
    receipts = {}
    for panel, doc in (("dev_criticality", docs["dev_criticality_v1"]), ("discover", docs["dev_manifest_v2"]),
                       ("dev_stress", stress)):
        episodes = _worker_episodes(workers, doc, panel)
        receipts[panel] = v4.evaluate_dev_qualification_v4(
            panel, doc, episodes, attempt_manifest=_panel_manifests(episodes), signing_key=KEY, **options)
        assert receipts[panel]["status"] == "QUALIFIED_STANDALONE_OVERLAY", receipts[panel]["failed_gates"]
    return dict(options, dev_qualification_receipts=receipts, external_geometry_replay_receipt=receipt), workers


@pytest.fixture(scope="module")
def _v42_panels(tmp_path_factory, worker_backend, stage1b):
    """Historical synthetic geography has its own external stress and geometry pins."""
    worker_runtime = tmp_path_factory.mktemp("v4_workers")
    workers = {name: _v42_worker(worker_runtime, name) for name in v4.ROSTER_V4}
    docs = geometry.source_documents()
    critical = docs["dev_criticality_v1"]
    opened = [c for i, c in enumerate(critical["corridors"]) if c["partition"] == "dev_criticality"
              and i * 4 not in screen.FROZEN_CRITICALITY_EXCLUSIONS]
    stress = v4.critical.build_manifest_criticality_v1(
        opened[:18], excluded_manifest=docs["dev_manifest_v2"], n_dev=18, n_replication=0)
    receipt = v4.canonical_geometry_receipt_v4(_crossval(stage1b, stage1b.probe))
    with pytest.MonkeyPatch.context() as patch:
        _cache_worker_traces(patch)
        patch.setattr(v4, "_STRESS_PIN", matrix.dev_stress_manifest_pin(stress))
        return _qualify_workers(workers, docs, stress, receipt, promotion.OVERLAY_PROTOCOL_V4_2_VERSION)


def _synthetic_v42_anchors(patch, panels):
    # These pins must never affect the production Stage 1B rehearsal.
    options, _ = panels
    pin = v4.selection_v4.geometry_evidence_bundle_v4(options["external_geometry_replay_receipt"])
    patch.setattr(v4.selection_v4, "_committed_geometry_evidence_v4", lambda _: pin)
    patch.setattr(v4, "_STRESS_PIN", dict(options["dev_qualification_receipts"]["dev_stress"]["dev_stress_manifest_pin"]))
    _cache_worker_traces(patch)


@pytest.fixture
def qualified(monkeypatch, _v42_panels):
    _synthetic_v42_anchors(monkeypatch, _v42_panels)
    return _v42_panels


def test_v42_registered_follower_covers_whole_panel_and_interrupted_attempts(stage1b, qualified):
    options, workers = qualified
    manifest = stage1b.manifest
    reg = v4.build_overlay_registration_v4(manifest, stage="1B", **options)
    assert reg["follower_cohort"] == COHORT
    with pytest.raises(ValueError, match="follower cohort"):
        v4.preflight_overlay_v4("selection_v4", registration=reg, follower_cohort="nonresponsive")
    with pytest.raises(ValueError, match="receipt binding"):
        v4.validate_overlay_registration_v4(dict(reg, follower_cohort="late_attentive"))
    roots = {k: v for k, v in v4._roots(manifest, "selection_v4").items() if 4 <= int(k) < 12}
    episodes = {k: v for k, v in _worker_episodes(workers, manifest, "selection_v4").items()
                if k.split("/")[0] in roots}
    first = episodes["4/E/exogenous"][B]
    failed = dict(first, attempt_uid="interrupted", status="FAIL",
                  run=dict(collisions=[], scene_contacts=[], follower_cohort=COHORT))

    def collect():
        previous = [(B, failed)]
        ledgers = _panel_manifests(episodes, previous=previous)
        return v4._collect(reg, "selection_v4", roots, [*previous, *v4._raw_rows(episodes)],
                           attempt_manifest=ledgers)[0]

    assert v4._score(collect())["status"] == "PASSED_SELECTION_V4"
    failed["run"]["follower_cohort"] = "late_attentive"
    with pytest.raises(ValueError, match="follower cohort"):
        collect()
    # R is internally matched on every arm. Its cohort still differs from
    # the remaining regimes, even after the standalone FAIL is corrected.
    for key, panel in episodes.items():
        if "/R/" in key:
            for row in panel.values():
                row["run"]["follower_cohort"] = "nonresponsive"
                row["run"]["timeline"].update(follower_cohort="nonresponsive", rear_response_delay_s=None)
    for cohort in ("late_attentive", COHORT):
        failed["run"]["follower_cohort"] = cohort
        with pytest.raises(ValueError, match="follower cohort"):
            collect()


def test_v42_resumed_shard_continues_the_producer_chain(tmp_path):
    path = tmp_path / "shard.jsonl"
    rows, cells = _retry_history_v42()
    ledger = matrix._AttemptLedgerV4()
    record = ledger.record(rows[0])
    path.write_text(matrix.encode_msg(rows[0]))
    companion = matrix._attempt_manifest_path_v4(path)
    with pytest.raises(ValueError, match="missing producer"):
        matrix._completed(path, True, {}, protocol_version="v4", cohort=COHORT)
    companion.write_text(matrix.encode_msg(record))
    resumed = matrix._AttemptLedgerV4()
    assert matrix._completed(path, True, {}, cohort=COHORT, attempt_ledger=resumed) == (set(), {})
    records = [record, *(resumed.record(row) for row in rows[1:])]
    assert records[1]["attempt_index"] == 2 and records[1]["previous_attempt_uid"] == "interrupted"
    assert records[-1]["total_attempts_recorded"] == 4
    assert screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records)[0].keys() == cells
    path.write_text("")
    with pytest.raises(ValueError, match="orphan producer"):
        matrix._completed(path, True, {}, protocol_version="v4", cohort=COHORT)


@pytest.mark.parametrize("status", ["FAIL", "DISCARDED", "PASS"])
def test_v42_resumed_shard_rejects_mixed_followers_before_skipping_retries(tmp_path, status):
    path = tmp_path / "attempts.jsonl"
    row = dict(root_id=0, regime="T", timing="exogenous", arm=B, status=status, attempt_uid="retry",
               run=dict(follower_cohort="late_attentive", collisions=[], scene_contacts=[]))
    record, = _producer_records([row])
    matrix._attempt_manifest_path_v4(path).write_text(matrix.encode_msg(record))
    path.write_text(matrix.encode_msg(row))
    with pytest.raises(ValueError, match="follower cohort"):
        matrix._completed(path, True, {}, protocol_version="v4", cohort=COHORT)


def test_matched_worker_panel_signed_selection_and_replay(tmp_path, monkeypatch, stage1b, qualified):
    options, workers = qualified
    manifest = stage1b.manifest
    reg = v4.build_overlay_registration_v4(manifest, stage="1B", **options)
    episodes = _worker_episodes(workers, manifest, "selection_v4")
    manifests = _panel_manifests(episodes, tmp_path)
    first = episodes["0/E/exogenous"]
    first[B]["metrics"]["completed"] = 1
    assert v4.adjudicate_stage1_v4(reg, manifest, episodes, attempt_manifest=manifests)["status"] == "STOP_INVALID_PANEL"
    first[B]["metrics"]["completed"] = True
    registration, design = tmp_path / "registration.json", tmp_path / "design.json"
    key, summary = tmp_path / "seed.bin", tmp_path / "summary.json"
    registration.write_text(json.dumps(reg))
    design.write_text(json.dumps(manifest))
    key.write_bytes(KEY)
    flags = ["--incremental-overlay", "--partition", "selection_v4", "--registration-json", str(registration),
             "--manifest-v4", str(design)]
    # The synthetic policy seals were built in this interpreter.
    monkeypatch.setattr(matrix, "_same_worker_runtime", lambda _: True)
    assert matrix.main([*flags, "--protocol-version", "v4", "--preflight-only",
                        "--arms", "B0", "--library-version", "v3"]) == 0
    with pytest.raises(ValueError, match="follower cohort"):
        matrix.main([*flags, "--preflight-only", "--arms", "B0", "--library-version", "v3",
                     "--follower-cohort", "late_attentive"])
    # Dispatch all five matched shards with automatic protocol detection.
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: (panel[path.stem] for panel in episodes.values()))
    assert matrix.main([*flags, "--aggregate-only", "--signing-key-file", str(key), "--summary-json", str(summary),
                        "--in-jsonl", *(str(tmp_path / f"{name}.jsonl") for name in reg["roster"])]) == 0
    report = json.loads(summary.read_text())
    assert report["status"] == "PASSED_SELECTION_V4", report["invalid_evidence"]
    assert report["winner_name"] == V and report["LostT1"] == 0
    assert report["git_shas"] == {n: r["seal"]["code_commit"] for n, r in first.items()}
    assert len(report["parent_improvement_families"]) == 15
    assert report["restored_emergency_safe_families"] == [manifest["scenarios"][0]["family_uid"]]
    assert len(report["verified_dual_reference_rescue_families"]) == 14
    assert all(counts["STRICT_CAUSAL"] == 240 for counts in report["direct_pair_couplings"].values())
    options = dict(selection_manifest=manifest, episodes=episodes, attempt_manifest=manifests,
                   expected_lock_digest=report["selection_lock_digest"])
    assert v4.validate_selection_lock_v4(json.loads(json.dumps(report)), reg, **options)["winner_name"] == V
    with pytest.raises(ValueError, match="digest"):
        v4.validate_selection_lock_v4(dict(report, LostT1=1), reg, **options)
    bad = dict(report, signature="0"*128)
    bad.pop("selection_lock_digest")
    bad["selection_lock_digest"] = canonical_digest(bad)
    with pytest.raises(ValueError, match="signature"):
        v4.validate_selection_report_v4(bad, reg, selection_manifest=manifest, episodes=episodes)
    first[P]["run"]["seed"] += 1
    with pytest.raises(ValueError, match="replay"):
        v4.validate_selection_lock_v4(report, reg, **options)


def _cell(family, *, hits=(B, M, P), regime="E", burden=0., timeout=None, ticks=10, roster=v4.ROSTER_V4,
          contacts=None):
    rows, arms = {}, {}
    candidate = roster[-1]
    for index, name in enumerate(roster):
        events = (contacts or {}).get(name, [(4, 2)] if name in hits else [])
        row = rows[name] = _row(100*index, events, ticks=ticks)
        if timeout == name:
            row["safe"] = False
            row["metrics"].update(timeout=True, completed=False, geometric_completed=False)
        for u in _steps(row)[0]["receipt"].values():
            u["brake"] = index / 10
        profile = _contact(row)
        arms[name] = dict(ticks=ticks, safe=row["safe"], legal=True, timeout=timeout == name, follower_tracking_ok=True,
                          completed=row["metrics"]["completed"], contact_profile=profile,
                          rescue_eligible=bool(profile.event_count),
                          censoring=contact_censoring_metadata(profile, last_applied_frame=ticks))
    edges = {k: matrix._couple_v4(rows[a], rows[b]) for k, (a, b) in v4._direct_pairs(candidate).items()}
    return dict(family_uid=family, regime=regime, arms=arms, edges=edges,
                burden=dict(legacy_profile_burden=burden, C_completion=float(not arms[candidate]["completed"])))


V5 = "V5_full"
V43 = promotion.OVERLAY_PROTOCOL_V4_3_VERSION


def _cell_v43(regime, *, hits=(), timeout=None, selection=False, family="a", burden=0., contacts=None):
    ticks = matrix._max_ticks(3.5) if timeout else 157
    cell = _cell(family, hits=hits, regime=regime, burden=burden, timeout=timeout, ticks=ticks, roster=v4.ROSTER_V4_3,
                 contacts=contacts)
    for index, arm in enumerate(cell["arms"].values()):
        start = 100 * index
        impact = arm["contact_profile"].first_tick
        cutoff = start + impact if regime in matrix.REAR_DELAYS and impact is not None else None
        arm.update(observation_start_frame=start, last_applied_frame=start+ticks, terminal_snapshot_frame=start+ticks,
                   terminal_frame=start+ticks, terminal_actor_evidence_ok=True, horizon_seconds=ticks*matrix.fixtures.DT,
                   terminal_reason="timeout" if arm["timeout"] else "completed",
                   expected_actor_ids=[1, 2, 3, 4], terminal_actor_ids=[1, 2, 3, 4], ego_actor_id=1,
                   missing_actor_ids=[], route_exited=False, route_exit_frame=None,
                   route_position_m=40. if arm["timeout"] else 57., route_lateral_m=0., route_forward_waypoints_in_30m=5,
                   rescue_eligible=impact is not None and not arm["censoring"]["right_censored"],
                   first_scene_collision_frame=None, ego_brake_frame=None, rear_brake_frame=None, rear_stop_frame=None,
                   tracking_cutoff_frame=cutoff, rear_first_scene_contact_frame=None,
                   follower_cutoff_frame=start+ticks if regime in matrix.REAR_DELAYS and impact is None else cutoff,
                   rear_stop_speed_mps=None,
                   max_ticks=matrix._max_ticks(3.5))
    cell["burden"].update(legacy_speed_deficit=burden, legacy_effort=0., full_horizon_scalar=burden + .02)
    if not selection:
        del cell["arms"][P], cell["edges"]["parent_to_candidate"]
    return cell


@pytest.fixture
def final_v43():
    return {f"0/{r}/exogenous": _cell_v43(r, hits=(B, M) if r == "E" else ()) for r in cert.REGIMES}


def _final_score(ledger):
    return v4._score(ledger, "certification", protocol_version=V43)


@pytest.fixture(scope="module")
def one_root_v43(worker_backend):
    """One open DEV root exercises real resets, feedback, clocks and the compact ledger."""
    workers = _v43_workers()
    workers["V4.2"] = _v43_worker("V4.2", workers[P][2])
    seals = {name: matrix._recorded_seal(run["arm"], run, plan).digest()
             for name, (run, plan, _) in workers.items()}
    plan = workers[B][1]
    reg = dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
               active_seals=seals, executable_commit=plan["code_commit"], native_backend_seal=plan["native_backend"],
               follower_cohort=COHORT, selection_public_key=PUBLIC_KEY, runtime_dependency_digest="d"*64)
    extension = dict(route=[[x, 0., 0.] for x in range(-45, 5, 5)], rotations=[[0., 0., 0.]]*10,
                     lane_widths=[3.5]*10)
    corridor = dict(corridor_uid="1", family_uid="a", upstream_extension=extension,
                    route=[[x, 0., 0.] for x in range(5, 131, 5)], rotations=[[0., 0., 0.]]*26,
                    lane_widths=[3.5]*26)
    manifest = dict(sha256="c"*64, corridors=[corridor],
                    scenarios=[dict(corridor_uid="1", partition="discover", root_id=0, mechanism="occ_ped_dart")])
    reg["selection_manifest"] = dict(exclusion_sources=dict(dev_manifest_v2=manifest))
    return reg, _worker_episodes(workers, manifest, "discover")


@pytest.fixture
def raw_collision_v43(one_root_v43):
    reg, episodes = one_root_v43
    row = deepcopy(episodes["0/E_R/exogenous"][M])
    row["safe"] = False
    run = row["run"]
    run.update(collisions=[dict(frame=2075, other_actor_id=2)], post_collision_route_exit=True,
               post_collision_route_exit_frame=2157)
    run["snapshots"][-1]["actors"][0].update(x=102.05, y=1., yaw=90.)
    run["timeline"].update(first_collision_frame=2075, tracking_cutoff_frame=2075, rear_brake_frame=2050)
    # A one-tick brake followed by the writer's bounded return to cruise.
    run["snapshots"][24]["actors"][2]["x"] += 4.  # 17.5 m perceived at tick 50.
    for snapshot, speed in zip(run["snapshots"][51:54], (13.75, 13.85, 13.95)):
        snapshot["actors"][2]["vx"] = speed
    row["metrics"].update(completed=False, geometric_completed=False, legal=False)

    def evidence():
        return v4._arm_evidence(matrix, reg, M, row, row["root"], "E_R")[1]

    valid = evidence()
    assert valid["rescue_eligible"] and not v4._final_arm_issues(M, valid, "E_R", V5)
    return row, valid, evidence


@pytest.mark.parametrize("defect", ["truncated", "stale_exit", "stale_duration", "frames_only",
                                    "nan_pose", "missing_ego", "no_exit"])
def test_t17_truncated_collision_is_invalid(raw_collision_v43, final_v43, defect):
    row, compact, evidence = raw_collision_v43
    run = row["run"]
    if defect in ("truncated", "stale_exit"):
        run["post_collision_route_exit_frame"] = 2310
        if defect == "truncated":
            row["metrics"]["horizon_seconds"] = 15.5
        compact["terminal_frame"] = 2310
    elif defect == "stale_duration":
        run["timeline"]["duration_s"] = compact["horizon_seconds"] = 15.5
    elif defect == "no_exit":
        del run["post_collision_route_exit_frame"], run["post_collision_route_exit"], compact["terminal_reason"]
    else:
        if defect == "frames_only":
            run["snapshots"] = [dict(frame=s["frame"]) for s in run["snapshots"]]
        elif defect == "missing_ego":
            run["snapshots"][-1]["actors"].pop(0)
        else:
            run["snapshots"][-1]["actors"][0]["x"] = float("nan")
        compact["terminal_actor_evidence_ok"] = False
    with pytest.raises(ValueError):
        evidence()
    key = "0/E_R/exogenous"
    final_v43[key]["arms"][M] = compact
    result = _final_score(final_v43)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert [key, M, "incomplete_final_trajectory"] in result["invalid_evidence"]


@pytest.mark.parametrize("field,frame", [
    ("rear_brake_frame", 2500), ("rear_brake_frame", 2074), ("rear_stop_frame", 2075),
    ("tracking_cutoff_frame", 2076)])
def test_t17_impossible_preimpact_tracking_rejects_rescue(raw_collision_v43, final_v43, field, frame):
    row, compact, evidence = raw_collision_v43
    matrix._check_follower_v4(row, COHORT)
    row["run"]["timeline"][field] = frame
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    invalid = evidence()
    assert not invalid["follower_tracking_ok"] and not invalid["rescue_eligible"]
    assert "unverified_follower_tracking" in v4._final_arm_issues(M, invalid, "E_R", V5)
    key = "0/E_R/exogenous"
    compact[field] = frame  # Keep the stale positive tracking and rescue bits.
    final_v43[key]["arms"][M] = compact
    result = _final_score(final_v43)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert [key, M, "unverified_follower_tracking"] in result["invalid_evidence"]


def test_r2_rear_stop_requires_order_and_measured_rest(raw_collision_v43):
    row, compact, evidence = raw_collision_v43
    run = row["run"]
    timeline = run["timeline"]
    assert timeline["rear_brake_frame"] == 2050
    timeline["rear_stop_frame"] = 2001
    assert matrix._rear_snapshot_speed(run, 2001) == matrix._rear_snapshot_speed(run, 2050) == 14.
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    invalid = evidence()
    assert not invalid["follower_tracking_ok"] and not invalid["rescue_eligible"]
    # A plausible signed stop speed cannot undo an inverted chronology.
    compact.update(rear_stop_frame=2001, rear_stop_speed_mps=0.)
    assert "unverified_follower_tracking" in v4._final_arm_issues(M, compact, "E_R", V5)
    timeline["rear_stop_frame"] = 2060
    assert not evidence()["follower_tracking_ok"]  # Ordered, still moving.
    timeline["rear_brake_frame"] = None
    assert not evidence()["follower_tracking_ok"]
    timeline["rear_brake_frame"] = 2050
    state = next(actor for actor in run["snapshots"][60]["actors"] if actor["actor_id"] == run["actors"]["rear"])
    state.update(vx=0., vz=.1)
    assert not evidence()["follower_tracking_ok"]
    state["vz"] = .099
    stopped = evidence()
    # Below the speed threshold, but ten ticks cannot take a 14 m/s target to rest.
    assert not stopped["follower_tracking_ok"] and stopped["rear_stop_speed_mps"] == .099
    timeline.update(rear_brake_frame=2050, rear_stop_frame=None)
    state.update(vx=14., vz=0.)
    for snapshot in run["snapshots"][51:54]:
        rear = next(actor for actor in snapshot["actors"] if actor["actor_id"] == run["actors"]["rear"])
        rear["vx"] = matrix._root_physics(row["root"])["rear_speed_mps"]
    assert not evidence()["follower_tracking_ok"]  # No drop or cumulative loss at the claimed onset.


def test_r2_rear_as_other_actor_sets_preimpact_cutoff(raw_collision_v43):
    row, compact, evidence = raw_collision_v43
    run = row["run"]
    other_role = next(role for role, actor in run["actors"].items() if actor == 2)
    run["scene_contacts"] = [dict(frame=2040, actor_id=2, actor_role=other_role,
                                  other_actor_id=run["actors"]["rear"], other_role="rear", raw_event_count=1)]
    assert matrix._first_rear_scene_contact(run) == 2040
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    invalid = evidence()
    assert invalid["rear_first_scene_contact_frame"] == invalid["follower_cutoff_frame"] == 2040
    assert not invalid["follower_tracking_ok"] and not invalid["rescue_eligible"]
    compact.update(rear_first_scene_contact_frame=2040, first_scene_collision_frame=2040)
    assert "unverified_follower_tracking" in v4._final_arm_issues(M, compact, "E_R", V5)
    run["timeline"].update(first_scene_collision_frame=2040, tracking_cutoff_frame=2040)
    assert not evidence()["follower_tracking_ok"]  # The 2050 onset still belongs to impact dynamics.
    run["timeline"]["rear_brake_frame"] = None
    valid = evidence()
    assert valid["follower_tracking_ok"] and valid["follower_cutoff_frame"] == 2040


def test_r3_pre_response_stop_without_braking(raw_collision_v43):
    row, compact, evidence = raw_collision_v43
    run = row["run"]
    timeline = run["timeline"]
    timeline.update(rear_brake_frame=None, rear_stop_frame=2001)
    run["snapshots"][24]["actors"][2]["x"] -= 4.
    for snapshot in run["snapshots"][51:54]:
        snapshot["actors"][2]["vx"] = 14.
    run["snapshots"][1]["actors"][2]["vx"] = 0.
    assert timeline["rear_response_delay_s"] == 1.3
    assert [matrix._rear_snapshot_speed(run, f) for f in range(2000, 2003)] == [14., 0., 14.]
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    invalid = evidence()
    assert not invalid["follower_tracking_ok"] and not invalid["rescue_eligible"]
    compact.update(rear_brake_frame=None, rear_stop_frame=2001, rear_stop_speed_mps=0.)
    assert "unverified_follower_tracking" in v4._final_arm_issues(M, compact, "E_R", V5)
    timeline["rear_stop_frame"] = None
    assert not evidence()["follower_tracking_ok"]  # Erasing the stop cannot hide the speed excursion.
    run["snapshots"][1]["actors"][2]["vx"] = 14.
    assert evidence()["follower_tracking_ok"]
    timeline.update(ego_brake_frame=None, rear_stop_frame=2060)
    run["snapshots"][60]["actors"][2]["vx"] = 0.
    assert not evidence()["follower_tracking_ok"]


def test_r2_signed_rear_chronology(signed_dev_replay_v43):
    ledger, replay, _ = signed_dev_replay_v43
    arm = ledger["0/E_R/exogenous"]["arms"][M]
    for change in (dict(rear_stop_frame=2001, rear_stop_speed_mps=0., rear_brake_frame=2050),
                   dict(rear_stop_frame=2060, rear_stop_speed_mps=13.),
                   dict(follower_cutoff_frame=2075), dict(rear_first_scene_contact_frame=2040)):
        changed = deepcopy(ledger)
        changed["0/E_R/exogenous"]["arms"][M] = dict(arm, **change)
        with pytest.raises(ValueError, match="unverified v4/3 follower evidence"):
            replay(changed)


def test_t17_raw_protocol_conflict(raw_collision_v43):
    row, _, evidence = raw_collision_v43
    row["protocol_version"] = "overlay-protocol-v4/99"
    row["run"]["protocol_version"] = promotion.OVERLAY_PROTOCOL_V4_2_VERSION
    with pytest.raises(ValueError, match="protocol"):
        evidence()


def test_r2_frozen_worker_identity_v43(one_root_v43):
    reg, episodes = one_root_v43
    panel = episodes["0/N/exogenous"]
    pins = promotion.OVERLAY_PROTOCOL_V4_3_SPEC["frozen_workers"]
    assert {name: row["seal"]["settings"] for name, row in panel.items()} == pins["settings"]
    assert {name: row["run"]["settings_digest"] for name, row in panel.items()} == pins["settings_digest"]
    plans = [(r["arm"], r["run"]["config"], r["seal"]) for r in panel.values()]
    result = matrix._preflight_seals(plans, "discover", None, protocol_version=V43, plan_labels=list(panel))
    assert result.pop("reset_digests") == [reg["active_seals"][name] for name in panel]
    assert result == dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
                          registration_digest=None)
    parent = dict(plan=panel[P]["seal"], reset=panel[P]["run"])
    for name in (B, M, B5, "V4.2"):
        assert v4._frozen_role_seal(name, parent) == reg["active_seals"][name]
    for name, row in panel.items():
        config = row["run"]["config"]
        for key, value in (("ego_delay_s", .9), ("follower_tail", False), ("follower_brake_mps2", 6.),
                           ("follower_delay_s", 2.), ("thresholds", {}), ("unknown_switch", False)):
            with pytest.raises(ValueError, match="worker configuration"):
                matrix._verify_v43_tree_settings(name, dict(config, **{key: value}), receipt_or_seal=row["run"])


def test_r2_v43_dev_batch_preflight_pins_before_resume(tmp_path, monkeypatch, worker_backend):
    design = tmp_path / "dev.json"
    design.write_text("{}")
    manifest = dict(sha256="c"*64, corridors=[dict(corridor_uid="1", family_uid="a")],
                    scenarios=[dict(corridor_uid="1", partition="discover", root_id=0, mechanism="lead_hard_brake")])
    monkeypatch.setattr(matrix, "_v2_manifest", lambda *_: manifest)
    seen = []

    def completed(*args, protocol_pins, **kwargs):
        seen.append(protocol_pins)
        return set(), {}

    monkeypatch.setattr(matrix, "_completed", completed)
    folder = screen.PROJECT / "docs/hegel_contingency/frozen_v4_3_artifacts"
    row = dict(label=P, arm="HEGEL_TREE", out_jsonl=str(tmp_path / "parent.jsonl"),
               wait_mode="masked_wait", tree_json=str(folder / "empty_v3_T1_tree.json"),
               leaf_support_json=str(folder / "empty_v3_T1_support.json"))
    batch = tmp_path / "batch.json"
    args = ["--preflight-only", "--retain-dev-retries", "--partition", "discover",
            "--manifest-v2", str(design), "--arm-batch-json", str(batch)]
    batch.write_text(json.dumps(dict(schema="arm-batch/1", entries=[row])))
    assert matrix.main(args) == 0
    assert seen == [dict(protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
                         registration_digest=None)]
    batch.write_text(json.dumps(dict(schema="arm-batch/1", entries=[dict(row, include_lane_geometry=False)])))
    with pytest.raises(ValueError, match="include_lane_geometry"):
        matrix.main(args)
    tree, support = _alternate_v43_tree_files(tmp_path)
    row.update(tree_json=str(tree), leaf_support_json=str(support))
    batch.write_text(json.dumps(dict(schema="arm-batch/1", entries=[row])))
    with pytest.raises(ValueError, match="worker rejected overlay preflight"):
        matrix.main([*args, "--protocol-version", V43])
    assert len(seen) == 1


def test_r2_v43_rejects_refreshed_seals_for_joint_substitution_and_changed_braking(one_root_v43, tmp_path):
    reg, episodes = one_root_v43
    panel = episodes["0/N/exogenous"]
    tree, support = _alternate_v43_tree_files(tmp_path)
    for changes, roles in ((dict(tree_json_path=str(tree), leaf_support_path=str(support)), (P, V5)),
                           (dict(ego_brake_mps2=99.), tuple(panel))):
        seals, rows, plans = dict(reg["active_seals"]), {}, []
        for name in roles:
            row = panel[name]
            arm = row["arm"]
            config = dict(row["run"]["config"], **changes)
            plan = matrix.policy_seal(arm, config)
            worker = matrix._tree_worker() if arm == "HEGEL_TREE" else historical.UnifiedPolicyWorkerServer()
            ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="substitute"))
            run = dict(row["run"], config=config, **ack)
            seals[name] = matrix._recorded_seal(arm, run, plan).digest()
            assert seals[name] != reg["active_seals"][name]
            rows[name] = dict(row, run=run, seal=plan)
            plans.append((arm, config, plan))
        if "tree_json_path" in changes:
            assert rows[P]["run"]["tree_sha256"] == rows[V5]["run"]["tree_sha256"]
            assert rows[P]["run"]["tree_sha256"].startswith("ed79a3c2")
        with pytest.raises(ValueError, match="worker configuration"):
            matrix._preflight_seals(plans, "discover", None, protocol_version=V43, plan_labels=roles)
        for name, row in rows.items():
            with pytest.raises(ValueError, match="worker configuration|settings_digest"):
                v4._arm_evidence(matrix, dict(reg, active_seals=seals), name, row, row["root"], "N")


@pytest.mark.parametrize("name", [P, "V4.2", V5])
def test_t17_tree_roles_bind_configuration_and_artifacts(one_root_v43, name):
    reg, episodes = one_root_v43
    row = episodes["0/N/exogenous"][name]
    ack, config = row["run"], row["run"]["config"]
    artifacts = matrix._verify_v43_tree_settings(name, config, receipt_or_seal=ack)
    parent = episodes["0/N/exogenous"][P]["run"]
    assert artifacts == matrix._verify_v43_tree_settings(P, parent["config"], receipt_or_seal=parent)
    alternate = dict(reg, tree_artifacts=dict(artifacts, support_digest="f"*64))
    with pytest.raises(ValueError, match="tree"):
        v4._arm_evidence(matrix, alternate, name, row, row["root"], "N")
    for change in (dict(revision_cost=99.), dict(conditional_recovery=False), dict(wait_mode="full_wait"),
                   dict(rear_mode="hard_stop_legacy"), dict(enable_v52_early_handback=True),
                   dict(revision_yield_bank=name == P), dict(allow_learned_residual=True)):
        with pytest.raises(ValueError):
            matrix._verify_v43_tree_settings(name, dict(config, **change), receipt_or_seal=ack)
    for change in (dict.fromkeys(artifacts), dict.fromkeys(artifacts, "g"*64), dict(include_lane_geometry=False),
                   *({key: None} for key in artifacts)):
        with pytest.raises(ValueError):
            matrix._verify_v43_tree_settings(name, config, receipt_or_seal=dict(ack, **change))


def test_t17_v5_null_tree_reset_cannot_qualify_even_with_its_own_valid_seal(one_root_v43):
    reg, episodes = one_root_v43
    row = episodes["0/N/exogenous"][V5]
    config = dict(row["run"]["config"])
    del config["tree_json_path"], config["leaf_support_path"]
    plan = matrix.policy_seal("HEGEL_TREE", config)
    ack = matrix._tree_worker().handle(dict(cmd="reset", config=config, mode="contingency", episode_id="empty"))
    assert all(ack.get(k) is None for k in ("tree_sha256", "support_digest", "compiled_bytecode_digest"))
    run = dict(row["run"], config=config, **ack)
    seal = matrix._recorded_seal("HEGEL_TREE", run, plan)
    substitute = dict(reg, active_seals=dict(reg["active_seals"], V5_full=seal.digest()))
    with pytest.raises(ValueError, match="tree.*support"):
        v4._arm_evidence(matrix, substitute, V5, dict(row, run=run, seal=plan), row["root"], "N")


def test_t17_compact_burden_cannot_erase_progress_cost():
    base, trial = _row(ticks=157), _row(ticks=157)
    base["run"]["prehistory_s"] = trial["run"]["prehistory_s"] = 3.5
    for step in _steps(trial):
        step["observation"]["ego"]["speed_mps"] *= .94
    burden = telemetry.paired_observed_horizon_burden_diagnostics(base, trial)
    burden["full_horizon_scalar"] = burden["paired_observed_horizon_burden"]
    assert burden["C_progress"] == pytest.approx(.060)
    assert burden["legacy_speed_deficit"] == burden["C_progress"]
    assert burden["legacy_profile_burden"] == burden["legacy_speed_deficit"] + burden["legacy_effort"]
    arm = dict(ticks=157, completed=True, timeout=False, follower_tracking_ok=True)
    v4._replay_burden(burden, arm, arm, True)
    for change in (dict(legacy_profile_burden=0.), dict(legacy_speed_deficit=0., legacy_profile_burden=0.),
                   dict(legacy_effort=.01)):
        with pytest.raises(ValueError):
            v4._replay_burden(dict(burden, **change), arm, arm, True)


@pytest.fixture
def signed_dev_replay_v43(one_root_v43, monkeypatch):
    return _signed_dev_replay_v43(*one_root_v43, monkeypatch)


def _signed_dev_replay_v43(reg, episodes, monkeypatch):
    episodes = {key: {n: dict(row) for n, row in panel.items()} for key, panel in episodes.items()}
    monkeypatch.setattr(v4, "_DEV", dict(v4._DEV, discover=(1, 1)))
    _cache_worker_traces(monkeypatch)
    root = episodes["0/N/exogenous"][B]["root"]
    roots, families = {"0": root}, {"0": root["family_uid"]}
    ledger, _, history = v4._collect(reg, "discover", roots, episodes, attempt_manifest=_panel_manifests(episodes))
    reg = dict(reg, tree_artifacts=ledger["0/N/exogenous"]["arms"][P]["tree_artifacts"])
    metadata = v4._dev_metadata(reg, "discover", root["source_manifest_digest"], families)

    def replay(data, **overrides):
        score = v4._score(data, "discover", expected_roots=roots, protocol_version=V43)
        receipt = dict(metadata, **history, **score, episodes=v4._serialize(deepcopy(data)))
        receipt.update(overrides)
        v4._sign_receipt(reg, receipt, KEY)
        v4._verify_panel(reg, "discover", receipt, families, metadata)

    replay(ledger)
    return ledger, replay, history


def _selection_episodes_v43(monkeypatch, root_ids, cohort):
    """Use selected registered corridors without evaluating the whole ladder."""
    path = screen.PROJECT / "docs/hegel_contingency/turn16_receipts/t16_stage1b_manifest_v4_2.json"
    manifest = json.loads(path.read_text())
    scenarios = [s for s in manifest["scenarios"] if s["root_id"] in root_ids]
    corridors = {s["corridor_uid"] for s in scenarios}
    design = dict(sha256=manifest["sha256"], scenarios=scenarios,
                  corridors=[c for c in manifest["corridors"] if c["corridor_uid"] in corridors])
    stage = "selection_v4"
    roots = v4._roots(design, stage)
    workers = _v43_workers()
    seals = {name: matrix._recorded_seal(run["arm"], run, plan).digest()
             for name, (run, plan, _) in workers.items()}
    spec = promotion.OVERLAY_PROTOCOL_V4_3_SPEC
    reg = dict(schema=spec["registration"], protocol_version=V43, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_3_DIGEST,
               tree_artifacts=spec["frozen_workers"]["tree_artifacts"], roster=list(workers), active_seals=seals,
               native_backend_seal=workers[B][1]["native_backend"], executable_commit=workers[B][1]["code_commit"],
               follower_cohort=cohort, selection_public_key=PUBLIC_KEY, candidate=V5, parent=P,
               stage="1B", stage_manifest_digest="1"*64, selection_manifest=design,
               geometry_manifest_digest=design["sha256"], adjudicator_version=spec["adjudicator_version"])
    _cache_worker_traces(monkeypatch)
    episodes = _worker_episodes(workers, design, stage, registration=reg)
    # Mutations must affect exactly one regime and arm.
    for panel in episodes.values():
        for row in panel.values():
            row["run"]["snapshots"] = deepcopy(row["run"]["snapshots"])
    return reg, roots, episodes


@pytest.fixture
def one_selection_root_v43(worker_backend, monkeypatch, request):
    stage = "selection_v4"
    reg, roots, episodes = _selection_episodes_v43(monkeypatch, [getattr(request, "param", 0)], COHORT)

    def collect():
        ledger, _, history = v4._collect(reg, stage, roots, episodes, attempt_manifest=_panel_manifests(episodes))

        def replay():
            score = v4._score(ledger, stage, expected_roots=roots, protocol_version=V43)
            report = dict(v4._metadata(reg, stage, {}), **score, **history, episodes=v4._serialize(deepcopy(ledger)))
            v4._sign_receipt(reg, report, KEY)
            v4._verify_signature(reg, report)
            families = v4._families(roots)
            return v4._replay_ledger(report, stage, families, reg["roster"],
                                     v4._compact_limits_v43(reg, stage, families))

        assert replay().keys() == episodes.keys()
        return ledger, history, replay

    return episodes, collect


def test_r2_one_registered_selection_root_replays_with_pinned_inventory(one_selection_root_v43):
    _, collect = one_selection_root_v43
    _, history, replay = collect()
    history["attempt_inventory"][0]["registration_digest"] = "a"*64
    history["attempt_inventory_digest"] = canonical_digest(history["attempt_inventory"])
    with pytest.raises(ValueError, match="registration"):
        replay()


def test_r3_signed_selection_rear_scene_cutoff(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    key = "0/E_R/exogenous"
    row = episodes[key][M]
    row["safe"] = False
    run = row["run"]
    run["collisions"] = [dict(frame=2075, other_actor_id=2)]
    run["scene_contacts"] = [dict(frame=2040, actor_id=2, other_actor_id=3)]
    run["timeline"].update(first_collision_frame=2075, first_scene_collision_frame=2040, tracking_cutoff_frame=2040)
    # A contact between the pedestrian and van has no bearing on the rear clock.
    episodes[key][B]["run"]["scene_contacts"] = [dict(frame=1040, actor_id=2, other_actor_id=4)]
    ledger, history, replay = collect()
    arm = ledger[key]["arms"][M]
    attempt = next(a for a in history["attempt_inventory"] if a["attempt_uid"] == arm["attempt_uid"])
    assert attempt["scene_contacts"] == 1 and attempt["rear_first_scene_contact_frame"] == 2040
    assert arm["rear_first_scene_contact_frame"] == arm["follower_cutoff_frame"] == 2040
    other = ledger[key]["arms"][B]
    assert other["rear_first_scene_contact_frame"] is None and other["follower_cutoff_frame"] == 1157
    arm.update(first_scene_collision_frame=None, rear_first_scene_contact_frame=None,
               tracking_cutoff_frame=2075, follower_cutoff_frame=2075, rear_brake_frame=2050)
    with pytest.raises(ValueError, match="unverified v4/3 follower evidence"):
        replay()
    arm["scene_contact_events"][0][2] = "van"
    with pytest.raises(ValueError, match="unverified v4/3 follower evidence"):
        replay()
    del arm["scene_contact_events"]
    with pytest.raises(ValueError, match="unverified v4/3 follower evidence"):
        replay()


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r4_signed_selection_rejects_impossible_follower_motion(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    key = "12/E_R/exogenous"
    row = episodes[key][M]
    row["safe"] = False
    run = row["run"]
    assert M == "B0_emg" and run["actors"]["pedestrian"] == 2
    run["collisions"] = [dict(frame=2075, other_actor_id=2)]
    timeline = run["timeline"]
    timeline.update(first_collision_frame=2075, tracking_cutoff_frame=2075)
    snapshots = run["snapshots"]
    assert timeline["rear_speed_error_mps"] == timeline["rear_prebrake_error_mps"] == 0.
    ledger, _, replay = collect()
    arm = ledger[key]["arms"][M]
    assert arm["follower_tracking_ok"] and arm["rescue_eligible"]
    arm.update(rear_brake_frame=2026, rear_stop_frame=2027, rear_stop_speed_mps=0.)
    with pytest.raises(ValueError, match="unverified v4/3 follower evidence"):
        replay()

    timeline.update(rear_brake_frame=2026, rear_stop_frame=2027)
    snapshots[27]["actors"][2]["vx"] = 0.
    assert [matrix._rear_snapshot_speed(run, f) for f in range(2026, 2029)] == [14., 0., 14.]
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        collect()
    timeline["rear_stop_frame"] = None  # The motion alone is impossible.
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        collect()

    timeline["rear_brake_frame"] = None
    snapshots[27]["actors"][2]["vx"] = 14.
    snapshots[1]["actors"][2]["vx"] = 0.
    assert [matrix._rear_snapshot_speed(run, f) for f in range(2000, 2003)] == [14., 0., 14.]
    snapshots.insert(0, deepcopy(snapshots[75]))
    assert snapshots[0]["frame"] == 2075
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        collect()
    snapshots[2]["actors"][2]["vx"] = 14.
    with pytest.raises(ValueError, match="incomplete applied snapshot history"):
        matrix._terminal_evidence_v43(row, extract_contact_profile(run))


def test_r4_snapshot_order_includes_spinup_and_prestart(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/N/exogenous"][B])
    run = row["run"]
    start = run["timeline"]["observation_start_frame"]
    history = run["snapshots"]
    history[:0] = [dict(history[0], frame=f, actors=[dict(a, frame=f) for a in history[0]["actors"]])
                   for f in (start-5, start-2)]
    profile = extract_contact_profile(run)
    assert matrix._terminal_evidence_v43(row, profile)["terminal_reason"] == "completed"
    for frame in (None, False, float(start-1), start-6, start-5, start, start+1, start+158):
        history[1]["frame"] = frame
        with pytest.raises(ValueError, match="snapshot"):
            matrix._terminal_evidence_v43(row, profile)


def test_r4_follower_motion_limits_apply_after_onset(raw_collision_v43):
    row, _, evidence = raw_collision_v43
    run = row["run"]
    samples = run["snapshots"]
    for i, speed in ((52, 13.49), (52, 13.86), (73, 13.6), (74, 14.01)):
        state = samples[i]["actors"][2]
        original, state["vx"] = state["vx"], speed
        assert not evidence()["follower_tracking_ok"]
        state["vx"] = original
    # Each individual step could fit a .05 error, but the accumulated loss cannot.
    run["timeline"]["rear_speed_error_mps"] = .05
    for i in range(51, 75):
        samples[i]["actors"][2]["vx"] = 14. - .26 * (i - 50)
    assert not evidence()["follower_tracking_ok"]
    for i in range(51, 75):
        samples[i]["actors"][2]["vx"] = 14. - .25 * (i - 50)
        perceived = samples[i-27]["actors"]
        perceived[2]["x"] = perceived[0]["x"] - 4.  # Sustained maximum braking.
    run["timeline"]["rear_speed_error_mps"] = 0.
    samples[75]["actors"][2]["vx"] = 0.  # Impact itself is excluded.
    assert evidence()["follower_tracking_ok"]


def _writer_follower_motion(cohort):
    """Feed the live rollout a synthetic CARLA actor stream, including nonzero yaw and tracking error."""
    from types import SimpleNamespace as Obj
    from unittest.mock import patch

    dt, start = matrix.fixtures.DT, 2000
    heading = math.radians(23.)
    c, s = math.cos(heading), math.sin(heading)

    def vehicle(actor_id, station, speed, yaw, dx):
        box = Obj(location=Obj(x=dx, y=.07, z=.3), extent=Obj(x=2., y=1., z=.8))
        actor = Obj(id=actor_id, station=station, speed=speed, bounding_box=box)
        actor.get_transform = lambda: Obj(location=Obj(x=c*actor.station, y=s*actor.station, z=.5),
                                          rotation=Obj(yaw=yaw))
        actor.get_velocity = lambda: Obj(x=c*actor.speed, y=s*actor.speed, z=.01)
        return actor

    ego, rear = vehicle(1, 0., 13., 23., .04), vehicle(3, -25.5, 14., 25., .09)
    van, walker = Obj(id=4), Obj(id=2)
    run = dict(origin_m=0., decisions=[], snapshots=[], actors=dict(ego=1, rear=3),
               collisions=[], scene_contacts=[], rays=[dict(frame=start, actor_id=2, hits=[dict(van_hit=True)])])
    e = Obj(frame=start, run=run, ego=ego, actors=dict(rear=rear), path=[], sign=1)
    e.gap = lambda actor: matrix._Episode.gap(e, actor)
    e.position = lambda actor: (actor.station, 0.)
    e.observe = lambda: (dict(ego=dict(accel_mps2=0., speed_mps=matrix.fixtures.speed(ego))), {3, 4})

    def snapshot():
        actors = []
        for actor in (ego, rear):
            tf, v, box = actor.get_transform(), actor.get_velocity(), actor.bounding_box
            actors.append(dict(frame=e.frame, actor_id=actor.id, x=tf.location.x, y=tf.location.y,
                               yaw=tf.rotation.yaw, vx=v.x, vy=v.y, vz=v.z,
                               extent=matrix.fixtures.xyz(box.extent), box_offset=matrix.fixtures.xyz(box.location)))
        run["snapshots"].append(dict(frame=e.frame, actors=actors))

    def drive(step, target_velocities):
        i = e.frame - start
        receipt = dict(u_applied=dict(brake=.2 if i == 0 else 0.))
        run["decisions"].append(dict(frame=e.frame, applied_frame=e.frame+1, observation=step, receipt=receipt))
        rear.speed = max(0., target_velocities[-1][1] - (.08 if i == 50 else .02))
        rear.station += rear.speed * dt
        ego.station += ego.speed * dt
        decel = 1.1 if cohort == "late_attentive" else 1.3
        ego.speed = max(0., 13. - (i+1)*dt*decel, min(13., (i+1-250)*dt*3.))
        e.frame += 1
        snapshot()
        return receipt

    e.drive = drive
    snapshot()
    root = dict(mechanism="occ_ped_dart")
    with patch.object(matrix, "_setup", return_value=(van, walker)), patch.object(matrix, "_hazard", return_value=[]), \
            patch.object(matrix, "_lane_footprint", return_value=(0., True)):
        metrics = matrix._rollout(e, root, "R", "exogenous", follower_cohort=cohort, prehistory_s=3.5)
    return matrix.decode_msg(matrix.encode_msg(dict(status="PASS", regime="R", root=root, run=run, metrics=metrics)))


@pytest.mark.parametrize("cohort", [COHORT, "late_attentive", "irreversible_legacy"])
def test_r4_follower_motion_replays_writer_through_stop_and_last_sample(cohort):
    row = _writer_follower_motion(cohort)
    run, timeline = row["run"], row["run"]["timeline"]
    matrix._check_follower_v4(row, cohort)
    onset, stop = timeline["rear_brake_frame"], timeline["rear_stop_frame"]
    assert 2026 <= onset < stop < run["snapshots"][-1]["frame"]
    assert 0. < timeline["rear_prebrake_error_mps"] < timeline["rear_speed_error_mps"] < .1
    for key, value in (("rear_brake_frame", onset+1), ("rear_stop_frame", None), ("rear_stop_frame", stop+1),
                       ("rear_speed_error_mps", 0.), ("rear_speed_error_mps", .4), ("rear_prebrake_error_mps", 0.)):
        original, timeline[key] = timeline[key], value
        with pytest.raises(ValueError, match="unverified_follower_tracking"):
            matrix._check_follower_v4(row, cohort)
        timeline[key] = original
    last = run["snapshots"][-1]["actors"][1]
    assert (last["vx"] > .1) == (cohort != "irreversible_legacy")  # A gap follower can restart.
    last["vx"] += 1.
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, cohort)


def test_r3_signed_selection_short_horizon_deficit(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    key = "0/R/exogenous"
    row = episodes[key][B]
    row["safe"] = False
    run = row["run"]
    run["decisions"] = run["decisions"][:156]
    terminal = deepcopy(run["snapshots"][156])
    run["snapshots"] = run["snapshots"][:156] + [terminal]
    terminal["actors"] = [state for state in terminal["actors"] if state["actor_id"] != 2]
    terminal["missing_actor_ids"] = run["missing_actor_ids"] = [2]
    run["collisions"] = [dict(frame=1156, other_actor_id=2)]
    run["timeline"].update(first_collision_frame=1156, tracking_cutoff_frame=1156)
    row["metrics"].update(ticks=156, horizon_seconds=156*matrix.fixtures.DT, geometric_completed=False, completed=False)
    ledger, _, replay = collect()
    burden = ledger[key]["burden"]
    assert burden["paired_ticks"] == 156 and burden["legacy_effort"] == pytest.approx(.004458599)
    scalar = .060 + burden["C_brake"] + burden["C_steer"]
    burden.update(C_progress=.060, full_horizon_scalar=scalar, paired_observed_horizon_burden=scalar,
                  legacy_speed_deficit=0., legacy_profile_burden=burden["legacy_effort"])
    with pytest.raises(ValueError, match="legacy burden"):
        replay()
    lower_bound = .060 * 156 / 157.
    assert lower_bound > .050
    burden.update(legacy_speed_deficit=lower_bound, legacy_profile_burden=lower_bound + burden["legacy_effort"])
    replay()


def test_r3_legacy_deficit_cannot_exceed_longer_observed_window():
    base, trial = _row(ticks=158), _row(ticks=158)
    base["run"]["prehistory_s"] = trial["run"]["prehistory_s"] = 3.5
    for step in _steps(trial)[:157]:
        step["observation"]["ego"]["speed_mps"] *= .94
    burden = telemetry.paired_observed_horizon_burden_diagnostics(base, trial)
    burden["full_horizon_scalar"] = burden["paired_observed_horizon_burden"]
    arm = dict(ticks=158, completed=True, timeout=False, follower_tracking_ok=True)
    v4._replay_burden(burden, arm, arm, True)
    burden["legacy_profile_burden"] = burden["legacy_speed_deficit"] = .061
    with pytest.raises(ValueError, match="legacy burden"):
        v4._replay_burden(burden, arm, arm, True)


def test_r2_missing_walker_on_last_physics_tick(one_root_v43, monkeypatch, final_v43):
    reg, episodes = one_root_v43
    key = "0/E/exogenous"
    row = deepcopy(episodes[key][M])
    run = row["run"]
    assert run["timeline"]["observation_start_frame"] == 2000 and len(run["decisions"]) == 157
    terminal = run["snapshots"][-1]
    assert terminal["frame"] == run["decisions"][-1]["applied_frame"] == 2157
    walker = run["actors"]["pedestrian"]
    run["collisions"] = [dict(frame=2157, actor_id=run["actors"]["ego"], other_actor_id=walker)]
    run["timeline"]["first_collision_frame"] = 2157
    terminal["actors"] = [s for s in terminal["actors"] if s["actor_id"] != walker]
    # The missing-actor break precedes the lane check on this last pose.
    terminal["actors"][0]["y"] = 2.
    terminal["missing_actor_ids"] = run["missing_actor_ids"] = [walker]
    row["metrics"].update(geometric_completed=False, completed=False)
    episodes = {**episodes, key: {**episodes[key], M: row}}
    ledger, replay, _ = _signed_dev_replay_v43(reg, episodes, monkeypatch)
    arm = ledger[key]["arms"][M]
    assert arm["terminal_reason"] == "missing_actor" and arm["missing_actor_ids"] == [walker]
    assert arm["legal"] and arm["route_lateral_m"] == 2.
    assert arm["censoring"] == dict(observed_post_contact_frames=0, right_censored=True, terminal_frame_contact=True)
    assert arm["rescue_eligible"] is False
    diagnostic = v4.diagnose_final_panel_compatibility_v4_3(ledger)
    assert diagnostic["right_censored_harm_ambiguity"] == [[key, M]]
    assert not diagnostic["trajectory_evidence_incomplete"]
    final_v43[key] = dict(ledger[key], arms={n: ledger[key]["arms"][n] for n in final_v43[key]["arms"]},
                          edges={n: ledger[key]["edges"][n] for n in final_v43[key]["edges"]})
    result = _final_score(final_v43)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert [key, M, "right_censored_harm_ambiguity"] in result["invalid_evidence"]
    for mutation in (dict(rescue_eligible=True), dict(missing_actor_ids=[]),
                     dict(missing_actor_ids=[4], terminal_actor_ids=[1, walker])):
        changed = deepcopy(ledger)
        changed[key]["arms"][M].update(mutation)
        with pytest.raises(ValueError, match="arm evidence|terminal snapshot"):
            replay(changed)


def test_r3_legacy_missing_walker_censors_scheduled_onset(one_root_v43, monkeypatch):
    reg, template = one_root_v43
    episodes = deepcopy(template)
    cohort, key = "irreversible_legacy", "0/E_R/exogenous"
    for episode, panel in episodes.items():
        for name, attempt in panel.items():
            run = attempt["run"]
            run["follower_cohort"] = run["timeline"]["follower_cohort"] = cohort
            if attempt["regime"] not in matrix.REAR_DELAYS or (episode, name) == (key, M):
                continue
            timeline = run["timeline"]
            if timeline["ego_brake_frame"] is not None:
                onset = timeline["ego_brake_frame"] + 26
                timeline.update(rear_brake_frame=onset, rear_stop_frame=onset+56)
                for snapshot in run["snapshots"]:
                    snapshot["actors"][2]["vx"] = max(0., 14. - .25 * max(0, snapshot["frame"] - onset))

    row = episodes[key][M]
    run = row["run"]
    run["decisions"] = _v43_worker(M, brake_tick=104)[0]["decisions"][:118]
    run["snapshots"] = _snapshots_v43(2000, 118, 14.)
    terminal = run["snapshots"][-1]
    assert terminal["frame"] == 2118
    terminal["actors"].pop(1)
    terminal["missing_actor_ids"] = run["missing_actor_ids"] = [2]
    run["collisions"] = [dict(frame=2118, other_actor_id=2)]
    timeline = run["timeline"]
    timeline.update(ego_brake_frame=2104, rear_brake_frame=None)
    row["safe"] = False
    row["metrics"].update(completed=False, geometric_completed=False, ticks=118, horizon_seconds=5.9)
    samples = [(f, 0., True, 0., False) for f in range(2001, 2118)]
    matrix._finalize_rear_tracking(run, row["metrics"], "E_R", samples)
    assert timeline["tracking_cutoff_frame"] == 2118 and timeline["rear_speed_error_mps"] == 0.
    assert matrix._follower_tracking_ok("E_R", dict(timeline, tracking_cutoff_frame=2131))
    assert not matrix._follower_tracking_ok("E_R", dict(timeline, tracking_cutoff_frame=2132))
    ledger, replay, _ = _signed_dev_replay_v43(dict(reg, follower_cohort=cohort), episodes, monkeypatch)
    arm = ledger[key]["arms"][M]
    assert arm["follower_tracking_ok"] and arm["rear_brake_frame"] is None
    assert arm["censoring"]["right_censored"] and not arm["rescue_eligible"]
    assert v4.diagnose_final_panel_compatibility_v4_3(ledger)["right_censored_harm_ambiguity"] == [[key, M]]
    # A re-signed compact completion must still prove rest after the applied ego brake.
    candidate = ledger[key]["arms"][V5]
    assert candidate["completed"] and candidate["rear_stop_frame"] is not None
    candidate.update(rear_stop_frame=None, rear_stop_speed_mps=None)
    with pytest.raises(ValueError, match="terminal snapshot"):
        replay(ledger)


def test_r5_compact_legacy_completion_requires_measured_rest():
    legacy = "irreversible_legacy"
    arm = _cell_v43("E_R")["arms"][V5]
    arm.update(observation_start_frame=4000, last_applied_frame=4157, terminal_snapshot_frame=4157,
               terminal_frame=4157, follower_cutoff_frame=4157, ego_brake_frame=4104, rear_brake_frame=4130)
    assert matrix._legacy_rear_target(4157, 4104, 14., 1.3)[0] == pytest.approx(7.25)
    assert matrix._follower_clock_ok_v43(arm, "E_R", arm["contact_profile"], legacy)
    with pytest.raises(ValueError, match="terminal snapshot"):
        v4._verify_terminal_clock(arm, "E_R", legacy)
    v4._verify_terminal_clock(arm, "E_R", COHORT)
    v4._verify_terminal_clock(dict(arm, ego_brake_frame=None, rear_brake_frame=None), "E_R", legacy)
    for change in (dict(geometric_completed=False), dict(route_position_m=None, route_lateral_m=None)):
        with pytest.raises(ValueError, match="terminal snapshot"):
            v4._verify_terminal_clock(dict(arm, **change), "E_R", COHORT)

    # The impact censors tracking at 4158, but the drive loop still observes rest at 4186.
    row = _row(4000, [(158, 2)], ticks=186)
    row["run"]["actors"] = dict(ego=1, pedestrian=2, rear=3, van=4)
    profile = _contact(row)
    arm.update(ticks=186, horizon_seconds=186*matrix.fixtures.DT, last_applied_frame=4186,
               terminal_snapshot_frame=4186, terminal_frame=4186, tracking_cutoff_frame=4158,
               follower_cutoff_frame=4158, contact_profile=profile, safe=False,
               censoring=contact_censoring_metadata(profile, last_applied_frame=186))
    assert matrix._follower_clock_ok_v43(arm, "E_R", profile, legacy)
    with pytest.raises(ValueError, match="terminal snapshot"):
        v4._verify_terminal_clock(arm, "E_R", legacy)
    arm.update(completion_rear_stop_frame=4186, completion_rear_stop_speed_mps=.099)
    v4._verify_terminal_clock(arm, "E_R", legacy)
    assert arm["censoring"]["observed_post_contact_frames"] == 28
    for change in (dict(completion_rear_stop_frame=4185), dict(completion_rear_stop_frame=4187),
                   dict(completion_rear_stop_speed_mps=.1)):
        with pytest.raises(ValueError, match="terminal snapshot"):
            v4._verify_terminal_clock(dict(arm, **change), "E_R", legacy)


def test_r3_actor_roster_persists_across_frames_and_arms(one_root_v43):
    reg, episodes = one_root_v43
    for regime, name, role in (("E", M, "van"), ("E_R", V5, "rear")):
        original = episodes[f"0/{regime}/exogenous"][name]
        row = deepcopy(original)
        run = row["run"]
        previous, terminal = run["snapshots"][-2:]
        assert previous["frame"] + 1 == terminal["frame"]
        actor = run["actors"][role]
        assert actor in {s["actor_id"] for s in previous["actors"]}
        states = terminal["actors"]
        terminal["actors"] = [s for s in states if s["actor_id"] != actor]
        if regime == "E":
            assert (previous["frame"], terminal["frame"]) == (2156, 2157)
            assert [s["actor_id"] for s in terminal["actors"]] == [1, 2]
            assert run["collisions"] == [dict(frame=2075, other_actor_id=2)]
        run["actors"][role] = None
        run["missing_actor_ids"] = terminal["missing_actor_ids"] = []
        assert screen._scenario_identity_v4(original) != screen._scenario_identity_v4(row)
        with pytest.raises(ValueError, match="terminal actor"):
            v4._arm_evidence(matrix, reg, name, row, row["root"], regime)
        run["actors"][role] = actor
        terminal["actors"] = states
        # An undeclared ID seen only in an older snapshot must also survive.
        run["snapshots"][1]["actors"].append(dict(previous["actors"][0], actor_id=42))
        with pytest.raises(ValueError, match="terminal actor history"):
            v4._arm_evidence(matrix, reg, name, row, row["root"], regime)


def test_r3_route_exit_cannot_follow_corridor_termination(raw_collision_v43):
    row, compact, evidence = raw_collision_v43
    snapshots = row["run"]["snapshots"]
    ego = snapshots[-1]["actors"][0]
    for x, y, yaw in ((130., 0., 0.), (127., 1., 90.), (106., 1., 90.), (102., 4.1, 90.)):
        ego.update(x=x, y=y, yaw=yaw)
        forward, position, lateral = matrix._terminal_route_v43(row, ego)
        assert forward == 0
        with pytest.raises(ValueError, match="post-collision"):
            evidence()
        changed = dict(compact, route_position_m=position, route_lateral_m=lateral)
        with pytest.raises(ValueError, match="terminal snapshot"):
            v4._verify_terminal_clock(changed, "E_R", COHORT)
    ego.update(x=102.05, y=1., yaw=90.)
    assert evidence() == compact
    # The 56 m completion gate is conditional on elapsed ticks and legacy rest.
    assert matrix._can_observe_route_exit_v43(60., 0., 156, compact, "E_R", COHORT)
    v4._verify_terminal_clock(dict(compact, route_position_m=60.), "E_R", "irreversible_legacy")
    snapshots[-2]["actors"][0]["x"] = 127.
    with pytest.raises(ValueError, match="post-collision"):
        evidence()


def _corridor_exit_v43(row, empty_window):
    run, root = row["run"], row["root"]
    assert M == "B0_emg" and run["actors"]["pedestrian"] == 2
    run["collisions"] = [dict(frame=2117, other_actor_id=2)]
    row["metrics"].update(completed=False, geometric_completed=False, legal=False)
    extension = root["upstream_extension"]
    x, y, _ = extension["route"][9]
    yaw = math.radians(extension["rotations"][9][1])
    c, s = math.cos(yaw), math.sin(yaw)
    snapshots = run["snapshots"]
    for snapshot in snapshots[117:]:
        frame = snapshot["frame"]
        distance = run["reference_m"] + 50. - .6 * (2157 - frame)
        lateral = (.101 if empty_window else .104) * (frame - 2117)
        rotation = 85. * (frame - 2117) / 39. if empty_window else 0.
        snapshot["actors"][0].update(x=x+c*distance-s*lateral, y=y+s*distance+c*lateral,
                                      yaw=math.degrees(yaw)+rotation)
    offsets = (3.838, 3.939, 4.040) if empty_window else (3.952, 4.056, 4.160)
    for snap, station, lateral in zip(snapshots[-3:], (48.8, 49.4, 50.), offsets):
        projected = matrix._terminal_route_v43(row, snap["actors"][0])
        assert projected[1:] == pytest.approx((station, lateral), abs=.001)
    if empty_window:
        assert [matrix._terminal_route_v43(row, s["actors"][0])[0] for s in snapshots[-3:]] == [1, 0, 0]

        def observed(i):
            angle = math.radians(85. * max(0, i - 117) / 39.)
            return dict(speed_mps=15., speed_limit_mps=15., relative_heading_rad=angle, yaw_rad=yaw+angle)

        run["decisions"] = _v43_worker(M, ticks=157, ego_at=observed)[0]["decisions"]


@pytest.mark.parametrize("one_selection_root_v43", [4], indirect=True)
def test_r6_applied_worker_route_and_heading_bind_frame_2156(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    row = episodes["4/E/exogenous"][M]
    _corridor_exit_v43(row, True)
    run = row["run"]
    snapshot = run["snapshots"][-2]
    assert snapshot["frame"] == run["decisions"][-1]["frame"] == 2156
    snapshot["actors"][0]["yaw"] -= 2.5
    assert matrix._terminal_route_v43(row, snapshot["actors"][0])[0] == 1
    with pytest.raises(ValueError, match="heading .*frame 2156"):
        collect()

    # The worker can authenticate an empty route, although observe() would have raised.
    steps = run["decisions"]
    run["decisions"] = _v43_worker(M, ticks=157, ego_at=lambda i: steps[i]["observation"]["ego"],
                                   empty_route_tick=156)[0]["decisions"]
    packet = run["decisions"][-1]["observation"]
    assert packet["route_waypoints_local"] == []
    assert math.degrees(packet["ego"]["relative_heading_rad"]) == pytest.approx(85.)
    with pytest.raises(ValueError, match="empty forward window at frame 2156"):
        collect()


@pytest.mark.parametrize("one_selection_root_v43", [4], indirect=True)
@pytest.mark.parametrize("empty_window", [False, pytest.param(True, id="r5_forward_window")])
def test_r4_signed_corridor_exit_ends_at_first_crossing(one_selection_root_v43, empty_window):
    episodes, collect = one_selection_root_v43
    key = "4/E/exogenous"
    row = episodes[key][M]
    _corridor_exit_v43(row, empty_window)
    run = row["run"]
    with pytest.raises(ValueError, match="empty forward window at frame 2156" if empty_window
                       else "after corridor termination"):
        collect()

    run["snapshots"].pop()
    run["decisions"] = run["decisions"][:-1]
    row["metrics"].update(ticks=156, horizon_seconds=156*matrix.fixtures.DT)
    if empty_window:
        run.update(post_collision_route_exit=True, post_collision_route_exit_frame=2156)
    ledger, _, _ = collect()
    arm = ledger[key]["arms"][M]
    assert arm["terminal_reason"] == ("post_collision_route_exit" if empty_window else "corridor_exit")
    assert arm["terminal_frame"] == 2156
    assert arm["censoring"] == dict(observed_post_contact_frames=39, right_censored=True,
                                    terminal_frame_contact=False)
    assert arm["rescue_eligible"] is False


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r5_legacy_completion_waits_for_rear_rest_through_impact(one_selection_root_v43):
    episodes, _ = one_selection_root_v43
    row = episodes["12/E_R/exogenous"][V5]
    run, metrics = row["run"], row["metrics"]
    cohort = run["follower_cohort"] = "irreversible_legacy"
    run["timeline"].update(follower_cohort=cohort, ego_brake_frame=4104, rear_brake_frame=4130)
    decisions = _v43_worker(V5, brake_tick=104, ticks=186)[0]["decisions"]
    run["decisions"] = decisions[:157]
    snapshots = run["snapshots"]
    for s in snapshots:
        s["actors"][2]["vx"] = matrix._legacy_rear_target(s["frame"], 4104, 14., 1.3)[0]
    assert matrix._rear_snapshot_speed(run, 4157) == pytest.approx(7.25)
    assert matrix._terminal_route_v43(row, snapshots[-1]["actors"][0])[1] == pytest.approx(57., abs=.001)
    matrix._check_follower_v4(row, cohort)
    with pytest.raises(ValueError, match="legacy rear rest"):
        matrix._terminal_evidence_v43(row, extract_contact_profile(run))

    run["decisions"] = decisions
    for frame in range(4158, 4187):
        actors = [dict(a, frame=frame) for a in snapshots[-1]["actors"]]
        actors[2]["vx"] = matrix._legacy_rear_target(frame, 4104, 14., 1.3)[0]
        snapshots.append(dict(frame=frame, actors=actors, timestamp=frame*matrix.fixtures.DT))
    row["safe"] = False
    run["collisions"] = [dict(frame=4158, other_actor_id=2)]
    run["timeline"].update(first_collision_frame=4158, tracking_cutoff_frame=4158)
    metrics.update(ticks=186, horizon_seconds=186*matrix.fixtures.DT)
    matrix._check_follower_v4(row, cohort)
    facts = matrix._terminal_evidence_v43(row, extract_contact_profile(run))
    assert facts["terminal_frame"] == facts["completion_rear_stop_frame"] == 4186
    assert facts["completion_rear_stop_speed_mps"] == pytest.approx(0.)
    assert run["timeline"]["rear_stop_frame"] is None


def _closing_rear_v43(row):
    run = row["run"]
    row["safe"] = False
    run["collisions"] = [dict(frame=2075, other_actor_id=2)]
    run["timeline"].update(first_collision_frame=2075, tracking_cutoff_frame=2075)
    original = run["snapshots"]
    for i, snapshot in enumerate(original):
        ego, _, rear, _ = snapshot["actors"]
        along = 21.5 - .05*i + 4.
        yaw = math.radians(ego["yaw"])
        rear.update(x=ego["x"]-along*math.cos(yaw), y=ego["y"]-along*math.sin(yaw))
    assert matrix._rear_gap_v43(original[0], 1, 3) == pytest.approx(21.5)


def test_r6_launch_gap_checked_at_last_spinup_frame(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/E_R/exogenous"][M])
    run = row["run"]
    launch, first = run["snapshots"][:2]
    assert launch["frame"] == run["timeline"]["observation_start_frame"]
    assert first["frame"] == run["decisions"][0]["applied_frame"]
    rear = launch["actors"][2]
    x = rear["x"]
    rear["x"] += .499
    first["actors"][2]["x"] += .549
    assert matrix._rear_gap_v43(launch, 1, 3) == pytest.approx(21.001)
    assert matrix._rear_gap_v43(first, 1, 3) == pytest.approx(20.951)
    matrix._check_follower_v4(row, COHORT)
    for shift in (-.5, .5):
        rear["x"] = x + shift
        with pytest.raises(ValueError, match="unverified_follower_tracking"):
            matrix._check_follower_v4(row, COHORT)


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r6_constant_rear_box_must_preserve_launch_gap(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    row = episodes["12/E_R/exogenous"][M]
    _closing_rear_v43(row)
    run = row["run"]
    snapshots = run["snapshots"]
    # Replay a zero-error trace for the substituted 17.5 m gap.
    follower = matrix._GapFollower(1.3, 14.)
    for i, sample in enumerate(snapshots[1:75]):
        sample["actors"][2]["vx"] = follower.step(13., 17.5 - .05*i)
    run["timeline"]["rear_brake_frame"] = 2026
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    for sample in snapshots:
        sample["actors"][2]["box_offset"][0] = 4.
    assert matrix._rigid_boxes_ok_v43(run)
    assert matrix._rear_gap_v43(snapshots[0], 1, 3) == pytest.approx(17.5)
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        collect()


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r6_gap_follower_uses_same_frame_ego_velocity(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    row = episodes["12/E_R/exogenous"][M]
    _closing_rear_v43(row)
    run = row["run"]
    snapshots = run["snapshots"]
    assert snapshots[1]["frame"] == 2001 and matrix._rear_gap_v43(snapshots[1], 1, 3) == pytest.approx(21.45)
    run["timeline"]["rear_brake_frame"] = 2027
    for i, speed in enumerate((14., 13.75, 13.85, 13.95, 14.), 27):
        snapshots[i]["actors"][2]["vx"] = speed
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        matrix._check_follower_v4(row, COHORT)
    worker, _, _ = _v43_worker(M, ticks=157, ego_at=lambda i: dict(speed_mps=11.025 if i == 1 else 13.))
    run["decisions"] = worker["decisions"]
    assert matrix._actor_sample_speed(snapshots[1], 1) == 13.
    with pytest.raises(ValueError, match="unverified_follower_tracking"):
        collect()
    with pytest.raises(ValueError, match="ego speed .*frame 2001"):
        matrix._terminal_evidence_v43(row, extract_contact_profile(run))
    # With a real dip in the pre-drive velocity the delayed response is consistent.
    snapshots[1]["actors"][0]["vx"] = 11.025
    assert collect()[0]["12/E_R/exogenous"]["arms"][M]["rescue_eligible"]


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r5_signed_follower_cannot_substitute_bumper_geometry(one_selection_root_v43):
    episodes, collect = one_selection_root_v43
    key = "12/E_R/exogenous"
    row = episodes[key][M]
    _closing_rear_v43(row)
    run = row["run"]
    original = run["snapshots"]
    assert collect()[0][key]["arms"][M]["rescue_eligible"]
    for shift in (0, 1):
        snapshots = run["snapshots"] = deepcopy(original)
        run["timeline"]["rear_brake_frame"] = 2026 + shift
        for i, speed in enumerate((14., 13.75, 13.85, 13.95, 14.), 26+shift):
            snapshots[i]["actors"][2]["vx"] = speed
        with pytest.raises(ValueError, match="unverified_follower_tracking"):
            matrix._check_follower_v4(row, COHORT)
        if shift:
            snapshots[1]["actors"][2]["box_offset"][0] = 4.
            assert matrix._rear_gap_v43(snapshots[1], 1, 3) == pytest.approx(17.45)
        else:
            for s in snapshots[:74]:
                for state in (s["actors"][0], s["actors"][2]):
                    del state["extent"], state["box_offset"]
        with pytest.raises(ValueError, match="unverified_follower_tracking"):
            collect()
        with pytest.raises(ValueError, match="vehicle snapshot geometry"):
            matrix._terminal_evidence_v43(row, extract_contact_profile(run))


def _measured_lane_departure_v43(row, name):
    """Hold the same local box across the panel. Only V5 drifts after tick 117."""
    run, root = row["run"], row["root"]
    geometry = matrix._route_geometry_v43(row)
    yaw = root["upstream_extension"]["rotations"][9][1]
    heading = math.radians(yaw)
    measured, departures = [], []
    for i, snapshot in enumerate(run["snapshots"]):
        state = snapshot["actors"][0]
        drift = .05 * max(0, i - 117) if name == V5 else 0.
        state["x"] -= drift * math.sin(heading)
        state["y"] += drift * math.cos(heading)
        state["box_offset"][1] = .07
        _, _, lateral, lane = matrix._snapshot_route_v43(geometry, state)
        relative = math.radians(matrix.fixtures.angle_delta(state["yaw"], lane.rotation.yaw))
        measured.append(dict(lateral_offset_m=lateral, relative_heading_rad=relative,
                             yaw_rad=math.radians(state["yaw"]), ego_box_offset_y_m=.07))
        if not matrix._snapshot_lane_footprint_v43(state, lane, lateral, 0.):
            departures.append(snapshot["frame"])
    run["decisions"] = _v43_worker(name, ticks=157, ego_at=measured.__getitem__)[0]["decisions"]
    if name == V5:
        assert departures[0] == 4133 and lateral + 1.07 == pytest.approx(3.07017, abs=1e-5)
        row["safe"] = row["metrics"]["legal"] = False
    else:
        assert not departures


@pytest.mark.parametrize("one_selection_root_v43", [12], indirect=True)
def test_r5_lane_departure_overrides_forged_safety_labels(one_selection_root_v43):
    episodes, _ = one_selection_root_v43
    row = episodes["12/N/exogenous"][V5]
    _measured_lane_departure_v43(row, V5)
    profile = extract_contact_profile(row["run"])
    assert matrix._terminal_evidence_v43(row, profile)["terminal_reason"] == "completed"
    row["safe"] = row["metrics"]["legal"] = True
    with pytest.raises(ValueError, match="lane footprint"):
        matrix._terminal_evidence_v43(row, profile)


def test_r5_lane_legality_uses_both_clocks_and_the_local_box_yaw(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/N/exogenous"][V5])
    run = row["run"]
    profile = extract_contact_profile(run)
    # The live lane test starts after drive one. There is no IPC packet for the final pose.
    run["snapshots"][0]["actors"][0]["y"] = 1.
    box_yaw = .015
    for i, decision in enumerate(run["decisions"]):
        decision["observation"]["ego"] = dict(decision["observation"]["ego"], ego_box_yaw_rad=box_yaw,
                                               lateral_offset_m=0. if i else 1.)
    end = run["snapshots"][-1]["actors"][0]
    end.update(y=1.85 - math.cos(box_yaw) - 2.*math.sin(box_yaw) - 1.e-6, pitch=2., roll=3.)
    assert matrix._terminal_evidence_v43(row, profile)["terminal_reason"] == "completed"
    end["y"] += 2.e-6
    with pytest.raises(ValueError, match="lane footprint"):
        matrix._terminal_evidence_v43(row, profile)
    end["y"] = 0.
    last = run["decisions"][-1]["observation"]["ego"]
    last["relative_heading_rad"] = .6
    with pytest.raises(ValueError, match="lane footprint"):
        matrix._terminal_evidence_v43(row, profile)
    last["relative_heading_rad"] = 0.
    row["safe"] = False
    with pytest.raises(ValueError, match="safety label"):
        matrix._terminal_evidence_v43(row, profile)
    row["metrics"]["legal"] = False
    with pytest.raises(ValueError, match="lane footprint"):
        matrix._terminal_evidence_v43(row, profile)


def test_r5_box_invariants_cover_settle_and_post_contact_frames(raw_collision_v43):
    row, _, _ = raw_collision_v43
    run = row["run"]
    snaps = run["snapshots"]
    snaps.insert(0, dict(frame=1999, actors=[dict(a, frame=1999) for a in snaps[0]["actors"]]))
    assert matrix._rigid_boxes_ok_v43(run)
    for tick, index, key, bad in ((0, 2, "extent", [2., 1., .800002]),
                                  (1, 0, "box_offset", [0., 0.]),
                                  (-2, 2, "extent", [2., 0., .8]),
                                  (-1, 3, "box_offset", [0., 0., float("nan")]),
                                  (-1, 0, "extent", [2., .9, .8])):
        actor = snaps[tick]["actors"][index]
        original, actor[key] = actor[key], bad
        with pytest.raises(ValueError, match="geometry|extent"):
            matrix._terminal_evidence_v43(row, extract_contact_profile(run))
        actor[key] = original


def test_r4_corridor_waypoint_float_tie_retains_first_lane(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/E/exogenous"][M])
    row["root"]["rotations"][0] = [0., .01, 0.]
    # Location.distance rounds both distances to 4.743408203125. The second
    # waypoint would give a lateral displacement over four metres.
    ego = dict(x=2.500000238418579, y=3.9999899864196777, z=.5, yaw=0.)
    assert matrix._terminal_route_v43(row, ego)[2] == ego["y"]
    ego["x"] = 2.50001
    assert matrix._terminal_route_v43(row, ego)[2] > 4.


def test_r4_prior_corridor_stop_applies_to_completion_missing_actor_and_timeout(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/E/exogenous"][M])
    run, root = row["run"], row["root"]

    def reason():
        return matrix._terminal_evidence_v43(row, extract_contact_profile(run))["terminal_reason"]

    # CARLA's float Location rounds the registered ordinate to 4000 m.
    # At exactly four metres the writer still accepts another drive.
    for point in root["upstream_extension"]["route"] + root["route"]:
        point[1] = 3999.9999
    for snapshot in run["snapshots"]:
        snapshot["actors"][0]["y"] = 4000.
    previous, terminal = run["snapshots"][-2:]
    previous["actors"][0].update(x=126.99, y=4004.)
    row["metrics"]["legal"] = False
    assert reason() == "completed"
    previous["actors"][0]["y"] = 3995.999
    with pytest.raises(ValueError, match="after corridor termination"):
        reason()
    previous["actors"][0].update(x=127., y=4000.)
    terminal["actors"].pop(1)
    terminal["missing_actor_ids"] = run["missing_actor_ids"] = [2]
    row["metrics"].update(completed=False, geometric_completed=False)
    with pytest.raises(ValueError, match="after corridor termination"):
        reason()

    del run["missing_actor_ids"]
    run["decisions"] = _v43_worker(M)[0]["decisions"]
    row["metrics"].update(ticks=310, horizon_seconds=310*matrix.fixtures.DT, timeout=True, legal=True)
    _place_terminal_v43(run, root, "E", {}, False)
    assert reason() == "timeout"
    run["snapshots"][157]["actors"][0]["x"] = 106.
    with pytest.raises(ValueError, match="after corridor termination at frame 2157"):
        reason()
    legacy = dict(observation_start_frame=2000, ego_brake_frame=2000, rear_stop_frame=2158)
    assert matrix._can_observe_route_exit_v43(56., 0., 157, legacy, "E_R", "irreversible_legacy")
    assert not matrix._can_observe_route_exit_v43(56., 0., 158, legacy, "E_R", "irreversible_legacy")


def test_r4_legacy_completion_uses_rest_even_if_tracking_cutoff_censors_it(one_root_v43):
    _, episodes = one_root_v43
    row = deepcopy(episodes["0/E_R/exogenous"][M])
    run = row["run"]
    run["follower_cohort"] = run["timeline"]["follower_cohort"] = "irreversible_legacy"
    run["collisions"] = [dict(frame=2075, other_actor_id=2)]
    row["safe"] = False
    run["timeline"].update(tracking_cutoff_frame=2075, rear_brake_frame=2026, rear_stop_frame=None)
    previous = run["snapshots"][-1]
    last = deepcopy(previous)
    last["frame"] = 2158
    for actor in last["actors"]:
        actor["frame"] = 2158
    last["actors"][2]["vx"] = 0.
    run["snapshots"].append(last)
    run["decisions"].append(dict(frame=2157, applied_frame=2158, observation=dict(
        run["decisions"][-1]["observation"], decision_ns=157*50_000_000)))
    row["metrics"].update(ticks=158, horizon_seconds=158*matrix.fixtures.DT)
    profile = extract_contact_profile(run)
    assert matrix._terminal_evidence_v43(row, profile)["terminal_reason"] == "completed"
    previous["actors"][2]["vx"] = .099
    with pytest.raises(ValueError, match="after corridor termination at frame 2157"):
        matrix._terminal_evidence_v43(row, profile)
    assert run["timeline"]["rear_stop_frame"] is None


def test_r2_reconcile_terminal_actors_and_project_route(raw_collision_v43):
    row, compact, evidence = raw_collision_v43
    run = row["run"]
    terminal = run["snapshots"][-1]
    run["actors"]["unspawned"] = None
    assert evidence() == compact
    assert compact["expected_actor_ids"] == compact["terminal_actor_ids"] == [1, 2, 3, 4]
    assert compact["route_forward_waypoints_in_30m"] == 0
    van = terminal["actors"].pop()
    assert van["actor_id"] == run["actors"]["van"]
    with pytest.raises(ValueError, match="terminal actor"):
        evidence()
    terminal["actors"].append(van)
    ego = terminal["actors"][0]
    ego.update(x=102.05, y=0., yaw=0.)
    assert matrix._terminal_route_v43(row, ego)[0] == 6
    with pytest.raises(ValueError, match="post-collision"):
        evidence()
    del run["post_collision_route_exit"], run["post_collision_route_exit_frame"]
    row["metrics"].update(completed=True, geometric_completed=True, legal=True)
    with pytest.raises(ValueError, match="completion station"):
        evidence()
    ego.update(x=106.)
    assert evidence()["terminal_reason"] == "completed"


def test_r2_signed_terminal_reason_and_actor_roster(signed_dev_replay_v43):
    ledger, replay, _ = signed_dev_replay_v43
    arm = ledger["0/E/exogenous"]["arms"][M]
    arm.update(terminal_reason="post_collision_route_exit", completed=False, route_exited=True,
               route_exit_frame=2157, route_forward_waypoints_in_30m=0, route_position_m=52.05)
    replay(ledger)
    for change in (dict(route_exited=False, route_exit_frame=None), dict(route_exit_frame=2156),
                   dict(route_forward_waypoints_in_30m=6), dict(terminal_actor_ids=[1, 2]),
                   dict(terminal_actor_ids=[1, 2], expected_actor_ids=[1, 2]), dict(route_position_m=80.),
                   dict(missing_actor_ids=[2]), dict(expected_actor_ids=[1, 4])):
        changed = deepcopy(ledger)
        changed["0/E/exogenous"]["arms"][M].update(change)
        with pytest.raises(ValueError, match="terminal"):
            replay(changed)


def test_r2_signed_legacy_effort_must_cover_approach(signed_dev_replay_v43):
    ledger, replay, _ = signed_dev_replay_v43
    burden = ledger["0/N/exogenous"]["burden"]
    assert burden["paired_ticks"] == 157
    for brake, steer in ((.75, 0.), (0., 1.5)):
        burden.update(C_progress=0., C_brake=brake, C_steer=steer, legacy_speed_deficit=0., legacy_effort=0.,
                      legacy_profile_burden=0., full_horizon_scalar=brake+steer,
                      paired_observed_horizon_burden=brake+steer, legacy_brake_sum=0., legacy_steer_sum=0.,
                      post_prehistory_brake_sum=157*brake, post_prehistory_steer_sum=157*steer)
        with pytest.raises(ValueError, match="legacy effort"):
            replay(ledger)
        burden.update(post_prehistory_brake_sum=0., post_prehistory_steer_sum=0.)
        with pytest.raises(ValueError, match="legacy effort"):
            replay(ledger)


def test_t17_signed_dev_replay_binds_burden_artifacts_and_diagnostics(signed_dev_replay_v43):
    ledger, replay, history = signed_dev_replay_v43
    for field in ("common_primary_cert_compatibility", "final_panel_compatibility_v4_3"):
        with pytest.raises(ValueError, match="contradictory"):
            replay(ledger, **{field: {}})
    for name in (P, V5, "V4.2"):
        workers = deepcopy(history["tree_workers"])
        workers[name]["reset"]["config"]["conditional_recovery"] = False
        with pytest.raises(ValueError, match="worker configuration"):
            replay(ledger, tree_workers=workers)
        workers = deepcopy(history["tree_workers"])
        workers[name]["reset"]["compiled_bytecode_digest"] = None
        with pytest.raises(ValueError, match="digest"):
            replay(ledger, tree_workers=workers)
    changed = deepcopy(ledger)
    changed["0/N/exogenous"]["arms"][V5]["tree_artifacts"]["support_digest"] = "f"*64
    with pytest.raises(ValueError, match="tree artifacts"):
        replay(changed)
    changed = deepcopy(ledger)
    changed["0/N/exogenous"]["burden"].update(C_progress=.060, C_brake=0., C_steer=0., legacy_speed_deficit=0.,
                                              legacy_effort=0., legacy_profile_burden=0., full_horizon_scalar=.060,
                                              paired_observed_horizon_burden=.060)
    with pytest.raises(ValueError, match="legacy burden"):
        replay(changed)


def test_t17_common_primary_er_rejects_certification_and_both_dev_diagnostics(final_v43):
    key = "0/E_R/exogenous"
    cell = _cell_v43("E_R", hits=(B, M, V5), selection=True)
    ref, trial = _row(100, [(4, 2)], ticks=157), _row(200, [(4, 2)], ticks=157)
    _steps(trial)[4]["observation"]["ego"]["speed_mps"] += .001
    cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(ref, trial)
    assert cell["edges"]["emergency_to_candidate"].classification == "COMMON_PRIMARY_ONLY"
    dev = {f"0/{r}/exogenous": _cell_v43(r, selection=True) for r in v4._regimes("discover")}
    dev[key] = cell
    result = v4._score(dev, "discover", expected_roots=["0"], protocol_version=V43)
    common = result["common_primary_cert_compatibility"]
    assert common == v4.diagnose_common_primary_cert_compatibility(
        v4._serialize(deepcopy(dev)), expected_episode_ids=dev, candidate_arm=V5, roster=v4.ROSTER_V4_3)
    assert common["by_edge"]["emergency_to_candidate"]["exposure_failure_families"] == ["a"]
    assert common["episodes"][key]["containment"] == "UNRESOLVED"
    assert "parent_to_candidate" in common["by_edge"]
    final = result["final_panel_compatibility_v4_3"]
    assert final["common_primary_exposure_failures"] == final["unresolved_native_containment"] == [key]
    del cell["arms"][P], cell["edges"]["parent_to_candidate"]
    final_v43[key] = cell
    score = _final_score(final_v43)
    assert score["status"] == "STOP_INVALID_PANEL" and score["inherited_harm_containment"] == "UNRESOLVED"


def test_t17_descriptive_comparator_cannot_resolve_common_noncompletion():
    ledger = {f"0/{r}/exogenous": _cell_v43(r, selection=True) for r in ("E", "N", "R")}
    key = "0/N/exogenous"
    for cell in ledger.values():
        cell["arms"]["V4.2"] = dict(cell["arms"][B5])
        cell["v42_comparator_burden"] = dict(cell["burden"])
    for name in v4.ROSTER_V4_3:
        ledger[key]["arms"][name].update(completed=False, timeout=True, safe=False)
    ledger[key]["burden"]["C_completion"] = 1.
    score = v4._score(ledger, protocol_version=V43)
    assert score["common_benign_noncompletion"] == [key] and score["status"] == "STOP_INVALID_PANEL"


@pytest.mark.parametrize("regime", ["E", "E_R", "T"])
@pytest.mark.parametrize("timeout", [False, True])
def test_v43_observed_collision_failure_retains_credit_and_discloses_old_rule(final_v43, regime, timeout):
    key = f"0/{regime}/exogenous"
    cell = final_v43[key] = _cell_v43(regime, hits=(B, M), timeout=M if timeout else None)
    cell["arms"][M].update(completed=False, legal=False,
                            terminal_reason="timeout" if timeout else "post_collision_route_exit")
    if not timeout:
        arm = cell["arms"][M]
        arm.update(route_exited=True, route_exit_frame=arm["terminal_frame"], route_forward_waypoints_in_30m=0,
                   route_position_m=52.05)
    result = _final_score(final_v43)
    assert result["status"] == "PASSED_OVERLAY_CERTIFICATION_V4" and result["net_verified_E"] == 1
    assert result["historical_all_arm_completion_sensitivity"] == [[key, M]]
    assert not result["invalid_evidence"]
    cell["arms"][M].pop("terminal_snapshot_frame")
    assert _final_score(final_v43)["status"] == "STOP_INVALID_PANEL"


@pytest.mark.parametrize("name", [V5, M])
def test_v43_zero_contact_timeout_cannot_produce_rescue(final_v43, name):
    cell = final_v43["0/E/exogenous"] = _cell_v43("E", hits=(B, M) if name == V5 else (B,), timeout=name)
    assert not cell["arms"][name]["safe"] and not cell["arms"][name]["rescue_eligible"]
    result = _final_score(final_v43)
    assert result["status"] == "STOP_NO_WINNER" and not result["invalid_evidence"]
    assert "delta_e_vs_emg" in result["failed_gates"] and result["net_verified_E"] == 0
    assert result["historical_all_arm_completion_sensitivity"] == [["0/E/exogenous", name]]


@pytest.mark.parametrize("regime", ["N", "R"])
def test_v43_benign_timeout_still_vetoes(final_v43, regime):
    key = f"0/{regime}/exogenous"
    cell = final_v43[key] = _cell_v43(regime, timeout=V5)
    result = _final_score(final_v43)
    assert result["status"] == "STOP_NO_WINNER"
    assert "candidate_benign_noncompletion" in result["failed_gates"]
    for arm in cell["arms"].values():
        arm.update(completed=False, timeout=True, safe=False)
    assert _final_score(final_v43)["status"] == "STOP_INVALID_PANEL"


@pytest.mark.parametrize("change,reason", [
    (dict(safe=False, completed=False), "incomplete_final_trajectory"),
    (dict(safe=False, completed=False, timeout=True), "incomplete_final_trajectory"),
    (dict(terminal_snapshot_frame=1), "incomplete_final_trajectory"),
    (dict(follower_tracking_ok=False), "unverified_follower_tracking"),
    (dict(legal=False, safe=False), "illegal_reference"),
])
def test_v43_missing_termination_or_integrity_fails_closed(final_v43, change, reason):
    key = "0/T/exogenous"
    final_v43[key]["arms"][B5].update(change)
    result = _final_score(final_v43)
    assert result["status"] == "STOP_INVALID_PANEL" and [key, B5, reason] in result["invalid_evidence"]


def test_v43_incomplete_followup_cannot_erase_secondary_harm(final_v43):
    key = "0/E/exogenous"
    cell = final_v43[key] = _cell_v43("E", hits=(B, M), contacts={V5: [(153, 2), (157, 3)]})
    cell["arms"][V5].update(completed=False, terminal_reason="post_collision_route_exit", route_exited=True,
                            route_exit_frame=cell["arms"][V5]["terminal_frame"], route_forward_waypoints_in_30m=0,
                            route_position_m=52.05)
    result = _final_score(final_v43)
    assert result["status"] == "STOP_INVALID_PANEL" and result["inherited_harm_containment"] == "UNRESOLVED"
    assert [key, V5, "right_censored_harm_ambiguity"] in result["invalid_evidence"]
    assert any(a["actor_role"] == "rear" for a in result["incremental_harm_atoms"])
    assert any(a["actor_role"] == "rear" for a in result["extra_native_harm_atoms"])


@pytest.mark.parametrize("nominal,rear,pass50,pass55", [
    (.050623, .050, False, True), (.0551, .050, False, False), (.049, .050, True, True),
    (.050, .050, True, True), (.055, .050, False, True), (.049, .05001, False, False),
])
def test_v43_paired_burden_disclosures_and_binding_gate(nominal, rear, pass50, pass55):
    ledger = {}
    for i in range(2):
        for regime, value in (("E", 0.), ("N", nominal), ("R", rear)):
            cell = _cell_v43(regime, selection=True, family=str(i), burden=value,
                             hits=(B, M, P) if regime == "E" else ())
            cell["arms"]["V4.2"] = dict(cell["arms"][B5])
            if regime != "E":
                cell["burden"]["full_horizon_scalar"] += i * .02
                cell["v42_comparator_burden"] = dict(legacy_profile_burden=.04 + i*.008,
                                                     full_horizon_scalar=.06 + i*.01)
            ledger[f"{i}/{regime}/exogenous"] = cell
    result = v4._score(ledger, protocol_version=V43)
    assert (result["original_eps_n_benchmark"], result["binding_eps_n"], result["binding_eps_r"]) == (.05, .055, .05)
    assert result["Pass_50"] is pass50 and result["Pass_55"] is pass55
    assert result["status"] == ("PASSED_SELECTION_V4_3" if pass55 else "STOP_NO_WINNER")
    assert result["failed_gates"] == ([] if pass55 else ["c_n" if nominal > .055 else "c_r"])
    assert result["c_n_full_horizon"] == pytest.approx(nominal + .03)
    assert result["c_r_full_horizon"] == pytest.approx(rear + .03)
    assert result["v42_comparator_burden"] == pytest.approx(dict(
        c_n_legacy=.044, c_n_full_horizon=.065, v5_minus_v42_legacy=nominal-.044,
        v5_minus_v42_full_horizon=nominal+.03-.065))


def test_v43_final_panel_diagnostic_projects_exposure_and_native_containment():
    key = "0/E/exogenous"
    ledger = {key: _cell_v43("E", hits=(B, M), timeout=M, selection=True)}
    report = v4.diagnose_final_panel_compatibility_v4_3(ledger, expected_episode_ids=[key])
    assert report["compatible"] and not report["certification_ready"] and not report["invalid_evidence"]
    assert report["observed_adverse_noncompletion"] == report["original_all_arm_completion_would_reject"] == [[key, M]]
    assert not v4.diagnose_final_panel_compatibility_v4_3(ledger, expected_episode_ids=[])["compatible"]
    common = ledger["1/E/exogenous"] = _cell_v43("E", hits=(B, M, V5), selection=True)
    left, right = _row(100, [(4, 2)], ticks=157), _row(200, [(4, 2)], ticks=157)
    _steps(right)[4]["observation"]["ego"]["speed_mps"] += .001
    common["edges"]["emergency_to_candidate"] = matrix._couple_v4(left, right)
    report = v4.diagnose_final_panel_compatibility_v4_3(ledger, expected_episode_ids=ledger)
    assert report["diagnostic_status"] == "UNRESOLVED"
    assert report["common_primary_exposure_failures"] == report["unresolved_native_containment"] == ["1/E/exogenous"]
    ledger[key] = _cell_v43("E", hits=(B,), timeout=M, selection=True, contacts={M: [(308, 2)]})
    arms = ledger[key]["arms"]
    arms[B5].pop("terminal_snapshot_frame")
    arms[B]["follower_tracking_ok"] = False
    report = v4.diagnose_final_panel_compatibility_v4_3(ledger, expected_episode_ids=ledger)
    assert report["diagnostic_status"] == "INVALID_EVIDENCE" and report["invalid_evidence"]
    assert report["trajectory_evidence_incomplete"] == [[key, B5]]
    assert report["unverified_follower_tracking"] == [[key, B]]
    assert report["right_censored_harm_ambiguity"] == [[key, M]]
    assert report == v4.diagnose_final_panel_compatibility_v4_3(v4._serialize(ledger), expected_episode_ids=ledger)


def test_stress_64_restoration_and_all_excluded_siblings_are_auditable():
    episodes = {"64/E": _cell("stress", hits=(B, P)), "1/E": _cell("win"), "2/E": _cell("win"),
                "3/E": _cell("timeout", hits=(B, M), timeout=P), "4/E": _cell("late"),
                "5/E": _cell("uncoupled"), "6/E": _cell("m-timeout", hits=(B, P), timeout=M)}
    episodes["2/E"]["edges"].pop("parent_to_candidate")
    base = _row(100, [(4, 2)])
    episodes["4/E"]["edges"]["emergency_to_candidate"] = matrix._couple_v4(base, _row())
    trial = _row()
    _steps(trial)[1]["receipt"]["u_applied"]["gear"] = 2
    episodes["5/E"]["edges"]["parent_to_candidate"] = matrix._couple_v4(base, trial).to_dict()
    report = promotion.classify_family_rescue_decomposition_v4(episodes, parent_arm=P, candidate_arm=V)
    assert report["parent_improvement_families"] == ["late", "m-timeout", "stress", "timeout", "uncoupled", "win"]
    assert report["restored_emergency_safe_families"] == ["stress"]
    assert report["verified_dual_reference_rescue_families"] == ["win"]
    details = report["episode_details"]
    assert details["1/E"]["verified_dual_reference_rescue"] and not details["2/E"]["verified_dual_reference_rescue"]
    assert details["64/E"]["Y_M"] and not details["64/E"]["Y_P"] and details["64/E"]["Y_V"]
    excluded = report["set_difference_exclusions"]
    assert set(excluded) == set(episodes) - {"1/E"}
    assert excluded["64/E"] == ["m_already_safe_restoration_only"]
    assert excluded["2/E"] == ["missing_direct_edge"]
    assert "parent_zero_contact_timeout" in excluded["3/E"] and "m_zero_contact_timeout" in excluded["6/E"]
    assert excluded["4/E"] == ["post_contact_divergence"]
    assert excluded["5/E"] == ["non_strict_coupling"]


def test_conservative_inheritance_uses_only_the_lower_bound():
    lead, rear = (HarmAtom("1/E", "f", "E", role, "secondary_role", 7) for role in ("lead", "rear"))

    def evaluate(*upper, verified=True, flip=False):
        return promotion.evaluate_inherited_harm_containment_v4(
            h_upper_candidate=frozenset(upper), h_lower_reference=frozenset({lead}),
            incremental_harm_verified=verified, secondary_uncertainty_can_flip=flip)

    assert evaluate(lead)["status"] == "CONTAINED"
    assert evaluate(lead, rear) == dict(status="VIOLATED", extra_atoms=frozenset({rear}))
    assert evaluate(lead, rear, flip=True)["status"] == "UNRESOLVED"
    assert evaluate(lead, verified=False)["status"] == "UNRESOLVED"


@pytest.fixture
def passing_stage1_panel():
    panel = {"1/E": _cell("a"), "2/E": _cell("b"),
             "1/N": _cell("a", hits=(), regime="N"), "1/R": _cell("a", hits=(), regime="R")}
    assert v4._score(panel)["status"] == "PASSED_SELECTION_V4"
    return panel


@pytest.mark.parametrize("regime", ["N", "R"])
@pytest.mark.parametrize("field,value,reason", [
    ("safe", False, "candidate_benign_unsafe"), ("legal", False, "legality"),
    ("completed", False, "candidate_benign_noncompletion"),
    ("timeout", True, "candidate_benign_noncompletion"),
    ("C_completion", 1.e-12, "candidate_benign_noncompletion"),
])
def test_v42_absolute_benign_veto(passing_stage1_panel, regime, field, value, reason):
    key = f"1/{regime}"
    cell = passing_stage1_panel[key]
    if field == "safe":
        # Equal harm across all arms defeats relative checks alone.
        passing_stage1_panel[key] = _cell("a", hits=v4.ROSTER_V4, regime=regime)
    elif field == "C_completion":
        cell["burden"][field] = value
    else:
        cell["arms"][V][field] = value
    result = v4._score(passing_stage1_panel)
    assert result["status"] == "STOP_NO_WINNER" and result["failed_gates"] == [reason]
    assert result["LostT1"] == 0 and result["c_n"] == result["c_r"] == 0.


@pytest.mark.parametrize("regime", ["N", "R"])
def test_v42_common_benign_timeout_vs_candidate_livelock(passing_stage1_panel, regime):
    key = f"1/{regime}"
    cell = passing_stage1_panel[key]
    for arm in cell["arms"].values():
        arm.update(safe=False, completed=False, timeout=True)
    cell["burden"]["C_completion"] = 1.
    result = v4._score(passing_stage1_panel)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert [key, "common_benign_noncompletion"] in result["invalid_evidence"]
    assert result["common_benign_noncompletion"] == [key] and not result["candidate_benign_noncompletion"]
    cell["arms"][B].update(safe=True, completed=True, timeout=False)
    result = v4._score(passing_stage1_panel)
    assert result["status"] == "STOP_NO_WINNER"
    assert "candidate_benign_noncompletion" in result["failed_gates"]
    assert result["candidate_benign_noncompletion"] == [key] and not result["common_benign_noncompletion"]


def test_stage1_protection_before_headroom_and_dual_rescue_floor():
    panel = {"1/E": _cell("a"), "1/N": _cell("a", hits=(), regime="N", burden=.05),
             "1/R": _cell("a", hits=(), regime="R", burden=.05)}
    assert v4._score(panel)["status"] == "INCONCLUSIVE_PARENT_HEADROOM"
    panel["1/N"]["burden"]["legacy_profile_burden"] = .050000000000001
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and "c_n" in result["failed_gates"]
    panel["1/N"]["burden"]["legacy_profile_burden"] = .05
    panel["1/R"]["arms"][V]["legal"] = False
    assert v4._score(panel)["status"] == "STOP_NO_WINNER"
    panel["1/R"]["arms"][V]["legal"] = True
    panel["2/E"] = _cell("b", hits=(B, M, V))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["LostT1"] == 1
    panel["2/E"] = _cell("b", hits=(B, P))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["failed_gates"] == ["parent_family_gain"]
    panel["2/E"] = _cell("b")
    assert v4._score(panel)["status"] == "PASSED_SELECTION_V4"
    panel["2/E"] = _cell("b", hits=(B, P, V))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["incremental_harm_atoms"]
    ref, cand = _row(), _row()
    _steps(cand)[0]["receipt"]["u_applied"]["gear"] = 2
    panel["2/E"]["edges"]["emergency_to_candidate"] = matrix._couple_v4(ref, cand)
    result = v4._score(panel)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert result["inherited_harm_containment"] == "UNRESOLVED"
    assert result["direct_pair_couplings"]["emergency_to_candidate"]["UNRESOLVED"] == 1


def test_secondary_harm_survives_common_primary():
    a, b = _common_pair()
    cell = _cell("f", hits=(B, M, P, V))
    for name, row in ((M, a), (V, b)):
        arm = cell["arms"][name]
        arm.update(contact_profile=_contact(row), censoring=contact_censoring_metadata(
            _contact(row), last_applied_frame=10))
    cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(a, b)
    result = v4._score({"1/E": cell, "1/N": _cell("f", hits=(), regime="N"),
                        "1/R": _cell("f", hits=(), regime="R")})
    assert result["status"] != "PASSED_SELECTION_V4"
    assert "incremental_harm" in result["failed_gates"]
    assert [atom["actor_role"] for atom in result["incremental_harm_atoms"]] == ["rear"]


@pytest.mark.parametrize("edge,compatible", [
    ("native_to_emergency", True), ("native_to_b5", True), ("parent_to_candidate", True),
    ("native_to_candidate", False), ("emergency_to_candidate", False)])
def test_dev_common_primary_replays_certification_uncertainty_by_edge(edge, compatible):
    cell = _cell("family", hits=v4.ROSTER_V4)
    ref, cand = _row(100, [(4, 2)]), _row(300, [(4, 2)])
    _steps(cand)[4]["observation"]["ego"]["speed_mps"] += .001
    cell["edges"][edge] = matrix._couple_v4(ref, cand)
    assert cell["edges"][edge].classification == "COMMON_PRIMARY_ONLY"
    ledger = {"0/E": cell, "1/E": deepcopy(cell)}
    expected = ["0/E", "1/E"]
    report = v4.diagnose_common_primary_cert_compatibility(ledger, expected_episode_ids=expected)
    assert report == v4.diagnose_common_primary_cert_compatibility(
        v4._serialize(deepcopy(ledger)), expected_episode_ids=expected)
    assert report["certification_ready"] is False
    assert report["diagnostic_status"] == ("COMPATIBLE" if compatible else "UNRESOLVED")
    assert report["compatible"] is compatible
    assert report["by_edge"][edge]["episodes"] == ["0/E", "1/E"]
    assert report["by_edge"][edge]["exposure_failure_families"] == (
        ["family"] if edge == "emergency_to_candidate" else [])
    assert report["episodes"]["0/E"]["containment"] == ("CONTAINED" if compatible else "UNRESOLVED")


def test_dev_common_primary_reference_cannot_cover_candidate_secondary_harm():
    a, b = _common_pair()
    cell = _cell("family", hits=(B, M, V))
    for arm, row in ((B, a), (M, b), (V, b)):
        cell["arms"][arm]["contact_profile"] = _contact(row)
    cell["edges"]["native_to_emergency"] = matrix._couple_v4(a, b)
    report = v4.diagnose_common_primary_cert_compatibility({"4/E": cell}, expected_episode_ids=["4/E"])
    assert report["by_edge"]["native_to_emergency"]["incompatible_episodes"] == ["4/E"]
    assert report["episodes"]["4/E"]["containment"] == "UNRESOLVED"
    assert report["episodes"]["4/E"]["extra_native_harm_atoms"][0]["actor_role"] == "rear"


@pytest.mark.parametrize("prefix,applied", [(156, 157), (157, 158), (190, 191)])
def test_dev_edge_must_fit_matched_157_tick_horizon(prefix, applied):
    cell = _cell("family", hits=(), ticks=157)
    ref, cand = _row(ticks=191), _row(ticks=191)
    _brake(cand, prefix)
    edge = cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(ref, cand)
    assert edge.exposure_verified and edge.prefix_end_applied_frame == prefix
    assert edge.coupling.first_divergence_applied_frame == applied
    ledger = {"0/E": cell}
    report = v4.diagnose_common_primary_cert_compatibility(ledger, expected_episode_ids=["0/E"])
    assert report == v4.diagnose_common_primary_cert_compatibility(
        v4._serialize(deepcopy(ledger)), expected_episode_ids=["0/E"])
    left, right = cell["arms"][M], cell["arms"][V]
    if prefix == 156:
        assert v4._replay_edge(edge.to_dict(), left, right) == edge
        assert report["compatible"] and report["diagnostic_status"] == "COMPATIBLE"
    else:
        with pytest.raises(ValueError, match="outside matched"):
            v4._replay_edge(edge.to_dict(), left, right)
        assert report["compatible"] is False and report["diagnostic_status"] == "OUT_OF_HORIZON_EDGE"
        assert report["by_edge"]["emergency_to_candidate"]["incompatible_episodes"] == ["0/E"]
        assert report["by_edge"]["emergency_to_candidate"]["exposure_failure_families"] == ["family"]


@pytest.mark.parametrize("len_a,len_b", [(157, 158), (158, 157)])
def test_dev_common_primary_unmatched_end_at_matched_horizon(len_a, len_b):
    cell = _cell("family", hits=v4.ROSTER_V4, ticks=len_a)
    ref, cand = _row(100, [(4, 2)], len_a), _row(300, [(4, 2)], len_b)
    left, right = cell["arms"][B], cell["arms"][B5]
    profile = _contact(cand)
    right.update(ticks=len_b, contact_profile=profile,
                 censoring=contact_censoring_metadata(profile, last_applied_frame=len_b))
    edge = cell["edges"]["native_to_b5"] = matrix._couple_v4(ref, cand)
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.common_primary_tick == 4
    assert edge.coupling.reason == "unmatched_end"
    assert edge.prefix_end_applied_frame == edge.first_mismatch_tick == edge.coupling.coupling_failure_tick == 157
    assert v4._replay_edge(edge.to_dict(), left, right) == edge
    report = v4.diagnose_common_primary_cert_compatibility({"0/E": cell}, expected_episode_ids=["0/E"])
    assert report["compatible"] and report["diagnostic_status"] == "COMPATIBLE"

    # The exception belongs only to the actual end of an unequal pair.
    for a, b in ((157, 157), (158, 159)):
        with pytest.raises(ValueError, match="outside matched"):
            v4._replay_edge(edge.to_dict(), dict(left, ticks=a), dict(right, ticks=b))
    short = _redigest(dict(edge.to_dict(), prefix_end_applied_frame=156))
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(short, left, right)
    contradictory = edge.to_dict()
    contradictory["strict_receipt"]["divergence_kind"] = "policy_command_divergence"
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(_redigest(contradictory), left, right)


def test_dev_rejects_transplanted_one_tick_no_divergence():
    cell = _cell("family", hits=(), ticks=157)
    edge = cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(_row(ticks=1), _row(ticks=1))
    assert edge.coupling.reason == "no_divergence" and edge.prefix_end_applied_frame == 1
    assert edge.exposure_verified and edge.suffix_verified
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(edge.to_dict(), cell["arms"][M], cell["arms"][V])
    report = v4.diagnose_common_primary_cert_compatibility({"0/E": cell}, expected_episode_ids=["0/E"])
    assert report["diagnostic_status"] == "OUT_OF_HORIZON_EDGE" and not report["compatible"]
    assert report["by_edge"]["emergency_to_candidate"]["exposure_failure_families"] == ["family"]


def test_dev_matched_horizon_allows_full_prefix_without_divergence():
    cell = _cell("family", hits=(), ticks=157)
    edge = cell["edges"]["native_to_b5"] = matrix._couple_v4(_row(ticks=157), _row(ticks=157))
    assert edge.coupling.reason == "no_divergence" and edge.prefix_end_applied_frame == 157
    left, right = cell["arms"][B], cell["arms"][B5]
    assert v4._replay_edge(edge.to_dict(), left, right) == edge
    assert v4.diagnose_common_primary_cert_compatibility({"0/E": cell}, expected_episode_ids=["0/E"])["compatible"]
    right["ticks"] += 1
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(edge.to_dict(), left, right)
    report = v4.diagnose_common_primary_cert_compatibility({"0/E": cell}, expected_episode_ids=["0/E"])
    assert report["diagnostic_status"] == "OUT_OF_HORIZON_EDGE" and not report["compatible"]


def test_dev_rejects_mismatch_past_last_decision_even_on_unresolved_edge():
    cell = _cell("family", hits=(), ticks=157)
    ref, cand = _row(ticks=158), _row(ticks=158)
    _steps(cand)[157]["observation"]["ego"]["speed_mps"] += .001
    edge = matrix._couple_v4(ref, cand)
    assert edge.classification == "UNRESOLVED" and edge.first_mismatch_tick == 157
    data = cell["edges"]["parent_to_candidate"] = _redigest(dict(edge.to_dict(), prefix_end_applied_frame=157))
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(data, cell["arms"][P], cell["arms"][V])
    report = v4.diagnose_common_primary_cert_compatibility({"0/E": cell}, expected_episode_ids=["0/E"])
    assert report["diagnostic_status"] == "OUT_OF_HORIZON_EDGE" and not report["compatible"]


@pytest.mark.parametrize("defect", ["missing_edge", "extra_edge", "missing_episode", "extra_episode",
                                    "no_inventory", "invalid_exposure", "transplanted_exposure", "unresolved"])
def test_common_primary_diagnostic_requires_complete_resolved_evidence(defect):
    cell = _cell("family", hits=v4.ROSTER_V4)
    ledger, expected = {"0/E": cell}, ["0/E"]
    if defect == "missing_edge":
        del cell["edges"]["native_to_candidate"]
    elif defect == "extra_edge":
        cell["edges"]["unknown"] = cell["edges"]["native_to_b5"]
    elif defect == "missing_episode":
        expected.append("1/E")
    elif defect == "extra_episode":
        ledger["1/E"] = deepcopy(cell)
    elif defect == "no_inventory":
        expected = None
    elif defect == "transplanted_exposure":
        # A genuine no-contact edge cannot verify this episode's reference contact.
        other = _cell("family", hits=())["edges"]["emergency_to_candidate"]
        assert other.exposure_verified and other.strict_receipt["ref_first_contact_tick"] is None
        cell["edges"]["emergency_to_candidate"] = other
    elif defect == "invalid_exposure":
        edge = cell["edges"]["emergency_to_candidate"].to_dict()
        cell["edges"]["emergency_to_candidate"] = _redigest(dict(edge, exposure_verified=False))
    else:
        ref, cand = _row(100, [(4, 2)]), _row(300, [(4, 2)])
        _steps(cand)[4]["observation"]["ego"]["speed_mps"] += .001
        cell["edges"]["native_to_b5"] = matrix._couple_v4(ref, cand)
        _steps(cand)[0]["receipt"]["u_applied"]["gear"] = 2
        cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(ref, cand)
        assert cell["edges"]["emergency_to_candidate"].classification == "UNRESOLVED"
    report = v4.diagnose_common_primary_cert_compatibility(ledger, expected_episode_ids=expected)
    assert report["compatible"] is report["certification_ready"] is False
    if defect in ("unresolved", "invalid_exposure", "transplanted_exposure"):
        assert report["diagnostic_status"] == report["episodes"]["0/E"]["containment"] == "UNRESOLVED"
        assert report["by_edge"]["emergency_to_candidate"]["exposure_failure_families"] == ["family"]
    else:
        assert report["diagnostic_status"] == "INVALID_EVIDENCE" and report["invalid_evidence"]


def test_rollout_summary_uses_actual_arm_commits(monkeypatch):
    rows = []
    for name in (B, B5):
        config = dict(matrix.fixtures.F08_CONFIG, arm=name, follower_tail=True)
        seal = matrix.policy_seal(name, config)
        tick = historical.v4.logged_tick(name)
        run = dict(seed=419, actors=dict(ego=1), config=config, prior_sha256=None, timeline={},
                   native_backend=seal["native_backend"], collisions=[], decisions=[tick])
        if name == B5:
            run["settings_digest"] = tick["receipt"]["settings_digest"]
        rows.append(dict(root_id=1, root=dict(root_id=1, family_uid="family-1"), regime="E", arm=name,
                         mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=True, run=run,
                         metrics=dict(completed=True, follower_tracking_ok=True), seal=seal))
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: iter(rows))
    summary = matrix.aggregate_jsonl("synthetic.jsonl")
    assert summary["git_shas"] == {row["arm"]: row["seal"]["code_commit"] for row in rows}


@pytest.mark.parametrize("kind", ["observation_divergence", "post_contact_numerical_divergence", "none",
                                  "autonomous_transmission_state_divergence"])
def test_no_intervention_from_noncommand_divergence_metadata(kind):
    edge = build_direct_edge_evidence_v4(
        strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
        ref_first_contact_tick=4, scenario_identity_match=True, observations_match=True,
        earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1, first_mismatch_tick=1,
        divergence_kind=kind)
    assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed


@pytest.mark.parametrize("lag,clipped", [(0, True), (2, False), (2, True)])
def test_v42_edge_attributed_actuation_at_contact(lag, clipped):
    ref, cand = _row(100, [(5, 2)]), _row(900)
    offer = 4 - lag
    for row in (ref, cand):
        timeline = row["run"]["timeline"]
        _delay(row, lag)
        if clipped:
            timeline["actuation_limits"] = {"brake": .4}
    _steps(cand)[offer]["receipt"]["u_selected"]["brake"] = .8 if clipped else .4
    _brake(cand, 4, selected=False)
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "STRICT_CAUSAL"
    assert edge.rescue_credit_allowed and edge.retention_credit_allowed and edge.exposure_verified
    assert edge.coupling.first_divergence_tick == edge.strict_receipt["actuation_source_tick"] == offer
    assert edge.coupling.first_divergence_applied_frame == 5
    assert edge.strict_receipt["ref_first_contact_tick"] == 5
    for change in (dict(actuation_source_tick=5), dict(divergence_kind="physical_applied_command_divergence"),
                   dict(first_divergence_applied_frame=offer), dict(ref_first_contact_tick=4)):
        wire = dict(edge.to_dict(), strict_receipt=dict(edge.strict_receipt, **change))
        with pytest.raises(ValueError):
            DirectEdgeEvidenceV4.from_dict(_redigest(wire))


@pytest.mark.parametrize("arm,tick", [("candidate", 4), ("reference", 4), ("candidate", 5)])
def test_v42_fifo_rejects_unexplained_post_divergence_actuation(arm, tick):
    ref, cand = _row(100, [(5, 2)]), _row(900)
    _brake(cand, 1)
    assert screen.reconstruct_direct_edge_v4(ref, cand).rescue_credit_allowed
    _brake(cand if arm == "candidate" else ref, tick, selected=False)
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "UNRESOLVED"
    assert edge.coupling.reason == "unexplained_post_divergence_actuation"
    assert edge.first_mismatch_tick == 1 and edge.coupling.coupling_failure_tick == tick
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)


@pytest.mark.parametrize("tick,field", [(0, "u_queued"), (1, "u_queued"), (1, "u_clipped")])
def test_v42_fifo_rejects_contradictory_launch_record(tick, field):
    ref, cand = _row(100, [(5, 2)]), _row(900)
    for row in (ref, cand):
        _delay(row, 2)
    _steps(cand)[1]["receipt"]["u_selected"]["brake"] = .4
    _brake(cand, 3, selected=False)
    step = _steps(cand)[tick]
    record = step["receipt"] if tick == 0 else step
    record[field] = dict(step["receipt"]["u_applied"])
    assert screen.reconstruct_direct_edge_v4(ref, cand).rescue_credit_allowed
    record[field]["brake"] = .9
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "UNRESOLVED" and edge.coupling.reason == "launch_queue_mismatch"
    assert edge.coupling.coupling_failure_tick == tick
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)


def test_v42_fifo_requires_an_independent_launch_measurement():
    ref, cand = _row(100, [(5, 2)]), _row(900)
    for row in (ref, cand):
        _delay(row, 2)
    _steps(cand)[1]["receipt"]["u_selected"]["brake"] = .4
    _brake(cand, 3, selected=False)
    assert screen.reconstruct_direct_edge_v4(ref, cand).rescue_credit_allowed
    for row in (ref, cand):
        del _steps(row)[0]["launch_control"]
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "UNRESOLVED" and edge.coupling.reason == "launch_queue_mismatch"
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)


def test_v42_fifo_checks_identical_feedback_without_an_arm_difference():
    ref, cand = _row(), _row()
    for row in (ref, cand):
        _brake(row, 9, selected=False)
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "UNRESOLVED" and not edge.exposure_verified
    assert edge.coupling.coupling_failure_tick == 9


def test_v42_worker_rejects_authenticated_unexplained_feedback(tmp_path, monkeypatch):
    """Both worker seals are genuine. Only FIFO replay detects the extra brake."""
    from hegel_contingency.track_s import TrackSPlanner

    monkeypatch.setenv("HC_REQUIRE_NATIVE_BACKEND", "0")
    monkeypatch.setenv("HC_LATTICE_BACKEND", "python_reference")
    propose, control = TrackSPlanner.propose, historical.v4.control
    ticks = iter(range(157))

    def offer(planner, observation):
        base = propose(planner, observation)
        return replace(base, brake=.4) if observation.decision_ns == 50_000_000 else base

    monkeypatch.setattr(TrackSPlanner, "propose", offer)
    monkeypatch.setattr(historical.v4, "control", lambda _: control(.4 if next(ticks) in (1, 4) else 0.))
    run, seal, _ = historical._synthetic_policy(tmp_path, B)
    decisions = run["decisions"]
    assert len(decisions) == 157
    assert decisions[4]["receipt"]["u_selected"]["brake"] == 0.
    assert decisions[4]["receipt"]["u_applied"]["brake"] == .4
    with pytest.raises(ValueError, match="FIFO tick 4"):
        matrix._trace(decisions, B)
    root = dict(root_id=1, mechanism="occ_ped_dart", source_manifest_digest="1"*64)
    row = _row()
    run.update(seed=matrix.fixtures.SEED + 1, source_manifest_digest=root["source_manifest_digest"],
               timeline=dict(follower_cohort=run["follower_cohort"]))
    row.update(root=root, mechanism=root["mechanism"], run=run, arm=B, seal=seal, status="PASS", attempt_uid="a")
    reg = dict(active_seals={B: matrix._recorded_seal(B, run, seal).digest()}, executable_commit=seal["code_commit"],
               native_backend_seal=run["native_backend"], follower_cohort=run["follower_cohort"])
    with pytest.raises(ValueError, match="FIFO tick 4"):
        v4._arm_evidence(matrix, reg, B, row, root, "E")


@pytest.mark.parametrize("case", ["physical_only", "autonomous_gear", "after_contact", "wrong_delay",
                                  "wrong_control", "wrong_queue", "unlogged_clip", "late_offer"])
def test_v42_edge_unattributed_or_late_actuation(case):
    ref, cand = _row(100, [(5, 2)]), _row(900)
    if case == "autonomous_gear":
        _steps(cand)[4]["receipt"]["u_applied"]["gear"] += 1
    elif case == "after_contact":
        _brake(cand, 5)
    else:
        _brake(cand, 4, selected=False)
        if case == "late_offer":
            _steps(cand)[5]["receipt"]["u_selected"]["brake"] = .4
        elif case != "physical_only":
            for row in (ref, cand):
                _delay(row, 1 if case == "wrong_delay" else 2)
            selected = _steps(cand)[2]["receipt"]["u_selected"]
            if case == "wrong_control":
                selected["steer"] = .4
            else:
                selected["brake"] = .8 if case == "unlogged_clip" else .4
            if case == "wrong_queue":
                _steps(cand)[4]["receipt"]["u_queued"] = dict(selected, brake=.9)
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.classification == "UNRESOLVED"
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)
    assert edge.strict_receipt["ref_first_contact_tick"] == 5
    if case == "autonomous_gear":
        assert edge.strict_receipt["reason"] == "autonomous_transmission_state_divergence"
    elif case != "after_contact":
        assert edge.strict_receipt["reason"] == "unexplained_physical_divergence"


@pytest.mark.parametrize("metadata", [
    {}, dict(divergence_kind="policy_command_divergence"), dict(actuation_source_tick=1),
    dict(divergence_kind="physical_applied_command_divergence", actuation_source_tick=1),
])
def test_v42_edge_legacy_applied_receipt_cannot_establish_policy_attribution(metadata):
    edge = build_direct_edge_evidence_v4(
        strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
        ref_first_contact_tick=4, scenario_identity_match=True, observations_match=True,
        earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1, first_mismatch_tick=1, **metadata)
    assert edge.classification == "UNRESOLVED"
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)


def test_v42_edge_clipped_away_first_offer_does_not_explain_a_later_application():
    ref, cand = _row(100, [(5, 2)]), _row(900)
    for row, brake in ((ref, .5), (cand, .8)):
        _delay(row, 1)
        row["run"]["timeline"].update(actuation_limits={"brake": .4})
        _steps(row)[1]["receipt"]["u_selected"]["brake"] = brake
        _brake(row, 2, selected=False)
    _brake(cand, 4, selected=False)
    assert screen.reconstruct_direct_edge_v4(ref, cand).classification == "UNRESOLVED"
    _steps(cand)[3]["receipt"]["u_selected"]["brake"] = .6
    edge = screen.reconstruct_direct_edge_v4(ref, cand)
    assert edge.rescue_credit_allowed
    assert edge.coupling.first_divergence_tick == 1
    assert edge.strict_receipt["actuation_source_tick"] == 3
    assert edge.coupling.first_divergence_applied_frame == 5


def _assert_asymmetric_clipping(edge):
    assert edge.classification == "UNRESOLVED"
    assert edge.coupling.reason == "asymmetric_actuation_limits"
    assert edge.strict_receipt["actuation_source_tick"] is None
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)


def test_v42_identical_source_offers_with_asymmetric_first_decision_caps():
    ref, cand = _row(100, [(5, 2)]), _row(900)
    _steps(ref)[0]["actuation_limits"] = {"brake": .4}
    for tick in (1, 3):
        _steps(ref)[tick]["receipt"]["u_selected"]["brake"] = .8
        _steps(ref)[tick]["receipt"]["u_applied"]["brake"] = .4
        for command in ("u_selected", "u_applied"):
            _steps(cand)[tick]["receipt"][command]["brake"] = .4 if tick == 1 else .8
    _assert_asymmetric_clipping(screen.reconstruct_direct_edge_v4(ref, cand))


def test_v42_authenticated_workers_cannot_credit_asymmetric_clipping(tmp_path, monkeypatch):
    """Each worker and FIFO is individually valid. The two effective caps differ."""
    from hegel_contingency.track_s import TrackSPlanner

    monkeypatch.setenv("HC_REQUIRE_NATIVE_BACKEND", "0")
    monkeypatch.setenv("HC_LATTICE_BACKEND", "python_reference")
    root = dict(root_id=1, mechanism="occ_ped_dart", source_manifest_digest="1"*64)
    propose, control = TrackSPlanner.propose, historical.v4.control

    def worker(name, selected, applied):
        def offer(planner, observation):
            base = propose(planner, observation)
            return replace(base, brake=selected.get(observation.decision_ns // 50_000_000, 0.))

        ticks = iter(range(157))
        with monkeypatch.context() as patch:
            patch.setattr(TrackSPlanner, "propose", offer)
            patch.setattr(historical.v4, "control", lambda _: control(applied.get(next(ticks), 0.)))
            run, seal, _ = historical._synthetic_policy(tmp_path, name)
        start = run["decisions"][0]["frame"]
        if name == B:
            run["decisions"][0]["actuation_limits"] = {"brake": .4}
        row = _row(start, [(5, 2)] if name == B else [])
        run.update(seed=matrix.fixtures.SEED + 1, source_manifest_digest=root["source_manifest_digest"],
                   timeline=dict(observation_start_frame=start, follower_cohort=run["follower_cohort"]),
                   snapshots=[dict(frame=start+157)], collisions=row["run"]["collisions"], scene_contacts=[])
        row.update(root=root, mechanism=root["mechanism"], run=run, arm=name, seal=seal,
                   status="PASS", attempt_uid=name)
        return row

    ref = worker(B, {1: .8, 3: .8}, {1: .4, 3: .4})
    cand = worker(M, {1: .4, 3: .8}, {1: .4, 3: .8})
    seals = {r["arm"]: matrix._recorded_seal(r["arm"], r["run"], r["seal"]).digest() for r in (ref, cand)}
    reg = dict(active_seals=seals, executable_commit=ref["seal"]["code_commit"],
               native_backend_seal=ref["run"]["native_backend"], follower_cohort=ref["run"]["follower_cohort"])
    observed = []
    for row in (ref, cand):
        obs, arm, _ = v4._arm_evidence(matrix, reg, row["arm"], row, root, "E")
        assert arm["ticks"] == 157
        observed.append(obs)
    delta = telemetry.classify_trace_divergence_v4(_steps(ref), _steps(cand))
    assert (delta["first_policy_divergence_tick"], delta["first_physical_divergence_tick"]) == (1, 3)
    assert _steps(ref)[3]["receipt"]["u_selected"] == _steps(cand)[3]["receipt"]["u_selected"]
    assert observed[0].profile.first_tick == 5
    _assert_asymmetric_clipping(screen._reconstruct_validated_edge_v4(ref, cand, *observed))
    _assert_asymmetric_clipping(screen.reconstruct_direct_edge_v4(ref, cand))


@pytest.mark.parametrize("location", ["row", "run", "timeline", "first", "late"])
def test_v42_effective_caps_must_match_even_without_feedback_divergence(location):
    ref, cand = _row(), _row()
    source = dict(row=ref, run=ref["run"], timeline=ref["run"]["timeline"],
                  first=_steps(ref)[0], late=_steps(ref)[-1])[location]
    source["actuation_limits"] = {"brake": 1., "steer": 1}
    assert screen.reconstruct_direct_edge_v4(ref, cand).exposure_verified
    source["actuation_limits"]["steer"] = .6
    _assert_asymmetric_clipping(screen.reconstruct_direct_edge_v4(ref, cand))
    if location != "late":
        _steps(cand)[0]["actuation_limits"] = {"steer": .6}
        assert screen.reconstruct_direct_edge_v4(ref, cand).exposure_verified


def test_v42_registration_rejects_failed_missing_and_unbound_geometry(stage1b, qualified):
    options = dict(qualified[0], stage="1B")
    valid = options.pop("external_geometry_replay_receipt")
    manifest = stage1b.manifest
    reg = v4.build_overlay_registration_v4(manifest, **options, external_geometry_replay_receipt=valid)
    probe = deepcopy(stage1b.probe)
    probe["corridors"][-1]["samples"][-1]["waypoint"]["width_m"] = 2.79
    packet = _crossval(stage1b, reseal(probe))
    assert packet["all_15_passed"] is False
    assert [c["passed"] for c in packet["corridors"]] == [True] * 14 + [False]
    with pytest.raises(ValueError, match="packet seal"):
        v4.canonical_geometry_receipt_v4(dict(packet, all_15_passed=True))
    failed = v4.canonical_geometry_receipt_v4(packet)
    for supplied in ({}, dict(external_geometry_replay_digest="a"*64),
                     dict(external_geometry_replay_digest=packet["sha256"]),
                     dict(external_geometry_replay_receipt=valid, external_geometry_replay_digest="a"*64),
                     dict(external_geometry_replay_receipt=failed, external_geometry_replay_digest=failed["sha256"])):
        with pytest.raises(ValueError, match="geometry"):
            v4.build_overlay_registration_v4(manifest, **options, **supplied)

    def sealed(receipt, **changes):
        body = {k: v for k, v in receipt.items() if k != "sha256"}
        body.update(changes)
        return dict(body, sha256=canonical_digest(body))

    other = sealed(valid, manifest_sha256="e"*64)
    with pytest.raises(ValueError, match="geometry"):
        v4.build_overlay_registration_v4(manifest, **options, external_geometry_replay_receipt=other)
    for replay in (failed, other, sealed(failed, all_15_passed=True), sealed(valid, simulator_rollouts_executed=False),
                   sealed(valid, simulator_rollouts_executed=1), sealed(valid, stage_mode="stage_1a_24"),
                   sealed(valid, schema="wrong"), sealed(valid, corridors=valid["corridors"][:-1]),
                   sealed(valid, corridors=[valid["corridors"][0]] * 15), dict(valid, sha256="a"*64)):
        changed = dict(reg, external_geometry_replay_receipt=replay, external_geometry_replay_digest=replay["sha256"])
        with pytest.raises(ValueError, match="geometry"):
            v4.verify_overlay_registration_v4(changed)
    with pytest.raises(ValueError, match="geometry"):
        v4.preflight_overlay_v4("selection_v4", registration=dict(reg, external_geometry_replay_digest="a"*64))


def _canonical_seal(record):
    record["sha256"] = canonical_digest({k: v for k, v in record.items() if k != "sha256"})
    return record


def _reject_geometry_at_all_gates(stage, options, reg, receipt, certify, reason):
    pins = dict(official_xmls=stage.official, xodr_by_town=stage.maps,
                expected_excluded_digests=stage.manifest["exclusion_proof"]["excluded_manifest_digests"])
    options = dict(options, stage="1B", external_geometry_replay_receipt=receipt)
    changed = dict(reg, external_geometry_replay_receipt=receipt, external_geometry_replay_digest=receipt["sha256"])
    with pytest.raises(ValueError, match=reason):
        v4.build_overlay_registration_v4(stage.manifest, **options, **pins)
    with pytest.raises(ValueError, match=reason):
        v4.verify_overlay_registration_v4(changed, stage.manifest, **pins)
    with pytest.raises(ValueError, match=reason):
        v4.preflight_overlay_v4("selection_v4", registration=changed, manifest=stage.manifest, **pins)
    with pytest.raises(ValueError, match=reason):
        certify(changed)
    # Even the legacy default must check a registration when one is supplied.
    with pytest.raises(ValueError, match=reason):
        certify(changed, protocol_version=promotion.OVERLAY_PROTOCOL_V4_VERSION)


def test_archived_road_269_cannot_be_resealed_into_a_prospective_pass(
        qualified, direct_registration, direct_certify_v42):
    from hashlib import sha256
    from pathlib import Path

    archive = Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn15_receipts"
    raw = (archive / "t15_stage1b_pure_xodr_15fam_manifest.json").read_bytes()
    assert sha256(raw).hexdigest() == "821c3c986ac9803bc625db4a0182c3be9f97b3a96d1cfbf41966bedcfb0d71bb"
    doc = json.loads(raw)
    packet = json.loads((archive / "t15_stage1b_offline_carla_map_crossval_receipt.json").read_bytes())
    assert doc["sha256"] == packet["manifest_sha256"] == promotion.OVERLAY_PROTOCOL_V4_2_SPEC[
        "historical_only_manifest_sha256"]
    assert not v4.canonical_geometry_receipt_v4(packet)["all_15_passed"]
    row = packet["corridors"][4]
    assert row["shared_road_ids"]["official"] == row["official_shared_vertex_road_ids"] == [269]
    row.update(shared_road_ids=dict(official=[], excluded=[], peers=[]), official_shared_vertex_road_ids=[],
               official_shared_infill_road_ids=[], official_min_projection_distance_m_by_road={},
               failures=[], passed=True)
    reseal(row)
    packet.update(all_15_passed=True, all_passed=True)
    with pytest.raises(ValueError, match="historical-only"):
        v4.canonical_geometry_receipt_v4(reseal(packet))
    for row in packet["corridors"]:
        _canonical_seal(row)
    forged = _canonical_seal(packet)
    changed = dict(direct_registration, selection_manifest=doc, manifest_sha256=doc["sha256"],
                   geometry_manifest_digest=doc["sha256"], external_geometry_replay_receipt=forged,
                   external_geometry_replay_digest=forged["sha256"])
    options = dict(qualified[0], external_geometry_replay_receipt=forged)
    for check in (lambda: v4.selection_v4.verify_canonical_geometry_receipt_v4(forged),
                  lambda: cert.verify_geometry_replay_v4(changed),
                  lambda: v4.build_overlay_registration_v4(doc, stage="1B", **options),
                  lambda: v4.validate_overlay_registration_v4(changed),
                  lambda: direct_certify_v42(changed)):
        with pytest.raises(ValueError, match="historical-only"):
            check()


@pytest.mark.parametrize("mutation", ["margin", "probe", "census"])
def test_independent_geometry_commitment_rejects_jointly_resealed_inputs(
        mutation, direct_registration, direct_certify_v42, qualified):
    receipt = deepcopy(direct_registration["external_geometry_replay_receipt"])
    if mutation == "margin":
        row = receipt["corridors"][0]
        row["metrics"]["traffic_light_clearance_m"] = 140.
        row["margins"]["traffic_light_clearance_m"] = 100.
        _canonical_seal(row)
    else:
        receipt["carla_map_probe_sha256" if mutation == "probe" else "census_sha256"] = "a"*64
    _canonical_seal(receipt)
    forged = v4.selection_v4.geometry_evidence_bundle_v4(receipt)
    changed = dict(direct_registration, external_geometry_replay_receipt=receipt,
                   external_geometry_replay_digest=receipt["sha256"], geometry_evidence_bundle=forged)
    options = dict(qualified[0], external_geometry_replay_receipt=receipt)
    with pytest.raises(ValueError, match="committed raw"):
        v4.build_overlay_registration_v4(changed["selection_manifest"], stage="1B", **options)
    for check in (cert.verify_geometry_replay_v4, v4.validate_overlay_registration_v4, direct_certify_v42):
        with pytest.raises(ValueError, match="committed raw"):
            check(changed)


def test_v42_rejects_round3_legacy_false_positive(stage1b, sources, tmp_path, monkeypatch, qualified,
                                                   direct_certify_v42):
    # Reproduce the exact 8a55f18a1 packet without depending on local Git history.
    candidate, alternative = -50000. + 2.30, -50000. + 2.70
    from types import SimpleNamespace

    # This packet predates directed lane links in the synthetic Town13 XML.
    town13 = tmp_path / "Town13.xodr"
    xml = stage1b.maps["Town13"].read_text()
    for side in ("predecessor", "successor"):
        xml = xml.replace(f'<link><{side} id="-1"/></link>', "")
    town13.write_text(xml)
    fixture = SimpleNamespace(**dict(vars(stage1b), maps=dict(stage1b.maps, Town13=town13)))
    stage, probe = _stage1b_600m_road(fixture, sources, tmp_path, candidate_y=candidate, alternative_y=alternative)
    for route in probe["official_road_ids"]["Town12"]:
        for observation in route:
            observation["road_id"] = 999
            observation["xyz"][1] = alternative
            observation["dist_m"] += alternative - candidate
    assert reseal(probe)["sha256"] == "d2976d1512b78bcb9ddcbcf19f0854371c09027142a3fe31f8c59bd7c479f3be"

    def legacy_distance(road, point, projected):
        # The old producer only retained candidates inside the expanded footprint.
        radius = max(road.max_half_width + .5, projected)
        return min((d for d, width in road._nearby(point, radius) if d <= width + .5), default=None)

    with monkeypatch.context() as legacy:
        from hegel_contingency.firewall import _distance
        # Reproduce the historical packet's platform-dependent hypot rounding.
        legacy.setattr(v4.selection_v4, "_segment_clearance", _distance)
        legacy.setattr(v4.selection_v4, "CROSSVAL_SCHEMA", "selection-v4-carla-map-crossval/1")
        legacy.setattr(v4.selection_v4._DrivingRoad, "footprint_distance", legacy_distance)
        legacy.setattr(v4.selection_v4, "_traversal", lambda samples, *args: v4.selection_v4._Traversal(
            {s["waypoint"]["road_id"] for s in samples}, set(), widths={}, pitches={}))
        packet = _crossval(stage, probe)
    assert packet["all_15_passed"] is True
    assert packet["sha256"] == "192a2ca903bb1534733b700354f9151fc85661861818840b72d3664eddcef4a0"
    with pytest.raises(ValueError, match="geometry replay schema"):
        v4.canonical_geometry_receipt_v4(packet)

    # Reconstruct the old canonical import with the same manifest and DEV evidence.
    for row in packet["corridors"]:
        _canonical_seal(row)
    receipt = _canonical_seal(packet)
    assert receipt["sha256"] == "7d4b5577e10b7d64cc6a4a028cba18828dc085c01a74019a00981a311825127d"
    reg = v4.build_overlay_registration_v4(stage1b.manifest, stage="1B", **qualified[0])
    projection = v4.project_selection_manifest_v4(stage.manifest, stage="1B")
    reg.update(v4._geometry_bindings(stage.manifest, projection))
    _reject_geometry_at_all_gates(stage, qualified[0], reg, receipt, direct_certify_v42, "geometry replay schema")


def test_v42_direct_certification_requires_signed_ancestry_and_canonical_geometry(
        stage1b, qualified, direct_certify_v42):
    reg = v4.build_overlay_registration_v4(stage1b.manifest, stage="1B", **qualified[0])
    with pytest.raises(ValueError, match="SHA-256"):
        direct_certify_v42(reg)
    # The former private adapter used wire corridor hashes inside a canonical receipt.
    mixed = deepcopy(reg["external_geometry_replay_receipt"])
    for row in mixed["corridors"]:
        reseal(row)
    for schema in (mixed["schema"], "selection-v4-carla-map-crossval/1"):
        receipt = _canonical_seal(dict(mixed, schema=schema))
        with pytest.raises(ValueError, match="geometry"):
            direct_certify_v42(dict(reg, external_geometry_replay_receipt=receipt,
                                    external_geometry_replay_digest=receipt["sha256"]))


@pytest.fixture(scope="module")
def _v42_registration(stage1b, _v42_panels):
    with pytest.MonkeyPatch.context() as patch:
        _synthetic_v42_anchors(patch, _v42_panels)
        return v4.build_overlay_registration_v4(stage1b.manifest, stage="1B", **_v42_panels[0])


@pytest.fixture
def direct_registration(_v42_registration, qualified):
    return _v42_registration


def test_direct_rejects_partial_registration_and_missing_registration(direct_registration, direct_certify_v42):
    partial = {k: direct_registration[k] for k in (
        "stage", "manifest_sha256", "geometry_inventory_digest", "root_families", "candidate_policy_seal",
        "external_geometry_replay_receipt", "external_geometry_replay_digest")}
    for supplied in (partial, None):
        with pytest.raises(ValueError, match="invalid v4/2 registration"):
            direct_certify_v42(supplied)


def test_direct_rejects_implicit_and_explicit_legacy_fallback(direct_registration, direct_certify_v42, qualified):
    with pytest.raises(ValueError, match="requires explicit"):
        direct_certify_v42(direct_registration, protocol_version=promotion.OVERLAY_PROTOCOL_V4_VERSION)
    with pytest.raises(ValueError, match="requires explicit"):
        direct_certify_v42(direct_registration, protocol_version=V43)
    run, plan, _ = qualified[1][V]
    seal = matrix._recorded_seal(run["arm"], run, plan)
    with pytest.raises(ValueError, match="requires explicit"):
        cert.certify_incremental_overlay_policy_v4(
            seal, (), direct_edges={}, registration=direct_registration, delta_by_regime=dict.fromkeys(cert.REGIMES, .05))


def test_direct_rejects_different_candidate_seal(direct_registration, direct_certify_v42):
    other = PolicySeal("S", direct_registration["executable_commit"], tuple((p, "a"*64) for p in PARTS))
    with pytest.raises(ValueError, match="candidate policy seal"):
        direct_certify_v42(direct_registration, candidate=other)
    with pytest.raises(ValueError, match="policy"):
        direct_certify_v42(dict(direct_registration, candidate_policy_seal=other.digest()))


def test_direct_rejects_internally_valid_alternate_assignment_map(direct_registration, direct_certify_v42):
    from hegel_contingency.cert_cohort_adapter import build_cert_expected_assignment_map

    assignments = build_cert_expected_assignment_map(geometry.source_documents()["cert_cohort_n120_v1"])
    for regime in cert.REGIMES:
        key = f"0/{regime}/exogenous"
        assignments[key] = (*assignments[key][:-1], "a"*64)
    alternate = cert.assignment_map_digest(assignments)
    assert alternate != direct_registration["cert_assignment_map_digest"]
    with pytest.raises(ValueError, match="assignment map differs"):
        direct_certify_v42(direct_registration, expected=assignments)
    with pytest.raises(ValueError, match="cert_assignment_map_digest"):
        direct_certify_v42(dict(direct_registration, cert_assignment_map_digest=alternate), expected=assignments)


@pytest.mark.parametrize("panel", v4._DEV)
def test_direct_rejects_missing_or_invalid_dev_receipt(panel, direct_registration, direct_certify_v42):
    receipts = dict(direct_registration["dev_qualification_receipts"])
    original = receipts.pop(panel)
    with pytest.raises(ValueError, match="all three DEV"):
        direct_certify_v42(dict(direct_registration, dev_qualification_receipts=receipts))
    receipts[panel] = dict(original, signature="0"*128)
    with pytest.raises(ValueError, match="signature"):
        direct_certify_v42(dict(direct_registration, dev_qualification_receipts=receipts))


@pytest.mark.parametrize("cohort", ["cert_cohort_n120_v1", "replication_sealed", "unopened_confirmation"])
def test_direct_rejects_replaced_downstream_pin(cohort, direct_registration, direct_certify_v42):
    changed = dict(direct_registration["downstream_cohort_pins"], **{cohort: "c"*64})
    with pytest.raises(ValueError, match="downstream_cohort_pins"):
        direct_certify_v42(dict(direct_registration, downstream_cohort_pins=changed))


def test_direct_rejects_jointly_resealed_inventory_and_receipt(direct_registration, direct_certify_v42):
    reg = direct_registration
    replay = deepcopy(reg["external_geometry_replay_receipt"])
    inventory = v4.selection_v4.geometry_inventory_v4(reg["selection_manifest"])
    row = replay["corridors"][0]
    row["traffic_lights_checked"] += 1
    inventory[row["corridor_uid"]]["traffic_lights_checked"] += 1
    _canonical_seal(row)
    _canonical_seal(replay)
    changed = dict(reg, external_geometry_replay_receipt=replay, external_geometry_replay_digest=replay["sha256"],
                   geometry_inventory_digest=canonical_digest(inventory))
    for verify in (cert.verify_geometry_replay_v4, v4.validate_overlay_registration_v4, direct_certify_v42):
        with pytest.raises(ValueError, match="geometry_inventory_digest"):
            verify(changed)


@pytest.mark.parametrize("field", ["sha256", "scenario_sha256", "assignment_map_digest", "root_families_digest"])
def test_stress_pin_is_external_even_for_a_resigned_panel(field, direct_registration, direct_certify_v42):
    reg = direct_registration
    original = reg["dev_qualification_receipts"]["dev_stress"]
    assert original["dev_stress_manifest_pin"] == reg["dev_stress_manifest_pin"]
    assert original["common_primary_cert_compatibility"]["compatible"]
    pin = dict(reg["dev_stress_manifest_pin"], **{field: "a"*64})
    changed = dict(original, dev_stress_manifest_pin=pin, manifest_sha256=pin["sha256"])
    changed.pop("signature")
    v4._sign_receipt(reg, changed, KEY)
    receipts = dict(reg["dev_qualification_receipts"], dev_stress=changed)
    digests = dict(reg["dev_qualification_receipt_digests"], dev_stress=canonical_digest(changed))
    substituted = dict(reg, dev_qualification_receipts=receipts, dev_qualification_receipt_digests=digests)
    with pytest.raises(ValueError, match="DEV-Stress|dev_stress"):
        direct_certify_v42(substituted)
    with pytest.raises(ValueError, match="DEV-Stress manifest pin"):
        direct_certify_v42(dict(substituted, dev_stress_manifest_pin=pin))


def test_v42_rejects_round3_missing_town12_official_clearance(stage1b, qualified, direct_certify_v42):
    reg = v4.build_overlay_registration_v4(stage1b.manifest, stage="1B", **qualified[0])
    receipt = deepcopy(reg["external_geometry_replay_receipt"])
    assert [r["firewall"]["official_routes_checked"] for r in stage1b.manifest["corridors"]
            if r["town"] == "Town12"] == [224, 224]
    for row in receipt["corridors"]:
        if row["town"] == "Town12":
            row["official_routes_checked"] = 0
            row["metrics"]["official_clearance_m"] = row["margins"]["official_clearance_m"] = None
            _canonical_seal(row)
    _reject_geometry_at_all_gates(stage1b, qualified[0], reg, _canonical_seal(receipt),
                                  direct_certify_v42, "geometry corridor counts")


def test_v42_registration_rejects_resealed_obsolete_and_inconsistent_geometry(stage1b, qualified):
    options = dict(qualified[0], stage="1B")
    valid = options.pop("external_geometry_replay_receipt")
    manifest = stage1b.manifest
    reg = v4.build_overlay_registration_v4(manifest, **options, external_geometry_replay_receipt=valid)
    z = "max_adjacent_z_error_m"

    def digest(record):
        return canonical_digest({k: v for k, v in record.items() if k != "sha256"})

    def reject(receipt):
        receipt["sha256"] = digest(receipt)
        with pytest.raises(ValueError, match="geometry"):
            v4.build_overlay_registration_v4(manifest, **options, external_geometry_replay_receipt=receipt)
        with pytest.raises(ValueError, match="geometry"):
            v4.verify_overlay_registration_v4(dict(reg, external_geometry_replay_receipt=receipt,
                                                  external_geometry_replay_digest=receipt["sha256"]))

    assert valid["sha256"] == digest(valid)
    assert all(row["sha256"] == digest(row) for row in valid["corridors"])
    # Relabelling and resealing af0ec71e1 reports cannot replace the missing
    # elevation and attribution evidence.
    for missing in ("elevation", "official_shared_vertex_road_ids", "official_shared_infill_road_ids"):
        obsolete = deepcopy(valid)
        if missing == "elevation":
            del obsolete["maximums"][z]
        for report in obsolete["corridors"]:
            if missing == "elevation":
                del report["metrics"][z], report["margins"][z]
            else:
                del report[missing]
            report["sha256"] = digest(report)
        assert obsolete["all_15_passed"] is True
        reject(obsolete)
        for report in obsolete["corridors"]:
            reseal(report)
        with pytest.raises(ValueError, match="geometry"):
            v4.canonical_geometry_receipt_v4(reseal(obsolete))

    for field in ("excluded_checked", "peers_checked", "traffic_lights_checked", "official_routes_checked"):
        changed = deepcopy(valid)
        report = next(r for r in changed["corridors"] if r["town"] == "Town12")
        report[field] += 1
        _canonical_seal(report)
        reject(changed)

    for field, value in (("metrics", 500.), ("margins", -.01), ("metrics", False),
                         ("official_shared_vertex_road_ids", [269]), ("official_shared_infill_road_ids", [269]),
                         ("shared_road_ids", dict(excluded=[], official=[], peers=[269])),
                         ("failures", ["shared_road_ids"]), ("sha256", "a"*64)):
        changed = deepcopy(valid)
        report = changed["corridors"][-1]
        if field in ("metrics", "margins"):
            report[field][z] = value
        else:
            report[field] = value
        if field != "sha256":
            report["sha256"] = digest(report)
        reject(changed)


@pytest.mark.parametrize("command,n", [("build-2c", 15), ("build-2a", 12)])
def test_revised_stage1b_registration_binds_sparse_original_slots(
        stage1b, tmp_path_factory, qualified, tmp_path, command, n, monkeypatch):
    # Tear down archived_stage1b's synthetic global selection_v4 patches before
    # later tests replay the real committed Turn-16 Stage 1B manifest.
    archive_gen = archived_stage1b.__wrapped__(stage1b, tmp_path_factory)
    try:
        stage = next(archive_gen)
        flags = _extract_town13(stage, tmp_path, rejected_only=n == 12)
        doc, _, replay = _replacement_roundtrip(stage, tmp_path, command, *flags)
        options = dict(qualified[0], external_geometry_replay_receipt=v4.canonical_geometry_receipt_v4(replay))
        pin = v4.selection_v4.geometry_evidence_bundle_v4(options["external_geometry_replay_receipt"])
        monkeypatch.setattr(v4.selection_v4, "_committed_geometry_evidence_v4", lambda _: pin)
        reg = v4.build_overlay_registration_v4(doc, stage="1B", **options)
        assert v4.validate_overlay_registration_v4(reg)["stage_mode"] == doc["stage_mode"]
        roots = v4._stage_roots(reg, "selection_v4", doc)
        omitted = set() if n == 15 else {s*4 + offset for s in (4, 12, 14) for offset in range(4)}
        assert {int(uid) for uid in roots} == set(range(60)) - omitted
        assert len(v4._expected(roots, "selection_v4", reg["roster"])) == 80*n
        assert v4._stage1_status([], [], {"parent_headroom_families": ["one"]}) == "INCONCLUSIVE_PARENT_HEADROOM"
        assert v4._stage1_status([], [], {"parent_headroom_families": ["one", "two"],
                                        "verified_dual_reference_rescue_families": ["one"]}) == "STOP_NO_WINNER"
    finally:
        archive_gen.close()


def test_stress_family_swap_even_with_unchanged_design_pin(direct_registration, direct_certify_v42):
    reg = direct_registration
    original = reg["dev_qualification_receipts"]["dev_stress"]
    families = dict(original["root_families"])
    families["0"], families["4"] = families["4"], families["0"]
    panel = dict(original, root_families=families)
    panel.pop("signature")
    v4._sign_receipt(reg, panel, KEY)
    changed = dict(reg, dev_qualification_receipts=dict(reg["dev_qualification_receipts"], dev_stress=panel),
                   dev_qualification_receipt_digests=dict(reg["dev_qualification_receipt_digests"],
                                                         dev_stress=canonical_digest(panel)))
    with pytest.raises(ValueError, match="DEV-Stress manifest or assignment"):
        direct_certify_v42(changed)


def test_v42_registration_replays_dev_and_external_pins(stage1b, qualified):
    options, _ = qualified
    manifest = stage1b.manifest
    pins = manifest["exclusion_proof"]["excluded_manifest_digests"]
    reg = v4.build_overlay_registration_v4(
        manifest, **options, stage="1B", official_xmls=stage1b.official, xodr_by_town=stage1b.maps,
        expected_excluded_digests=pins)
    assert reg["schema"] == "overlay-registration-v4/2"
    assert reg["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_2_DIGEST
    assert reg["geometry_manifest_digest"] == manifest["sha256"]
    assert reg["parent_policy_seal"] == reg["active_seals"][P]
    assert reg["candidate_policy_seal"] == reg["active_seals"][V]
    assert reg["native_backend_seal"]["shared_object_sha256"] == options["native_backend_seal"]["compiled_binary_sha256"]
    with pytest.raises(ValueError):
        v4.validate_overlay_registration_v4(reg, manifest, xodr_by_town={"Town12": town_map(23)})
    with pytest.raises(ValueError):
        v4.build_overlay_registration_v4(manifest, **options, stage="1B", expected_excluded_digests={})
    for field in reg:
        with pytest.raises(ValueError):
            v4.validate_overlay_registration_v4({k: v for k, v in reg.items() if k != field})
    for change in (dict(automatic_stage3=0), dict(automatic_stage3=True), dict(executable_commit="x"*40),
                   dict(adjudicator_version="overlay-adjudicator-v4/1"), dict(candidate_policy_seal=reg["active_seals"][P]),
                   dict(native_backend_seal=dict(reg["native_backend_seal"], fallback_policy="auto_fallback_python")),
                   dict(runtime_dependency_digest="a"*64), dict(dev_attempt_inventory_digest="b"*64),
                   dict(downstream_cohort_pins={}), dict(external_geometry_replay_digest="invalid")):
        with pytest.raises(ValueError):
            v4.validate_overlay_registration_v4(dict(reg, **change))

    # Even a matching signature and recomputed pins cannot qualify bad DEV evidence.
    for gate in ("LostT1", "incremental_harm_atoms", "extra_native_harm_atoms", "c_n", "c_r",
                 "unsafe", "retry", "short", "short_prefix", "burden", "cohort"):
        bad = deepcopy(reg["dev_qualification_receipts"]["discover"])
        bad.pop("signature")
        if gate == "unsafe":
            bad["episodes"]["0/N/exogenous"]["arms"][V]["safe"] = False
        elif gate == "short":
            bad["episodes"]["0/E/exogenous"]["arms"][V]["ticks"] = 1
        elif gate == "short_prefix":
            edges = bad["episodes"]["0/N/exogenous"]["edges"]
            edges["emergency_to_candidate"] = matrix._couple_v4(_row(ticks=1), _row(ticks=1)).to_dict()
        elif gate == "burden":
            bad["episodes"]["0/R/exogenous"]["burden"]["timeout"] = True
        elif gate in ("retry", "cohort"):
            if gate == "retry":
                bad["attempt_inventory"][0]["discarded_retry_attempts"] = ["silently-dropped"]
            else:
                bad["attempt_inventory"][0]["follower_cohort"] = "nonresponsive"
            bad["attempt_inventory_digest"] = canonical_digest(bad["attempt_inventory"])
        else:
            bad[gate] = [1] if gate.endswith("atoms") else 1
        v4._sign_receipt(reg, bad, KEY)
        receipts = dict(reg["dev_qualification_receipts"], discover=bad)
        changed = dict(reg, dev_qualification_receipts=receipts,
                       dev_qualification_receipt_digests=dict(reg["dev_qualification_receipt_digests"],
                                                             discover=canonical_digest(bad)),
                       dev_attempt_inventory_digest=canonical_digest(
                           {p: r["attempt_inventory_digest"] for p, r in receipts.items()}))
        with pytest.raises(ValueError, match="outside matched" if gate == "short_prefix" else "discover"):
            v4.preflight_overlay_v4("selection_v4", registration=changed)


@pytest.fixture(scope="module")
def signed_matrix_chain(tmp_path_factory, stage1b, _v42_panels):
    with pytest.MonkeyPatch.context() as patch:
        _synthetic_v42_anchors(patch, _v42_panels)
        return _signed_matrix_chain(tmp_path_factory.mktemp("signed_chain"), patch, stage1b.manifest, _v42_panels)


@pytest.fixture(scope="module")
def signed_matrix_chain_v43(tmp_path_factory, worker_backend):
    """Replay the committed 2A geography and pinned downstream assignments with synthetic trajectories."""
    from pathlib import Path

    archive = Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn16_receipts"
    selection = json.loads((archive / "t16_stage1b_manifest_v4_2.json").read_text())
    raw = json.loads((archive / "t16_stage1b_carla_map_crossval_v2_receipt.json").read_text())
    assert selection["sha256"] == "0f6190f64a06bd6f5682ecc5fc9b83ae33d7f52977e7fa22ebd8978db4c5979f"
    assert raw["sha256"] == "e765dec1fa331c6d4d299b8ce196792372b97f6b7807b6d2165935b87269230b"
    receipt = v4.canonical_geometry_receipt_v4(raw)
    assert receipt["sha256"] == "4fcbe51564f7720f6de392f4b858b121bfc25b3adaeabf7fe5b75af6942b6b04"
    committed = v4.selection_v4._committed_geometry_evidence_v4(selection["sha256"])
    assert committed["sha256"] == "6d0fd561465daa39d690a226f2b85524641f975af5fa6e2732f2fe7db98b7291"
    assert committed == v4.selection_v4.geometry_evidence_bundle_v4(receipt)
    docs = selection["exclusion_sources"]
    stress = _production_stress(docs)
    assert matrix.dev_stress_manifest_pin(stress) == promotion.OVERLAY_PROTOCOL_V4_3_SPEC["dev_stress_manifest_pin"]
    workers = _v43_workers()
    with pytest.MonkeyPatch.context() as patch:
        _cache_worker_traces(patch)
        panels = _qualify_workers(workers, docs, stress, receipt, promotion.OVERLAY_PROTOCOL_V4_3_VERSION)
        reg, prior, report = _signed_matrix_chain(tmp_path_factory.mktemp("chain_v43"), patch, selection, panels)
    return reg, prior, report, workers


def _signed_matrix_chain(tmp_path, monkeypatch, selection, qualified):
    """Exercise four CLI aggregates, signatures, registration checks and signed ancestry."""
    from hegel_contingency import cert_cohort_adapter

    def save(name, value):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        return str(path)

    options, workers = qualified
    amended = options.get("protocol_version") == promotion.OVERLAY_PROTOCOL_V4_3_VERSION
    candidate = "V5_full" if amended else V
    docs = selection["exclusion_sources"]
    # The registered projection includes the digest of the original file bytes.
    cert_path = tmp_path / "cert_cohort_n120_unopened_manifest.json"
    cert_path.write_bytes(docs["cert_cohort_n120_v1"]["source_json"].encode())
    cert_path = str(cert_path)
    cohort = cert_cohort_adapter.load_cert_cohort_manifest(cert_path, expected_reserve_count=11)
    critical, dev = docs["dev_criticality_v1"], docs["dev_manifest_v2"]
    reg = v4.build_overlay_registration_v4(selection, stage="1B", **options)
    replay = reg["external_geometry_replay_receipt"]
    assert replay["all_passed" if amended else "all_15_passed"] is True
    assert replay["manifest_sha256"] == selection["sha256"]
    assert reg["external_geometry_replay_digest"] == replay["sha256"] == canonical_digest(
        {k: v for k, v in replay.items() if k != "sha256"})
    assert {p: len(r["attempt_inventory"]) for p, r in reg["dev_qualification_receipts"].items()} == {
        "dev_criticality": 84*4*5, "discover": 48*4*5, "dev_stress": 72*4*5}
    key = tmp_path / "seed.bin"
    key.write_bytes(KEY)
    common = ["--incremental-overlay", "--registration-json", save("registration", reg),
              "--aggregate-only", "--signing-key-file", str(key)]
    excluded = sorted({c["family_uid"] for doc in (critical, dev) for c in doc["corridors"]})
    critical_path = save("critical", critical)
    stages = [
        ("selection_v4", selection, 192 if amended else 240, ["--manifest-v4", save("selection", selection)]),
        ("replication_sealed", critical, 192, ["--manifest-criticality-v1", critical_path,
                                              "--allow-sealed-replication"]),
        ("unopened_confirmation", dev, 240, ["--manifest-v2", save("dev", dev)]),
        ("certification", cohort, 2400, ["--manifest-cert-cohort", cert_path,
            "--require-cert-file-sha256", cohort["file_sha256"],
            "--require-cert-canonical-sha256", cohort["canonical_sha256"],
            "--require-sampling-frame-digest", cohort["sampling_frame_digest"],
            "--excluded-dev-digests", dev["sha256"], critical["sha256"],
            "--excluded-family-uids-json", save("excluded", excluded), "--dev-criticality-manifest", critical_path]),
    ]
    prerequisites, ancestry, counts = [], {}, []
    monkeypatch.setattr(matrix, "_same_worker_runtime", lambda _: True)
    for partition, doc, count, flags in stages:
        episodes = _worker_episodes(workers, doc, partition, registration=reg)
        names = list(next(iter(episodes.values())))
        retry = partition == "selection_v4" and not amended
        if retry:
            base = episodes["0/N/exogenous"][B]
            startup = _retry_history_v42()[0][2]["run"]["discarded_retry_attempts"][0]
            base["run"].update(physx_t0_retries=1, discarded_retry_attempts=[startup])
            discarded = dict(base, **startup, status="DISCARDED",
                             run=dict(collisions=[], scene_contacts=[], follower_cohort=COHORT))
        _panel_manifests(episodes, tmp_path, previous=[(B, discarded)] if retry else [])

        def shard(path):
            if retry and path.stem == B:
                yield discarded
            for panel in episodes.values():
                yield panel[path.stem]

        monkeypatch.setattr(matrix, "iter_jsonl", shard)
        summary = tmp_path / (partition + "-receipt.json")
        assert matrix.main([*common, "--partition", partition, *flags, *prerequisites,
                            "--summary-json", str(summary), "--in-jsonl",
                            *(str(tmp_path / f"{name}.jsonl") for name in names)]) == 0
        report = json.loads(summary.read_text())
        expected = "PASSED_SELECTION_V4_3" if amended and partition == "selection_v4" else v4._PASSED[partition]
        assert report["status"] == expected, (report["invalid_evidence"][:2], report["failed_gates"])
        assert report["partition"] == partition and report["automatic_stage3"] is False
        assert report["winner_name"] == candidate and len(report["episodes"]) == count
        assert len(report["attempt_inventory"]) == count * len(names) + int(retry)
        counts.append(len(report["attempt_inventory"]))
        if amended:
            assert report["schema"] == v4._RECEIPTS[partition] + "-v4/3"
            assert report["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_3_DIGEST
            assert report["Pass_50"] and report["Pass_55"]
            assert report["c_n_full_horizon"] >= 0 and report["c_r_full_horizon"] >= 0
            if partition == "selection_v4":
                retained = set(range(16)) | set(range(20, 48)) | set(range(52, 56))
                assert set(report["episodes"]) == {f"{uid}/{r}/exogenous" for uid in retained
                                                   for r in ("N", "E", "E_R", "R")}
        assert report["attempt_inventory_digest"] == canonical_digest(report["attempt_inventory"])
        assert all(report[k] == pin for k, pin in ancestry.items())
        receipt_name = v4._RECEIPTS[partition]
        digest = report.pop(receipt_name + "_digest")
        assert digest == canonical_digest(report)
        v4._verify_signature(reg, report)
        ancestry[receipt_name + "_digest"] = digest
        prerequisites.extend(["--" + receipt_name.replace("_", "-") + "-json", str(summary)])
        if partition == "selection_v4":
            prerequisites.extend(["--expected-selection-lock-digest", digest])
            lock = json.loads(summary.read_text())
            with pytest.raises(ValueError):
                v4.preflight_overlay_v4("replication_sealed", registration=reg, selection_lock=lock,
                                        expected_lock_digest="a"*64)
            with pytest.raises(ValueError, match="replication_report"):
                v4.preflight_overlay_v4("unopened_confirmation", registration=reg, selection_lock=lock,
                                        expected_lock_digest=digest)
            with pytest.raises(ValueError, match="signature"):
                v4.preflight_overlay_v4("replication_sealed", registration=reg, expected_lock_digest=digest,
                                        selection_lock=dict(lock, signature="0"*128))
            altered = dict(report, LostT1=1)
            altered.pop("signature")
            v4._sign_receipt(reg, altered, KEY)
            altered["selection_lock_digest"] = canonical_digest(altered)
            with pytest.raises(ValueError, match="contradictory"):
                v4.preflight_overlay_v4("replication_sealed", registration=reg, selection_lock=altered,
                                        expected_lock_digest=altered["selection_lock_digest"])
        else:
            assert report["retention_report"]["incremental_B_pass"]
        if partition in ("unopened_confirmation", "certification"):
            assert sum(c["regime"] == "T" for c in report["episodes"].values()) == count // 5
    if amended:
        assert counts == [960, 768, 960, 9600] and sum(counts) == 12288
    prior = dict(selection_lock=tmp_path / "selection_v4-receipt.json",
                 expected_lock_digest=ancestry["selection_lock_digest"],
                 replication_report=tmp_path / "replication_sealed-receipt.json",
                 confirmation_report=tmp_path / "unopened_confirmation-receipt.json")
    return reg, prior, report


def test_v43_committed_stage1b_four_stage_signed_matrix_chain(signed_matrix_chain_v43):
    from hegel_contingency.cert_cohort_adapter import build_cert_expected_assignment_map

    reg, prior, report, workers = signed_matrix_chain_v43
    version = promotion.OVERLAY_PROTOCOL_V4_3_VERSION
    assert reg["stage_mode"] == "stage_1b_12_2a"
    assert reg["roster"] == [B, M, B5, P, "V5_full"]
    assert reg["candidate_policy_seal"] != reg["parent_policy_seal"]
    assert set(matrix._v4_tree_seals(reg, "selection_v4")) == {reg["candidate_policy_seal"], reg["parent_policy_seal"]}
    assert matrix._v4_tree_seals(reg, "certification") == (reg["candidate_policy_seal"],)
    for receipt in reg["dev_qualification_receipts"].values():
        assert receipt["schema"] == "dev-qualification-v4/3"
        assert receipt["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_3_DIGEST
        assert receipt["tree_artifacts"] == reg["tree_artifacts"]
        assert receipt["Pass_50"] and receipt["Pass_55"]
        common = receipt["common_primary_cert_compatibility"]
        assert common["compatible"] and set(common["by_edge"]) == set(v4._direct_pairs(V5))
        assert receipt["final_panel_compatibility_v4_3"]["certification_ready"] is False

    verdict = report["incremental_certification"]
    assert verdict["approved"] and verdict["status"] == "APPROVED"
    assert verdict["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_3_DIGEST
    assert verdict["policy_digest"] == reg["candidate_policy_seal"]
    assert verdict["assignment_map_digest"] == reg["cert_assignment_map_digest"]
    assert verdict["exposure_bound"]["n_total"] == 120
    assert verdict["regime_reports"]["E"]["n_episodes"] == report["W_net"] == 480
    key = "0/E/exogenous"
    comparator = report["episodes"][key]["arms"][M]
    assert comparator["ticks"] == 310 and comparator["timeout"] and not comparator["completed"]
    assert comparator["contact_profile"]["event_count"] == 1 and comparator["rescue_eligible"]
    assert report["episodes"][key]["edges"]["emergency_to_candidate"]["classification"] == "STRICT_CAUSAL"
    assert report["historical_all_arm_completion_sensitivity"] == [[key, M]]
    assert key in verdict["regime_reports"]["E"]["newly_protected"]

    # Even all 2,400 paired outcomes and three signed ancestors cannot approve a final panel.
    run, plan, _ = workers["V5_full"]
    seal = matrix._recorded_seal(run["arm"], run, plan)
    cohort = v4.certification_projection_v3(reg["selection_manifest"]["exclusion_sources"]["cert_cohort_n120_v1"])
    assignments = build_cert_expected_assignment_map(cohort)
    rows, edges = _certification_evidence(seal, assignments)
    options = dict(registration=reg, protocol_version=version, expected_assignment_map=assignments,
                   direct_edges=edges, delta_by_regime=dict.fromkeys(cert.REGIMES, .05), **prior)
    with pytest.raises(ValueError, match="final matrix adjudication"):
        cert.certify_incremental_overlay_policy_v4(seal, rows.values(), **options)
    with pytest.raises(ValueError, match="confirmation_report"):
        cert.certify_incremental_overlay_policy_v4(seal, rows.values(), **dict(options, confirmation_report=None))
    parent, parent_plan, _ = workers[P]
    parent_seal = matrix._recorded_seal(parent["arm"], parent, parent_plan)
    with pytest.raises(ValueError, match="candidate policy seal"):
        cert.certify_incremental_overlay_policy_v4(parent_seal, rows.values(), **options)
    for regime in cert.REGIMES:
        episode = f"0/{regime}/exogenous"
        assignments[episode] = (*assignments[episode][:-1], "a"*64)
    with pytest.raises(ValueError, match="assignment map differs"):
        cert.certify_incremental_overlay_policy_v4(seal, rows.values(), **options)


def test_v42_four_stage_signed_matrix_chain(signed_matrix_chain, direct_certify_v42, qualified):
    reg, prior, report = signed_matrix_chain
    verdict = report["incremental_certification"]
    assert verdict["approved"] and verdict["status"] == "APPROVED"
    assert verdict["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_2_DIGEST
    assert verdict["policy_digest"] == reg["candidate_policy_seal"]
    assert verdict["assignment_map_digest"] == reg["cert_assignment_map_digest"]
    assert verdict["exposure_bound"]["n_total"] == 120
    assert verdict["regime_reports"]["E"]["n_episodes"] == report["W_net"] == 480
    assert report["direct_edge_count"] == 9600
    # Signed ancestors alone cannot authorize even apparently safe final pairs.
    with pytest.raises(ValueError, match="final matrix adjudication"):
        direct_certify_v42(reg, **prior)
    cohort = v4.certification_projection_v3(reg["selection_manifest"]["exclusion_sources"]["cert_cohort_n120_v1"])
    missing = v4.evaluate_overlay_stage_v4("certification", cohort, [], registration=reg,
                                          signing_key=KEY, attempt_manifest=[], **prior)
    assert missing["status"] == "STOP_INVALID_PANEL" and missing["winner_name"] is None
    assert "missing producer attempt_manifest" in missing["invalid_evidence"]
    assert "incremental_certification" not in missing
    for key in ("selection_lock", "replication_report", "confirmation_report"):
        with pytest.raises(ValueError, match="missing"):
            direct_certify_v42(reg, **dict(prior, **{key: None}))
        changed = dict(json.loads(prior[key].read_text()), signature="0"*128)
        with pytest.raises(ValueError, match="signature"):
            direct_certify_v42(reg, **dict(prior, **{key: changed}))
    with pytest.raises(ValueError, match="selection_lock_digest"):
        direct_certify_v42(reg, **dict(prior, expected_lock_digest="a"*64))


def test_v42_direct_rejects_960_unsafe_benign_cells_with_valid_signed_ancestry(signed_matrix_chain, qualified):
    """The Tier-L counterexample has no losses relative to either failed reference."""
    from hegel_contingency.cert_cohort_adapter import build_cert_expected_assignment_map

    reg, prior, _ = signed_matrix_chain
    run, plan, _ = qualified[1][V]
    seal = matrix._recorded_seal(run["arm"], run, plan)
    assignments = build_cert_expected_assignment_map(geometry.source_documents()["cert_cohort_n120_v1"])
    rows, edges = _certification_evidence(seal, assignments, unsafe_benign=True)
    benign = [row for row in rows.values() if row.native_pair.regime in ("N", "R")]
    assert len(rows) == 2400 and len(benign) == 960
    for row in benign:
        for pair in (row.native_pair, row.emergency_pair):
            assert not pair.parent_safe and not pair.candidate_safe
            assert pair.ref_first_contact_tick is None and pair.rescue_eligible is False
    options = dict(direct_edges=edges, expected_assignment_map=assignments,
                   delta_by_regime=dict.fromkeys(cert.REGIMES, .05))
    stats = cert.compute_incremental_overlay_statistics_v4(seal, rows.values(), **options)
    assert not stats["failed_gates"] and "approved" not in stats and "protocol_digest" not in stats
    with pytest.raises(ValueError, match="final matrix adjudication"):
        cert.certify_incremental_overlay_policy_v4(
            seal, rows.values(), protocol_version=promotion.OVERLAY_PROTOCOL_V4_2_VERSION,
            registration=reg, **prior, **options)


@pytest.mark.parametrize("arm,field,value", [
    (B, "legal", False), (B5, "completed", False), (M, "timeout", True),
    (V, "follower_tracking_ok", False), (V, "completed", False), (V, "timeout", True),
])
def test_v42_final_matrix_rejects_incomplete_or_untracked_runs(arm, field, value):
    ledger = {regime: _cell("a", hits=(B, M) if regime == "E" else (), regime=regime)
              for regime in cert.REGIMES}
    for cell in ledger.values():
        del cell["arms"][P], cell["edges"]["parent_to_candidate"]
    assert v4._score(ledger, "certification")["status"] == "PASSED_OVERLAY_CERTIFICATION_V4"
    ledger["E"]["arms"][arm][field] = value
    assert v4._score(ledger, "certification")["status"] == "STOP_INVALID_PANEL"


def test_v43_registration_and_ancestry_reject_cross_version_inputs(signed_matrix_chain_v43):
    reg, prior, _, workers = signed_matrix_chain_v43
    assert reg["candidate"] == V5 and reg["parent"] == P and reg["candidate_policy_seal"] == reg["active_seals"][V5]
    assert reg["schema"] == "overlay-registration-v4/3" and reg["adjudicator_version"] == "overlay-adjudicator-v4/3"
    old = promotion.OVERLAY_PROTOCOL_V4_2_VERSION
    for change in (dict(protocol_version=old), dict(protocol_version="unknown"),
                   dict(schema="overlay-registration-v4/2"), dict(protocol_digest=promotion.OVERLAY_PROTOCOL_V4_2_DIGEST),
                   dict(adjudicator_version="overlay-adjudicator-v4/2"), dict(candidate=V),
                   dict(roster=list(v4.ROSTER_V4)), dict(stage_mode="stage_1b_15"), dict(parameter_search_allowed=True)):
        with pytest.raises(ValueError):
            v4.validate_overlay_registration_v4(dict(reg, **change))
    options = {k: reg[k] for k in ("stage", "selection_public_key", "active_seals", "executable_commit",
                                   "runtime_dependency_digest", "native_backend_seal", "dev_qualification_receipts",
                                   "follower_cohort", "external_geometry_replay_receipt")}
    with pytest.raises(ValueError, match="roster"):
        v4.build_overlay_registration_v4(reg["selection_manifest"], protocol_version=old, **options)
    options["active_seals"] = dict(reg["active_seals"], **{V: canonical_digest(V)})
    with pytest.raises(ValueError, match="roster"):
        v4.build_overlay_registration_v4(reg["selection_manifest"], protocol_version=V43, **options)
    run, plan, _ = workers[V5]
    seal = matrix._recorded_seal(run["arm"], run, plan)
    with pytest.raises(ValueError, match="worker configuration"):
        matrix._verify_v43_tree_settings(V5, dict(run["config"], enable_v52_shared_profile=True))
    for version in (old, "overlay-protocol-v4/99"):
        with pytest.raises(ValueError, match="requires explicit|unknown"):
            cert.certify_incremental_overlay_policy_v4(seal, (), protocol_version=version, registration=reg,
                                                      direct_edges={}, delta_by_regime=dict.fromkeys(cert.REGIMES, .05))
    dev = reg["dev_qualification_receipts"]
    mixed = dict(dev["discover"], schema="dev-qualification-v4/2", protocol_digest=promotion.OVERLAY_PROTOCOL_V4_2_DIGEST)
    with pytest.raises(ValueError, match="receipt binding"):
        v4.validate_overlay_registration_v4(dict(reg, dev_qualification_receipts=dict(dev, discover=mixed)))
    lock = dict(json.loads(prior["selection_lock"].read_text()), protocol_version=old)
    with pytest.raises(ValueError, match="receipt binding"):
        v4.preflight_overlay_v4("replication_sealed", registration=reg, selection_lock=lock,
                                expected_lock_digest=prior["expected_lock_digest"])


def test_v43_matched_v42_is_descriptive_only(signed_matrix_chain_v43, monkeypatch):
    reg, _, _, workers = signed_matrix_chain_v43
    _cache_worker_traces(monkeypatch)
    comparator = _v43_worker("V4.2", workers[P][2])
    run, plan, _ = comparator
    seals = dict(reg["active_seals"], **{"V4.2": matrix._recorded_seal("HEGEL_TREE", run, plan).digest()})
    matched = dict(reg, active_seals=seals, roster=[*v4.ROSTER_V4_3, "V4.2"])
    design = reg["selection_manifest"]
    plans = [(r["arm"], r["config"], seal) for r, seal, _ in (workers[P], workers[V5], comparator)]
    assert matrix._preflight_seals(plans, "selection_v4", design["sha256"], registration=matched,
                                   manifest=design, follower_cohort=COHORT, protocol_version=V43) == [
        seals[P], seals[V5], seals["V4.2"]]
    assert matrix._v4_tree_seals(matched, "replication_sealed") == (seals[V5],)
    one = dict(design, scenarios=design["scenarios"][:1])
    episodes = _worker_episodes(dict(workers, **{"V4.2": comparator}), one, "selection_v4", registration=matched)
    ledger, _, _ = v4._collect(matched, "selection_v4", v4._roots(one, "selection_v4"), episodes,
                               attempt_manifest=_panel_manifests(episodes))
    result = v4._score(ledger, protocol_version=V43)
    assert result["status"] == "INCONCLUSIVE_PARENT_HEADROOM"
    panel = episodes["0/N/exogenous"]
    expected = telemetry.paired_observed_horizon_burden_diagnostics(panel[B], panel["V4.2"])
    data = result["v42_comparator_burden"]
    assert data["c_n_legacy"] == expected["legacy_profile_burden"]
    assert data["c_n_full_horizon"] == expected["paired_observed_horizon_burden"]
    assert data["v5_minus_v42_full_horizon"] == result["c_n_full_horizon"] - data["c_n_full_horizon"]


def test_v43_resigned_dev_disclosures_and_terminal_clocks_are_replayed(signed_matrix_chain_v43):
    reg, _, _, _ = signed_matrix_chain_v43
    receipt = reg["dev_qualification_receipts"]["discover"]
    families = receipt["root_families"]
    expected = v4._dev_metadata(reg, "discover", receipt["manifest_sha256"], families)
    for field in ("Pass_50", "Pass_55", "c_n_full_horizon", "c_r_full_horizon", "final_panel_compatibility_v4_3",
                  "common_primary_cert_compatibility", "terminal_snapshot_frame", "terminal_actor_evidence_ok",
                  "full_horizon_scalar"):
        changed = deepcopy(receipt)
        changed.pop("signature")
        cell = changed["episodes"]["0/N/exogenous"]
        if field in ("terminal_snapshot_frame", "terminal_actor_evidence_ok"):
            del cell["arms"][M][field]
        elif field == "full_horizon_scalar":
            cell["burden"][field] += .001
        elif field in ("final_panel_compatibility_v4_3", "common_primary_cert_compatibility"):
            changed[field]["certification_ready"] = True
        elif field.startswith("Pass_"):
            changed[field] = not changed[field]
        else:
            changed[field] += .001
        v4._sign_receipt(reg, changed, KEY)
        with pytest.raises(ValueError, match="discover"):
            v4._verify_panel(reg, "discover", changed, families, expected)


def test_v43_raw_terminal_snapshot_and_signed_sensitivity_are_required(signed_matrix_chain_v43):
    reg, prior, report, workers = signed_matrix_chain_v43
    doc = v4.certification_projection_v3(reg["selection_manifest"]["exclusion_sources"]["cert_cohort_n120_v1"])
    # Reissue the producer record after removing the actual terminal snapshot.
    # The trajectory itself must fail before the missing remainder of the panel.
    one = dict(doc, scenarios=doc["scenarios"][:1])
    key = "0/E/exogenous"
    row = _worker_episodes(workers, one, "certification", registration=reg)[key][M]
    _, arm, _ = v4._arm_evidence(matrix, reg, M, row, row["root"], "E")
    assert arm["timeout"] and arm["rescue_eligible"]
    row["run"]["snapshots"].pop()
    broken = {key: {M: row}}
    result = v4.evaluate_overlay_stage_v4("certification", doc, broken, registration=reg, signing_key=KEY,
                                          attempt_manifest=_panel_manifests(broken), **prior)
    assert result["status"] == "STOP_INVALID_PANEL" and "horizon" in result["invalid_evidence"][0]
    assert "incremental_certification" not in result
    changed = dict(report, historical_all_arm_completion_sensitivity=[])
    changed.pop("signature")
    v4._sign_receipt(reg, changed, KEY)
    families = reg["root_families"]["certification"]
    with pytest.raises(ValueError, match="sensitivity"):
        v4._verified_panel(PUBLIC_KEY, "certification", v4._roster(reg, "certification"),
                           matrix.encode_msg(families), matrix.encode_msg(changed),
                           matrix.encode_msg(v4._compact_limits_v43(reg, "certification", families)))


def test_v43_resigned_nested_verdict_must_match_ledger(signed_matrix_chain_v43):
    reg, _, report, _ = signed_matrix_chain_v43
    roster, families = v4._roster(reg, "certification"), matrix.encode_msg(reg["root_families"]["certification"])
    limits = matrix.encode_msg(v4._compact_limits_v43(reg, "certification", reg["root_families"]["certification"]))
    v4._verified_panel(PUBLIC_KEY, "certification", roster, families, matrix.encode_msg(report), limits)
    for field in ("failed_gates", "exposure_bound", "regime_reports"):
        verdict = deepcopy(report["incremental_certification"])
        if field == "failed_gates":
            verdict[field] = ["uncoupled_pairs"]
        elif field == "exposure_bound":
            verdict[field]["n_coupling_failures"] = 1
        else:
            verdict[field]["E"]["newly_protected"].pop()
        changed = dict(report, incremental_certification=verdict)
        changed.pop("signature")
        v4._sign_receipt(reg, changed, KEY)
        with pytest.raises(ValueError, match="verdict"):
            v4._verified_panel(PUBLIC_KEY, "certification", roster, families, matrix.encode_msg(changed), limits)


def test_v42_telemetry_sidecars_reconcile_all_attempts(tmp_path):
    from types import SimpleNamespace

    rows, cells = _retry_history_v42()
    shard = tmp_path / "shard.jsonl.gz"
    with shard.open("wb") as stream, matrix._attempt_manifest_path_v4(shard).open("wb") as ledger:
        entry = SimpleNamespace(telemetry_dir=tmp_path, worker_python=None, out_jsonl=shard, attempt_stream=ledger,
                                attempt_ledger=matrix._AttemptLedgerV4(tmp_path))
        for row in rows:
            run = row.setdefault("run", dict(collisions=[], scene_contacts=[]))
            run.update(config={}, follower_cohort="continuous_gap_delayed",
                       decisions=[] if row["status"] == "DISCARDED" else _steps(_row(ticks=1)))
            for tick in run["decisions"]:
                tick["observation"]["decision_ns"] = 0
                tick["receipt"].update(phase="BASE", j_base=0., protective_handoff_mode=None)
            matrix._publish_attempt_v4(entry, stream, row, None)
    manifest = matrix.read_attempt_manifest_v4(shard)
    rows = list(matrix.iter_jsonl(shard))

    def replay():
        return screen.reconcile_attempt_history_v4(reversed(rows), cells, attempt_manifest=manifest)

    assert replay()[0].keys() == cells
    # Regenerate a valid producer ledger for each mutation, keeping the independent
    # sidecars fixed. Check interrupted and completed decisions separately.
    for index in (0, -1):
        for field, value in (("phase", "PHYSICAL_FALLBACK"), ("j_base", 42.),
                             ("protective_handoff_mode", "BRAKE"), ("selected_contract_id", "other"),
                             ("arbitration_reason", "other"), ("u_selected", .4), ("u_applied", .4),
                             ("tick_phase", "PHYSICAL_FALLBACK")):
            changed = deepcopy(rows)
            receipt = _steps(changed[index])[0]["receipt"]
            if field in ("u_selected", "u_applied"):
                receipt[field]["brake"] = value
            elif field == "tick_phase":
                _steps(changed[index])[0]["phase"] = value
            else:
                receipt[field] = value
            second = matrix._AttemptLedgerV4(tmp_path)
            with pytest.raises(screen.InvalidAttemptHistoryV4, match="sidecar"):
                screen.reconcile_attempt_history_v4(changed, cells, attempt_manifest=[second.record(r) for r in changed])
    episodes, decisions, outcomes = (tmp_path / name for name in matrix.SIDECARS)
    for path, index, change in (
        (episodes, 0, dict(attempt_uid="another-failure")),
        (episodes, 1, dict(follower_cohort="late_attentive")),
        (outcomes, 1, dict(status="PASS")),
        (outcomes, 0, dict(raw_contacts=[dict(frame=101)])),
        (decisions, 1, dict(u_applied=dict(brake=.4))),
        (decisions, 0, dict(frame=99)),
    ):
        original = path.read_text()
        records = list(matrix.iter_jsonl(path))
        records[index].update(change)
        path.write_text("".join(map(matrix.encode_msg, records)))
        with pytest.raises(ValueError, match="sidecar"):
            replay()
        path.write_text(original)
    decisions.write_text("")
    with pytest.raises(ValueError, match="sidecar"):
        replay()


def _r4_fifo_row(start, ticks, change=False):
    launch = dict(brake=0., throttle=.2, steer=0., gear=1)
    decisions = [dict(frame=start+i, applied_frame=start+i+1,
                      receipt=dict(u_applied=dict(launch), u_selected=dict(launch)),
                      observation=dict(ego=dict(speed_mps=13., accel_mps2=0.))) for i in range(ticks)]
    decisions[0]["launch_control"] = launch
    if change:
        decisions[156]["receipt"]["u_selected"]["brake"] = .4
    timeline = dict(observation_start_frame=start, actuation_delay_ticks=2, actuation_delay_s=.1)
    run = dict(decisions=decisions, timeline=timeline, seed=123, actors=dict(ego=1, lead=2),
               scene_contacts=[], collisions=[dict(frame=start+4, other_actor_id=2)])
    metrics = dict(geometric_completed=True, completed=True, follower_tracking_ok=True,
                   legal=True, script_executed=True, timeout=False)
    row = dict(root_id=1, regime="E", timing="exogenous", safe=False, run=run, metrics=metrics)
    fifo = v4.ActuationFIFOV4.from_row(row)
    assert fifo.delay == 2 and fifo.verify(decisions) is None
    return row


def _r4_pending_fifo_ledger(len_a, len_b):
    from hegel_contingency.contact_adjudication import extract_contact_profile

    ref, cand = _r4_fifo_row(100, len_a), _r4_fifo_row(300, len_b, change=True)
    rows = {arm: cand if arm == B5 else ref for arm in v4.ROSTER_V4}
    arms = {name: dict(ticks=len(row["run"]["decisions"]), safe=row["safe"],
                       contact_profile=extract_contact_profile(row["run"]), **row["metrics"])
            for name, row in rows.items()}
    edges = {name: screen.reconstruct_direct_edge_v4(rows[a], rows[b]) for name, (a, b) in v4._PAIRS.items()}
    return {"0/E": dict(family_uid="family", regime="E", arms=arms, edges=edges)}


def _r4_signed_fifo_roundtrip(ledger):
    from hegel_contingency import _ed25519_v3 as ed

    key = bytes(range(32))
    pub = ed.ed25519_public_key_from_seed(key).hex()
    registration = dict(selection_public_key=pub)
    receipt = dict(episodes=ledger)
    v4._sign_receipt(registration, receipt, key)
    wire = json.loads(json.dumps(receipt))
    v4._verify_signature(registration, wire)
    return wire["episodes"]


@pytest.mark.parametrize("len_a,len_b", [(157, 158), (158, 157)])
def test_r4_dev_pending_fifo_at_unmatched_end(len_a, len_b):
    ledger = _r4_pending_fifo_ledger(len_a, len_b)
    edge = ledger["0/E"]["edges"]["native_to_b5"]
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.common_primary_tick == 4
    assert edge.coupling.reason == "unmatched_end" and not edge.coupling.diverged
    assert edge.coupling.first_divergence_tick is edge.strict_receipt["actuation_source_tick"] is None
    assert edge.strict_receipt["divergence_kind"] == "policy_command_divergence"
    assert edge.prefix_end_applied_frame == 157
    assert edge.first_mismatch_tick == edge.coupling.coupling_failure_tick == 156
    report = v4.diagnose_common_primary_cert_compatibility(ledger, expected_episode_ids=["0/E"])
    assert report["compatible"] and report["diagnostic_status"] == "COMPATIBLE"
    serialized = v4._serialize(ledger)
    for replay in (serialized, _r4_signed_fifo_roundtrip(serialized)):
        assert v4.diagnose_common_primary_cert_compatibility(replay, expected_episode_ids=["0/E"]) == report
        cell = replay["0/E"]
        assert v4._replay_edge(cell["edges"]["native_to_b5"], cell["arms"][B], cell["arms"][B5]) == edge


@pytest.mark.parametrize("length,prefix,mismatch,metadata", [
    (157, 157, 156, {}),
    (158, 156, 156, {}),
    (158, 158, 156, {}),
    (158, 157, 157, {}),
    (158, 157, 158, {}),
    (158, 157, 156, dict(coupling_failure_tick=157)),
    (158, 157, 156, dict(actuation_source_tick=156)),
    (158, 157, 156, dict(divergence_kind="observation_divergence")),
    (158, 157, 156, dict(divergence_kind="physical_applied_command_divergence")),
])
def test_r4_dev_rejects_resigned_invalid_pending_fifo(length, prefix, mismatch, metadata):
    ledger = v4._serialize(_r4_pending_fifo_ledger(157, 158))
    cell = ledger["0/E"]
    cell["arms"][B5]["ticks"] = length
    data = cell["edges"]["native_to_b5"]
    data.update(prefix_end_applied_frame=prefix, first_mismatch_tick=mismatch)
    data["strict_receipt"]["coupling_failure_tick"] = mismatch
    data["strict_receipt"].update(metadata)
    data.pop("evidence_digest")
    data["evidence_digest"] = canonical_digest(data)
    wire = _r4_signed_fifo_roundtrip(ledger)
    report = v4.diagnose_common_primary_cert_compatibility(wire, expected_episode_ids=["0/E"])
    assert not report["compatible"] and report["diagnostic_status"] == "OUT_OF_HORIZON_EDGE"
    cell = wire["0/E"]
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(cell["edges"]["native_to_b5"], cell["arms"][B], cell["arms"][B5])


@pytest.fixture(scope="module")
def signed_legacy_selection_v43(worker_backend):
    """Two rescue families give a passing score before compact-only substitutions."""
    stage, cohort = "selection_v4", "irreversible_legacy"
    with pytest.MonkeyPatch.context() as patch:
        reg, roots, episodes = _selection_episodes_v43(patch, (4, 12), cohort)
        for panel in episodes.values():
            for row in panel.values():
                run = row["run"]
                timeline = run["timeline"]
                run["follower_cohort"] = timeline["follower_cohort"] = cohort
                brake = timeline["ego_brake_frame"]
                if row["regime"] not in matrix.REAR_DELAYS or brake is None:
                    continue
                cruise = matrix._root_physics(row["root"])["rear_speed_mps"]
                delay = timeline["rear_response_delay_s"]
                timeline["rear_brake_frame"] = matrix._legacy_rear_onset(brake, delay, None)
                for snapshot in run["snapshots"]:
                    target = matrix._legacy_rear_target(snapshot["frame"], brake, cruise, delay)[0]
                    snapshot["actors"][2]["vx"] = target
                    if target < matrix._REAR_STOP_SPEED_MPS and timeline["rear_stop_frame"] is None:
                        timeline["rear_stop_frame"] = snapshot["frame"]
        metadata = dict(v4._metadata(reg, stage, {}), winner_name=V5)

        def collect(*, drift=False):
            panel = episodes
            if drift:
                key = "12/N/exogenous"
                panel = dict(episodes)
                panel[key] = deepcopy(episodes[key])
                for name, row in panel[key].items():
                    _measured_lane_departure_v43(row, name)
            ledger, _, history = v4._collect(reg, stage, roots, panel, attempt_manifest=_panel_manifests(panel))

            def replay():
                score = v4._score(ledger, stage, expected_roots=roots, protocol_version=V43)
                assert score["status"] == "PASSED_SELECTION_V4_3" and not score["invalid_evidence"]
                report = dict(metadata, **score, **history, episodes=v4._serialize(deepcopy(ledger)))
                v4._sign_receipt(reg, report, KEY)
                v4._verify_panel(reg, stage, report, v4._families(roots), metadata)

            return ledger, roots, replay

        yield collect


def test_r6_signed_compact_legacy_stop_uses_registered_cruise(signed_legacy_selection_v43):
    ledger, roots, replay = signed_legacy_selection_v43()
    replay()
    stop = dict(ego_brake_frame=4075, rear_brake_frame=4101, rear_stop_frame=4157, rear_stop_speed_mps=0.)
    # The exact same clock is feasible on S0 but still targets 2 m/s on S1.
    assert matrix._root_physics(roots["12"])["rear_speed_mps"] == 14.
    ledger["12/E_R/exogenous"]["arms"][V5].update(stop)
    replay()
    arm = ledger["4/E_R/exogenous"]["arms"][V5]
    cruise = matrix._root_physics(roots["4"])["rear_speed_mps"]
    assert cruise == 16. and matrix._legacy_rear_target(4157, 4075, cruise, 1.3)[0] == pytest.approx(2.)
    arm.update(stop)
    assert arm["terminal_frame"] == 4157
    assert not matrix._follower_clock_ok_v43(arm, "E_R", arm["contact_profile"], "irreversible_legacy", cruise=cruise)
    with pytest.raises(ValueError, match="terminal snapshot|follower evidence"):
        replay()
    arm.update(rear_stop_frame=4165, terminal_frame=4165, terminal_snapshot_frame=4165,
               last_applied_frame=4165, follower_cutoff_frame=4165, ticks=165, horizon_seconds=165*matrix.fixtures.DT)
    replay()


def test_r6_signed_compact_legality_flip_outside_lane(signed_legacy_selection_v43):
    ledger, roots, replay = signed_legacy_selection_v43(drift=True)
    arm = ledger["12/N/exogenous"]["arms"][V5]
    assert max(roots["12"]["lane_widths"]) == 3.5
    assert arm["route_lateral_m"] == pytest.approx(2.000167, abs=1e-6)
    assert not arm["legal"] and not arm["safe"]
    assert v4._score(ledger, "selection_v4", protocol_version=V43)["status"] == "STOP_NO_WINNER"
    arm.update(legal=True, safe=True)
    with pytest.raises(ValueError, match="legal.*lateral"):
        replay()
