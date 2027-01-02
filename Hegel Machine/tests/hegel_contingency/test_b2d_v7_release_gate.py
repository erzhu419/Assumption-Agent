"""Turn-24 release and developmental checks on synthetic matched acquisitions."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency"))
import b2d_v6_prospective_eval as ev
from test_b2d_v6_release_gate_v2 import _release
from v7 import b2d_v7_release_gate as gate


BASE, EMG, FULL = ev.TRACK_ARMS["B2D-N"]
NATIVE, TRACKER, MANEUVER = ("VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER")


def _acquisition(repeats, configs):
    bindings = {arm: ev.canonical_digest(config) for arm, config in configs.items()}
    hardware, attempts = [], []
    for repeat in repeats:
        k = repeat["repeat_idx"]
        for arm, summary in repeat["arms"].items():
            for rid, row in summary["per_route"].items():
                uid = f"{k}-{rid}-{arm}"
                row["attempt_uid"] = uid
                row.pop("result_digest", None)
                row["result_digest"] = ev.canonical_digest(row)
                cell = dict(route_id=rid, arm_id=arm, repeat_idx=k, attempt_uid=uid,
                            worker_binding_digest=bindings[arm])
                attempts.append(dict(cell, selected=True, result_digest=row["result_digest"],
                                     failure_origin="completed"))
                hardware.append(dict(cell, hostname="huiwei", gpu_uuid="GPU-0", vulkan_adapter=1,
                                     shard_id=0, renderer_digest="4" * 64, seed=419))
    return dict(hardware_records=hardware, attempt_records=attempts, allowed_hosts=["huiwei"],
                expected_worker_bindings_by_arm=bindings, expected_renderer_digest="4" * 64,
                expected_seed=419)


def _seal(args):
    _, _, report, receipt, official = args
    digest = ev.canonical_digest(report)
    receipt["lockbox_receipt_digest"] = official["predecessor_receipt_digest"] = digest
    del official["manifest_sha256"]
    official["manifest_sha256"] = ev.canonical_digest(official)


@pytest.fixture(scope="module")
def registered():
    return _release()


def _evidence_for(args):
    _, lock, report, _, _ = args
    for summary in report["arms"].values():
        for row in summary["per_route"].values():
            row["route_length"] = 1000 / summary["route_count"]
    evidence = _acquisition([dict(repeat_idx=0, arms=report["arms"])], lock["arm_configs"])
    evidence["canonical_family_map"] = report["family_assignments"].copy()
    evidence["observed_bindings_by_arm"] = deepcopy(lock["runtime_pins"]["controller_bindings_by_arm"])
    _seal(args)
    return args, evidence


@pytest.fixture
def release(registered):
    return _evidence_for(deepcopy(registered))


def test_state_track_also_requires_exposure():
    args, evidence = _evidence_for(_release("B2D-S"))
    assert gate.authorize_official_220_v7(*args, **evidence)["track"] == "B2D-S"
    del evidence["attempt_records"][0]["result_digest"]
    with pytest.raises(ValueError, match="result_digest"):
        gate.authorize_official_220_v7(*args, **evidence)


def test_authorize_official_with_verified_attempts(release):
    args, evidence = release
    receipt = gate.authorize_official_220_v7(*args, **evidence)
    assert receipt["authorized"] is True
    assert receipt["protocol"] == "b2d-v7-release-gate/1"
    body = dict(receipt)
    assert body.pop("receipt_sha256") == ev.canonical_digest(body)


@pytest.mark.parametrize("field", ["hardware_records", "attempt_records", "observed_bindings_by_arm",
                                   "expected_worker_bindings_by_arm", "canonical_family_map"])
def test_authorization_requires_nonempty_evidence(release, field):
    args, evidence = release
    original = evidence.pop(field)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)
    evidence[field] = type(original)()
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("source", ["hardware_records", "attempt_records"])
def test_duplicate_uid_even_on_an_identical_record(release, source):
    args, evidence = release
    evidence[source].append(evidence[source][0].copy())
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


def test_only_contact_free_startup_failures_can_be_excluded(release):
    args, evidence = release
    earlier = dict(evidence["attempt_records"][0], attempt_uid="startup", selected=False,
                   failure_origin="infra_timeout")
    evidence["attempt_records"].insert(0, earlier)
    assert gate.authorize_official_220_v7(*args, **evidence)["authorized"]
    earlier["first_contact_frame"] = 1306
    with pytest.raises(ValueError, match="contact"):
        gate.authorize_official_220_v7(*args, **evidence)


def test_join_rejects_two_distinct_uids_for_the_same_cell(release):
    args, evidence = release
    for source in ("hardware_records", "attempt_records"):
        evidence[source].append(dict(evidence[source][0], attempt_uid="second"))
    with pytest.raises(ValueError, match="multiple selected"):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("field,value", [("hostname", "unregistered"), ("renderer_digest", "7" * 64),
                                         ("seed", 0), ("worker_binding_digest", "8" * 64)])
def test_consistent_but_unregistered_hardware(release, field, value):
    args, evidence = release
    for record in evidence["hardware_records"]:
        record[field] = value
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("change", [dict(gpu_uuid="GPU-1"), dict(vulkan_adapter=0), dict(shard_id=1),
                                    dict(attempt_uid="orphan"), dict(repeat_idx=1), dict(arm_id=FULL)])
def test_hardware_must_match_selected_cell_and_other_arms(release, change):
    args, evidence = release
    evidence["hardware_records"][0].update(change)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("fault", ["checkpoint", "mode", "observed_binding"])
def test_cross_stage_semantics_are_still_binding(release, fault):
    args, evidence = release
    official = args[-1]
    if fault == "checkpoint":
        official["runtime_pins"]["vad_ckpt_sha256"] = "7" * 64
    elif fault == "mode":
        official["arm_configs"][FULL]["effective_controller_mode"] = "emg"
    else:
        del evidence["observed_bindings_by_arm"][BASE]
    _seal(args)
    ev._read_registration_v2(official)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("families", [
    {"1": "A", "2": "A"}, {"A": ["1", "2"]}, {"families": {"A": ["1", "2"]}},
    {"n_routes": 2, "n_families": 1, "route_to_family": {"1": "A", "2": "A"}},
])
def test_reconstruct_from_the_whole_registered_family_object(families):
    reconstruct = gate.reconstruct_canonical_families
    assert reconstruct(["1", "2"], families, ev.canonical_digest(families)) == {"1": "A", "2": "A"}
    with pytest.raises(ValueError):
        reconstruct(["1", "2"], families, "f" * 64)


@pytest.mark.parametrize("all_routes", [False, True])
def test_recomputed_receipts_cannot_replace_geographic_assignments(release, all_routes):
    args, evidence = release
    report = args[2]
    families = report["family_assignments"]
    if all_routes:
        families = {rid: rid for rid in families}
    else:
        families["1"] = "independent"
    rows = {arm: summary["per_route"] for arm, summary in report["arms"].items()}
    report.update(ev.paired_evaluation(rows, families, B=64, extended=True))
    _seal(args)
    with pytest.raises(ValueError, match="famil"):
        gate.authorize_official_220_v7(*args, **evidence)


@pytest.mark.parametrize("field", ["attempt_uid", "result_digest", "route_length"])
def test_authorization_rejects_mismatched_selected_result(release, field):
    args, evidence = release
    row = args[2]["arms"][BASE]["per_route"]["0"]
    if field == "attempt_uid":
        attempt = next(a for a in evidence["attempt_records"] if a["attempt_uid"] == row["attempt_uid"])
        row[field] = "different"
        del row["result_digest"]
        attempt["result_digest"] = row["result_digest"] = ev.canonical_digest(row)
    elif field == "route_length":
        row[field] *= 2
    else:
        row[field] = "f" * 64
    _seal(args)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v7(*args, **evidence)


def test_runner_result_file_supplies_verified_distance(release, tmp_path):
    args, evidence = release
    row = args[2]["arms"][BASE]["per_route"]["0"]
    attempt = next(a for a in evidence["attempt_records"] if a["attempt_uid"] == row["attempt_uid"])
    record = dict(route_id="RouteScenario_0_rep0", meta=dict(route_length=row.pop("route_length")),
                  scores=dict(score_route=row["RC"]))
    del row["result_digest"]
    path = tmp_path / "result.json"
    result = dict(_checkpoint=dict(records=[record]))
    path.write_text(json.dumps(result), encoding="utf-8")
    attempt.update(result_file=str(path), result_digest=sha256(path.read_bytes()).hexdigest())
    _seal(args)
    assert gate.authorize_official_220_v7(*args, **evidence)["authorized"] is True
    record["meta"]["route_length"] *= 2
    path.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        gate.authorize_official_220_v7(*args, **evidence)


def test_exposure_binds_each_selected_route_and_explicit_distance():
    base = dict(attempt_uid="a", meta=dict(route_length=2000), scores=dict(score_route=50))
    full = dict(attempt_uid="b", distance_km=0.99)
    records = {BASE: [base], FULL: [full]}
    digests = {"a": ev.canonical_digest(base), "b": ev.canonical_digest(full)}
    exposure = gate.compute_mandatory_exposure_km
    assert exposure(records, expected_result_digests_by_attempt=digests) == {BASE: 1., FULL: .99}
    with pytest.raises(ValueError):
        exposure(records)
    with pytest.raises(ValueError):
        exposure(records, expected_result_digests_by_attempt={"a": digests["a"]})
    base["meta"]["route_length"] = 1000
    with pytest.raises(ValueError, match="digest"):
        exposure(records, expected_result_digests_by_attempt=digests)


@pytest.mark.parametrize("change", [dict(route_length=0), dict(route_length=float("inf")),
                                    dict(RC=-1), dict(RC=101), dict(RC=float("nan")), dict(RC=0)])
def test_invalid_exposure_or_zero_total(change):
    route = dict(route_length=1000, RC=100)
    with pytest.raises(ValueError):
        gate.compute_mandatory_exposure_km({BASE: [route], FULL: [dict(route, **change)]})


@pytest.mark.parametrize("fault", ["missing_distance", "rate_regression"])
def test_exposure_required_even_with_passing_counts_and_recomputed_receipts(release, fault):
    args, evidence = release
    _, lock, report, _, _ = args
    arms = report["arms"]
    rows = {arm: list(arms[arm]["per_route"].values()) for arm in (BASE, FULL)}
    if fault == "missing_distance":
        del rows[FULL][0]["route_length"]
        report["distance_km_by_arm"] = {BASE: 1.0, FULL: 1.0}
    else:
        for arm in (BASE, FULL):
            arms[arm]["infractions"]["veh"] = rows[arm][-1]["infractions"]["veh"] = 1
        for row in rows[FULL]:
            row["RC"] = 99
        assert gate.compute_mandatory_exposure_km(rows) == pytest.approx({BASE: 1.0, FULL: 0.99})
    evidence.update(_acquisition([dict(repeat_idx=0, arms=arms)], lock["arm_configs"]))
    _seal(args)
    with pytest.raises(ValueError, match="route_length|distance|exposure|veh_per_km|G4"):
        gate.authorize_official_220_v7(*args, **evidence)


def _development(n=2, edit=None):
    families = {"1": "west", "2": "west", "3": "east", "4": "north"}
    repeats = []
    for k in range(n):
        arms = {}
        for arm, ds, sr in ((NATIVE, 50, 0), (TRACKER, 48, 0), (MANEUVER, 60, 1)):
            rows = {}
            for rid in families:
                row = dict(route_id=rid, DS=ds, SR=sr, RC=100, route_length=125,
                           infractions=dict(ped=0, veh=0, lay=0, out=0), progress_failure=0)
                if arm == MANEUVER and rid != "4":
                    row["telemetry"] = dict(verified_progress_recovery=True, maneuver_owner="v7_maneuver",
                                            verified_return_or_abort=True)
                if edit:
                    edit(k, arm, rid, row)
                rows[rid] = row
            arms[arm] = dict(per_route=rows)
        repeats.append(dict(repeat_idx=k, arms=arms))
    report = dict(family_assignments=families.copy(), repeats=repeats)
    evidence = _acquisition(repeats, {arm: dict(arm=arm) for arm in arms})
    return report, dict(evidence, canonical_family_map=families,
                        expected_family_map_digest=ev.canonical_digest(families), B=64)


def _screen(n=2, edit=None):
    report, evidence = _development(n, edit)
    return gate.evaluate_v7_dev_screen(report, **evidence)


def test_unmatched_developmental_acquisition():
    report, evidence = _development()
    evidence["attempt_records"].pop()
    evidence["hardware_records"].pop()
    with pytest.raises(ValueError):
        gate.evaluate_v7_dev_screen(report, **evidence)


@pytest.mark.parametrize("change", [dict(telemetry_violation="wrong arm"), dict(unresolved_contact=True),
                                    dict(failure_origin="infra_oom"), dict(telemetry_digest=None)])
def test_screen_rejects_unresolved_selected_evidence(change):
    report, evidence = _development()
    evidence["attempt_records"][0].update(change)
    with pytest.raises(ValueError):
        gate.evaluate_v7_dev_screen(report, **evidence)


def test_repeat_stability_requires_both_contrasts_in_the_same_two_repeats():
    def edit(k, arm, rid, row):
        if (k, arm) in ((0, TRACKER), (1, NATIVE)):
            row["DS"] = 60

    result = _screen(3, edit)
    assert result["gain_pass"]
    assert result["dev_screen_pass"] is result["stability_pass"] is False


@pytest.mark.parametrize("n", [2, 3])
def test_matched_developmental_screen_uses_geographic_families(n):
    result = _screen(n)
    assert result["dev_screen_pass"] is True
    for name, ds in (("FULL_MINUS_NATIVE", 10), ("FULL_MINUS_TRACKER", 12)):
        pair = result["contrasts"][name]
        assert pair["DS"]["estimate"] == ds
        assert pair["SR"]["estimate"] == 1
        assert pair["DS"]["n_clusters"] == 3


@pytest.mark.parametrize("n", [1, 4])
def test_screen_requires_two_or_three_repeats(n):
    with pytest.raises(ValueError):
        _screen(n)


@pytest.mark.parametrize("change", [dict(verified_progress_recovery=False), dict(maneuver_owner="tracker"),
                                    dict(verified_return_or_abort=False)])
def test_repeated_recoveries_in_one_family_do_not_count_twice(change):
    def edit(k, arm, rid, row):
        if arm == MANEUVER and rid == "3":
            row["telemetry"].update(change)

    result = _screen(edit=edit)
    assert result["dev_screen_pass"] is result["recovery_pass"] is False


@pytest.mark.parametrize("arm,ds,passing", [(TRACKER, 57, True), (TRACKER, 57.1, False),
                                           (NATIVE, 55, True), (NATIVE, 55.1, False)])
def test_both_ds_thresholds_are_inclusive(arm, ds, passing):
    def edit(k, name, rid, row):
        if name == arm:
            row["DS"] = ds

    assert _screen(edit=edit)["dev_screen_pass"] is passing


@pytest.mark.parametrize("reference", [NATIVE, TRACKER])
def test_ds_alone_cannot_pass_without_sr_improvement(reference):
    def edit(k, arm, rid, row):
        if arm == reference:
            row["SR"] = 1

    assert _screen(edit=edit)["dev_screen_pass"] is False


@pytest.mark.parametrize("n,ties,passing", [(2, 1, False), (3, 1, True), (3, 2, False)])
def test_repeat_stability_counts_strictly_positive_ds(n, ties, passing):
    def edit(k, arm, rid, row):
        if arm == TRACKER and k < ties:
            row["DS"] = 60

    result = _screen(n, edit)
    assert result["dev_screen_pass"] is result["stability_pass"] is passing


@pytest.mark.parametrize("reference", [NATIVE, TRACKER])
def test_loo_removes_both_routes_of_the_only_winning_family(reference):
    def edit(k, arm, rid, row):
        if arm == reference and rid in ("3", "4"):
            row["DS"] = 60

    result = _screen(edit=edit)
    assert result["dev_screen_pass"] is result["loo_pass"] is False


@pytest.mark.parametrize("field", ["ped", "lay", "out", "veh", "progress_failure", "feedback_failures"])
def test_one_unresolved_regression_blocks_the_screen(field):
    def edit(k, arm, rid, row):
        if arm == MANEUVER and k == 0 and rid == "4":
            target = row["infractions"] if field in row["infractions"] else row
            target[field] = 1

    assert _screen(edit=edit)["dev_screen_pass"] is False


def test_screen_vehicle_rate_blocks_advancement_at_equal_counts():
    def edit(k, arm, rid, row):
        if arm in (NATIVE, MANEUVER) and rid == "4" and k == 0:
            row["infractions"]["veh"] = 1
        if arm == MANEUVER:
            row["RC"] = 99

    result = _screen(edit=edit)
    assert result["dev_screen_pass"] is result["safety_pass"] is False
