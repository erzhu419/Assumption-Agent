"""Offline regressions for the upstream ability vote and the B2D-N evidence join."""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / "docs/hegel_contingency/turn19_receipts"
with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(ROOT / "scripts/hegel_contingency"))
    import b2d_external_eval as v1
    import b2d_external_eval_v2 as v2
    import b2d_vad_agent as vad


def _sign(success=False, junction=.5, *, red=0, stop=0):
    return dict(scenario_types=["EnterActorFlow"], success=success, route_completion=75.,
                junction_completion=junction, collision_breakdown=dict(red_light=red, stop_infraction=stop))


def test_one_vote_per_eligible_route_and_strict_junction_credit():
    rows = {"success": _sign(True), "credit": _sign(), "red": _sign(red=1),
            "stop": _sign(stop=1), "equal": _sign(junction=.75)}
    result = v2.score_ability_upstream(rows)
    assert result["signs_breakdown"] == dict(route_successes=1, junction_extra_credits=1, eligible_total=5)
    assert result["ability_scores"]["Traffic_Signs"] == 2 / 5
    assert result["ability_scores"]["Merging"] == 1 / 5  # same routes, no extra credit
    assert result["missing_junction_route_ids"] == []
    for rid, row in rows.items():
        single = v2.score_ability_upstream({rid: row})
        assert single["ability_scores"]["Traffic_Signs"] == float(rid in ("success", "credit"))


def test_only_unresolved_failures_need_junction_evidence():
    rows = {"success": _sign(True, None), "stop": _sign(junction=None, stop=1),
            "red": _sign(junction=None, red=1), "known": _sign()}
    result = v2.score_ability_upstream(rows)
    assert result["missing_junction_route_ids"] == []
    assert result["ability_scores"]["Traffic_Signs"] == .5
    rows["unknown"] = _sign(junction=None)
    partial = v2.score_ability_upstream(rows)
    assert partial["missing_junction_route_ids"] == ["unknown"]
    assert partial["traffic_signs_scoring"] == "scenario_only"
    assert partial["ability_scores_exact"] is False
    assert partial["ability_scores"]["Traffic_Signs"] == 1 / 5


@pytest.mark.parametrize("arm, credits, mean_pct", [
    ("B0", 57, 43.14), ("B0_emg", 57, 37.97), ("V5_full", 58, 38.10),
    ("V4.2", 57, 37.31), ("B5", 56, 36.60), ("CARLA_BASIC", 60, 40.71),
])
def test_reconcile_committed_reports(arm, credits, mean_pct):
    path = RECEIPTS / "b2d_s_reports" / f"report_{arm}.json"
    before = path.read_bytes()
    old = json.loads(before)
    result = v2.reconcile_v1_report(path)
    assert path.read_bytes() == before
    assert result["schema"] == "bench2drive-external-eval/2" and result["arm_name"] == arm
    assert result["non_ability_metrics_verified"] is True
    assert result["corrected"]["Traffic_Signs"] == credits / 95
    assert round(100 * result["corrected"]["mean"], 2) == mean_pct
    for key in ("Traffic_Signs", "mean"):
        assert result["original"][key] == old["ability_scores"][key]
        assert result["delta"][key] == result["corrected"][key] - result["original"][key]
    counts = result["signs_breakdown"]
    assert counts["eligible_total"] == 95
    assert counts["route_successes"] + counts["junction_extra_credits"] == credits
    scored = v2.score_ability_upstream(old["per_route"])
    assert scored["ability_scores_exact"] is True
    for axis in set(v1.ABILITY) - {"Traffic_Signs"}:
        assert scored["ability_scores"][axis] == old["ability_scores"][axis]


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_reconcile_cli_and_reject_even_one_ulp_drift(tmp_path, capsys):
    path = RECEIPTS / "b2d_s_reports/report_V5_full.json"
    v2.main(["reconcile-v1", str(path)])
    assert json.loads(capsys.readouterr().out) == v2.reconcile_v1_report(path)
    original = json.loads(path.read_bytes())
    for key in ("driving_score", "success_rate", "route_completion", "infraction_penalty", "collision_breakdown"):
        if key == "collision_breakdown":
            value = dict(original[key], red_light=original[key]["red_light"] + 1)
        else:
            value = math.nextafter(original[key], math.inf)
        with pytest.raises(ValueError):
            v2.reconcile_v1_report(_write(tmp_path / "modified.json", {**original, key: value}))


ARMS = ("VAD", "VAD_DISABLED", "VAD_B0_emg", "VAD_V5_full")
WORKERS = {"VAD_B0_emg": "B0_emg", "VAD_V5_full": "HEGEL_TREE"}
YIELD = "dv4.5/y0/yield"
UNKNOWN = "dv9/y0/yield"
BLOCKED = "Failed - Agent got blocked"
CRASH = "Failed - Simulation crashed"


def _evidence(tmp_path, arm="VAD_V5_full", *, legacy=False):
    xml = tmp_path / "official.xml"
    root = ET.Element("routes")
    for rid in range(220):
        route = ET.SubElement(root, "route", id=str(rid), town="Town01")
        ET.SubElement(ET.SubElement(route, "scenarios"), "scenario", type="EnterActorFlow")
    ET.ElementTree(root).write(xml)
    version = "vad-pts-bbox-sensor-only/1" if legacy else vad.PERCEPTION_ADAPTER_VERSION
    digest = ("17ab1f804bebf75b4e58814eb091f2781038e7002e70bc311aabdcb11e559f5c"
              if legacy else vad.perception_adapter_digest())
    roster = {name: dict(seed=419, config_digest=str(i) * 64, settings_digest="a" * 64,
                         perception_adapter_version=version, perception_adapter_digest=digest)
              for i, name in enumerate(ARMS)}
    roster["VAD_V5_full"]["tree_sha256"] = "b" * 64
    reg = v1.build_external_registration(
        xml, track="B2D-N", signing_key=bytes(range(32)), controller_commit="synthetic",
        comparator_roster=roster, frozen_controller_digests={"controller.py": "c" * 64},
        adapter_digests={"b2d_vad_agent.py": "d" * 64},
        bench2drive_file_digests={"evaluator.py": "e" * 64, "scenario_runner.py": "f" * 64},
        separate_storage_root=tmp_path, outcome_embargo_policy="sealed",
        input_access_audit=dict(apis=[], sensors=["CAM_FRONT"], sensor_only_compliant=True))
    return dict(result_jsons=[tmp_path / "shard.json"], official_xml_path=xml,
                registration=reg, public_key_hex=reg["public_key_hex"], arm_name=arm,
                telemetry_dir=tmp_path / "telemetry")


def _record(rid, status="Completed"):
    name = f"RouteScenario_{rid}_rep0"
    rc = 75. if status == BLOCKED else 100.
    return dict(route_id=name, save_name=name + "_Town01_final", status=status,
                scores=dict(score_route=rc, score_penalty=1., score_composed=rc),
                infractions=dict(min_speed_infractions=["at 80%"]))


def _shard(args, *records):
    _write(args["result_jsons"][0], dict(entry_status="Finished",
                                        _checkpoint=dict(records=records, progress=[len(records)] * 2)))


def _step(i, contract=None, reason="base", *, changed=False, legacy=False):
    base = dict(throttle=.5, brake=0., steer=0.)
    row = dict(step=i, phase="COMMITTED" if contract else None, selected_contract_id=contract,
               arbitration_reason=reason, overlay_override=changed, u_base=base,
               u_applied=dict(base, throttle=0., brake=1.) if changed else base)
    if not legacy:
        row.update(plan_ms=1. + i, step_ms=11. + i, vad_infer_ms=8., speed_mps=2. * (1 + i),
                   trigger_activate=contract is not None and i == 0, emergency_active=reason == "visible_emergency",
                   n_traffic_cone_raw=i, contract_mapped=contract != UNKNOWN)
    return row


def _telemetry(args, record, steps, **changes):
    name, arm = record["save_name"], args["arm_name"]
    pin = args["registration"]["comparator_roster"][arm]
    ack = None
    if arm in WORKERS:
        ack = dict(ok=True, schema="hc-ipc/1", arm=WORKERS[arm], settings_digest=pin["settings_digest"],
                   native_backend=dict(backend_id="c99_lattice_v1"), tree_sha256=pin.get("tree_sha256"))
    data = dict(track="B2D-N", arm_name=arm, save_name=name, worker_ack=ack,
                config_digest=pin["config_digest"], perception_adapter_version=pin["perception_adapter_version"],
                perception_adapter_digest=pin["perception_adapter_digest"], steps=steps, summary=dict(total_steps=len(steps)))
    return _write(args["telemetry_dir"] / f"{name}_telemetry.json", dict(data, **changes))


def test_attempts_and_audit_separate_failures_from_driving_scores(tmp_path):
    args = _evidence(tmp_path)
    a, b, crash = _record(0), _record(1, BLOCKED), _record(2, CRASH)
    del crash["scores"]
    _shard(args, crash, b, a)
    recognized = "preventive_contract:" + YIELD
    steps = [dict(_step(0, YIELD, recognized, changed=True), phase="PREPARING"),
             _step(1, YIELD, recognized), _step(2, UNKNOWN),
             _step(3, YIELD, "visible_emergency", changed=True), _step(4)]
    _telemetry(args, a, steps)
    _telemetry(args, b, [_step(i) for i in range(3)])
    metric = dict(acceleration=[0., 0., 0.], angular_velocity=[0., 0., 0.],
                  forward_vector=[1., 0., 0.], right_vector=[0., 1., 0.])
    args["metric_dir"] = tmp_path / "metrics"
    for record, count in ((a, 5), (b, 3)):
        _write(args["metric_dir"] / record["save_name"] / "metric_info.json", dict.fromkeys(range(count), metric))
    args.update(junction_completions={"1": .5}, attempt_logs=[dict(route_id="0", status=CRASH)])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = v2.merge_and_score_b2d_n_arm(**args)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert report["schema"] == "bench2drive-external-eval/2" and report["track"] == "B2D-N"
    assert report["complete"] is False and report["route_count"] == 2
    assert report["driving_score"] == 87.5 and report["success_rate"] == .5
    assert report["driving_smoothness"] == 1. and report["driving_efficiency"] == 80.
    assert report["ability_scores"]["Traffic_Signs"] == 1.
    ledger = report["attempt_ledger"]
    assert ledger["attempted_routes"] == ["0", "1", "2"]
    assert ledger["completed_routes"] == ledger["recovered_routes"] == ["0"]
    assert ledger["driving_failed_routes"] == ["1"] and ledger["infrastructure_failed_routes"] == ["2"]
    assert ledger["unavailable_routes"] == sorted(map(str, range(3, 220)))
    audit = report["contract_execution_audit"]
    assert audit["worker_selected_preventive_by_id"] == {YIELD: 2, UNKNOWN: 1}
    assert audit["adapter_recognized_by_id"] == {YIELD: 2}
    assert audit["unmapped_or_ignored_contracts"] == audit["unmapped_yield_contracts"] == {UNKNOWN: 1}
    assert audit["emergency_arbitration_steps"] == audit["preventive_override_steps"] == 1
    assert audit["actual_override_steps"] == 2 and audit["feedback_failures"] == 0
    assert audit["n_traffic_cone_raw_total"] == 13
    assert report["total_steps"] == 8 and report["overlay_activation_rate"] == 2 / 8
    assert report["emergency_rate"] == report["trigger_rate"] == 1 / 8
    assert report["mean_plan_ms"] == 21 / 8 and report["p95_plan_ms"] == 5.
    assert report["mean_step_ms"] == 101 / 8 and report["mean_speed_mps"] == 42 / 8
    missing = report["missing_metrics_ledger"]
    assert "delta_ds" in missing
    assert not set(missing).intersection({"mean_plan_ms", "p95_plan_ms", "mean_step_ms", "mean_speed_mps",
                                          "trigger_rate", "emergency_rate", "driving_smoothness"})
    with pytest.raises(ValueError):
        v2.merge_and_score_b2d_n_arm(**args, require_complete=True)


def test_legacy_yield_fallback_and_retry_preserve_missing_metrics(tmp_path):
    args = _evidence(tmp_path, legacy=True)
    record = _record(0)
    _shard(args, record)
    final = _telemetry(args, record, [_step(0, YIELD, legacy=True)])
    first = dict(record, save_name="RouteScenario_0_rep0_Town01_first")
    raw = _telemetry(args, first, [dict(_step(0, YIELD, legacy=True), feedback_ok=False)])
    report = v2.merge_and_score_b2d_n_arm(**args, raw_telemetry_files=[raw, final])
    assert report["attempt_ledger"]["recovered_routes"] == ["0"]
    assert report["route_count"] == report["total_steps"] == 1
    audit = report["contract_execution_audit"]
    assert audit["total_steps"] == 2 and audit["n_traffic_cone_raw_total"] is None
    assert audit["unmapped_or_ignored_contracts"] == audit["unmapped_yield_contracts"] == {YIELD: 2}
    assert audit["feedback_failures"] == 1
    for key in ("mean_plan_ms", "p95_plan_ms", "mean_step_ms", "mean_speed_mps", "trigger_rate", "driving_smoothness"):
        assert key in report["missing_metrics_ledger"] and report[key] is None


def test_remaining_terminal_statuses_and_required_final_telemetry(tmp_path):
    args = _evidence(tmp_path, "VAD")
    statuses = ["Perfect", "Failed - Agent deviated from the route", "Failed - Route timed out",
                "Failed - TickRuntime", "Failed - Agent couldn't be set up", "Failed - Agent crashed"]
    records = [_record(i, status) for i, status in enumerate(statuses)]
    _shard(args, *records)
    for record in records[:3]:
        _telemetry(args, record, [_step(0)])
    with pytest.raises(ValueError, match="telemetry"):
        v2.merge_and_score_b2d_n_arm(**args)
    _telemetry(args, records[3], [_step(0)])
    report = v2.merge_and_score_b2d_n_arm(**args)
    ledger = report["attempt_ledger"]
    assert ledger["completed_routes"] == ["0"]
    assert ledger["driving_failed_routes"] == ["1", "2", "3"]
    assert ledger["infrastructure_failed_routes"] == ["4", "5"]
    assert report["route_count"] == 4 and report["success_rate"] == .25


def test_empty_checkpoint_preserves_logged_crash_and_its_partial_trace(tmp_path):
    args = _evidence(tmp_path, "VAD_B0_emg")
    _write(args["result_jsons"][0], dict(entry_status="Crashed", _checkpoint=dict(records=[], progress=[0, 1])))
    log = _write(tmp_path / "attempts.jsonl", dict(route_id="RouteScenario_4_rep0", status=CRASH))
    trace = _telemetry(args, _record(4), [dict(_step(0), feedback_failed=True)],
                       summary=dict(total_steps=1, feedback_failures=1))
    report = v2.merge_and_score_b2d_n_arm(**args, attempt_logs=[log])
    assert report["complete"] is False and report["unfinished_shards"] == [str(args["result_jsons"][0])]
    ledger = report["attempt_ledger"]
    assert ledger["attempted_routes"] == ledger["infrastructure_failed_routes"] == ["4"]
    assert ledger["recovered_routes"] == [] and len(ledger["unavailable_routes"]) == 219
    assert report["route_count"] == report["total_steps"] == 0
    assert report["driving_score"] is report["success_rate"] is report["emergency_rate"] is None
    assert set(report["missing_metrics_ledger"]) == set(v1.PREDECLARED_METRICS)
    audit = report["contract_execution_audit"]
    assert audit["feedback_failures"] == audit["total_steps"] == 1
    _write(trace, dict(json.loads(trace.read_bytes()), save_name="RouteScenario_5_rep0"))
    with pytest.raises(ValueError, match="save_name"):
        v2.merge_and_score_b2d_n_arm(**args, attempt_logs=[log])


def test_strict_bijection_and_metric_frame_binding(tmp_path):
    args = _evidence(tmp_path, "VAD")
    records = [_record(i) for i in range(220)]
    _shard(args, *reversed(records))
    for record in records:
        _telemetry(args, record, [_step(0)])
    report = v2.merge_and_score_b2d_n_arm(**args, require_complete=True)
    assert report["complete"] and report["route_count"] == 220
    assert report["attempt_ledger"]["unavailable_routes"] == []
    assert report["ability_scores"]["Traffic_Signs"] == 1. and report["missing_junction_route_ids"] == []
    _write(tmp_path / records[0]["save_name"] / "metric_info.json", {"0": {}, "1": {}})
    with pytest.raises(ValueError, match="length mismatch"):
        v2.merge_and_score_b2d_n_arm(**args, metric_dir=tmp_path)


def test_one_missing_timing_sample_invalidates_only_dependent_metrics(tmp_path):
    args = _evidence(tmp_path)
    record = _record(0)
    _shard(args, record)
    steps = [_step(0), _step(1)]
    del steps[1]["plan_ms"]
    _telemetry(args, record, steps)
    report = v2.merge_and_score_b2d_n_arm(**args)
    assert report["mean_plan_ms"] is report["p95_plan_ms"] is None
    assert {"mean_plan_ms", "p95_plan_ms"} <= set(report["missing_metrics_ledger"])
    assert report["mean_speed_mps"] == 3. and report["mean_step_ms"] == 11.5


@pytest.mark.parametrize("arm", ARMS)
def test_registered_arm_and_ack_required_only_for_workers(tmp_path, arm):
    args = _evidence(tmp_path, arm)
    record = _record(0)
    _shard(args, record)
    _telemetry(args, record, [_step(0)])
    assert v2.merge_and_score_b2d_n_arm(**args)["arm_name"] == arm
    if arm in WORKERS:
        _telemetry(args, record, [_step(0)], worker_ack=None)
        with pytest.raises(ValueError):
            v2.merge_and_score_b2d_n_arm(**args)


def test_join_binds_signer_roster_and_exact_xml(tmp_path):
    args = _evidence(tmp_path)
    record = _record(0)
    _shard(args, record)
    _telemetry(args, record, [_step(0)])
    with pytest.raises(ValueError, match="public key"):
        v2.merge_and_score_b2d_n_arm(**dict(args, public_key_hex="0" * 64))
    entry = args["registration"]["comparator_roster"]["VAD"]
    entry["seed"] += 1
    with pytest.raises(ValueError, match="signature"):
        v2.merge_and_score_b2d_n_arm(**args)
    entry["seed"] -= 1
    xml = args["official_xml_path"]
    xml.write_bytes(xml.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="XML"):
        v2.merge_and_score_b2d_n_arm(**args)


@pytest.mark.parametrize("field", ["save_name", "arm_name", "track", "config_digest", "perception_adapter_version",
                                   "perception_adapter_digest", "settings_digest", "tree_sha256", "arm", "ok", "schema"])
def test_reject_corrupt_identity_even_on_last_route(tmp_path, field):
    args = _evidence(tmp_path)
    a, b = _record(0), _record(1)
    _shard(args, a, b)
    _telemetry(args, a, [_step(0)])
    path = _telemetry(args, b, [_step(0)])
    data = json.loads(path.read_bytes())
    target = data if field in data else data["worker_ack"]
    target[field] = False if field == "ok" else "f" * 64
    _write(path, data)
    with pytest.raises(ValueError):
        v2.merge_and_score_b2d_n_arm(**args)


@pytest.mark.parametrize("route_id", ["0", "RouteScenario_0_rep1", "RouteScenario_220_rep0"])
def test_partial_join_still_requires_unique_in_scope_ids(tmp_path, route_id):
    args = _evidence(tmp_path)
    record = _record(0)
    _shard(args, record, dict(_record(1), route_id=route_id))
    _telemetry(args, record, [_step(0)])
    with pytest.raises(ValueError):
        v2.merge_and_score_b2d_n_arm(**args)
