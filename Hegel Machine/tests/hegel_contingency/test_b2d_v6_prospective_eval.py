"""Synthetic, simulator-free checks for the prospective Bench2Drive evaluator."""
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency"))
import b2d_v6_prospective_eval as ev


def _attempt(arm="VAD", rid="1", ordinal=1, **overrides):
    row = dict(campaign_uid="campaign", arm=arm, route_id=rid, attempt_uid=f"{arm}-{rid}-{ordinal}",
               attempt_ordinal=ordinal, shard=0, seed=419, node="worker", renderer_digest="a" * 64,
               start_frame=10, last_frame=20, first_contact_frame=None, terminal_status="Completed",
               failure_class="none", result_digest="b" * 64, telemetry_digest="c" * 64)
    row.update(overrides)
    return row


def test_attempt_jsonl_round_trip_preserves_recovery(tmp_path):
    crash = ev.AttemptRecord(**_attempt(terminal_status="CARLA Signal 11", failure_class="infra_crash"))
    scored = ev.AttemptRecord(**_attempt(ordinal=2, first_contact_frame=14))
    with pytest.raises(FrozenInstanceError):
        crash.terminal_status = "Perfect"
    path = tmp_path / "attempts.jsonl"
    ev.write_attempt_ledger(path, [crash, scored])
    assert ev.read_attempt_ledger(path) == (crash, scored)
    with pytest.raises(FileExistsError):
        ev.write_attempt_ledger(path, [crash])
    report = ev.validate_attempt_ledger([scored, crash])
    assert report["complete"] and len(report["attempts"]) == 2
    assert report["selected"]["VAD"]["1"] == scored.attempt_uid
    assert report["infra_crashes"] == [crash.attempt_uid]
    assert report["recovered"] == [scored.attempt_uid]
    unfinished = ev.validate_attempt_ledger([crash])
    assert unfinished["unscored"] and not unfinished["complete"]
    with pytest.raises(ValueError):
        ev.validate_attempt_ledger([crash, scored], max_infra_retries=0)


@pytest.mark.parametrize("status", [
    "Failed - Agent got blocked", "Failed - Agent deviated from the route",
    "Failed - Route timed out", "Failed - TickRuntime", "Controller exception",
])
def test_driving_failure_scores_and_cannot_be_replaced(status):
    failed = _attempt(terminal_status=status, failure_class="driving_failure")
    audit = ev.validate_attempt_ledger([failed])
    assert audit["selected"]["VAD"]["1"] == failed["attempt_uid"]
    with pytest.raises(ValueError):
        ev.validate_attempt_ledger([_attempt(ordinal=2), failed])
    with pytest.raises(ValueError):
        ev.validate_attempt_ledger([dict(failed, failure_class="infra_crash"), _attempt(ordinal=2)])


def test_ledger_requires_all_fields_and_consistent_attempt_history():
    row = _attempt()
    assert len(row) == 16
    for key in row:
        with pytest.raises(ValueError):
            ev.validate_attempt_ledger([{k: v for k, v in row.items() if k != key}])
    with pytest.raises(ValueError):
        ev.validate_attempt_ledger([dict(row, terminal_status="Completed then CARLA Signal 11",
                                         failure_class="infra_crash")])
    crash = _attempt(terminal_status="RPC timeout", failure_class="infra_crash")
    assert ev.validate_attempt_ledger([crash, _attempt(ordinal=2)])["complete"]
    for invalid in ([dict(row, first_contact_frame=21)], [dict(row, last_frame=9)],
                    [row, _attempt(rid="2", attempt_uid=row["attempt_uid"])],
                    [row, _attempt(rid="2", campaign_uid="other")],
                    [crash, _attempt(ordinal=3)], [crash, dict(crash, attempt_uid="duplicate")]):
        with pytest.raises(ValueError):
            ev.validate_attempt_ledger(invalid, max_infra_retries=4)


@pytest.mark.parametrize("message", [
    "Failed to initialize scenario", "Removing scenario", "Couldn't find", "Scenario setup failed",
])
def test_construction_is_separate_from_driving_and_scoped_to_arm(tmp_path, message):
    xml = tmp_path / "routes.xml"
    xml.write_text('<routes><route id="1" town="Town01"><scenarios><scenario type="Crossing"/>'
                   '</scenarios></route></routes>', encoding="utf-8")
    result = dict(route_id="RouteScenario_1_rep0", status="Failed - Agent got blocked",
                  trigger_reached=False)
    records = [dict(result, arm="VAD"), dict(result, arm="VAD_V6_full", scenario_constructed=True),
               dict(arm="VAD_V6_emg", route_id="1", status="Completed")]
    before = json.dumps(records)
    audit = ev.audit_scenario_construction(xml, records, {("VAD", "1"): message + " Crossing"})
    assert json.dumps(records) == before
    rows = {row["arm"]: row for row in audit["rows"]}
    removed = rows["VAD"]
    assert removed["scenario_requested"] in ("Crossing", ["Crossing"])
    assert removed["scenario_removed_on_setup_failure"] and not removed["scenario_constructed"]
    assert not removed["route_ended_before_trigger"]
    short = rows["VAD_V6_full"]
    assert short["scenario_constructed"] and not short["scenario_removed_on_setup_failure"]
    assert short["trigger_reached"] is False and short["route_ended_before_trigger"]
    assert rows["VAD_V6_emg"]["trigger_reached"] is None
    assert rows["VAD_V6_emg"]["construction_unknown"]
    assert audit["by_arm"]["VAD"]["scenario_removed_on_setup_failure"] == 1
    assert audit["by_arm"]["VAD_V6_full"]["route_ended_before_trigger"] == 1


def test_scenario_debug_evidence_and_telemetry_are_distinct_from_controller_proposals(tmp_path):
    xml = tmp_path / "routes.xml"
    xml.write_text('<routes><route id="7"><scenarios><scenario type="A"/><scenario type="B"/>'
                   '</scenarios></route></routes>', encoding="utf-8")
    row = dict(route_id="7", status="Failed - Route timed out")
    audit = ev.audit_scenario_construction(xml, [
        dict(row, arm="B0", debug={"scenario_status": "running"}),
        dict(row, arm="B0_V6_emg", telemetry={"steps": [{"trigger_activate": True}]}),
        dict(row, arm="B0_V6_full", telemetry={"summary": {"trigger_reached": False}},
             scenario_constructed=False)])
    started, unknown, absent = audit["rows"]
    assert started["scenario_requested"] == ["A", "B"]
    assert started["trigger_reached"] is True and started["scenario_constructed"]
    assert unknown["trigger_reached"] is None and not unknown["route_ended_before_trigger"]
    assert absent["trigger_reached"] is False and not absent["route_ended_before_trigger"]

    debug = dict(row, debug={"scenario": {"status": "waiting"}})
    checkpoint = {"_checkpoint": {"records": [debug]}}
    evidence = ev.audit_scenario_construction(xml, {"B0": checkpoint})
    assert evidence["rows"][0]["route_ended_before_trigger"]
    removed = ev.audit_scenario_construction(
        xml, {"B0": checkpoint}, {"B0": {"7": "WARNING: Ignoring scenario 'A' due to setup error"}})
    assert removed["by_arm"]["B0"]["scenario_removed_on_setup_failure"] == 1
    assert not removed["rows"][0]["route_ended_before_trigger"]


def _trace():
    stages = ev.OPPORTUNITY_STAGES + ev.PREPARATION_STAGES
    base = dict(throttle=0.2, steer=0.0, brake=0.0)
    steps = []
    for i in range(2):
        applied = dict(base, throttle=0.1) if i else base
        steps.append(dict(
            step=i, u_base=base, u_applied=applied, u_verified=applied, u_issued=applied,
            u_feedback=applied, overlay_override=bool(i), feedback_ok=True, plan_ms=2. + 4. * i,
            shield_status="SHIELD_MODULATED" if i else "BASE",
            selected_contract_id="yield" if i else None,
            arbitration_reason="preventive_contract:yield" if i else "base",
            opportunity_chain=dict.fromkeys(stages, bool(i))))
    summary = dict(total_steps=2, override_steps=1, preventive_steps=1, feedback_failures=0,
                   opportunity_chain=dict.fromkeys(stages, 1))
    return dict(schema="hc-ipc/2", summary=summary, steps=steps)


def test_tick_statistics_and_all_stage_counts():
    trace = _trace()
    metrics = ev.validate_telemetry(trace)
    assert metrics["override_steps"] == metrics["preventive_steps"] == 1
    assert metrics["pulse_steps"] == 0
    assert (metrics["mean_plan_ms"], metrics["p95_plan_ms"]) == (4., 6.)
    assert len(metrics["opportunity_chain"]) == 17
    assert metrics["opportunity_chain"] == trace["summary"]["opportunity_chain"]
    for stage in metrics["opportunity_chain"]:
        other = _trace()
        other["summary"]["opportunity_chain"][stage] = 0
        with pytest.raises(ValueError):
            ev.validate_telemetry(other)
    for key in ("override_steps", "opportunity_chain"):
        other = _trace()
        del other["summary"][key]
        with pytest.raises(ValueError):
            ev.validate_telemetry(other)


def test_no_silent_stage_or_feedback_defaults():
    for source in ("tick", "summary"):
        trace = _trace()
        obj = trace["summary"] if source == "summary" else trace["steps"][0]
        del obj["opportunity_chain"][ev.STAGES[-1]]
        with pytest.raises(ValueError, match="opportunity_chain"):
            ev.validate_telemetry(trace)
    trace = _trace()
    trace["summary"]["feedback_failures"] = 1
    with pytest.raises(ValueError, match="feedback_failures"):
        ev.validate_telemetry(trace)


def test_swapped_override_flags_fail_even_when_total_matches():
    trace = _trace()
    trace["steps"][0]["overlay_override"] = True
    trace["steps"][1]["overlay_override"] = False
    with pytest.raises(ValueError):
        ev.validate_telemetry(trace)
    trace = _trace()
    trace["summary"]["override_steps"] = 0
    with pytest.raises(ValueError):
        ev.validate_telemetry(trace)


@pytest.mark.parametrize("key", ["u_verified", "u_issued", "u_feedback"])
def test_exact_execution_parity(key):
    trace = _trace()
    row = trace["steps"][1]
    row[key] = dict(row[key], steer=1e-12)
    with pytest.raises(ValueError):
        ev.validate_telemetry(trace)


@pytest.mark.parametrize("value", [False, None, 1, "missing"])
def test_positive_feedback_required_on_every_tick(value):
    trace = _trace()
    if value == "missing":
        del trace["steps"][1]["feedback_ok"]
    else:
        trace["steps"][1]["feedback_ok"] = value
    with pytest.raises(ValueError):
        ev.validate_telemetry(trace)


def _registration():
    return dict(controller_commit="a" * 40, adapter_commit="b" * 40, vad_ckpt_sha256="c" * 64,
                resolved_inference_only_pipeline=[{"type": "Normalize", "scale": 1.5}],
                carla_binary_and_renderer_flags={"binary": "CarlaUE4", "flags": ["-RenderOffScreen"]},
                sensor_protocol="B2D-N", route_xml_sha256="d" * 64, route_order_manifest=["1", "2"],
                seeds=dict(traffic_manager_seed=1, model_seed=2, weather_seed=3),
                scorer_version="v6", max_infra_retries=1, outcome_embargo_policy="until lock")


def _sha(value):
    content = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_registration_pins_pipeline_and_protocol_canonically():
    args = _registration()
    reg = ev.build_prospective_registration(**args)
    assert reg["protocol"] == "bench2drive-v6-prospective/1"
    assert list(reg["primary_arms"]) == ["VAD", "VAD_V6_emg", "VAD_V6_full", "VAD_V5_full"]
    assert len(reg["primary_contrasts"]) == 3
    assert reg["statistical_procedure"]
    assert reg["resolved_inference_only_pipeline_sha256"] == _sha(args["resolved_inference_only_pipeline"])
    digest = reg["manifest_sha256"]
    assert digest == _sha({k: v for k, v in reg.items() if k != "manifest_sha256"})
    args["resolved_inference_only_pipeline"] = [dict(scale=1.5, type="Normalize")]
    assert ev.build_prospective_registration(**args)["manifest_sha256"] == digest
    args["seeds"]["weather_seed"] += 1
    assert ev.build_prospective_registration(**args)["manifest_sha256"] != digest
    del args["seeds"]["model_seed"]
    with pytest.raises(ValueError):
        ev.build_prospective_registration(**args)


def test_acquisition_checks_route_seed_renderer_shard_and_order():
    base, full = [[_attempt(arm, rid) for rid in ("1", "2")] for arm in ("VAD", "VAD_V6_full")]

    def compare(other):
        return ev.check_comparable_acquisition({"VAD": base, "VAD_V6_full": other})

    assert compare(full)["comparable"]
    for changed in (full[:1], full[::-1], [full[0], dict(full[1], seed=99)],
                    [dict(full[0], renderer_digest="f" * 64), full[1]],
                    [dict(full[0], shard=1), full[1]]):
        report = compare(changed)
        assert not report["comparable"] and report["issues"]


def test_bootstrap_resamples_whole_unequal_families_and_preserves_route_weights():
    diffs = {"1": 5., "2": 7., "3": -3.}
    families = {"1": "A", "2": "A", "3": "B"}
    result = ev.paired_cluster_bootstrap(diffs, families, B=128, seed=419)
    assert result == ev.paired_cluster_bootstrap(dict(reversed(list(diffs.items()))), families,
                                                  B=128, seed=419)
    assert result["n_clusters"] == 2 and result["estimate"] == 3.
    assert list(result["ci95"]) == [-3., 6.]
    # Only drawing B twice gives a nonpositive mean.
    rng = random.Random(419)
    draws = [(rng.choice("AB"), rng.choice("AB")) for _ in range(128)]
    p = (1 + draws.count(("B", "B"))) / 129
    assert result["p_one_sided"] == pytest.approx(p)
    assert result["p_two_sided"] == pytest.approx(2 * p)
    assert ev.paired_cluster_bootstrap(diffs, B=32)["n_clusters"] == 3
    with pytest.raises(ValueError):
        ev.paired_cluster_bootstrap(diffs, {"1": "A"}, B=32)


def test_holm_handles_ranking_monotonicity_and_clipping():
    assert ev.holm_adjust({"a": .03, "b": .01, "c": .04}) == pytest.approx(
        {"a": .06, "b": .03, "c": .06})
    assert ev.holm_adjust({"a": .9, "b": .004, "c": .6}) == pytest.approx(
        {"a": 1., "b": .012, "c": 1.})


def test_paired_contrast_orientation_holm_iut_and_town_loo():
    def arm(values):
        return {str(i): dict(DS=ds, SR=1, RC=100., IP=1., scenario_types=["Crossing"],
                             town="Town01" if i < 3 else "Town02")
                for i, ds in enumerate(values, 1)}

    arms = dict(VAD=arm([5, 10, 30]), VAD_V6_emg=arm([6, 13, 28]), VAD_V6_full=arm([9, 10, 36]))
    report = ev.paired_evaluation(arms, B=128)
    expected = {"Delta_1": (10 / 3, 6, 2), "Delta_2": (8 / 3, 8, 0), "Delta_3": (2 / 3, -2, 2)}
    stats = {name: report["contrasts"][name]["DS"] for name in expected}
    raw = {name: result["p_one_sided"] for name, result in stats.items()}
    assert report["iut_p"]["DS"] == max(raw.values())
    assert {name: result["p_holm"] for name, result in stats.items()} == ev.holm_adjust(raw)
    for name, (estimate, a, b) in expected.items():
        assert stats[name]["estimate"] == pytest.approx(estimate)
        loo = report["town_loo"][name]["DS"]
        assert loo["by_town"] == {"Town01": a, "Town02": b}
        assert (loo["min"], loo["max"]) == (min(a, b), max(a, b))
    del arms["VAD"]["1"]
    with pytest.raises(ValueError):
        ev.paired_evaluation(arms, B=32)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _campaign(root, base="VAD"):
    xml = root / "routes.xml"
    xml.write_text('<routes><route id="1" town="Town01"><scenarios><scenario type="Crossing"/>'
                   '</scenarios></route><route id="2" town="Town02"/></routes>', encoding="utf-8")
    attempts = []
    arms = [base, base + "_V6_emg", base + "_V6_full", base + "_V6_viscap", base + "_V6_geom"]
    if base == "VAD":
        arms.append("VAD_V5_full")
    for index, arm in enumerate(arms):
        records = []
        for rid in ("1", "2"):
            name = f"RouteScenario_{rid}_rep0_Town0{rid}_ParkingExit_0101"
            failed = rid == "2"
            status = "Failed - TickRuntime" if failed else "Perfect"
            record = dict(route_id=f"RouteScenario_{rid}_rep0", status=status, save_name=name,
                          scores=dict(score_composed=index + (0 if failed else 80),
                                      score_route=50 if failed else 100, score_penalty=.5 if failed else 1.),
                          infractions=({k: ["event"] for k in ev.INFRACTIONS.values()} if failed
                                       else {"min_speed_infractions": ["80%"]}))
            records.append(record)
            trace = dict(_trace(), arm_name=arm, save_name=name)
            trace["steps"][0].update(shield_status="VERIFIED_PULSE", trigger_activate=True)
            trace["steps"][1]["plan_ms"] = 10 if failed else 6
            if failed:
                trace["summary"]["trigger_reached"] = False
            if arm == "VAD_V5_full":
                trace["schema"] = "hc-ipc/1"
                for tick in trace["steps"]:
                    for field in ("u_verified", "u_issued", "u_feedback", "opportunity_chain"):
                        del tick[field]
                del trace["summary"]["opportunity_chain"]
            _write(root / "telemetry" / arm / (name + "_telemetry.json"), trace)
            attempts.append(_attempt(arm, rid, terminal_status=status, result_digest=_sha(record),
                                     telemetry_digest=_sha(trace),
                                     failure_class="driving_failure" if failed else "none"))
        _write(root / "results" / arm / "shard.json",
               {"entry_status": "Finished", "_checkpoint": {"progress": [2, 2], "records": records}})
    return xml, attempts


@pytest.mark.parametrize("base", ["B0", "VAD"])
def test_complete_campaign_is_paired_and_scored_without_filtering_setup_failures(tmp_path, base):
    xml, attempts = _campaign(tmp_path, base)
    result = ev.summarize_campaign(tmp_path, xml, {"families": {"A": ["1", "2"]}},
                                   attempt_records=attempts, log_texts_by_route={base: {"1": "Removing scenario"}},
                                   B=12)
    assert result["attempt_selection_verified"] and result["attempt_ledger"]["acquisition"]["comparable"]
    arm = result["arms"][base]
    assert (arm["DS"], arm["SR"], arm["RC"], arm["IP"]) == (40., .5, 75., .75)
    assert arm["infractions"] == dict.fromkeys(("ped", "veh", "lay", "rl", "stp", "blk", "tmo", "dev"), 1)
    assert (arm["total_steps"], arm["override_rate"], arm["pulse_steps"], arm["preventive_steps"]) == (4, .5, 2, 2)
    assert (arm["mean_plan_ms"], arm["p95_plan_ms"]) == (5., 10.)
    assert arm["opportunity_chain"] == dict.fromkeys(ev.STAGES, 2)
    assert result["scenario_audit"]["by_arm"][base]["scenario_removed_on_setup_failure"] == 1
    assert result["scenario_audit"]["by_arm"][base]["trigger_unknown"] == 1
    assert result["per_scenario_type"]["Crossing"]["arms"][base]["DS"] == 80
    assert result["per_scenario_type"]["ParkingExit"]["arms"][base]["DS"] == 0
    contrasts = result["contrasts"]
    assert contrasts["Delta_1"]["DS"]["n_clusters"] == 1
    assert contrasts["Delta_1"]["DS"]["estimate"] == 2.
    assert contrasts["V6_full - V6_viscap"]["DS"]["estimate"] == -1.
    assert contrasts["V6_full - V6_geom"]["DS"]["estimate"] == -2.
    if base == "VAD":
        assert contrasts["V6_full - V5"]["DS"]["estimate"] == -3.
        assert result["arms"]["VAD_V5_full"]["opportunity_chain"] is None


def test_attempt_selection_binds_both_files_and_checks_unscored_ticks(tmp_path):
    xml, attempts = _campaign(tmp_path)
    crash = _attempt(terminal_status="CARLA Signal 11", failure_class="infra_crash")
    attempts[0].update(attempt_ordinal=2, attempt_uid="recovery")
    attempts.insert(0, crash)
    trace = dict(_trace(), save_name="RouteScenario_1_rep0_crash", arm_name="VAD")
    path = _write(tmp_path / "telemetry" / "VAD" / "RouteScenario_1_rep0_crash_telemetry.json", trace)
    crash["telemetry_digest"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = ev.summarize_campaign(tmp_path, xml, attempt_records=attempts, B=12)
    assert result["attempt_ledger"]["recovered"] == ["recovery"]
    assert result["arms"]["VAD"]["unscored_telemetry"] == [trace["save_name"]]
    assert result["arms"]["VAD"]["total_steps"] == 4
    for key in ("result_digest", "telemetry_digest"):
        tampered = [dict(r, **{key: "0" * 64}) if r["attempt_uid"] == "recovery" else r for r in attempts]
        with pytest.raises(ValueError):
            ev.summarize_campaign(tmp_path, xml, attempt_records=tampered, B=12)
    del trace["steps"][1]["feedback_ok"]
    _write(path, trace)
    with pytest.raises(ValueError, match="feedback_ok"):
        ev.summarize_campaign(tmp_path, xml, B=12)


def test_zero_tick_trace_allowed_only_for_a_documented_crash(tmp_path):
    xml, attempts = _campaign(tmp_path)
    trace = dict(schema="hc-ipc/2", arm_name="VAD", save_name="RouteScenario_1_rep0_empty",
                 steps=[], summary=dict(total_steps=0, override_steps=0,
                                        opportunity_chain=dict.fromkeys(ev.STAGES, 0)))
    with pytest.raises(ValueError):
        ev.validate_telemetry(trace)
    _write(tmp_path / "telemetry" / "VAD" / (trace["save_name"] + "_telemetry.json"), trace)
    archive = _write(tmp_path / "results" / "VAD" / "crash.json",
                     {"entry_status": "Crashed", "_checkpoint": {"records": []}})
    attempts[0].update(attempt_ordinal=2, attempt_uid="recovered")
    attempts.insert(0, _attempt(terminal_status="RPC timeout", failure_class="infra_crash",
                                result_digest=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                telemetry_digest=_sha(trace)))
    report = ev.summarize_campaign(tmp_path, xml, attempt_records=attempts, B=8)
    assert report["arms"]["VAD"]["total_steps"] == 4
    assert report["attempt_ledger"]["recovered"] == ["recovered"]


def test_cli_reports_and_aliases(tmp_path):
    xml, attempts = _campaign(tmp_path, "B0")
    ledger = tmp_path / "attempts.jsonl"
    ev.write_attempt_ledger(ledger, attempts)
    config = _write(tmp_path / "config.json", _registration())
    families = _write(tmp_path / "families.json", {"1": "A", "2": "B"})

    def run(command, *args):
        output, markdown = tmp_path / (command + ".json"), tmp_path / (command + ".md")
        ev.main([command, *map(str, args), "--json-out", str(output), "--markdown-out", str(markdown)])
        assert markdown.read_text(encoding="utf-8").startswith("# ")
        return json.loads(output.read_text(encoding="utf-8"))

    assert run("build-registration", config) == ev.build_prospective_registration(**_registration())
    assert run("verify-attempts", ledger)["complete"]
    args = ["--campaign-dir", tmp_path, "--route-xml", xml, "--family-map", families, "--B", 12]
    summary = run("summarize", *args, "--attempts", ledger)
    assert run("summarize-campaign", *args, "--attempts", ledger) == summary
    dev = run("evaluate-dev", *args)
    assert not dev["attempt_selection_verified"]
    assert dev["contrasts"] == summary["contrasts"]


def test_b0_emg_frozen_v5_and_clock_ablation_contrasts(tmp_path):
    xml, _ = _campaign(tmp_path, "B0")
    for arm, delta in (("B0_emg", -4.), ("B0_V6_full_fixed_delay", -1.), ("B0_V6_full_shuffled", -2.)):
        records = []
        for idx, rid in enumerate(("1", "2")):
            save = f"RouteScenario_{rid}_rep0"
            if arm == "B0_emg":
                step = dict(step=0, u_base=dict(throttle=1., brake=0., steer=0., gear=0),
                            throttle=1., brake=0., steer=0., overlay_override=False,
                            arbitration_reason="base", plan_ms=3.)
                trace = dict(arm_name=arm, save_name=save, steps=[step],
                             summary=dict(total_steps=1, override_steps=0))
            else:
                trace = dict(_trace(), arm_name=arm, save_name=save)
            _write(tmp_path / "telemetry" / arm / (save + "_telemetry.json"), trace)
            records.append(dict(
                route_id="RouteScenario_" + rid + "_rep0", save_name=save,
                status="Completed" if idx == 0 else "Failed - Agent couldn't be set up" if False else "Completed",
                scores=dict(score_composed=80. + delta if idx == 0 else 40. + delta,
                            score_route=100., score_penalty=1.),
                infractions={}))
        _write(tmp_path / "results" / arm / "shard.json",
               {"entry_status": "Finished", "_checkpoint": {"progress": [2, 2], "records": records}})
    report = ev.summarize_campaign(tmp_path, xml, B=12)
    assert report["arms"]["B0_emg"]["opportunity_chain"] is None
    assert report["contrasts"]["V6_full - B0_emg_v5_frozen"]["right"] == "B0_emg"
    assert "V6_full - V6_full_fixed_delay" in report["contrasts"]
    assert "V6_full - V6_full_shuffled" in report["contrasts"]
