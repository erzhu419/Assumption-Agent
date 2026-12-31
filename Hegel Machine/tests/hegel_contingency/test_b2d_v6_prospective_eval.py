"""Synthetic, simulator-free checks for the prospective Bench2Drive evaluator."""
from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
import random
import sys

import pytest

from hegel_contingency.canonical import canonical_digest as agent_config_digest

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


def _arm_config(arm):
    if arm.startswith("VAD"):
        return dict(arm=arm, perception_score_threshold=.35)
    return dict(arm_name=arm)


def _campaign(root, base="VAD", arms=None, route_count=2):
    xml = root / "routes.xml"
    other_routes = ''.join(f'<route id="{i}" town="Town{i:02d}"/>' for i in range(2, route_count + 1))
    xml.write_text('<routes><route id="1" town="Town01"><scenarios><scenario type="Crossing"/>'
                   f'</scenarios></route>{other_routes}</routes>', encoding="utf-8")
    attempts = []
    if arms is None:
        arms = [base, base + "_V6_emg", base + "_V6_full", base + "_V6_viscap", base + "_V6_geom"]
        if base == "VAD":
            arms.append("VAD_V5_full")
    for index, arm in enumerate(arms):
        records = []
        for i in range(1, route_count + 1):
            rid = str(i)
            name = f"RouteScenario_{rid}_rep0_Town0{rid}_ParkingExit_0101"
            failed = rid == "2"
            status = "Failed - TickRuntime" if failed else "Perfect"
            record = dict(route_id=f"RouteScenario_{rid}_rep0", status=status, save_name=name,
                          scores=dict(score_composed=index + (0 if failed else 80),
                                      score_route=50 if failed else 100, score_penalty=.5 if failed else 1.),
                          infractions=({k: ["event"] for k in ev.INFRACTIONS.values()} if failed
                                       else {"min_speed_infractions": ["80%"]}))
            records.append(record)
            trace = dict(_trace(), arm_name=arm, save_name=name, config_digest=agent_config_digest(_arm_config(arm)))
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
               {"entry_status": "Finished", "_checkpoint": {"progress": [route_count] * 2, "records": records}})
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


def _parent_pins():
    return dict(controller_commit="a" * 40, adapter_commit="b" * 40, scorer_commit="c" * 40,
                dependency_pins={"numpy": "1.24.4"}, max_infra_retries=1,
                seeds=dict(traffic_manager_seed=419, model_seed=0, weather_seed=2, analysis_seed=419),
                endpoints_and_thresholds={"DS": 0, "SR": 0}, outcome_embargo_policy="until lock",
                B=16, seed=419)


def _child_pins(xml, families, track="B2D-S", stage="lockbox_63", secondary=(), bridge=()):
    runtime = dict(renderer_digest="a" * 64)
    if track == "B2D-N":
        runtime.update(perception_adapter_version="vad-1", vad_ckpt_sha256="d" * 64,
                       resolved_inference_only_pipeline=[{"type": "Normalize"}])
    arms = ev.TRACK_ARMS[track] + secondary + bridge
    return dict(track=track, stage=stage, parent_manifest=ev.build_prospective_registration_v2(**_parent_pins()),
                predecessor_receipt_digest="e" * 64 if stage == "official_220" else None,
                route_xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(), family_map_sha256=_sha(families),
                route_order_manifest=["1", "2"], schedule={"shard": 0},
                carla_binary_and_renderer_flags={"binary": "CarlaUE4", "flags": ["-RenderOffScreen"]},
                runtime_pins=runtime, arm_configs={arm: _arm_config(arm) for arm in arms},
                secondary_arms=secondary, descriptive_bridge_arms=bridge)


def _resign(manifest, **updates):
    body = dict(manifest, **updates)
    del body["manifest_sha256"]
    return dict(body, manifest_sha256=_sha(body))


@pytest.mark.parametrize("track,stage,secondary,bridge", [
    ("B2D-S", "lockbox_63", ("B0_V6_geom",), ()),
    ("B2D-N", "official_220", (), ("VAD_V5_full",)),
])
def test_v2_preflight_and_registered_reports(tmp_path, track, stage, secondary, bridge):
    primary = ev.TRACK_ARMS[track]
    xml, attempts = _campaign(tmp_path, arms=primary + secondary + bridge)
    families = {"route_to_family": {"1": "A", "2": "B"}}
    pins = _child_pins(xml, families, track, stage, secondary, bridge)
    dispatch = [_dispatch(a) for a in attempts]
    predecessor = None
    if stage == "official_220":
        lockbox = ev.build_prospective_registration_v2(**dict(pins, stage="lockbox_63",
                                                              predecessor_receipt_digest=None))
        predecessor = ev.summarize_campaign(tmp_path, xml, families, attempt_records=attempts, B=16,
                                             registration_manifest=lockbox, dispatch_records=dispatch)
        pins["predecessor_receipt_digest"] = _sha(predecessor)
    manifest = ev.build_prospective_registration_v2(**pins)
    assert manifest["protocol"] == ev.PROTOCOL_V2
    assert manifest["primary_arms"] == list(primary)
    assert manifest["parent_digest"] == pins["parent_manifest"]["manifest_sha256"]
    explicit = dict(pins, **_parent_pins(), parent_digest=manifest["parent_digest"])
    del explicit["parent_manifest"]
    assert ev.build_prospective_registration_v2(**explicit) == manifest
    assert manifest["analysis"] == dict(B=16, seed=419, two_way_iut=["Delta_1", "Delta_2"],
                                        three_way_iut=["Delta_1", "Delta_2", "Delta_3"])
    assert _resign(manifest) == manifest
    path = _write(tmp_path / "families.json", families)
    receipt = ev.preflight_prospective_campaign(manifest, xml, path, predecessor_receipt=predecessor)
    assert receipt["manifest_sha256"] == manifest["manifest_sha256"]
    assert receipt["receipt_sha256"] == _sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    with pytest.raises(TypeError):
        receipt["stage"] = "other"
    path.write_text(json.dumps(families, indent=4), encoding="utf-8")
    assert ev.preflight_prospective_campaign(manifest, xml, path, predecessor_receipt=predecessor) == receipt
    result = ev.summarize_campaign(tmp_path, xml, families, attempt_records=attempts, B=16,
                                   registration_manifest=manifest, dispatch_records=dispatch,
                                   predecessor_receipt=predecessor)
    assert result["prospective_authorized"] and result["attempt_selection_verified"]
    assert result["attempt_ledger"]["reconciliation"]["dispatch_verified"] is True
    assert result["preflight_receipt"] == receipt
    assert result["sampling_unit"] == "family" and result["protocol"] == ev.PROTOCOL_V2
    assert result["two_way_iut_p"] and "wlt" in result["contrasts"]["Delta_1"]["DS"]
    assert result["arms"][primary[0]]["opportunity_funnel_nested"] == dict.fromkeys(ev.FUNNEL_STAGES, 2)
    assert result["arms"][primary[0]]["tick_runtime"] == result["arms"][primary[0]]["progress_failure"] == 1
    assert result["arms"][primary[0]]["infractions"]["out"] == 0

    ledger = tmp_path / "attempts.jsonl"
    ev.write_attempt_ledger(ledger, attempts)
    output = tmp_path / "result.json"
    args = ["summarize", "--campaign-dir", str(tmp_path), "--route-xml", str(xml),
            "--attempts", str(ledger), "--family-map", str(path), "--B", "16", "--json-out", str(output)]
    dispatch_path = tmp_path / "dispatch.jsonl"
    dispatch_path.write_text("".join(json.dumps(row) + "\n" for row in dispatch), encoding="utf-8")
    registered = ["--registration-manifest", str(_write(tmp_path / "registration.json", manifest)),
                  "--dispatch-records", str(dispatch_path)]
    if predecessor is not None:
        registered += ["--predecessor-receipt", str(_write(tmp_path / "lockbox.json", predecessor))]
    ev.main(args + registered)
    assert json.loads(output.read_bytes()) == result
    ev.main(args + ["--extended"])
    dev = json.loads(output.read_bytes())
    assert not dev["prospective_authorized"] and dev["contrasts"] == result["contrasts"]


def test_v2_invalid_or_inconsistent_pins_never_authorize(tmp_path):
    xml, _ = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-N"])
    families = {"1": "A", "2": "B"}
    pins = _child_pins(xml, families, "B2D-N", "official_220")
    for change in (dict(predecessor_receipt_digest=None), dict(parent_digest="f" * 64),
                   dict(stage="dev"), dict(track="B2D-X"), dict(analysis={"B": 5}),
                   dict(primary_arms=["VAD", "VAD_V6_full"]), dict(secondary_arms=["VAD_V6_geom"]),
                   dict(arm_configs={}), dict(controller_commit="d" * 40), dict(schedule=[]),
                   dict(route_order_manifest=["1", "1"]), dict(runtime_pins={"renderer_digest": "a" * 64})):
        with pytest.raises(ValueError):
            ev.build_prospective_registration_v2(**dict(pins, **change))
    manifest = ev.build_prospective_registration_v2(**pins)
    path = _write(tmp_path / "families.json", families)
    for invalid in (pins["parent_manifest"], ev.build_prospective_registration(**_registration()),
                    dict(manifest, controller_commit="9" * 40),
                    _resign(manifest, controller_commit="9" * 40),
                    _resign(manifest, parent_digest="9" * 64),
                    _resign(manifest, primary_arms=["VAD", "VAD_V6_full"]),
                    _resign(manifest, analysis=dict(manifest["analysis"], seed=33)),
                    _resign(manifest, route_xml_sha256="1" * 64),
                    _resign(manifest, family_map_sha256="1" * 64)):
        with pytest.raises(ValueError):
            ev.preflight_prospective_campaign(invalid, xml, path)


def test_v2_binding_is_mandatory_even_if_all_arms_share_the_same_wrong_pins(tmp_path):
    xml, attempts = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-S"])
    families = {"1": "A", "2": "B"}
    manifest = ev.build_prospective_registration_v2(**_child_pins(xml, families))
    args = dict(attempt_records=attempts, registration_manifest=manifest, B=16, family_map=families,
                dispatch_records=[_dispatch(a) for a in attempts])
    mismatched = [dict(attempts[0], seed=0)] + attempts[1:]
    for change in (dict(attempt_records=None), dict(attempt_records=attempts[:-1]),
                   dict(attempt_records=mismatched), dict(family_map=None), dict(family_map={"1": "B", "2": "A"}),
                   dict(attempt_records=[dict(a, seed=1) for a in attempts]),
                   dict(attempt_records=[dict(a, shard=1) for a in attempts]),
                   dict(attempt_records=[dict(a, renderer_digest="b" * 64) for a in attempts]),
                   dict(attempt_records=[dict(a, attempt_ordinal=0) for a in attempts]),
                   dict(seed=0), dict(B=12), dict(max_infra_retries=2),
                   dict(registration_manifest=dict(manifest, stage="official_220")),
                   dict(registration_manifest=_resign(manifest, route_xml_sha256="0" * 64)),
                   dict(registration_manifest=_resign(manifest, route_order_manifest=["2", "1"]))):
        with pytest.raises(ValueError):
            ev.summarize_campaign(tmp_path, xml, **dict(args, **change))
    dev = ev.summarize_campaign(tmp_path, xml, attempt_records=mismatched, B=16)
    assert dev["attempt_selection_verified"] and not dev["attempt_ledger"]["acquisition"]["comparable"]
    assert not dev["prospective_authorized"] and dev["sampling_unit"] == "route"
    assert not ev.summarize_campaign(tmp_path, xml, families, attempt_records=attempts, B=16)["prospective_authorized"]


def test_renderer_digest_defaults_to_canonical_binary_and_flags(tmp_path):
    xml, attempts = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-S"])
    families = {"1": "A", "2": "B"}
    pins = _child_pins(xml, families)
    pins["runtime_pins"] = {"carla_version": "0.9.15"}
    manifest = ev.build_prospective_registration_v2(**pins)
    args = dict(registration_manifest=manifest, attempt_records=attempts, B=16,
                dispatch_records=[_dispatch(a) for a in attempts])
    with pytest.raises(ValueError, match="renderer_digest"):
        ev.summarize_campaign(tmp_path, xml, families, **args)
    for row in attempts:
        row["renderer_digest"] = _sha(pins["carla_binary_and_renderer_flags"])
    assert ev.summarize_campaign(tmp_path, xml, families, **args)["prospective_authorized"]


@pytest.mark.parametrize("observed", [("B0", "B0_V6_full"), ev.TRACK_ARMS["B2D-S"] + ("B0_V6_viscap",)])
def test_registered_missing_emg_or_unregistered_extra_arm_rejected(tmp_path, observed):
    xml, attempts = _campaign(tmp_path, arms=observed)
    families = {"1": "A", "2": "B"}
    manifest = ev.build_prospective_registration_v2(**_child_pins(xml, families))
    with pytest.raises(ValueError, match="registered arms"):
        ev.summarize_campaign(tmp_path, xml, families, attempt_records=attempts,
                              registration_manifest=manifest, B=16, dispatch_records=[_dispatch(a) for a in attempts])
    dev = ev.summarize_campaign(tmp_path, xml, attempt_records=attempts, B=16)
    assert not dev["prospective_authorized"]


def test_contact_crash_never_replaced_even_if_retry_arrives_first():
    crash = _attempt(terminal_status="RPC timeout", failure_class="infra_crash", first_contact_frame=10)
    audit = ev.validate_attempt_ledger([crash])
    assert not audit["complete"] and audit["contact_crashes"] == [crash["attempt_uid"]]
    for rows in ([crash, _attempt(ordinal=2)], [_attempt(ordinal=2), crash]):
        with pytest.raises(ValueError, match="contact-bearing infra_crash cannot be silently replaced by retry"):
            ev.validate_attempt_ledger(rows)
    assert ev.validate_attempt_ledger([_attempt(ordinal=0)])["complete"]
    with pytest.raises(ValueError, match="one-indexed"):
        ev.validate_attempt_ledger([_attempt(ordinal=0)], strict_one_indexed=True)


def _dispatch(attempt):
    return {key: attempt[key] for key in ("attempt_uid", "arm", "route_id")}


@pytest.mark.parametrize("explicit", [False, True])
def test_registered_vad_threshold_binds_every_scored_route(tmp_path, explicit):
    xml, attempts = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-N"])
    families = {"1": "A", "2": "B"}
    pins = _child_pins(xml, families, "B2D-N")
    config = pins["arm_configs"]["VAD"]
    assert config["perception_score_threshold"] == .35
    if explicit:
        pins["arm_configs"]["VAD"] = dict(config_digest=agent_config_digest(config))
    manifest = ev.build_prospective_registration_v2(**pins)
    args = dict(registration_manifest=_write(tmp_path / "registration.json", manifest), B=16,
                attempt_records=attempts, dispatch_records=[_dispatch(a) for a in attempts])
    assert ev.summarize_campaign(tmp_path, xml, families, **args)["prospective_authorized"]

    # Rebind the ledger to the actual replay so the configuration check alone
    # catches the differing threshold, a missing digest or mixed encodings.
    attempt = next(a for a in attempts if a["arm"] == "VAD" and a["route_id"] == "2")
    path, = (tmp_path / "telemetry" / "VAD").glob("RouteScenario_2_*_telemetry.json")
    trace = json.loads(path.read_bytes())
    for digest in (agent_config_digest(dict(config, perception_score_threshold=.70)), None, _sha(config)):
        trace["config_digest"] = digest
        _write(path, trace)
        attempt["telemetry_digest"] = _sha(trace)
        with pytest.raises(ValueError, match="registered arm config_digest mismatch on VAD/2"):
            ev.summarize_campaign(tmp_path, xml, families, **args)


def test_registered_campaign_requires_verified_dispatch_records(tmp_path):
    xml, attempts = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-S"])
    families = {"1": "A", "2": "B"}
    manifest = ev.build_prospective_registration_v2(**_child_pins(xml, families))
    with pytest.raises(ValueError, match="prospective /2 authorization requires verified dispatch_records"):
        ev.summarize_campaign(tmp_path, xml, families, attempt_records=attempts, B=16,
                              registration_manifest=manifest)


def test_official_preflight_requires_completed_authorized_lockbox_evaluation(tmp_path):
    xml, attempts = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-S"])
    families = {"1": "A", "2": "B"}
    family_path = _write(tmp_path / "families.json", families)
    pins = _child_pins(xml, families)
    lockbox = ev.build_prospective_registration_v2(**dict(pins, predecessor_receipt_digest="e" * 64))
    preflight = dict(ev.preflight_prospective_campaign(lockbox, xml, family_path))
    args = dict(attempt_records=attempts, B=16, dispatch_records=[_dispatch(a) for a in attempts])
    completed = ev.summarize_campaign(tmp_path, xml, families, registration_manifest=lockbox, **args)

    def official(receipt):
        return ev.build_prospective_registration_v2(**dict(pins, stage="official_220",
                                                           predecessor_receipt_digest=_sha(receipt)))

    for invalid in (preflight, dict(completed, prospective_authorized=False),
                    dict(completed, preflight_receipt=dict(preflight, stage="official_220"))):
        with pytest.raises(ValueError, match="predecessor_receipt"):
            ev.preflight_prospective_campaign(official(invalid), xml, family_path, invalid)
    manifest = official(completed)
    with pytest.raises(ValueError, match="predecessor_receipt"):
        ev.preflight_prospective_campaign(manifest, xml, family_path)
    with pytest.raises(ValueError, match="predecessor_receipt"):
        ev.summarize_campaign(tmp_path, xml, families, registration_manifest=manifest, **args)
    with pytest.raises(ValueError, match="predecessor_receipt_digest mismatch"):
        ev.preflight_prospective_campaign(manifest, xml, family_path, dict(completed, extra=True))
    path = _write(tmp_path / "completed.json", completed)
    assert ev.preflight_prospective_campaign(manifest, xml, family_path, path)["stage"] == "official_220"


def test_dispatch_reconciliation_is_bidirectional_and_crash_tombstones_are_typed(tmp_path):
    crash = _attempt(terminal_status="RPC timeout", failure_class="infra_crash", telemetry_digest=None)
    rows = [crash, _attempt(ordinal=2)]
    dispatch = [_dispatch(r) for r in rows]
    tombstone = dict(dispatch[0], schema="hc-tombstone/1")
    result = ev.validate_dispatch_reconciliation(dispatch, rows, [tombstone])
    assert result["dispatch_verified"] and result["tombstones"] == [crash["attempt_uid"]]
    assert ev.validate_attempt_ledger(rows, dispatch_records=dispatch, tombstones=[tombstone])["complete"]
    path = tmp_path / "attempts.jsonl"
    ev.write_attempt_ledger(path, rows, dispatch_records=dispatch, tombstones=[tombstone])
    assert ev.read_attempt_ledger(path)[0].telemetry_digest is None
    for invalid in (dispatch[:1], dispatch + [_dispatch(_attempt(rid="2"))], dispatch + dispatch[:1],
                    [dict(dispatch[0], arm="B0"), dispatch[1]], [dispatch[0], dict(dispatch[1], route_id="2")]):
        with pytest.raises(ValueError):
            ev.validate_dispatch_reconciliation(invalid, rows, [tombstone])
    for invalid in (None, [tombstone] * 2, [dict(tombstone, schema="hc-tombstone/0")],
                    [dict(tombstone, route_id="2")], [dict(tombstone, **dispatch[1])],
                    [dict(tombstone, attempt_uid="unknown")]):
        with pytest.raises(ValueError):
            ev.validate_attempt_ledger(rows, dispatch_records=dispatch, tombstones=invalid)
    with pytest.raises(ValueError, match="tombstone"):
        ev.validate_attempt_ledger(rows)
    with pytest.raises(ValueError):
        ev.validate_attempt_ledger([_attempt(telemetry_digest=None)])


def test_registered_crash_digest_alone_cannot_replace_missing_sidecar(tmp_path):
    xml, rows = _campaign(tmp_path, arms=ev.TRACK_ARMS["B2D-S"])
    families = {"1": "A", "2": "B"}
    manifest = ev.build_prospective_registration_v2(**_child_pins(xml, families))
    crash = _attempt(arm="B0", terminal_status="RPC timeout", failure_class="infra_crash")
    rows[0].update(attempt_ordinal=2, attempt_uid="recovered")
    rows.insert(0, crash)
    args = dict(registration_manifest=manifest, attempt_records=rows, B=16,
                dispatch_records=[_dispatch(r) for r in rows])
    with pytest.raises(ValueError, match="missing crash telemetry or tombstone"):
        ev.summarize_campaign(tmp_path, xml, families, **args)
    args["tombstones"] = [dict(_dispatch(crash), schema="hc-tombstone/1")]
    assert ev.summarize_campaign(tmp_path, xml, families, **args)["prospective_authorized"]


@pytest.mark.parametrize("record,log", [
    (dict(scenario_removed_on_setup_failure=True, trigger_reached=True), ""),
    (dict(scenario_removed_on_setup_failure=True, telemetry={"scenario_constructed": True}), ""),
    (dict(trigger_reached=True), "Removing scenario"),
])
def test_setup_failure_cannot_coexist_with_trigger_or_explicit_construction(record, log):
    with pytest.raises(ValueError, match="contradictory scenario evidence: setup failure with construction/trigger"):
        ev._scenario_flags(record, log)


def _event(instance, kind, frame, reason=None):
    return dict(arm="B0", route_id="1", attempt_uid="B0-1-1", instance_id=instance, event_type=kind,
                frame=frame, terminal_reason=reason)


def test_scenario_instances_are_independent_and_ordered():
    start = ev.ScenarioEvent(**_event("A", "REQUESTED", 10))
    with pytest.raises(FrozenInstanceError):
        start.frame = 12
    events = [start, _event("B", "REQUESTED", 10), _event("A", "CONSTRUCTED", 11),
              _event("B", "SETUP_FAILED", 11, "spawn blocked"), _event("A", "TRIGGER_REACHED", 13),
              _event("A", "FINISHED", 15, "complete")]
    instances = ev.validate_scenario_events(events)
    assert [(r["instance_id"], r["terminal_event"]) for r in instances] == [
        ("A", "FINISHED"), ("B", "SETUP_FAILED")]
    before = [start, events[2], _event("A", "ROUTE_ENDED_BEFORE_TRIGGER", 15)]
    assert ev.validate_scenario_events(before)[0]["terminal_event"] == "ROUTE_ENDED_BEFORE_TRIGGER"
    for invalid in ([start], [start, start], events[1:], [start, _event("A", "SETUP_FAILED", 9)],
                    events + [_event("B", "TRIGGER_REACHED", 16)], [start, _event("A", "UNKNOWN", 10)],
                    [start, _event("A", "TRIGGER_REACHED", 11)], [start, _event("A", "FINISHED", 10)]):
        with pytest.raises(ValueError):
            ev.validate_scenario_events(invalid)


def test_common_construction_preserves_primary_and_ignores_secondary_removals(tmp_path):
    xml, attempts = _campaign(tmp_path, "B0")
    events = [_event("A", "REQUESTED", 10), _event("A", "SETUP_FAILED", 11)]
    for arm in ev.TRACK_ARMS["B2D-S"]:
        for frame, kind in enumerate(("REQUESTED", "CONSTRUCTED", "ROUTE_ENDED_BEFORE_TRIGGER"), 10):
            events.append(dict(_event("B", kind, frame), arm=arm, route_id="2", attempt_uid=arm + "-2-1"))
    result = ev.summarize_campaign(tmp_path, xml, {"1": "A", "2": "B"}, B=16,
                                   attempt_records=attempts, scenario_events=events,
                                   log_texts_by_route={"B0_V6_geom": {"2": "Removing scenario"}})
    audit = result["scenario_audit"]
    assert audit["instances"][0]["terminal_event"] == "SETUP_FAILED"
    assert audit["by_arm"]["B0"]["scenario_removed_on_setup_failure"] == 1
    assert audit["by_arm"]["B0_V6_geom"]["scenario_removed_on_setup_failure"] == 1
    assert audit["by_arm"]["B0"]["scenario_constructed"] == 1
    assert audit["by_arm"]["B0"]["construction_unknown"] == 0
    rows = {row["route_id"]: row for row in audit["rows"] if row["arm"] == "B0"}
    assert rows["1"]["scenario_removed_on_setup_failure"] and not rows["1"]["scenario_constructed"]
    assert rows["2"]["scenario_constructed"] and not rows["2"]["construction_unknown"]
    assert result["contrasts"]["Delta_1"]["DS"]["n_routes"] == 2
    sensitivity = result["common_constructed_sensitivity"]
    assert sensitivity["common_positively_constructed_routes"] == ["2"]
    assert sensitivity["common_no_setup_removal_routes"] == ["2"]
    assert sensitivity["route_ids"] == ["2"] and sensitivity["excluded_route_ids"] == ["1"]
    assert sensitivity["contrasts"]["Delta_1"]["DS"]["n_routes"] == 1
    assert sensitivity["contrasts"]["Delta_1"]["SR"]["estimate"] == 0
    with pytest.raises(ValueError, match="frame outside"):
        ev.summarize_campaign(tmp_path, xml, B=16, attempt_records=attempts,
                              scenario_events=[events[0], dict(events[1], frame=21)])
    logs = {"B0": {"1": "Removing scenario"}, "B0_V6_emg": {"2": "Removing scenario"}}
    removed = ev.summarize_campaign(tmp_path, xml, B=16, log_texts_by_route=logs)
    assert not removed["common_constructed_sensitivity"]["available"]
    assert removed["arms"]["B0"]["route_count"] == 2


def test_unknown_construction_is_excluded_from_positive_lockbox_sensitivity(tmp_path):
    arms = ev.TRACK_ARMS["B2D-S"]
    xml, attempts = _campaign(tmp_path, arms=arms, route_count=63)
    families = {str(i): "A" for i in range(1, 64)}
    pins = _child_pins(xml, families)
    pins["route_order_manifest"] = list(families)
    report = ev.summarize_campaign(tmp_path, xml, families, B=16, attempt_records=attempts,
                                   registration_manifest=ev.build_prospective_registration_v2(**pins),
                                   dispatch_records=[_dispatch(a) for a in attempts])
    assert all(report["scenario_audit"]["by_arm"][arm]["construction_unknown"] == 63 for arm in arms)
    sensitivity = report["common_constructed_sensitivity"]
    assert sensitivity["common_positively_constructed_route_count"] == 0
    assert sensitivity["common_positively_constructed_routes"] == []
    assert not sensitivity["available"] and not sensitivity["contrasts"]
    assert sensitivity["common_no_setup_removal_route_count"] == 63
    assert sensitivity["common_no_setup_removal_routes"] == sorted(families)
    assert sensitivity["common_no_setup_removal_contrasts"]["Delta_1"]["DS"]["n_routes"] == 63


def test_preventive_steps_require_a_mapped_verified_proposal():
    trace = _trace()
    trace["steps"][0].update(selected_contract_id="impossible", contract_mapped=False)
    trace["summary"].update(preventive_steps=2, unmapped_contract_steps=1)
    with pytest.raises(ValueError, match="unmapped contract selected"):
        ev.validate_telemetry(trace)
    for key in ("issued", "feedback", "proposed", "verified"):
        trace = _trace()
        trace["steps"][1]["opportunity_chain"][key] = False
        trace["summary"]["opportunity_chain"][key] = 0
        with pytest.raises(ValueError):
            ev.validate_telemetry(trace)
    for index, change in ((0, dict(selected_contract_id="fake")), (1, dict(selected_contract_id=None)),
                          (1, dict(contract_mapped=False))):
        trace = _trace()
        trace["steps"][index].update(change)
        with pytest.raises(ValueError):
            ev.validate_telemetry(trace)
    trace = _trace()
    for row in trace["steps"]:
        del row["selected_contract_id"], row["arbitration_reason"]
    assert ev.validate_telemetry(trace)["preventive_steps"] == 1


def test_nested_funnel_counts_joint_prefixes_not_marginal_minima():
    trace = _trace()
    first, second = (r["opportunity_chain"] for r in trace["steps"])
    first["perception_supported"] = True
    second["perception_supported"] = False
    validated = ev.validate_telemetry(trace)
    assert validated["opportunity_chain"] == dict.fromkeys(ev.STAGES, 1)
    nested = validated["opportunity_funnel_nested"]
    assert tuple(nested) == ev.FUNNEL_STAGES
    assert list(nested.values()) == [1] + [0] * 10
    assert "applied_control_changed" not in nested
    assert validated["opportunity_chain"]["applied_control_changed"] == 1


def _score_record(ds=50, rc=75, ip=.8, status="Completed", **events):
    return dict(route_id="1", status=status, infractions=events,
                scores=dict(score_composed=ds, score_route=rc, score_penalty=ip))


@pytest.mark.parametrize("ds,rc,ip", [(101, 200, 1), (0, 101, .5), (50, 49.9, .5), (-1, 0, .5),
                                      (0, -1, 0), (0, 0, 1.1), (10, 30, -.1), (float("nan"), 1, 1)])
def test_impossible_scores_never_reach_evaluation(ds, rc, ip):
    with pytest.raises(ValueError):
        ev._route_scores(_score_record(ds, rc, ip))


def test_score_schema_and_deduplicated_progress_failure():
    assert ev._route_scores(_score_record())["SR"] == 1
    for invalid in (None, [], {"collisions_vehicle": 0}):
        with pytest.raises(ValueError):
            ev._route_scores(dict(_score_record(), infractions=invalid))
    with pytest.raises(ValueError, match="collision"):
        ev._route_scores(_score_record(), strict_schema=True)
    collisions = dict(collisions_vehicle=[], collisions_pedestrian=[], collisions_layout=[])
    clean = ev._route_scores(_score_record(100, 100, 1, **collisions), strict_schema=True)
    assert clean["progress_failure"] == clean["tick_runtime"] == 0 and clean["SR"] == 1
    for key in ("vehicle_blocked", "route_timeout", "route_dev"):
        row = ev._route_scores(_score_record(**{key: ["event"]}))
        assert row["progress_failure"] == 1 and row["tick_runtime"] == 0
    tick = ev._route_scores(_score_record(status="Failed - TickRuntime"))
    assert tick["progress_failure"] == tick["tick_runtime"] == 1
    row = ev._route_scores(_score_record(status="Failed - TickRuntime", vehicle_blocked=["1", "2"],
                                         route_timeout=["1"], route_dev=["1"], outside_route_lanes=["a", "b"]))
    assert row["progress_failure"] == row["tick_runtime"] == 1
    assert row["infractions"]["out"] == 2 and row["SR"] == 0
    metrics = ev.validate_telemetry(_trace())
    pooled = ev._pool([dict(r, **metrics) for r in (row, tick, clean)], [2., 6.] * 3)
    assert pooled["progress_failure"] == pooled["tick_runtime"] == pooled["infractions"]["out"] == 2


def test_extended_paired_statistics_leave_default_replay_schema_intact():
    def arm(values):
        return {str(i): dict(DS=ds, SR=1, RC=100, IP=1, town="T",
                             scenario_types=types) for i, (ds, types) in enumerate(zip(
                                 values, (["A"], ["A", "B"], ["B"], ["C"])), 1)}

    arms = dict(B0=arm([1, 3, 1, 1]), B0_V6_emg=arm([4, 4, 4, 4]), B0_V6_full=arm([5, 2, 3, 1]))
    families = dict(zip("1234", "AABC"))
    default = ev.paired_evaluation(arms, families, B=64)
    assert set(default) == {"contrasts", "iut_p", "town_loo", "per_scenario_type",
                            "statistical_procedure", "sampling_unit", "family_assignments"}
    assert set(default["contrasts"]["Delta_1"]["DS"]) == {
        "estimate", "n_routes", "n_clusters", "ci95", "p_one_sided", "p_two_sided", "p_holm"}
    rich = ev.extended_statistics(arms, families, B=64, seed=419)
    assert rich == ev.paired_evaluation(arms, families, B=64, extended=True)
    stats = rich["contrasts"]["Delta_1"]["DS"]
    assert stats["wlt"] == [2, 1, 1]
    assert stats["nonzero_families"] == 2 and stats["sign_flip_p"] == .25
    assert stats["ci95"][0] <= stats["ci95_lower_one_sided"] <= stats["ci95"][1]
    assert rich["contrasts"]["Delta_1"]["SR"]["sign_flip_p"] is None
    raw = [rich["contrasts"][name]["DS"]["p_one_sided"] for name in ev.PRIMARY_CONTRASTS]
    assert rich["two_way_iut_p"]["DS"] == max(raw[:2])
    assert rich["iut_p"]["DS"] == max(raw)
    loo = rich["scenario_loo"]["Delta_1"]["DS"]
    assert loo["by_scenario_type"] == pytest.approx({"A": 1, "B": 2, "C": 5 / 3})
    assert (loo["min"], loo["max"]) == (1, 2)
    large = ev.paired_cluster_bootstrap({str(i): 1 for i in range(17)}, B=8, extended=True)
    assert large["nonzero_families"] == 17 and large["sign_flip_p"] is None
