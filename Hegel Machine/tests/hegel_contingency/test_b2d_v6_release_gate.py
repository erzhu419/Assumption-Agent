"""Offline checks for the V6 release gate and the Track N reset boundary."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from hegel_contingency.track_n_vad import VadContingencyAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency"))
import b2d_v6_prospective_eval as ev
from b2d_v6_release_gate import authorize_official_220, compute_g3_opportunity_ceilings
import b2d_vad_agent


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def _child(parent, track, predecessor=None):
    arms = ev.TRACK_ARMS[track]
    order = [str(i) for i in range(63 if predecessor is None else 220)]
    xml = '<routes>' + ''.join(f'<route id="{r}" town="Town01"/>' for r in order) + '</routes>'
    families = {r: "family-" + r for r in order}
    binding = dict(primary_arm_id=arms[2], effective_controller_mode="full_sep",
                   separate_physical_clock=True, controller_commit=parent["controller_commit"],
                   controller_config_digest="1" * 64, timing_model_digest="2" * 64,
                   candidate_bank_digest="3" * 64)
    runtime = dict(effective_controller_binding=binding, renderer_digest="4" * 64)
    if track == "B2D-N":
        runtime.update(perception_adapter_version="vad-1", vad_ckpt_sha256="5" * 64,
                       resolved_inference_only_pipeline=[{"type": "Normalize"}])
    child = ev.build_prospective_registration_v2(
        parent_manifest=parent, track=track, stage="lockbox_63" if predecessor is None else "official_220",
        predecessor_receipt_digest=predecessor, runtime_pins=runtime,
        arm_configs={arm: dict(arm=arm) for arm in arms}, route_order_manifest=order,
        route_xml_sha256=sha256(xml.encode()).hexdigest(), family_map_sha256=ev.canonical_digest(families),
        schedule={"shard": 0}, carla_binary_and_renderer_flags={"binary": "CarlaUE4"})
    return child, xml, families


def _campaign(root, track):
    """Run the frozen evaluator on synthetic registered results and one-tick sidecars."""
    parent = ev.build_prospective_registration_v2(
        controller_commit="a" * 40, adapter_commit="b" * 40, scorer_commit="c" * 40,
        dependency_pins={"numpy": "1.24.4"}, max_infra_retries=1, B=8,
        seeds=dict(traffic_manager_seed=419, model_seed=0, weather_seed=2, analysis_seed=419),
        endpoints_and_thresholds={"gate": "G4"}, outcome_embargo_policy="until release")
    child, xml, families = _child(parent, track)
    routes = root / "routes.xml"
    routes.write_text(xml, encoding="utf-8")
    attempts, dispatch = [], []
    controls = dict(throttle=.2, steer=0., brake=0.)
    step = dict(u_base=controls, u_applied=controls, u_verified=controls, u_issued=controls,
                u_feedback=controls, feedback_ok=True, overlay_override=False,
                opportunity_chain=dict.fromkeys(ev.STAGES, False))
    scores = [(40, 0), (41, 1), (43, 2)] if track == "B2D-S" else [(40, 0), (43, 2), (50, 7)]
    for arm, (ds, successes) in zip(child["primary_arms"], scores):
        records = []
        for rid in child["route_order_manifest"]:
            infractions = dict(collisions_pedestrian=[], collisions_vehicle=[], collisions_layout=[])
            if int(rid) >= successes:
                infractions["collisions_vehicle"].append("collision")
            record = dict(route_id=rid, status="Completed", infractions=infractions,
                          scores=dict(score_composed=ds, score_route=100, score_penalty=ds / 100))
            records.append(record)
            trace = dict(schema="hc-ipc/2", route_id=rid, steps=[step],
                         config_digest=ev.canonical_digest(child["arm_configs"][arm]),
                         summary=dict(override_steps=0, opportunity_chain=dict.fromkeys(ev.STAGES, 0)))
            _write(root / "telemetry" / arm / f"{rid}_telemetry.json", trace)
            dispatch.append(dict(arm=arm, route_id=rid, attempt_uid=f"{arm}-{rid}"))
            attempts.append(dict(dispatch[-1], campaign_uid="synthetic", attempt_ordinal=1, shard=0,
                                 seed=419, node="worker", renderer_digest="4" * 64, start_frame=0,
                                 last_frame=0, first_contact_frame=None, terminal_status="Completed",
                                 failure_class="none", result_digest=ev.canonical_digest(record),
                                 telemetry_digest=ev.canonical_digest(trace)))
        _write(root / "results" / arm / "shard.json", {"_checkpoint": {"records": records}})
    report = ev.summarize_campaign(root, routes, families, attempt_records=attempts, B=8,
                                   registration_manifest=child, dispatch_records=dispatch)
    return parent, child, report


@pytest.fixture(scope="module")
def campaigns(tmp_path_factory):
    return {track: _campaign(tmp_path_factory.mktemp(track), track) for track in ev.TRACK_ARMS}


@pytest.fixture
def campaign(campaigns):
    return deepcopy(campaigns["B2D-S"])


def _pin(parent, lockbox, report, verdict=True):
    # Re-pin changed reports so negative tests reach the scientific checks.
    digest = ev.canonical_digest(report)
    gate = dict(lockbox_receipt_digest=digest, G4_pass=verdict)
    official, _, _ = _child(parent, lockbox["track"], digest)
    return parent, lockbox, report, gate, official


def _resign(manifest):
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = ev.canonical_digest(manifest)


@pytest.mark.parametrize("track", ["B2D-S", "B2D-N"])
def test_authorize_registered_campaign_and_json_roundtrip(campaigns, tmp_path, track):
    args = _pin(*campaigns[track])
    parent, lockbox, report, gate, official = args
    receipt = authorize_official_220(*args)
    assert isinstance(receipt, MappingProxyType)
    assert receipt["authorized"] is receipt["recomputed_g4"] is True
    assert receipt["track"] == track and receipt["stage"] == "official_220"
    assert receipt["parent_digest"] == parent["manifest_sha256"]
    assert receipt["lockbox_manifest_sha256"] == lockbox["manifest_sha256"]
    assert receipt["official_manifest_sha256"] == official["manifest_sha256"]
    assert receipt["lockbox_receipt_digest"] == ev.canonical_digest(report)
    assert receipt["g4_gate_receipt_digest"] == ev.canonical_digest(gate)
    binding = lockbox["runtime_pins"]["effective_controller_binding"]
    assert receipt["effective_controller_binding_digest"] == ev.canonical_digest(binding)
    assert all(receipt[key] == value for key, value in binding.items())
    body = dict(receipt)
    assert body.pop("receipt_sha256") == ev.canonical_digest(body)
    with pytest.raises(TypeError):
        receipt["authorized"] = False
    paths = [_write(tmp_path / f"{i}.json", value) for i, value in enumerate(args)]
    assert authorize_official_220(*paths) == receipt


def test_turn22_empty_arms_failed_g4_probe(campaign):
    parent, lockbox, report = campaign
    probe = dict(prospective_authorized=True, preflight_receipt=report["preflight_receipt"],
                 arms={}, G4_pass=False)
    args = _pin(parent, lockbox, probe, verdict=False)
    ev._verify_lockbox_evaluation(args[-1], probe)  # Frozen preflight accepts this predecessor.
    with pytest.raises(ValueError, match="arms"):
        authorize_official_220(*args)


def test_missing_or_ambiguous_receipt_path(campaign, tmp_path):
    parent, child, report, gate, official = _pin(*campaign)
    path = tmp_path / "gate.json"
    with pytest.raises(ValueError, match="release input"):
        authorize_official_220(parent, child, report, path, official)
    path.write_text('{"G4_pass":false,' + json.dumps(gate)[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        authorize_official_220(parent, child, report, str(path), official)


@pytest.mark.parametrize("flag", [False, 1, None])
def test_failed_or_non_boolean_g4_cannot_release_passing_lockbox(campaign, flag):
    with pytest.raises(ValueError, match="G4_pass"):
        authorize_official_220(*_pin(*campaign, verdict=flag))


@pytest.mark.parametrize("track", ["B2D-S", "B2D-N"])
@pytest.mark.parametrize("delta,metric", [(d, m) for d in ev.PRIMARY_CONTRASTS for m in ("DS", "SR")])
def test_recompute_every_g4_threshold_even_with_passing_receipts(campaigns, track, delta, metric):
    parent, child, report = deepcopy(campaigns[track])
    _, emg, full = child["primary_arms"]
    # Set only the targeted contrast below its minimum and leave G4_pass true.
    if metric == "DS":
        required = 3 if track == "B2D-S" else 10
        minimum = 1 if track == "B2D-S" else 3
        changes = {"Delta_1": (full, 40 + required - .01), "Delta_2": (emg, 40 + required - minimum + .01),
                   "Delta_3": (emg, 40 + minimum - .01)}
        arm, value = changes[delta]
        for row in report["arms"][arm]["per_route"].values():
            row["DS"] = value
    else:
        required = 2 if track == "B2D-S" else 7
        minimum = 1 if track == "B2D-S" else 2
        changes = {"Delta_1": (full, required - 1), "Delta_2": (emg, required - minimum + 1),
                   "Delta_3": (emg, minimum - 1)}
        arm, successes = changes[delta]
        for rid, row in report["arms"][arm]["per_route"].items():
            row["SR"] = int(int(rid) < successes)
    per_arm = {key: arm["per_route"] for key, arm in report["arms"].items()}
    report["arms"][arm][metric] = math.fsum(r[metric] for r in per_arm[arm].values()) / len(per_arm[arm])
    report["contrasts"] = ev.paired_evaluation(per_arm, B=8)["contrasts"]
    with pytest.raises(ValueError, match=f"G4 {delta} {metric}"):
        authorize_official_220(*_pin(parent, child, report))


@pytest.mark.parametrize("fault", ["estimate", "arm mismatch", "route evidence"])
def test_paired_scores_must_support_reported_gains(campaign, fault):
    report = campaign[2]
    contrast = report["contrasts"]["Delta_2"]
    if fault == "estimate":
        contrast["DS"]["estimate"] = 20.
    elif fault == "arm mismatch":
        contrast["left"], contrast["right"] = contrast["right"], contrast["left"]
    else:
        report["arms"][contrast["left"]]["DS"] = 10.
    with pytest.raises(ValueError, match=fault):
        authorize_official_220(*_pin(*campaign))


@pytest.mark.parametrize("metric", ["progress_failure", "ped"])
@pytest.mark.parametrize("level", ["aggregate", "route", "both"])
def test_g4_non_regression(campaign, metric, level):
    _, child, report = campaign
    full = report["arms"][child["primary_arms"][2]]
    for scope, row in (("aggregate", full), ("route", full["per_route"]["1"])):
        if level in (scope, "both"):
            target = row["infractions"] if metric == "ped" else row
            target[metric] = 1
    with pytest.raises(ValueError, match=metric):
        authorize_official_220(*_pin(*campaign))


@pytest.mark.parametrize("field", ["effective_controller_binding", "separate_physical_clock",
                                   "effective_controller_mode", "controller_commit", "primary_arm_id",
                                   "controller_config_digest", "candidate_bank_digest", "timing_model_digest"])
def test_incomplete_binding_on_both_children(campaign, field):
    args = _pin(*campaign)
    for child in (args[1], args[-1]):
        runtime = child["runtime_pins"]
        target = runtime if field == "effective_controller_binding" else runtime["effective_controller_binding"]
        del target[field]
        _resign(child)
    with pytest.raises(ValueError, match=field):
        authorize_official_220(*args)


@pytest.mark.parametrize("field,value", [("effective_controller_mode", "full"),
                                         ("separate_physical_clock", 1), ("timing_model_digest", "f" * 64)])
def test_different_effective_controller_binding(campaign, field, value):
    args = _pin(*campaign)
    official = args[-1]
    official["runtime_pins"]["effective_controller_binding"][field] = value
    _resign(official)
    with pytest.raises(ValueError, match="effective_controller_binding"):
        authorize_official_220(*args)


@pytest.mark.parametrize("fault", ["parent_digest", "track", "stage", "predecessor_receipt_digest",
                                   "manifest_sha256", "lockbox_receipt_digest"])
def test_independent_digest_and_registration_links(campaign, fault):
    parent, child, report = campaign
    if fault == "manifest_sha256":
        report["preflight_receipt"]["manifest_sha256"] = "0" * 64
    _, _, _, gate, official = _pin(*campaign)
    if fault == "parent_digest":
        parent["scorer_commit"] = "e" * 40
        _resign(parent)
    elif fault == "track":
        official, _, _ = _child(parent, "B2D-N", ev.canonical_digest(report))
    elif fault == "stage":
        official = child
    elif fault == "predecessor_receipt_digest":
        official[fault] = "0" * 64
        _resign(official)
    elif fault == "lockbox_receipt_digest":
        gate[fault] = "0" * 64
    with pytest.raises(ValueError, match=fault if fault != "stage" else "official_220"):
        authorize_official_220(parent, child, report, gate, official)


@pytest.mark.parametrize("path", [
    "prospective_authorized", "attempt_selection_verified", "attempt_ledger.complete",
    "attempt_ledger.acquisition.comparable", "attempt_ledger.reconciliation.dispatch_verified",
])
def test_ledger_must_be_verified(campaign, path):
    row = campaign[2]
    *keys, flag = path.split(".")
    for key in keys:
        row = row[key]
    row[flag] = False
    with pytest.raises(ValueError, match=flag):
        authorize_official_220(*_pin(*campaign))


@pytest.mark.parametrize("fault", ["empty", "missing_arm", "route_count", "route_keys", "scenario",
                                   "EVAL-03", "eval03_violations", "feedback_failures", "unmapped_contract_steps"])
def test_registered_route_and_audit_coverage(campaign, fault):
    _, child, report = campaign
    emg = child["primary_arms"][1]
    arm = report["arms"][emg]
    if fault == "empty":
        report["arms"].clear()
    elif fault == "missing_arm":
        del report["arms"][emg]
    elif fault == "route_count":
        arm["route_count"] -= 1
    elif fault == "route_keys":
        arm["per_route"]["unknown"] = arm["per_route"].pop("0")
    elif fault == "scenario":
        del report["scenario_audit"]["by_arm"][emg]
    elif fault == "EVAL-03":
        arm[fault] = dict(unresolved=1)
    elif fault == "eval03_violations":
        report[fault] = 1
    elif fault == "feedback_failures":
        arm[fault] = 1
    else:
        arm["per_route"]["1"][fault] = 1
    with pytest.raises(ValueError, match="arms|coverage|scenario_audit|EVAL-03"):
        authorize_official_220(*_pin(*campaign))


def test_missing_registered_secondary_arm(campaign):
    _, child, report = campaign
    child["secondary_arms"].append("B0_V6_geom")
    child["arm_configs"]["B0_V6_geom"] = dict(arm="B0_V6_geom")
    _resign(child)
    preflight = report["preflight_receipt"]
    preflight["manifest_sha256"] = child["manifest_sha256"]
    del preflight["receipt_sha256"]
    preflight["receipt_sha256"] = ev.canonical_digest(preflight)
    with pytest.raises(ValueError, match="arms"):
        authorize_official_220(*_pin(*campaign))


def _full_vad_witness(**fields):
    return dict(reference_arm="VAD", mode="full", ref_replay_exact=True, **fields)


def test_g3_full_vad_exact_pilot16_ceilings():
    reference = {str(i): dict(DS=0, SR=0) for i in range(16)}
    reference.update({"0": dict(DS=20, SR=0), "1": dict(DS=25, SR=0), "2": dict(DS=95, SR=1)})
    witnesses = {r: _full_vad_witness(diverged=False) for r in reference}
    witnesses["0"] = _full_vad_witness(first_divergence_tick=0)
    witnesses["1"].update(diverged=True, first_divergence_tick=10)
    witnesses["2"]["diverged"] = True
    result = compute_g3_opportunity_ceilings(reference, witnesses, contrast_name="Full - VAD")
    assert result == dict(contrast_name="Full - VAD", n=16, D=["0", "1", "2"], U_DS=10., U_SR=.125,
                          ds_opportunity_points=160., unsuccessful_reference_routes=2, pilot16_pass=True)
    # Both the points and the unsuccessful route count are necessary.
    reference["1"]["DS"] = 25.01
    assert not compute_g3_opportunity_ceilings(reference, witnesses, contrast_name="Full - VAD")["pilot16_pass"]
    reference["1"] = dict(DS=25, SR=1)
    assert not compute_g3_opportunity_ceilings(reference, witnesses, contrast_name="Full - VAD")["pilot16_pass"]


def test_g3_resolved_no_divergence_has_zero_ceiling():
    result = compute_g3_opportunity_ceilings(
        {"r": dict(DS=0, SR=0)}, {"r": _full_vad_witness(first_divergence_tick=None)},
        contrast_name="Full - VAD")
    assert result["D"] == [] and result["U_DS"] == result["U_SR"] == 0.
    assert result["pilot16_pass"] is False


@pytest.mark.parametrize("contrast,arm,mode", [
    ("Full - EMG", "VAD_V6_emg", "full_sep"), ("EMG - VAD", "VAD", "emg"),
])
@pytest.mark.parametrize("ds,sr,passed", [(52, 0, True), (52.01, 0, False), (52, 1, False)])
def test_g3_other_pilot16_thresholds(contrast, arm, mode, ds, sr, passed):
    reference = {str(i): dict(DS=ds, SR=sr) for i in range(16)}
    witnesses = {r: dict(reference_arm=arm, mode=mode, ref_replay_exact=True, diverged=(r == "0"))
                 for r in reference}
    result = compute_g3_opportunity_ceilings(reference, witnesses, contrast_name=contrast)
    assert result["D"] == ["0"] and result["pilot16_pass"] is passed
    assert result["U_DS"] == (100 - ds) / 16 and result["U_SR"] == (1 - sr) / 16


@pytest.mark.parametrize("steps,coverage,error", [
    ({}, dict(episode_finalized=False), "episode_finalized"),
    ({}, dict(total_reference_steps=10, ticks_checked=9), "ticks_checked"),
    (dict(total_steps=10), dict(ticks_checked=9), "ticks_checked"),
    (dict(total_steps=10), dict(total_reference_steps=9, ticks_checked=9), "ticks_checked"),
    (dict(total_steps=0), dict(ticks_checked=0), "ticks_checked"),
    (dict(total_steps=10), {}, "ticks_checked"),
])
def test_g3_rejects_incomplete_no_divergence(steps, coverage, error):
    reference = {"r": dict(DS=0, SR=0, **steps)}
    witness = _full_vad_witness(diverged=False, **coverage)
    with pytest.raises(ValueError, match=error):
        compute_g3_opportunity_ceilings(reference, {"r": witness}, contrast_name="Full - VAD")


def test_g3_partial_replay_suffices_only_after_divergence():
    reference = {"same": dict(DS=0, SR=0, total_steps=10), "diff": dict(DS=10, SR=0, total_steps=10)}
    witnesses = {
        "same": _full_vad_witness(diverged=False, episode_finalized=True, total_reference_steps=10,
                                  ticks_checked=10),
        "diff": _full_vad_witness(diverged=True, episode_finalized=False, total_reference_steps=4,
                                  ticks_checked=2),
    }
    result = compute_g3_opportunity_ceilings(reference, witnesses, contrast_name=" full-VaD ")
    assert result["contrast_name"] == "Full - VAD" and result["D"] == ["diff"]


@pytest.mark.parametrize("contrast,arm,mode", [
    ("EMG - VAD", "VAD", "full"),
    (" emg-vad ", "VAD", "full_v62"),
    ("EMG - VAD", "VAD_V6_emg", "emg"),
    ("Full - VAD", "VAD", "emg"),
    ("Full - VAD", "VAD_V6_emg", "full_sep"),
    ("Full - EMG", "VAD", "full"),
    ("Full - EMG", "VAD_V6_emg", "emg"),
    ("Full - VAD", None, None),
])
@pytest.mark.parametrize("diverged", [False, True])
def test_g3_rejects_wrong_witness_for_contrast(contrast, arm, mode, diverged):
    witness = dict(ref_replay_exact=True, diverged=diverged, reference_arm=arm, mode=mode)
    with pytest.raises(ValueError, match="reference_arm or mode mismatch"):
        compute_g3_opportunity_ceilings({"r": dict(DS=0, SR=0)}, {"r": witness}, contrast_name=contrast)


@pytest.mark.parametrize("witness", [
    None, dict(ref_replay_exact=False, diverged=True), dict(ref_replay_exact=1, diverged=False),
    dict(ref_replay_exact=True), dict(ref_replay_exact=True, diverged=None),
    dict(ref_replay_exact=True, resolved=False, diverged=False),
    dict(ref_replay_exact=True, diverged=False, first_divergence_tick=0),
])
def test_g3_cannot_classify_an_unresolved_route(witness):
    reference = {"a": dict(DS=0, SR=0), "b": dict(DS=100, SR=1)}
    witnesses = {"a": _full_vad_witness(diverged=True)}
    if witness is not None:
        witnesses["b"] = dict(witness, reference_arm="VAD", mode="full")
    with pytest.raises(ValueError, match="witness|replay"):
        compute_g3_opportunity_ceilings(reference, witnesses, contrast_name="Full - VAD")


@pytest.mark.parametrize("ds,sr", [(math.nan, 0), (0, True), (101, 0), (50, .5)])
def test_g3_invalid_reference_score_even_without_divergence(ds, sr):
    with pytest.raises(ValueError, match="DS|SR"):
        compute_g3_opportunity_ceilings({"r": dict(DS=ds, SR=sr)},
                                        {"r": dict(ref_replay_exact=True, diverged=False,
                                                   reference_arm="VAD_V6_emg", mode="full_v62")},
                                        contrast_name="Full - EMG")


def _mercator(lat, lon):
    # Equatorial RoutePlanner coordinates in can_bus order (east, north, up).
    radius = 6378137.
    return np.array([lon * math.pi * radius / 180.,
                     radius * math.log(math.tan((lat + 90.) * math.pi / 360.)), 0.])


def _vad_tick(adapter, can_bus, frame):
    # Deterministic model stand-in at the trajectory/PID boundary. Exercise both
    # throttle and braking, with steering dependent on the post-delta input.
    steps = np.tile([can_bus[0] - .2, 3.], (6, 6, 1)).astype(np.float32)
    obs = dict(timestamp_ns=frame * 50_000_000, command_near=4, SPEED=can_bus[7],
               local_command_xy=[4., 12.], ego_fut_preds=steps)
    issued = adapter.propose(obs)
    receipt = adapter.apply_feedback(issued)
    receipt.verify_trace(causal_state=adapter.last_causal_state)
    # The receipt and memory digests encode floats with float.hex(), including
    # signed zero and each PID window's dtypes. Extrema live outside the digest.
    pid = adapter.pidcontroller
    extrema = tuple(float(x).hex() for loop in (pid.turn_controller, pid.speed_controller)
                    for x in (loop._min, loop._max))
    pedals = tuple(value.hex() for value in (issued.throttle, issued.steer, issued.brake))
    return pedals, receipt.trace_digest, adapter.controller_memory_digest, extrema


def test_vad_can_bus_delta_and_disabled_pid_parity_across_episode_reset():
    origin = SimpleNamespace(x=120.5, y=0.)
    first_gps = dict(lat=0., lon=128. * 180. / (math.pi * 6378137.))
    # At lat_ref=0 the locx * lat_ref term in vad_b2d_agent.py:180
    # vanishes, so the upstream solution is exactly the first longitude.
    upstream = (0., first_gps["lon"])
    wrapped = b2d_vad_agent._route_reference(first_gps, origin)
    assert wrapped[0] == upstream[0] == 0.
    offsets = np.array([_mercator(*ref) for ref in (upstream, wrapped)])
    vad = VadContingencyAdapter(mode="base")
    vad_disabled = VadContingencyAdapter(mode="disabled_wrapper")
    initial = vad.controller_memory_digest
    prev_pos = np.zeros((2, 3))
    for tick in range(10):
        episode, frame = divmod(tick, 5)
        if tick in (0, 5):
            prev_bev = None
            for adapter in (vad, vad_disabled):
                adapter.reset(f"episode-{episode}")
                assert adapter.controller_memory_digest == initial

        # A jump at the episode boundary makes stale position reuse observable.
        gps = _mercator(tick * 1e-6, first_gps["lon"] + (10 + 200 * episode + 2.5 * frame) * 1e-6)
        buses = np.zeros((2, 18))
        buses[:, :3] = gps - offsets
        buses[:, 3] = 1.
        buses[:, 7] = 5.5 + .3 * frame
        np.testing.assert_array_equal(buses[1, :3] - buses[0, :3], [origin.x, 0., 0.])

        # VAD.py:309–316 stores absolute positions before mutating either bus.
        absolute = buses[:, :3].copy()
        for can_bus, previous in zip(buses, prev_pos):
            if prev_bev is None:
                can_bus[:3] = 0.
            else:
                can_bus[:3] -= previous
        prev_pos, prev_bev = absolute, True
        if frame:
            assert buses[0, 0] == gps[0] - previous_gps[0] > 0.
        else:
            np.testing.assert_array_equal(buses[0, :3], np.zeros(3))
        previous_gps = gps
        max_abs_diff = np.max(np.abs(buses[0] - buses[1]))
        assert max_abs_diff == 0., tick
        assert _vad_tick(vad, buses[0], frame) == _vad_tick(vad_disabled, buses[1], frame)
        assert len(vad.prev_control_cache) == frame + 1
