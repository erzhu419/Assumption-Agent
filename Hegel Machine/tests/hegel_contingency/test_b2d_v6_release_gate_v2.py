"""Turn-23 release probes against synthetic, matched /2 campaign evidence."""
from copy import deepcopy
from pathlib import Path
import sys
from types import MappingProxyType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency"))
import b2d_v6_prospective_eval as ev
import b2d_v6_release_gate_v2 as gate


BASE, EMG, FULL = ARMS = ev.TRACK_ARMS["B2D-N"]
REF = dict(throttle=.2, brake=0., steer=0.)
SHADOW = dict(throttle=0., brake=.4, steer=0.)


def _verify_g3(changed=None, same=None, applied=REF, tick_key="first_div_step"):
    scores = {"a": dict(DS=22, SR=0, total_steps=3), "b": dict(DS=100, SR=1, total_steps=3)}
    binding = dict(effective_controller_mode="full_v62")
    common = dict(reference_arm=BASE, mode="full_v62", controller_binding=binding,
                  ref_replay_exact=True, total_reference_steps=3)
    a = dict(common, diverged=True, ticks_checked=2, episode_finalized=False, u_ref=REF, u_shadow=SHADOW)
    a[tick_key] = 1
    b = dict(common, diverged=False, first_div_step=None, ticks_checked=3, episode_finalized=True)
    a.update(changed or {})
    b.update(same or {})
    steps = {r: [dict(u_applied=REF), dict(u_applied=applied), dict(u_applied=REF)] for r in scores}
    return gate.verify_exact_g3_witnesses(
        scores, {"a": a, "b": b}, contrast_name="Full - VAD", expected_mode="full_v62",
        expected_binding=binding, reference_steps_by_route=steps)


@pytest.mark.parametrize("tick_key", ["first_div_step", "first_divergence_tick"])
def test_g3_partial_divergence_and_finalized_complete_replay(tick_key):
    assert _verify_g3(tick_key=tick_key) == dict(
        contrast_name="Full - VAD", expected_mode="full_v62", n=2, D=["a"], U_DS=39., U_SR=.5,
        ds_opportunity_points=78., unsuccessful_reference_routes=1, pilot16_pass=False,
        verified_witnesses=2)
    with pytest.raises(ValueError):
        _verify_g3(applied=SHADOW, tick_key=tick_key)


@pytest.mark.parametrize("changed", [
    dict(mode="full_v62_no_clear", ticks_checked=0, first_div_step=None, u_shadow=REF),
    dict(mode="full_v62_no_clear"), dict(ticks_checked=0), dict(first_div_step=None),
    dict(u_shadow=REF), dict(first_divergence_tick=0), dict(first_div_step=True),
    dict(first_div_step=3, ticks_checked=4), dict(controller_binding={}), dict(total_reference_steps=2),
    dict(u_shadow=dict(SHADOW, steer=float("nan"))), dict(diverged=1), dict(ref_replay_exact=1),
])
def test_g3_turn23_malformed_witness_and_independent_faults(changed):
    with pytest.raises(ValueError):
        _verify_g3(changed)


@pytest.mark.parametrize("same", [dict(episode_finalized=False), dict(episode_finalized=1),
                                  dict(ticks_checked=2), dict(first_div_step=0)])
def test_g3_nondivergence_requires_finalized_replay(same):
    with pytest.raises(ValueError):
        _verify_g3(same=same)


def _hardware(routes, repeats=1):
    return [dict(route_id=rid, repeat_idx=k, arm=arm, attempt_uid=f"{rid}-{arm}-{k}",
                 hostname=("jtl110gpu", "jtl110gpu2")[i % 2], gpu_uuid=f"GPU-{i % 2}",
                 shard_id=i % 2, renderer_digest="4" * 64, seed=419)
            for k in range(repeats) for i, rid in enumerate(routes) for arm in ARMS]


def test_hardware_pairing_within_route_and_repeat():
    routes = ["1", "2"]
    records = _hardware(routes, repeats=2)
    assert gate.verify_hardware_assignment(records, routes, ARMS) == dict(
        verified=True, n_groups=4, hosts=["jtl110gpu", "jtl110gpu2"], gpu_uuids=["GPU-0", "GPU-1"])
    with pytest.raises(ValueError):
        gate.verify_hardware_assignment(records[:-1], routes, ARMS)


@pytest.mark.parametrize("change", [dict(gpu_uuid="GPU-1"), dict(hostname="jtl110gpu2"),
                                    dict(seed=0), dict(shard_id=1), dict(attempt_uid="")])
def test_hardware_mismatch(change):
    records = _hardware(["1"])
    records[-1].update(change)
    with pytest.raises(ValueError):
        gate.verify_hardware_assignment(records, ["1"], ARMS)


def _report(track="B2D-N", full_ds=60):
    # Each family has three routes. Full wins twice, VAD once and EMG never.
    scores = [(50, 1), (46, 0), (full_ds, 2)] if track == "B2D-N" else [(50, 0), (53, 1), (60, 2)]
    families = {str(i): str(i // 3) for i in range(63)}
    arms = {}
    for arm, (ds, wins) in zip(ev.TRACK_ARMS[track], scores):
        rows = {rid: dict(route_id=rid, DS=ds, SR=int(int(rid) % 3 < wins), RC=100, IP=ds / 100,
                          infractions=dict(ped=0, veh=0, lay=0, out=0), progress_failure=0)
                for rid in families}
        arms[arm] = dict(per_route=rows, route_count=len(rows), progress_failure=0,
                         infractions=dict(ped=0, veh=0, lay=0, out=0))
    return dict(arms=arms, family_assignments=families)


def test_two_way_superiority_and_descriptive_emergency_comparison():
    report = _report()
    for scope in (report["arms"][BASE], report["arms"][FULL]):
        scope["infractions"]["lay"] = scope["per_route"]["2"]["infractions"]["lay"] = 1
    result = gate.evaluate_g4_b2dn_two_way(report)
    assert result["G4_pass"] is result["secondary_5ds_5pp_pass"] is True
    assert result["contrasts"]["Delta_3"]["DS"]["estimate"] == -4
    assert result["contrasts"]["Delta_3"]["SR"]["estimate"] < 0
    assert result["emergency_safety_delta"]["lay"] == 1
    secondary = gate.evaluate_g4_b2dn_two_way(_report(full_ds=55), B=64)
    assert secondary["G4_pass"] is False and secondary["secondary_5ds_5pp_pass"] is True


@pytest.mark.parametrize("name,arm", [("Delta_1", BASE), ("Delta_2", EMG)])
@pytest.mark.parametrize("metric", ["DS", "SR"])
def test_geographically_concentrated_gain_has_zero_lower_bound(name, arm, metric):
    report = _report()
    # A third of the routes belong to one winning family. The other family ties.
    families = {rid: str(int(rid) < 21) for rid in report.pop("family_assignments")}
    for rid, row in report["arms"][arm]["per_route"].items():
        full = report["arms"][FULL]["per_route"][rid]
        row[metric] = (30 if metric == "DS" else 0) if int(rid) < 21 else full[metric]
    result = gate.evaluate_g4_b2dn_two_way(report, family_map=families, B=400)
    paired = result["contrasts"][name][metric]
    assert paired["estimate"] == pytest.approx(10 if metric == "DS" else 2 / 9)
    assert paired["ci95_lower_one_sided"] == 0
    assert result["G4_pass"] is result["secondary_5ds_5pp_pass"] is False


@pytest.mark.parametrize("route_fallback", [False, True])
def test_family_bootstrap_cannot_fall_back_to_independent_routes(route_fallback):
    report = _report()
    if route_fallback:
        report.update(sampling_unit="route", family_assignments={rid: rid for rid in report["family_assignments"]})
    else:
        del report["family_assignments"]
    with pytest.raises(ValueError):
        gate.evaluate_g4_b2dn_two_way(report, B=64)


@pytest.mark.parametrize("field", ["ped", "veh", "lay", "out", "progress_failure",
                                   "feedback_failures", "unmapped_contract_steps"])
def test_nonregression_and_integrity_are_binding(field):
    report = _report()
    full = report["arms"][FULL]
    for scope in (full, full["per_route"]["2"]):
        target = scope["infractions"] if field in scope["infractions"] else scope
        target[field] = 1
    result = gate.evaluate_g4_b2dn_two_way(report, B=64)
    assert result["G4_pass"] is result["secondary_5ds_5pp_pass"] is False


@pytest.mark.parametrize("source", ["route_length", "km_driven", "explicit"])
def test_vehicle_rate_regression_even_when_collision_counts_tie(source):
    report = _report()
    distance = {BASE: 1., EMG: 1., FULL: .75}
    for arm, summary in report["arms"].items():
        summary["infractions"]["veh"] = summary["per_route"]["2"]["infractions"]["veh"] = 1
        if source == "route_length":
            for row in summary["per_route"].values():
                row.update(route_length=1000 / 63, RC=100 * distance[arm])
    if source == "km_driven":
        report["distance_normalized_infractions"] = {arm: dict(km_driven=km) for arm, km in distance.items()}
    result = gate.evaluate_g4_b2dn_two_way(
        report, B=64, distance_km_by_arm=distance if source == "explicit" else None)
    assert result["G4_pass"] is False


def _release(track="B2D-N", *, mode="full_v62", full_ds=60, dispatch=True):
    parent = ev.build_prospective_registration_v2(
        controller_commit="a" * 40, adapter_commit="b" * 40, scorer_commit="c" * 40,
        dependency_pins={"numpy": "1.24.4"}, max_infra_retries=1, B=64,
        seeds=dict(traffic_manager_seed=419, model_seed=0, weather_seed=2, analysis_seed=419),
        endpoints_and_thresholds={"gate": "G4"}, outcome_embargo_policy="until release")
    base, emg, full = ev.TRACK_ARMS[track]
    binding = dict(effective_controller_mode="full_v62", separate_physical_clock=True,
                   controller_config_digest="1" * 64, timing_model_digest="2" * 64,
                   candidate_bank_digest="3" * 64)
    emergency = dict(binding, effective_controller_mode="emg", separate_physical_clock=False)
    pins = dict(renderer_digest="4" * 64,
                effective_controller_binding=dict(binding, controller_commit=parent["controller_commit"],
                                                  primary_arm_id=full),
                controller_bindings_by_arm={base: None, emg: emergency, full: binding})
    if track == "B2D-N":
        pins.update(vad_ckpt_sha256="5" * 64, perception_adapter_version="vad",
                    resolved_inference_only_pipeline=[{"type": "Normalize"}])

    def child(stage, families, predecessor=None):
        key = "arm" if track == "B2D-N" else "arm_name"
        configs = {arm: {key: arm, "telemetry_dir": stage} for arm in (base, emg, full)}
        configs[emg]["effective_controller_mode"] = "emg"
        configs[full]["effective_controller_mode"] = mode
        return ev.build_prospective_registration_v2(
            parent_manifest=parent, track=track, stage=stage, predecessor_receipt_digest=predecessor,
            route_order_manifest=list(families), family_map_sha256=ev.canonical_digest(families),
            route_xml_sha256="6" * 64, arm_configs=configs, runtime_pins=pins,
            schedule={"shards": 2}, carla_binary_and_renderer_flags={"binary": "CarlaUE4"})

    report = _report(track, full_ds)
    families = report["family_assignments"]
    lock = child("lockbox_63", families)
    rows = {arm: s["per_route"] for arm, s in report["arms"].items()}
    report.update(ev.paired_evaluation(rows, families, B=64, extended=True))
    report.update(protocol=ev.PROTOCOL_V2, prospective_authorized=True, attempt_selection_verified=True,
                  preflight_receipt=dict(ev._preflight(lock, lock["route_xml_sha256"], families, families)),
                  scenario_audit=dict(by_arm={arm: dict(routes=len(rows[arm])) for arm in rows}),
                  attempt_ledger=dict(complete=True, acquisition=dict(comparable=True),
                                      reconciliation=dict(dispatch_verified=dispatch)))
    digest = ev.canonical_digest(report)
    official = child("official_220", {str(i): str(i) for i in range(220)}, digest)
    return parent, lock, report, dict(lockbox_receipt_digest=digest, G4_pass=True), official


@pytest.mark.parametrize("track", ["B2D-N", "B2D-S"])
def test_authorize_bound_children_with_stage_specific_telemetry(track):
    args = _release(track)
    observed = args[1]["runtime_pins"]["controller_bindings_by_arm"]
    records = _hardware(args[1]["route_order_manifest"]) if track == "B2D-N" else None
    receipt = gate.authorize_official_220_v2(
        *args, observed_bindings_by_arm=observed, hardware_records=records)
    assert isinstance(receipt, MappingProxyType) and receipt["authorized"] is True
    assert receipt["protocol"] == "b2d-v6-release-gate/2"
    if track == "B2D-N":
        assert receipt["g4_policy"] == "g4-b2dn-two-way-superiority/1"
    body = dict(receipt)
    assert body.pop("receipt_sha256") == ev.canonical_digest(body)


@pytest.mark.parametrize("fault", ["checkpoint_changed", "mode_changed", "shadow_modes", "predecessor"])
def test_changed_official_semantics_despite_valid_manifest(fault):
    args = _release()
    official = args[-1]
    if fault == "checkpoint_changed":
        official["runtime_pins"]["vad_ckpt_sha256"] = "7" * 64
    elif fault == "mode_changed":
        official["arm_configs"][FULL]["effective_controller_mode"] = "emg"
    elif fault == "shadow_modes":
        official["arm_configs"][BASE]["shadow_modes"] = ["emg"]
    else:
        official["predecessor_receipt_digest"] = "8" * 64
    del official["manifest_sha256"]
    official["manifest_sha256"] = ev.canonical_digest(official)
    ev._read_registration_v2(official)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v2(*args)


@pytest.mark.parametrize("changes", [dict(mode="emg"), dict(dispatch=False), dict(full_ds=55)])
def test_passing_receipt_cannot_override_binding_dispatch_or_primary_gate(changes):
    args = _release(**changes)
    with pytest.raises(ValueError):
        gate.authorize_official_220_v2(*args)


def test_authorization_requires_matching_observed_bindings_and_hardware():
    args = _release()
    observed = deepcopy(args[1]["runtime_pins"]["controller_bindings_by_arm"])
    del observed[BASE]  # A declared null still requires observed baseline telemetry.
    with pytest.raises(ValueError):
        gate.authorize_official_220_v2(*args, observed_bindings_by_arm=observed)
    observed[BASE] = None
    observed[EMG]["timing_model_digest"] = "9" * 64
    with pytest.raises(ValueError):
        gate.authorize_official_220_v2(*args, observed_bindings_by_arm=observed)
    records = _hardware(args[1]["route_order_manifest"])
    records[-1]["gpu_uuid"] = "wrong"
    with pytest.raises(ValueError):
        gate.authorize_official_220_v2(*args, hardware_records=records)
