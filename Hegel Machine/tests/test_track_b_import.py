"""Turn 17 offline engineering evidence. All negative cases use detached copies."""

import json
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256

import pytest

from hegel_machine.track_b import p0_closure, simulator
from hegel_machine.track_b.power_sim import select_p1_design
from hegel_machine.track_b.simulator import (
    EngineeringPlanningImport, LightTunnel, load_engineering_planning_import, pilot_from_calibration,
)

CHILD = p0_closure.PILOT_DIR / p0_closure.CHILD_DIR / "pilot_calibration.json"
pytestmark = pytest.mark.skipif(not CHILD.is_file(), reason="Sealed C3-v5 evidence is unavailable")


def test_reconstruct_engineering_benchmarks_and_all_grid_points():
    data = json.loads(CHILD.read_bytes())
    result = load_engineering_planning_import(CHILD, verify_local_custody=False)
    assert isinstance(result, EngineeringPlanningImport)
    assert result.calibration_sha256 == p0_closure.CALIBRATION_SHA256
    assert result.session_id == p0_closure.SESSION_ID
    assert (result.validated_requests, result.validated_frames, result.operations) == (3, 51, 339)
    assert result.trace_durations == tuple(t["timestamps"][-1] - t["timestamps"][0] for t in data["L4A"]["routine"])
    assert result.mean_travel_deg == 56.3203125
    assert result.motion_s_per_deg == .009853960278754433
    assert (result.s_0, result.gamma_star, result.s_base, result.tau_one_sided, result.tau_two_sided,
            result.delta_ell_phys, result.delta_ell_observed, result.K_star_phys, result.K_star_movement
            ) == pytest.approx((.7117970963126936, 1.4048947448370854, .1568189740506568,
                                .8439178155022091, 1.563023772501765, .2729307021394084,
                                .2764989310480681, 4.344017344988377, 5.291263417571583),
                               rel=1e-11, abs=1e-11)
    assert result.aligned_within_scales == pytest.approx((.004627641794485221, .005793925004710733), rel=1e-11)
    assert len(result.preview_entries) == result.n_grid_entries_checked == 192
    curves = data["L4A"]["lambda_preview"]["curves"]
    checked = set()
    for point in result.preview_entries:
        curve = curves[point.primitive][point.benefit]
        if point.trace_index is not None:
            curve = curve["per_trace"][point.trace_index]
        row = curve["grid"][point.K - 1]
        assert point.predicted_A_16 == pytest.approx(row["predicted_A_16"], rel=1e-11, abs=1e-11)
        assert point.Lambda == pytest.approx(row["Lambda"], rel=1e-11, abs=1e-11)
        assert point.status == row["status"]
        checked.add((point.primitive, point.benefit, point.trace_index, point.K))
    assert len(checked) == 192


def test_missing_measurements_and_nonqualification_survive_import(monkeypatch):
    monkeypatch.setattr(simulator, "calibrate_pilot", lambda *a: pytest.fail("Synthetic fallback"))
    data = json.loads(CHILD.read_bytes())
    result = load_engineering_planning_import(CHILD, verify_local_custody=False)
    assert result.imputed_scenario_labels == ()
    assert result.engineering_data_eligible and result.calibration_status == "engineering_only"
    assert (result.status, result.acquisition_status, result.l4a_status) == ("interrupted", "partial", "incomplete")
    assert result.washout_s is result.qualified_reference is result.evaluator_overhead_s is None
    assert result.reset_design == "pending_review"
    assert not any((result.l2_ready, result.c3_v3_entry_check_passed, result.paired_timing_acquired,
                    result.paired_feedback_pricing_available, result.l4_full_complete,
                    result.production_eligible, result.qualified_for_p1))
    assert "L4" not in asdict(result)
    with pytest.raises(FrozenInstanceError):
        result.production_eligible = True
    with pytest.raises(ValueError, match="init=False"):
        replace(result, qualified_for_p1=True)
    with pytest.raises(ValueError, match="production"):
        LightTunnel(result, 1, 2)
    assert select_p1_design(result)["qualified_for_p1"] is False
    for source in (data, result, asdict(result)):
        with pytest.raises(ValueError):
            pilot_from_calibration(source, 23)


def test_custody_modes_and_exact_calibration_bytes(tmp_path):
    original = CHILD.read_bytes()
    local = load_engineering_planning_import(CHILD)
    mirrors = (p0_closure.ARCHIVE_DIR, p0_closure.C3_V5_ARCHIVE_DIR)
    expected = "full_local_custody_verified" if all(d.is_dir() for d in mirrors) else "summary_bytes_only"
    assert local.custody_verification_mode == expected
    summary = load_engineering_planning_import(CHILD, verify_local_custody=False)
    assert summary.custody_verification_mode == "summary_bytes_only"
    assert replace(local, custody_verification_mode="summary_bytes_only") == summary
    assert load_engineering_planning_import(CHILD, archive_dir=tmp_path / "absent") == summary
    detached = tmp_path / CHILD.name
    detached.write_bytes(original)
    assert load_engineering_planning_import(detached) == summary
    detached.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_engineering_planning_import(detached)
    assert original == CHILD.read_bytes()


@pytest.mark.parametrize("case", (
    "duplicate", "reordered", "substituted", "clock", "nonfinite", "overlap", "failed_command",
    "readback", "operations", "charge", "parent", "certificate", "washout", "promotion", "paired",
    "reference", "duration", "primitive", "trial", "grid", "s_base", "benefit", "scope", "ineligible",
))
def test_semantic_replay_checks_independent_of_file_pin(case, monkeypatch, tmp_path):
    data = json.loads(CHILD.read_bytes())
    l4a = data["L4A"]
    routines = l4a["routine"]
    subs = data["blocks"]["L4A"]["attempts"][0]["submissions"]
    preview = l4a["lambda_preview"]
    if case == "duplicate":
        routines[1] = routines[0]
    elif case == "reordered":
        routines.reverse()
    elif case == "substituted":
        routines[0]["services"] = routines[1]["services"]
    elif case in ("clock", "nonfinite", "overlap"):
        first = {"clock": routines[1]["timestamps"][1], "nonfinite": float("inf"),
                 "overlap": routines[0]["timestamps"][-1]}[case]
        routines[1]["timestamps"][0] = subs[1]["timestamps"][0] = first
    elif case == "failed_command":
        l4a["batch_checks"][0]["command"]["passed"] = False
    elif case == "readback":
        l4a["batch_checks"][0]["readback"]["max_abs_pol_1_error_deg"] = 1.
    elif case == "operations":
        subs[1]["operations"] -= 1
    elif case == "charge":
        l4a["billing"]["charge"] += 1
    elif case == "parent":
        data["provenance_inherited"]["c3_v4_parent_session_id"] = "wrong"
    elif case == "certificate":
        data["transfer_certificate_sha256"] = "0" * 64
    elif case == "washout":
        l4a["washout_s"] = 0.
    elif case == "promotion":
        data["qualified_for_p1"] = True
    elif case == "paired":
        data["paired_timing_acquired"] = True
    elif case == "reference":
        data["L2"]["qualified_reference"] = "ir_3_branch_aware"
    elif case == "duration":
        routines[0]["duration_s"] += 1e-8
    elif case == "primitive":
        data["L3"]["diagnostic_seconds"]["one_sided"] += 1e-8
    elif case == "trial":
        data["L3"]["trials"][1] = data["L3"]["trials"][0]
    elif case == "grid":
        preview["curves"]["two_sided"]["delta_ell_observed"]["per_trace"][2]["grid"][11]["Lambda"] += 1e-8
    elif case == "s_base":
        preview["service_time_consistency"]["s_base"] += 1e-8
    elif case == "benefit":
        preview["delta_ell_observed"] += 1e-8
    elif case == "scope":
        data["L3"]["authorized_illumination"] = "G255"
    elif case == "ineligible":
        l4a["engineering_data_eligible"] = False
    # Even with a matching outer digest, the numerical and custody fields must agree.
    path = tmp_path / CHILD.name
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    monkeypatch.setattr(p0_closure, "CALIBRATION_SHA256", sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        load_engineering_planning_import(path, verify_local_custody=False)
