"""Offline Turn 17 versioning, cost, calendar and independent-unit checks."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from hegel_machine.track_b import p1_planning as plan, p1_study as study, power_sim as ps
from hegel_machine.track_b.p0_closure import PILOT_DIR, CHILD_DIR
from hegel_machine.track_b.protocol import ALLOWED_BATCH_SIZES, P1_B255 as optics, PROTOCOL_ID, Task
from hegel_machine.track_b.simulator import (
    load_engineering_planning_import, p1_setting, p1_probe_path, p1_loss_interval, pilot_from_calibration,
)
from track_b import run_p1_r58_packing_study as script


@pytest.fixture(scope="module")
def engineering():
    path = PILOT_DIR / CHILD_DIR / "pilot_calibration.json"
    if not path.exists():
        pytest.skip("Requires the sealed C3-v5 summary")
    return load_engineering_planning_import(path)


def test_b255_geometry_and_first_order(engineering):
    m = plan.planning_model(engineering)
    assert optics.illumination == "B255" and optics.nominal_vis == (1, 3) and optics.reduced_vis == (0, 3)
    assert optics.fixed_ir == (2, 3) and optics.frames_per_observation == 1
    assert optics.discard_frames_per_change == optics.extra_settling_wait_ms == 0
    assert round(optics.requested_probe_angle_deg / .1125) == 267
    assert m.probe_angle_deg == 267 * .1125 == 30.0375
    assert (optics.center_deg, m.d_match, m.d_max, optics.continuous_d_match_deg) == (
        -1.9125, 50.7375, 52.65, 50.7288395017782)
    assert (m.one_sided, m.two_sided) == (.8439178155022091, 1.563023772501765)
    assert (engineering.delta_ell_phys, engineering.delta_ell_observed) == (.2729307021394084, .2764989310480681)
    assert (engineering.K_star_phys, engineering.K_star_movement) == (4.344017344988377, 5.291263417571583)
    assert ps.analytical_crossover(m)["K_star"] == pytest.approx(engineering.K_star_phys)
    assert ALLOWED_BATCH_SIZES == (1, 2, 4, 6, 8, 10, 12, 16)
    with pytest.raises(ValueError):
        Task(5)
    assert 5 in plan.DESCRIPTIVE_K
    ctrl = plan.B255Controller("ProbeNow", m, np.eye(4), 17)
    grid = ctrl.action_grid(Task(1))
    assert (grid.min(), grid.max()) == (-37.35, 37.35)
    np.testing.assert_allclose(grid / .1125, np.rint(grid / .1125))


@pytest.mark.parametrize("sign,state", [(1, "A_plus"), (-1, "A_minus")])
def test_common_domain_precedes_hidden_state_and_floor_rule(sign, state):
    with pytest.raises(ValueError, match="common feasible domain"):
        p1_setting(sign * math.nextafter(37.35, 38.), "unobservable")
    wrong = p1_setting(sign * 37.35, state)
    assert wrong.effective_angle_deg == pytest.approx(sign * 88.0875)
    assert wrong.pol_1_deg == pytest.approx(-1.9125 + sign * 88.0875)
    assert p1_setting(0., "B").vis == (0, 3) and wrong.vis == (1, 3)
    start, pos, neg, end = p1_probe_path(-sign * 37.35, state, "two_sided")
    assert start == end and start.effective_angle_deg == pytest.approx(sign * 13.3875)
    assert max(abs(pos.effective_angle_deg), abs(neg.effective_angle_deg)) == pytest.approx(80.775)
    assert all(p.ir == (2, 3) for p in (start, pos, neg, end))
    assert p1_loss_interval(2, 10, .3) == p1_loss_interval(10, 5, .3) == (0., 1.)
    assert p1_loss_interval(3, 6, None) == (0., 1.)
    assert p1_loss_interval(3, 6, .5) == (.5, .5)


@pytest.mark.parametrize("m", plan.PACKING)
def test_balanced_bookings(m):
    for seed in range(20):
        design = plan.P1Design(plan.LOCKED, m)
        sessions = plan.booking_calendar(design, np.random.default_rng(seed))
        assert len(sessions) == 48 // m
        assert all(len(row) == m for row in sessions)
        assert all(sum(p.probe_first for p in col) == len(sessions) // 2 for col in zip(*sessions))
        for s, count in zip(plan.STATES[1:], (12, 12, 24)):
            assert Counter(p.probe_first for row in sessions for p in row if p.state == s) == {
                True: count // 2, False: count // 2}
        for row in sessions:
            counts = Counter(p.state for p in row)
            if m == 2:
                assert counts["B"] == 1
            if m >= 4:
                assert counts == {"A_plus": m // 4, "A_minus": m // 4, "B": m // 2}
        if m >= 4:
            assert len({tuple(p.state for p in row[i:i+4]) for row in sessions for i in range(0, m, 4)}) == 12


def test_adaptive_orders_and_release_boundaries():
    d = plan.P1Design(plan.ADAPTIVE)
    calendar = plan.booking_calendar(d, np.random.default_rng(9))
    assert d.bookings == 96 and plan.ADAPTIVE_REQUESTS == (16, 17, 5, 6)
    assert Counter(s for s, _ in calendar) == {"A_plus": 6, "A_minus": 6, "B": 12}
    assert all(set(Counter(col).values()) == {6} for col in zip(*(order for _, order in calendar)))
    assert set(Counter(pair for _, order in calendar for pair in zip(order, order[1:])).values()) == {6}
    with pytest.raises(ValueError):
        plan.P1Design(plan.ADAPTIVE, 2)
    with pytest.raises(ValueError, match="compression"):
        plan.P1Design(plan.LOCKED, 2, 4)
    compressed = plan.P1Design(plan.LOCKED, 2, 4, prefix_decision_required=False)
    assert compressed.locked_requests() == (2, 2)
    assert compressed.contract["release_boundary"] == plan.P1Design(plan.LOCKED).contract["release_boundary"]
    assert compressed.design_fingerprint("a") != plan.P1Design(plan.LOCKED, 2).design_fingerprint("a")


def test_exact_grid_and_alternative_funding(tmp_path):
    if not script.CSV.exists():
        pytest.skip("Requires the Turn 17 pricing attachment")
    assert plan.verify_packing_csv(script.CSV) == 576
    bad = tmp_path / "bad.csv"
    bad.write_bytes(script.CSV.read_bytes().replace(b"2784", b"2785", 1))
    with pytest.raises(ValueError, match="scenario 1"):
        plan.verify_packing_csv(bad)
    assert plan.fresh_path_cost()["with_520_bridge_incl_reserve"] == 13717
    assert plan.fresh_path_cost((2, 3), 48)["with_520_bridge_incl_reserve"] == 8730
    assert plan.packing_cost(4)["with_400_bridge_incl_reserve"] == 4688
    assert plan.packing_cost(4, risk_model=plan.PAIR_RISK)["with_400_bridge_incl_reserve"] == 5892
    bridge = plan.engineering_bridge()
    assert not bridge["authorized"] and list(bridge["caps"].values()) == [90, 110, 110, 90]
    assert bridge["funded_incl_reserve"] == 471 <= bridge["wallet_reference"] == 484


def _eligible_example(engineering):
    # A separate hypothetical completed contract for the selector, never a mutated child.
    return pilot_from_calibration(dict(
        protocol=PROTOCOL_ID, status="complete", acquisition_status="complete", wallet_reconciled=True,
        calibration_status="qualified", production_eligible=True, paired_k_execution_authorized=True,
        reset_design="within_session", washout_unresolved=False, l4a_status="passed",
        qualified_for_p1=True, l2_ready=True, paired_timing_acquired=True, l4_full_complete=True,
        operating_contract=dict(plan.b255_operating_contract(), reference_qualification_status="qualified",
                                provisional_l3_reference=False,
                                paired_k_execution_authorized=True),
        L0=dict(motion_s_per_deg=engineering.motion_s_per_deg),
        L1=dict(k=optics.k_ext, alpha_hw=optics.alpha_hw, pol_1_center_deg=optics.center_deg,
                d_match_deg=optics.continuous_d_match_deg, imposed_deg=optics.imposed_deg,
                command_bound_deg=optics.command_bound_deg),
        L2=dict(qualified_reference="ir_3_branch_aware", l2_ready=True, authorized_illumination="B255"),
        L3=dict(authorized_illumination="B255", l3_qualified=True, calibration_status="qualified",
                diagnostic_acquisition_status="complete", entry_check_passed=True, b255_entry_passed=True,
                diagnostic_passes_planned=2, diagnostic_passes_acquired=2,
                probe_angle_deg=optics.probe_angle_deg, cheapest_primitive="one_sided",
                diagnostic_seconds=dict(one_sided=engineering.tau_one_sided, two_sided=engineering.tau_two_sided)),
        L4=dict(s_0=engineering.s_0, gamma_star=engineering.gamma_star, washout_s=3., paired_wall_s=18.,
                paired_timing_acquired=True, l4_full_complete=True, reset_design="within_session",
                evaluator_timing=dict(reference="ir_3_branch_aware", simultaneous_ir=True, device_s=0.),
                untested_washouts_s=[6], paired_k_values=[1, 12], paired_trial={
                    str(k): dict(wall_s=9., public_batches=[[1.] * k] * (12 // k), private_reference=[1.] * 12)
                    for k in (1, 12)})), seed=42)


def _selector_evidence(pilot, design, **fields):
    """Synthetic, disjoint streams for the hypothetical eligible calibration."""
    digest = ps.calibration_fingerprint(pilot)
    contract = design.contract
    n = fields.get("replicates", fields.get("power", {}).get("replicates", 1000))
    if type(n) is not int or n < 1:
        n = 1000
    row = dict(calibration_fingerprint=digest, design_fingerprint=design.design_fingerprint(digest),
               design_version=design.design_version, estimand=design.estimand, design_contract=contract,
               probe_angle_deg=contract["probe_angle_deg"], execution_mode=contract["session_strategy"],
               batch_sizes=list(contract["horizons"]), guard=list(design.safeguards), N_cross=design.n,
               exploratory_only=False, training_manifest=["synthetic-fit"], replicates=n,
               power=ps.binomial_summary(9 * n // 10, n), completion_rate=1.,
               conditional_full_data_power=ps.binomial_summary(9 * n // 10, n),
               full_calendar_fits_fraction=1., admission_adjusted_power=ps.binomial_summary(9 * n // 10, n),
               boundary_type_i=dict(max_type_i=(n // 100) / n,
                                    **{key: ps.binomial_summary(n // 100, n) for key in plan.NULL_CELLS}))
    for alias, default in (("completed_trials", "completion_rate"),
                           ("admitted_calendars", "full_calendar_fits_fraction"),
                           ("adjusted_power", "admission_adjusted_power"),
                           ("full_data_power", "conditional_full_data_power")):
        if alias in fields:
            del row[default]
    row.update(fields)
    evidence = {}
    for stress in ps.P1_STRESSES:
        validation = dict(stress=stress, design_fingerprint=row["design_fingerprint"],
                          admission_rule=plan.ADMISSION_RULE, power_stream=f"{stress}-power",
                          null_method="regenerated", null_streams={k: f"{stress}-{k}" for k in plan.NULL_CELLS})
        evidence[stress] = {str(design.n): dict(row, stress=stress, validation_manifest=validation)}
    return evidence


@pytest.mark.parametrize("design", [plan.P1Design(plan.ADAPTIVE), plan.P1Design(plan.LOCKED, 2)])
def test_selector_requires_complete_fingerprint(engineering, design):
    assert not ps.select_p1_design(engineering, design=design)["qualified"]
    p = _eligible_example(engineering)
    assert not ps.select_p1_design(p)["qualified"]
    summary = ps.select_p1_design(p, design=design)
    assert summary["design_fingerprint"] == design.design_fingerprint(ps.calibration_fingerprint(p))
    evidence = _selector_evidence(p, design)
    assert ps.select_p1_design(p, design=design, evidence=evidence)["qualified"]
    for field in ("design_version", "estimand", "release_boundary", "probe_angle_deg", "priors",
                  "likelihood_version", "eligibility_rule", "controller_version", "session_strategy",
                  "reset_strategy", "pairs_per_booking", "requests_per_pair", "abort_rules",
                  "cost_model", "safeguards"):
        foreign = deepcopy(evidence)
        foreign["nominal"][str(design.n)]["design_contract"][field] = "foreign"
        assert ps.select_p1_design(p, design=design, evidence=foreign)["evidence_design_mismatch"]
    for key in ("design_fingerprint", "calibration_fingerprint", "stress"):
        foreign = deepcopy(evidence)
        del foreign["nominal"][str(design.n)][key]
        assert not ps.select_p1_design(p, design=design, evidence=foreign)["qualified"]
    assert not ps.select_p1_design(p, design=replace(design, safeguards=(.1, .1)), evidence=evidence)["qualified"]
    p.diagnostics["operating_contract"]["illumination"] = "G255"
    assert not ps.select_p1_design(p, design=design, evidence=evidence)["qualified"]


def test_joint_resampling_and_conservative_equality():
    x = np.arange(18.).reshape(3, 6)
    groups = (np.arange(3), np.arange(3, 6))
    def limits(data):
        return study.session_bootstrap_t(data, groups, np.random.default_rng(143), 100, (0., 0.))
    bound = limits(np.stack([-x, x], axis=-1))
    np.testing.assert_array_equal(bound[:, 0], bound[:, 1])
    assert not np.any(limits(np.zeros((3, 6, 2))) > 0)
    with pytest.raises(ValueError):
        study.session_bootstrap_t(np.ones((3, 6, 2)), (np.arange(4),), np.random.default_rng(0), 20, (0., 0.))


@pytest.mark.parametrize("m", plan.PACKING)
def test_reproducible_power_stress_and_partial_accounting(engineering, m):
    design = plan.P1Design(plan.LOCKED, m)
    result = study.run_comparison(engineering, design, replicates=50, draws=39)
    assert result == study.run_comparison(engineering, design, replicates=50, draws=39)
    json.dumps(result, allow_nan=False)
    rows = result["stresses"]
    assert rows["nominal"]["independent_clusters"] == 48 // m
    assert rows["nominal"]["accounting"]["mean_requests"] == 5 * m
    np.testing.assert_allclose(rows["nominal"]["mean_effect"], [-.0734, .1143], atol=.002)
    assert rows["day_effects"]["resampling_unit"] == "day"
    assert rows["partial_session"]["missing"]["completed_paths_before_interruption"] > 0
    assert rows["direction_errors"]["accounting"]["mean_floor_scores_per_trial"] > 0
    assert rows["latency_bursts"]["admission_adjusted_power"]["rate"] <= rows["latency_bursts"]["power"]["rate"]
    for row in rows.values():
        assert row["power"]["rate"] <= row["completion_rate"]
        assert row["boundary_type_i"]["max_type_i"] >= row["boundary_type_i"]["high_zero"]["rate"]
    assert not result["qualified_for_p1"]
