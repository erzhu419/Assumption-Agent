"""Real bank, blinded acquisition, paired boundaries and unified dev report."""

from copy import deepcopy
from dataclasses import asdict
from itertools import product
import json

import numpy as np
import pytest

from hegel_machine.hegel_dq import v2_comparators as arms
from hegel_machine.hegel_dq import v2_protocol as protocol
from hegel_machine.hegel_dq import v2_twin_campaigns as twin
from hegel_machine.hegel_dq.run_phase1_v2_dev import run_phase1_v2_dev_suite
from hegel_machine.hegel_dq.v2_pybamm_bank import REGIMES, build_or_load_pybamm_v2_dev_bank


@pytest.fixture(scope="module")
def bank():
    return build_or_load_pybamm_v2_dev_bank()


@pytest.fixture(scope="module")
def calibration(bank):
    return twin.calibrate_twin_v2(bank)


@pytest.fixture(scope="module")
def sessions(bank):
    return twin.build_twin_campaigns(bank)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    target = tmp_path_factory.mktemp("phase1") / "dev.json"
    result = run_phase1_v2_dev_suite(output_path=target)
    assert (
        target.read_text()
        == json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    return result


def _group(sessions, regime, model):
    return next(
        g for g in sessions if g[0]["regime"] == REGIMES[regime] and g[0]["model"] == model
    )


def test_physical_scope_and_disclosure(sessions, calibration):
    assert len(sessions) == 252
    assert sum(map(len, sessions)) == 504
    assert {g[0]["regime"] for g in sessions} == set(REGIMES)
    assert set(calibration.models) == set(twin.CLOSED)
    assert set(calibration.kappa) == {0.5, 1, 2, 4, 8}
    assert not {"mechanical", "mixed", "strip", "h5", "h30"} & set(calibration.models)
    assert all(len({twin._fixture(r) for r in g}) == 1 for g in sessions)
    assert not issubclass(arms.IndependentJointBayesV2, arms.HegelDQDetV2)
    assert not issubclass(arms.HegelDQDetV2, arms.IndependentJointBayesV2)


def test_receipts_order_cost_and_expiry(sessions, calibration):
    group = _group(sessions, 5, "mixed")
    channel = protocol.ChronologicalChannel()
    result = twin.evaluate_twin_campaign(
        arms.HegelDQDetV2(), group, calibration, channel=channel
    )
    refs = [e for e in channel.events if e.probe == twin.REF]
    pilots = [e for e in channel.events if e.probe == twin.PULSE]
    assert len(refs) == 1 and refs[0].shared_scope == (0, 1)
    assert len(pilots) == 2
    for event in pilots:
        (i,) = event.indices
        assert event.acquisition_time > group[i]["availability_time"]
        assert event.parent_state_hash == group[i]["pre_decision_state_hash"]
        assert result.immediate.actions[i].decision_time < event.acquisition_time
        assert event.availability_time <= result.continuation.actions[i].decision_time
    assert result.continuation.cost_breakdown == channel.cost_breakdown
    assert channel.cost_breakdown["acquisition"] == 2 * (1 + 1 + 3) + 2
    with pytest.raises(ValueError, match="Unlogged"):
        channel.read("earlier_relaxation", pilots[0].availability_time, 0)
    with pytest.raises(ValueError, match="Expired"):
        channel.read(twin.REF, refs[0].expiry_time + 1, 1)
    invalid = twin._Session(group, 1, expired=True)
    invalid.screen()
    with pytest.raises(ValueError, match="Expired"):
        invalid.reference()
    assert invalid.channel.cost_breakdown["acquisition"] == 3
    expired = protocol.ChronologicalChannel()
    twin.evaluate_twin_campaign(
        arms.ReferenceFirstV2(), group, calibration, channel=expired, expired=True
    )
    assert all(e.probe != twin.REF for e in expired.events)
    assert len({twin._fixture(r) for r in group}) == 1
    with pytest.raises(ValueError, match="different instrument"):
        twin._Session([group[0], sessions[0][0]], 1)


def test_pilot_cannot_resurrect_history_or_cross_world(sessions):
    group = deepcopy(_group(sessions, 2, "strip"))
    meter = twin._Session(group, 1)
    meter.screen()
    with pytest.raises(ValueError, match="inadmissible"):
        meter.local("cont_nominal", [0])
    meter.local(twin.PULSE, [0])
    with pytest.raises(ValueError, match="backdate"):
        meter.local(twin.LF, [1])
    with pytest.raises(ValueError, match="backdate"):
        meter.reference()
    for key, value in (
        ("start_time", group[0]["availability_time"]),
        ("pre_decision_state_hash", "another world"),
    ):
        altered = deepcopy(group)
        altered[0]["continuations"][twin.PULSE][key] = value
        session = twin._Session(altered, 1)
        session.screen()
        with pytest.raises(ValueError, match="Backdated or mismatched"):
            session.local(twin.PULSE, [0])


@pytest.mark.parametrize("cls", twin.ARMS)
def test_no_future_or_unpurchased_probe_input(cls, sessions, calibration):
    rows = _group(sessions, 0, "k1")

    def replay(group, all_probes=False):
        return twin.evaluate_twin_campaign(
            cls(), group, calibration, fixed_design=(False, all_probes, all_probes)
        )

    clean = replay(rows)
    # Remove all hidden endpoints, the LF band, and the pilot entirely.
    blind = deepcopy(rows)
    for row in blind:
        row["observations"]["z_ohm"][:4] = [None] * 4
        row["continuations"].clear()
        for k in (
            "regime",
            "model",
            "target",
            "Y0",
            "actions",
            "incumbent_actions",
            "cont_nominal_Y",
            "cont_derated_Y",
            "c_Li_end",
            "pulse_voltage_v",
        ):
            row.pop(k)
    assert replay(blind) == clean
    measured = replay(rows, True)
    perturbed = deepcopy(rows)
    for row in perturbed:
        row["continuations"].pop(twin.NOMINAL)
        row["continuations"].pop(twin.DERATED)
        row["continuations"][twin.PULSE]["observed_voltage_v"][0] += 1
    later = replay(perturbed, True)
    assert measured.immediate == later.immediate
    assert measured.continuation != later.continuation
    for v in (measured.immediate, measured.continuation):
        assert len(v.actions) == len(v.explanations) == len(rows)
        assert len(v.commitments) == 2 * len(rows)
        assert set(v.transfer.affected_siblings + v.transfer.unchanged_siblings) == {0, 1}
        assert {p.target_intervention for p in v.commitments} == {
            f"{key}/{i}" for key, i in product((twin.NOMINAL, twin.DERATED), (0, 1))
        }
        json.dumps(asdict(v), allow_nan=False)


@pytest.mark.parametrize("cls", twin.ARMS)
def test_independent_action_and_explanation_under_falsification(cls, sessions, calibration):
    rows = deepcopy(_group(sessions, 0, "k1"))
    # A direct resistance violation survives model rejection, while the
    # sibling with an ordinary resistance has no such certificate.
    for i, r in enumerate(rows):
        r["observations"]["z_ohm"][0][1] += 0.5
        r["observations"]["z_ohm"][1][0] = 0.080 if i == 0 else 0.030
    result = twin.evaluate_twin_campaign(cls(), rows, calibration)
    assert [a.decision for a in result.immediate.actions] == ["reject", "defer"]
    assert all(e.abstained and not e.structural_adequate for e in result.immediate.explanations)
    gauge = twin.evaluate_twin_campaign(cls(), _group(sessions, 6, "sei_only"), calibration)
    assert all(
        a.fail_closed_fallback and a.decision == "defer" for a in gauge.immediate.actions
    )
    assert gauge.choices == ("defer", "defer")


def test_vertical_detector_and_nominal_limiting_case(sessions, calibration):
    policy = arms.AblationVertOnlyV2()
    bad = twin.evaluate_twin_campaign(policy, _group(sessions, 5, "mixed"), calibration)
    assert all(e.abstained and not e.structural_adequate for e in bad.immediate.explanations)
    assert all(d.decision != "accept" for d in bad.immediate.actions)
    base = _group(sessions, 0, "k1")
    a, b = [
        twin.evaluate_twin_campaign(policy, base, calibration, fixed_design=(ref, True, False))
        for ref in (False, True)
    ]
    assert a.immediate.actions == b.immediate.actions
    assert a.continuation.commitments == b.continuation.commitments
    assert b.choices == (twin.NOMINAL, "hold")


def test_anchor_relative_battery_limit_and_outlier():
    bench = arms.cb.build_battery(protocol.dev_data_dir())
    c = arms.calibrate_battery_v2(bench.calibration)
    anchor = bench.episodes[0].probes["cycle0_anchor"]
    for band, reading in enumerate((anchor[3:], anchor[:3])):
        mean, sd, unknown, used = arms._battery_revision(c, band, reading, anchor)
        assert used and not unknown
        assert tuple(mean[1:]) == (1.0, 0.0)
        assert np.all(sd > 0)
        assert arms._battery_revision(c, band, reading + 1, anchor)[2]


def test_empirical_shared_boundary_signs_magnitudes_and_repricing(report):
    twin_report = report["twin_v2"]
    sweep = twin_report["boundary1"]
    assert sweep["passed"] and sweep["max_error"] < 1e-12
    assert {(r["K"], r["rho"]) for r in sweep["rows"]} == set(
        product((1, 2, 4, 8), twin.RATIOS)
    )
    seen = set()
    for row in sweep["rows"]:
        k, rho = row["K"], row["rho"]
        assert row["fixed_buy"] == (rho < k / 2)
        assert row["static_buy"] == (0.5 < k / 2)
        assert row["static_repriced"] >= row["means"][twin.FIXED]["objective"]
        assert row["gain"]["estimate"] == row["predicted_gain"]
        assert (row["gain"]["estimate"] > 0) == row["straddles"]
        for panel in row["panels"]:
            p, arms_ = panel["prediction"], panel["arms"]
            joint, myopic, ref = [
                arms_[name] for name in (twin.JOINT, twin.MYOPIC, twin.REFERENCE)
            ]
            assert joint == arms_[twin.FULL]
            assert all(a["risk"] == 0 for a in arms_.values())
            assert joint["cost"] == k + min(rho, p["S"])
            assert ref["cost"] == k + rho
            assert myopic["buy"] == (rho < p["M"])
            assert joint["buy"] == (rho < p["S"])
            assert myopic["cost"] - joint["cost"] == p["saving_vs_myopic"]
            if rho < p["M"]:
                seen.add("both")
            if p["M"] < rho < p["S"]:
                seen.add("joint")
                assert myopic["cost"] - joint["cost"] == p["S"] - rho > 0
            if rho > p["S"] > 0:
                seen.add("skip")
                assert ref["cost"] - joint["cost"] == rho - p["S"]
            if rho == p["S"]:
                seen.add("tie")
                assert not joint["buy"]
    assert seen == {"both", "joint", "skip", "tie"}
    assert sweep["straddling_cases"] == 10
    assert any(
        r["static_repriced"] > r["means"][twin.FIXED]["objective"] for r in sweep["rows"]
    )
    assert not twin_report["strict_policy_claim"]


def test_pivotality_real_control_expiry_and_signal_failure(bank, report):
    sweep = report["twin_v2"]["boundary2"]
    assert sweep["passed"] and len(sweep["rows"]) == 16
    for status, cd in product(("valid", "expired"), (0.25, 1.0)):
        rows = [r for r in sweep["rows"] if r["session"] == status and r["c_d"] == cd]
        assert [r["H_pivot"] for r in rows] == [0, 1, 2, 4]
        assert all(r["H"] == 4 and r["predicted"] == r["realized"] for r in rows)
        assert not rows[0]["buy"] and rows[0]["forced_net"] <= 0
        assert rows[0]["policy_pulses"] == 0
        values = [r["net_value"] for r in rows]
        if status == "valid":
            assert values == sorted(set(values)) and values[0] == 0 < values[-1]
            assert rows[-1]["realized"] == 4 * min(cd, 0.5)
        else:
            assert values == [0] * 4 and not any(r["policy_pulses"] for r in rows)
    # Destroy the information in the paid witness in observation space.
    # A replay that simply returned analytical EVSI would still pass.
    altered = deepcopy(bank)
    pilots = {
        r["model"]: r
        for r in altered["trajectories"]
        if r["regime"] == REGIMES[0] and twin._grid(r) == twin._PILOT
    }

    def trace(model):
        return pilots[model]["continuations"][twin.PULSE]["observed_voltage_v"]

    trace("k8")[:] = trace("k1")
    assert not twin.run_boundary2_sweep(altered)["passed"]


def test_residual_headroom_all_roots_and_no_oracle_credit(report):
    d = report["g1d_v2"]
    scores = d["dev_train_objective"]
    assert set(scores) == {cls.__name__ for cls in twin.BASELINES}
    assert d["D_star"] == min(scores, key=scores.get)
    assert d["deployment_roots"] == len(d["roots"]) == 156
    assert len({tuple(r["cluster"]) for r in d["roots"]}) == 6
    assert all(r["cluster"][1] != 0.75 for r in d["roots"])
    assert d["residual_perfect_information"] == sum(
        r["perfect_information"] for r in d["roots"]
    )
    assert 0 < d["structural_headroom"] <= d["residual_perfect_information"]
    assert d["false_triggers"] > 0
    for i in (0, 1, 7):
        r = d["by_regime"][REGIMES[i]]
        assert r["G"] == r["perfect_information"] == 0
        assert r["C"] > 0 and r["F"] > 0
    for r in d["roots"]:
        assert (r["C"] > 0) == r["trigger"]
        if r["trigger"]:
            assert r["C"] == d["verification_cost"] + d["proposal_cost"]
        if r["G"]:
            assert r["model"] in ("mechanical", "mixed") and r["trigger"]
            assert r["G"] == r["perfect_information"]
    assert d["q_star"] == pytest.approx((d["C"] + d["F"]) / (d["G"] + d["F"]))
    assert [r["q"] for r in d["curve"]] == list(twin.STRESS_Q)
    for row in d["curve"]:
        q = row["q"]
        assert row["NB"] == pytest.approx(q * d["G"] - (1 - q) * d["F"] - d["C"])
        assert row["clusters"] == 6 and row["lcb95"] == row["ci95"][0]
        if q == 0.6:
            assert (
                d["phase2_llm_authorized"]
                == d["g1d_v2_passed"]
                == (d["G"] > 0 and row["lcb95"] > 0)
            )


def test_stress_requires_positive_cluster_bound():
    def audit(gains):
        return twin.proposal_stress(
            [dict(G=g, F=0, C=0.05, cluster=i) for i, g in enumerate(gains)]
        )

    none = audit([0, 0, 0])
    assert none["q_star"] is None and not none["g1d_v2_passed"]
    concentrated = audit([0, 0, 1])
    assert concentrated["curve"][2]["NB"] > 0 > concentrated["stress_lcb95"]
    assert not concentrated["phase2_llm_authorized"]
    assert audit([1, 1, 1])["phase2_llm_authorized"]


def test_main_population_paired_factorial_and_safe_fallback(report):
    result = report["twin_v2"]
    assert result["sessions"] == 252 and result["pybamm_version"] == "26.12.0.0"
    summary = result["end_to_end"]
    assert set(summary["totals"]) == {cls.__name__ for cls in twin.ARMS}
    assert set(summary["by_regime"]) == set(REGIMES)
    for row in summary["totals"].values():
        assert row["scheduled"] == 504 and row["eligible"] == 468
        assert row["mandatory_abstentions"] == 36 and row["decoupled"] > 0
        assert row["unsafe_derated_fallbacks"] == 0
        assert 0 <= row["interval_coverage"] <= 1
    h = summary["totals"][twin.FULL]
    assert h[twin.PULSE] > 0 and h["choice_cont_derated"] > 0 and h["choice_hold"] > 0
    assert h["serious"] == h["continuation_serious"] == 0
    for key in ("fixed_transcript", "end_to_end"):
        section = result[key]
        stats = [section["totals"][cls.__name__] for cls in arms.FACTORIAL]
        assert (len({r["cost"] for r in stats}) == 1) == (key == "fixed_transcript")
        f, h, v, n = [r["loss"] + r["continuation_loss"] for r in stats]
        assert section["I_HV"]["estimate"] == pytest.approx((h + v - f - n) / (2 * 468))
        assert section["I_HV"]["clusters"] == 9


def test_suite_schema_and_regressions(report):
    assert set(report) == {
        "split",
        "v1_exact_decomposition",
        "g1a_v2",
        "g1b_v2",
        "optical_v2",
        "battery_v2",
        "twin_v2",
        "g1d_v2",
        "external_seal",
        "gates_summary",
        "live_llm_calls_spent",
    }
    gates = report["gates_summary"]
    assert report["external_seal"]["sealed"]
    assert report["live_llm_calls_spent"] == gates["live_llm_calls_spent"] == 0
    assert gates["g1a_v2"] and gates["g1b_v2"]
    assert gates["g1c_v2"] == {"boundary_claim": True, "strict_policy_claim": False}
    assert gates["g1d_v2"] == report["g1d_v2"]["g1d_v2_passed"]
    assert gates["phase2_llm_authorized"] == report["g1d_v2"]["phase2_llm_authorized"]
    assert "wall_clock_ms" not in json.dumps(report)
    v1 = report["v1_exact_decomposition"]["domains"]
    assert [
        v1["twin"]["totals"][a]["correct"]
        for a in ("HegelDQDet", "OptimalFixedDesign", "OracleRepairUpperBound")
    ] == [213, 236, 237]
    assert v1["optical"]["I_HV"] == 40 / 118
    mixed = report["optical_v2"]["mixed"]
    assert mixed["gain_only_concealed"] == 36
    for arm in (twin.FULL, twin.JOINT):
        assert mixed["results"][arm]["predicted_failure"] == 40
    battery = report["battery_v2"]
    assert battery["future_perturbation_checks"] == 624 and battery["prefix_mismatches"] == 0
    for row in battery["rows"]:
        full, joint = (row["totals"][arm] for arm in (twin.FULL, twin.JOINT))
        assert full["serious"] == 0 and full["negatives"] == 301
        assert full["correct"] >= joint["correct"]
        if row["rho"] == 10:
            assert full["correct"] > 161 and full["eligible_defers"] < 177
