"""Real bank, blinded acquisition, paired boundaries and unified dev report."""

from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
import json
import math

import numpy as np
import pytest
from scipy.integrate import quad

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
def paired_sessions(sessions):
    seeds = {key: i for i, key in enumerate(sorted(set(map(twin._cluster, sessions))))}
    return [(seeds[twin._cluster(group)], group) for group in sessions]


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


@pytest.mark.parametrize("p", [1, 7, 14, 15, 29])
def test_twin_student_discrepancy_integrates_to_one(p):
    # Whiten an anisotropic scale and integrate over spherical shells.
    # Include the Jacobian so omissions of |Sigma|^(-1/2) also fail.
    log_det = 2 * np.log(np.geomspace(1e-5, 0.05, p)).sum()
    log_area = math.log(2) + p / 2 * math.log(math.pi) - math.lgamma(p / 2)

    def shell(r):
        log_density = twin._student_t_logpdf(r * r, p, log_det)
        return math.exp(log_density + log_det / 2 + log_area + (p - 1) * math.log(r))

    integral, error = quad(shell, 0, np.inf, epsabs=1e-11, epsrel=1e-11)
    assert error < 1e-9 and integral == pytest.approx(1, abs=1e-9)


def test_profile_respects_same_eis_support_as_discrete_nodes():
    start, basis = np.zeros((2, 2, 15))
    start[:, 0] = 2
    basis[0, 0] = 1
    basis[0, 14] = 100  # unconstrained optimum would violate the EIS support
    alpha, feasible = twin._profile_segments(start, basis)
    assert feasible.tolist() == [True, False]
    assert alpha[0] == pytest.approx(2 - math.sqrt(3))


def test_no_unusable_pilots_and_joint_prices_both_paths(sessions, calibration):
    mixed = _group(sessions, 5, "mixed")
    for cls, group in (
        (arms.AblationVertOnlyV2, mixed),
        (arms.AblationNeitherV2, mixed),
        (arms.TemplateBaselineV2, _group(sessions, 0, "k1")),
    ):
        channel = protocol.ChronologicalChannel()
        result = twin.evaluate_twin_campaign(cls(), group, calibration, channel=channel)
        assert all(e.abstained for e in result.immediate.explanations)
        assert all(
            e.structural_adequate == (cls is arms.TemplateBaselineV2)
            for e in result.immediate.explanations
        )
        assert not any(r.probe == twin.PULSE for r in channel.events)

    class MeteredJoint(arms.IndependentJointBayesV2):
        def rollout(self, local, via, price, **kwargs):
            self.fees = [sum(cost for cost, _ in path) for path in (local, via)]
            return super().rollout(local, via, price, **kwargs)

    joint = MeteredJoint()
    channel = protocol.ChronologicalChannel()
    twin.evaluate_twin_campaign(joint, mixed, calibration, channel=channel)
    paid = sum(
        r.cost_components["acquisition"] for r in channel.events if r.probe == twin.PULSE
    )
    assert paid == len(mixed) * twin.PRICES[twin.PULSE]
    assert joint.fees == pytest.approx([paid, paid])
    assert all(r.probe != twin.REF for r in channel.events)


@pytest.mark.parametrize("seed", [166, 278, 287])
def test_grammar_pilot_invalidates_ambiguous_nominal_clearance(sessions, calibration, seed):
    group = next(
        g
        for g in sessions
        if g[1]["regime"] == REGIMES[3]
        and g[1]["model"] == "h30"
        and twin._grid(g[1]) == (288.15, 0.65, 1.2)
        and g[1]["sensor_bias_K"] == 0
    )
    channel = protocol.ChronologicalChannel()
    result = twin.evaluate_twin_campaign(
        arms.DeterministicGrammarSearchV2(), group, calibration, rho=2, channel=channel, seed=seed
    )
    initial = result.immediate.explanations[1]
    assert initial.structural_adequate and initial.abstained
    assert [e.indices for e in channel.events if e.probe == twin.PULSE] == [(1,)]
    assert not result.continuation.explanations[1].structural_adequate
    assert group[1]["cont_nominal_Y"] is False
    action = result.continuation.actions[1]
    assert action.decision == result.choices[1] == "defer"
    assert action.p_disqualified == 0.5


@pytest.mark.parametrize(
    "cls,pilots,cost",
    [
        (arms.HegelDQDetV2, 51, 1315),
        (arms.TemplateBaselineV2, 51, 1315),
        (arms.AblationHorizOnlyV2, 68, 1176),
        (arms.DeterministicGrammarSearchV2, 298, 2056),
    ],
)
def test_paid_thermometry_excludes_unusable_pilots(
    paired_sessions, calibration, monkeypatch, cls, pilots, cost
):
    assert len(paired_sessions) == 252
    count = spent = 0
    for seed, group in paired_sessions:
        channel = protocol.ChronologicalChannel()
        result = twin.evaluate_twin_campaign(
            cls(), group, calibration, channel=channel, seed=seed
        )
        spent += channel.cost_breakdown["acquisition"]
        when = result.continuation.actions[0].decision_time
        shared = any(e.probe == twin.REF for e in channel.events)
        for event in channel.events:
            if event.probe != twin.PULSE:
                continue
            (i,) = event.indices
            _, temperature = channel.read(f"{twin.HF}/{i}", when, i)
            bias = channel.read(twin.REF, when, i)[2] if shared else 0
            residuals = (temperature - bias - calibration.observations[:, 14]) / twin._SD[14]
            assert np.any(abs(residuals) <= 3)
            count += 1

        # Replay the old requests with identical noise. Skipping a batch may
        # advance the clock, but must preserve both clearances and forecasts.
        with monkeypatch.context() as patch:
            patch.setattr(twin, "_pilot_supported", lambda *_: True)
            old = twin.evaluate_twin_campaign(cls(), group, calibration, seed=seed)
        assert result.immediate == old.immediate
        assert result.continuation.explanations == old.continuation.explanations
        assert result.continuation.commitments == old.continuation.commitments
        for a, b in zip(
            result.continuation.actions + result.derated_clearance,
            old.continuation.actions + old.derated_clearance,
            strict=True,
        ):
            assert replace(a, decision_time=b.decision_time) == b
    assert (count, spent) == (pilots, cost)


def test_receipts_order_cost_and_expiry(sessions, calibration):
    # The mixed regime fails thermometry. This fixture admits both pilots.
    group = next(
        g
        for g in sessions
        if g[0]["regime"] == REGIMES[4] and g[0]["model"] == "mechanical" and g[0]["R_fix_ohm"]
    )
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


@pytest.mark.parametrize("delay", [0, 100_000])
def test_pulse_dispatch_and_deadline_are_not_reset(sessions, delay):
    row = deepcopy(sessions[0][0])
    pulse = row["continuations"][twin.PULSE]
    for key in ("start_time", "excitation_end", "availability_time"):
        pulse[key] += delay
    if not delay:
        pulse["deadline"] = pulse["availability_time"] - 1
    meter = twin._Session([row], 0)
    meter.screen()
    with pytest.raises(ValueError, match="deadline"):
        meter.local(twin.PULSE, [0])
    receipt = meter.channel.events[-1]
    assert receipt.acquisition_time == pulse["start_time"]
    assert receipt.availability_time == pulse["availability_time"] > receipt.deadline
    assert receipt.cost_components["acquisition"] == twin.PRICES[twin.PULSE]


@pytest.mark.parametrize("original_dispatch", [False, True])
def test_delayed_pilot_rechecks_reference_at_transfer(
    paired_sessions, calibration, monkeypatch, original_dispatch
):
    # The new thermometry screen skips the historical R3 pilot. Also replay
    # the original dispatches so that this exact expiry remains exercised.
    if original_dispatch:
        monkeypatch.setattr(twin, "_pilot_supported", lambda *_: True)
    expired = on_time_citations = changes = 0
    reproduced = False
    assert len(paired_sessions) == 252
    for seed, group in paired_sessions:
        delayed = deepcopy(group)
        for row in delayed:
            for key in ("start_time", "excitation_end", "availability_time"):
                row["continuations"][twin.PULSE][key] += 590.5
        channel = protocol.ChronologicalChannel()
        result = twin.evaluate_twin_campaign(
            arms.HegelDQDetV2(), delayed, calibration, channel=channel, seed=seed
        )
        later = result.continuation
        when = later.actions[0].decision_time
        events = channel.events
        ref = next((e for e in events if e.probe == twin.REF), None)
        if ref is None or when <= ref.expiry_time:
            continue
        expired += 1
        with pytest.raises(ValueError, match="Expired"):
            channel.read(twin.REF, when, 0)
        assert twin.REF not in later.transfer.changed_premises

        # Reconstruct inference from only the receipts still valid at transfer.
        def local(probe):
            return {
                e.indices[0]: channel.read(e.evidence_id, when, e.indices[0])
                for e in events
                if e.probe == probe
            }

        objects, fallback = twin._infer(
            arms.HegelDQDetV2(),
            calibration,
            list(local(twin.HF).values()),
            local(twin.LF),
            local(twin.PULSE),
            None,
            when,
            0,
            1,
        )
        assert later == protocol.V2Verdict(*objects, channel.cost_breakdown)
        assert result.derated_clearance == fallback
        on_time = twin.evaluate_twin_campaign(
            arms.HegelDQDetV2(), group, calibration, seed=seed
        )
        assert on_time.immediate == result.immediate
        on_time_citations += twin.REF in on_time.continuation.transfer.changed_premises
        changes += sum(a != b for a, b in zip(on_time.choices, result.choices, strict=True))
        r = group[0]
        if (
            r["regime"] == REGIMES[3]
            and r["model"] == "h30"
            and twin._cluster(group) == (298.15, 0.75)
            and r["sensor_bias_K"] == 6
        ):
            (pilot,) = (e for e in events if e.probe == twin.PULSE)
            assert seed == 4 and pilot.indices == (1,)
            assert ref.expiry_time == 2760 and when == pytest.approx(2760.5)
            assert pilot.availability_time == when < pilot.deadline
            assert on_time.choices[0] == twin.NOMINAL and result.choices == ("defer", "defer")
            assert not later.transfer.affected_siblings
            reproduced = True
    assert reproduced == original_dispatch
    expected = (62, 48, 4) if original_dispatch else (11, 11, 0)
    assert (expired, on_time_citations, changes) == expected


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


def test_cycle_zero_battery_checkup_and_anchor_at_different_soc():
    manifest, dev, z = arms._battery_tables(protocol.dev_data_dir())
    bench = arms._battery_benchmark(manifest, dev, z)
    c = arms.calibrate_battery_v2(bench.calibration)
    cell = "Inst4-07"
    zero = dev[(dev.cell == cell) & (dev.nCycle == 0)]
    anchor = next(e for e in bench.episodes if e.key == cell).probes["cycle0_anchor"]
    np.testing.assert_array_equal(anchor, z[zero[zero.SOC == 100].index.item()])
    checkup = z[zero[zero.SOC == 50].index.item()]
    # At cycle zero the actual change is zero. A different operating SOC
    # produces a nonzero spectral contrast and a nonzero point estimate.
    for band, reading in enumerate((checkup[3:], checkup[:3])):
        mean, sd, unknown, used = arms._battery_revision(c, band, reading, anchor)
        assert used and not unknown
        assert 0 < abs(mean[2]) < 1.96 * sd[2]
        delta = arms._spectrum(band, reading, anchor)
        np.testing.assert_allclose(mean, c["models"][True, band].predict(delta)[0])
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
        mean_s = np.mean([panel["prediction"]["S"] for panel in row["panels"]])
        assert row["fixed_buy"] == (rho < mean_s)
        assert row["static_buy"] == (twin.RATIOS[0] < mean_s)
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
    assert sweep["straddling_cases"] == sum(r["straddles"] for r in sweep["rows"]) > 0
    assert sweep["adaptive_savings"] > 0 and min(sweep["exposure"].values()) > 0
    assert sweep["read_noise"] == twin_report["read_noise"]
    assert any(
        any(p["fixture_ohm"] > 0 and p["prediction"]["S"] > row["rho"] for p in row["panels"])
        and any(p["fixture_ohm"] == 0 and p["prediction"]["S"] == 0 for p in row["panels"])
        for row in sweep["rows"]
    )
    assert any(
        r["static_repriced"] > r["means"][twin.FIXED]["objective"] for r in sweep["rows"]
    )
    assert not twin_report["strict_policy_claim"]


@pytest.mark.parametrize("cls", [arms.HegelDQDetV2, arms.IndependentJointBayesV2])
def test_local_hf_cannot_calibrate_another_contact(bank, calibration, cls):
    rows = sorted(
        (
            r
            for r in bank["trajectories"]
            if r["regime"] == REGIMES[4]
            and r["model"] == "k1"
            and r["temperature_k"] > 290
            and r["R_fix_ohm"]
        ),
        key=lambda r: (r["rate_c"], r["initial_soc"], r["temperature_k"]),
    )[:8]
    meter = twin._PanelMeter(rows, 2, seed=0)
    screen = meter.resistance_screen()
    before = twin._panel_support(cls(), calibration, screen)
    assert sum(0.1 < p < 0.9 for p in before) > 1
    assert 0.1 < before[0] < 0.9
    local = meter.parallel_hf([0])
    post = twin._panel_support(cls(), calibration, screen, hf=local)
    assert post[0] == pytest.approx(float(not rows[0]["Y0"]))
    assert post[1:] == pytest.approx(before[1:])
    standard = meter.reference()
    assert any(abs(standard[:, 0] - meter.contact - rows[0]["R_fix_ohm"]) > 0)
    via = twin._panel_support(cls(), calibration, screen, reference=standard)
    assert via == pytest.approx([float(not r["Y0"]) for r in rows])


def test_boundary1_gate_requires_exposure_and_observed_savings(report):
    rows = report["twin_v2"]["boundary1"]["rows"]
    assert not twin._boundary1_gate([r for r in rows if not r["straddles"]])["passed"]
    assert not twin._boundary1_gate([r for r in rows if r["rho"] == 0.5])["passed"]
    flat = [dict(r, gain={"estimate": 0}) for r in rows]
    assert not twin._boundary1_gate(flat)["passed"]
    assert not twin._boundary1_gate([dict(rows[0], passed=False), *rows[1:]])["passed"]


def test_pivotality_real_control_expiry_and_signal_failure(bank, report):
    sweep = report["twin_v2"]["boundary2"]
    assert sweep["passed"] and len(sweep["rows"]) == 16
    noise = sweep["read_noise"]
    assert noise == report["twin_v2"]["read_noise"]
    assert noise["sd_ohm"] == pytest.approx(100e-6)
    assert max(noise["dev_handoff_max_component_error_ohm"].values()) < noise["sd_ohm"]
    assert len(sweep["witnesses"]) == 3
    nodes = {r["model"]: r for r in bank["physical_runs"] if twin._grid(r) == twin._PILOT}
    for pair in sweep["witnesses"]:
        a, b = [nodes[m] for m in pair["models"]]
        hf = np.asarray(a["z_ohm"][4:]) - b["z_ohm"][4:]
        pulse = np.asarray(a["pulse_voltage_v"]) - b["pulse_voltage_v"]
        assert pair["pre_diagnosis_hf_snr"] == pytest.approx(
            np.linalg.norm(hf) / noise["sd_ohm"]
        )
        assert pair["post_pulse_snr"] == pytest.approx(
            np.linalg.norm(pulse) / noise["pulse_sd_v"]
        )
        assert 0 < pair["pre_diagnosis_hf_snr"] < 1 < pair["post_pulse_snr"]
        assert pair["hf_overlap_mass"] == pytest.approx(
            np.prod(1 - abs(hf) / (2 * noise["half_width_ohm"]))
        )
        assert 0.9 < pair["hf_overlap_mass"] < 1
        assert pair["hf_posterior"] == [[0.5, 0.5], [0.5, 0.5]]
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


def test_resolvable_hf_eliminates_the_incentive_to_buy_a_pulse(bank):
    # Move a physical HF template and its matching observation together.
    # Test pricing on the paid read, even when the pulse still separates.
    rows = [r for r in bank["trajectories"] if r["regime"] == REGIMES[0]]
    nodes, pilots = [], []
    for name in ("k1", "k8"):
        match = next(r for r in rows if twin._grid(r) == twin._PILOT and r["model"] == name)
        pilots.append(deepcopy(match))
        nodes.append(deepcopy(match))
    nodes[1]["z_ohm"][4][0] += 1e-3
    pilots[1]["observations"]["z_ohm"][4][0] += 1e-3
    for i, pilot in enumerate(pilots):
        meter = twin._Session([pilot], 0)
        weights = twin._witness_screen(meter, nodes)
        np.testing.assert_array_equal(weights, np.eye(2)[i])
        assert not arms.HegelDQDetV2.buy_explanation(
            [weights[1]] * 4,
            [[0] * 4, [1] * 4],
            weights,
            [1] * 4,
            twin.PRICES[twin.PULSE] / twin.UNIT,
        )
        assert [e.probe for e in meter.channel.events] == [twin.HF]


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
        # Read noise now leaves genuine unresolved decisions in the closed
        # families too. No structural credit accrues for these losses.
        assert (
            r["perfect_information"]
            == sum(
                root["perfect_information"]
                for root in d["roots"]
                if root["regime"] == REGIMES[i]
            )
            > 0
        )
        assert r["G"] == 0 and r["triggers"] == r["false_triggers"]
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
    for name in (twin.VERT, twin.NEITHER):
        assert not summary["totals"][name].get(twin.PULSE, 0)
        assert not result["fixed_transcript"]["totals"][name].get(twin.PULSE, 0)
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
    assert battery["availability_checks"] == 624 and battery["availability_mismatches"] == 0
    assert (
        battery["checkups"]
        == battery["eligible"] + battery["missing_labels"] + battery["indifference_band"]
    )
    for row in battery["rows"]:
        full, joint = (row["totals"][arm] for arm in (twin.FULL, twin.JOINT))
        assert full["serious"] == 0 and full["negatives"] == 303
        assert full["correct"] >= joint["correct"]
        if row["rho"] == 10:
            assert full["correct"] > 161 and full["eligible_defers"] < 177
