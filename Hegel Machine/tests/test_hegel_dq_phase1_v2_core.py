"""Offline v2 protocol, analytical controls and development replays."""

import json
from dataclasses import asdict, replace
from itertools import product

import numpy as np
import pytest

from hegel_machine.hegel_dq import comparators as v1
from hegel_machine.hegel_dq import coupled_benchmark as cb
from hegel_machine.hegel_dq import run_phase1_dev as frozen
from hegel_machine.hegel_dq import v2_boundaries as bounds
from hegel_machine.hegel_dq import v2_comparators as policies
from hegel_machine.hegel_dq import v2_protocol as protocol

ALL_ARMS = (*policies.CAMPAIGN, policies.TemplateBaselineV2, policies.DeterministicGrammarSearchV2)


def test_frozen_v1_dev_decomposition():
    domains = protocol.decompose_v1_dev_report()["domains"]
    json.dumps(domains, allow_nan=False)
    for domain in domains.values():
        for arm, totals in domain["totals"].items():
            rows = [group[arm] for group in domain["by_stratum"].values()]
            for key, count in totals.items():
                assert type(count) is int and count == sum(row[key] for row in rows)
            assert sum(totals[k] for k in ("accept", "reject", "defer")) == totals["scheduled"]
            errors = totals["serious"] + totals["false_reject"] + totals["forced"]
            assert totals["loss_quarters"] == 4 * errors + totals["eligible_defers"]
            assert totals["cost"] == sum(v for k, v in totals.items() if k.startswith("cost_"))
    for arm, correct, cost in (
        ("HegelDQDet", 213, 1508),
        ("OptimalFixedDesign", 236, 1248),
        ("OracleRepairUpperBound", 237, 1548),
        ("JointMechanisticNumerical", 214, 1644),
        ("ReferenceFirst", 214, 1668),
    ):
        row = domains["twin"]["totals"][arm]
        assert (row["correct"], row["eligible"]) == (correct, 240)
        assert (row["cost"], row["scheduled"]) == (cost, 288)
    optical = domains["optical"]
    polarizer = optical["by_stratum"]["polarizer"]
    assert (
        polarizer["AblationVertOnly"]["serious"] == polarizer["AblationVertOnly"]["eligible"] == 40
    )
    assert polarizer["HegelDQDet"]["serious"] == 0
    contributions = optical["interaction_quarters_by_stratum"]
    assert {k: v for k, v in contributions.items() if v} == {"polarizer": 160}
    assert optical["I_HV"] == 40 / optical["totals"]["HegelDQDet"]["scored"] == 40 / 118


def test_action_survives_falsification_of_waveform_explanation():
    action = protocol.decide_from_uncertainty_set(-3, -1, 0.96, 2)
    explanation = protocol.ExplanationReport("kinetic", {"rate": (1, 2)}, {}, True)
    prediction = protocol.PredictiveCommitment(
        "pulse", {"late": (0.01, 0.02)}, "outside interval", "low rate"
    )
    verdict = protocol.V2Verdict((action,), (explanation,), (prediction,), None, {})
    assert protocol.interval_coverage(prediction, {"late": 0.015}) == 1
    shifted = {"late": -0.01}
    assert protocol.interval_coverage(prediction, shifted) == 0
    withdrawn = replace(explanation, structural_adequate=False, abstained=True)
    renewed = replace(verdict, explanations=(withdrawn,))
    assert renewed.actions == verdict.actions and renewed.actions[0].decision == "reject"
    assert renewed.explanations[0].abstained
    assert protocol.decide_from_uncertainty_set(0, 1, 0.1, 2).decision == "defer"
    assert protocol.decide_from_uncertainty_set(1, 2, 0.1, 2).decision == "accept"
    assert protocol.decide_from_uncertainty_set(-1, 1, 0.1, 2, bayes=True).decision == "accept"
    assert (
        protocol.decide_from_uncertainty_set(-1, 1, 0.1, 2, c_fa=5, bayes=True).decision == "defer"
    )


def test_causal_channel_guards_and_exact_receipts():
    ch = protocol.ChronologicalChannel()
    event = protocol.ChronologicalProbeEvent(
        "cycle0_anchor", (), 0, 1, {"acquisition": 2.5, "delay": 1}, "ref", (0, 1), 3, "v0", 4
    )
    raw = np.array([1.0])
    ch.log(event, raw)
    raw[0] = 5
    with pytest.raises(ValueError, match="available"):
        ch.read("ref", 0, 0)
    with pytest.raises(ValueError, match="Unlogged"):
        ch.read("past_waveform", 1, 0)
    with pytest.raises(ValueError, match="scope"):
        ch.read("ref", 1, 2)
    with pytest.raises(ValueError, match="parent"):
        ch.read("ref", 1, 0, parent_state_hash="v1")
    assert ch.read("ref", 1, 0)[0] == ch.read("ref", 2, 1)[0] == 1
    with pytest.raises(ValueError, match="duplicate"):
        ch.log(event, raw)
    local = replace(
        event,
        probe="hf_eis",
        evidence_id="local",
        shared_scope=(),
        indices=(1,),
        acquisition_time=2,
        availability_time=3,
        cost_components={"compute": 0.5},
    )
    ch.log(local, raw)
    with pytest.raises(ValueError, match="available"):
        ch.read("local", 2, 1)
    ch.log(
        replace(event, evidence_id="bad", acquisition_time=2, availability_time=2), raw, valid=False
    )
    with pytest.raises(ValueError, match="Invalidated"):
        ch.read("bad", 2, 1)
    assert ch.read("local", 3, 1)[0] == 5
    with pytest.raises(ValueError, match="backdated"):
        ch.read("ref", 2, 1)
    with pytest.raises(ValueError, match="Expired"):
        ch.read("ref", 4, 1)
    assert ch.cost_breakdown == {"acquisition": 5, "delay": 2, "compute": 0.5, "calls": 0}


def test_operational_and_proper_scores():
    assert protocol.multi_tariff_loss("accept", False) == (1, 5, 10)
    assert protocol.action_loss("reject", True) == 1
    assert protocol.action_loss("defer", False) == 0.25
    actions = [
        protocol.ActionDecision("accept", 0.05, (1, 2), 0),
        protocol.ActionDecision("reject", 0.75, (-2, -1), 0),
        protocol.ActionDecision("defer", 0.5, (-1, 1), 0),
    ]
    outcomes = [False, False, False]
    assert protocol.serious_false_acceptance_rate(actions, outcomes) == 1 / 3
    assert protocol.matched_coverage_risk(actions, outcomes, 1 / 3) == 1
    assert protocol.matched_coverage_risk(actions, outcomes, 2 / 3) == 0.5
    with pytest.raises(ValueError):
        protocol.matched_coverage_risk(actions, outcomes, 1)
    assert protocol.clopper_pearson_upper(0, 60) == pytest.approx(1 - 0.05 ** (1 / 60))
    paired = protocol.paired_cluster_bootstrap([1, 0, 0, 1], [0, 1, 1, 0], ["a", "a", "b", "b"])
    assert paired["clusters"] == 2 and paired["ci95"] == [0, 0]
    assert protocol.brier_score(0.75, False) == 0.0625
    forecast = protocol.PredictiveCommitment("probe", {"x": (1, 2), "y": (-1, 0)}, "miss", "null")
    scores = protocol.score_commitment(forecast, {"x": 1, "y": -2}, {"x": 0.75, "y": 0.25})
    assert scores == {"brier": 0.0625, "interval_coverage": 0.5}


def test_panel_exact_objective_and_risk_limit():
    local, via = [(0, 0.5), (0, 0.25)], [(0.1, 0), (1, 0)]
    plan = bounds.cost_sensitive_panel(local, via, 0.3)
    assert plan.buy_reference and plan.use_reference == (True, False)
    assert (plan.acquisition, plan.risk, plan.objective) == (0.4, 0.25, 0.65)
    assert not bounds.cost_sensitive_panel(local, via, 1e9).buy_reference
    hard = bounds.cost_sensitive_panel(local, via, 0.3, risk_limit=0.1)
    assert hard.risk_limit_feasible and hard.risk == 0 and hard.objective == 1.4
    fail = bounds.cost_sensitive_panel(local, via, 0.3, risk_limit=0.1, expired=True)
    assert not fail.risk_limit_feasible and not fail.buy_reference and fail.objective == 0.75


def test_sharing_ties_expiry_and_adaptive_gain():
    for rho in (1, 2, 2.5, 3, 4):
        row = bounds.verify_boundary1_exact_dp([1, 2, 0], rho, c_local=2)
        assert row["passed"] and row["joint_buy"] == (rho < 3)
        assert row["myopic_buy"] == (rho < 2) and row["reference_first_buy"]
        assert row["saving_vs_myopic"] == (2 * (3 - rho) if 2 <= rho < 3 else 0)
    for session in ({"valid": False}, {"expired": True}):
        row = bounds.verify_boundary1_exact_dp([1, 1], 0.01, **session)
        assert row["passed"] and row["dp_objective"] == 2 and not row["reference_first_buy"]
    gain = bounds.adaptive_vs_fixed([[0, 0], [2, 2]], 1, probabilities=[0.75, 0.25], c_local=2)
    assert gain["gain"] == gain["predicted_gain"] == 1.5


def test_g1a_v2_grid_and_pivotal_transfers():
    audit = bounds.run_g1a_v2_audit()
    json.dumps(audit, allow_nan=False)
    assert audit["passed"] and audit["v1"]["passed"]
    b1, b2 = audit["boundary1"], audit["boundary2"]
    assert b1["exhaustive_cases"] == 3060 and b1["exhaustive_mismatches"] == 0
    assert b1["straddling_cases"] > 0 and b1["max_adaptive_error"] < 1e-12
    assert {(r["K"], r["rho"]) for r in b1["grid"]} == {
        (k, rho) for k in (1, 2, 4, 8, 16, 32) for rho in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
    }
    for r in b1["grid"]:
        assert r["dp_objective"] == min(r["K"], r["rho"])
        assert r["joint_buy"] == (r["rho"] < r["K"])
        assert r["myopic_buy"] == (r["rho"] < 1)
    assert b2["dp_mismatches"] == 0 < b2["minimum_horizon_mismatches"] <= b2["horizon_mismatches"]
    assert len(b2["rows"]) == 36
    assert {r["H_pivot"] for r in b2["rows"] if r["H"] == 4} == {0, 1, 2, 4}
    assert {r["H"] for r in b2["rows"] if r["H_pivot"] == 2} == {2, 4, 8}
    for r in b2["rows"]:
        expected = r["d"] * r["H_pivot"] * (0.4 if r["c_d"] == 1 else 0.15)
        assert r["value"] == pytest.approx(expected, abs=1e-12)
        if not r["H_pivot"] or not r["d"]:
            assert r["value"] == 0
        assert r["buy"] == r["dp_buy"] == (expected > b2["test_cost"])
        outcomes = [[p] * r["H_pivot"] + [0.5] * (r["H"] - r["H_pivot"]) for p in (0.1, 0.9)]
        assert (
            policies.HegelDQDetV2.buy_explanation(
                [0.5] * r["H"],
                outcomes,
                [0.5, 0.5],
                [r["d"]] * r["H"],
                b2["test_cost"],
                c_d=r["c_d"],
            )
            == r["dp_buy"]
        )
    assert bounds.boundary2_evsi([0.5], [[0.1], [0.9]], [0.5, 0.5], [1]) == 0.15
    with pytest.raises(ValueError):
        bounds.boundary2_evsi([0.5], [[0.1], [0.7]], [0.5, 0.5], [1])


def test_independent_policies_and_exact_rollout():
    assert len(set(ALL_ARMS)) == 10
    assert all(arm.__bases__ == (policies.V2Policy,) for arm in ALL_ARMS)
    joint = policies.IndependentJointBayesV2()
    for n, rho in product((1, 2, 4, 8), bounds.TARIFFS):
        savings = [0.25 if i % 2 else 1.5 for i in range(n)]
        plan = joint.rollout([(s, 0.25) for s in savings], [(0.125, 0.125)] * n, rho)
        dp = bounds.verify_boundary1_exact_dp(savings, rho)
        assert plan.buy_reference == dp["joint_buy"]
        assert plan.objective == dp["dp_objective"] + 0.25 * n
    assert not joint.rollout([4, 4], [0, 0], 1, expired=True).buy_reference
    assert not policies.MyopicJointV2().rollout([1, 1], [0, 0], 1.5).buy_reference
    assert policies.ReferenceFirstV2().rollout([1, 1], [0, 0], 1e9).buy_reference


def test_shared_reference_once_and_exact_hierarchical_marginals():
    posterior = policies.IndependentJointBayesV2.posterior
    for n in (1, 2, 8, 32):
        fixture, _ = posterior(
            np.log([0.5, 0.5]), np.log([0.8, 0.2]), np.log([0.65, 0.33, 0.02]), np.zeros((n, 2, 3))
        )
        np.testing.assert_allclose(fixture, [0.8, 0.2], atol=1e-14)
    prior, ref = np.array([0.3, 0.7]), np.array([0.4, 0.6])
    law = np.array([[0.7, 0.28, 0.02], [0.5, 0.48, 0.02]])
    ll = np.array([[[0.2, 0.4, 0.6], [0.6, 0.5, 0.3]], [[0.7, 0.1, 0.6], [0.3, 0.9, 0.5]]])
    weights = np.zeros((2, 3, 3))
    for b, i, j in np.ndindex(weights.shape):
        weights[b, i, j] = prior[b] * ref[b] * law[b, i] * ll[0, b, i] * law[b, j] * ll[1, b, j]
    weights /= weights.sum()
    fixture, mechanisms = posterior(*map(np.log, (prior, ref, law, ll)))
    np.testing.assert_allclose(fixture, weights.sum((1, 2)), atol=1e-14)
    np.testing.assert_allclose(mechanisms, [weights.sum((0, 2)), weights.sum((0, 1))], atol=1e-14)
    assert (mechanisms[:, 2] > 0).all()


def test_joint_rollout_on_a_noisy_binary_reference_and_opposed_siblings():
    # For each signal one mechanism has posterior 7/8 and the other 1/8.
    # The third decision is independent of the shared fixture.
    local, via = policies.reference_risks(
        [0.5, 0.5], [[0.5, 0.0], [0.0, 0.5], [0.25, 0.25]], [[0.875, 0.125], [0.125, 0.875]]
    )
    np.testing.assert_array_equal(local, [0.25] * 3)
    np.testing.assert_array_equal(via, [0.125, 0.125, 0.25])
    for price in (0.0625, 0.125, 0.1875, 0.25, 0.5):
        dp = bounds.verify_boundary1_exact_dp(local - via, price)
        plan = policies.IndependentJointBayesV2.rollout(
            [(0, v) for v in local], [(0, v) for v in via], price
        )
        assert plan.buy_reference == dp["joint_buy"]
        assert plan.objective == sum(via) + dp["dp_objective"]
    with pytest.raises(ValueError):
        policies.reference_risks([0.5, 0.5], [[0.7, 0.1]], [[1], [1]])


@pytest.mark.parametrize(
    "arm", [policies.TemplateBaselineV2, policies.DeterministicGrammarSearchV2]
)
def test_verification_committed_before_waveform_with_independent_rejection(arm):
    benchmark = cb.build_twin(protocol.dev_data_dir())
    cal = v1.calibrate("twin", benchmark.calibration)
    e = next(e for e in benchmark.episodes if e.audit["protocol"] == "novel")
    probes = {key: x.copy() for key, x in e.probes.items()}
    probes["lf_eis"][4, 2] = 0.060 + 0j

    def evaluate():
        return policies.evaluate_v2(arm(), "twin", cal, replace(e, probes=probes))

    accepted = evaluate()
    assert accepted.cost_breakdown["calls"] == 0
    assert accepted.commitments[0].target_intervention == "pulse_vrp/4"
    assert accepted.transfer.unchanged_siblings == (0, 1, 2)
    assert accepted.transfer.affected_siblings == (3, 4, 5)
    if arm is policies.DeterministicGrammarSearchV2:
        assert "tau_s" in accepted.explanations[4].kinetic_estimate
    probes["pulse_vrp"][4, 3] += 0.1
    failed = evaluate()
    assert accepted.commitments == failed.commitments
    assert accepted.actions[4].decision == failed.actions[4].decision == "reject"
    assert failed.explanations[4].abstained and failed.transfer is None
    assert accepted.actions[:3] == failed.actions[:3]


def test_optical_vertical_abstains_independently_at_35_and_50_degrees():
    c = cb.build_optical(protocol.dev_data_dir()).calibration
    x = np.tile(np.linspace(-0.5, 0.5, 50), (2, 1))
    phase = np.deg2rad([[35], [50]])
    anchor = np.full_like(x, c["source_mean"] + c["dark1"])
    y = c["dark3"] + c["brightness"] * (
        c["extinction"] + (1 - c["extinction"]) * np.cos(x + phase) ** 2
    )
    probes = dict(
        crossed_angle_malus=np.stack([x, y], axis=-1),
        single_vis3=y[:, :1],
        upstream_vis1_anchor=anchor,
    )
    e = cb.Episode("test", "test", "polarizer", probes, (False, False), {})
    old, _ = frozen.evaluate(v1.AblationVertOnly(), "optical", c, e)
    assert old.decisions == (True, True)
    for fixed in (False, True):
        v = policies.evaluate_v2(
            policies.AblationVertOnlyV2(), "optical", c, e, fixed_transcript=fixed
        )
        assert all(a.decision == "defer" for a in v.actions)
        assert all(r.abstained and not r.structural_adequate for r in v.explanations)
        assert all("phase_rad" not in r.kinetic_estimate for r in v.explanations)
        full = policies.evaluate_v2(
            policies.HegelDQDetV2(), "optical", c, e, fixed_transcript=fixed
        )
        assert all(a.decision == "reject" for a in full.actions)


def test_optical_factorial_and_prospective_mixed_stress():
    report = policies.run_optical_v2_audit()
    json.dumps(report, allow_nan=False)
    assert report["v1_I_HV"] == 40 / 118
    for key in ("fixed_transcript", "end_to_end"):
        rows = report[key]
        costs = {r["cost"] for r in rows["totals"].values()}
        assert (len(costs) == 1) == (key == "fixed_transcript")
        f, h, v, n = [rows["totals"][cls.__name__]["loss"] for cls in policies.FACTORIAL]
        assert rows["I_HV"] == (h + v - f - n) / 118
        pol = rows["by_stratum"]["polarizer"]
        assert pol["AblationVertOnlyV2"]["serious"] == 0
        assert pol["AblationVertOnlyV2"]["deferred"] == 40
        assert pol["HegelDQDetV2"]["correct"] == 40
        assert all(r["forced"] == 0 for r in rows["totals"].values())
    stress = report["mixed"]
    assert stress["windows"] == stress["held_out_failures"] == stress["encoder_matches"] == 40
    assert stress["gain_only_concealed"] > 0
    for name in ("HegelDQDetV2", "IndependentJointBayesV2"):
        assert stress["results"][name]["confirmed_failure"] == 40
        assert stress["results"][name]["false_accept"] == 0


def test_battery_causal_replay_and_scoped_reference():
    b = policies.build_battery_v2()
    calibration = policies.calibrate_battery_v2(b.calibration)
    e = b.episodes[0]
    ch = protocol.ChronologicalChannel()
    v = policies.evaluate_battery_episode(
        policies.ReferenceFirstV2(), e, calibration, rho=2.5, channel=ch
    )
    assert len(v.actions) == len(v.commitments) == len(e.targets)
    assert [a.decision_time for a in v.actions] == list(range(len(e.targets)))
    assert sum(r.probe == "cycle0_anchor" for r in ch.events) == 1
    assert v.cost_breakdown == ch.cost_breakdown and ch.cost_breakdown["calls"] == 0
    with pytest.raises(ValueError, match="Expired"):
        ch.read("cycle0_anchor", len(e.targets), 0)
    cut = len(e.targets) // 2
    modified = {k: x.copy() for k, x in e.probes.items()}
    modified["hf_eis"][cut:] += 0.05
    altered = replace(e, probes=modified, targets=(None,) * len(e.targets), audit={})
    other = policies.evaluate_battery_episode(
        policies.ReferenceFirstV2(), altered, calibration, rho=2.5
    )

    def encode(commitments):
        return json.dumps(
            [asdict(x) for x in commitments], sort_keys=True, allow_nan=False
        ).encode()

    assert encode(v.commitments[:cut]) == encode(other.commitments[:cut])
    assert encode(v.commitments[cut:]) != encode(other.commitments[cut:])


@pytest.mark.parametrize(
    "cell,rho,n,count", [("Inst3-07", 10, 15, 4), ("Inst5-15", 20, 26, 4), ("Inst5-15", 20, 26, 1)]
)
def test_battery_future_capacity_sentinels_cannot_change_paid_prefix(cell, rho, n, count):
    manifest, dev, spectra = policies._battery_tables(protocol.dev_data_dir())
    before = policies._battery_benchmark(manifest, dev, spectra)
    episode = next(e for e in before.episodes if e.key == cell)
    assert len(episode.targets) == n
    last = episode.audit["cycles"][-count:]
    if cell == "Inst3-07":
        assert last[0] == 2600
    masked = dev.copy()
    masked.loc[(dev.cell == cell) & dev.nCycle.isin(last), ["Qcap_mAh", "SOH"]] = -1
    rebuilt = policies._battery_benchmark(manifest, masked, spectra)
    other = next(e for e in rebuilt.episodes if e.key == cell)
    assert other.audit["cycles"] == episode.audit["cycles"]
    assert all(y is not None for y in episode.targets[-count:])
    assert other.targets == episode.targets[:-count] + (None,) * count
    assert all(episode.probes[k].tobytes() == v.tobytes() for k, v in other.probes.items())
    c = policies.calibrate_battery_v2(before.calibration)

    def replay(cls, e):
        ch = protocol.ChronologicalChannel()
        verdict = policies.evaluate_battery_episode(cls(), e, c, rho=rho, channel=ch)
        receipts = [asdict(r) for r in ch.events if r.acquisition_time < n - count]
        return (
            json.dumps(receipts, sort_keys=True, allow_nan=False).encode(),
            policies._prefix_bytes(verdict, n - count),
        )

    for cls in ALL_ARMS:
        assert replay(cls, episode) == replay(cls, other)


@pytest.mark.parametrize(
    "cell,rho,n,start,count,frequency",
    [
        ("Inst3-07", 10, 15, 11, 4, 0.03),
        ("Inst5-15", 20, 26, 25, 1, 0.03),
        ("Inst3-07", 10, 15, 0, 1, 200.0),
    ],
)
def test_battery_spectrum_dropouts_are_local_to_paid_visits(cell, rho, n, start, count, frequency):
    manifest, dev, spectra = policies._battery_tables(protocol.dev_data_dir())
    before = policies._battery_benchmark(manifest, dev, spectra)
    episode = next(e for e in before.episodes if e.key == cell)
    visits = dev[(dev.cell == cell) & (dev.nCycle > 0) & (dev.SOC == 50)].sort_values("nCycle")
    assert len(visits) == len(episode.targets) == n
    dropped = range(start, start + count)
    column = manifest["frequencies_hz"].index(frequency)
    band = "lf_eis" if column < 3 else "hf_eis"
    damaged = spectra.copy()
    damaged[visits.index[dropped], column] = np.nan
    after = policies._battery_benchmark(manifest, dev, damaged)
    other = next(e for e in after.episodes if e.key == cell)
    assert other.audit["cycles"] == episode.audit["cycles"]
    assert other.targets == episode.targets
    c = policies.calibrate_battery_v2(before.calibration)

    def replay(cls, e):
        ch = protocol.ChronologicalChannel()
        verdict = policies.evaluate_battery_episode(cls(), e, c, rho=rho, channel=ch)
        receipts = [asdict(r) for r in ch.events if r.acquisition_time < start]
        prefix = json.dumps(receipts, sort_keys=True, allow_nan=False).encode()
        return verdict, ch, (prefix, policies._prefix_bytes(verdict, start))

    failures = 0
    for cls in ALL_ARMS:
        clean, _, prefix = replay(cls, episode)
        result, ch, changed_prefix = replay(cls, other)
        assert changed_prefix == prefix, cls.__name__
        assert len(result.actions) == len(result.commitments) == n
        queried = {r.acquisition_time for r in ch.events if r.probe == band}
        failed = queried.intersection(dropped)
        if not failed:
            assert result == clean
        for i, action in enumerate(result.actions):
            assert action.decision_time == i
            assert action.fail_closed_fallback == (i in failed)
            if i in failed:
                failures += 1
                assert action.decision == "defer" and result.explanations[i].abstained
                assert not result.commitments[i].signed_intervals
                if i == n - 1:
                    with pytest.raises(ValueError, match="Invalidated"):
                        ch.read(f"{band}/{i}", i, i)
            else:
                assert "capacity_mAh" in result.commitments[i].signed_intervals
    assert failures > 0


def test_battery_joint_reconditions_paid_history_once_at_delayed_anchor(monkeypatch):
    bench = policies.build_battery_v2()
    c = policies.calibrate_battery_v2(bench.calibration)
    episode = next(e for e in bench.episodes if e.key == "Inst4-07")
    references = []
    update = policies._battery_mixture

    def counted(c, observations, anchor, log_fixture, first_reference):
        if first_reference:
            references.append(anchor)
        return update(c, observations, anchor, log_fixture, first_reference)

    monkeypatch.setattr(policies, "_battery_mixture", counted)

    def replay(at):
        references.clear()
        arm = policies.IndependentJointBayesV2()
        arm.horizontal = False  # identical HF-only acquisitions in both replays
        times = iter(range(len(episode.targets)))
        rollout = arm.rollout
        arm.rollout = lambda *args: replace(rollout(*args), buy_reference=next(times) == at)
        ch = protocol.ChronologicalChannel()
        verdict = policies.evaluate_battery_episode(arm, episode, c, channel=ch)
        assert len(references) == 1
        assert [r.acquisition_time for r in ch.events if r.probe == "cycle0_anchor"] == [at]
        assert not any(r.probe == "lf_eis" for r in ch.events)
        return verdict

    early, delayed = replay(0), replay(2)
    assert early.commitments[0] != delayed.commitments[0]
    weight = early.explanations[2].fixture_state["anchor_weight"]
    assert 0 < weight < 1
    assert delayed.explanations[2].fixture_state == pytest.approx(
        early.explanations[2].fixture_state, abs=1e-9
    )
    np.testing.assert_allclose(
        delayed.commitments[2].signed_intervals["capacity_mAh"],
        early.commitments[2].signed_intervals["capacity_mAh"],
        rtol=0,
        atol=1e-9,
    )
    assert delayed.actions[2] == early.actions[2]


def test_battery_calibration_uses_first_measured_q0_for_capacity_change():
    bench = policies.build_battery_v2()
    q0 = {"Inst1-04": 2696.22, "Inst2-06": 2760.0, "Inst3-01": 2733.95, "Inst4-03": 2702.6}
    assert bench.calibration["q0_mAh"] == q0
    training = bench.calibration["training"]
    x = np.vstack([v1._features(probes["hf_eis"]) for probes, _ in training.values()])
    y = np.vstack(
        [np.column_stack((y, y[:, 0] - q0[cell])) for cell, (_, y) in training.items()]
    )
    c = policies.calibrate_battery_v2(bench.calibration)
    np.testing.assert_allclose(c["models"][False, 0].predict(x), v1._degradation_map(x, y)(x))


def test_battery_factorial_uses_same_inference_with_matched_switches():
    bench = policies.build_battery_v2()
    c = policies.calibrate_battery_v2(bench.calibration)
    for cls in policies.FACTORIAL[1:]:
        full = policies.HegelDQDetV2()
        full.horizontal, full.vertical = cls.horizontal, cls.vertical
        for episode in bench.episodes:
            assert policies.evaluate_battery_episode(
                full, episode, c, rho=10
            ) == policies.evaluate_battery_episode(cls(), episode, c, rho=10)


def test_battery_dev_grid_all_cells_and_arms():
    result = policies.run_battery_v2_audit()
    json.dumps(result, allow_nan=False)
    assert (result["cells"], result["checkups"], result["eligible"]) == (13, 375, 340)
    assert result["missing_labels"] == 4
    assert result["causal_invariance"] and result["prefix_mismatches"] == 0
    assert result["future_perturbation_checks"] == 13 * 8 * 6
    assert result["availability_checks"] == 13 * 8 * 6 and result["availability_mismatches"] == 0
    assert [r["rho"] for r in result["rows"]] == [0.5, 1.0, 2.5, 5.0, 10.0, 20.0]
    for row in result["rows"]:
        totals = row["totals"]
        assert set(totals) == {arm.__name__ for arm in policies.CAMPAIGN}
        assert totals["ReferenceFirstV2"]["references"] == 13
        assert row["full_minus_joint_loss"]["clusters"] == 13
        assert 0 < row["matched_coverage"] <= 1
        f, h, v, n = (totals[cls.__name__]["loss"] for cls in policies.FACTORIAL)
        assert row["I_HV"]["estimate"] == pytest.approx((h + v - f - n) / result["eligible"])
        for stats in totals.values():
            assert stats["eligible"] == 340 and stats["scheduled"] == 375
            assert stats["capacity_mAh"]["scored"] == stats["change_mAh"]["scored"] == 340
            assert stats["capacity_mAh"]["mae"] != stats["change_mAh"]["mae"]
            assert 0 <= stats["brier"] <= 1
    counts = [row["totals"]["IndependentJointBayesV2"]["references"] for row in result["rows"]]
    assert counts[0] > counts[-1]


def test_twin_joint_verdict_and_invalid_reference_fallback():
    b = cb.build_twin(protocol.dev_data_dir())
    c = v1.calibrate("twin", b.calibration)
    policy = policies.IndependentJointBayesV2()
    assert not policy.rollout([0.1, 0.2], [0, 0], 0.3).buy_reference
    regular = next(e for e in b.episodes if e.stratum == "combined_shift")
    n = len(regular.targets)
    first = policies.ReferenceFirstV2().infer("twin", n, c)
    assert next(first).probe == "reference_standard"
    verdict = policies.evaluate_v2(policy, "twin", c, regular)
    assert len(verdict.actions) == len(verdict.explanations) == len(verdict.commitments) == n
    assert verdict.transfer.affected_siblings == tuple(range(n))
    assert all("late" in report.kinetic_estimate for report in verdict.explanations)
    assert verdict.cost_breakdown["calls"] == 0
    json.dumps(asdict(verdict), allow_nan=False)
    gauge = next(e for e in b.episodes if e.stratum == "impossible_gauge")
    closed = policies.evaluate_v2(policy, "twin", c, gauge)
    assert all(a.fail_closed_fallback and a.decision == "defer" for a in closed.actions)
    assert not closed.commitments and closed.transfer is None


@pytest.mark.parametrize("rho", [None, 1e9])
def test_frozen_twin_gauge_abstains_even_without_buying_reference(rho):
    bench = cb.build_twin(protocol.dev_data_dir())
    c = v1.calibrate("twin", bench.calibration)
    gauges = [e for e in bench.episodes if e.stratum == "impossible_gauge"]
    for cls in ALL_ARMS:
        actions = []
        for e in gauges:
            # Strip all evaluator attribution and the unpaid reference at a
            # prohibitive tariff. ReferenceFirst still pays by design.
            probes = e.probes.copy()
            if rho is not None and cls is not policies.ReferenceFirstV2:
                del probes["reference_standard"]
            blind = replace(e, stratum="", audit={}, probes=probes)
            result = policies.evaluate_v2(cls(), "twin", c, blind, rho=rho)
            actions.extend(result.actions)
        assert len(actions) == 48
        assert all(a.decision == "defer" and a.fail_closed_fallback for a in actions)
