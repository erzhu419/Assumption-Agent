"""Dev controls invariants. All simulated tests use separate unit-test domains."""
from dataclasses import asdict, replace
import json
from math import inf

import numpy as np
import pytest

from hegel_ad import controls_eval as c
from hegel_ad.baselines import Calibration, Controller, MODELS, valid_candidates
from hegel_ad.bicycle2d import DEV_REGIMES, HORIZON, NOISE_BOUNDS, Environment, candidates
from hegel_ad.detection import innovation
from hegel_ad.evoad_adapted import EvoADAdapted
from hegel_ad.hegel_symbolic import GRID, measurement
from hegel_ad.residual_nn_mpc import MAX_FORECASTS, ResidualNNMPC
from hegel_ad.seeding import derive_seed, episode_seeds
from hegel_ad.shield import BACKUP_HORIZON_TICKS, backup_action, certify, score_grid


CAL = Calibration(NOISE_BOUNDS + (.05,), dict.fromkeys(GRID, 4.))
SEED = derive_seed("ctrl-unit", "seed", 0, "nn", "hidden")
NEW = (c.EVO, c.NN)


def world(key, family="nominal", **layout):
    sensor, traffic = episode_seeds("ctrl-unit", key, "scene")
    return Environment(DEV_REGIMES[family], seed=sensor, traffic_seed=traffic, **layout)


def make(method, *, trained=False):
    policy = c.controller(method, CAL, nn_seed=SEED)
    if trained:
        support = c.run_episode(policy, world("train", "delay", lead=(34., 10.)))
        c._finish(policy, support)
        policy.begin_episode()
    return policy


def test_seed_manifest_and_collision_rejection(monkeypatch):
    audit = c.verify_seeds()
    assert audit["episodes_by_split"] == {
        "ctrl-scale": 8, "ctrl-calibration": 304, "ctrl-retry": 32,
        "ctrl-transfer": 64, "ctrl-nominal": 32, "ctrl-fixture": 24}
    assert audit["unique_seeds"] == 995 and audit["collisions"] == 0
    assert c.N_DRAWS == 10_000 and c.ROUNDS == 4
    assert c.FAMILIES == ("low_mu_box", "low_mu_circle", "aggressive_cutin", "delay")
    assert c.N_RETRY == c.N_TRANSFER == len(c.FAMILIES) * 8
    tapes = [s for key in c._tapes() for s in episode_seeds(*key)]
    assert len(set(tapes)) == len(tapes) == audit["unique_channel_seeds"]
    for i in range(c.N_RETRY):
        layout = c.retry_layout(i)
        assert layout == c.retry_layout(i)
        assert 24. <= layout["lead"][0] <= 36. and 9. <= layout["lead"][1] <= 12.
    monkeypatch.setattr(c, "_nn_seed", lambda i: tapes[0])
    with pytest.raises(AssertionError, match="collision"):
        c.verify_seeds()


@pytest.mark.parametrize("method", NEW)
@pytest.mark.parametrize("trained", [False, True])
def test_identical_causal_prefix_predictions_and_actions(method, trained):
    a, b = [make(method, trained=trained) for _ in range(2)]
    worlds = [world("same", family, adjacent=(14., 15.))
              for family in ("nominal", "aggressive_cutin")]
    packets = [env.observe() for env in worlds]
    for t in range(5):
        assert packets[0] == packets[1]
        decisions = [p.decide(obs) for p, obs in zip((a, b), packets)]
        assert json.dumps(asdict(decisions[0])) == json.dumps(asdict(decisions[1]))
        for i, (env, policy, decision) in enumerate(zip(worlds, (a, b), decisions)):
            assert policy.audit.log[t] == decision.predictions
            assert all(pred.t == t + 1 for pred in decision.predictions)
            assert tuple(pred.model_id for pred in decision.predictions) == tuple(GRID)
            actions = valid_candidates(packets[i])
            assert decision.certificate == certify(
                packets[i], actions, policy._history[-2:], shield_regime="s0_fixed")
            packets[i] = env.step(decision.action, decision.requested)
            policy.observe(packets[i])
    assert packets[0].neighbors != packets[1].neighbors


@pytest.mark.parametrize("method", NEW)
def test_cold_parent_and_previous_backup_expiry(method):
    env = world("obstruction", lead=(70., 17.), adjacent=(22., 18.))
    policy = make(method)
    parent = Controller(c.BASE, CAL, shield_regime=c.SHIELD)
    start = packet = env.observe()
    for t in range(BACKUP_HORIZON_TICKS + 1):
        d, p0 = policy.decide(packet), parent.decide(packet)
        assert replace(d, witnesses=p0.witnesses) == p0
        if not t:
            first = d
            assert len(candidates(packet)) == 7
            assert d.action in d.certificate.certified_actions
        elif t < BACKUP_HORIZON_TICKS:
            assert d.fallback_source == "certified_backup"
            assert d.action == backup_action(first.certificate, first.action, start, packet)
        else:
            assert d.fallback_source == "minimum_risk" and d.action.mode == "hard_brake"
        arrived = env.step(d.action, d.requested)
        packet = replace(arrived, neighbors=((8., 0., -10., 0.), arrived.neighbors[1]))
        policy.observe(packet)
        parent.observe(packet)


def test_evaluator_counts_witnesses_on_identical_cold_prefixes():
    episodes = {method: c.run_episode(make(method), world("same", "low_mu_box"))
                for method in (c.BASE, *NEW, c.BAYES)}
    parent = episodes[c.BASE]
    counts = parent["one_step_witness_ticks"]
    assert counts["full_grid"]["observational"] == parent["ticks"]
    assert counts["full_grid"]["safe"] >= counts["full_grid"]["decision_relevant"] > 0
    assert counts["active_set"] == dict(observational=0, safe=0, decision_relevant=0)
    assert counts["eligible_path2"] == counts["executed_probes"] == 0
    for method in NEW:
        assert episodes[method]["commands_sha256"] == parent["commands_sha256"]
        assert episodes[method]["one_step_witness_ticks"] == counts

    bayes = episodes[c.BAYES]["one_step_witness_ticks"]
    assert bayes["full_grid"] == bayes["active_set"]
    assert bayes["active_set"]["decision_relevant"] > bayes["eligible_path2"] == 6
    assert bayes["executed_probes"] == episodes[c.BAYES]["probes"] == 1


@pytest.mark.parametrize("method", NEW)
def test_no_installation_during_unfinished_episode(method):
    policy = make(method)
    env = world("partial")
    decision = policy.decide(env.observe())
    with pytest.raises(ValueError):
        policy.decide(env.observe())
    policy.observe(env.step(decision.action, decision.requested))
    if method == c.NN:
        with pytest.raises(ValueError):
            policy.finish_support("partial")
        assert np.count_nonzero(policy.predict_residual(env.observe(), decision.action)) == 0
    else:
        for u in (0., .8, float("nan")):
            with pytest.raises(ValueError):
                policy.finish_episode(u)
        assert not policy.memory


def test_scalar_champion_is_strict_and_memory_disjoint():
    retry, transfer = EvoADAdapted(CAL), EvoADAdapted(CAL)
    # Synthetic scalar feedback isolates ties and regressions from the planner.
    for utility, upgrade in ((.5, True), (.5, False), (.3, False), (.8, True)):
        retry.begin_episode()
        old = retry.memory
        outcome = c.run_episode(retry, world("repeat", lead=(90., 18.), adjacent=(50., 18.)))
        assert outcome["ticks"] == HORIZON and retry.memory is old
        assert retry.finish_episode(utility) is upgrade
        assert (retry.memory is old) == (not upgrade)
        assert len(retry.memory) == HORIZON
        for j, item in enumerate(retry.memory):
            assert len(item) == 5 and item.step_t == j
            assert item.realized_score == max(.5, utility)
            assert np.linalg.norm(item.scene_key) == pytest.approx(1.)
        assert not transfer.memory
        with pytest.raises(ValueError):
            retry.finish_episode(utility)
    hits, missing = retry._retrieve([retry.memory[3].scene_key, -np.array(retry.memory[3].scene_key)])
    assert hits[0][0] == pytest.approx(1.) and hits[0][1].step_t == 3
    assert 1 <= len(hits) <= 5 and all(s >= .8 for s, _ in hits)
    assert not missing and retry.refined_ticks > 0
    c._finish(transfer, c.run_episode(transfer, world("different")))
    original = transfer.memory
    retry.reset_memory()
    assert not retry.memory and not retry._attempts and retry._keys is None
    assert transfer.memory is original and original
    transfer.begin_episode()
    c.run_episode(transfer, world("unseen"))
    assert transfer.memory is original


def test_residual_trained_once_with_frozen_nontrivial_corrections():
    net = make(c.NN, trained=True)
    assert isinstance(net, ResidualNNMPC) and MAX_FORECASTS <= 7 * len(GRID)
    params = net._readout.copy()
    assert np.array_equal(params, make(c.NN, trained=True)._readout)
    packet = world("forecast").observe()
    actions = valid_candidates(packet)
    nominal = score_grid(packet, actions, MODELS)[0]
    assert any(np.linalg.norm(net.predict_residual(packet, a)) > 0. for a in actions)
    assert net.refine(packet, actions, (), nominal) != nominal
    c.run_episode(net, world("frozen-test", "low_mu_circle"))
    assert np.array_equal(net._readout, params) and not net._readout.flags.writeable
    with pytest.raises(ValueError, match="frozen"):
        net.finish_support("test", terminal=True)


def test_paired_resampling_stratifies_whole_scenes_and_gate_fails_closed():
    strata = c.FAMILIES * 8
    boot = c.PairedBootstrap("ctrl-unit", strata)
    assert boot.indices.shape == (10_000, 32)
    effects = [.25, .5, .75, 1.] * 8
    assert boot.estimate(effects) == dict(mean=.625, ci95_low=.625, ci95_high=.625)
    assert boot.estimate(effects, c.FAMILIES[1])["ci95_high"] == .5
    with pytest.raises(ValueError):
        boot.estimate(effects[:-1])
    for low in (-.1, 0., .00001):
        verdict = c.retry_gate({"ci95_low": low})
        assert verdict["evoad_retry_positive_control_passed"] is (low > 0)
        assert verdict["negative_transfer_conclusion_blocked"] is (low <= 0)
        assert (verdict["status"] == "EVOAD_RETRY_POSITIVE_CONTROL_FAILED") is (low <= 0)


def test_always_trigger_does_not_rewrite_alarm_or_router():
    calibration = replace(CAL, thresholds=dict.fromkeys(GRID, inf))
    updates = []
    for arm in (c.HEGEL, c.A1):
        policy = c.controller(arm, calibration)
        row = c.run_episode(policy, world("no-alarm"))
        updates.append(c._finish(policy, row))
        assert policy.audit.alarm_t is None and row["alarm_t"] is None
    assert [u["triggered"] for u in updates] == [False, True]
    assert updates[0]["replay_steps"] == 0 < updates[1]["replay_steps"]


def test_final_tick_selection_uses_sealed_forecasts_without_replay():
    p = make(c.A4)
    support = c.run_episode(p, world("final", "delay"))
    expected = tuple(pred.model_id for pred in p.audit.log[-1]
                     if max(map(abs, innovation(pred, measurement(p.trace[-1].arrived)))) <= 4.)
    update = c._finish(p, support)
    assert update["replay_steps"] == 0 and update["final_tick_selections"] == 1
    assert update["hypotheses"] == expected and expected


def test_single_support_arms_and_unexercised_flags(monkeypatch):
    monkeypatch.setattr(c, "TRANSFER", "ctrl-unit-transfer")
    monkeypatch.setattr(c, "NOMINAL", "ctrl-unit-nominal")
    row = c.transfer_stream((3, CAL))
    assert set(row["methods"]) == {*c.METHODS, *c.ABLATIONS}
    assert set(row["support_seeds"]).isdisjoint(row["test_seeds"])
    flags = c.activation_report([row], [c._nominal_trigger((0, CAL))])
    for arm in (c.A2, c.A3, c.A5):
        assert flags[arm]["unexercised_in_single_support"]
        assert row["methods"][arm]["warm"] == row["methods"][c.HEGEL]["warm"]
    assert flags[c.A3]["branch_events"] == 0
    assert flags[c.A3]["mechanism_tested"] == (
        "Hegel-No-Guard (context guard disabled; branch construction retained)")
    assert flags[c.A4]["events"] == 1
    assert flags[c.A1]["nominal"]["always_trigger_rate"] == 1.
    assert flags[c.A1]["shifted"]["always_trigger_rate"] == 1.


def test_contaminated_provisional_rebuild_and_guard_are_separate(monkeypatch):
    monkeypatch.setattr(c, "FIXTURE", "ctrl-unit-fixture")
    row = c.contamination_fixture((0, CAL))
    before, after = row["before"], row["after"]
    full = after[c.HEGEL_FULL]
    assert before[c.HEGEL_FULL]["branch_events"] == 1
    assert before[c.A3]["guard_ticks"] == 0
    assert full["revoked_count"] > 0 and full["rebuild_steps"] > 0
    assert full["provisional"] and not full["wrong_source_live"]
    assert after[c.A5]["wrong_source_live"] and after[c.FLAT_ORIGINAL]["wrong_source_live"]
    assert after[c.A5]["test"] == before[c.HEGEL_FULL]["test"]


def test_a2_bypasses_rejection_but_honors_raw_withdrawal_and_expiry():
    for arm in (c.HEGEL, c.A2):
        policy = make(arm)
        support = c.run_episode(policy, world("train", "delay", lead=(34., 10.)))
        assert c._finish(policy, support)["provisional"]
        lib = policy.library
        active = lib.active()
        assert len(active) > 1
        # A failed independent check in this unit fixture only. Transfer itself
        # has no admission attempts, hence no opportunity for this difference.
        assert not lib.gate.commit({}, {"nominal": {"n": -1.}}, {"t": -1.})
        assert lib.active() == (active if arm == c.A2 else ("nominal",))
        policy.notify_invalid("support")
        assert lib.active() == ("nominal",)
    trial = make(c.A2, trained=True)
    assert len(trial.library.active()) > 1
    trial.begin_episode()
    assert trial.library.active() == ("nominal",)


def test_a2_new_provisional_expires_after_earlier_rejection_and_withdrawal():
    policy = make(c.A2)
    lib = policy.library
    c.run_episode(policy, world("train", "delay", lead=(34., 10.)))
    assert policy.finish_support("first")
    assert not lib.gate.commit({}, {"nominal": {"n": -1.}}, {"t": -1.})
    policy.notify_invalid("first")
    assert lib.active() == ("nominal",)

    policy.begin_episode()
    c.run_episode(policy, world("new-support", "delay", lead=(34., 10.)))
    assert policy.finish_support("second")
    policy.begin_episode()
    assert len(lib.active()) > 1
    policy.begin_episode()
    assert lib.gate.commit_attempts == 1 and lib.gate.provisional is None
    assert lib.active() == ("nominal",)


def test_full_retry_report_distinguishes_strict_best_from_last(monkeypatch):
    monkeypatch.setattr(c, "RETRY", "ctrl-unit-retry")
    streams = [c.retry_scene((i, CAL)) for i in range(len(c.FAMILIES))]
    summary = c.retry_report(streams)
    for s in streams:
        scores = [r["u"] for r in s["rounds"]]
        assert s["parent_utilities"] == [scores[0]] * 4
        assert s["best_round"] == scores.index(max(scores))
        assert s["final_u"] == max(scores)
    assert summary["overall"]["round_means"][-1] == np.mean([s["rounds"][-1]["u"] for s in streams])
    assert summary["overall"]["evoad_retry_final"] == np.mean([s["final_u"] for s in streams])
    assert summary["overall"]["last_attempt_delta_descriptive"]["mean"] == np.mean(
        [s["rounds"][-1]["u"] - s["parent"]["u"] for s in streams])
    for s in streams:
        s["final_u"] = s["parent"]["u"]
        s["best_round"] = 0
        s["rounds"] = [s["parent"]] * 4
    failed = c.retry_report(streams)
    assert failed["status"] == c.FAILURE and failed["negative_transfer_conclusion_blocked"]
