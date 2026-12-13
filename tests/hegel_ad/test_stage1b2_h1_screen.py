"""Prospective H1 invariants. Simulations here use only independent fixture tapes."""

from dataclasses import asdict, replace
import json
from math import pi
from random import Random

import numpy as np
import pytest
import torch

from hegel_ad import h1_screen as h, neural_heads as neural
from hegel_ad.baselines import nominal_step
from hegel_ad.bicycle2d import SUBSTEPS, Environment, Model, advance
from hegel_ad.hegel_symbolic import measurement
from hegel_ad.seeding import derive_seed, episode_seeds


SEEDS = episode_seeds("h1-test", "fixture", 0)


def test_nominal_only_splits_and_disjoint_tapes():
    plan = h.design()
    counts = {"h1-train": 120, "h1-scale": 32, "h1-cal": 199,
              "h1-nom-eval": 400, "h1-shift": 128}
    assert {split: len(rows) for split, rows in plan.items()} == counts
    assert h.FAMILIES == ("low_mu_box", "low_mu_circle", "aggressive_cutin", "delay")
    seeds = set()
    for split, rows in plan.items():
        shifted = split == "h1-shift"
        families = h.FAMILIES if shifted else ("nominal",)
        n = 32 if shifted else counts[split]
        assert {(r.family, r.index) for r in rows} == {
            (family, i) for family in families for i in range(n)}
        for row in rows:
            assert row.seeds == episode_seeds(split, row.family, row.index)
            seeds.update(row.seeds)
            if shifted:
                seed = derive_seed("h1-shift-onset", row.family, row.index, "clock", "onset")
                assert row.onset == Random(seed).choice((6, 8, 10, 12))
            else:
                assert row.onset is None
    assert len(seeds) == 1758
    audit = h.verify_seeds(plan)
    assert audit["unique_channel_seeds"] == 1758 and audit["collisions"] == 0
    assert audit["episodes_by_split"] == counts
    with pytest.raises(ValueError):
        h.Trial("h1-train", "delay", 0)
    with pytest.raises(AssertionError):
        h.verify_seeds({**plan, "h1-train": plan["h1-train"][:1] * 120})


@pytest.fixture(scope="module")
def nominal():
    return h.run_onset_episode(*SEEDS).trace


@pytest.fixture(scope="module")
def heads(nominal):
    return tuple(neural.fit_head(m, [nominal], epochs=1) for m in range(5))


def test_bootstrap_by_episode_and_frozen_repeatable_heads(nominal, heads):
    samples = [neural.bootstrap_indices(m, 120) for m in range(5)]
    assert len(set(samples)) == 5
    for m, (sample, head) in enumerate(zip(samples, heads, strict=True)):
        assert sample == neural.bootstrap_indices(m, 120)
        assert len(sample) == 120 and len(set(sample)) < 120 and set(sample) <= set(range(120))
        assert not head.training and not any(p.requires_grad for p in head.parameters())
    assert len({next(head.parameters()).numpy().tobytes() for head in heads}) == 5
    again = neural.fit_head(0, [nominal], epochs=1)
    for name, value in heads[0].state_dict().items():
        assert torch.equal(value, again.state_dict()[name])


def test_causal_features_and_wrapped_delta_targets(nominal):
    step = nominal[3]
    p, a = step.packet, step.action
    history = tuple(s.action for s in nominal[:3])
    x = neural.features(p, a, history)
    assert len(x) == 22
    assert x == neural.features(replace(p, x=1000., t=20), a, history[-2:])
    assert x[-6:] == tuple(v for act in (a, *history[-2:])
                           for v in (act.accel_mps2, act.steer_or_lane))
    assert neural.features(p, a, ())[-4:] == (0.,) * 4
    wrap = replace(step, packet=replace(p, psi=pi - .01),
                   arrived=replace(step.arrived, psi=-pi + .02))
    _, delta = next(neural.training_rows([wrap]))
    assert len(delta) == 9 and delta[2] == pytest.approx(.03)


@pytest.mark.parametrize("family,onset", zip(h.FAMILIES, (6, 8, 10, 12)))
def test_invisible_onset_and_common_passive_policy(nominal, family, onset):
    trace = h.run_onset_episode(*SEEDS, family, onset).trace

    def prefix_bytes(steps):
        return json.dumps([asdict(s) for s in steps[:onset]], sort_keys=True).encode()

    assert prefix_bytes(trace) == prefix_bytes(nominal)
    assert trace[onset].action == nominal[onset].action
    history, backup = (), None
    for step in trace:
        action, backup = nominal_step(step.packet, history[-2:], backup, shield_regime="s0_fixed")
        assert action == step.action == step.arrived.receipts[-1].post_shield_action
        history += (action,)
    if family == "aggressive_cutin":
        # The bounded lateral acceleration changes speed by -2.5 * 0.2 m/s.
        v = measurement(trace[onset].arrived)[8]
        assert v - measurement(nominal[onset].arrived)[8] == pytest.approx(-.5)


def test_delay_switch_carries_real_pre_onset_commands(nominal):
    shifted = h.run_onset_episode(*SEEDS, "delay", 8)
    env = Environment(seed=SEEDS[0], traffic_seed=SEEDS[1])
    for step in nominal[:8]:
        env.step(step.action)
    # Five substeps of delay require one command from t=6 and three from t=7.
    state = env.state
    for u in (nominal[6].action,) + (nominal[7].action,) * (SUBSTEPS - 1):
        state = advance(state, (u.accel_mps2, u.steer_or_lane), Model(delay=.25))
    env.step(nominal[8].action)
    env.state = state
    assert shifted.trace[8].arrived.ego == env.observe().ego
    assert shifted.trace[8].arrived.ego != nominal[8].arrived.ego
    assert shifted.physical_divergence


def test_prefix_invariance_and_arrival_alignment(nominal, heads):
    scale = (.1,) * 9
    full = h.score_trace(nominal, heads, scale, scale)
    assert len(full) == len(nominal)
    for detector in h.DETECTORS:
        curve = [tick.scores[detector] for tick in full]
        assert curve == sorted(curve)
    assert h.score_trace(nominal[:8], heads, scale, scale) == full[:8]
    # Only alter y_9. The t=8 forecasts (including spread) are already sealed.
    edited = replace(nominal[8], arrived=replace(nominal[8].arrived, y=1000.))
    other = h.score_trace((*nominal[:8], edited), heads, scale, scale)
    assert other[:8] == full[:8]
    assert other[8].disagreement == full[8].disagreement
    assert other[8].scores[h.DISAGREE] == full[8].scores[h.DISAGREE]
    for detector in (h.PHYS, h.SURPRISE):
        assert other[8].scores[detector] > full[8].scores[detector]


def test_circular_yaw_and_population_spread():
    values = np.zeros((5, 9))
    values[:, 0] = np.arange(5)
    values[:, 2] = (pi - .02, pi - .01, pi, -pi + .01, -pi + .02)
    mean, spread = h.ensemble_moments(values)
    assert mean[0] == 2. and abs(mean[2]) == pytest.approx(pi)
    assert spread[0] == pytest.approx(2 ** .5)
    assert spread[2] == pytest.approx(.01 * 2 ** .5)


def test_common_innovation_windows_and_standardized_spread(monkeypatch, nominal):
    def fixed_errors(trace, heads):
        for step in trace:
            x, *rest = measurement(step.arrived)
            spread = np.zeros(9)
            spread[:2] = (4., 3. if step.packet.t == 0 else 1.)
            yield step, (x - 1., *rest), (x - 2., *rest), spread

    monkeypatch.setattr(h, "_forecasts", fixed_errors)
    ticks = h.score_trace(nominal[:17], (), (1.,) * 9, (2.,) + (1.,) * 8)
    for t, tick in enumerate(ticks, 1):
        expected = 4. if t >= 16 else 2. if t >= 4 else 1.
        assert tick.scores[h.PHYS] == pytest.approx(expected)
        assert tick.scores[h.SURPRISE] == pytest.approx(expected)
        assert tick.disagreement == (3. if t == 1 else 2.)
        assert tick.scores[h.DISAGREE] == 3.


def test_exact_190th_whole_episode_threshold_and_strict_exceedance():
    maxima = [{d: i + j for j, d in enumerate(h.DETECTORS)} for i in range(199, 0, -1)]
    assert h.calibrate(maxima) == {d: 190 + j for j, d in enumerate(h.DETECTORS)}
    with pytest.raises(ValueError):
        h.calibrate(maxima[:-1])
    assert h.first_alarm([190., 190.], 190.) is None
    assert h.first_alarm([190., 191., 192.], 190.) == 2


@pytest.mark.parametrize("tau,end,failure,pre,censored,hit5,hit_any", [
    (8, 30, False, True, False, False, False),
    (9, 30, False, False, False, True, True),
    (13, 14, True, False, False, True, True),
    (14, 30, False, False, False, False, True),
    (None, 7, True, False, True, False, False),
    (10, 10, True, False, True, False, False),
    (None, 30, False, False, False, False, False),
])
def test_first_alarm_and_terminal_censoring(tau, end, failure, pre, censored, hit5, hit_any):
    result = h.classify(tau, 8, end, failure)
    assert result["pre_onset_fa"] == pre and result["censored"] == censored
    assert result["hit5"] == hit5 and result["hit_any"] == hit_any
    assert result["lead_ticks"] == (tau - 8 if hit_any else None)


def test_consensus_uses_local_spread_and_independent_error_evidence():
    key = "unanimous_neural_consensus_error"
    # A large pre-onset peak cannot determine post-onset local consensus.
    peak = h.Tick(dict.fromkeys(h.DETECTORS, 100.), 100., 100.)
    quiet = h.Tick(peak.scores, 2., 4.)
    prefix = [peak] * 8 + [quiet] * 4
    assert not h.consensus_error(prefix, 8, 2., True)[key]
    assert not h.consensus_error(prefix + [quiet, peak], 8, 2., False)[key]
    assert h.consensus_error(prefix + [quiet], 8, 2., True)[key]
    assert h.consensus_error(prefix + [replace(quiet, error_norm=4.1)], 8, 2., False)[key]
    assert not h.consensus_error(prefix + [peak], 8, 2., True)[key]


def test_far_gate_exact_counts_out_of_400():
    for a, b, expected in ((20, 16, True), (20, 15, False), (21, 20, False), (0, 0, True)):
        assert h.far_matched(a, b) == h.far_matched(b, a) == expected


def test_paired_stratified_percentile_bootstrap():
    a = np.arange(128).reshape(4, 32) % 3 == 0
    b = np.arange(128).reshape(4, 32) < 40
    assert tuple(h.stratified_ci(a, a)) == (0., 0.)
    seed = derive_seed("h1-bootstrap", "hit5", 0, "paired", "stratified")
    draws = np.random.default_rng(seed).integers(32, size=(10000, 4, 32))
    delta = a.astype(int) - b.astype(int)
    counts = sum(delta[j, draws[:, j]].sum(axis=1) for j in range(4))
    expected = np.quantile(counts / 128, [.025, .975])
    assert h.stratified_ci(a, b) == pytest.approx(expected)
    with pytest.raises(ValueError):
        h.stratified_ci(a[:-1], b[:-1])


def test_superiority_needs_both_matching_and_a_positive_lower_endpoint():
    outcomes = {d: {"hit5": d != h.DISAGREE} for d in h.DETECTORS}
    groups = {family: [{"detectors": outcomes}] * 32 for family in h.FAMILIES}
    pairs = h.comparisons(groups, {h.PHYS: 16, h.DISAGREE: 20, h.SURPRISE: 15})
    passed = pairs["h1_beats_disagreement"]
    assert passed["far_matched"] and passed["superiority_claim_allowed"]
    tied = pairs["h1_beats_surprise"]
    assert tied["far_matched"] and tied["ci95_low"] == 0.
    assert not tied["superiority_claim_allowed"]
    blocked = pairs["surprise_beats_disagreement"]
    assert blocked["status"] == "UNMATCHED" and not blocked["far_matched"]
    assert blocked["ci95_low"] == 1. and not blocked["superiority_claim_allowed"]


def test_no_dropping_misses_and_separate_lead_distributions():
    def row(alarm, end=30, failure=False):
        result = h.classify(alarm, 8, end, failure)
        return {"detectors": dict.fromkeys(h.DETECTORS, result)}

    summary = h.summarize([row(8), row(None, 10, True), row(11), row(15)])
    for stats in summary.values():
        assert stats["n"] == 4 and stats["pre_onset_fa"] == stats["censored"] == 1
        assert stats["hit5_rate"] == .25 and stats["hit_any_rate"] == .5
        assert stats["lead_ticks"] == dict(q1=4., median=5., q3=6., iqr=2.)
        assert stats["hit5_lead_ticks"]["median"] == 3.
