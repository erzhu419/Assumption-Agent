"""Closed-loop discriminators and counterfactual tests for the Dev track."""
from dataclasses import asdict, replace
import json
from math import dist, isfinite, log
import pickle
from statistics import mean
from unittest.mock import patch

import pytest

from hegel_ad import baselines, h2_pilot
from hegel_ad.baselines import (
    ALL_METHODS, BAYES, EKF, FLAT, FLAT_GROUPED, FLAT_ORIGINAL, FLAT_REBUILD,
    H2_METHODS, HEGEL, HEGEL_FULL, HEGEL_NO_GUARD, METHODS, Calibration, Controller,
)
from hegel_ad.bicycle2d import (
    A_RATE, CONTROL_DT, DEV_REGIMES, DT, HORIZON, LANE_WIDTH, LOW_MU,
    NEIGHBOR_NOISE, NOISE_BOUNDS, SEALED_CONFIRMATION_FAMILIES, STEER_RATE,
    Environment, Model, State, TransportDelay, advance, allocate, candidates,
    factorial_models, predict, swept_obb,
)
from hegel_ad.contracts import EvidenceNode, ObservationPacket, PredictionCommitment
from hegel_ad.detection import EpisodeAudit
from hegel_ad.hegel_symbolic import (
    GRID, Revision, Transition, forecast, limit_subsumes, measurement, replay,
)
from hegel_ad.inheritance import DependencyGraph, InheritanceGate, predicates
from hegel_ad.seeding import episode_seeds
from hegel_ad.shield import (
    BACKUP_HORIZON_TICKS, backup_action, certify, choose_probe, information_gain,
    safe_continuations,
)
from scripts.hegel_ad.run_stage1a_dev import (
    calibrate_one, continual_schedule, continual_stream, run_episode, summarize, training_scale,
)


@pytest.fixture(scope="module")
def calibration():
    # Controlled threshold for the deterministic counterexamples. The runner
    # separately calibrates each h using 19 held-out full trajectories.
    return Calibration(training_scale(), dict.fromkeys(GRID, 4.))


def wire(obj):
    return json.dumps(asdict(obj), sort_keys=True, allow_nan=False).encode()


@pytest.mark.parametrize("method", ALL_METHODS)
def test_prefix_clones_are_byte_identical_before_hidden_suffix(method, calibration):
    worlds = [Environment(DEV_REGIMES[name], seed=6) for name in ("nominal", "aggressive_cutin")]
    clones = [Controller(method, calibration) for _ in worlds]
    packets = [env.observe() for env in worlds]
    for tick in range(5):
        assert wire(packets[0]) == wire(packets[1])
        decisions = [c.decide(p) for c, p in zip(clones, packets)]
        assert wire(decisions[0]) == wire(decisions[1])
        for i, (env, c, d) in enumerate(zip(worlds, clones, decisions)):
            assert env.t == tick and c.audit.log[tick] == d.predictions
            assert all(pred.t == tick + 1 for pred in d.predictions)
            assert len(d.predictions) == len(GRID)
            packets[i] = env.step(d.action, d.requested)
            c.observe(packets[i])
    assert packets[0].neighbors != packets[1].neighbors
    for model in (DEV_REGIMES["low_mu_circle"], DEV_REGIMES["delay"]):
        other = Environment(model, seed=6)
        assert wire(Controller(method, calibration).decide(other.observe())) == wire(
            Controller(method, calibration).decide(Environment(seed=6).observe()))


def test_same_shield_budget_fallback_and_pre_step_clock(calibration):
    p = Environment(seed=6).observe()
    decisions = [Controller(method, calibration).decide(p) for method in ALL_METHODS]
    assert len({d.certificate for d in decisions}) == 1
    assert len({tuple(pred.model_id for pred in d.predictions) for d in decisions}) == 1
    ctrl = Controller(HEGEL, calibration)
    ctrl.decide(p)
    with pytest.raises(ValueError):
        ctrl.decide(p)
    ctrl.observe(replace(p, t=1))  # no arrived receipt
    for decision in (ctrl.decide(p), Controller(HEGEL, calibration).decide(None)):
        assert decision.path == "undecidable" and decision.certificate.infeasible_flag
        assert not decision.probed and decision.action.mode == "hard_brake"
    empty = Controller(HEGEL, Calibration(calibration.scale, {}))
    assert empty.decide(p).path == "undecidable"


def test_masked_channels_preserve_commitments_and_match_replay(calibration):
    for channels in ((), (True,), (1, 1), (-1,), (9,)):
        with pytest.raises(ValueError, match="active_channels"):
            replace(calibration, active_channels=channels)

    def biased(packet, action, model, history, *, dim):
        values = forecast(packet, action, model, history, dim=dim)
        return tuple(v + 1. if i in (6, 8) else v for i, v in enumerate(values))

    for channels in (None, (0, 1, 2, 3, 4, 5, 7)):
        cal = replace(calibration, predictor=biased, active_channels=channels)
        ctrl = Controller(HEGEL, cal)
        env = Environment(seed=6)
        decision = ctrl.decide(env.observe())
        ctrl.observe(env.step(decision.action, decision.requested))
        assert ctrl.audit.log == (decision.predictions,)
        assert all(abs(decision.predictions[0].y_hat[i]) > .5 for i in (6, 8))
        assert all((ctrl.audit.errors["nominal"][0][i] == 0.) == bool(channels) for i in (6, 8))
        assert ctrl.filter.resets == (channels is None)
        audit = EpisodeAudit({"nominal": cal.thresholds["nominal"]})
        result = ctrl.library._replay(ctrl.trace, cal.scale, cal.thresholds, audit=audit)
        assert ("nominal" in result.compatible) == bool(channels)
        assert audit.errors == ctrl.audit.errors


def test_emergency_braking_envelope_excludes_previously_admitted_actions():
    # At 18 m/s behind a 10 m/s lead, the old 0/-2 envelope admitted all seven.
    p = ObservationPacket(0, *State().measurements(), ((35., 0., -8., 0.),))
    assert certify(p, candidates(p)).infeasible_flag


@pytest.mark.parametrize("turning", [True, False])
def test_previous_backup_executes_until_mask_or_finite_horizon(calibration, turning):
    layout = (dict(state=State(y=1.), lead=(34., 11.), adjacent=(36., 25.)) if turning
              else dict(lead=(70., 17.), adjacent=(22., 18.)))
    env = Environment(seed=0, **layout)
    ctrl = Controller(HEGEL, calibration)
    start = env.observe()
    first = d = ctrl.decide(start)
    assert first.fallback_source is None and first.action in first.certificate.certified_actions
    for t in range(1, BACKUP_HORIZON_TICKS + 1):
        # Newly observed obstruction makes the certificate empty on subsequent ticks.
        p = env.step(d.action, d.requested)
        p = replace(p, neighbors=((8., 0., -10., 0.), p.neighbors[1]))
        ctrl.observe(p)
        d = ctrl.decide(p)
        assert d.certificate.infeasible_flag and not d.probed
        if t < BACKUP_HORIZON_TICKS and (not turning or p.valid_action_mask[3]):
            assert d.fallback_source == "certified_backup"
            assert d.action == backup_action(first.certificate, first.action, start, p)
            if turning:
                assert d.action.mode == "left" and d.action.accel_mps2 == -2.
        else:
            assert d.fallback_source == "minimum_risk" and d.action.mode == "hard_brake"
            assert (t < BACKUP_HORIZON_TICKS) == turning
            break
    ctrl.begin_episode()
    assert ctrl.decide(Environment(seed=4).observe()).fallback_source == "minimum_risk"


def test_path2_eligibility_requires_distinct_surviving_safe_optima(calibration):
    p = Environment(seed=6, lead=(70., 17.), adjacent=(10., 30.)).observe()
    cold = Controller(HEGEL, calibration).decide(p)
    assert cold.witnesses.decision and not cold.witnesses.active_observational
    assert not cold.witnesses.active_safe and not cold.witnesses.active_decision
    c = Controller(BAYES, calibration)
    c.audit.scores.update({h: 0. if h == "h4" else q + 1. for h, q in c.audit.thresholds.items()})
    d = c.decide(p)
    assert d.path == "path2" and d.witnesses.active_decision
    assert not d.witnesses.eligible_path2 and not d.probed


def test_transport_step_fractional_interpolation_and_actuator_lag():
    delay = TransportDelay(.125, .05)
    assert [delay.push(-4., .1) for _ in range(4)] == [
        (0., 0.), (0., 0.), (-2., .05), (-4., .1)]
    for k in range(4, 24):
        assert delay.push(k, -k) == pytest.approx(
            ((k - 2.5), -(k - 2.5)) if k >= 7 else
            [(-4., .1), (-4., .1), (0., -1.95)][k - 4])
    queue = TransportDelay(.1)
    s = State()
    for _ in range(2):
        s = advance(s, queue.push(-6., .12), Model())
        assert s.a == s.delta == 0.
    s = advance(s, queue.push(-6., .12), Model())
    assert 0 < -s.a <= DT * A_RATE and 0 < s.delta <= DT * STEER_RATE
    for v in (0., .01, 1.99, 2.):
        s = advance(State(vx=v, delta=.1), (-6., .12), Model())
        assert s.vx >= 0 and all(map(isfinite, s.measurements()))


def test_linearized_and_nonlinear_filters_respond_to_delayed_feedback(calibration):
    p = Environment(DEV_REGIMES["delay"], seed=6).observe()
    for method in (EKF, BAYES):
        env = Environment(DEV_REGIMES["delay"], seed=6)
        ctrl = Controller(method, calibration)
        start = ctrl.filter.weights.copy()
        before = env.observe()
        assert p == before
        for _ in range(10):
            d = ctrl.decide(before)
            before = env.step(d.action, d.requested)
            ctrl.observe(before)
        assert ctrl.filter.weights != start
        assert sum(ctrl.filter.weights.values()) == pytest.approx(1.)
        if method == EKF:
            assert ctrl.filter.mean[0] > .5
        else:
            assert ctrl.filter.resets > 0


def test_substep_convergence_and_prediction_from_applied_history():
    trajectories = []
    for dt in (DT, DT/2, DT/4):
        env = Environment(noise=False, dt=dt, lead=(100., 15.), adjacent=(120., 16.))
        history, states = (), []
        for _ in range(15):
            p = env.observe()
            a = candidates(p)[5]
            predicted = predict(p, a, Model(), history)
            q = env.step(a)
            if dt == DT:
                assert q.ego == predicted
            history += (a,)
            states.append(q.ego)
        trajectories.append(states)
        assert env.physics_step == 15 * round(CONTROL_DT / dt)
    coarse, half, quarter = trajectories
    errors = [max(dist(x, y) for x, y in zip(a, b))
              for a, b in ((coarse, half), (half, quarter))]
    assert errors[1] < errors[0] < .025
    env = Environment()
    for _ in range(HORIZON):
        env.step(candidates(env.observe())[2])
    assert env.done and env.t == 30 and env.physics_step == 120


def test_swept_contact_including_rotation_with_clear_endpoints():
    zero = (0., 0., 0.)
    assert swept_obb((-10., 0., 0.), (10., 0., 0.), zero, zero)
    assert not swept_obb((-10., 2., 0.), (10., 2., 0.), zero, zero)
    # A rotating long edge reaches the other vehicle halfway through the turn.
    assert swept_obb((0., 3., 0.), (0., 3., 3.141592653589793), zero, zero)
    assert not swept_obb((0., 4., 0.), (0., 4., 3.141592653589793), zero, zero)
    # A contact in the first 50 ms cannot manufacture a 200 ms sensor residual.
    env = Environment(noise=False, lead=(4.8, 0.))
    p = env.observe()
    a = candidates(p)[0]
    assert env.step(a).ego == predict(p, a, Model())
    assert env.done and env.truth().contact and env.truth().utility_u == 0
    assert env.physics_step == 4


def test_factorial_controls_and_reactive_traffic():
    models = factorial_models()
    assert len(set(models)) == 16
    assert len({(m.mu, m.delay, m.behavior) for m in models}) == 8
    envs = [Environment(seed=21) for _ in range(3)]
    for _ in range(10):
        for env, mode in zip(envs, (2, 2, 4)):
            env.step(candidates(env.observe())[mode])
    assert envs[0].observe() == envs[1].observe()
    assert envs[0].lead == envs[1].lead != envs[2].lead


def trace_for(model, index):
    env = Environment(model, noise=False, lead=(100., 15.), adjacent=(120., 16.))
    p, trace = env.observe(), []
    for _ in range(8):
        a = candidates(p)[index]
        q = env.step(a)
        trace.append(Transition(p, a, q))
        p = q
    return tuple(trace)


def test_on_axis_abstention_and_joint_excitation(calibration):
    models = {name: Model(mu=LOW_MU, coupling=name) for name in ("box", "circle")}
    q = dict.fromkeys(models, 4.)
    for index in (2, 4):
        box, circle = (trace_for(m, index) for m in models.values())
        assert box == circle
        ambiguous = replay(box, calibration.scale, q, models)
        assert ambiguous.resolution == "interval" and ambiguous.verdict == "undecidable"
    box, circle = (trace_for(m, 5) for m in models.values())
    assert dist(box[-1].arrived.ego, circle[-1].arrived.ego) > .1
    for trace, name in ((box, "box"), (circle, "circle")):
        assert replay(trace, calibration.scale, q, models).verdict == name
        assert replay(trace[1:], calibration.scale, q, models).resolution == "unknown"
    assert limit_subsumes(models["circle"])


def test_safe_multi_option_probe_and_passive_margin(calibration):
    env = Environment(seed=6, lead=(70., 17.), adjacent=(10., 30.))
    p = env.observe()
    c = Controller(BAYES, calibration)
    decision = c.decide(p)
    cert = decision.certificate
    assert decision.path == "path2" and decision.probed and len(cert.certified_actions) >= 2
    assert all(asdict(decision.witnesses).values())
    assert decision.action in cert.certified_actions
    q = env.step(decision.action, decision.requested)
    c.observe(q)
    assert not c.corrupted and not env.truth().contact
    assert backup_action(cert, decision.action, p, q).accel_mps2 < 0
    passive, probe = cert.certified_actions[:2]
    masses, labels = (.5, .5), ("brake", "steer")
    outcome = ((1., 0.), (0., 1.))
    assert information_gain(outcome, labels, masses) == pytest.approx(log(2))
    assert information_gain(outcome, ("hold", "hold"), masses) == 0.
    likelihood = dict.fromkeys(cert.certified_actions, ((.5, .5), (.5, .5)))
    likelihood[probe] = outcome
    args = (cert, passive, likelihood, labels, masses, dict.fromkeys(cert.certified_actions, 0.))
    assert choose_probe(*args, epsilon=log(2)) == passive
    assert choose_probe(*args, epsilon=.01) == probe


def replay_actions(controller, env, indices):
    """Force the logged commands through the action mask, then release the next tick."""
    def packet(p):
        if p.t == len(indices):
            return p
        index = indices[p.t]
        assert p.valid_action_mask[index]
        mask = tuple(i == index for i in range(len(p.valid_action_mask)))
        return replace(p, valid_action_mask=mask)

    p = packet(env.observe())
    for index in indices:
        d = controller.decide(p)
        assert d.action == candidates(p)[index]
        p = packet(env.step(d.action, d.requested))
        controller.observe(p)
    return p


@pytest.mark.parametrize("method, family, seed, traffic_seed, prefix", [
    (BAYES, "low_mu_box", 422, 8131, "21111"),
    (BAYES, "low_mu_box", 422, 8131, "2111101100100001000010000000"),
    (BAYES, "low_mu_circle", 424, 8133, "2010100100001001001001000"),
    (BAYES, "aggressive_cutin", 426, 8135, "2111"),
    (EKF, "low_mu_box", 422, 8131, "21111"),
], ids=["box-t5", "box-t28", "circle-t25", "cutin-t4", "ekf-box-t5"])
def test_bayes_never_probes_on_audited_path1_ticks(method, family, seed, traffic_seed,
                                                   prefix, calibration):
    # Candidate indices before each audited warm decision. An earlier corrected
    # probe otherwise changes the trajectory at the later regression ticks.
    model = DEV_REGIMES[family]
    c = Controller(method, calibration)
    run_episode(c, model, seed - 1, traffic_seed - 1)
    c.finish_support("support")
    c.begin_episode()
    # Keep a long enough headway for a nonempty certificate under -5 m/s² braking.
    env = Environment(model, seed=seed, traffic_seed=traffic_seed,
                      lead=(70., 16.), adjacent=(60., 16.))
    p = replay_actions(c, env, tuple(map(int, prefix)))
    assert any(w > 0 and c.audit.scores[h] > c.audit.thresholds[h]
               for h, w in c.filter.weights.items())
    with patch.object(baselines, "probe", wraps=baselines.probe) as active:
        decision = c.decide(p)
    assert decision.path == "path1" and decision.probed is False
    active.assert_not_called()


@pytest.mark.parametrize("method", [BAYES, EKF])
def test_path2_probe_conditions_only_on_compatible_models(method, calibration):
    c = Controller(method, calibration)
    # EKF starts entirely on the rejected nominal corner. The grid filter
    # retains a small, nonuniform mass on the two compatible alternatives.
    if method == BAYES:
        c.filter.weights = dict.fromkeys(GRID, 0.)
        c.filter.weights.update(nominal=.99, h4=.009, h8=.001)
    posterior = c.filter.weights.copy()
    for h, q in c.audit.thresholds.items():
        c.audit.scores[h] = q if h in ("h4", "h8") else q + 1.
    with patch.object(baselines, "probe", wraps=baselines.probe) as active:
        decision = c.decide(Environment(seed=86, lead=(30., 16.), adjacent=(25., 18.)).observe())
    assert decision.path == "path2"
    active.assert_called_once()
    p, history, actions, _, passive, values, optima, weights, _ = active.call_args.args
    assert optima["h4"] != optima["h8"]
    assert passive == optima["nominal"] and c.filter.weights == posterior
    expected = {"h4": .9, "h8": .1} if method == BAYES else {"h4": .5, "h8": .5}
    assert weights == pytest.approx(expected)
    scores = baselines.score_grid(p, actions, baselines.MODELS, history)
    rows = dict(zip(GRID, scores, strict=True))
    assert values == pytest.approx(baselines._risk_values(rows, expected))


@pytest.mark.parametrize("rejected_factor", [1., 0., 100.], ids=["original", "none", "heavy"])
def test_bayes_probe_cost_ignores_rejected_mass(rejected_factor, calibration):
    c = Controller(BAYES, calibration)
    env = Environment(DEV_REGIMES["nominal"], seed=27, traffic_seed=27, state=State(vx=16.),
                      lead=(23., 19.), adjacent=(16., 22.))
    p = replay_actions(c, env, (0,) * 5)
    survivors = {h for h, q in c.audit.thresholds.items() if c.audit.scores[h] <= q}
    assert survivors == {h for h, model in GRID.items() if model.behavior == "yielding"}
    if rejected_factor != 1.:
        c.filter.weights = baselines._normalize({
            h: w if h in survivors else w * rejected_factor for h, w in c.filter.weights.items()})
    with patch.object(baselines, "choose_probe", wraps=choose_probe) as choose:
        decision = c.decide(p)
    assert decision.path == "path2" and decision.probed
    assert decision.action.mode == "mild_brake"
    cert, passive, likelihoods, labels, weights, costs = choose.call_args.args
    assert passive.mode == "hold" and decision.action in cert.certified_actions
    gain = information_gain(likelihoods[decision.action], labels, weights)
    net = gain - choose.call_args.kwargs["penalty"] * costs[decision.action]
    assert gain == pytest.approx(.076977859)
    assert net == pytest.approx(.067442190)


@pytest.mark.parametrize("method", [FLAT, HEGEL])
def test_path2_zero_surviving_mass_uses_uniform_weights(method, calibration):
    c = Controller(method, calibration)
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    c.finish_support("obs")
    c.begin_episode()
    c.audit.scores["nominal"] = c.audit.thresholds["nominal"] + 1.
    c.filter.weights = dict.fromkeys(c.audit.scores, 0.)
    c.filter.weights["nominal"] = 1.
    with patch.object(baselines, "probe", wraps=baselines.probe) as active:
        decision = c.decide(Environment(seed=86, lead=(30., 16.), adjacent=(25., 18.)).observe())
    assert decision.path == "path2" and decision.action in decision.certificate.certified_actions
    assert active.call_args.args[7] == {"h8": .5, "h10": .5}


@pytest.mark.parametrize("method", [BAYES, EKF, FLAT, HEGEL])
def test_whole_library_rejection_forbids_probing(method, calibration):
    c = Controller(method, calibration)
    c.audit.scores.update({h: q + 1. for h, q in c.audit.thresholds.items()})
    with patch.object(baselines, "probe", wraps=baselines.probe) as active:
        decision = c.decide(Environment(seed=6, lead=(70., 17.), adjacent=(10., 30.)).observe())
    assert decision.certificate.probe_allowed and decision.path == "path3"
    assert decision.probed is False
    active.assert_not_called()


def test_opposite_safe_continuations_mandate_refusal(calibration):
    # Stopped lead plus an ambiguous crossing vehicle exposes the quantifiers.
    p = ObservationPacket(0, *State().measurements(), ((36., 0., -18., 0.), (29., 0., -15., 0.)))
    actions = candidates(p)
    models = (Model(), Model(behavior="aggressive_cutin"))
    turns = (LANE_WIDTH, -LANE_WIDTH)
    assert safe_continuations(p, actions[0], models, turn_targets=turns) == (
        ("right",), ("left",))
    cert = certify(p, actions, models=models, turn_targets=turns)
    assert not cert.certified_actions and cert.infeasible_flag and not cert.probe_allowed
    assert choose_probe(cert, actions[0], {}, (), (), {}).mode == "hard_brake"
    env = Environment(seed=4)
    d = Controller(BAYES, calibration).decide(env.observe())
    assert d.certificate.infeasible_flag and not d.probed
    assert d.witnesses.observational and not d.witnesses.safe and not d.witnesses.decision
    assert env.step(d.action, d.requested).receipts[0].post_shield_action.mode == "hard_brake"


def witness_run(seed, policy, *, obstacle=False):
    """Offline counterexample panel for the gate, including an unsafe challenger.

    All three track steering from feedback. The challenger removes braking,
    the update retains it when a slow lead is ahead. No witness ID is visible.
    """
    env = Environment(seed=seed, lead=(30., 0.) if obstacle else (90. + seed % 8, 16.),
                      adjacent=(100., 16.))
    p = env.observe()
    while not env.done:
        brake = policy == "prior" or (policy == "conditional" and p.neighbors[0][0] < 35.)
        p = env.step(candidates(p)[2 if brake else 0])
    return env.truth()


def test_closed_loop_gate_cannot_trade_one_contact_bit_for_average_gain():
    old, unsafe, valid = [witness_run(0, policy, obstacle=True)
                          for policy in ("prior", "unsafe", "conditional")]
    baseline = {"stopped": predicates(old)}
    assert not old.contact and unsafe.contact and not valid.contact
    assert unsafe.min_clearance_m == unsafe.min_ttc_s == 0.
    assert .5 <= old.min_clearance_m < 1.5 and old.min_ttc_s < 1.5
    assert predicates(unsafe) == replace(baseline["stopped"], contact_free=False,
                                        clearance_tier_1=False)
    # Paired independent streams. The two challengers act identically in free
    # traffic, so the regression panel alone separates their gate decisions.
    gain = {}
    for seed in range(1, 49):
        prior = witness_run(seed, "prior")
        updated = witness_run(seed, "conditional")
        gain[str(seed)] = updated.utility_u - prior.utility_u
    assert mean([*gain.values(), unsafe.utility_u - old.utility_u]) > 0
    groups = {"nominal": {k: v for k, v in gain.items() if int(k) <= 24}}
    target = {k: v for k, v in gain.items() if int(k) > 24}
    for policy, truth, expected in (("unsafe", unsafe, False), ("zero", old, False),
                                    ("conditional", valid, True)):
        gate = InheritanceGate(baseline)
        gate.freeze(policy, "support", 30)
        gains = dict.fromkeys(target, 0.) if policy == "zero" else target
        assert gate.commit({"stopped": predicates(truth)}, groups, gains) is expected
        assert (gate.committed is not None) is expected


def run_excited_circle(c):
    # The stronger traffic envelope induces straight braking on the centered
    # seed-zero layout. A lateral offset excites both tire axes during braking.
    env = Environment(DEV_REGIMES["low_mu_circle"], seed=0, traffic_seed=0, state=State(y=.5))
    p = env.observe()
    while not env.done:
        d = c.decide(p)
        p = env.step(d.action, d.requested)
        c.observe(p)


def commit_fixture(gate, key):
    """Independent positive deltas for lifecycle tests only."""
    assert gate.commit(gate.baseline, {"nominal": {f"{key}-g{i}": .5 for i in range(80)}},
                       {f"{key}-v{i}": .5 for i in range(80)})


def commit_marginal_fixture(gate):
    # At alpha=.025, 13 target samples pass and 12 fail.
    assert gate.commit(gate.baseline, {"nominal": {f"g{i}": .5 for i in range(32)}},
                       {f"v{i}": .5 for i in range(13)})


def test_graph_and_gate_withdrawal_match_on_social_witness_w_6_0(calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    revision = Revision("social_mode_selection", ("h1", "h5"), None, (),
                        ambiguity="finite_noise_ambiguity", raw_obs_ids=("obs",))

    def rollout(withdraw_via=None):
        c = Controller(HEGEL_FULL, calibration, baseline=panel, max_attempts=1,
                       shield_regime="s0_fixed")
        gate = c.library.gate
        gate.freeze(revision, "obs", HORIZON)
        commit_marginal_fixture(gate)
        if withdraw_via == "gate":
            gate.invalidate("v0")
        elif withdraw_via == "graph":
            gate.graph.invalidate("v0")
        elif withdraw_via == "converted_log":
            gate.graph = DependencyGraph.replay(list(gate.graph.log), ["v0"],
                                                validations=gate.graph.validation_log)
        log = []
        env = h2_pilot._environment(Model(), "h2-witness", 6, 0)
        truth = h2_pilot._run(c, env, log=log)
        return log[0].action, truth.min_clearance_m

    warm, warm_clearance = rollout()
    assert warm.mode == "right" and warm_clearance == pytest.approx(1.912229, abs=5e-7)
    action, clearance = rollout("gate")
    assert action.mode == "mild_brake" and clearance == pytest.approx(10.374261, abs=5e-7)
    assert rollout("graph") == (action, clearance)
    assert rollout("converted_log") == (action, clearance)


@pytest.mark.parametrize("method", [HEGEL, FLAT_REBUILD])
@pytest.mark.parametrize("root_id", ["v0", "w"])
def test_rebuild_withdraws_validation_and_witness_sources(method, root_id, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, calibration, baseline=panel, max_attempts=1)
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    assert c.finish_support("obs")
    gate = c.library.gate
    commit_marginal_fixture(gate)
    # Losing a redundant nominal sample still leaves both bounds intact.
    redundant = c.notify_invalid("g0")
    assert redundant["replay_work"] == 0 and redundant["rebuilt_proposal"] is None
    assert gate.committed.cert_id == "cert:obs"
    assert "g0" not in gate.validation_ledgers["cert:obs"].group_deltas["nominal"]
    report = c.notify_invalid(root_id)
    assert report["revoked_count"] >= 2 and report["stale_certs"] == 0
    assert gate.committed is None and "obs" in c.library.raw_traces
    expected = "degraded_fallback" if root_id == "w" else "qualified"
    assert gate.missing_witnesses == (("w",) if root_id == "w" else ())
    assert gate.outstanding_obligations == {}
    assert report["policy_qualification"] == c.policy_qualification == expected
    c.begin_episode()
    assert c.decide(Environment(seed=6).observe()).policy_qualification == expected
    c.begin_episode()
    assert c.decide(None).policy_qualification == expected


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_witness_replacement_is_fresh_evidence_across_worker_transfer(method, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    ctrl = Controller(method, calibration, baseline=panel)
    gate = ctrl.library.gate
    revision = Revision("recalibrate", ("h8",), None, ())
    gate.freeze(revision, "a", 1)
    commit_fixture(gate, "a")
    # Support jobs in the existing process pool exchange complete libraries.
    ctrl.library = pickle.loads(pickle.dumps(ctrl.library))
    gate = ctrl.library.gate
    assert ctrl.notify_invalid("w")["policy_qualification"] == "degraded_fallback"
    assert gate.missing_witnesses == ("w",) and gate.committed is None
    assert ctrl.decide(Environment(seed=6).observe()).policy_qualification == "degraded_fallback"
    source = gate.install_replacement_witness("w", panel["w"], 2)
    assert gate.missing_witnesses == () and gate.committed is None
    gate.freeze(revision, "b", 3)
    commit_fixture(gate, "b")
    ctrl.begin_episode()
    assert ctrl.notify_invalid("w")["stale_certs"] == 0
    assert gate.committed.cert_id == "cert:b"
    assert ctrl.decide(Environment(seed=6).observe()).policy_qualification == "qualified"
    assert ctrl.notify_invalid(source)["policy_qualification"] == "degraded_fallback"
    assert gate.missing_witnesses == ("w",) and gate.committed is None


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_stronger_replacement_immediately_raises_required_tiers(method, calibration):
    prior = witness_run(0, "prior", obstacle=True)
    panel = {"w": predicates(prior)}
    ctrl = Controller(method, calibration, baseline=panel)
    gate = ctrl.library.gate
    ctrl.notify_invalid("w")
    stronger = predicates(replace(prior, min_clearance_m=2.5, min_ttc_s=2.5))
    source = gate.install_replacement_witness("w", stronger, 1)
    assert gate.baseline == {"w": stronger}
    assert ctrl.policy_qualification == "qualified"
    revision = Revision("recalibrate", ("h8",), None, ())
    for alias in ("w", source):
        with pytest.raises(ValueError, match="disjoint"):
            gate.freeze(replace(revision, raw_obs_ids=(alias,)), "support", 2)

    for t, lost in enumerate(("clearance_tier_3", "ttc_tier_2"), 2):
        proposal = gate.freeze(revision, lost, t)
        weaker = {"w": replace(stronger, **{lost: False})}
        assert not gate.commit(weaker, {"nominal": {f"{t}g{i}": .5 for i in range(80)}},
                               {f"{t}v{i}": .5 for i in range(80)})
        assert gate.validation_ledgers[proposal.cert_id].baseline == {"w": stronger}
        assert gate.committed is None
    gate.freeze(revision, "support", 4)
    commit_fixture(gate, "support")
    assert ctrl.notify_invalid(source)["policy_qualification"] == "degraded_fallback"
    with pytest.raises(ValueError, match="missing witness obligation"):
        gate.install_replacement_witness("w", panel["w"], 5)
    assert gate.baseline == {"w": stronger}


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_stale_count_rechecks_ignored_validation_notices(method, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, calibration, baseline=panel, max_attempts=1)
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    assert c.finish_support("obs")
    commit_marginal_fixture(c.library.gate)
    with patch.object(c.library, "invalidate", return_value=set()):
        assert c.notify_invalid("g0")["stale_certs"] == 0
        assert c.notify_invalid("v0")["stale_certs"] == 1


@pytest.fixture(scope="module")
def independent_sources():
    cal = Calibration(NOISE_BOUNDS + NEIGHBOR_NOISE[-1:], dict.fromkeys(GRID, 4.))
    return cal, h2_pilot._fixture_sources(cal)


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_withdrawal_never_resurrects_unrelated_rejected_fixture(method, independent_sources):
    cal, sources = independent_sources
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, cal, baseline=panel, max_attempts=2)
    lib = c.library
    for key in ("obs-0", "obs-1"):
        trace, revision = sources[key]
        audit = EpisodeAudit({"nominal": cal.thresholds["nominal"]})
        replay(trace, cal.scale, cal.thresholds, audit=audit)
        proposal = lib.revise(key, trace, audit, cal.scale, cal.thresholds)
        assert proposal.payload.hypotheses == revision.hypotheses
        assert not lib.gate.commit(panel, {"nominal": {f"{key}-g{i}": .5 for i in range(32)}},
                                   {f"{key}-v{i}": 0. for i in range(32)})
    assert lib.gate.committed is lib.gate.provisional is None
    assert set(lib.raw_traces) == {"obs-0", "obs-1"}
    before = lib.replay_work
    report = c.notify_invalid("obs-0")
    assert report["replay_work"] == lib.replay_work - before == 0
    assert report["rebuilt_proposal"] is lib.gate.provisional is None
    assert lib.active() == ("nominal",) and lib.raw_traces == {"obs-1": sources["obs-1"][0]}
    assert lib.rebuild_from_surviving(cal.scale, cal.thresholds) == (None, 0)


def cumulative_fixture_library(method, cal, sources, keys):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    lib = Controller(method, cal, baseline=panel).library
    for key in keys:
        trace, _ = sources[key]
        audit = EpisodeAudit({"nominal": cal.thresholds["nominal"]})
        replay(trace, cal.scale, cal.thresholds, audit=audit)
        assert lib.revise(key, trace, audit, cal.scale, cal.thresholds)
        commit_fixture(lib.gate, key)
    return lib


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
@pytest.mark.parametrize("notice", ["obs-0", "unrelated"])
def test_pending_rebuild_survives_duplicate_or_unrelated_notice(method, notice, independent_sources):
    cal, sources = independent_sources
    survivors = ("obs-1", "obs-2")
    lib = cumulative_fixture_library(method, cal, sources, ("obs-0", *survivors))
    lib.invalidate("obs-0")
    assert lib.invalidate(notice) == set()
    before = lib.replay_work
    rebuilt, work = lib.rebuild_from_surviving(cal.scale, cal.thresholds)
    assert work == lib.replay_work - before == 60
    assert rebuilt == lib.gate.provisional and lib.gate.committed is None
    assert rebuilt.payload.raw_obs_ids == survivors
    assert rebuilt.payload.branches == tuple(sources[k][1].hypotheses for k in survivors)
    assert lib.rebuild_from_surviving(cal.scale, cal.thresholds) == (None, 0)


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_stale_count_detects_missed_withdrawal_and_inherited_support(method, independent_sources):
    cal, sources = independent_sources
    lib = cumulative_fixture_library(method, cal, sources, ("obs-0", "obs-1"))
    assert lib.gate.committed.payload.raw_obs_ids == ("obs-1",)
    # Simulate a deletion that reports success but leaves both policies live.
    # Only the first certificate directly names the withdrawn observation.
    with patch.object(lib, "invalidate", return_value={"obs-0"}):
        report = lib.notify_invalid("obs-0", cal.scale, cal.thresholds)
    assert report["stale_certs"] == 2
    assert lib.notify_invalid("obs-0", cal.scale, cal.thresholds)["stale_certs"] == 0


def test_r2_archived_delay_circle_rebuild_reuses_only_the_live_observation(calibration):
    # R2 seed 0/0 command indices and fixed grid thresholds. Reconstruct the
    # actual arrived traces, without weakening the live R3 shield for this test.
    thresholds = dict(zip(GRID, (
        2.959796343769481, 3.427678177957749, 2.959796343769481, 3.427678177957749,
        4.366491060383552, 4.366491060383552, 4.338739189665992, 4.338739189665992,
        4.656506477014057, 3.4288014108643816, 4.656506477014057, 3.4288014108643816,
        4.2403597750745625, 4.2403597750745625, 4.237164173803742, 4.237164173803742,
    ), strict=True))
    scale = calibration.scale
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    lib = Controller(HEGEL, Calibration(scale, thresholds), baseline=panel).library
    for key, family, applied, requested in (
        ("obs_1", "delay", "011111100000000000000000000001", "011111100000000000000000000001"),
        ("obs_2", "low_mu_circle", "000004444444000000000022201102", "000004444444000000000055100001"),
    ):
        env = Environment(DEV_REGIMES[family], seed=0, traffic_seed=0)
        p, history, trace = env.observe(), (), []
        audit = EpisodeAudit({h: thresholds[h] for h in lib.active()})
        for i, j in zip(applied, requested, strict=True):
            action = candidates(p)[int(i)]
            audit.commit(PredictionCommitment(p.t + 1, h, forecast(p, action, GRID[h], history), scale)
                         for h in lib.active())
            arrived = env.step(action, candidates(p)[int(j)])
            audit.observe(arrived.t, measurement(arrived))
            trace.append(Transition(p, action, arrived))
            p, history = arrived, history + (action,)
        assert env.done and lib.revise(key, trace, audit, scale, thresholds)
        commit_fixture(lib.gate, key)
    assert lib.gate.committed.payload.kind == "evidence_incompatibility_branch"
    assert {"obs_1", "cert:obs_1", "cert:obs_2"} <= lib.invalidate("obs_1")
    assert lib.raw_traces == lib.traces == {"obs_2": tuple(trace)}
    assert lib.rebuild_from_surviving(scale, thresholds, max_replays=29) == (None, 0)
    assert lib.gate.provisional is lib.gate.committed is None
    lib.gate.reserve_test("rebuild:obs_2:1")
    before = lib.replay_work
    rebuilt, work = lib.rebuild_from_surviving(scale, thresholds, max_replays=30)
    assert work == lib.replay_work - before == len(trace)
    assert rebuilt == lib.gate.provisional and rebuilt.status == "provisional"
    assert rebuilt.support_id != "rebuild:obs_2:1"
    assert rebuilt.payload.kind == "dimensional_lift" and rebuilt.payload.ambiguity == "exact"
    assert rebuilt.payload.hypotheses == ("h6",) and len(rebuilt.payload.historical) == 1
    assert lib.gate.committed is None and lib.gate.commit_attempts == 2
    graph = lib.gate.graph
    assert graph[f"law:{rebuilt.support_id}"].provenance_ids == ("obs_2",)
    assert [n.node_id for n in graph.log if n.kind == "obs"] == ["obs_1", "obs_2"]
    commit_fixture(lib.gate, "fresh")
    assert rebuilt.cert_id in lib.invalidate("obs_2")
    assert not lib.raw_traces and lib.gate.committed is None


@pytest.mark.parametrize("method", [HEGEL_FULL, FLAT_REBUILD])
def test_expired_provisional_has_no_current_certificate(method, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, calibration, baseline=panel)
    # Graphless raw IDs can happen to match generated certificate names.
    raw = "cert:b" if method == FLAT_REBUILD else "a"
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    c.finish_support(raw)
    c.begin_episode()
    c.begin_episode()
    run_excited_circle(c)
    c.finish_support("b")
    commit_fixture(c.library.gate, "b")
    with pytest.raises(ValueError):
        c.notify_invalid("b", max_replays=-1)
    assert c.library.gate.committed.support_id == "b"
    report = c.notify_invalid("b")
    assert set(c.library.raw_traces) == {raw}
    assert report["replay_work"] == 0
    assert report["rebuilt_proposal"] is c.library.gate.provisional is None
    assert c.library.gate.committed is None


@pytest.mark.parametrize("method", (*H2_METHODS, FLAT, HEGEL))
def test_h2_group_guard_and_matched_invalidation(method, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, calibration, baseline=panel)
    lib = c.library
    graph = method in (HEGEL, HEGEL_FULL, HEGEL_NO_GUARD)
    guard = method in (FLAT_GROUPED, FLAT_REBUILD, HEGEL, HEGEL_FULL)
    rebuild = graph or method == FLAT_REBUILD
    assert (lib.gate.graph is not None) == lib.use_graph == graph
    assert lib.use_guard == guard and lib.allow_rebuild == rebuild
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    assert c.finish_support("a").payload.ambiguity == "finite_noise_ambiguity"
    commit_fixture(lib.gate, "a")
    c.begin_episode()
    run_excited_circle(c)
    rev = c.finish_support("b").payload
    assert rev.ambiguity == "exact" and bool(rev.branches) == (graph or guard)
    commit_fixture(lib.gate, "b")
    posterior = {"h8": .04, "h10": .04, "h6": .92}
    assert lib.context(posterior, posterior) == ({"h6": .92} if guard else posterior)
    boundary = {"h8": .05, "h10": .05, "h6": .9}
    assert lib.context(boundary, boundary) == boundary
    assert c.notify_invalid("unknown", max_replays=0) == dict(
        revoked_count=0, stale_certs=0, replay_work=0, rebuilt_proposal=None,
        deadline_exceeded=False, policy_qualification="qualified")
    before = lib.replay_work
    report = c.notify_invalid("a")
    assert report.keys() == {"revoked_count", "stale_certs", "replay_work",
                             "rebuilt_proposal", "deadline_exceeded", "policy_qualification"}
    assert not report["deadline_exceeded"] and report["policy_qualification"] == "qualified"
    assert report["replay_work"] == lib.replay_work - before
    if rebuild:
        assert report["stale_certs"] == 0 and report["revoked_count"] > 0
        assert report["replay_work"] == HORIZON
        assert report["rebuilt_proposal"] == lib.gate.provisional
        assert lib.gate.provisional.payload.hypotheses == ("h6",)
        assert set(lib.raw_traces) == {"b"} and lib.gate.committed is None
        assert lib.gate.commit_attempts == 2
        c.begin_episode()
        assert lib.active() == ("nominal", "h6")
        c.begin_episode()
        assert lib.gate.provisional is None and lib.active() == ("nominal",)
    else:
        assert report["stale_certs"] == (2 if guard else 1)
        assert report["revoked_count"] == report["replay_work"] == 0
        assert report["rebuilt_proposal"] is None and lib.gate.committed.payload == rev


@pytest.mark.parametrize("method", [FLAT_REBUILD, HEGEL_NO_GUARD, HEGEL_FULL])
def test_matched_deadline_skips_only_unaffected_subgraphs(method, calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    c = Controller(method, calibration, baseline=panel)
    lib = c.library
    for key, family in zip("abc", ("delay", "low_mu_circle", "aggressive_cutin")):
        c.begin_episode()
        if family == "low_mu_circle":
            run_excited_circle(c)
        else:
            run_episode(c, DEV_REGIMES[family], 0, 0)
        assert c.finish_support(key)
        commit_fixture(lib.gate, key)
    report = c.notify_invalid("b", max_replays=HORIZON)
    assert report["replay_work"] == HORIZON and set(lib.raw_traces) == {"a", "c"}
    if method == FLAT_REBUILD:
        assert report["deadline_exceeded"] and report["rebuilt_proposal"] is None
        assert lib.gate.committed is lib.gate.provisional is None
        rebuilt, work = lib.rebuild_from_surviving(calibration.scale, calibration.thresholds)
        assert work == 2 * HORIZON
    else:
        assert not report["deadline_exceeded"] and lib.gate.committed.support_id == "a"
        rebuilt = report["rebuilt_proposal"]
        assert lib.rebuild_from_surviving(calibration.scale, calibration.thresholds) == (None, 0)
    assert rebuilt.status == "provisional" and lib.gate.commit_attempts == 3
    assert rebuilt.payload.branches == (("h8", "h10"), ("h1", "h3"))
    commit_fixture(lib.gate, "revalidated")
    assert lib.gate.commit_attempts == 4
    assert lib.gate.committed.cert_id == rebuilt.cert_id


@pytest.mark.parametrize("family, kind, options", [
    ("low_mu_circle", "recalibrate", ("h4", "h6")),
    ("aggressive_cutin", "social_mode_selection", ("h1", "h3")),
])
def test_finite_noise_and_social_mode_are_not_radial_lifts(family, kind, options, calibration):
    c = Controller(HEGEL_FULL, calibration)
    run_episode(c, DEV_REGIMES[family], 0, 0)
    rev = c.finish_support("source").payload
    assert rev.hypotheses == options and rev.kind == kind
    assert rev.ambiguity == "finite_noise_ambiguity"


def test_symbolic_replay_branch_and_causal_withdrawal(calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    policies = [Controller(name, calibration, baseline=panel) for name in (HEGEL, FLAT)]
    for c in policies:
        run_episode(c, DEV_REGIMES["delay"], 0, 0)
        assert c.audit.alarm_t == c.audit.earliest_divergence.t
        first = c.finish_support("obs")
        assert first.status == "provisional" and first.payload.kind == "recalibrate"
        assert first.payload.divergence.channel in (6, 7)
        # A synthetic positive validation panel isolates lifecycle behavior.
        gate = c.library.gate
        assert gate.commit(panel, {"nominal": {f"g{i}": .5 for i in range(80)}},
                           {f"t{i}": .5 for i in range(80)})
        c.begin_episode()
        run_excited_circle(c)
        second = c.finish_support("next")
        assert second.payload.historical[-1].resolution == "exact"
        assert gate.committed == replace(first, status="committed")
    hegel, flat = policies
    lib = hegel.library
    assert flat.library.gate.graph is None and flat.library.traces == lib.traces
    assert flat.library.gate.provisional.payload.kind == "dimensional_lift"
    branch = lib.gate.provisional.payload
    assert branch.kind == "evidence_incompatibility_branch"
    assert set(lib.active()) == set(flat.library.active())
    old, new = branch.branches
    concentrated = {**dict.fromkeys(old, .03 / len(old)), **dict.fromkeys(new, .97 / len(new))}
    assert set(lib.context(concentrated, concentrated)) == set(new)
    assert flat.library.context(concentrated, concentrated) == concentrated
    assert lib.context(concentrated, dict.fromkeys(concentrated, .2)) == concentrated

    graph = lib.gate.graph
    graph.add(EvidenceNode("unused", "obs", 0))
    log_before = graph.log
    hegel.begin_episode()
    p = Environment(seed=20).observe()
    assert lib.invalidate("unused") == {"unused"}
    assert graph.live() == DependencyGraph.replay(log_before, ("unused",)).live()
    assert lib.gate.provisional.payload == branch
    assert "cert:next" in lib.invalidate("obs")
    assert graph.live() == DependencyGraph.replay(log_before, ("unused", "obs")).live()
    assert lib.gate.baseline == panel and lib.gate.committed is None
    assert set(lib.traces) == {"next"} and lib.traces == lib.raw_traces
    # Invalidation between reset and decision must not leave stale planning rights.
    assert wire(hegel.decide(p)) == wire(Controller(HEGEL, calibration).decide(p))
    assert hegel.audit.scores == {"nominal": 0.}
    assert hegel.filter.weights == {"nominal": 1.}
    with pytest.raises(ValueError):
        flat.library.invalidate("obs")


@pytest.fixture
def committed_delay(calibration):
    panel = {"w": predicates(witness_run(0, "prior", obstacle=True))}
    _, nominal = calibrate_one(("nominal", calibration.scale))
    thresholds = {**calibration.thresholds, "nominal": nominal}
    c = Controller(HEGEL, replace(calibration, thresholds=thresholds), baseline=panel)
    run_episode(c, DEV_REGIMES["delay"], 0, 0)
    assert c.finish_support("obs").payload.kind == "recalibrate"
    assert c.library.gate.commit(panel, {"nominal": {f"g{i}": .5 for i in range(80)}},
                                 {f"t{i}": .5 for i in range(80)})
    c.begin_episode()
    return c


@pytest.mark.parametrize("rejected_mass", [0., .02, 1.])
def test_hegel_path2_branch_and_probe_ignore_rejected_mass(committed_delay, rejected_mass):
    c = committed_delay
    run_excited_circle(c)
    old, new = c.finish_support("next").payload.branches
    assert new == ("h6",)
    c.begin_episode()
    c.audit.scores["nominal"] = c.audit.thresholds["nominal"] + 1.
    # h6 has 91% of surviving mass. Including rejected nominal pushes it below 90%.
    c.filter.weights = baselines._normalize({
        "nominal": rejected_mass, "h6": .91, **dict.fromkeys(old, .09 / len(old))})
    with patch.object(baselines, "probe", wraps=baselines.probe) as active:
        decision = c.decide(Environment(seed=24, lead=(70., 17.), adjacent=(22., 18.)).observe())
    assert decision.path == "path2" and decision.certificate.probe_allowed
    assert tuple(active.call_args.args[7]) == new
    assert not decision.probed and decision.action.mode == "hold"


def test_withdrawal_after_final_observation_matches_fresh_replay(committed_delay):
    c = committed_delay
    model = DEV_REGIMES["delay"]
    run_episode(c, model, 1, 1)
    assert c.audit.alarm_t is None and len(c.audit.scores) > 1
    c.library.invalidate("obs")
    proposal = c.finish_support("next")
    assert tuple(c.audit.scores) == ("nominal",)

    fresh = Controller(HEGEL, c.calibration)
    run_episode(fresh, model, 1, 1)
    assert c.audit.alarm_t == fresh.audit.alarm_t == 1
    assert proposal is not None and proposal.payload.kind == "recalibrate"
    assert proposal == fresh.finish_support("next")

    # A fresh policy can choose different actions. Check the entire audit and
    # filter against a nominal-only replay of the actual applied commands.
    reference = Controller(HEGEL, c.calibration)
    indices = [candidates(step.packet).index(step.action) for step in c.trace]
    replay_actions(reference, Environment(model, seed=1, traffic_seed=1), indices)
    assert c.audit.log == reference.audit.log
    assert c.audit.scores == reference.audit.scores
    assert c.audit.errors == reference.audit.errors
    assert c.audit.first_crossing == reference.audit.first_crossing
    assert c.audit.alarm_t == reference.audit.alarm_t
    assert c.audit.earliest_divergence == reference.audit.earliest_divergence
    assert c.filter.weights == reference.filter.weights
    assert c.filter.resets == reference.filter.resets


@pytest.mark.parametrize("feedback", ["valid", "missing"])
def test_observe_refreshes_withdrawal_during_pending_action(committed_delay, feedback):
    c = committed_delay
    env = Environment(DEV_REGIMES["delay"], seed=1, traffic_seed=1)
    d = c.decide(env.observe())
    c.library.invalidate("obs")
    arrived = env.step(d.action, d.requested)
    c.observe(arrived if feedback == "valid" else None)
    assert tuple(c.audit.scores) == ("nominal",)
    assert c.audit.log == (d.predictions,)
    assert c.filter.weights == {"nominal": 1.}
    if feedback == "valid":
        assert c.audit.alarm_t == c.audit.t == 1
    else:
        assert c.corrupted and c.audit.t == 0 and c.audit.alarm_t is None
        assert c.finish_support("next") is None


def test_withdrawal_after_corrupt_feedback_matches_fresh_replay(committed_delay):
    c = committed_delay
    fresh = Controller(HEGEL, c.calibration)
    for ctrl in (c, fresh):
        env = Environment(DEV_REGIMES["delay"], seed=1, traffic_seed=1)
        d = ctrl.decide(env.observe())
        p = env.step(d.action, d.requested)
        ctrl.observe(p)
        ctrl.decide(p)
        ctrl.observe(None)
        assert ctrl.corrupted and ctrl.audit.t == 1
    assert c.audit.alarm_t is None and len(c.audit.scores) > 1
    c.library.invalidate("obs")
    assert c.finish_support("next") is None
    assert fresh.finish_support("next") is None
    assert tuple(c.audit.scores) == ("nominal",)
    assert c.filter.weights == {"nominal": 1.}
    assert c.audit.log == fresh.audit.log
    assert c.audit.scores == fresh.audit.scores
    assert c.audit.alarm_t == fresh.audit.alarm_t == 1


def test_sensor_bias_alarms_without_physical_revision(calibration):
    nominal, biased = Environment(), Environment(DEV_REGIMES["sensor_bias"])
    for _ in range(6):
        a = candidates(nominal.observe())[4]
        p, q = nominal.step(a), biased.step(a)
        assert nominal.state == biased.state and p.r != q.r and p.a_meas != q.a_meas
    for method in (FLAT, HEGEL):
        c = Controller(method, calibration)
        run_episode(c, DEV_REGIMES["sensor_bias"], 0, 0)
        assert c.audit.alarm_t == 1
        assert c.finish_support("failure") is None
        assert c.library.diagnostic == "sensor_anomaly"
        assert c.library.gate.provisional is c.library.gate.committed is None
        assert c.library.active() == ("nominal",)


def test_provisional_is_frozen_before_unseen_transfer_and_never_self_promotes(calibration):
    c = Controller(HEGEL, calibration)
    model = DEV_REGIMES["low_mu_circle"]
    run_excited_circle(c)
    candidate = c.finish_support("one")
    assert candidate.payload.kind == "dimensional_lift"
    gate = c.library.gate
    gate.reserve_test("unseen")
    c.begin_episode()
    assert Environment(model, seed=0).observe().neighbors != Environment(model, seed=1).observe().neighbors
    run_episode(c, model, 1, 1)
    assert gate.provisional == candidate and gate.committed is None
    with pytest.raises(ValueError, match="transfer test"):
        c.finish_support("cannot-relabel-test")
    assert not gate.commit({}, {"nominal": {}}, {"unseen": 1.})


def test_episode_calibration_and_paired_deltas(calibration):
    h, q = calibrate_one(("nominal", calibration.scale))
    assert h == "nominal" and 0 < q < float("inf")
    def trial(u):
        return dict(u=u, ticks=30, collision=False, area_violation=False,
                    overrides=3, certified=120, infeasible=0, probes=1,
                    observational=25, safe=20, decision_relevant=5,
                    active_observational=22, active_safe=15, active_decision_relevant=3,
                    eligible_path2=2, fallbacks={"certified_backup": 0, "minimum_risk": 0})
    results = {"one": {name: dict(cold=trial(.4), warm=trial(.5)) for name in METHODS}}
    results["one"][HEGEL] = dict(cold=trial(.3), warm=trial(.8))
    metrics = summarize(results)[HEGEL]
    assert metrics["Delta_total"] == pytest.approx(.3)
    assert metrics["Delta_learn"] == pytest.approx(.4)
    assert metrics["shield_override_rate"] == .1 and metrics["mean_certified_actions"] == 4
    assert metrics["one_step_witness_ticks"] == dict(
        full_grid=dict(observational=25, safe=20, decision_relevant=5),
        active_set=dict(observational=22, safe=15, decision_relevant=3),
        eligible_path2=2, executed_probes=1)


def test_confirmation_custody_is_enforced_before_simulation():
    assert SEALED_CONFIRMATION_FAMILIES == {"ellipse_aniso", "lon_priority"}
    assert not any(m.coupling in SEALED_CONFIRMATION_FAMILIES
                   for m in (*DEV_REGIMES.values(), *GRID.values(), *factorial_models()))
    for name in SEALED_CONFIRMATION_FAMILIES:
        with pytest.raises(ValueError, match="sealed"):
            Model(coupling=name)
        with pytest.raises(ValueError, match="sealed"):
            allocate(1., 1., 1., name)
    with pytest.raises(ValueError, match="Dev"):
        Model(coupling="circle", confirmation=True)


def test_continual_dwell_is_randomized_separately_from_paired_transfer():
    schedule = continual_schedule(17)
    assert schedule == continual_schedule(17) and schedule != continual_schedule(18)
    assert set(schedule) == set(DEV_REGIMES)
    first = schedule.index("nominal")
    shifted = next(i for i in range(first, len(schedule)) if schedule[i] != "nominal")
    assert "nominal" in schedule[shifted:] and schedule[first+1] == "nominal"


def test_continual_stream_pairs_by_episode_without_cross_stream_overlap(calibration):
    seen = set()
    for stream in range(32):
        with patch("scripts.hegel_ad.run_stage1a_dev.run_episode", return_value={}) as run:
            list(continual_stream(HEGEL_FULL, calibration, stream))
        for i, call in enumerate(run.call_args_list):
            pair = call.args[-2:]
            assert pair == episode_seeds("dev_continual", stream, i)
            assert pair not in seen
            seen.add(pair)
    assert len(seen) == sum(len(continual_schedule(i)) for i in range(32))
