"""Isolated sensor calibration on Dev bicycle trajectories and matched tapes."""

from dataclasses import FrozenInstanceError, replace
from math import sqrt
import pickle
from random import Random
import re

import pytest

from hegel_ad import sensor_cal as sc
from hegel_ad.baselines import Calibration, nominal_step
from hegel_ad.bicycle2d import DEV_REGIMES, HORIZON, Environment, State, candidates
from hegel_ad.contracts import SCHEMA_VERSION, EvidenceNode
from hegel_ad.detection import fit_scale, residual, window_statistic
from hegel_ad.hegel_symbolic import GRID, Transition, forecast, measurement
from hegel_ad.inheritance import DependencyGraph
from hegel_ad.seeding import derive_seed, episode_seeds


BIAS = (.06, .6)
CLEAN = (0., 0.)
Q = 4.  # Fixed fixture cutoff, no formal split-conformal coverage claim.
THRESHOLDS = dict.fromkeys(GRID, Q)


@pytest.fixture(scope="module")
def scale():
    errors = []
    for i in range(8):
        sensor, traffic = episode_seeds("sensor-cal-scale", "fixture", i)
        env = Environment(seed=sensor, traffic_seed=traffic)
        p, history = env.observe(), ()
        while not env.done:
            index = (i + p.t // 3) % 7
            action = candidates(p)[index if p.valid_action_mask[index] else 0]
            pred = forecast(p, action, GRID["nominal"], history)
            p = env.step(action)
            errors.append(residual(measurement(p), pred))
            history += (action,)
    return fit_scale(errors)


def trajectory(offset=lambda t: BIAS, *, stream=0, family="nominal", noise=True,
               state=State(y=.2, r=.03, delta=.012, a=.13), commands=None, ticks=25):
    """Inject offsets only at the observation boundary, including feedback."""
    sensor, traffic = episode_seeds("sensor-cal-trace", stream, 0)
    env = Environment(DEV_REGIMES[family], seed=sensor, traffic_seed=traffic, noise=noise,
                      state=state, lead=(110., 14.), adjacent=(120., 15.))

    def read(p):
        yaw, accel = offset(p.t)
        return replace(p, r=p.r + yaw, a_meas=p.a_meas + accel)

    p, trace = read(env.observe()), []
    for t in range(ticks):
        action = candidates(p)[commands.get(t, 0) if commands else 0]
        arrived = read(env.step(action))
        trace.append(Transition(p, action, arrived))
        p = arrived
    return tuple(trace)


def fit(trace, scale):
    return sc.fit_sensor_calibration(trace, scale, Q, obs_id="support", cal_id="offset-v1")


def validation_id(graph, cal_id="offset-v1"):
    support, key = graph[cal_id].provenance_ids
    assert support == "support" and re.fullmatch(r"val_cal:[0-9a-f]{12}", key)
    assert graph[key].kind == "obs"
    return key


@pytest.mark.parametrize("stream", range(8))
def test_random_delayed_signed_offsets_are_frozen_and_reversible(stream, scale):
    rng = Random(derive_seed("sensor-cal-parameters", stream, 0, "ego", "fault"))
    onset = rng.randint(1, 6)
    yaw = rng.uniform(.035, .085) * rng.choice((-1, 1))
    accel = rng.uniform(.38, .84) * rng.choice((-1, 1))
    state = State(y=rng.uniform(-.4, .4), psi=rng.uniform(-.02, .02),
                  r=rng.uniform(-.05, .05), delta=rng.uniform(-.02, .02),
                  a=rng.uniform(-.5, .5))
    assert state.r and state.delta and state.a
    trace = trajectory(lambda t: CLEAN if t < onset else (yaw, accel),
                       stream=stream, state=state)
    raw_bytes = pickle.dumps(trace)
    end = onset + 8
    candidate = fit(trace[:end], scale)
    assert candidate.schema_version == SCHEMA_VERSION and candidate.status == "provisional"
    assert candidate.valid_from_t == end + 1
    assert candidate.yaw_bias == pytest.approx(yaw, abs=.004)
    assert candidate.accel_bias == pytest.approx(accel, abs=.05)
    assert candidate.yaw_se >= scale[5] / sqrt(8)
    assert candidate.accel_se >= scale[7] / sqrt(8)
    with pytest.raises(FrozenInstanceError):
        candidate.status = "active"

    held_out = trace[end + 1:end + 8]
    graph = DependencyGraph()
    result = sc.explain_and_validate(candidate, held_out, scale, THRESHOLDS, graph=graph)
    active = result.calibration
    assert result.verdict == "active"
    assert result.sensor_score <= Q < result.physical_score
    assert result.physical_scores.keys() == GRID.keys() - {"nominal"}
    assert result.combined_scores.keys() == result.physical_scores.keys()
    assert not result.physical_survivors and not result.combined_survivors
    assert active == replace(candidate, status="active", valid_from_t=end + 8)
    assert graph[active.cal_id] == EvidenceNode("offset-v1", "sensor_cal", end + 8,
                                                 ("support", validation_id(graph)), "active")
    assert candidate.status == "provisional"

    packet = held_out[-1].arrived
    for inactive in (None, candidate, replace(active, status="revoked")):
        assert sc.apply_calibration(packet, inactive)[1] is packet
    earlier = held_out[-1].packet
    assert sc.apply_calibration(earlier, active)[1] is earlier
    raw, corrected = sc.apply_calibration(packet, active)
    assert raw is packet and corrected is not packet
    assert corrected == replace(packet, r=packet.r - active.yaw_bias,
                                a_meas=packet.a_meas - active.accel_bias)
    assert pickle.dumps(trace) == raw_bytes
    expected = list(scale)
    for j, se in ((5, active.yaw_se), (7, active.accel_se)):
        expected[j] = sqrt(scale[j] ** 2 + se ** 2)
    assert sc.propagated_scale(scale, candidate) == pytest.approx(expected)
    assert sc.propagated_scale(scale, active) == pytest.approx(expected)
    assert sc.propagated_scale(scale, None) == scale


def test_no_fit_from_short_nominal_or_transient_support(scale):
    with pytest.raises(ValueError, match="six"):
        fit(trajectory(ticks=5), scale)
    assert fit(trajectory(lambda t: CLEAN, ticks=10), scale) is None
    assert fit(trajectory(lambda t: BIAS if t == 10 else CLEAN, ticks=10), scale) is None
    assert fit(trajectory(lambda t: BIAS if t % 2 else CLEAN, ticks=10), scale) is None


def test_independent_validation_rejects_id_overlap_boundary_and_broken_clock(scale):
    trace = trajectory()
    candidate = fit(trace[:6], scale)
    graph = DependencyGraph()
    for val, key in ((trace[:6], "new"), (trace[4:12], "new"), (trace[6:12], "new"),
                     (trace[7:13], "support"), (trace[7:13], "offset-v1")):
        with pytest.raises(ValueError, match="disjoint"):
            sc.explain_and_validate(candidate, val, scale, THRESHOLDS, graph=graph, val_id=key)
    for val in ((), trace[7:8], trace[7:13:2]):
        with pytest.raises(ValueError):
            sc.explain_and_validate(candidate, val, scale, THRESHOLDS, graph=graph)
    with pytest.raises(ValueError, match="threshold"):
        sc.explain_and_validate(candidate, trace[7:], scale, {"nominal": Q}, graph=graph)
    step = trace[7]
    rejected = replace(step.packet.receipts[-1], status="rejected", effective_t=None)
    bad = replace(step, packet=replace(step.packet, receipts=(rejected,)))
    with pytest.raises(ValueError, match="receipt"):
        sc.explain_and_validate(candidate, (bad, *trace[8:]), scale, THRESHOLDS, graph=graph)
    assert not graph.log


def test_independent_tapes_and_recomputed_score_with_propagated_uncertainty(scale):
    prefix = trajectory(stream="fit", ticks=8)
    candidate = fit(prefix, scale)
    val = trajectory(stream="validate", ticks=17)[9:]
    answer = sc.explain_and_validate(candidate, val, scale, THRESHOLDS)
    assert answer.verdict == "active"
    inflated = sc.propagated_scale(scale, candidate)
    errors = []
    for step in val:
        history = (step.packet.receipts[-1].post_shield_action,)
        start = replace(step.packet, r=step.packet.r - candidate.yaw_bias,
                        a_meas=step.packet.a_meas - candidate.accel_bias)
        expected = list(forecast(start, step.action, GRID["nominal"], history))
        expected[5] += candidate.yaw_bias
        expected[7] += candidate.accel_bias
        diff = residual(measurement(step.arrived), expected)
        errors.append(tuple(x / s for x, s in zip(diff, inflated, strict=True)))
    assert answer.sensor_score == pytest.approx(window_statistic(errors))


def test_validation_ids_bind_calibration_fit_and_trace_on_reused_graph(scale):
    trace = trajectory(ticks=13)
    candidate = fit(trace[:6], scale)
    held_out = trace[7:]

    def attach(graph, proposal, val=held_out, val_id=None):
        result = sc.explain_and_validate(proposal, val, scale, THRESHOLDS, graph=graph,
                                         val_id=val_id)
        assert result.verdict == "active"
        return validation_id(graph, proposal.cal_id)

    graph = DependencyGraph()
    first = attach(graph, candidate)
    revised = replace(candidate, cal_id="offset-v2", yaw_bias=candidate.yaw_bias + 1e-4)
    second = attach(graph, revised)
    assert first != second
    assert graph.invalidate(first) == {first, "offset-v1"}
    assert graph.valid(second) and graph.valid("offset-v2")

    assert attach(DependencyGraph(), candidate, iter(held_out), val_id=first) == first
    with pytest.raises(ValueError, match="does not match sensor evidence"):
        attach(DependencyGraph(), candidate, val_id=second)
    assert attach(DependencyGraph(), replace(candidate, cal_id="offset-v2")) != first
    for field in ("yaw_bias", "accel_bias", "yaw_se", "accel_se"):
        changed = replace(candidate, **{field: getattr(candidate, field) + 1e-6})
        assert attach(DependencyGraph(), changed) != first
    last = held_out[-1]
    changed = replace(last, arrived=replace(last.arrived, x=last.arrived.x + 1e-6))
    assert attach(DependencyGraph(), candidate, (*held_out[:-1], changed)) != first


def test_estimation_uncertainty_changes_borderline_sensor_score(scale):
    # Use the simulator's own Dev sensor fault. One held-out acceleration
    # measurement is 4.2 training RMS above the expected offset.
    trace = trajectory(lambda t: (0., 4.2 * scale[7] if t == 14 else 0.),
                       family="sensor_bias", noise=False, ticks=14)
    candidate = fit(trace[:6], scale)
    result = sc.explain_and_validate(candidate, trace[7:], scale, THRESHOLDS)
    assert result.sensor_score == pytest.approx(4.2 * scale[7] /
                                               sc.propagated_scale(scale, candidate)[7], abs=.001)
    assert result.verdict == "active" and result.sensor_score < Q
    precise = replace(candidate, yaw_se=0., accel_se=0.)
    uninflated = sc.explain_and_validate(precise, trace[7:], scale, THRESHOLDS)
    assert uninflated.sensor_score == pytest.approx(4.2, abs=.001)
    assert uninflated.verdict == "rejected_refusal"


@pytest.mark.parametrize("fault", ["late", "drift", "intermittent"])
def test_frozen_estimate_cannot_repair_changed_validation_data(fault, scale):
    def offset(t):
        if fault == "late":
            return BIAS if t >= 11 else CLEAN
        if fault == "drift":
            return .06 + max(0, t - 7) * .004, .6
        return CLEAN if t == 10 else BIAS

    candidate = fit(trajectory(stream="support", ticks=6), scale)
    held_out = trajectory(offset, stream="validation", ticks=14)[7:]
    graph = DependencyGraph()
    result = sc.explain_and_validate(candidate, held_out, scale, THRESHOLDS, graph=graph)
    assert result.sensor_score > Q and result.verdict == "rejected_refusal"
    assert result.calibration is None and not graph.log


@pytest.mark.parametrize("family", ["delay", "low_mu_box", "low_mu_circle"])
@pytest.mark.parametrize("with_bias", [False, True], ids=["physical", "combined"])
def test_physical_confound_never_installs_or_revises_law(family, with_bias, scale):
    original = GRID.copy()
    graph = DependencyGraph()
    graph.add(EvidenceNode("prior", "obs", 0))
    graph.add(EvidenceNode("physics", "law", 0, ("prior",)))
    before = graph.live()
    candidate = fit(trajectory(stream="support", ticks=8), scale)
    commands = dict(enumerate((0, 1, 2, 2, 0, 0, 1, 0), 10))
    held_out = trajectory(lambda t: BIAS if with_bias else CLEAN, family=family,
                          stream=family, commands=commands, ticks=18)[10:]
    result = sc.explain_and_validate(candidate, held_out, scale, THRESHOLDS, graph=graph)
    assert result.sensor_score > Q and result.verdict == "rejected_refusal"
    assert result.calibration is None
    true_h = next(h for h, model in GRID.items() if model == DEV_REGIMES[family])
    if with_bias:
        assert true_h in result.combined_survivors and not result.physical_survivors
    else:
        assert true_h in result.physical_survivors
    assert graph.live() == before and GRID == original


@pytest.mark.parametrize("stream", [3, 19, 28])
def test_weak_delay_plus_bias_refuses_before_hard_braking(stream, scale):
    # Stream 3 reproduces the audit. Stream 19 has a 3.44 effect but only
    # 0.36 score gain. Stream 28 has a 2.19 effect and 0.96 gain.
    trace = trajectory(stream=stream, family="delay", state=State(), commands={13: 2}, ticks=14)
    candidate = fit(trace[:6], scale)
    graph = DependencyGraph()
    result = sc.explain_and_validate(candidate, trace[7:13], scale, THRESHOLDS, graph=graph)
    assert result.combined_scores["h8"] < result.sensor_score <= Q
    assert not result.physical_survivors and "h8" in result.combined_survivors
    assert result.verdict == "ambiguous_refusal" and result.calibration is None
    assert graph.live() == {}


@pytest.mark.parametrize("stream,noise,bias", [(12, True, BIAS), (0, False, (0., .6))],
                         ids=["joint-delay-scores-better", "acceleration-only-tie"])
def test_weak_excitation_activation_never_authorizes_physical_clearance(stream, noise, bias, scale):
    trace = trajectory(lambda t: bias, stream=stream, noise=noise, family="delay",
                       state=State(), commands={13: 2}, ticks=14)
    candidate = fit(trace[:6], scale)
    graph = DependencyGraph()
    result = sc.explain_and_validate(candidate, trace[7:13], scale, THRESHOLDS, graph=graph)
    assert isinstance(result, sc.ValidationResult)
    assert result.verdict == "active" and result.calibration.valid_from_t == 13
    if noise:
        assert result.sensor_score == pytest.approx(2.33619, abs=1e-5)
        assert result.combined_scores["h8"] == pytest.approx(1.94814, abs=1e-5)
    else:
        assert result.sensor_score == pytest.approx(1.211e-5, abs=1e-9)
        assert result.combined_scores["h8"] == result.sensor_score

    assert sc.SENSOR_CAL_SCOPE == "isolated_offset_only"
    assert sc.ALLOWS_AUTONOMOUS_PHYSICAL_CLEARANCE is False
    for value in (candidate, result, result.calibration):
        assert value.scope == sc.SENSOR_CAL_SCOPE
        assert value.allows_autonomous_physical_clearance is False
        sc.require_isolated_offset_only(value)
        with pytest.raises(PermissionError, match="nominal Path 1 restoration"):
            sc.require_isolated_offset_only(value, for_autonomous_clearance=True)

    monitor = sc.RawShadowMonitor(result.calibration, scale, Q, graph=graph)
    brake = trace[13]
    assert brake.action.mode == "hard_brake" and brake.arrived.t == 14
    assert monitor.observe(brake.packet, brake.action, brake.arrived) == {candidate.cal_id}
    assert monitor.cal.status == "revoked" and monitor.corrected_score > Q


def test_two_compatible_explanations_force_ambiguity_even_at_threshold(scale):
    # A genuine delay on an unexcited axis plus a smaller validation offset.
    # Both explanations survive finite channel noise.
    trace = trajectory(lambda t: (0., .16 if t <= 6 else .08), family="delay",
                       noise=False, state=State(), ticks=10)
    candidate = fit(trace[:6], scale)
    graph = DependencyGraph()
    result = sc.explain_and_validate(candidate, trace[7:], scale, THRESHOLDS, graph=graph)
    assert result.sensor_score <= Q and result.physical_survivors
    assert result.verdict == "ambiguous_refusal" and result.calibration is None

    # A single passing raw model is enough, even when it is not the argmin.
    strong = trajectory(ticks=14)
    candidate = fit(strong[:6], scale)
    first = sc.explain_and_validate(candidate, strong[7:], scale, THRESHOLDS)
    assert first.verdict == "active"
    h = max(first.physical_scores, key=first.physical_scores.get)
    assert first.physical_scores[h] > first.physical_score
    thresholds = {**THRESHOLDS, h: first.physical_scores[h]}
    result = sc.explain_and_validate(candidate, strong[7:], scale, thresholds, graph=graph)
    assert result.physical_survivors == (h,)
    assert result.verdict == "ambiguous_refusal" and result.calibration is None
    assert not graph.log


def install(trace, scale):
    graph = DependencyGraph()
    graph.add(EvidenceNode("unrelated", "obs", 0))
    graph.add(EvidenceNode("prior-law", "law", 0, ("unrelated",)))
    candidate = fit(trace[:6], scale)
    result = sc.explain_and_validate(candidate, trace[7:13], scale, THRESHOLDS, graph=graph)
    active = result.calibration
    assert active.status == "active" and active.valid_from_t == 13
    graph.add(EvidenceNode("forecast", "law", 13, (active.cal_id, "prior-law")))
    graph.add(EvidenceNode("plan", "memo", 13, ("forecast",)))
    graph.add(EvidenceNode("downstream", "cert", 13, ("plan",)))
    graph.add(EvidenceNode("direct", "cert", 13, (active.cal_id,)))
    return sc.RawShadowMonitor(active, scale, Q, graph=graph), graph


DEPENDENTS = {"offset-v1", "forecast", "plan", "downstream", "direct"}


@pytest.mark.parametrize("fault,contradiction", [
    ("linear_drift", 21), ("intermittent", 18), ("grip_limit", 18),
])
def test_either_monitor_revokes_every_descendant_at_first_crossing(fault, contradiction, scale):
    if fault == "linear_drift":
        trace = trajectory(lambda t: (.06, .6 + .015 * max(0, t - 15)), noise=False, state=State())
    elif fault == "intermittent":
        trace = trajectory(lambda t: CLEAN if 18 <= t < 20 else BIAS, noise=False, state=State())
    else:
        # The actuator reading retains the right offset. Hard braking exposes
        # a wrong speed forecast before either monitored offset changes.
        trace = trajectory(lambda t: (0., .6), family="low_mu_box", state=State(),
                           noise=False, commands={16: 2, 17: 2, 18: 2})
    raw_bytes = pickle.dumps(trace)
    monitor, graph = install(trace, scale)
    log = graph.log
    for step in trace[13:]:
        revoked = monitor.observe(step.packet, step.action, step.arrived)
        t = step.arrived.t
        if t < contradiction:
            assert revoked == set() and monitor.cal.status == "active"
            assert max(monitor.raw_score, monitor.corrected_score) <= Q
            continue
        if t == contradiction:
            assert revoked == DEPENDENTS
            if fault == "linear_drift":
                assert monitor.corrected_score <= Q < monitor.raw_score
            elif fault == "grip_limit":
                assert monitor.raw_score <= Q < monitor.corrected_score
            else:
                assert min(monitor.raw_score, monitor.corrected_score) > Q
        else:
            assert not revoked
        assert monitor.cal.status == "revoked"
        assert sc.apply_calibration(step.arrived, monitor.cal)[1] is step.arrived
        assert all(graph[k].status == "revoked" for k in DEPENDENTS)
    assert set(graph.live()) == {"support", validation_id(graph), "unrelated", "prior-law"}
    assert graph.revocation_log == ("offset-v1",)
    replay = DependencyGraph.replay(log, graph.revocation_log)
    assert graph.live() == replay.live()
    assert graph.to_serialized() == replay.to_serialized()
    assert pickle.dumps(trace) == raw_bytes


@pytest.mark.parametrize("source", ["support", "validation"])
def test_upstream_withdrawal_disables_correction_and_cannot_be_reinstalled(source, scale):
    trace = trajectory()
    monitor, graph = install(trace, scale)
    root = "support" if source == "support" else validation_id(graph)
    assert graph.invalidate(root) == {root} | DEPENDENTS
    assert monitor.cal.status == "revoked"
    assert sc.apply_calibration(trace[13].packet, monitor.cal)[1] is trace[13].packet
    candidate = replace(fit(trace[:6], scale), cal_id="other")
    with pytest.raises(ValueError, match="evidence root"):
        sc.explain_and_validate(candidate, trace[7:13], scale, THRESHOLDS, graph=graph)
    assert not graph.valid("other")
    assert DependencyGraph.replay(graph.log, graph.revocation_log).live() == graph.live()


def test_monitor_requires_continuous_applied_command_feedback(scale):
    trace = trajectory()
    monitor, graph = install(trace, scale)
    step = trace[14]
    with pytest.raises(ValueError, match="every transition"):
        monitor.observe(step.packet, step.action, step.arrived)
    first = trace[13]
    with pytest.raises(ValueError, match="executed command"):
        monitor.observe(first.packet, candidates(first.packet)[2], first.arrived)
    for step in trace[13:]:
        assert not monitor.observe(step.packet, step.action, step.arrived)
    assert graph.valid("offset-v1")


def test_matched_closed_loop_same_shield_tracking_and_rollback(monkeypatch, scale):
    tapes = {
        0: (BIAS,) * (HORIZON + 1),
        1: tuple(CLEAN if 20 <= t < 24 else BIAS for t in range(HORIZON + 1)),
        2: tuple((.06, .6 + .04 * max(0, t - 17)) for t in range(HORIZON + 1)),
    }
    calls, seeds = [], []
    certify = sc.certify

    def record_shield(p, actions, history, *, shield_regime):
        assert shield_regime == "s1_full"
        certificate = certify(p, actions, history, shield_regime=shield_regime)
        calls.append((p, actions, history, certificate))
        return certificate

    def record_environment(*, seed, traffic_seed):
        seeds.append((seed, traffic_seed))
        return Environment(seed=seed, traffic_seed=traffic_seed)

    monkeypatch.setattr(sc, "certify", record_shield)
    monkeypatch.setattr(sc, "Environment", record_environment)
    calibration = Calibration(scale, THRESHOLDS)
    pairs = sc.compare_sensor_cal_vs_refusal(tapes, calibration)
    assert seeds == [episode_seeds("sensor-cal", i, 0) for i in tapes for _ in range(2)]
    assert len({s for pair in seeds for s in pair}) == 2 * len(tapes)
    assert len(calls) == 2 * HORIZON * len(tapes)
    for i, pair in pairs.items():
        calibrated, refusal = pair["sensor_cal"], pair["refusal"]
        assert refusal.paths == ("path3",) * HORIZON
        assert calibrated.actions[:13] == refusal.actions[:13]
        assert calibrated.paths[:13] == refusal.paths[:13]
        start = 2 * i * HORIZON
        assert calls[start:start + 13] == calls[start + HORIZON:start + HORIZON + 13]
        for arm, run in enumerate((calibrated, refusal)):
            assert run.stale_certs == 0
            assert run.outcome.valid_trial and run.outcome.utility_u > 0
            assert not (run.outcome.contact or run.outcome.drivable_area_violation
                        or run.outcome.wrong_way or run.outcome.red_light_violation)
            for t, path in enumerate(run.paths):
                p, actions, history, cert = calls[start + arm * HORIZON + t]
                assert p.t == t and history == run.actions[max(0, t - 2):t]
                if path == "path1":
                    assert run.actions[t] == nominal_step(p, history, shield_regime="s1_full")[0]
                elif cert.certified_actions:
                    grid = sc.score_grid(p, actions, sc.MODELS, history)
                    robust = tuple(map(min, zip(*grid)))
                    expected = max(cert.certified_actions, key=lambda a: robust[actions.index(a)])
                    assert run.actions[t] == expected
        if i == 0:
            assert calibrated.verdict == "active" and calibrated.revoked_at is None
            assert calibrated.paths[13:] == ("path1",) * (HORIZON - 13)
            assert calibrated.outcome.utility_u > refusal.outcome.utility_u
        else:
            t = calibrated.revoked_at
            assert calibrated.verdict == "revoked_refusal" and t == 20
            assert calibrated.revoked == {"cal"} | {f"cert:{j}" for j in range(13, t)}
            assert calibrated.paths[13:t] == ("path1",) * (t - 13)
            assert calibrated.paths[t:] == ("path3",) * (HORIZON - t)

    # Only the unseen suffix changes. Neither arm may look ahead at the fault.
    same_prefix = sc.compare_sensor_cal_vs_refusal({0: tapes[1]}, calibration)[0]
    for arm, run in same_prefix.items():
        assert run.actions[:20] == pairs[0][arm].actions[:20]
        assert run.paths[:20] == pairs[0][arm].paths[:20]
    assert same_prefix["sensor_cal"].revoked_at == 20
