"""Path C checks use synthetic observations or development bundles only."""

from itertools import combinations
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_v2 import phase2_adaptive_silent as pathc
from hegel_v2.contracts import MAIN_THRESHOLDS, PROBE_COST, certified_actions


def test_certificate_matches_downward_integer_propagation():
    assert (pathc.T, pathc.W, pathc.M) == (2000, 20, 1981)
    assert pathc.LOCKED == {320: (11, 18), 600: (13, 10)}
    proof = pathc.verify_theorems()
    assert proof["fixed_recall_upper_320"] == pytest.approx(.5588011367995962, abs=1e-13)
    assert proof["fixed_checks_85"] == 714
    assert proof["lifetime_checks_85"] == 347
    assert .8274 < proof["lifetime_recall_upper_320"] <= .82744
    assert proof["false_write_upper"] == pytest.approx(1.5627415028238306e-5, abs=1e-17)
    # Full-precision targets from certify.txt distinguish the certified
    # bounds from the nearby floating-point estimates in reference.txt.
    for cap, expected in {
        "320": (.6831093351999471, .04078410838469588, .04246403680351115, .9838338672538011),
        "600": (.8632837689323374, .042788843541938855, .044468771960754126, .9858429504773957),
    }.items():
        row = proof["adaptive"][cap]
        keys = ("both_lower", "null_upper", "single_upper", "lifetime_lower")
        assert tuple(row[k] for k in keys) == pytest.approx(expected, abs=1e-13)
        floating = {"320": .6831595831469763, "600": .8634128128569355}
        assert row["reference"]["confirmed_recall_lower"] == pytest.approx(floating[cap], abs=1e-13)


def test_bundles_are_disjoint_and_replay_wraps_inside_each_split():
    splits = pathc.DEV, pathc.PRIMARY, pathc.STRESS, pathc.INTEGRATED
    expected = ((19000, 19256), (20000, 28192), (30000, 31024), (40000, 40256))
    for ids, (start, stop) in zip(splits, expected, strict=True):
        assert list(ids) == list(range(start, stop))
        np.testing.assert_array_equal(pathc.replay_ids(list(ids)), np.roll(list(ids), -1))
    assert all(set(a).isdisjoint(b) for a, b in combinations(splits, 2))


def test_zero_cap_identical_prefix_and_paired_noise_by_slot():
    ids = [19001, 19003, 19255]
    null, tau = pathc.make_episode(ids, "null")
    both, tau_b = pathc.make_episode(ids, "BOTH")
    np.testing.assert_array_equal(tau, tau_b)
    assert np.all((tau >= 1) & (tau <= pathc.M))
    assert np.isnan(null.ordinary[:, 0]).all() and np.isnan(null.audit[:, :20]).all()
    for public in (null, both):
        trace = pathc.burst(public.reference, 0, 11, 18, np.zeros(len(ids), dtype=int))
        assert trace.slots.size == 0
        assert not pathc.confirmations(trace, public.ordinary).any()
    for row, t in enumerate(tau):
        # The first revealing audit is released at t + 20, outside the window.
        end = t + 19
        assert null.audit[row, :end].tobytes() == both.audit[row, :end].tobytes()
        assert null.ordinary[row].tobytes() == both.ordinary[row].tobytes()
        if end < pathc.T:
            assert both.audit[row, end] == 1.2 and null.audit[row, end] == .6
    changed = np.arange(2 * pathc.T) // 2 + 1 >= tau[:, None]
    np.testing.assert_allclose(both.reference, null.reference - .6 * changed, atol=1e-15, rtol=0)
    for world, shift, ref in (("H", .6, null), ("V", -.6, both)):
        public, onset = pathc.make_episode(ids, world)
        np.testing.assert_array_equal(onset, tau)
        np.testing.assert_array_equal(public.reference, ref.reference)
        released = np.arange(pathc.T) >= tau[:, None]
        np.testing.assert_allclose(public.ordinary, null.ordinary + shift * released,
                                   atol=1e-15, rtol=0)


@pytest.mark.parametrize("cap", [320, 600])
def test_trace_order_invariance_and_independent_null_replay(cap):
    ids = [19001, 19255, 19008]
    public, _ = pathc.make_episode(ids, "BOTH")
    first = pathc.adaptive(ids, public.reference, cap)
    for method in ("Pinned-Lattice", "Fixed-LR"):
        slots = pathc.lattice(ids, cap, method)
        assert slots.shape == (len(ids), cap)
        assert np.all((slots >= 0) & (slots < 4000))
        assert np.all(np.diff(slots, axis=1) > 0)
        np.testing.assert_array_equal(slots, pathc.lattice(ids[::-1], cap, method)[::-1])
    other = [19002, 19000, 19009]
    null, _ = pathc.make_episode(other, "null")
    replay = pathc.replay_slots(ids, cap)
    np.testing.assert_array_equal(replay, pathc.adaptive(other, null.reference, cap).slots)
    assert not np.array_equal(first.slots, replay)
    reverse, _ = pathc.make_episode(ids[::-1], "BOTH")
    again = pathc.adaptive(ids[::-1], reverse.reference, cap)
    np.testing.assert_array_equal(first.slots, again.slots[::-1])
    np.testing.assert_array_equal(first.exits, again.exits[::-1])


@pytest.mark.parametrize("cap,h,d", [(320, 11, 18), (600, 13, 10)])
def test_burst_matches_sequential_scalar_policy_and_stops_at_cap(cap, h, d):
    public, _ = pathc.make_episode([19000, 19001, 19002], "BOTH")
    reads = public.reference.copy()
    reads[0] = -.3
    reads[0, 0] = -.45  # score 1, then rounded zero increments until cap
    reads[1] = 0.      # lower exit every read, then idle d slots
    wait = np.array([0, 1, d - 1])
    trace = pathc.burst(reads, cap, h, d, wait.copy())
    assert trace.slots.shape == trace.exits.shape == (3, cap)
    for i, slot in enumerate(wait):
        score = 0
        for j in range(cap):
            if slot >= 4000:
                assert (trace.slots[i, j:] == 4000).all()
                assert not trace.exits[i, j:].any()
                break
            assert trace.slots[i, j] == slot
            score += round(4 * (-reads[i, slot] / .6 - .5))
            assert trace.exits[i, j] == (score >= h)
            slot += 1
            if score <= 0 or score >= h:
                slot += d
                score = 0
    assert trace.slots[0, -1] == cap - 1


def test_one_tick_confirmation_from_either_slot_even_at_cap():
    reads = np.full((4, 4000), -2.1)
    trace = pathc.burst(reads, 1, 11, 4000, np.array([0, 1, 1, 3999]))
    assert trace.exits.all()
    released = np.full((4, 2000), 1.2)
    released[:, 0] = np.nan
    released[:2, 1] = .6
    released[2, 2] = .6  # the second observation must not confirm the first
    released[3, -1] = .6  # a final-tick upper exit cannot be confirmed
    calls = pathc.confirmations(trace, released)
    assert np.argwhere(calls).tolist() == [[0, 1], [1, 1]]


def test_fixed_lr_includes_earlier_slot_and_expires_by_tick():
    slots = np.array([[0, 1, 38, 39, 40, 4000]])
    reference = np.full((1, 4000), 30.)  # unscheduled observations are inaccessible
    reference[0, slots[0, :-1]] = -.6 * (np.arange(1, 6) + .5)
    got = pathc.window_lr(reference, slots)
    np.testing.assert_allclose(got, [[1, 3, 6, 10, 12, -np.inf]])


@pytest.mark.parametrize("alpha", [.0125, .00625])
def test_clopper_pearson_inverts_each_one_sided_tail(alpha):
    n, k = 17, 4
    assert pathc.cp(0, n, alpha) == pytest.approx((0., 1 - alpha ** (1 / n)))
    assert pathc.cp(n, n, alpha) == pytest.approx((alpha ** (1 / n), 1.))
    low, high = pathc.cp(k, n, alpha)

    def probability(p, counts):
        return sum(comb(n, j) * p**j * (1-p)**(n-j) for j in counts)

    assert probability(low, range(k, n+1)) == pytest.approx(alpha, abs=1e-13)
    assert probability(high, range(k+1)) == pytest.approx(alpha, abs=1e-13)


def test_write_needs_two_consecutive_clean_anchors_and_aligned_residuals():
    ordinary = np.full((5, 2000), 1.2)
    audit = np.full_like(ordinary, .6)
    ordinary[:, 0] = np.nan
    audit[:, :20] = np.nan
    audit[:, 20:24] = 1.2
    ordinary[:, 1:3] = .6
    audit[1, 21] = .6
    ordinary[2, 2] = .9  # strict residual condition
    ordinary[3, 2] = 1.2
    ordinary[3, 3:5] = .6
    ordinary[4, 1:3] = 1.2
    ordinary[4, 20:22] = .6  # contemporaneous observations do not count
    public = SimpleNamespace(ordinary=ordinary, audit=audit)
    np.testing.assert_array_equal(pathc.write_ticks(public), [22, 0, 0, 24, 0])


def test_integrated_support_ledger_and_full_tariff():
    results = pathc.run_integrated_bundle(19000, {"Fixed-LR": 2.})
    adaptive, fixed = "Adaptive-Burst", "Fixed-LR"
    assert set(results) == {"Audit-Only", "Zero-Probe", "No-Repair"} | {
        f"{method}/{arm}" for method in (adaptive, fixed) for arm in ("A3", "A8")
    }
    for arm, worlds in results.items():
        assert set(worlds) == {"null", "H", "V", "BOTH"}
        for world, row in worlds.items():
            assert row["support"] == (.6, 1.2)
            assert certified_actions(*row["support"], MAIN_THRESHOLDS) == (1, 1, 1, None)
            assert row["ledger_breaches"] == 0 and .9 <= row["coverage"] <= 1
            assert 0 <= row["service"] <= 1
            assert row["utility"] <= -PROBE_COST * row["reads"] / pathc.T + 1e-12
            if arm in ("Zero-Probe", "Audit-Only"):
                assert row["reads"] == 0
            elif arm.startswith(fixed):
                assert row["reads"] == 320
            else:
                assert 0 < row["reads"] <= 320
                assert row["reads"] == results[f"{adaptive}/A3"][world]["reads"]
            if arm in ("Zero-Probe", "No-Repair") or world in ("null", "V"):
                assert row["write_tick"] == 0
            else:
                assert row["write_tick"] == results["Audit-Only"][world]["write_tick"]


def test_late_carry_in_and_inclusive_matched_deadline():
    slots = np.array([[18], [56], [58], [16]])
    trace = pathc.Trace(slots, np.ones_like(slots, bool))
    calls = pathc.confirmations(trace, np.full((4, pathc.T), .6))
    assert np.flatnonzero(calls.any(0)).tolist() == [9, 10, 29, 30]
    assert pathc._matched(calls, np.full(4, 11)).tolist() == [True, True, False, False]


def test_fixed_cooldown_threshold_sleep_and_unbought_slots_cannot_change_a_trace():
    # Only the fixed-cooldown variant sleeps after a positive score of 0.1.
    ref = np.full((1, pathc.SLOTS), np.nan)
    slots = [1, 5, 6, 10, 14]
    ref[0, slots] = -.6*(np.array([.1, 1.5, 1., -.2, 3.])+.5)
    trace = pathc._sequential(ref, 5, 2.4, 3, [1], mu=.125)
    assert trace.slots.tolist() == [slots]
    assert trace.exits.tolist() == [[False, False, True, False, True]]
    ids = [19001, 19007, 19055]
    episode, _ = pathc.make_episode(ids, "BOTH")
    original = pathc.adaptive(ids, episode.reference, 320)
    paid = np.full_like(episode.reference, np.nan)
    rows, cols = np.nonzero(original.slots < pathc.SLOTS)
    ix = (rows, original.slots[rows, cols])
    paid[ix] = episode.reference[ix]
    repeat = pathc.adaptive(ids, paid, 320)
    np.testing.assert_array_equal(original.slots, repeat.slots)
    np.testing.assert_array_equal(original.exits, repeat.exits)


def test_decusum_alg3_positive_score_undershoot_clipping_and_restart():
    ref = np.full((1, pathc.SLOTS), np.nan)
    # W=0.1 buys slot 1 immediately. W then drops to -0.3, skipping
    # ceil(0.3/0.125)=3 slots. The next fall clips to -0.5 and skips four.
    slots = [0, 1, 5, 10, 11, 12]
    ref[0, slots] = -.6*(np.array([.1, -.4, -2., 1., .5, .5])+.5)
    trace = pathc._decusum(ref, 6, mu=.125, h_sleep=.5, A=1.)
    assert trace.slots.tolist() == [slots]
    # Equality crosses. The next read starts from zero without a cooldown.
    assert trace.exits.tolist() == [[False, False, False, True, False, True]]
    released = np.full((1, pathc.T), 1.2)
    released[0, 6] = .6
    assert np.flatnonzero(pathc.confirmations(trace, released)).tolist() == [6]


@pytest.mark.parametrize("cap,mu,h_sleep", [(0, .125, .5), (320, .03125, 1.), (600, .125, 0.)])
def test_decusum_alg3_matches_slotwise_recovery_and_hard_cap(cap, mu, h_sleep):
    public, _ = pathc.make_episode([19000, 19001, 19255], "null")
    trace = pathc._decusum(public.reference, cap, mu, h_sleep, A=2.5)
    assert trace.slots.shape == trace.exits.shape == (3, cap)
    for row, tape in enumerate(public.reference):
        w, bought = 0., 0
        for slot in range(pathc.SLOTS):
            if bought == cap:
                break
            if w < 0:
                w = min(0., w+mu)
                continue
            assert trace.slots[row, bought] == slot
            w = max(-h_sleep, w + (-tape[slot]/.6 - .5))
            assert trace.exits[row, bought] == (w >= 2.5)
            if w >= 2.5:
                w = 0.
            bought += 1
        assert (trace.slots[row, bought:] == pathc.SLOTS).all()
        assert not trace.exits[row, bought:].any()


@pytest.mark.parametrize("cap", [320, 600])
def test_dev_calibration_isolation_and_simultaneous_method_order(monkeypatch, cap):
    uniform = pathc._uniform

    def dev_only(ids, *args):
        assert np.isin(ids, pathc.DEV).all()
        return uniform(ids, *args)

    monkeypatch.setattr(pathc, "_uniform", dev_only)
    params = pathc.calibrate(cap)
    assert pathc.COOLDOWN == "Fixed-Cooldown-CuSum" and pathc.DE == "DE-CuSum-Alg3"
    assert params[pathc.COOLDOWN] == {320: dict(mu=.125, K=22, A=2.8),
                                      600: dict(mu=0., K=10, A=3.2)}[cap]
    assert params["cooldown_recall"] == {320: 176/256, 600: 230/256}[cap]
    assert params[pathc.DE] in pathc._de_grid(cap)
    for name, rates in params["dev_null_rates"].items():
        assert max(rates) <= (.042 if name in (pathc.COOLDOWN, pathc.DE) else .045)
    ids = [19000, 19001, 19255]
    public, _ = pathc.make_episode(ids, "V")
    schedules = pathc._schedules(ids, cap)

    def run(order):
        return {m: pathc._detect(ids, public.reference, cap, m, params, schedules) for m in order}

    forward = run(pathc.METHODS)
    back = run(reversed(pathc.METHODS))
    for method, trace in forward.items():
        assert trace.slots.shape == (len(ids), cap)
        assert not trace.exits[trace.slots == pathc.SLOTS].any()
        for slots in trace.slots:
            assert np.all(np.diff(slots[slots < pathc.SLOTS]) > 0)
        np.testing.assert_array_equal(trace.slots, back[method].slots)
        np.testing.assert_array_equal(trace.exits, back[method].exits)


def test_a8_first_proposal_uses_numpy_forecast_and_current_probe(monkeypatch):
    from hegel_v2 import imm_a3

    monkeypatch.setattr(imm_a3, "_native", None)
    predictor = pathc._Continuation("A8")
    model, prior = predictor.model, predictor.checkpoint
    probe = pathc.ProbeResult("std_0", 0., -.8, PROBE_COST)
    predictor.ingest((probe,), None, None)
    forecast = model.predict_factored(prior)
    state = model.read_factored(forecast, probe.value, 0., pathc.SIGMA_REF**2)
    p = model.marginal(state).reshape(model.nh, model.nv).sum(axis=1)
    _, _, lo, hi = imm_a3._single_band(p, predictor.atoms, 0.)
    assert predictor.proposal() == pytest.approx((lo, hi), abs=1e-12)
    assert predictor.checkpoint is prior


@pytest.mark.parametrize("arm", ["A3", "A8"])
def test_lazy_replay_matches_eager_after_multiple_released_audits(arm):
    eager, lazy = pathc._Continuation(arm), pathc._Continuation(arm)
    for i in range(45):
        probes = (pathc.ProbeResult("std_0", 0., -.8, PROBE_COST),) * (i % 3)
        y = .6+.05*np.cos(i) if i else None
        z = None if i < 20 else (.6 if i < 38 else 1.2)
        for predictor in (eager, lazy):
            predictor.ingest(probes, y, z)
        band = eager.proposal()
        if i in (0, 18, 23, 40, 44):
            assert lazy.proposal() == pytest.approx(band, abs=1e-11)
            np.testing.assert_allclose(lazy.checkpoint.weights, eager.checkpoint.weights, atol=1e-12)


def test_integrated_paired_bootstrap_preserves_exact_zero_with_offsetting_holds(monkeypatch):
    monkeypatch.setattr(pathc, "BOOTSTRAP_DRAWS", 256)
    probes = [(None,)] + [()]*(pathc.T-1)
    target = np.full(pathc.T, .6)
    ledger = SimpleNamespace(verify_invariant=lambda _: True)

    def episode(holds):
        output = np.full((pathc.T, 2), .6)
        output[:holds, 1] = 1.2
        return pathc._decision_metrics(output, 0, ledger, probes, target, 1)

    # Each episode pays two cents for a probe. One fewer hold in null
    # saves five cents, exactly offset by one extra hold in H in bundle 1.
    low, base, high = map(episode, range(3))
    bundles = [{arm: dict.fromkeys(pathc.WORLDS, base) for arm in pathc.ARMS} for _ in range(2)]
    for bundle in bundles:
        bundle["Adaptive-Burst/A8"]["null"] = low
    bundles[0]["Adaptive-Burst/A8"]["H"] = high
    summary = pathc.summarize_integrated(bundles)
    delta = summary["contrasts"]["Adaptive-Burst/A8 - Adaptive-Burst/A3"]["macro"]
    assert delta["utility"] == dict(estimate=5/(800*pathc.T), lower95=0.0, upper95=5/(400*pathc.T))
    for metric in ("event_loss", "non_probe_loss"):
        assert delta[metric] == dict(estimate=-5/800, lower95=-5/400, upper95=0.0)


def test_exact_break_even_and_full_window_null_counting():
    a = dict(reads=np.array([6, 4]), holds=np.array([10, 4]), wrong=np.array([0, 1]))
    b = dict(reads=np.array([0, 0]), holds=np.array([5, 12]), wrong=np.array([2, 0]))
    # Three saved holds + one saved mistake over ten reads.
    assert pathc._break_even(a, b)["exact"] == "1/25"
    assert pathc._break_even(a, a)["price"] is None
    calls = np.zeros((2, pathc.T), bool)
    calls[0, [0, 3, 20, 21, 1999]] = True
    calls[1, [11, 135, 1980, 1989]] = True
    full = np.lib.stride_tricks.sliding_window_view(calls, pathc.W, axis=1)
    assert pathc._null_rates(calls, np.array([1, 300])) == (.5, full.any(axis=2).mean())
