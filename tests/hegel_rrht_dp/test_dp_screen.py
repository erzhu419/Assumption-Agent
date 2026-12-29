"""Independent physics, information flow and paired screen checks."""

from dataclasses import astuple, fields
from itertools import product
import json
from math import log
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import k1

# Allow the pytest executable to find the checkout without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegel_rrht_dp import controller, models, runner
from hegel_rrht_dp.simulator import (
    CANDIDATES, DT, FORCED, PREFIX, REPLAY, SOFTENING, TIMES, WORLDS,
    Design, Environment, PublicObservation, WorldConfig, heldout_panel,
    integrate_batch, seed_streams,
)


VARIANCES = {
    "gravity": 4.283, "fractional": 5.721, "extra_dimensions": 4.248,
    "yukawa": 5.677, "oscillator": 6.332,
}
ARMS = (
    "RRHT-Full", "Flat-BMD-Open", "Tree-FrozenAncestor", "Tree-LockFirst",
    "Tree-ClutterBayes", "Tree-GeistConserved", "GBOED-FixedLibrary",
)


def test_softened_initial_accelerations_and_calibration():
    assert set(WORLDS) == VARIANCES.keys()
    assert (DT, SOFTENING) == (0.005, 0.05)
    np.testing.assert_array_equal(TIMES, np.arange(0.5, 5.1, 0.5))
    s = np.hypot([0.65, 1.50, 4.00], 0.05)
    q = np.array([0.5, 2.0, 0.5])
    acc = {}
    for name, variance in VARIANCES.items():
        config = WorldConfig(name)
        assert config.sigma_obs == pytest.approx(0.05 * np.sqrt(variance))
        acc[name] = config.force(s, 0.0, q)
    np.testing.assert_allclose(acc["gravity"], q / (2 * np.pi * s), rtol=1e-13)
    np.testing.assert_allclose(acc["fractional"], q / (2 * np.pi * s**2), rtol=1e-13)
    np.testing.assert_allclose(acc["oscillator"], 5 * acc["gravity"], rtol=1e-13)
    for name, expected in (
        ("extra_dimensions", [2.45846, 1.25742, 1.00056]),
        ("yukawa", [0.90596, 0.71199, 0.27970]),
    ):
        np.testing.assert_allclose(acc[name] / acc["gravity"], expected, atol=1e-4, rtol=0)


def _reference(name, design, epoch):
    """Scalar Cartesian ODE, independent of the simulator's force functions."""
    q = design.q
    pi = np.pi

    def rhs(t, state):
        x, y, vx, vy = state
        r = np.hypot(x, y)
        s = np.hypot(r, 0.05)
        f = q / (2 * pi * s)
        if name == "fractional":
            f /= s
        elif name == "extra_dimensions":
            f = q / 4 * sum(s / (s**2 + (n * pi)**2)**1.5 for n in range(-20, 21))
        elif name == "yukawa":
            f = q * k1(s / 2) / (4 * pi)
        elif name == "oscillator":
            f *= 5 * np.cos((epoch + t) * pi / 2)
        return vx, vy, -f * x / r, -f * y / r

    c, s = np.cos(design.angle), np.sin(design.angle)
    initial = (design.r0 * c, design.r0 * s, -design.v_tan * s, design.v_tan * c)
    solution = solve_ivp(rhs, (0, 5), initial, t_eval=TIMES, method="DOP853",
                         rtol=1e-10, atol=1e-12)
    assert solution.success
    return solution.y[:2].T


@pytest.mark.parametrize("world", VARIANCES)
def test_both_integrators_against_independent_ode(world):
    designs = [Design(0.65, 2.0, 0.45, 0.3), Design(1.5, 0.5, 0.65, -1.07)]
    for epoch in ((0.0, 1.27) if world == "oscillator" else (0.0,)):
        truth = np.stack([_reference(world, d, epoch) for d in designs])
        for scheme in ("yoshida4", "rk4"):
            path = integrate_batch(designs, WorldConfig(world).force, TIMES,
                                   t_start=epoch, integrator=scheme)
            assert path.shape == (2, 10, 2)
            assert np.linalg.norm(path - truth, axis=-1).max() < 1e-4


def test_query_schedule_and_sealed_panel():
    assert len(PREFIX) == 4
    assert all((d.r0 < 2) == (d.q < 1) for d in PREFIX)
    for r, q in ((0.65, 0.5), (4.0, 2.0)):
        assert len({d.v_tan for d in PREFIX if (d.r0, d.q) == (r, q)}) == 2
    assert len(REPLAY) == 20 and REPLAY[:4] == PREFIX
    assert FORCED == {8: Design(0.65, 2.0, 0.45), 16: Design(4.0, 0.5, 0.4)}
    assert REPLAY[4:6] == (FORCED[8], FORCED[16])
    assert len(CANDIDATES) == len(set(CANDIDATES)) == 16
    for r, q in product((0.7, 1.5, 3.8, 4.6), (0.5, 2.0)):
        assert len({d.v_tan for d in CANDIDATES if (d.r0, d.q) == (r, q)}) == 2
    panel = heldout_panel(seed_streams(11)[1])
    assert len(panel) == len(set(panel)) == 48
    assert set(panel).isdisjoint(REPLAY + CANDIDATES)
    radii = ((0.55, 0.85), (1.2, 2.0), (3.5, 5.0))
    for i, ((lo, hi), q) in enumerate(product(radii, (0.5, 2.0))):
        cell = panel[i * 8:i * 8 + 8]
        assert all(lo <= d.r0 <= hi and d.q == q and 0.2 <= d.v_tan <= 0.8 for d in cell)
        assert len({d.angle for d in cell}) == 8


def test_isolated_noise_panel_and_controller_streams():
    a, b = Environment("gravity", 6), Environment("gravity", 6, noise_seed=51)
    assert a.panel == b.panel
    np.testing.assert_array_equal(a.truth, b.truth)
    assert {f.name for f in fields(PublicObservation)} == {
        "query_idx", "design", "times", "observed_positions", "t_start",
    }
    assert {f.name for f in fields(Design)} == {"r0", "q", "v_tan", "angle"}
    first, second = (env.observe(0, PREFIX[0]) for env in (a, b))
    assert type(first) is type(second) is PublicObservation
    assert first.design == second.design == PREFIX[0]
    assert not np.array_equal(first.observed_positions, second.observed_positions)
    noise, panel, agent = seed_streams(6)
    noise.normal(size=500)
    assert heldout_panel(panel) == a.panel
    np.testing.assert_array_equal(agent.random(20), seed_streams(6)[2].random(20))


def test_runner_exposes_only_calibration_and_public_data(monkeypatch):
    env = Environment("fractional", 18)
    sequence = []

    class Probe:
        edits_accepted = pool_events = fit_failures = 0
        gate_events = []

        def __init__(self, arm, start, sigma_obs, rng):
            assert (arm, start, sigma_obs) == ("RRHT-Full", "split", env.sigma_obs)
            assert isinstance(rng, np.random.Generator)
            self.meter = models.RolloutMeter()

        def choose(self, i):
            assert i == len(sequence) // 2
            return CANDIDATES[i % len(CANDIDATES)]

        def predict(self, design, i, t_start):
            assert type(design) is Design and design not in env.panel
            assert t_start == 0
            sequence.append(("predict", i))

        def observe(self, obs):
            assert type(obs) is PublicObservation and obs.design not in env.panel
            assert obs.observed_positions.shape == (10, 2)
            sequence.append(("observe", obs.query_idx))

        def posterior(self):
            return ()

    monkeypatch.setattr(runner, "Controller", Probe)
    monkeypatch.setattr(runner, "predict_mean", lambda *args: np.zeros_like(env.truth))
    runner._episode(env, "active", "split", "RRHT-Full", range(5))
    assert sequence == [(step, i) for i in range(20) for step in ("predict", "observe")]


def _draws(posterior):
    meter = models.RolloutMeter()
    means = models.predict_mean(posterior, CANDIDATES, TIMES, np.random.default_rng(45), meter)
    before = meter.used
    scores = models.acquisition(posterior, CANDIDATES, 0.1, np.random.default_rng(19), meter)
    assert meter.used - before == 64 * 16
    assert means.shape == (16, 10, 2) and scores.shape == (16,)
    return means, scores


def _assert_equivalent(left, right):
    pred_a, scores_a = _draws(left)
    pred_b, scores_b = _draws(right)
    np.testing.assert_allclose(pred_a, pred_b, rtol=0, atol=1e-9)
    np.testing.assert_allclose(scores_a, scores_b, rtol=0, atol=1e-9)
    assert np.argmax(scores_a) == np.argmax(scores_b)
    assert np.ptp(scores_a) > 0


def test_clones_conserve_base_measure_mean_and_eig():
    def split():
        return models.Hypothesis("inv_r", "split_q", np.array([[0.12], [0.22]]),
                                 np.array([[[1e-5]], [[2e-5]]]))

    pooled = models.Hypothesis("inv_r2", "pooled", np.array([[0.19]]), np.array([[[1e-4]]]))
    reference = ((pooled, 0.4), (split(), 0.6))
    clones = tuple((split(), 0.6 / 4) for _ in range(4))
    _assert_equivalent(reference, clones[:2] + ((pooled, 0.4),) + clones[2:])


def test_identical_predictions_have_exactly_zero_information():
    rng = np.random.default_rng(48)
    identical = np.repeat(rng.normal(size=(1, 16, 10, 2)), 64, axis=0)
    np.testing.assert_allclose(models.eig(identical, 0.1, rng), np.zeros(16), atol=1e-9)
    fixed = models.Hypothesis("inv_r", "pooled", np.array([[0.13]]), np.zeros((1, 1, 1)))
    scores = models.acquisition(((fixed, 1.0),), CANDIDATES, 0.1, rng, models.RolloutMeter())
    np.testing.assert_allclose(scores, np.zeros(16), atol=1e-9)


def test_clutter_and_gaussian_acquisition_keep_rng_coupled():
    paths = np.random.default_rng(701).normal(size=(64, 16, 10, 2))
    ordinary, robust = (np.random.default_rng(38) for _ in range(2))
    models.eig(paths, 0.1, ordinary)
    models.eig(paths, 0.1, robust, clutter=True)
    np.testing.assert_array_equal(ordinary.random(128), robust.random(128))


def test_conserved_reference_and_eligible_birth_odds():
    seed = models.initial("inv_r", "split_q")
    alternate = models.initial("inv_r", "pooled")
    newborn = models.initial("power_law", "split_q")
    for geist in (False, True):
        ledger = controller.EvidenceLedger(geist=geist)
        original = ledger.base_measure.copy()
        ledger.admit({seed.key: seed, alternate.key: alternate})
        ledger.update({seed.key: -6., alternate.key: -2.})
        ledger.update({seed.key: -5., alternate.key: -3.})
        odds = ledger.log_mass[alternate.key] - ledger.log_mass[seed.key]
        expected = (2 + 2 * 4 / 2.2) / 2.2 if geist else 6.
        assert odds == pytest.approx(expected)
        # Only the split branch is eligible after locking. Two equally
        # supported laws within it should have equal conditional weight.
        eligible = {seed.key: seed, newborn.key: newborn}
        ledger.admit(eligible)
        assert ledger.weights(eligible)[newborn.key] == pytest.approx(0.5)
        before = ledger.weights()
        assert ledger.admit(eligible) == "duplicate"
        assert ledger.weights() == before
        assert ledger.base_measure == original
        assert sum(original.values()) == pytest.approx(1.)


def test_whole_trajectory_gaussian_and_clutter_normalization():
    rng = np.random.default_rng(39)
    mu = rng.normal(size=20)
    u = rng.normal(scale=0.05, size=(20, 3))
    obs = mu + rng.normal(scale=0.2, size=20)

    def dense_logpdf(sd):
        cov = u @ u.T + np.eye(20) * sd**2
        q = (obs - mu) @ np.linalg.solve(cov, obs - mu)
        return -0.5 * (20 * log(2 * np.pi) + np.linalg.slogdet(cov)[1] + q)

    ordinary = dense_logpdf(0.1)
    robust = np.logaddexp(log(0.95) + ordinary, log(0.05) + dense_logpdf(1.0))
    for clutter, expected in ((False, ordinary), (True, robust)):
        score = models.log_predictive((mu, u), obs.reshape(10, 2), 0.1, clutter=clutter)
        assert score == pytest.approx(expected, abs=1e-9)


def test_meter_charges_fractional_durations_atomically():
    meter = models.RolloutMeter(cap=5)
    meter.charge(3, duration=2.5)
    assert meter.used == 1.5
    with pytest.raises(models.BudgetExceeded):
        meter.charge(4)
    assert meter.used == 1.5
    meter.charge(7, duration=2.5)
    assert meter.used == 5


def test_executable_sharing_and_absolute_time():
    low, high = (Design(1.6, q, 0.4, 0.13) for q in (0.5, 2.0))
    model = models.Hypothesis("cos_mod_inv_r", "split_q",
                              np.array([[0.12, 1.1, 0.4], [0.28, 1.9, -0.5]]),
                              np.zeros((2, 3, 3)))
    meter = models.RolloutMeter()
    paths = model.predict((low, high), TIMES, meter, t_start=0.82)
    assert meter.used == 2
    for d, (a, b, c), actual in zip((low, high), model.theta, paths):
        def modulation(s, t, q):
            return a * q * np.cos(b * t + c) / s

        expected = integrate_batch([d], modulation, t_start=0.82)
        np.testing.assert_allclose(actual, expected[0], atol=1e-10, rtol=0)


def test_laplace_precision_and_budget_exhausted_refit():
    env = Environment("gravity", 17)
    observations = [env.observe(i, d) for i, d in enumerate(PREFIX)]
    keys = (("inv_r", "split_q"), ("inv_r", "pooled"))
    meter = models.RolloutMeter()
    fits = models.fit_models(keys, observations, env.sigma_obs, {}, meter)
    pooled = fits[keys[1]]
    assert pooled.fit_status == "ok"
    assert pooled.covariance.item() > 0
    assert np.all(pooled.covariance.item() < fits[keys[0]].covariance[:, 0, 0])
    a = pooled.theta.item()
    h = 1e-6
    plus = integrate_batch(PREFIX, lambda s, t, q: (a + h) * q / s)
    minus = integrate_batch(PREFIX, lambda s, t, q: (a - h) * q / s)
    jac = (plus - minus) / (2 * h)
    prior = models.KERNELS["inv_r"].scale.item() ** -2
    precision = np.square(jac / env.sigma_obs).sum() + prior
    assert 1 / pooled.covariance.item() == pytest.approx(precision, rel=1e-3)
    tiny = models.RolloutMeter(cap=1)
    assert models.fit_models(keys, observations, env.sigma_obs, fits, tiny) == fits
    assert tiny.used == 0


def _after_prefix():
    env = Environment("gravity", 17)
    tree = controller.Controller("RRHT-Full", "split", env.sigma_obs, seed_streams(17)[2])
    for i, design in enumerate(PREFIX):
        tree.predict(design, i)
        tree.observe(env.observe(i, design))
    return tree, env


def test_newborns_and_flat_compilation():
    tree, _ = _after_prefix()
    weights = tree.ledger.weights()
    assert sum(weights.values()) == pytest.approx(1)
    for key in product(("yukawa_k1", "power_law"), ("split_q", "pooled")):
        assert weights[key] > 0
    assert tree.sharing == "split_q"
    kept = sorted(tree.active)
    assert all(k[1] == tree.sharing for k in kept)
    total = sum(weights[k] for k in kept)
    flat = tuple((tree.laws[k], weights[k] / total) for k in kept)
    _assert_equivalent(tree.posterior(), flat)


def test_prospective_gate_requires_two_predictions_before_updates():
    tree, env = _after_prefix()
    pending = tree.pending_gate
    duel = pending.incumbent, pending.challenger
    assert duel[0] != duel[1] and pending.gain == 0
    for i in (4, 5):
        obs = env.observe(i, REPLAY[i])
        with pytest.raises(RuntimeError):
            tree.observe(obs)
        assert not tree.gate_events
        assert (tree.pending_gate.incumbent, tree.pending_gate.challenger) == duel
        previous = tree.pending_gate.gain
        tree.predict(REPLAY[i], i)
        assert tree.pending_gate.gain == previous
        tree.observe(obs)
    assert tree.pending_gate is None and len(tree.gate_events) == 1
    event = tree.gate_events[0]
    assert event["t"] == 4
    assert (event["incumbent"], event["challenger"]) == duel
    assert event["accepted"] == (event["gain"] > np.log(2))


def test_normalization_uses_initial_position_and_mean_of_logs():
    panel = heldout_panel(seed_streams(15)[1])
    origin = np.array([[d.r0 * np.cos(d.angle), d.r0 * np.sin(d.angle)] for d in panel])
    displacement = np.arange(1, 11)[None, :, None] * np.array([0.1, 0.2])
    truth = origin[:, None] + displacement
    scale = np.repeat(np.arange(6), 8)[:, None, None]
    errors = runner.cell_errors(truth + scale * displacement, truth, panel)
    np.testing.assert_allclose(errors, np.arange(6)**2, atol=1e-13)
    matrix = np.arange(4)[:, None] + errors[None]
    logs = np.log(matrix + 1e-4)
    out = runner.endpoints(matrix)
    assert out["L"] == pytest.approx(logs.mean())
    assert out["L_crossed"] == pytest.approx(logs[:, [1, 4]].mean())
    assert out["L_t20"] == pytest.approx(logs[-1].mean())


def test_paired_stop_loss_sign_wins_and_strict_crossed_gain():
    rows = []
    for mode, world, start, arm, seed in product(
        ("replay", "active"), WORLDS, ("split", "pooled"), ARMS, range(8)
    ):
        # A large seed effect tests pairing, even with opposite row orders.
        row = dict.fromkeys(runner.METRICS, 0)
        row.update(mode=mode, world=world, start=start, arm=arm, seed=seed, L=seed * 5)
        if arm in {"Flat-BMD-Open", "Tree-FrozenAncestor"}:
            if start == "split":
                row["L"] += 0.3 if seed < 6 else -0.1
                row["L_crossed"] = 0.1
            else:
                row["L"] += 0.05
        rows.append(row)
    rows.sort(key=lambda r: r["seed"] if r["arm"] == "RRHT-Full" else -r["seed"])
    result = runner.summarize(rows, 8)
    assert result["passed"] == {"active": True, "replay": True}
    gate = result["gates"]["active"]["yukawa"]["Tree-FrozenAncestor"]
    assert gate["wins_split"] == 6
    assert gate["D_split"] == pytest.approx(0.2)
    assert gate["interaction"] == pytest.approx(0.15)
    for row in rows:
        if (row["mode"], row["world"], row["start"], row["arm"]) == (
            "active", "yukawa", "split", "Tree-FrozenAncestor"
        ):
            row["L_crossed"] = 0
    assert runner.summarize(rows, 8)["passed"] == {"active": False, "replay": True}
    split = {"D": log(1 / 0.85), "wins": 6, "D_crossed": 1.0}
    assert runner._gate("extra_dimensions", split, {"D": 0}, 8)["passed"]
    assert not runner._gate("extra_dimensions", split, {"D": 0.1}, 8)["passed"]
    assert not runner._gate("yukawa", dict(split, wins=5), {"D": 0}, 8)["passed"]
    for world in ("gravity", "fractional", "oscillator"):
        assert runner._gate(world, split, {"D": -log(1.05)}, 8)["passed"]
        assert not runner._gate(world, split, {"D": -0.05}, 8)["passed"]


def test_one_seed_complete_screen_finite_and_capped():
    rows = runner.run_sweep(seeds=1)
    keys = set(product(("replay", "active"), WORLDS, ("split", "pooled"), ARMS))
    assert len(rows) == len(keys) == 140
    assert {(r["mode"], r["world"], r["start"], r["arm"]) for r in rows} == keys
    json.dumps(rows, allow_nan=False)
    for row in rows:
        assert row["seed"] == 0
        assert 0 < row["rollouts_used"] <= 65_536
        assert np.shape(row["E_tc"]) == (4, 6)
        assert np.all(np.asarray(row["E_tc"]) >= 0)
        for key in ("L", "L_crossed", "L_t20", "wall_ms"):
            assert np.isfinite(row[key])
        if row["arm"] in {"Tree-FrozenAncestor", "GBOED-FixedLibrary"}:
            assert row["pool_events"] == 0
        if row["arm"] == "Tree-LockFirst":
            assert row["pool_events"] <= 1
        if row["arm"] == "RRHT-Full":
            events = row["gate_events"]
            assert [event["t"] for event in events] == [4, 8, 12, 16]
            assert row["edits_accepted"] == sum(event["gain"] > log(2) for event in events)
        queries = [tuple(d) for d in row["queries"]]
        assert len(queries) == 20
        if row["mode"] == "replay":
            assert queries == list(map(astuple, REPLAY))
        else:
            assert queries[:4] == list(map(astuple, PREFIX))
            for i in range(4, 20):
                allowed = (FORCED[i],) if i in FORCED else CANDIDATES
                assert queries[i] in map(astuple, allowed)
