"""Track C physics, information boundaries and real-time admission checks."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hegel_dualprior import exp_c_stiff_ode as exp


# Known rates are used only to certify representability, never for search.
CASES = {
    "stiff_vdp": (12, (2., 0.), (-1.5, 1.), [1., 1., 50.]),
    "robertson": (1000, (1., 0., 0.), (.8, 0., .2), [.04, 1e4, 3e7]),
    "oregonator": (20, (3.75, 1.36, 3.65), (3.55, 1.39, 3.65), [100., .08, .2, .35, 1.]),
    "enzyme_mm": (6, (1., 0.), (.6, .1), [1., .5, 50., 50., 1., 50.]),
}


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def training():
    return {name: exp.reference(name) for name in CASES}


@pytest.mark.parametrize("name", CASES)
def test_reference_convergence_and_transients(training, name):
    end, ic1, ic2, _ = CASES[name]
    for holdout, initial in enumerate((ic1, ic2)):
        t, states = exp.reference(name, holdout=True) if holdout else training[name]
        assert states.shape == (120, len(initial)) and np.isfinite(states).all()
        assert t[0] == 0 and t[-1] == end and np.all(np.diff(t) > 0)
        np.testing.assert_array_equal(states[0], initial)
        times, tighter = exp.reference(name, holdout=bool(holdout), tight=True)
        np.testing.assert_array_equal(t, times)
        assert np.max(abs(states - tighter) / states.std(axis=0)) < 1e-5
        if name == "robertson":
            np.testing.assert_allclose(t[1:], np.geomspace(1e-4, 1e3, 119))
            np.testing.assert_allclose(states.sum(axis=1), 1., atol=1e-11, rtol=0)
        elif name == "oregonator":
            x = states[:, 0]
            peaks = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])) + 1
            assert len(peaks) >= 3 and x[peaks[-1]] - x.min() > .15
        else:
            assert (t < .05).sum() > 2


@pytest.mark.parametrize("dim", [2, 3])
def test_frozen_unique_shuffles_and_free_true_families(dim):
    libraries = [exp.library(dim, order) for order in (5101, 5102, 5103)]
    orders = [tuple(m.channels for m in lib) for lib in libraries]
    assert len(set(orders)) == 3
    assert orders[0] == tuple(m.channels for m in exp.library(dim, 5101))
    assert all(set(order) == set(orders[0]) for order in orders)
    lib = libraries[0]
    # Permuting the columns of a linear kinetic model is just a rate relabeling.
    keys = {tuple(sorted(c.tobytes() for c in np.moveaxis(m.matrix, -1, 0))) for m in lib}
    assert len(keys) == len(lib) == 60
    assert all(m.complexity == exp.canonical_complexity(m) for m in lib)
    states = np.random.default_rng(5).uniform(.01, 2., (12, dim))
    for name, (_, ic1, _, rates) in CASES.items():
        if len(ic1) != dim:
            continue
        model, = [m for m in lib if m.channels == exp.truth_key(name)]
        assert model.matrix.shape[-1] == len(rates)
        design = model.matrix.reshape(-1, len(rates))
        assert np.linalg.matrix_rank(design) == len(rates)
        values = exp.features(states) @ (model.matrix @ rates).T
        np.testing.assert_allclose(values, [exp.rhs(name, s) for s in states], rtol=1e-11)
        scale = np.array([.3, 1e-5, .1])[:dim]
        fun = exp._dynamics(model, np.array(rates), scale, np.inf)
        np.testing.assert_allclose([fun(0., s/scale)*scale for s in states], values, rtol=1e-11)


def forbidden(*args, **kwargs):
    raise AssertionError("Access outside the current stage")


def test_zero_false_exclusions_in_128_solver_free_screens(training, monkeypatch):
    monkeypatch.setattr(exp, "solve_ivp", forbidden)
    trials = 0
    for name, (t, states) in training.items():
        for seed in range(32):
            data = exp.observe(t, states, seed)
            np.testing.assert_allclose(data.sigma, .02 * np.maximum(states.std(axis=0), 1e-8))
            lib = exp.library(states.shape[1], 5101 + seed % 3)
            ranked = exp.weak_screen(data, lib)
            assert sorted(i for _, i, _ in ranked) == list(range(len(lib)))
            scores = [score for score, _, _ in ranked]
            assert scores == sorted(scores)
            true, = [(score, theta) for score, i, theta in ranked
                     if lib[i].channels == exp.truth_key(name)]
            assert np.isfinite(true[0]) and np.isfinite(true[1]).all()
            trials += 1
            if seed == 0:
                replay = exp.observe(t, states, seed)
                np.testing.assert_array_equal(replay.observed, data.observed)
                assert not np.array_equal(data.observed, exp.observe(t, states, 1).observed)
                for original, repeat in zip(ranked, exp.weak_screen(replay, lib), strict=True):
                    assert original[:2] == repeat[:2]
                    np.testing.assert_array_equal(original[2], repeat[2])
    assert trials == 128


@pytest.mark.parametrize("arm", exp.ARMS)
def test_sealed_search_and_wall_budget(training, monkeypatch, arm):
    data = exp.observe(*training["enzyme_mm"], seed=1)
    lib = exp.library(2, 5102)
    monkeypatch.setattr(exp, "reference", forbidden)
    monkeypatch.setattr(exp, "truth_key", forbidden)
    monkeypatch.setattr(exp, "loss", forbidden)
    budget = .25
    start = perf_counter()
    result = exp.search(data, lib, arm, budget)
    elapsed = perf_counter() - start
    assert 0 <= result["screen_s"] <= result["wall_s"] <= budget
    assert result["wall_s"] <= elapsed <= budget + .02
    admitted, times = result["admitted"], result["admission_s"]
    assert len(set(admitted)) == len(admitted) == len(times) > 0
    assert times == sorted(times) and 0 <= times[0] <= times[-1] < budget
    assert result["winner"] in admitted and np.isfinite(result["params"]).all()
    if arm == exp.FLAT:
        assert admitted == list(range(len(admitted)))
    if arm != exp.EXPLICIT:
        assert result["explicit_blowups"] == 0


def test_component_normalization_and_capped_failures():
    truth = np.array([[0., 0.], [2., 2e-5]])
    for pred, expected in ((truth, 0.), (truth + [2., 1e-5], 2.5),
                           (None, 1e4), (truth + 1e6, 1e4)):
        error, log_loss = exp.loss(pred, truth)
        assert error == pytest.approx(expected)
        assert log_loss == pytest.approx(np.log(1e-4 + expected))


def test_scoring_cannot_retry_an_alternate_model(training, monkeypatch):
    data = exp.observe(*training["enzyme_mm"], seed=2)
    order = list(range(60))
    rows = [dict(system="enzyme_mm", permutation=5101, winner=winner, order=order,
                 admitted=[0, 1], fitted=[0, 1] if winner is not None else [],
                 sigma=data.sigma.tolist(), params=[1.] if winner is not None else None)
            for winner in (0, None)]
    calls = []

    def timeout(model, params, t, initial, sigma, deadline, method, rtol, atol):
        calls.append(model.channels)
        assert (method, rtol, atol) == ("Radau", 1e-8, 1e-10)
        np.testing.assert_array_equal(initial, CASES["enzyme_mm"][2])
        np.testing.assert_array_equal(sigma, data.sigma)
        raise TimeoutError

    monkeypatch.setattr(exp, "search", forbidden)
    monkeypatch.setattr(exp, "integrate", timeout)
    scored = exp._evaluate(rows)
    assert calls == [exp.library(2)[0].channels]
    assert [r["status"] for r in scored] == ["prediction_timeout", "unfitted"]
    assert all(r["E"] == 1e4 for r in scored)


def test_hann_integration_by_parts_and_canonical_prior(training):
    for t, _ in training.values():
        weights, delta = exp.windows(t)
        assert weights.shape == delta.shape == (10, 120)
        np.testing.assert_array_equal(weights[:, [0, -1]], 0.)
        np.testing.assert_allclose(delta.sum(axis=1), 0., atol=1e-14)
        np.testing.assert_allclose(delta @ t, weights.sum(axis=1))
    for m in exp.library(2):
        reordered = exp.Template(tuple(reversed(m.channels)))
        assert reordered.complexity == m.complexity
        r = np.ones(20)
        assert exp._bic(r, m) - exp._bic(r, m, False) == pytest.approx(.24*m.complexity)


def test_rk4_lane_failure_cannot_corrupt_neighbors():
    t = np.linspace(0., 1., 120)
    data = exp.observe(t, np.exp(-t[:, None]*[1., 2.]), 42)
    model = exp.Template(("-x,0", "0,-y"))
    paths, bad = exp._rk4(data, [model]*2, [np.array([1., 2.]), np.array([1e5, 1.])],
                          1/200, np.inf)
    assert bad.tolist() == [False, True]
    np.testing.assert_allclose(paths[0], np.exp(-t[:, None]*[1., 2.]), atol=2e-5)


def test_paid_replay_and_bdf_quarter(training, monkeypatch):
    data = exp.observe(*training["enzyme_mm"], seed=0)
    lib = exp.library(2)[:8]
    calls = []

    def record(model, params, t, initial, sigma, deadline, method, rtol, atol):
        calls.append((method, len(t), rtol, atol))
        return data.observed[:len(t)]

    monkeypatch.setattr(exp, "integrate", record)
    results = []
    for _ in range(2):
        calls.clear()
        result = exp.search(data, lib, exp.IMPLICIT, .5)
        assert calls[:8] == [("BDF", 48, .1, .01)]*8
        assert calls[8:10] == [("BDF", 84, .01, 1e-4)]*2
        assert set(calls[10:]) == {("Radau", 120, 1e-5, 1e-7)}
        assert sorted(result["admitted"]) == list(range(8))
        results.append((result["order"], result["winner"], result["params"], calls.copy()))
    assert results[0] == results[1]


def test_paired_gate_resamples_whole_seeds():
    rows = []
    for system in exp.SYSTEMS:
        for seed in range(8):
            for perm in exp.ORDERS:
                for arm in exp.ARMS:
                    margin = {exp.WEAK: 0, exp.EXPLICIT: 1, exp.IMPLICIT: seed-3, exp.FLAT: 2}
                    rows.append(dict(system=system, seed=seed, permutation=perm, budget=.5,
                                     arm=arm, L=seed+margin[arm], wall_s=.499, screen_s=.01, E=1.,
                                     status="ok", admitted=[], admission_s=[], fitted=[],
                                     explicit_blowups=0, calls=0, timeouts=0, failures=0,
                                     optimizer_failures=0, true_admitted=False, true_fitted=False,
                                     true_winner=False, stage1=0, stage2=0, failed1=0, failed2=0))
    summary = exp.summarize(rows, tuple(range(8)), exp.ORDERS, (.5,))
    assert summary["gates"][exp.EXPLICIT]["passed"]
    assert summary["pooled"][exp.IMPLICIT]["delta"] == .5
    assert summary["pooled"][exp.IMPLICIT]["ci95"][0] < 0
    assert summary["verdict"] == "FAIL"
    with pytest.raises(ValueError, match="paired"):
        exp.summarize(rows[:-1], tuple(range(8)), exp.ORDERS, (.5,))


def test_late_return_repeats_all_arms_before_scoring(training, monkeypatch):
    calls = []

    def timed(data, lib, arm, budget):
        calls.append(arm)
        return {"wall_s": budget + (.001 if len(calls) == 2 else -.02)}

    monkeypatch.setattr(exp, "search", timed)
    monkeypatch.setattr(exp, "reference", lambda name: training[name])
    monkeypatch.setattr(exp, "loss", forbidden)
    monkeypatch.setattr(exp.os, "sched_getaffinity", lambda _: {0})
    rows = exp._train(("enzyme_mm", 5101, (0,), (.5,)))
    assert len(rows) == 4 and set(calls) == set(exp.ARMS)
    assert calls[:4] == calls[4:]
    assert all(r["wall_s"] == .48 and r["discarded_s"] == [.501] for r in rows)
