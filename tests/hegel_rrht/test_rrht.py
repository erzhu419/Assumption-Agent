"""Numerical, causal and reporting checks for the paired stakeout experiment."""

from dataclasses import fields, FrozenInstanceError
from itertools import permutations
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

# The repository has no package installation step. Support the pytest executable
# as well as python -m pytest when the test directory shares the package name.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hegel_rrht import rrht, runner
from hegel_rrht.baselines import (
    AGENTS, ClosedBayes_IMM, FixedPriorTree, HardReversePrune, OnlineKDE_NonParam,
    OnlineKDE_Strong, OrdinaryBayes_FullTree, RRHT_FrozenTopo_ClosedLib,
    RRHT_FrozenTopo_OpenKDE, RRHT_Full, RRHT_NoKL_MatchedTemp, RRHT_NoPrior,
    RRHT_Refactor_ClosedLib,
)
from hegel_rrht.env import GridSpec, PublicObservation, SCENARIOS, _jitter_neighbors, generate_episode
from hegel_rrht.rrht import (
    branch_score, distance_to_support, geist_update, geist_update_counting_legacy,
    high_mass_support, prior_strength, stakeout,
)
from hegel_rrht.runner import FULL, PERFORMANCE, _check_step, episode_seeds, run_episode


@pytest.fixture(scope="module")
def grid():
    return GridSpec()


def test_public_map_and_shared_prior(grid):
    assert (grid.size, grid.budget, grid.hard.sum()) == (400, 25, 40)
    assert grid.templates.shape == (3, 400)
    x, y = grid.xy.T
    assert np.array_equal(grid.arterial, ((x == 10) | (y == 10)) & ~grid.hard)
    assert np.array_equal(grid.market, (abs(x - 15) <= 2) & (abs(y - 4) <= 2) & ~grid.hard)
    assert tuple(grid.xy[grid.templates[0].argmax()]) == grid.anchor
    assert grid.templates[1].argmax() == 210
    assert grid.pi_human.sum() == pytest.approx(1)
    assert np.all(grid.pi_human[:3] > grid.pi_human[3])
    assert grid.spatial_prior[grid.market].sum() == pytest.approx(0.02)
    for p in (grid.templates, grid.uniform, grid.spatial_prior, grid.kernel(1.6)):
        assert not p.flags.writeable
        assert (p[..., grid.feasible] > 0).all() and not p[..., grid.hard].any()
        np.testing.assert_allclose(p.sum(axis=-1), 1)


def test_scenario_laws_and_horizon_independence(grid):
    early, late, market = [], [], []
    far = [[], []]
    for seed in range(24):
        episodes = [generate_episode(grid, s, seed) for s in SCENARIOS]
        for s, ep in zip(SCENARIOS, episodes):
            prefix = generate_episode(grid, s, seed, 11)
            assert ep.contexts[:11] == prefix.contexts
            assert np.isin(ep.contexts, [0, 1]).all()
            assert np.array_equal(ep.targets[:11], prefix.targets)
            assert np.array_equal(ep.reports[:11], prefix.reports)
            assert not (grid.hard[ep.targets] | grid.hard[ep.reports]).any()
        assert np.array_equal(episodes[0].targets, episodes[1].targets)
        assert not grid.market[episodes[0].targets].any()
        for i, ep in enumerate(episodes[:2]):
            distance = abs(grid.xy[ep.reports] - grid.xy[ep.targets]).sum(axis=1)
            far[i].extend(distance > 1)
        matched = [z[0] == z[2] for z in episodes[2].contexts]
        early.extend(matched[:12])
        late.extend(matched[12:])
        market.extend(grid.market[episodes[3].targets])
        x, y = grid.xy[episodes[4].targets[25:]].T
        hour = np.array(episodes[4].contexts[25:])[:, 1]
        assert np.where(hour == 0, (abs(x - y) <= 1) & (3 <= x) & (x <= 9),
                        (abs(x + y - 19) <= 1) & (11 <= x) & (x <= 17)).all()
    assert 0.005 < np.mean(far[0]) < 0.05
    assert 0.15 < np.mean(far[1]) < 0.25
    assert 0.82 < np.mean(early) < 0.98 and 0.42 < np.mean(late) < 0.58
    assert 0.94 < np.mean(market) < 1


@pytest.mark.parametrize("target,neighbors", [(1, [0, 2, 21]), (398, [378, 397, 399])])
def test_boundary_jitter_is_uniform(grid, target, neighbors):
    # Four independent continuous draws have 24 equally likely rank orders.
    draws = np.array(list(permutations([0.1, 0.3, 0.6, 0.9])))
    sampled = _jitter_neighbors(grid, np.full(len(draws), target), draws)
    cells, counts = np.unique(sampled, return_counts=True)
    np.testing.assert_array_equal(cells, neighbors)
    np.testing.assert_array_equal(counts, [8, 8, 8])


def test_geist_exact_solution_and_extreme_logits():
    prev = np.array([0.2, 0.3, 0.5])
    prior = np.array([0.6, 0.3, 0.1])
    base = np.array([0.1, 0.7, 0.2])
    q = np.array([-0.4, -2, 0.2])
    expected = (np.exp(q) * prev**2 * prior**0.5 * base**0.3) ** (1 / 2.8)
    actual = geist_update(prev, q, prior, base, 2, 0.5, 0.3)
    np.testing.assert_allclose(actual, expected / expected.sum(), rtol=1e-14)
    for scores in ([1e308, -1e308, 0], [-1e300] * 3, [0, 0, -1e200]):
        pi = geist_update(prev, scores, prior, base, 0.4, 0.1, 0.01)
        assert np.isfinite(pi).all() and (pi >= 0).all()
        assert pi.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        geist_update(prev, q, prior, base, 0, 0, 0)


@pytest.mark.parametrize("k", [2, 4, 10])
def test_geist_conserves_clone_mass(k):
    rng = np.random.default_rng(193)
    prev, prior, base = rng.dirichlet(np.ones(3), size=3)
    q = rng.normal(size=3)

    def split(mass):
        return np.r_[mass[0], np.full(k, mass[1] / k), mass[2]]

    coefficients = [(2.5, 0, 0.22), (0, 0, 0.22), (1, 0, 0), *rng.uniform(0, 5, (10, 3))]
    for params in coefficients:
        original = geist_update(prev, q, prior, base, *params)
        cloned = geist_update(split(prev), np.repeat(q, [1, k, 1]), split(prior),
                              split(base), *params)
        aggregate = np.array([cloned[0], cloned[1:-1].sum(), cloned[-1]])
        assert np.max(np.abs(aggregate - original)) < 1e-12


def test_counting_measure_legacy_inflates_four_clones():
    def legacy(mass):
        return geist_update_counting_legacy(mass, np.zeros(len(mass)), mass, 2.5, 0, 0.22)

    assert legacy([0.5, 0.5])[0] == 0.5
    assert abs(legacy([0.125] * 4 + [0.5])[:4].sum() - 0.5280023555082017) < 1e-12


def test_geist_zero_mass_respects_only_active_kl_terms():
    prev, prior = [1, 0, 0], [0, 0.5, 0.5]
    pi = geist_update(prev, [1e9, 0, 0], prior, prior, 0, 1, 0.1)
    np.testing.assert_array_equal(pi, prior)
    np.testing.assert_array_equal(geist_update(prev, [0, 0, 0], prior, prior, 1, 0, 0), prev)
    with pytest.raises(ValueError):
        geist_update(prev, [0, 0, 0], prior, prior, 1, 1, 0.1)
    with pytest.raises(ValueError):
        geist_update(prev, [0, 0, 0], prior, prior, 1, 0, 0.1)


def test_geist_averages_identical_noise_streams():
    noise = np.random.default_rng(1).normal(size=(800, 3))
    prior = np.ones(3) / 3

    def variance(kl):
        pi = prior
        trace = []
        for scores in noise:
            pi = geist_update(pi, scores, prior, prior, kl, 0, 1)
            trace.append(pi)
        return np.var(trace[50:], axis=0)

    assert (variance(4) < variance(0)).all()


def test_geist_loses_prior_bias_at_vanishing_strength():
    q = np.array([-1.0, 0.2, 0.5])
    prior = np.array([0.99, 0.005, 0.005])
    base = np.full(3, 1 / 3)
    pi = prior
    for i in range(150):
        pi = geist_update(pi, q, prior, base, 2, 0.8**i, 0.8)
    optimum = np.exp(q / 0.8)
    np.testing.assert_allclose(pi, optimum / optimum.sum(), atol=1e-10)


def test_adaptive_and_fixed_spatial_regularization(grid):
    assert np.all(np.diff([prior_strength(t, 0) for t in range(500)]) < 0)
    assert prior_strength(10**8, 0) < 1e-6
    assert prior_strength(10, 5) < 0.01 * prior_strength(10, 0)
    full, fixed, neutral = RRHT_Full(), FixedPriorTree(), RRHT_NoPrior()
    counts = grid.kernel(1.35)[95] * 10
    for agent in (full, fixed, neutral):
        agent.reset(grid, 7)
        for t in range(8):
            z = (0, 1, 1, 0)
            agent.act(t, z)
            agent.observe(PublicObservation(t, z, 95, False))
    assert fixed.lambda_prior(100) == full.lambda_0
    assert neutral.lambda_prior(8) == 0
    assert full.lambda_prior(8) < full.lambda_0 / 10
    p = [agent._spatial(counts, agent.lambda_prior(8)) for agent in (fixed, full, neutral)]
    assert all((distribution[grid.feasible] > 0).all() for distribution in p)
    assert p[0][grid.market].sum() < p[1][grid.market].sum() <= p[2][grid.market].sum()


def test_intrinsic_minimum_support_distance_and_bounded_score(grid):
    local = grid.kernel(1.35)[95]
    for p in (*grid.templates, local, grid.uniform):
        cells = high_mass_support(p)
        assert p[cells].sum() >= 0.9
        assert p[cells[:-1]].sum() < 0.9
        assert not grid.hard[cells].any()
        assert np.array_equal(cells, np.argsort(-p, kind="stable")[:len(cells)])
        assert distance_to_support(grid, cells[0], cells) == 0
    assert len(high_mass_support(grid.uniform)) == 324
    assert np.array_equal(high_mass_support(grid.uniform, 1), grid.feasible)
    assert 95 in high_mass_support(local)
    assert all(95 not in high_mass_support(p) for p in grid.templates)
    assert distance_to_support(grid, 0, [83]) == 5
    assert branch_score(0, 100) == pytest.approx(-10.5)
    assert branch_score(0.01, 2) == pytest.approx(math.log(0.01) - 0.6)
    assert np.array_equal(stakeout(grid, grid.uniform), grid.feasible[:25])


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_agent_respects_budget_and_obstacles(grid, scenario):
    assert len(AGENTS) == 13
    env_seed, agent_seed = episode_seeds(7)
    episode = generate_episode(grid, scenario, env_seed)
    for factory in AGENTS.values():
        agent = factory()
        # The runner validates shape, distinctness, normalization and obstacles
        # on each action, including steps that follow structural changes.
        metrics = run_episode(agent, grid, episode, agent_seed)
        assert 0 <= metrics["hit_overall"] <= 1
        assert np.isfinite(metrics["log_score_overall"])
        assert 1 <= metrics["final_num_leaves"] <= 4


def test_invariant_checker_rejects_invalid_steps(grid):
    valid = grid.feasible[:25]
    for bad in (valid[:-1], [*valid[:-1], valid[0]], [*valid[:-1], -1],
                [*valid[:-1], np.flatnonzero(grid.hard)[0]]):
        with pytest.raises(AssertionError):
            _check_step(grid, np.asarray(bad), grid.uniform)
    for bad in (np.full(400, np.nan), grid.uniform / 2, np.ones(400) / 400):
        with pytest.raises(AssertionError):
            _check_step(grid, valid, bad)


def test_public_observation_contract():
    assert [f.name for f in fields(PublicObservation)] == ["t", "z_t", "o_t", "hit_t"]
    obs = PublicObservation(2, (1, 0, 1, 0), 33, False)
    assert not hasattr(obs, "__dict__")
    with pytest.raises(FrozenInstanceError):
        obs.t = 3


def test_runner_isolates_private_seed_for_every_agent(grid, monkeypatch):
    pairs = [episode_seeds(i) for i in range(60)]
    assert len({seed for pair in pairs for seed in pair}) == 120
    assert pairs[0] == episode_seeds(0)
    env_seed, agent_seed = pairs[0]
    public = generate_episode(grid, SCENARIOS[4], env_seed)
    traces = {}

    def traced(name, factory):
        class Traced(factory):
            def reset(self, grid_spec, seed):
                assert seed == agent_seed and seed != private
                super().reset(grid_spec, seed)
                traces[name] = []

            def act(self, t, z_t):
                action, prediction = super().act(t, z_t)
                traces[name].append(action.tobytes())
                return action, prediction

            def observe(self, obs):
                traces[name].append(obs)
                super().observe(obs)

        return Traced

    def fixed_stream(grid_spec, scenario, seed, horizon):
        assert seed == private
        return SimpleNamespace(contexts=public.contexts, reports=public.reports,
                               targets=public.targets, env_seed=seed)

    monkeypatch.setattr(runner, "SCENARIOS", SCENARIOS[4:])
    monkeypatch.setattr(runner, "AGENTS", {k: traced(k, v) for k, v in AGENTS.items()})
    monkeypatch.setattr(runner, "generate_episode", fixed_stream)
    private = env_seed
    runner.run_sweep(1)
    reference = traces.copy()
    private = pairs[1][0]
    monkeypatch.setattr(runner, "episode_seeds", lambda _: (private, agent_seed))
    runner.run_sweep(1)
    assert traces == reference and set(traces) == set(AGENTS)


def _trace(factory, grid, episode):
    trace = []

    class Traced(factory):
        def act(self, t, z_t):
            action, prediction = super().act(t, z_t)
            trace.append((action.tobytes(), prediction.tobytes()))
            return action, prediction

        def observe(self, obs):
            assert type(obs) is PublicObservation
            super().observe(obs)

    metrics = run_episode(Traced(), grid, episode, episode_seeds(7)[1])
    # Elapsed real time is the only intentionally nondeterministic measurement.
    del metrics["wall_ms"]
    return trace, json.dumps(metrics, sort_keys=True, allow_nan=False).encode()


@pytest.mark.parametrize("name", AGENTS)
def test_replay_and_no_future_or_metadata_leakage(grid, name):
    original = generate_episode(grid, SCENARIOS[4], episode_seeds(7)[0])
    other = generate_episode(grid, SCENARIOS[3], episode_seeds(42)[0])
    end = 37
    changed = SimpleNamespace(
        scenario="different", true_regime=999, outlier=True,
        contexts=original.contexts[:end] + other.contexts[end:],
        reports=np.r_[original.reports[:end], other.reports[end:]],
        targets=np.r_[original.targets[:end], other.targets[end:]],
    )
    trace, metrics = _trace(AGENTS[name], grid, original)
    replay = generate_episode(grid, SCENARIOS[4], episode_seeds(7)[0])
    assert (trace, metrics) == _trace(AGENTS[name], grid, replay)
    assert trace[:end] == _trace(AGENTS[name], grid, changed)[0][:end]


def test_imm_bayes_step_and_hard_pruning(grid):
    imm, prune = ClosedBayes_IMM(), HardReversePrune()
    imm.reset(grid, 7)
    prune.reset(grid, 7)
    z = (0, 0, 0, 0)
    posterior = 0.95 * grid.templates[:, 95] + 0.05 * grid.uniform[95]
    posterior /= posterior.sum()
    imm.observe(PublicObservation(0, z, 95, False))
    action, p = imm.act(1, z)
    np.testing.assert_allclose(p, (0.95 * posterior + 0.025 * (1 - posterior)) @ grid.templates)
    assert np.array_equal(action, stakeout(grid, p))
    for t, o in enumerate([95, 104, 210]):
        prune.observe(PublicObservation(t, z, o, False))
        np.testing.assert_array_equal(prune.act(t + 1, z)[1], grid.uniform)


@pytest.mark.parametrize("feature", range(4))
def test_context_kde_learns_any_predictive_feature(grid, feature):
    kde = OnlineKDE_NonParam()
    kde.reset(grid, 7)
    rng = np.random.default_rng(4)
    for t in range(50):
        z = tuple(rng.integers(2, size=4).tolist())
        o = (104, 315)[z[feature]]
        kde.act(t, z)
        kde.observe(PublicObservation(t, z, o, False))
    assert kde.scores.argmax() == feature + 1
    for bit in (0, 1):
        z = tuple(bit if f == feature else 0 for f in range(4))
        assert kde.act(50, z)[1].argmax() == (104, 315)[bit]


def test_matched_controls_and_kde_temperatures(grid):
    full, neutral, memoryless = RRHT_Full(), RRHT_NoPrior(), RRHT_NoKL_MatchedTemp()
    for agent in (full, neutral, memoryless):
        agent.reset(grid, 11)
        np.testing.assert_array_equal(agent.tree.route((0,) * 4).pi, full.closed_prior)
        np.testing.assert_array_equal(agent.open_prior, full.open_prior)
    assert neutral.lambda_0 == 0
    np.testing.assert_array_equal(neutral.spatial_prior, grid.uniform)
    assert memoryless.lambda_kl == 0 and memoryless.tau == full.tau + full.lambda_kl
    for t in (0, 17, 59):
        assert memoryless.tau + memoryless.lambda_prior(t) == pytest.approx(
            full.lambda_kl + full.tau + full.lambda_prior(t)
        )
    assert (OnlineKDE_NonParam.sigma_kde, OnlineKDE_NonParam.gamma_kde,
            OnlineKDE_NonParam.temp) == (1.6, 0.92, 1.0)
    strong = OnlineKDE_Strong()
    assert (strong.sigma_kde, strong.gamma_kde, strong.temp) == (2.0, 0.97, 0.4)
    strong.reset(grid, 11)
    z = (0, 1, 0, 1)
    strong.observe(PublicObservation(0, z, 95, False))
    strong.scores[:] = np.arange(5)
    weights = np.exp(strong.scores / 0.4)
    expected = (weights / weights.sum()) @ strong._forecasts(strong._rows(z))
    np.testing.assert_allclose(strong.act(1, z)[1], expected)


def test_ordinary_bayes_accumulates_untempered_likelihood(grid):
    agent = OrdinaryBayes_FullTree()
    agent.reset(grid, 23)
    assert (agent.lambda_kl, agent.lambda_0, agent.tau) == (1, 0, 0)
    z = (1, 0, 0, 0)
    evidence = np.log(agent.closed_prior)
    for t, cell in enumerate([95, 104, 315, 0, 399, 210, 104, 104, 104]):
        agent.act(t, z)
        agent.observe(PublicObservation(t, z, cell, False))
        evidence += np.log(grid.templates[:, cell])
        posterior = np.exp(evidence - evidence.max())
        np.testing.assert_allclose(agent.tree.route(z).pi, posterior / posterior.sum(), rtol=1e-12)


def test_bayes_library_birth_preserves_log_odds_after_underflow(grid):
    agent = OrdinaryBayes_FullTree()
    agent.reset(grid, 23)
    leaf = agent.tree.leaves[()]
    leaf.log_evidence = np.array([-1300.0, -12.0, -50.0])
    leaf.pi = np.exp(leaf.log_evidence - np.logaddexp.reduce(leaf.log_evidence))
    assert leaf.pi[0] == 0
    weights = np.ones(15)
    tree, _ = agent._proposal(15, None, rrht.NO_CHILDREN, {(): True},
                              lambda path: weights > 0, np.full(15, 95), weights)
    extended = tree.leaves[()]
    np.testing.assert_allclose(np.diff(extended.log_evidence[:3]), np.diff(leaf.log_evidence))
    np.testing.assert_allclose(np.exp(extended.log_evidence), extended.pi)


@pytest.mark.parametrize("n", [10, 17])
def test_validation_refits_kernel_mixture_and_contradiction_inside_each_fold(grid, n):
    agent = RRHT_Full()
    agent.reset(grid, 7)
    reports = generate_episode(grid, SCENARIOS[2], 35, n).reports
    weights = agent.gamma_rec ** (n - np.arange(n))
    paths = np.stack([weights, weights * (np.arange(n) % 2)])
    losses = agent._validation_losses(n, reports, paths, n >= 12)
    # Independently reconstruct each prediction with validation rows physically
    # deleted, including their effects on the adaptive prior and EM weights.
    fold = np.arange(n) if n < 12 else np.arange(n) // 2 % 3
    for i, report in enumerate(reports):
        keep = fold != fold[i]
        contradiction = 0.0
        for o in reports[keep]:
            contradiction = 0.8 * contradiction + 0.2 * agent.excess[o]
        strength = prior_strength(n, contradiction)
        for j, w in enumerate(paths):
            for local in range(losses.shape[1]):
                components = grid.templates
                prior = agent.closed_prior
                if local:
                    counts = w[keep] @ agent.kernel[reports[keep]]
                    components = np.vstack((components, agent._spatial(counts, strength)))
                    prior = agent.open_prior
                likelihood = components[:, reports[keep]].T
                pi = prior.copy()
                for _ in range(8):
                    responsibilities = likelihood * pi
                    responsibilities /= responsibilities.sum(axis=1, keepdims=True)
                    pi = w[keep] @ responsibilities + strength * prior
                    pi /= pi.sum()
                log_p = math.log(pi @ components[:, report])
                expected = -w[i] * max(log_p, -agent.L_max)
                assert losses[j, local, i] == pytest.approx(expected, abs=1e-12)


def test_matched_first_split_then_retrospective_correction(grid):
    env_seed, agent_seed = episode_seeds(34)
    episode = generate_episode(grid, SCENARIOS[2], env_seed)
    locked, closed = RRHT_FrozenTopo_ClosedLib(), RRHT_Refactor_ClosedLib()
    frozen, full = RRHT_FrozenTopo_OpenKDE(), RRHT_Full()
    agents = (locked, closed, frozen, full)
    for agent in agents:
        agent.reset(grid, agent_seed)
        assert agent.tree.root is None
    for t, z in enumerate(episode.contexts):
        actions = []
        for agent in agents:
            action, p = agent.act(t, z)
            actions.append((action.tobytes(), p.tobytes()))
            agent.observe(PublicObservation(t, z, int(episode.reports[t]), episode.targets[t] in action))
        if t <= 10:
            assert len(set(actions)) == 1
    assert locked.checks == [10]
    for agent in agents:
        assert agent.events[0] == locked.events[0]
        assert agent.events[0]["new_open_world_leaves"] == 0
    assert locked.tree.root == frozen.tree.root == 2
    assert closed.tree.root == full.tree.root == 0
    assert {10, 20, 30, 40, 50} <= set(full.checks)
    assert any(step % 10 for step in full.checks)
    for agent in (locked, closed):
        assert all(leaf.kde is None for leaf in agent.tree.leaves.values())
    for agent in (frozen, full):
        assert any(leaf.kde is not None for leaf in agent.tree.leaves.values())
    assert full.archive == [(t, z, int(episode.reports[t])) for t, z in enumerate(episode.contexts)]


def test_migration_redistributes_removed_mass_and_caps_birth(grid):
    agent = RRHT_Full()
    agent.reset(grid, 9)
    old = rrht.Leaf(np.array([0.1, 0.2, 0.333609, 0.366391]), grid.kernel(1.35)[95])
    closed, birth, removed, error = agent._transport(old, agent.closed_prior, True)
    assert removed == old.pi[-1] and birth == 0 and error < 1e-12
    np.testing.assert_allclose(closed, old.pi[:3] + removed / 3, rtol=0, atol=1e-15)
    fitted = np.array([0.001, 0.002, 0.007, 0.99])
    for same_context in (True, False):
        pi, birth, removed, error = agent._transport(rrht.Leaf(closed), fitted, same_context)
        assert pi[-1] == birth == agent.alpha_birth and removed == 0
        assert abs(pi.sum() - 1) < 1e-12 and error < 1e-12
        if same_context:
            np.testing.assert_allclose(pi[:3], closed * (1 - birth))
    split, birth, _, error = agent._transport(old, fitted, False)
    assert split[-1] == old.pi[-1] and birth == 0 and error < 1e-12


def test_duplicate_admission_gets_no_free_mass(grid, monkeypatch):
    agent = RRHT_Full()
    agent.reset(grid, 9)
    before = agent.tree.leaves[()]
    monkeypatch.setattr(agent, "_spatial", lambda counts, strength: grid.templates[0])
    mask = lambda path: np.ones(12, dtype=bool)
    result = agent._proposal(12, None, rrht.NO_CHILDREN, {(): True}, mask,
                             np.full(12, 104), np.ones(12))
    assert result is None and agent.tree.leaves[()] is before
    np.testing.assert_array_equal(before.pi, agent.closed_prior)
    np.testing.assert_array_equal(before.base_measure, np.full(3, 1 / 3))


def _assert_deployment(agent, previous, t):
    """Recompute both MDLs and migration cost from actual routed states."""
    event = agent.events[-1]
    weights = np.array([agent.gamma_rec ** (t - s) for s, _, _ in agent.archive])
    reports = np.array([o for _, _, o in agent.archive])

    def evaluate(tree):
        distributions = {}
        penalty = 0.0
        for leaf in tree.leaves.values():
            assert abs(leaf.pi.sum() - 1) < 1e-12 and (leaf.pi >= 0).all()
            np.testing.assert_allclose(leaf.base_measure, 1 / leaf.pi.size, rtol=0, atol=1e-15)
            components = agent.grid.templates
            penalty += agent.c_node
            if leaf.kde is not None:
                penalty += agent.c_kde
                density = agent._spatial(leaf.kde, agent.lambda_prior(t))
                components = np.vstack((components, density))
            distributions[id(leaf)] = leaf.pi @ components
        p = np.array([distributions[id(tree.route(z))] for _, z, _ in agent.archive])
        log_p = np.log(p[np.arange(len(reports)), reports])
        loss = -weights @ np.maximum(log_p, -agent.L_max)
        return p, loss, loss + penalty

    before, old_loss, old_mdl = evaluate(previous)
    after, new_loss, new_mdl = evaluate(agent.tree)
    free = agent.grid.feasible
    log_ratio = np.log(before[:, free]) - np.log(after[:, free])
    divergence = 0.5 * ((before[:, free] - after[:, free]) * log_ratio).sum(axis=1)
    cost = agent.kappa_mig * ((previous.root != agent.tree.root)
                              + np.average(divergence, weights=weights))
    for key, expected in (("old_loss", old_loss), ("new_loss", new_loss), ("old_mdl", old_mdl),
                          ("new_mdl", new_mdl), ("migration_cost", cost)):
        assert abs(event[key] - expected) < 1e-12
    assert old_mdl - new_mdl - event["outlier_gain"] > cost and event["robust_cv_gain"] > cost
    assert event["mass_transported_error"] < 1e-12
    assert 0 <= event["max_birth_mass"] <= agent.alpha_birth + 1e-12


def test_refactor_strict_gain_migration_and_cooldown(grid):
    class Checked(RRHT_Full):
        def refactor_tree(self, t):
            previous = self.tree
            accepted = super().refactor_tree(t)
            if accepted:
                _assert_deployment(self, previous, t)
            else:
                assert self.tree is previous
            return accepted

    agent = Checked()
    env_seed, agent_seed = episode_seeds(15)
    episode = generate_episode(grid, SCENARIOS[4], env_seed)
    run_episode(agent, grid, episode, agent_seed)
    assert len(agent.events) >= 2
    assert (np.diff(agent.checks) >= 3).all()
    for event in agent.events:
        assert event["step"] in agent.checks
        assert event["mdl_gain"] == pytest.approx(event["old_mdl"] - event["new_mdl"])
        assert event["mdl_gain"] > event["migration_cost"] >= 0
        if event["new_root"] != event["old_root"]:
            assert event["migration_cost"] >= agent.kappa_mig
    assert agent.tree.root == 1
    blocked = RRHT_Full()
    blocked.kappa_mig = 1e8
    run_episode(blocked, grid, episode, agent_seed)
    assert blocked.checks and not blocked.events
    assert blocked.tree.root is None and blocked.tree.route((0, 0, 0, 0)).kde is None


def test_single_outlier_cannot_drive_refactoring(grid):
    agent = RRHT_Full()
    agent.reset(grid, 11)
    assert agent._loss(1e-100) == pytest.approx(agent.L_max)
    for t in range(60):
        z = (int(t == 29), t % 2, 1, 0)
        agent.act(t, z)
        agent.observe(PublicObservation(t, z, 399 if t == 29 else 104, False))
    assert 30 in agent.checks and not agent.events


def test_original_audit_outlier_does_not_trigger_step_30(grid):
    # Use the original private seed directly to replay this historical case.
    episode = generate_episode(grid, SCENARIOS[0], env_seed=6)
    assert episode.reports[27] == 342 and episode.targets[27] == 104
    agent = RRHT_Full()
    run_episode(agent, grid, episode, episode_seeds(6)[1])
    assert 30 in agent.checks and all(event["step"] != 30 for event in agent.events)


def test_four_leaf_tree_only_with_sufficient_weight(grid):
    agent = RRHT_Full()
    agent.reset(grid, 7)
    for t in range(60):
        z = (0, t % 2, (t // 2) % 2, 1)
        agent.act(t, z)
        if t in agent.checks:
            for path in agent.tree.leaves:
                if len(path) == 2:
                    weight = sum(agent.gamma_rec ** (t - s) for s, context, _ in agent.archive
                                 if all(context[f] == bit for f, bit in path))
                    assert weight >= 6
        agent.observe(PublicObservation(t, z, (1, 19, 381, 399)[t % 4], False))
    agent.refactor_tree(60)
    assert agent.tree.num_leaves == 4
    assert all(len(path) == 2 for path in agent.tree.leaves)
    assert all({f for f, _ in path} == {1, 2} for path in agent.tree.leaves)


def test_three_seed_cli_and_paired_statistics():
    with TemporaryDirectory() as output:
        subprocess.run([sys.executable, "-B", "-W", "error", "-m", "hegel_rrht.runner",
                        "--seeds", "3", "--horizon", "60", "--out", output],
                       check=True, cwd=ROOT)
        out = Path(output)
        rows = json.loads((out / "raw_episodes.json").read_text(encoding="utf-8"))
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        md = (out / "summary.md").read_text(encoding="utf-8")
    assert summary["bootstrap_draws"] == 10_000
    assert summary["seeds"] == 3 and summary["horizon"] == 60
    assert "Macro average" in md and "Paired tests" in md
    assert all(name in md for name in (*SCENARIOS, *AGENTS))
    index = {(row["scenario"], row["agent"], row["seed"]): row for row in rows}
    assert len(index) == len(rows) == len(AGENTS) * len(SCENARIOS) * 3
    for row in rows:
        assert all(math.isfinite(row[key]) for key in PERFORMANCE)
        assert row["wall_ms"] > 0 and row["final_root_feature"] in (None, 0, 1, 2, 3)
        assert row["refactors_accepted"] == len(row["refactor_events"])
        for event in row["refactor_events"]:
            assert event["mdl_gain"] > event["migration_cost"]
        hit = (row["hit_early_1_15"] + row["hit_mid_16_30"] + 2 * row["hit_late_31_60"]) / 4
        assert row["hit_overall"] == pytest.approx(hit)

    for scenario in (*SCENARIOS, None):
        group = summary["scenarios"][scenario] if scenario else summary["macro"]
        cases = [scenario] if scenario else SCENARIOS
        for metric in PERFORMANCE:
            values = {
                name: np.array([np.mean([index[s, name, seed][metric] for s in cases])
                                for seed in range(3)])
                for name in AGENTS
            }
            for name, samples in values.items():
                stats = group["agents"][name][metric]
                assert stats["mean"] == pytest.approx(samples.mean())
                assert stats["se"] == pytest.approx(samples.std(ddof=1) / math.sqrt(3))
                if name == FULL:
                    continue
                paired = group["paired"][name][metric]
                d = values[FULL] - samples
                wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
                assert (paired["wins"], paired["losses"], paired["ties"]) == (
                    wins, losses, 3 - wins - losses
                )
                assert paired["mean_diff"] == pytest.approx(d.mean())
                # For n=3 each all-one-seed draw has mass 1/27 > 2.5%.
                np.testing.assert_allclose(paired["ci95"], [d.min(), d.max()], atol=1e-12)
                n = wins + losses
                p = min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
                assert paired["p"] == pytest.approx(p)
