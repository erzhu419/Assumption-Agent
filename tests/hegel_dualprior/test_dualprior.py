"""Numerical and information-boundary checks for both paired benchmarks."""

import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.special import k1
from threadpoolctl import threadpool_limits

# The standalone pytest executable puts the tests directory first.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hegel_dualprior import ContradictionMonitor, DualPriorEngine, smooth_policy
from hegel_dualprior import domain_a_interdiction as roads
from hegel_dualprior import domain_b_discovery as physics
from hegel_dualprior.runner import _bootstrap, summarize


@pytest.fixture(scope="module", autouse=True)
def one_blas_thread():
    with threadpool_limits(limits=1):
        yield


PRIOR_MODES = ("no_prior", "mdl_only", "fixed", "time_decay",
               "contradiction", "contradiction_group_best")


@pytest.mark.parametrize("mode", PRIOR_MODES)
def test_canonical_clones_and_single_injection(mode):
    h = np.array([0.2, 0.5, 0.3])
    ids = np.array([0, 1, 1, 2, 1, 1, 1])
    monitor = ContradictionMonitor(h, prior_mode=mode, alpha_0=1.6, h_thresh=0.4)
    cloned = ContradictionMonitor(h[ids] / np.bincount(ids)[ids], canonical_ids=ids,
                                  prior_mode=mode, alpha_0=1.6, h_thresh=0.4)
    ledger = np.zeros(3)
    for step, losses in enumerate(np.random.default_rng(6).uniform(0, 3, (30, 3)), 1):
        q = monitor.update(losses)
        qc = cloned.update(losses[ids])
        ledger -= losses
        exact = np.exp(ledger) * h**monitor.alpha_t
        assert np.max(abs(np.bincount(ids, weights=qc) - q)) < 1e-12
        assert abs(cloned.alpha_t - monitor.alpha_t) < 1e-12
        np.testing.assert_allclose(q, exact / exact.sum(), rtol=1e-13)
        np.testing.assert_array_equal(monitor.cum_score, ledger)
        np.testing.assert_array_equal(monitor.log_base_prior, np.zeros_like(h))
        legacy = ledger + monitor.alpha_t * np.log(h)
        weights = np.exp(legacy - legacy.max())
        np.testing.assert_array_equal(q, weights / weights.sum())
        if mode == "time_decay":
            assert monitor.alpha_t == pytest.approx(1.6 * 0.9**step)
        elif mode in ("no_prior", "mdl_only", "fixed"):
            assert monitor.alpha_t == (1.6 if mode == "fixed" else 0.)


@pytest.mark.parametrize("mode", PRIOR_MODES)
@pytest.mark.parametrize("equal", [True, False], ids=["equal", "unequal"])
def test_decoupled_clone_posterior_and_extension(mode, equal):
    dogma, base = np.array([5., 1., 0.4]), np.array([0.08, 2., 0.7])
    ids = np.array([0, 1, 0, 2, 1, 0])
    fractions = (1 / np.bincount(ids)[ids] if equal else
                 np.array([0.2, 0.25, 0.1, 1., 0.75, 0.7]))
    original = DualPriorEngine(dogma, base_prior=base, prior_mode=mode)
    # A canonical vector disambiguates a shared mass from equal split entries.
    representations = [base[ids] * fractions, base]
    if not equal:
        representations.append(base[ids])
    clones = [DualPriorEngine(dogma[ids] * fractions, base_prior=values,
                              canonical_ids=ids, prior_mode=mode) for values in representations]
    for engine in (original, *clones):
        engine.extend([1.2], base_prior=[0.6])
        engine.extend([0.8])
    ids = np.r_[ids, 3, 4]
    fractions = np.r_[fractions, 1., 1.]
    base = np.ones(5) if mode == "no_prior" else np.r_[base, 0.6, 1.]
    dogma = np.r_[dogma, 1.2, 0.8]
    for loss in np.random.default_rng(13).uniform(0, 4, (20, 5)):
        q = original.update(loss)
        alpha = original.monitor.alpha_t
        weights = np.exp(original.monitor.cum_score) * base * dogma**alpha
        np.testing.assert_allclose(q, weights / weights.sum(), rtol=1e-13)
        for engine in clones:
            qc = engine.update(loss[ids])
            assert abs(engine.monitor.alpha_t - alpha) < 1e-12
            assert np.max(abs(np.bincount(ids, weights=qc) - q)) < 1e-12
            assert np.max(abs(qc - fractions*q[ids])) < 1e-12


def test_base_validation_and_dogma_only_anchor_membership():
    for invalid in ([1], [0, 1], [1, np.inf]):
        with pytest.raises(ValueError):
            ContradictionMonitor([5, 1], base_prior=invalid)
    with pytest.raises(ValueError, match="Clone base masses"):
        ContradictionMonitor([1, 3], canonical_ids=[0, 0], base_prior=[0.2, 0.3])
    monitor = ContradictionMonitor([5, 1], base_prior=[0.1, 2.],
                                   prior_mode="contradiction_group_best")
    q = monitor.update([1000, 0], log_evidence=[0, 0])
    assert monitor.alpha_t == 0.0
    np.testing.assert_allclose(q, np.array([0.1, 2.]) / 2.1)


def test_best_anchor_uses_strict_prior_threshold_and_active_models():
    monitor = ContradictionMonitor([5, 5, 1, 0.1], prior_mode="contradiction_group_best",
                                   h_thresh=1, delta_0=0.5, kappa_c=1.5)
    monitor.update([0, 100, 0, 0])
    assert monitor.alpha_t == 1
    monitor.update([0, 4, 0, 2], active=[False, True, True, True])
    assert monitor.contradiction_t == 3.5
    assert monitor.alpha_t == pytest.approx(np.exp(-1.5 * 3.5))
    previous = monitor.alpha_t
    monitor.update([3, 4, 0, 1], active=[False, False, True, True])
    assert monitor.contradiction_t == 0 and monitor.alpha_t == previous


def test_contradiction_and_regime_birth():
    aligned = ContradictionMonitor([99, 1], delta_0=0.1)
    opposed = ContradictionMonitor([99, 1], delta_0=0.1)
    for _ in range(12):
        aligned.update([0, 5])
        opposed.update([5, 0])
    assert aligned.alpha_t == 1
    assert opposed.alpha_t < 1e-20
    engine = DualPriorEngine([1, 1], surprise_threshold=1, surprise_window=2)
    engine.update([3, 0])
    assert not engine.monitor.alarm
    engine.update([0, 3])
    assert engine.monitor.alarm
    engine.extend([0.5])
    np.testing.assert_array_equal(engine.monitor.cum_score, [-3, -3, 0])
    assert not engine.monitor.alarm


def test_action_regularization():
    target, previous = np.array([0.25, 0.1, 0.65]), np.array([0.2, 0.6, 0.2])
    plain = smooth_policy(target, previous, policy_kl_beta=0, policy_entropy_tau=0)
    np.testing.assert_array_equal(plain, target)
    action = smooth_policy(target, previous, policy_kl_beta=0.3, policy_entropy_tau=0.5)
    expected = (target**0.7 * previous**0.3)**(1/1.5)
    np.testing.assert_allclose(action, expected / expected.sum())
    assert action.min() > 0 and action.sum() == pytest.approx(1)


def test_public_map_and_defender_boundary():
    graph = roads.build_graph(5)
    assert graph.xy.shape == (400, 2)
    assert connected_components(graph.adjacency)[0] == 1
    assert set(graph.road_class) == {"highway", "secondary", "alley"}
    assert set(graph.zone) == {"commercial_hub", "residential", "industrial", "corridor"}
    assert 20 <= graph.hub_nodes.size <= 24
    assert np.all(graph.outside_option_gap[graph.hub_nodes] < 0)
    for mode in ("foot", "moto", "car"):
        distance = graph.dist[mode]
        assert distance.shape == (400, 400) and np.isfinite(distance).all()
        np.testing.assert_allclose(distance, distance.T)
    assert set(vars(graph)) == {"xy", "edges", "road_class", "costs", "adjacency", "dist",
                                "zone", "hub_nodes", "payoff", "exposure", "outside_option_gap"}
    assert tuple(inspect.signature(roads.Defender).parameters) == ("graph", "arm")
    assert tuple(inspect.signature(roads.Defender.observe).parameters) == ("self", "node")
    assert tuple(inspect.signature(roads.Defender.patrol).parameters) == ("self",)


def test_matched_expansion_controls():
    graph = roads.build_graph(5)
    assert len(set(roads.ARMS)) == len(roads.ARMS) == 11
    expansions = {}
    for arm in roads.ARMS:
        defender = roads.Defender(graph, arm)
        for node in [0, 399, 0, 399, 0, 399]:
            patrol = defender.patrol()
            assert len(patrol) == len(set(patrol)) == 8
            assert min(patrol) >= 0 and max(patrol) < 400
            defender.observe(node)
        expansions[arm] = defender.pairs
        if arm == "DualPrior-Full":
            assert defender.pairs and defender.engine.cuts > 0
        if arm in ("Flat-UniformBayes", "Flat-UniformBayes+Expansion"):
            assert defender.library.support is None
            assert defender.engine.cuts == 0
            assert defender.engine.monitor.alpha_t == 0
            assert len(defender.q) == 400*3*3 + len(defender.pairs)
        if arm == "Flat-UniformBayes+Expansion":
            (i, j), = defender.pairs
            defender.q[:] = 0
            defender.q[-1] = 1
            expected = defender.library.mass[i] + defender.library.mass[j]
            np.testing.assert_array_equal(defender.patrol(),
                                          np.argsort(-expected, kind="stable")[:roads.B])
    assert expansions["DualPrior-Full"] == expansions["Flat-UniformBayes+Expansion"]
    assert expansions["Flat-UniformBayes"] == expansions["DualPrior-Full-NoExpansion"] == []


def test_support_restricted_contamination_scores():
    defender = roads.Defender(roads.build_graph(5), "DualPrior-Full")
    support = defender.support[0].astype(bool)
    assert support.sum() > roads.B
    defender.q[:] = 0
    defender.q[0] = 1
    defender.counts[:] = 1
    defender.effective[0] = n = support.sum()
    center = (6 * defender.library.mass[0] + support) / (6 + n)
    epsilon = 0.4 / np.sqrt(1 + n)
    np.testing.assert_allclose(defender._robust_scores(), (1 - epsilon) * center)


def test_paired_road_replay():
    episodes = []
    for _ in range(2):
        graph = roads.build_graph(42)
        stream = roads.simulate(graph, roads.SCENARIOS[4], 42)
        row = roads.run_episode(graph, roads.ARMS[0], stream)
        row.pop("runtime_s")
        episodes.append((row, stream.reported.tolist()))
        hits = row["hits"]
        assert len(hits) == 40
        assert row["overall_hit"] == sum(hits)/40
        assert row["cold_start_hit"] == sum(hits[:10])/10
        assert row["late_hit"] == sum(hits[10:])/30
        assert row["worst_window_hit"] == min(sum(hits[i:i+10]) for i in range(31))/10
    assert episodes[0] == episodes[1]


def test_paired_tail_resamples():
    values = np.array([np.arange(30), np.arange(30)+2])
    draws = np.random.default_rng(90).integers(30, size=(10_000, 30))
    first, second = _bootstrap(values, draws, tail=True)
    assert first["mean"] == 1.0 and second["mean"] == 3.0
    np.testing.assert_allclose(second["ci95"], [-2, -2])


def test_analytic_physics_and_circular_orbit():
    radius = np.array([0.65, 1.50, 4.00])
    gravity = physics.acceleration_magnitude("gravity", radius)
    for world, expected in (("extra_dimensions", [2.45846, 1.25742, 1.00056]),
                            ("yukawa", [0.90596, 0.71199, 0.27970])):
        ratio = physics.acceleration_magnitude(world, radius) / gravity
        np.testing.assert_allclose(ratio, expected, atol=1e-4, rtol=0.)
    speed = np.sqrt(1/(2*np.pi*np.hypot(1, 0.05)))
    orbit = physics._truth_positions("gravity", np.array([[1., 0, 0, speed, 1.]]))[0]
    angle = speed * np.arange(1, 11) / 2
    np.testing.assert_allclose(orbit, np.column_stack((np.cos(angle), np.sin(angle))),
                               rtol=0, atol=1e-9)


def _numpy_yoshida4(form, a, b, design, sign=1, power=1):
    """NumPy integration with an independent force expression for each tested form."""
    w = 1 / (2 - 2**(1/3))
    drifts = np.array([w, 1-w, 1-w, w]) * physics.DT / 2
    kicks = np.array([w, 1-2*w, w]) * physics.DT
    x, y, vx, vy, q = design.T.copy()
    scale = sign * a * q**power
    t = 0.
    snapshots = []
    images = (b * np.arange(1, 21))**2
    for step in range(1, 1001):
        for drift, kick in zip(drifts[:3], kicks):
            x += vx * drift
            y += vy * drift
            t += drift
            r = np.hypot(x, y)
            s = np.hypot(r, physics.SOFTENING)
            if form == "inv_r":
                force = 1/s
            elif form == "inv_r2":
                force = 1/s**2
            elif form == "kk_image_sum":
                d = s[:, None]**2 + images
                force = s * (1/s**3 + 2 * np.sum(d**-1.5, axis=1))
            elif form == "cos_mod_inv_r":
                force = np.cos(b*t)/s
            elif form == "yukawa_k1":
                force = k1(s/b)
            elif form == "pole":
                force = 1/(s-0.7)
            elif form == "log_pole":
                force = 1/np.log(s+0.35)
            elif form == "time_exp":
                force = np.exp(2*t)/s
            elif form == "time_exp2":
                force = np.exp(5*t)/s**2
            elif form in physics._STRESS_FORMS:
                force = physics._STRESS_FORMS[form][2](s, t, b)
            else:
                raise ValueError(form)
            dv = -kick * scale * force / np.maximum(r, 1e-12)
            vx += dv*x
            vy += dv*y
        x += vx * drifts[-1]
        y += vy * drifts[-1]
        t += drifts[-1]
        if step % 100 == 0:
            snapshots.append(np.column_stack((x, y)))
    return np.stack(snapshots, axis=1)


@pytest.fixture(scope="module")
def parity_design():
    # The launch design is shared by all five worlds.
    return np.vstack([d for seed in range(8) for d in (
        physics.queries("gravity", seed).design, physics.held_out_panel("gravity", seed)[0])])


@pytest.mark.parametrize("world", physics.WORLDS)
def test_cpp_yoshida4_matches_numpy_on_true_worlds(world, parity_design):
    form, a, b = physics._TRUTH[world]
    actual = physics._truth_positions(world, parity_design)
    expected = _numpy_yoshida4(form, a, b, parity_design)
    assert actual.shape == expected.shape == (544, 10, 2)
    assert np.max(np.abs(actual - expected)) < 1e-11


def test_all_stress_additions_match_numpy():
    design = np.array([[1.3, 0., -0.03, 0.42, 0.5], [2.4, 0., 0.05, 0.64, 2.]])
    original = set(physics.build_library("plausible78"))
    for law in physics.build_library("dogma_stress160"):
        if law in original:
            continue
        grid = physics._initial_grid(law)
        assert np.isfinite(grid).all()
        assert np.all((physics._AMPLITUDE[0] < grid[:, 0]) & (grid[:, 0] < physics._AMPLITUDE[1]))
        if law.shape:
            lo, hi = law.shape
            assert 0 < lo < hi < np.inf and np.all((lo < grid[:, 1]) & (grid[:, 1] < hi))
        a, b = 0.08, 1.2 if law.shape else 1.
        actual = physics.yoshida4(law, (a, b), design)[0]
        expected = _numpy_yoshida4(law.form, a, b, design, law.sign, law.q_power)
        assert np.max(np.abs(actual - expected)) < 1e-11, law.name


@pytest.mark.parametrize("form", ("pole", "log_pole", "time_exp", "time_exp2"))
def test_extreme_distractors_amplify_roundoff(form, parity_design):
    # Equivalent floating-point orderings diverge near poles and under
    # exponential growth, even when both resulting trajectories stay finite.
    actual = physics.yoshida4(physics.Law(form, form), (0.25, 1.), parity_design)[0]
    reference = _numpy_yoshida4(form, 0.25, 1., parity_design)
    diff = np.abs(actual - reference)
    assert np.isfinite(diff).all() and diff.max() > 1e-8


def test_candidate_grammar_and_observation_boundary():
    library = physics.build_library()
    assert len(library) == len({law.name for law in library}) == 120
    assert sum(law.h_dogma == 5 for law in library) == 8
    assert all(law.h_base > 0 and law.h_dogma in (1., 5.) for law in library)
    assert all(set(vars(law)) == {"name", "form", "sign", "q_power", "h_base", "h_dogma"}
               for law in library)
    names = {law.name for law in library}
    assert {"inv_r", "inv_r2", "kk_image_sum", "yukawa_k1", "cos_mod_inv_r",
            "cos_mod_inv_r2", "exp_screened_inv_r", "exp_screened_inv_r2"} <= names
    assert not names.intersection(physics.WORLDS)
    for form, a, b in physics._TRUTH.values():
        law = next(law for law in library if law.name == form)
        assert physics._AMPLITUDE[0] < a < physics._AMPLITUDE[1]
        assert law.shape is None or law.shape[0] < b < law.shape[1]
    assert tuple(inspect.signature(physics.discover).parameters) == ("data", "arm", "library")
    assert tuple(inspect.signature(physics.WeakForm).parameters) == (
        "times", "observed_positions", "design", "sigma_obs")
    data = physics.queries("gravity", 4)
    assert set(vars(data)) == {"design", "observed_positions", "sigma_obs"}
    assert data.observed_positions.shape == (20, 10, 2)
    assert np.array_equal(data.design, physics.queries("oscillator", 4).design)
    panel, truth = physics.held_out_panel("gravity", 4)
    assert truth.shape == (48, 10, 2)
    assert not np.isin(panel[:, 0], data.design[:, 0]).any()
    for batch, (lo, hi, q) in zip(panel.reshape(6, 8, 5), physics.CELLS):
        assert np.all((lo <= batch[:, 0]) & (batch[:, 0] <= hi) & (batch[:, 4] == q))


def test_paired_library_permutations():
    extreme = {"pole", "log_pole", "outward_exp", "inner_log", "outer_root",
               "time_exp", "time_exp2"}
    full = [physics.build_library("full120", i) for i in range(5)]
    plausible = [physics.build_library("plausible78", i) for i in range(5)]
    assert len(set(full)) == len(set(plausible)) == 5
    for laws, subset in zip(full, plausible):
        assert set(laws) == set(physics.build_library())
        assert len(subset) == 78
        assert tuple(law for law in laws if law.form not in extreme) == subset


def test_stress_grammar_and_priors():
    plausible = set(physics.build_library("plausible78"))
    orders = [physics.build_library("dogma_stress160", p) for p in range(5)]
    assert len(set(orders)) == 5
    for laws in orders:
        assert len(laws) == len({law.name for law in laws}) == 160
        assert len({(physics._FORMS[law.form][0], law.sign, law.q_power) for law in laws}) == 160
        assert plausible < set(laws) == set(orders[0])
        assert len(set(laws) | set(physics.build_library())) == 202
    laws = orders[0]
    assert sum(law.h_dogma == 5. for law in laws) == 36
    assert sum(law.textbook for law in set(laws)-plausible) == 28
    assert sum(not law.textbook for law in set(laws)-plausible) == 54
    assert not {law.form for law in laws}.intersection(physics._EXTREME_FORMS)
    assert not {law.name for law in laws}.intersection(physics.WORLDS)
    by_name = {law.name: law for law in laws}
    for name in ("inv_r", "inv_r2", "kk_image_sum", "yukawa_k1", "cos_mod_inv_r"):
        law = by_name[name]
        assert (law.form, law.sign, law.q_power) == (name, 1, 1)
        assert law.h_dogma == (5. if name in ("inv_r", "inv_r2") else 1.)
    for law in laws:
        expr, shape = physics._FORMS[law.form]
        complexity = expr.count("(") + (shape is not None) + (law.sign < 0) + (law.q_power != 1)
        assert law.h_base == np.exp(-0.12 * complexity)


def test_mdl_only_favors_simplicity_even_against_an_anchor():
    laws = {law.name: law for law in physics.build_library()}
    simple, complex_law = laws["inv_r_s1_q0"], laws["soft_core"]
    assert simple.h_base > complex_law.h_base and simple.h_dogma < complex_law.h_dogma
    mode, reverse, unlimited = physics._arm("DualPrior-MDLOnly")
    assert mode == "mdl_only" and reverse and not unlimited
    trace = physics._Trace((simple, complex_law), mode, unlimited)
    for _ in physics.CHECKPOINTS:
        q = trace.engine.update([1., 1.])
        assert trace.engine.monitor.alpha_t == 0. and q[0] > q[1]
        assert q[0]/q[1] == pytest.approx(simple.h_base/complex_law.h_base)


def test_permutations_are_paired_within_seed_and_share_one_oracle():
    rows = []
    oracle = physics.ARMS[-1]
    for world in physics.WORLDS:
        for seed in range(2):
            for arm in physics.ARMS:
                for p in ([None] if arm == oracle else range(2)):
                    # The two large, opposite permutation effects cancel
                    # within each seed. Resampling shuffles would widen the CI.
                    loss = seed + (0 if arm == oracle else (-10, 10)[p])
                    steps = [dict(alpha=1., deferred=[], new_fits=[]) for _ in physics.CHECKPOINTS]
                    rows.append(dict(world=world, seed=seed, arm=arm, subset="plausible78",
                                     permutation=p, L=loss, total=1, fit_rollouts=1,
                                     score_rollouts=0, cut_cost=0, eval_rollouts=0, cuts=0,
                                     alpha=1., checkpoints=steps, cut_reasons={}, retired_grids=[]))
    summary = summarize(rows, "b", 2, subsets=("plausible78",), perms_b=2)
    assert summary["oracle_searches"] == 10 and summary["capped_searches"] == 120
    table = summary["subsets"]["plausible78"]["groups"]["Pooled"]
    assert table[oracle]["L"]["ci95"] == [0., 0.]
    assert table[oracle]["L"]["full_minus_arm_range"] == [-10., 10.]
    assert table[physics.ARMS[0]]["matched_pairs"] == 10
    assert table[oracle]["L"]["win_tie_loss"] == dict(wins=10, ties=0, losses=10)
    assert table[oracle]["L"]["by_permutation"][1]["win_tie_loss"]["losses"] == 10
    assert table["DualPrior-MDLOnly"]["L"]["win_tie_loss"]["ties"] == 20
    assert table[oracle]["alpha_by_permutation"] == [table[oracle]["alpha_trajectory"]]*2


@pytest.mark.parametrize("subset", ["full120", "dogma_stress160"])
def test_no_false_hard_eliminations_in_1500_runs(subset):
    # The test of a particular law uses no information about other candidates.
    laws = {law.name: law for law in physics.build_library(subset)}
    hard, deferred = [], {}
    for world in physics.WORLDS:
        truth = physics._TRUTH[world][0]
        for seed in range(300):
            data = physics.queries(world, seed)
            meter = physics.RolloutMeter()
            engine = DualPriorEngine([laws[truth].h_dogma], base_prior=[laws[truth].h_base])
            survivors = np.ones(1, dtype=bool)
            for n in physics.CHECKPOINTS:
                prefix = physics.Observations(data.design[:n], data.observed_positions[:n],
                                              data.sigma_obs)
                survivors, reasons, queue = physics.prefilter(
                    prefix, [laws[truth]], survivors, engine, meter)
                if reasons or not survivors[0]:
                    hard.append((world, seed, n, reasons))
                if queue:
                    assert queue == {truth: "weakform_residual"} and survivors[0]
                    deferred.setdefault((world, seed), []).append(n)
            assert engine.cut_cost == pytest.approx(meter.cut_cost)
            assert meter.cut_cost > 0 and engine.cuts == (~survivors).sum()
    assert hard == []
    # Count unique cases separately from repeated deferrals across checkpoints.
    assert deferred == {("extra_dimensions", 148): [12, 16],
                        ("extra_dimensions", 235): [12],
                        ("extra_dimensions", 271): [8, 16]}


@pytest.mark.parametrize("subset", ["full120", "dogma_stress160"])
@pytest.mark.parametrize("seed", [148, 235, 271])
def test_true_law_remains_reachable_in_full_search(seed, subset, monkeypatch):
    data = physics.queries("extra_dimensions", seed)
    library = physics.build_library(subset)
    _, meter, audit = physics.discover(data, "DualPrior-Full", library=library)
    assert meter.total <= physics.B_TOTAL == 12_000
    truth = physics._TRUTH["extra_dimensions"][0]
    assert truth not in audit["cut_reasons"] and truth not in audit["retired_grids"]
    assert any(truth in step["deferred"] for step in audit["checkpoints"])
    assert truth not in audit["checkpoints"][-1]["deferred"]
    if not any(truth in step["new_fits"] for step in audit["checkpoints"]):
        # A finite budget can leave reachable candidates untried. Confirm
        # admission separately with the same order and a larger test budget.
        monkeypatch.setattr(physics, "B_TOTAL", 24_000 if subset == "full120" else 48_000)
        _, _, audit = physics.discover(data, "DualPrior-Full", library=library)
    assert any(truth in step["new_fits"] for step in audit["checkpoints"])


def test_deferred_laws_fit_after_regular_queue_empties():
    data = physics.queries("extra_dimensions", 271)
    laws = {law.name: law for law in physics.build_library()}
    library = (laws["kk_image_sum"], laws["power_law"])
    _, _, audit = physics.discover(data, "DualPrior-NoPrior", library=library)
    first = audit["checkpoints"][0]
    assert first["deferred"] == ["kk_image_sum"]
    assert first["new_fits"] == ["power_law", "kk_image_sum"]


def test_nonfinite_and_finite_force_limit_have_distinct_reasons():
    data = physics.queries("gravity", 0)
    laws = (physics.Law("a", "outer_root"), physics.Law("b", "time_exp2"))
    engine = DualPriorEngine([1, 1])
    meter = physics.RolloutMeter()
    available, reasons, queue = physics.prefilter(
        data, laws, np.ones(2, dtype=bool), engine, meter)
    assert reasons == {"a": "nonfinite", "b": "force_limit_exceeded"}
    assert not available.any() and not queue and engine.cuts == 2
    assert engine.cut_cost == pytest.approx(meter.cut_cost)
    assert physics._fit(physics.Law("c", "outward_exp"), data, meter) is None


@pytest.mark.parametrize("arm", physics.ARMS)
def test_deterministically_failed_grid_is_retired_once(monkeypatch, arm):
    data = physics.queries("gravity", 0)
    library = (physics.Law("doomed", "inv_r"), physics.Law("good", "inv_r", h_dogma=5))
    original = physics.yoshida4
    attempts = []

    def integrate(law, params, design):
        if law.name == "doomed":
            attempts.append((len(params), len(design)))
            return np.full((len(params), len(design), 10, 2), np.nan)
        return original(law, params, design)

    monkeypatch.setattr(physics, "yoshida4", integrate)
    _, _, audit = physics.discover(data, arm, library=library)
    assert attempts == [(len(physics._initial_grid(library[0])), physics.CHECKPOINTS[0])]
    assert audit["retired_grids"] == ["doomed"]
    assert audit["fit_failed"] == ["doomed"]


def test_projected_oracle_matches_separate_searches(monkeypatch):
    data = physics.queries("gravity", 0)
    library = tuple(physics.Law(f, f) for f in ("inv_r", "inv_r2", "outward_exp"))
    # Removing the strongest model forces the projected posterior to
    # renormalize despite the second model's tiny original weight.
    subsets = [library, library[1:], (physics.Law("new", "soft_spring"), library[1])]
    arm = "Flat-BMD-UnlimitedOracle"
    calls = []
    original = physics._fit

    def counted(law, prefix, meter):
        calls.append((law, len(prefix.design)))
        return original(law, prefix, meter)

    monkeypatch.setattr(physics, "_fit", counted)
    cache = {}
    projected = physics._search(data, arm, subsets, fit_cache=cache)
    assert len(calls) == len(set(calls)) == 3*len(physics.CHECKPOINTS) + 1
    capped = physics._search(data, "Flat-BMD-Budgeted", [library], fit_cache=cache)[0]
    assert len(calls) == len(cache)
    for subset, result in zip(subsets, projected):
        independent = physics.discover(data, arm, library=subset)
        _assert_same_search(result, independent)
    _assert_same_search(capped, physics.discover(data, "Flat-BMD-Budgeted", library=library))


def _assert_same_search(result, independent):
    assert result[1:] == independent[1:]
    for actual, expected in zip(result[0], independent[0]):
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_array_equal(actual.weights, expected.weights)
        np.testing.assert_array_equal(actual.parameters, expected.parameters)


def test_checkpoint_contradiction_uses_only_new_trajectories(monkeypatch):
    # Alternate agreement and disagreement with the better of two anchors.
    design = np.zeros((20, 5))
    design[:, 0] = np.repeat([1., 2., 1., np.sqrt(3)], [8, 4, 4, 4])
    data = physics.Observations(design, np.zeros((20, 10, 2)), 1.)
    library = (physics.Law("anchor", "inv_r", h_dogma=5), physics.Law("poor", "inv_r", h_dogma=5),
               physics.Law("other", "inv_r", h_dogma=1))

    def integrate(law, params, design):
        values = {"anchor": design[:, 0, None, None], "poor": 3., "other": 1.}
        batch = np.asarray(params).size // 2
        return np.broadcast_to(values[law.name], (batch, len(design), 10, 2))

    monkeypatch.setattr(physics, "yoshida4", integrate)
    _, _, audit = physics.discover(data, "DualPrior-NoReverseCut", library=library)
    steps = audit["checkpoints"]
    assert [s["batch_size"] for s in steps] == [8, 4, 4, 4]
    gaps = [0., 2.5, 0., 1.5]
    np.testing.assert_allclose([s["contradiction"] for s in steps], gaps)
    np.testing.assert_allclose([s["alpha"] for s in steps], np.exp(-1.5 * np.cumsum(gaps)))


def test_alpha_in_aligned_and_misaligned_worlds():
    final = {}
    for world in physics.WORLDS:
        _, _, audit = physics.discover(physics.queries(world, 0), "DualPrior-Full")
        alpha = 1.
        for step in audit["checkpoints"]:
            gap = max(0., step["anchor_loss"] - step["best_loss"] - 0.5)
            assert step["contradiction"] == pytest.approx(gap)
            alpha *= np.exp(-1.5 * gap)
            np.testing.assert_allclose(step["alpha"], alpha, rtol=1e-12, atol=0)
        final[world] = audit["alpha"]
    assert final["gravity"] == final["fractional"] == 1
    assert final["extra_dimensions"] < 1 and final["oscillator"] < 1
    # No decay is warranted for a misaligned world if the gap stays below
    # the noise margin. This happens on Yukawa for seed zero.
    assert final["yukawa"] == 1


def test_exact_budget_edge():
    meter = physics.RolloutMeter()
    meter.charge("fit", 11_998)
    meter.charge("score", 1)
    meter.charge("analytic", 999)
    with pytest.raises(physics.BudgetExceeded):
        meter.charge("analytic", 2)
    assert meter.total == 11999.999
    meter.charge("analytic", 1)
    meter.charge("eval", 48)
    assert meter.total == 12_000 and meter.eval_rollouts == 48
    with pytest.raises(physics.BudgetExceeded):
        meter.charge("fit", 1)


def test_all_capped_arms_cost_reconciliation_and_reproducibility(monkeypatch):
    data = physics.queries("fractional", 3)
    panel = physics.held_out_panel("fractional", 3)
    original_points, original_solver = physics._points, physics.yoshida4
    calls = {}

    def points(law, inputs, b):
        calls["points"] += len(inputs)
        return original_points(law, inputs, b)

    def integrate(law, params, design):
        calls["rollouts"] += len(design) * np.asarray(params).size // 2
        return original_solver(law, params, design)

    def unavailable(*args, **kwargs):
        raise AssertionError("The learner requested private simulator or panel information")

    monkeypatch.setattr(physics, "_points", points)
    monkeypatch.setattr(physics, "yoshida4", integrate)
    monkeypatch.setattr(physics, "_truth_positions", unavailable)
    monkeypatch.setattr(physics, "held_out_panel", unavailable)
    monkeypatch.setattr(physics, "_TRUTH", {})
    repeats = []
    for arm in (*physics.ARMS[:-1], physics.ARMS[0]):
        calls.update(points=0, rollouts=0)
        predictions, meter, audit = physics.discover(data, arm)
        assert meter.total <= 12_000 and meter.eval_rollouts == 0
        assert meter.analytic_points == calls["points"]
        assert meter.fit_rollouts + meter.score_rollouts == calls["rollouts"]
        assert (meter.cut_cost > 0) == (arm in ("DualPrior-Full", "DualPrior-NoPrior",
                                                 "DualPrior-MDLOnly", "DualPrior-FixedPrior"))
        for i, checkpoint in enumerate(audit["checkpoints"], 1):
            assert checkpoint["total"] <= 3000*i
        before = meter.total
        loss, errors = physics.evaluate(predictions, panel, meter)
        assert calls["rollouts"] == meter.fit_rollouts + meter.score_rollouts + meter.eval_rollouts
        assert meter.eval_rollouts == 48 * sum(len(p.indices) for p in predictions)
        assert meter.total == before and np.isfinite(loss)
        assert np.asarray(errors).shape == (4, 6)
        if arm == physics.ARMS[0]:
            repeats.append((meter, audit, errors))
    assert repeats[0] == repeats[1]
