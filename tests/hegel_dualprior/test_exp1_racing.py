"""Checks on the paired, budgeted discovery experiment and its timing inputs."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import k1
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hegel_dualprior import ReverseFeasibility
from hegel_dualprior import domain_b_discovery as physics
from hegel_dualprior import exp1_racing as exp


@pytest.fixture(scope="module", autouse=True)
def one_blas_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def gravity():
    return physics.queries("gravity", 1000)


def test_semantic_costs_and_parenthesis_invariance(monkeypatch):
    assert exp._OP_COST.keys() == physics._FORMS.keys()
    assert set(exp._OP_COST.values()) == {0, 1, 2, 3}
    assert exp.canonical_expr_complexity("(((1/s)))") == exp.canonical_expr_complexity("1/s")
    assert exp.canonical_expr_complexity("cos(((b*t)))/((s))") == (
        exp.canonical_expr_complexity("cos(b*t)/s"))
    for cost, forms in enumerate((
        ("inv_r", "inv_r2"),
        ("power_law", "two_scale_radial", "rational", "shifted_soft_inv_r"),
        ("cos_mod_inv_r", "yukawa_k1", "kk_image_sum", "exp_screened_inv_r2", "tanh_core"),
        ("damped_osc_inv_r", "stretched_exp_inv_r", "broken_power_law"),
    )):
        for form in forms:
            law = physics.Law(form, form, sign=-1, q_power=2)
            expected = cost + int(law.shape is not None) + 2
            assert exp.canonical_complexity(law) == expected
            expression, shape = physics._FORMS[form]
            monkeypatch.setitem(physics._FORMS, form, (f"((({expression})))", shape))
            assert exp.canonical_complexity(law) == expected
            assert exp.canonical_base_prior(law) == float(np.exp(-0.12 * expected))


def test_paired_shuffles_and_priors():
    assert tuple(exp.ORDERS) == (4901, 4902, 4903)
    assert tuple(exp.CAPS) == (6000, 12000, 24000)
    assert tuple(exp.ARMS) == (
        "Champion-ReversibleScreen", "Race-SuccessiveHalving", "IrreversibleScreen",
        "Simplicity-NoScreen", "ShuffledFlat-BIC", "DogmaFixed-NoQuota",
        "DogmaFixed-Quota750", "DogmaAdaptive-Quota750",
    )
    for subset, arms in (("dogma_stress160", exp.ARMS), ("plausible78", exp.ARMS[:5])):
        for order in (4831, *exp.ORDERS):
            original = physics.build_library(subset, order - 4831)
            for arm in arms:
                library = exp.library_for(subset, order, arm)
                assert [law.name for law in library] == [law.name for law in original]
                if subset == "dogma_stress160" and arm.startswith("Dogma"):
                    assert sum(law.h_dogma == 5.0 for law in library) == 36
                for law in library:
                    base = 1.0 if arm == "ShuffledFlat-BIC" else exp.canonical_base_prior(law)
                    assert law.h_base == base


def _numpy_yoshida4(world, design, dt):
    """Independent drift-kick integration using the five analytic reference forces."""
    _, amplitude, b = physics._TRUTH[world]
    w = 1 / (2 - 2**(1/3))
    drift = np.array([w, 1-w, 1-w, w]) * dt / 2
    kick = np.array([w, 1-2*w, w]) * dt
    position, velocity = design[:, :2].copy(), design[:, 2:4].copy()
    scale = amplitude * design[:, 4]
    images = (b * np.arange(1, 21))**2
    snapshots = []
    t = 0.
    for _ in range(10):
        for _ in range(round(0.5 / dt)):
            for d, k in zip(drift[:3], kick):
                position += velocity * d
                t += d
                r = np.hypot(*position.T)
                s = np.hypot(r, physics.SOFTENING)
                if world == "gravity":
                    force = 1/s
                elif world == "fractional":
                    force = 1/s**2
                elif world == "extra_dimensions":
                    distances = s[:, None]**2 + images
                    force = s * (1/s**3 + 2 * np.sum(distances**-1.5, axis=1))
                elif world == "yukawa":
                    force = k1(s/b)
                elif world == "oscillator":
                    force = np.cos(b*t)/s
                else:
                    raise ValueError(world)
                delta = -k * scale * force / np.maximum(r, 1e-12)
                velocity += delta[:, None] * position
            position += velocity * drift[-1]
            t += drift[-1]
        snapshots.append(position.copy())
    return np.stack(snapshots, axis=1)


@pytest.mark.parametrize("dt", (0.05, 0.02, 0.005))
@pytest.mark.parametrize("world", physics.WORLDS)
def test_variable_dt_parity(world, dt, gravity):
    form, a, b = physics._TRUTH[world]
    actual = exp.yoshida4(physics.Law(form, form), (a, b), gravity.design, dt=dt)
    expected = _numpy_yoshida4(world, gravity.design, dt)
    assert actual.shape == (1, 20, 10, 2)
    assert np.max(np.abs(actual[0] - expected)) < 1e-11


def test_consecutive_arms_pay_and_execute_independent_fits(gravity, monkeypatch):
    original = exp._fit
    calls = []

    def count(law, data, meter):
        before = meter.fit_rollouts
        result = original(law, data, meter)
        calls.append((law.name, len(data.design), meter.fit_rollouts - before))
        return result

    monkeypatch.setattr(exp, "_fit", count)
    library = (physics.Law("inv_r", "inv_r"),)
    for i, arm in enumerate(("Champion-ReversibleScreen", "Simplicity-NoScreen"), 1):
        _, meter, _ = exp.discover(gravity, arm, library, 6000)
        assert len(calls) == i
        assert calls[-1] == ("inv_r", 8, meter.fit_rollouts)
        assert meter.fit_rollouts >= 7 * 8 and meter.score_rollouts == 12
    assert calls[0] == calls[1]


@pytest.mark.parametrize("cap", (6000, 12000, 24000))
@pytest.mark.parametrize("arm", exp.ARMS)
def test_checkpoint_ledgers_and_protected_admissions(gravity, cap, arm, monkeypatch):
    library = exp.library_for("dogma_stress160", 4901, arm)
    counts = {"analytic": 0, "full": 0}
    original_points, original_solver = physics._points, physics.yoshida4

    def points(law, inputs, b):
        counts["analytic"] += len(inputs)
        return original_points(law, inputs, b)

    def integrate(law, params, design):
        counts["full"] += len(design) * np.asarray(params).size // 2
        return original_solver(law, params, design)

    monkeypatch.setattr(physics, "_points", points)
    monkeypatch.setattr(physics, "yoshida4", integrate)
    predictions, meter, audit = exp.discover(gravity, arm, library, cap)
    steps = audit["checkpoints"]
    assert [s["t"] for s in steps] == [8, 12, 16, 20]
    assert [s["batch_size"] for s in steps] == [8, 4, 4, 4]
    assert meter.eval_rollouts == 0
    assert 0 < meter.ticks <= cap * 1000
    assert counts["analytic"] == meter.analytic_points
    assert counts["full"] == meter.fit_rollouts + meter.score_rollouts
    assert meter.ticks == 1000 * counts["full"] + counts["analytic"] + meter.race_ticks
    if arm == "Race-SuccessiveHalving":
        grid_size = sum(len(physics._initial_grid(law)) for law in library)
        assert audit["race_stage1_cost"] == grid_size * 2 * 100 / 1000 <= 512
        assert 0 < audit["race_stage2_cost"] <= 640
        assert meter.race_ticks == round(
            1000 * (audit["race_stage1_cost"] + audit["race_stage2_cost"]))
    else:
        assert meter.race_ticks == 0
    screened = arm not in ("Race-SuccessiveHalving", "Simplicity-NoScreen", "ShuffledFlat-BIC")
    assert (meter.analytic_points > 0) == screened
    assert len(predictions) == 4
    alpha = float(arm.startswith("Dogma"))
    for j, step in enumerate(steps, 1):
        assert step["total"] <= cap * j / 4
        assert round(step["total"] * 1000) == (
            1000 * (step["fit_rollouts"] + step["score_rollouts"])
            + round(step["cut_cost"] * 1000) + meter.race_ticks)
        if arm == "DogmaAdaptive-Quota750":
            gap = max(0., step["anchor_loss"] - step["best_loss"] - 0.5)
            assert step["contradiction"] == pytest.approx(gap)
            alpha *= np.exp(-1.5 * gap)
        assert step["alpha"] == pytest.approx(alpha)
    assert steps[-1]["total"] == meter.total
    if arm.startswith("Dogma"):
        first = steps[0]
        nonanchors = {law.name for law in library if law.h_dogma == 1.0}
        assert first["challengers"] == len(nonanchors.intersection(first["new_fits"]))
        if arm == "DogmaFixed-NoQuota":
            assert not first["reserve_fits"]
            if cap == 12000:
                assert first["challengers"] == 0
        else:
            protected = first["reserve_fits"]
            assert protected and first["new_fits"][:len(protected)] == protected
            assert protected[0] in nonanchors and protected[0] not in first["deferred"]
            assert first["challengers"] > 0


def test_failed_coarse_trials_are_paid_and_recoverable(gravity, monkeypatch):
    library = tuple(physics.Law(str(i), "inv_r") for i in range(6))
    calls = []

    def coarse(law, params, design, dt):
        n = 2 if dt == 0.05 else 4
        np.testing.assert_array_equal(design, gravity.design[:n])
        np.testing.assert_array_equal(params, physics._initial_grid(law))
        calls.append((dt, law.name))
        out = np.repeat(gravity.observed_positions[None, :n], len(params), axis=0)
        out += int(law.name)
        if law.name == "5":
            out.fill(np.nan)
        elif dt == 0.02 and law.name == "0":
            out.fill(1e300)
        return out

    monkeypatch.setattr(exp, "yoshida4", coarse)
    meter = exp.RolloutMeter(limit=6000)
    order, stats = exp._race(gravity, library, meter)
    assert calls == [(0.05, str(i)) for i in range(6)] + [(0.02, "0"), (0.02, "1")]
    assert list(order[:4]) == [1, 2, 3, 4] and set(order[4:]) == {0, 5}
    assert stats["race_stage1_failed"] == stats["race_stage2_failed"] == 1
    assert meter.ticks == meter.race_ticks == 6 * 7 * 2 * 100 + 2 * 7 * 4 * 250
    calls.clear()
    _, charged, audit = exp.discover(gravity, "Race-SuccessiveHalving", library, 6000)
    assert charged.race_ticks == meter.race_ticks and len(calls) == 8
    assert set(audit["checkpoints"][0]["new_fits"][-2:]) == {"0", "5"}


def test_skip_oversized_job_and_retire_failed_grid(gravity, monkeypatch):
    # Three 296-rollout fits and two 168-rollout fits leave 276 at t=8.
    forms = ["rational"] * 3 + ["inv_r"] * 2 + ["rational", "inv_r"]
    library = tuple(physics.Law(str(i), f) for i, f in enumerate(forms))
    attempts = []

    def fit(law, prefix, meter):
        n = len(prefix.design)
        attempts.append((law.name, n))
        if law.name == "5":
            meter.charge("fit", n * 16)
            return None
        meter.charge("fit", n * (37 if law.shape else 21))
        return physics.Fit(np.array([0.1, 1.]), np.zeros(n))

    monkeypatch.setattr(exp, "_fit", fit)
    _, meter, audit = exp.discover(gravity, "ShuffledFlat-BIC", library, 6000)
    assert audit["checkpoints"][0]["new_fits"] == list("012346")
    assert attempts == [(i, 8) for i in "012346"] + [("5", 12)]
    assert audit["retired_grids"] == ["5"]
    assert meter.fit_rollouts == 3 * (296 + 168) + 12 * 16


def test_reentry_and_irreversible_exclusion_preserve_paid_fits(gravity, monkeypatch):
    library = (physics.Law("late", "inv_r"), physics.Law("paid", "inv_r", sign=-1))

    def check(self, law, meter):
        flagged = (len(self.y) == 8) == (law.name == "late")
        meter.charge("analytic", len(self.points))
        return ReverseFeasibility(True, "weakform_residual" if flagged else "",
                                  len(self.points) / 1000)

    monkeypatch.setattr(physics.WeakForm, "check", check)
    _, _, reversible = exp.discover(gravity, "Champion-ReversibleScreen", library, 6000)
    assert reversible["checkpoints"][0]["new_fits"] == ["paid", "late"]
    assert reversible["deferred_unique"] == 2 and reversible["deferred_events"] == 4
    assert reversible["reentered_fitted"] == reversible["reentered_improved_bic"] == 1
    _, _, permanent = exp.discover(gravity, "IrreversibleScreen", library, 6000)
    assert [s["new_fits"] for s in permanent["checkpoints"]] == [["paid"], [], [], []]
    assert [s["fitted"] for s in permanent["checkpoints"]] == [1, 1, 1, 1]


def test_fresh_seed_replay_and_sealed_panel(monkeypatch):
    arm = "Race-SuccessiveHalving"
    library = exp.library_for("plausible78", 4901, arm)
    panel = physics.held_out_panel("oscillator", 1000)

    def forbidden(*args, **kwargs):
        raise AssertionError("The learner tried to access the evaluation panel")

    monkeypatch.setattr(physics, "held_out_panel", forbidden)
    runs = []
    for _ in range(2):
        data = physics.queries("oscillator", 1000)
        predictions, meter, audit = exp.discover(data, arm, library, 6000)
        before = meter.ticks
        assert meter.eval_rollouts == 0
        loss, errors = physics.evaluate(predictions, panel, meter, library=library)
        assert meter.ticks == before and np.isfinite(loss)
        assert meter.eval_rollouts == 48 * sum(len(p.indices) for p in predictions)
        assert np.asarray(errors).shape == (4, 6)
        runs.append((loss, errors, meter, audit))
    assert runs[0] == runs[1]


def test_protected_alternation_and_spillback(gravity, monkeypatch):
    library = tuple(physics.Law(name, "inv_r", h_dogma=5. if name == "anchor" else 1.)
                    for name in ("anchor", "challenger", "second", "wait", "last"))

    def screen(self, law, meter):
        meter.charge("analytic", len(self.points))
        reason = "weakform_residual" if law.name in ("wait", "last") else ""
        return ReverseFeasibility(True, reason, len(self.points)/1000)

    def paid(law, data, meter):
        n = len(data.design)
        meter.charge("fit", 21*n)
        return physics.Fit(np.array([0.1, 1.]), np.zeros(n))

    monkeypatch.setattr(physics.WeakForm, "check", screen)
    monkeypatch.setattr(exp, "_fit", paid)
    _, _, audit = exp.discover(gravity, "DogmaFixed-Quota750", library, 12000)
    first = audit["checkpoints"][0]
    assert first["reserve_fits"] == ["challenger", "wait", "second", "last"]
    assert first["reserve_cost"] == 672 and first["reserve_limit"] == 750
    assert first["new_fits"][-1] == "anchor"
    assert first["total"] == 840 + first["cut_cost"]


def test_timing_interpolates_log_seconds_and_censors_unreached_targets():
    curve = [(4., -6.), (1., -2.), (9., -4.)]
    assert exp._threshold_time(curve, -4.) == pytest.approx(2.)
    assert exp._threshold_time(curve, -1.) == 1.
    assert exp._threshold_time(curve, -7.) is None
    frontiers = {
        a: [dict(mean_wall_sec=x, mean_L=y) for x, y in points]
        for a, points in (("first", curve), ("second", [(1., -5.), (3., -5.)]))
    }
    matched = exp._matched(frontiers, tuple(frontiers))
    assert matched["range_sec"] == [1., 3.]
    assert matched["median_sec"] == 2.
    assert matched["mean_L"] == pytest.approx({"first": -4., "second": -5.})


def test_development_calibration_rejects_holdout():
    rows = [dict(seed=s, subset=subset, order=4831, cap=12000, arm=arm, L=float(s),
                 world=world, race_stage1_cost=100, race_stage2_cost=200,
                 race_stage1_candidates=20, race_stage2_candidates=5,
                 race_stage1_failed=0, race_stage2_failed=0,
                 race_stage1_invalid_grid_points=0, race_stage2_invalid_grid_points=0)
            for subset in exp.SUBSETS for s in range(8)
            for world in physics.WORLDS for arm in exp.ARMS[:2]]
    assert all(v["L_target"] == 3.5 for v in exp._freeze(rows).values())
    rows[0]["seed"] = 1000
    with pytest.raises(ValueError, match="calibration"):
        exp._freeze(rows)
