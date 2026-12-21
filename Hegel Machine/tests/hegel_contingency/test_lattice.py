"""Offline differential, contract, and trigger regressions for Stream 3."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import boundary
from hegel_contingency.lattice import (
    BASE, DELAYS, GRID, CorridorObstacle, Feasibility, KinematicEnvelope, NestedPolicyLibrary,
    OccluderBox, PreventiveContract, RearFollowerState, SceneGeometry,
    build_24_candidate_lattice, build_nested_delay_library, compare_backward_vs_forward,
    evaluate_backward_library, evaluate_forward_library, recompute_reveal_time,
)
from hegel_contingency.triggers import (
    TriggerInputs, TriggerThresholds, evaluate_all_trigger_arms, evaluate_trigger,
    evaluate_trigger_sweep,
)


SAFE = Feasibility.FEASIBLE
UNSAFE = Feasibility.PHYSICALLY_INFEASIBLE
UNKNOWN = Feasibility.SEARCH_UNRESOLVED
ACTIVE = SceneGeometry(KinematicEnvelope(), CorridorObstacle(40, 43, -1, 1, 1.5, .5),
                       RearFollowerState(24, 14, 5, 1.3))
FAR = CorridorObstacle(150, 155, -1, 1, 3.)
VERIFIERS = (evaluate_backward_library, evaluate_forward_library)


def random_scenes(n=200):
    rng = np.random.default_rng(73193)
    u = rng.uniform
    for i in range(n):
        v = u(5., 25.)
        ego = KinematicEnvelope(v0=v, y0=u(-.5, .5), a0=u(-1., 1.), rho=u(.05, .6),
                                sigma=u(0., .25), max_decel=u(4., 9.), j_max=u(6., 18.))
        s, y = u(.35, 5.)*v, u(-4., 3.)
        vy = 0. if i % 4 == 0 else rng.choice([-1., 1.])*u(.4, 4.)
        actor = CorridorObstacle(s, s+u(.2, 5.), y, y+u(.3, 3.), u(0., 4.), vy)
        ensemble = ((u(3., 8.), u(.2, 2.)),) if i % 3 == 0 else ()
        rear = RearFollowerState(u(1., 45.), v+u(-4., 6.), u(3., 9.), u(0., 3.),
                                 ensemble=ensemble)
        yield SceneGeometry(ego, actor, rear, T=u(2., 3.5))


class ContractTests(unittest.TestCase):
    def test_grid_and_common_absolute_horizon(self):
        grid = build_24_candidate_lattice()
        self.assertEqual(len(grid), 25)
        self.assertEqual(len({c.contract_id for c in grid}), 25)
        self.assertEqual(grid[0], PreventiveContract(BASE, 0., 0., 1.))
        self.assertEqual({(q.delta_v, q.lateral, q.duration_fraction) for q in grid[1:]},
                         {(v, y, t) for v in (.5, 1., 2., 3.)
                          for y in (-.4, 0., .4) for t in (.6, 1.)})
        lib = build_nested_delay_library(ACTIVE)
        self.assertEqual(lib.T, ACTIVE.T)
        self.assertEqual(len(lib.evaluations), 1 + 24*4)
        self.assertEqual(len({r.policy_id for r in lib.evaluations}), 97)
        for d in DELAYS:
            self.assertEqual({r.contract_id for r in lib.evaluations[1:] if r.delay_s == d},
                             set(lib.contracts[1:]))

    def test_quintic_jerk_acceleration_and_tracking(self):
        def verdict(contract, **params):
            scene = SceneGeometry(KinematicEnvelope(**params), FAR)
            return evaluate_backward_library(scene, (GRID[0], contract), (0.,))[1]

        q = PreventiveContract("shift", .5, .4, .6)
        jerk = 60*.4 / 1.5**3
        self.assertEqual(verdict(q, j_max=jerk).status, SAFE)
        self.assertEqual(verdict(q, j_max=jerk-1.e-6).reason, "dynamics")
        self.assertEqual(verdict(q, y_max=1.39).reason, "road")
        self.assertEqual(verdict(q, y_max=1.39, pos_margin_y=.08).status, SAFE)
        brake = PreventiveContract("brake", 3., 0., .6)
        required = 1.875 * 3. / 1.5 + .25
        self.assertEqual(verdict(brake, max_decel=required, a0=-.25).status, SAFE)
        self.assertEqual(verdict(brake, max_decel=required-.001, a0=-.25).reason, "dynamics")
        self.assertEqual(verdict(brake, a0=3.01).reason, "dynamics")
        self.assertEqual(verdict(brake, v0=2.99).reason, "dynamics")
        self.assertEqual(verdict(brake, j_max=7.6).reason, "dynamics")
        # A shorter time left until the same T makes the delayed shift fail.
        rows = evaluate_backward_library(SceneGeometry(KinematicEnvelope(), FAR),
                                         (GRID[0], q), (0., 1.))
        self.assertEqual([r.status for r in rows], [SAFE, SAFE, UNSAFE])

    def test_inverse_preserves_pass_and_yield_and_footprint(self):
        obstacle = CorridorObstacle(20., 22., -1., 1., 2.5)
        scene = SceneGeometry(KinematicEnvelope(v0=7.), obstacle)
        row = evaluate_backward_library(scene)[0]
        self.assertEqual(row.reason, "front")
        slow, fast = row.speed_intervals
        self.assertAlmostEqual(slow[1], float(boundary.inverse_speed(20.-2.35, 10., 6., 2.8)))
        self.assertAlmostEqual(fast[0], (22.+2.35)/2.5)
        self.assertLess(slow[1], 7.)
        self.assertGreater(fast[0], 7.)
        for speed, status in ((4., SAFE), (7., UNSAFE), (11., SAFE)):
            test = replace(scene, ego=KinematicEnvelope(v0=speed))
            for verify in VERIFIERS:
                self.assertEqual(verify(test)[0].status, status)
        for s in (0., 2.35, 13.*.3 + 13.**2/12. + 2.35):
            contact = SceneGeometry(KinematicEnvelope(), CorridorObstacle(s, s+2., -1., 1.))
            for verify in VERIFIERS:
                self.assertEqual(verify(contact)[0].reason, "front")

    def test_moving_cross_section_and_clearance_after_stops(self):
        # At 3 s ego is stationary. The actor reaches its lateral band at 8 s.
        scene = SceneGeometry(KinematicEnvelope(), CorridorObstacle(17, 19, 9, 10, 0., -1.))
        for verify in VERIFIERS:
            self.assertEqual(verify(scene)[0].reason, "front")
            cleared = replace(scene, obstacle=replace(scene.obstacle, t_clear=7.99))
            self.assertEqual(verify(cleared)[0].status, SAFE)
            # Same longitudinal position, already clear when ego arrives.
            away = replace(scene, obstacle=CorridorObstacle(17, 19, 0, 1, 0., 3.))
            self.assertEqual(verify(away)[0].status, SAFE)

    def test_occlusion_changes_reveal_and_feasible_contracts(self):
        # A -0.4 m shift clears the padded box by 0.05 m after preparation.
        scene = SceneGeometry(KinematicEnvelope(v0=10.), CorridorObstacle(33, 34, -.4, 3, 1),
                              occluder=OccluderBox(23, 26, .65, 4))
        away, straight = GRID[1], GRID[3]
        self.assertEqual(away.delta_v, straight.delta_v)
        earlier = recompute_reveal_time(scene, away)
        later = recompute_reveal_time(scene, straight)
        self.assertGreaterEqual(earlier, scene.obstacle.t_onset)
        self.assertLess(earlier, later)
        self.assertEqual(recompute_reveal_time(replace(scene, occluder=None), away), 1.)
        for verify in VERIFIERS:
            rows = verify(scene, (GRID[0], straight, away), (0.,))
            self.assertEqual([r.status for r in rows], [UNSAFE, UNSAFE, SAFE])
            self.assertEqual(rows[2].reveal_time, earlier)
            self.assertGreater(rows[2].front_margin, 0.)
            # Restore the audited 0.10 m overlap and also test exact contact.
            for edge in (.5, .6):
                blocked = replace(scene, occluder=replace(scene.occluder, y_lo=edge))
                row = verify(blocked, (GRID[0], away), (0.,))[1]
                self.assertEqual(row.status, UNSAFE)
                self.assertEqual(row.reason, "front")
                self.assertFalse(any(lo <= scene.ego.v0 <= hi for lo, hi in row.speed_intervals))
        lib = build_nested_delay_library(scene, (GRID[0], straight, away), (0., .5))
        reached = {q for q, _ in lib.pools[0.].values()}
        self.assertIn(away.contract_id, reached)
        self.assertNotIn(straight.contract_id, reached)

    def test_invalid_inputs(self):
        for make in (lambda: KinematicEnvelope(v0=np.nan),
                     lambda: KinematicEnvelope(width=0.),
                     lambda: CorridorObstacle(2., 1., -1., 1.),
                     lambda: RearFollowerState(1., 2., 3., .1, ensemble=((0., .5),)),
                     lambda: evaluate_backward_library(ACTIVE, delays=(0., .5, .25)),
                     lambda: evaluate_backward_library(ACTIVE, delays=(0., ACTIVE.T)),
                     lambda: evaluate_backward_library(ACTIVE, budget=-1),
                     lambda: evaluate_forward_library(ACTIVE, dt=0.)):
            with self.assertRaises(ValueError):
                make()


class VerificationTests(unittest.TestCase):
    def test_lateral_contact_between_samples_and_two_sided_parity(self):
        scene = SceneGeometry(KinematicEnvelope(), CorridorObstacle(8.77, 10, -.1, .9, 0., 2.))
        for verify in VERIFIERS:
            row = verify(scene)[1]
            self.assertEqual(row.policy_id, "dv0.5/y-0.4/early@0.0")
            self.assertEqual(row.status, UNSAFE)
            # The last 20 ms sample inside the band still had +0.04812 m.
            self.assertAlmostEqual(row.front_margin, -.0305372783)
        report = compare_backward_vs_forward(scene)
        self.assertEqual(report.compared, 97)
        report.assert_exact_parity()
        for mismatch in ("false_safe", "false_unsafe", "unresolved"):
            invalid = replace(report, **{mismatch: (row.policy_id,)})
            with self.assertRaises(AssertionError):
                invalid.assert_no_false_safe()
            with self.assertRaises(AssertionError):
                invalid.assert_exact_parity()

    def test_observation_epoch_independent_of_hidden_onset(self):
        actor = CorridorObstacle(20.5, 22., -1., 1., .005)
        for box in (None, OccluderBox(7., 8., 3., 4.)):
            scene = SceneGeometry(KinematicEnvelope(), actor, occluder=box)
            self.assertEqual(recompute_reveal_time(scene), .02)
            for verify in VERIFIERS:
                row = verify(scene)[0]
                self.assertEqual(row.reveal_time, .02)
                self.assertEqual(row.status, UNSAFE)
                self.assertAlmostEqual(row.front_margin, -.0933333333)
                unseen = replace(scene, obstacle=replace(actor, t_clear=.019))
                self.assertEqual(verify(unseen)[0].status, UNKNOWN)
            on_clock = replace(scene, obstacle=replace(actor, t_onset=.14))
            self.assertEqual(recompute_reveal_time(on_clock), .14)

    def test_crossing_both_longitudinal_faces_between_samples(self):
        # A short footprint passes the entire obstacle between onset and
        # the first observation. Neither endpoint alone is in contact.
        ego = KinematicEnvelope(v0=40., length=.1, pos_margin_s=0.)
        actor = CorridorObstacle(.39, .41, -1., 1., .003, t_clear=.02)
        for verify in VERIFIERS:
            row = verify(SceneGeometry(ego, actor))[0]
            self.assertEqual(row.reveal_time, .02)
            self.assertEqual(row.reason, "front")

    def test_inter_sample_rear_minima_in_preparation_and_emergency_braking(self):
        # Both cases cross the padded buffer only between 20 ms samples.
        prefix = replace(ACTIVE, rear=replace(ACTIVE.rear, gap0=3.68415))
        braking = SceneGeometry(KinematicEnvelope(v0=10., max_decel=4.),
                                CorridorObstacle(30., 35., -1., 1.),
                                RearFollowerState(2.786215, 11., 8., .4075))
        for verify in VERIFIERS:
            for scene, index, gap in ((prefix, 2, 2.09993405425), (braking, 0, 2.09999)):
                row = verify(scene)[index]
                self.assertEqual(row.reason, "rear")
                self.assertAlmostEqual(row.rear_gap, gap, places=9)

    def test_delayed_rear_impact_and_ensemble(self):
        ego = KinematicEnvelope(pos_margin_s=0.)
        # Exactly 20 m of longitudinal room after accounting for ego length.
        scene = SceneGeometry(ego, CorridorObstacle(22.25, 24., -1, 1),
                              RearFollowerState(18, 14, 5, 1.3))
        gap2 = 18 + boundary.displacement(13, 2, 6, .3) - boundary.displacement(14, 2, 5, 1.3)
        self.assertAlmostEqual(float(gap2), 8.555)
        minimum, when = boundary.minimum_rear_gap(18, (13, 6, .3), (14, 5, 1.3))
        self.assertAlmostEqual(minimum, -1.816666666666667)
        self.assertAlmostEqual(when, 4.1)
        for verify in VERIFIERS:
            base = verify(scene)[0]
            self.assertGreater(base.front_margin, 0.)
            self.assertEqual(base.reason, "rear")
            self.assertAlmostEqual(base.rear_gap, minimum)
            self.assertAlmostEqual(base.rear_margin, minimum - 2.)
            loose = replace(scene, rear=replace(scene.rear, gap0=24))
            self.assertEqual(verify(loose)[0].status, SAFE)
            fast = replace(scene, rear=replace(scene.rear, b_f=8., rho_f=.3))
            self.assertEqual(verify(fast)[0].status, SAFE)
            mixed = replace(fast, rear=replace(fast.rear, ensemble=((5., 1.3),)))
            self.assertEqual(verify(mixed)[0].status, UNSAFE)
            self.assertAlmostEqual(verify(mixed)[0].rear_gap, minimum)

    def test_interior_minima_and_buffer_equality(self):
        # At T the base stops accelerating. Speeds match at 3.4 s, before
        # either final stop and after the follower has started braking.
        coast = SceneGeometry(KinematicEnvelope(v0=10, a0=2),
                              CorridorObstacle(200, 210, -1, 1, t_onset=5),
                              RearFollowerState(14.67, 17, 5, 3))
        equal = SceneGeometry(KinematicEnvelope(v0=15), CorridorObstacle(200, 210, -1, 1),
                              RearFollowerState(22.25, 14, 5, 1.7))
        for verify in VERIFIERS:
            self.assertAlmostEqual(verify(coast)[0].rear_gap, 2.02)
            self.assertEqual(verify(coast)[0].reason, "rear")
            self.assertEqual(verify(equal)[0].status, SAFE)
            self.assertAlmostEqual(verify(equal)[0].rear_margin, 0.)
        # For a smooth preventive prefix the closest approach can occur
        # during preparation. Compare the entire grid to a 1 ms rollout.
        backward = evaluate_backward_library(ACTIVE)
        forward = evaluate_forward_library(ACTIVE, dt=.001)
        np.testing.assert_allclose([r.rear_gap for r in backward],
                                   [r.rear_gap for r in forward], atol=1.e-6, rtol=0.)

    def test_forward_only_same_budget(self):
        with patch.object(boundary, "inverse_speed", side_effect=AssertionError), \
             patch.object(boundary, "minimum_rear_gap", side_effect=AssertionError), \
             patch.object(boundary, "interval_union", side_effect=AssertionError), \
             patch("hegel_contingency.lattice._prefix", side_effect=AssertionError):
            forward = evaluate_forward_library(ACTIVE, budget=15)
        backward = evaluate_backward_library(ACTIVE, budget=15)
        self.assertEqual([r.policy_id for r in forward], [r.policy_id for r in backward])
        self.assertEqual([r.status for r in forward], [r.status for r in backward])
        self.assertTrue(all(r.status == UNKNOWN for r in forward[15:]))
        report = compare_backward_vs_forward(ACTIVE, budget=15)
        self.assertEqual(report.compared, 15)
        self.assertEqual(len(report.unresolved), 82)
        with self.assertRaises(AssertionError):
            report.assert_no_false_safe()

    def test_exhausted_search_and_fallback_are_not_physical_verdicts(self):
        lib = build_nested_delay_library(ACTIVE, budget=0)
        self.assertFalse(lib.complete)
        self.assertTrue(all(row.status == UNKNOWN for row in lib.evaluations))
        self.assertTrue(all(row.status == UNKNOWN for row in
                            evaluate_forward_library(ACTIVE, max_steps=2)))
        self.assertFalse(build_nested_delay_library(ACTIVE, forward=True, max_steps=2).complete)
        hidden = replace(ACTIVE, obstacle=replace(ACTIVE.obstacle, t_clear=1.51),
                         occluder=OccluderBox(22., 23., -2., 2.))
        self.assertEqual(evaluate_backward_library(hidden)[0].status, UNKNOWN)
        impossible = replace(ACTIVE, obstacle=CorridorObstacle(0, 2, -1, 1))
        rejected = build_nested_delay_library(impossible)
        self.assertTrue(rejected.complete)
        self.assertTrue(all(row.status == UNSAFE for row in rejected.evaluations))
        for result in (lib, rejected):
            self.assertIsNone(result.latest_feasible_delay)
            for d in DELAYS[1:]:
                self.assertEqual(dict(result.pools[d]), {"mitigation": (BASE, 0.)})
                self.assertEqual(result.frontier(d)[0], 0.)
        partial = build_nested_delay_library(ACTIVE, budget=25)
        arms = evaluate_all_trigger_arms(TriggerInputs(1., 1., partial, True))
        for k in range(2, 7):
            self.assertFalse(arms[f"G{k}"].activate)
            self.assertEqual(arms[f"G{k}"].reason, "SEARCH_UNRESOLVED")

    def test_seeded_differential_sweep(self):
        compared = feasible = 0
        for index, scene in enumerate(random_scenes()):
            report = compare_backward_vs_forward(scene, dt=.02)
            with self.subTest(index=index, scene=scene):
                report.assert_no_false_safe()
                self.assertEqual(report.compared, 97)
                self.assertEqual(report.false_unsafe, ())
            compared += report.compared
            feasible += report.backward_feasible
        self.assertEqual(compared, 19400)
        self.assertGreater(feasible, 2000)
        self.assertLess(feasible, compared - 2000)


def fixture(now, wait, *, base=.125, **kwargs):
    """A fixed grid with one now-only block and three identical waiting pools."""
    grid = tuple(dict.fromkeys(q for q, _ in now.values()))
    return NestedPolicyLibrary(grid, {0.: now, .25: wait, .5: wait, 1.: wait},
                               base, **kwargs)


class FrontierTests(unittest.TestCase):
    def test_base_continuation_cannot_extend_an_intervention_deadline(self):
        # The emergency override starts at 0.3 s. At 0.5 and 1 s no
        # preventive command can diverge from B0 before the override.
        scene = SceneGeometry(KinematicEnvelope(), CorridorObstacle(100, 102, -.25, .25))
        lib = build_nested_delay_library(scene)
        self.assertEqual(lib.latest_feasible_delay, .25)
        self.assertEqual(set(lib.pools[.5]), {BASE})
        self.assertGreater(len(lib.pools[.25]), 1)
        self.assertTrue(evaluate_trigger("G3", TriggerInputs(2., .2, lib, True)).activate)

    def test_nesting_and_proposition_one(self):
        for forward in (False, True):
            lib = build_nested_delay_library(ACTIVE, forward=forward)
            self.assertTrue(lib.complete)
            now = lib.pools[0.]
            self.assertTrue(all(0. <= score <= 1. for _, score in now.values()))
            self.assertTrue(any(row.delay_s == 1. and row.policy_id in now
                                for row in lib.evaluations))
            # Midpoint quadrature over all score breakpoints integrates
            # the step functions exactly, including ties and zero utilities.
            edges = np.unique([0., 1., *(score for _, score in now.values())])
            z = .5 * (edges[1:] + edges[:-1])
            for earlier, d in zip(DELAYS, DELAYS[1:]):
                wait = lib.pools[d]
                self.assertLessEqual(wait.items(), lib.pools[earlier].items())
                self.assertTrue(all(now[k] is wait[k] for k in wait))
                self.assertTrue(all(k == BASE or float(k.split("@")[1]) >= d for k in wait))
                loss, a, b = lib.frontier(d, z)
                expected = max(u for _, u in now.values()) - max(u for _, u in wait.values())
                self.assertAlmostEqual(loss, expected)
                self.assertTrue(np.all(a >= b))
                self.assertAlmostEqual(loss, np.dot(np.diff(edges), (a > 0) & (b == 0)))
                direct = boundary.delay_frontier(lib.contracts, now, wait, z)
                self.assertEqual(direct[0], loss)
                np.testing.assert_array_equal(direct[1:], (a, b))
            self.assertGreater(lib.frontier(.5)[0], 0.)
            self.assertEqual(lib.frontier(0.)[0], 0.)
            with self.assertRaises(TypeError):
                now["new"] = (BASE, 1.)

    def test_mismatched_scores_or_non_nested_ids_rejected(self):
        now = {"a": ("a", .75), "b": ("b", .25)}
        for later in ({"a": ("a", .5)}, {"x": ("a", .75)}, {}):
            with self.assertRaises(ValueError):
                fixture(now, later)
        # Both waiting pools are subsets of now, but not of one another.
        with self.assertRaises(ValueError):
            NestedPolicyLibrary(("a", "b"), {0.: now, .25: {"a": now["a"]},
                                              .5: {"b": now["b"]}}, .125)

    def test_counterexample_redundant_options(self):
        best = {"best": ("keep", .875)}
        now = {**best, **{str(i): (str(i), .25) for i in range(9)}}
        lib = fixture(now, best, latest_feasible_delay=1.)
        arms = evaluate_all_trigger_arms(TriggerInputs(3., .8, lib, True))
        self.assertEqual(arms["G2"].raw_shrinkage, .9)
        self.assertTrue(arms["G2"].activate)
        self.assertFalse(arms["G3"].activate)
        self.assertTrue(arms["G4"].activate)
        for arm in ("G5", "G6"):
            self.assertEqual(arms[arm].vop_d, 0.)
            self.assertFalse(arms[arm].activate)

    def test_counterexample_last_valuable_option(self):
        backups = {str(i): (str(i), .25) for i in range(10)}
        lib = fixture({**backups, "last": ("0", .875)}, backups)
        loss, a, b = lib.frontier(.5)
        self.assertEqual((a[0], b[0], loss), (1., 1., .625))
        arms = evaluate_all_trigger_arms(TriggerInputs(3., .8, lib, True))
        self.assertEqual(arms["G2"].raw_shrinkage, 0.)
        self.assertFalse(arms["G2"].activate)
        self.assertFalse(arms["G4"].activate)
        for arm in ("G5", "G6"):
            self.assertEqual(arms[arm].vop_d, .625)
            self.assertTrue(arms[arm].activate)

    def test_matched_comparators_and_threshold_conventions(self):
        lib = fixture({"x": ("a", .875), "y": ("b", .25)}, {"y": ("b", .25)},
                      latest_feasible_delay=.25)
        x = TriggerInputs(2., .5, lib, True)
        thresholds = TriggerThresholds(gamma_shrink=.5, gamma_g4=.25)
        sweep = evaluate_trigger_sweep(x, thresholds)
        self.assertEqual(tuple(sweep), DELAYS[1:])
        for d, arms in sweep.items():
            self.assertEqual(list(arms), [f"G{k}" for k in range(7)])
            self.assertEqual([a.score for a in arms.values()], [2., .5, .5, .25, .25, .625, .625])
            for arm, decision in arms.items():
                self.assertEqual(decision, evaluate_trigger(arm, x, thresholds, d))
                self.assertTrue(decision.activate)
                self.assertEqual(decision.delay_s, d)
        high = TriggerThresholds(gamma_ttc=1.9, gamma_threat=.6, gamma_shrink=.6,
                                 gamma_deadline=.1, gamma_g4=.3, gamma_d=.625)
        self.assertFalse(any(a.activate for a in evaluate_all_trigger_arms(x, high).values()))
        self.assertFalse(evaluate_trigger("G3", replace(x, nested_library=replace(
            lib, latest_feasible_delay=None))).activate)

    def test_weighting_precedes_maximization_and_preserves_support(self):
        lib = fixture({"x": ("a", 1.), "b": ("b", .25)}, {"b": ("b", .25)},
                      base=.25, benign_utilities={"x": .25, "b": 1.}, base_benign=1.)
        x = TriggerInputs(3., .25, lib, True)
        low = evaluate_all_trigger_arms(x)
        high = evaluate_all_trigger_arms(replace(x, threat_score=.75))
        self.assertEqual(low["G5"], high["G5"])
        self.assertEqual(low["G5"].vop_d, .75)
        self.assertEqual(low["G6"].vop_d, 0.)
        self.assertFalse(low["G6"].activate)
        self.assertEqual(high["G6"].vop_d, .375)
        self.assertEqual(high["G6"].vop_b0, .375)
        self.assertTrue(high["G6"].activate)
        self.assertEqual(low["G6"].raw_shrinkage, high["G6"].raw_shrinkage)
        # On a physical library the prior never changes feasibility.
        actual = build_nested_delay_library(ACTIVE)
        plain = TriggerInputs(3., 0., actual, True)
        self.assertTrue(evaluate_trigger("G5", plain).activate)
        self.assertFalse(evaluate_trigger("G6", plain).activate)
        self.assertTrue(evaluate_trigger("G6", replace(plain, threat_score=.8)).activate)

    def test_robustness_guard_and_base_gain_are_all_strict(self):
        lib = fixture({"x": ("a", .875), "y": ("b", .375)}, {"y": ("b", .375)})
        x = TriggerInputs(1., 1., lib, True, utility_error_eps=.125, j0_lo=.75, jd_hi=.5)
        g = TriggerThresholds(delta=.125)
        self.assertTrue(evaluate_trigger("G6", x, g).activate)
        for change, reason in ((dict(guard_active=False), "guard_inactive"),
                               (dict(utility_error_eps=.25), "utility_error_bound"),
                               (dict(j0_lo=.625), "confidence_bounds")):
            case = replace(x, **change)
            decision = evaluate_trigger("G6", case, g)
            self.assertFalse(decision.activate)
            self.assertEqual(decision.reason, reason)
            self.assertTrue(evaluate_trigger("G5", case, g).activate)
        self.assertFalse(evaluate_trigger("G6", x, replace(g, gamma_b=.75)).activate)
        self.assertFalse(evaluate_trigger("G6", x, replace(g, gamma_d=.5)).activate)
        with self.assertRaises(ValueError):
            replace(x, j0_lo=None)
        with self.assertRaises(ValueError):
            replace(x, threat_score=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_trigger("G6", x, delay_s=.3)
        with self.assertRaises(ValueError):
            evaluate_trigger("G7", x)

    def test_decimal_ties_do_not_activate_strict_gain_thresholds(self):
        wait = {"wait": ("b", .85)}
        lib = fixture({"now": ("a", .90), **wait}, wait)
        x = TriggerInputs(1., 1., lib, True)
        self.assertGreater(.90 - .85, .05)
        for arm in ("G5", "G6"):
            decision = evaluate_trigger(arm, x)
            self.assertEqual(decision.vop_d, .90 - .85)
            self.assertFalse(decision.activate)
            self.assertTrue(evaluate_trigger(arm, x, TriggerThresholds(gamma_d=.05-2e-12)).activate)
        lower = TriggerThresholds(gamma_d=.04)
        tied_base = replace(x, nested_library=replace(lib, base_utility=.85))
        self.assertEqual(evaluate_trigger("G6", tied_base, lower).reason, "insufficient_base_gain")
        tied_error = replace(x, utility_error_eps=.025)
        self.assertEqual(evaluate_trigger("G6", tied_error, lower).reason, "utility_error_bound")

    def test_preemption_floating_point_tie_and_benign_occluder_collision(self):
        # Exact preemption tie: quantized reveal 0.20 + sigma 0.1 + rho 0.3 == 0.5 + 0.1 == 0.6.
        # Cancelling sigma must preempt the 0.5 s delayed lateral policies in both verifiers.
        tied = SceneGeometry(KinematicEnvelope(v0=20., sigma=.1),
                             CorridorObstacle(42., 44., -2., -.8, .195))
        compare_backward_vs_forward(tied).assert_exact_parity()
        lib = build_nested_delay_library(tied)
        self.assertEqual(lib.latest_feasible_delay, .25)
        delayed = [row for row in lib.evaluations if row.delay_s == .5 and row.status == SAFE]
        self.assertEqual(delayed, [])
        g6 = evaluate_trigger("G6", TriggerInputs(1., 1., lib, True), delay_s=.5)
        self.assertTrue(g6.activate)
        self.assertGreater(g6.vop_d, .7)
        # Solid occluder collision in the benign twin must receive zero benign utility.
        # Ego half-width + margin = 1.0 m: y_lo=1.15 clears y=0 and y=-0.4, but y=+0.4 hits by 0.25 m.
        occ = SceneGeometry(KinematicEnvelope(v0=13., y0=0.),
                            CorridorObstacle(35., 37., 1.2, 2.0, 1.0),
                            occluder=OccluderBox(15., 20., 1.15, 2.0))
        compare_backward_vs_forward(occ).assert_exact_parity()
        for verify in VERIFIERS:
            rows = {r.policy_id: r for r in verify(occ, GRID, (0.,))}
            self.assertEqual(rows["dv0.5/y0.4/early@0.0"].benign_utility, 0.)
            self.assertGreater(rows["base"].benign_utility, 0.)
            self.assertGreater(rows["dv0.5/y-0.4/early@0.0"].benign_utility, 0.)


if __name__ == "__main__":
    unittest.main()
