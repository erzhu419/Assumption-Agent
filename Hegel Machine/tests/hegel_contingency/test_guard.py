from dataclasses import replace
from math import inf, nan
import unittest

import numpy as np

from hegel_contingency.contracts import Command
from hegel_contingency.guard import (
    ManeuverPhase, RecoveryStateMachine, RegularizedKnowledgeGuard, SupportRegion,
    SupportSample, fit_regularized_support,
)


CATEGORY = ("front+rear", "dart")


class FitTests(unittest.TestCase):
    def test_distinct_observations_from_one_root_are_averaged(self):
        samples = [SupportSample(root, CATEGORY, "mode", (x,))
                   for root, x in [("a", 0.), ("a", 2.), ("b", 5.)]]
        region, = fit_regularized_support(samples, training_roots={"a", "b"})
        self.assertEqual(region.independent_roots, 2)
        self.assertEqual(region.center, (3.,))
        self.assertAlmostEqual(region.covariance[0][0], 8. + 1e-6)
        with self.assertRaises(ValueError):
            fit_regularized_support(samples, training_roots="ab")

    def test_13d_sparse_cells_pool_within_regions_only(self):
        axis = np.arange(13, dtype=float)
        a = SupportSample("a", CATEGORY, "left", tuple(-axis))
        b = SupportSample("b", CATEGORY, "left", tuple(axis))
        c = SupportSample("c", CATEGORY, "right", tuple(1000. - 2 * axis))
        d = SupportSample("d", CATEGORY, "right", tuple(1000. + 2 * axis))
        roots = {"a", "b", "c", "d"}
        # Extra ticks from one root cannot buy a full covariance or move its center.
        regions = fit_regularized_support([a] * 50 + [b, c, d], training_roots=roots,
                                          shrinkage=0., epsilon=.001)
        self.assertEqual(regions, fit_regularized_support(
            [d, c, b, a], training_roots=roots, shrinkage=0., epsilon=.001))
        self.assertEqual(tuple(r.region_id for r in regions), ("left", "right"))
        for r in regions:
            self.assertEqual((r.independent_roots, r.shrinkage), (2, 1.))
            np.testing.assert_allclose(r.covariance, np.diag(5 * axis ** 2 + .001))
            w = np.array(r.whitener)
            np.testing.assert_allclose(w.T @ w, np.linalg.inv(r.covariance))
        guard = RegularizedKnowledgeGuard(tuple(map(str, range(13))), regions)
        self.assertEqual(guard.assess(CATEGORY, dict.fromkeys(guard.dimensions, 500.))[0], "OUT")

    def test_13d_rank_one_at_default_threshold(self):
        x = np.arange(26)[:, None] * np.arange(13)[None, :] / 100.
        samples = [SupportSample(str(i), CATEGORY, "mode", tuple(row))
                   for i, row in enumerate(x)]
        roots = {s.root_id for s in samples}
        region, = fit_regularized_support(samples, training_roots=roots, shrinkage=.25)
        self.assertEqual((region.independent_roots, region.shrinkage), (26, .25))
        local = np.cov(x, rowvar=False)
        cov = .75 * local + .25 * np.diag(local.diagonal()) + 1e-6 * np.eye(13)
        np.testing.assert_allclose(region.covariance, cov)
        w = np.array(region.whitener)
        self.assertTrue(np.isfinite(w).all())
        np.testing.assert_allclose(w.T @ w, np.linalg.inv(cov), atol=1e-10)

        pair, = fit_regularized_support(samples[:2], training_roots=roots,
                                         min_independent_roots=2, shrinkage=0.)
        self.assertEqual(pair.shrinkage, 0.)
        self.assertTrue(np.linalg.eigvalsh(pair.covariance).min() > 0)
        self.assertTrue(np.isfinite(pair.whitener).all())

    def test_training_allowlist_and_invalid_fits(self):
        row = SupportSample("train", CATEGORY, "mode", (1.,))
        for bad in (replace(row, root_id="held-out"), replace(row, point=(nan,)),
                    replace(row, point=(1., 2.)), replace(row, category=("front",))):
            with self.assertRaises(ValueError):
                fit_regularized_support([row, bad], training_roots={"train"})
        for options in (dict(shrinkage=1.1), dict(epsilon=0.), dict(min_independent_roots=1)):
            with self.assertRaises(ValueError):
                fit_regularized_support([row], training_roots={"train"}, **options)
        region, = fit_regularized_support([row], training_roots={"train"})
        self.assertEqual(region.covariance, ((1e-6,),))
        with self.assertRaises(ValueError):
            replace(region, covariance=((-1.,),))


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        a = SupportRegion(CATEGORY, (0.,), "a", 2, .2, ((1.,),))
        b = replace(a, center=(4.,), region_id="b")
        self.guard = RegularizedKnowledgeGuard(("x",), (a, b))

    def test_hysteresis_is_local_to_one_region(self):
        assess = self.guard.assess
        self.assertEqual(assess(CATEGORY, dict(x=.7)), ("ACTIVE", "a", .7))
        self.assertEqual(assess(CATEGORY, dict(x=.8)), ("GRAY", None, .8))
        self.assertEqual(assess(CATEGORY, dict(x=.9), "a"), ("ACTIVE", "a", .9))
        self.assertEqual(assess(CATEGORY, dict(x=1.), "a"), ("GRAY", None, 1.))
        self.assertEqual(assess(CATEGORY, dict(x=2.), "a"), ("OUT", None, 2.))
        self.assertEqual(assess(CATEGORY, dict(x=4.8), "a")[0], "GRAY")
        self.assertEqual(assess(CATEGORY, dict(x=4.8), "b")[0], "ACTIVE")
        self.assertEqual(assess(CATEGORY, dict(x=4.), "a"), ("ACTIVE", "b", 0.))

    def test_incompatible_or_missing_evidence(self):
        out = "OUT", None, inf
        self.assertEqual(self.guard.assess(("front", "dart"), dict(x=0.), "a"), out)
        for point in ({}, dict(x=None), dict(x=False), dict(x=inf), dict(x=nan)):
            self.assertEqual(self.guard.assess(CATEGORY, point, "a"), out)
        with self.assertRaises(ValueError):
            replace(self.guard, enter=.95)
        with self.assertRaises(ValueError):
            replace(self.guard, regions=self.guard.regions * 2)


class RecoveryTests(unittest.TestCase):
    def test_activation_and_completion(self):
        machine = RecoveryStateMachine(recovery_ticks=1)
        self.assertEqual(machine.step("GRAY", True, start=True), ManeuverPhase.BASE)
        self.assertEqual(machine.step("ACTIVE", True), ManeuverPhase.BASE)
        self.assertEqual(machine.step("ACTIVE", True, start=True), ManeuverPhase.PREPARING)
        self.assertEqual(machine.step("ACTIVE", True, commit=True), ManeuverPhase.COMMITTED)
        self.assertEqual(machine.step("ACTIVE", True, complete=True), ManeuverPhase.RECOVERING)
        self.assertEqual(machine.step("ACTIVE", True), ManeuverPhase.BASE)
        with self.assertRaises(ValueError):
            RecoveryStateMachine(recovery_ticks=0)

    def test_loss_of_support_ramps_from_last_applied(self):
        base = Command(0., 0., 0.)
        for committed in (False, True):
            for lost in ("GRAY", "OUT", "BYPASSED"):
                machine = RecoveryStateMachine(recovery_ticks=3)
                machine.step("ACTIVE", True, start=True)
                machine.step("ACTIVE", True, commit=committed)
                applied = replace(base, steer=1.)
                for state, expected in ((lost, .75), ("ACTIVE", .5), ("OUT", .25)):
                    self.assertEqual(machine.next_recovery_steer(state, applied, base), expected)
                    phase = machine.step(state, True, start=True, commit=True)
                    self.assertEqual(phase, ManeuverPhase.RECOVERING)
                    steer = machine.recovery_steer(applied, base)
                    self.assertEqual(steer, expected)
                    applied = replace(applied, steer=steer)
                self.assertIsNone(machine.next_recovery_steer("OUT", applied, base))
                self.assertEqual(machine.step("OUT", True), ManeuverPhase.BASE)

    def test_veto_preview_on_fallback_reentry_and_in_progress(self):
        machine = RecoveryStateMachine()
        base = Command(0., -.023, 0.)
        applied = Command(0., .235, 0.)
        machine.step("ACTIVE", False, start=True)
        for _ in range(3):
            ramp = machine.next_recovery_steer("OUT", applied, base)
            self.assertAlmostEqual(ramp, .1705)
            self.assertEqual(machine.step("OUT", physical_safe=ramp <= 0.),
                             ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertEqual(machine.step("OUT", True), ManeuverPhase.RECOVERING)
        self.assertEqual(machine.recovery_steer(applied, base), ramp)
        next_ramp = machine.next_recovery_steer("OUT", replace(applied, steer=ramp), base)
        self.assertAlmostEqual(next_ramp, .106)
        self.assertEqual(machine.step("OUT", physical_safe=next_ramp <= 0.),
                         ManeuverPhase.PHYSICAL_FALLBACK)

    def test_unsafe_preempts_every_phase_even_inside_support(self):
        for initial in ManeuverPhase:
            machine = RecoveryStateMachine()
            machine.phase = initial
            self.assertEqual(machine.step("ACTIVE", False, start=True, commit=True),
                             ManeuverPhase.PHYSICAL_FALLBACK)
            self.assertEqual(machine.step("OUT", False), ManeuverPhase.PHYSICAL_FALLBACK)
            with self.assertRaises(ValueError):
                machine.recovery_steer(Command(0, 1, 0), Command(0, 0, 0))
            self.assertEqual(machine.step("ACTIVE", True), ManeuverPhase.RECOVERING)
