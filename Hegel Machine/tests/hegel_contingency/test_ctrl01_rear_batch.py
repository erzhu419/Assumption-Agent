"""Revision rows must give the same rear verdict alone and in a larger bank."""
import math
import unittest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv


def _bank(v0, rear, *targets):
    ego = lattice.KinematicEnvelope(v0=v0, rho=.2, max_decel=8., lane_verifier_version="actual_v1")
    # Only the lateral successor overlaps this distant box. Both successors
    # coast at the same speed, but the shift delays handback from 2.55 to 10.1 s.
    obstacle = lattice.CorridorObstacle(100., 101., 1.3, 2., t_clear=10.)
    scene = lattice.SceneGeometry(ego, obstacle, rear)
    prep = arms._Preparation(lattice.GRID[3], 0, v0, 0., 0., continuation_mode="YIELD_RELEASE")
    return rv.evaluate_owned_revision_bank(
        scene, prep, .05, [lattice.GRID[i] for i in targets], leaf_path="", prior=.8,
        conditional_recovery=True, side_clear_fn=lambda _: True)


def _immediate(bank, index):
    return next(row for row in bank.evaluations if row.target == lattice.GRID[index] and row.delay_s == 0.)


class RevisionRearBatchTest(unittest.TestCase):
    def test_short_handback_cannot_hide_unsettled_rolling_follower(self):
        rear = lattice.RearFollowerState(10., 0., .02, .3)
        for backend in ("python_reference", "c99_lattice_v1"):
            with self.subTest(backend=backend), lattice.use_lattice_backend(backend):
                alone = _bank(9., rear, 11)
                mixed = _bank(9., rear, 9, 11)
                row = _immediate(alone, 11)
                self.assertEqual(row, _immediate(mixed, 11))
                self.assertEqual(row.status, lattice.Feasibility.SEARCH_UNRESOLVED)
                self.assertEqual((row.reason, row.continuation_mode), ("follower_unsettled", "YIELD_RELEASE"))
                self.assertEqual(row.continuous_rear_gap, -math.inf)
                self.assertEqual(mixed.reason, "SEARCH_UNRESOLVED")
                self.assertFalse(mixed.activate)

    def test_short_handback_cannot_hide_rolling_collision(self):
        rear = lattice.RearFollowerState(23., 3., .1, .3)
        for backend in ("python_reference", "c99_lattice_v1"):
            with self.subTest(backend=backend), lattice.use_lattice_backend(backend):
                alone = _immediate(_bank(10., rear, 11), 11)
                self.assertEqual(alone.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
                self.assertEqual((alone.reason, alone.continuation_mode), ("rear", "YIELD_RELEASE"))
                self.assertAlmostEqual(alone.rear_margin, -102.52267422117384)
                for order in ((9, 11), (11, 9)):
                    mixed = _bank(10., rear, *order)
                    short = _immediate(mixed, 9)
                    self.assertLess(short.handback_s, alone.handback_s)
                    self.assertAlmostEqual(short.rear_margin, alone.rear_margin)
                    self.assertEqual(alone, _immediate(mixed, 11))

    def test_slow_follower_accelerates_past_ego_after_rolling_handback(self):
        ego = lattice.KinematicEnvelope(v0=10., rho=.2, max_decel=8., lane_verifier_version="actual_v1")
        obstacle = lattice.CorridorObstacle(17.75, 18.55, -.4, .4, t_clear=1.6)
        slow = lattice.RearFollowerState(23., 3., .1, .3)
        fast = lattice.RearFollowerState(60., 14., 5., .3)
        prep = arms._Preparation(lattice.GRID[3], 0, 10., 0., 0., continuation_mode="YIELD_RELEASE")
        for rear, others in ((slow, ()), (fast, (slow,))):
            scene = lattice.SceneGeometry(ego, obstacle, rear, additional_rears=others)
            for backend in ("python_reference", "c99_lattice_v1"):
                with self.subTest(backend=backend, rear=rear), lattice.use_lattice_backend(backend):
                    bank = rv.evaluate_owned_revision_bank(
                        scene, prep, .05, [lattice.GRID[9]], leaf_path="", prior=.8, conditional_recovery=True)
                    row = _immediate(bank, 9)
                    self.assertFalse(bank.activate)
                    self.assertEqual(row.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
                    self.assertEqual((row.reason, row.continuation_mode), ("rear", "YIELD_RELEASE"))
                    self.assertAlmostEqual(row.handback_s, 2.55)
                    self.assertGreater(row.front_margin, 0.)
                    self.assertAlmostEqual(row.continuous_rear_gap, -100.42267422117385)
                    self.assertAlmostEqual(row.rear_margin, -102.52267422117384)

    def test_rolling_follower_cruise_includes_ego_peak_above_14_mps(self):
        ego = lattice.KinematicEnvelope(v0=17., rho=.2, max_decel=8., lane_verifier_version="actual_v1")
        obstacle = lattice.CorridorObstacle(28.95, 29.75, -.4, .4, t_clear=1.6)
        scene = lattice.SceneGeometry(ego, obstacle, lattice.RearFollowerState(23., 3., .1, .3))
        prep = arms._Preparation(lattice.GRID[3], 0, 17., 0., 0., continuation_mode="YIELD_RELEASE")
        # GRID[21] ends at 14.000176 m/s. The follower can still reach 17 m/s.
        for backend in ("python_reference", "c99_lattice_v1"):
            with self.subTest(backend=backend), lattice.use_lattice_backend(backend):
                bank = rv.evaluate_owned_revision_bank(
                    scene, prep, .05, [lattice.GRID[21]], leaf_path="", prior=.8, conditional_recovery=True)
                row = _immediate(bank, 21)
                self.assertFalse(bank.activate)
                self.assertEqual(row.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
                self.assertEqual((row.reason, row.continuation_mode), ("rear", "YIELD_RELEASE"))
                self.assertGreater(row.front_margin, 0.)
                self.assertAlmostEqual(row.handback_s, 2.55)
                self.assertAlmostEqual(row.continuous_rear_gap, -20.879302677985425)
                self.assertEqual(row.rear_gap, row.continuous_rear_gap)

    def test_keep_zero_gap_has_the_same_sign_in_every_replay_group(self):
        # The first ego advance exactly equals the follower's 12.8 m/s tick,
        # so np.minimum must resolve a tie between the initial -0. and +0.
        rear = lattice.RearFollowerState(-0., 13.3, 10., 0.)
        v0 = 12.800462283950619
        for backend in ("python_reference", "c99_lattice_v1"):
            with self.subTest(backend=backend), lattice.use_lattice_backend(backend):
                for targets in ((), (9,), (11,), (9, 11)):
                    keep = _bank(v0, rear, *targets).keep_eval
                    self.assertEqual(keep.continuous_rear_gap.hex(), (0.).hex())
