"""Causal STOP clocks, leaf authority and mixed-horizon revision verification."""
from dataclasses import asdict, replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.track_s import TrackSConfig, TrackSObservation


class TestYieldBank(unittest.TestCase):
    def setUp(self):
        ego = lattice.KinematicEnvelope(v0=13.643, a0=-.614, rho=.3, sigma=.1, max_decel=6.,
                                        lane_verifier_version="actual_v1")
        rear = lattice.RearFollowerState(45., 11., 5., 1., 1.5)
        self.scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(29.5, 30.5, -.4, .4, t_onset=1.1), rear)
        self.prep = arms._Preparation(lattice.GRID[15], 1_000_000_000, 14.6, .25, 0.,
                                      braking_ns=1_300_000_000, override_s=1.6)
        self.straight = lattice.GRID[22]

    def bank(self, scene=None, prep=None, elapsed=1., targets=None, **kwargs):
        options = dict(leaf_path="11", prior=.8, conditional_recovery=True, side_clear_fn=lambda _: True,
                       allow_yield_bank=True)
        options.update(kwargs)
        return rv.evaluate_owned_revision_bank(scene or self.scene, prep or self.prep, elapsed,
                                               (self.straight,) if targets is None else targets, **options)

    def test_explicit_opt_in_and_default_seals(self):
        factory = arms.UnifiedContingencyExecutor.from_reset_config
        seal = PolicySeal("S", "a" * 40, tuple((key, "1" * 64) for key in PARTS))
        for revision in (False, True):
            for handoff in (False, True):
                cfg = dict(arm="HEGEL_TREE", enable_owned_revision=revision, enable_protective_handoff=handoff)
                default = factory(cfg)
                disabled = factory(dict(cfg, revision_yield_bank=False))
                self.assertNotIn("revision_yield_bank", disabled.settings)
                self.assertEqual(default.settings_digest, disabled.settings_digest)
                self.assertEqual(default.bind_policy_seal(seal), disabled.bind_policy_seal(seal))
                if revision:
                    enabled = factory(cfg, revision_yield_bank=True)
                    self.assertEqual(enabled.settings, dict(default.settings, revision_yield_bank=True))
                    self.assertNotEqual(default.bind_policy_seal(seal), enabled.bind_policy_seal(seal))
                else:
                    with self.assertRaisesRegex(ValueError, "requires enable_owned_revision=True"):
                        factory(dict(cfg, revision_yield_bank=True))
        for bad in (1, 0, None, "true"):
            with self.assertRaisesRegex(ValueError, "revision_yield_bank"):
                factory(dict(revision_yield_bank=bad, enable_owned_revision=True))
            with self.assertRaisesRegex(ValueError, "allow_yield_bank"):
                self.bank(allow_yield_bank=bad)

    def test_yield_bank_requires_tree_authority_even_on_direct_reset(self):
        for arm in ("B0", "B0_emg", "B5", "G6"):
            options = dict(arm=arm, enable_owned_revision=True, revision_yield_bank=True)
            error = "revision_yield_bank is only supported on HEGEL_TREE"
            with self.subTest(arm=arm):
                with self.assertRaisesRegex(ValueError, error):
                    arms.UnifiedContingencyExecutor(**options)
                with self.assertRaisesRegex(ValueError, error):
                    arms.UnifiedContingencyExecutor.from_reset_config(options)

    def test_only_complete_causal_failure_unlocks_yield(self):
        standard = self.bank(allow_yield_bank=False)
        self.assertTrue(standard.complete)
        self.assertIsNone(standard.best_eval)
        self.assertEqual([r.reason for r in (standard.keep_eval, *standard.evaluations)], ["front"] * 4)
        decision = self.bank()
        self.assertEqual(decision.keep_eval, standard.keep_eval)
        self.assertEqual(decision.evaluations[:3], standard.evaluations)
        self.assertTrue(decision.activate)
        self.assertEqual([(r.target.delta_v, r.delay_s) for r in decision.evaluations[3:]],
                         [(v, d) for v in (4., 5., 5.5, 6., 6.5) for d in (0., .25, .5)])
        for gap, keep_ok in ((37., False), (42., True)):
            scene = replace(self.scene, obstacle=replace(self.scene.obstacle, s_lo=gap, s_hi=gap+1.))
            # Losing on revision cost cannot authorize the larger bank.
            result = self.bank(scene, revision_cost=1.)
            self.assertFalse(result.activate)
            self.assertEqual(result.j_keep is not None, keep_ok)
            self.assertIsNotNone(result.best_eval)
            self.assertEqual(result, self.bank(scene, allow_yield_bank=False, revision_cost=1.))
        missing = self.bank(targets=[self.straight, lattice.GRID[24]], side_clear_fn=lambda _: None)
        self.assertFalse(missing.complete or missing.activate)
        self.assertTrue(all(r.target.delta_v <= 3. for r in missing.evaluations))
        self.assertEqual(self.bank(targets=[lattice.GRID[21]]),
                         self.bank(targets=[lattice.GRID[21]], allow_yield_bank=False))

    def test_stronger_firm_full_preserves_direction_and_dropped_lateral_constraints(self):
        for index in (15, 17):
            prep = replace(self.prep, contract=lattice.GRID[index])
            targets = (lattice.GRID[24], self.straight, lattice.GRID[20], self.straight)
            self.assertTrue(rv.is_yield_authority(prep.contract, self.straight))
            result = self.bank(prep=prep, targets=iter(targets))
            self.assertTrue(result.activate)
            signs = [0., .4] if prep.contract.lateral else [0., -.4, .4]
            self.assertEqual([r.target.lateral for r in result.evaluations
                              if r.target.delta_v == 4. and not r.delay_s], signs)
            dropped = self.bank(prep=replace(prep, lateral_dropped=True), targets=targets)
            self.assertEqual({r.target.lateral for r in dropped.evaluations}, {0.})
            self.assertFalse(self.bank(prep=replace(prep, lateral_dropped=True),
                                       targets=[lattice.GRID[24]]).evaluations)

    def test_firm_full_at_the_braking_ceiling_cannot_unlock_yield(self):
        targets = (lattice.GRID[24], self.straight, lattice.GRID[20])
        for index in (21, 23):
            prep = replace(self.prep, contract=lattice.GRID[index])
            self.assertEqual(prep.contract.delta_v, 3.)
            self.assertFalse(any(rv.is_yield_authority(prep.contract, q) for q in targets))
            result = self.bank(prep=prep, targets=targets)
            self.assertEqual(result.keep_eval.reason, "front")
            self.assertFalse(result.activate)
            self.assertEqual(result, self.bank(prep=prep, targets=targets, allow_yield_bank=False))

    def test_wait_preemption_budget_and_cost_still_apply(self):
        scene = replace(self.scene, obstacle=replace(self.scene.obstacle, s_lo=33., s_hi=34.))
        decision = self.bank(scene)
        self.assertTrue(decision.activate)
        self.assertGreater(decision.j_wait_050, 0.)
        self.assertGreater(decision.j_wait_025, decision.j_wait_050)
        self.assertFalse(self.bank(scene, revision_cost=decision.vop_rev).activate)
        early = self.bank(scene, prep=replace(self.prep, override_s=1.25))
        self.assertTrue(early.complete)
        self.assertEqual(early.j_wait, 0.)
        for row in early.evaluations:
            self.assertEqual(row.preempted, row.delay_s > 0.)
            if row.preempted:
                self.assertIsNone(row.overlay)
                self.assertEqual(row.switch_s, early.keep_eval.switch_s)
        late = self.bank(elapsed=1.9)
        self.assertEqual([(r.target.delta_v, r.delay_s) for r in late.evaluations if r.target.delta_v >= 5.5],
                         [(5.5, 0.)])
        # The relative 2.5 s cap can bind before the absolute 3.5 s cap.
        prep = replace(self.prep, contract=lattice.GRID[4])
        rows = self.bank(prep=prep, elapsed=.1).evaluations
        self.assertEqual([r.delay_s for r in rows if r.target.delta_v == 6.], [0., .25])

    def test_yield_duration_respects_both_deceleration_caps_and_jerk(self):
        # Adding 6 m/s makes the 90% cap binding at 6 m/s² and the absolute
        # 5.5 m/s² cap binding at 7 m/s². Smaller increments are jerk-limited.
        prep = replace(self.prep, contract=lattice.GRID[4])
        for brake, expected in ((6., 2.10), (7., 2.05)):
            scene = replace(self.scene, ego=replace(self.scene.ego, sigma=0., a0=0., max_decel=brake),
                            obstacle=replace(self.scene.obstacle, s_lo=28., s_hi=29.))
            decision = self.bank(scene, prep)
            immediate = {r.target.delta_v: r.overlay for r in decision.evaluations if not r.delay_s}
            self.assertEqual(immediate[6.5].duration_s, expected)
            self.assertEqual(immediate[5.5].duration_s, 1.8)
            for r in decision.evaluations:
                if r.overlay is not None:
                    self.assertLessEqual(r.overlay.horizon_s, 3.5)
                    p = rv.combined_profile(scene, prep, 1., r.overlay)
                    self.assertLessEqual(p.T, 2.5)
                    self.assertTrue(rv.combined_profile_extrema(p).ok(scene.ego))

    def test_extended_suffix_matches_decision_and_ongoing_checks(self):
        result = self.bank()
        overlay = result.overlay
        self.assertEqual((overlay.target_contract_id, overlay.leaf_path), ("dv6.5/y0/yield", "11"))
        self.assertEqual((overlay.start_ns, overlay.duration_s, overlay.horizon_s), (2_100_000_000, 1.7, 2.8))
        prep = replace(self.prep, revision=overlay, handback_s=overlay.handback_s)
        p = rv.combined_profile(self.scene, prep, 1.)
        self.assertAlmostEqual(p.T, 1.8)
        self.assertEqual(p.anchor_T, 1.5)
        self.assertIn(1.5, p.knots)
        self.assertTrue(rv.combined_profile_extrema(p).ok(self.scene.ego))
        self.assertAlmostEqual(prep.handback_s, 1. + 1.5 + p.v(1.5)/6.)
        self.assertGreater(prep.handback_s, 3.5)
        self.assertIs(rv.revised_front_contact(self.scene, prep, 1., conditional_recovery=True), False)
        self.assertTrue(rv.revised_lane_ok(self.scene, prep, 1., conditional_recovery=True))
        row = result.best_eval
        self.assertEqual(rv.revised_rear_gap(self.scene, prep, 1., conditional_recovery=True, with_margin=True),
                         (row.rear_gap, row.rear_margin))
        for bad in (0., -1., math.nan, math.inf, 3.50001):
            with self.assertRaisesRegex(ValueError, "revision horizon"):
                rv.combined_profile(self.scene, prep, 1., replace(overlay, horizon_s=bad))
        for bad in (-.01, math.nan, math.inf, -math.inf):
            invalid = replace(prep, revision=replace(overlay, override_s=bad))
            with self.assertRaisesRegex(ValueError, "revision override"):
                rv.revised_front_contact(self.scene, invalid, 1.)

    def test_stationary_van_yield_rejects_unsafe_terminal_and_internal_anchor_cutoffs(self):
        # P0-06. At 22.5 m bumper gap the van's near face is 24.9 m
        # from the ego centre. Only the straight FIRM/FULL leaf is authorized.
        scene = lattice.SceneGeometry(
            replace(self.scene.ego, sigma=0., length=4.8, width=2., y_min=-1.75, y_max=1.75),
            lattice.CorridorObstacle(31.4, 32.2, 3.8, 4.6, v_y=-1.5),
            occluder=lattice.OccluderBox(24.9, 30.4, 2.2, 4.2))
        decision = self.bank(scene, replace(self.prep, a0=-.8))
        self.assertFalse(decision.activate)
        self.assertIsNone(decision.overlay)
        self.assertEqual([(r.target.delta_v, r.reason) for r in decision.evaluations
                          if r.target.delta_v >= 5.5 and not r.delay_s],
                         [(5.5, "dynamics"), (6., "dynamics"), (6.5, "dynamics")])

        prep = replace(self.prep, a0=.251)
        decision = self.bank(scene, prep)
        self.assertTrue(decision.activate)
        row = next(r for r in decision.evaluations if r.target.delta_v == 6. and not r.delay_s)
        self.assertEqual(row.overlay.duration_s, 1.6)
        p = rv.combined_profile(scene, prep, 1., row.overlay)
        self.assertEqual(p.a_anchor, .251)
        self.assertAlmostEqual(abs(p.a_anchor) / .05, 5.02)
        self.assertTrue(rv.combined_profile_extrema(p).ok(scene.ego))

    def test_only_verified_stop_overlays_have_a_deadline(self):
        far = replace(self.scene, obstacle=replace(self.scene.obstacle, s_lo=42., s_hi=43.))
        standard = self.bank(far, allow_yield_bank=False)
        self.assertIsNotNone(standard.best_eval)
        for row in standard.evaluations:
            if row.overlay is not None:
                self.assertEqual(row.overlay.override_s, 1. + row.switch_s)

        scene = replace(self.scene, rear=replace(self.scene.rear, gap0=26., v_f=13.,
                                                evidence_delay_fn="candidate_evidence"),
                        obstacle=replace(self.scene.obstacle, y_lo=3., y_hi=4., t_onset=0.))
        rolling = self.bank(scene, replace(self.prep, override_s=None)).overlay
        self.assertEqual(rolling.continuation_mode, "YIELD_RELEASE")
        self.assertIsNone(rolling.override_s)

    def test_revision_deadline_can_only_shorten_a_hidden_response(self):
        scene = replace(self.scene, occluder=lattice.OccluderBox(15., 20., 3., 5.))
        overlay = self.bank(scene).overlay
        # A faster reveal takes priority over the revision deadline. The
        # original preparation's even earlier .35 s is rear-only here.
        early = replace(scene, obstacle=replace(scene.obstacle, t_onset=0.))
        for current, deadline, expected in ((early, overlay.override_s, .4), (scene, None, 1.5), (scene, 0., 0.)):
            prep = replace(self.prep, revision=replace(overlay, override_s=deadline))
            motion, _, _ = rv._owned_motion(current, prep, 1.25, True, ())
            self.assertAlmostEqual(motion.switch, expected)

    def test_revised_lane_and_rear_require_every_applicable_stop_clock(self):
        scene = replace(self.scene, occluder=lattice.OccluderBox(15., 20., 3., 5.))
        prep = replace(self.prep, revision=self.bank(scene).overlay)
        # The reveal is unchanged after 250 ms. The two absolute deadlines
        # now leave 1.25 s and .35 s respectively.
        self.assertTrue(rv.revised_lane_ok(scene, prep, 1.25, conditional_recovery=True))
        for veto in (1.25, 1.5):
            with patch.object(rv, "_lane_ok", side_effect=lambda *args: not math.isclose(args[-1], veto)):
                self.assertFalse(rv.revised_lane_ok(scene, prep, 1.25, conditional_recovery=True))
        for failed in range(3):
            rows = [(5., 3., 6., 5., -.7)] * 3
            rows[failed] = (-math.inf, -math.inf, 4., -math.inf, -.7)
            with patch.object(rv, "_rear_batch", return_value=rows) as replay:
                self.assertEqual(rv.revised_rear_gap(scene, prep, 1.25, conditional_recovery=True), -math.inf)
            motions = replay.call_args.args[-1]
            np.testing.assert_allclose([m.switch for m, _ in motions], [1.5, 1.25, .35])
            self.assertTrue(all(end == m.stop for m, end in motions))

    def test_later_original_stop_blocks_an_otherwise_feasible_revision(self):
        # P0-05. The later STOP postpones the follower's braking evidence.
        # The front position places KEEP just inside contact and dv1 just clear.
        scene = lattice.SceneGeometry(
            lattice.KinematicEnvelope(v0=8., rho=.3, lane_verifier_version="actual_v1"),
            lattice.CorridorObstacle(10.055, 11., -.4, .4),
            lattice.RearFollowerState(39., 17., 5., .6, buffer_m=1.5))
        prep = arms._Preparation(lattice.GRID[4], 0, 8., 0., 0., override_s=.7)

        def decide(owned):
            return self.bank(scene, owned, .1, (lattice.GRID[10],), conditional_recovery=False)

        traces = []
        for backend in ("c99_lattice_v1", "python_reference"):
            with lattice.use_lattice_backend(backend):
                causal = decide(replace(prep, override_s=None))
                self.assertTrue(causal.activate)
                self.assertAlmostEqual(causal.best_eval.rear_margin, .4)
                self.assertEqual(rv._rear_switches(scene, prep, .1, 0.), (.3, .6))
                decision = decide(prep)
                self.assertTrue(decision.complete)
                self.assertFalse(decision.activate)
                row = decision.evaluations[0]
                self.assertEqual((row.switch_s, row.reason), (.3, "rear"))
                self.assertAlmostEqual(row.rear_margin, -1.9474994852472407)
                revised = replace(prep, revision=causal.overlay)
                self.assertEqual(rv.revised_rear_gap(scene, revised, .1, with_margin=True),
                                 (row.rear_gap, row.rear_margin))
                traces.append(repr(asdict(decision)).encode())
        self.assertEqual(*traces)

        # Only the original STOP exceeds the available follower replay.
        exhausted = replace(prep, override_s=300.)
        decision = decide(exhausted)
        self.assertFalse(decision.complete or decision.activate)
        self.assertEqual(decision.evaluations[0].reason, "recovery_budget")
        self.assertEqual(rv.revised_rear_gap(scene, exhausted, .1), -math.inf)

    def test_command_rear_check_resumes_the_extended_suffix_after_2_5_seconds(self):
        prep = replace(self.prep, override_s=3.)
        overlay = self.bank(prep=prep).overlay
        prep = replace(prep, revision=overlay, handback_s=overlay.handback_s)
        p = rv.combined_profile(self.scene, prep, 1.)
        ego = dict(speed_mps=p.v(1.6), accel_mps2=p.a_long(1.6), yaw_rad=0., lateral_offset_m=0.,
                   speed_limit_mps=15., curvature_inv_m=0., red_light_stop_dist_m=None)
        rear = dict(kind="vehicle", gap_m=45., speed_mps=11.)
        obs = TrackSObservation.from_step(make_step(3_600_000_000, ego, [], [rear], [], [], []))
        scene = replace(self.scene, ego=replace(self.scene.ego, v0=p.v(1.6), a0=p.a_long(1.6)))
        config = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.1, rear_buffer_m=1.5,
                              follower_brake_mps2=5., follower_delay_s=.3)
        executor = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_owned_revision=True,
                                                   revision_yield_bank=True)
        command = prep.command(obs, Command(1., 0., 0.), config)
        with patch.object(arms, "_executable_rear_margins", wraps=arms._executable_rear_margins) as replay:
            self.assertTrue(executor._command_rear_check(obs, scene, prep, command))
        # After the queue and one command tick, the final 50 ms of the
        # overlay still contributes a speed drop before the terminal hold.
        causal, original, revised = replay.call_args.kwargs["suffixes"]
        # The 2.5 s revised deadline has passed, so the STOP resumes
        # immediately after the delay and the actual command tick.
        _, speeds = revised.sample(np.array([.15, .2]))
        self.assertAlmostEqual(speeds[0] - speeds[1], .3)
        _, speeds = original.sample(np.array([.15, .2, .25, .4, .45]))
        self.assertGreater(speeds[0], speeds[1])
        self.assertAlmostEqual(speeds[0] - speeds[1], p.v(1.75) - p.v(1.8))
        self.assertAlmostEqual(speeds[1], speeds[2])
        self.assertAlmostEqual(speeds[3] - speeds[4], .3)
        _, speeds = causal.sample(np.array([.4, .45, 1.5, 1.55]))
        self.assertAlmostEqual(speeds[0], speeds[1])
        self.assertAlmostEqual(speeds[2] - speeds[3], .3)

        # A faster reveal reverses clock order. The actual command must
        # still be checked with both a .40 s STOP and a later .60 s STOP.
        early = replace(scene, obstacle=replace(scene.obstacle, t_onset=0.))
        with patch.object(arms, "_executable_rear_margins", wraps=arms._executable_rear_margins) as replay:
            self.assertTrue(executor._command_rear_check(obs, early, replace(prep, override_s=3.2), command))
        causal, original, revised = replay.call_args.kwargs["suffixes"]
        _, speeds = revised.sample(np.array([.15, .2]))
        self.assertAlmostEqual(speeds[0] - speeds[1], .3)
        _, speeds = causal.sample(np.array([.4, .45]))
        self.assertAlmostEqual(speeds[0] - speeds[1], .3)
        _, speeds = original.sample(np.array([.4, .45, .6, .65]))
        self.assertAlmostEqual(speeds[0], speeds[1])
        self.assertAlmostEqual(speeds[2] - speeds[3], .3)

        # The regenerated crossing uses the same expired deadline as
        # the revision. Replay that clock once, ahead of the original.
        scene = replace(scene, occluder=lattice.OccluderBox(15., 20., 3., 5.))
        with patch.object(arms, "_executable_rear_margins", wraps=arms._executable_rear_margins) as replay:
            self.assertTrue(executor._command_rear_check(obs, scene, prep, command))
        _, hidden, _ = replay.call_args.kwargs["suffixes"]
        _, speeds = hidden.sample(np.array([.15, .2]))
        self.assertAlmostEqual(speeds[0] - speeds[1], .3)

    def test_both_stop_clocks_fail_closed_on_exhaustion(self):
        for early in (False, True):
            def exhausted(scene, prep, elapsed, motions):
                self.assertEqual(len(motions), 2)
                self.assertAlmostEqual(motions[0][0].switch, 1.5)
                self.assertAlmostEqual(motions[1][0].switch, .6)
                rows = [(5., 3., 6., 5., -.7)] * 2
                rows[int(early)] = (-math.inf, -math.inf, 4., -math.inf, -.7)
                return rows

            with patch.object(rv, "_rear_batch", side_effect=exhausted):
                decision = self.bank(targets=())
                self.assertFalse(decision.complete)
                self.assertEqual(decision.keep_eval.reason, "follower_unsettled")
                self.assertEqual(rv.revised_rear_gap(self.scene, self.prep, 1.), -math.inf)
            with patch.object(rv, "_too_long", side_effect=lambda scene, p, end: (end < 3.) == early):
                decision = self.bank()
                self.assertFalse(decision.complete or decision.activate)
                self.assertEqual(decision.keep_eval.reason, "recovery_budget")
                self.assertEqual(rv.revised_rear_gap(self.scene, self.prep, 1.), -math.inf)

    def test_mixed_horizon_bank_bitwise_backend_parity(self):
        scene = replace(self.scene, additional_rears=(replace(self.scene.rear, gap0=55., v_f=14.),))
        targets = [q for q in lattice.GRID_V3 if q.delta_v == 3. and q.duration_fraction == 1.]
        traces = []
        for backend in ("c99_lattice_v1", "python_reference"):
            with lattice.use_lattice_backend(backend):
                decision = self.bank(scene, targets=targets)
                self.assertTrue(decision.activate)
                self.assertEqual(len(decision.evaluations), 126)
                # repr preserves the round-trip float value and signed zero.
                traces.append(repr(asdict(decision)).encode())
        self.assertEqual(*traces)


class TestExtendedProfile(unittest.TestCase):
    def test_anchor_step_jerk_bounds_command_and_off_grid_feedforward(self):
        # Original admitted dv6 had a 1.7 s overlay. Polynomial jerk alone
        # missed the 20 Hz acceleration discontinuity at 2.50 s.
        overlay = rv.RevisionOverlay(1_000_000_000, 1.7, 4., 0., "dv6/y0/yield", "0", horizon_s=2.7)
        prep = arms._Preparation(lattice.GRID[15], 0, 14.608, -.8, 0., revision=overlay)
        scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=prep.v0, a0=prep.a0),
                                      lattice.CorridorObstacle(80., 81., 0., 1.))
        p = rv.combined_profile(scene, prep, 0.)
        limits = rv.combined_profile_extrema(p)
        self.assertAlmostEqual(limits.max_abs_j_long, abs(p.a_long(2.475) - p.a_long(2.525)) / .05)
        self.assertFalse(limits.ok(scene.ego))
        # Opposite sign cancels part of the step in the centred difference.
        positive = replace(p, a_anchor=.8, command_anchor=.8)
        self.assertAlmostEqual(rv.combined_profile_extrema(positive).max_abs_j_long, 16.)
        config = TrackSConfig(ego_brake_mps2=6.)

        def accel(t):
            obs = SimpleNamespace(decision_ns=round(t * 1.e9), ego=dict(speed_mps=p.v(t)))
            return arms._command_accel(prep.command(obs, Command(1., 0., 0.), config), config)

        jerk = abs(accel(2.5) - accel(2.45)) / .05
        self.assertAlmostEqual(jerk, 22.564746, places=5)
        self.assertGreaterEqual(limits.max_abs_j_long, jerk)
        # P1-01. Only the first 20 ms of this command carries the anchor.
        self.assertAlmostEqual(accel(2.48), (p.v(2.53) - p.v(2.48)) / .05)
        self.assertAlmostEqual(accel(2.48), -1.049901, places=6)

    def test_command_anchor_stops_at_original_horizon(self):
        overlay = rv.RevisionOverlay(1_000_000_000, 2., 4., 0., "dv6/y0/yield", "0", horizon_s=3.)
        prep = arms._Preparation(lattice.GRID[15], 0, 14., .8, 0., revision=overlay)
        scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=14., a0=.8),
                                      lattice.CorridorObstacle(80., 81., 0., 1.))
        p = rv.combined_profile(scene, prep, 0.)
        self.assertIn(2.5, p.knots)
        config = TrackSConfig(ego_brake_mps2=6.)
        for t in (2.45, 2.5, 2.6, 2.95, 3., 3.1):
            h = min(t, 2.5)
            self.assertAlmostEqual(p.v(t), 14. + .8*h - 2. - 4.*arms._quintic((t-1.)/2.))
            dt = .00001
            self.assertAlmostEqual((p.x(t+dt) - p.x(t-dt))/(2.*dt), p.v(t), delta=2.e-6)
            obs = SimpleNamespace(decision_ns=round(t*1.e9), ego=dict(speed_mps=p.v(t)))
            command = prep.command(obs, Command(1., 0., 0.), config)
            self.assertAlmostEqual(arms._command_accel(command, config), (p.v(t+.05) - p.v(t))/.05)
            current = replace(scene, ego=replace(scene.ego, v0=p.v(t), a0=p.a_long(t)))
            suffix = rv.combined_profile(current, prep, t)
            self.assertAlmostEqual(suffix.T, max(0., 3.-t))
            self.assertAlmostEqual(suffix.v(.2), p.v(t+.2))
            self.assertAlmostEqual(suffix.x(.2), p.x(t+.2)-p.x(t))
            self.assertAlmostEqual(suffix.a_long(.1), p.a_long(t+.1))
        self.assertAlmostEqual(p.a_long(2.5), -4.*30.*.75**2*.25**2/2.)

    def test_mixed_lane_and_rolling_rear_match_independent_clocks(self):
        ego = lattice.KinematicEnvelope(v0=15., a0=.5, lane_verifier_version="actual_v1")
        scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(80., 81., 0., 1.),
                                     lattice.RearFollowerState(30., 3., .1, .3))
        prep = arms._Preparation(lattice.GRID[15], 0, 15., .5, 0.)
        profiles = [rv.CombinedProfile(t, 17., .5, 0., -1., 1.5, 2., 0., .1, t-.1, 4., lat,
                                       anchor_T=1.5) for t, lat in ((1.5, 0.), (2.35, .9), (1.9, .15))]
        switches = np.array([1.7, 2.4, 2.1])
        expected = [rv._lane_ok(p, ego, 0., 1., s) for p, s in zip(profiles, switches)]
        self.assertEqual(expected, [True, False, True])
        self.assertEqual(rv._lane_batch(profiles, ego, 0., 1., switches).tolist(), expected)
        motions = [(rv._Motion(p, math.inf, 6.), p.T+.05) for p in profiles]
        single = [rv._rear_batch(scene, prep, 1., [item])[0] for item in motions]
        self.assertEqual(rv._rear_batch(scene, prep, 1., motions), single)
        self.assertEqual(rv._rear_batch(scene, prep, 1., motions[::-1]), single[::-1])
