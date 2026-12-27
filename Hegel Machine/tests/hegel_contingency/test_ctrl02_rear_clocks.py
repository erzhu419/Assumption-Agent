"""Executable front and rear checks on the revised hidden STOP clock."""
from dataclasses import replace
import math
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSConfig, TrackSObservation

import test_ctrl01_v42_revision_and_handoff as fixtures


class TestLaterRevisedStop(unittest.TestCase):
    def _routed(self, *, speed=13.649089, gap=21., ego_brake=8., follower_brake=3.789487):
        # The audit specifies both absolute deadlines, the new reveal and
        # follower state. Calibrate the unspecified ego speed and follower
        # braking to reproduce its two executable margins at 20 Hz.
        with TemporaryDirectory() as directory:
            cfg = fixtures._config(directory, lane_verifier_version="actual_v1", enable_owned_revision=True)
            cfg.update(ego_brake_mps2=ego_brake, ego_delay_s=.2, follower_brake_mps2=follower_brake,
                       follower_delay_s=.15, rear_buffer_m=1.5)
            executor = arms.UnifiedContingencyExecutor.from_reset_config(cfg)
        executor.enable_v42_telemetry()
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.owner_leaf = executor.tree.ownership.update("COMMITTED", "0")
        executor.preparation = arms._Preparation(lattice.GRID[4], 1_450_000_000, speed, 0., 0., override_s=1.4)

        def observation(tick, rears=()):
            obs = fixtures.TestBackendParity._observation(tick, rears, occluded=True, van_gap=gap)
            return replace(obs, ego=dict(obs.ego, speed_mps=speed))

        trace = []

        def step(obs):
            receipt = executor.evaluate(obs, Command(0., 0., 0.))
            executor.advance(receipt.u_applied)
            trace.append((receipt, executor.telemetry(causal_state=True),
                          executor.last_v42_telemetry, executor._revision_decision))
            return receipt

        for tick in range(30):
            executor._record_front(observation(tick))
        step(observation(30))
        self.assertEqual(executor.route_status, "REQUEST")
        self.assertTrue(executor.revision_applied)
        return executor, observation, step, trace

    def _front_probe(self, speed, gap, last_tick, elapsed, deadline, expected):
        executor, observation, step, trace = self._routed(speed=speed, gap=gap)
        prep = executor.preparation
        self.assertEqual(prep.revision.target_contract_id, "dv3/y0/full")
        self.assertAlmostEqual(prep.revision.override_s, deadline)
        initial = observation(30)
        scene = arms.observation_to_scene_geometry(initial, executor.config, lane_verifier_version="actual_v1")
        profile = rv.combined_profile(scene, prep, .05)

        def following(now):
            t = (now - prep.revision.start_ns) / 1.e9
            ego = dict(initial.ego, speed_mps=profile.v(t), accel_mps2=profile.a_long(t))
            van = dict(initial.visible_front_tracks[0], gap_m=gap - profile.x(t))
            return TrackSObservation.from_step(make_step(now, ego, [van], [], [], [[10., 0.]], []))

        # Follow the admitted curve through tick 52 or 53. The off-grid
        # observation arrives 90 ms after tick 53 with fresh sensor packets.
        for tick in range(31, last_tick + 1):
            obs = following(tick * 50_000_000)
            self.assertFalse(prep.stop_due(obs, executor.config))
            self.assertEqual(step(obs).arbitration_reason, "preventive_braking")
        obs = following(prep.start_ns + round(elapsed * 1.e9))
        scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version="actual_v1")
        _, _, (nominal, _, _) = rv._owned_motion(scene, prep, elapsed, True, ())
        self.assertGreater(nominal, 0.)
        command = prep.command(obs, Command(0., 0., 0.), executor.config)
        target = arms._command_accel(command, executor.config)
        fast, slow = executor._v42_delay_bounds(obs)
        margin, = executor._executable_front_margins(
            obs, scene, (target,), fast, slow, horizon=7., include_hidden=True, stop_only=True)
        self.assertAlmostEqual(margin, expected, places=6)
        receipt = step(obs)
        self.assertEqual(receipt.u_proposed, command)
        self.assertEqual(receipt.u_proposed, command)
        self.assertTrue(prep.stop_due(obs, executor.config))
        self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
        self.assertEqual(receipt.arbitration_reason, "physical_veto")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        return repr((trace, nominal, margin)).encode()

    def test_command_reaching_or_crossing_hidden_stop_reserves_braking(self):
        for case in ((11., 13.30, 52, 1.20, 1.45, -.008475), (13.649089, 21., 53, 1.29, 1.50, -.206200)):
            with self.subTest(elapsed=case[3]):
                self._parity(self._front_probe, *case)

    def _probe(self, extended=False):
        config = dict(ego_brake=6.5, follower_brake=4.) if extended else {}
        executor, observation, step, trace = self._routed(**config)
        step(observation(31))
        prep = executor.preparation
        self.assertEqual((prep.override_s, prep.revision.override_s), (1.4, 1.5))
        self.assertEqual(prep.revision.target_contract_id, "dv3/y0/early" if extended else "dv3/y0/full")
        obs = observation(32, ((58.2 if extended else 61.7, 17.),))
        second = dict(obs.visible_front_tracks[0], gap_m=19., lateral_m=5.5)
        obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, second))
        scene = arms.observation_to_scene_geometry(obs, executor.config, previous=executor.previous,
                                                   rear_mode=executor.rear_mode, lane_verifier_version="actual_v1")
        elapsed = (obs.decision_ns - prep.start_ns) / 1.e9
        self.assertEqual(elapsed, .15)
        motion, reveal, _ = rv._owned_motion(scene, prep, elapsed, True, ())
        self.assertEqual(rv._causal_switch(scene, reveal), 1.25)
        self.assertEqual(rv._rear_switches(scene, prep, elapsed, reveal), (1.25, 1.35))

        with patch.object(arms, "_executable_rear_margins", wraps=arms._executable_rear_margins) as replay:
            receipt = step(obs)
        suffixes = replay.call_args.kwargs["suffixes"]
        causal, revised = arms._monitor_rear_margins(obs, executor.config, suffixes, ())
        if extended:
            # The command and queue shift the physical stop beyond the
            # nominal curve's stop. A constant-speed tail would pass.
            x, v = suffixes[1].sample(arms._MONITOR_TICKS)
            self.assertAlmostEqual(v[-1], .301821, places=6)
            self.assertAlmostEqual(3. + v[-1] / 6.5, 3.046434, places=6)
            truncated = lattice.continuous_gap_follower_min_gap(x, v, 58.2, 17., .15 + .3, 4.)
            self.assertAlmostEqual(truncated - 1.6, .569382, places=6)
            self.assertEqual(suffixes[1].v[-1], 0.)
            self.assertAlmostEqual(causal, .059055, places=6)
            self.assertAlmostEqual(revised, -.616333, places=6)
        else:
            self.assertAlmostEqual(causal, .0212, places=4)
            self.assertAlmostEqual(revised, -.6219, places=4)
        self.assertEqual(executor.rear_margin_m, revised)
        self.assertFalse(executor.last_v42_telemetry["physical_checks"]["rear_ok"])
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        if extended:
            return repr((trace, truncated, causal, revised)).encode()

        # Verify both reference replays independently with a slower follower
        # response. Only the later revised STOP violates the rear buffer.
        delayed = replace(scene, rear=replace(scene.rear, rho_f=.45, buffer_m=1.34))
        later = replace(motion, switch=1.35)
        early, late = rv._rear_batch(delayed, prep, elapsed, [(m, m.stop) for m in (motion, later)])
        self.assertGreater(early[1], 0.)
        self.assertLess(late[1], 0.)
        self.assertEqual(rv.revised_rear_gap(delayed, prep, elapsed, conditional_recovery=True,
                                             with_margin=True), late[:2])
        # The causal and original clocks fit. Only the revised one exhausts
        # the follower replay budget, even though the hidden switch is 1.25.
        long = replace(prep, revision=replace(prep.revision, override_s=300.))
        self.assertFalse(rv._too_long(scene, motion.profile, motion.stop))
        self.assertTrue(rv._too_long(scene, motion.profile, replace(motion, switch=299.85).stop))
        self.assertEqual(rv.revised_rear_gap(scene, long, elapsed, conditional_recovery=True), -math.inf)

        return repr((trace, early, late, causal, revised)).encode()

    def _parity(self, replay, *args):
        with lattice.use_lattice_backend("python_reference"):
            expected = replay(*args)
        with lattice.use_lattice_backend("c99_lattice_v1"):
            self.assertEqual(replay(*args), expected)

    def test_revised_deadline_survives_earlier_reveal_on_both_backends(self):
        self._parity(self._probe)

    def test_revised_stop_reaches_rest_beyond_monitor_horizon(self):
        self._parity(self._probe, True)

    def _mixed_stops(self):
        cfg = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.2)
        obs = fixtures.TestBackendParity._observation(30, ((80., 10.),), occluded=True)
        obs = replace(obs, ego=dict(obs.ego, speed_mps=9.9, accel_mps2=0.))
        scene = arms.observation_to_scene_geometry(obs, cfg)
        prep = arms._Preparation(lattice.GRID[0], obs.decision_ns, 9.9, 0., 0.)
        profile = rv.combined_profile(scene, prep, 0.)
        # Physical rest at 3.000, 3.021 and 4.050 s, respectively.
        stops = [arms._rear_stop_motion(obs, cfg, [(.2, 0.)], 0., profile, switch)
                 for switch in (1.35, 1.371, 2.4)]
        with patch.object(arms, "continuous_gap_follower_min_gap",
                          wraps=lattice.continuous_gap_follower_min_gap) as follower:
            margins = arms._monitor_rear_margins(obs, cfg, stops, ())
        for call in follower.call_args_list:
            counts = call.kwargs["sample_counts"]
            self.assertEqual(counts.tolist(), [61, 62, 82])
            for speeds, n in zip(call.args[1], counts, strict=True):
                self.assertGreater(speeds[n - 2], 0.)
                self.assertEqual(speeds[n - 1], 0.)
        self.assertEqual(margins, [arms._monitor_rear_margins(obs, cfg, [m], ())[0] for m in stops])
        return repr(margins).encode()

    def test_each_stop_starts_follower_settlement_at_its_own_rest_tick(self):
        self._parity(self._mixed_stops)

    def _stop_budget(self):
        cfg = TrackSConfig(ego_brake_mps2=8., ego_delay_s=.2, follower_brake_mps2=8.,
                           follower_delay_s=.1, rear_buffer_m=1.5)
        executor = arms.UnifiedContingencyExecutor(
            "HEGEL_TREE", cfg, enable_owned_revision=True, lane_verifier_version="actual_v1",
            monitor_version="predictive_v1")
        obs = fixtures.TestBackendParity._observation(30, ((80., 10.),), occluded=True)
        scene = arms.observation_to_scene_geometry(obs, cfg, rear_mode=executor.rear_mode,
                                                   lane_verifier_version="actual_v1")
        revision = rv.RevisionOverlay(obs.decision_ns, 2.5, .5, 0., "dv1/y0/full", "", override_s=205.75)
        prep = arms._Preparation(lattice.GRID[4], obs.decision_ns, 13., 0., 0., override_s=1.4,
                                 revision=revision)
        command = prep.command(obs, Command(0., 0., 0.), cfg)
        # Nominal rest at 207.25 s and the slow replay at 207.251 s fit
        # the 207.30 s budget. Only the four throttle slots exceed it.
        self.assertTrue(executor._command_rear_check(obs, scene, prep, command))
        baseline = executor.rear_margin_m
        self.assertAlmostEqual(baseline, .4)
        for _ in range(4):
            executor.advance(Command(1., 0., 0.))
        self.assertEqual(executor._v42_delay_bounds(obs)[1], (0.,) * 4)
        self.assertFalse(executor._command_rear_check(obs, scene, prep, command))
        self.assertFalse(executor.rear_feasible)
        self.assertIsNone(executor.rear_margin_m)
        return repr((baseline, executor.rear_feasible, executor.rear_margin_m)).encode()

    def test_actual_fifo_stop_exceeds_follower_budget(self):
        self._parity(self._stop_budget)
