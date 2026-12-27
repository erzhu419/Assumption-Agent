"""CTRL-03 regressions for unrevised tree ownership and protective releases."""
from collections import deque
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms, lattice
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase, RegularizedKnowledgeGuard, SupportRegion
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import DT, TrackSConfig, TrackSObservation

from test_ctrl01_executable_handoff import _shifted_stop
import test_ctrl01_front_sweeps as front
import test_ctrl01_v42_revision_and_handoff as fixtures
import test_ctrl02_witness as van


def _committed(prep, *, revision=True, handoff=True, config=TrackSConfig(), geometry="actual_v1"):
    executor = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version=geometry, enable_owned_revision=revision, enable_protective_handoff=handoff)
    executor.enable_v42_telemetry()
    executor.machine.phase = ManeuverPhase.COMMITTED
    executor.preparation = prep
    return executor


class TestOwnedControl(unittest.TestCase):
    def test_b5_due_stop_requires_executable_hidden_clearance(self):
        # Tick 25 of the admitted 20.5 m crossing in test_ctrl01_front_sweeps.
        prep = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.45)
        for lag in (0., .2):
            with self.subTest(lag=lag):
                obs = front._observation(front._track("occluder", 4.640625 - lag, 2.4),
                                         tick=25, speed_mps=12., accel_mps2=-1.5)
                scene = front._scene(obs)
                executor = front._executor(prep, revision=False, handoff=True)
                self.assertTrue(prep.stop_due(obs, executor.config))
                command = executor._owned_command(obs, scene, prep, front.BASE)
                fast, slow = executor._v42_delay_bounds(obs)
                horizon = arms._v42_sweep_horizon(obs, None, executor.config, fast, scene, include_hidden=True)
                margin, = executor._executable_front_margins(
                    obs, scene, (arms._command_accel(command, executor.config),), fast, slow,
                    horizon=horizon, include_hidden=True, stop_only=True)
                self.assertAlmostEqual(margin, -.358907 - lag, places=6)
                receipt = executor.evaluate(obs, front.BASE)
                self.assertFalse(executor._physical_checks["front_ok"])
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                self.assertEqual(receipt.arbitration_reason, "protective_handoff_bounded_decel")
                self.assertGreater(receipt.u_selected.brake, command.brake)

    def test_due_straight_tree_stop_requires_executable_hidden_clearance(self):
        leaf = dict(mode="PREP", dv="FIRM", lat="ZERO", duration="FULL", gate="STANDARD")
        selected = {}
        for revision, handoff in ((False, False), (False, True), (True, False), (True, True)):
            arm = f"C{int(revision)}{int(handoff)}"
            with self.subTest(arm=arm, tick=56), TemporaryDirectory() as directory:
                tree = Path(directory) / "tree.json"
                tree.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v3",
                                                root=dict(leaf=leaf))))
                config = dict(arm="HEGEL_TREE", tree_json_path=str(tree), library_version="v3",
                              discover_prior_probe=True, monitor_version="predictive_v1",
                              lane_verifier_version="actual_v1", enable_owned_revision=revision,
                              enable_protective_handoff=handoff)
                worker = arms.UnifiedPolicyWorkerServer()
                worker.handle(dict(cmd="reset", mode="contingency", episode_id="straight", config=config))
                executor = worker.executor
                executor.enable_v42_telemetry()
                gap, speed, accel = 40., 13., 0.
                queue = deque([asdict(front.BASE)] * 4)
                for tick in range(57):
                    obs = front._observation(front._track("occluder", gap, 2.4), tick=tick,
                                             speed_mps=speed, accel_mps2=accel)
                    if tick == 56:
                        self._check_due_owner(executor, obs, "dv3/y0/full", -.093180)
                    offer = worker.handle(make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                                                    [], [], [], []))
                    if tick < 30:
                        self.assertEqual(offer["phase"], "BASE", tick)
                    elif tick == 30:
                        self.assertEqual(offer["phase"], "PREPARING")
                        self.assertEqual(offer["selected_contract_id"], "dv3/y0/full")
                    # Both the plant and the worker receive the four-tick-old command.
                    queue.append(offer["u_selected"])
                    applied = queue.popleft()
                    worker.handle(dict(cmd="feedback", applied=applied))
                    accel = arms._command_accel(Command(**applied), executor.config)
                    gap -= DT * (speed + .5 * DT * accel)
                    speed += DT * accel
                selected[arm, 56] = Command(**offer["u_selected"])
                self._check_straight_stop(executor, selected[arm, 56], .587491)

            with self.subTest(arm=arm, tick=25):
                prep = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.45)
                executor = _committed(prep, revision=revision, handoff=handoff)
                obs = front._observation(front._track("occluder", 4.640625, 2.4), tick=25,
                                         speed_mps=12., accel_mps2=-1.5)
                self._check_due_owner(executor, obs, "dv2/y0/full", -.358907)
                selected[arm, 25] = executor.evaluate(obs, front.BASE).u_selected
                self._check_straight_stop(executor, selected[arm, 25], .35)

        for tick in (56, 25):
            for arm in ("C10", "C11"):
                self.assertEqual(selected[arm, tick], selected["C00", tick], (arm, tick))

    def _check_due_owner(self, executor, obs, contract_id, expected_margin):
        prep = executor.preparation
        self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
        self.assertEqual(prep.contract.contract_id, contract_id)
        self.assertIsNone(prep.revision)
        self.assertFalse(prep.lateral_dropped)
        self.assertEqual(prep.effective_lateral, 0.)
        self.assertTrue(prep.stop_due(obs, executor.config))
        if not (executor.enable_owned_revision or executor.enable_protective_handoff):
            return  # C00 has no V4.2 delay queues.
        scene = front._scene(obs, executor.previous)
        command = executor._owned_command(obs, scene, prep, front.BASE)
        fast, slow = executor._v42_delay_bounds(obs)
        horizon = arms._v42_sweep_horizon(obs, executor.previous, executor.config, fast, scene, include_hidden=True)
        margin, = executor._executable_front_margins(
            obs, scene, (arms._command_accel(command, executor.config),), fast, slow,
            horizon=horizon, include_hidden=True, stop_only=True)
        self.assertAlmostEqual(margin, expected_margin, places=6)

    def _check_straight_stop(self, executor, selected, bounded_brake):
        if executor.enable_protective_handoff and not executor.enable_owned_revision:
            self.assertFalse(executor._physical_checks["front_ok"])
            self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
            self.assertIsNotNone(executor.preparation.protective_decel_mps2)
            self.assertAlmostEqual(selected.brake, bounded_brake, places=6)
        else:
            self.assertTrue(executor._physical_checks["front_ok"])
            self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
            self.assertIsNone(executor.protective_handoff_mode)
            self.assertGreater(selected.brake, 0.)
            self.assertLess(selected.brake, 1.)

    def _evaluate_with_stop_checks(self, executor, obs, base, expected_checks):
        with patch.object(executor, "_executable_stop_clear", wraps=executor._executable_stop_clear) as stop:
            receipt = executor.evaluate(obs, base)
        self.assertEqual([call.kwargs["include_hidden"] for call in stop.call_args_list], expected_checks)
        return receipt

    def test_due_early_tree_preserves_c00_cap_instead_of_full_base_throttle(self):
        # Synthetic pre-emergence states for crit_v1 44/E, 80/E and Discover-48 44/E.
        # The early profile has just finished its 1.5 s speed reduction.
        base = Command(1., 0., 0.)
        for tick, contract_id, a0, gap, speed, throttle, brake in (
                (101, "dv2/y0/early", .61, 12., 13., .49, 0.),
                (100, "dv3/y0/early", 1.03, 9.7, 12., .83, 0.),
                (99, "dv3/y0/early", 0., 10.2, 12.3, 0., .05)):
            contract = next(q for q in lattice.GRID_V3 if q.contract_id == contract_id)
            prep = arms._Preparation(contract, (tick - 30)*van.TICK_NS, 15., a0, 0., override_s=1.8)
            obs = van._observation(tick, gap, speed, 0.)
            scene = van._scene(obs)
            self.assertIsNotNone(scene.occluder)
            self.assertTrue(prep.stop_due(obs, van.CONFIG))
            c00 = _committed(prep, revision=False, handoff=False, config=van.CONFIG)
            expected = c00.evaluate(obs, base).u_selected
            self.assertEqual(c00.machine.phase, ManeuverPhase.COMMITTED)
            self.assertAlmostEqual(expected.throttle, throttle, places=2)
            self.assertAlmostEqual(expected.brake, brake, places=2)
            for handoff in (False, True):
                with self.subTest(tick=tick, handoff=handoff):
                    executor = _committed(prep, handoff=handoff, config=van.CONFIG)
                    self.assertTrue(executor._executable_stop_clear(obs, scene, expected, include_hidden=False))
                    self.assertFalse(executor._executable_stop_clear(obs, scene, expected, include_hidden=True))
                    receipt = self._evaluate_with_stop_checks(executor, obs, base, [False])
                    self.assertTrue(executor._physical_checks["front_ok"])
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                    self.assertEqual(receipt.u_proposed, expected)
                    self.assertEqual(receipt.u_selected, expected)

    def test_due_straight_tree_still_vetoes_visible_revised_and_full_brake_stops(self):
        prep = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.35)
        revision = arms.RevisionOverlay(250_000_000, 2.25, 1., 0., "dv3/y0/full", "1", override_s=1.35)
        occluder = front._track("occluder", 4.4, 2.4)
        for case, owner, track, base, checks in (
                ("visible", prep, front._track("pedestrian", 11.3, 0.), front.BASE, [False]),
                ("revised", replace(prep, revision=revision), occluder, front.BASE, [False, True]),
                ("full brake", prep, occluder, Command(0., 0., 1.), [False, True])):
            obs = front._observation(track, tick=25, speed_mps=12., accel_mps2=-1.5)
            for handoff in (False, True):
                with self.subTest(case=case, handoff=handoff):
                    executor = _committed(owner, handoff=handoff)
                    self.assertTrue(owner.stop_due(obs, executor.config))
                    self._evaluate_with_stop_checks(executor, obs, base, checks)
                    self.assertFalse(executor._physical_checks["front_ok"])

    def test_full_brake_drops_tree_dodge_and_requires_executable_hidden_stop(self):
        leaf = dict(mode="PREP", dv="ZERO", lat="AWAY", duration="FULL", gate="STANDARD")
        for revision, handoff in ((False, True), (True, False), (True, True)):
            arm = f"C{int(revision)}{int(handoff)}"
            with self.subTest(arm=arm), TemporaryDirectory() as directory:
                tree = Path(directory) / "tree.json"
                tree.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v3",
                                                root=dict(leaf=leaf))))
                config = dict(arm="HEGEL_TREE", tree_json_path=str(tree), library_version="v3",
                              discover_prior_probe=True, monitor_version="predictive_v1",
                              lane_verifier_version="actual_v1", wait_mode="masked_wait",
                              enable_owned_revision=revision, enable_protective_handoff=handoff)
                worker = arms.UnifiedPolicyWorkerServer()
                worker.handle(dict(cmd="reset", mode="contingency", episode_id=arm, config=config))
                executor = worker.executor
                executor.enable_v42_telemetry()
                # This initial gap reproduces the audited -0.223515 m STOP margin at tick 55.
                gap, speed, accel = 42.488985, 13., 0.
                queue = deque([asdict(front.BASE)] * 4)
                for tick in range(56):
                    if tick == 55:
                        gap -= .2
                    obs = front._observation(front._track("occluder", gap, -3.), tick=tick,
                                             speed_mps=speed, accel_mps2=accel,
                                             speed_limit_mps=12. if tick >= 54 else 13.,
                                             red_light_stop_dist_m=4. if tick == 55 else None)
                    if tick == 55:
                        prep = executor.preparation
                        self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                        self.assertIsNone(prep.revision)
                        self.assertEqual(prep.effective_lateral, .4)
                        self.assertTrue(prep.stop_due(obs, executor.config))
                    offer = worker.handle(make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                                                    [], [], [], []))
                    if tick < 30:
                        self.assertEqual(offer["phase"], "BASE", tick)
                    elif tick == 30:
                        self.assertEqual(offer["phase"], "PREPARING")
                        self.assertEqual(offer["selected_contract_id"], "dv0/y0.4/full")
                    queue.append(offer["u_selected"])
                    applied = queue.popleft()
                    worker.handle(dict(cmd="feedback", applied=applied))
                    accel = arms._command_accel(Command(**applied), executor.config)
                    gap -= DT * (speed + .5 * DT * accel)
                    speed += DT * accel
                self.assertGreater(offer["u_proposed"]["steer"], 0.)
                self.assertEqual(offer["u_proposed"]["brake"], 1.)
                self.assertFalse(executor._physical_checks["front_ok"])
                self.assertEqual(offer["phase"], "PHYSICAL_FALLBACK")
                self.assertFalse(offer["physically_feasible"])
                self.assertTrue(offer["monitor_record"]["unresolved_conflict"])
                self.assertAlmostEqual(offer["monitor_record"]["front_margin_m"], -.223515, places=6)
                self.assertEqual(Command(**offer["u_selected"]), Command(0., 0., 1.))

    def test_due_straight_stop_cannot_veto_a_certified_lateral_dodge(self):
        # Synthetic 44/E and 80/E geometry. The admitted shift clears the
        # crossing even though stopping straight would occupy it.
        prep = arms._Preparation(lattice.GRID_V3[28], 76*van.TICK_NS, 13., 0., 0.,
                                 override_s=1.55, handback_s=3.8)
        self.assertEqual(prep.contract.contract_id, "dv0/y0.4/full")
        base = Command(1., 0., 0.)
        for tick, gap in ((100, 12.45), (101, 11.8)):
            obs = van._observation(tick, gap, 13., 0., .19)
            obs = replace(obs, visible_front_tracks=(dict(obs.visible_front_tracks[0], lateral_m=-3.39),))
            c00 = _committed(prep, revision=False, handoff=False, config=van.CONFIG)
            expected = c00.evaluate(obs, base)
            self.assertTrue(prep.stop_due(obs, van.CONFIG))
            self.assertGreater(expected.u_selected.steer, 0.)
            for rev, hand in ((True, False), (False, True), (True, True)):
                with self.subTest(tick=tick, revision=rev, handoff=hand):
                    executor = _committed(prep, revision=rev, handoff=hand, config=van.CONFIG)
                    self.assertFalse(executor._executable_stop_clear(
                        obs, van._scene(obs), expected.u_selected, include_hidden=True))
                    with patch.object(executor, "_executable_stop_clear") as stop:
                        receipt = executor.evaluate(obs, base)
                    stop.assert_not_called()
                    self.assertEqual(executor._physical_checks, c00._physical_checks)
                    self.assertTrue(executor.physically_feasible)
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                    self.assertLess(receipt.u_proposed.brake, 1.)
                    self.assertEqual(receipt.u_proposed, expected.u_proposed)
                    self.assertEqual(receipt.u_selected, expected.u_selected)

    def test_unresolved_legacy_stop_uses_the_same_immediate_row_as_c00(self):
        config = TrackSConfig(ego_delay_s=.4)
        prep = arms._Preparation(lattice.GRID[16], 0, 3., 0., 0.)
        self.assertEqual(prep.contract.contract_id, "dv2/y0/full")
        obs = front._observation(front._track("pedestrian", 16., 1.38), tick=15,
                                 speed_mps=3., accel_mps2=-8., ego_half_width_m=.8)
        scene = arms.observation_to_scene_geometry(obs, config, rear_mode="candidate_conditioned",
                                                   lane_verifier_version="legacy")
        self.assertIsNone(arms.committed_front_contact(scene, prep.contract, .75, prep.a0, prep.y0,
                                                       conditional_recovery=True))
        base = Command(.2, .1, 0.)
        c00 = _committed(prep, revision=False, handoff=False, config=config, geometry="legacy")
        expected = c00.evaluate(obs, base)
        self.assertAlmostEqual(c00._immediate[prep.contract.contract_id].front_margin, -21.4)
        self.assertFalse(c00._physical_checks["front_ok"])
        self.assertEqual(c00.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        for rev, hand in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=rev, handoff=hand):
                executor = _committed(prep, revision=rev, handoff=hand, config=config, geometry="legacy")
                receipt = executor.evaluate(obs, base)
                # The measured-box bank remains clear, even though the legacy row vetoes.
                self.assertGreater(executor._immediate[prep.contract.contract_id].front_margin, 0.)
                self.assertEqual(executor._physical_checks, c00._physical_checks)
                self.assertEqual(executor.machine.phase, c00.machine.phase)
                self.assertEqual(receipt.u_selected, expected.u_selected)
                self.assertFalse(executor._handoff_rearm_required)

    def test_legacy_stop_without_measured_geometry_cannot_start_a_handoff(self):
        config = TrackSConfig(ego_delay_s=.4)
        prep = arms._Preparation(lattice.GRID[16], 0, 3., 0., 0.)
        self.assertEqual(prep.contract.contract_id, "dv2/y0/full")
        base = Command(.2, .1, 0.)
        obs = front._observation(front._track("pedestrian", 16., 1.38), tick=15,
                                 speed_mps=3., accel_mps2=-8., ego_half_width_m=.8)
        no_heading = dict(obs.ego)
        del no_heading["relative_heading_rad"]
        for ego in (dict(obs.ego, geometry_valid=False), no_heading):
            frame = TrackSObservation.from_step(make_step(
                obs.decision_ns, ego, list(obs.visible_front_tracks), [], [], [], []))
            for rev, hand in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(geometry_valid=ego["geometry_valid"], revision=rev, handoff=hand):
                    executor = _committed(prep, revision=rev, handoff=hand, config=config, geometry="legacy")
                    receipt = executor.evaluate(frame, base)
                    self.assertAlmostEqual(executor._immediate[prep.contract.contract_id].front_margin, -21.4)
                    self.assertFalse(executor._physical_checks["front_ok"])
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertEqual(receipt.u_selected, base)
                    self.assertFalse(executor._handoff_rearm_required)

    def test_unrevised_legacy_suffix_keeps_the_measured_box_in_the_monitor(self):
        obs = front._observation(front._track("pedestrian", 1., 1.6), tick=15,
                                 speed_mps=5., ego_half_width_m=1.25)
        prep = arms._Preparation(lattice.GRID[4], 0, 5., 0., 0., continuation_mode="YIELD_RELEASE")
        c00 = _committed(prep, revision=False, handoff=False, geometry="legacy")
        executor = _committed(prep, geometry="legacy")
        c00.evaluate(obs, van.BASE)
        receipt = executor.evaluate(obs, van.BASE)
        self.assertTrue(c00._physical_checks["front_ok"])
        self.assertEqual(executor._physical_checks["front_ok"], c00._physical_checks["front_ok"])
        self.assertTrue(executor.monitor_record["override_applied"])
        self.assertEqual(receipt.u_selected.brake, 1.)

    def test_lateral_only_veto_never_starts_a_handoff(self):
        base = Command(.2, .1, 0.)
        for rev, revised in ((False, False), (True, False), (True, True)):
            for veto, options in (("side_ok", dict(blocked=True)), ("lane_ok", dict(half=1.3))):
                with self.subTest(revision=rev, revised=revised, veto=veto):
                    prep = _shifted_stop(1.5, revised=revised)
                    executor = _committed(prep, revision=rev)
                    obs = fixtures.ProtectiveHandoffTests.observation(y=2.8, **options)
                    with patch.object(executor, "_protective_handoff") as handoff:
                        receipt = executor.evaluate(obs, base)
                    handoff.assert_not_called()
                    checks = executor._physical_checks
                    self.assertTrue(checks["front_ok"] and checks["rear_ok"])
                    self.assertFalse(checks[veto])
                    self.assertIsNone(executor._protective_handoff(obs, base, front._scene(obs), prep, **checks))
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertEqual(receipt.u_selected, replace(base, steer=0.))
                    self.assertEqual(executor._handoff_rearm_required, revised)

    def test_longitudinal_veto_requires_revision_except_in_handoff_only_arm(self):
        for veto, options, mode in (("front_ok", dict(gap=31., y=0.), "BOUNDED_DECEL"),
                                    ("rear_ok", dict(rears=(8., 20.), y=2.8), "YIELD_RELEASE")):
            obs = fixtures.ProtectiveHandoffTests.observation(**options)
            for rev, revised in ((False, False), (True, False), (True, True)):
                with self.subTest(revision=rev, revised=revised, veto=veto):
                    executor = _committed(_shifted_stop(1.5, revised=revised), revision=rev)
                    with patch.object(executor, "_protective_handoff", wraps=executor._protective_handoff) as handoff:
                        executor.evaluate(obs, Command(.2, .1, 0.))
                    self.assertFalse(executor._physical_checks[veto])
                    if rev and not revised:
                        handoff.assert_not_called()
                        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                        self.assertFalse(executor._handoff_rearm_required)
                    else:
                        handoff.assert_called_once()
                        self.assertEqual(executor.protective_handoff_mode, mode)
                        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)

    def test_revised_yield_can_sustain_braking_until_base_takes_over(self):
        executor = van._executor(handoff=True)
        van._step(executor, van._observation(78, van.GAP))
        self.assertEqual(executor.preparation.revision.target_contract_id, "dv6.5/y-0.15/yield")
        # Synthetic delayed states exercise a front-only veto like 28/E at 102.
        for tick in (102, 103, 104):
            obs = van._observation(tick, 5. - .55*(tick-102), 11. - .25*(tick-102), -4.5, -.1267)
            base = Command(0., 0., 1.) if tick == 104 else van.BASE
            receipt = executor.evaluate(obs, base)
            executor.advance(receipt.u_applied)
            if tick == 102:
                self.assertEqual(executor._physical_checks, dict(front_ok=False, rear_ok=True,
                                                                 lane_ok=True, side_ok=True))
            if tick < 104:
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                self.assertEqual(arms._command_accel(receipt.u_selected, van.CONFIG), -5.)
                self.assertFalse(executor._handoff_rearm_required)
        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
        self.assertIsNone(executor.preparation)
        self.assertTrue(executor._handoff_rearm_required)


class TestHandoffRearm(unittest.TestCase):
    def test_c11_rearms_only_after_the_active_window_ends(self):
        for mode, options in (("BOUNDED_DECEL", dict(gap=31., y=0.)),
                              ("YIELD_RELEASE", dict(rears=(8., 20.), y=2.8)),
                              ("KEEP_LONGITUDINAL", dict(half=1.2, gap=20., y=-2.1)),
                              ("PHYSICAL_FALLBACK", dict(half=1.2, y=2.8)),
                              ("PHYSICAL_FALLBACK", dict(blocked=True, y=2.8))):
            with self.subTest(mode=mode, options=options):
                executor = van._executor(handoff=True)
                receipt = van._step(executor, van._observation(78, van.GAP))
                self.assertEqual(receipt.guard_state, "ACTIVE")
                self.assertTrue(executor.revision_applied)
                self.assertEqual(executor.tree.ownership.revision_count, 1)

                # Keep the van in view throughout the veto and recovery.
                obs = fixtures.ProtectiveHandoffTests.observation(tick=79, **options)
                tracks = obs.visible_front_tracks + van._observation(79, 22.).visible_front_tracks
                receipt = executor.evaluate(replace(obs, visible_front_tracks=tracks), Command(.2, .1, 0.))
                executor.advance(receipt.u_applied)
                self.assertEqual(receipt.guard_state, "ACTIVE")
                self.assertEqual(executor.protective_handoff_mode, mode)
                self.assertEqual(executor._handoff_rearm_required, mode != "KEEP_LONGITUDINAL")
                if mode == "PHYSICAL_FALLBACK":
                    veto = "side_ok" if "blocked" in options else "lane_ok"
                    self.assertEqual([k for k, ok in executor._physical_checks.items() if not ok], [veto])
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                elif mode == "KEEP_LONGITUDINAL":
                    self.assertTrue(executor.preparation.lateral_dropped)
                    # End the straight hold on the next tick of the original clock.
                    executor.preparation = replace(executor.preparation, handback_s=1.1)
                else:
                    self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
                recovery_tick = 79 if executor.machine.phase == ManeuverPhase.RECOVERING else 80
                self._check_active_window(executor, recovery_tick + executor.machine.recovery_ticks)

    def _check_active_window(self, executor, base_tick):
        # More than 50 consecutive BASE ticks, with an emergency in the middle.
        for tick in range(80, 136):
            obs = van._observation(tick, 22., 13., 0.)
            if tick == 109:
                threat = front._track("pedestrian", 1., 0.)
                obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, threat))
            receipt = van._step(executor, obs)
            self.assertEqual(receipt.guard_state, "ACTIVE", tick)
            self.assertTrue(executor._handoff_rearm_required, tick)
            self.assertIsNone(executor.preparation, tick)
            self.assertFalse(executor.revision_applied, tick)
            self.assertIsNone(executor.protective_handoff_mode, tick)
            phase = ManeuverPhase.RECOVERING if tick < base_tick else ManeuverPhase.BASE
            self.assertEqual(executor.machine.phase, phase, tick)
            if tick <= base_tick:  # A start is possible only when the tick begins in BASE.
                continue
            self.assertFalse(executor.trigger_activate, tick)
            if tick == 109:
                self.assertTrue(executor.monitor_record["override_applied"])
                self.assertEqual(receipt.arbitration_reason, "visible_emergency")
                self.assertEqual(receipt.u_selected.brake, 1.)
            else:
                self.assertTrue(executor._wait_decision.activate, tick)
                self.assertEqual(executor.trigger_status, "PASS", tick)
                self.assertEqual(executor.trigger_reason, "handoff_cooldown", tick)
                self.assertEqual(receipt.u_selected, van.BASE, tick)

        cleared = van._step(executor, van._observation(136, -1., 13., 0.))
        self.assertEqual(cleared.guard_state, "OUT")
        self.assertFalse(executor._handoff_rearm_required)
        fresh = van._step(executor, van._observation(137, 22., 13., 0.))
        self.assertEqual(fresh.guard_state, "ACTIVE")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PREPARING)

    def test_revision_only_latches_on_veto_and_gray_clears_during_recovery(self):
        for revision, revised in ((False, False), (True, False), (True, True)):
            with self.subTest(revision=revision, revised=revised):
                executor = _committed(_shifted_stop(1.5, revised=revised), revision=revision, handoff=False)
                veto = fixtures.ProtectiveHandoffTests.observation(half=1.3, y=2.8)
                self.assertEqual(van._step(executor, veto).guard_state, "ACTIVE")
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(executor._handoff_rearm_required, revised)
                gray = front._observation(front._track("vehicle", 44., 1.), tick=16)
                self.assertEqual(van._step(executor, gray).guard_state, "GRAY")
                self.assertFalse(executor._handoff_rearm_required)

    def test_insufficient_leaf_support_ends_the_window_inside_the_scene_guard(self):
        executor = van._executor(handoff=True)
        executor._leaf_guards = {
            path: RegularizedKnowledgeGuard(("stop_margin_mm",), (
                SupportRegion(("tree",), (0.,), path, 4, .2, ((8000.**2,),)),))
            for path in ("0", "1")}
        van._step(executor, van._observation(78, van.GAP))
        self.assertTrue(executor.revision_applied)
        van._step(executor, fixtures.ProtectiveHandoffTests.observation(tick=79, half=1.2, y=2.8))
        for tick in range(80, 85):
            van._step(executor, van._observation(tick, 22., 13., 0.))
        self.assertEqual(executor.trigger_reason, "handoff_cooldown")
        # The 32 m gap leaves leaf support while the van remains in the scene.
        unsupported = van._step(executor, van._observation(85, 32., 13., 0.))
        self.assertEqual(executor.route_status, "UNSUPPORTED_LEAF_PASS")
        self.assertEqual(unsupported.guard_state, "OUT")
        self.assertFalse(executor._handoff_rearm_required)
        van._step(executor, van._observation(86, 22., 13., 0.))
        self.assertEqual(executor.machine.phase, ManeuverPhase.PREPARING)

    def test_unguarded_b5_rearms_when_the_scene_clears(self):
        for mode, options in (("BOUNDED_DECEL", dict(gap=31., y=0.)),
                              ("YIELD_RELEASE", dict(rears=(8., 20.), y=2.8)),
                              ("KEEP_LONGITUDINAL", dict(half=1.3, y=2.2))):
            with self.subTest(mode=mode):
                executor = fixtures.ProtectiveHandoffTests.executor()
                obs = fixtures.ProtectiveHandoffTests.observation(**options)
                receipt = executor.evaluate(obs, Command(.2, .1, 0.))
                executor.advance(receipt.u_applied)
                self.assertEqual(executor.protective_handoff_mode, mode)
                start = 15
                if mode == "KEEP_LONGITUDINAL":
                    executor.preparation = replace(executor.preparation, handback_s=.8)
                    start += 1
                    van._step(executor, van._observation(start, 28., 13., 0.))
                self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
                self.assertTrue(executor._handoff_rearm_required)
                for tick in range(start + 1, start + 11):
                    receipt = van._step(executor, van._observation(tick, 28., 13., 0.))
                    if tick > start + executor.machine.recovery_ticks:
                        self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                        self.assertEqual(executor.trigger_reason, "handoff_cooldown")
                        self.assertFalse(executor.trigger_activate)
                        self.assertEqual(receipt.u_selected, van.BASE)
                self.assertIsNone(executor.guard)
                cleared = van._step(executor, van._observation(start + 11, -1., 13., 0.))
                self.assertEqual(cleared.guard_state, "OUT")
                self.assertFalse(executor._handoff_rearm_required)
                van._step(executor, van._observation(start + 12, 28., 13., 0.))
                self.assertEqual(executor.machine.phase, ManeuverPhase.PREPARING)

    def test_worker_reset_clears_the_rearm_requirement(self):
        worker = arms.UnifiedPolicyWorkerServer()
        reset = dict(cmd="reset", mode="contingency", episode_id="first",
                     config=dict(arm="B5", enable_protective_handoff=True))
        worker.handle(reset)
        worker.executor._handoff_rearm_required = True
        worker.handle(dict(reset, episode_id="next"))
        self.assertFalse(worker.executor._handoff_rearm_required)
