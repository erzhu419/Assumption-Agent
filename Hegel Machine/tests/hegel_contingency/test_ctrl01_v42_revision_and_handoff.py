"""Self-contained CTRL-01 replay, verification, arbitration and evaluator checks."""
import copy
from dataclasses import asdict, is_dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contact_severity import (
    SCHEMA, calibrate_severity_sentinel, compare_contact_severity,
    evaluate_severity_sentinel, extract_contact_severity,
)
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.revision_verifier import (
    CombinedProfile, RevisionOverlay, combined_profile, combined_profile_extrema, is_strengthening,
)
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from hegel_contingency.tree_runtime import ManeuverOwnershipTracker, RouteDecision
from hegel_contingency.triggers import TriggerThresholds


CONFIG = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
SEAL = PolicySeal("S", "a" * 40, tuple((key, "1" * 64) for key in PARTS))


def _step(i, rears=(), geometry=False, gap=25.):
    ego = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
               speed_limit_mps=13., curvature_inv_m=0., red_light_stop_dist_m=None)
    if geometry:
        ego.update(geometry_valid=True, lane_width_m=3.8, left_boundary_m=-1.9, right_boundary_m=1.9,
                   relative_heading_rad=.01, ego_half_length_m=2.4, ego_half_width_m=1.,
                   ego_box_offset_x_m=.1, ego_box_offset_y_m=.01, ego_box_yaw_rad=.01)
    van = dict(kind="occluder", gap_m=gap, lateral_m=3.5, speed_mps=0.)
    rear = [dict(kind="vehicle", gap_m=d, speed_mps=14.) for d in rears]
    return make_step(i * 50_000_000, ego, [van], rear, [], [[10., 0.]],
                     [dict(kind="occluder", score=1. - .4 * gap / 30.)])


def _config(directory, **kwargs):
    tree = Path(directory) / "tree.json"
    action = dict(mode="PREP", dv="ANY", lat="ANY", duration="ANY", gate="STANDARD")
    tree.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=action))))
    return dict(asdict(CONFIG), arm="HEGEL_TREE", tree_json_path=str(tree), library_version="v2",
                monitor_version="predictive_v1", discover_prior_probe=True, **kwargs)


def _replay(config):
    worker = arms.UnifiedPolicyWorkerServer()
    worker.handle(dict(cmd="reset", config=config, episode_id="ctrl01", mode="contingency"))
    executor = worker.executor
    results = []
    for tick in (*range(0, 31, 2), 31, 32):
        offer = worker.handle(_step(tick))
        feedback = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        for msg in (offer, feedback):
            msg.pop("plan_ms", None)
        results.append((offer, feedback, executor.telemetry(causal_state=True)))
    return executor.settings, executor.settings_digest, executor.bind_policy_seal(SEAL).digest(), results


class TestCtrl01Authority(unittest.TestCase):
    def test_c00_perf01_worker_replay(self):
        with TemporaryDirectory() as directory:
            config = _config(directory)
            result = _replay(config)
            explicit = _replay(dict(config, enable_owned_revision=False, enable_protective_handoff=False,
                                    revision_cost=1.))
        self.assertEqual(result, explicit)
        settings, digest, policy, rows = result
        # Golden values collected on PERF-01 ba6e1f77c. The worker offers,
        # feedback and causal telemetry include actual owned preparation ticks.
        self.assertEqual(digest, "d12f204c0ccfa2d59f24e55b79f5cc5cf39c9f569addbd6acc21268229147469")
        self.assertEqual(policy, "4e4570a260ee7e5303ec07480fad92e12d13223aa675fb9ac8f28a09b009487e")
        self.assertEqual(canonical_digest(rows), "a91c288564d37635a55457f504eba5ad8af5fc79748ec3790208842421d87c98")
        self.assertNotIn("revision_cost", settings)
        self.assertNotIn("revision_applied", rows[-1][2])
        self.assertEqual(rows[-1][0]["phase"], "COMMITTED")

    def test_seal_flags_cost_and_strict_types(self):
        settings, seals = set(), set()
        for rev, hand in product((False, True), repeat=2):
            executor = arms.UnifiedContingencyExecutor(
                "HEGEL_TREE", enable_owned_revision=rev, enable_protective_handoff=hand, revision_cost=.02)
            settings.add(executor.settings_digest)
            seals.add(executor.bind_policy_seal(SEAL).digest())
            self.assertEqual("revision_cost" in executor.settings, rev)
            self.assertEqual("enable_owned_revision" in executor.settings, rev or hand)
            self.assertEqual("enable_protective_handoff" in executor.settings, rev or hand)
            self.assertEqual("revision_count" in executor.telemetry(causal_state=True), rev or hand)
        self.assertEqual((len(settings), len(seals)), (4, 4))
        self.assertNotIn(arms.UnifiedContingencyExecutor("HEGEL_TREE", enable_owned_revision=True).settings_digest,
                         settings)
        for invalid in (dict(enable_owned_revision=1), dict(enable_protective_handoff=None),
                        dict(revision_cost=-.1), dict(revision_cost=True), dict(revision_cost=math.nan)):
            with self.assertRaises(ValueError):
                arms.UnifiedContingencyExecutor(**invalid)

    def test_local_diagnostics_cannot_change_receipts(self):
        executor = arms.UnifiedContingencyExecutor("G6", monitor_version="predictive_v1")
        instrumented = arms.UnifiedContingencyExecutor("G6", monitor_version="predictive_v1")
        instrumented.enable_v42_telemetry()
        obs = TrackSObservation.from_step(_step(0))
        command = Command(0., 0., 0.)
        self.assertEqual(executor.settings_digest, instrumented.settings_digest)
        self.assertEqual(executor.evaluate(obs, command), instrumented.evaluate(obs, command))
        self.assertEqual(executor.telemetry(causal_state=True), instrumented.telemetry(causal_state=True))
        self.assertIsNone(executor.last_v42_telemetry)
        self.assertEqual(set(instrumented.last_v42_telemetry),
                         {"tree", "shadow_decision", "revision", "physical_checks", "continuation",
                          "execution", "failure_attribution"})
        json.dumps(instrumented.last_v42_telemetry, allow_nan=False)
        instrumented.enable_v42_telemetry(False)
        self.assertIsNone(instrumented.last_v42_telemetry)

    def test_ownership_transfer_and_reset(self):
        tracker = ManeuverOwnershipTracker(max_revisions=2)
        with self.assertRaises(ValueError):
            tracker.revise("0")
        tracker.update("PREPARING", "")
        request = RouteDecision("101", 1, 0, 0, "REQUEST", ())
        for bad in (None, False, 1, "1011", "0x", replace(request, status="PASS"), replace(request, path="4")):
            with self.assertRaises(ValueError):
                tracker.revise(bad)
        for cap in (True, 0, 2., -1):
            with self.assertRaises(ValueError):
                tracker.revise("1", max_revisions=cap)
        self.assertEqual(tracker.revision_count, 0)
        self.assertEqual(tracker.revise(request), "101")
        self.assertEqual(tracker.update("COMMITTED", "0"), "101")
        self.assertFalse(tracker.can_start)
        with self.assertRaises(ValueError):
            tracker.revise("0", max_revisions=1)
        self.assertEqual(tracker.revise("0"), "0")
        self.assertEqual(tracker.revision_history, ("", "101", "0"))
        tracker.update("RECOVERING")
        with self.assertRaises(ValueError):
            tracker.revise("1", max_revisions=3)
        tracker.update("BASE")
        self.assertEqual((tracker.revision_count, tracker.revision_history, tracker.owner_leaf_path), (0, (), None))
        self.assertTrue(tracker.can_start)


class TestRevisionBank(unittest.TestCase):
    def setUp(self):
        self.prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0., override_s=.85)
        ego = lattice.KinematicEnvelope(v0=13., rho=.2, max_decel=8., lane_verifier_version="actual_v1")
        self.scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(15.49, 16.29, -.4, .4))
        self.targets = [q for q in lattice.GRID if not q.lateral and q.delta_v > .5]

    def bank(self, scene=None, prep=None, **options):
        kwargs = dict(leaf_path="01", prior=.8, conditional_recovery=True, side_clear_fn=lambda s: True)
        kwargs.update(options)
        return rv.evaluate_owned_revision_bank(scene or self.scene, prep or self.prep, .05,
                                               self.targets, **kwargs)

    def test_invalid_keep_earns_revision_deadline_and_evidence_preserved(self):
        bank = self.bank()
        self.assertTrue(bank.activate)
        self.assertIsNone(bank.j_keep)
        self.assertEqual(bank.keep_eval.reason, "front")
        self.assertEqual(bank.overlay.target_contract_id, "dv1/y0/early")
        self.assertEqual(bank.overlay.leaf_path, "01")
        self.assertEqual(bank.j_wait, 0.)
        self.assertFalse(self.bank(revision_cost=bank.j_rev).activate)
        for row in bank.evaluations:
            if row.delay_s:
                self.assertTrue(row.preempted)
                self.assertEqual(row.mixed_utility, bank.keep_eval.mixed_utility)
                self.assertIsNone(row.overlay)
        later = replace(self.scene, obstacle=replace(self.scene.obstacle, t_onset=1.8, s_lo=60., s_hi=61.),
                        rear=lattice.RearFollowerState(45., 13., 5., 1., 1.5))
        prep = replace(self.prep, override_s=.25, braking_ns=10_000_000)
        bank = self.bank(later, prep)
        self.assertFalse(bank.activate)
        self.assertIsNotNone(bank.j_keep)
        for row in (bank.keep_eval, *bank.evaluations):
            self.assertEqual(row.switch_s, row.reveal_time + later.ego.sigma + later.ego.rho)
            self.assertEqual(row.switch_s, 2.)
            self.assertAlmostEqual(row.evidence_s, -.04)
            self.assertEqual(row.preempted, row.delay_s > 0.)
        # The original 0.2 s deadline still preempts both waits and binds
        # the analytic rear gap even though it cannot buy front clearance.
        p = combined_profile(later, prep, .05)
        causal, early = (rv._Motion(p, at, later.ego.max_decel) for at in (2., .2))
        rears = rv._rear_batch(later, prep, .05, [(m, m.stop) for m in (causal, early)])
        self.assertLess(rears[1][2], rears[0][2])
        keep = bank.keep_eval
        self.assertEqual((keep.rear_gap, keep.rear_margin, keep.analytic_rear_gap, keep.continuous_rear_gap),
                         tuple(map(min, rears[0][:4], rears[1][:4])))
        self.assertAlmostEqual(keep.front_margin, 60. - 2.35 - causal.x(causal.stop))
        self.assertEqual(self.bank(later, replace(self.prep, override_s=None)).keep_eval.evidence_s, 2.)

    def test_wait_union_cost_thresholds_tie_break_and_unresolved(self):
        base = self.bank()
        best = base.best_eval
        keep = replace(best, mixed_utility=.3, target=None)
        immediate = replace(best, mixed_utility=.8)
        wait = replace(best, delay_s=.25, mixed_utility=.5)
        gates = TriggerThresholds(gamma_b=.25, gamma_d=.1)

        def decide(*rows, cost=.0):
            return rv._decide(keep, rows, gates, cost, 1.e-9)

        decision = decide(immediate, wait)
        self.assertTrue(decision.activate)
        self.assertEqual((decision.j_wait_025, decision.j_wait_050), (.5, .3))
        self.assertAlmostEqual(decision.vop_rev, .3)
        self.assertAlmostEqual(decision.vop_rev_keep, .5)
        self.assertAlmostEqual(decision.vop_rev_050, .5)
        self.assertFalse(decide(immediate, wait, cost=.25).activate)
        self.assertFalse(decide(immediate, replace(wait, mixed_utility=.9)).activate)
        self.assertFalse(decide(immediate, replace(wait, mixed_utility=.8-1.e-10)).activate)
        self.assertFalse(decide(immediate, replace(wait, delay_s=.5, mixed_utility=.7)).activate)
        self.assertFalse(decide(immediate, replace(wait, status=lattice.Feasibility.SEARCH_UNRESOLVED)).activate)
        tied = [replace(immediate, target=q) for q in reversed(self.targets)]
        self.assertEqual(decide(*tied).best_eval.target.contract_id, "dv1/y0/early")

    def test_every_follower_and_continuous_tail_are_binding(self):
        rear = lattice.RearFollowerState(40., 11., 4., .3, 1.5, ((5., .4),), "candidate_evidence")
        scene = replace(self.scene, rear=rear)
        self.assertTrue(self.bank(scene).activate)
        second = replace(rear, gap0=5., v_f=16.)
        scene = replace(scene, additional_rears=(second,))
        with patch.object(lattice, "continuous_gap_follower_min_gap",
                          wraps=lattice.continuous_gap_follower_min_gap) as follower:
            decision = self.bank(scene)
        self.assertFalse(decision.activate)
        self.assertEqual({(c.args[2], c.args[4], c.args[5]) for c in follower.call_args_list},
                         {(g, r, b) for g in (40., 5.) for b, r in rear.realizations})
        with patch.object(lattice, "continuous_gap_follower_min_gap", return_value=-math.inf):
            result = self.bank(replace(self.scene, rear=rear))
        self.assertFalse(result.complete)
        self.assertFalse(result.activate)

    def test_geometry_swept_side_hidden_visibility_and_benign_solids(self):
        for ego in (replace(self.scene.ego, lane_geometry_valid=False),
                    replace(self.scene.ego, box_offset_y=.95), replace(self.scene.ego, box_yaw_rad=.9),
                    replace(self.scene.ego, psi0=.45, box_offset_x=.6)):
            self.assertFalse(self.bank(replace(self.scene, ego=ego)).activate)
        focus = replace(self.scene, extra_solids=(lattice.OccluderBox(40., 42., -.5, .5),))
        self.assertFalse(self.bank(focus).activate)
        hidden = replace(self.scene, occluder=lattice.OccluderBox(3., 4., -2., 2.),
                         obstacle=replace(self.scene.obstacle, t_clear=.1))
        self.assertFalse(self.bank(hidden).complete)
        self.targets = [lattice.GRID[12]]
        self.assertFalse(self.bank(side_clear_fn=lambda s: None).complete)
        self.assertEqual(self.bank(side_clear_fn=lambda s: False).evaluations[0].reason, "side")
        self.assertFalse(self.bank(side_clear_fn=lambda s: False).activate)

    def test_rolling_release_and_ongoing_rear_check(self):
        rear = lattice.RearFollowerState(26., 13., 5., 1., evidence_delay_fn="candidate_evidence")
        scene = replace(self.scene, rear=rear, obstacle=replace(self.scene.obstacle, y_lo=3., y_hi=4.))
        # Only a STOP without a finite override may offer rolling recovery.
        result = self.bank(scene, replace(self.prep, override_s=None))
        self.assertEqual(result.best_eval.continuation_mode, "YIELD_RELEASE")
        row = result.best_eval
        owned = replace(self.prep, revision=row.overlay, continuation_mode=row.continuation_mode,
                        handback_s=row.handback_s)
        self.assertEqual(rv.revised_rear_gap(scene, owned, .05, conditional_recovery=True), row.rear_gap)
        self.assertFalse(rv.revised_front_contact(scene, owned, .05, conditional_recovery=True))
        self.assertTrue(rv.revised_lane_ok(scene, owned, .05, conditional_recovery=True))
        self.assertGreater(row.handback_s, 2.5)
        extra = replace(rear, gap0=.01)
        self.assertLess(rv.revised_rear_gap(replace(scene, additional_rears=(extra,)), owned, .05), 2.)

    def test_unobserved_braking_starts_at_next_tick(self):
        scene = replace(self.scene, obstacle=lattice.CorridorObstacle(60., 61., 3., 4.),
                        rear=lattice.RearFollowerState(5.34, 14., 5., 1.3))
        prep = replace(self.prep, contract=lattice.GRID[9], override_s=None)
        self.assertEqual(scene.ego.a0, 0.)
        self.assertLessEqual(combined_profile(scene, prep, .30).a_long(0.), -.5)

        def immediate(owned):
            return rv.evaluate_owned_revision_bank(
                scene, owned, .30, (lattice.GRID[16],), leaf_path="", prior=.8,
                conditional_recovery=True).evaluations[0]

        row = immediate(prep)
        self.assertEqual((row.status, row.reason), (lattice.Feasibility.PHYSICALLY_INFEASIBLE, "rear"))
        self.assertEqual(row.evidence_s, .05)
        self.assertAlmostEqual(row.rear_margin, -.043704217051223626)
        observed = immediate(replace(prep, braking_ns=300_000_000))
        self.assertEqual(observed.evidence_s, 0.)
        self.assertGreater(observed.rear_margin, 0.)

    def test_keep_does_not_borrow_the_other_continuation(self):
        self.targets = []
        prep = replace(self.prep, contract=lattice.GRID[9], override_s=None)
        rolling = replace(prep, continuation_mode="YIELD_RELEASE")
        for scene, safe, unsafe, reason in (
            (replace(self.scene, obstacle=lattice.CorridorObstacle(40., 41., -.4, .4)), prep, rolling, "front"),
            (replace(self.scene, obstacle=lattice.CorridorObstacle(60., 61., 3., 4.),
                     rear=lattice.RearFollowerState(26., 13., 5., 1.)), rolling, prep, "rear"),
        ):
            with self.subTest(mode=unsafe.continuation_mode):
                self.assertIsNotNone(self.bank(scene, safe).j_keep)
                decision = self.bank(scene, unsafe, owned_continuation_mode=unsafe.continuation_mode)
                self.assertEqual(decision.keep_eval.continuation_mode, unsafe.continuation_mode)
                self.assertEqual(decision.keep_eval.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
                self.assertEqual(decision.keep_eval.reason, reason)
                self.assertIsNone(decision.j_keep)
                self.assertFalse(decision.activate)

    def test_unsettled_stop_cannot_be_masked_by_rolling(self):
        scene = replace(self.scene, ego=replace(self.scene.ego, v0=15.),
                        obstacle=lattice.CorridorObstacle(60., 61., 3., 4.),
                        rear=lattice.RearFollowerState(40., 13., .04, .3))
        prep = replace(self.prep, contract=lattice.GRID[10], v0=15., override_s=None,
                       continuation_mode="YIELD_RELEASE")
        self.targets = [lattice.GRID[8]]
        decision = self.bank(scene, prep)
        self.assertEqual(decision.keep_eval.status, lattice.Feasibility.FEASIBLE)
        row = decision.evaluations[0]
        self.assertEqual((row.status, row.reason), (lattice.Feasibility.SEARCH_UNRESOLVED, "follower_unsettled"))
        self.assertEqual(row.continuation_mode, "STOP")
        # The same lateral overlay would be physically feasible if rolling.
        overlay = RevisionOverlay(50_000_000, 2.45, 0., -.4, lattice.GRID[8].contract_id, "", "YIELD_RELEASE")
        revised = replace(prep, revision=overlay)
        self.assertFalse(rv.revised_front_contact(scene, revised, .05, conditional_recovery=True))
        self.assertGreater(rv.revised_rear_gap(scene, revised, .05, conditional_recovery=True), 2.1)
        self.assertFalse(decision.complete)
        self.assertEqual((decision.status, decision.reason, decision.activate), ("PASS", "SEARCH_UNRESOLVED", False))

    def test_longer_rolling_row_cannot_extend_stop_settling_budget(self):
        rear = lattice.RearFollowerState(30., 1., .0420965576171875, .3, 1.5,
                                          evidence_delay_fn="candidate_evidence")
        scene = replace(self.scene, obstacle=lattice.CorridorObstacle(35., 36., 1., 1.8), rear=rear)
        prep = replace(self.prep, contract=lattice.GRID[10], continuation_mode="YIELD_RELEASE", override_s=None)
        self.targets = [lattice.GRID[8]]
        for backend in ("python_reference", "c99_lattice_v1"):
            with lattice.use_lattice_backend(backend):
                for conditional in (False, True):
                    decision = self.bank(scene, prep, conditional_recovery=conditional)
                    row = decision.evaluations[0]
                    self.assertEqual((row.continuation_mode, row.reason), ("STOP", "follower_unsettled"))
                    self.assertEqual(row.continuous_rear_gap, -math.inf)
                    self.assertFalse(decision.complete or decision.activate)

    def test_tied_analytic_failure_cannot_hide_an_unsettled_follower(self):
        scene = replace(self.scene, obstacle=lattice.CorridorObstacle(60., 61., 3., 4.),
                        rear=lattice.RearFollowerState(30., 13., 5., .3, 2.),
                        additional_rears=(lattice.RearFollowerState(40., 18., .004, .3, 1.5),))
        prep = replace(self.prep, contract=lattice.GRID[17], continuation_mode="YIELD_RELEASE", override_s=None)
        decision = rv.evaluate_owned_revision_bank(scene, prep, 1.55, (), leaf_path="", prior=.8,
                                                   conditional_recovery=True, side_clear_fn=lambda _: True)
        self.assertEqual(decision.keep_eval.analytic_rear_gap, -math.inf)
        self.assertEqual(decision.keep_eval.reason, "follower_unsettled")
        self.assertFalse(decision.complete)

    def test_unresolved_rolling_and_keep_also_fail_closed(self):
        scene = replace(self.scene, rear=lattice.RearFollowerState(40., 11., 4., .3, 1.5))
        self.targets = [lattice.GRID[9]]
        # The batch contains KEEP, STOP, rolling. Even the otherwise
        # successful STOP must not conceal an unresolved rolling replay.
        for index in (0, 2):
            def simulate(x, *_, **kwargs):
                self.assertEqual(len(x), 3)
                result = np.full(len(x), 10.)
                result[index] = -math.inf
                return result
            with patch.object(lattice, "continuous_gap_follower_min_gap", side_effect=simulate):
                result = self.bank(scene, replace(self.prep, override_s=None))
            self.assertFalse(result.complete)
            self.assertFalse(result.activate)
            self.assertEqual(result.reason, "SEARCH_UNRESOLVED")

    def test_finite_stop_override_forbids_rolling_successors(self):
        scene = replace(self.scene, obstacle=lattice.CorridorObstacle(60., 61., 3., 4.),
                        rear=lattice.RearFollowerState(26., 13., 5., 1.))
        unconstrained = self.bank(scene, replace(self.prep, override_s=None))
        self.assertTrue(unconstrained.activate)
        self.assertEqual(unconstrained.overlay.continuation_mode, "YIELD_RELEASE")
        self.assertAlmostEqual(unconstrained.overlay.handback_s, 2.55)
        result = self.bank(scene, replace(self.prep, override_s=.05))
        self.assertTrue(result.complete)
        self.assertFalse(result.activate)
        for row in (result.keep_eval, *result.evaluations):
            self.assertEqual((row.continuation_mode, row.switch_s), ("STOP", .2))
            self.assertIsNone(row.overlay)

    def test_unique_longitudinal_samples_shared_by_all_followers(self):
        rear = lattice.RearFollowerState(40., 11., 4., .3, 1.5, ((5., .4),), "candidate_evidence")
        scene = replace(self.scene, rear=rear, additional_rears=(replace(rear, gap0=45., v_f=15.),))
        self.targets = [q for q in lattice.GRID_V3 if q.delta_v == 1. and q.duration_fraction == 1.]
        self.assertEqual(len(self.targets), 7)
        with patch.object(lattice, "continuous_gap_follower_min_gap",
                          wraps=lattice.continuous_gap_follower_min_gap) as replay:
            decision = self.bank(scene)
        self.assertEqual(len(decision.evaluations), 21)
        self.assertEqual(replay.call_count, 4)
        for call in replay.call_args_list:
            x, v = call.args[:2]
            self.assertEqual(x.shape, v.shape)
            self.assertEqual(x.ndim, 2)
            # One KEEP and one shared longitudinal row for seven lateral
            # variants, each at the causal and original STOP deadlines.
            self.assertEqual(len(x), 4)
            self.assertEqual(x.dtype, np.float64)
            self.assertEqual(len(np.unique(x, axis=0)), 4)
        active = [row for row in decision.evaluations if not row.delay_s]
        self.assertEqual(len({row.continuous_rear_gap.hex() for row in active}), 1)

    def test_cheap_veto_does_not_reach_trajectory_or_followers(self):
        prep = replace(self.prep, contract=lattice.GRID[6])
        scene = replace(self.scene, rear=lattice.RearFollowerState(40., 11., 4., .3))
        self.targets = [lattice.GRID[12]]
        for current, reason in ((scene, "side"), (replace(scene, ego=replace(scene.ego, j_max=.01)), "dynamics")):
            with (patch.object(rv, "_front") as front, patch.object(rv, "_lane_batch") as lane,
                  patch.object(rv, "_rear_batch") as rear):
                decision = self.bank(current, prep, side_clear_fn=lambda _: False)
            self.assertEqual(decision.keep_eval.reason, reason)
            self.assertEqual(decision.evaluations[0].reason, reason)
            for check in (front, lane, rear):
                check.assert_not_called()

    def test_reanchored_suffix_rechecks_acceleration_and_measured_lane_offset(self):
        scene = replace(self.scene, ego=replace(self.scene.ego, v0=28., a0=-7.),
                        obstacle=lattice.CorridorObstacle(80., 81., -.4, .4))
        prep = replace(self.prep, contract=lattice.GRID[9],
                       revision=RevisionOverlay(50_000_000, 1.47, 2., 0., "target", ""))
        p = combined_profile(scene, prep, .1)
        self.assertLess(combined_profile_extrema(p).min_a_long, -scene.ego.max_decel)
        self.assertGreater(combined_profile_extrema(p).min_v, 0.)
        self.assertIs(rv.revised_front_contact(scene, prep, .1), False)
        reversing = replace(scene, ego=replace(scene.ego, v0=17.))
        self.assertLess(combined_profile_extrema(combined_profile(reversing, prep, .1)).min_v, 0.)
        self.assertIsNone(rv.revised_front_contact(reversing, prep, .1))
        scene = replace(scene, ego=replace(self.scene.ego, width=2.1, y0=.4, y_min=-1.625, y_max=1.625))
        prep = replace(self.prep, contract=replace(self.prep.contract, lateral=.15),
                       revision=RevisionOverlay(50_000_000, 2.45, 1., .25, "target", ""))
        self.assertTrue(rv.revised_lane_ok(scene, prep, 2.5, side_clear_fn=lambda s: abs(s) < 1.e-12))

    def test_committed_early_stop_monitors_clearance_through_acceleration_jitter(self):
        prep = replace(self.prep, contract=lattice.GRID[15], override_s=None)
        self.assertEqual(prep.contract.contract_id, "dv2/y0/early")
        elapsed = 1.2
        for accel in (3.5, -8.5):
            with self.subTest(accel=accel):
                scene = replace(self.scene, ego=replace(self.scene.ego, v0=11., a0=accel),
                                obstacle=lattice.CorridorObstacle(80., 81., -.4, .4),
                                rear=lattice.RearFollowerState(23., 9., 5., .3, buffer_m=1.5))
                self.assertIs(rv.revised_front_contact(scene, prep, elapsed), False)
                gap, margin = rv.revised_rear_gap(scene, prep, elapsed, with_margin=True)
                self.assertTrue(math.isfinite(gap))
                self.assertGreater(margin, 0.)
                blocked = replace(scene, obstacle=lattice.CorridorObstacle(4., 5., -.4, .4))
                self.assertIs(rv.revised_front_contact(blocked, prep, elapsed), True)
                if accel < 0.:
                    # This suffix stays forward, but the same measured bump
                    # must still veto authorization of a new overlay.
                    extrema = combined_profile_extrema(combined_profile(scene, prep, elapsed))
                    self.assertGreater(extrema.min_v, 1.)
                    self.assertLess(extrema.min_a_long, -scene.ego.max_decel)
                    bank = rv.evaluate_owned_revision_bank(
                        scene, prep, elapsed, [lattice.GRID[22]], leaf_path="", prior=.8)
                    self.assertFalse(bank.activate)
                    self.assertEqual(bank.evaluations[0].reason, "dynamics")

    def test_combined_evidence_uses_the_first_qualifying_20hz_sample(self):
        prep = replace(self.prep, override_s=None)
        scene = replace(self.scene, obstacle=replace(self.scene.obstacle, t_onset=2.))
        self.targets = [lattice.GRID[16]]
        decision = self.bank(scene, prep)
        row = decision.evaluations[0]
        p = combined_profile(scene, prep, .05, RevisionOverlay(50_000_000, 2.45, 1.5, 0., "target", ""))
        expected = next(t for t in np.arange(1, 50) * .05
                        if p.a_long(t) <= -.5 or p.v(t - .05) - p.v(t) >= .025)
        self.assertEqual(row.evidence_s, expected)
        self.assertLess(expected, decision.keep_eval.evidence_s)

    def test_analytic_gap_finds_interior_minimum_and_closing_tail(self):
        # Both vehicles brake simultaneously. Relative speed vanishes at 2/3 s.
        p = CombinedProfile(2.5, 13., 0., 0., 0., 2.5, 0., 0.)
        rear = lattice.RearFollowerState(20., 15., 9., 0.)
        stop = rv._Motion(p, 0., 6.)
        self.assertAlmostEqual(rv._analytic_gap(stop, rear, 9., 0., stop.stop), 20. - 2./3.)
        roll = rv._Motion(p, math.inf, 6.)
        # The closing tail continues past the handback at t=2.55.
        self.assertAlmostEqual(rv._analytic_gap(roll, rear, 2., 2.5, 2.55), 14.)

    def test_command_and_monitor_follow_both_curves_after_revision(self):
        prep = replace(self.prep, revision=RevisionOverlay(250_000_000, 2.25, 1., .4, "target", "1"))
        obs = TrackSObservation.from_step(_step(20, geometry=True))
        config = CONFIG
        base = Command(0., 0., 0.)
        p = CombinedProfile(2.5, 13., 0., 0., 0., 2.5, .5, 0., .25, 2.25, 1., .4)
        command = prep.command(obs, base, config)
        self.assertAlmostEqual(command.brake, ((p.v(1.) - p.v(1.05)) / .05 + .95*(13.-p.v(1.))) / 6.)
        self.assertAlmostEqual(command.steer, arms._pursuit(obs, p.y(1.05)) - arms._pursuit(obs))
        self.assertNotEqual(command.steer, base.steer)
        self.assertEqual(replace(prep, lateral_dropped=True).command(obs, base, config),
                         replace(command, steer=0.))
        obstacle = lattice.CorridorObstacle(25., 28., 1.3, 1.4, t_clear=3.)
        windows = rv.revised_monitor_windows(self.scene.ego, prep, 1., obstacle)
        self.assertTrue(windows)
        self.assertFalse(rv.revised_monitor_windows(self.scene.ego, self.prep, 1., obstacle))
        scene = replace(self.scene, obstacle=obstacle, extra_solids=(lattice.OccluderBox(25., 28., 1.3, 1.4),))
        self.assertTrue(rv.revised_front_contact(scene, prep, 1.))
        self.assertFalse(rv.revised_front_contact(scene, self.prep, 1.))


class TestBackendParity(unittest.TestCase):
    @staticmethod
    def _owned(directory, rev, hand):
        cfg = _config(directory, lane_verifier_version="actual_v1", enable_owned_revision=rev,
                      enable_protective_handoff=hand)
        cfg.update(ego_brake_mps2=8., ego_delay_s=.2, follower_delay_s=.3, rear_buffer_m=1.5,
                   follower_brake_mps2=4.)
        tree = Path(cfg["tree_json_path"])
        doc = json.loads(tree.read_text())
        doc["root"]["leaf"]["lat"] = "ZERO"
        tree.write_text(json.dumps(doc))
        e = arms.UnifiedContingencyExecutor.from_reset_config(cfg)
        e.enable_v42_telemetry()
        e.machine.phase = ManeuverPhase.COMMITTED
        e.preparation = arms._Preparation(lattice.GRID[4], 1_450_000_000, 13., 0., 0.,
                                          braking_ns=1_450_000_000, override_s=.85)
        e.owner_leaf = e.tree.ownership.update("COMMITTED", "0")
        return e

    @staticmethod
    def _observation(tick, rears, occluded=False, van_gap=20.):
        # With the offset and yaw from _step even the nominal revision fails.
        ego = dict(_step(tick, geometry=True)["ego"], ego_box_offset_x_m=0.,
                   ego_box_offset_y_m=0., ego_box_yaw_rad=0., relative_heading_rad=0.)
        if occluded:
            # At 20 m a standard successor can still stop after reveal.
            front = [dict(kind="occluder", gap_m=van_gap, lateral_m=2.4, speed_mps=0.)]
        else:
            front = [dict(kind="pedestrian", gap_m=13.24, lateral_m=0., speed_mps=0.)]
        rear = [dict(kind="vehicle", gap_m=g, speed_mps=s) for g, s in rears]
        return TrackSObservation.from_step(make_step(tick*50_000_000, ego, front, rear, [], [[10., 0.]], []))

    def _drive(self, rev, hand, rears, occluded):
        with TemporaryDirectory() as directory:
            executor = self._owned(directory, rev, hand)
        for i in range(30):
            executor._record_front(self._observation(i, rears, occluded))
        before = executor.preparation
        results = []
        for i in (30, 31):
            obs = self._observation(i, rears, occluded)
            receipt = executor.evaluate(obs, Command(0., 0., 0.))
            executor.advance(receipt.u_applied)
            state = executor.last_v42_telemetry
            if rev:
                self.assertEqual(executor.tree.ownership.revision_count, 1)
                self.assertEqual(executor.tree.ownership.revision_history, ("0", ""))
                self.assertEqual(executor.revision_applied, i == 30)
                if occluded:
                    self.assertEqual(executor.preparation.revision.target_contract_id, "dv3/y0/full")
                    for field in ("start_ns", "a0", "v0", "y0", "braking_ns", "override_s"):
                        self.assertEqual(getattr(before, field), getattr(executor.preparation, field))
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                else:
                    # At 13.24 m even immediate full braking fails. Never
                    # retain a nominally earned but unexecutable revision.
                    self.assertIsNone(executor.preparation)
                    self.assertEqual(receipt.u_selected.brake, 1.)
                    self.assertFalse(executor.physically_feasible)
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -.0225)
                if i == 30:
                    expected = "dv3/y0/full" if occluded else "dv1/y0/early"
                    self.assertEqual(executor._revision_decision.overlay.target_contract_id, expected)
                    self.assertIs(state["physical_checks"]["front_ok"], occluded)
                    self.assertIsNone(state["revision"]["j_keep"])
                    self.assertTrue(all(row.target.lateral == 0. for row in executor._revision_decision.evaluations))
                    self.assertEqual(executor._revision_decision.best_eval.evidence_s, -.05)
            elif i == 30:
                self.assertIs(state["physical_checks"]["front_ok"], occluded)
                fallback = None if occluded else "SHARED_MONITOR"
                self.assertEqual(executor.protective_handoff_mode, fallback if hand else None)
                if hand and occluded:
                    self.assertFalse(executor.monitor_record["override_applied"])
                    self.assertEqual(receipt.u_selected, receipt.u_proposed)
                    self.assertGreater(receipt.u_selected.brake, 0.)
            results.append((receipt, executor.telemetry(causal_state=True), state, executor._revision_decision))
        return results

    def test_occluded_revision_cannot_credit_a_stop_before_reveal(self):
        # The old 14 m case earned dv1/y0/early only by braking at 0.8 s.
        for hand in (False, True):
            with TemporaryDirectory() as directory:
                executor = self._owned(directory, True, hand)
            for tick in range(30):
                executor._record_front(self._observation(tick, (), True, 14.))
            executor.evaluate(self._observation(30, ((40., 11.),), True, 14.), Command(0., 0., 0.))
            decision = executor._revision_decision
            self.assertTrue(decision.complete)
            self.assertFalse(decision.activate)
            self.assertEqual(executor.tree.ownership.revision_count, 0)
            row = decision.evaluations[0]
            self.assertEqual(row.target.contract_id, "dv1/y0/early")
            self.assertAlmostEqual(row.switch_s, 1.4)
            self.assertLess(row.front_margin, -6.)
            self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
            self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)

    def test_c00_c10_c01_c11_single_and_multi_rear(self):
        def exact(value):
            if is_dataclass(value):
                return exact(asdict(value))
            if isinstance(value, dict):
                return tuple((k, exact(v)) for k, v in value.items())
            if isinstance(value, (list, tuple)):
                return tuple(map(exact, value))
            if isinstance(value, float):
                return struct.pack("!d", value)
            return (type(value), value)

        for rev, hand, count, occluded in product((False, True), (False, True), (1, 2), (False, True)):
            rears = ((40., 11.), (45., 14. if occluded else 15.))[:count]
            with self.subTest(revision=rev, handoff=hand, rears=count, occluded=occluded):
                with lattice.use_lattice_backend("python_reference"):
                    expected = exact(self._drive(rev, hand, rears, occluded))
                with lattice.use_lattice_backend("c99_lattice_v1"):
                    self.assertEqual(exact(self._drive(rev, hand, rears, occluded)), expected)

    def test_empty_or_exhausted_leaf_skips_the_bank(self):
        for mask, contract in ((0, lattice.GRID[4]), (1, lattice.GRID[23]), ((1 << 28) - 1, lattice.GRID[23])):
            with TemporaryDirectory() as directory:
                executor = self._owned(directory, True, False)
            executor.preparation = replace(executor.preparation, contract=contract)
            for tick in range(30):
                executor._record_front(self._observation(tick, ()))
            original = executor._lattice

            def route(*args):
                candidate = original(*args)
                self.assertEqual(executor.route_status, "REQUEST")
                self.assertTrue(executor._bound and executor.history_ready)
                executor.mask = mask
                return candidate

            with (patch.object(executor, "_lattice", side_effect=route),
                  patch.object(arms, "evaluate_owned_revision_bank") as bank):
                executor.evaluate(self._observation(30, ()), Command(0., 0., 0.))
            bank.assert_not_called()
            self.assertIsNone(executor._revision_decision)

    def test_cold_or_stale_observations_cannot_revise(self):
        for absent in ("history", "front", "speed", "rear"):
            with TemporaryDirectory() as directory:
                executor = self._owned(directory, True, False)
            if absent != "history":
                for i in range(30):
                    executor._record_front(self._observation(i, ()))
            obs = self._observation(30, ())
            obs = replace(obs, packets=tuple(replace(p, capture_ns=0) if p.sensor == absent else p
                                              for p in obs.packets))
            executor.evaluate(obs, Command(0., 0., 0.))
            self.assertIsNone(executor._revision_decision)
            self.assertEqual(executor.tree.ownership.revision_count, 0)


class TestCombinedProfile(unittest.TestCase):
    def test_delayed_original_start_is_a_jerk_knot(self):
        p = CombinedProfile(2.5, 13., 0., 0., .1, 1., .5, .15, 0., .95, .5, -.15)
        self.assertIn(.1, p.knots)
        extrema = combined_profile_extrema(p)
        self.assertAlmostEqual(extrema.max_jerk, 10.49715701997376)
        self.assertFalse(extrema.ok(lattice.KinematicEnvelope()))

    def test_extrema_and_displacement_against_dense_independent_profiles(self):
        for p in (
            CombinedProfile(2.2, 2.1, .5, .1, -.3, 2.5, 1., .25, .25, 1.95, 1.5, -.23),
            CombinedProfile(1.875, 7., -.2, .1, -.625, 1.5, 1., .15, 1., .875, 1., .1),
            CombinedProfile(1.25, 13., 0., 0., -1.25, 1.5, 1., .15, .25, 1., 2., .1),
            CombinedProfile(2.5, 4., .3, .1, 0., 2.5, 1., .4, 0., 2.5, 2., -.4),
            CombinedProfile(1.5, 4., .6, .1, -1., 2.5, 1., .4, -.5, 1., 2., -.25),
        ):
            with self.subTest(profile=p):
                extrema = combined_profile_extrema(p)
                expected = (-extrema.min_v, -extrema.min_a_long, extrema.max_a_long,
                            extrema.max_abs_a_lat, extrema.max_abs_j_long, extrema.max_abs_j_lat)
                maximum = np.full(6, -np.inf)
                distance = 0.
                for a, b in zip(p.knots, p.knots[1:]):
                    def samples(t):
                        v, acc = p.v_anchor + p.a_anchor*t, np.full_like(t, p.a_anchor)
                        jerk, lat_acc, lat_jerk = np.zeros((3, len(t)))
                        for start, duration, dv, dy in ((p.start0, p.duration0, p.dv0, p.lat0),
                                                        (p.start1, p.duration1, p.dv1, p.lat1)):
                            u = np.clip((t-start)/duration, 0., 1.)
                            v -= dv*(6*u**5 - 15*u**4 + 10*u**3)
                            acc -= dv*(30*u**4 - 60*u**3 + 30*u**2)/duration
                            curvature = (120*u**3 - 180*u**2 + 60*u)/duration**2
                            jerk -= dv*curvature
                            lat_acc += dy*curvature
                            if start < b and start + duration > a:
                                lat_jerk += dy*(360*u**2 - 360*u + 60)/duration**3
                        return np.array([-v, -acc, acc, abs(lat_acc), abs(jerk), abs(lat_jerk)])

                    grid = np.linspace(a, b, 10000)
                    values = samples(grid)
                    # Refine each sampled peak locally so grid spacing does not dominate error.
                    for j, i in enumerate(values.argmax(axis=1)):
                        local = np.linspace(grid[max(0, i-1)], grid[min(9999, i+1)], 10000)
                        maximum[j] = max(maximum[j], values[j, i], samples(local)[j].max())
                    # Composite Simpson 3/8 on each polynomial piece.
                    v = -values[0]
                    distance += (b-a)/9999 * .375 * (v[0]+v[-1] + 2*v[3:-1:3].sum()
                                                      + 3*(v[1:-1:3].sum() + v[2:-1:3].sum()))
                    self.assertAlmostEqual(p.x(b), distance, delta=1.e-10)
                np.testing.assert_allclose(maximum, expected, atol=1.e-10, rtol=0.)
                self.assertAlmostEqual(p.x(p.T+.75), distance + .75*p.v(p.T), delta=1.e-10)
                self.assertEqual(p.v(p.T+.75), p.v(p.T))

    def test_reanchor_both_clocks_and_drop_only_steering(self):
        scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=10., a0=-3., y0=.1),
                                      lattice.CorridorObstacle(50., 51., 3., 4.))
        q = lattice.PreventiveContract("owned", 1., .15, .6)
        rev = RevisionOverlay(1_250_000_000, 2.25, 1., .1, "stronger", "11")
        prep = SimpleNamespace(start_ns=1_000_000_000, a0=0., contract=q,
                               revision=rev, lateral_dropped=False)
        p = combined_profile(scene, prep, .75)
        self.assertEqual((p.start0, p.start1, p.T), (-.75, -.5, 1.75))
        np.testing.assert_allclose((p.x(0.), p.v(0.), p.a_long(0.), p.y(0.)),
                                   (0., 10., -3., .1), atol=1.e-14, rtol=0.)
        prep.lateral_dropped = True
        straight = combined_profile(scene, prep, .75)
        t = np.arange(61)*.05
        np.testing.assert_array_equal(p.x(t), straight.x(t))
        np.testing.assert_array_equal(p.v(t), straight.v(t))
        np.testing.assert_array_equal(straight.y(t), .1)
        self.assertEqual(combined_profile(scene, prep, 3.).v(.5), 10.)

    def test_all_relative_turns_and_dynamic_bounds(self):
        p = CombinedProfile(2.5, 8., 1., 0., 0., .75, .8, .15, .8, .75, .8, -.15)
        roots = p.relative_roots(0., 2.5, 8.01, 0.)
        self.assertEqual(len(roots), 5)
        np.testing.assert_allclose(p.v(np.array(roots)), 8.01, atol=1.e-13, rtol=0.)
        lateral = sorted(set(p.lateral_critical(.01)) - set(p.knots))
        self.assertEqual(len(lateral), 2)
        np.testing.assert_allclose(p.y_dot(np.array(lateral)), .01, atol=1.e-13, rtol=0.)
        self.assertAlmostEqual(p.relative_roots(2.5, 4., p.v(2.5)+3., -1.)[0], 3.)
        e = lattice.KinematicEnvelope()
        self.assertFalse(combined_profile_extrema(p).ok(e))
        self.assertTrue(combined_profile_extrema(replace(p, lat0=0., lat1=0.)).ok(e))
        self.assertFalse(combined_profile_extrema(replace(p, v_anchor=.01, a_anchor=0.)).ok(e))
        # Both component jerks are individually below the bound. The overlap fails.
        single = CombinedProfile(1.5, 8., 0., 0., 0., 1.5, 1.5, 0.)
        coupled = replace(single, start1=0., duration1=1.5, dv1=1.5)
        strict = replace(e, j_max=6.)
        self.assertTrue(combined_profile_extrema(single).ok(strict))
        self.assertFalse(combined_profile_extrema(coupled).ok(strict))

    def test_strengthening_domain(self):
        q = lattice.PreventiveContract("owned", 1., .15, .6)
        self.assertFalse(is_strengthening(q, replace(q, delta_v=.5)))
        self.assertFalse(is_strengthening(q, replace(q, delta_v=3.01)))
        self.assertFalse(is_strengthening(q, replace(q, delta_v=2., lateral=-.15)))
        self.assertFalse(is_strengthening(q, replace(q, lateral=.4)))
        self.assertTrue(is_strengthening(q, replace(q, delta_v=3.)))
        self.assertTrue(is_strengthening(replace(q, lateral=0.), q))


class ProtectiveHandoffTests(unittest.TestCase):
    @staticmethod
    def observation(*, gap=30., y=4., half=1.8, blocked=False, rears=(), valid=True, tick=15):
        ego = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
                   speed_limit_mps=13., curvature_inv_m=0., red_light_stop_dist_m=None,
                   lane_width_m=2.*half, left_boundary_m=-half, right_boundary_m=half,
                   relative_heading_rad=0., ego_half_length_m=2.25, ego_half_width_m=.9,
                   ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0., geometry_valid=valid)
        front = [dict(kind="vehicle", gap_m=gap, speed_mps=0., lateral_m=y)]
        rear = [dict(kind="vehicle", gap_m=g, speed_mps=13.) for g in rears]
        side = [dict(kind="vehicle", gap_m=2., speed_mps=13., lateral_m=2.)] if blocked else []
        return arms.TrackSObservation.from_step(make_step(tick*50_000_000, ego, front, rear, side, [], []))

    @staticmethod
    def executor():
        executor = arms.UnifiedContingencyExecutor(
            "B5", monitor_version="predictive_v1", lane_verifier_version="actual_v1",
            enable_protective_handoff=True)
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.preparation = arms._Preparation(arms.GRID[18], 0, 13., 0., 0., override_s=1.5)
        return executor

    def test_keep_longitudinal_drops_only_the_vetoed_shift(self):
        # The lead intersects the +0.4 m shift. With either a narrow lane or
        # a blocked side, the straight 2 m/s brake can continue on its clock.
        base = arms.Command(0., .1, 0.)
        for options, steer in ((dict(half=1.3), .1), (dict(blocked=True), 0.)):
            with self.subTest(options=options):
                executor = self.executor()
                prep = executor.preparation
                obs = self.observation(y=2.2, **options)
                expected = prep.command(obs, base, executor.config)
                self.assertGreater(expected.brake, 0.)
                receipt = executor.evaluate(obs, base)
                self.assertFalse(executor._physical_checks["front_ok"])
                self.assertEqual(receipt.arbitration_reason, "protective_handoff_keep_longitudinal")
                self.assertEqual(receipt.u_selected, replace(expected, steer=steer))
                self.assertEqual(executor.preparation, replace(prep, lateral_dropped=True))
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                self.assertTrue(executor.physically_feasible)
                executor.advance(receipt.u_applied)
                obs = self.observation(tick=16)
                next_tick = executor.evaluate(obs, base)
                self.assertEqual(next_tick.u_selected, replace(prep.command(obs, base, executor.config),
                                                               steer=base.steer))

    def test_bounded_decel_rechecks_front_and_inflight_commands(self):
        # Both suffixes hit the lead. Four queued throttle ticks veto -3 m/s².
        for throttle, decel in ((0., 3.), (1., 4.5)):
            with self.subTest(throttle=throttle):
                executor = self.executor()
                for _ in range(4):
                    executor.advance(arms.Command(throttle, 0., 0.))
                obs = self.observation(gap=31., y=0., blocked=True)
                scene = arms.observation_to_scene_geometry(
                    obs, executor.config, rear_mode=executor.rear_mode, lane_verifier_version="actual_v1")
                self.assertFalse(executor._front_solid_check(obs, scene, executor.preparation))
                self.assertFalse(executor._front_solid_check(
                    obs, scene, replace(executor.preparation, lateral_dropped=True)))
                receipt = executor.evaluate(obs, arms.Command(0., .1, 0.))
                self.assertEqual(receipt.arbitration_reason, "protective_handoff_bounded_decel")
                self.assertEqual(receipt.u_selected, arms.Command(0., 0., decel / 8.))
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                self.assertIsNone(executor.preparation)
                self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
                self.assertFalse(executor.monitor_record["override_applied"])

    def test_rear_veto_rejects_keep_and_verifies_a_release(self):
        executor = self.executor()
        executor.enable_v42_telemetry()
        obs = self.observation(rears=(8., 20.), blocked=True)
        receipt = executor.evaluate(obs, arms.Command(.2, .1, 0.))
        self.assertEqual(receipt.arbitration_reason, "protective_handoff_yield_release")
        self.assertEqual(receipt.u_selected, arms.Command(0., 0., 0.))
        self.assertEqual(executor.protective_handoff_mode, "YIELD_RELEASE")
        self.assertIsNone(executor.preparation)
        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
        self.assertGreaterEqual(executor.rear_margin_m, 0.)
        failed = executor.last_v42_telemetry["failure_attribution"]["failed_constraints"]
        self.assertIn("side_ok", failed)
        self.assertIn("rear_ok", failed)
        executor.advance(receipt.u_applied)
        for tick in (16, 17):
            receipt = executor.evaluate(self.observation(rears=(8., 20.), blocked=True, tick=tick),
                                        Command(.2, .1, 0.))
            self.assertEqual(receipt.u_selected.steer, 0.)
            executor.advance(receipt.u_applied)

    def test_keep_rechecks_a_stronger_executable_base_command(self):
        executor = self.executor()
        executor.preparation = replace(executor.preparation, continuation_mode="YIELD_RELEASE")
        obs = self.observation(rears=(10.,), blocked=True)
        executor.evaluate(obs, Command(0., 0., 1.))
        self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
        executor = self.executor()
        executor.preparation = replace(executor.preparation, contract=lattice.GRID[6], a0=2.,
                                       braking_ns=200_000_000, continuation_mode="YIELD_RELEASE")
        obs = replace(obs, ego=dict(obs.ego, accel_mps2=2.),
                      visible_rear_tracks=(dict(obs.visible_rear_tracks[0], gap_m=3., speed_mps=14.),))
        executor.evaluate(obs, Command(0., 0., 0.))
        self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")

    def test_release_verification_is_bitwise_stable_across_backends(self):
        for rears in ((8.,), (8., 20.)):
            with self.subTest(rears=rears):
                obs = self.observation(rears=rears, blocked=True)
                results = []
                for backend in ("python_reference", "c99_lattice_v1"):
                    with lattice.use_lattice_backend(backend):
                        executor = self.executor()
                        receipt = executor.evaluate(obs, arms.Command(.2, .1, 0.))
                        self.assertEqual(executor.protective_handoff_mode, "YIELD_RELEASE")
                        results.append((receipt, executor.telemetry(causal_state=True),
                                        executor.rear_margin_m.hex(), executor.rear_min_gap_m.hex()))
                self.assertEqual(*results)

    def test_handoff_fails_closed_on_missing_evidence_and_unsafe_base_brake(self):
        for failure in ("geometry", "front", "speed", "rear", "strong_base", "unsettled"):
            with self.subTest(failure=failure):
                executor = self.executor()
                obs = self.observation(blocked=True, valid=failure != "geometry",
                                       rears=(8.,) if failure in ("strong_base", "unsettled") else ())
                packets = tuple(replace(p, capture_ns=0) if p.sensor == failure else p for p in obs.packets)
                obs = replace(obs, packets=packets)
                base = arms.Command(0., 0., 1. if failure == "strong_base" else 0.)
                if failure == "unsettled":
                    # The bank contains an unresolved continuous-follower row.
                    def unsettled(obs, config, profiles, history):
                        margins = [2.] * len(profiles)
                        margins[-1] = -math.inf
                        return margins

                    with patch.object(arms, "_monitor_rear_margins", side_effect=unsettled):
                        executor.evaluate(obs, base)
                else:
                    executor.evaluate(obs, base)
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(executor.protective_handoff_mode, "PHYSICAL_FALLBACK")
                self.assertIsNone(executor.preparation)

    def test_shared_monitor_has_final_authority(self):
        executor = self.executor()
        for _ in range(4):
            executor.advance(arms.Command(1., 0., 0.))
        # Without the in-flight commands the firmest bounded brake would fit.
        obs = self.observation(gap=21.6, y=0., blocked=True)
        receipt = executor.evaluate(obs, arms.Command(0., 0., 0.))
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertEqual(executor.protective_handoff_mode, "SHARED_MONITOR")
        self.assertEqual(receipt.u_selected.brake, 1.)
        self.assertTrue(executor.monitor_record["override_applied"])

        # A second moving track vetoes KEEP_LONGITUDINAL before the
        # shared monitor applies emergency braking.
        executor = self.executor()
        obs = self.observation(gap=8., blocked=True)
        secondary = dict(kind="vehicle", gap_m=12., speed_mps=1., lateral_m=0.)
        obs = arms.TrackSObservation.from_step(make_step(
            obs.decision_ns, obs.ego, [*obs.visible_front_tracks, secondary],
            [], list(obs.visible_side_tracks), [], []))
        receipt = executor.evaluate(obs, arms.Command(0., .1, 0.))
        self.assertEqual(executor.protective_handoff_mode, "SHARED_MONITOR")
        self.assertIsNone(executor.preparation)
        self.assertTrue(executor.emergency_active)
        self.assertLess(receipt.u_proposed.brake, 1.)
        self.assertEqual(receipt.u_selected, arms.Command(0., 0., 1.))
        self.assertTrue(executor.monitor_record["override_applied"])


class TestContactSeverity(unittest.TestCase):
    @staticmethod
    def _run(ticks=50, start=100):
        def event(tick, actor, impulse):
            return dict(frame=start + tick, actor_id=7, other_actor_id=actor, normal_impulse=impulse)

        hits = [event(3, 8, [-3., -4., 0.]), event(3, 9, [3., 4., 0.]),
                event(7, 11, [0., 0., 2.]), event(12, 17, [0., 0., -1.]),
                event(42, 8, [2., 0., 0.]), event(43, 8, [100., 0., 0.])]
        del hits[1]["actor_id"]
        reciprocal = dict(frame=start + 2, actor_id=8, other_actor_id=7, normal_impulse=[10., 0., 0.])
        return dict(timeline=dict(observation_start_frame=start), actors=dict(ego=7, pedestrian=8, cross=9, rear=11),
                    collisions=[reciprocal] + [hit for hit in hits if hit["frame"] < start + ticks],
                    scene_contacts=[reciprocal], decisions=[dict(frame=start + i) for i in range(ticks)],
                    snapshots=[dict(frame=start + tick, actors=[dict(actor_id=7, vx=v, vy=8., vz=0.),
                                                               dict(actor_id=8, vx=3., vy=4., vz=0.)])
                               for tick, v in ((1, 7.), (3, 0.), (2, 6.))])

    def test_ego_only_half_open_window_role_totals_and_preimpact_velocities(self):
        run = self._run()
        untouched = copy.deepcopy(run)
        report = extract_contact_severity(run)
        self.assertEqual(run, untouched)
        run["collisions"].reverse()
        self.assertEqual(report, extract_contact_severity(run))
        self.assertEqual(report["schema"], "hc-contact-severity/1")
        self.assertEqual(report["first_tick"], 3)
        self.assertEqual(report["followup_ticks"], 46)
        self.assertTrue(report["window_complete"])
        self.assertEqual(report["event_count"], 5)
        self.assertEqual(report["occupied_frames"], 4)
        self.assertEqual(report["recontact_count"], 2)
        self.assertEqual(report["i_max"], 5.)
        self.assertEqual(report["i_sum"], math.fsum([5., 5., 2., 1., 2.]))
        self.assertEqual(report["i_net"], math.hypot(2., 0., 1.))
        self.assertFalse(any(report["censoring"].values()))
        self.assertEqual(report["pre_contact_ego_speed_mps"], 10.)
        self.assertEqual(report["pre_contact_ego_velocity_mps"], [6., 8., 0.])
        self.assertEqual(report["pre_contact_other_velocity_mps"], [3., 4., 0.])
        self.assertEqual(report["unit_normal"], [.6, .8, 0.])
        self.assertEqual(report["closing_speed_mps"], 5.)
        roles = report["by_role"]
        self.assertEqual({k: row["i_sum"] for k, row in roles.items()},
                         dict(pedestrian=7., vehicle=5., rear=2., external=1.))
        self.assertEqual(roles["pedestrian"]["recontact_count"], 1)
        self.assertEqual(extract_contact_severity(run, separation_ticks=5)["recontact_count"], 1)

    def test_precise_cancelling_impulses_and_uncontaminated_tracks(self):
        run = self._run(8)
        run["snapshots"] = []
        run["decisions"][2]["observation"] = dict(
            ego=dict(velocity_mps=[7., 4., 0.]),
            visible_front_tracks=[dict(actor_id=8, velocity_mps=[2., 0., 0.])])
        run["decisions"][3]["observation"] = dict(ego=dict(speed_mps=100.))
        for hit, value in zip(run["collisions"][1:], (1e18, 1., -1e18)):
            hit["normal_impulse"] = [value, 0., 0.]
        result = extract_contact_severity(run)
        self.assertEqual(result["i_net"], 1.)
        self.assertEqual(result["pre_contact_ego_speed_mps"], math.hypot(7., 4., 0.))
        self.assertEqual(result["closing_speed_mps"], -5.)

    def test_missing_impulse_vector_and_speed_are_censored(self):
        run = self._run(7)
        run["snapshots"] = []
        run["decisions"][2]["observation"] = dict(ego=dict(speed_mps=6.))
        hit = run["collisions"][1]
        del hit["normal_impulse"]
        hit["impulse_norm"] = 6.
        report = extract_contact_severity(run)
        self.assertEqual((report["i_max"], report["i_sum"], report["i_net"]), (6., 11., None))
        self.assertEqual((report["missing_vector_count"], report["missing_impulse_count"]), (1, 0))
        self.assertEqual(report["pre_contact_ego_speed_mps"], 6.)
        self.assertIsNone(report["closing_speed_mps"])
        for key in ("i_net", "window", "closing_speed", "ego_velocity", "other_velocity"):
            self.assertTrue(report["censoring"][key])
        del hit["impulse_norm"]
        comparison = compare_contact_severity(self._run(), run)
        self.assertEqual(comparison["cand"]["missing_impulse_count"], 1)
        self.assertIsNone(comparison["deltas"]["i_sum"]["absolute"])
        self.assertIsNone(comparison["deltas"]["i_max"]["absolute"])

    def test_matched_window_relative_to_each_onset_and_missing_contact(self):
        ref, cand = self._run(), self._run(8, start=200)
        cand["collisions"][3]["normal_impulse"] = [0., 0., 5.]
        comparison = compare_contact_severity(ref, cand)
        self.assertEqual(comparison["matched_window_ticks"], 5)
        self.assertTrue(comparison["censoring"]["cand_window"])
        self.assertFalse(comparison["censoring"]["ref_window"])
        self.assertEqual(comparison["ref"]["i_sum"], 12.)
        self.assertEqual(comparison["deltas"]["i_sum"], dict(absolute=3., relative=.25))
        self.assertEqual(comparison["by_role"]["rear"]["deltas"]["i_net"], dict(absolute=3., relative=1.5))
        self.assertIsNone(comparison["deltas"]["recontact_count"]["relative"])
        cand["collisions"] = cand["collisions"][:1]
        comparison = compare_contact_severity(ref, cand)
        self.assertEqual(comparison["matched_window_ticks"], 0)
        self.assertTrue(comparison["censoring"]["unmatched"])
        self.assertIsNone(comparison["cand"]["first_tick"])
        self.assertIsNone(comparison["deltas"]["i_sum"]["absolute"])
        json.dumps(comparison, allow_nan=False)

    def test_sentinel_strict_repeat_noise_and_two_measure_threshold(self):
        ref, repeat = self._run(), self._run()
        repeat["collisions"][3]["normal_impulse"] = [0., 0., 2.5]
        sentinel = calibrate_severity_sentinel([(repeat, ref), (ref, ref)])
        self.assertEqual(sentinel["schema"], SCHEMA)
        self.assertEqual(sentinel["tolerances"]["i_sum"], .5)
        self.assertEqual(sentinel["tolerances"]["i_max"], 0.)
        single, worse = self._run(), self._run()
        single["collisions"][3]["normal_impulse"] = [0., 0., 3.]
        single["collisions"][4]["normal_impulse"] = [0., 0., -2.]
        worse["collisions"][3]["normal_impulse"] = [0., 0., 6.]
        worse["episode_id"] = "candidate"
        result = evaluate_severity_sentinel([(ref, repeat), (ref, single), (ref, worse)], sentinel)
        self.assertEqual(result["episodes"][0]["deteriorated_metrics"], [])
        self.assertEqual(result["episodes"][1]["deteriorated_metrics"], ["i_sum"])
        self.assertEqual(result["flagged_episodes"], ["candidate"])
        self.assertIn("injury", result["disclaimer"])
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            evaluate_severity_sentinel([], sentinel, window_ticks=1)
        with self.assertRaises(ValueError):
            calibrate_severity_sentinel([])

    def test_reject_invalid_ticks_and_nonfinite_vectors(self):
        with self.assertRaises(ValueError):
            extract_contact_severity(self._run(), window_ticks=False)
        with self.assertRaises(ValueError):
            extract_contact_severity(self._run(), separation_ticks=0)
        run = self._run()
        run["collisions"][1]["normal_impulse"][0] = math.nan
        with self.assertRaises(ValueError):
            extract_contact_severity(run)
