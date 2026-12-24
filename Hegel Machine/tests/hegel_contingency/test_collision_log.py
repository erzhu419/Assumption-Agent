"""Fake CARLA events exercise the recorder and observation boundary without a simulator."""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from hegel_contingency.collision_log import CollisionLog, RawCollision

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import run_carla_dev12_matrix as matrix


def event(frame=30, other_id=21, actor_id=10):
    return SimpleNamespace(
        frame=frame,
        timestamp=frame * 0.05,
        actor=SimpleNamespace(id=actor_id, speed=0.0),
        other_actor=SimpleNamespace(id=other_id),
        normal_impulse=SimpleNamespace(x=12.25, y=-4.0, z=0.5),
    )


class CollisionLogTest(TestCase):
    def test_stationary_ego_and_copy_by_value(self):
        log = CollisionLog("root-7/D")
        hit = event()
        log(hit)
        hit.other_actor.id = 999
        hit.normal_impulse.x = 0.0
        row, = log.snapshot()
        self.assertEqual(row, RawCollision("root-7/D", 30, 1.5, 10, 21, (12.25, -4.0, 0.5)))
        with self.assertRaises(FrozenInstanceError):
            row.frame = 60

    def test_multi_actor_chain_repeats_and_delayed_callbacks(self):
        log = CollisionLog("root-7/B0")
        self.assertEqual(log.snapshot(), ())
        log(event(31, 12))
        earlier = log.snapshot()
        log(event(31, 13))
        log(event(31, 13))
        log(event(30, 12))
        self.assertEqual(len(earlier), 1)
        self.assertEqual(
            [(row.frame, row.other_actor_id) for row in log.snapshot()],
            [(31, 12), (31, 13), (31, 13), (30, 12)],
        )

    def test_missing_other_actor_is_retained_for_review(self):
        log = CollisionLog("root-9/B3")
        hit = event()
        hit.other_actor = None
        log(hit)
        self.assertIsNone(log.snapshot()[0].other_actor_id)

    def test_requires_run_identity(self):
        with self.assertRaises(ValueError):
            CollisionLog("  ")


class SettleContactsTest(TestCase):
    def setUp(self):
        self.run = dict(name="49/R", actors=dict(ego=10, rear=11), origin_m=0., prior_sha256=None,
                        collisions=[], decisions=[])
        harness = SimpleNamespace(api=None, world=Mock(), path=[], sign=1,
                                  args=SimpleNamespace(worker_python="unused"))
        e = self.episode = matrix.fixtures.Episode(harness, self.run)
        e.frame = 100
        e.ego = e.actors["ego"] = Mock()
        e.actors["rear"] = Mock(id=11)
        e.actors["rear"].get_velocity.return_value = SimpleNamespace(x=14., y=0., z=0.)
        e.gap = lambda actor: 18.
        e.sensor = Mock()
        e.log.drain = Mock()
        e.scene_sensors["rear"] = Mock()
        self.rear = e.scene_logs["rear"] = matrix.fixtures.CollisionLog("49/R:rear")
        self.rear.drain = Mock()
        e.position = lambda actor: (56., 0.)

        def drive(step, target_velocities):
            e.frame += 1
            return dict(u_applied=dict(brake=0.))

        e.drive = drive

    def rollout(self):
        obs = dict(ego=dict(accel_mps2=0.))
        with (patch.object(matrix, "_setup", return_value=(Mock(id=1), Mock(id=2))),
              patch.object(matrix, "_corridor_observation", return_value=(obs, {2, 11})),
              patch.object(matrix, "_hazard", return_value=[]),
              patch.object(matrix, "_lane_footprint", return_value=(0., True))):
            return matrix._rollout(self.episode, dict(mechanism="lead_hard_brake"), "R", "exogenous")

    def test_ground_contacts_counted_at_start_and_after_drain(self):
        e = self.episode
        e.log(event(80, 0))
        self.rear(event(82, 0, 11))
        self.rear.drain.side_effect = lambda: self.rear(event(83, 0, 11))
        metrics = self.rollout()
        timeline = self.run["timeline"]
        self.assertEqual(timeline["settle_ground_contacts_cleared"], 2)
        self.assertEqual((e.log.snapshot(), self.rear.snapshot()), ([], []))
        e.close()
        self.assertEqual(timeline["settle_ground_contacts_cleared"], 3)
        self.assertEqual((self.run["collisions"], self.run["scene_contacts"]), ([], []))
        self.assertTrue(matrix._adjudicate(self.run, metrics, {}))
        self.assertEqual(matrix.extract_contact_profile(self.run).event_count, 0)

    def test_spawn_overlap_fails_before_first_decision(self):
        for log, actor, other in ((self.episode.log, 10, 11), (self.rear, 11, 10)):
            with self.subTest(actor=actor):
                log(event(80, 0, actor))
                log(event(94, other, actor))
                before = log.snapshot()
                with self.assertRaisesRegex(RuntimeError, "pre-observation collision"):
                    self.rollout()
                self.assertEqual(self.episode.frame, 100)
                self.assertEqual(log.snapshot(), before)
                log.events.clear()

    def test_late_spawn_overlap_fails_after_cleanup(self):
        self.rollout()
        self.rear.drain.side_effect = lambda: self.rear(event(99, 10, 11))
        with self.assertRaisesRegex(RuntimeError, "pre-observation collision"):
            self.episode.close()
        self.episode.ego.destroy.assert_called_once()
        self.assertEqual(self.run["scene_contacts"][0]["other_actor_id"], 10)

    def calibrate(self, setup_error=None):
        @contextmanager
        def probe(api, client, world, args, root, run, **kwargs):
            self.episode.run = run
            try:
                yield self.episode
            finally:
                self.episode.close()

        args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort="irreversible_legacy")
        with (patch.object(matrix, "_episode", side_effect=probe),
              patch.object(matrix, "_setup", side_effect=setup_error),
              patch.object(matrix, "_corridor_observation", return_value=({}, set()))):
            matrix._canonical_largemap_t0(None, None, None, args, dict(root_id=49), "R", "exogenous",
                                          {}, "digest", {"arm": "B0"}, {})

    def test_calibration_rejects_overlap_before_accepting_t0(self):
        self.episode.log(event(90, 11))
        with self.assertRaisesRegex(RuntimeError, "pre-observation collision"):
            self.calibrate()

    def test_failed_settle_rear_overlap_prevents_calibration_retry(self):
        e = self.episode
        self.rear.drain.side_effect = lambda: self.rear(event(e.frame, 10, 11))
        with self.assertRaisesRegex(RuntimeError, "rear: pre-observation collision at frame 100"):
            self.calibrate(matrix._PhysXT0Mismatch("failed settle"))
        self.rear.drain.assert_called_once()
        e.actors["rear"].destroy.assert_called_once()
        self.assertNotIn("observation_start_frame", e.run["timeline"])
        self.assertEqual(e.run["collisions"], [])
        self.assertEqual(e.run["scene_contacts"][0]["other_actor_id"], 10)

    def test_failed_first_tick_checks_both_sensors_even_with_malformed_ids(self):
        e = self.episode
        e.frame = None
        e.log(event(99, False))
        self.rear(event(100, [], 11))
        with self.assertRaisesRegex(RuntimeError, "collision at frame 99.*rear: pre-observation collision"):
            e.close()
        e.ego.destroy.assert_called_once()
        self.assertIs(e.run["collisions"][0]["other_actor_id"], False)
        self.assertEqual(e.run["scene_contacts"][0]["other_actor_id"], [])

    def test_boundary_and_later_ground_hits_remain_unsafe(self):
        e = self.episode
        e.log(event(100, 0))
        e.log(event(80, 0))
        self.rear(event(100, 0, 11))
        metrics = self.rollout()
        e.log(event(102, 0))
        e.close()
        self.assertEqual(self.run["timeline"]["settle_ground_contacts_cleared"], 1)
        self.assertEqual([row["frame"] for row in self.run["collisions"]], [100, 102])
        self.assertEqual([row["frame"] for row in self.run["scene_contacts"]], [100])
        self.assertFalse(matrix._adjudicate(self.run, metrics, {}))
        profile = matrix.extract_contact_profile(self.run)
        self.assertEqual((profile.first_tick, profile.event_count), (0, 2))

    def drop_ego_at_tick_zero(self):
        e = self.episode
        e.path = [SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(z=10.)))]
        e.ego.get_transform.return_value.location.z = 8.
        e.ego.get_velocity.return_value.z = -6.
        try:
            self.rollout()
        finally:
            e.close()

    def test_ground_thud_cannot_mask_floor_drop(self):
        self.episode.log(event(80, 0))
        with self.assertRaisesRegex(matrix._PhysXT0Mismatch, "tick 0"):
            self.drop_ego_at_tick_zero()
        self.assertEqual(self.run["collisions"], [])
        self.assertEqual(self.run["timeline"]["settle_ground_contacts_cleared"], 1)

    def test_tick_zero_failure_raises_ego_overlap_instead_of_floor_retry(self):
        self.episode.log(event(99, 11))
        with self.assertRaisesRegex(RuntimeError, "pre-observation collision at frame 99"):
            self.drop_ego_at_tick_zero()
        self.assertEqual(self.run["collisions"][0]["other_actor_id"], 11)
