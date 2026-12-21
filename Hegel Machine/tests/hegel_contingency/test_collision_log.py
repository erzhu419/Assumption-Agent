"""Fake CARLA events exercise the recorder only, without a simulator."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest import TestCase

from hegel_contingency.collision_log import CollisionLog, RawCollision


def event(frame=30, other_id=21):
    return SimpleNamespace(
        frame=frame,
        timestamp=frame * 0.05,
        actor=SimpleNamespace(id=10, speed=0.0),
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
