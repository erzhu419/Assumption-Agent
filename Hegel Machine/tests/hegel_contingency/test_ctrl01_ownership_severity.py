"""Regression tests for bounded ownership, contact clocks and DEV severity."""
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import unittest

from hegel_contingency.contact_severity import (
    calibrate_severity_sentinel, compare_contact_severity,
    evaluate_severity_sentinel, extract_contact_severity,
)
from hegel_contingency.tree_runtime import ManeuverOwnershipTracker, RouteDecision


class OwnershipTest(unittest.TestCase):
    def test_replace_preserves_and_validates_the_immutable_cap(self):
        for tracker in (ManeuverOwnershipTracker(), ManeuverOwnershipTracker(max_revisions=2)):
            copy = replace(tracker)
            self.assertEqual(copy, tracker)
            with self.assertRaises(AttributeError):
                copy.max_revisions = 3
            with self.assertRaises(AttributeError):
                del copy.max_revisions
            with self.assertRaises(ValueError):
                replace(tracker, max_revisions=0)

    def test_cap_is_positive_immutable_and_cannot_be_widened(self):
        for invalid in (True, False, None, 0, -1, 1., "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ManeuverOwnershipTracker(max_revisions=invalid)
        tracker = ManeuverOwnershipTracker()
        self.assertEqual(tracker.max_revisions, 1)
        with self.assertRaises(AttributeError):
            tracker.max_revisions = 2
        tracker.update("PREPARING", "0")
        tracker.revise("1")
        with self.assertRaises(ValueError):
            tracker.revise("00", max_revisions=2)
        self.assertEqual(tracker.revision_history, ("0", "1"))
        tracker.update("BASE")
        self.assertEqual(tracker.max_revisions, 1)

    def test_empty_request_cannot_start_or_transfer_ownership(self):
        empty = RouteDecision("1", 0, 0, 0, "REQUEST", ())
        for phase in ("PREPARING", "COMMITTED"):
            tracker = ManeuverOwnershipTracker()
            with self.assertRaises(ValueError):
                tracker.update(phase, empty)
            self.assertTrue(tracker.can_start)
            tracker.update(phase, "0")
            with self.assertRaises(ValueError):
                tracker.revise(empty)
            self.assertEqual((tracker.owner_leaf_path, tracker.revision_count), ("0", 0))


def _run(frame=117, ego_v=7., other_v=-3.):
    return dict(timeline=dict(observation_start_frame=100), actors=dict(ego=1, cross=2),
                decisions=[dict(frame=i) for i in range(100, 120)],
                collisions=[dict(frame=118, actor_id=1, other_actor_id=2,
                                 normal_impulse=[-10., 0., 0.])],
                snapshots=[dict(frame=frame, actors=[
                    dict(actor_id=1, velocity_mps=[ego_v, 0., 0.]),
                    dict(actor_id=2, velocity_mps=[other_v, 0., 0.])])])


class SeverityTest(unittest.TestCase):
    def test_both_sensor_logs_obey_the_trajectory_horizon(self):
        for log in ("collisions", "scene_contacts"):
            run = _run()
            run[log] = [dict(run["collisions"][0], frame=121)]
            with self.subTest(log=log), self.assertRaisesRegex(ValueError, "horizon"):
                extract_contact_severity(run)
            with self.assertRaisesRegex(ValueError, "horizon"):
                compare_contact_severity(_run(), run)

    def test_stale_and_impact_frame_velocities_are_censored(self):
        for frame in (100, 115, 118, 119):
            with self.subTest(frame=frame):
                result = extract_contact_severity(_run(frame))
                self.assertTrue(result["velocity_stale_censored"])
                for key in ("pre_contact_ego_speed_mps", "pre_contact_ego_velocity_mps",
                            "pre_contact_other_velocity_mps", "closing_speed_mps"):
                    self.assertIsNone(result[key])
        for stale_actor in (1, 2):
            run = _run()
            del run["snapshots"][0]["actors"][stale_actor - 1]
            run["snapshots"].extend(_run(100)["snapshots"])
            result = extract_contact_severity(run)
            self.assertTrue(result["velocity_stale_censored"])
            self.assertIsNone(result["closing_speed_mps"])

    def test_signed_head_on_closing_and_separating(self):
        for frame in (116, 117):
            for direction in (1., -1.):
                result = extract_contact_severity(_run(frame, 7. * direction, -3. * direction))
                self.assertFalse(result["velocity_stale_censored"])
                self.assertEqual(result["unit_normal"], [1., 0., 0.])
                self.assertEqual(result["closing_speed_mps"], 10. * direction)

    def test_closing_requires_a_common_fresh_sample(self):
        run = _run(117, ego_v=8.)
        run["snapshots"][0]["actors"].pop()
        run["snapshots"].extend(_run(116)["snapshots"])
        self.assertEqual(extract_contact_severity(run)["closing_speed_mps"], 10.)
        del run["snapshots"][1]["actors"][0]
        self.assertIsNone(extract_contact_severity(run)["closing_speed_mps"])

    def test_calibration_requires_paired_contacts(self):
        hit, clear = _run(), dict(_run(), collisions=[])
        controls = [(clear, clear), (hit, clear), (clear, hit)]
        for usable in (0, 1):
            sentinel = calibrate_severity_sentinel(controls + [(hit, hit)] * usable)
            self.assertEqual(sentinel["n_usable_contact_pairs"], usable)
            self.assertEqual(sentinel["calibration_status"],
                             "CALIBRATED" if usable else "UNAVAILABLE_NO_CONTACT_CONTROLS")
            report = evaluate_severity_sentinel([(hit, hit)], sentinel)
            self.assertIs(report["calibration_available"], bool(usable))
            self.assertFalse(report["flagged"])

    def test_turn9_all_twelve_contact_logs(self):
        def norm(vector):
            return sum(x * x for x in vector).sqrt()

        receipts = Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn9_receipts"
        attempts = json.loads((receipts / "selection16_adjudication_693b47c.json").read_text())
        physics = json.loads((receipts / "selection16_56_59_physics_summary.json").read_text())
        checked = set()
        for row in attempts["all_attempt_records"]:
            episode, policy = row["episode_id"], row["policy_name"]
            if episode not in ("56/E/exogenous", "59/E/exogenous"):
                continue
            with self.subTest(episode=episode, policy=policy):
                # The receipt retains callbacks only. Anchor at contact for
                # windowed impulses and leave absent velocity data censored.
                first = min(row["collisions"], key=lambda event: event["frame"])
                actors = dict(ego=first["actor_id"])
                actors["pedestrian" if episode.startswith("56/") else "cross"] = first["other_actor_id"]
                run = dict(row, actors=actors, timeline=dict(observation_start_frame=first["frame"]))
                result = extract_contact_severity(run)
                expected = physics["episodes"][episode][policy]["col_peak_impulse"]
                self.assertEqual(round(result["i_max"], 4), expected)
                vectors = [tuple(map(Decimal, event["normal_impulse"])) for event in row["collisions"]]
                self.assertAlmostEqual(result["i_sum"], float(sum(map(norm, vectors))), places=9)
                self.assertAlmostEqual(result["i_net"], float(norm(map(sum, zip(*vectors)))), places=9)
                frames = sorted({event["frame"] for event in row["collisions"]})
                self.assertEqual(result["occupied_frames"], len(frames))
                self.assertEqual(result["recontact_count"], sum(b - a > 4 for a, b in zip(frames, frames[1:])))
                self.assertTrue(result["velocity_stale_censored"])
                checked.add((episode, policy))
        self.assertEqual(len(checked), 12)
