"""Emergency steering arbitration at the actuator boundary."""
from dataclasses import asdict
from itertools import product
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms
from hegel_contingency.contracts import Command
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.track_s import TrackSObservation


EGO = dict(speed_mps=7., accel_mps2=0., yaw_rad=0., lateral_offset_m=0., speed_limit_mps=7.,
           curvature_inv_m=0., red_light_stop_dist_m=None, lane_width_m=3.5,
           left_boundary_m=-1.75, right_boundary_m=1.75, relative_heading_rad=0.,
           ego_half_length_m=2.4, ego_half_width_m=1.05, ego_box_offset_x_m=0.,
           ego_box_offset_y_m=0., ego_box_yaw_rad=0., geometry_source="map", geometry_valid=True)
PHASES = {0: "PREPARING", 5: "COMMITTED", 7: "RECOVERING"}


def observation(tick, *, blocked=False, crossing=False):
    # Losing the front locus on the sixth step after activation initiates the handoff.
    front = [dict(kind="occluder", gap_m=40., lateral_m=3.5, speed_mps=0.)] if tick != 6 else []
    if crossing:
        front = [dict(kind="pedestrian", gap_m=8., lateral_m=2.4, speed_mps=2.4)]
    side = [dict(gap_m=1., lateral_m=-3., speed_mps=7.)] if blocked else []
    return TrackSObservation.from_step(make_step(tick * 50_000_000, EGO, front, [], side, [[10., 0.]], []))


class EmergencySteeringTests(unittest.TestCase):
    def drive(self, tick, trigger, contract_id, *, blocked=False, version="actual_v1", library="v3"):
        executor = arms.UnifiedContingencyExecutor(
            "B5", library_version=library, lane_verifier_version=version,
            monitor_version="predictive_v1" if trigger == "predictive" else "legacy_v0")
        contract = next(q for q in executor.grid if q.contract_id == contract_id)
        # Fix only the initial choice. Run all physical checks and both monitors normally.
        with patch.object(executor, "_lattice", side_effect=[contract] + [None] * tick):
            for i in range(tick + 1):
                obs = observation(i, blocked=blocked, crossing=i == tick and trigger != "base")
                # The left side may block even a small lane-keeping correction.
                base = Command(0., -.0005, 1. if i == tick and trigger == "base" else 0.)
                receipt = executor.evaluate(obs, base)
                executor.advance(receipt.u_selected)
                self.assertEqual(executor.machine.phase.value,
                                 "PREPARING" if not i else "COMMITTED" if i < 6 else "RECOVERING")
                self.assertNotEqual(receipt.u_proposed.steer, base.steer)
                if i < tick:
                    self.assertEqual(receipt.u_selected, receipt.u_proposed)
        self.assertEqual(executor.emergency_active, trigger != "base")
        if trigger == "predictive":
            self.assertGreater(receipt.u_selected.brake, 0.)
            self.assertLess(receipt.u_selected.brake, 1.)
        else:
            self.assertEqual(receipt.u_selected.brake, 1.)
        return receipt

    def test_emergency_disengages_shift_at_250_ms(self):
        receipt = self.drive(5, "visible", "dv0/y0.4/early")
        self.assertEqual(receipt.u_selected, Command(0., receipt.u_base.steer, 1.))

    def test_actual_steering_on_each_phase_and_override(self):
        for tick, trigger, blocked in product(PHASES, ("base", "visible", "predictive"), (False, True)):
            with self.subTest(phase=PHASES[tick], trigger=trigger, blocked=blocked):
                receipt = self.drive(tick, trigger, "dv0/y0.15/early", blocked=blocked)
                self.assertEqual(receipt.u_selected.steer, 0. if blocked else receipt.u_base.steer)
                self.assertEqual(receipt.u_applied, receipt.u_selected)

    def test_legacy_actuator_matches_552cabf5d(self):
        commands = []
        for library, tick, trigger in product(("v1", "v2"), PHASES, ("base", "predictive")):
            contract = "dv0.5/y0.4/early" if library == "v1" else "dv0/y0.4/early"
            receipt = self.drive(tick, trigger, contract, version="legacy", library=library)
            self.assertEqual(receipt.u_selected.steer, receipt.u_proposed.steer)
            commands.append(asdict(receipt.u_applied))
        self.assertEqual(canonical_digest(commands),
                         "7a37497c54047f328e6c4996023aa00f4048c93b0110eaa1251c635ef54b73b6")

    def test_blocked_side_reaches_stop_check_with_and_without_front(self):
        executor = arms.UnifiedContingencyExecutor("B5", lane_verifier_version="actual_v1")
        for blocked in (False, True):
            scene = arms.observation_to_scene_geometry(observation(0, blocked=blocked),
                                                       lane_verifier_version="actual_v1")
            self.assertIs(scene.ego.side_blocked, blocked)
            with patch.object(arms, "recovery_lane_ok", return_value=True) as check:
                executor._lane_check(observation(6, blocked=blocked), None, None, True)
                self.assertIs(check.call_args.args[0].side_blocked, blocked)
