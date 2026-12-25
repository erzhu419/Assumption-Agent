"""Offline Sprint B regression tests. All scenes, panels and priors are synthetic."""
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hegel_contingency import contingency_arms as arms, ipc_protocol as ipc, lattice, tree_compile
from hegel_contingency.lattice import (
    DELAYS, GRID, GRID_V2, GRID_V3, CorridorObstacle, Feasibility, KinematicEnvelope,
    OccluderBox, RearFollowerState, SceneGeometry, build_nested_delay_library,
    compare_backward_vs_forward, evaluate_backward_library, evaluate_branch_diagnostics,
)
from hegel_contingency.receipts import EpisodeCouplingOutcome, canonical_digest
from hegel_contingency.track_s import TrackSObservation
from hegel_contingency.tree_guard import assess_leaf_guard
from hegel_contingency.tree_runtime import route
from hegel_contingency.tree_schema import validate_tree

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import evaluate_dev_criticality_v1 as critical
    import evaluate_v4_engineering_screen as screen

matrix = screen.matrix
fixtures = matrix.fixtures
EGO = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0., speed_limit_mps=13.,
           curvature_inv_m=0., red_light_stop_dist_m=None)
GEOMETRY = dict(lane_width_m=3.25, left_boundary_m=-1.625, right_boundary_m=1.625,
                relative_heading_rad=.02, ego_half_length_m=2.4, ego_half_width_m=1.05,
                ego_box_offset_x_m=.12, ego_box_offset_y_m=-.03, ego_box_yaw_rad=.01,
                geometry_source="map", geometry_valid=True)
AWAY = dict(mode="PREP", dv="ANY", lat="AWAY", duration="ANY", gate="STANDARD")
TREE = dict(schema="hegel-tree/1", root=dict(leaf=AWAY))
CONTRACTS = {q.contract_id: q for q in GRID_V3}


def step(**geometry):
    front = [dict(kind="occluder", gap_m=25., lateral_m=3.5, speed_mps=0.)]
    return ipc.make_step(0, dict(EGO, **geometry), front, [], [], [[10., 0.]], [])


def scene(width=3.25, **kwargs):
    ego = KinematicEnvelope(v0=9., length=4.8, width=2.1, y_min=-width/2, y_max=width/2,
                            lane_verifier_version="actual_v1")
    # The late, off-lane onset isolates preparation and recovery from front contact.
    return SceneGeometry(replace(ego, **kwargs), CorridorObstacle(80., 85., 3., 4., 3.))


def corner_margin(s, q, delay, *, t=None):
    """Independent corner check using the factored quintic, by default every 1 ms."""
    e = s.ego
    start = delay + e.sigma
    duration = (s.T - start) * q.duration_fraction
    if t is None:
        t = np.arange(round((s.T + e.recovery_duration_s) * 1000) + 1) / 1000.

    def profile(tau, period):
        u = np.clip(tau / period, 0., 1.)
        return 6*u**5 - 15*u**4 + 10*u**3, 30*(u - u*u)**2 / period

    prep, dp = profile(t - start, duration)
    back, db = profile(t - s.T, e.recovery_duration_s)
    d = e.y0 + q.lateral * prep - (e.y0 + q.lateral) * back
    rate = q.lateral * dp - (e.y0 + q.lateral) * db
    speed = e.v0 + e.a0 * np.minimum(t, s.T) - q.delta_v * prep
    psi = e.psi0 * (1. - profile(t, .5)[0]) + np.arctan2(rate, np.maximum(1., speed))
    centre = d + e.box_offset_x * np.sin(psi) + e.box_offset_y * np.cos(psi)
    sin, cos = np.sin(psi + e.box_yaw_rad), np.cos(psi + e.box_yaw_rad)
    corners = np.array([centre + x*sin + y*cos for x in (-e.length/2, e.length/2)
                        for y in (-e.width/2, e.width/2)])
    return (min(e.y_max - corners.max(), corners.min() - e.y_min)
            - max(e.pos_margin_y, e.lateral_tracking_margin_m))


def switch_pose(s, q, switch):
    """Independent nominal state of an immediate request at the override."""
    e = s.ego
    duration = s.T * q.duration_fraction

    def position(u):
        u = min(u, 1.)
        return 6*u**5 - 15*u**4 + 10*u**3

    u = min(switch / duration, 1.)
    speed = e.v0 + e.a0*switch - q.delta_v*position(u)
    rate = 30*(u-u*u)**2 / duration
    psi = e.psi0*(1.-position(switch/.5)) + math.atan2(q.lateral*rate, max(1., speed))
    return replace(e, v0=speed, a0=e.a0-q.delta_v*rate, psi0=psi, y0=e.y0+q.lateral*position(u))


def stopped_edge(e):
    """Integrate lateral speed to rest at <= 0.25 ms and project all four corners."""
    t = np.linspace(0., e.v0/e.max_decel, math.ceil(4000*e.v0/e.max_decel) + 1)
    u = np.zeros_like(t) if e.side_blocked else np.minimum(t/.5, 1.)
    psi = e.psi0*(1.-10*u**3+15*u**4-6*u**5)
    vy = (e.v0-e.max_decel*t)*np.sin(psi)
    drift = np.r_[0., np.cumsum(.5*np.diff(t)*(vy[1:]+vy[:-1]))]
    centre = e.y0 + drift + e.box_offset_x*np.sin(psi) + e.box_offset_y*np.cos(psi)
    angle = psi + e.box_yaw_rad
    return max(abs(centre+x*np.sin(angle)+y*np.cos(angle)).max()
               for x in (-e.length/2, e.length/2) for y in (-e.width/2, e.width/2))


class LincolnLaneTests(unittest.TestCase):
    @staticmethod
    def mkz(width, speed, switch):
        ego = KinematicEnvelope(v0=speed, length=4.7918, width=2.1635, box_offset_x=.0293,
                                y_min=-width/2, y_max=width/2, max_decel=8., rho=.2,
                                lane_verifier_version="actual_v1")
        # Off-lane reveal on the last 50 Hz sensor frame at or before
        # the desired decision epoch, followed by the 0.2 s response.
        onset = (round(100 * (switch - ego.rho)) // 2) * .02
        return SceneGeometry(ego, CorridorObstacle(80., 85., 3., 4., onset))

    def test_all_feasible_v3_shifts_survive_first_tick(self):
        # All five speed reductions, both signs and both durations. Only
        # immediate requests are eligible for activation on this tick.
        feasible = set()
        for width, speed, tick in product((3., 3.25, 3.5), (13., 15., 16.), range(2, 25)):
            switch = tick / 10.
            s = self.mkz(width, speed, switch)
            rows = evaluate_backward_library(s, GRID_V3, (0.,))
            for row in rows:
                q = CONTRACTS[row.contract_id]
                if not q.lateral:
                    continue
                case = (width, speed, q.contract_id, switch)
                self.assertAlmostEqual(row.reveal_time + s.ego.rho, switch, msg=case)
                if width <= 3.25 and abs(q.lateral) == .4:
                    self.assertEqual(row.reason, "road", case)
                    for elapsed in (0., .05):
                        self.assertFalse(lattice.committed_lane_ok(s, q, elapsed, 0., override_s=switch), case)
                if row.status == Feasibility.FEASIBLE:
                    feasible.add((width, speed, switch))
                    self.assertTrue(lattice.committed_lane_ok(s, q, .05, 0., override_s=switch), case)
        self.assertEqual(len(feasible), 3 * 3 * 23)

    def test_r95_e_measured_pose_and_lane_width_controls(self):
        for width, lat, fits in ((3.25, .15, True), (3.5, .25, True), (3.5, .4, True), (3.25, .4, False)):
            q = CONTRACTS[f"dv3/y{lat:g}/early"]
            for tick in range(10, 49):
                switch = tick / 20.
                s = self.mkz(width, 14.51, switch)
                measured = replace(s, ego=replace(s.ego, y0=-.0003, psi0=9.6e-5))
                row = evaluate_backward_library(s, (GRID[0], q), (0.,), conditional_recovery=True)[1]
                case = (width, lat, switch)
                self.assertAlmostEqual(row.reveal_time + s.ego.rho, switch, msg=case)
                if fits:
                    self.assertEqual(row.continuation_mode, "STOP", case)
                self.assertEqual(row.status == Feasibility.FEASIBLE, fits, case)
                self.assertEqual(row.reason, "verified" if fits else "road", case)
                for elapsed, current in ((0., s), (.05, measured)):
                    self.assertEqual(lattice.committed_lane_ok(current, q, elapsed, 0., override_s=switch,
                                                               conditional_recovery=True), fits, case)

    def test_recovery_requires_both_return_and_straight_brake_clearance(self):
        ego = replace(self.mkz(3.25, 14.51, 1.).ego, y0=.25)
        self.assertTrue(lattice.recovery_lane_ok(ego))
        # Heading initially cancels the box rotation. As it decays, the
        # held box crosses the tracking margin even though a return fits.
        tilted = replace(ego, psi0=-.08, box_yaw_rad=.08)
        self.assertTrue(lattice._lane_return_ok(tilted, 0., tilted.y0, tilted.v0))
        self.assertFalse(lattice.recovery_lane_ok(tilted))
        held = replace(self.mkz(3.25, 14.51, 1.), ego=tilted)
        self.assertFalse(lattice.committed_lane_ok(held, CONTRACTS["dv3/y0.25/early"], held.T, 0.,
                                                   override_s=1.))
        self.assertFalse(lattice.recovery_lane_ok(replace(ego, v0=2.)))


class GeometryVerifierTests(unittest.TestCase):
    def test_straight_stop_translates_during_decay_and_with_blocked_steering(self):
        ego = KinematicEnvelope(v0=16., length=4.79, width=2.16, psi0=.15, max_decel=8.,
                                y_min=-1.625, y_max=1.625, lane_verifier_version="actual_v1")
        self.assertLess(2.395*math.sin(.15)+1.08*math.cos(.15)+.15, ego.y_max)
        self.assertAlmostEqual(stopped_edge(ego), 1.73603, places=5)
        for sign in (-1., 1.):
            for blocked in (False, True):
                current = replace(ego, psi0=sign*.15, side_blocked=blocked)
                self.assertFalse(lattice._straight_stop_ok(current, 0., 0., 16.))
                self.assertFalse(lattice.recovery_lane_ok(current))
            # A small heading is safe with steering but not when the
            # 16 m braking distance is traveled at the original heading.
            clear = replace(ego, psi0=sign*.03)
            blocked = replace(clear, side_blocked=True)
            self.assertLess(stopped_edge(clear)+.15, ego.y_max)
            self.assertGreater(stopped_edge(blocked), ego.y_max)
            self.assertTrue(lattice.recovery_lane_ok(clear))
            self.assertFalse(lattice.recovery_lane_ok(blocked))

    def test_emergency_at_quarter_second_cancels_quintic_through_rest(self):
        s = replace(scene(3.5, v0=7., max_decel=8., rho=.25),
                    obstacle=CorridorObstacle(80., 85., 3., 4.))
        q = CONTRACTS["dv0/y0.4/early"]
        # Continuing the lateral command would project the 1 s pose at
        # 1 m/s, putting an outer corner 0.424 m across the boundary.
        old = switch_pose(replace(s, ego=replace(s.ego, v0=1.)), q, 1.)
        self.assertAlmostEqual(old.y0+2.4*math.sin(old.psi0)+1.05*math.cos(old.psi0), 2.17443, places=5)
        pose = switch_pose(s, q, .25)
        self.assertAlmostEqual(stopped_edge(pose), 1.12886, places=5)
        self.assertLess(stopped_edge(pose), 1.75)
        self.assertTrue(lattice._straight_stop_ok(pose, 0., pose.y0, pose.v0))
        for verify in (evaluate_backward_library, lattice.evaluate_forward_library):
            row = verify(s, (GRID[0], q), (0.,))[1]
            self.assertEqual((row.status, row.continuation_mode), (Feasibility.FEASIBLE, "STOP"))
            self.assertAlmostEqual(row.handback_s, .25+7./8.)
        for switch in (0., .05, .25, .333, 1.051, 1.5, 2.5):
            at = switch_pose(s, q, switch)
            self.assertLess(stopped_edge(at)+.15, 1.75)
            self.assertTrue(lattice.committed_lane_ok(replace(s, ego=at), q, switch, 0.,
                                                       override_s=.25))

    def test_canceled_shift_cannot_earn_front_clearance(self):
        q = CONTRACTS["dv0/y0.4/early"]
        # The old sweep clears the left edge by finishing the shift. The
        # stopped vehicle instead reaches x=4.8125 with its front at 7.2125.
        for obstacle in (CorridorObstacle(7.15, 7.6, -1.25, -.95),
                         CorridorObstacle(7.15, 7.6, -3., -2.8, v_y=1.5)):
            s = replace(scene(3.5, v0=7., max_decel=8., rho=.25), obstacle=obstacle)
            for verify in (evaluate_backward_library, lattice.evaluate_forward_library):
                row = verify(s, (GRID[0], q), (0.,))[1]
                self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "front"))
                self.assertAlmostEqual(row.front_margin, -.1625)
            self.assertTrue(lattice.committed_front_contact(s, q, 0., 0., 0., .25))

    def test_tick_two_retains_original_heading_decay(self):
        q = CONTRACTS["dv0/y0.4/early"]
        s = scene(3.5, v0=7., y0=.07, psi0=.20, max_decel=8.)
        # The nominal path used to flip from +3.17 to -1.35 mm when
        # the verifier restarted a half-second decay after 50 ms.
        for elapsed in (0., .05):
            at = switch_pose(s, q, elapsed)
            with patch.object(lattice, "_lane_segment_ok", wraps=lattice._lane_segment_ok) as check:
                fits = lattice.committed_lane_ok(replace(s, ego=at), q, elapsed, .07, override_s=1.)
            args, kwargs = check.call_args_list[0]
            residual, t = args[:2]
            nominal = lattice._lane_segment_ok(*args, elapsed_s=kwargs["elapsed_s"])
            self.assertTrue(nominal.all())
            u = np.minimum((elapsed+t)/.5, 1.)
            np.testing.assert_allclose(lattice._residual_heading(residual, t, kwargs["elapsed_s"]),
                                       .2*(1.-10*u**3+15*u**4-6*u**5), atol=1.e-14)
            # The full certificate must reject even tick 0 here. Immediate
            # emergency drift would consume the 15 cm tracking reserve.
            self.assertGreater(stopped_edge(at)+.15, 1.75)
            self.assertFalse(fits)
            # The same measured trajectory with sufficient reserve is
            # accepted at both ticks, including the original nominal clock.
            wider = replace(s, ego=replace(at, y_min=-1.9, y_max=1.9))
            self.assertTrue(lattice.committed_lane_ok(wider, q, elapsed, .07, override_s=1.))

    def test_intermediate_override_blocks_both_stop_and_rolling(self):
        s = replace(scene(v0=13.), obstacle=CorridorObstacle(80., 85., 3., 4.))
        q = CONTRACTS["dv0/y0.4/early"]
        self.assertGreater(corner_margin(s, q, 0.), 0.)
        # The scheduled stop at .3 s and both endpoints fit. A different
        # override off the 20 ms grid violates the tracking reserve.
        for switch in (0., .3, s.T):
            self.assertLess(stopped_edge(switch_pose(s, q, switch))+.15, s.ego.y_max)
        self.assertGreater(stopped_edge(switch_pose(s, q, 1.113))+.15, s.ego.y_max)
        for mode in ("STOP", "CONTINUE_CLEAR"):
            self.assertFalse(lattice.committed_lane_ok(s, q, 0., 0., override_s=.3, continuation_mode=mode))
        for verify in (evaluate_backward_library, lattice.evaluate_forward_library):
            for conditional in (False, True):
                row = verify(s, (GRID[0], q), (0.,), conditional_recovery=conditional)[1]
                self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "road"))
            # A preempted delay has no active lateral command. Its nominal
            # twin still needs to fit.
            delayed = (GRID[0], CONTRACTS["dv0.5/y-0.4/full"])
            self.assertEqual(verify(s, delayed, (0., .5))[-1].reason, "base_override")
            slow = replace(s, ego=replace(s.ego, v0=10.26395))
            self.assertEqual(verify(slow, delayed, (0., .5))[-1].reason, "road")

    def test_submillimetre_inter_sample_recovery_breach(self):
        s = scene(v0=10.26395)
        q = CONTRACTS["dv0/y0.4/full"]
        coarse = corner_margin(s, q, 0., t=np.arange(201) * .02)
        self.assertAlmostEqual(1000*coarse, .0207, places=4)
        self.assertAlmostEqual(1000*corner_margin(s, q, 0.), -.0200, places=4)
        for verify in (evaluate_backward_library, lattice.evaluate_forward_library):
            for conditional in (False, True):
                row = verify(s, (GRID[0], q), (0.,), conditional_recovery=conditional)[1]
                self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "road"))

    def test_committed_suffix_uses_measured_pose_and_checks_benign_return(self):
        q = CONTRACTS["dv3/y-0.25/early"]
        fits = lattice.committed_lane_ok
        self.assertTrue(fits(scene(v0=13.), q, .05, 0.))
        self.assertFalse(fits(scene(v0=13., y0=-.2), q, .05, 0.))
        self.assertFalse(fits(scene(v0=13., psi0=.25), q, .05, 0.))
        self.assertFalse(fits(scene(v0=13., box_offset_y=-.2), q, .05, 0.))
        # The early quintic has already finished. Restarting it from the
        # measured offset would incorrectly request another 0.25 m shift.
        self.assertTrue(fits(scene(v0=20., y0=-.25), q, 2.45, 0.))
        self.assertTrue(fits(scene(v0=6., y0=-.25), q, 2.45, 0.))
        self.assertFalse(fits(scene(v0=2., y0=-.25), q, 2.45, 0.))
        self.assertFalse(fits(scene(2.8, v0=13.), q, 2.55, 0.))
        invalid = scene(lane_geometry_valid=False)
        self.assertFalse(fits(invalid, q, .05, 0.))
        self.assertTrue(fits(invalid, CONTRACTS["dv1/y0/full"], .05, 0.))
        self.assertTrue(fits(scene(lane_verifier_version="legacy", lane_geometry_valid=False), q, .05, 0.))

    def test_committed_stop_uses_current_reveal_and_original_deadline(self):
        q = CONTRACTS["dv0/y-0.15/full"]
        s = scene(2.8, v0=3., length=5.)
        s = replace(s, ego=replace(s.ego, width=2.), obstacle=CorridorObstacle(80., 85., 3., 4.))
        # Reveal now means braking at .35 s on the owned clock, stopping at .85 s.
        self.assertLess(stopped_edge(switch_pose(s, q, .35))+.15, 1.4)
        self.assertTrue(lattice.committed_lane_ok(s, q, .05, 0.))
        self.assertTrue(lattice.committed_lane_ok(s, q, .05, 0., override_s=.10))
        self.assertTrue(lattice.committed_lane_ok(s, q, .05, 0., continuation_mode="CONTINUE_CLEAR"))
        # Loss of the front locus leaves the original STOP deadline in force.
        self.assertTrue(lattice._committed_lane_ok(s.ego, s.T, q, .05, 0., override_s=.35))
        self.assertTrue(lattice._committed_lane_ok(s.ego, s.T, q, .05, 0., override_s=.35,
                                                   continuation_mode="CONTINUE_CLEAR"))

    def test_stop_checks_capped_speed_before_braking(self):
        q = CONTRACTS["dv0/y-0.15/full"]
        s = scene(2.8, v0=2.25, a0=3.)
        # At the committed zero acceleration, a corner crosses before the switch.
        capped = replace(s, ego=replace(s.ego, a0=0.))
        t = np.arange(.55, 2., .001)
        self.assertAlmostEqual(1000*corner_margin(capped, q, 0., t=t), -13.253, places=3)
        self.assertFalse(lattice.committed_lane_ok(s, q, .05, 0., initial_accel=0., override_s=2.))
        self.assertFalse(lattice._committed_lane_ok(s.ego, s.T, q, .05, 0., initial_accel=0., override_s=2.))
        # A negative projected speed at the deadline is unresolved even without a locus.
        slowing = scene(4., v0=3., a0=-6.)
        self.assertFalse(lattice._committed_lane_ok(slowing.ego, slowing.T, q, .05, 0., override_s=1.55))

    def test_narrow_lane_both_branches_all_delays(self):
        # Relax only the independent jerk and brake limits to isolate the lane test.
        narrow = scene(j_max=35., max_decel=8.)
        margins = {(q.contract_id, d): corner_margin(narrow, q, d)
                   for q in GRID_V3 if q.lateral for d in DELAYS}
        branches = evaluate_branch_diagnostics(narrow, GRID_V3)
        self.assertEqual(set(branches), {"stop", "rolling"})
        for branch, rows in branches.items():
            self.assertEqual(len(rows), 273)
            for row in rows:
                key = row["contract_id"], row["delay_s"]
                q = CONTRACTS[key[0]]
                fits = not q.lateral or margins[key] >= 0.
                if abs(q.lateral) == .4:
                    self.assertFalse(fits)
                self.assertEqual(row["feasible"], fits, (branch, key))
                self.assertEqual(row["reason"], "verified" if fits else "road", (branch, key))

    def test_projection_offsets_heading_and_return(self):
        q = CONTRACTS["dv0/y0.25/full"]
        def verdict(s, request=q):
            return evaluate_backward_library(s, (GRID[0], request), (0.,))[1].reason

        wide = scene(3.8)
        for sign in ("", "-"):
            self.assertEqual(verdict(wide, CONTRACTS[f"dv0/y{sign}0.4/full"]), "verified")
        tilted = scene(psi0=.17)
        offset = scene(psi0=.17, box_offset_x=.25)
        self.assertGreater(corner_margin(scene(), q, 0.), corner_margin(tilted, q, 0.))
        self.assertGreater(corner_margin(tilted, q, 0.), corner_margin(offset, q, 0.))
        self.assertGreater(corner_margin(tilted, q, 0.), 0.)
        self.assertGreater(stopped_edge(tilted.ego)+.15, tilted.ego.y_max)
        self.assertEqual(verdict(tilted), "road")
        self.assertEqual(verdict(offset), "road")
        # A 0.10 m evaluation allowance would incorrectly authorize these shifts.
        for s in (offset, scene(y0=.16), scene(box_offset_y=.17), scene(box_yaw_rad=.08)):
            self.assertTrue(-.10 < corner_margin(s, q, 0.) < 0.)
            self.assertEqual(verdict(s), "road")
        # At higher coast speed the same turn projects less of the long axis.
        fast = scene(v0=13.)
        large = CONTRACTS["dv0/y0.4/full"]
        self.assertGreater(corner_margin(fast, large, 0.), 0.)
        self.assertEqual(verdict(fast, large), "verified")
        self.assertEqual(verdict(scene(3.8, recovery_duration_s=1.)), "road")  # jerk
        self.assertEqual(verdict(scene(3.8, recovery_duration_s=.5, j_max=200.)), "road")  # acceleration

    def test_default_limits_distinguish_preparation_from_road(self):
        for rows in evaluate_branch_diagnostics(scene(), GRID_V3).values():
            for row in rows:
                shift = abs(CONTRACTS[row["contract_id"]].lateral)
                self.assertEqual(row["reason"] == "road", shift == .4)
                if (row["delay_s"] == 1. and row["contract_id"].endswith("/early")
                        and shift in (.15, .25)):
                    self.assertEqual(row["reason"], "dynamics")

    def test_straight_brake_and_invalid_geometry(self):
        near_edge = scene(y0=.55)
        rows = evaluate_backward_library(near_edge, (GRID[0], CONTRACTS["dv1/y0/full"]), (0.,))
        self.assertTrue(all(r.status == Feasibility.FEASIBLE for r in rows))
        # An immediate reveal preempts some delays. The requested shift must
        # still be checked in the benign twin on both branches.
        invalid = replace(scene(3.8, lane_geometry_valid=False),
                          obstacle=CorridorObstacle(80., 85., 3., 4.))
        for rows in evaluate_branch_diagnostics(invalid, GRID_V3).values():
            for row in rows:
                self.assertEqual(row["reason"] == "road", bool(CONTRACTS[row["contract_id"]].lateral))
        for bad in (dict(lane_geometry_valid=1), dict(lane_verifier_version="unknown"),
                    dict(y_min=0.), dict(y_min=.1), dict(y_max=0.), dict(y_max=-.1),
                    dict(recovery_duration_s=0.), dict(lateral_tracking_margin_m=-.01),
                    dict(box_yaw_rad=math.nan), dict(psi0=math.inf)):
            with self.assertRaises(ValueError):
                scene(**bad)

    def test_exact_parity(self):
        rear = RearFollowerState(30., 10., 5., .8, evidence_delay_fn="candidate_evidence")
        occluded = replace(scene(3.8, v0=13., a0=-.5, psi0=.07, box_offset_x=.2),
                           obstacle=CorridorObstacle(34., 35., 2., 3., .4, -1.5),
                           occluder=OccluderBox(20., 23., 1.3, 4.))
        for s in (scene(), scene(3.8), occluded, replace(occluded, rear=rear),
                  replace(scene(y0=-.12, box_yaw_rad=.03), rear=rear)):
            report = compare_backward_vs_forward(s, contracts=GRID_V3, conditional_recovery=True)
            report.assert_exact_parity()
            self.assertEqual(report.compared, 273)

    def test_v3_latency(self):
        s = replace(scene(3.8, psi0=.01, box_offset_x=.1),
                    obstacle=CorridorObstacle(40., 43., -1., 1., 1.5, .5))
        samples = []
        for _ in range(50):
            start = perf_counter_ns()
            build_nested_delay_library(s, contracts=GRID_V3, conditional_recovery=True)
            samples.append((perf_counter_ns() - start) / 1e6)
        p50, p95, p99 = np.percentile(samples, (50, 95, 99))
        print(f"V3 (50 calls, ms) p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} max={max(samples):.3f}")
        self.assertLess(p95, 25.)


class WireAndPolicyTests(unittest.TestCase):
    def test_optional_geometry_validation_and_mapping(self):
        self.assertEqual(ipc.SCHEMA_VERSION, "hc-ipc/1")
        for source in ("map", "perception"):
            obs = TrackSObservation.from_step(step(**dict(GEOMETRY, geometry_source=source)))
            ego = arms.observation_to_scene_geometry(obs, lane_verifier_version="actual_v1").ego
            self.assertTrue(ego.lane_geometry_valid)
            self.assertEqual((ego.y_min, ego.y_max, ego.length, ego.width), (-1.625, 1.625, 4.8, 2.1))
            self.assertEqual((ego.box_offset_x, ego.box_offset_y, ego.box_yaw_rad, ego.psi0),
                             (.12, -.03, .01, .02))
            self.assertEqual(arms.observation_to_scene_geometry(obs).ego.width, 1.8)
        for fields in ({}, {"geometry_valid": True}, dict(GEOMETRY, geometry_valid=False)):
            obs = TrackSObservation.from_step(step(**fields))
            ego = arms.observation_to_scene_geometry(obs, lane_verifier_version="actual_v1").ego
            self.assertFalse(ego.lane_geometry_valid)
        for bad in (dict(left_boundary_m=1.625), dict(right_boundary_m=-2.),
                    dict(lane_width_m=0.), dict(ego_half_length_m=-1.), dict(ego_half_width_m=True),
                    dict(geometry_valid=1), dict(geometry_source="sim"), dict(ego_box_offset_y_m=None)):
            with self.assertRaises(ValueError):
                ipc.validate_step(step(**dict(GEOMETRY, **bad)))
        for key in set(GEOMETRY) - {"geometry_valid", "geometry_source"}:
            msg = step(**GEOMETRY)
            msg["ego"][key] = math.inf
            with self.assertRaisesRegex(ValueError, "finite"):
                ipc.validate_step(msg)

    def test_lane_boundaries_straddle_origin_and_match_width(self):
        asymmetric = dict(GEOMETRY, left_boundary_m=-1.5, right_boundary_m=1.75)
        for width in (3.25, 3.2509):
            ipc.validate_step(step(**dict(asymmetric, lane_width_m=width)))
        for left, right in ((0., 3.25), (.25, 3.5), (-3.5, -.25), (-3.25, 0.)):
            with self.assertRaises(ValueError):
                ipc.validate_step(step(**dict(GEOMETRY, left_boundary_m=left, right_boundary_m=right)))
        for width in (3.2489, 3.2511):
            with self.assertRaises(ValueError):
                ipc.validate_step(step(**dict(asymmetric, lane_width_m=width)))

    def test_legacy_seals_and_verdicts_at_e8d4f8006(self):
        # Captured on the parent with the same unextended step, tree and scene.
        reference = {
            "v1": ("bba69b2e374ba607262f78debf5acc6ce18c189e9e457b5c3834cd537343c257",
                   "8eb1fc1bbbcdf794dbf6ff244d677c8c011e8e83f87ce0a578506941ae8c31b7",
                   "63709f7b4ea816e943660e54ed00d596a6bf27feeb169a43ac3fe260415c2d6e"),
            "v2": ("23b0dd85391f1bb9365dd74c38283b2eaa8866f35946ed9616c9cd22265c4a73",
                   "f43c18e7a5a498f5be871131da72178d9c5090e5ddd39340e9f615b86b1c07b2",
                   "02457b929989934b252da870baafc9f087f1294e3e572eaace4f96b789674e2f"),
        }
        s = SceneGeometry(KinematicEnvelope(), CorridorObstacle(40, 43, -1, 1, 1.5, .5),
                          RearFollowerState(24, 14, 5, 1.3))
        for version, grid in (("v1", GRID), ("v2", GRID_V2)):
            settings, bytecode, verdicts = reference[version]
            config = dict(arm="B5", library_version=version)
            server = arms.UnifiedPolicyWorkerServer()
            ack = server.handle(dict(cmd="reset", episode_id="test", mode="contingency", config=config))
            self.assertEqual(ack["settings_digest"], settings)
            explicit = arms.UnifiedContingencyExecutor(**config, lane_verifier_version="legacy")
            self.assertEqual(explicit.settings_digest, settings)
            reply = server.handle(step())
            self.assertEqual(reply["observation_digest"],
                             "ebbb2271de53a70d56aa0da83f25f73ae11a0357ae7ba4a7a6369f2ea30531db")
            self.assertEqual(reply["selected_contract_id"], "dv3/y-0.4/early")
            self.assertEqual(tree_compile.compiled_bytecode_digest(TREE, library_version=version), bytecode)
            rows = evaluate_backward_library(s, grid)
            self.assertEqual(canonical_digest([(r.policy_id, r.status.value, r.reason, r.continuation_mode)
                                               for r in rows]), verdicts)

    def test_v3_grid_and_away_masks_through_worker(self):
        self.assertEqual(lattice.LATERAL_OFFSETS_M, (0., .15, .25, .40))
        self.assertEqual(len(CONTRACTS), 69)
        self.assertEqual(GRID_V3[:29], GRID_V2)
        self.assertEqual(tree_compile.GRID68, tuple(
            (round(q.delta_v * 1000), round(q.lateral * 1000),
             "EARLY" if q.duration_fraction == .6 else "FULL") for q in GRID_V3[1:]))
        tagged = dict(TREE, library_version="v3")
        self.assertEqual(validate_tree(tagged, library_version="v3"), tagged)
        for version in ("v1", "v2"):
            with self.assertRaises(ValueError):
                tree_compile.compile_tree(tagged, library_version=version)
        compiled = tree_compile.compile_tree(tagged)
        compiled.verify_identity()
        for sign in (-1, 0, 1):
            expected = sum(1 << i for i, q in enumerate(GRID_V3[1:]) if sign*q.lateral < 0.)
            self.assertEqual(route(compiled, {}, sign).mask, expected)
        request = route(compiled, {}, -1)
        self.assertEqual(request.mask.bit_length(), 68)
        guard = Mock()
        guard.assess.return_value = ("ACTIVE", None, None)
        self.assertEqual(assess_leaf_guard({"": guard}, request, {}, None)[0].mask, request.mask)
        self.assertEqual(assess_leaf_guard({}, request, {}, None)[0].mask, 0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            path.write_text(json.dumps(dict(TREE, library_version="v2")))
            for mode in ("full_wait", "masked_wait", "policy_wait"):
                worker = matrix._tree_worker()
                config = dict(arm="HEGEL_TREE", tree_json_path=str(path), library_version="v3",
                              discover_prior_probe=True, lane_verifier_version="actual_v1", wait_mode=mode)
                worker.handle(dict(cmd="reset", episode_id="test", mode="contingency", config=config))
                receipt = worker.handle(step(**GEOMETRY))
                self.assertEqual(worker.executor.settings["lane_verifier_version"], "actual_v1")
                self.assertEqual(receipt["mask"], route(compiled, {}, 1).mask)
                self.assertGreater(receipt["mask"], 1 << 28)
                self.assertEqual(set(worker.executor._immediate), set(CONTRACTS))

    def test_side_veto_filters_all_refined_offsets_and_delays(self):
        s = scene(3.8)
        library = build_nested_delay_library(s, GRID_V3, conditional_recovery=True)
        side = dict(gap_m=1., lateral_m=-2.5, speed_mps=9.)
        obs = TrackSObservation.from_step(ipc.make_step(0, EGO, [], [], [side], [], []))
        filtered = arms._side_filtered(library, obs, ego=s.ego)
        for delay in DELAYS:
            shifts = {CONTRACTS[key].lateral for key, _ in filtered.pools[delay].values()}
            self.assertEqual(shifts, set(lattice.LATERAL_OFFSETS_M))

    def test_geometry_diagnostic_replay_matches_worker(self):
        for version in ("v2", "v3"):
            config = dict(arm="B5", library_version=version, lane_verifier_version="actual_v1",
                          monitor_version="predictive_v1", conditional_recovery=True)
            worker = arms.UnifiedPolicyWorkerServer()
            worker.handle(dict(cmd="reset", episode_id="replay", mode="contingency", config=config))
            msg = step(**dict(GEOMETRY, speed_mps=9.))
            offer = worker.handle(msg)
            receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
            tick = dict(observation=msg, receipt=receipt, anchor=True, replay=True)
            diagnostic, = matrix._bank_diagnostics(dict(config=config, ticks=[tick]))
            replay = ipc.decode_msg(ipc.encode_msg(diagnostic))
            self.assertEqual(replay["j_000"], receipt["j_000"])
            rows = replay["full_bank"]["evaluations"]
            self.assertEqual(len(rows), 273 if version == "v3" else 113)
            self.assertEqual({r["contract_id"]: r["reason"] for r in rows if r["delay_s"] == 0.},
                             {key: r.reason for key, r in worker.executor._immediate.items()})

    def _b5_worker(self, monitor_version="predictive_v1", **options):
        config = dict(arm="B5", library_version="v3", lane_verifier_version="actual_v1",
                      monitor_version=monitor_version, **options)
        worker = arms.UnifiedPolicyWorkerServer()
        worker.handle(dict(cmd="reset", episode_id="owned", mode="contingency", config=config))
        return worker

    def test_lane_monitor_can_veto_the_new_preparation_before_first_command(self):
        worker = self._b5_worker()
        with patch.object(arms, "committed_lane_ok", return_value=False) as monitor:
            offer = worker.handle(step(**GEOMETRY))
        monitor.assert_called_once()
        _, contract, elapsed, initial_y = monitor.call_args.args
        self.assertEqual((contract.contract_id, elapsed, initial_y), ("dv3/y-0.25/early", 0., 0.))
        self.assertIsNotNone(monitor.call_args.kwargs["override_s"])
        self._assert_straight_fallback(worker.handle(dict(cmd="feedback", applied=offer["u_selected"])))
        self.assertIsNone(worker.executor.preparation)

    def test_emergency_braking_disengages_lateral_handoff(self):
        msg = step(**GEOMETRY)
        crossing = [dict(kind="pedestrian", gap_m=10., lateral_m=2.4, speed_mps=2.4)]
        for monitor in ("legacy_v0", "predictive_v1"):
            worker = self._b5_worker(monitor)
            for tick, front in enumerate((msg["visible_front_tracks"], msg["visible_front_tracks"], [], crossing)):
                obs = ipc.make_step(tick * 50_000_000, msg["ego"], front, [], [],
                                    [[10., .012 if tick == 3 else 0.]], [])
                offer = worker.handle(obs)
                row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
                if tick == 2:
                    self.assertEqual(row["phase"], "RECOVERING")
                    self.assertLess(row["u_applied"]["steer"], 0.)
            self.assertEqual((row["phase"], row["arbitration_reason"]), ("RECOVERING", "visible_emergency"))
            self.assertTrue(row["emergency_active"])
            self.assertNotEqual(row["u_proposed"]["steer"], row["u_base"]["steer"])
            self.assertEqual(row["u_applied"], dict(row["u_base"], throttle=0., brake=1.))

    def test_loss_of_geometry_vetoes_owned_shift(self):
        worker = self._b5_worker()
        msg = step(**GEOMETRY)
        first = worker.handle(msg)
        self.assertNotEqual(CONTRACTS[first["selected_contract_id"]].lateral, 0.)
        worker.handle(dict(cmd="feedback", applied=first["u_selected"]))
        invalid = ipc.make_step(50_000_000, dict(msg["ego"], geometry_valid=False),
                                msg["visible_front_tracks"], [], [], [[10., 0.]], [])
        veto = worker.handle(invalid)
        self.assertEqual(veto["phase"], "PHYSICAL_FALLBACK")
        self.assertIsNone(veto["selected_contract_id"])

    def _committed_worker(self):
        worker = self._b5_worker()
        msg = step(**GEOMETRY)

        def drive(tick, *, front=True, route_y=0., **changes):
            obs = ipc.make_step(tick * 50_000_000, dict(msg["ego"], **changes),
                                msg["visible_front_tracks"] if front else [], [], [], [[10., route_y]], [])
            offer = worker.handle(obs)
            return worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))

        for tick, phase in enumerate(("PREPARING", "COMMITTED")):
            row = drive(tick)
            self.assertEqual((row["phase"], row["selected_contract_id"]), (phase, "dv3/y-0.25/early"))
            self.assertLess(row["u_applied"]["steer"], 0.)
        return drive

    def _assert_straight_fallback(self, row):
        self.assertEqual(row["phase"], "PHYSICAL_FALLBACK")
        self.assertIsNone(row["selected_contract_id"])
        self.assertFalse(row["physically_feasible"])
        self.assertEqual(row["arbitration_reason"], "physical_veto")
        self.assertEqual(row["u_applied"], dict(row["u_base"], steer=0.))

    def test_lane_veto_with_close_follower_preserves_longitudinal_control(self):
        worker = self._b5_worker(**fixtures.F08_CONFIG)
        first = worker.handle(step(**GEOMETRY))
        self.assertEqual(first["selected_contract_id"], "dv3/y-0.25/early")
        worker.handle(dict(cmd="feedback", applied=first["u_selected"]))
        rear = [dict(gap_m=10., lateral_m=0., speed_mps=13.)]
        msg = ipc.make_step(50_000_000, {**EGO, **GEOMETRY, "geometry_valid": False},
                            [], rear, [], [[10., -.1]], [])
        offer = worker.handle(msg)
        row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        self._assert_straight_fallback(row)
        self.assertFalse(row["monitor_record"]["prefilter_triggered"])
        self.assertEqual(row["u_applied"]["brake"], 0.)

        # Compare the rejected full brake and the actual output on the same follower.
        obs, config = TrackSObservation.from_step(msg), worker.executor.config
        applied = row["u_applied"]
        accel = 3. * applied["throttle"] - config.ego_brake_mps2 * applied["brake"]
        motions = [arms._monitor_motion(obs, config, a) for a in (-config.ego_brake_mps2, accel)]
        full, actual = arms._monitor_rear_margins(obs, config, motions, ())
        self.assertAlmostEqual(full, -15.72, places=2)
        self.assertAlmostEqual(actual, 7.90)

    def test_longitudinal_recovery_needs_no_lane_geometry(self):
        worker = self._b5_worker()
        msg = step(**dict(GEOMETRY, geometry_valid=False))
        phases = ("PREPARING", "COMMITTED", "RECOVERING", "RECOVERING", "RECOVERING", "BASE")
        for tick, phase in enumerate(phases):
            obs = ipc.make_step(tick * 50_000_000, msg["ego"], msg["visible_front_tracks"] if tick < 2 else [],
                                [], [], [[10., 0.]], [])
            offer = worker.handle(obs)
            row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
            self.assertEqual(row["phase"], phase)
            self.assertEqual(row["selected_contract_id"], "dv3/y0/early" if tick < 2 else None)
            self.assertEqual(row["u_applied"]["steer"], 0.)
            self.assertLess(row["u_applied"]["brake"], 1.)
        self.assertEqual(row["u_applied"], row["u_base"])

    def test_narrowing_vetoes_committed_shift_even_without_front(self):
        for front in (True, False):
            with self.subTest(front=front):
                drive = self._committed_worker()
                self._assert_straight_fallback(drive(2, front=front, left_boundary_m=-1.4,
                                                     right_boundary_m=1.4, lane_width_m=2.8))

    def test_narrowing_keeps_scheduled_stop_with_clear_held_offset(self):
        # The scheduled brake extends past T, when a benign return would start.
        speed = 6.99516
        msg = step(**dict(GEOMETRY, speed_mps=speed, speed_limit_mps=speed, ego_half_width_m=1.,
                          relative_heading_rad=0., ego_box_offset_x_m=0., ego_box_offset_y_m=0.,
                          ego_box_yaw_rad=0.))
        narrow = dict(msg["ego"], lane_width_m=2.8, left_boundary_m=-1.4, right_boundary_m=1.4)
        worker = self._b5_worker(**fixtures.F08_CONFIG)
        for tick in range(30):
            obs = ipc.make_step(tick * 50_000_000, msg["ego"], msg["visible_front_tracks"],
                                [], [], [[10., 0.]], [])
            offer = worker.handle(obs)
            row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
            self.assertEqual(row["phase"], "COMMITTED" if tick else "PREPARING")
            self.assertEqual(row["selected_contract_id"], "dv0/y-0.15/full")
        prep = worker.executor.preparation
        self.assertEqual((prep.continuation_mode, prep.override_s), ("STOP", 1.55))
        obs = ipc.make_step(1_500_000_000, narrow, msg["visible_front_tracks"], [], [], [[10., 0.]], [])
        s = arms.observation_to_scene_geometry(TrackSObservation.from_step(obs), worker.executor.config,
                                               lane_verifier_version="actual_v1")
        for switch in (1.50, 1.55):
            self.assertLess(stopped_edge(switch_pose(s, prep.contract, switch))+.15, 1.4)
        offer = worker.handle(obs)
        row = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        self.assertEqual((row["phase"], row["selected_contract_id"]), ("COMMITTED", prep.contract.contract_id))

    def test_recovery_rechecks_geometry_independently_of_steering_sign(self):
        for tick in (2, 3):
            with self.subTest(tick=tick):
                drive = self._committed_worker()
                if tick == 3:
                    ramp = drive(2, front=False)
                    self.assertEqual(ramp["phase"], "RECOVERING")
                    self.assertLess(ramp["u_applied"]["steer"], 0.)
                # Changing the base target reverses the sign of the steering
                # correction, even though the applied ramp still turns left.
                row = drive(tick, front=False, route_y=-.1, geometry_valid=False,
                            speed_limit_mps=14. if tick == 2 else 12.)
                self.assertGreater(row["u_base"]["throttle" if tick == 2 else "brake"], 0.)
                self._assert_straight_fallback(row)
                self._assert_straight_fallback(drive(tick + 1, front=False, geometry_valid=False))

    def test_recovery_vetoes_valid_but_too_narrow_geometry(self):
        drive = self._committed_worker()
        self.assertEqual(drive(2, front=False)["phase"], "RECOVERING")
        self._assert_straight_fallback(drive(3, front=False, lane_width_m=2.8, left_boundary_m=-1.4,
                                             right_boundary_m=1.4, lateral_offset_m=-.25))


class RolloutTests(unittest.TestCase):
    def test_episode_observes_geometry_only_when_requested(self):
        loc = NS(x=0., y=0., z=0., distance=lambda other: abs(other.x))
        tf = NS(location=loc, rotation=NS(yaw=1.), get_forward_vector=lambda: NS(x=1., y=0.))
        ego = NS(get_transform=lambda: tf, get_velocity=lambda: NS(x=9., y=0., z=0.),
                 get_speed_limit=lambda: 45., get_acceleration=lambda: NS(x=0., y=0.),
                 is_at_traffic_light=lambda: False, bounding_box=NS(
                     extent=NS(x=2.4, y=1.05), location=NS(x=.12, y=-.03), rotation=NS(yaw=2.)))
        path = [NS(lane_width=3.25, transform=NS(location=NS(x=x, y=0., z=0.),
                                                rotation=NS(yaw=359.))) for x in (0., 5.)]
        harness = NS(world=Mock(), path=path, api=None, sign=1, args=NS(worker_python=None))
        for flag in (False, True):
            e = fixtures.Episode(harness, {"name": "synthetic"}, include_lane_geometry=flag)
            e.ego, e.actors = ego, {"ego": ego}
            e.frame = e.origin_frame = 0
            msg, _ = e.observe()
            ipc.validate_step(msg)
            extra = {k: v for k, v in msg["ego"].items() if k not in ipc._EGO}
            self.assertEqual(extra, dict(GEOMETRY, relative_heading_rad=math.radians(2.),
                                         ego_box_yaw_rad=math.radians(2.)) if flag else {})

    def test_whole_scene_settlement(self):
        e = fixtures.Episode.__new__(fixtures.Episode)
        e.tick = Mock()
        e.ego = NS(get_velocity=lambda: NS(x=0., y=0., z=0.))
        e.spawn_road_z = {"ego": 0., "van": 14., "mock": 0.}
        van = Mock()
        e.actors = {"ego": e.ego, "van": van, "mock": Mock()}
        for z, vz in ((12.99, 0.), (14., -2.01), (14., 2.01)):
            van.get_location.return_value = NS(z=z)
            van.get_velocity.return_value = NS(z=vz)
            with self.assertRaisesRegex(AssertionError, "actor floor-drop during settle: van"):
                e.settle()
        van.get_location.return_value, van.get_velocity.return_value = NS(z=13.), NS(z=2.)
        e.settle()

    def test_rollout_floor_drop_retries_after_applied_tick(self):
        matrix._check_ego_floor_integrity(8.5, 10., -5., 0)
        for z, vz in ((8.49, 0.), (10., -5.01)):
            with self.assertRaisesRegex(matrix._PhysXT0Mismatch, "tick 7"):
                matrix._check_ego_floor_integrity(z, 10., vz, 7)
        loc = NS(z=10., distance=lambda other: abs(other.x))
        ego = NS(get_transform=lambda: NS(location=loc), get_velocity=lambda: NS(z=0.))
        path = [NS(transform=NS(location=NS(x=x, z=z))) for x, z in ((5., 1.), (0., 10.))]
        e = NS(run={}, frame=0, path=path, ego=ego, position=lambda actor: (0., 0.),
               observe=lambda: (step(), {1, 2}), drive=Mock(side_effect=lambda *a, **kw: setattr(loc, "z", 8.)))
        with (patch.object(matrix, "_setup", return_value=(NS(id=1), NS(id=2))),
              patch.object(matrix, "_hazard", return_value=[]),
              self.assertRaisesRegex(matrix._PhysXT0Mismatch, "tick 1")):
            matrix._rollout(e, {"mechanism": "lead_hard_brake"}, "N", "exogenous")
        e.drive.assert_called_once()

    def _matrix_floor_case(self, collision):
        from contextlib import nullcontext

        root = dict(root_id=0, town="Town12", mechanism="lead_hard_brake")
        path = [NS(transform=NS(location=NS(z=10.)))]

        def episode(api, client, world, args, root, run, **kw):
            run.update(origin_m=0., prior_sha256=None)
            velocity = NS(z=0.)
            ego = NS(get_transform=lambda: NS(location=NS(z=10.)), get_velocity=lambda: velocity)
            e = NS(run=run, frame=0, path=path, ego=ego, position=lambda actor: (56., 0.),
                   observe=lambda: (step(), {1, 2}))

            def drive(msg, **kwargs):
                e.frame += 1
                run["decisions"].append(dict(frame=e.frame))
                if e.frame == 1 and collision:
                    run["collisions"].append(dict(frame=1, other_actor_id=2))
                if e.frame == 2 and run["physx_t0_retries"] == 0:
                    velocity.z = -5.01 if collision else -6.
                return dict(u_applied=dict(brake=0.))

            e.drive = drive
            return nullcontext(e)

        with (TemporaryDirectory() as tmp, patch.object(matrix, "_connect", return_value=(None, None, {})),
              patch.object(matrix, "discover_firewalled_dev12_roots", return_value=[root]),
              patch.object(matrix, "_load_rollout_town"), patch.object(matrix, "_episode", side_effect=episode),
              patch.object(matrix, "_setup", return_value=(NS(id=1), NS(id=2))),
              patch.object(matrix, "_hazard", return_value=[]),
              patch.object(matrix, "_lane_footprint", return_value=(0., True))):
            path_out = Path(tmp) / "floor.jsonl"
            matrix.main(["--out-jsonl", str(path_out), "--arms", "B5", "--roots", "0", "--regimes", "N"])
            row, = matrix.iter_jsonl(path_out)
            self.assertEqual((row["status"], row["metrics"]["ticks"]), ("PASS", 87))
            return row

    def test_post_impact_descent_preserves_unsafe_rollout(self):
        row = self._matrix_floor_case(collision=True)
        self.assertFalse(row["safe"])
        self.assertEqual(row["run"]["collisions"], [dict(frame=1, other_actor_id=2)])
        self.assertEqual(row["run"]["physx_t0_retries"], 0)
        self.assertNotIn("discarded_retry_attempts", row["run"])

    def test_pending_live_contact_during_floor_check(self):
        log = fixtures.CollisionLog("impact")
        hit = dict(frame=1, other_actor_id=2)
        ego = NS(get_transform=lambda: NS(location=NS(z=8.)), get_velocity=lambda: NS(z=-5.01))
        e = NS(ego=ego, run=dict(collisions=[]), log=log, path=[NS(transform=NS(location=NS(z=10.)))])
        with patch.object(log, "drain", side_effect=lambda: log.events.append(hit)):
            matrix._check_ego_floor(e, 2)
        self.assertEqual(e.run["collisions"], [hit])

    def test_collision_free_drop_retries_and_audits_discarded_run(self):
        row = self._matrix_floor_case(collision=False)
        self.assertTrue(row["safe"])
        self.assertEqual(row["run"]["physx_t0_retries"], 1)
        self.assertEqual(row["run"]["discarded_retry_attempts"], [
            dict(attempt=0, reason="ego floor-drop at tick 2: z=10.0, road_z=10.0, vz=-6.0",
                 ticks=2, collisions=0)])

    def test_free_fall_rejected_by_episode_verification(self):
        root = dict(root_id=1, mechanism="lead_hard_brake")
        run = dict(actors={"ego": 7}, snapshots=[])
        row = dict(root, root=root, status="PASS", regime="E", run=run, seal={}, metrics={})
        def snapshot(frame, z, vz):
            return dict(frame=frame, actors=[dict(actor_id=8, vz=-20.), dict(actor_id=7, z=z, vz=vz)])

        run["snapshots"] = [snapshot(2, 5., 0.), snapshot(4, 1., -5.)]
        critical._check_ego_snapshots(run)  # A gap of two ticks cannot establish a one-tick drop.
        for last in (snapshot(3, 5., -20.), snapshot(3, 2.99, 0.)):
            run["snapshots"][-1] = last
            with (patch.object(matrix, "_load_panels", side_effect=lambda paths, **kw: kw["on_row"](row)),
                  self.assertRaisesRegex(ValueError, "ego floor-drop free-fall detected")):
                critical._load_groups({}, "discover", [(None, (), [])], False, {"1": root})
            # An earlier clocked impact explains crash motion. A later or
            # unclocked impact cannot excuse a preceding floor drop.
            critical._check_ego_snapshots(dict(run, collisions=[dict(frame=2)]))
            for event in (dict(frame=4), {}):
                with self.assertRaisesRegex(ValueError, "ego floor-drop free-fall detected"):
                    critical._check_ego_snapshots(dict(run, collisions=[event]))

    def test_cli_defaults_overrides_and_prior_pin(self):
        with TemporaryDirectory() as tmp:
            prior = Path(tmp) / "prior.json"
            prior.write_text('{"weights":{"gap_m":0.1}}')
            digest = sha256(prior.read_bytes()).hexdigest()
            common = ["--arms", "HEGEL_TREE", "--out-jsonl", str(Path(tmp) / "out.jsonl")]
            options = ["--library-version", "v3", "--prior-model-json", str(prior),
                       "--allow-learned-residual", "--require-prior-digest", digest]
            with patch.object(matrix, "_run_matrix") as collect:
                matrix.main(common)
                legacy = matrix._policy_config(collect.call_args.args[0], "HEGEL_TREE")
                self.assertNotIn("lane_verifier_version", legacy)
                self.assertNotIn("allow_learned_residual", legacy)
                matrix.main(common + options)
                args = collect.call_args.args[0]
                config = matrix._policy_config(args, "HEGEL_TREE")
                self.assertTrue(config["allow_learned_residual"])
                self.assertEqual(config["monitor_version"], "predictive_v1")
                self.assertTrue(config["conditional_recovery"])
                self.assertEqual(config["lane_verifier_version"], "actual_v1")
                self.assertNotIn("allow_learned_residual", matrix._policy_config(args, "G6"))
                seal = matrix.policy_seal("HEGEL_TREE", config)
                matrix._verify_prior_digest(args, {"HEGEL_TREE": seal})
                worker = matrix._tree_worker()
                ack = worker.handle(dict(cmd="reset", episode_id="test", mode="contingency", config=config))
                self.assertEqual(ack["prior_sha256"], digest)
                self.assertTrue(matrix._recorded_seal("HEGEL_TREE", dict(ack, config=config), seal).digest())
                matrix.main(common + options + ["--lane-verifier-version", "legacy", "--monitor-version",
                                                "legacy_v0", "--no-conditional-recovery"])
                explicit = matrix._policy_config(collect.call_args.args[0], "HEGEL_TREE")
                self.assertEqual(explicit["lane_verifier_version"], "legacy")
                self.assertEqual(explicit["monitor_version"], "legacy_v0")
                self.assertFalse(explicit["conditional_recovery"])
            with patch.object(matrix, "_connect") as connect:
                for flags in (options[:-1] + ["0"*64], options[:-1] + ["bad"],
                              ["--require-prior-digest", digest]):
                    with self.assertRaisesRegex(ValueError, "require-prior-digest"):
                        matrix.main(common + flags)
                connect.assert_not_called()

    def test_batch_flags_pin_before_rollout(self):
        with TemporaryDirectory() as tmp:
            path, prior = Path(tmp) / "batch.json", Path(tmp) / "prior.json"
            prior.write_text('{"weights":{"gap_m":0.1}}')
            entry = dict(label="ablation", arm="HEGEL_TREE", out_jsonl=str(Path(tmp) / "out.jsonl"),
                         include_lane_geometry=True, lane_verifier_version="actual_v1", library_version="v3",
                         allow_learned_residual=True, prior_model_json=str(prior), require_prior_digest="0"*64)
            path.write_text(json.dumps(dict(schema="arm-batch/1", entries=[entry])))
            cli = ["--arm-batch-json", str(path)]
            with patch.object(matrix, "_collect_matrix") as collect:
                matrix.main(cli)
                args, (arm,) = collect.call_args.args[1][0]
                self.assertTrue(args.include_lane_geometry)
                config = matrix._policy_config(args, arm)
                self.assertEqual(config["lane_verifier_version"], "actual_v1")
                self.assertTrue(config["allow_learned_residual"])
            with patch.object(matrix, "_connect") as connect, self.assertRaisesRegex(ValueError, "prior digest"):
                matrix.main(cli)
            connect.assert_not_called()
            digest = entry["require_prior_digest"] = sha256(prior.read_bytes()).hexdigest()
            path.write_text(json.dumps(dict(schema="arm-batch/1", entries=[entry])))
            with patch.object(matrix, "_collect_matrix") as collect:
                matrix.main(cli + ["--require-prior-digest", digest])
                collect.assert_called_once()
            with patch.object(matrix, "_connect") as connect:
                conflict = "conflicting require_prior_digest between CLI and arm-batch entry"
                with self.assertRaisesRegex(ValueError, conflict):
                    matrix.main(cli + ["--require-prior-digest", "0"*64])
                connect.assert_not_called()


class StagedScreenTests(unittest.TestCase):
    @staticmethod
    def profile(tick=None):
        events = [] if tick is None else [dict(frame=100 + tick, other_actor_id=2)]
        return matrix.extract_contact_profile(dict(timeline=dict(observation_start_frame=100),
                                                   actors=dict(ego=1, cross=2), collisions=events))

    @classmethod
    def panel(cls, locked, *, excess=None, harm=False):
        panels = {}
        family = "f2" if locked else "f1"
        for regime in screen.REGIMES if locked else screen.loop.REGIMES:
            base = dict(family_uid=family, safe=regime != "E", rescue_eligible=regime == "E",
                        contacts=set(), contact_profile=cls.profile(),
                        motion=[(0., 12.)]*87, v_ref=12.)
            trial = dict(base, safe=True, motion=[(0., 11.39 if excess == regime else 11.4)]*87)
            cell = dict(B0=base, B0_emg=base.copy(), HEGEL_TREE=trial)
            if harm and regime == "N":
                base["safe"] = trial["safe"] = False  # Only B0_emg is safe.
            if locked:
                cell["B5"] = dict(base, safe=True, coupling=EpisodeCouplingOutcome(
                    True, True, 0, None, "applied_divergence"))
            panels[family, regime, "exogenous"] = cell
        return panels

    def test_comparator_required_before_loading(self):
        with patch.object(screen.dev_manifest_v2, "load_manifest_v2") as load:
            for shards in (None, [], ()):
                with self.assertRaisesRegex(ValueError, "B0_emg"):
                    screen.evaluate_selection_only(None, None, None, [1], b0_emg_shards=shards)
                with self.assertRaisesRegex(ValueError, "B0_emg"):
                    screen.evaluate_locked_confirmation(None, None, None, [1], [2], b0_emg_shards=shards)
            load.assert_not_called()

    def test_staged_earlier_collision_requires_both_clocks(self):
        dev = [screen.DevEpisodeOutcome(r, "disc", r, True) for r in screen.loop.REGIMES]
        entry = screen.tree_promotion.evaluate_t0_qualification(dev, dev, support_ok=True, panel_complete=True)
        seals = {"B0_emg": Mock(digest=lambda: "emergency")}
        error = "staged screen requires clocked contact_profile for all candidate and B0_emg episodes"
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=({}, entry, "a"*64)),
              patch.object(screen, "_partition") as read):
            for locked in (False, True):
                panels = self.panel(locked)
                cell = panels["f2" if locked else "f1", "E", "exogenous"]
                for arm, tick in (("B0", 75), ("HEGEL_TREE", 75), ("B0_emg", 80)):
                    cell[arm].update(safe=False, contacts={"cross"}, contact_profile=self.profile(tick))

                def evaluate():
                    read.side_effect = ([(self.panel(False), seals)] if locked else []) + [(panels, seals)]
                    if locked:
                        return screen.evaluate_locked_confirmation(
                            None, None, None, [1], [2], ["emg"], confirmation_b0_emg_shards=["confirmation_emg"])
                    return screen.evaluate_selection_only(None, None, None, [1], ["emg"])

                report = evaluate()
                self.assertEqual(report["status"], "REJECTED")
                self.assertIn("b0_emg_protected_harm", report["failed_gates"])
                for arm in ("B0_emg", "HEGEL_TREE"):
                    with patch.dict(cell[arm], contact_profile=None), self.assertRaisesRegex(ValueError, error):
                        evaluate()
                    # Even collision-free episodes need a measured contact clock.
                    clean = panels["f2" if locked else "f1", "N", "exogenous"][arm]
                    with patch.dict(clean, contact_profile=None), self.assertRaisesRegex(ValueError, error):
                        evaluate()

    def test_v3_upgraded_support_and_provenance(self):
        from hegel_contingency.tree_provenance import TreeExecutionSeal, TreePathReceipt
        from hegel_contingency.tree_schema import build_json_schema

        tree = dict(TREE, library_version="v2")
        support = {"leaves": {"": {"status": "ACTIVE_ELIGIBLE"}}}
        self.assertTrue(screen.loop._support_ok(tree, support, "v3"))
        support["leaves"][""]["status"] = "INSUFFICIENT_SUPPORT"
        self.assertFalse(screen.loop._support_ok(tree, support, "v3"))
        compiled = tree_compile.compile_tree(tree, library_version="v3", upgrade_v2=True)
        seal = TreeExecutionSeal.create(compiled, tree=tree, guard_bank_sha256="1"*64, prior_sha256=None,
                                        physical_library_sha256="2"*64, follower_model_sha256="3"*64,
                                        recovery_sha256="4"*64)
        grammar = build_json_schema("v3")["$defs"]["LeafActionSpec"]
        self.assertEqual(seal.action_catalog_sha256,
                         canonical_digest({"grid": tree_compile.GRID68, "grammar": grammar}))
        last = GRID_V3[-1].contract_id
        receipt = TreePathReceipt.create(compiled, route(compiled, {}, -1), selected_contract_id=last)
        self.assertTrue(receipt.mask & (1 << 67))
        receipt.verify(compiled, {}, -1, selected_contract_id=last)
        with self.assertRaisesRegex(ValueError, "outside leaf mask"):
            TreePathReceipt.create(compiled, route(compiled, {}, 1), selected_contract_id=last)
        held = TreePathReceipt.create(compiled, route(compiled, {}, 1), "", last)
        held.verify(compiled, {}, 1, owner_leaf="", selected_contract_id=last)

    def test_absolute_profile_caps_and_emergency_harms(self):
        dev = [screen.DevEpisodeOutcome(r, "disc", r, True) for r in screen.loop.REGIMES]
        entry = screen.tree_promotion.evaluate_t0_qualification(dev, dev, support_ok=True, panel_complete=True)
        seals = {"B0_emg": Mock(digest=lambda: "emergency")}
        with (patch.object(screen.dev_manifest_v2, "load_manifest_v2", return_value={}),
              patch.object(screen, "_admission", return_value=({}, entry, "a"*64)),
              patch.object(screen, "_partition") as read):
            for locked in (False, True):
                for case, failed in (({}, None), (dict(excess="N"), "c_n"), (dict(excess="R"), "c_r"),
                                     (dict(harm=True), "b0_emg_protected_harm")):
                    read.side_effect = ([(self.panel(False), seals)] if locked else []) + [
                        (self.panel(locked, **case), seals)]
                    if locked:
                        report = screen.evaluate_locked_confirmation(
                            None, None, None, [1], [2], ["emg"], confirmation_b0_emg_shards=["confirmation_emg"])
                    else:
                        report = screen.evaluate_selection_only(None, None, None, [1], ["emg"])
                    if failed:
                        self.assertEqual(report["status"], "REJECTED")
                        self.assertIn(failed, report["failed_gates"])
                    else:
                        self.assertEqual(report["status"], "PASSED_ENGINEERING_SCREEN" if locked
                                         else "PASSED_SELECTION")
                        self.assertAlmostEqual(report["c_n"], .05)
                        self.assertAlmostEqual(report["c_r"], .05)
                        self.assertFalse(report["vs_b0_emg"]["protected_harms"])
            read.side_effect = [(self.panel(False, harm=True), seals)]
            rejected = screen.evaluate_locked_confirmation(None, None, None, [1], [2], ["emg"])
            self.assertEqual(rejected["status"], "REJECTED")  # No second read after failed selection.
            with patch.object(matrix.telemetry, "compute_legacy_profile_burden", return_value=.05):
                read.side_effect = [(self.panel(False), seals), (self.panel(True), seals)]
                tie = screen.evaluate_locked_confirmation(
                    None, None, None, [1], [2], ["emg"], confirmation_b0_emg_shards=["confirmation_emg"])
                self.assertEqual(tie["failed_gates"], [])


class RetryAuditTests(unittest.TestCase):
    def test_calibration_does_not_retry_floor_drop_with_collision_on_close(self):
        from contextlib import contextmanager

        @contextmanager
        def episode(api, client, world, args, root, run, **kwargs):
            try:
                yield NS(observe=lambda: (step(), set()))
            except matrix._PhysXT0Mismatch:
                # The live collision log is copied to the run when the episode closes.
                run["collisions"].append(dict(frame=1, other_actor_id=2))
                raise

        args = NS(prehistory_s=0., tm_port=8000, follower_cohort="irreversible_legacy")
        root = dict(root_id=0, town="Town12")
        drop = matrix._PhysXT0Mismatch("actor dropped through largemap floor during settle")
        with (patch.object(matrix, "_episode", side_effect=episode),
              patch.object(matrix, "_setup", side_effect=[drop, None, None]) as setup):
            with self.assertRaisesRegex(matrix._PhysXT0Mismatch, "floor during settle"):
                matrix._canonical_largemap_t0(None, None, None, args, root, "N", "exogenous",
                                              {}, "digest", {"arm": "B0"}, {})
            setup.assert_called_once()

    def test_continuation_records_each_discarded_attempt_per_policy(self):
        from hegel_contingency.tree_schema import EMPTY_TREE
        from test_v4_carla_dev29_and_telemetry import PhysXT0Tests, matrix as runner

        harness = PhysXT0Tests()
        steps = [harness.step(tick) for tick in range(3)]
        jitter = [harness.step(offset=2. ** -12)]

        def floor_check(e, tick):
            if e.run["physx_t0_retries"] == 1 and tick == 2:
                runner._check_ego_floor_integrity(10., 10., -6., tick)

        with (TemporaryDirectory() as tmp,
              harness.episodes(Path(tmp), steps, jitter, steps, steps, steps) as (cli, attempts)):
            tree, incumbent, request, output = [Path(tmp) / name for name in
                                               ("tree.json", "incumbent.jsonl", "request.json", "branches.jsonl")]
            tree.write_text(json.dumps(EMPTY_TREE))
            cli += ["--tree-json", str(tree), "--arms", "HEGEL_TREE"]
            runner.main(cli + ["--out-jsonl", str(incumbent)])
            row, = runner.iter_jsonl(incumbent)
            request.write_text(runner.encode_msg(dict(
                root_id=0, regime="N", timing="exogenous", policies=["PASS", "FULL_ADMISSIBLE"],
                anchor_tick=2, anchor_trace_decisions=row["run"]["decisions"])))
            with patch.object(runner, "_check_ego_floor", side_effect=floor_check):
                runner.main(cli + ["--continuation-request-json", str(request),
                                   "--continuation-out-jsonl", str(output)])
            retried, clean = runner.iter_jsonl(output)
            self.assertEqual([e.frame for e in attempts], [3, 0, 2, 3, 3])
            self.assertEqual(retried["physx_t0_retries"], 2)
            self.assertEqual(retried["discarded_retry_attempts"], [
                dict(attempt=0, reason="t=0 observation differed from frozen initial state", ticks=0, collisions=0),
                dict(attempt=1, reason="ego floor-drop at tick 2: z=10.0, road_z=10.0, vz=-6.0",
                     ticks=2, collisions=0)])
            self.assertEqual(clean["physx_t0_retries"], 0)
            self.assertNotIn("discarded_retry_attempts", clean)
