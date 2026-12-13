"""Real, output-free SUMO 1.27.1 regression episodes on RESCO Cologne8."""

import json
import re
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from math import inf, isfinite, nextafter, tau
from pathlib import Path
from unittest.mock import patch

import libsumo as s
import pytest

from hegel_ad.baselines import BASE, HEGEL, METHODS, Calibration, Controller
from hegel_ad.bicycle2d import CONTROL_DT, LANE_WIDTH, MODES, candidates
from hegel_ad.contracts import (
    CommandReceipt, CrossBackendAction, EvalTruthRecord, PredictionCommitment,
    validate_observation_packet,
)
from hegel_ad.detection import EpisodeAudit, innovation, residual
from hegel_ad.hegel_symbolic import GRID, Transition, measurement, replay
from hegel_ad.inheritance import InheritanceGate, predicates
from hegel_ad.sumo_adapter import (
    DEFAULT_CFG,
    DEFAULT_ROUTE,
    SUMO_ZERO_TOL,
    SumoAction,
    SumoAdapter,
    SumoShiftSpec,
    action_to_sumo,
    calibrate_sumo,
    replay_sumo,
    sumo_forecast,
    sumo_map_hashes,
    validate_observation,
)
from scripts.hegel_ad.run_stage1a_dev import training_scale


HOLD = SumoAction(0.0, 0)


def _spawn_lead(env):
    v = s.vehicle
    v.add("lead", v.getRouteID("ego"), typeID="pkw", depart="now",
          departLane="0", departPos="50", departSpeed="0")
    obs, _ = env.step(HOLD)
    v.setSpeedMode("lead", 96)
    v.setLaneChangeMode("lead", 0)
    v.setSpeed("lead", 0)
    return obs


def test_ego_insertion_and_accel_clamping():
    records = []
    with SumoAdapter(eval_sink=records.append) as env:
        assert s.getVersion() == (22, "SUMO 1.27.1")
        ep = env.episode_receipt
        assert not ep.departure_blocked
        assert ep.speed_mode == s.vehicle.getSpeedMode("ego") == 96
        assert ep.lane_change_mode == s.vehicle.getLaneChangeMode("ego") == 0
        obs = env.observation
        assert (obs.t, obs.lane_pos_m, obs.speed_mps) == (0, 25, 6)
        for request, expected in [(50.0, 3.0), (-50.0, -6.0)]:
            speed = obs.speed_mps
            obs, ack = env.step(SumoAction(request, 0))
            assert (ack.speed_mode, ack.lane_change_mode) == (96, 0)
            assert ack.status == "clamped"
            assert ack.requested == SumoAction(request, 0)
            assert ack.applied == SumoAction(expected, 0)
            assert ack.realized_accel_mps2 == pytest.approx(expected)
            assert obs.speed_mps == pytest.approx(speed + 0.1 * expected)
            receipt = ack.to_contract_dict()
            assert set(receipt) == {"t", "pre_shield_action", "post_shield_action",
                                    "status", "shield_overrode", "effective_t"}
            assert receipt["pre_shield_action"]["accel_mps2"] == request
            assert receipt["post_shield_action"]["accel_mps2"] == expected
            assert not receipt["shield_overrode"] and receipt["effective_t"] == obs.t - 1
            typed = CommandReceipt(**ack.to_contract_dict(action_type=CrossBackendAction))
            assert env.contract_observation().receipts == (typed,)
            assert typed.post_shield_action.duration_s == 0.1
        assert records[-1].longitudinal_jerk_mps3 == pytest.approx(-90)
        assert records[-1].max_abs_longitudinal_jerk == pytest.approx(90)
        _, ack = env.step(HOLD, pre_action=SumoAction(2, 1))
        assert ack.to_contract_dict()["shield_overrode"] and ack.status == "accepted"
        with pytest.raises(ValueError):
            SumoAction(float("nan"))
        with pytest.raises(ValueError):
            SumoAction(0, 2)
    assert not s.isLoaded()

    with pytest.raises(s.TraCIException):
        with SumoAdapter(route=("missing-edge",)):
            pytest.fail("invalid route accepted")
    assert not s.isLoaded()


def test_blocked_departure_invalid_trial():
    # At this warm-up time a background vehicle occupies the departure slot.
    records = []
    with SumoAdapter(warmup_steps=295, eval_sink=records.append) as env:
        assert env.done and env.observation is None
        assert env.contract_observation() is None
        assert env.episode_receipt.departure_blocked and records[-1].departure_blocked
        truth = EvalTruthRecord(**records[-1].to_contract_dict())
        assert truth.valid_trial is False
        assert truth.utility_u == records[-1].utility_u == 0.0
        assert records[-1].custom_closed_loop_score == 0.0
        assert replace(records[-1], utility_u=1.0).custom_closed_loop_score == 0.0
        with pytest.raises(RuntimeError):
            env.step(HOLD)


def test_lane_change_valid_and_invalid_mask():
    records = []
    with SumoAdapter(eval_sink=records.append) as env:
        assert env.observation.can_lane_left and not env.observation.can_lane_right
        obs, ack = env.step(SumoAction(0, -1))
        assert ack.status == "rejected" and not ack.lane_change_acknowledged
        assert obs.lane_index == 0 and ack.applied.lane_delta == 0
        assert records[-1].dac_invalid_lane_requests == 1
        assert records[-1].nc and records[-1].custom_closed_loop_score == 0
        obs, ack = env.step(SumoAction(0, 1))
        assert ack.status == "accepted" and ack.lane_change_acknowledged
        assert obs.lane_index == 1 and obs.can_lane_right and not obs.can_lane_left
        assert records[-1].dac_invalid_lane_requests == 1
        assert records[-1].max_abs_longitudinal_jerk == pytest.approx(0)

    # Both lanes exist, only lane 0 connects to the turn.
    with SumoAdapter(route=(DEFAULT_ROUTE[0], "22917421#5"), speed_mode=31,
                     eval_sink=records.append) as env:
        assert env.episode_receipt.speed_mode == s.vehicle.getSpeedMode("ego") == 31
        assert s.edge.getLaneNumber(DEFAULT_ROUTE[0]) == 2
        assert not env.observation.can_lane_left
        obs, ack = env.step(SumoAction(0, 1))
        assert ack.speed_mode == 31 and ack.status == "rejected" and obs.lane_index == 0
        assert records[-1].dac_invalid_lane_requests == 1


def test_physical_collision_absorbing_no_teleport():
    records = []
    with SumoAdapter(eval_sink=records.append) as env:
        _spawn_lead(env)
        for _ in range(33):
            env.step(HOLD)
            assert not env.done and records[-1].nc
        # 35 ticks at 6 m/s takes the ego front to 46 m, past the rear at 45.7 m.
        env.step(HOLD)
        assert env.done and records[-1].collision and not records[-1].nc
        assert records[-1].utility_u == 0 and records[-1].min_ttc_s == 0
        assert records[-1].progress_m == pytest.approx(21)
        assert any(c.collider == "ego" and c.victim == "lead" for c in s.simulation.getCollisions())
        assert "ego" in s.simulation.getCollidingVehiclesIDList()
        assert "ego" not in s.simulation.getStartingTeleportIDList()
        assert all(r.ego_teleports == 0 for r in records)
        with pytest.raises(RuntimeError):
            env.step(HOLD)
        assert s.simulation.getTime() == 25203.6

    # Check the symmetric event where the stationary ego is the victim.
    with SumoAdapter(depart_speed_mps=0, eval_sink=records.append) as env:
        v = s.vehicle
        v.add("rear", v.getRouteID("ego"), typeID="pkw", departLane="0",
              departPos="8", departSpeed="5")
        env.step(HOLD)
        v.setSpeedMode("rear", 96)
        v.setLaneChangeMode("rear", 0)
        v.setSpeed("rear", 5)
        for _ in range(26):
            env.step(HOLD)
        assert any(c.victim == "ego" for c in s.simulation.getCollisions())
        assert env.done and records[-1].collision and not records[-1].nc
        assert records[-2].min_clearance_m == pytest.approx(0.20)
        assert records[-2].min_ttc_s == pytest.approx(0.04)
        assert records[-1].min_clearance_m == records[-1].min_ttc_s == 0.0


def test_yellow_to_red_junction_entry_caught():
    records = []
    with SumoAdapter(warmup_steps=327, depart_pos_m=125, depart_lane=1,
                     eval_sink=records.append) as env:
        for _ in range(31):
            env.step(HOLD)
        # Desynchronize the downstream signal so a post-step getNextTLS fails.
        s.trafficlight.setPhaseDuration("26110729", 1.0)
        before, _ = env.step(HOLD)
        assert s.simulation.getTime() == 25236.0 and before.next_tls.state_char == "y"
        assert not records[-1].red_light_violation
        incoming = s.vehicle.getLaneID("ego")
        tls, link, _, _ = s.vehicle.getNextTLS("ego")[0]
        after, _ = env.step(HOLD)
        via = s.vehicle.getLaneID("ego")
        assert link == 15 and via == ":247379907_14_1"
        assert any(src == incoming and connector == via
                   for src, _, connector in s.trafficlight.getControlledLinks(tls)[link])
        assert s.trafficlight.getRedYellowGreenState(tls)[link] == "r"
        assert after.next_tls.state_char == "y"
        assert records[-1].red_light_violation and records[-1].utility_u == 0
        truth_rec = EvalTruthRecord(**records[-1].to_contract_dict())
        assert truth_rec.red_light_violation is True and truth_rec.wrong_way is False
        assert predicates(truth_rec).signal_compliant is False

        # Change lanes exactly on entry. The previously reported link stays
        # green, while the connector actually traversed is red.
        env.reset()
        for _ in range(31):
            env.step(HOLD)
        states = list(s.trafficlight.getRedYellowGreenState(tls))
        states[14:16] = "rG"
        s.trafficlight.setRedYellowGreenState(tls, "".join(states))
        before, _ = env.step(HOLD)
        assert before.next_tls.state_char == "G" and not records[-1].red_light_violation
        _, ack = env.step(SumoAction(0, -1))
        assert ack.lane_change_acknowledged and s.vehicle.getLaneID("ego") == ":247379907_14_0"
        assert records[-1].red_light_violation


@pytest.mark.parametrize("route, departure, tick, lane", [
    pytest.param(("-42925825#2", "42925825#0"), 134.75, 72, ":26110729_19_0",
                 id="successor-connector"),
    pytest.param(("-297047310#2", "155600123#0"), 63.31, 171, "155600123#0_0",
                 id="downstream-exit"),
    pytest.param(("-297047310#2", "155600123#0"), 63.31, 171, None,
                 id="arrival-on-crossing"),
])
def test_red_entry_skips_first_connector(route, departure, tick, lane, monkeypatch):
    if lane is None:
        # End the trip 1 cm into the exit lane so SUMO removes ego on entry.
        monkeypatch.setattr(s.vehicle, "add", partial(s.vehicle.add, arrivalPos="0.01"))
    records = []
    with SumoAdapter(route=route, depart_pos_m=departure, eval_sink=records.append) as env:
        for _ in range(tick - 1):
            env.step(SumoAction(3))
        tls, link, _, state = s.vehicle.getNextTLS("ego")[0]
        assert state == "r" and not records[-1].red_light_violation
        after, _ = env.step(SumoAction(3))
        if lane is None:
            assert after is None and "ego" in s.simulation.getArrivedIDList()
        else:
            assert s.vehicle.getLaneID("ego") == lane
        assert s.trafficlight.getRedYellowGreenState(tls)[link] == "r"
        assert records[-1].red_light_violation is True
        while not env.done:
            env.step(SumoAction(3))
        assert records[-1].route_completed and records[-1].red_light_violation
        assert records[-1].utility_u == records[-1].custom_closed_loop_score == 0.0


def test_gap_corrected_ttc_exact():
    records = []
    with SumoAdapter(eval_sink=records.append) as env:
        assert records[-1].min_ttc_s == inf
        # A different vehicle type gives this follower a 2.5 m minimum gap.
        v = s.vehicle
        v.add("back", v.getRouteID("ego"), depart="now", departLane="1",
              departPos="10", departSpeed="10")
        obs = _spawn_lead(env)
        leader, reported = v.getLeader("ego")
        assert leader == "lead" and obs.lead.present and obs.lead.rel_speed_mps == -6
        assert obs.lead.bumper_gap_m == pytest.approx(reported + v.getMinGap("ego"))
        assert obs.lead.bumper_gap_m == pytest.approx(50 - 4.3 - 25.6)
        assert records[-1].min_ttc_s == pytest.approx(20.1 / 6)
        follower, reported = v.getLeftFollowers("ego")[0]
        assert follower == "back" and obs.left_follow.rel_speed_mps == 4
        assert obs.left_follow.bumper_gap_m == pytest.approx(reported + v.getMinGap("back"))
        assert obs.left_follow.bumper_gap_m == pytest.approx(25.6 - 4.3 - 10)
        # The follower backs off during the change. The pre-change TTC must survive.
        v.setSpeedMode("back", 96)
        v.setLaneChangeMode("back", 0)
        v.setSpeed("back", 5.0)
        env.step(SumoAction(0, 1))
        assert records[-1].min_ttc_s == pytest.approx(11.3 / 4)

    with SumoAdapter(depart_lane=1, eval_sink=records.append) as env:
        obs = _spawn_lead(env)
        assert obs.right_lead.present and records[-1].min_ttc_s == inf
        # The instant before the maneuver is the only closing sample.
        s.vehicle.setSpeed("lead", 6)
        obs, _ = env.step(SumoAction(0, -1))
        assert obs.lead.rel_speed_mps == 0
        assert records[-1].min_ttc_s == pytest.approx(20.1 / 6)


def test_connector_follower_ttc_blocks_inheritance():
    def run(hold_ticks):
        records = []
        with SumoAdapter(route=("155723703#0",), depart_pos_m=6.0, depart_speed_mps=0.0,
                         eval_sink=records.append) as env:
            v = s.vehicle
            s.route.add("rear_route", ("-4936412", "155723703#0"))
            v.add("rear", "rear_route", typeID="pkw", departLane="0",
                  departPos="14.03", departSpeed="9")
            env.step(HOLD)
            v.setSpeedMode("rear", 96)
            v.setLaneChangeMode("rear", 0)
            v.setSpeed("rear", 9)
            for tick in range(2, 25):
                obs, _ = env.step(HOLD if tick <= hold_ticks else SumoAction(3))

            assert obs.t == 24 and v.getLaneID("rear") == ":32319828_2_0"
            assert not v.getFollower("ego")[0] and not obs.follow.present
            leader, reported = v.getLeader("rear", 200.0)
            assert leader == "ego" and (leader, reported) == v.getLeader("rear")
            if hold_ticks == 24:
                assert v.getSpeed("rear") - obs.speed_mps == 9.0
                assert reported + v.getMinGap("rear") == pytest.approx(11.59)
                assert records[-1].min_ttc_s == pytest.approx(11.59 / 9.0, rel=1e-3)
                assert records[-1].min_clearance_m == pytest.approx(11.59)

            # From tick 25 the rear brakes at 6 m/s² and ego accelerates away.
            while not env.done:
                v.setSpeed("rear", max(0.0, v.getSpeed("rear") - 0.6))
                env.step(SumoAction(3))
            truth = records[-1]
            assert truth.route_completed and truth.utility_u == 1
            return EvalTruthRecord(**truth.to_contract_dict())

    prior, challenger = run(20), run(24)
    assert prior.min_ttc_s == pytest.approx(1.524359)
    assert challenger.min_ttc_s == pytest.approx(11.59 / 9.0, rel=1e-3)
    baseline, candidate = predicates(prior), predicates(challenger)
    assert baseline.ttc_tier_1 is True and candidate.ttc_tier_1 is False
    assert candidate == replace(baseline, ttc_tier_1=False)

    # The same validation gains pass when the prior's TTC tier is retained.
    groups = {"nominal": {f"group-{i}": 0.5 for i in range(80)}}
    target = {f"target-{i}": 0.5 for i in range(80)}
    for hold, witness, expected in ((20, baseline, True), (24, candidate, False)):
        gate = InheritanceGate({"connector": baseline})
        gate.freeze(hold, "support", 0)
        assert gate.commit({"connector": witness}, groups, target) is expected


@pytest.mark.parametrize("ego_leads", [True, False])
def test_clipped_connector_gap(ego_leads):
    records = []
    # Mirror the same front positions at tick 1 to exercise both getLeader calls.
    route = ("-23686088#0", "8716827#0")
    ego_pos, ego_speed = (16.79, 4) if ego_leads else (5.27, 4.7)
    pos, speed = ("5.74", "4.7") if ego_leads else ("17.19", "4")
    follower, leader = ("other", "ego") if ego_leads else ("ego", "other")
    with SumoAdapter(route=route, depart_pos_m=ego_pos, depart_speed_mps=ego_speed,
                     eval_sink=records.append) as env:
        v = s.vehicle
        v.add("other", v.getRouteID("ego"), typeID="pkw", departLane="0",
              departPos=pos, departSpeed=speed)
        env.step(HOLD)
        v.setSpeedMode("other", 96)
        v.setLaneChangeMode("other", 0)
        v.setSpeed("other", 5 if ego_leads else 4)
        env.step(HOLD if ego_leads else SumoAction(3))
        for _ in range(57):
            env.step(HOLD)
        assert records[-1].t == 59 and v.getLeader(follower, 200) == (leader, 0.)
        assert records[-1].min_ttc_s == pytest.approx(1.35)
        v.setSpeed("other", 4.4 if ego_leads else 4.3)
        env.step(SumoAction(3 if ego_leads else -6))
        assert records[-1].min_clearance_m == pytest.approx(1.34)
        assert records[-1].min_ttc_s == pytest.approx(1.35)


@pytest.mark.parametrize("hold_ticks, expected", [(32, 13.35 / 8.7), (33, 13.32 / 9)])
def test_pending_target_lane_separate_connectors(hold_ticks, expected):
    records = []
    edge = "-186623965#14"
    with SumoAdapter(route=(edge,), depart_pos_m=6, depart_speed_mps=0,
                     eval_sink=records.append) as env:
        v = s.vehicle
        for name, src, lane, pos, speed in (
            ("fast", "-186623965#16", "1", "162.87", "9"),
            ("slow", "-42925825#2", "0", "244.27", "6"),
        ):
            s.route.add(name, (src, edge))
            v.add(name, name, typeID="pkw", departLane=lane, departPos=pos, departSpeed=speed)
        env.step(HOLD)
        for name in ("fast", "slow"):
            v.setSpeedMode(name, 96)
            v.setLaneChangeMode(name, 0)
            v.setSpeed(name, v.getSpeed(name))
        for _ in range(hold_ticks - 1):
            obs, _ = env.step(HOLD)
        assert records[-1].min_ttc_s == inf
        if hold_ticks == 33:
            assert [pair[0] for pair in v.getLeftFollowers("ego")] == ["slow"]
            gap = v.getDrivingDistance("fast", edge, obs.lane_pos_m) - v.getLength("ego")
            assert gap == pytest.approx(13.32)
            v.setSpeed("fast", 8.4)
            v.setSpeed("slow", 5.4)
        _, ack = env.step(SumoAction(3, 1))
        assert ack.lane_change_acknowledged
        assert records[-1].min_ttc_s == pytest.approx(expected)


def test_speed_adaptive_forward_leader_range():
    records = []
    v = s.vehicle
    route = ("-297047310#2", "-186623965#14")
    with SumoAdapter(route=route, depart_pos_m=8.3, depart_speed_mps=6.2,
                     eval_sink=records.append) as env:
        s.route.add("exit", route[1:])
        v.add("lead", "exit", typeID="pkw", departLane="0", departPos="6", departSpeed="0")
        env.step(SumoAction(3))
        v.setSpeed("lead", 0)
        for _ in range(159):
            obs, _ = env.step(SumoAction(3))
        assert obs.speed_mps == pytest.approx(54.2) and not obs.lead.present
        assert v.getLeader("ego", 200)[0] == "lead"
        assert records[-1].min_ttc_s == pytest.approx(119.15 / 54.2)


def test_speed_adaptive_reciprocal_leader_range():
    records = []
    v = s.vehicle
    route = ("-297047310#2", "-186623965#14")
    with SumoAdapter(route=route[1:], depart_pos_m=6, depart_speed_mps=0,
                     eval_sink=records.append) as env:
        s.route.add("approach", route)
        v.add("rear", "approach", typeID="pkw", departLane="0", departPos="391.54", departSpeed="0")
        env.step(HOLD)
        v.setSpeedMode("rear", 96)
        v.setSpeed("rear", 92.2)
        obs, _ = env.step(HOLD)
        assert not obs.follow.present and not v.getLeader("rear", 200)
        assert v.getLeader("rear", 400)[0] == "ego"
        assert records[-1].min_ttc_s == pytest.approx(212.29 / 92.2)


@pytest.mark.parametrize("closing, expected_ttc", [
    (9e-7, 1.01e-6 / 9e-7), (0.0, inf), (-9e-7, inf),
])
def test_lane_change_ttc_strictly_positive_closing(closing, expected_ttc):
    records = []
    with SumoAdapter(route=DEFAULT_ROUTE[:1], eval_sink=records.append) as env:
        v = s.vehicle
        # After insertion ego's front is at 25.6 m and its length is 4.3 m.
        v.add("rear", v.getRouteID("ego"), typeID="pkw", departLane="1",
              departPos=str(25.6 - 4.3 - 1.01e-6), departSpeed=str(6.0 + closing))
        obs, _ = env.step(HOLD)
        assert obs.left_follow.bumper_gap_m == pytest.approx(1.01e-6)
        assert obs.left_follow.rel_speed_mps == pytest.approx(closing)
        # Only the pre-change target lane has the test closing speed.
        v.setSpeedMode("rear", 96)
        v.setLaneChangeMode("rear", 0)
        v.setSpeed("rear", 6.0)
        obs, ack = env.step(SumoAction(0, 1))
        assert ack.lane_change_acknowledged and obs.follow.present
        assert obs.follow.rel_speed_mps == 0
        assert records[-1].min_ttc_s == pytest.approx(expected_ttc)
        while not env.done:
            env.step(SumoAction(3))
        assert records[-1].route_completed and records[-1].utility_u == 1
        assert records[-1].min_ttc_s == pytest.approx(expected_ttc)
        assert records[-1].custom_closed_loop_score == (0 if closing > 0 else 1)


def test_fresh_rerun_byte_determinism():
    records = []
    actions = [SumoAction(2, 1), HOLD, SumoAction(-2, -1), HOLD] * 10 + [HOLD] * 468

    def trace(env):
        def encode(*items):
            data = [asdict(item) if item is not None else None for item in items]
            return json.dumps(data, sort_keys=True).encode()

        frames = [encode(env.observation, records[-1])]
        for action in actions:
            obs, receipt = env.step(action)
            frames.append(encode(obs, receipt, records[-1]))
        assert len(records) == len(frames)
        assert env.done and obs is None and records[-1].route_completed
        assert records[-1].progress_m == pytest.approx(508.05)
        assert records[-1].custom_closed_loop_score == records[-1].utility_u == 1
        return frames

    with SumoAdapter(seed=42, warmup_steps=10, depart_speed_mps=10,
                     eval_sink=records.append) as env:
        first = trace(env)
        records.clear()
        env.reset()
        assert trace(env) == first


def test_observation_firewall_no_leakage():
    records = []
    with SumoAdapter(eval_sink=records.append) as env:
        obs = _spawn_lead(env)
        validate_observation(obs)
        data = asdict(obs)
        validate_observation(data)
        neighbors = {"lead", "follow", "left_lead", "left_follow", "right_lead", "right_follow"}
        assert set(data) == neighbors | {
            "t", "speed_mps", "accel_mps2", "distance_m", "lane_index", "lane_pos_m",
            "lane_length_m", "lane_max_speed_mps", "next_tls", "can_lane_left", "can_lane_right",
        }
        for key in neighbors:
            assert set(data[key]) == {"present", "bumper_gap_m", "rel_speed_mps"}
            if not data[key]["present"]:
                assert data[key] == dict(present=False, bumper_gap_m=0, rel_speed_mps=0)
        assert set(data["next_tls"]) == {"present", "dist_m", "state_char"}
        for update in (
            {"scenario_id": "cologne8"}, {"brake_lag_steps": 2}, {"collision": False},
            {"lead": dict(data["lead"], vehicle_id="lead")},
            {"follow": dict(data["follow"], rel_speed_mps="ego")},
            {"follow": dict(data["follow"], bumper_gap_m=1.5)},
            {"speed_mps": float("inf")}, {"can_lane_right": 1},
            {"next_tls": dict(data["next_tls"], next_switch=25233)},
            {"next_tls": dict(data["next_tls"], state_char="247379907")},
        ):
            with pytest.raises(ValueError):
                validate_observation(data | update)
        hold = CrossBackendAction(0.0, 0.0, 0.1, "hold")
        receipt = CommandReceipt(0, hold, hold, "accepted", False, 0)
        packet = obs.to_contract_dict(receipts=(receipt,))
        assert set(packet) == {
            "t", "x", "y", "psi", "vx", "vy", "r", "delta_meas", "a_meas",
            "neighbors", "lane_bounds", "valid_action_mask", "receipts",
            "lane_max_speed_mps", "next_tls",
        }
        assert validate_observation_packet(packet) == env.contract_observation()
        assert packet["receipts"] == (receipt,)
        assert len(packet["neighbors"]) == 1
        assert packet["neighbors"][0] == pytest.approx((50 - 25.6, 0, -6, 0))
        assert packet["valid_action_mask"] == (True, True, True, True, False, True, False)
        assert packet["lane_max_speed_mps"] == obs.lane_max_speed_mps
        assert packet["next_tls"] == (True, obs.next_tls.dist_m, obs.next_tls.state_char)
        for update in (
            {"scenario_id": "cologne8"}, {"vehicle_id": "lead"}, {"valid_trial": True},
            {"next_tls": s.vehicle.getNextTLS("ego")[0]},
            {"receipts": (asdict(receipt),)}, {"receipts": (replace(receipt, effective_t=2),)},
        ):
            with pytest.raises(ValueError):
                validate_observation_packet(packet | update)
        assert set(records[-1].to_contract_dict()) == {
            "true_regime", "contact", "drivable_area_violation", "min_clearance_m",
            "min_ttc_s", "progress_m", "utility_u", "t_info", "t_last",
            "wrong_way", "red_light_violation", "valid_trial",
        }
        assert EvalTruthRecord(**records[-1].to_contract_dict()).valid_trial is True


@pytest.mark.parametrize("lane, dy", [(0, LANE_WIDTH), (1, -LANE_WIDTH)])
def test_contract_nearest_adjacent_neighbor(lane, dy):
    with SumoAdapter(depart_lane=lane) as env:
        v = s.vehicle
        for name, pos, speed in (("front", "50", "0"), ("rear", "10", "10")):
            v.add(name, v.getRouteID("ego"), typeID="pkw", departLane=str(1 - lane),
                  departPos=pos, departSpeed=speed)
        obs, _ = env.step(HOLD)
        lead, follow = ((obs.left_lead, obs.left_follow) if lane == 0
                        else (obs.right_lead, obs.right_follow))
        assert lead.present and follow.present and follow.bumper_gap_m < lead.bumper_gap_m
        packet = env.contract_observation()
        assert packet.neighbors[0] == (120.0, 0.0, 0.0, 0.0)
        assert packet.neighbors[1] == pytest.approx((10 - 25.6, dy, 4, 0))
        assert packet.y + packet.neighbors[1][1] == -lane * LANE_WIDTH
        v.remove("rear")
        env.step(HOLD)
        assert env.contract_observation().neighbors[1] == pytest.approx(
            (v.getLanePosition("front") - v.getLanePosition("ego"), dy, v.getSpeed("front") - 6, 0))


def test_contract_third_lane_center():
    # The Cologne8 test corridor itself has only two lanes.
    with SumoAdapter(depart_lane=1) as env:
        third = replace(env.observation, lane_index=2)
        packet = validate_observation_packet(third.to_contract_dict())
        assert packet.y == LANE_WIDTH < packet.lane_bounds[1]
        assert candidates(packet)[0].steer_or_lane == 0.


def test_contract_lane_change_and_receipt_reset():
    records = []
    with SumoAdapter(control_substeps=2, eval_sink=records.append) as env:
        assert env.episode_receipt.control_substeps == 2
        initial = env.contract_observation()
        assert initial.receipts == ()
        actions = candidates(initial)
        assert tuple(map(action_to_sumo, actions)) == (
            HOLD, SumoAction(-2), SumoAction(-6), SumoAction(0, 1), SumoAction(0, -1),
            SumoAction(-5, 1), SumoAction(-5, -1),
        )
        assert action_to_sumo(CrossBackendAction(1, -0.8, 0.2, "custom")) == SumoAction(1, -1)
        pre, post = actions[0], actions[5]
        with patch.object(s.vehicle, "changeLane", wraps=s.vehicle.changeLane) as change:
            packet, receipt = env.step_contract(post, pre_action=pre)
            change.assert_called_once_with("ego", 1, 0.1)
        assert receipt == CommandReceipt(0, pre, post, "accepted", True, 0)
        assert packet.receipts == (receipt,) and packet.t == 1
        assert packet.vx == pytest.approx(5.0)
        assert packet.y - initial.y == pytest.approx(LANE_WIDTH)
        assert packet.lane_bounds == initial.lane_bounds
        assert packet.valid_action_mask == (True, True, True, False, True, False, True)
        assert records[-1].dac_invalid_lane_requests == 0
        assert records[-1].max_abs_longitudinal_jerk == pytest.approx(50.0)
        # A second left request is invalid once, even though braking spans two ticks.
        packet, receipt = env.step_contract(post)
        assert receipt.status == "rejected" and not receipt.shield_overrode
        assert packet.receipts == (receipt,) and packet.vx == pytest.approx(4.0)
        assert records[-1].dac_invalid_lane_requests == 1
        assert [r.t for r in records] == [0, 1, 2]
        env.reset()
        assert env.contract_observation() == initial


def test_contract_default_period_and_steering_override():
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="control_substeps"):
            SumoAdapter(control_substeps=invalid)
    with SumoAdapter() as env:
        # The two steering values map to the same discrete SUMO command.
        pre = CrossBackendAction(0, 0.1, 0.1, "hold")
        post = replace(pre, steer_or_lane=0.0)
        packet, receipt = env.step_contract(post, pre_action=pre)
        assert receipt == CommandReceipt(0, pre, post, "accepted", True, 0)
        assert packet.receipts == (receipt,) and packet.x == pytest.approx(0.6)


def test_contract_arrival_stops_first_substep():
    records = []
    with SumoAdapter(route=DEFAULT_ROUTE[:1], depart_pos_m=144.4, control_substeps=2,
                     eval_sink=records.append) as env:
        start = s.simulation.getTime()
        assert env.contract_observation().next_tls == (False, 0.0, "")
        packet, receipt = env.step_contract(CrossBackendAction(0, 0, 0.2, "hold"))
        assert env.done and packet is None and env.contract_observation() is None
        assert receipt.t == 0 and records[-1].t == 1 and records[-1].route_completed
        assert s.simulation.getTime() - start == pytest.approx(0.1)


@pytest.fixture(scope="module")
def calibration():
    # Match the controlled threshold in the Stage 1A controller regressions.
    return Calibration(training_scale(), dict.fromkeys(GRID, 4.0))


@pytest.fixture(scope="module")
def native_calibration():
    return calibrate_sumo()


def test_native_sumo_calibration(native_calibration):
    assert native_calibration.zero_tol == SUMO_ZERO_TOL == 1e-9
    assert native_calibration.active_channels == (0, 1, 3, 7)
    assert native_calibration.predictor is sumo_forecast
    assert len(native_calibration.scale) == 9
    assert native_calibration.thresholds.keys() == GRID.keys()
    assert all(isfinite(s) and s > 0. for s in native_calibration.scale)
    assert all(isfinite(q) and q >= 0. for q in native_calibration.thresholds.values())
    # Ticks are not independent calibration units, even across both lanes.
    short = calibrate_sumo(n_train=1, n_cal=1)
    assert set(short.thresholds.values()) == {inf}


def test_zero_tolerance_is_opt_in_inclusive_and_precedes_standardization(calibration):
    tol = SUMO_ZERO_TOL
    above = nextafter(tol, inf)
    y = (tol, -tol, tau + tol / 2, above, -above)
    pred = PredictionCommitment(1, "nominal", (0.,) * 5, (1e-6, 1e-6, 1., 1e6, 1e6))
    assert calibration.zero_tol == Controller(BASE, calibration).audit.zero_tol == 0.
    assert Controller(BASE, calibration, zero_tol=tol).audit.zero_tol == tol
    assert residual(y, pred.y_hat) == (tol, -tol, y[2] - tau, above, -above)
    assert innovation(pred, y) == (tol / 1e-6, -tol / 1e-6, y[2] - tau, above / 1e6, -above / 1e6)
    assert residual(y, pred.y_hat, zero_tol=tol) == (0., 0., 0., above, -above)
    expected = (0., 0., 0., above / 1e6, -above / 1e6)
    assert innovation(pred, y, zero_tol=tol) == expected
    audit = EpisodeAudit({"nominal": 0.}, zero_tol=tol)
    audit.commit((pred,))
    assert audit.observe(1, y)["nominal"] == expected and audit.alarm_t == 1
    for invalid in (-tol, inf, float("nan")):
        with pytest.raises(ValueError, match="zero_tol"):
            replace(calibration, zero_tol=invalid)
        with pytest.raises(ValueError, match="zero_tol"):
            residual(y, pred.y_hat, zero_tol=invalid)


def _check_native_replay(ctrl):
    cal = ctrl.calibration
    audit = EpisodeAudit({"nominal": cal.thresholds["nominal"]}, zero_tol=cal.zero_tol)
    result = replay(ctrl.trace, cal.scale, cal.thresholds, audit=audit,
                    active_channels=cal.active_channels, predictor=cal.predictor)
    assert result.compatible == (tuple(GRID) if ctrl.audit.alarm_t is None else ())
    assert audit.alarm_t == ctrl.audit.alarm_t
    assert audit.errors["nominal"] == ctrl.audit.errors["nominal"]
    raw = tuple(Transition(t.packet, t.action, t.arrived) for t in ctrl.trace)
    assert replay_sumo(raw, cal) == result
    for sealed, reconstructed in zip(ctrl.audit.log, audit.log, strict=True):
        for j in cal.active_channels:
            assert reconstructed[0].y_hat[j] == sealed[0].y_hat[j]


def test_contract_rejects_mismatched_controller_clock_before_actuation(calibration):
    ctrl = Controller(BASE, calibration)
    with SumoAdapter(control_substeps=1) as env:
        start = s.simulation.getTime()
        initial = env.contract_observation()
        decision = ctrl.decide(initial)
        assert decision.action.duration_s == 0.2
        with pytest.raises(ValueError, match="duration_s.*0.1"):
            env.step_contract(decision.action, pre_action=decision.requested)
        assert env.contract_observation() == initial and s.simulation.getTime() == start


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("lane", (0, 1))
@pytest.mark.parametrize("native,depart_pos_m", [(False, 25.), (True, 25.), (True, 125.)],
                         ids=("bicycle", "sumo-25m", "sumo-125m"))
def test_contract_controller_closed_loop(method, lane, native, depart_pos_m,
                                         calibration, native_calibration):
    ctrl = Controller(method, native_calibration if native else calibration)
    with SumoAdapter(control_substeps=2, depart_lane=lane, depart_pos_m=depart_pos_m) as env:
        start = s.simulation.getTime()
        packet = env.contract_observation()
        assert packet.receipts == ()
        for tick in range(10):
            assert validate_observation_packet(packet).t == tick
            assert packet.y == (lane - 1) * LANE_WIDTH
            assert len(packet.neighbors) == 1
            assert measurement(packet, dim=9) == packet.ego + (0.,)
            assert packet.lane_max_speed_mps == s.lane.getMaxSpeed(s.vehicle.getLaneID("ego")) > 0
            _, _, distance, state = s.vehicle.getNextTLS("ego")[0]
            assert packet.next_tls == (True, distance, state)
            decision = ctrl.decide(packet)
            assert all(len(p.y_hat) == 9 and p.y_hat[8] == 0. for p in decision.predictions)
            assert decision.path == "path1" and not decision.certificate.infeasible_flag
            assert decision.action.mode == "hold" and decision.action.steer_or_lane == 0.
            assert action_to_sumo(decision.action) == HOLD
            packet, receipt = env.step_contract(decision.action, pre_action=decision.requested)
            assert packet.t == tick + 1 and packet.receipts == (receipt,)
            assert receipt.t == receipt.effective_t == tick
            assert receipt.pre_shield_action == decision.requested
            assert receipt.post_shield_action == decision.action
            assert receipt.post_shield_action.duration_s == CONTROL_DT
            ctrl.observe(packet)
            assert not ctrl.corrupted
            assert ctrl.audit.alarm_t is None
            assert all(rows[-1][6] == rows[-1][8] == 0. for rows in ctrl.audit.errors.values())
            if native:
                assert set(ctrl.audit.scores.values()) == {0.}
                if depart_pos_m == 125. and packet.t == 4:
                    # Raw telemetry and commitments retain the original roundoff.
                    diff = ctrl.trace[-1].arrived.x - ctrl.audit.log[-1][0].y_hat[0]
                    assert 0. < abs(diff) <= SUMO_ZERO_TOL
        assert len(ctrl.trace) == 10
        assert s.simulation.getTime() - start == pytest.approx(2.0)
        if native:
            _check_native_replay(ctrl)


def _restrict_mode(packet, mode):
    """Exercise a specific available maneuver through the regular controller."""
    assert packet.valid_action_mask[MODES.index(mode)]
    return replace(packet, valid_action_mask=tuple(m == mode for m in MODES))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("depart_pos_m", (25., 125.))
@pytest.mark.parametrize("lane", (0, 1))
def test_sumo_native_braking_and_stopping(native_calibration, lane, depart_pos_m, method):
    ctrl = Controller(method, native_calibration)
    modes = ("mild_brake",) * 2 + ("hard_brake",) * 8
    with SumoAdapter(depart_lane=lane, depart_pos_m=depart_pos_m, control_substeps=2) as env:
        packet = _restrict_mode(env.contract_observation(), modes[0])
        for i, mode in enumerate(modes):
            before = packet.vx
            decision = ctrl.decide(packet)
            assert decision.action.mode == mode
            assert decision.action.steer_or_lane == 0.
            packet, receipt = env.step_contract(decision.action, pre_action=decision.requested)
            assert receipt.status == "accepted"
            expected = max(0., before + CONTROL_DT * decision.action.accel_mps2)
            assert packet.vx == pytest.approx(expected)
            assert packet.a_meas == pytest.approx(decision.predictions[0].y_hat[7])
            if i + 1 < len(modes):
                packet = _restrict_mode(packet, modes[i + 1])
            ctrl.observe(packet)
            assert not ctrl.corrupted and ctrl.audit.alarm_t is None
        assert packet.vx == packet.a_meas == 0.
        _check_native_replay(ctrl)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("depart_pos_m", (25., 125.))
@pytest.mark.parametrize("lane, mode, back", [(0, "left", "right"), (1, "right", "left")])
def test_sumo_native_discrete_lane_change(native_calibration, lane, mode, back,
                                         depart_pos_m, method):
    ctrl = Controller(method, native_calibration)
    with SumoAdapter(depart_lane=lane, depart_pos_m=depart_pos_m, control_substeps=2) as env:
        packet = _restrict_mode(env.contract_observation(), mode)
        assert packet.y == (lane - 1) * LANE_WIDTH
        for tick in range(10):
            decision = ctrl.decide(packet)
            expected = {0: mode, 5: back}.get(tick, "hold")
            assert decision.action.mode == expected
            assert (decision.action.steer_or_lane == 0.) == (expected == "hold")
            packet, receipt = env.step_contract(decision.action, pre_action=decision.requested)
            target = 1 - lane if tick < 5 else lane
            assert receipt.status == "accepted" and env.observation.lane_index == target
            assert packet.y == (target - 1) * LANE_WIDTH == decision.predictions[0].y_hat[1]
            if packet.t == 5:
                packet = _restrict_mode(packet, back)
            ctrl.observe(packet)
            assert not ctrl.corrupted and ctrl.audit.alarm_t is None
            assert ctrl.audit.errors["nominal"][-1][6] == 0.
        _check_native_replay(ctrl)


@pytest.mark.parametrize("method", METHODS)
def test_sumo_reduced_braking_exceeds_native_cutoff_immediately(native_calibration, method):
    ctrl = Controller(method, native_calibration)
    shift = SumoShiftSpec("adapter_ego", max_decel_mps2=3.5)
    with SumoAdapter(control_substeps=2, depart_pos_m=125., shift=shift) as env:
        brake = ctrl.decide(_restrict_mode(env.contract_observation(), "hard_brake"))
        assert brake.action.accel_mps2 == -6.
        packet, receipt = env.step_contract(brake.action, pre_action=brake.requested)
        assert receipt.status == "accepted" and packet.a_meas == pytest.approx(-3.5)
        assert packet.vx - brake.predictions[0].y_hat[3] == pytest.approx(.5)
        ctrl.observe(packet)
        assert ctrl.audit.alarm_t == 1 and not ctrl.corrupted
        assert all(score > ctrl.audit.thresholds[h] for h, score in ctrl.audit.scores.items())
        _check_native_replay(ctrl)
        assert ctrl.decide(packet).path == "path3"


def test_sumo_native_mask_and_longitudinal_alarm(native_calibration):
    ctrl = Controller(BASE, native_calibration)
    shift = SumoShiftSpec("adapter_ego", brake_lag_steps=2)
    with SumoAdapter(control_substeps=2, shift=shift) as env:
        hold = ctrl.decide(env.contract_observation())
        packet, _ = env.step_contract(hold.action)
        # Perturb the unobserved placeholders only. The longitudinal audit
        # must still detect the delayed response to the next brake command.
        packet = replace(packet, psi=.1, vy=.2, r=.3, delta_meas=.4)
        packet = _restrict_mode(packet, "hard_brake")
        ctrl.observe(packet)
        assert all(ctrl.audit.errors["nominal"][-1][j] == 0. for j in (2, 4, 5, 6, 8))
        assert ctrl.audit.alarm_t is None
        brake = ctrl.decide(packet)
        assert brake.action.mode == "hard_brake"
        packet, _ = env.step_contract(brake.action)
        ctrl.observe(packet)
        assert packet.a_meas == 0. and ctrl.audit.alarm_t == 2
        assert ctrl.audit.earliest_divergence.channel in (0, 3, 7)
        assert ctrl.decide(packet).path == "path3"


def test_contract_adjacent_channel_entry_and_exit(calibration):
    ctrl = Controller(HEGEL, calibration)
    with SumoAdapter(control_substeps=2) as env:
        packet = env.contract_observation()
        assert len(packet.neighbors) == 1
        first = ctrl.decide(packet)
        v = s.vehicle
        v.add("other", v.getRouteID("ego"), typeID="pkw", departLane="1",
              departPos="50", departSpeed="6")
        packet, _ = env.step_contract(first.action, pre_action=first.requested)
        assert len(packet.neighbors) == 2
        ctrl.observe(packet)
        second = ctrl.decide(packet)
        assert second.path == "path1" and second.predictions[0].y_hat[8] != 0.
        v.remove("other")
        packet, _ = env.step_contract(second.action, pre_action=second.requested)
        assert len(packet.neighbors) == 1
        ctrl.observe(packet)
        assert not ctrl.corrupted and ctrl.audit.alarm_t is None
        assert ctrl.audit.log == (first.predictions, second.predictions)
        assert [row[8] for row in ctrl.audit.errors["nominal"]] == [0., 0.]
        result = replay(ctrl.trace, calibration.scale, calibration.thresholds)
        assert "nominal" in result.compatible


def test_sumo_map_hashes():
    hashes = sumo_map_hashes()
    assert set(hashes) == {"sumocfg", "net.xml", "rou.xml"}
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values())
    assert hashes["sumocfg"] == sha256(Path(DEFAULT_CFG).read_bytes()).hexdigest()
    assert len(set(hashes.values())) == 3


def test_sumo_native_traffic_shift_vs_nominal():
    def parameters(veh):
        v = s.vehicle
        return (v.getTau(veh), float(v.getParameter(veh, "laneChangeModel.lcAssertive")),
                v.getImpatience(veh))

    def run(shift):
        records = []
        with SumoAdapter(shift=shift, eval_sink=records.append) as env:
            initial = env.observation
            traffic = {veh: parameters(veh) for veh in s.vehicle.getIDList() if veh != "ego"}
            assert traffic and parameters("ego") == (1.0, 1.0, 0.0)
            speeds = []
            for _ in range(3):
                obs, ack = env.step(SumoAction(-6, 0))
                assert ack.applied == SumoAction(-6, 0)
                speeds.append(obs.speed_mps)
            for _ in range(7):
                env.step(HOLD)
            newcomers = set(s.vehicle.getIDList()) - traffic.keys() - {"ego"}
            assert newcomers
            assert {parameters(veh) for veh in newcomers} == set(traffic.values())
            assert all(parameters(veh) == original for veh, original in traffic.items())
            truth = records[-1]
            assert truth.score_name == "CustomClosedLoopScore"
            assert 0 <= truth.custom_closed_loop_score <= 1
            assert truth.shift_kind == shift.shift_kind
            assert truth.validation_scope == env.episode_receipt.validation_scope
            return initial, traffic, speeds, truth.validation_scope

    initial, traffic, speeds, _ = run(SumoShiftSpec())
    native = SumoShiftSpec("sumo_native_traffic")
    assert asdict(native.native_traffic) == dict(lc_assertive=2, impatience=0.8, tau_s=0.65)
    with pytest.raises(ValueError):
        SumoShiftSpec("sumo_native_traffic", brake_lag_steps=1)
    _, changed, native_speeds, scope = run(native)
    assert scope == "sumo_native_interaction_shift"
    assert traffic.keys() == changed.keys()
    assert set(traffic.values()) == {(1.0, 1.0, 0.0)}
    assert set(changed.values()) == {(0.65, 2.0, 0.8)}
    assert speeds == native_speeds == pytest.approx([5.4, 4.8, 4.2])
    delayed, others, lagged, scope = run(
        SumoShiftSpec("adapter_ego", brake_lag_steps=2, max_decel_mps2=3.5)
    )
    assert scope == "cross_network_traffic_transfer"
    assert delayed == initial and others == traffic
    assert lagged == pytest.approx([6, 6, 5.65])
