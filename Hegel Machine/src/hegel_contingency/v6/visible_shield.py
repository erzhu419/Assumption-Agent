"""Causal V6_emg arbitration. One VisibleShield instance per episode."""

from copy import copy, deepcopy
from dataclasses import replace
from math import atan2, cos, hypot, isfinite, sin, tan
from time import perf_counter_ns

import numpy as np

from .actuator_envelope import (
    CARLA_DELAY_TICKS, BrakingPlantEnvelope, rollout_bank, stack_delay_banks,
)
from .curved_path import sample_path_pose_and_curvature
from .execution_receipt import OPPORTUNITY_STAGES, V6TickReceipt
from .native_preview import DirectControlPreviewer
from .observations import TrackV6, validate_observation_v6
from .progress_release import LaunchEvidence, ProgressRelease, launch_speed_cap, legal_hold
from .swept_footprint import (
    CLEAR, OBB, _follower, comfort_buffer, obb_signed_distance, rear_horizon, verify_rollouts,
)


def _with_dropouts(obs, previous):
    """Coast missing occluders for one decision only, in the new ego frame."""
    if previous is None or obs.decision_frame != previous.decision_frame + 1:
        return obs.tracks
    dt = (obs.decision_ns - previous.decision_ns) * 1e-9
    if obs.ego_pose_history:
        dx, dy, angle, _ = obs.ego_pose_history[-1]
    else:
        angle = obs.ego.yaw_rate_radps * dt
        distance = (obs.ego.speed_mps + previous.ego.speed_mps)*dt/2
        dx, dy = distance*cos(angle/2), distance*sin(angle/2)
    c, s = cos(angle), sin(angle)
    result = list(obs.tracks)
    unmatched = set(range(len(result)))
    for old in previous.tracks:
        if not old.occluder_capable:
            continue
        vx, vy = old.velocity_xy if old.velocity_valid else (0., 0.)
        x, y = old.center_xy[0]+vx*dt-dx, old.center_xy[1]+vy*dt-dy
        center = (c*x+s*y, c*y-s*x)
        match = None
        for i in sorted(unmatched):
            current = obs.tracks[i]
            if old.track_id is not None:
                if old.track_id == current.track_id:
                    match = i
                    break
            elif (current.classification == old.classification
                  and hypot(center[0]-current.center_xy[0], center[1]-current.center_xy[1]) < 0.5):
                match = i
                break
        if match is not None:
            unmatched.remove(match)
        else:
            result.append(replace(old, center_xy=center, yaw_rad=old.yaw_rad-angle,
                                  velocity_xy=(c*vx+s*vy, c*vy-s*vx) if old.velocity_valid else None,
                                  observation_age_s=max(old.observation_age_s,
                                                        previous.measurement_age_s)+dt))
    return tuple(result)


def _boundary_segments(lines):
    for line in lines:
        if line.lane_class != "boundary":
            continue
        for (x, y), (xx, yy) in zip(line.points_xy, line.points_xy[1:]):
            length = hypot(xx-x, yy-y)
            if length > 0:
                yield TrackV6(center_xy=((x+xx)/2, (y+yy)/2), yaw_rad=atan2(yy-y, xx-x),
                              length_m=length, width_m=0.001, velocity_xy=(0., 0.),
                              classification="static")


def _road_clearance(obs, bank, distance, eps, *, actions=None, prefix_ticks=4):
    """Check committed steering and the stopping path against physical edges."""
    ego = obs.ego
    native_steer = obs.native_command[2]
    if actions is None:
        native = np.all(np.abs(bank.steer[..., -1] - native_steer) <= 1e-6, axis=0)
    else:
        native = np.array([abs(a.command.steer - native_steer) <= 1e-6 for a in actions])
    # VAD predicts paint. Only use it to constrain steering changes we propose.
    # Missing lane geometry likewise forbids V6 steering offsets without freezing
    # the native controller in place.
    ignore = native & (ego.geometry_source == "perception")
    if ignore.all() or not ego.geometry_valid:
        return np.where(native, CLEAR, -1.)

    prefix = min(prefix_ticks, bank.x.shape[-1] - 1)
    route = obs.route_waypoints_local
    if route:
        # Drop sub-1.5 m waypoints when farther points exist so prepending
        # (0, 0) never creates an artificial near-90 deg kink at ego's bumper.
        far_route = tuple(p for p in route if hypot(p[0], p[1]) >= 1.5)
        if far_route:
            route = far_route
        x, y, heading, _ = sample_path_pose_and_curvature(route, distance)
        # The sampler starts at the ego origin. Bounds already include the
        # current lane offset, so lateral displacement starts at zero.
        lateral = (bank.y-y)*np.cos(heading) - (bank.x-x)*np.sin(heading)
        relative = bank.yaw-heading
    else:
        lateral, relative = bank.y, bank.yaw
    half = (ego.length_m*np.abs(np.sin(relative)) + ego.width_m*np.abs(np.cos(relative)))/2
    gap = np.minimum(lateral-ego.left_boundary_m, ego.right_boundary_m-lateral) - half - eps
    # The projected extent can peak inside a turn, even with both ends clear.
    travel = np.abs(np.diff(lateral)) + 0.5*hypot(ego.length_m, ego.width_m)*np.abs(np.diff(relative))
    intervals = np.minimum(gap[..., 1:], gap[..., :-1]) - travel/2
    # Native steering owns lane-keeping; all longitudinal shield candidates share
    # base.steer, so painted side lane edges only constrain V6 steering changes.
    result = np.where(native, CLEAR, np.minimum(gap[..., 0], intervals.min(axis=-1)).min(axis=0))
    segments = tuple(_boundary_segments(obs.map_polylines))
    if segments:
        if (~native).any():
            swept_mod = verify_rollouts(bank, ego, segments, eps_hard=eps)
            mod_clear = np.minimum(swept_mod.visible, swept_mod.rear)
            result = np.where(~native, np.minimum(result, mod_clear), result)
        if native.any():
            ego0 = OBB((0., 0.), 0., ego.length_m, ego.width_m)

            def _is_transverse_ahead(seg):
                if obb_signed_distance(ego0, seg) - eps <= 0.:
                    return False
                if route:
                    _, _, local_yaw, _ = sample_path_pose_and_curvature(
                        route, hypot(seg.center_xy[0], seg.center_xy[1]))
                else:
                    local_yaw = 0.0
                return abs(sin(seg.yaw_rad - local_yaw)) > 0.5

            ahead_segments = tuple(seg for seg in segments if _is_transverse_ahead(seg))
            if ahead_segments:
                if route:
                    # Check committed open-loop prefix and continuous route-following
                    # stop separately so there is no artificial jump at k=prefix->prefix+1.
                    pre_end = prefix + 1
                    pre_bank = replace(
                        bank, t=bank.t[:pre_end], x=bank.x[..., :pre_end],
                        y=bank.y[..., :pre_end], yaw=bank.yaw[..., :pre_end],
                        speed=bank.speed[..., :pre_end], steer=bank.steer[..., :pre_end],
                        accel=bank.accel[..., :max(1, pre_end - 1)])
                    swept_pre = verify_rollouts(pre_bank, ego, ahead_segments, eps_hard=eps)
                    nat_clear = np.minimum(swept_pre.visible, swept_pre.rear)
                    if bank.x.shape[-1] > prefix + 1:
                        moving_post = (distance[..., -1] - distance[..., prefix]).max(axis=0) > 1e-6
                        reached = distance[..., prefix:] >= 1.5
                        if moving_post.any():
                            post_bank = replace(
                                bank, t=bank.t[prefix:],
                                x=np.where(reached, x[..., prefix:], bank.x[..., prefix:]),
                                y=np.where(reached, y[..., prefix:], bank.y[..., prefix:]),
                                yaw=np.where(reached, heading[..., prefix:], bank.yaw[..., prefix:]),
                                speed=bank.speed[..., prefix:], steer=bank.steer[..., prefix:],
                                accel=bank.accel[..., prefix:])
                            swept_post = verify_rollouts(post_bank, ego, ahead_segments, eps_hard=eps)
                            post_clear = np.minimum(swept_post.visible, swept_post.rear)
                            nat_clear = np.where(moving_post, np.minimum(nat_clear, post_clear), nat_clear)
                else:
                    swept_nat = verify_rollouts(bank, ego, ahead_segments, eps_hard=eps)
                    nat_clear = np.minimum(swept_nat.visible, swept_nat.rear)
                result = np.where(native, np.minimum(result, nat_clear), result)
    return np.where(ignore, CLEAR, result)


def _free_distance(ego, tracks, eps):
    """Initial bumper gap in the launch corridor, separate from swept safety."""
    free = CLEAR
    for track in tracks:
        x, y = track.center_xy
        if x < 0:
            continue
        c, s = abs(cos(track.yaw_rad)), abs(sin(track.yaw_rad))
        half_x = (track.length_m*c + track.width_m*s)/2
        half_y = (track.length_m*s + track.width_m*c)/2
        buffer = eps + track.pos_sigma_m
        if abs(y) <= half_y + ego.width_m/2 + buffer:
            free = min(free, x - half_x - ego.length_m/2 - buffer)
    for stop in (ego.red_light_stop_dist_m, ego.stop_sign_dist_m):
        if stop is not None:
            free = min(free, stop)
    return max(0., free)


def _clearer_exit(obs, tracks, bank, j, free, eps):
    """Require executed lateral progress and an open exit on the turning side.

    This extra standstill test looks beyond the certified short pulse. Compare
    the forward obstruction with a section of the intended curved corridor.
    An entering pedestrian anywhere across its mouth vetoes the release.
    """
    ego = obs.ego
    straight_clear = free > comfort_buffer(ego.speed_mps)
    front_y = bank.y[0,j,-1] + ego.length_m/2*sin(bank.yaw[0,j,-1])
    if not straight_clear and abs(front_y) < 1e-5:
        return False
    steer = obs.native_command[2]
    probe_s = ego.length_m + free if not straight_clear else ego.length_m
    if obs.route_waypoints_local:
        _, exit_y, _, _ = sample_path_pose_and_curvature(obs.route_waypoints_local, probe_s)
    else:
        kappa = tan(steer*0.7)/ego.wheelbase_m
        exit_y = (1-cos(probe_s*kappa))/kappa if abs(kappa) > 1e-8 else 0.
    exit_y = max(-ego.lane_width_m, min(ego.lane_width_m, exit_y))
    if not straight_clear and front_y*exit_y <= 0:
        return False
    for track in tracks:
        x, y = track.center_xy
        vx, vy = track.velocity_xy if track.velocity_valid else (0., 0.)
        a = abs(cos(track.yaw_rad))
        b = abs(sin(track.yaw_rad))
        padding = track.pos_sigma_m + eps
        half_x = (track.length_m*a + track.width_m*b + ego.length_m)/2 + padding
        half_y = (track.length_m*b + track.width_m*a + ego.width_m)/2 + padding
        if max(x, x+2*vx) < -half_x or min(x, x+2*vx) > probe_s + half_x:
            continue
        if (not track.velocity_valid or hypot(vx, vy) > 0.3
                or track.classification in ("pedestrian", "cyclist")):
            if (max(y, y+2*vy) >= min(0., exit_y)-half_y
                    and min(y, y+2*vy) <= max(0., exit_y)+half_y):
                return False
        elif not straight_clear and abs(y-exit_y) <= half_y:
            return False
    return True


def _terminal_reasons(obs, actions, bank, distance, delay_ticks):
    ego = obs.ego
    # Only the pending prefix is unavoidable. A candidate must not increase
    # a pre-existing excess on either plant, even during its first pulse.
    maximum = bank.speed[..., delay_ticks:].max(axis=-1)
    limit = np.maximum(ego.speed_limit_mps, bank.speed[..., delay_ticks])
    speeding = (maximum > limit + 1e-9).any(axis=0)
    travel = distance[..., -1].max(axis=0)
    reasons = []
    for j, action in enumerate(actions):
        cause = ""
        for stop, name in ((ego.red_light_stop_dist_m, "red_light"),
                           (ego.stop_sign_dist_m, "stop_sign")):
            if stop is not None and travel[j] > stop:
                cause = "terminal/" + name
                break
        if legal_hold(ego) and action.command.throttle > 0:
            cause = "terminal/legal_stop"
        elif speeding[j]:
            cause = "terminal/speed_limit"
        elif bank.speed[:,j,-1].max() > 0:
            cause = "terminal/incomplete_stop"
        reasons.append(cause)
    return reasons


class VisibleShield:
    """One call previews and commits exactly one issued command.

    Each observation supplies the applied FIFO oldest first. When absent on a
    consecutive decision the shield replays its own issued command history.
    Stream D may supply extra candidates and the first four opportunity flags.
    """

    def __init__(self, previewer=None, *, plant=None, release=None, eps_hard=0.05,
                 delay_ticks_set=CARLA_DELAY_TICKS,
                 w_u=1.0, w_j=0.0001, w_p=0.05, w_h=0.01):
        if any(not isfinite(x) or x < 0 for x in (eps_hard, w_u, w_j, w_p, w_h)):
            raise ValueError("invalid shield margins or weights")
        delays = tuple(delay_ticks_set)
        if not delays or any(type(d) is not int or d < 0 for d in delays):
            raise ValueError("expected nonnegative whole-tick delays")
        self.delay_ticks_set = tuple(sorted(set(delays)))
        self.previewer = DirectControlPreviewer() if previewer is None else previewer
        self.plant = BrakingPlantEnvelope() if plant is None else plant
        self.release = ProgressRelease() if release is None else release
        self.eps_hard = eps_hard
        self.weights = (w_u, w_j, w_p, w_h)
        self._previous = None
        self._last_action = None
        self._history = ()

    def _forecast(self, obs):
        """Align the last measured acceleration with the previous issued pedal."""
        prev, history = self._previous, obs.applied_command_history
        consecutive = prev is not None and obs.decision_frame == prev.decision_frame + 1
        if consecutive and len(history) < len(self._history):
            history = self._history[:len(self._history) - len(history)] + history
        plant = deepcopy(self.plant)
        if (history and obs.ego.speed_mps > 6 and obs.capture_frame == obs.decision_frame
                and (prev is None or consecutive and prev.capture_frame < obs.capture_frame)):
            plant.observe(history[-1][1], max(0., -obs.ego.accel_mps2))
        elif prev is not None:
            plant.observe(0., 0.)
        return history, plant

    def _verify(self, obs, tracks, history, plant, actions, *, remaining=None, first_only=False):
        """Conjoin both plants at every admissible delay, including for promotion."""
        horizon = rear_horizon(tracks, obs.ego, obs.measurement_age_s)
        commands = [a.command for a in actions]
        # For pre-verification, retain the stopping horizon of the whole bank.
        if first_only:
            actions = actions[:1]

        def project(delay, *, strong_tail_commanded=False):
            bank = rollout_bank(obs.ego, history, commands, plant, delay_ticks=delay,
                                rear_horizon_s=horizon, remaining_ticks=remaining,
                                strong_tail_commanded=strong_tail_commanded)
            if first_only:
                bank = replace(bank, **{key: getattr(bank, key)[:, :1] for key in
                               ("x", "y", "yaw", "speed", "steer", "accel")})
            return bank

        banks = []
        terminal = [""] * len(actions)
        road = np.full(len(actions), CLEAR)
        for delay in self.delay_ticks_set:
            bank = project(delay)
            banks.append(bank)
            distance = np.zeros_like(bank.speed)
            steps = (bank.speed[..., :-1] + bank.speed[..., 1:]) * (bank.h/2)
            np.cumsum(steps, axis=-1, out=distance[..., 1:])
            if delay == self.delay_ticks_set[0]:
                nominal_distance = distance
            gap = _road_clearance(obs, bank, distance, self.eps_hard, actions=actions,
                                  prefix_ticks=delay + 4)
            np.minimum(road, gap, out=road)
            causes = _terminal_reasons(obs, actions, bank, distance, delay)
            terminal = [prior or cause for prior, cause in zip(terminal, causes)]
        combined = stack_delay_banks(banks)
        # Both plants still certify the full stop for visible hazards, road
        # edges and stop lines. Only followers see a sustained partial pedal.
        visible, followers = [], []
        for i, track in enumerate(tracks):
            group = followers if _follower(track, obs.ego, obs.measurement_age_s) else visible
            # Preserve the original index in rejection reasons for unnamed tracks.
            if track.track_id is None and len(group) != i:
                track = replace(track, track_id=str(i))
            group.append(track)
        sweep = verify_rollouts(combined, obs.ego, visible, eps_hard=self.eps_hard,
                                measurement_age_s=obs.measurement_age_s)
        if followers:
            rear_bank = stack_delay_banks([project(d, strong_tail_commanded=True)
                                           for d in self.delay_ticks_set])
            rear = verify_rollouts(rear_bank, obs.ego, followers, eps_hard=self.eps_hard,
                                   measurement_age_s=obs.measurement_age_s)
            sweep = replace(sweep, rear=rear.rear, rear_reason=rear.rear_reason,
                            rear_lateral_conflict=rear.rear_lateral_conflict)
        return combined, nominal_distance, sweep, road, terminal

    def _cost(self, j, actions, bank, distance, ego):
        u, base = actions[j].command, actions[0].command
        deviation = sum((a-b)**2 for a, b in zip(u.as_tuple(), base.as_tuple()))
        delay = self.delay_ticks_set[0]
        before = bank.accel[0, j, delay-1] if delay else ego.accel_mps2
        jerk = ((bank.accel[0, j, delay]-before)/bank.h)**2
        lost = max(0., distance[0,0,-1] - distance[0,j,-1])
        switch = self._last_action is not None and self._last_action != actions[j].action_id
        wu, wj, wp, wh = self.weights
        return wu*deviation + wj*jerk + wp*lost + wh*switch

    def tick(self, obs, *, preventive=(), opportunity_chain=None, policy_reference=None) -> V6TickReceipt:
        started = perf_counter_ns()
        prev = self._previous
        digest = validate_observation_v6(obs, prev.decision_ns if prev else -1,
                                         prev.capture_frame if prev else -1)
        chain = dict.fromkeys(OPPORTUNITY_STAGES)
        if opportunity_chain is not None:
            for key, value in opportunity_chain.items():
                if key not in OPPORTUNITY_STAGES[:4] or (value is not None and type(value) is not bool):
                    raise ValueError("invalid Stream D opportunity flag")
                chain[key] = value
        ego, eps = obs.ego, self.eps_hard
        tracks = _with_dropouts(obs, prev)
        history, plant = self._forecast(obs)
        release = copy(self.release)
        max_delay = self.delay_ticks_set[-1]
        free = _free_distance(ego, tracks, eps)
        cap = launch_speed_cap(ego.speed_limit_mps, plant.b_lower(ego.speed_mps, 1.),
                               .05 * max_delay, free)
        preventive = tuple(preventive)
        actions = self.previewer.preview(obs, v_cap=cap, preventive=preventive)
        base = actions[0].command
        # A promoted preparation changes the preferred slot, never the
        # native steering reference used for the road check.
        reference = obs.native_command if policy_reference is None else policy_reference.command.as_tuple()
        if actions[0].action_id != "a_base" or base.as_tuple() != reference:
            raise AssertionError("preview must preserve the reference command")
        # A promoted policy occupies the reference slot. The controller
        # restores its contract ID and the native alias after commitment.
        extra = () if policy_reference is not None else tuple(
            p.action_id if hasattr(p, "action_id") else p.contract_id for p in preventive)
        if extra and not set(extra).issubset(a.action_id for a in actions):
            raise AssertionError("preview lost a preventive candidate")
        creep = next((j for j, a in enumerate(actions) if a.action_id == "a_creep"), None)
        remaining = {creep: release.remaining_ticks} if (
            creep is not None and release.remaining_ticks) else None
        bank, distance, sweep, road, terminal = self._verify(
            obs, tracks, history, plant, actions, remaining=remaining)
        rejects = {}
        for j, action in enumerate(actions):
            # A follower cannot veto a straight launch. A turning candidate
            # can sweep into that same follower even with both pedals off.
            exempt = (action.command.brake <= .05 and abs(action.command.steer) <= .05
                      and abs(ego.steer_actual) <= .05 and not sweep.rear_lateral_conflict[j])
            rear_rej = "" if exempt else sweep.rear_reason[j]
            reason = (sweep.visible_reason[j] or rear_rej
                      or ("road/boundary" if road[j] <= 0 else "") or terminal[j])
            if reason:
                rejects[action.action_id] = reason

        low = ego.speed_mps <= release.low_speed_mps
        guarded = low and (free <= comfort_buffer(ego.speed_mps) or "a_base" in rejects
                           or legal_hold(ego))
        evidence = None
        if creep is not None and "a_creep" not in rejects:
            j = creep
            ages = [obs.measurement_age_s] + [t.observation_age_s for t in tracks]
            ages.extend(line.observation_age_s for line in obs.map_polylines)
            rear_clear = max(0., sweep.rear[j]) if actions[j].command.brake <= 0.05 else sweep.rear[j]
            evidence = LaunchEvidence(
                sweep.visible[j], rear_clear, road[j],
                max(0., comfort_buffer(ego.speed_mps) - sweep.initial_clearance[j]),
                sweep.peak_deficit[j], sweep.final_deficit[j],
                _clearer_exit(obs, tracks, bank, j, free, eps), max(ages),
                min(cap, actions[j].target_speed_mps), bank.speed[:,j].max())
        mode = release.step(obs, base, guarded=guarded, evidence=evidence,
                            history=history[-(max_delay+1):])
        # Release is a terminal constraint. A coast must not bypass HOLD,
        # nor can a preventive candidate bypass an unverified launch.
        allowed = []
        for j, action in enumerate(actions):
            name, cmd = action.action_id, action.command
            if mode == "VERIFIED_PULSE":
                permit = name == "a_creep"
            elif mode == "REASSESS":
                permit = cmd.throttle == 0 and cmd.brake == 1.
            elif mode == "HOLD":
                native_hold = name == "a_base" and base.throttle == 0 and ego.speed_mps == 0
                permit = native_hold or (cmd.throttle == 0 and cmd.brake > 0)
            else:
                permit = name != "a_creep"
            if low and base.throttle <= 0.05 and name != "a_base" and cmd.throttle > 0:
                permit = False
            if permit:
                allowed.append(j)
            else:
                rejects.setdefault(name, "terminal/" + (release.reason or "release_mode"))

        feasible = [j for j in allowed if actions[j].action_id not in rejects]
        if 0 in feasible:
            chosen = 0
            status = "BASE_HOLD" if low and base.throttle == 0 else "BASE_PASS"
        elif feasible:
            chosen = min(feasible, key=lambda j: self._cost(j, actions, bank, distance, ego))
            status = "VERIFIED_PULSE" if chosen == creep else "SHIELD_MODULATED"
        else:
            status = "NO_JOINT_FEASIBLE_ACTION"
            # A moving native command can be the least severe response to a
            # rear threat. Never accelerate into a mandatory stop or invent
            # throttle in mitigation.
            standard = [j for j in allowed if actions[j].action_id not in extra
                        and (j != 0 or policy_reference is None)]
            choices = [j for j in standard if actions[j].command.throttle == 0
                       or (j == 0 and not low and not terminal[j])]

            def mitigation(j):
                front, back = sweep.visible[j], sweep.rear[j]
                front_pen, back_pen = min(0.0, front), min(0.0, back)
                road_pen = min(0.0, road[j])
                return (min(front_pen, back_pen), front_pen, -sweep.impact_speed[j],
                        not terminal[j], road_pen, actions[j].command.brake)

            chosen = max(choices or standard, key=mitigation)
        selected = actions[chosen]
        issued = self.previewer.commit(selected)
        if issued != selected.command or self.previewer.u_feedback != issued:
            raise AssertionError("issued or feedback command differs from verified command")
        self.plant, self.release = plant, release
        self._history = (history + (issued.as_tuple(),))[-(max_delay+1):]
        self._previous, self._last_action = obs, selected.action_id
        applied = selected.action_id in extra
        chain.update(proposed=bool(extra), verified=any(name not in rejects for name in extra),
                     selected=applied, issued=applied, feedback=applied)
        return V6TickReceipt(
            decision_ns=obs.decision_ns, observation_digest=digest, u_base=base,
            u_verified=selected.command, u_issued=issued, u_feedback=self.previewer.u_feedback,
            overlay_override=issued != base, selected_action_id=selected.action_id,
            shield_status=status, progress_state=mode, min_visible_clearance_m=float(sweep.visible[chosen]),
            min_rear_clearance_m=float(sweep.rear[chosen]), first_rejection_reason_by_candidate=rejects,
            opportunity_chain=chain, candidate_contract_ids=extra,
            shield_ms=(perf_counter_ns()-started)*1e-6)
