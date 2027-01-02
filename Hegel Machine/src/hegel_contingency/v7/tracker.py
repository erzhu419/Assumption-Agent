"""Path tracking in ego coordinates (forward, right), with CARLA steering signs."""
import math

import numpy as np

from ..track_n_vad import (
    Command, VadContingencyAdapter, _command, _native_control, vad_desired_speed,
)


def _limit(value, low, high):
    return max(low, min(high, value))


class PathConsistentTrackerV7:
    """Keep the applied-steer FIFO and native PID proposal on the frozen adapter."""

    def __init__(self, arm="VAD_TRACKER_ONLY"):
        if arm not in ("VAD_NATIVE", "VAD_TRACKER_ONLY", "VAD_V7_MANEUVER"):
            raise ValueError("unknown V7 arm")
        self.arm = arm
        self.adapter = VadContingencyAdapter(mode="base")
        self.maneuver_owner = "NATIVE"
        self.state = dict(steer=0., effort=0., integral=0.)

    def track(self, trajectory_xy, speed_mps, target_speed_mps=None):
        """Track six native 0.5 s samples or a geometric path with explicit speed."""
        path = np.asarray(trajectory_xy, dtype=float)
        speed = float(speed_mps)
        native = target_speed_mps is None
        if native:
            target_speed_mps = vad_desired_speed(path)
        target = float(target_speed_mps)
        wheelbase = 2.875
        lookahead = _limit(3.5 + .35 * speed, 3., 12.)
        arc = np.hypot(*np.diff(path, axis=0).T).cumsum()
        arc = np.concatenate(([0.], arc)) + math.hypot(*path[0])
        # Interpolate on path length. No navigation target participates in steering.
        front = wheelbase / 2.
        start = max(arc[0], front - .5)
        samples = [start, start + 1., arc[0], arc[0] + 1., arc[0] + 2., lookahead]
        first, near, before, middle, after, aim = np.array(
            [np.interp(samples, arc, axis) for axis in path.T]).T
        dx, dy = near - first
        cte = (dx * first[1] - dy * (first[0] - front)) / max(1.e-6, math.hypot(dx, dy))
        # Feed forward the curvature entering the front axle. The lookahead
        # point may already be in the opposite bend of a lane change.
        u, v = middle - before, after - middle
        denom = math.hypot(*u) * math.hypot(*v) * math.hypot(*(u + v))
        curvature = 2. * (u[0]*v[1] - u[1]*v[0]) / denom if denom > 1.e-6 else 0.
        pursuit = math.atan2(2. * wheelbase * aim[1], max(1., float(aim @ aim)))
        stanley = math.atan2(1.1 * cte, speed + 3.)
        feedforward = math.atan(wheelbase * curvature)
        # Pursuit already contains the curvature term on circular arcs.
        angle = .55 * pursuit + .45 * feedforward + stanley
        steer = _limit(angle / math.radians(70.), -1., 1.)
        previous = self.state["steer"]
        steer = _limit(steer, previous - .15, previous + .15)

        # One PI state across maneuver transitions, with drag compensation.
        error = target - speed
        integral = _limit(self.state["integral"] + .05 * error, -2., 2.)
        demand = _limit(.32 * error + .08 * integral + .02 * target, -1., .75)
        # Limit pedal buildup to the planner's 5 m/s³ at 20 Hz, using 3 m/s²
        # per unit throttle and the stronger brake plant. Stops take priority.
        delta_a = .05 * 5.
        if target <= 0. or (native and target < .4):
            integral, effort = 0., -1.
        elif demand < 0.:
            effort = max(demand, min(0., self.state["effort"]) - delta_a / 8.)
        else:
            base_effort = max(0., self.state["effort"])
            if speed < .5 and demand > .30 and self.state["effort"] <= 0.:
                # Take up CARLA's static friction once at launch.
                base_effort = .30
            effort = min(demand, base_effort + delta_a / 3.)
        self.state = dict(steer=steer, effort=effort, integral=integral,
                          target_speed_mps=target, lookahead_m=lookahead,
                          cross_track_m=float(cte), curvature_inv_m=float(curvature))
        return Command(max(0., effort), steer, max(0., -effort))

    def issue(self, inputs, native_trajectory_xy=None, plan=None):
        """Advance exactly one proposal and feedback pair for this sensor tick."""
        native = self.adapter.propose(inputs)
        if self.arm == "VAD_NATIVE":
            self.adapter.apply_feedback(native)
            memory = self.adapter.last_causal_state["controller_memory_digest"]
            self.state = dict(controller_memory_digest=memory)
        else:
            if self.arm == "VAD_V7_MANEUVER":
                self.maneuver_owner = plan.maneuver_owner
            speed = inputs["SPEED"]
            if self.arm == "VAD_V7_MANEUVER" and plan.maneuver != "native":
                control = self.track(plan.trajectory_xy, speed, plan.target_speed_mps)
            else:
                control = self.track(native_trajectory_xy, speed)
            # Round through the same float32 setters used for native proposals.
            issued = _command(_native_control(self.adapter.prev_control, control))
            self.adapter.apply_feedback(issued, u_selected=issued)
        return self.adapter.prev_control
