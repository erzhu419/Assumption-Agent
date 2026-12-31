"""Standstill release. A pulse is four 50 ms commands, each reverified."""

from dataclasses import dataclass
from math import isfinite, sqrt


def launch_speed_cap(v_base: float, b_lower: float, tau: float, d_free: float) -> float:
    if (not all(map(isfinite, (v_base, b_lower, tau, d_free))) or b_lower <= 0
            or tau < 0 or v_base < 0):
        raise ValueError("invalid launch envelope")
    bt = b_lower * tau
    return min(1.0, v_base, sqrt(bt * bt + 2 * b_lower * max(0.0, d_free)) - bt)


def legal_hold(ego):
    return ((ego.red_light_stop_dist_m is not None and ego.red_light_stop_dist_m <= 3.0)
            or (ego.stop_sign_dist_m is not None and ego.stop_sign_dist_m <= 2.5))


@dataclass(frozen=True)
class LaunchEvidence:
    """Metrics cover both plants and the entire executable fallback."""

    physical_clearance_m: float
    rear_clearance_m: float
    road_clearance_m: float
    inherited_deficit_m: float
    peak_deficit_m: float
    final_deficit_m: float
    clearer_exit: bool
    observation_age_s: float
    speed_cap_mps: float
    peak_speed_mps: float


class ProgressRelease:
    def __init__(self, *, low_speed_mps=1.25, comfort_deficit_tol=0.05,
                 max_launch_obs_age_s=0.15):
        if any(not isfinite(v) or v < 0 for v in
               (low_speed_mps, comfort_deficit_tol, max_launch_obs_age_s)):
            raise ValueError("invalid release limits")
        self.low_speed_mps = low_speed_mps
        self.comfort_deficit_tol = comfort_deficit_tol
        self.max_launch_obs_age_s = max_launch_obs_age_s
        self.state = "BASE"
        self.consistent_clear_ticks = 0
        self._remaining = 0
        self._last_capture = -1
        self._last_decision = -1
        self.reason = ""

    def _reset(self, state, reason):
        self.state, self.reason = state, reason
        self.consistent_clear_ticks = self._remaining = 0
        return state

    def _veto(self, obs, base, evidence):
        if not (base.throttle > 0.05 and base.brake <= 0.05):
            return "native_hold"
        if legal_hold(obs.ego):
            return "legal_stop"
        if evidence is None:
            return "no_executable_pulse"
        e = evidence
        if not all(isfinite(v) for v in vars(e).values()):
            return "invalid_evidence"
        if min(e.physical_clearance_m, e.road_clearance_m, e.rear_clearance_m) < 0:
            return "pulse_clearance"
        if e.speed_cap_mps <= 0 or e.peak_speed_mps > e.speed_cap_mps + 1e-9:
            return "pulse_speed"
        if e.peak_deficit_m > e.inherited_deficit_m + self.comfort_deficit_tol:
            return "comfort_deficit"
        if not (e.final_deficit_m < e.inherited_deficit_m or e.clearer_exit):
            return "no_clearer_exit"
        if max(obs.measurement_age_s, e.observation_age_s) > self.max_launch_obs_age_s:
            return "stale_observation"
        return ""

    def _open_veto(self, obs, base):
        if not (base.throttle > 0.05 and base.brake <= 0.05):
            return "native_hold"
        if legal_hold(obs.ego):
            return "legal_stop"
        if obs.measurement_age_s > self.max_launch_obs_age_s:
            return "stale_observation"
        return ""

    @property
    def remaining_ticks(self):
        return self._remaining

    def step(self, obs, base, *, guarded, evidence, history=None):
        """Return the permitted mode before arbitration. Never count a frame twice."""
        new_sample = obs.capture_frame > self._last_capture
        consecutive = obs.decision_frame == self._last_decision + 1
        self._last_capture, self._last_decision = obs.capture_frame, obs.decision_frame
        if self.state == "VERIFIED_PULSE":
            if (not self._remaining or not new_sample or not consecutive
                    or obs.ego.speed_mps > self.low_speed_mps
                    or self._veto(obs, base, evidence)):
                return self._reset("REASSESS", "fallback_stop")
            self._remaining -= 1
            return self.state
        if self.state == "REASSESS":
            # Include the last command that just matured in the delay line.
            fifo = obs.applied_command_history if history is None else history
            if obs.ego.speed_mps > 0.01 or any(u[0] > 0 for u in fifo[-7:]):
                return self._reset("REASSESS", "fallback_stop")
            if (not guarded and new_sample and consecutive
                    and not self._open_veto(obs, base)):
                return self._reset("BASE", "")
        if obs.ego.speed_mps > self.low_speed_mps:
            return self._reset("BASE", "above_launch_speed")
        if self.state == "BASE" and not guarded and not legal_hold(obs.ego):
            if base.throttle <= 0.05 and base.brake > 0.05:
                return self._reset("HOLD", "native_hold")
            return self._reset("BASE", "")
        reason = self._veto(obs, base, evidence) if guarded else self._open_veto(obs, base)
        if reason or not new_sample:
            return self._reset("HOLD", reason or "repeated_capture")
        if not consecutive:
            self._reset("HOLD", "discontinuous_decision")
        self.consistent_clear_ticks += 1
        if self.consistent_clear_ticks < 3:
            self.state, self.reason = "HOLD", "release_hysteresis"
        elif not guarded:
            return self._reset("BASE", "")
        else:
            self.state, self.reason = "VERIFIED_PULSE", ""
            self._remaining = 3
        return self.state
