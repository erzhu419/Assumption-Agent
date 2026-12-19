"""Offline Light Tunnel Mk2, standard v1.1.

The ideal plane-3 response is the red column of the official simulator.
External pilot estimates can replace synthetic optics, motion and timings.
Session variability, ADC scales and the simulated IR reference remain synthetic.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from io import StringIO
from math import copysign, isclose, isfinite, sqrt, ulp

import numpy as np

from .protocol import (
    ALLOWED_BATCH_SIZES, PROTOCOL_ID, SAFE_ACTION, STATES, CalibratedModel, Task,
    matched_offset_deg, routine_rate, validate_command,
)


_STEP = 360.0 / 3200  # Fixed motor resolution of standard v1.1.
_RED = 192
_VIS_FULL, _IR_FULL = 32_000, 28_000
_VIS_DARK, _IR_DARK = 2400, 512
_K = 0.025
# L4 timing trace, with both motors following the target from an aligned start.
_RUN2_ROUTINE = (0, 35, 0, -35, 0, -35, 0, 35) * 2


@dataclass(frozen=True, slots=True)
class HardwarePhysicsProfile:
    """Private Run-2 assumptions. An absent profile retains the original simulator."""

    single_frame_cv: float
    averaging_m: int = 1
    alpha_hw: float = .50
    boot_seconds: float = 26.6
    lag1_rho: float = 0.
    residual_center_error_deg: float = .10
    cadence_seconds: float = .11917
    motion_s_per_deg: float = .009854
    k_ext: float = .00352
    routine_command_overhead_s: float = .25
    k_ir: float = .00648
    # The audit also tests repeatable miscentering across sessions.
    center_sign: int | None = None
    # Motor travel reserved for the calibrated origin, separate from optical residuals.
    calibrated_center_deg: float = -1.9125
    probe_angle_deg: float = 45.0
    discard_frames_per_change: int = 0

    def __post_init__(self):
        if type(self.averaging_m) is not int or self.averaging_m not in (1, 4, 6, 9):
            raise ValueError("averaging_m must be 1, 4, 6 or 9")
        if type(self.discard_frames_per_change) is not int or self.discard_frames_per_change < 0:
            raise ValueError("discard_frames_per_change must be a nonnegative integer")
        if not .001 <= self.single_frame_cv <= .25:
            raise ValueError("single_frame_cv must be in [0.001, 0.25]")
        if not 0 <= self.lag1_rho < .9:
            raise ValueError("lag1_rho must be in [0, 0.9)")
        if not 0 <= self.residual_center_error_deg <= 1:
            raise ValueError("residual_center_error_deg must be in [0, 1]")
        if self.center_sign not in (None, -1, 1):
            raise ValueError("center_sign must be unset or ±1")
        if not abs(self.calibrated_center_deg) < 90:
            raise ValueError("calibrated_center_deg must lie inside the motor range")
        if not 0 < self.probe_angle_deg < 90:
            raise ValueError("probe_angle_deg must lie strictly between 0 and 90")
        if not (0 <= self.k_ext < self.alpha_hw < 1 and 0 <= self.k_ir < 1):
            raise ValueError("Invalid extinction or gain")
        timings = (self.boot_seconds, self.cadence_seconds, self.motion_s_per_deg,
                   self.routine_command_overhead_s)
        if not all(isfinite(t) and t >= 0 for t in timings) or not self.cadence_seconds:
            raise ValueError("Require finite nonnegative timings and positive cadence")

    @property
    def sigma_eff(self) -> float:
        """Conditional fractional SD of a stationary m-frame mean, before ADC rounding."""
        m = self.averaging_m
        covariance = sum((m - lag) * self.lag1_rho ** lag for lag in range(1, m))
        return self.single_frame_cv * sqrt(m + 2 * covariance) / m

    @property
    def extra_seconds(self) -> float:
        return (self.averaging_m - 1 + self.discard_frames_per_change) * self.cadence_seconds


def run2_mk2_profile(single_frame_cv: float, averaging_m: int = 1, *,
                     alpha_hw: float = .50, boot_seconds: float = 26.6,
                     lag1_rho: float = 0., residual_center_error_deg: float = .10,
                     cadence_seconds: float = .11917, motion_s_per_deg: float = .009854,
                     k_ext: float = .00352, routine_command_overhead_s: float = .25,
                     calibrated_center_deg: float = -1.9125, probe_angle_deg: float = 45.0,
                     discard_frames_per_change: int = 0,
                     ) -> HardwarePhysicsProfile:
    return HardwarePhysicsProfile(
        single_frame_cv=single_frame_cv, averaging_m=averaging_m, alpha_hw=alpha_hw,
        boot_seconds=boot_seconds, lag1_rho=lag1_rho, residual_center_error_deg=residual_center_error_deg,
        cadence_seconds=cadence_seconds, motion_s_per_deg=motion_s_per_deg, k_ext=k_ext,
        routine_command_overhead_s=routine_command_overhead_s,
        calibrated_center_deg=calibrated_center_deg, probe_angle_deg=probe_angle_deg,
        discard_frames_per_change=discard_frames_per_change,
    )


def transmission(angle_deg, k_ext: float):
    """Transmission relative to parallel, with k_ext = Tc / Tp."""
    return k_ext + (1.0 - k_ext) * np.cos(np.deg2rad(angle_deg)) ** 2


def sensitivity(diode_vis_3: int, t_vis_3: int) -> float:
    """Gain relative to the medium visible photodiode at longest exposure."""
    if diode_vis_3 not in (0, 1) or t_vis_3 not in (0, 1, 2, 3):
        raise ValueError("Invalid Mk2 standard visible detector mode")
    return 2.0 ** (diode_vis_3 + t_vis_3 - 4)


def verify_official_model() -> float:
    """Compare the fast specialization to Deterministic on all visible modes."""
    # The package prints an unrelated optional camera decoder notice on import.
    with redirect_stdout(StringIO()):
        from causalchamber.simulators.lt.sensors.main import Deterministic

    angles, diode, exposure = (
        a.ravel() for a in np.meshgrid(np.arange(-90.0, 91.0), [0, 1], range(4))
    )
    # Choose distances and detector responses giving our parallel ADC scales.
    tp = np.full(3, 0.4)
    response = np.zeros((2, 3))
    response[:, 0] = np.array([_IR_FULL / 32, _VIS_FULL / 16]) * 9 / (_RED * tp[0])
    model = Deterministic(
        response, 1, 2, 3, np.ones(3), tp, tp * _K, np.ones(3), 0, 1, 0, 0
    )
    inputs = {name: np.zeros_like(angles) for name in model.inputs_names}
    inputs.update(red=np.full_like(angles, _RED), pol_1=angles, diode_vis_3=diode,
                  t_vis_3=exposure, diode_ir_3=2, t_ir_3=3, v_c=5,
                  v_angle_1=5, v_angle_2=5)
    ir, vis = model._simulate(**inputs, **model.parameters())[4:6]
    flux = transmission(angles, _K)
    gain = np.array([sensitivity(d, t) for d, t in zip(diode, exposure, strict=True)])
    error = max(abs(ir / _IR_FULL - flux).max(), abs(vis / _VIS_FULL - gain * flux).max())
    if not error < 1e-12:
        raise AssertionError("Plane-3 response disagrees with causalchamber")
    return float(error)


@dataclass(frozen=True, slots=True)
class Reference:
    """Private calibration for evaluator and visible ADC normalization."""

    slope: float
    intercept: float
    vis_dark: float
    vis_parallel: float
    ir_range: tuple[float, float]

    def estimate(self, ir_3: float) -> float:
        return self.slope * ir_3 + self.intercept

    def public(self, vis_3: float) -> float:
        return (vis_3 - self.vis_dark) / self.vis_parallel


@dataclass(frozen=True, slots=True)
class Pilot:
    model: CalibratedModel
    reference: Reference
    diagnostics: dict

    @property
    def evaluator_overhead_s(self) -> float:
        """Additional device time per scored delivery, outside physical service."""
        return self.diagnostics.get("evaluator_overhead_s", 0.)


@dataclass(frozen=True, slots=True)
class Batch:
    """Private result. Public history uses executed commands and visible readings.

    Only operational failures retire a policy. A missing IR reference counts
    once towards the loss bounds even when the same exposure also failed.
    """

    executed_commands: tuple[float, ...]
    vis_3: tuple[float, ...]
    reference: tuple[float | None, ...]
    losses: tuple[float, ...]
    seconds: float
    overhead: float
    failures: tuple[str, ...]
    reference_failures: tuple[str, ...]
    failed_deliveries: int


@dataclass(frozen=True, slots=True)
class TrueEnvironment:
    """A synthetic chamber/day, shared within one randomized block."""

    k_ext: float
    source: float
    angle_zero: float
    backlash: float
    thermal_slope: float
    ambient: float
    motion: float
    speed_factor: float
    noise_factor: float
    outage: bool

    @classmethod
    def draw(cls, session_seed: int, stress: str,
             profile: HardwarePhysicsProfile | None = None) -> TrueEnvironment:
        if stress not in ("nominal", "doubled_noise_drift", "slow_tail_timing",
                          "misspecified_prior", "exogenous_failures", "exogenous_5pct_failure"):
            raise ValueError("Unknown simulator stress regime")
        # Under misspecified_prior the orchestrator changes the state law.
        rng = np.random.default_rng(session_seed)
        scale = 2.0 if stress == "doubled_noise_drift" else 1.0
        outage_rate = 0.05 if stress.startswith("exogenous") else 0.0
        session = cls(
            float(rng.uniform(_K - 0.002, _K + 0.002)), rng.normal(1, 0.003),
            rng.uniform(-0.17, 0.17), rng.uniform(0.03, 0.12),
            scale * rng.normal(-0.00004, 0.00003), rng.normal(0, 0.0008),
            rng.uniform(0.0028, 0.0032), rng.lognormal(0, 0.018), scale,
            bool(rng.random() < outage_rate),
        )
        if profile is None:
            return session
        # Preserve the relative session spread of extinction and motor speed.
        # The residual already includes alignment uncertainty. Adding the old
        # direction-dependent backlash would bias every initial aligned check.
        sign = profile.center_sign or (1 if session.angle_zero >= 0 else -1)
        return replace(session, k_ext=profile.k_ext * (session.k_ext / _K),
                       motion=profile.motion_s_per_deg * (session.motion / .003),
                       angle_zero=sign * profile.residual_center_error_deg, backlash=0.)


@dataclass(frozen=True, slots=True)
class _Frame:
    vis_3: float
    ir_3: float
    flux: float  # Synthetic truth used only in the independent L2 audit.
    vis_clipped: bool = False
    ir_clipped: bool = False
    nominal_vis_3: float | None = None
    nominal_clipped: bool = False

    @property
    def visible_saturated(self) -> bool:
        return self.vis_clipped or not 0 < self.vis_3 < 65535

    @property
    def saturated(self) -> bool:
        return self.visible_saturated or self.ir_clipped or not 0 < self.ir_3 < 65535


def _adc(signal: float) -> int:
    return max(0, min(65535, round(signal)))


def _run2_command(p: float, bound: float) -> float:
    """Resolve half-step ties before imposing a fault, identically for all states."""
    # Adding a slip and dividing by the pitch can each lose a rounding bit.
    # At a tie, move two motor-range ulps into the selected step.
    margin = 2 * ulp(90.)
    delta = round(p / _STEP) * _STEP - p
    if abs(delta) < _STEP / 2 - margin:
        return p
    adjusted = p + copysign(margin, delta)
    if abs(adjusted) <= bound:
        return adjusted
    # A custom bound can itself be a half step. Resolve that tie inward.
    return p - copysign(2 * margin, p)


_MACROS = ("one_sided", "two_sided")


def _diagnostic_angles(primitive: str, phi: float) -> tuple[float, ...]:
    if primitive == "one_sided":
        return (phi,)
    if primitive == "two_sided":
        return (phi, -phi)
    raise ValueError("Unknown diagnostic macro")


def _post_reset_bias(wait: float) -> float:
    """Worst-case residual hot-to-routine source transient after washout."""
    return float(0.02 * np.exp(-wait / 0.9))


class _Bench:
    """The same synthetic apparatus generates pilot and evaluation runs."""

    def __init__(self, session_seed: int, noise_seed: int, stress: str, period: int,
                 model: CalibratedModel | None = None,
                 profile: HardwarePhysicsProfile | None = None):
        self.profile = profile
        self.probe_angle_deg = (profile.probe_angle_deg if profile is not None
                                else model.probe_angle_deg if model is not None else 45.0)
        self.params = TrueEnvironment.draw(session_seed, stress, profile)
        self.service_base = 1.70
        self.extra_seconds = 0.
        self.b_gain = .5
        self.symmetric_vis = False
        self.macro_seconds = {}
        if profile is not None:
            self.b_gain = profile.alpha_hw
            self.service_base = profile.routine_command_overhead_s + profile.cadence_seconds
            self.extra_seconds = profile.extra_seconds
            # Draw frame innovations independently of motion, delays and drift.
            # A longer burst must not change the jitter on the next command.
            self.frame_rng = np.random.default_rng([noise_seed, 1])
            self.frame_state = self.frame_rng.standard_normal(3)
        elif model is not None and model.service_base_seconds is not None:
            # Center independent chamber draws at the pilot fit. Never give
            # the controller a realized session parameter.
            self.params = replace(self.params,
                                  k_ext=max(0., model.k_ext + (self.params.k_ext - _K)),
                                  motion=model.motion * (self.params.motion / .003))
            self.b_gain = model.alpha_hw
            self.service_base = model.service_base_seconds
            self.macro_seconds = {"one_sided": model.one_sided, "two_sided": model.two_sided}
        self.rng = np.random.default_rng(noise_seed)
        self.slow = stress == "slow_tail_timing"
        self.p = self.theta = self.clock = self.drift = 0.0
        self.approach = 1.0
        self.period = period

    def duration(self, base: float, travel: float) -> float:
        # Multiplicative latency plus intermittent settling/recovery delays.
        t = (base + self.params.motion * travel) * self.params.speed_factor
        t *= self.rng.lognormal(0, 0.075 if self.slow else 0.022)
        if self.slow and self.rng.random() < 0.12:
            t += self.rng.lognormal(-0.1, 0.6)
        return float(t)

    def move(self, p: float, theta: float) -> None:
        if p != self.p:
            self.approach = 1.0 if p > self.p else -1.0
        self.p, self.theta = p, theta

    def _frame_noise(self, count: int) -> np.ndarray:
        # Independent multiplicative, additive and private IR innovations.
        # Start stationary and retain the final state across observation boundaries.
        noise = self.frame_rng.standard_normal((count, 3))
        rho = self.profile.lag1_rho
        if rho:
            innovation = sqrt(1 - rho * rho)
            for row in noise:
                row *= innovation
                row += rho * self.frame_state
                self.frame_state = row
        return noise

    def _burst(self, signal: float, flux: float, ir_flux: float) -> _Frame:
        """Accumulate contiguous ADC readings at one fixed optical setting."""
        m = self.profile.averaging_m
        # Imported L3/L4 timestamps already include discarded post-command
        # frames. They advance the frame process but never enter the mean.
        if self.profile.discard_frames_per_change:
            self._frame_noise(self.profile.discard_frames_per_change)
        # Allocate up to one ADC count of the specified visible variance to
        # read noise. The remaining variance scales with the optical signal.
        # The independent synthetic IR error retains the L2 noise scale.
        sd = abs(signal) * self.profile.single_frame_cv
        additive = min(1 / _VIS_FULL, sd)
        multiplicative = sqrt(sd * sd - additive * additive)
        vis_sum = ir_sum = nominal_sum = 0
        vis_clipped = ir_clipped = nominal_clipped = False
        ambient, factor = self.params.ambient, self.params.noise_factor
        for source, read, private in self._frame_noise(m).tolist():
            error = factor * (source * multiplicative + read * additive)
            vis = _adc(_VIS_DARK + _VIS_FULL * (signal + ambient + error))
            ir = _adc(_IR_DARK + _IR_FULL * (ir_flux + ambient + factor * .0013 * private))
            vis_clipped |= not 0 < vis < 65535
            ir_clipped |= not 0 < ir < 65535
            vis_sum += vis
            ir_sum += ir
            if self.symmetric_vis:
                # A private nominal observation even when the public detector
                # is already nominal. The selected evaluator uses the private
                # innovation, independent of the two visible-source draws.
                nominal = flux * (1 + factor * self.profile.single_frame_cv * private)
                count = _adc(_VIS_DARK + _VIS_FULL * (nominal + ambient))
                nominal_clipped |= not 0 < count < 65535
                nominal_sum += count
        self.clock += self.extra_seconds
        return _Frame(vis_sum / m, ir_sum / m, flux, vis_clipped, ir_clipped,
                      nominal_sum / m if self.symmetric_vis else None, nominal_clipped)

    def read(self, p: float, theta: float, offset: float, diode: int, elapsed: float,
             exposure: int = 3, red: int = _RED) -> _Frame:
        self.move(p, theta)
        par = self.params
        self.clock += elapsed
        # The session clock includes earlier periods. LED temperature and
        # ambient fluctuations are common to both channels at each exposure.
        self.drift = 0.97 * self.drift + par.noise_factor * self.rng.normal(0, 0.00035)
        brightness = (par.source + self.drift + (self.clock + 30 * self.period)
                      * par.thermal_slope) * red / _RED
        # An imposed Run-2 slip translates the rounded command by whole steps.
        p_steps = (round((p + offset) / _STEP) if self.profile is None
                   else round(p / _STEP) + round(offset / _STEP))
        angle = (_STEP * (p_steps - round(theta / _STEP))
                 + par.angle_zero - self.approach * par.backlash)
        flux = float(brightness * transmission(angle, par.k_ext))
        gain = self.b_gain if diode == 0 and exposure == 3 else sensitivity(diode, exposure)
        signal = gain * flux
        if self.profile is not None:
            ir_flux = float(brightness * transmission(angle, self.profile.k_ir))
            return self._burst(signal, flux, ir_flux)
        ambient = par.ambient + par.noise_factor * self.rng.normal(0, 0.0007)
        noise = self.rng.normal(0, 0.0115 if diode else 0.0100) * par.noise_factor
        vis = _adc(_VIS_DARK + _VIS_FULL * (signal + ambient + noise))
        ir = _adc(_IR_DARK + _IR_FULL * (flux + ambient + self.rng.normal(0, 0.0013)
                                        * par.noise_factor))
        return _Frame(vis, ir, flux)

    def service(self, p: float, theta: float, offset: float, diode: int):
        elapsed = self.duration(self.service_base, abs(p - self.p) + abs(theta - self.theta))
        return self.read(p, theta, offset, diode, elapsed), elapsed + self.extra_seconds

    def diagnostic(self, offset: float, diode: int, primitive: str):
        # Approach the common origin, execute the entire signed macro, then
        # restore origin and both starting angles. No free alignment sample.
        phi = self.probe_angle_deg
        angles = _diagnostic_angles(primitive, phi)
        start = self.p, self.theta
        approach = abs(self.p) + abs(self.theta)
        # Timing uses commanded degrees. read() quantizes the optical angle.
        travel = 2 * approach + 2 * phi * len(angles)
        # Each row needs a settled exposure. Both paths pay the return wait.
        # The Run-2 return pays for a command and one unscored timestamp
        # frame. Only the signed diagnostic rows acquire m-frame bursts.
        row_s, restore_s = ((self.service_base, self.service_base)
                            if self.profile is not None else (.36, .20))
        base = restore_s + row_s * len(angles)
        # L3 includes both legs of the macro from the origin. Only approach
        # and return to the current operating point incur additional travel.
        if primitive in self.macro_seconds:
            elapsed = self.duration(self.macro_seconds[primitive], 2 * approach)
        else:
            elapsed = self.duration(base, travel)
        motion = self.params.motion
        # Apportion the realized duration across exposures and restoration.
        scale = elapsed / (base + motion * travel)
        self.move(0, 0)
        frames = tuple(self.read(0, theta, offset, diode,
                                 scale * (row_s + motion * (2 * phi if i else phi + approach)))
                       for i, theta in enumerate(angles))
        self.clock += scale * (restore_s + motion * (phi + approach))
        self.move(*start)
        if self.profile is not None:
            self._frame_noise(1)  # The discarded return frame advances the AR state.
        return frames, elapsed + len(angles) * self.extra_seconds


def _mode(state: str, d_match: float) -> tuple[float, int]:
    if state not in STATES:
        raise ValueError("Unknown fault class")
    sign = int(state == "A_plus") - int(state == "A_minus")
    return sign * d_match, int(state != "B")


def _validate_overheads(request_overhead_s, evaluator_overhead_s):
    if not all(isfinite(t) and t >= 0 for t in (request_overhead_s, evaluator_overhead_s)):
        raise ValueError("Billing overheads must be finite and nonnegative")


def billing_overhead(requests, deliveries, *, request_overhead_s: float = 0.,
                     evaluator_overhead_s: float = 0.):
    """Additional billed seconds beyond the existing per-submission jitter.

    A probe and a service batch each count as one submission. Only scored
    deliveries incur evaluator cost. Counts can be vectors of block totals.
    """
    _validate_overheads(request_overhead_s, evaluator_overhead_s)
    return np.asarray(requests) * request_overhead_s + np.asarray(deliveries) * evaluator_overhead_s


class LightTunnel:
    """One reset period. The proxy owns this object and all private outcomes."""

    def __init__(self, pilot: Pilot, session_seed: int, noise_seed: int,
                 stress: str = "nominal", period: int = 0,
                 profile: HardwarePhysicsProfile | None = None, *,
                 request_overhead_s: float = 0., evaluator_overhead_s: float | None = None):
        if profile is None and "hardware_profile" in pilot.diagnostics:
            profile = HardwarePhysicsProfile(**pilot.diagnostics["hardware_profile"])
        self._bench = _Bench(session_seed, noise_seed, stress, period, pilot.model, profile)
        self._model = pilot.model
        self._reference = pilot.reference
        self.reference_mode = pilot.diagnostics.get("qualified_reference", "ir_3_fixed")
        self._bench.symmetric_vis = self.reference_mode == "vis_3_symmetric_fallback"
        if profile is not None and "calibration" in pilot.diagnostics:
            # Measured timings include the entire observation unit. Replaying
            # the m-frame and settling charges again would double-count them.
            self._bench.service_base = pilot.model.service_base_seconds
            self._bench.extra_seconds = 0.
            self._bench.macro_seconds = pilot.diagnostics["diagnostic_seconds"]
        if evaluator_overhead_s is None:
            evaluator_overhead_s = pilot.evaluator_overhead_s
        _validate_overheads(request_overhead_s, evaluator_overhead_s)
        self._measured_request_s = pilot.diagnostics.get("calibration", {}).get("L4", {}).get(
            "request_overhead_s")
        self._request_overhead_s = request_overhead_s
        self._evaluator_overhead_s = evaluator_overhead_s
        self.outage = self._bench.params.outage
        washout = pilot.diagnostics["washout_seconds"]
        self.reset_seconds = washout + 0.6
        if period:
            self._bench.drift = _post_reset_bias(washout)
        self.probe_failures: tuple[str, ...] = ()
        self._probe_overhead = 0.0

    def _submission_seconds(self):
        # L4 measures the total nonoverlapping round trip. Still draw the
        # synthetic delay so changing billing never changes sensor innovations.
        baseline = self._bench.rng.uniform(0.08, 0.18)
        if self._measured_request_s is not None:
            baseline = self._measured_request_s
        return baseline + self._request_overhead_s

    def probe(self, state: str, primitive: str) -> tuple[tuple[float, ...], float]:
        rows, elapsed = self._bench.diagnostic(*_mode(state, self._model.d_match), primitive)
        self._probe_overhead = self._submission_seconds()
        self.probe_failures = ()
        # The probe has no scored IR outcome. Its IR channel is never a trigger.
        if any(frame.visible_saturated for frame in rows):
            self.probe_failures = ("saturation",)
        elif elapsed > 6:
            self.probe_failures = ("timeout",)
        # Keep fixed schema even for a failed probe. Service will use fallback.
        return tuple(self._reference.public(row.vis_3) for row in rows), elapsed

    def _audit_reference(self, frame: _Frame) -> tuple[float | None, str | None]:
        """Read the private evaluator channel without advancing chamber time."""
        if self._bench.symmetric_vis:
            if frame.nominal_vis_3 is None or frame.nominal_clipped:
                return None, "invalid nominal VIS audit"
            return self._reference.public(frame.nominal_vis_3), None
        # Synthetic IR is phase-aligned, so both branches share the affine
        # map. The physical calibration remains in the imported metadata.
        low, high = self._reference.ir_range
        if frame.ir_clipped or not 0 < frame.ir_3 < 65535:
            return None, "ir_3 saturation"
        if not low <= frame.ir_3 <= high:
            return None, "ir_3 outside calibration"
        try:
            estimate = self._reference.estimate(frame.ir_3)
        except TimeoutError:
            return None, "audit timeout"
        if not isfinite(estimate):
            return None, "invalid IR estimate"
        return estimate, None

    def deliver(self, state: str, task: Task, commands: tuple[float, ...]) -> Batch:
        if len(commands) != task.k:
            raise ValueError("The whole production batch must be committed")
        path = tuple(validate_command(p, self._model.d_max) for p in commands)
        if self._bench.profile is not None:
            path = tuple(_run2_command(p, 90.0 - self._model.d_max) for p in path)
        offset, diode = _mode(state, self._model.d_match)
        visible, references, losses, failures = [], [], [], []
        executed, reference_failures = [], []
        failed_deliveries = 0
        total = 0.0
        # Session administration, imposition or sham, evaluator bookkeeping
        # and one network round trip per batch are billed separately.
        overhead = 0.35 + 0.02 * task.k + self._submission_seconds()
        overhead += self._probe_overhead
        overhead += task.k * self._evaluator_overhead_s
        self._probe_overhead = 0.0
        fallback = bool(self.probe_failures)
        for p in path:
            executed.append(SAFE_ACTION if fallback else p)
            frame, elapsed = self._bench.service(executed[-1], task.theta, offset, diode)
            total += elapsed
            # This timeout measures physical service, independent of the IR audit.
            if frame.visible_saturated or elapsed > 6:
                failures.append("timeout" if elapsed > 6 else "saturation")
                fallback = True
                # Abort the unsafe setting immediately. The failed exposure
                # remains scored and the emergency return costs real time.
                recovery = self._bench.duration(0.20, abs(self._bench.p))
                self._bench.clock += recovery
                total += recovery
                self._bench.move(SAFE_ACTION, task.theta)
            estimate, reason = self._audit_reference(frame)
            if reason is not None:
                reference_failures.append(reason)
            if fallback or estimate is None:
                failed_deliveries += 1
                loss = 1.0
            else:
                loss = min(1.0, abs(task.target - estimate))
            visible.append(self._reference.public(frame.vis_3))
            references.append(estimate)
            losses.append(loss)
        self.probe_failures = ()
        return Batch(tuple(executed), tuple(visible), tuple(references), tuple(losses), total,
                     float(overhead), tuple(failures), tuple(reference_failures), failed_deliveries)



def _calibrate_optics(new_bench, rng):
    """L1. Fresh runs for dark correction, exposure grid and angular match."""
    grid = np.zeros((2, 4))
    dark, parallel, crossed = [], [], []
    for _ in range(64):
        bench = new_bench()
        for cell in rng.permutation(8):
            diode, exposure = divmod(int(cell), 4)
            dark.append(bench.read(0, 0, 0, diode, 0.1, exposure, red=0).vis_3)
            bright = bench.read(0, 0, 0, diode, 0.1, exposure)
            if bright.saturated:
                raise ValueError("Exposure sweep failed the ADC headroom check")
            grid[diode, exposure] += bright.vis_3 / 64
        for direction in (-1, 1):
            bench.move(direction * 35, 0)
            parallel.append(bench.read(0, 0, 0, 1, 0.25).vis_3)
            crossed.append(bench.read(0, direction * 90, 0, 1, 0.45).vis_3)
    dark_level = float(np.mean(dark))
    vis_scale = float(np.mean(parallel) - dark_level)
    k = float((np.mean(crossed) - dark_level) / vis_scale)
    grid -= dark_level
    grid /= grid[1, 3]
    return dark_level, vis_scale, k, float(grid[0, 3]), grid.tolist()


def _calibrate_reference(new_bench, rng, dark: float, scale: float):
    """L2. Monotone affine IR calibration, then validation on new sessions."""
    x, y = [], []
    for _ in range(64):
        bench = new_bench()
        for theta in (0, 15, 30, 45, 60, 75, 90):
            for red in (0, 96, _RED, 224):
                frame = bench.read(0, theta, 0, 1, 0.25, red=red)
                x.append(frame.ir_3)
                y.append((frame.vis_3 - dark) / scale)
    slope, intercept = np.polyfit(x, y, 1)
    if slope <= 0:
        raise ValueError("IR calibration is non-monotone")
    ref = Reference(float(slope), float(intercept), dark, scale, (min(x), max(x)))
    # Held-out ABBA/BAAB. Cluster bias uncertainty by independent run.
    errors = [[], []]
    clipping = 0
    for _ in range(32):
        bench = new_bench()
        order = (0, 1, 1, 0) if rng.integers(2) else (1, 0, 0, 1)
        runs = [[], []]
        for theta in (0, 45, 90):
            for diode in order:
                for _ in range(5):
                    frame = bench.read(0, theta, 0, diode, 0.1)
                    clipping += int(frame.saturated)
                    runs[diode].append(ref.estimate(frame.ir_3) - frame.flux)
        for i in (0, 1):
            errors[i].append(runs[i])
    residuals = np.array(errors)
    means = residuals.mean(axis=-1)
    bias = means.mean(axis=-1)
    upper = abs(bias) + 2.04 * means.std(axis=-1, ddof=1) / np.sqrt(means.shape[1])
    epsilon = 0.02
    tail = float(np.quantile(abs(residuals), 0.99))
    if upper.max() >= epsilon / 4 or tail >= epsilon or clipping:
        raise ValueError("IR reference failed the held-out error budget")
    return ref, {
        "mode_order": ["B", "nominal"], "mean_residual": bias.tolist(),
        "absolute_bias_upper95": upper.tolist(), "epsilon_loss": epsilon,
        "p99_absolute_error": tail, "clipped_rows": clipping,
        "validation_sessions": means.shape[1], "validated": True,
    }


def _diagnostic_trial(new_bench, ref, k, alpha, d, probe_angle_deg=45.0):
    """L3. Estimate likelihood spread and benchmark both restored macros."""
    residual = [[], []]
    for _ in range(80):
        bench = new_bench()
        for theta in (0, 2, -2, 35, -35):
            for diode in (0, 1):
                row = bench.read(0, theta, 0, diode, 0.25)
                predicted = (1 if diode else alpha) * transmission(-theta, k)
                residual[diode].append(ref.public(row.vis_3) - predicted)
    sigma_b, sigma = np.std(residual, axis=1, ddof=1)
    threshold = np.quantile(abs(np.array(residual[1])) / sigma, 0.99)
    benchmark = {}
    for macro in _MACROS:
        angles = _diagnostic_angles(macro, probe_angle_deg)
        predicted = np.array([
            [(1 if diode else alpha) * transmission(offset - theta, k) for theta in angles]
            for offset, diode in (_mode(state, d) for state in STATES)
        ])
        correct, durations = [], []
        for i, state in enumerate(STATES):
            for _ in range(32):
                frames, elapsed = new_bench().diagnostic(*_mode(state, d), macro)
                observed = np.array([ref.public(row.vis_3) for row in frames])
                choice = np.argmin(np.sum((predicted - observed) ** 2, axis=1))
                correct.append(choice == i and not any(f.saturated for f in frames))
                durations.append(elapsed)
        benchmark[macro] = {
            "accuracy": float(np.mean(correct)), "trials": len(correct),
            "median_seconds": float(np.median(durations)),
            "p95_seconds": float(np.quantile(durations, 0.95)),
        }
    validated = [name for name, scores in benchmark.items() if scores["accuracy"] >= 0.95]
    if not validated:
        raise ValueError("Neither physical diagnostic reached 95% held-out accuracy")
    primitive = min(validated, key=lambda name: benchmark[name]["median_seconds"])
    return float(sigma), float(sigma_b), float(threshold), primitive, benchmark


def _routine_timings(new_bench):
    """L4. Rate traces contain only productive healthy deliveries."""
    traces = []
    for _ in range(8):
        bench = new_bench()
        routine = _RUN2_ROUTINE if bench.profile else (0, 0, 2, -2, 0, 0, -2, 2) * 2
        traces.append([bench.service(p, p, 0.0, 1)[1] for p in routine])
    # Independent motion sweep and worst-case thermal washout challenge.
    distances, durations = [], []
    for _ in range(32):
        bench = new_bench()
        for p in (0, 2, -5, 20, -40, 40, 40, 0):
            distances.append(abs(p - bench.p))
            durations.append(bench.service(p, 0, 0, 1)[1])
    motion = float(np.polyfit(distances, durations, 1)[0])
    bias = {}
    for wait in (1, 3, 6):
        differences = []
        for direction in (-1, 1):
            for _ in range(32):
                bench = new_bench()
                bench.read(40 * direction, 0, 0, 1, 0.5, red=224)
                bench.diagnostic(0, 1, "two_sided")
                bench.drift += _post_reset_bias(wait)
                row, _ = bench.service(0, 0, 0, 1)
                differences.append(row.flux - bench.params.source)
        bias[str(wait)] = float(np.mean(differences))
    washout = next(wait for wait in (1, 3, 6) if abs(bias[str(wait)]) < 0.003)
    return traces, motion, washout, bias


def calibrate_pilot(seed: int, profile: HardwarePhysicsProfile | None = None) -> Pilot:
    """Lock nuisance estimates on disjoint synthetic pilot runs, before ranking."""
    rng = np.random.default_rng(seed)

    def new_bench():
        return _Bench(*rng.integers(2**63, size=2), "nominal", 0, profile=profile)

    dark, scale, k, alpha, gains = _calibrate_optics(new_bench, rng)
    d_continuous = matched_offset_deg(alpha, k)
    if profile is None:
        d = d_continuous
        d_max = d + 0.5
    else:
        d = round(d_continuous / _STEP) * _STEP
        d_max = max(d_continuous, d) + abs(profile.calibrated_center_deg)
        if d_max >= 90:
            raise ValueError("Calibrated center and slip leave no common command domain")
    ref, audit = _calibrate_reference(new_bench, rng, dark, scale)
    phi = profile.probe_angle_deg if profile is not None else 45.0
    sigma, sigma_b, threshold, primitive, timing = _diagnostic_trial(new_bench, ref, k, alpha, d, phi)
    traces, motion, washout, bias = _routine_timings(new_bench)
    s0, _ = routine_rate(traces)
    model = CalibratedModel(
        k_ext=k, alpha_hw=alpha, d_match=d, d_max=d_max,
        sigma=sigma, sigma_b=sigma_b, motion=motion,
        one_sided=timing["one_sided"]["median_seconds"],
        two_sided=timing["two_sided"]["median_seconds"], primitive=primitive,
        s0=s0, threshold=threshold, probe_angle_deg=phi,
    )
    diagnostics = {
        "official_model_max_error": verify_official_model(),
        "synthetic_timing_assumptions": {
            "productive_dwell_seconds": 1.50, "settling_and_read_seconds": 0.20,
            "probe_row_seconds": 0.36, "restoration_wait_seconds": 0.20,
            "timeout_seconds": 6.0,
        },
        "fixed_settings": {"red": _RED, "green": 0, "blue": 0, "t_ir_3": 3,
                           "diode_ir_3": 2, "t_vis_3": 3, "auxiliary_emitters": "off"},
        "relative_gain_by_diode_exposure": gains, "ir_validation": audit,
        "diagnostic_macros": timing, "routine_seconds": traces,
        "washout_seconds": washout, "next_delivery_bias_by_wait": bias,
    }
    if profile is not None:
        # The planner adds travel separately. Keep realized session parameters
        # and the frame law in the evaluator-only pilot diagnostics.
        travel = float(2 * np.mean(np.abs(np.diff(_RUN2_ROUTINE, prepend=0))))
        model = replace(model, service_base_seconds=s0 - motion * travel)
        diagnostics.update(
            hardware_profile=asdict(profile), boot_seconds=profile.boot_seconds,
            sigma_eff=profile.sigma_eff, routine_mean_travel_deg=travel,
            d_match_continuous_deg=d_continuous, imposed_deg=d,
            command_bound_deg=90.0 - d_max,
            synthetic_timing_assumptions={
                "command_seconds": profile.routine_command_overhead_s,
                "frame_cadence_seconds": profile.cadence_seconds,
                "additional_seconds_per_read": profile.extra_seconds,
                "restoration_frames": 1, "timeout_seconds": 6.,
            },
        )
    return Pilot(model, ref, diagnostics)


def _validate_paired_trial(routine, contract):
    paired, wall = routine.get("paired_trial"), routine.get("paired_wall_s")
    if (not isinstance(paired, dict) or not paired
            or not all(isinstance(arm, dict) and arm for arm in paired.values())
            or type(wall) not in (float, int) or not isfinite(wall) or wall <= 0):
        raise ValueError("L4 requires a completed paired_trial and positive paired_wall_s")
    # Keys are integers in memory and strings after a JSON round trip.
    sizes = set(map(str, paired))
    if len(sizes) != len(paired) or not sizes.issubset(map(str, ALLOWED_BATCH_SIZES)):
        raise ValueError("L4 paired_trial requires distinct supported batch sizes")
    for section in (contract, routine):
        if "paired_k_values" in section:
            expected = section["paired_k_values"]
            if (not isinstance(expected, (list, tuple)) or len(expected) != len(sizes)
                    or sizes != set(map(str, expected))):
                raise ValueError("L4 paired_trial does not cover the declared batch sizes")

    def finite_readings(values):
        return (isinstance(values, list) and bool(values)
                and all(type(x) in (int, float) and isfinite(x) for x in values))

    # paired_timing gives each arm the same workload prefix, including
    # a short final batch when the largest K is not a multiple of this K.
    deliveries = max(map(int, sizes))
    for key, arm in paired.items():
        k = int(key)
        batches = arm.get("public_batches")
        lengths = [min(k, deliveries - i) for i in range(0, deliveries, k)]
        if (not isinstance(batches, list) or not all(map(finite_readings, batches))
                or list(map(len, batches)) != lengths):
            raise ValueError(f"L4 paired_trial K={k} requires complete finite public_batches")
        private = arm.get("private_reference")
        if not finite_readings(private) or len(private) != deliveries:
            raise ValueError(f"L4 paired_trial K={k} requires {deliveries} finite private_reference values")


def _evaluator_overhead(reference, routine, upgraded):
    if reference.get("qualified_reference") != "vis_3_symmetric_fallback":
        return 0., "simultaneous_ir"

    def seconds(value):
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError("Invalid measured VIS evaluator timing")
        return float(value)

    if "evaluator_overhead_s_per_delivery" in routine:
        return seconds(routine["evaluator_overhead_s_per_delivery"]), "measured"
    timing = routine.get("evaluator_timing", {})
    if not isinstance(timing, dict):
        raise ValueError("Invalid L4 evaluator_timing")
    if "device_s" in timing:
        # Each scored delivery contributes one private reference, even when
        # a feedback batch contains multiple deliveries or a short final batch.
        paired = routine.get("paired_trial", {})
        deliveries = [arm.get("private_reference") for arm in paired.values()]
        if not deliveries or not all(isinstance(rows, (list, tuple)) and rows for rows in deliveries):
            raise ValueError("L4 evaluator timing requires paired_trial delivery counts")
        return seconds(timing["device_s"]) / sum(map(len, deliveries)), "measured"

    # Earlier artifacts recorded the matched control and switched path at L2.
    costs = []
    for audit in reference.get("audits", ()):
        paths = audit.get("paths", {})
        switched = paths.get("real", paths.get("sham", {}))
        control = paths.get("control", {})
        if "seconds" in switched and "seconds" in control:
            costs.append(seconds(switched["seconds"]) - seconds(control["seconds"]))
    if costs:
        return seconds(sum(costs) / len(costs)), "measured"
    if upgraded:
        raise ValueError("Upgraded VIS calibration requires measured evaluator timing")
    return .896, "fallback_default"


def pilot_from_calibration(data: dict, seed: int) -> Pilot:
    """Replay the calibrated optics, observation unit and timing contract offline.

    The original artifact, including recipe, phase and reference calibration,
    stays evaluator-only. The ADC and reference operate on synthetic counts.
    Raw hardware calibration knots cannot be applied to those counts.
    """
    if not isinstance(data, dict) or data.get("protocol", PROTOCOL_ID) != PROTOCOL_ID:
        raise ValueError("Pilot protocol mismatch")
    timing, reference = (data.get("L0") or data.get("provenance_inherited", {})), data.get("L2", {})
    optics, probes, routine = data.get("L1"), data.get("L3"), data.get("L4")
    contract = data.get("operating_contract", {})
    if not all(isinstance(section, dict) for section in
               (timing, optics, reference, probes, routine, contract)):
        raise ValueError("Pilot requires valid calibration blocks including L1, L2, L3 and L4")
    upgraded = ("operating_contract" in data or "calibration_revision" in data
                or "pol_1_center_deg" in optics or "probe_angle_deg" in probes)
    if upgraded and data.get("status") != "complete":
        raise ValueError("Upgraded calibration requires status 'complete'")
    mode = reference.get("qualified_reference", None if upgraded else "ir_3_fixed")
    if mode not in ("ir_3_branch_aware", "ir_3_fixed", "vis_3_symmetric_fallback"):
        raise ValueError("Missing or unsupported L2 qualified_reference")
    if upgraded:
        _validate_paired_trial(routine, contract)
    evaluator, evaluator_source = _evaluator_overhead(reference, routine, upgraded)
    k, alpha = optics["k"], optics["alpha_hw"]
    if not 0 <= k < alpha < 1:
        raise ValueError("Invalid L1 optical fit")
    center = optics.get("pol_1_center_deg", 0.)
    continuous = optics.get("d_match_deg", matched_offset_deg(alpha, k))
    if "imposed_deg" not in optics and "d_match_deg" not in optics:
        raise ValueError("L1 requires imposed_deg or d_match_deg")
    d, bound = optics.get("imposed_deg", continuous), optics["command_bound_deg"]
    if not (0 < continuous < 90 and 0 < d < 90 and 0 < bound <= 90 - abs(center) - d + 1e-9):
        raise ValueError("Invalid L1 optical fit or common command domain")
    if "imposed_deg" in optics and not isclose(d, round(d / _STEP) * _STEP, abs_tol=1e-9):
        raise ValueError("L1 imposed_deg must be a whole motor step")
    phi = probes.get("probe_angle_deg", contract.get("probe_angle_deg", 45.))
    primitive = probes["cheapest_primitive"]
    if primitive not in _MACROS:
        raise ValueError("L3 requires a validated diagnostic primitive")
    timings = probes.get("diagnostic_seconds", probes.get("timings"))
    if not isinstance(timings, dict):
        raise ValueError("L3 requires timings or diagnostic_seconds")
    durations = {}
    for name in _MACROS:
        value = timings[name]
        seconds = value["median_seconds"] if isinstance(value, dict) else value
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid L3 macro duration")
        durations[name] = seconds

    s0, gamma, washout = routine["s_0"], routine["gamma_star"], routine["washout_s"]
    if not (isfinite(s0) and s0 > 0 and isclose(gamma * s0, 1., rel_tol=1e-6)):
        raise ValueError("L4 requires positive routine time and gamma_star = 1 / s_0")
    if washout is None or not isfinite(washout) or washout <= 0:
        raise ValueError("Within-session trials require a validated L4 washout")

    request = routine.get("request_overhead_s", 0.)
    boot = data.get("session_boot_s", timing.get("session_boot_s"))
    if not (isfinite(request) and request >= 0
            and (boot is None or (isfinite(boot) and boot >= 0))):
        raise ValueError("Invalid session boot or request overhead")
    nuisance = calibrate_pilot(seed)
    # L0 compares a 45-degree round trip to the same stationary sequence.
    if timing.get("motion_s_per_deg") is not None:
        motion, source = timing["motion_s_per_deg"], "L0.motion_s_per_deg"
    elif timing.get("motion_overhead_s") is not None:
        motion, source = timing["motion_overhead_s"] / 90., "L0.motion_overhead_s"
    else:
        motion, source = nuisance.model.motion, "synthetic"
    # Both polarizers follow each L4 angle from an aligned start. Subtract
    # that average travel before charging each controller for its own moves.
    workload = routine.get("workload")
    travel = 0.
    if workload:
        angles = [0., *(row[0] for row in workload)]
        travel = float(2 * np.mean(np.abs(np.diff(angles))))
    base = s0 - motion * travel
    if not (isfinite(motion) and motion >= 0 and isfinite(base) and base > 0):
        raise ValueError("L0 motion and L4 workload imply invalid service time")
    model = replace(nuisance.model, k_ext=k, alpha_hw=alpha, d_match=d, d_max=90. - bound,
                    s0=s0, motion=motion, service_base_seconds=base,
                    primitive=primitive, probe_angle_deg=phi, **durations)
    frames = contract.get("frames_per_observation", data.get("frames_per_observation", 1))
    discard = contract.get("discard_frames_per_change", 0)
    cadence = timing.get("cadence_s", .11917)
    if not isfinite(cadence) or cadence <= 0:
        raise ValueError("Invalid L0 cadence_s")
    diagnostics = {
        "source": "pilot_calibration.json", "pilot_mode": data.get("mode", "unspecified"),
        "calibration": deepcopy(data), "operating_contract": deepcopy(contract),
        "cadence_s": cadence, "motion_source": source, "motion_s_per_deg": motion,
        "pol_1_center_deg": center, "d_match_continuous_deg": continuous,
        "imposed_deg": d, "command_bound_deg": bound, "qualified_reference": mode,
        "frames_per_observation": frames, "discard_frames_per_change": discard,
        "probe_angle_deg": phi, "diagnostic_seconds": durations, "request_overhead_s": request,
        "evaluator_overhead_s": evaluator, "evaluator_overhead_source": evaluator_source,
        "washout_seconds": washout, "routine_mean_travel_deg": travel,
        "synthetic_assumptions": "ADC, reference, noise, trigger threshold, drift, jitter and administration",
    }
    if boot is not None:
        diagnostics["boot_seconds"] = boot
    # Legacy continuous fits keep their original chamber and noise model.
    if "imposed_deg" in optics or contract or frames != 1 or mode == "vis_3_symmetric_fallback":
        # x = encoder 2 minus encoder 1. The simulation uses the opposite
        # orientation, so its residual is center + theta_0_vis, in degrees.
        residual = center + optics["theta_0_vis_deg"] if "theta_0_vis_deg" in optics else None
        profile = HardwarePhysicsProfile(
            single_frame_cv=contract.get("single_frame_cv", .015), averaging_m=frames,
            discard_frames_per_change=discard, alpha_hw=alpha, k_ext=k, k_ir=k,
            calibrated_center_deg=center, probe_angle_deg=phi,
            residual_center_error_deg=.10 if residual is None else abs(residual),
            center_sign=None if residual is None else (1 if residual >= 0 else -1),
            boot_seconds=diagnostics.get("boot_seconds", 2.), cadence_seconds=cadence,
            motion_s_per_deg=motion,
            routine_command_overhead_s=max(0., base - cadence * (frames + discard)),
        )
        diagnostics.update(hardware_profile=asdict(profile), sigma_eff=profile.sigma_eff)
    return Pilot(model, nuisance.reference, diagnostics)

