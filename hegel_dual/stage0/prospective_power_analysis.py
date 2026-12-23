"""Offline A-1 nominations and prospective two-arena sign-gate sensitivities.

Every probability is a design input. No observations, inventory or fitted
parameters enter these calculations. The within-arena family has 14 tests
unless explicitly varied for a sensitivity or an algebraic check.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import comb, exp, fsum, inf, pi, sqrt
from random import Random
from statistics import NormalDist


Probability = int | float | Fraction
_NORMAL = NormalDist()


def _probability(value: Probability) -> Fraction:
    """Treat finite float inputs as written decimals, e.g. 0.95 = 19/20."""
    if type(value) not in (int, float, Fraction) or not 0 <= value <= 1:
        raise ValueError("expected a probability in [0, 1]")
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def _positive_count(value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError("expected a positive integer count")


def exact_sign_gate_thresholds(G: int) -> tuple[int | None, int | None]:
    """Minimum strict wins for Holm steps 1 and 2, or None if unattainable."""
    _positive_count(G)

    def minimum(level: Fraction) -> int | None:
        tail = 0
        for wins in range(G, -1, -1):
            tail += comb(G, wins)
            if Fraction(tail, 2**G) > level:
                return None if wins == G else wins + 1
        return 0

    return minimum(Fraction(1, 40)), minimum(Fraction(1, 20))


def exact_extreme_sign_power(
    p_win: Probability, G: int = 8, C: int = 14,
) -> tuple[Fraction, Fraction]:
    """Joint power for coincident then independent contrasts at net win p_win.

    Groups and arenas are independent. Under either dependence pattern the
    stricter event implies the weaker one, so subtract the double count once.
    """
    _positive_count(C)
    p = _probability(p_win)

    def pass_probability(minimum: int | None) -> Fraction:
        if minimum is None:
            return Fraction(0)
        return sum((comb(G, k) * p**k * (1 - p)**(G - k)
                    for k in range(minimum, G + 1)), Fraction(0))

    a, b = map(pass_probability, exact_sign_gate_thresholds(G))
    return 2 * a * b - a**2, 2 * (a * b)**C - a**(2 * C)


def _net_win(p_win: Probability, p_tie: Probability, p_cost: Probability) -> Fraction:
    net = _probability(p_win) - _probability(p_tie) - _probability(p_cost)
    if net < 0:
        raise ValueError("tie and cost mass cannot exceed gross win probability")
    return net


def _quantile(p: float) -> float:
    if p == 0 or p == 1:
        return -inf if p == 0 else inf
    return _NORMAL.inv_cdf(p)


def _sign(score: float, win_cut: float, tie_cut: float) -> int:
    if score > win_cut:
        return 1
    return 0 if score > tie_cut else -1


@dataclass(frozen=True, slots=True)
class SimulationResult:
    trials: int
    sign_passes: int
    blocked_trials: int
    joint_passes: int

    @property
    def sign_power(self) -> float:
        """Potential sign-only pass rate before blocking or engineering gates."""
        return self.sign_passes / self.trials

    @property
    def joint_power(self) -> float:
        return self.joint_passes / self.trials

    @property
    def standard_error(self) -> float:
        return sqrt(self.joint_power * (1 - self.joint_power) / self.trials)


def simulate_joint_power(
    p_win: Probability, rho: Probability, *, G: int = 8, C: int = 14,
    trials: int = 10_000, seed: int = 3703, p_tie: Probability = 0,
    p_cost: Probability = 0, p_eng_pass: Probability = 1,
    p_missing_block: Probability = 0, shared_fit_share: Probability = 0,
) -> SimulationResult:
    """Simulate two independent arenas with equicorrelated Gaussian contrasts.

    Split gross p_win into strict wins, observed ties and cost failures.
    The last two are non-wins. shared_fit_share replaces that fraction of
    group-factor variance with one common draw per arena and trial. It induces
    cross-group latent correlation rho * shared_fit_share, invalidating an
    automatic independent-sign interpretation. Gates are independent draws
    per arena for engineering and once per study for ANY mandatory omission.
    Keep every trial in the denominator, even when blocked.
    """
    _positive_count(C)
    _positive_count(trials)
    if type(seed) is not int:
        raise ValueError("expected an integer seed")
    strict, relaxed = exact_sign_gate_thresholds(G)
    if strict is None or relaxed is None:
        raise ValueError("both Holm steps must be attainable")
    p = _net_win(p_win, p_tie, p_cost)
    win_cut = -_quantile(float(p))
    tie_cut = -_quantile(float(p + _probability(p_tie)))
    r, share = _probability(rho), _probability(shared_fit_share)
    fit_sd, group_sd = sqrt(r * share), sqrt(r * (1 - share))
    noise_sd = sqrt(1 - r)
    eng = float(_probability(p_eng_pass))
    missing = float(_probability(p_missing_block))
    rng = Random(seed)
    normal = rng.gauss

    def arena_minimum() -> int:
        # Draw a full panel even on a miss, pairing trials across win margins.
        fit = fit_sd * normal(0, 1) if fit_sd else 0.0
        wins = [0] * C
        for _ in range(G):
            common = fit + group_sd * normal(0, 1) if group_sd else fit
            if not noise_sd:  # All C signs coincide for this group.
                wins[0] += _sign(common, win_cut, tie_cut) == 1
                continue
            for c in range(C):
                score = common + noise_sd * normal(0, 1)
                wins[c] += _sign(score, win_cut, tie_cut) == 1
        return min(wins) if noise_sd else wins[0]

    sign_passes = blocked_trials = joint_passes = 0
    for _ in range(trials):
        first, second = arena_minimum(), arena_minimum()
        passed = max(first, second) >= strict and min(first, second) >= relaxed
        blocked = rng.random() < missing
        eng_a, eng_b = rng.random() < eng, rng.random() < eng
        sign_passes += passed
        blocked_trials += blocked
        joint_passes += passed and not blocked and eng_a and eng_b
    return SimulationResult(trials, sign_passes, blocked_trials, joint_passes)


def _subset_probabilities(p: float, rho: float, C: int, steps: int) -> list[float]:
    """Integrate the chance of each particular j-subset of non-wins in a group."""
    # Conditional on Z, wins are independent with probability q(Z). Resolve
    # the transition even very near rho=1, adding saturated tails analytically.
    offset = _quantile(p)
    shared, noise = sqrt(rho), sqrt(1 - rho)
    lower = max(-10.0, min(10.0, (-10 * noise - offset) / shared))
    upper = max(-10.0, min(10.0, (10 * noise - offset) / shared))
    width = (upper - lower) / steps
    weights = [0.0] * (C + 1)
    weights[0], weights[C] = _NORMAL.cdf(-upper), _NORMAL.cdf(lower)
    for i in range(steps + 1):
        z = lower + i * width
        q = _NORMAL.cdf((offset + shared * z) / noise)
        factor = 1 if i in (0, steps) else (4 if i % 2 else 2)
        mass = factor * width * exp(-z * z / 2) / (3 * sqrt(2 * pi))
        for j in range(C + 1):
            weights[j] += mass * q**(C - j) * (1 - q)**j
    # Preserve total probability despite quadrature error in the normal mass.
    total = fsum(comb(C, j) * w for j, w in enumerate(weights))
    return [w / total for w in weights]


def integrated_joint_power(
    p_win: Probability, rho: Probability, *, G: int = 8, C: int = 14,
    p_tie: Probability = 0, p_cost: Probability = 0, p_eng_pass: Probability = 1,
    p_missing_block: Probability = 0, steps: int = 1024,
) -> float:
    """Deterministic grid calculation for independent groups and arenas.

    Use exact endpoints and composite Simpson integration elsewhere. Retain
    rare events without Monte Carlo rounding them down to zero. G=6,7,8 need
    unanimity at step one and allow at most one miss per column at step two.
    """
    _positive_count(C)
    _positive_count(G)
    _positive_count(steps)
    if G not in (6, 7, 8) or steps % 2:
        raise ValueError("expected G in {6, 7, 8} and an even integration step count")
    p = _net_win(p_win, p_tie, p_cost)
    r = _probability(rho)
    gate = _probability(p_eng_pass)**2 * (1 - _probability(p_missing_block))
    if float(r) in (0, 1) or p in (0, 1):
        coincident, independent = exact_extreme_sign_power(p, G, C)
        return float(gate * (coincident if float(r) == 1 else independent))

    w = _subset_probabilities(float(p), float(r), C, steps)
    strict = w[0]**G
    if G == 8:
        # State k means k distinct contrasts have missed exactly once. No
        # previous miss may recur. Choose new misses from the C-k clean ones.
        state = [1.0] + [0.0] * C
        for _ in range(G):
            updated = [0.0] * (C + 1)
            for k, mass in enumerate(state):
                for j in range(C - k + 1):
                    updated[k + j] += mass * comb(C - k, j) * w[j]
            state = updated
        relaxed = sum(state)
    else:
        relaxed = strict
    return float(gate) * min(1.0, strict * (2 * relaxed - strict))


@dataclass(frozen=True, slots=True)
class SharedFitNull:
    marginal_win: Fraction
    shared_unanimity: Fraction
    independent_unanimity: Fraction


def shared_fit_null_counterexample(G: int = 8) -> SharedFitNull:
    """Enumerate the two equiprobable panels from copying one fair fit bit."""
    _positive_count(G)
    panels = [(bit,) * G for bit in (0, 1)]
    marginal = Fraction(sum(row[0] for row in panels), len(panels))
    unanimity = Fraction(sum(all(row) for row in panels), len(panels))
    return SharedFitNull(marginal, unanimity, marginal**G)


@dataclass(frozen=True, slots=True)
class K2Increments:
    differences_pp: tuple[int, ...]
    gain_pp: tuple[int, ...]
    parity_pp: tuple[int, ...]
    noninferiority_pp: tuple[int, ...]


def k2_discrete_increment_check() -> K2Increments:
    """Enumerate both arms' binary U1 and U2 solves, in percentage points."""
    scores = [50 * (u1 + u2) for u1 in (0, 1) for u2 in (0, 1)]
    differences = tuple(sorted({a - b for a in scores for b in scores}))
    return K2Increments(
        differences,
        tuple(d for d in differences if d >= 3),
        tuple(d for d in differences if abs(d) <= 2),
        tuple(d for d in differences if d >= -2),
    )


@dataclass(frozen=True, slots=True)
class Nominee:
    """Paper lead only. Every attribute and every possible edge is unverified."""

    slot: str
    nominee_id: str
    repo_slug: str
    control_domain: str
    independent_org_claim: str
    known_dependency_or_overlap_notes: str
    declared_pre_screen_status: str = "UNVERIFIED_PRE_SCREEN"


# Order is fixed. The domain names a finite control obligation to look for.
# Proposed stewards are hypotheses, and IDs are local labels, never live IDs.
A1_PROSPECTIVE_32_NOMINEES = (
    Nominee("N01", "MARLIN", "MarlinFirmware/Marlin",
            "Printer heater fault latch", "Marlin project",
            "Check Sprinter and Grbl history, RepRap code with N02–03 and G-code with F5"),
    Nominee("N02", "KLIPPER", "Klipper3d/klipper",
            "Printer homing abort", "Klipper project",
            "Check N01/N03 command templates, MCU drivers and shared printer tests"),
    Nominee("N03", "REPRAP_FIRMWARE", "Duet3D/RepRapFirmware",
            "Printer tool-change sequencing", "Duet3D",
            "Check RepRap inheritance with N01–02 and machine macros with F5"),
    Nominee("N04", "OPENPNP", "openpnp/openpnp",
            "Pick-and-place vacuum interlock", "OpenPnP project",
            "Check G-code backends and bundled motion profiles against N01–03 and F5"),
    Nominee("N05", "ARDUPILOT", "ArduPilot/ardupilot",
            "Autopilot mode fallback", "ArduPilot project",
            "Check historical PX4 ports, MAVLink and NuttX with F1 and flight peers"),
    Nominee("N06", "PAPARAZZI", "paparazzi/paparazzi",
            "Aircraft flight-mode arbitration", "Paparazzi UAV project",
            "Check flight plans, telemetry generators and STM32 ports with N05/N07–08/F1"),
    Nominee("N07", "CRAZYFLIE", "bitcraze/crazyflie-firmware",
            "Microdrone supervisor lockout", "Bitcraze",
            "Check STM32 HAL, estimator provenance and flight code with N05–06/N08/F1"),
    Nominee("N08", "BETAFLIGHT", "betaflight/betaflight",
            "Multirotor arming inhibit", "Betaflight project",
            "Check Cleanflight ancestry, ESC drivers with N11 and targets with F1"),
    Nominee("N09", "PYPILOT", "pypilot/pypilot",
            "Marine rudder travel limits", "pypilot project",
            "Check autopilot imports with N05 and motor driver sources with N10–12"),
    Nominee("N10", "ODRIVE", "odriverobotics/ODrive",
            "Servo axis calibration states", "ODrive Robotics",
            "Check STM32 HAL and field-oriented control code with N11–12 and T1"),
    Nominee("N11", "VESC_BLDC", "vedderb/bldc",
            "ESC fault shutdown", "VESC project",
            "Check N08 motor protocols, N10/N12 drive code and N05 RTOS ancestry"),
    Nominee("N12", "SIMPLEFOC", "simplefoc/Arduino-FOC",
            "Motor driver enable sequence", "SimpleFOC project",
            "Check Arduino cores and driver libraries against N09–11/N23–24"),
    Nominee("N13", "OPENPLC_V3", "thiagoralves/OpenPLC_v3",
            "PLC scan start and stop", "OpenPLC project",
            "Check IEC 61131-3 compiler, generated runtime and N14 function blocks"),
    Nominee("N14", "FOURDIAC_FORTE", "eclipse-4diac/4diac-forte",
            "IEC 61499 block lifecycle", "Eclipse 4diac",
            "Check IEC 61131-3 libraries, templates and runtime adapters with N13"),
    Nominee("N15", "ROS2_CONTROLLERS", "ros-controls/ros2_controllers",
            "Robot joint trajectory preemption", "ROS Controls project",
            "Check ROS 2 lifecycle, action servers and plugins with F3 and N16–17"),
    Nominee("N16", "WPILIB", "wpilibsuite/allwpilib",
            "Robot motor watchdog disable", "WPILib project",
            "Check vendor drive adapters with N10–12 and robot test harnesses with N15"),
    Nominee("N17", "PYBRICKS", "pybricks/pybricks-micropython",
            "Educational robot stop modes", "Pybricks project",
            "Check MicroPython ports, STM32 support and motor logic with N10–12/N16"),
    Nominee("N18", "OPENEVSE", "OpenEVSE/open_evse",
            "EVSE pilot and relay sequencing", "OpenEVSE project",
            "Check IEC 61851 and J1772 pilot logic with T2 and charger adapters with N19"),
    Nominee("N19", "EVCC", "evcc-io/evcc",
            "Charge-point load switching", "evcc project",
            "Check N18/T2 integrations, meter clients and control rules with N22"),
    Nominee("N20", "LIBRESOLAR_BMS", "LibreSolar/bms-firmware",
            "Battery cutoff and recovery", "Libre Solar",
            "Check pack monitors, CAN schemas and protection templates with N21/T1"),
    Nominee("N21", "BATTERY_EMULATOR", "dalathegreat/Battery-Emulator",
            "Pack contactor sequencing", "Battery-Emulator project",
            "Check BMS and inverter mappings with N20/N22/T1 and CAN code with F2"),
    Nominee("N22", "OPENEMS", "OpenEMS/openems",
            "Microgrid storage dispatch modes", "OpenEMS Association",
            "Check shared battery drivers, EMS rules and EVSE clients with N18–21/T2"),
    Nominee("N23", "TASMOTA", "arendst/Tasmota",
            "Building relay interlock", "Tasmota project",
            "Check ESP cores, relay templates and integrations with N24/N26/F6"),
    Nominee("N24", "OPENSPRINKLER", "OpenSprinkler/OpenSprinkler-Firmware",
            "Irrigation zone sequencing", "OpenSprinkler project",
            "Check ESP ports, timer logic and pump drivers with N23/N25/F6"),
    Nominee("N25", "REEF_PI", "reef-pi/reef-pi",
            "Aquarium top-off timeout", "reef-pi project",
            "Check shared pump schedules and GPIO libraries with N24 and F6"),
    Nominee("N26", "EMS_ESP32", "emsesp/EMS-ESP32",
            "Boiler operating-mode selection", "EMS-ESP project",
            "Check ESP stack and thermostat code with N23/F6, require native actuation"),
    Nominee("N27", "SPEEDUINO", "speeduino/speeduino",
            "Engine rev-limit activation", "Speeduino project",
            "Check ECU tables, trigger decoders and CAN adapters with N28/F2"),
    Nominee("N28", "RUSEFI", "rusefi/rusefi",
            "Engine fuel-cut recovery", "rusEFI project",
            "Check N27 calibration ancestry, F2 vehicle definitions and STM32 HAL"),
    Nominee("N29", "DCC_EX", "DCC-EX/CommandStation-EX",
            "Model railway track-power trip", "DCC-EX project",
            "Check DCC command logic, integration clients and layout scripts with F4"),
    Nominee("N30", "ONSTEP", "hjd1964/OnStep",
            "Telescope mount slew limits", "OnStep project",
            "Check stepper drivers, Arduino support and motion code with N01–04/F5"),
    Nominee("N31", "CFS_HS", "nasa/HS",
            "Spacecraft application restart policy", "NASA cFS project",
            "Check cFS tables, flight supervision templates and shared RTOS with N05–07/F1"),
    Nominee("N32", "QMK", "qmk/qmk_firmware",
            "Keyboard tap and hold transitions", "QMK project",
            "Check TMK ancestry, shared MCU layers and RTOS with N05/N11/N28"),
)
