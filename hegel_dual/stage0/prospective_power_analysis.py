"""Offline A-1 nominations and prospective two-arena sign-gate sensitivities.

Every probability is a design input. No observations, inventory or fitted
parameters enter these calculations. The within-arena family has 14 tests
unless explicitly varied for a sensitivity or an algebraic check.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate, product
from math import comb, erfc, exp, fsum, inf, isfinite, pi, sqrt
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


def _check_claim_mode(claim_mode: str) -> None:
    if claim_mode not in ("holm", "global_iut"):
        raise ValueError("claim_mode must be 'holm' or 'global_iut'")


def _binomial_tail(n: int, p: Fraction, minimum: int | None) -> Fraction:
    if minimum is None:
        return Fraction(0)
    return sum((comb(n, k) * p**k * (1 - p)**(n - k)
                for k in range(minimum, n + 1)), Fraction(0))


def exact_extreme_sign_power(
    p_win: Probability, G: int = 8, C: int = 14, *, claim_mode: str = "holm",
) -> tuple[Fraction, Fraction]:
    """Joint power for coincident then independent contrasts at net win p_win.

    Groups and arenas are independent. Holm allows either arena to clear
    the stricter step. A sole global conjunction uses .05 in both arenas.
    """
    _check_claim_mode(claim_mode)
    _positive_count(C)
    p = _probability(p_win)
    strict, relaxed = exact_sign_gate_thresholds(G)
    b = _binomial_tail(G, p, relaxed)
    if claim_mode == "global_iut":
        return b**2, b**(2 * C)
    a = _binomial_tail(G, p, strict)
    return 2 * a * b - a**2, 2 * (a * b)**C - a**(2 * C)


def union_bound_global_iut_lower_bound(
    p_min: Probability, G: int = 13, C: int = 14,
    p_eng_risk_per_arena: Probability = Fraction(1, 20),
    p_block_risk: Probability = Fraction(1, 100),
) -> Fraction:
    """Raw Bonferroni lower bound, possibly vacuous (negative).

    Each contrast needs independent groups with conditional wins >= p_min.
    Across contrasts, arenas and other gate failures dependence is arbitrary.
    """
    _positive_count(C)
    _, relaxed = exact_sign_gate_thresholds(G)
    miss = 1 - _binomial_tail(G, _probability(p_min), relaxed)
    return 1 - 2 * C * miss - 2 * _probability(p_eng_risk_per_arena) - _probability(p_block_risk)


def wilcoxon_skew_sign_null_counterexample(G: int = 8) -> dict[Fraction, Fraction]:
    """Map nominal alpha to actual rejection probability under skew fair signs.

    Enumerate nominal negative rank sums by adding each rank once. Under
    the skew null, j negatives always occupy the first j absolute ranks.
    """
    _positive_count(G)
    counts = [1]
    for rank in range(1, G + 1):
        counts.extend([0] * rank)
        for total in range(len(counts) - 1, rank - 1, -1):
            counts[total] += counts[total - rank]
    inclusive = list(accumulate(counts))
    panels = 2**G
    return {
        Fraction(1, den): Fraction(sum(
            comb(G, j) for j in range(G + 1)
            if den * inclusive[j * (j + 1) // 2] <= panels
        ), panels)
        for den in (40, 20)
    }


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

    def wilson_lower_bound(self, z: float = 1.959963984540054) -> float:
        """Lower endpoint of the two-sided Wilson interval for joint passes."""
        if not isfinite(z) or z <= 0:
            raise ValueError("expected a finite positive normal quantile")
        n, p = self.trials, self.joint_power
        radius = z * sqrt(n * p * (1 - p) + z**2 / 4)
        return max(0.0, (self.joint_passes + z**2 / 2 - radius) / (n + z**2))


def _vector(values: tuple[Probability, ...] | None, default: Probability,
            size: int) -> tuple[Fraction, ...]:
    scalar = _probability(default)
    if values is None:
        return (scalar,) * size
    if len(values) != size:
        raise ValueError(f"expected {size} probabilities")
    return tuple(map(_probability, values))


def simulate_joint_power(
    p_win: Probability, rho: Probability, *, G: int = 8, C: int = 14,
    trials: int = 10_000, seed: int = 3703, p_tie: Probability = 0,
    p_cost: Probability = 0, p_eng_pass: Probability = 1,
    p_missing_block: Probability = 0, shared_fit_share: Probability = 0,
    claim_mode: str = "holm",
    comparator_net_wins: tuple[Probability, ...] | None = None,
    comparator_gross_wins: tuple[Probability, ...] | None = None,
    comparator_ties: tuple[Probability, ...] | None = None,
    comparator_costs: tuple[Probability, ...] | None = None,
    group_ties: tuple[Probability, ...] | None = None,
) -> SimulationResult:
    """Simulate two independent arenas with equicorrelated Gaussian contrasts.

    Split gross p_win into strict wins, observed ties and cost failures.
    The last two are non-wins. shared_fit_share replaces that fraction of
    group-factor variance with one common draw per arena and trial. It induces
    cross-group latent correlation rho * shared_fit_share, invalidating an
    automatic independent-sign interpretation. Gates are independent draws
    per arena for engineering and once per study for ANY mandatory omission.
    Keep every trial in the denominator, even when blocked.

    A comparator vector replaces its scalar for all C comparator-metric
    columns in both arenas. Alternatively use G group-specific tie masses.
    Final net wins replace p_win and exclude any further deductions.
    """
    _check_claim_mode(claim_mode)
    _positive_count(C)
    _positive_count(trials)
    if type(seed) is not int:
        raise ValueError("expected an integer seed")
    strict, relaxed = exact_sign_gate_thresholds(G)
    if strict is None or relaxed is None:
        raise ValueError("expected G >= 6")
    if comparator_net_wins is not None:
        other_vectors = comparator_gross_wins, comparator_ties, comparator_costs, group_ties
        if p_tie or p_cost or any(v is not None for v in other_vectors):
            raise ValueError("net wins cannot be combined with gross wins or deductions")
        comparator_gross_wins = comparator_net_wins
    if group_ties is not None and comparator_ties is not None:
        raise ValueError("choose tie probabilities by group or by comparator")
    gross = _vector(comparator_gross_wins, p_win, C)
    costs = _vector(comparator_costs, p_cost, C)
    ties = _vector(comparator_ties, p_tie, C)
    tie_rows = (ties,) * G
    if group_ties is not None:
        tie_rows = tuple((t,) * C for t in _vector(group_ties, p_tie, G))
    # Only strict wins count. Both observed ties and cost reversals miss.
    cuts = [tuple(-_quantile(float(_net_win(w, t, c)))
                  for w, t, c in zip(gross, row, costs)) for row in tie_rows]
    r, share = _probability(rho), _probability(shared_fit_share)
    fit_sd, group_sd = sqrt(r * share), sqrt(r * (1 - share))
    noise_sd = sqrt(1 - r)
    if not noise_sd and all(len(set(row)) == 1 for row in cuts):
        # A common score only implies identical signs with identical cuts.
        cuts = [row[:1] for row in cuts]
    eng = float(_probability(p_eng_pass))
    missing = float(_probability(p_missing_block))
    rng = Random(seed)
    normal = rng.gauss

    def arena_minimum() -> int:
        # Draw a full panel even on a miss, pairing trials across win margins.
        fit = fit_sd * normal(0, 1) if fit_sd else 0.0
        wins = [0] * len(cuts[0])
        for row in cuts:
            common = fit + group_sd * normal(0, 1) if group_sd else fit
            for c, cut in enumerate(row):
                score = common + noise_sd * normal(0, 1) if noise_sd else common
                wins[c] += score > cut
        return min(wins)

    sign_passes = blocked_trials = joint_passes = 0
    for _ in range(trials):
        first, second = arena_minimum(), arena_minimum()
        passed = min(first, second) >= relaxed and (
            claim_mode == "global_iut" or max(first, second) >= strict
        )
        blocked = rng.random() < missing
        eng_a, eng_b = rng.random() < eng, rng.random() < eng
        sign_passes += passed
        blocked_trials += blocked
        joint_passes += passed and not blocked and eng_a and eng_b
    return SimulationResult(trials, sign_passes, blocked_trials, joint_passes)


@lru_cache(maxsize=256)
def _subset_probabilities(
    p: float, rho: float, C: int, steps: int, quadrature: str,
) -> tuple[float, ...]:
    """Integrate the chance of each particular j-subset of non-wins in a group."""
    if quadrature == "midpoint":
        # Independent Turn 18 rule on [-10, 10], with no renormalization.
        offset = _quantile(p)
        root, scale = sqrt(rho), sqrt(2 * (1 - rho))
        weights = [0.0] * (C + 1)
        if rho > 0.99:
            # The transition can be narrower than one fixed grid cell.
            # Integrate in normal probability between conditional +/-10
            # standard deviations and include saturated tails directly.
            span = 10 * sqrt(1 - rho)
            low = _NORMAL.cdf((-span - offset) / root)
            high = _NORMAL.cdf((span - offset) / root)
            weights[0], weights[C] = 1 - high, low
            mass = (high - low) / steps
        for i in range(steps):
            if rho > 0.99:
                z = _quantile(low + (i + 0.5) * mass)
            else:
                z = (i + 0.5) * 20 / steps - 10
                mass = exp(-z * z / 2) * 20 / steps / sqrt(2 * pi)
            q = erfc(-(offset + root * z) / scale) / 2
            for j in range(C + 1):
                weights[j] += mass * q**(C - j) * (1 - q)**j
        return tuple(weights)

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
    return tuple(w / total for w in weights)


@lru_cache(maxsize=1024)
def _moves(state: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], int, int], ...]:
    """Surviving destination, number of new misses, and labeled multiplicity."""
    moves = []
    # A column already in the final bin must win. Choose misses from the
    # original bins simultaneously so no column moves twice in one group.
    for take in product(*(range(size + 1) for size in state[:-1])):
        after = list(state)
        choices = 1
        for i, count in enumerate(take):
            after[i] -= count
            after[i + 1] += count
            choices *= comb(state[i], count)
        moves.append((tuple(after), sum(take), choices))
    return tuple(moves)


@lru_cache(maxsize=256)
def _arena_pass(G: int, C: int, allowed_misses: int, weights: tuple[float, ...]) -> float:
    """Sum the exact count-state recurrence with integrated pattern weights."""
    if allowed_misses == 0:
        return weights[0]**G
    # state[i] counts contrasts with exactly i misses so far.
    states = {(C,) + (0,) * allowed_misses: 1.0}
    for _ in range(G):
        updated = defaultdict(float)
        for state, mass in states.items():
            for dest, misses, choices in _moves(state):
                updated[dest] += mass * choices * weights[misses]
        states = updated
    return fsum(states.values())


def integrated_joint_power(
    p_win: Probability, rho: Probability, *, G: int = 8, C: int = 14,
    p_tie: Probability = 0, p_cost: Probability = 0, p_eng_pass: Probability = 1,
    p_missing_block: Probability = 0, steps: int = 1024,
    claim_mode: str = "holm", quadrature: str = "simpson",
) -> float:
    """Deterministic grid calculation for independent groups and arenas.

    Exact endpoints, otherwise Simpson or midpoint normal quadrature.
    Each arena must clear its gate on every contrast.
    """
    _check_claim_mode(claim_mode)
    _positive_count(C)
    _positive_count(steps)
    if quadrature not in ("simpson", "midpoint"):
        raise ValueError("quadrature must be 'simpson' or 'midpoint'")
    if quadrature == "simpson" and steps % 2:
        raise ValueError("Simpson integration needs an even step count")
    first, second = exact_sign_gate_thresholds(G)
    if first is None or second is None:
        raise ValueError("expected G >= 6")
    p = _net_win(p_win, p_tie, p_cost)
    r = _probability(rho)
    gate = _probability(p_eng_pass)**2 * (1 - _probability(p_missing_block))
    if float(r) in (0, 1) or p in (0, 1):
        coincident, independent = exact_extreme_sign_power(p, G, C, claim_mode=claim_mode)
        return float(gate * (coincident if float(r) == 1 else independent))

    w = _subset_probabilities(float(p), float(r), C, steps, quadrature)
    relaxed = _arena_pass(G, C, G - second, w)
    if claim_mode == "global_iut":
        joint = relaxed**2
    else:
        strict = _arena_pass(G, C, G - first, w)
        joint = strict * (2 * relaxed - strict)
    return float(gate) * min(1.0, joint)


@dataclass(frozen=True, slots=True)
class StrictSupply:
    min_classes_per_arena: int
    min_classes_both_arenas: int
    losses_allowed_per_arena: int
    native_positions_per_arena: int
    native_positions_both_arenas: int
    c1_positions_per_arena: int
    dev_releases_min_per_arena: int
    peak_dev_positions_d4: int | None
    json_requests_min: int
    json_requests_max_2page: int

    def frame_survival_probability(self, q: Probability) -> Fraction:
        """Chance one frame meets its count floor under iid slot survival."""
        slots = self.min_classes_per_arena + self.losses_allowed_per_arena
        return _binomial_tail(slots, _probability(q), self.min_classes_per_arena)


def strict_supply_accounting(
    G: int, d: int = 4, *, frame_slots: int = 32, protected: int = 12,
) -> StrictSupply:
    """Optimistic role counts at default block sizes, before matching.

    Negative slack is a shortage. The JSON budget applies to one A-1 frame.
    """
    for count in (G, d, frame_slots):
        _positive_count(count)
    if type(protected) is not int or protected < 12:
        raise ValueError("Turn 18 requires at least 12 protected classes")
    if d < 4:
        raise ValueError("each fold needs at least four development classes")
    classes = protected + G + d
    positions = 70 + 60 * G
    return StrictSupply(
        min_classes_per_arena=classes,
        min_classes_both_arenas=2 * classes,
        losses_allowed_per_arena=frame_slots - classes,
        native_positions_per_arena=positions,
        native_positions_both_arenas=2 * positions,
        c1_positions_per_arena=8 * G,
        dev_releases_min_per_arena=5 * G,
        peak_dev_positions_d4=G + 19 * ((G + 1) // 2) if d == 4 else None,
        json_requests_min=3 * frame_slots,
        json_requests_max_2page=4 * frame_slots,
    )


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
