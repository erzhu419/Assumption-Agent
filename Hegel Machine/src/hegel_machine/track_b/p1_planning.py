"""Turn 17 offline design contracts, constrained calendars and conditional liabilities."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import ceil, isclose, isfinite
from typing import ClassVar

import numpy as np
from scipy.stats import nbinom

from .controllers import Controller, forced_workload
from .protocol import FAULT_PRIOR, P1_B255, PROTOCOL_ID, STATES, CalibratedModel

ADAPTIVE = "adaptive_A_K"
LOCKED = "locked_D_lock_K"
HORIZONS = (1, 12)
DESCRIPTIVE_K = (4, 5, 6)
PACKING = (1, 2, 4, 8)
REQUEST_FLOOR_S = 4.48349292103012
SESSION_RISK = "5pct_session"
PAIR_RISK = "5pct_pair_whole_session_lost"
DEVICE_SECONDS = {
    "nominal_model_mean": 5.108990785302184, "slow_model_mean": 8.570150459392224,
    "compact_allowance": 12., "original_allowance": 24.,
}
# Each adaptive cell has its own opening, scored prefix and post-batch decisions.
CELLS = tuple(product(HORIZONS, ("DeferNow", "ProbeNow")))
ADAPTIVE_REQUESTS = tuple(1 + len(forced_workload(k)) + int(arm == "ProbeNow")
                          for k, arm in CELLS)


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def _number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True, slots=True)
class P1Design:
    """A complete primary-only planning contrast. One m=1 booking holds both paths."""

    estimand: str
    pairs_per_booking: int = 1
    requests_per_pair: int = 5
    safeguards: tuple[float, float] = (0., 0.)
    prefix_decision_required: bool = True
    extra_wait_s_per_path: int = 0
    device_assumption: str = "original_allowance"
    risk_model: str = SESSION_RISK
    overhead_s_per_request: float = REQUEST_FLOOR_S
    design_version: str = P1_B255.design_version

    def __post_init__(self):
        if self.design_version != P1_B255.design_version or self.estimand not in (ADAPTIVE, LOCKED):
            raise ValueError("Unknown P1 contrast or version")
        if (type(self.pairs_per_booking) is not int or self.pairs_per_booking not in PACKING
                or type(self.requests_per_pair) is not int or self.requests_per_pair not in (4, 5)
                or type(self.prefix_decision_required) is not bool
                or self.requests_per_pair == 4 and self.prefix_decision_required):
            raise ValueError("Invalid calendar or unsafe prefix compression")
        if (not isinstance(self.safeguards, tuple) or len(self.safeguards) != 2
                or not all(_number(x) and x >= 0 for x in self.safeguards)):
            raise ValueError("Freeze two finite nonnegative safeguard widths")
        if (self.device_assumption not in DEVICE_SECONDS or self.risk_model not in (SESSION_RISK, PAIR_RISK)
                or type(self.extra_wait_s_per_path) is not int or self.extra_wait_s_per_path not in (0, 1)
                or not _number(self.overhead_s_per_request) or self.overhead_s_per_request <= 0):
            raise ValueError("Invalid funding scenario")
        if self.adaptive and (self.pairs_per_booking != 1 or self.requests_per_pair != 5
                              or not self.prefix_decision_required or self.risk_model != SESSION_RISK
                              or self.extra_wait_s_per_path or self.device_assumption != "original_allowance"):
            raise ValueError("Adaptive paths each require their own session and prefix")

    @property
    def adaptive(self):
        return self.estimand == ADAPTIVE

    @property
    def n(self):
        return 24 if self.adaptive else 48

    @property
    def bookings(self):
        return 4 * self.n if self.adaptive else self.n // self.pairs_per_booking

    @property
    def contract(self):
        fresh = self.adaptive or self.pairs_per_booking == 1
        return dict(
            protocol=PROTOCOL_ID, design_version=self.design_version, estimand=self.estimand,
            optics=asdict(P1_B255), probe_angle_deg=P1_B255.probe_angle_deg,
            priors=FAULT_PRIOR, horizons=HORIZONS, n=self.n,
            release_boundary=("scored_prefix_then_full_K_then_singletons" if self.adaptive
                              else "assigned_prefix_and_intervention_then_hold_12"),
            likelihood_version="L3_pooled_burst_v1" if self.adaptive else "B255_nearest_mean_v1",
            eligibility_rule="forced_then_common_alarm" if self.adaptive else "one_assigned_only",
            controller_version="Controller_gated_quantized_v1" if self.adaptive else "fixed_alignment_v1",
            session_strategy=("fresh_per_path" if self.adaptive else
                              "fresh_per_pair" if fresh else "packed_pairs"),
            reset_strategy="conditioning_before_each_path",
            pairs_per_booking=None if self.adaptive else self.pairs_per_booking,
            requests_per_pair=None if self.adaptive else self.requests_per_pair,
            minimum_requests_per_path=ADAPTIVE_REQUESTS if self.adaptive else self.locked_requests(),
            prefix_decision_required=self.prefix_decision_required,
            abort_rules=("stop_preserve_partial", "no_retry", "watchdog_60s", "cleanup_6s",
                         "unsupported_loss_interval_0_1"),
            cost_model=dict(version="turn17_full_cap_v1", risk_model=self.risk_model,
                            overhead_s_per_request=self.overhead_s_per_request,
                            device_assumption=self.device_assumption, reserve=.15,
                            extra_wait_s_per_path=self.extra_wait_s_per_path),
            safeguards=self.safeguards,
        )

    def locked_requests(self):
        if self.adaptive:
            raise ValueError("No locked path in A(K)")
        return (2, self.requests_per_pair - 2)

    def design_fingerprint(self, calibration_fingerprint):
        return fingerprint(dict(calibration=calibration_fingerprint, **self.contract))


def planning_model(engineering):
    """Sensitivity model only. No synthetic Pilot, evaluator, washout or L4."""
    from .simulator import EngineeringPlanningImport

    if not isinstance(engineering, EngineeringPlanningImport) or engineering.production_eligible:
        raise ValueError("Expected isolated engineering inputs")
    a = P1_B255
    sa, sb = engineering.aligned_within_scales
    return CalibratedModel(
        k_ext=a.k_ext, alpha_hw=a.alpha_hw, d_match=a.imposed_deg, d_max=a.d_max,
        sigma=sa, sigma_b=sb, threshold=2.52086332694168, primitive="one_sided",
        motion=engineering.motion_s_per_deg, probe_angle_deg=a.probe_angle_deg,
        one_sided=engineering.tau_one_sided, two_sided=engineering.tau_two_sided,
        s0=engineering.s_0, service_base_seconds=engineering.s_base,
    )


class B255Controller(Controller):
    """Price only reachable commands, including all scored micro-moves."""

    def action_grid(self, task, belief=None):
        grid = super().action_grid(task, belief)
        return np.unique([P1_B255.quantize(p) for p in grid])


@dataclass(frozen=True, slots=True)
class Pair:
    state: str
    probe_first: bool


def _balanced_quartets(rng):
    """Pair every fault order with swapped A signs and complementary arm orders."""
    plus, minus, b = STATES[1:]
    layouts = list(combinations(range(4), 2))
    options = []
    for i, index in enumerate(rng.permutation(6)):
        # Exactly three of six layouts put the probe first on A+.
        a = [Pair(plus, i < 3), Pair(minus, i >= 3)]
        choices = []
        for first in (True, False):
            other = [Pair(b, first), Pair(b, not first)]
            rows = []
            for swap in (False, True):
                signed = iter(a[::-1] if swap else a)
                neutral = iter(other[::-1] if swap else other)
                rows.append(tuple(next(neutral if j in layouts[index] else signed) for j in range(4)))
            choices.append(rows)
        options.append(choices)

    # Switching pair orientations creates one Probe→Probe and one Align→Align
    # across complementary rows. Nine switches in 18 boundaries thus balance
    # all four transitions over the twelve bookings.
    def switches(rows):
        return sum(p.probe_first != q.probe_first for row, _ in rows for p, q in zip(row, row[1:]))

    balanced = [rows for rows in product(*options) if switches(rows) == 9]
    return [row for pair in balanced[rng.integers(len(balanced))] for row in pair]


def booking_calendar(design, rng):
    """Randomized tuples of complete sessions, ordered in balanced day groups.

    A uses four fresh sessions per matched block. B balances fault and
    treatment order across each day and cross-pair transitions across bookings.
    """
    plus, minus, b = STATES[1:]
    quartet = (plus, minus, b, b)
    if design.adaptive:
        # Randomized four-treatment Williams squares, one per day.
        days = []
        for _ in range(6):
            labels = rng.permutation(4)
            orders = labels[(np.arange(4)[:, None] + [0, 1, 3, 2]) % 4]
            days.extend((str(state), tuple(CELLS[i] for i in order))
                        for state, order in zip(rng.permutation(quartet), orders, strict=True))
        return tuple(days)
    m = design.pairs_per_booking
    if m == 1:
        flip = bool(rng.integers(2))
        rows = []
        for i in range(12):
            cycle = [Pair(s, (j % 2 == i % 2) != flip) for j, s in enumerate(quartet)]
            rows.extend((cycle[j],) for j in rng.permutation(4))
        return tuple(rows)
    if m == 2:
        rows = []
        flip = bool(rng.integers(2))
        # Cross pair order with both path orders. Each direction of each
        # predecessor transition appears equally often across the 24 bookings.
        for i in rng.permutation(12):
            for sign in rng.permutation((plus, minus)):
                # Opposite orientations for the two bookings on the same day.
                invert = flip != (sign == minus)
                a = Pair(str(sign), bool(i % 4 < 2) != invert)
                other = Pair(b, bool((i + 1) % 4 < 2) != invert)
                rows.append((a, other) if i % 2 else (other, a))
        return tuple(rows)
    quartets = _balanced_quartets(rng)
    plus_first = np.array([next(p.probe_first for p in row if p.state == plus) for row in quartets])
    # At m=8 pair random halves, preserving balance in each of eight periods.
    if m == 8:
        candidates = np.array(list(combinations(range(12), 6)))

        def totals(predicate):
            flags = np.array([[predicate(pair) for pair in row] for row in quartets])
            return flags[candidates].sum(axis=1)

        balanced = ((totals(lambda p: p.probe_first) == 3)
                    & (totals(lambda p: p.state == b) == 3)
                    & (abs(totals(lambda p: p.state == plus) - 1.5) < 1))
        first = rng.choice(candidates[balanced.all(axis=1)])
        seconds = np.array(list(permutations(np.setdiff1d(np.arange(12), first))))
        starts = np.array([row[0].probe_first for row in quartets])
        ends = np.array([row[-1].probe_first for row in quartets])
        # Four changes of orientation at the six joins give 11/10/10/11.
        # Oppose the A+ order across halves to balance each fault per booking.
        joins = (ends[first] != starts[seconds]).sum(axis=1)
        valid = (joins == 4) & (plus_first[first] != plus_first[seconds]).all(axis=1)
        second = rng.choice(seconds[valid])
        return tuple(quartets[first[i]] + quartets[second[i]] for i in rng.permutation(6))
    # Two m=4 bookings per day, with opposite orientations for each signed fault.
    left, right = (rng.permutation(np.flatnonzero(plus_first == flag)) for flag in (False, True))
    return tuple(quartets[i] for day in zip(left, right, strict=True) for i in rng.permutation(day))


@lru_cache(maxsize=None)
def extra_slots(n, success):
    return int(nbinom.ppf(.95, n, success))


def funded(credits):
    return ceil(100 * credits / 85)


def booking_success_probability(m, risk_model):
    """All pairs must survive a booking under the whole-booking loss law."""
    if type(m) is not int or m < 1 or risk_model not in (SESSION_RISK, PAIR_RISK):
        raise ValueError("Invalid booking size or risk model")
    return .95 if risk_model == SESSION_RISK else .95 ** m


def packing_cost(m, *, risk_model=SESSION_RISK, device_assumption="original_allowance",
                 overhead_s_per_request=REQUEST_FLOOR_S, requests_per_pair=5, extra_wait_s_per_path=0):
    """Conditional count risk only. Three and six are additional CSV pricing cases."""
    if (type(m) is not int or m not in (1, 2, 3, 4, 6, 8)
            or risk_model not in (SESSION_RISK, PAIR_RISK) or device_assumption not in DEVICE_SECONDS
            or requests_per_pair not in (4, 5) or extra_wait_s_per_path not in (0, 1)
            or not isfinite(overhead_s_per_request) or overhead_s_per_request <= 0):
        raise ValueError("Unsupported packing scenario")
    n, d = 48 // m, DEVICE_SECONDS[device_assumption]
    f = extra_slots(n, booking_success_probability(m, risk_model))
    cap = ceil(38 + m * (8 + 2 * extra_wait_s_per_path + d + requests_per_pair * overhead_s_per_request))
    credits = (n + f) * cap
    return dict(pairs_per_booking=m, bookings=n, risk_model=risk_model, extra_booking_count_p95=f,
                device_assumption=device_assumption, device_s_per_pair=d,
                overhead_s_per_request=overhead_s_per_request, requests_per_pair=requests_per_pair,
                extra_wait_s_per_path=extra_wait_s_per_path, illustrative_booking_cap=cap,
                credit_successes_only=n * cap, credit_with_extra_slots=credits,
                confirmation_funded_incl_reserve=funded(credits),
                with_400_bridge_incl_reserve=funded(credits + 400),
                topup_if_484_available=funded(credits + 400) - 484,
                with_520_bridge_incl_reserve=funded(credits + 520))


def verify_packing_csv(path):
    """Generate the entire Cartesian grid independently, including both bridge alternatives."""
    expected = product((1, 2, 3, 4, 6, 8), (SESSION_RISK, PAIR_RISK), DEVICE_SECONDS,
                       (1.6, REQUEST_FLOOR_S, 6.), (4, 5), (0, 1))
    with path.open(newline="", encoding="utf-8") as stream:
        for i, (inputs, actual) in enumerate(zip(expected, csv.DictReader(stream), strict=True), 1):
            m, risk, device, h, q, w = inputs
            row = packing_cost(m, risk_model=risk, device_assumption=device,
                               overhead_s_per_request=h, requests_per_pair=q, extra_wait_s_per_path=w)
            if actual != {key: str(v) for key, v in row.items()}:
                raise ValueError(f"Packing CSV mismatch on scenario {i}")
    return i


def fresh_path_cost(requests=ADAPTIVE_REQUESTS, blocks=24, overhead=REQUEST_FLOOR_S):
    """Review §R64 comparator. Every path here incurs a separate opening."""
    caps = [ceil(54 + overhead * q) for q in requests]
    n = blocks * len(caps)
    f = extra_slots(n, .95)
    gross = blocks * sum(caps) + f * max(caps)
    return dict(bookings=n, caps=caps, extra_booking_count_p95=f, credit_with_extra_slots=gross,
                confirmation_funded_incl_reserve=funded(gross),
                with_400_bridge_incl_reserve=funded(400 + gross),
                topup_if_484_available=funded(400 + gross) - 484,
                with_520_bridge_incl_reserve=funded(520 + gross))


def engineering_bridge():
    caps = dict(B1=90, B2=110, B3=110, B4=90)
    gross = sum(caps.values())
    return dict(authorized=False, caps=caps, gross=gross, funded_incl_reserve=funded(gross),
                wallet_reference=484, unallocated=484 - gross, cleanup_s=6, watchdog_s=60,
                B1="Conditioning, signed predecessor and sham contrasts",
                B2="Day 1 B255 reference, both modes, blank and restoration",
                B3="Day 2 B255 reference, reverse order and approach",
                B4="Complete timed locked pair, private evaluation and controller release boundary",
                stop_rule="Exact plan must fit with watchdog margin and cleanup. Stop on failure.")


def b255_operating_contract():
    o = P1_B255
    return dict(design_version=o.design_version, illumination=o.illumination, paired_k_values=list(HORIZONS),
                nominal_vis_settings=list(o.nominal_vis), reduced_vis_settings=list(o.reduced_vis),
                fixed_ir_settings=list(o.fixed_ir), frames_per_observation=o.frames_per_observation,
                discard_frames_per_change=o.discard_frames_per_change,
                settling_wait_ms=o.extra_settling_wait_ms, requested_probe_angle_deg=o.requested_probe_angle_deg,
                quantized_probe_angle_deg=o.probe_angle_deg, probe_angle_deg=o.probe_angle_deg)


@dataclass(frozen=True, slots=True)
class QualificationRecord:
    """Required B255 acquisition evidence. Statistical selection confers no execution authority."""

    VERSION: ClassVar[str] = "B255-qualification-v2"
    qualified_reference: str
    washout_s: float
    paired_wall_s: float
    s_0: float
    gamma_star: float
    request_overhead_s: float
    evaluator_overhead_s: float
    l4a_status: str | None
    paired_arm_wall_s: tuple[float, float]
    diagnostic_passes_planned: int | None
    diagnostic_passes_acquired: int | None
    untested_washouts_s: tuple[float, ...]
    simultaneous_ir: bool
    provisional_l3_reference: bool = False
    entry_check_passed: bool = True
    protocol: str = PROTOCOL_ID
    status: str = "complete"
    acquisition_status: str = "complete"
    wallet_reconciled: bool = True
    calibration_status: str = "qualified"
    production_eligible: bool = True
    qualified_for_p1: bool = True
    reference_qualification_status: str = "qualified"
    reference_population_qualified: bool = True
    paired_k_execution_authorized: bool = True
    l2_ready: bool = True
    clipped: bool = False
    low_clipped: bool = False
    high_clipped: bool = False
    operational_low_clipped: bool = False
    operational_vis_low_clipped: bool = False
    l3_qualified: bool = True
    diagnostic_acquisition_status: str = "complete"
    diagnostics_acquired: bool = True
    diagnostic_row_support_verified: bool = True
    b255_entry_passed: bool = True
    remedy_reference_consistent: bool = True
    remedy_ordering_robust: bool = True
    remedy_ordering_status: str = "robust"
    authorized_illumination: str = P1_B255.illumination
    paired_k_values: tuple[int, int] = HORIZONS
    paired_timing_acquired: bool = True
    l4_full_complete: bool = True
    reset_design: str = "within_session"
    reset_qualified: bool = True
    washout_unresolved: bool = False
    interruption: None = None

    @classmethod
    def validate(cls, pilot) -> QualificationRecord:
        from .simulator import _evaluator_overhead, _validate_paired_trial

        m, d = pilot.model, pilot.diagnostics
        source, contract = d["calibration"], d["operating_contract"]
        ref, probes, routine = source["L2"], source["L3"], source["L4"]
        if any(key in d and fingerprint(source[key]) != fingerprint(d[key])
               for key in ("operating_contract", "L2", "L3", "L4")):
            raise ValueError("Conflicting copies of the acquisition record")
        # Require affirmative evidence at the owning source, then check all
        # redundant fields, including holds added after importing the pilot.
        required = (
            (source, ("protocol", "status", "acquisition_status", "wallet_reconciled",
                      "calibration_status", "production_eligible", "qualified_for_p1", "l2_ready",
                      "paired_k_execution_authorized", "paired_timing_acquired", "l4_full_complete",
                      "reset_design", "washout_unresolved")),
            (d, ("qualified_reference", "washout_seconds", "request_overhead_s", "evaluator_overhead_s",
                 "evaluator_overhead_source", "diagnostic_seconds", "probe_angle_deg")),
            (contract, (*b255_operating_contract(), "reference_qualification_status",
                        "paired_k_execution_authorized")),
            (ref, ("qualified_reference", "l2_ready", "authorized_illumination")),
            (probes, ("l3_qualified", "calibration_status", "authorized_illumination",
                      "diagnostic_acquisition_status", "probe_angle_deg", "cheapest_primitive")),
            (routine, ("l4_full_complete", "paired_timing_acquired", "paired_k_values",
                       "paired_trial", "paired_wall_s", "reset_design", "washout_s")),
        )
        if any(not isinstance(section, dict) or not set(keys).issubset(section)
               for section, keys in required):
            raise ValueError("Incomplete qualification record")
        if (ref["qualified_reference"] not in ("ir_3_branch_aware", "vis_3_symmetric_fallback")
                or source.get("l4a_status") not in (None, "passed")):
            raise ValueError("Missing qualified evaluator or failed L4A")
        if (ref["qualified_reference"] == "vis_3_symmetric_fallback"
                and ref.get("fallback_validated") is not True):
            raise ValueError("Missing independent symmetric VIS validation")
        # Check paired public batch sequences and actual reference counts.
        _validate_paired_trial(routine, contract)
        evaluator, method = _evaluator_overhead(ref, routine, upgraded=True)
        # Each horizon is a separate, sequentially timed arm. Integer keys
        # become strings on round trip through the acquisition JSON.
        arms = {int(k): arm["wall_s"] for k, arm in routine["paired_trial"].items()}
        durations = tuple(arms[k] for k in HORIZONS)
        if (not all(_number(t) and t > 0 for t in durations)
                or sum(durations) > routine["paired_wall_s"]):
            raise ValueError("Invalid paired arm durations")
        passes = probes.get("diagnostic_passes_planned")
        acquired = probes.get("diagnostic_passes_acquired")
        if "diagnostic_passes_planned" in probes or "diagnostic_passes_acquired" in probes:
            if type(passes) is not int or type(acquired) is not int or passes < 1 or passes != acquired:
                raise ValueError("Incomplete L3 diagnostic passes")
        untested = next((s["untested_washouts_s"] for s, _ in required if "untested_washouts_s" in s), [])
        if (not isinstance(untested, (list, tuple)) or not all(_number(t) and t >= 0 for t in untested)
                or routine["washout_s"] in untested):
            raise ValueError("Invalid or untested washout")
        record = cls(ref["qualified_reference"], routine["washout_s"], routine["paired_wall_s"],
                     routine["s_0"], routine["gamma_star"], routine.get("request_overhead_s", 0.),
                     evaluator, source.get("l4a_status"), durations, passes, acquired, tuple(untested),
                     ref["qualified_reference"] == "ir_3_branch_aware")
        if (not all(_number(v) and v > 0 for v in (record.washout_s, record.s_0, record.gamma_star, m.s0))
                or record.s_0 != m.s0 or not isclose(record.gamma_star, m.gamma, rel_tol=1e-6)
                or not _number(record.request_overhead_s) or record.request_overhead_s < 0):
            raise ValueError("Invalid physical timing")
        if "carryover" in routine:
            # Earlier candidates may fail. The selected one must meet the
            # original L4 criterion (EPSILON_L / 4) for every history.
            history = routine["carryover"]
            seconds = int(record.washout_s)
            if not isinstance(history, dict) or seconds != record.washout_s:
                raise ValueError("Invalid L4 carryover history")
            selected = [v for k, v in history.items() if type(k) in (int, str) and str(k) == str(seconds)]
            challenges = {"hot", "probe_-1", "probe_1", "motion_-1", "motion_1"}
            if (len(selected) != 1 or not isinstance(selected[0], dict) or selected[0].keys() != challenges
                    or not all(_number(bias) and abs(bias) < 0.010 for bias in selected[0].values())):
                raise ValueError("Incomplete or failed carryover at selected washout")
        expected = dict(b255_operating_contract(), **asdict(record),
                        qualification_version=cls.VERSION, washout_seconds=record.washout_s,
                        evaluator_overhead_s_per_delivery=evaluator,
                        evaluator_overhead_source=method, paired_trial=routine["paired_trial"],
                        reference_source=record.qualified_reference, reference_strategy=record.qualified_reference,
                        provisional_reference=False, unsupported_reference_extrapolation=False,
                        l3_b255_calibration_status="qualified", paired_feedback_pricing_available=True,
                        cheapest_primitive=m.primitive)
        if not {"timings", "diagnostic_seconds"} & probes.keys():
            raise ValueError("Missing L3 timings")
        scopes = {section["l4_scope"] for section, _ in required if "l4_scope" in section}
        if len(scopes) > 1 or any(not isinstance(s, str) or not s or s.startswith("L4A") for s in scopes):
            raise ValueError("Conflicting or partial L4 scope")
        if ref.get("high_clipped_channels", []) != []:
            raise ValueError("Clipped evaluator channels")
        record._check_l3_details(probes)
        deliveries = sum(len(arm["private_reference"]) for arm in routine["paired_trial"].values())
        for section, _ in required:
            for key in expected.keys() & section.keys():
                actual, wanted = section[key], expected[key]
                # JSON distinguishes booleans from counts even inside lists.
                if type(wanted) is float:
                    if not _number(actual) or actual != wanted:
                        raise ValueError(f"Conflicting {key}")
                elif fingerprint(actual) != fingerprint(wanted):
                    raise ValueError(f"Conflicting {key}")
            timing = section.get("evaluator_timing", {})
            if (not isinstance(timing, dict)
                    or timing.get("reference", record.qualified_reference) != record.qualified_reference
                    or timing.get("simultaneous_ir", record.simultaneous_ir) is not record.simultaneous_ir
                    or not _number(timing.get("compute_s", 0)) or timing.get("compute_s", 0) < 0):
                raise ValueError("Invalid evaluator timing")
            if "device_s" in timing:
                seconds = timing["device_s"]
                if (not _number(seconds) or seconds < 0
                        or not isclose(seconds, deliveries * evaluator, rel_tol=1e-12, abs_tol=0.)):
                    raise ValueError("Conflicting evaluator timing")
            for key in ("timings", "diagnostic_seconds"):
                if key not in section or (key == "timings" and section is not probes):
                    continue
                for name in ("one_sided", "two_sided"):
                    value = section[key][name]
                    seconds = value["median_seconds"] if section is probes and isinstance(value, dict) else value
                    if not _number(seconds) or not 0 < seconds == getattr(m, name):
                        raise ValueError("Conflicting L3 diagnostic timings")
        return record

    def _check_l3_details(self, probes):
        """Do not let a positive summary override explicit failed component checks."""
        for key in ("entry_check", "b255_entry_check"):
            entry = probes.get(key, {})
            checks = entry.get("gate_checks", {})
            if (entry.get("passed", True) is not True or entry.get("failed_checks", []) != []
                    or not all(value is True for value in checks.values())):
                raise ValueError("Conflicting B255 entry evidence")
        audit = probes.get("remedy_reference_consistency", {})
        flags = ("consistent", "nominal_passed", "b_to_sham_passed", "nominal_keys_complete_unique",
                 "b_to_sham_keys_complete_unique", "nominal_commands_matched", "b_to_sham_commands_matched")
        if (any(audit.get(k, True) is not True for k in flags)
                or audit.get("reference_source", self.qualified_reference) != self.qualified_reference
                or audit.get("missing_b_to_sham_pairs", []) != [] or audit.get("duplicate_sham_keys", []) != []
                or probes.get("crossed_remedy_censoring", {}).get("within_epsilon_L", True) is not True):
            raise ValueError("Conflicting L3 remedy evidence")


def _check_versioned_qualification(pilot) -> QualificationRecord | None:
    from .simulator import Pilot

    if not isinstance(pilot, Pilot):
        return None
    try:
        return QualificationRecord.validate(pilot)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def _eligible_b255(pilot):
    try:
        return _check_versioned_qualification(pilot) is not None and _matches_optics(pilot)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        return False


def _matches_optics(pilot):
    m, d, o = pilot.model, pilot.diagnostics, P1_B255
    optics = d["calibration"]["L1"]

    def angle(actual, expected):
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0., abs_tol=1e-12)

    return (fingerprint(d.get("reference_coefficients")) == fingerprint(asdict(pilot.reference))
            and optics.get("k") == m.k_ext and optics.get("alpha_hw") == m.alpha_hw
            and angle(optics.get("imposed_deg"), m.d_match)
            and angle(d.get("imposed_deg"), m.d_match)
            and angle(optics.get("command_bound_deg"), o.command_bound_deg)
            and optics.get("pol_1_center_deg") == o.center_deg
            and optics.get("d_match_deg") == o.continuous_d_match_deg
            and type(d.get("frames_per_observation")) is int and d["frames_per_observation"] == 1
            and type(d.get("discard_frames_per_change")) is int and d["discard_frames_per_change"] == 0
            and d.get("pol_1_center_deg") == o.center_deg
            and d.get("d_match_continuous_deg") == o.continuous_d_match_deg
            and angle(d.get("command_bound_deg"), o.command_bound_deg)
            and m.probe_angle_deg == o.probe_angle_deg and m.primitive == "one_sided"
            and m.alpha_hw == o.alpha_hw and m.k_ext == o.k_ext
            and angle(m.d_match, o.imposed_deg) and angle(m.d_max, o.d_max))


def _probability(value):
    return _number(value) and 0 <= value <= 1


def _validate_rate(summary, replicates=None):
    """Return the checked rate and exact success count when available."""
    from .power_sim import binomial_summary

    if not isinstance(summary, dict):
        raise ValueError("Missing rate summary")
    fields = ("rate", "lcb95", "ucb95")
    for key in fields:
        if key in summary and not _probability(summary[key]):
            raise ValueError("Invalid probability")
    counts = [summary[k] for k in ("hits", "successes", "rejections") if k in summary]
    rate = summary.get("rate")
    if counts or "replicates" in summary:
        n = summary.get("replicates", replicates)
        if (type(n) is not int or n < 1 or not counts
                or replicates is not None and n != replicates
                or any(type(c) is not int or c != counts[0] or not 0 <= c <= n for c in counts)):
            raise ValueError("Inconsistent binomial counts")
        exact = binomial_summary(counts[0], n)
        if any(not _probability(exact[k])
               or k in summary and not isclose(summary[k], exact[k], rel_tol=1e-12, abs_tol=1e-12)
               for k in fields):
            raise ValueError("Reported rate or limit disagrees with binomial counts")
        rate = exact["rate"]
    lo, hi = summary.get("lcb95", 0.), summary.get("ucb95", 1.)
    if lo > hi or rate is not None and not lo <= rate <= hi:
        raise ValueError("Confidence limits contradict the rate")
    return rate, counts[0] if counts else None


def _legacy_power_subsets_match(row, joint_rate, joint_hits):
    """Preserve historical 35/45-degree comparisons, including summaries without counts."""
    adjusted = ("admission_adjusted_power", "adjusted_power")
    supersets = ("negative_K1", f"positive_K{row['batch_sizes'][-1]}",
                 "conditional_full_data_power", "full_data_power")
    row_n = row.get("replicates")
    common_n = row["power"].get("replicates", row_n)
    for key in adjusted + supersets:
        if key not in row:
            continue
        rate, hits = _validate_rate(row[key], row_n)
        if rate is None:
            return False
        if hits is not None:
            n = row[key].get("replicates", row_n)
            if common_n is not None and common_n != n:
                return False
            common_n = n
        if joint_rate is None:
            continue
        # Adjusted successes are a subset of joint successes, which are a
        # subset of each endpoint and of full-data successes.
        if key in adjusted:
            lower_hits, upper_hits = hits, joint_hits
            lower_rate, upper_rate = rate, joint_rate
        else:
            lower_hits, upper_hits = joint_hits, hits
            lower_rate, upper_rate = joint_rate, rate
        if lower_hits is not None and upper_hits is not None and lower_hits > upper_hits:
            return False
        if lower_rate > upper_rate + 1e-12:
            return False
    return True


NULL_CELLS = ("low_zero", "high_zero", "corner", "marginal_low", "marginal_high")
MAX_PRODUCTION_REPLICATES = 10**9
ADMISSION_RULE = "full_calendar_within_frozen_caps_and_each_request_lt_54s_v1"


def _trial_count(row, n, count_key, rate_key):
    """Resolve a common-denominator event without rounding fractional or ambiguous hits."""
    if count_key in row:
        count = row[count_key]
        if type(count) is not int or not 0 <= count <= n:
            raise ValueError("Invalid trial count")
    else:
        rate = row[rate_key]
        if not _probability(rate):
            raise ValueError("Invalid trial rate")
        count = round(n * rate)
        if (not 0 <= count <= n or count > 0 and (count - 1) / n == rate
                or count < n and (count + 1) / n == rate):
            raise ValueError("Ambiguous trial rate requires integer count")
    if rate_key in row and (not _probability(row[rate_key]) or row[rate_key] != count / n):
        raise ValueError("Rate does not encode the exact trial count")
    return count


def _event_hits(data, n, *aliases):
    """Simulator 'hits' and explicit 'successes' are counts on the same trials."""
    counts = set()
    for key in aliases:
        if key in data:
            summary = data[key]
            _, hits = _validate_rate(summary, n)
            if (hits is None or "replicates" not in summary
                    or summary.keys() - {"replicates", "hits", "successes", "rejections", "rate", "lcb95", "ucb95"}):
                raise ValueError("Missing exact binomial evidence")
            if "rate" in summary and summary["rate"] != hits / n:
                raise ValueError("Event rate disagrees with exact count")
            counts.add(hits)
    if len(counts) != 1:
        raise ValueError("Missing event or conflicting aliases")
    return counts.pop()


def _intersection(joint, left, right, n):
    if not max(0, left + right - n) <= joint <= min(left, right):
        raise ValueError("Impossible event intersection")


def _production_statistics(row):
    """Reconstruct joint completion and admission events before applying either gate."""
    from .power_sim import versioned_binomial_gates

    n = row["replicates"]
    # Refuse inputs outside the numerical contract before any quantile evaluation.
    if type(n) is not int or not 1 <= n <= MAX_PRODUCTION_REPLICATES:
        raise ValueError("Replicates outside supported binomial range")
    completed = _trial_count(row, n, "completed_trials", "completion_rate")
    admitted = _trial_count(row, n, "admitted_calendars", "full_calendar_fits_fraction")
    joint = _event_hits(row, n, "power")
    adjusted = _event_hits(row, n, "admission_adjusted_power", "adjusted_power")
    _intersection(adjusted, joint, admitted, n)
    if joint > completed:
        raise ValueError("Incomplete trials contributed to joint power")
    full = None
    if "conditional_full_data_power" in row or "full_data_power" in row:
        full = _event_hits(row, n, "conditional_full_data_power", "full_data_power")
        _intersection(joint, full, completed, n)
    low_key, high_key = "negative_K1", f"positive_K{row['batch_sizes'][-1]}"
    if full is None or low_key in row or high_key in row or "endpoint_basis" in row:
        low, high = _event_hits(row, n, low_key), _event_hits(row, n, high_key)
        basis = row.get("endpoint_basis", "raw")
        if basis == "completed":
            if max(low, high) > completed:
                raise ValueError("Completed endpoint count exceeds completions")
            _intersection(joint, low, high, completed)
        elif basis == "raw":
            if full is not None:
                _intersection(full, low, high, n)
            if full is None or completed == n:
                _intersection(joint, low, high, n)
        else:
            raise ValueError("Unknown endpoint universe")
    boundary = row["boundary_type_i"]
    maximum = boundary["max_type_i"]
    worst_hits = max(_event_hits(boundary, n, key) for key in NULL_CELLS)
    worst = worst_hits / n
    if (boundary.keys() - {*NULL_CELLS, "max_type_i", "type_i_gate"}
            or not _probability(maximum) or abs(maximum - worst) > 1e-12):
        raise ValueError("Inconsistent five-cell maximum")
    lower, size_passed = versioned_binomial_gates(joint, worst_hits, n)
    if (row.get("power_gate", lower >= .80) is not (lower >= .80)
            or row.get("size_gate", size_passed) is not size_passed
            or boundary.get("type_i_gate", size_passed) is not size_passed):
        raise ValueError("Reported gate differs from recomputed gate")
    return lower, size_passed


def _gate_statistics(row, *, require_budget=False):
    """Return validated power lower bound and size decision, or None for inconsistent evidence."""
    try:
        if any(type(row[k]) is not int or row[k] < 1
               for k in ("N_cross", "planning_blocks", "bootstrap_draws", "replicates",
                         "deliveries_per_path", "independent_clusters") if k in row):
            return None
        if not all(type(k) is int and k > 0 for k in row["batch_sizes"]):
            return None
        if row.get("guard") is not None and not all(_number(x) and x >= 0 for x in row["guard"]):
            return None
        if "classification_error" in row and not _probability(row["classification_error"]):
            return None
        if row.get("design_version") == P1_B255.design_version:
            return _production_statistics(row)
        budget = row.get("budget", {})
        if (not isinstance(budget, dict) or (require_budget and "p95_usd_with_reserve" not in budget)
                or not all(_number(v) and v >= 0 for v in budget.values())):
            return None
        n = row.get("replicates")
        power, hits = _validate_rate(row["power"], n)
        lower = row["power"]["lcb95"]
        if not _probability(lower) or not _legacy_power_subsets_match(row, power, hits):
            return None
        for k in ("completion_rate", "full_calendar_fits_fraction"):
            if k in row and not _probability(row[k]):
                return None
        # Reserve exhaustion cannot contribute to the unconditional claim.
        if row.get("completion_rate", 1.) < (lower if power is None else power):
            return None
        boundary = row["boundary_type_i"]
        maximum = boundary["max_type_i"]
        if not _probability(maximum):
            return None
        for key, value in boundary.items():
            if key in ("max_type_i", "type_i_gate"):
                continue
            if key in ("mean_A_low", "mean_A_high"):
                if not _number(value):
                    return None
                continue
            rate = _validate_rate(value, n)[0] if isinstance(value, dict) else value
            if not _probability(rate) or rate > maximum:
                return None
        return lower, maximum <= .055
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def validate_gate_statistics(row, *, require_budget=False):
    """Fail closed on malformed evidence, before ranking or applying either gate."""
    return _gate_statistics(row, require_budget=require_budget) is not None


def _independent_manifests(rows):
    """Bind disjoint training and validation stream IDs to one frozen analysis."""
    try:
        training = rows[0]["training_manifest"]
        if (not isinstance(training, list) or not training
                or not all(isinstance(key, str) and key.strip() for key in training)
                or len(set(training)) != len(training)):
            return False
        seen = set(training)
        for row in rows:
            manifest = row["validation_manifest"]
            if (row["training_manifest"] != training or manifest["admission_rule"] != ADMISSION_RULE
                    or manifest["design_fingerprint"] != row["design_fingerprint"]
                    or manifest["stress"] != row["stress"]
                    or manifest["null_method"] != "regenerated"):
                return False
            nulls = manifest["null_streams"]
            if not isinstance(nulls, dict) or set(nulls) != set(NULL_CELLS):
                return False
            for key in (manifest["power_stream"], *nulls.values()):
                if not isinstance(key, str) or not key.strip() or key in seen:
                    return False
                seen.add(key)
        return True
    except (KeyError, IndexError, TypeError):
        return False


def _funding_matches(row, design):
    """Reprice optional funding evidence from the exact law in the frozen contract."""
    price = (fresh_path_cost(blocks=design.n, overhead=design.overhead_s_per_request) if design.adaptive
             else packing_cost(design.pairs_per_booking, risk_model=design.risk_model,
                               device_assumption=design.device_assumption,
                               overhead_s_per_request=design.overhead_s_per_request,
                               requests_per_pair=design.requests_per_pair,
                               extra_wait_s_per_path=design.extra_wait_s_per_path))
    success = booking_success_probability(design.pairs_per_booking, design.risk_model)
    expected = price | design.contract["cost_model"] | {"admission_rule": ADMISSION_RULE}
    for key in (None, "missing", "validation_manifest", "cost", "cost_model", "budget"):
        section = row if key is None else row.get(key, {})
        if not isinstance(section, dict):
            return False
        if key in ("cost", "cost_model", "budget") and key in row:
            if not section or section.keys() - expected.keys() - {"model_completion_probability"}:
                return False
        for field in section.keys() & expected.keys():
            actual, wanted = section[field], expected[field]
            if type(wanted) is float:
                if not _number(actual) or actual != wanted:
                    return False
            elif type(actual) is not type(wanted) or actual != wanted:
                return False
        if "model_completion_probability" in section:
            probability = section["model_completion_probability"]
            completion = float(nbinom.cdf(price["extra_booking_count_p95"], design.bookings, success))
            if not _probability(probability) or abs(probability - completion) > 1e-12:
                return False
    return True


def select_versioned_design(pilot, design, evidence, calibration, stresses, exploratory):
    """Check one frozen prospective design. Never pool or rank different estimands."""
    result = dict(qualified=False, qualified_for_p1=False, selected=None, selected_design=None,
                  N_cross=None, calibration_fingerprint=calibration, evidence_calibration_mismatch=False,
                  evidence_design_mismatch=False, exploratory_only=True)
    if not isinstance(design, P1Design) or not _eligible_b255(pilot):
        return {**result, "reason": "Explicit versioned design and eligible B255 calibration required"}
    digest = design.design_fingerprint(calibration)
    result.update(design_fingerprint=digest, design_version=design.design_version,
                  estimand=design.estimand, probe_angle_deg=P1_B255.probe_angle_deg,
                  batch_sizes=list(HORIZONS), execution_mode=design.contract["session_strategy"])
    if not isinstance(evidence, dict) or not evidence:
        return {**result, "reason": "Independent versioned evidence required"}
    rows, gates = [], []
    for stress, group in evidence.items():
        if not isinstance(group, dict):
            return {**result, "reason": "Invalid versioned evidence"}
        for key, row in group.items():
            if not isinstance(row, dict):
                return {**result, "reason": "Invalid versioned evidence"}
            if row.get("calibration_fingerprint") != calibration:
                return {**result, "evidence_calibration_mismatch": True, "reason": "evidence_calibration_mismatch"}
            try:
                contract_matches = fingerprint(row.get("design_contract")) == fingerprint(design.contract)
            except (TypeError, ValueError):
                contract_matches = False
            if (row.get("design_fingerprint") != digest or row.get("stress") != stress
                    or key != str(design.n) or row.get("N_cross") != design.n
                    or row.get("guard") != list(design.safeguards)
                    or any(row.get(k) != result[k] for k in ("design_version", "estimand", "probe_angle_deg",
                                                            "batch_sizes", "execution_mode"))
                    or not contract_matches or not _funding_matches(row, design)):
                return {**result, "evidence_design_mismatch": True, "reason": "evidence_design_mismatch"}
            statistics = _gate_statistics(row)
            if statistics is None:
                return {**result, "reason": "Invalid statistical evidence"}
            gates.append(statistics)
            rows.append(row)
    if len(rows) != len(stresses) or set(evidence) != set(stresses):
        return {**result, "reason": "Require all four independent stresses"}
    if (exploratory or design.pairs_per_booking == 8 or design.overhead_s_per_request < REQUEST_FLOOR_S
            or any(row.get("exploratory_only") is not False for row in rows)):
        return {**result, "reason": "Exploratory planning only"}
    if not _independent_manifests(rows):
        return {**result, "reason": "Require disjoint training and regenerated validation streams"}
    result["exploratory_only"] = False
    if not all(.8 <= lower <= 1 and size_passed for lower, size_passed in gates):
        return {**result, "reason": "Did not pass both gates"}
    chosen = dict(N_cross=design.n, design_fingerprint=digest, estimand=design.estimand)
    return {**result, "qualified": True, "qualified_for_p1": True, "N_cross": design.n,
            "selected": chosen, "selected_design": chosen, "reason": "Versioned statistical gates passed"}
