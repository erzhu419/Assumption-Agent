"""Turn 17 offline design contracts, constrained calendars and conditional liabilities."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import ceil, isclose, isfinite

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


def packing_cost(m, *, risk_model=SESSION_RISK, device_assumption="original_allowance",
                 overhead_s_per_request=REQUEST_FLOOR_S, requests_per_pair=5, extra_wait_s_per_path=0):
    """Conditional count risk only. Three and six are additional CSV pricing cases."""
    if (type(m) is not int or m not in (1, 2, 3, 4, 6, 8)
            or risk_model not in (SESSION_RISK, PAIR_RISK) or device_assumption not in DEVICE_SECONDS
            or requests_per_pair not in (4, 5) or extra_wait_s_per_path not in (0, 1)
            or not isfinite(overhead_s_per_request) or overhead_s_per_request <= 0):
        raise ValueError("Unsupported packing scenario")
    n, d = 48 // m, DEVICE_SECONDS[device_assumption]
    f = extra_slots(n, .95 if risk_model == SESSION_RISK else .95 ** m)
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


def _eligible_b255(pilot):
    from .simulator import Pilot, _evaluator_overhead, _validate_paired_trial

    if not isinstance(pilot, Pilot):
        return False
    m, d, o = pilot.model, pilot.diagnostics, P1_B255
    contract = d.get("operating_contract", {})
    source = d.get("calibration", {})
    if not isinstance(source, dict) or not isinstance(contract, dict):
        return False
    optics, ref, probes, routine = (source.get(k) for k in ("L1", "L2", "L3", "L4"))
    if not all(isinstance(x, dict) for x in (optics, ref, probes, routine)):
        return False
    # The versioned fingerprint includes these sections in full. Even matching
    # evidence cannot override an explicit hold in any copy of the provenance.
    for section in (source, d, contract, routine):
        if (section.get("calibration_status", "qualified") != "qualified"
                or section.get("production_eligible", True) is not True
                or section.get("qualified_for_p1", True) is not True
                or section.get("l4_full_complete", True) is not True
                or section.get("l4a_status") not in (None, "passed")
                or section.get("washout_unresolved", False) is not False
                or ("reset_design" in section and section["reset_design"] in (None, "pending_review"))):
            return False
    try:
        # Declaring the horizons is insufficient. Check both public batch
        # sequences and private references against the actual paired trials.
        _validate_paired_trial(routine, contract)
        evaluator, _ = _evaluator_overhead(ref, routine, upgraded=True)
        timings = probes.get("diagnostic_seconds", probes.get("timings"))
        for name in ("one_sided", "two_sided"):
            value = timings[name]
            duration = value["median_seconds"] if isinstance(value, dict) else value
            if not (_number(duration) and 0 < duration == d["diagnostic_seconds"][name] == getattr(m, name)):
                return False
        overhead = routine.get("request_overhead_s", 0.)
        if (not _number(routine["washout_s"]) or not 0 < routine["washout_s"] == d["washout_seconds"]
                or not _number(routine["s_0"]) or not 0 < routine["s_0"] == m.s0
                or not _number(routine["gamma_star"]) or not isclose(routine["gamma_star"], m.gamma, rel_tol=1e-6)
                or not _number(overhead) or not _number(d["request_overhead_s"])
                or not 0 <= overhead == d["request_overhead_s"]
                or not _number(d["evaluator_overhead_s"]) or d["evaluator_overhead_s"] != evaluator):
            return False
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    def angle(actual, expected):
        return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0., abs_tol=1e-12)

    expected = b255_operating_contract()
    return (fingerprint({k: contract.get(k) for k in expected}) == fingerprint(expected)
            and fingerprint(source.get("operating_contract")) == fingerprint(contract)
            and source.get("protocol") == PROTOCOL_ID
            and source.get("status") == source.get("acquisition_status") == "complete"
            and source.get("wallet_reconciled") is source.get("qualified_for_p1") is True
            and source.get("l2_ready") is source.get("paired_timing_acquired") is True
            and source.get("l4_full_complete") is True
            and probes.get("calibration_status") == "qualified" and probes.get("l3_qualified") is True
            and probes.get("diagnostic_acquisition_status", "complete") == "complete"
            and probes.get("authorized_illumination") == o.illumination
            and probes.get("cheapest_primitive") == m.primitive
            and probes.get("probe_angle_deg") == d.get("probe_angle_deg") == m.probe_angle_deg
            and fingerprint(d.get("reference_coefficients")) == fingerprint(asdict(pilot.reference))
            and ref.get("qualified_reference") == d.get("qualified_reference")
            and d.get("qualified_reference") in ("ir_3_branch_aware", "vis_3_symmetric_fallback")
            and routine.get("paired_k_values") == list(HORIZONS)
            and all(section.get("paired_k_values", list(HORIZONS)) == list(HORIZONS) for section in (source, d))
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
        if any(not isclose(summary[k], exact[k], rel_tol=1e-12, abs_tol=1e-12)
               for k in fields if k in summary):
            raise ValueError("Reported rate or limit disagrees with binomial counts")
        rate = exact["rate"]
    lo, hi = summary.get("lcb95", 0.), summary.get("ucb95", 1.)
    if lo > hi or rate is not None and not lo <= rate <= hi:
        raise ValueError("Confidence limits contradict the rate")
    return rate, counts[0] if counts else None


def _power_subsets_match(row, joint_rate, joint_hits):
    """Compare events on the same trials, using exact counts before rounding rates."""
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
            # Historical evidence may supply only the joint lower bound.
            if row.get("design_version") == P1_B255.design_version:
                return False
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


def validate_gate_statistics(row, *, require_budget=False):
    """Fail closed on malformed evidence, before ranking or applying either gate."""
    try:
        if any(type(row[k]) is not int or row[k] < 1
               for k in ("N_cross", "planning_blocks", "bootstrap_draws", "replicates",
                         "deliveries_per_path", "independent_clusters") if k in row):
            return False
        if not all(type(k) is int and k > 0 for k in row["batch_sizes"]):
            return False
        if row.get("guard") is not None and not all(_number(x) and x >= 0 for x in row["guard"]):
            return False
        budget = row.get("budget", {})
        if (not isinstance(budget, dict) or (require_budget and "p95_usd_with_reserve" not in budget)
                or not all(_number(v) and v >= 0 for v in budget.values())):
            return False
        n = row.get("replicates")
        power, hits = _validate_rate(row["power"], n)
        lower = row["power"]["lcb95"]
        if not _probability(lower) or not _power_subsets_match(row, power, hits):
            return False
        for k in ("completion_rate", "full_calendar_fits_fraction", "classification_error"):
            if k in row and not _probability(row[k]):
                return False
        # Reserve exhaustion cannot contribute to the unconditional claim.
        if row.get("completion_rate", 1.) < (lower if power is None else power):
            return False
        boundary = row["boundary_type_i"]
        maximum = boundary["max_type_i"]
        if not _probability(maximum):
            return False
        for key, value in boundary.items():
            if key in ("max_type_i", "type_i_gate"):
                continue
            if key in ("mean_A_low", "mean_A_high"):
                if not _number(value):
                    return False
                continue
            rate = _validate_rate(value, n)[0] if isinstance(value, dict) else value
            if not _probability(rate) or rate > maximum:
                return False
        return True
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return False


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
    rows = []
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
                    or not contract_matches):
                return {**result, "evidence_design_mismatch": True, "reason": "evidence_design_mismatch"}
            if not validate_gate_statistics(row):
                return {**result, "reason": "Invalid statistical evidence"}
            rows.append(row)
    if len(rows) != len(stresses) or set(evidence) != set(stresses):
        return {**result, "reason": "Require all four independent stresses"}
    if (exploratory or design.pairs_per_booking == 8 or design.overhead_s_per_request < REQUEST_FLOOR_S
            or any(row.get("exploratory_only") is not False for row in rows)):
        return {**result, "reason": "Exploratory planning only"}
    result["exploratory_only"] = False
    if not all(.8 <= row.get("power", {}).get("lcb95", -1) <= 1
               and 0 <= row.get("boundary_type_i", {}).get("max_type_i", 1) <= .055 for row in rows):
        return {**result, "reason": "Did not pass both gates"}
    chosen = dict(N_cross=design.n, design_fingerprint=digest, estimand=design.estimand)
    return {**result, "qualified": True, "qualified_for_p1": True, "N_cross": design.n,
            "selected": chosen, "selected_design": chosen, "reason": "Versioned statistical gates passed"}
