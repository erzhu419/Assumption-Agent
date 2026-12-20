"""Turn 17 offline design contracts, constrained calendars and conditional liabilities."""

from __future__ import annotations

from collections import defaultdict, deque
import csv
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import ceil, gcd, isclose, isfinite, sqrt
from statistics import mean, median, stdev
from typing import ClassVar

import numpy as np
from scipy.stats import nbinom, t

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


# Mirror remote_pilot.EPSILON_L without loading the acquisition SDK for selection.
_EPSILON_L = Decimal("0.040")
_BIAS_LIMIT = _EPSILON_L / 4


def _measurement(value):
    """Keep strict acquisition comparisons in the decimal units recorded in JSON."""
    if not _number(value):
        raise ValueError("Expected a finite physical measurement")
    return Decimal(str(value))


def _error_magnitude(value, *, signed=False, limit=_EPSILON_L):
    measured = _measurement(value)
    magnitude = abs(measured) if signed else measured
    if not 0 <= magnitude < limit:
        raise ValueError("Acquisition error outside qualification limits")
    return magnitude


def _check_held_out(checks, first_row_limit, observation, bias, switch):
    """The archive stores individual approaches. Acquisition averages within each cell."""
    cells = defaultdict(list)
    for check in checks:
        maximum = _error_magnitude(check.get("max_error"))
        first = _measurement(check.get("first_obs_error"))
        transient = _measurement(check.get("switch_transient"))
        if check.get("supported", True) is not True or not abs(first) <= maximum <= observation:
            raise ValueError("Invalid held-out L2 check")
        errors = check.get("first_row_errors", [])
        if not isinstance(errors, list) or any(_error_magnitude(v, signed=True) > first_row_limit for v in errors):
            raise ValueError("Invalid held-out L2 first row")
        cells[check["level"], check["angle"], check["mode"]].append((first, transient))
    for group in cells.values():
        first_errors, transients = zip(*group, strict=True)
        for values, bound in ((first_errors, bias), (transients, switch)):
            total = abs(sum(values))
            if total >= len(group) * _BIAS_LIMIT or total > len(group) * bound:
                raise ValueError("Held-out L2 cell exceeds conditional limits")


def _check_cycle_bounds(rows, reported):
    """Mirror remote_pilot._mean_bound on each mode with supplied cycle biases."""
    if not any("bias" in row for row in rows):
        return
    modes = defaultdict(list)
    for row in rows:
        bias = _measurement(row.get("bias"))
        if (row.get("mode") not in ("A", "B") or abs(bias) > _measurement(row.get("max_error"))
                or row.get("first_obs_error", row["bias"]) != row["bias"]):
            raise ValueError("Inconsistent cycle bias")
        modes[row["mode"]].append(row["bias"])
    for mode, values in modes.items():
        n = len(values)
        if n < 2:
            raise ValueError("Insufficient cycles to estimate mode bias")
        upper = float(abs(mean(values)) + t.ppf(.975, n - 1) * stdev(values) / sqrt(n))
        if (_measurement(upper) >= _BIAS_LIMIT
                or reported and (mode not in reported or upper > reported[mode])):
            raise ValueError("L2 cycle bias exceeds qualification or reported bound")


def _check_ir_measurements(ref):
    floor = ref.get("near_extinction_floor_rows", {})
    if not isinstance(floor, dict):
        raise ValueError("Invalid reference floor evidence")
    errors = {k: _error_magnitude(ref[k]) for k in ("max_prediction_error", "max_observation_error",
                                                   "max_first_obs_error", "max_first_row_error") if k in ref}
    prediction = errors.get("max_prediction_error", _EPSILON_L)
    if (prediction < _error_magnitude(floor.get("max_error_bound", 0))
            or any(v > prediction for v in errors.values())):
        raise ValueError("Invalid L2 prediction bound")
    # Both fields are assigned from the same maximum in the acquisition routine.
    observation = errors.get("max_observation_error", errors.get("max_first_obs_error", prediction))
    if errors.get("max_first_obs_error", observation) != observation:
        raise ValueError("Conflicting L2 observation maxima")
    biases = {k: _error_magnitude(ref[k], signed=True, limit=_BIAS_LIMIT)
              for k in ("max_conditional_bias", "max_first_obs_conditional_bias", "max_switch_transient") if k in ref}
    bias = min(biases.get("max_conditional_bias", _BIAS_LIMIT),
               biases.get("max_first_obs_conditional_bias", _BIAS_LIMIT))
    switch = biases.get("max_switch_transient", _BIAS_LIMIT)
    if "cycle_bias_upper95" in ref:
        bounds = ref["cycle_bias_upper95"]
        if not isinstance(bounds, dict) or not bounds:
            raise ValueError("Invalid L2 cycle bias bounds")
        for value in bounds.values():
            _error_magnitude(value, limit=_BIAS_LIMIT)

    # Enforce each reported maximum on every supplied component, even for a
    # partial set of cells. A missing summary never waives the physical limit.
    for key in ("conditional_bias", "checks", "held_out"):
        if key not in ref:
            continue
        rows = ref[key]
        if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid L2 {key}")
        if key in ("checks", "held_out"):
            _check_cycle_bounds(rows, ref.get("cycle_bias_upper95"))
        if key == "held_out":
            _check_held_out(rows, errors.get("max_first_row_error", prediction), observation, bias, switch)
            continue
        for row in rows:
            if key == "checks":
                if row.get("supported", True) is not True or "switch_transient" not in row:
                    raise ValueError("Unsupported or incomplete L2 check")
                error = _error_magnitude(row.get("max_error"))
            else:
                for field in ("first_obs_bias", "bias"):
                    if field in row and _error_magnitude(row[field], signed=True, limit=_BIAS_LIMIT) > bias:
                        raise ValueError("L2 cell exceeds conditional bias summary")
                error = _error_magnitude(row.get("max_first_obs_error", 0))
            transient = _error_magnitude(row.get("switch_transient", 0), signed=True, limit=_BIAS_LIMIT)
            if error > observation or transient > switch:
                raise ValueError("L2 measurement exceeds reported maximum")


def _check_recipe_scope(contract):
    from .dc_screen import DC_RECIPES

    recipe = contract.get("recipe_promotion_contract", {})
    if not isinstance(recipe, dict) or recipe.get("live_authorized", True) is not True:
        raise ValueError("Invalid recipe promotion contract")
    # Only explicit current assertions confer scope. Historical candidates,
    # parent recipes and the promotion's list of recipes can include G255.
    fields = ("authorized_illumination", "illumination", "active_illumination", "scope_illumination")

    def illumination(scope):
        if isinstance(scope, dict):
            return [scope[k] for k in fields if k in scope]
        return [scope]

    active = [contract, recipe]
    if isinstance(recipe.get("candidate"), dict):
        active.append(recipe["candidate"])
    parents = []
    queue = deque([contract])
    seen_ids = set()
    while queue:
        section = queue.popleft()
        if id(section) in seen_ids:
            continue
        seen_ids.add(id(section))
        # Search through wrappers without treating historical recipe fields
        # as active claims. Every certificate contributes its own active scope.
        children = section.values() if isinstance(section, dict) else section
        queue.extend(v for v in children if isinstance(v, (dict, list, tuple)))
        if not isinstance(section, dict):
            continue
        for key in ("parent_certificate", "scope_certificate"):
            if key not in section:
                continue
            cert = section[key]
            if not isinstance(cert, dict):
                raise ValueError("Invalid illumination certificate")
            scope = cert.get("scope", cert)
            if not illumination(scope):
                raise ValueError("Missing certificate scope")
            claims = (cert, scope) if "scope" in cert else (cert,)
            for claim in claims:
                active.append(claim)
                if isinstance(claim, dict) and "parent" in claim:
                    parents.extend(illumination(claim["parent"]) or [None])
    if any(color != P1_B255.illumination for s in active for color in illumination(s)):
        raise ValueError("Conflicting active illumination")
    parents.extend(s["parent_illumination"] for s in active if isinstance(s, dict) and "parent_illumination" in s)
    if parents:
        for key in ("parent_recipe", "historical_parent", "historical_dc_rgb_v1_candidate"):
            if recipe.get(key) is not None:
                parents.extend(illumination(recipe[key]))
    if any(not isinstance(p, str) or p not in DC_RECIPES or p != parents[0] for p in parents):
        raise ValueError("Conflicting parent illumination")


def _check_remedy_trials(probes):
    trials = probes["trials"]
    if not isinstance(trials, list) or not trials or not all(isinstance(row, dict) for row in trials):
        raise ValueError("Invalid L3 trials")
    envelope = _measurement(probes.get("remedy_error_envelope", 0))
    margins = []
    for row in trials:
        margin = _measurement(row.get("wrong_minus_correct"))
        if margin <= envelope:
            raise ValueError("L3 trial does not separate remedies")
        margins.append(margin)
        if "remedy_losses" not in row:
            continue
        losses = row["remedy_losses"]
        correct = "B" if row.get("state") == "sham" else row.get("state")
        if (not isinstance(losses, dict) or losses.keys() != {"B", "A+", "A-"}
                or correct not in losses or any(_measurement(v) < 0 for v in losses.values())):
            raise ValueError("Invalid L3 remedy losses")
        wrong = min(v for action, v in losses.items() if action != correct)
        exact = _measurement(wrong) - _measurement(losses[correct])
        # Check the physical threshold before comparing with the recorded float subtraction.
        if exact <= envelope or row["wrong_minus_correct"] not in (wrong - losses[correct], float(exact)):
            raise ValueError("Inconsistent L3 remedy margin")
    if "remedy_loss_separation" in probes and min(margins) != _measurement(probes["remedy_loss_separation"]):
        raise ValueError("L3 separation disagrees with the minimum trial margin")


def _diagnostic_metrics(trials, feature):
    """Reproduce remote_pilot._separation for the selected fixed-command diagnostic."""
    if not any(feature in t for t in trials):
        return None  # Sparse remedy-only evidence.
    if any(type(t.get("pass")) is not int or t["pass"] not in (0, 1)
           or not isinstance(t.get("state"), str) or not t["state"] or feature not in t for t in trials):
        raise ValueError("Invalid L3 diagnostic trial")
    # Validate the observation keys before indexing by state. A duplicate must
    # never overwrite a failed prediction or shrink the accuracy denominator.
    keys = {(t["pass"], t["state"]) for t in trials}
    states = {state for j, state in keys if j == 0}
    if len(keys) != len(trials) or len(states) < 2 or keys != set(product((0, 1), states)):
        raise ValueError("Expected two balanced passes of unique L3 diagnostic trials")
    if len(trials) == 8 and states != {"sham", "A+", "A-", "B"}:
        raise ValueError("Invalid historical L3 diagnostic states")
    # _projection emits one value per observation. Check both passes before
    # subtracting vectors so NumPy cannot broadcast a malformed reading.
    expected_dim = {"one_sided": 1, "two_sided": 2}.get(feature)
    readings = ({}, {})
    for trial in trials:
        value = trial[feature]
        values = value if isinstance(value, (list, tuple)) else [value]
        if expected_dim is None:
            expected_dim = len(values)
        if not values or len(values) != expected_dim or not all(map(_number, values)):
            raise ValueError("Invalid L3 diagnostic reading")
        readings[trial["pass"]][trial["state"]] = np.asarray(values, dtype=float)

    def distance(a, b):
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.linalg.norm(a - b))
        if not isfinite(value):
            raise ValueError("Nonfinite L3 diagnostic distance")
        return value

    centers, second = readings
    predictions = {state: min(centers, key=lambda s: distance(centers[s], observed))
                   for state, observed in second.items()}
    gap = min(distance(a, b) for a, b in combinations(centers.values(), 2))
    accuracy = sum(state == guess for state, guess in predictions.items()) / len(predictions)
    return dict(accuracy=accuracy, min_gap=gap)


def _check_diagnostic(probes, optics):
    feature = probes["cheapest_primitive"]
    trials = probes.get("trials", [])
    measured = _diagnostic_metrics(trials, feature)
    metrics = probes.get("metrics", {})
    if "metrics" in probes and (not isinstance(metrics, dict) or not isinstance(metrics.get(feature), dict)
                                or not _probability(metrics[feature].get("accuracy"))):
        raise ValueError("Missing selected L3 diagnostic metrics")
    reported = metrics.get(feature)
    if measured is not None and reported is not None:
        for key in ("accuracy", "min_gap"):
            if abs(_measurement(measured[key]) - _measurement(reported.get(key))) > Decimal("1e-12"):
                raise ValueError(f"L3 diagnostic {key} disagrees with trials")
    result = measured if measured is not None else reported
    if result is not None:
        if _measurement(result.get("accuracy")) != 1:
            raise ValueError("Unqualified L3 diagnostic primitive")
        gap = _measurement(result.get("min_gap"))
        if gap <= _EPSILON_L:
            raise ValueError("Insufficient L3 diagnostic gap")
        if "noise_sd" in optics and "remedy_target_signal_counts" in probes:
            noise = _measurement(optics["noise_sd"])
            signal = _measurement(probes["remedy_target_signal_counts"])
            if noise < 0 or signal <= 0 or gap * signal <= 6 * noise:
                raise ValueError("Invalid L3 signal or insufficient gap relative to noise")
    if trials and all("macro_seconds" in t for t in trials):
        timings = probes.get("diagnostic_seconds", probes.get("timings"))
        for name in ("one_sided", "two_sided"):
            spans = [t["macro_seconds"][name] for t in trials]
            value = timings[name]
            seconds = value["median_seconds"] if isinstance(value, dict) else value
            if (not all(_number(s) and s > 0 for s in spans)
                    or abs(_measurement(median(spans)) - _measurement(seconds)) > Decimal("1e-12")):
                raise ValueError("L3 diagnostic duration disagrees with trials")


def _check_remedy_partners(rows, branch, complete):
    states = ("sham", "A+", "A-") if branch == "nominal" else ("B",)
    expected = set(product((0, 1), states, ("A+", "A-", "B")))
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not row or row.get("commands_matched", True) is not True
                or row.get("missing_partner", False) is not False or row.get("finite", True) is not True
                or row.get("passed", True) is not True):
            raise ValueError("Failed L3 remedy comparison")
        if not {"key", "pass", "action_label"} & row.keys():
            continue
        j, state, action = row.get("pass"), row.get("state", "B"), row.get("action_label")
        identity = (j, state, action)
        key = f"pass_{j}:" + (f"{state}:" if branch == "nominal" else "") + str(action)
        if type(j) is not int or identity not in expected or identity in seen or row.get("key") != key:
            raise ValueError("Invalid or duplicate L3 remedy partner")
        seen.add(identity)
    if (complete or len(rows) >= len(expected)) and (len(rows) != len(expected) or seen != expected):
        raise ValueError("Incomplete L3 remedy matrix")
    return seen == expected


def _check_remedy_counts(row, partner, scale, bound):
    """Test the decimal count difference, then reproduce acquisition's rounded fields."""
    if "scale" in row:
        if _measurement(row["scale"]) <= 0 or scale is not None and scale != row["scale"]:
            raise ValueError("Invalid remedy comparison scale")
        scale = row["scale"]
    if scale is None or "ir_pred" not in row:
        return
    for field in (partner, "vis_3", "reference_vis"):
        if field not in row:
            continue
        predicted, reference = row["ir_pred"], row[field]
        difference = Fraction(_measurement(predicted)) - Fraction(_measurement(reference))
        exact = difference / Fraction(_measurement(scale))
        if abs(exact) >= _EPSILON_L:
            raise ValueError("L3 reference counts exceed the remedy error bound")
        # All summaries must agree with the same result, using either the
        # acquisition float operations or a single rounding of the exact ratio.
        if not any(abs(error) <= float(bound) and row.get("signed_error", error) == error
                   and row.get("abs_error", abs(error)) == abs(error)
                   and abs(row.get("error", error)) == abs(error)
                   for error in ((predicted - reference) / scale, float(exact))):
            raise ValueError("L3 reference counts disagree with the reported error")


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
        _check_recipe_scope(contract)
        if ref["qualified_reference"] == "ir_3_branch_aware":
            _check_ir_measurements(ref)
        # Check paired public batch sequences and actual reference counts.
        _validate_paired_trial(routine, contract)
        evaluator, method = _evaluator_overhead(ref, routine, upgraded=True)
        # Each horizon is a separate, sequentially timed arm. Integer keys
        # become strings on round trip through the acquisition JSON.
        arms = {int(k): arm for k, arm in routine["paired_trial"].items()}
        durations = tuple(arms[k]["wall_s"] for k in HORIZONS)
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
        deliveries = sum(len(arm["private_reference"]) for arm in arms.values())
        # Keep the imported evaluator for provenance, but divide the original VIS
        # duration exactly for strict comparisons at the arm boundary.
        per_delivery = Fraction(_measurement(evaluator))
        if not record.simultaneous_ir and "evaluator_overhead_s_per_delivery" not in routine:
            timing = routine.get("evaluator_timing", {})
            if "device_s" in timing:
                per_delivery = Fraction(_measurement(timing["device_s"])) / deliveries
        record._check_arm_times(arms, routine, per_delivery)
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
        record._check_l3_details(probes, source["L1"])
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

    @staticmethod
    def _median_bounds(intervals, missing_slots, *, open_caps=(), arm_budgets=(), with_endpoint=False,
                       both_caps=(), device_pool=(Fraction(0), True), compute_pool=Fraction(0),
                       compute_need=Fraction(0), device_need=Fraction(0), priced_arms=()):
        """Exact median range for requests sharing walls with device time and arm clocks with compute.

        Each entry in both_caps is a (seconds, closed) wall for overhead
        and device time. The independent device_pool uses the same format.
        An unpriced (count, budget) arm shares a strict physical residual.
        Priced arms supply (count, physical, price, can_compute, open_caps,
        both_caps[, service_missing]). The flag defaults to True. If only
        setup or restore is missing, its device time also consumes price.
        Recorded service caps belong only to that arm.
        None means a complete arm. Zero still denotes missing requests
        when their overheads have already been committed at a uniform rate.
        """
        free = [(Fraction(hi), True) for _, hi in intervals if hi is not None]
        free.extend((cap, False) for cap in open_caps)
        sizes = [len(free)]
        walls = {0: sorted(free, reverse=True)}  # Prefer a closed cap on a tie.

        # Group requests with identical coefficients in every cut. A capacity
        # (groups, room, closed) has the listed groups' overheads deducted.
        def group(count, caps=()):
            if not count:
                return ()
            index = len(sizes)
            sizes.append(count)
            if caps:
                walls[index] = sorted(caps, reverse=True)
            return (index,)

        def total(*terms):
            # Keep repeated indices. A recorded request can reduce both
            # device capacity at its wall and compute capacity at its price.
            return (tuple(i for indices, _, _ in terms for i in indices),
                    sum(room for _, room, _ in terms), all(inc for _, _, inc in terms))

        device = [((), device_pool[0] - device_need, device_pool[1])]

        def shared_walls(caps):
            indices = group(len(caps), caps)
            device.append((indices, sum(cap for cap, _ in caps), all(inc for _, inc in caps)))
            return indices

        shared_walls(both_caps)
        cuts, shared, compute_only, device_choices = [], [], [], []
        unpriced = [(count, budget, None, True, (), ()) for count, budget in arm_budgets]
        for arm in (*unpriced, *priced_arms):
            if len(arm) == 6:
                arm = (*arm, True)
            count, physical, price, can_compute, requests, both, service_missing = arm
            complete = count is None
            missing = group(count)
            physical_limit = (missing, physical, complete)
            choices = [physical_limit]
            if price is not None:
                recorded = group(len(requests), [(cap, False) for cap in requests]) + shared_walls(both)
                choices.append((missing + recorded, price, complete))
            cuts.extend(choices)
            if not complete:
                if service_missing:
                    device.append(physical_limit)
                else:
                    device_choices.append(choices)
                shared.append(choices)
            elif can_compute:
                compute_only.append(choices)

        # Hall cuts for compute, device and their union. Compute can use
        # min(physical, price) per arm, so test every choice of ceiling.
        # Only a missing service can absorb device time already priced
        # per delivery. Missing setup and restore walls use both budgets.
        compute = ((), compute_pool - compute_need, True)
        cuts.extend(total(compute, *choice) for choice in product(*shared, *compute_only))
        cuts.extend(total(*device, *choice) for choice in product(*device_choices))
        cuts.extend(total(compute, *device, *choice) for choice in product(*device_choices, *compute_only))
        if any(room < 0 or room == 0 and not inclusive for _, room, inclusive in cuts):
            raise ValueError("Inconsistent L4 evaluator totals")

        zeros = missing_slots + len(open_caps) + sum(sizes[1:])
        n = len(intervals) + zeros
        if n < 1 or missing_slots < 0:
            raise ValueError("Invalid L4 request count")
        lower = median([Fraction(lo) for lo, _ in intervals] + [Fraction(0)] * zeros)

        def ceiling(limits):
            # For an even median t, one request must reach a in [0,t] and
            # the others 2t-a. A cut gives 2h*t + (m-h)*a <= cap.
            # The low rank can be charged twice, so even a cut with h>0
            # may bound a from above. Eliminate a between every pair of
            # lower and upper bounds, including 0 <= a <= t.
            lowers = [(0, 1, 0, True)]   # x*t - p*a <= left
            uppers = [(-1, 1, 0, True)]  # y*t + q*a <= right
            bounds = []
            for h, m, cap, inc in limits:
                if h > m:
                    lowers.append((2*h, h-m, cap, inc))
                elif m > h:
                    uppers.append((2*h, m-h, cap, inc))
                elif h:
                    bounds.append((Fraction(cap, 2*h), inc))
            for (x, p, left, lc), (y, q, right, rc) in product(lowers, uppers):
                if (weight := x*q + y*p) > 0:
                    bounds.append((Fraction(q*left + p*right, weight), lc and rc))
            return min(bounds)

        # Use unbounded requests first. For odd n all remaining ranks must
        # reach t. For even n enumerate the owner of the lower middle rank.
        unbounded = missing_slots + sum(hi is None for _, hi in intervals)
        needed = n // 2 + 1 - unbounded
        upper, closed = None, False
        if needed >= (1 if n % 2 else 2):
            for counts in product(*(range(min(size, needed) + 1) for size in sizes[1:])):
                take = needed - sum(counts)
                if not 0 <= take <= len(free):
                    continue
                selected = (take, *counts)
                owners = [None] if n % 2 else [i for i, count in enumerate(selected) if count]
                for owner in owners:
                    low = [int(i == owner) for i in range(len(selected))]
                    high = [count - m for count, m in zip(selected, low)]
                    limits = []
                    # For the same total charge, the largest caps dominate.
                    # Give the low rank the next distinct slot in its group.
                    for i, caps in walls.items():
                        if high[i]:
                            limits.append((1, 0, *caps[high[i] - 1]))
                        if low[i]:
                            limits.append((0, 1, *caps[high[i]]))
                    for indices, room, inclusive in cuts:
                        limits.append((sum(high[i] for i in indices), sum(low[i] for i in indices),
                                       room, inclusive))
                    bound = ceiling(limits)
                    if upper is None or bound > (upper, closed):
                        upper, closed = bound
        return (lower, upper, closed) if with_endpoint else (lower, upper)

    def _check_arm_times(self, arms, routine, per_delivery, _routine_pair=None):
        if "q_0" in routine and (not _number(routine["q_0"]) or routine["q_0"] != 1):
            raise ValueError("Invalid L4 quality normalization")
        submissions = routine.get("submissions", [])
        if (not isinstance(submissions, list)
                or any(not isinstance(s, dict) or not isinstance(s.get("label"), str) for s in submissions)):
            raise ValueError("Invalid L4 submissions")
        seen = {s["label"] for s in submissions}
        if len(seen) != len(submissions):
            raise ValueError("Duplicate L4 submission label")

        # paired_timing labels each service by the first task in its batch.
        allowed_paired, service_labels = set(), {}
        for k, arm in arms.items():
            service_labels[k] = {f"paired_K{k}_{i}" for i in range(0, len(arm["private_reference"]), k)}
            if len(service_labels[k]) != len(arm["public_batches"]):
                raise ValueError("Inconsistent L4 service batch count")
            allowed_paired.update((f"paired_setup_{k}", f"paired_restore_{k}"))
            allowed_paired.update(service_labels[k])

        tolerance = Fraction(1, 10**12)
        routine_spans = {}
        if "workload" in routine:
            workload = routine["workload"]
            if (not isinstance(workload, list) or len(workload) != 16
                    or not all(isinstance(task, (list, tuple)) and len(task) == 2 and _number(task[0])
                               and type(task[1]) is int and task[1] in (0, 1, 2) for task in workload)):
                raise ValueError("Invalid L4 routine workload")
        if "routine_seconds" in routine:
            durations = routine["routine_seconds"]
            if (not isinstance(durations, list) or len(durations) != 3
                    or not all(_number(t) and t > 0 for t in durations)):
                raise ValueError("Invalid L4 routine durations")
            routine_spans = {f"routine_{i}": Fraction(_measurement(t)) for i, t in enumerate(durations)}
            expected = median(routine_spans.values()) / 16
            if (median(durations) / 16 != self.s_0
                    and abs(expected - Fraction(_measurement(self.s_0))) > tolerance
                    and Fraction(median(durations)) != 16 * Fraction(self.s_0)):
                raise ValueError("Inconsistent L4 routine workload timing")

        # The producer stops at the first passing washout. A sparse history
        # may omit earlier candidates, but each supplied trial must be complete.
        candidates = (1, 3, 6)
        if self.washout_s not in candidates or int(self.washout_s) != self.washout_s:
            raise ValueError("Invalid selected L4 carryover duration")
        challenges = {"hot", "probe_-1", "probe_1", "motion_-1", "motion_1"}
        untested = set(self.untested_washouts_s)
        if (len(untested) != len(self.untested_washouts_s)
                or any(t not in candidates or t <= self.washout_s for t in untested)):
            raise ValueError("Invalid untested L4 carryover durations")
        available = {str(t): t for t in candidates if t <= self.washout_s and t not in untested}
        tested = set()
        if "carryover" in routine:
            history = routine["carryover"]
            if not isinstance(history, dict):
                raise ValueError("Invalid L4 carryover history")
            for key, biases in history.items():
                if type(key) not in (int, str) or str(key) not in available:
                    raise ValueError("Invalid L4 carryover duration")
                sec = available[str(key)]
                if sec in tested:
                    raise ValueError("Duplicate L4 carryover duration")
                if (not isinstance(biases, dict) or biases.keys() != challenges
                        or not all(_number(bias) for bias in biases.values())):
                    raise ValueError("Invalid L4 carryover challenges")
                passed = max(abs(_measurement(bias)) for bias in biases.values()) < _BIAS_LIMIT
                if passed != (sec == self.washout_s):
                    raise ValueError("Inconsistent L4 carryover selection")
                tested.add(sec)
            if self.washout_s not in tested:
                raise ValueError("Missing selected L4 carryover duration")

        # Exact labels can exhaust the producer's earlier requests even
        # without summaries.
        all_routines = {f"routine_{i}" for i in range(3)}
        reset_times = tested if "carryover" in routine else available.values()
        reset_spans = {f"reset_{sec}_{name}": sec for sec in reset_times for name in challenges}
        all_earlier = all_routines | set(reset_spans)
        fully_declared = "routine_seconds" in routine and "carryover" in routine
        exhausted_earlier = all_earlier <= seen
        population_known = fully_declared or exhausted_earlier
        declared_earlier = set(routine_spans) | (set(reset_spans) if "carryover" in routine else set())
        earlier = all_earlier if exhausted_earlier else declared_earlier
        declared_slots = allowed_paired | earlier
        for label in seen - declared_slots:
            if (population_known or label.startswith("paired_")
                    or label.startswith("routine_") and label not in all_routines
                    or label.startswith("reset_") and label not in reset_spans):
                raise ValueError(f"Undeclared L4 submission: {label}")

        washout = Fraction(_measurement(self.washout_s))
        spans = routine_spans | reset_spans | {f"paired_setup_{k}": washout for k in arms}
        zero = Fraction(0)
        producer_duration = 16 * float(self.s_0)
        if not isfinite(producer_duration):
            raise ValueError("Inconsistent L4 routine workload timing")
        if not routine_spans and len(all_routines & seen) >= 2:
            # Two of the three durations must reach the median. Test each
            # pair jointly with overhead and VIS device time on its walls.
            if _routine_pair is None:
                for pair in combinations(sorted(all_routines), 2):
                    try:
                        return self._check_arm_times(arms, routine, per_delivery, _routine_pair=pair)
                    except ValueError as exc:
                        last_error = exc
                raise last_error
            # Include every way an explicit duration can match the rate.
            candidates_bound = [
                16 * max(zero, Fraction(_measurement(self.s_0)) - tolerance),
                16 * Fraction(self.s_0),
            ]
            if producer_duration / 16 == self.s_0:
                candidates_bound.append(Fraction(_measurement(producer_duration)))
            if producer_duration >= (1 << 53):
                # At powers of two the gap below is half the gap above.
                # Check the midpoint and its neighbors for rounding ties.
                exact_int = int(producer_duration)
                ulp = 1 << (exact_int.bit_length() - 53)
                down = ulp >> (1 if (exact_int & (exact_int - 1)) == 0 else 0)
                base = exact_int - (down >> 1)
                for n in (base - 1, base, base + 1):
                    if n > 0 and n / 16 == self.s_0:
                        candidates_bound.append(Fraction(n))
                        break
            bound = min(candidates_bound)
            spans.update(dict.fromkeys(_routine_pair, bound))
        overhead = Fraction(_measurement(self.request_overhead_s))
        all_device_total = all_compute_total = zero
        device_pool, device_closed = zero, True
        unknown_compute = set()
        # A median over individual requests is not a floor for an unobserved
        # request. Only logs without individual overheads use a uniform cost.
        request_floor = zero if any("request_overhead_s" in s for s in submissions) else overhead
        paired, intervals, open_caps, both_caps = {}, [], [], []
        priced = not self.simultaneous_ir and per_delivery > 0
        service_arm = {label: k for k, labels in service_labels.items() for label in labels}
        service_caps, service_both = defaultdict(list), defaultdict(list)
        for submission in submissions:
            label = submission["label"]
            wall = Fraction(_measurement(submission.get("wall_s")))
            device = Fraction(_measurement(submission.get("evaluator_device_s", 0)))
            compute = Fraction(_measurement(submission.get("evaluator_compute_s", 0)))
            known = "request_overhead_s" in submission
            request = Fraction(_measurement(submission["request_overhead_s"])) if known else request_floor
            span = spans.get(label, 0)
            # These acquisitions also require time for the first exposure
            # outside the measured span, programmed wait and VIS device time.
            strict = label in allowed_paired or label in all_routines or label in spans
            cap = wall - device - span
            if (wall <= 0 or device < 0 or compute < 0 or request < 0
                    or self.simultaneous_ir and device != 0 or request > cap or strict and request == cap):
                raise ValueError("Inconsistent L4 submission timing")
            all_device_total += device
            all_compute_total += compute
            if "evaluator_compute_s" not in submission:
                unknown_compute.add(label)
            unknown_device = not self.simultaneous_ir and "evaluator_device_s" not in submission
            if known or request_floor:
                intervals.append((request, request))
                if unknown_device:
                    device_pool += cap - request
                    device_closed = device_closed and not strict
            elif priced and label in service_arm:
                # This overhead also consumes its arm's service price budget.
                k = service_arm[label]
                if unknown_device:
                    service_both[k].append((cap, False))
                else:
                    service_caps[k].append(cap)
            elif unknown_device:
                both_caps.append((cap, not strict))
            elif strict:
                open_caps.append(cap)
            else:
                intervals.append((zero, cap))
            if label in allowed_paired:
                paired[label] = wall, compute, request

        missing_earlier = earlier - seen
        # Canonical multi-stage records (summaries, any reset, or >=2 routines)
        # separate absent paired rows (handled in each arm) from producer-bounded
        # earlier slots. Legacy paired-only / 17+1 logs require all paired rows.
        multi_stage = ("routine_seconds" in routine or "carryover" in routine
                       or bool(reset_spans.keys() & seen) or len(all_routines & seen) >= 2)
        canonical_seen = seen <= (allowed_paired | all_earlier)
        if population_known:
            check_median = True
        elif not multi_stage:
            check_median = allowed_paired <= seen
        elif canonical_seen and declared_earlier <= seen:
            check_median = True
            missing_earlier |= all_earlier - seen
        else:
            check_median = False
        timing = routine.get("evaluator_timing", {})
        compute_need = device_need = zero
        if "compute_s" in timing:
            difference = Fraction(_measurement(timing["compute_s"])) - all_compute_total
            if difference < -tolerance:
                raise ValueError("Inconsistent L4 evaluator compute time")
            if population_known and not missing_earlier and earlier.isdisjoint(unknown_compute):
                compute_need = max(zero, difference - tolerance)
        if not self.simultaneous_ir:
            targets = []
            if "device_s" in timing:
                targets.append(Fraction(_measurement(timing["device_s"])))
            if "evaluator_overhead_s_per_delivery" in routine:
                deliveries = sum(len(arm["private_reference"]) for arm in arms.values())
                targets.append(deliveries * per_delivery)
            if targets:
                # The same producer sum must lie in every rounding interval.
                minimum = max(all_device_total, max(targets) - tolerance)
                if minimum > min(targets) + tolerance:
                    raise ValueError("Inconsistent L4 evaluator device time")
                if check_median and not missing_earlier:
                    device_need = minimum - all_device_total

        compute_pool = zero
        arm_budgets, priced_arms = [], []
        for k, arm in arms.items():
            setup, restore = f"paired_setup_{k}", f"paired_restore_{k}"
            recorded = service_labels[k] & seen
            missing_services = len(service_labels[k]) - len(recorded)
            labels = service_labels[k] | {setup, restore}
            missing = len(labels - seen)
            setup_s = paired[setup][0] if setup in seen else washout
            restore_s = paired[restore][0] if restore in seen else 0
            arm_compute = sum(paired[label][1] for label in labels & seen)
            # Recorded walls already include device time.
            committed = missing_services * request_floor
            available = Fraction(_measurement(arm["wall_s"])) - setup_s - restore_s - arm_compute - committed
            physical = available - sum(paired[label][0] for label in recorded)
            price = None
            if priced:
                # The per-delivery charge covers service device time.
                # Setup and restore count in full, including their device time.
                known_requests = sum(paired[label][2] for label in recorded)
                price = available - known_requests - len(arm["private_reference"]) * per_delivery
            limit = min(physical, price) if priced else physical
            if limit < 0 or missing and limit == 0:
                raise ValueError(f"Incompatible paired K={k} arm timing")

            count = missing
            if committed:
                intervals.extend([(request_floor, request_floor)] * missing_services)
                count -= missing_services
            can_compute = bool(missing or labels & unknown_compute)
            if priced and (missing or service_caps[k] or service_both[k]):
                priced_arms.append((count if missing else None, physical, price, can_compute,
                                    service_caps[k], service_both[k], bool(missing_services)))
            elif missing:
                arm_budgets.append((count, physical))
            elif can_compute:
                compute_pool += limit

        # With an unidentified population both aggregates have unbounded
        # pre-arm capacity. Otherwise solve all three requirements together.
        if check_median:
            lo_med, hi_med, closed = self._median_bounds(
                intervals, len(missing_earlier), open_caps=open_caps, arm_budgets=arm_budgets,
                priced_arms=priced_arms, both_caps=both_caps, device_pool=(device_pool, device_closed),
                compute_pool=compute_pool, compute_need=compute_need, device_need=device_need,
                with_endpoint=True)
            target = max(zero, overhead - tolerance)
            if (overhead + tolerance < lo_med
                    or hi_med is not None and (target > hi_med or target == hi_med and not closed)):
                raise ValueError("Inconsistent L4 request overhead median")
        # Each arm already encloses its own submissions and post-request compute.
        paired_wall = Fraction(_measurement(self.paired_wall_s))
        if sum(Fraction(_measurement(t)) for t in self.paired_arm_wall_s) > paired_wall:
            raise ValueError("Invalid paired arm durations")

    def _check_l3_details(self, probes, optics):
        """Do not let a positive summary override explicit failed component checks."""
        if "remedy_loss_separation" in probes or "remedy_error_envelope" in probes:
            separation = _measurement(probes.get("remedy_loss_separation"))
            envelope = _measurement(probes.get("remedy_error_envelope", 0))
            if not separation > envelope >= 0:
                raise ValueError("Insufficient L3 remedy separation")
        if "trials" in probes:
            _check_remedy_trials(probes)
        _check_diagnostic(probes, optics)
        for key in ("entry_check", "b255_entry_check"):
            entry = probes.get(key, {})
            checks = entry.get("gate_checks", {})
            if (entry.get("passed", True) is not True or entry.get("failed_checks", []) != []
                    or not all(value is True for value in checks.values())):
                raise ValueError("Conflicting B255 entry evidence")
        audit = probes.get("remedy_reference_consistency", {})
        censoring = probes.get("crossed_remedy_censoring", {})
        flags = ("consistent", "nominal_passed", "b_to_sham_passed", "nominal_keys_complete_unique",
                 "b_to_sham_keys_complete_unique", "nominal_commands_matched", "b_to_sham_commands_matched")
        if (not isinstance(audit, dict) or not isinstance(censoring, dict)
                or any(audit.get(k, True) is not True for k in flags)
                or audit.get("reference_source", self.qualified_reference) != self.qualified_reference
                or audit.get("missing_b_to_sham_pairs", []) != [] or audit.get("duplicate_sham_keys", []) != []
                or censoring.get("within_epsilon_L", True) is not True):
            raise ValueError("Conflicting L3 remedy evidence")
        if "max_censored_error_bound" in censoring:
            _error_magnitude(censoring["max_censored_error_bound"])
        scales = [s[key] for s in (probes, audit) for key in ("remedy_reference_scale_counts", "scale") if key in s]
        if any(_measurement(v) <= 0 or v != scales[0] for v in scales):
            raise ValueError("Invalid L3 reference scale")
        scale = scales[0] if scales else None
        maximum = _error_magnitude(audit["max_remedy_abs_error"]) if "max_remedy_abs_error" in audit else _EPSILON_L
        for branch, partner in (("nominal", "nominal_vis"), ("b_to_sham", "sham_vis")):
            key = f"max_{branch}_remedy_abs_error"
            bound = _error_magnitude(audit[key]) if key in audit else maximum
            rows = audit.get(f"{branch}_error_matrix", [])
            if bound > maximum or not isinstance(rows, list):
                raise ValueError("Inconsistent L3 remedy error summary")
            complete = _check_remedy_partners(rows, branch, audit.get(f"{branch}_keys_complete_unique", False))
            for row in rows:
                for field in ("abs_error", "error", "signed_error"):
                    if field in row and _error_magnitude(row[field], signed=field != "abs_error") > bound:
                        raise ValueError("L3 remedy error exceeds reported maximum")
                if "signed_error" in row and "abs_error" in row and abs(row["signed_error"]) != row["abs_error"]:
                    raise ValueError("Conflicting signed and absolute L3 remedy errors")
                _check_remedy_counts(row, partner, scale, bound)
            if (complete and key in audit and all("abs_error" in row for row in rows)
                    and max(_measurement(row["abs_error"]) for row in rows) != bound):
                raise ValueError("L3 remedy matrix disagrees with reported maximum")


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


_MISSING_COUNTS = {
    "initial_slot_losses", "whole_slot_losses", "incomplete_sessions", "completed_paths_before_interruption",
    "matched_units_on_incomplete_calendars", "completed_paths", "automatic_retries", "reserve_slots_used",
    "reserve_slot_losses", "completed_replacements", "reserve_exhausted_trials",
}
_FAILURE_FRACTIONS = {"fraction_bookings_over_cap", "fraction_watchdog_margin_failed"}
_ACCOUNTING_FIELDS = _FAILURE_FRACTIONS | {
    "mean_requests", "mean_device_s", "mean_diagnostic_s", "mean_floor_scores_per_trial",
    "p95_synthetic_full_calendar_s",
}


def _tight_bounds(bounds):
    """Divide out common factors, rounding inward for integer counts."""
    tight = {}
    for row in bounds:
        terms, limit = row[:-1], row[-1]
        factor = gcd(*terms)
        if not factor and limit >= 0:
            continue
        if factor > 1:
            terms = tuple(x // factor for x in terms)
            limit //= factor
        if terms not in tight or limit < tight[terms]:
            tight[terms] = limit
    return [(*terms, limit) for terms, limit in tight.items()]


def _project_count(bounds, known=None):
    """Eliminate the first integer count from linear upper bounds.

    Each row (a, b, ..., limit) means a*x + b*y + ... <= limit. Compare
    every lower bound on x with every upper bound, retaining the constraints
    on the other counts. After normalization the R, U and S upper bounds
    and L lower bounds have unit coefficients. That integer endpoint makes
    each projection exact, without enumerating possible trial counts.
    """
    if known is not None:
        # Substitution avoids forming every lower/upper pair for a reported count.
        return _tight_bounds((*row[1:-1], row[-1] - row[0] * known) for row in bounds)
    lower, upper, remaining = [], [], []
    for bound in _tight_bounds(bounds):
        coefficient, row = bound[0], bound[1:]
        if not coefficient:
            remaining.append(row)
            continue
        target = upper if coefficient > 0 else lower
        target.append((abs(coefficient), row))
    for (a, lo), (b, hi) in product(lower, upper):
        factor = gcd(a, b)
        a, b = a // factor, b // factor
        remaining.append(tuple(b * x + a * y for x, y in zip(lo, hi)))
    return _tight_bounds(remaining)


def _loss_bounds(missing, stress, n, design):
    """Keep reserve and loss bounds until matched-block constraints are known."""
    bookings = design.bookings
    # R replacements, U reserve uses, L unrecovered bookings, E calendars
    # with at least one such booking. An observed total fixes both bounds.
    totals = {
        "initial_slot_losses": (1, 0, 1, 0),   # R + L
        "whole_slot_losses": (0, 1, 1, 0),     # U + L
        "reserve_slot_losses": (-1, 1, 0, 0),  # U - R
        "reserve_exhausted_trials": (0, 0, 0, 1),
    }
    funded = (stress in ("exogenous_5pct_funded_reserve", "slow_tail_5pct_funded_reserve")
              or "extra_booking_count_p95" in missing
              or any(key in missing for key in ("reserve_slots_used", "reserve_slot_losses",
                                                "completed_replacements", "reserve_exhausted_trials")))
    # With no reserve, U = R = 0 and E simply counts calendars with losses.
    capacity = _funding_plan(design)["extra_booking_count_p95"] if funded else 0
    recoverable = min(bookings, capacity)
    bounds = [
        (-1, 0, 0, 0, 0), (1, -1, 0, 0, 0),  # 0 <= R <= U
        (0, 0, -1, 1, 0), (0, 0, 1, -bookings, 0),  # E <= L <= B*E
        (0, 1, 0, 0, n * capacity),
        (0, -1, 0, capacity, 0),  # Every exhausted calendar spends its full reserve.
        (-capacity, 1, 0, -capacity, 0),  # All other users have at least one replacement.
        # Exhausted calendars can hold at most B*E initial losses. The rest
        # must fit both the remaining uses and the other calendars' capacity.
        (1, -1, 1, capacity - bookings, 0),
        (1, 0, 1, recoverable - bookings, n * recoverable),
    ]
    for key, terms in totals.items():
        if key in missing:
            bounds.append((*terms, missing[key]))
            bounds.append((*(-x for x in terms), -missing[key]))
    # Leave a column for interruptions S alongside R, U, L and E.
    return [(r, u, 0, lost, e, limit) for r, u, lost, e, limit in bounds], capacity


def _calendar_matches(missing, design, n, incomplete, stress):
    """Find one common integer allocation of losses, interruptions and units."""
    slots = incomplete * design.bookings
    m = design.pairs_per_booking
    per_booking = 1 if design.adaptive else 2 * m
    sessions = missing.get("incomplete_sessions")
    before = missing.get("completed_paths_before_interruption")
    paths = missing.get("completed_paths")
    matched = missing.get("matched_units_on_incomplete_calendars")
    losses, capacity = _loss_bounds(missing, stress, n, design)
    # These rows constrain S, L, E. Each incomplete calendar without a whole
    # loss needs an interruption. Broken bookings X = S + L are disjoint.
    bounds = [(-1, 0, -1, -incomplete)]
    broken_lo, broken_hi = incomplete, slots
    if before is not None:
        if design.adaptive and before:
            return False
        if not design.adaptive:
            bounds.append((-1, 0, 0, -before // (per_booking - 1)))
    if paths is not None:
        deficit = n * design.bookings * per_booking - paths
        # L removes whole bookings, each interruption removes 1..per_booking
        # paths. A supplied prefix fixes X exactly, with no rounding allowed.
        bounds.append((1, per_booking, 0, deficit))
        if before is None:
            broken_lo = max(broken_lo, -(-deficit // per_booking))
        else:
            broken, remainder = divmod(deficit + before, per_booking)
            if remainder:
                return False
            broken_lo, broken_hi = max(broken_lo, broken), min(broken_hi, broken)

    # Even without an explicit M, nonzero effects need at least one unit.
    if matched is not None or any(missing.get("retained_effect_sum", [])):
        lost_units = incomplete * design.n - (1 if matched is None else matched)
        if lost_units < incomplete:
            return False
        if design.adaptive:
            # One broken four-session block contains 1..4 broken bookings.
            # L is confined to E calendars, the other D-E each lose a block.
            broken_hi = min(broken_hi, 4 * lost_units)
            bounds.append((0, 1, -4, 4 * (lost_units - incomplete)))
            if matched is not None:
                broken_lo = max(broken_lo, lost_units)
                bounds.append((-1, 0, -design.n, -lost_units))
            if capacity:
                # At least R - U + capacity*E replacements belong to exhausted
                # calendars. On each, r replacements protect floor(r/4)
                # leading blocks from losses. If q blocks have losses, then
                # r <= 3 + 4(24-q). The nine-slot cap also gives r <= 5 +
                # 2(24-q), tight at 7 and 9. For an exact matched count,
                # sum(q) >= lost_units - S, even if every interruption
                # breaks a different block.
                if matched is not None:
                    for slope, intercept in ((4, 3), (2, 5)):
                        losses.append((1, -1, -slope, 0, capacity - intercept - slope * design.n,
                                       -slope * lost_units))
                # For q <= 21, r + losses <= 9 + 4q. For q >= 22 the
                # 96 original slots cap this sum. Thus r + losses <= 30 + 3q.
                # At least D-E broken blocks occur outside these calendars,
                # so sum(q) <= lost_units - D + E even for a lower bound on M.
                losses.append((1, -1, 0, 1, capacity - 33, 3 * (lost_units - incomplete)))
        else:
            # Each loss removes m pairs, each interruption removes 1..m.
            bounds.append((1, m, 0, lost_units))
            if matched is not None:
                broken_lo = max(broken_lo, -(-lost_units // m))
            # Retained paths beyond complete pairs are odd prefixes, at most
            # one per interruption. With only 'before', retained paths are
            # 2m*(slots-X) + before, so X must satisfy both bounds as well.
            if paths is not None:
                odd = 2 * lost_units - deficit
                if odd < 0:
                    return False
                if matched is not None:
                    bounds.append((-1, 0, 0, -odd))
            elif before is not None:
                total = 2 * lost_units + before
                broken_hi = min(broken_hi, total // per_booking)
                if matched is not None:
                    bounds.append((-per_booking - 1, -per_booking, 0, -total))

    if broken_lo > broken_hi:
        return False
    bounds.extend(((-1, -1, 0, -broken_lo), (1, 1, 0, broken_hi)))
    # Eliminate R and U only after coupling them to S, L and E.
    losses = _project_count(losses, missing.get("completed_replacements"))
    bounds.extend(_project_count(losses, missing.get("reserve_slots_used")))
    # Project S, then L, preserving E in *every* comparison. The resulting
    # integer interval is exactly the union test over explicit E, even for
    # a billion trials. No scan or independent choice of extrema is needed.
    e_lo, e_hi = 0, incomplete
    for coefficient, limit in _project_count(_project_count(bounds, sessions)):
        if coefficient > 0:
            e_hi = min(e_hi, limit // coefficient)
        elif coefficient < 0:
            e_lo = max(e_lo, -(limit // -coefficient))
        elif limit < 0:
            return False
    return e_lo <= e_hi


def _missing_matches(missing, design, n, completed, stress=None):
    """Check availability totals against the same complete and interrupted calendars."""
    if not isinstance(missing, dict):
        return False
    for key in missing.keys() & _MISSING_COUNTS:
        if type(missing[key]) is not int or missing[key] < 0:
            return False
    funding = missing.keys() - _MISSING_COUNTS - {"retained_effect_sum"}
    if funding and not _funding_matches({"missing": missing}, design):
        return False

    incomplete = n - completed
    if "retained_effect_sum" in missing:
        effects = missing["retained_effect_sum"]
        if (not isinstance(effects, list) or len(effects) != 2 or not all(map(_number, effects))
                or missing.get("matched_units_on_incomplete_calendars") == 0 and any(effects)):
            return False

    return (missing.get("automatic_retries", 0) == 0
            and _calendar_matches(missing, design, n, incomplete, stress))


def _accounting_matches(accounting, design, n, admitted):
    """Each rejected calendar contains at least one and at most B failing bookings."""
    if (not isinstance(accounting, dict) or accounting.keys() - _ACCOUNTING_FIELDS
            or any(not _number(v) or v < 0 for v in accounting.values())):
        return False
    bookings = design.bookings
    failed = n - admitted
    if ((not failed or accounting.get("fraction_bookings_over_cap") == 0)
            and "p95_synthetic_full_calendar_s" in accounting):
        price = _funding_plan(design)
        cap = design.n * sum(price["caps"]) if design.adaptive else bookings * price["illustrative_booking_cap"]
        if accounting["p95_synthetic_full_calendar_s"] > cap:
            return False
    total = n * bookings
    counts = []
    for key in accounting.keys() & _FAILURE_FRACTIONS:
        fraction = accounting[key]
        if fraction > 1 or failed == 0 and fraction != 0:
            return False
        count = round(fraction * total)
        if not 0 <= count <= failed * bookings or fraction != count / total:
            return False
        counts.append(count)
    return len(counts) < 2 or failed <= sum(counts)


def _days(design):
    return 6 if design.adaptive else min(12, design.bookings // 2)


def _candidate_layouts(row):
    """Infer possible booking calendars for statistics supplied without a P1Design."""
    contract = row.get("design_contract", {})
    terms = row.get("missing", {}) | contract.get("cost_model", {})
    overhead = terms.get("overhead_s_per_request", REQUEST_FLOOR_S)
    requests = contract.get("requests_per_pair", terms.get("requests_per_pair", 5))
    for estimand in (ADAPTIVE, LOCKED):
        if row.get("estimand", estimand) != estimand or contract.get("estimand", estimand) != estimand:
            continue
        if estimand == ADAPTIVE:
            yield P1Design(ADAPTIVE, overhead_s_per_request=overhead)
            continue
        for m, risk in product(PACKING, (SESSION_RISK, PAIR_RISK)):
            if contract.get("pairs_per_booking", m) != m or terms.get("risk_model", risk) != risk:
                continue
            yield P1Design(LOCKED, m, requests, prefix_decision_required=requests == 5,
                           risk_model=risk, overhead_s_per_request=overhead,
                           device_assumption=terms.get("device_assumption", "original_allowance"),
                           extra_wait_s_per_path=terms.get("extra_wait_s_per_path", 0))


def _auxiliary_matches(row, design, stress, n, completed, admitted):
    if design is None:
        # Standalone statistics may omit the contract. All supplied counters
        # must still be jointly possible under at least one supported calendar.
        return any(_auxiliary_matches(row, d, stress, n, completed, admitted) for d in _candidate_layouts(row)
                   if row.get("N_cross", d.n) == d.n)
    if stress in ("day_effects", "combined"):
        unit, clusters = "day", _days(design)
    elif design.adaptive:
        unit, clusters = "matched_four_session_block", design.n
    else:
        unit, clusters = "whole_booking", design.bookings
    return (row.get("resampling_unit", unit) == unit
            and row.get("independent_clusters", clusters) == clusters
            and _missing_matches(row.get("missing", {}), design, n, completed, stress)
            and _accounting_matches(row.get("accounting", {}), design, n, admitted))


def _production_statistics(row, design=None, stress=None):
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
            elif not max(0, low + high + completed - 2 * n) <= joint <= min(low, high, completed):
                raise ValueError("Impossible raw endpoint and completion intersection")
        else:
            raise ValueError("Unknown endpoint universe")
    if stress is None:
        stress = row.get("stress")
    if row.get("stress", stress) != stress or not _auxiliary_matches(row, design, stress, n, completed, admitted):
        raise ValueError("Inconsistent auxiliary evidence")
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


def _gate_statistics(row, *, require_budget=False, design=None, stress=None):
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
            return _production_statistics(row, design, stress)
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


def validate_gate_statistics(row, *, require_budget=False, design=None, stress=None):
    """Fail closed on malformed evidence, before ranking or applying either gate."""
    return _gate_statistics(row, require_budget=require_budget, design=design, stress=stress) is not None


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


def _funding_plan(design):
    """Use one frozen price for reserve capacity, admission and funding evidence."""
    if design.adaptive:
        return fresh_path_cost(blocks=design.n, overhead=design.overhead_s_per_request)
    return packing_cost(design.pairs_per_booking, risk_model=design.risk_model,
                        device_assumption=design.device_assumption, overhead_s_per_request=design.overhead_s_per_request,
                        requests_per_pair=design.requests_per_pair, extra_wait_s_per_path=design.extra_wait_s_per_path)


def _funding_matches(row, design):
    """Reprice optional funding evidence from the exact law in the frozen contract."""
    price = _funding_plan(design)
    success = booking_success_probability(design.pairs_per_booking, design.risk_model)
    expected = price | design.contract["cost_model"] | {"admission_rule": ADMISSION_RULE}
    for key in (None, "missing", "validation_manifest", "cost", "cost_model", "budget"):
        section = row if key is None else row.get(key, {})
        if not isinstance(section, dict):
            return False
        if key == "missing" and section.keys() - expected.keys() - _MISSING_COUNTS - {
                "retained_effect_sum", "model_completion_probability"}:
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
            statistics = _gate_statistics(row, design=design, stress=stress)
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
