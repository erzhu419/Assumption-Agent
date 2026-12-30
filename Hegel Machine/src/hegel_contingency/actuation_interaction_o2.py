"""Two-sided certificates for the Turn-16 DEV actuation × information experiment.

Both clocks use the same binary64 tight longitudinal LP, apart from the
committed prefix and its effects on reachability and nonanticipativity.
The numerics only propose certificates. All claims about feasibility,
objective ordering, differences and ratios use exact rational arithmetic.
"""

from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, combinations
import json
from math import ceil, floor, fsum
from pathlib import Path
import platform
import re

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from . import causal_frontier_o2 as frontier
from . import shared_lower_bound_o2 as lp
from .canonical import canonical_digest

SCHEMA = "o2-actuation-information-interaction/1"
RECEIPTS = Path(__file__).resolve().parents[2] / "docs/hegel_contingency/turn16_receipts"
O2_RECEIPT = RECEIPTS / "t16_o2_v2_shared_frontier_dev_crit_receipt.json"
LP_RECEIPT = RECEIPTS / "t16_o2_shared_lp_lower_bound_receipt.json"
O2_SHA256 = "ebf05eb0ab00368a6addcf208ce79636eaf8cbb3d747b58f3d93b0c0a84ddd35"
LP_SHA256 = "ca9901039237f9ccfa424bf7ba714c4a6d02beb8baf8b6d1e408e686869ecc19"
FRONTIER_SHA256 = "0dba564e77a7f542b249a3f0b425dfc1ca667bd7445c8d9b3542b2a8929f380c"
LOWER_BOUND_SHA256 = "6c76c733f03d00fdf44db532d213e88f714e5b20e33eb5dd638cc92aaba30fe9"
TOLERANCE = Fraction(1, 10**13)
INTERIOR_MARGIN = 2e-8
PRIMARY = ("independent_tight", "shared_tight")
GEAR_FREE = "shared_tight_gear_free"


def _pinned_bytes(path, expected):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw


def load_inputs(o2_receipt=O2_RECEIPT, lp_receipt=LP_RECEIPT):
    """Authenticate the two files and implementations before building any LP."""
    sources = [frontier.validate_dev_path(p) for p in (o2_receipt, lp_receipt)]
    _pinned_bytes(frontier.__file__, FRONTIER_SHA256)
    _pinned_bytes(lp.__file__, LOWER_BOUND_SHA256)
    if (lp.FIFO, lp.DT, lp.SLEW, lp.ACCEL, lp.BRAKE, lp.HORIZON, lp.PREHISTORY) != (
            6, 0.05, 0.5, 3.0, 6.0, 157, 70):
        raise ValueError("unexpected O2 LP configuration")
    panel = json.loads(_pinned_bytes(sources[0], O2_SHA256), object_pairs_hook=lp._receipt_object)
    published = json.loads(_pinned_bytes(sources[1], LP_SHA256))
    groups, world_digest, audit = lp._dev_classes(panel, historical_reproduction=False)
    groups = list(groups)
    if (published["sha256"] != canonical_digest({k: v for k, v in published.items() if k != "sha256"})
            or published["input_receipt_sha256"] != O2_SHA256
            or published["module_sha256"] != LOWER_BOUND_SHA256
            or published["information_clock_version"] != lp.INFORMATION_CLOCK_VERSION
            or published["input_world_digest"] != world_digest
            or published["input_class_audit"] != audit or audit["legacy_clock"]
            or audit["matching_input_digests"] != {"without_ER": 43, "with_ER": 43}
            or len(groups) != 43 or panel["N"] != 84
            or [[r.root_id for r in g] for g in groups] != [c["root_ids"] for c in published["per_class"]]):
        raise ValueError("Turn-16 receipt linkage or current-clock class verification failed")
    return panel, published, groups


def _ceiling_and_delivery(root, fifo_ticks):
    """The prefix affects both the running cap and the earliest possible sight."""
    running = list(accumulate(root.b0_motion.speed_mps[:lp.HORIZON], max))
    caps = [running[0]] + [running[max(0, t - fifo_ticks)] for t in range(lp.HORIZON - 1)]
    station = 0.0
    for t in range(lp.HORIZON - 1):
        if station >= root.reveal_m - lp.STATION_TOL:
            return caps, max(root.hazard_onset_tick, t) + root.lag
        station += lp.DT * (caps[t] + caps[t + 1]) / 2
    return caps, lp.HORIZON - 1


def _q(value):
    return Fraction.from_float(float(value))


def _verify_primal(matrix, rhs, costs, bounds, point):
    """Check the original serialized LP independently of the reconstruction."""
    if matrix.shape != (len(rhs), len(point)) or len(costs) != len(point) or len(bounds) != len(point):
        raise ValueError("inconsistent primal dimensions")
    for i, (lo, hi) in enumerate(bounds):
        if not _q(lo) <= point[i] <= _q(hi):
            raise ArithmeticError(f"primal violates original box {i}")
    for row, limit in enumerate(rhs):
        lhs = sum(_q(matrix.data[k]) * point[matrix.indices[k]]
                  for k in range(matrix.indptr[row], matrix.indptr[row + 1]))
        if lhs > _q(limit):
            raise ArithmeticError(f"primal violates original inequality {row}")
    return sum((_q(c) * point[i] for i, c in enumerate(costs) if c), Fraction())


class _TightLP(lp._LP):
    """Reuse the sealed dynamics and hinges with a local, explicit actuator clock."""

    def __init__(self, fifo_ticks):
        super().__init__()
        if type(fifo_ticks) is not int or fifo_ticks not in (0, 6):
            raise ValueError("expected zero or six queued commands")
        self.fifo_ticks = fifo_ticks
        self.plans = []
        self.hinges = []
        self.ties = []
        self.equality_rows = set()

    def plan(self, root, caps, gear_hull):
        speed, accel = super().plan(root, caps, gear_hull)
        # In the pinned plan, FIFO affects only the first six acceleration
        # boxes. Reopen them locally, retaining slew from a[-1] = 0.
        if self.fifo_ticks == 0:
            for i in accel[:lp.FIFO]:
                self.bounds[i] = (-lp.BRAKE, lp.ACCEL)
            self.bounds[accel[0]] = (-lp.SLEW, lp.SLEW)
        self.plans.append((speed, accel))
        return speed, accel

    def nominal(self, root, caps, gear_hull):
        accel = super().nominal(root, caps, gear_hull)
        start = len(self.bounds) - lp.HORIZON - lp.PREHISTORY
        self.hinges.append((root.b0_motion, self.plans[-1][0], accel, start))
        return accel

    def equal_zero(self, terms):
        self.equality_rows.update((len(self.rhs), len(self.rhs) + 1))
        super().equal_zero(terms)

    def tie(self, left, right, issue_end):
        for t in range(min(len(left), self.fifo_ticks + issue_end)):
            self.ties.append((left[t], right[t]))
            self.equal_zero(((left[t], 1.0), (right[t], -1.0)))

    def _project(self, candidate):
        """Unify all tied accelerations before integrating any speed path."""
        point = list(map(_q, candidate))
        parent = list(range(len(point)))

        def find(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in self.ties:
            parent[find(i)] = find(j)
        dt, pedal = _q(lp.DT), _q(-1.0 / lp.BRAKE)
        zero = Fraction()
        for speed, accel in self.plans:
            point[speed[0]] = _q(self.bounds[speed[0]][0])
            for t, i in enumerate(accel):
                point[i] = zero if t < self.fifo_ticks else point[find(i)]
                point[speed[t + 1]] = point[speed[t]] + dt * point[i]
        for motion, speed, accel, start in self.hinges:
            for t, i in enumerate(speed):
                point[start + t] = max(zero, _q(motion.speed_mps[t]) - point[i])
            for t, i in enumerate(accel[:lp.PREHISTORY]):
                point[start + lp.HORIZON + t] = max(zero, pedal * point[i] - _q(motion.brake[t]))
        return point

    def _interior(self, matrix, rhs, costs, bounds):
        # Protect the projection from floating-point error without shrinking
        # dynamics, ties, fixed-prefix boxes or the hinge epigraphs.
        inner, limits = bounds.copy(), rhs.copy()
        for speed, accel in self.plans:
            for variables in (speed[self.fifo_ticks + 1:], accel[self.fifo_ticks:]):
                inner[variables.start:variables.stop, 0] += INTERIOR_MARGIN
                inner[variables.start:variables.stop, 1] -= INTERIOR_MARGIN
        for row in range(len(limits)):
            if row not in self.equality_rows and all(
                    costs[j] == 0 for j in matrix.indices[matrix.indptr[row]:matrix.indptr[row + 1]]):
                limits[row] -= INTERIOR_MARGIN
        result = linprog(costs, A_ub=matrix, b_ub=limits, bounds=inner, method="highs-ipm",
                         options={"primal_feasibility_tolerance": 1e-9,
                                  "dual_feasibility_tolerance": 1e-9})
        if not result.success:
            raise RuntimeError(f"interior O2 LP failed: {result.message}")
        return self._project(result.x)

    def certify(self, *, primal=True):
        matrix = csr_matrix((self.data, self.indices, self.indptr), dtype=np.float64,
                            shape=(len(self.rhs), len(self.bounds)))
        matrix.sum_duplicates()
        rhs, costs, bounds = (np.asarray(v, dtype=np.float64)
                              for v in (self.rhs, self.costs, self.bounds))
        result = linprog(costs, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs",
                         options={"primal_feasibility_tolerance": lp.SOLVER_PRIMAL_TOLERANCE})
        if not result.success:
            raise RuntimeError(f"original O2 LP failed: {result.message}")
        lower = lp._exact_dual(matrix, rhs, costs, bounds, result.ineqlin.marginals)
        if abs(lower - _q(result.fun)) >= TOLERANCE:
            raise ArithmeticError("numerical objective disagrees with exact dual")
        record = dict(dual_fraction_str=str(lower), inequality_rows=len(rhs),
                      variable_boxes=len(bounds), acceleration_ties=len(self.ties))
        if primal:
            point = self._interior(matrix, rhs, costs, bounds)
            upper = _verify_primal(matrix, rhs, costs, bounds, point)
            if lower > upper:
                raise ArithmeticError("exact lower bound exceeds verified primal")
            record["primal_fraction_str"] = str(upper)
        return record


def solve_class(roots, *, fifo_ticks, shared, gear_hull=True):
    """Certify one class sum. Gear-free is a dual-only sensitivity."""
    roots = sorted(roots, key=lambda r: r.root_id)
    if not roots or len({r.root_id for r in roots}) != len(roots):
        raise ValueError("expected distinct nonempty roots")
    if any(r.horizon != lp.HORIZON or r.b0_motion.prehistory_ticks != lp.PREHISTORY for r in roots):
        raise ValueError("expected 157 samples and 70 prehistory ticks")
    if len({frontier.pre_decision_info_key(r, (), lp.DECISION_TICK) for r in roots}) != 1:
        raise ValueError("roots do not form a single current-clock information class")
    problem = _TightLP(fifo_ticks)
    nominal, delivery = {}, {}
    for root in roots:
        i = root.root_id
        caps, delivery[i] = _ceiling_and_delivery(root, fifo_ticks)
        nominal[i] = problem.nominal(root, caps, gear_hull)
        occupied = frontier._occupation(root)
        if occupied is None:
            continue
        entry, end = occupied
        far = root.hazard_far_m + frontier._offset(root, entry) + root.half + root.margin_m
        maximum = fsum((caps[t] + caps[t + 1]) * 0.5 * lp.DT for t in range(entry))
        if maximum >= far - lp.STATION_TOL:
            raise ValueError(f"unexpected pass-before relaxation on r{i}")
        speed, accel = problem.plan(root, caps, gear_hull)
        problem.tie(accel, nominal[i], delivery[i])
        for t in range(entry, end + 1):
            near = root.hazard_near_m + frontier._offset(root, t) - root.half - root.margin_m
            terms = ((speed[k], lp.DT * (0.5 if k in (0, t) else 1.0)) for k in range(t + 1))
            problem.le(terms if t else (), near + lp.FRONT_TOL)
    if shared:
        for left, right in combinations(roots, 2):
            i, j = left.root_id, right.root_id
            split = min(frontier._history_split(left, right), delivery[i], delivery[j])
            problem.tie(nominal[i], nominal[j], split)
    return dict(problem.certify(primal=gear_hull), optimistic_delivery_ticks=list(delivery.values()))


def outward(pair, places):
    """Floor and ceil on the exact decimal grid before encoding JSON numbers."""
    lo, hi = pair
    if not isinstance(lo, Fraction) or not isinstance(hi, Fraction) or lo > hi or places < 0:
        raise ValueError("expected ordered rational endpoints and nonnegative precision")
    scale = 10**places
    return [floor(lo * scale) / scale, ceil(hi * scale) / scale]


def _interval(pair):
    return dict(exact=list(map(str, pair)), outward_8dp=outward(pair, 8),
                outward_6dp=outward(pair, 6))


def _difference(left, right):
    return left[0] - right[1], left[1] - right[0]


def _interaction(bounds):
    prices = {d: _difference(bounds[d, "shared_tight"], bounds[d, "independent_tight"])
              for d in (0, 6)}
    delta = _difference(prices[6], prices[0])
    if min(prices[0][0], prices[6][0]) <= 0:
        raise ArithmeticError("sharing price positivity was not certified")
    ratio = prices[6][0] / prices[0][1], prices[6][1] / prices[0][0]
    return dict(P_share={str(d): _interval(p) for d, p in prices.items()},
                interaction=_interval(delta), amplification_ratio_interval=_interval(ratio),
                exceeds_2x=ratio[0] > 2)


def _factorial_correction(panel, groups):
    """Replay all 320 substitutions and intersect the successful masks per root."""
    roots = sorted((r for group in groups for r in group), key=lambda r: r.root_id)
    audit = frontier.m_safe_discrepancy_audit(roots)
    if canonical_digest(audit) != canonical_digest(panel["m_safe_discrepancy_audit"]):
        raise ValueError("factorial replay disagrees with O2 receipt")
    order = audit["factorial_attribution_summary"]["factor_order"]
    both = {"brake_response", "actuation_delay"}
    categories = {frozenset(both): "jointly_necessary",
                  frozenset(["brake_response"]): "brake_only_necessary",
                  frozenset(["actuation_delay"]): "delay_only_necessary",
                  frozenset(): "neither_individually_necessary_or_unresolved"}
    by_category = {key: [] for key in categories.values()}
    multiple, unresolved, alternatives = [], [], []
    for row in audit["roots"]:
        rid = row["root_id"]
        replay = row["factorial_attribution"]
        successful = [{factor for i, factor in enumerate(order) if mask & (1 << i)}
                      for mask in range(1 << len(order))
                      if replay["combinations_safe_mask"] & (1 << mask)]
        necessary = set.intersection(*successful) if successful else set()
        by_category[categories[frozenset(necessary & both)]].append(rid)
        if not successful:
            unresolved.append(rid)
        elif min(map(len, successful)) > 1:
            if both not in successful:
                raise ValueError("expected a sufficient brake-response and delay pair")
            multiple.append(rid)
        if rid == 57:
            alternatives = replay["minimal_sufficient_sets"]
    counts = {k: len(v) for k, v in by_category.items()}
    expected = dict(jointly_necessary=14, brake_only_necessary=2, delay_only_necessary=1,
                    neither_individually_necessary_or_unresolved=3)
    if (counts != expected or len(multiple) != 15 or unresolved != [20, 51]
            or list(map(set, alternatives)) != [{"brake_response", "actor_dimensions"}, both]):
        raise ValueError("unexpected Turn-16 necessary factors")
    return dict(**counts, root_ids_by_category=by_category, multiple_substitutions_required=multiple,
                unresolved_root_ids=unresolved, r57_alternative_minimal_sufficient_sets=alternatives,
                total_replays=audit["factorial_attribution_summary"]["total_replays"],
                interpretation=(
                    "All 15 multiple-substitution roots admit brake response plus actuation delay. "
                    "Only 14 require both in every successful combination. On r57 brake response "
                    "also succeeds with actor dimensions. r20 and r51 remain unresolved. "
                    "This establishes sufficiency in the hybrid replay model only."))


def _bank_brackets(panel, published):
    """Separate the published six-tick LP-to-bank brackets from the LP optima."""
    brackets = {}
    for branch in ("without_ER", "with_ER"):
        nominal = panel["regimes"][frontier.R7][branch]["curve"][-1]["U_shared_bank"]
        gear = panel["causal_gear_uncertainty_sensitivity"][branch]["U_shared_bank_gear_robust"]
        brackets[branch] = {}
        for key, name, upper in (("C_shared", "shared_tight", nominal),
                                 ("C_shared_gear", GEAR_FREE, gear)):
            lower = Fraction(published["variants"][name]["dual_fraction_str"])
            brackets[branch][key] = outward((lower, _q(upper)), 6)
    return brackets


def _analysis_commit():
    revision = frontier._analysis_commit()
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("expected a full HEGEL_CODE_COMMIT or git HEAD")
    return revision


def _certify_panel(groups, published):
    """Sum the class objectives exactly and normalize by roots, never by classes."""
    rows = [dict(root_ids=c["root_ids"], pre_decision_info_digest=c["pre_decision_info_digest"])
            for c in published["per_class"]]
    bounds, variants = {}, {}
    for d in (6, 0):
        clock_variants = {}
        for name in PRIMARY + ((GEAR_FREE,) if d == 0 else ()):
            lower, upper = Fraction(), Fraction()
            for i, group in enumerate(groups):
                reference = published["per_class"][i]
                check = solve_class(group, fifo_ticks=d, shared=name != "independent_tight",
                                    gear_hull=name != GEAR_FREE)
                dual = Fraction(check["dual_fraction_str"])
                if d == 6:
                    expected = Fraction(reference["dual_verification"][name]["dual_fraction_str"])
                    check["absolute_difference_from_published"] = str(abs(expected - dual))
                    if abs(expected - dual) >= TOLERANCE:
                        raise ArithmeticError(f"six-tick {name} mismatch on {reference['root_ids']}")
                lower += dual
                if name != GEAR_FREE:
                    upper += Fraction(check["primal_fraction_str"])
                rows[i].setdefault(str(d), {})[name] = check
            lower /= published["N"]
            if d == 6 and abs(lower - Fraction(published["variants"][name]["dual_fraction_str"])) >= TOLERANCE:
                raise ArithmeticError(f"six-tick mean mismatch for {name}")
            if name == GEAR_FREE:
                clock_variants[name] = dict(dual_fraction_str=str(lower), rational_dual_lower_bound_mean=float(lower))
            else:
                bounds[d, name] = lower, upper / published["N"]
                clock_variants[name] = _interval(bounds[d, name])
        variants[str(d)] = clock_variants
    return rows, variants, _interaction(bounds)


def compute_actuation_interaction(o2_receipt=O2_RECEIPT, lp_receipt=LP_RECEIPT):
    """Build the publication receipt exclusively from the pinned Turn-16 inputs."""
    panel, published, groups = load_inputs(o2_receipt, lp_receipt)
    commit = _analysis_commit()
    correction = _factorial_correction(panel, groups)
    measured = [r.b0_emg_trace["actuation_delay_ticks"] for g in groups for r in g if r.b0_emg_trace]
    if measured != [0] * 51:
        raise ValueError("unexpected measured actuator clock")
    rows, variants, theorem = _certify_panel(groups, published)
    if not theorem["exceeds_2x"]:
        raise ArithmeticError("actuation amplification above two was not certified")
    assumptions = lp.model_embedding_assumptions()
    brackets = _bank_brackets(panel, published)
    receipt = dict(
        schema=SCHEMA, N=panel["N"], class_count=len(groups), partition=panel["archive"]["partition"],
        python_version=platform.python_version(), numpy_version=np.__version__, scipy_version=scipy.__version__,
        published_lp_environment=dict(numpy_version=published["numpy_version"],
                                      scipy_version=published["scipy_version"]),
        module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), analysis_executable_commit=commit,
        source_o2_receipt_sha256=O2_SHA256, source_lp_receipt_sha256=LP_SHA256,
        causal_frontier_o2_sha256=FRONTIER_SHA256, shared_lower_bound_o2_sha256=LOWER_BOUND_SHA256,
        information_clock_version=lp.INFORMATION_CLOCK_VERSION, input_class_audit=published["input_class_audit"],
        input_world_digest=published["input_world_digest"],
        scope_and_assumptions=dict(
            scope=("Two-sided bounds for the four represented finite longitudinal LPs only. "
                   "They omit 2D lateral intervention, rear and completion constraints and full CARLA dynamics."),
            clocks=("The original observation delays and brake response model are fixed. Issue t applies "
                    "at t+d and first affects speed at t+d+1. Six queued commands are zero at d=6. "
                    "At d=0 the first acceleration is slew limited relative to zero."),
            measured_B0_emg_zero_fifo_traces=len(measured),
            horizon_samples=lp.HORIZON, prehistory_ticks=lp.PREHISTORY, dt_s=lp.DT,
            acceleration_bounds_mps2=[-lp.BRAKE, lp.ACCEL], slew_mps2_per_tick=lp.SLEW,
            decision_tick=lp.DECISION_TICK,
            **{k: assumptions[k] for k in ("information", "tight", "nonanticipativity", "gear_hull",
                                           "shared_tight_gear_free", "objective", "emergency", "dropped")}),
        certificate_method=dict(
            dual=published["dual_method"], solver="scipy.optimize.linprog/highs",
            primal_solver="scipy.optimize.linprog/highs-ipm",
            primal=("HiGHS IPM on a shrunken interior. Project tied accelerations by union-find, integrate "
                    "speeds and hinge costs over exact binary64 fractions and check every original CSR "
                    "inequality and box before evaluating the objective."),
            interior_margin=INTERIOR_MARGIN, six_tick_absolute_tolerance_exclusive=str(TOLERANCE),
            aggregation=("Per-class fractions are sums. Divide by 84 for each mean. Subtract intervals "
                         "using opposite endpoints and divide positive price intervals the same way. "
                         "Exact endpoints are fraction strings. Decimal endpoints round outwards.")),
        variants=variants, per_class=rows, **theorem,
        outward_rounded_6dp_brackets=brackets,
        display_6dp={branch: [f"{low:.6f} <= {name}* <= {high:.6f}" for name, (low, high) in values.items()]
                     for branch, values in brackets.items()},
        bracket_basis=("Published six-tick tight and gear-free dual lower bounds paired with "
                       "R7 nominal and gear-robust shared action-bank upper witnesses, respectively."),
        empirical_interpretation=(
            "The Turn-15 ecf3dc7 V5 burden of 0.05062264 is about 23.9% above the six-tick "
            "shared lower bound, with a larger zero-queue gap. Proximity to the engineering "
            "budget does not establish an empirical causal floor. The bounded recovery search "
            "found no verified way across the remaining budget gap."),
        factorial_attribution_correction=correction,
        gear_model_conditioning_note=(
            "_gear_training() uses leave-one-family-out cells keyed strictly by "
            "(1[g_t >= 1], ceil(v_t / 2)). Neither control nor grade enters the key."),
        simulator_rollouts_executed=0, controller_edit_authorized=False)
    return dict(receipt, sha256=canonical_digest(receipt))
