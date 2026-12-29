"""Continuous shared-prefix lower bounds for the offline O2 v2 DEV model.

Each class is a separate LP. The reported bound is the sum of its exact
box-dual values across classes divided by the number of roots. HiGHS primal
objectives are numerical cross-checks. See model_embedding_assumptions for
the conditions under which the numerical LP relaxes the longitudinal model.
"""

from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, combinations
import json
from math import ceil, fsum, isfinite
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from .canonical import canonical_digest
from .causal_frontier_o2 import (
    ACCEL, BRAKE, DT, EPS, FIFO, INFORMATION_CLOCK_VERSION, R7, SLEW,
    _history_split, _occupation, _offset, pre_decision_info_key, root_from_receipt,
    validate_dev_path, verify_o2_v2_receipt_consistency,
)

SCHEMA = "o2-shared-lp-lower-bound/1"
HORIZON, PREHISTORY, DECISION_TICK = 157, 70, 40
GEAR_THRESHOLD = 6.0
STATION_TOL = 1e-8
FRONT_TOL = 1e-9
SOLVER_PRIMAL_TOLERANCE = 1e-8
CLASS_GAP_LIMIT = 1e-13
# Accept pre-repair class digests only in this immutable historical export.
_LEGACY_SHA256 = "e5b2500855c2648b65e378353e9ebf77bffe105e58808ca328531f9bedecc8ee"
_DEV_PARTITIONS = ("dev_criticality", "discover", "dev_stress")
_VARIANTS = {
    "independent_loose": dict(shared=False, tight=False, gear_hull=False),
    "shared_loose": dict(shared=True, tight=False, gear_hull=False),
    "independent_tight": dict(shared=False, tight=True, gear_hull=True),
    "shared_tight": dict(shared=True, tight=True, gear_hull=True),
    "shared_tight_gear_free": dict(shared=True, tight=True, gear_hull=False),
}


def _receipt_object(pairs):
    """Reject ambiguous JSON keys and non-DEV labels even in nested records."""
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key in O2 receipt")
    if (("partition" in record and record["partition"] not in _DEV_PARTITIONS)
            or record.get("regime") == "T"):
        raise ValueError("FIREWALL_VIOLATION: non-DEV record")
    return record


def _exact_dual(matrix, rhs, costs, bounds, marginals):
    """For y <= 0, y*b + min_{l<=z<=u} (c - A.T*y)*z bounds min c*z.

    Start from the very same binary64 CSR coefficients supplied to HiGHS.
    Even the reduced costs and their signs are computed in rational arithmetic.
    """
    lam = np.minimum(marginals, 0.0)
    reduced = [Fraction.from_float(float(c)) for c in costs]
    value = Fraction()
    for row in np.flatnonzero(lam):
        y = Fraction.from_float(float(lam[row]))
        value += y * Fraction.from_float(float(rhs[row]))
        for k in range(matrix.indptr[row], matrix.indptr[row + 1]):
            reduced[matrix.indices[k]] -= y * Fraction.from_float(float(matrix.data[k]))
    for cost, (lower, upper) in zip(reduced, bounds, strict=True):
        if cost:
            value += cost * Fraction.from_float(float(upper if cost < 0 else lower))
    return value


class _LP:
    """Sparse inequality rows, including both directions of each equality."""

    def __init__(self):
        self.costs, self.bounds = [], []
        self.data, self.indices, self.indptr, self.rhs = [], [], [0], []

    def variables(self, count, box, cost=0.0):
        start = len(self.bounds)
        self.bounds.extend([box] * count)
        self.costs.extend([cost] * count)
        return range(start, start + count)

    def le(self, terms, rhs):
        for column, coefficient in terms:
            self.indices.append(column)
            self.data.append(coefficient)
        self.indptr.append(len(self.data))
        self.rhs.append(rhs)

    def equal_zero(self, terms):
        self.le(terms, 0.0)
        self.le(((i, -c) for i, c in terms), -0.0)

    def tie(self, left, right, issue_end):
        for t in range(min(len(left), FIFO + issue_end)):
            self.equal_zero(((left[t], 1.0), (right[t], -1.0)))

    def plan(self, root, caps, gear_hull):
        v = self.variables(HORIZON, (0.0, root.speed_limit))
        a = self.variables(HORIZON - 1, (-BRAKE, ACCEL))
        self.bounds[v[0]] = (caps[0], caps[0])
        slope = 0.0
        if gear_hull and root.high_brake < BRAKE and root.speed_limit > GEAR_THRESHOLD:
            slope = (BRAKE - root.high_brake) / (root.speed_limit - GEAR_THRESHOLD)
        for t in range(HORIZON - 1):
            self.bounds[v[t + 1]] = (0.0, caps[t + 1])
            if slope:
                self.le(((v[t], slope), (a[t], -1.0)), BRAKE * (1.0 + slope) + EPS)
            if t < FIFO:
                self.bounds[a[t]] = (0.0, 0.0)
            self.equal_zero(((v[t + 1], 1.0), (v[t], -1.0), (a[t], -DT)))
            if t:
                self.le(((a[t], 1.0), (a[t - 1], -1.0)), SLEW)
                self.le(((a[t], -1.0), (a[t - 1], 1.0)), SLEW)
        return v, a

    def nominal(self, root, caps, gear_hull):
        v, a = self.plan(root, caps, gear_hull)
        loss = self.variables(HORIZON, (0.0, root.speed_limit), 1.0 / (HORIZON * root.v_ref))
        pedal = self.variables(PREHISTORY, (0.0, 1.0), 1.0 / HORIZON)
        for t in range(HORIZON):
            self.le(((v[t], -1.0), (loss[t], -1.0)), -root.b0_motion.speed_mps[t])
            if t < PREHISTORY:
                self.le(((a[t], -1.0 / BRAKE), (pedal[t], -1.0)), root.b0_motion.brake[t])
        return a

    def solve(self):
        matrix = csr_matrix((self.data, self.indices, self.indptr),
                            shape=(len(self.rhs), len(self.costs)), dtype=np.float64)
        matrix.sum_duplicates()
        rhs, costs, bounds = (np.asarray(x, dtype=np.float64)
                              for x in (self.rhs, self.costs, self.bounds))
        ans = linprog(costs, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs",
                      options={"primal_feasibility_tolerance": SOLVER_PRIMAL_TOLERANCE})
        if not ans.success:
            raise RuntimeError(f"HiGHS failed to solve the O2 class LP: {ans.message}")
        primal = float(ans.fun)
        if not isfinite(primal):
            raise AssertionError("nonfinite HiGHS primal objective")
        dual = _exact_dual(matrix, rhs, costs, bounds, ans.ineqlin.marginals)
        # Compare before rounding the dual, including differences smaller than one ulp.
        delta = dual - Fraction.from_float(primal)
        if abs(delta) >= CLASS_GAP_LIMIT:
            raise AssertionError(f"solver objective disagrees with dual: primal={primal}, dual={dual}")
        return primal, dict(dual_fraction_str=str(dual), absolute_duality_gap=float(abs(delta)),
                            dual_minus_solver_primal_excess=float(max(0, delta)))


def _ceiling_and_delivery(root, tight):
    """Speed upper bounds at the sample endpoints and optimistic issue tick D."""
    speed = root.b0_motion.speed_mps
    onset = root.hazard_onset_tick
    if not tight:
        caps = [speed[0]] + [root.speed_limit] * (HORIZON - 1)
        if not root.speed_limit:
            return caps, onset + root.lag if root.reveal_m <= EPS else HORIZON - 1
        sight = ceil((root.reveal_m - EPS) / (root.speed_limit * DT))
        return caps, max(onset, sight) + root.lag

    running = list(accumulate(speed[:HORIZON], max))
    caps = [speed[0]] + [running[max(0, t - FIFO)] for t in range(HORIZON - 1)]
    station = 0.0
    for t in range(HORIZON - 1):
        if station >= root.reveal_m - STATION_TOL:
            return caps, max(onset, t) + root.lag
        station += DT * (caps[t] + caps[t + 1]) / 2
    return caps, HORIZON - 1


def _solve(roots, *, shared, tight, gear_hull):
    lp = _LP()
    nominal, delivery, skipped = {}, {}, []
    for root in roots:
        i = root.root_id
        caps, delivery[i] = _ceiling_and_delivery(root, tight)
        nominal[i] = lp.nominal(root, caps, gear_hull)
        interval = _occupation(root)
        if interval is None:
            continue
        entry, end = interval
        far = root.hazard_far_m + _offset(root, entry) + root.half + root.margin_m
        max_station = fsum((caps[t] + caps[t + 1]) * 0.5 * DT for t in range(entry))
        if max_station >= far - STATION_TOL:
            skipped.append(i)
            continue

        v, a = lp.plan(root, caps, gear_hull)
        lp.tie(a, nominal[i], delivery[i])
        for t in range(entry, end + 1):
            near = root.hazard_near_m + _offset(root, t) - root.half - root.margin_m
            # Eliminate station by trapezoidal integration. x[0] is identically zero.
            terms = ((v[k], DT * (0.5 if k in (0, t) else 1.0)) for k in range(t + 1))
            lp.le(terms if t else (), near + FRONT_TOL)

    if shared:
        for left, right in combinations(roots, 2):
            i, j = left.root_id, right.root_id
            split = min(_history_split(left, right), delivery[i], delivery[j])
            lp.tie(nominal[i], nominal[j], split)
    primal, certificate = lp.solve()
    return primal, certificate, skipped


def solve_class(roots):
    """Solve all five variants for one pre-decision equivalence class."""
    if (DT, FIFO, BRAKE, ACCEL, SLEW, EPS) != (0.05, 6, 6.0, 3.0, 0.5, 1e-10):
        raise ValueError("O2 dynamics have changed since the /1 LP specification")
    roots = sorted(roots, key=lambda r: r.root_id)
    ids = [r.root_id for r in roots]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected distinct nonempty O2 roots")
    if any(r.horizon != HORIZON or r.b0_motion.prehistory_ticks != PREHISTORY for r in roots):
        raise ValueError("expected O2 horizon 157 and prehistory 70")
    digests = {canonical_digest(pre_decision_info_key(r, (), DECISION_TICK)) for r in roots}
    if len(digests) != 1:
        raise ValueError("inconsistent pre-decision information digests within class")

    row = dict(root_ids=ids, pre_decision_info_digest=digests.pop(),
               pass_before_skipped_roots={}, dual_verification={})
    for name, variant in _VARIANTS.items():
        primal, certificate, skipped = _solve(roots, **variant)
        row[name + "_sum"] = primal
        row["dual_verification"][name] = certificate
        level = "tight" if variant["tight"] else "loose"
        if row["pass_before_skipped_roots"].setdefault(level, skipped) != skipped:
            raise AssertionError("pass-before depends only on the speed ceiling")
    row["shared_tight_dual_sum"] = float(Fraction(
        row["dual_verification"]["shared_tight"]["dual_fraction_str"]))
    return row


def _summarize(rows, n):
    variants = {}
    for name, settings in _VARIANTS.items():
        checks = [row["dual_verification"][name] for row in rows]
        dual = sum(Fraction(c["dual_fraction_str"]) for c in checks) / n
        variants[name] = dict(
            **settings, role="sensitivity" if name == "shared_tight_gear_free" else "canonical",
            solver_primal_mean=fsum(row[name + "_sum"] for row in rows) / n,
            solver_primal_tolerance=SOLVER_PRIMAL_TOLERANCE,
            rational_dual_lower_bound_mean=float(dual), dual_fraction_str=str(dual),
            dual_minus_solver_primal_max_excess=max(
                c["dual_minus_solver_primal_excess"] for c in checks),
            max_class_duality_gap=max(c["absolute_duality_gap"] for c in checks))
    return variants


def _dev_classes(panel, *, historical_reproduction):
    """Reconstruct classes from worlds alone, then audit both archived R7 partitions."""
    if (not isinstance(panel, dict) or panel.get("schema") != "o2-causal-frontier/2"
            or panel.get("version") != "o2-longitudinal/2"):
        raise ValueError("expected an O2 v2 frontier receipt")
    archive = panel.get("archive", {})
    if not isinstance(archive, dict) or archive.get("partition") not in _DEV_PARTITIONS:
        raise ValueError("FIREWALL_VIOLATION: expected a labelled DEV archive")
    records = panel["roots"]
    if (not isinstance(records, list) or not records
            or any(type(n) is not int or n != len(records) for n in (panel["N"], archive["roots"]))
            or any(type(r["root_id"]) is not int for r in records)
            or any(len({r[k] for r in records}) != len(records)
                   for k in ("root_id", "root_uid", "variant_uid"))):
        raise ValueError("incomplete or duplicate DEV roots")
    worlds = [{k: v for k, v in r.items() if k != "relaxation"}
              for r in sorted(records, key=lambda r: r["root_id"])]
    groups = {}
    for record in worlds:
        root = root_from_receipt(record)
        key = pre_decision_info_key(root, (), DECISION_TICK)
        groups.setdefault(key, []).append(root)
    current = {tuple(r.root_id for r in group): canonical_digest(key)
               for key, group in groups.items()}
    if panel["primary_regime"] != R7:
        raise ValueError("expected primary R7 regime")
    primary = panel["regimes"][panel["primary_regime"]]
    matches = {}
    for branch in ("without_ER", "with_ER"):
        classes = primary[branch]["equivalence_classes"]
        stored = {tuple(sorted(c["root_ids"])): c["pre_decision_info_digest"] for c in classes}
        if (len(classes) != len(current) or stored.keys() != current.keys()
                or any(type(i) is not int for c in classes for i in c["root_ids"])):
            raise ValueError(f"input {branch} class membership mismatch")
        matches[branch] = sum(stored[ids] == digest for ids, digest in current.items())
        expected = 0 if historical_reproduction else len(current)
        if matches[branch] != expected:
            raise ValueError(f"input {branch} class digest mismatch")
    audit = dict(legacy_clock=historical_reproduction, matching_input_digests=matches,
                 membership_verified=True, digest_source="recomputed from every member at tick 40")
    return groups.values(), canonical_digest(worlds), audit


def model_embedding_assumptions():
    """Necessary conditions for projecting an admissible policy into these LPs."""
    return dict(
        scope=("Model-specific longitudinal lower bound only; does not transfer automatically "
               "to the 2D/lateral CARLA plant or prove empirical CARLA infeasibility."),
        plant="o2-longitudinal/2 R7", hz=20, dt_s=DT, horizon_samples=HORIZON,
        prehistory_ticks=PREHISTORY, fifo_ticks=FIFO, decision_tick=DECISION_TICK,
        acceleration_bounds_mps2=[-BRAKE, ACCEL], max_slew_mps2_per_tick=SLEW,
        dynamics=("Both twins start at x[0]=0 and v[0]=B0[0]. Constant interval acceleration, "
                  "v[t+1]=v[t]+dt*a[t]>=0, x[t+1]=x[t]+dt*(v[t]+v[t+1])/2. "
                  "The first six pending accelerations are zero. Issue t applies at t+6. "
                  "Consecutive applied accelerations satisfy |delta a| <= 0.5."),
        information=("Deterministic acceleration commands depend on v_ref, observation delay, "
                     "prior commands, B0 speed, acceleration and occluder returns through t, "
                     "applied B0 brake, steer and gear through t-1 and delivered signals. "
                     "No other distinguishing cue, including future V5 gear, is available."),
        loose=("Constant whole-tape maximum B0 speed. Optimistic sight tick is "
               "ceil((reveal_m-EPS)/(dt*speed_limit)). All gears may brake at 6 m/s^2."),
        tight=("v[t+1] <= max(B0 speeds through max(0,t-FIFO)). Earliest sight uses "
               "trapezoidal displacement under these caps starting at launch speed."),
        gear_hull=("Canonical tight variants assume fixed V5-derived plant gear. For gear 0 "
                   "and vmax>6 the chord from (6,-6) to (vmax,-3.65) lies below the "
                   "piecewise acceleration floor. Retain the -6 floor everywhere."),
        shared_tight_gear_free=("O2-P1-01 sensitivity drops the chord. Every gear may brake at "
                                "6 m/s^2, covering uncertain gear with this authority bound "
                                "and unchanged acceleration commands and information model."),
        nonanticipativity=("D=max(hazard onset, earliest sight)+lag. Tie N/E for t<FIFO+D. "
                           "Within each tick-40 class shared variants tie every N pair for "
                           "t<FIFO+min(first exogenous history split,D_i,D_j). Relax other "
                           "ties even if actual delivery is later or indistinguishable."),
        emergency=("Every E twin must avoid contact throughout the horizon, including timeouts. "
                   "Linear obstacle interpolation gives connected occupancy between consecutive "
                   "occupied samples. If maximum entry station cannot clear the expanded far "
                   "edge, continuity requires staying behind throughout the first such interval. "
                   "Keep sampled near-edge inequalities with equality allowed. Omit E when "
                   "pass-before remains possible or no occupied sample exists."),
        objective=("Root mean of sum([B0 speed-v_N]_+)/(H*v_ref) over H samples plus "
                   "sum([-a_N/6-B0 brake]_+)/H over prehistory. Optimistic 1/6 normalization "
                   "undercharges effort when available braking is weaker."),
        dropped=["rear R and ER constraints", "completion and deadline", "later occupancy",
                 "between-sample collision constraints", "other obstacles", "steering costs"],
        tolerances=dict(loose_sight_m=EPS, tight_sight_and_pass_m=STATION_TOL,
                        gear_hull_mps2=EPS, front_m=FRONT_TOL, class_gap_limit=CLASS_GAP_LIMIT),
        arithmetic=("The exact fractions.Fraction dual in dual_fraction_str proves a rigorous "
                    "lower bound for the represented binary64 LP constraints and costs. "
                    "rational_dual_lower_bound_mean displays the rounded value. Embedding assumes "
                    "the projected dynamics, bounds and costs hold with these coefficients. "
                    "Simulation rounding and clipping are outside the certificate."),
        solver_objective=("solver_primal_mean sums HiGHS's floating-point primal objectives "
                          "across classes and divides by the root count. "
                          "solver_primal_tolerance controls primal "
                          "feasibility. It gives no exact objective enclosure. A tiny excess of "
                          "the rational dual over the reported primal (about 3.4e-15 on Turn-15) "
                          "is consistent with solver tolerance and leaves the lower bound valid."))


def compute_shared_lp(source, *, expected_input_sha256=None, historical_reproduction=False,
                      allow_synthetic=False, expected_archive_commit=None,
                      expected_analysis_commit=None):
    """Publish only after a byte pin and strict Stream A replay.

    Strict publication requires both commit pins and a Git worktree containing
    both commits. A staged tarball alone cannot authenticate the source blobs.
    The immutable Turn-15 export and reduced test fixtures have separate,
    mutually exclusive modes. Neither mode issues a publication receipt.
    """
    source = validate_dev_path(source)
    if type(historical_reproduction) is not bool or type(allow_synthetic) is not bool:
        raise ValueError("O2 mode flags must be boolean")
    if historical_reproduction and allow_synthetic:
        raise ValueError("historical and synthetic modes are mutually exclusive")
    strict_publication = not (historical_reproduction or allow_synthetic)
    if strict_publication and expected_input_sha256 is None:
        raise ValueError("expected_input_sha256 is required for publication")
    raw = source.read_bytes()
    input_sha = sha256(raw).hexdigest()
    if expected_input_sha256 is not None and (not isinstance(expected_input_sha256, str)
                                              or input_sha != expected_input_sha256.lower()):
        raise ValueError("input receipt SHA-256 mismatch")
    if historical_reproduction and input_sha != _LEGACY_SHA256:
        raise ValueError("historical reproduction requires the immutable Turn-15 SHA-256")
    panel = json.loads(raw, object_pairs_hook=_receipt_object)
    if not isinstance(panel, dict):
        raise ValueError("expected an O2 v2 frontier receipt")
    verification = None
    if strict_publication:
        if expected_archive_commit is None:
            raise ValueError("publication requires expected_archive_commit")
        if expected_analysis_commit is None:
            raise ValueError("publication requires expected_analysis_commit")
        mode = "strict_publication"
        verification = verify_o2_v2_receipt_consistency(
            panel, strict_publication=True, expected_archive_commit=expected_archive_commit,
            expected_analysis_commit=expected_analysis_commit, require_clean_commit_blob=True)
        producer_digest = panel["provenance"]["input_world_digest"]
    else:
        mode = ("historical_stale_clock_reproduction" if historical_reproduction
                else "synthetic_non_publication")
        producer_digest = canonical_digest(panel["roots"])
    groups, world_digest, audit = _dev_classes(panel, historical_reproduction=historical_reproduction)
    rows = [solve_class(group) for group in groups]
    variants = _summarize(rows, panel["N"])
    receipt = dict(
        schema=SCHEMA, mode=mode, N=panel["N"], class_count=len(rows),
        partition=panel["archive"]["partition"],
        input_consistency_verification=verification,
        input_receipt_sha256=input_sha, input_world_digest=world_digest,
        input_world_digest_basis="canonical_digest of roots sorted by root_id, excluding relaxation",
        world_digest_mapping=dict(
            producer_input_world_digest=producer_digest,
            producer_digest_source=("provenance.input_world_digest" if strict_publication
                                    else "canonical_digest(roots)"),
            normalized_lp_input_world_digest=world_digest),
        module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scipy_version=scipy.__version__, numpy_version=np.__version__,
        solver="scipy.optimize.linprog/highs",
        dual_method=("For A z <= b use y=min(inequality marginals,0). Evaluate "
                     "y^T b + min_box (c-A^T y)^T z exactly over binary64 coefficients. "
                     "Class fractions are sums and variant fractions are root means."),
        information_clock_version=INFORMATION_CLOCK_VERSION, input_class_audit=audit,
        model_embedding_assumptions=model_embedding_assumptions(),
        variants=variants,
        dual_minus_solver_primal_max_excess=max(
            v["dual_minus_solver_primal_max_excess"] for v in variants.values()),
        max_class_duality_gap=max(v["max_class_duality_gap"] for v in variants.values()),
        shared_tight_with_rear_r_slack_note=(
            "The per_class sums relax all rear constraints. Rear R slack is unrestricted "
            "and unpriced. No rear feasibility or minimum safe gap is certified."),
        per_class=rows)
    receipt["sha256"] = canonical_digest(receipt)
    return receipt
