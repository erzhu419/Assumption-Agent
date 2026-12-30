"""Fast finite-grid and exact arithmetic regressions for the shared runner."""

import math
import sys
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

# The pytest console script places this directory on sys.path in a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bound_and_lift.core import (
    ARM_NAMES, ArmRunResult, BoxBound, BoxSpec, BudgetLedger, Candidate, CertStatus,
    EvalResult, ResourceCutRow, ViolationCert, engine, run_all_arms, run_arm,
    verify_cuts_against_oracle,
)
from bound_and_lift.core.interval import (
    S, Z, frac, pi_box, rijke_one_port_contour_cut, rijke_witness_and_objective_check,
    root, sq, verified_conic_lower_bound, verify_lyapunov_interval,
)
from bound_and_lift.core.stats import (
    empirical_crossover_threshold, evaluate_heldout_price_predictions,
    exact_survival_expected_tests, factorial_interaction, format_arm_summary_markdown,
    paired_max_t_bootstrap, proposition_b_counts, proposition_c_survival_curve,
    stronger_top_mq_mass,
)

sys.path.pop(0)

VERIFIED = CertStatus.VERIFIED
NUMERICAL = CertStatus.NUMERICAL
UNKNOWN = CertStatus.UNKNOWN


def test_contour_and_witness():
    cut = rijke_one_port_contour_cut()
    assert cut["certified_base_root"] and cut["n_edge_boxes"] == 512
    assert 0.457 < cut["max_base_ratio_sq"] < 0.458
    assert cut["modulus_excluded"] == [1, 9]
    assert cut["excluded_ports"] == [1, 2, 8, 9]
    assert cut["b2_floors_milli"] == [1077, 254, 132, 94, 81, 90, 127, 267, 982]
    witness = rijke_witness_and_objective_check()
    assert witness["certified"] and witness["alpha_upper_bound"] == -0.01
    assert witness["min_dominance_margin_scaled"] > 0.74
    assert witness["objective_enclosure"] == [536.448, 553.984]
    assert witness["units"] == "W/kg"


def test_interval_arithmetic_and_lyapunov_rejections():
    third = frac(Fraction(-1, 3))
    assert third[0] * 3 < -S < third[1] * 3
    assert sq((-2 * S, S)) == (0, 4 * S)
    assert root(frac(2))[0] ** 2 <= 2 * S**2 <= root(frac(2))[1] ** 2
    lo, hi = pi_box().x
    assert 3141592653589793238462600 < lo <= hi < 3141592653589793238462700
    with pytest.raises(ArithmeticError):
        Z().inv()
    with pytest.raises(ValueError):
        root(frac(-1))
    assert verify_lyapunov_interval([[frac(-1)]]) == (True, 1.0)
    for a in (frac(1), frac(0), (-3 * S, S)):
        assert not verify_lyapunov_interval([[a]])[0]
    with pytest.raises(ValueError):
        verify_lyapunov_interval([[(S, -S)]])


def test_exact_conic_lower_bound():
    # Minimize x + 2y with x+y=1, y>=.1, 0<=x,y<=1. Optimum is 11/10.
    lp = dict(c=[1, 2], A=[[1, 1]], b=[1], G=[[0, 1]], h=[Decimal("0.1")],
              ell=[0, 0], u=[1, 1], y=[1], s=[1])
    result = verified_conic_lower_bound(**lp)
    assert result["valid"] and result["lower_bound_exact"] == "11/10"
    assert result["lower_bound"] <= Fraction(11, 10) < math.nextafter(result["lower_bound"], math.inf)
    # An arbitrary equality dual is legal. Its negative residual needs the upper endpoint.
    assert verified_conic_lower_bound(**{**lp, "y": [2]})["lower_bound_exact"] == "1/10"
    for changes in ({"s": [-1]}, {"u": [-1, 1]}, {"c": [1, 3], "u": [1, math.inf]},
                    {"b": [math.nan]}, {"ell": [0]}, {"G": [[1]]}):
        assert not verified_conic_lower_bound(**{**lp, **changes})["valid"]
    free = {**lp, "ell": [-math.inf, 0], "u": [math.inf, 1]}
    assert verified_conic_lower_bound(**free)["valid"]
    # The float .1 differs from the exact decimal .1, even on an unbounded coordinate.
    free.update(c=[0.1, "1.1"], y=[".1"])
    assert not verified_conic_lower_bound(**free)["valid"]


def test_soc_dual_checks_every_block_exactly():
    def check(s, blocks=None):
        return verified_conic_lower_bound(
            [5], [], [], [[1]] + [[0]] * (len(s) - 1), [1] + [0] * (len(s) - 1),
            [0], [2], [], s, cone="soc", soc_blocks=blocks,
        )

    assert check([5, 3, 4])["lower_bound_exact"] == "5"
    assert check([5, 3, 4, 2, 1], [3, 2])["valid"]
    assert not check([5, 3, "4.00000000000000000001"])["valid"]
    assert not check([5, 3, 4, -2, 1], [3, 2])["valid"]
    assert not check([5, 3, 4, 2, 1], [3])["valid"]


OPTIONS = dict(instance_id="grid", seed=12, cpu_deadline_sec=0.5)
CENTER = ("center",)
SIDE = ("side",)
WEAK = ("weak",)
BLIND = ("blind",)


class Grid:
    """Two base settings per support. None denotes an unstable physical mode."""

    arena_id = "finite-LCO"
    model_version = "grid-1"
    units = "J"
    no_solution_floor = -100.0
    upper = {"empty": 100, "improve": 90, "repair": 80, "tie": 12, "dead": 3}
    scores = {
        "empty": {(): None, WEAK: None},
        "improve": {(): 5, SIDE: 8},
        "repair": {(): None, WEAK: None, BLIND: None, SIDE: 10, CENTER: 12},
        "tie": {(): 9},
        "dead": {(): 3},
    }

    def __init__(self):
        self.proofs = []
        self.bound_calls = []
        self.hints = []
        self.draws = []

    def get_boxes(self):
        return [
            BoxSpec(key, key, bound, VERIFIED, tuple(self.scores[key]), metadata={"counts": {}})
            for key, bound in self.upper.items()
        ]

    def compute_box_bound(self, box, resource_rows, rng):
        self.bound_calls.append((box.box_id, tuple(r.row_id for r in resource_rows)))
        rng.random()  # Must not perturb candidate sampling.
        if not resource_rows:
            return box.initial_upper_bound, box.upper_bound_status
        assert all(r.status == VERIFIED and r.box_id == box.box_id for r in resource_rows)
        can_cover = any(
            all(sum(row.coeffs.get(j, 0) for j in support) >= row.rhs for row in resource_rows)
            for support in box.supports
        )
        # Any effective repair in this box must pay 68 off the gross ceiling of 80.
        value = box.initial_upper_bound - 68 if can_cover else -math.inf
        return BoxBound(value, VERIFIED, "exact cover", (value, value), 0.0)

    def sample_candidate(self, box, support, rng, ranking_hint=None):
        counts = box.metadata["counts"]
        i = counts.get(support, 0)
        if i == 2:
            return None
        counts[support] = i + 1
        self.draws.append(rng.random())
        self.hints.append((box.box_id, support, ranking_hint))
        return Candidate(box.box_id, support, (float(i),), {j: 1.0 for j in support})

    def evaluate(self, candidate, extract_cert=True):
        key, support = candidate.box_id, candidate.support
        score = self.scores[key][support]
        cert = None
        if score is None and extract_cert and candidate.is_null:
            cert = ViolationCert(
                "LCO", key, (), (0.2 + 1j,), {"center": 10, "side": 1, "weak": 20},
                (CENTER, SIDE, WEAK), (WEAK,), (), VERIFIED, 1e-9,
            )
        cost = 68 if key == "repair" and support else 0
        objective = math.nan if score is None else score - candidate.x[0]
        return EvalResult(f"{key}/{support}/{candidate.x}", objective, objective + cost,
                          cost, True, score is not None, VERIFIED, cert)

    def prove_resource_rows(self, candidate, cert):
        self.proofs.append(candidate.box_id)
        row = ResourceCutRow("floor", candidate.box_id, 0.0, {"center": 1, "side": 1},
                             1.0, VERIFIED, "exact resource floor", 0.0)
        return row, replace(row, row_id="unsafe", status=NUMERICAL)

    def run_feasible_first(self, deadline_sec, rng):
        assert 0 < deadline_sec <= OPTIONS["cpu_deadline_sec"]
        for support in ((), SIDE):
            candidate = Candidate("improve", support, (0.0,), {j: 1.0 for j in support})
            yield candidate, self.evaluate(candidate, extract_cert=False)

    def run_domain_rival(self, deadline_sec, rng, initial_bounds):
        assert 0 < deadline_sec <= OPTIONS["cpu_deadline_sec"]
        self.rival_bounds = initial_bounds
        candidate = Candidate("repair", CENTER, (0.0,), {"center": 1.0})
        ev = self.evaluate(candidate)
        ledger = BudgetLedger(deadline_sec, n_evals=1, n_lift_evals=1)
        return ArmRunResult("D_domain_rival", "", 0, ev.objective, ev.candidate_id,
                            None, None, ev.objective, True, ledger, first_feasible_cpu_sec=0)

    def oracle_best_for_box(self, box):
        # Enumerate independently of the search, its bounds, certificates, and sampler.
        return max((v - x for v in self.scores[box.box_id].values()
                    if v is not None for x in (0, 1)), default=-math.inf)


def test_all_ten_equal_budget_arms():
    arena = Grid()
    runs = run_all_arms(arena, **OPTIONS, initial_frozen_incumbent=0.0)
    oracle = {b.box_id: arena.oracle_best_for_box(b) for b in arena.get_boxes()}
    assert tuple(runs) == ARM_NAMES and len(runs) == 10
    for name, result in runs.items():
        assert result.arm == name and result.instance_id == "grid" and result.seed == 12
        ledger = result.ledger
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == OPTIONS["cpu_deadline_sec"]
        assert ledger.total_wall_sec > 0 and not result.extra["timed_out"]
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals > 0
        assert result.feasible and result.extra["returned_status"] == VERIFIED
        audit = verify_cuts_against_oracle(result, oracle)
        assert audit["n_checked"] == ledger.n_cuts
        assert audit["n_false_cuts"] == audit["n_invalid_bounds"] == 0
        assert ledger.n_false_cut_flags == 0

    full = runs["M_full"]
    assert full.best_verified_value == full.returned_value == 12
    assert full.returned_value > runs["B1_null_only"].returned_value
    assert full.returned_value > runs["B3_blacklist"].returned_value
    assert runs["B1_null_only"].ledger.n_lift_evals == 0
    assert "repair" in runs["B3_blacklist"].extra["blacklisted_box_ids"]
    assert not runs["B3_blacklist"].cuts
    assert full.ledger.n_resource_rows == len(full.resource_rows) == 2
    assert full.ledger.n_cuts_before_first_feasible == 1
    assert full.cuts[0].box_id == "empty" and full.cuts[0].upper_bound == -math.inf
    assert full.cuts[0].timestamp_cpu_sec < full.first_feasible_cpu_sec
    assert full.cuts[0].proof_method == "exact cover"
    assert full.cuts[0].relaxation_residual == 0
    assert full.ledger.proof_sec > 0 and full.ledger.cert_sec > 0
    assert full.ledger.relaxation_sec > 0 and full.ledger.opt_overhead_sec > 0
    assert full.ledger.eval_base_sec > 0 and full.ledger.eval_lift_sec > 0
    assert set(full.pruned_box_ids) == {"dead", "empty"}
    assert any(t["box_id"] == "tie" for t in full.trace)
    assert [t["objective"] for t in full.trace if t["box_id"] == "improve"][:2] == [5, 8]

    frozen = runs["M_frozen_inc"]
    assert frozen.returned_value == 12 and frozen.resource_rows
    assert frozen.counterfactual_pruned_box_ids == ["dead"]
    assert "dead" not in frozen.pruned_box_ids
    assert runs["P_feasible_first"].returned_value == 8
    assert arena.rival_bounds == arena.upper and runs["D_domain_rival"].returned_value == 12
    assert runs["D_domain_rival"].ledger.relaxation_sec > 0

    summary = format_arm_summary_markdown({"grid": runs})
    assert summary.count("\n") == 11 and "| `M_full` | 1 | 12 | 100.0%" in summary


@pytest.mark.parametrize("arm", ARM_NAMES[:8])
def test_ablation_switches_and_sampler_stream(arm):
    arena = Grid()
    result = run_arm(arena, arm, **OPTIONS)
    bound = arm.startswith(("M_", "A1_"))
    route = arm.startswith(("M_", "A2_"))
    feedback = arm in {"M_full", "M_frozen_inc"}
    assert bool(arena.bound_calls) == bound
    assert bool(arena.proofs) == bool(result.resource_rows) == feedback
    assert (result.ledger.proof_sec > 0) == feedback
    assert bool(result.ledger.cert_sec) == route
    assert arena.draws == list(np.random.default_rng(OPTIONS["seed"]).random(len(arena.draws)))
    repairs = [s for key, s, _ in arena.hints if key == "repair" and s]
    if route:
        assert repairs[:2] == [CENTER, SIDE]
        assert set(repairs) == {CENTER, SIDE}
        assert any(hint and hint["center"] == 10 for _, _, hint in arena.hints)
    elif arm in {"B2_flat_joint", "A1_bound_only"}:
        assert set(repairs) == {CENTER, WEAK, BLIND, SIDE}
        assert all(hint is None for _, _, hint in arena.hints)
    if not bound:
        assert not result.cuts
    if not feedback:
        assert not any(rows for _, rows in arena.bound_calls)


@pytest.mark.parametrize("numerical_bound", [False, True])
def test_numerical_comparisons_keep_boxes_live(numerical_bound):
    class Shadow(Grid):
        upper = {"best": 20, "low": 2}
        scores = {"best": {(): 15}, "low": {(): 2}}

        def get_boxes(self):
            boxes = super().get_boxes()
            if numerical_bound:
                boxes[1].upper_bound_status = NUMERICAL
            return boxes

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            return ev if numerical_bound else replace(ev, status=NUMERICAL)

    result = run_arm(Shadow(), "M_full", **OPTIONS)
    assert result.returned_value == 15 and not result.pruned_box_ids
    assert result.ledger.n_cuts == 0 and result.ledger.n_shadow_cuts == 1
    assert result.cuts[0].shadow_only and result.cuts[0].box_id == "low"
    assert result.cuts[0].status == NUMERICAL
    assert any(t["box_id"] == "low" for t in result.trace)
    assert verify_cuts_against_oracle(result, {})["n_checked"] == 0
    if numerical_bound:
        assert result.best_verified_value == 15 and result.best_numerical_value is None
    else:
        assert result.best_verified_value is result.best_verified_witness_id is None
        assert result.best_numerical_value == 15
        assert result.best_numerical_candidate.box_id == "best"
        assert result.extra["returned_status"] == NUMERICAL
    opt_in = run_arm(Shadow(), "M_full", **OPTIONS, allow_numerical_shadow_pruning=True)
    assert opt_in.pruned_box_ids == ["low"] and opt_in.cuts[0].shadow_only


def test_oracle_distinguishes_invalid_bounds_from_actual_false_cuts():
    run = run_arm(Grid(), "M_full", **OPTIONS)
    dead = next(c for c in run.cuts if c.box_id == "dead")
    assert dead.incumbent_value == 5 < run.returned_value
    with pytest.raises(KeyError):
        verify_cuts_against_oracle(run, {})
    for optimum, false in [(5, 0), (6, 1)]:
        report = verify_cuts_against_oracle(run, {"dead": optimum, "empty": -math.inf})
        assert report["invalid_bounds"] == [dead.cut_id]
        assert report["n_false_cuts"] == run.ledger.n_false_cut_flags == false


def test_h_failure_and_unknown_are_not_incumbents():
    class Unsolved(Grid):
        upper = {"a": 20}
        scores = {"a": {(): 15}}

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            return replace(ev, status=UNKNOWN) if candidate.x[0] else replace(ev, h_ok=False)

    run = run_arm(Unsolved(), "M_full", **OPTIONS)
    assert not run.feasible and run.returned_value == Unsolved.no_solution_floor
    assert run.best_verified_value is run.best_numerical_value is None
    assert run.ledger.n_failures == run.ledger.n_unknowns == 1
    assert run.first_feasible_cpu_sec is None and not run.cuts
    for nonfinite in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError, match="finite"):
            EvalResult("bad", nonfinite, 1, 0, True, True, VERIFIED)


def test_cut_channels_are_independent():
    class Mixed(Grid):
        upper = {"num": 20, "proof": 16, "middle": 10, "low": 2}
        scores = {"num": {(): 18}, "proof": {(): 12}, "middle": {(): 9}, "low": {(): 2}}

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            return replace(ev, status=NUMERICAL) if candidate.box_id == "num" else ev

    run = run_arm(Mixed(), "M_full", **OPTIONS)
    assert run.best_verified_value == 12 and run.returned_value == 18
    assert run.extra["returned_status"] == NUMERICAL
    assert set(run.pruned_box_ids) == {"middle", "low"}
    for cut in run.cuts:
        if not cut.shadow_only:
            assert cut.incumbent_value == 12
            assert cut.incumbent_witness_id == run.best_verified_witness_id
    assert run.ledger.n_shadow_cuts == 3


def test_frozen_threshold_keeps_ties_and_reports_the_live_alternative():
    result = run_arm(Grid(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=12)
    assert result.returned_value == 12
    assert set(result.pruned_box_ids) == {"dead", "empty"}
    assert not result.counterfactual_pruned_box_ids
    assert all(c.upper_bound < c.incumbent_value == 12 for c in result.cuts)
    assert all(c.incumbent_witness_id == "external:L0" for c in result.cuts)


def test_blacklist_radius_distinguishes_nearby_and_separate_bases():
    small = run_arm(Grid(), "B3_blacklist", **OPTIONS, enable_blacklist_radius=0.01)
    large = run_arm(Grid(), "B3_blacklist", **OPTIONS, enable_blacklist_radius=1.1)
    assert small.returned_value == 12 > large.returned_value
    assert ("repair", (1.0,)) in large.extra["blacklisted_regions"]
    assert not large.pruned_box_ids and not large.cuts


def test_certified_support_exhaustion_and_unverified_hints():
    class Exclusions(Grid):
        upper = {"empty": 100, "repair": 80}

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                status = VERIFIED if candidate.box_id == "empty" else NUMERICAL
                ev.violation_cert = replace(
                    ev.violation_cert, status=status, excluded_supports=((), CENTER),
                    compatible_supports=(),
                )
            return ev

    run = run_arm(Exclusions(), "M_no_res_fb", **OPTIONS)
    assert run.pruned_box_ids == ["empty"] and run.returned_value == 12
    assert run.cuts[0].notes.startswith("Certified infeasible")
    assert run.cuts[0].incumbent_witness_id is None
    assert not run.resource_rows


def test_precomputed_rows_are_scoped_and_deduplicated():
    class Cached(Grid):
        upper = {"repair": 80}
        prove_resource_rows = None

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                row = ResourceCutRow("cached", "repair", 0, {"center": 1, "side": 1},
                                     1, VERIFIED, "cover", 0)
                ev.violation_cert.resource_rows = (
                    row, replace(row, box_id="other", row_id="foreign"),
                    replace(row, status=UNKNOWN, row_id="unproven"),
                )
            return ev

    arena = Cached()
    full = run_arm(arena, "M_full", **OPTIONS)
    assert full.ledger.n_resource_rows == 1
    assert arena.bound_calls == [("repair", ()), ("repair", ("cached",))]
    assert not run_arm(Cached(), "M_no_res_fb", **OPTIONS).resource_rows


def test_indivisible_late_work_cannot_improve_solution(monkeypatch):
    class Clock:
        now = 0.0

        def process_time(self):
            return self.now

        def perf_counter(self):
            return self.now * 2

    clock = Clock()
    monkeypatch.setattr(engine, "time", clock)

    class Timed(Grid):
        upper = {"improve": 90}

        def compute_box_bound(self, *args):
            clock.now += 0.125
            return super().compute_box_bound(*args)

        def evaluate(self, candidate, extract_cert=True):
            clock.now += 0.25
            return super().evaluate(candidate, extract_cert)

        def run_feasible_first(self, deadline_sec, rng):
            clock.now += 0.125
            yield from super().run_feasible_first(deadline_sec, rng)

    result = run_arm(Timed(), "M_full", **OPTIONS)
    assert result.extra["timed_out"] and "improve" in result.extra["frontier"]
    assert result.returned_value == 5 and result.first_feasible_cpu_sec == 0.375
    assert result.ledger.total_cpu_sec == 0.5
    assert result.ledger.overrun_cpu_sec == 0.125 and result.ledger.total_wall_sec == 1.25
    assert result.ledger.relaxation_sec == result.ledger.eval_lift_sec == 0.125
    assert result.ledger.eval_base_sec == 0.25 and result.ledger.n_evals == 1
    zero = run_arm(Timed(), "M_full", **{**OPTIONS, "cpu_deadline_sec": 0})
    assert not zero.feasible and zero.ledger.total_cpu_sec == 0 and not zero.trace
    streamed = run_arm(Timed(), "P_feasible_first", **OPTIONS)
    assert streamed.returned_value == 5 and streamed.extra["timed_out"]
    assert streamed.first_feasible_cpu_sec == 0.375 and streamed.ledger.n_evals == 1
    assert streamed.ledger.total_cpu_sec == 0.5 and streamed.ledger.overrun_cpu_sec == 0.125


def test_proposition_b_exact_counts_and_survival():
    counts = proposition_b_counts(24, 4, 3, 6, 2)
    assert (counts["Z"], counts["C"]) == (216, 8)
    assert counts["N"] == {"M_full": 32, "A1_bound_only": 864,
                            "A2_cert_routing": 192, "B2_flat_joint": 5184}
    assert list(counts["mean_leaf_tests"].values()) == [16.5, 432.5, 96.5, 2592.5]
    assert list(counts["query_ratios"].values()) == [1, 27, 6, 162]
    for n in range(1, 35):
        for marked in range(1, n + 1):
            assert exact_survival_expected_tests(n, marked) == Fraction(n + 1, marked + 1)
    posterior = [0.1, 0.2, 0.4, 0.3]
    assert stronger_top_mq_mass(posterior, 0, 1) == 0
    assert stronger_top_mq_mass(posterior, 2, 1) == Fraction(7, 10)
    assert stronger_top_mq_mass(posterior, 2, 2) == Fraction(9, 10)
    assert stronger_top_mq_mass(posterior, 3, 2) == 1


def test_proposition_c_thresholds_and_heldout_predictions():
    assert empirical_crossover_threshold(10, 1, 0, 0) == 10
    crossing = empirical_crossover_threshold(1, 1.9, 0, 0)
    assert crossing == 10 / 19
    assert empirical_crossover_threshold(10, 1, 0, 1) is None
    predictions = evaluate_heldout_price_predictions(crossing, 1, 1.9, 0, 0, [0, crossing, 1])
    assert predictions["accuracy"] == 1
    assert [r["predicted"] for r in predictions["predictions"]] == ["M", "tie", "P"]
    reverse = evaluate_heldout_price_predictions(
        2, [0, 0], [0, 0], [3, 5], [1, 1], [1, 3, 5], m_fails_more=False,
    )
    assert reverse["accuracy"] == 2 / 3
    curve = proposition_c_survival_curve(
        {"b": 6, "a": 5, "c": 3}, {"a": 5, "b": 4, "c": 2}, [3, 5, 6], delta=2,
    )
    assert [row["S"] for row in curve] == [2, 1, 0]
    assert all(row["lower"] <= row["S"] <= row["upper"] for row in curve)
    with pytest.raises(ValueError, match="below"):
        proposition_c_survival_curve([1], [2], [0])


def test_paired_max_t_common_draws_and_signs():
    scores = {"a": [2, 3, 5, 7, 11, 13], "b": [1, 3, 3, 4, 6, 9], "c": [4, 1, 3, 5, 9, 8]}
    contrasts = [("a", "b"), ("a", "c")]
    result = paired_max_t_bootstrap(scores, contrasts, n_boot=200, seed=9)
    assert result == paired_max_t_bootstrap(scores, contrasts, n_boot=200, seed=9)
    diff = np.array([[a - b, a - c] for a, b, c in zip(*scores.values())])
    mean = diff.mean(axis=0)
    se = diff.std(axis=0, ddof=1) / math.sqrt(6)
    # Independent draw-by-draw calculation of the simultaneous critical value.
    rng = np.random.default_rng(9)
    maxima, one_sided = [], []
    for _ in range(200):
        draw = diff[rng.integers(6, size=6)]
        errors = draw.std(axis=0, ddof=1) / math.sqrt(6)
        t = (draw.mean(axis=0) - mean) / np.where(errors == 0, se, errors)
        maxima.append(max(abs(t)))
        one_sided.append(max(t))
    critical = sorted(maxima)[189]
    assert result["critical_value"] == pytest.approx(critical)
    for j, key in enumerate(contrasts):
        row = result["contrasts"][key]
        assert row["mean_diff"] == mean[j] and row["se"] == pytest.approx(se[j])
        assert row["ci"] == pytest.approx((mean[j] - critical * se[j], mean[j] + critical * se[j]))
        assert row["p_max_t"] == (1 + sum(t >= mean[j] / se[j] for t in one_sided)) / 201
    assert result["contrasts"]["a", "b"]["p_sign"] == {"one_sided": 1 / 32, "two_sided": 1 / 16}


def test_paired_zero_variance_and_interaction():
    result = paired_max_t_bootstrap(
        {"a": [3] * 4, "b": [1] * 4}, [("a", "a"), ("a", "b"), ("b", "a")],
    )["contrasts"]
    assert result["a", "a"]["p_max_t"] == result["b", "a"]["p_max_t"] == 1
    assert result["a", "a"]["p_sign"] == {"one_sided": 1, "two_sided": 1}
    assert result["a", "b"]["ci"] == (2, 2) and result["a", "b"]["se"] == 0
    assert result["a", "b"]["p_max_t"] == 1 / 10001
    interaction = factorial_interaction([9, 7, 8], [4, 3, 5], [5, 4, 3], [2, 2, 2])
    assert interaction["ci"] == (2, 2) and interaction["interaction"] == 2
    assert interaction["p_sign"] == {"one_sided": 1 / 8, "two_sided": 1 / 4}
    varying = factorial_interaction([9, 7, 9], [4, 3, 5], [5, 4, 3], [2, 2, 2])
    assert varying["interaction"] == 7 / 3
    assert varying["ci"][0] < varying["interaction"] < varying["ci"][1]
