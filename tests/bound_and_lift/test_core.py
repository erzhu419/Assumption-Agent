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
    CutLogEntry, EvalResult, ResourceCutRow, ViolationCert, engine, run_all_arms, run_arm,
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
from bound_and_lift.core.types import DelegateEvent, FrozenIncumbentWitness, RefinementResult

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


def test_conic_proof_normalizes_numpy_integers_nested_in_fractions():
    result = verified_conic_lower_bound(
        [0], [], [], [[0], [0]], [-1, 1], [0], [0], [],
        [0, Fraction(np.int64(2**32))], cone="soc",
    )
    assert result["valid"] is False
    assert "outside second-order cone" in result["reason"]
    small = Fraction(np.int32(1), np.int32(2**16))
    lp = verified_conic_lower_bound([small], [], [], [], [], [small], [small], [], [])
    assert lp["valid"] and lp["lower_bound_exact"] == "1/4294967296"


OPTIONS = dict(instance_id="grid", seed=12, cpu_deadline_sec=0.5)
CENTER = ("center",)
SIDE = ("side",)
WEAK = ("weak",)
BLIND = ("blind",)
FROZEN = FrozenIncumbentWitness(
    12, "verified-center", Candidate("repair", CENTER, (0.0,), {"center": 1.0}), "grid-1",
)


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
                            None, None, ev.objective, True, ledger, first_feasible_cpu_sec=0,
                            best_verified_candidate=candidate)

    def run_static_rival(self, deadline_sec, rng, initial_bounds):
        return self.run_domain_rival(deadline_sec, rng, initial_bounds)

    def run_static_routed_rival(self, deadline_sec, rng, initial_bounds, *, instance_id, seed):
        assert (instance_id, seed) == (OPTIONS["instance_id"], OPTIONS["seed"])
        return self.run_domain_rival(deadline_sec, rng, initial_bounds)

    def oracle_best_for_box(self, box):
        # Enumerate independently of the search, its bounds, certificates, and sampler.
        return max((v - x for v in self.scores[box.box_id].values()
                    if v is not None for x in (0, 1)), default=-math.inf)


def test_all_sixteen_equal_budget_arms():
    arena = Grid()
    runs = run_all_arms(arena, **OPTIONS, initial_frozen_incumbent=replace(FROZEN, value=0.0))
    oracle = {b.box_id: arena.oracle_best_for_box(b) for b in arena.get_boxes()}
    support_oracle = {(box, s): -math.inf if value is None else value
                      for box, scores in arena.scores.items() for s, value in scores.items()}
    assert tuple(runs) == ARM_NAMES and len(runs) == 16
    assert ARM_NAMES[:11] == (
        "B1_null_only", "B2_flat_joint", "B3_blacklist", "A1_bound_only", "A2_cert_routing",
        "M_full", "M_no_res_fb", "M_frozen_inc", "P_feasible_first", "D_domain_rival", "D_static",
    )
    assert ARM_NAMES[11:] == ("A0_scheduler_only", "A0_cuts_only", "A1_bound_cuts",
                              "A2_routing_cuts", "D_static_routed")
    for name, result in runs.items():
        assert result.arm == name and result.instance_id == "grid" and result.seed == 12
        delegated = name in {"D_static", "D_static_routed", "D_domain_rival", "P_feasible_first"}
        assert result.extra["support_accounting_mode"] == ("streamed_partial" if delegated else "complete")
        ledger = result.ledger
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == OPTIONS["cpu_deadline_sec"]
        assert ledger.total_wall_sec > 0 and not result.extra["timed_out"]
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals > 0
        assert result.feasible and result.extra["returned_status"] == VERIFIED
        assert result.returned_candidate == result.best_verified_candidate
        assert arena.evaluate(result.returned_candidate).objective == result.returned_value
        audit = verify_cuts_against_oracle(result, oracle, support_oracle)
        assert audit["n_checked"] == ledger.n_cuts
        assert audit["n_support_checked"] == ledger.n_support_cuts
        assert audit["n_unaudited_support_cuts"] == 0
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
    assert summary.count("\n") == 17 and "| `M_full` | 1 | 12 | 100.0%" in summary


@pytest.mark.parametrize("arm,method", [
    ("D_static", "run_static_rival"), ("D_static_routed", "run_static_routed_rival"),
])
def test_run_all_arms_skips_only_the_missing_static_rival(monkeypatch, arm, method):
    monkeypatch.delattr(Grid, method)
    arena = Grid()
    assert tuple(run_all_arms(arena, **OPTIONS)) == tuple(a for a in ARM_NAMES if a != arm)
    with pytest.raises(ValueError, match=method):
        run_arm(arena, arm, **OPTIONS)


def test_public_arm_boundaries_reset_proof_work_once_unless_opted_out():
    class Cached(Grid):
        resets = 0

        def reset_proof_cache(self):
            self.resets += 1
            self.proofs.clear()

    arena = Cached()
    run_all_arms(arena, **OPTIONS)
    assert arena.resets == len(ARM_NAMES) and not arena.proofs
    run_arm(arena, "M_full", **OPTIONS)
    assert arena.resets == len(ARM_NAMES) + 1 and arena.proofs
    run_arm(arena, "B1_null_only", reset_caches=False, **OPTIONS)
    assert arena.resets == len(ARM_NAMES) + 1 and arena.proofs


@pytest.mark.parametrize("arm", ARM_NAMES[:8] + ARM_NAMES[11:15])
def test_ablation_switches_and_sampler_stream(arm):
    arena = Grid()
    result = run_arm(arena, arm, **OPTIONS)
    bound = arm.startswith(("M_", "A1_"))
    route = arm.startswith(("M_", "A2_"))
    feedback = arm in {"M_full", "M_frozen_inc", "A0_cuts_only", "A1_bound_cuts", "A2_routing_cuts"}
    assert bool(arena.bound_calls) == bound
    assert bool(arena.proofs) == bool(result.resource_rows) == feedback
    assert (result.ledger.proof_sec > 0) == feedback
    assert bool(result.ledger.cert_sec) == (route or feedback)
    sampler = np.random.default_rng(np.random.SeedSequence([OPTIONS["seed"], 3]))
    assert arena.draws == list(sampler.random(len(arena.draws)))
    repairs = [s for key, s, _ in arena.hints if key == "repair" and s]
    if route:
        if feedback:
            assert repairs[:2] == [CENTER, SIDE]
            assert set(repairs) == {CENTER, SIDE}
        else:
            assert repairs[:3] == [WEAK, CENTER, SIDE]
            assert set(repairs) == {WEAK, CENTER, SIDE, BLIND}
        assert any(hint and hint["center"] == 10 for _, _, hint in arena.hints)
    elif feedback:
        assert set(repairs) == {CENTER, SIDE}
        assert all(hint is None for _, _, hint in arena.hints)
    elif arm in {"B2_flat_joint", "A1_bound_only", "A0_scheduler_only"}:
        assert set(repairs) == {CENTER, WEAK, BLIND, SIDE}
        assert all(hint is None for _, _, hint in arena.hints)
    if not bound:
        assert not result.cuts
    if not feedback:
        assert not any(rows for _, rows in arena.bound_calls)
        assert not result.support_cuts and result.ledger.n_support_cuts == 0
    else:
        assert {(cut.box_id, cut.support) for cut in result.support_cuts} == {
            ("empty", WEAK), ("repair", WEAK), ("repair", BLIND),
        }


def test_bound_scheduler_and_rival_use_distinct_role_seeds():
    class Draws(Grid):
        def compute_box_bound(self, box, resource_rows, rng):
            self.bound_calls.append(rng.random())
            return box.initial_upper_bound, box.upper_bound_status

        def run_feasible_first(self, deadline_sec, rng):
            self.draws.append(rng.random())
            return ()

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            return self.run_feasible_first(deadline_sec, rng)

    def stream(role):
        return np.random.default_rng(np.random.SeedSequence([OPTIONS["seed"], role]))

    arena = Draws()
    run_arm(arena, "D_domain_rival", **OPTIONS)
    run_arm(arena, "P_feasible_first", **OPTIONS)
    assert arena.bound_calls == list(stream(1).random(len(arena.upper)))
    assert arena.draws == [stream(4).random()] * 2
    pairs = [(box.box_id, s) for box in arena.get_boxes() for s in box.supports]
    stream(2).shuffle(pairs)
    joint = run_arm(arena, "B2_flat_joint", **OPTIONS)
    assert [(t["box_id"], t["support"]) for t in joint.trace[:len(pairs)]] == pairs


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
    assert [t["objective"] for t in result.trace if t["box_id"] == "low"] == [2, 1]
    assert verify_cuts_against_oracle(result, {})["n_checked"] == 0
    if numerical_bound:
        assert result.best_verified_value == 15 and result.best_numerical_value is None
    else:
        assert result.best_verified_value is result.best_verified_witness_id is None
        assert result.best_numerical_value == 15
        assert result.best_numerical_candidate.box_id == "best"
        assert result.returned_candidate == result.best_numerical_candidate
        assert result.extra["returned_status"] == NUMERICAL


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


def test_oracle_catches_false_support_cut_only_with_its_own_optimum():
    arena = Grid()
    arena.upper = {"repair": 80}
    arena.support_bound = lambda box, s, rows: (-math.inf, VERIFIED) if s == CENTER else None
    run = run_arm(arena, "A1_bound_only", **OPTIONS)
    _assert_false_center_cut(run)


@pytest.mark.parametrize("source", ["certificate", "compatible", "row"])
def test_oracle_catches_verified_exclusion_of_optimal_support(source, clock):
    class Faulty(Grid):
        upper = {"repair": 80}

        def get_boxes(self):
            return [replace(box, scope_fingerprint="local") for box in super().get_boxes()]

        def evaluate(self, candidate, extract_cert=True):
            clock.now += 1 / 32
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                # Isolate the faulty decision from Grid's usual WEAK and BLIND exclusions.
                ev.violation_cert = replace(
                    ev.violation_cert, scope_fingerprint="local",
                    compatible_supports=(WEAK, BLIND, SIDE) if source == "compatible" else None,
                    excluded_supports=(CENTER,) if source == "certificate" else (),
                )
            return ev

        def prove_resource_rows(self, candidate, cert):
            if source != "row":
                return ()
            row, _ = super().prove_resource_rows(candidate, cert)
            return (replace(row, scope_fingerprint="local", excluded_supports=(CENTER,)),)

    run = run_arm(Faulty(), "M_full", **OPTIONS)
    assert run.ledger.n_resource_rows == int(source == "row")
    assert run.trace[0]["excluded_supports"] == (CENTER,)
    _assert_false_center_cut(run)
    cut, = run.support_cuts
    assert cut.scope_fingerprint == "local" and cut.timestamp_cpu_sec == 1 / 32
    assert cut.incumbent_value == -math.inf and cut.incumbent_witness_id is None


def _assert_false_center_cut(run):
    assert run.returned_value == 10 and not run.cuts and run.ledger.n_support_cuts == 1
    cut, = run.support_cuts
    assert cut.box_id == "repair" and cut.support == CENTER and not cut.shadow_only
    assert cut.upper_bound == -math.inf and cut.status == VERIFIED and cut.proof_method
    mirror, = run.extra["support_cuts"]
    assert mirror["cut_id"] == cut.cut_id and mirror["support"] == CENTER
    oracle = {"repair": 12.}
    report = verify_cuts_against_oracle(run, oracle, {("repair", CENTER): 12.})
    assert report["n_checked"] == report["n_unaudited_support_cuts"] == 0
    assert report["n_support_checked"] == report["n_invalid_bounds"] == 1
    assert report["n_false_cuts"] == run.ledger.n_false_cut_flags == 1
    assert report["invalid_support_bounds"] == report["false_support_cuts"] == [cut.cut_id]
    assert report["false_cuts"] == [cut.cut_id]
    for missing in (None, {("repair", SIDE): 10.}):
        report = verify_cuts_against_oracle(run, oracle, missing)
        assert report["n_unaudited_support_cuts"] == 1
        assert report["n_support_checked"] == run.ledger.n_false_cut_flags == 0


def test_bound_then_certificate_and_row_log_one_support_cut():
    class Overlap(Grid):
        upper = {"repair": 80}
        scores = {"repair": {(): None, WEAK: None, CENTER: 12}}

        def support_bound(self, box, support, resource_rows):
            if not support:
                return BoxBound(-math.inf, VERIFIED, "null bound")

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if candidate.support == WEAK and extract_cert:
                ev.violation_cert = ViolationCert(
                    "failure", "repair", WEAK, (), {}, None, ((),), (), VERIFIED, 0.,
                )
            return ev

        def prove_resource_rows(self, candidate, cert):
            row, _ = super().prove_resource_rows(candidate, cert)
            return (replace(row, excluded_supports=cert.excluded_supports),)

    run = run_arm(Overlap(), "M_full", **OPTIONS)
    assert run.ledger.n_base_evals == 0 and run.returned_value == 12
    row, = run.resource_rows
    assert row.excluded_supports == ((),)
    assert run.ledger.n_support_cuts == len(run.extra["support_cuts"]) == 1
    cut, = run.support_cuts
    assert cut.support == () and cut.proof_method == "null bound"


def test_oracle_replays_legacy_support_dicts_and_skips_shadows():
    run = run_arm(Grid(), "B1_null_only", **OPTIONS)
    del run.support_cuts  # Replay a result written before the typed field existed.
    row = dict(box_id="repair", support=list(CENTER), upper_bound=-math.inf,
               incumbent_value=None, incumbent_witness_id=None)
    run.extra["support_cuts"] = [row, dict(row, shadow_only=True)]
    report = verify_cuts_against_oracle(run, {}, {("repair", CENTER): 12.})
    assert report["n_support_checked"] == report["n_invalid_bounds"] == 1
    assert report["n_false_cuts"] == run.ledger.n_false_cut_flags == 1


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
    assert run.returned_candidate is run.best_verified_candidate is None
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
    assert run.best_verified_candidate.box_id == "proof"
    assert run.returned_candidate.box_id == "num"
    assert run.extra["returned_status"] == NUMERICAL
    assert set(run.pruned_box_ids) == {"middle", "low"}
    for cut in run.cuts:
        if not cut.shadow_only:
            assert cut.incumbent_value == 12
            assert cut.incumbent_witness_id == run.best_verified_witness_id
    assert run.ledger.n_shadow_cuts == 3


def test_frozen_threshold_keeps_ties_and_reports_the_live_alternative():
    result = run_arm(Grid(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=FROZEN)
    assert result.returned_value == 12
    assert set(result.pruned_box_ids) == {"dead", "empty"}
    assert not result.counterfactual_pruned_box_ids
    assert all(c.upper_bound < c.incumbent_value == 12 for c in result.cuts)
    assert all(c.incumbent_witness_id == FROZEN.witness_id for c in result.cuts)
    disabled = run_arm(Grid(), "M_frozen_inc", **OPTIONS)
    assert disabled.extra["frozen_threshold_mode"] == "objective_pruning_disabled"
    assert disabled.pruned_box_ids == ["empty"]
    assert disabled.counterfactual_pruned_box_ids == ["dead"]
    for invalid in (12.0, replace(FROZEN, witness_id=" ")):
        with pytest.raises(ValueError, match="frozen"):
            run_arm(Grid(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=invalid)

    class Scoped(Grid):
        def get_boxes(self):
            return [replace(box, scope_fingerprint="other") for box in super().get_boxes()]

    with pytest.raises(ValueError, match="scope"):
        run_arm(Scoped(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=FROZEN)


def test_frozen_witness_rejects_invalid_values_at_construction():
    for value in (True, np.bool_(False), math.inf, -math.inf, math.nan, "12", None, 1j):
        with pytest.raises(ValueError, match="finite"):
            replace(FROZEN, value=value)


def test_frozen_witness_requires_feasibility_and_a_verified_lower_bound():
    class Numerical(Grid):
        def evaluate(self, candidate, extract_cert=True):
            assert not extract_cert
            return replace(super().evaluate(candidate, extract_cert), status=NUMERICAL)

    class Certifier(Numerical):
        def __init__(self, proof):
            super().__init__()
            self.proof = proof

        def certify_witness(self, candidate, ev):
            assert candidate == FROZEN.candidate and ev.objective == FROZEN.value
            return self.proof

    infeasible = Candidate("repair", (), (0.,), {})
    # Both rationals round to 12.0 in nearest mode. Neither claim is certified.
    below = Fraction(np.int64(12 * 2**56 - 1), np.int64(2**56))
    for arena, witness in (
        (Grid(), replace(FROZEN, value=13)),
        (Grid(), replace(FROZEN, value=12 + Fraction(1, 2**56))),
        (Certifier((VERIFIED, below, 0)), FROZEN),
        (Grid(), replace(FROZEN, candidate=infeasible)),
        (Grid(), replace(FROZEN, candidate=replace(FROZEN.candidate, box_id="missing"))),
        (Numerical(), FROZEN),
        (Certifier((UNKNOWN, 12, 0)), FROZEN),
        (Certifier((VERIFIED, math.nan, 0)), FROZEN),
        (Certifier((VERIFIED, 11, 0)), FROZEN),
    ):
        with pytest.raises(ValueError, match="frozen"):
            run_arm(arena, "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=witness)
        assert not arena.bound_calls


@pytest.fixture
def rijke_frozen_witness():
    from bound_and_lift.arenas.arena1a_rijke import RijkeArena, RijkeInstance

    arena = RijkeArena(RijkeInstance(.00045, .5))
    spec = next(b for b in arena.get_boxes() if b.metadata["L"] == 1.2
                and b.metadata["q_frac"][0] <= .3 <= b.metadata["q_frac"][1]
                and b.metadata["xi_f"][0] <= .25 <= b.metadata["xi_f"][1])
    candidate = Candidate(spec.box_id, (), (.3, .25), {})
    ev = arena.evaluate(candidate, False)
    status, lb, _ = arena.certify_witness(candidate, ev)
    assert status == VERIFIED and lb == pytest.approx(201.)
    return arena, FrozenIncumbentWitness(lb, ev.candidate_id, candidate, spec.scope_fingerprint)


def test_frozen_witness_rechecks_real_rijke_design_even_with_no_search_budget(rijke_frozen_witness):
    arena, witness = rijke_frozen_witness
    opts = dict(instance_id=arena.instance.instance_id, seed=0)
    for deadline in (0.5, 0.):
        with pytest.raises(ValueError, match="verified lower bound"):
            run_arm(arena, "M_frozen_inc", **opts, cpu_deadline_sec=deadline,
                    initial_frozen_incumbent=replace(witness, value=1100.))
    result = run_arm(arena, "M_frozen_inc", **opts, cpu_deadline_sec=0.,
                     initial_frozen_incumbent=witness)
    assert not result.feasible and not result.trace and not result.cuts


@pytest.mark.filterwarnings("error")
def test_frozen_numpy_fraction_matches_python_fraction_in_rijke(
    rijke_frozen_witness, clock, monkeypatch,
):
    arena, witness = rijke_frozen_witness
    evaluate = arena.evaluate

    def timed_evaluate(candidate, extract_cert=True):
        # Give each run the same 93 search evaluations, excluding witness replay.
        if extract_cert:
            clock.now += 1
        return evaluate(candidate, extract_cert)

    monkeypatch.setattr(arena, "evaluate", timed_evaluate)
    monkeypatch.setattr(arena, "refine", None)
    exact = Fraction(670801, 3354)
    traces = []
    for value in (Fraction(np.int64(670801), np.int64(3354)), exact):
        frozen = replace(witness, value=value)
        result = run_arm(arena, "M_frozen_inc", instance_id=arena.instance.instance_id,
                         seed=0, cpu_deadline_sec=93, initial_frozen_incumbent=frozen)
        assert type(frozen.value) is float
        assert frozen.value <= exact < math.nextafter(frozen.value, math.inf)
        assert result.ledger.n_cuts == 0 and result.ledger.n_evals == 93
        assert not any(c.status == VERIFIED for c in result.cuts)
        traces.append(result.trace)
    assert traces[0] == traces[1]


@pytest.mark.filterwarnings("error")
def test_frozen_cut_threshold_rounds_down_and_oracle_handles_legacy_fractions():
    witness = replace(FROZEN, value=Fraction(np.int64(119), np.int64(10)))
    run = run_arm(Grid(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=witness)
    cut = next(c for c in run.cuts if c.box_id == "dead")
    assert type(cut.incumbent_value) is float
    assert cut.incumbent_value == witness.value == math.nextafter(11.9, -math.inf)

    # Replay the old false cut of a Rijke point with a verified score just below 234.5.
    run.cuts = [replace(cut, upper_bound=math.nextafter(234.5, math.inf),
                        incumbent_value=Fraction(np.int64(670801), np.int64(3354)))]
    audit = verify_cuts_against_oracle(run, {cut.box_id: math.nextafter(234.5, -math.inf)})
    assert audit["invalid_bounds"] == [] and audit["false_cuts"] == [cut.cut_id]
    assert run.ledger.n_false_cut_flags == 1


def test_frozen_validation_charges_proof_even_for_directly_verified_evaluation(clock):
    class Checked(Grid):
        def evaluate(self, candidate, extract_cert=True):
            assert candidate == FROZEN.candidate and not extract_cert
            clock.now += .125
            return super().evaluate(candidate, extract_cert)

        def certify_witness(self, candidate, ev):
            assert candidate == FROZEN.candidate and ev.status == VERIFIED
            clock.now += .5
            return VERIFIED, ev.objective, .5

    run = run_arm(Checked(), "M_frozen_inc", **OPTIONS, initial_frozen_incumbent=FROZEN)
    assert run.extra["timed_out"] and run.ledger.proof_sec == .5
    assert run.ledger.overrun_cpu_sec == .125 and run.ledger.n_evals == 0
    assert not run.feasible and not run.cuts


def test_blacklist_radius_distinguishes_nearby_and_separate_bases():
    small = run_arm(Grid(), "B3_blacklist", **OPTIONS, enable_blacklist_radius=0.01)
    large = run_arm(Grid(), "B3_blacklist", **OPTIONS, enable_blacklist_radius=1.1)
    assert small.returned_value == 12 > large.returned_value
    assert ("repair", (1.0,)) in large.extra["blacklisted_regions"]
    assert not large.pruned_box_ids and not large.cuts


def test_certified_support_exhaustion_and_unverified_hints():
    class Exclusions(Grid):
        upper = {"empty": 100, "repair": 80}
        prove_resource_rows = None

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                status = VERIFIED if candidate.box_id == "empty" else NUMERICAL
                ev.violation_cert = replace(
                    ev.violation_cert, status=status, excluded_supports=((), CENTER),
                    compatible_supports=(),
                )
            return ev

    run = run_arm(Exclusions(), "M_full", **OPTIONS)
    assert run.pruned_box_ids == ["empty"] and run.returned_value == 12
    assert run.cuts[0].notes.startswith("Certified infeasible")
    assert run.cuts[0].incumbent_witness_id is None
    assert [(cut.box_id, cut.support) for cut in run.support_cuts] == [
        ("empty", ()), ("empty", WEAK),
    ]
    assert not run.resource_rows


@pytest.mark.parametrize("scope", ["", "foreign"])
def test_foreign_certificate_cannot_exclude_null_or_restrict_lifts(scope):
    class Replay(Grid):
        upper = {"repair": 80}

        def get_boxes(self):
            return [replace(box, scope_fingerprint="local") for box in super().get_boxes()]

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                ev.violation_cert = replace(ev.violation_cert, scope_fingerprint=scope,
                                            compatible_supports=(), excluded_supports=((),))
            return ev

    arena = Replay()
    run = run_arm(arena, "M_full", **OPTIONS)
    assert run.ledger.n_rejected_foreign_rows == 2
    assert not run.cuts and not run.support_cuts and not run.resource_rows and not arena.proofs
    assert {t["support"] for t in run.trace} == set(arena.scores["repair"])
    assert run.returned_value == 12


@pytest.mark.parametrize("arm", ["M_full", "M_frozen_inc", "M_no_res_fb", "A2_cert_routing"])
def test_precomputed_rows_are_scoped_and_remove_live_supports(arm):
    class Cached(Grid):
        upper = {"repair": 80}
        prove_resource_rows = None

        def get_boxes(self):
            return [replace(box, scope_fingerprint="grid-1") for box in super().get_boxes()]

        def evaluate(self, candidate, extract_cert=True):
            ev = super().evaluate(candidate, extract_cert)
            if ev.violation_cert:
                row = ResourceCutRow("cached", "repair", 0, {"center": 1, "side": 1},
                                     1, VERIFIED, "cover", 0, scope_fingerprint="grid-1",
                                     excluded_supports=((), SIDE))
                unsafe = replace(row, excluded_supports=(CENTER,))
                ev.violation_cert.scope_fingerprint = "grid-1"
                ev.violation_cert.resource_rows = (
                    replace(unsafe, scope_fingerprint="other"),
                    replace(unsafe, scope_fingerprint=""),
                    replace(unsafe, box_id="other"),
                    replace(unsafe, status=UNKNOWN), row, row,
                )
            return ev

    arena = Cached()
    run = run_arm(arena, arm, scheduler_mode="two_level", **OPTIONS)
    assert run.returned_value == 12
    supports = [t["support"] for t in run.trace]
    excluded = {cut.support for cut in run.support_cuts}
    assert run.ledger.n_support_cuts == len(excluded)
    if arm in ("M_no_res_fb", "A2_cert_routing"):
        assert not excluded and not run.resource_rows
        assert arena.bound_calls == ([("repair", ())] if arm == "M_no_res_fb" else [])
        assert supports.count(()) == 2 and set(supports) == {(), WEAK, BLIND, CENTER, SIDE}
    else:
        assert run.ledger.n_rejected_foreign_rows == 3
        assert run.ledger.n_resource_rows == len(run.resource_rows) == 1
        assert arena.bound_calls == [("repair", ()), ("repair", ("cached",))]
        assert supports == [(), CENTER, CENTER]
        assert excluded == set(run.trace[0]["excluded_supports"]) == {(), SIDE, WEAK, BLIND}


def test_deferred_row_excludes_last_support_even_with_a_loose_bound():
    class Exhausted(Grid):
        upper = {"empty": 100}

        def compute_box_bound(self, box, resource_rows, rng):
            assert all(row.box_id == box.box_id for row in resource_rows)
            return 100, VERIFIED

        def prove_resource_rows(self, candidate, cert):
            row, _ = super().prove_resource_rows(candidate, cert)
            return replace(row, box_id="elsewhere"), replace(row, excluded_supports=((),))

    run = run_arm(Exhausted(), "M_full", **OPTIONS)
    assert run.ledger.n_rejected_foreign_rows == run.ledger.n_resource_rows == 1
    assert run.pruned_box_ids == ["empty"] and run.ledger.n_evals == 1
    assert run.cuts[0].upper_bound == -math.inf
    assert run.cuts[0].proof_method == "verified support exclusions"


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 0.0

        def process_time(self):
            return self.now

        def perf_counter(self):
            return self.now * 2

    clock = Clock()
    monkeypatch.setattr(engine, "time", clock)
    return clock


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_on_demand_proof_uses_the_proof_threshold_and_measured_cpu(arm, clock):
    class Numerical(Grid):
        upper = {"first": 20, "second": 18, "tie": 14, "low": 2}
        scores = {"first": {(): 16}, "second": {(): 15}, "tie": {(): 14}, "low": {(): 2}}

        def sample_candidate(self, box, support, rng, ranking_hint=None):
            if box.metadata["counts"]:
                return None
            return super().sample_candidate(box, support, rng, ranking_hint)

        def evaluate(self, candidate, extract_cert=True):
            return replace(super().evaluate(candidate, extract_cert), status=NUMERICAL)

        def certify_witness(self, candidate, ev):
            clock.now += 0.0625
            self.proofs.append(candidate.box_id)
            return VERIFIED, {"first": 10, "second": 14}[candidate.box_id], 999.0

        def run_feasible_first(self, deadline_sec, rng):
            candidate = Candidate("first", (), (0.0,), {})
            yield candidate, self.evaluate(candidate)

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            return self.run_feasible_first(deadline_sec, rng)

    arena = Numerical()
    run = run_arm(arena, arm, **OPTIONS)
    assert run.returned_value == run.best_numerical_value == 16
    assert run.extra["returned_status"] == NUMERICAL
    assert run.returned_candidate == run.best_numerical_candidate == Candidate("first", (), (0.0,), {})
    if arm in {"A1_bound_only", "A1_bound_cuts", "M_full", "M_no_res_fb", "M_frozen_inc"}:
        assert arena.proofs == ["first", "second"]
        assert run.ledger.proof_sec == run.ledger.total_cpu_sec == 0.125
        assert run.best_verified_value == 14 and run.best_verified_candidate.box_id == "second"
        assert run.best_verified_witness_id == run.trace[1]["candidate_id"]
        if arm == "M_frozen_inc":
            assert not run.pruned_box_ids and run.counterfactual_pruned_box_ids == ["low"]
        else:
            assert run.pruned_box_ids == ["low"]
            real = [(c.box_id, c.incumbent_value) for c in run.cuts if not c.shadow_only]
            assert real == [("low", 10)]
            assert any(t["box_id"] == "tie" for t in run.trace)
    else:
        assert not arena.proofs and run.ledger.proof_sec == 0
        assert run.best_verified_value is run.best_verified_candidate is None


def test_inconclusive_and_late_proofs_leave_numerical_best_intact(clock):
    class Inconclusive(Grid):
        upper = {"improve": 90}

        def evaluate(self, candidate, extract_cert=True):
            return replace(super().evaluate(candidate, extract_cert), status=NUMERICAL)

        def certify_witness(self, candidate, ev):
            clock.now += 0.15625
            self.proofs.append(candidate)
            return [(UNKNOWN, 1, 0), (VERIFIED, math.inf, 0), (VERIFIED, None, 0),
                    (VERIFIED, 6, 0)][len(self.proofs) - 1]

    run = run_arm(Inconclusive(), "A1_bound_only", **OPTIONS)
    assert run.ledger.n_evals == 4 and run.returned_value == 8
    assert run.best_verified_value is run.best_verified_candidate is None
    assert run.ledger.proof_sec == 0.5 and run.ledger.overrun_cpu_sec == 0.125
    assert run.extra["timed_out"] and run.returned_candidate.support == SIDE


def test_indivisible_late_work_cannot_improve_solution(clock):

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
    assert streamed.returned_candidate == streamed.best_verified_candidate
    assert streamed.ledger.total_cpu_sec == 0.5 and streamed.ledger.overrun_cpu_sec == 0.125


@pytest.mark.parametrize("arm", ["P_feasible_first", "D_domain_rival"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_atomic_rivals_keep_only_the_completed_prefix(clock, arm, interrupted):
    winner = Candidate("improve", SIDE, (0.0,), {"side": 1.0})
    late = FROZEN.candidate

    class Atomic(Grid):
        upper = {"improve": 90}

        def compute_box_bound(self, *args):
            clock.now += 0.125
            return super().compute_box_bound(*args)

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            return self.run_feasible_first(deadline_sec, rng)

        def run_feasible_first(self, deadline_sec, rng):
            clock.now += deadline_sec + 0.0625
            base = dict(box_id="improve", support=(), h_ok=True, g_ok=True, status=VERIFIED,
                        candidate_id="improve/(0.0,)/[]", objective=5)
            trace = [
                dict(base, cpu_sec=0.03125, status=UNKNOWN, objective=99),
                dict(base, cpu_sec=0.0625, h_ok=False, objective=98),
                dict(base, cpu_sec=0.125),
                dict(base, cpu_sec=deadline_sec, status=NUMERICAL, candidate_id="valid",
                     objective=8, support=SIDE, candidate=winner),
                dict(base, cpu_sec=deadline_sec + 0.0625, status=NUMERICAL, candidate_id="late",
                     objective=12, box_id="repair", support=CENTER, candidate=late),
            ]
            ledger = BudgetLedger(deadline_sec, eval_base_sec=0.125, eval_lift_sec=0.25,
                                  n_evals=5, n_base_evals=3, n_lift_evals=2)
            result = ArmRunResult("", "", 0, 5, base["candidate_id"], 12, late, 12, True, ledger,
                                  trace=trace, returned_candidate=late, extra={"frontier": {}})
            if interrupted:
                raise engine._Deadline(result)
            return result

    run = run_arm(Atomic(), arm, **OPTIONS)
    start = 0.125 if arm == "D_domain_rival" else 0
    assert run.extra["timed_out"] and run.extra["frontier"] == {}
    assert run.ledger.total_cpu_sec == 0.5 and run.ledger.overrun_cpu_sec == 0.0625
    assert run.ledger.relaxation_sec == start
    assert run.ledger.eval_base_sec == 0.125 and run.ledger.eval_lift_sec == 0.25
    assert run.ledger.n_evals == len(run.trace) == 4
    assert run.ledger.n_base_evals == 3 and run.ledger.n_lift_evals == 1
    assert run.ledger.n_unknowns == run.ledger.n_failures == 1
    assert run.first_feasible_cpu_sec == run.trace[2]["cpu_sec"] == start + 0.125
    assert run.trace[-1]["cpu_sec"] == 0.5
    assert run.best_verified_candidate == Candidate("improve", (), (0.0,), {})
    assert run.best_verified_value == 5 and run.best_numerical_value == run.returned_value == 8
    assert run.feasible and run.returned_candidate == run.best_numerical_candidate == winner
    assert run.extra["returned_status"] == NUMERICAL


@pytest.mark.parametrize("late, timestamped", [(False, False), (True, True), (True, False)])
def test_atomic_summary_needs_completion_evidence_on_overrun(clock, late, timestamped):
    candidate = Candidate("improve", (), (0.0,), {})

    class Summary(Grid):
        upper = {"improve": 90}

        def compute_box_bound(self, *args):
            clock.now += 0.4
            return super().compute_box_bound(*args)

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += 0.2 if late else 0.0625
            row = dict(box_id="improve", support=(), candidate_id="base", objective=5,
                       status=NUMERICAL, h_ok=True, g_ok=True)
            if timestamped:
                row["cpu_sec"] = 0.1  # The rebased timestamp is exactly 0.5.
            ledger = BudgetLedger(deadline_sec, eval_base_sec=0.2 if late else 0.0625,
                                  n_evals=1, n_base_evals=1)
            return ArmRunResult("", "", 0, None, None, 5, candidate, 5, True, ledger,
                                trace=[row], extra={"returned_status": NUMERICAL})

    run = run_arm(Summary(), "D_domain_rival", **OPTIONS)
    assert run.extra["timed_out"] == late
    assert run.ledger.total_cpu_sec <= 0.5
    if late:
        assert run.ledger.overrun_cpu_sec == pytest.approx(0.1)
        assert run.ledger.eval_base_sec == pytest.approx(0.1)
    if late and not timestamped:
        assert not run.trace and not run.feasible
        assert run.best_numerical_candidate is run.returned_candidate is None
    else:
        assert run.returned_value == 5 and run.returned_candidate == candidate
        if timestamped:
            assert run.first_feasible_cpu_sec == 0.5


def test_static_rival_receives_verified_bounds_and_remaining_budget(clock):
    class Static(Grid):
        upper = {"improve": 90}

        def compute_box_bound(self, *args):
            clock.now += 0.125
            return 20, VERIFIED

        def run_domain_rival(self, *args):
            pytest.fail("D_static must use its own delegate")

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            assert initial_bounds == {"improve": 20}
            assert deadline_sec == 0.375
            return self.run_feasible_first(deadline_sec, rng)

    arena = Static()
    result = run_arm(arena, "D_static", **OPTIONS)
    assert result.returned_value == 8 and result.ledger.relaxation_sec == 0.125
    arena.run_static_rival = None
    with pytest.raises(ValueError):
        run_arm(arena, "D_static", **OPTIONS)


def test_static_frontier_omits_boxes_proved_empty_before_delegation():
    class Static(Grid):
        upper = {"empty": 100, "repair": 80}

        def compute_box_bound(self, box, resource_rows, rng):
            if box.box_id == "empty":
                return BoxBound(-math.inf, VERIFIED, "initial infeasibility proof")
            return super().compute_box_bound(box, resource_rows, rng)

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            assert initial_bounds == {"empty": -math.inf, "repair": 80}
            return ()

    run = run_arm(Static(), "D_static", **OPTIONS)
    assert run.extra["frontier"] == {"repair": tuple(Grid.scores["repair"])}
    assert run.pruned_box_ids == ["empty"] and run.ledger.n_cuts == 1
    assert run.cuts[0].proof_method == "initial infeasibility proof"


def _delegate_cut(box_id, offset, *, support=(), shadow=False):
    return CutLogEntry(
        cut_id=f"delegate:{box_id}:{support}", model_version=Grid.model_version, box_id=box_id,
        support=support, units=Grid.units, upper_bound=10 if support else -math.inf,
        incumbent_value=11, incumbent_witness_id="lower", rounding_enclosure=None,
        relaxation_residual=None, status=NUMERICAL if shadow else VERIFIED,
        proof_method="screen", shadow_only=shadow, children=(), timestamp_cpu_sec=offset,
        scope_fingerprint="grid-1",
    )


def test_streamed_delegate_merges_proofs_and_cuts_between_evaluations(clock):
    class Static(Grid):
        upper = {"repair": 80, "empty": 100}

        def get_boxes(self):
            return [replace(box, scope_fingerprint="grid-1") for box in super().get_boxes()]

        def compute_box_bound(self, *args):
            clock.now += 1 / 32
            return super().compute_box_bound(*args)

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += 1 / 32
            yield FROZEN.candidate, replace(self.evaluate(FROZEN.candidate), status=NUMERICAL)
            row = ResourceCutRow("floor", "repair", 0, {}, 1, VERIFIED, "cover", 1 / 16,
                                 scope_fingerprint="grid-1", excluded_supports=(WEAK,))
            foreign = replace(row, row_id="other", scope_fingerprint="wrong",
                              excluded_supports=(CENTER,))
            clock.now += 1 / 8
            yield DelegateEvent(
                proof_sec=1 / 16, cert_sec=1 / 32, relaxation_sec=1 / 32,
                resource_rows=(row, row, foreign), excluded_supports={"repair": (BLIND,)},
                box_scopes={"repair": "grid-1"}, witness_scope_fingerprint="grid-1",
                witness_candidate=FROZEN.candidate, witness_id="lower", witness_verified_value=11,
                box_cuts=(_delegate_cut("empty", 1 / 64),
                          _delegate_cut("repair", 1 / 16, shadow=True)),
                support_cuts=(_delegate_cut("repair", 1 / 8, support=SIDE),),
            )
            clock.now += 1 / 32
            failed = Candidate("repair", (), (0.,), {})
            yield failed, self.evaluate(failed, False)

    run = run_arm(Static(), "D_static", **OPTIONS)
    ledger = run.ledger
    assert ledger.n_evals == 2 and ledger.n_failures == 1
    assert run.extra["visited_supports"] == [["repair", ["center"]], ["repair", []]]
    assert run.extra["pre_ff_support_cpu"] == [["repair", ["center"], 1 / 32]]
    assert ledger.proof_sec == 1 / 16 and ledger.cert_sec == 1 / 32
    assert ledger.relaxation_sec == 3 / 32
    assert ledger.eval_base_sec == ledger.eval_lift_sec == 1 / 32
    assert ledger.total_cpu_sec == 1 / 4 <= ledger.cpu_deadline_sec
    assert ledger.n_resource_rows == ledger.n_rejected_foreign_rows == 1
    assert [row.row_id for row in run.resource_rows] == ["floor"]
    assert run.extra["frontier"] == {"repair": ((), CENTER)}
    assert run.best_verified_value == 11 and run.best_verified_witness_id == "lower"
    assert run.best_verified_candidate == FROZEN.candidate
    assert run.returned_value == 12 and run.extra["returned_status"] == NUMERICAL
    assert run.pruned_box_ids == ["empty"] and ledger.n_cuts == ledger.n_shadow_cuts == 1
    assert run.cuts[0].timestamp_cpu_sec == 5 / 64 < run.first_feasible_cpu_sec
    assert ledger.n_cuts_before_first_feasible == 1
    assert ledger.n_support_cuts == len(run.support_cuts) == 3
    assert {cut.support: cut.timestamp_cpu_sec for cut in run.support_cuts} == {
        WEAK: 7 / 32, BLIND: 7 / 32, SIDE: 3 / 16,
    }


def _replay_scoped_event(event):
    class Static(Grid):
        upper = {"repair": 80, "empty": 100}

        def get_boxes(self):
            return [replace(box, scope_fingerprint="grid-1") for box in super().get_boxes()]

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            yield event

    return run_arm(Static(), "D_static", **OPTIONS)


@pytest.mark.parametrize("scope", ["", "foreign"])
def test_delegate_rejects_unscoped_and_foreign_evidence(scope):
    row = ResourceCutRow("floor", "repair", 0, {}, 1, VERIFIED, "cover", 0,
                         scope_fingerprint=scope, excluded_supports=(CENTER,))
    run = _replay_scoped_event(DelegateEvent(
        resource_rows=(row,), excluded_supports={"repair": (CENTER,)},
        box_scopes={"repair": scope} if scope else {},
        witness_candidate=FROZEN.candidate, witness_verified_value=12,
        witness_scope_fingerprint=scope,
        box_cuts=(replace(_delegate_cut("empty", 0), scope_fingerprint=scope),),
        support_cuts=(replace(_delegate_cut("repair", 0, support=SIDE), scope_fingerprint=scope),),
    ))
    assert run.ledger.n_rejected_foreign_rows == 5
    assert run.extra["frontier"] == {key: tuple(Grid.scores[key]) for key in ("repair", "empty")}
    assert not run.feasible and run.best_verified_value is run.first_feasible_cpu_sec is None
    assert not run.resource_rows and not run.cuts and not run.support_cuts and not run.pruned_box_ids
    assert run.ledger.n_resource_rows == run.ledger.n_cuts == run.ledger.n_support_cuts == 0


def test_delegate_row_authorizes_only_its_own_verified_exclusions():
    row = ResourceCutRow("floor", "repair", 0, {}, 1, VERIFIED, "cover", 0,
                         scope_fingerprint="grid-1", excluded_supports=(WEAK,))
    unsafe = replace(row, row_id="hint", status=NUMERICAL, excluded_supports=(CENTER,))
    run = _replay_scoped_event(DelegateEvent(
        resource_rows=(row, unsafe), excluded_supports={"repair": (WEAK, CENTER), "empty": (WEAK,)},
        box_scopes={"empty": "grid-1"},
        support_cuts=(_delegate_cut("repair", 0, support=WEAK),),
    ))
    assert run.ledger.n_rejected_foreign_rows == 2  # Numerical row and uncovered CENTER.
    assert run.resource_rows == [row]
    assert run.extra["frontier"] == {"repair": ((), BLIND, SIDE, CENTER), "empty": ((),)}
    assert run.ledger.n_support_cuts == len(run.support_cuts) == 2
    assert {(cut.box_id, cut.support) for cut in run.support_cuts} == {
        ("repair", WEAK), ("empty", WEAK),
    }
    assert all(cut.scope_fingerprint == "grid-1" and cut.upper_bound == -math.inf
               for cut in run.support_cuts)
    assert run.support_cuts[0].proof_refs == ("floor",)
    assert len(run.extra["support_cuts"]) == 2


@pytest.mark.parametrize("candidate", [
    None, replace(FROZEN.candidate, box_id="missing"), replace(FROZEN.candidate, support=("other",)),
])
def test_delegate_witness_needs_a_legal_candidate_even_with_matching_scope(candidate):
    run = _replay_scoped_event(DelegateEvent(
        witness_candidate=candidate, witness_verified_value=12, witness_scope_fingerprint="grid-1",
    ))
    assert run.ledger.n_rejected_foreign_rows == 1
    assert not run.feasible and run.best_verified_value is run.first_feasible_cpu_sec is None


def test_delegate_rejects_rows_exclusions_and_cuts_for_missing_boxes():
    row = ResourceCutRow("floor", "missing", 0, {}, 1, VERIFIED, "cover", 0,
                         scope_fingerprint="grid-1", excluded_supports=(CENTER,))
    run = _replay_scoped_event(DelegateEvent(
        resource_rows=(row,), excluded_supports={"missing": (CENTER,)},
        box_scopes={"missing": "grid-1"}, box_cuts=(_delegate_cut("missing", 0),),
        support_cuts=(_delegate_cut("missing", 0, support=SIDE),),
    ))
    assert run.ledger.n_rejected_foreign_rows == 4
    assert not run.resource_rows and not run.cuts and not run.support_cuts and not run.pruned_box_ids


def test_streamed_witness_alone_promotes_and_charges_only_remaining_budget(clock):
    class Static(Grid):
        upper = {"repair": 80}

        def compute_box_bound(self, *args):
            clock.now += 1 / 8
            return super().compute_box_bound(*args)

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += deadline_sec
            yield DelegateEvent(proof_sec=1., witness_candidate=FROZEN.candidate,
                                witness_verified_value=12, witness_id="center")

    run = run_arm(Static(), "D_static", **OPTIONS)
    assert run.feasible and run.returned_value == run.best_verified_value == 12
    assert run.returned_candidate == FROZEN.candidate and run.ledger.n_evals == 0
    assert run.first_feasible_cpu_sec == run.ledger.total_cpu_sec == run.ledger.cpu_deadline_sec
    assert run.ledger.proof_sec == 3 / 8


def test_overreported_event_time_preserves_later_measured_evaluations(clock):
    class Stream(Grid):
        def run_feasible_first(self, deadline_sec, rng):
            clock.now += 1 / 64
            yield DelegateEvent(proof_sec=.25, cert_sec=.25)
            for item in super().run_feasible_first(deadline_sec, rng):
                clock.now += 15 / 64
                yield item

    ledger = run_arm(Stream(), "P_feasible_first", **OPTIONS).ledger
    assert ledger.total_cpu_sec == ledger.cpu_deadline_sec
    assert ledger.eval_base_sec == ledger.eval_lift_sec == 15 / 64
    assert ledger.proof_sec >= 0 and ledger.cert_sec >= 0


@pytest.mark.parametrize("arm", ARM_NAMES)
def test_warm_start_charged_once_before_bounds_and_search(arm, clock):
    class Warm(Grid):
        upper = {"repair": 80}

        def warm_start_candidate(self):
            clock.now += 1 / 32
            return FROZEN.candidate

        def evaluate(self, candidate, extract_cert=True):
            assert candidate == FROZEN.candidate and not extract_cert
            assert not self.bound_calls and not self.hints
            clock.now += 1 / 16
            return super().evaluate(candidate, extract_cert)

        def sample_candidate(self, box, support, rng, ranking_hint=None):
            self.hints.append(support)
            return None

        def run_feasible_first(self, deadline_sec, rng):
            assert deadline_sec == OPTIONS["cpu_deadline_sec"] - 3 / 32
            return ()

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            return self.run_feasible_first(deadline_sec, rng)

    result = run_arm(Warm(), arm, **OPTIONS)
    ledger = result.ledger
    assert ledger.opt_overhead_sec == 1 / 32
    if arm == "B1_null_only":
        assert not result.trace and not result.feasible and ledger.n_evals == 0
        assert ledger.eval_lift_sec == 0
        return
    assert ledger.n_evals == ledger.n_lift_evals == len(result.trace) == 1
    assert ledger.eval_lift_sec == 1 / 16 and ledger.total_cpu_sec == 3 / 32
    assert result.first_feasible_cpu_sec == result.trace[0]["cpu_sec"] == 3 / 32
    assert result.extra["visited_supports"] == [["repair", ["center"]]]
    assert result.extra["pre_ff_support_cpu"] == [["repair", ["center"], 1 / 16]]
    assert result.extra["warm_start_evaluated"] and result.extra["warm_start_feasible"]
    assert result.returned_candidate == result.best_verified_candidate == FROZEN.candidate


@pytest.mark.parametrize("arm", ["M_full", "P_feasible_first"])
@pytest.mark.parametrize("bad", [Candidate("missing", (), (), {}), Candidate("tie", SIDE, (), {})])
def test_warm_start_requires_a_legal_box_and_support(arm, bad):
    arena = Grid()
    arena.warm_start_candidate = lambda: bad
    with pytest.raises(ValueError):
        run_arm(arena, arm, **OPTIONS)


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("warm_status, ok, rival_status, score, verified, numerical", [
    (NUMERICAL, True, VERIFIED, 8, 10, 12),
    (NUMERICAL, True, VERIFIED, 12, 12, 12),
    (NUMERICAL, True, NUMERICAL, 8, 10, 12),
    (NUMERICAL, True, NUMERICAL, 13, 10, 13),
    (VERIFIED, True, NUMERICAL, 13, 12, 13),
    (VERIFIED, False, VERIFIED, 8, 8, None),
    (UNKNOWN, False, VERIFIED, 8, 8, None),
])
def test_atomic_delegate_merges_warm_start_and_completed_observations(
    clock, late, warm_status, ok, rival_status, score, verified, numerical,
):
    warm = FROZEN.candidate
    rival = Candidate("repair", (), (1.0,), {})

    class Atomic(Grid):
        upper = {"repair": 80}

        def warm_start_candidate(self):
            return warm

        def evaluate(self, candidate, extract_cert=True):
            clock.now += 1 / 16
            return EvalResult("warm", 12, 12, 0, True, ok, warm_status)

        def certify_witness(self, candidate, ev):
            clock.now += 1 / 32
            return VERIFIED, 10, 0

        def compute_box_bound(self, *args):
            clock.now += 1 / 32
            return super().compute_box_bound(*args)

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += deadline_sec + 1 / 32 if late else 3 / 32
            ledger = BudgetLedger(deadline_sec, relaxation_sec=1 / 32, eval_base_sec=1 / 16,
                                  n_evals=1, n_base_evals=1)
            row = dict(cpu_sec=3 / 32, candidate=rival, candidate_id="rival", objective=score,
                       status=rival_status, h_ok=True, g_ok=True)
            direct = rival_status == VERIFIED
            return ArmRunResult(
                "D_static", "", 0, score if direct else None, "rival" if direct else None,
                None if direct else score, None if direct else rival, score, True, ledger,
                first_feasible_cpu_sec=3 / 32, trace=[row], returned_candidate=rival,
                extra={"returned_status": rival_status},
            )

    result = run_arm(Atomic(), "D_static", **OPTIONS)
    ledger = result.ledger
    proof = 1 / 32 if warm_status == NUMERICAL else 0
    assert result.extra["timed_out"] is late
    assert result.extra["warm_start_evaluated"] and result.extra["warm_start_feasible"] is ok
    assert ledger.n_evals == 2 and ledger.n_base_evals == ledger.n_lift_evals == 1
    assert ledger.n_unknowns == int(warm_status == UNKNOWN)
    assert ledger.n_failures == int(not ok and warm_status != UNKNOWN)
    assert ledger.eval_lift_sec == ledger.eval_base_sec == ledger.relaxation_sec == 1 / 16
    assert ledger.proof_sec == proof
    assert ledger.total_cpu_sec == (0.5 if late else 3 / 16 + proof)
    assert [row["candidate_id"] for row in result.trace] == ["warm", "rival"]
    assert result.extra["visited_supports"] == [["repair", ["center"]], ["repair", []]]
    if ok:
        assert result.extra["pre_ff_support_cpu"] == [["repair", ["center"], 1 / 16]]
    else:
        # The legacy delegate reports an aggregate ledger only.
        assert "pre_ff_support_cpu" not in result.extra
        assert result.extra["support_cpu_unavailable"] is True
    assert [row["cpu_sec"] for row in result.trace] == [1 / 16, 3 / 16 + proof]
    assert result.first_feasible_cpu_sec == (1 / 16 if ok else 3 / 16 + proof)
    assert result.best_verified_value == verified and result.best_numerical_value == numerical
    assert result.best_verified_candidate == (rival if verified == score else warm)
    assert result.best_verified_witness_id == ("rival" if verified == score else "warm")
    if numerical is not None:
        assert result.best_numerical_candidate == (warm if numerical == 12 else rival)
    assert result.returned_candidate == (warm if ok and score < 12 else rival)
    assert result.returned_value == (max(12, score) if ok else score)
    assert result.extra["returned_status"] == (warm_status if ok and score < 12 else rival_status)


@pytest.mark.parametrize("interrupted", [False, True])
def test_atomic_cuts_use_warm_feasibility_and_only_completed_timestamps(clock, interrupted):
    class Atomic(Grid):
        upper = {"repair": 80, "dead": 3, "empty": 100, "tie": 12}

        def warm_start_candidate(self):
            return FROZEN.candidate

        def evaluate(self, candidate, extract_cert=True):
            clock.now += 1 / 16
            return super().evaluate(candidate, extract_cert)

        def run_static_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += deadline_sec
            cuts = [_delegate_cut("empty", 1 / 8),
                    _delegate_cut("repair", deadline_sec, shadow=True)]
            if interrupted:
                clock.now += 1 / 32
                cuts.append(_delegate_cut("tie", deadline_sec + 1 / 32))
            ledger = BudgetLedger(deadline_sec, n_cuts=len(cuts) - 1, n_shadow_cuts=1,
                                  n_cuts_before_first_feasible=len(cuts) - 1, n_support_cuts=1)
            result = ArmRunResult(
                "D_static", "", 0, None, None, None, None, self.no_solution_floor, False, ledger,
                cuts=cuts, pruned_box_ids=[c.box_id for c in cuts if not c.shadow_only],
                support_cuts=[_delegate_cut("repair", deadline_sec, support=SIDE)],
            )
            if interrupted:
                raise engine._Deadline(result)
            return result

    run = run_arm(Atomic(), "D_static", **OPTIONS)
    assert run.extra["timed_out"] is interrupted
    assert run.first_feasible_cpu_sec == 1 / 16 and run.ledger.n_cuts_before_first_feasible == 0
    assert [cut.timestamp_cpu_sec for cut in run.cuts] == [1 / 16, 3 / 16, 1 / 2]
    assert run.pruned_box_ids == ["dead", "empty"]
    assert run.ledger.n_cuts == 2 and run.ledger.n_shadow_cuts == 1
    assert run.ledger.n_support_cuts == 1 and run.support_cuts[0].timestamp_cpu_sec == 1 / 2


def test_atomic_observed_winner_and_conservative_bound_are_merged_separately(clock):
    class Summary(Grid):
        upper = {"repair": 80}

        def warm_start_candidate(self):
            return Candidate("repair", SIDE, (0.,), {"side": 1.})

        def evaluate(self, candidate, extract_cert=True):
            clock.now += .25
            return super().evaluate(candidate, extract_cert)

        def run_domain_rival(self, deadline_sec, rng, initial_bounds):
            clock.now += .1  # The measured difference .35 - .25 is just below .1.
            ledger = BudgetLedger(deadline_sec, eval_lift_sec=.1, n_evals=1, n_lift_evals=1)
            return ArmRunResult(
                "", "", 0, 11, "lower", None, None, 12, True, ledger,
                best_verified_candidate=FROZEN.candidate, returned_candidate=FROZEN.candidate,
                extra={"returned_status": NUMERICAL, "warm_start_feasible": False},
            )

    run = run_arm(Summary(), "D_domain_rival", **OPTIONS)
    assert run.best_verified_value == 11 and run.best_verified_witness_id == "lower"
    assert run.best_numerical_value == run.returned_value == 12
    assert run.returned_candidate == FROZEN.candidate and run.extra["warm_start_feasible"]
    assert run.first_feasible_cpu_sec == .25 and run.ledger.total_cpu_sec == .35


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
        assert row["inferential_valid"] is True
        assert row["mean_diff"] == mean[j] and row["se"] == pytest.approx(se[j])
        assert row["ci"] == pytest.approx((mean[j] - critical * se[j], mean[j] + critical * se[j]))
        assert row["p_max_t"] == (1 + sum(t >= mean[j] / se[j] for t in one_sided)) / 201
        assert row["p_max_t_one_sided_pos"] == row["p_max_t"]
        assert row["p_max_t_two_sided"] == (1 + sum(t >= abs(mean[j] / se[j]) for t in maxima)) / 201
    assert result["contrasts"]["a", "b"]["p_sign"] == {"one_sided": 1 / 32, "two_sided": 1 / 16}


def test_single_pair_has_only_descriptive_and_exact_sign_results():
    paired = paired_max_t_bootstrap({"a": [1], "b": [0]}, [("a", "b")])
    assert paired["critical_value"] is None
    for row in (paired["contrasts"]["a", "b"], factorial_interaction([1], [0], [0], [0])):
        assert row["mean_diff"] == 1
        assert row["inferential_valid"] is False
        assert row["ci"] is row["p_max_t"] is None
        assert row["p_max_t_one_sided_pos"] is row["p_max_t_two_sided"] is None
        assert row["p_sign_one_sided"] == 0.5 and row["p_sign_two_sided"] == 1


def test_degenerate_contrasts_do_not_change_valid_maxima():
    scores = {"a": [-1, 0, 0, 1, 0, 0, 0], "b": [0] * 7}
    pair = ("a", "b")
    single = paired_max_t_bootstrap(scores, [pair], seed=3)
    mixed = paired_max_t_bootstrap(scores, [pair, ("b", "b")], seed=3)
    assert mixed["critical_value"] == single["critical_value"]
    assert mixed["contrasts"][pair] == single["contrasts"][pair]
    assert mixed["contrasts"][pair]["p_max_t"] < 1
    assert mixed["contrasts"]["b", "b"]["inferential_valid"] is False


def test_paired_zero_variance_and_interaction():
    result = paired_max_t_bootstrap(
        {"a": [3] * 4, "b": [1] * 4}, [("a", "a"), ("a", "b"), ("b", "a")],
    )["contrasts"]
    for row in result.values():
        assert row["inferential_valid"] is False
        assert row["ci"] is row["p_max_t"] is None
    assert result["a", "a"]["p_sign"] == {"one_sided": 1, "two_sided": 1}
    assert result["a", "b"]["mean_diff"] == 2 and result["a", "b"]["se"] == 0
    assert result["a", "b"]["p_sign_one_sided"] == 1 / 16
    interaction = factorial_interaction([9, 7, 8], [4, 3, 5], [5, 4, 3], [2, 2, 2])
    assert interaction["inferential_valid"] is False and interaction["interaction"] == 2
    assert interaction["ci"] is interaction["p_max_t"] is None
    assert interaction["p_sign"] == {"one_sided": 1 / 8, "two_sided": 1 / 4}
    varying = factorial_interaction([9, 7, 9], [4, 3, 5], [5, 4, 3], [2, 2, 2])
    assert varying["inferential_valid"] is True and varying["interaction"] == 7 / 3
    assert varying["ci"][0] < varying["interaction"] < varying["ci"][1]


def test_refinement_counts_repeated_failed_evaluations_in_order():
    ids = [str(i % 25) for i in range(30)]

    class Repeated(Grid):
        upper = {"tie": 12}

        def refine(self, box, support, start, deadline_sec, **kwargs):
            point = Candidate(box.box_id, support, (0.,), {})
            observations = tuple((point, EvalResult(key, 0, 0, 0, True, False, VERIFIED))
                                 for key in ids)
            return RefinementResult(*observations[-1], observations=observations, exhausted=True)

    run = run_arm(Repeated(), "B1_null_only", **OPTIONS)
    assert run.ledger.n_evals == run.ledger.n_failures == 30
    assert [row["candidate_id"] for row in run.trace] == ids


def test_interrupted_refinement_retries_and_keeps_support_at_deadline(clock):
    class Interrupted(Grid):
        upper = {"tie": 12}

        def refine(self, box, support, start, deadline_sec, **kwargs):
            self.draws.append(support)
            clock.now += .25
            return None

    arena = Interrupted()
    run = run_arm(arena, "B1_null_only", **OPTIONS)
    assert arena.draws == [(), ()]
    assert run.extra["timed_out"] and run.ledger.n_evals == 0
    assert run.extra["frontier"] == {"tie": ((),)}


def test_interrupted_refinement_yields_to_next_class(clock):
    class Interrupted(Grid):
        upper = {"slow": 100, "fast": 20}
        scores = {"slow": {(): None}, "fast": {(): 12.0}}

        def refine(self, box, support, start, deadline_sec, **kwargs):
            self.draws.append(box.class_id)
            clock.now += deadline_sec
            if box.class_id == "slow":
                return None
            candidate = Candidate(box.box_id, support, (0.,), {})
            return RefinementResult(candidate, self.evaluate(candidate, False), exhausted=True)

    arena = Interrupted()
    run = run_arm(arena, "A1_bound_only", **{**OPTIONS, "cpu_deadline_sec": 12.0})
    assert arena.draws[:2] == ["slow", "fast"] and arena.draws.count("slow") == 11
    assert run.ledger.n_evals == 1 and run.first_feasible_cpu_sec == 2.0
    assert run.extra["visited_supports"] == [["slow", []], ["fast", []]]
    assert run.extra["pre_ff_support_cpu"] == [["slow", [], 1.], ["fast", [], 1.]]
    assert run.best_verified_value == run.returned_value == 12.0
    assert run.extra["timed_out"] and run.extra["frontier"] == {"slow": ((),)}


def test_refinement_rebases_observation_offsets_within_the_call(clock):
    class Timed(Grid):
        upper = {"tie": 12}

        def compute_box_bound(self, *args):
            clock.now += 1 / 8
            return super().compute_box_bound(*args)

        def refine(self, box, support, start, deadline_sec, **kwargs):
            clock.now += 1 / 4
            point = Candidate(box.box_id, support, (0.,), {})
            best = self.evaluate(point)
            failed = replace(best, candidate_id="failed", g_ok=False)
            endpoint = replace(point, x=(1.,))
            last = self.evaluate(endpoint)
            return RefinementResult(
                endpoint, last, point, best, exhausted=True,
                observations=((point, failed), (point, best), (endpoint, last)),
                observation_cpu_offsets=(-1., 1 / 16, 1.),
            )

    run = run_arm(Timed(), "A1_bound_only", **OPTIONS)
    assert [row["cpu_sec"] for row in run.trace] == [1 / 8, 3 / 16, 3 / 8]
    assert run.first_feasible_cpu_sec == 3 / 16
    assert run.extra["visited_supports"] == [["tie", []]]
    assert run.extra["pre_ff_support_cpu"] == [["tie", [], 1 / 16]]


def test_refinement_records_batch_and_extracts_only_changed_failed_endpoints(clock):
    class Endpoints(Grid):
        upper = {"repair": 80}
        scores = {"repair": {(): None}}
        signatures = ("mode1", "mode1", "mode2", "unknown", "success")

        def refine(self, box, support, start, deadline_sec, **options):
            i = len(self.draws)
            self.draws.append(options["rng"].random())
            assert options["extract_cert"] is False
            assert options["active_constraints"] == (("g",) if i else ())
            assert options["ranking_hint"] == ({"side": 4} if i else None)
            clock.now += 1 / 32
            point = Candidate(box.box_id, support, (float(i),), {})
            failed = EvalResult("trial", 20, 20, 0, False, True, VERIFIED)
            best = replace(failed, candidate_id="best", objective=12, h_ok=True)
            endpoint = replace(failed, candidate_id="endpoint", h_ok=i == 4,
                               status=UNKNOWN if i == 3 else VERIFIED, objective=10)
            return RefinementResult(
                point, endpoint, point, best,
                observations=((point, failed), (point, endpoint), (point, best)),
                failure_signature=(self.signatures[i],), active_constraints=("g",),
                derivative_cache={"i": i}, exhausted=i == 4, cpu_sec=999,
            )

        def extract_violation_cert(self, candidate, ev, derivative_cache):
            assert ev.candidate_id == "endpoint"
            clock.now += 1 / 64
            self.hints.append(derivative_cache["i"])
            return ViolationCert("mode", "repair", (), (), {"side": 4}, None, (), (), NUMERICAL, 0.)

    arena = Endpoints()
    run = run_arm(arena, "A2_cert_routing", **OPTIONS)
    assert arena.hints == [0, 2] and not arena.proofs
    assert run.returned_value == 12 and run.ledger.n_evals == len(run.trace) == 15
    assert run.ledger.n_unknowns == 1 and run.ledger.n_failures == 8
    assert run.ledger.cert_sec == 2 / 64 and run.ledger.eval_base_sec == 5 / 32
    assert run.ledger.total_cpu_sec == 6 / 32 and not run.cuts


def test_fallback_certificate_split_and_complete_proof_cache(clock):
    class Cached(Grid):
        upper = {"repair": 80}
        scores = {"repair": {(): None, WEAK: None}}

        def refine(self, box, support, start, deadline_sec, **options):
            point = Candidate("repair", support, (len(self.draws),), {})
            self.draws.append(support)
            clock.now += 1 / 32
            ev = EvalResult("fail", 0, 0, 0, True, False, VERIFIED)
            if len(self.draws) == 2:  # A supplied certificate must also hit the proof cache.
                ev.violation_cert = self.cert()
            return RefinementResult(point, ev, exhausted=len(self.draws) == 3)

        def cert(self):
            return ViolationCert("mode", "repair", (), (), {}, None, (), (), NUMERICAL, 1 / 64)

        def evaluate(self, candidate, extract_cert=True):
            assert extract_cert and candidate.x == (0,)
            clock.now += 1 / 32
            return EvalResult("fail", 0, 0, 0, True, False, VERIFIED, self.cert())

        def prove_resource_rows(self, candidate, cert):
            clock.now += 1 / 64
            cert.status, cert.excluded_supports = VERIFIED, (WEAK,)
            return super().prove_resource_rows(candidate, cert)

        def compute_box_bound(self, *args):
            return 80, VERIFIED

    arena = Cached()
    run = run_arm(arena, "M_full", **OPTIONS)
    assert arena.proofs == ["repair"] and arena.draws == [(), (), ()]
    assert run.ledger.n_evals == 3 and run.ledger.n_resource_rows == 1
    assert run.ledger.eval_base_sec == 6 / 64
    assert run.extra["pre_ff_support_cpu"] == [["repair", [], 6 / 64]]
    assert run.ledger.cert_sec == 2 / 64  # One fallback and one embedded extraction.
    assert run.ledger.proof_sec == 1 / 64
    assert run.extra["proof_gate_stats"]["useful_proofs"] == 1
    assert run.trace[0]["excluded_supports"] == (WEAK,) and not run.cuts
    cut, = run.support_cuts
    assert cut.support == WEAK and cut.timestamp_cpu_sec == 5 / 64


@pytest.mark.parametrize("cost,calls,skipped", [(1 / 128, 2, 2), (1 / 256, 3, 0)])
def test_proof_gate_equality_and_inconclusive_scope_cache(cost, calls, skipped, clock):
    class Gated(Grid):
        upper = {"first": 100, "second": 90, "third": 80}
        scores = {key: {(): None} for key in upper}

        def refine(self, box, support, start, deadline_sec, **options):
            clock.now += 3 / 64
            attempt = self.draws.count(box.box_id)
            self.draws.append(box.box_id)
            point = Candidate(box.box_id, support, (attempt,), {})
            ev = EvalResult("fail", 0, 0, 0, True, False, VERIFIED)
            return RefinementResult(point, ev, failure_signature=(attempt,), exhausted=attempt == 1)

        def extract_violation_cert(self, candidate, ev, cache):
            return ViolationCert("mode", candidate.box_id, (), (), {}, None, (), (), NUMERICAL, 0.)

        def prove_resource_rows(self, candidate, cert):
            self.proofs.append(candidate.box_id)
            clock.now += cost
            return ()

    arena = Gated()
    run = run_arm(arena, "M_full", **OPTIONS)
    # After two inconclusive calls, 0.25 * 1 * (3/64) == 1.5 * (1/128).
    assert arena.proofs == list(arena.upper)[:calls]
    assert run.extra["proof_gate_stats"] == dict(
        proof_calls=calls, useful_proofs=0, proofs_skipped_by_gate=skipped,
        inconclusive_scopes=calls,
    )
    assert run.extra["proofs_skipped_by_gate"] == skipped
    assert run.ledger.proof_sec == calls * cost and not run.cuts and not run.resource_rows
    assert all(arena.draws.count(box_id) == 2 for box_id in arena.upper)


class RestartGrid(Grid):
    """Two random starts per support, with a common sampler for both APIs."""

    upper = {"repair": 80}
    scores = {"repair": {(): None, CENTER: 12, SIDE: 10}}

    def sample_candidate(self, box, support, rng, ranking_hint=None):
        candidate = super().sample_candidate(box, support, rng, ranking_hint)
        if candidate is not None:
            return replace(candidate, x=(self.draws[-1],))

    def refine(self, box, support, start, deadline_sec, *, rng, ranking_hint, extract_cert,
               active_constraints):
        assert not extract_cert and deadline_sec > 0
        candidate = self.sample_candidate(box, support, rng, ranking_hint)
        assert candidate is not None
        return RefinementResult(candidate, self.evaluate(candidate, False),
                                exhausted=box.metadata["counts"][support] == 2)


def test_refinement_ranks_survivors_and_restarts_only_after_a_complete_pass():
    run = run_arm(RestartGrid(), "A2_cert_routing", **OPTIONS)
    assert [t["support"] for t in run.trace] == [(), CENTER, SIDE] * 2
    assert not run.cuts


def test_refinement_radius_checks_starts_before_calling_the_kernel():
    class Radius(Grid):
        upper = {"repair": 80}
        scores = {"repair": {(): None, SIDE: 10}}

        def refine(self, box, support, start, deadline_sec, **kwargs):
            self.draws.append(start)
            point = start or Candidate("repair", (), (0.,), {})
            return RefinementResult(point, self.evaluate(point, False), exhausted=True)

    arena = Radius()
    run = run_arm(arena, "B3_blacklist", enable_blacklist_radius=.5, k_ban=1, **OPTIONS)
    assert run.extra["blacklisted_regions"] == [("repair", (0.,))]
    assert run.returned_value == 9 and run.ledger.n_evals == 2
    assert run.returned_candidate.x == (1.,) and not run.cuts


@pytest.mark.parametrize("mode,refine", [("auto", True), ("sweep", True), ("two_level", False)])
def test_pruning_does_not_advance_other_support_streams(mode, refine):
    def search(prune):
        arena = RestartGrid()
        if not refine:
            arena.refine = None
        if prune:
            arena.support_bound = lambda box, s, rows: (-math.inf, VERIFIED) if not s else None
        run = run_arm(arena, "A1_bound_only", scheduler_mode=mode, **OPTIONS)
        assert run.ledger.n_base_evals == (0 if prune else 2)
        return [t["candidate_id"] for t in run.trace if t["support"] == CENTER]

    stream = search(False)
    assert len(set(stream)) == 2 and stream == search(True)


def test_flat_refinement_cycles_through_all_pairs():
    class Joint(RestartGrid):
        upper = {"repair": 80, "improve": 90}
        scores = {**RestartGrid.scores, "improve": {(): 5, SIDE: 8}}

    arena = Joint()
    run = run_arm(arena, "B2_flat_joint", **OPTIONS)
    pairs = [(box, support) for box in arena.upper for support in arena.scores[box]]
    visits = [(t["box_id"], t["support"]) for t in run.trace]
    assert len(visits) == 2 * len(pairs)
    assert set(visits[:len(pairs)]) == set(visits[len(pairs):]) == set(pairs)
    with pytest.raises(ValueError, match="scheduler"):
        run_arm(arena, "B2_flat_joint", scheduler_mode="random", **OPTIONS)


@pytest.mark.parametrize("upper_bound", [1e100, math.inf])
def test_class_warmup_and_cyclic_cpu_share_prevent_starvation(upper_bound, clock):
    class Skewed(Grid):
        def get_boxes(self):
            return [BoxSpec(key, "hot", upper_bound, VERIFIED, ((),)) for key in ("a", "b")] + [
                BoxSpec("many", "cold", 1e9, VERIFIED, tuple((str(i),) for i in range(32)))
            ]

        def refine(self, box, support, start, deadline_sec, **kwargs):
            assert deadline_sec == pytest.approx(min(8 - clock.now, 8 / 12))
            hot = box.class_id == "hot"
            clock.now += .125 if hot else .0625
            score = 1000 * clock.now if hot else 0.0
            candidate = Candidate(box.box_id, support, (clock.now,), {})
            ev = EvalResult(str(clock.now), score, score, 0, True, True, VERIFIED)
            return RefinementResult(candidate, ev)

    run = run_arm(Skewed(), "A1_bound_only", **{**OPTIONS, "cpu_deadline_sec": 8.0})
    assert run.trace[0]["box_id"] in ("a", "b") and run.trace[1]["box_id"] == "many"
    # A quarter of the remaining CPU buys ten full cyclic rounds at .1875 each.
    cold = [t["support"] for t in run.trace if t["box_id"] == "many"]
    assert len(cold) >= 10 and len(set(cold[:10])) == 10
    assert run.ledger.total_cpu_sec == 8 and not run.cuts


@pytest.mark.parametrize("arm,witness,status,expected", [
    ("M_full", None, VERIFIED, {(), SIDE, ("near",)}),
    ("M_full", None, NUMERICAL, {()}),
    ("M_frozen_inc", replace(FROZEN, value=11), VERIFIED, {(), SIDE}),
    ("M_frozen_inc", None, VERIFIED, {()}),
])
def test_support_bounds_require_strict_verified_threshold(arm, witness, status, expected, clock):
    class Screen(RestartGrid):
        scores = {"repair": {(): None, CENTER: 12, SIDE: 10, ("near",): 11, WEAK: 3, BLIND: 4}}

        def get_boxes(self):
            return [replace(box, scope_fingerprint="grid-1") for box in super().get_boxes()]

        def warm_start_candidate(self):
            return FROZEN.candidate

        def evaluate(self, candidate, extract_cert=True):
            return replace(super().evaluate(candidate, extract_cert), status=status)

        def support_bound(self, box, support, resource_rows):
            clock.now += .015625
            if support == WEAK:
                return -math.inf, NUMERICAL
            if support == BLIND:
                return 4, UNKNOWN
            return BoxBound(self.scores["repair"][support] if support else -math.inf, VERIFIED)

    arena = Screen()
    run = run_arm(arena, arm, initial_frozen_incumbent=witness, **OPTIONS)
    supports = set(arena.scores["repair"])
    assert run.ledger.relaxation_sec == .015625 * len(supports)  # Once across both restarts.
    assert run.ledger.n_support_cuts == len(expected)
    assert {cut.scope_fingerprint for cut in run.support_cuts} == {"grid-1"}
    assert {cut["support"] for cut in run.extra["support_cuts"]} == expected
    assert {t["support"] for t in run.trace[1:]} == supports - expected
    assert not run.cuts and not run.pruned_box_ids  # Exhaustion alone cannot close a box.


def test_new_resource_rows_invalidate_cached_support_bounds():
    scopes = []

    class RowScreen(RestartGrid):
        def support_bound(self, box, support, resource_rows):
            if not support:
                scopes.append(tuple(row.row_id for row in resource_rows))
                if resource_rows:
                    return -math.inf, VERIFIED

    run = run_arm(RowScreen(), "M_full", **OPTIONS)
    assert scopes == [(), ("floor",)]
    assert run.ledger.n_support_cuts == run.ledger.n_base_evals == 1
    assert run.support_cuts[0].proof_refs == ("floor",)
    assert not run.cuts


@pytest.mark.parametrize("exclude_null", [False, True])
@pytest.mark.parametrize("ceiling", [9, -math.inf])
def test_box_cut_uses_complete_cover_of_verified_supports(exclude_null, ceiling):
    class Cover(RestartGrid):
        upper = {"repair": 80, "covered": 50}
        scores = {"repair": {CENTER: 12},
                  "covered": {(): None, WEAK: None, SIDE: 9 if ceiling == 9 else None}}
        prove_resource_rows = None

        def warm_start_candidate(self):
            return FROZEN.candidate

        def support_bound(self, box, support, resource_rows):
            if box.box_id == "covered" and (support or not exclude_null):
                return (ceiling if support == SIDE else -math.inf), VERIFIED

        def extract_violation_cert(self, candidate, ev, derivative_cache=None):
            return ViolationCert("failure", "covered", (), (), {}, None, ((),), (), VERIFIED, 0.)

    arena = Cover()
    run = run_arm(arena, "M_full" if exclude_null else "M_no_res_fb", **OPTIONS)
    assert run.ledger.n_support_cuts == 3
    assert all(cut.incumbent_value == 12 and cut.incumbent_witness_id == run.best_verified_witness_id
               for cut in run.support_cuts)
    assert run.pruned_box_ids == ["covered"] and len(run.cuts) == 1
    assert run.cuts[0].upper_bound == ceiling and run.cuts[0].support == ()
    oracle = {b.box_id: arena.oracle_best_for_box(b) for b in arena.get_boxes()}
    audit = verify_cuts_against_oracle(run, oracle)
    assert audit["n_checked"] == 1 and audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0
