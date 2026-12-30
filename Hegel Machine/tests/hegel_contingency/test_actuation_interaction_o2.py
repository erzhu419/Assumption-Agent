"""Exact arithmetic and selected-class checks against both sealed DEV receipts."""

from fractions import Fraction
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from scipy.sparse import csr_matrix

PROJECT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(PROJECT / "src"), str(PROJECT / "scripts/hegel_contingency"), *sys.path]):
    import compute_o2_actuation_interaction as cli
    from hegel_contingency import actuation_interaction_o2 as analysis
    from hegel_contingency import causal_frontier_o2 as frontier
    from hegel_contingency import shared_lower_bound_o2 as lp


@pytest.fixture(scope="module")
def inputs():
    return analysis.load_inputs()


def _synthetic(i, *, occupied=False):
    # A cost of exactly 1/2048 per m/s. A single B0 spike at t=1 is
    # unreachable under either ceiling, and constant cruise attains the minimum.
    return frontier.root_from_receipt(dict(
        root_id=i, root_uid=f"r{i}", variant_uid=f"v{i}", family_uid="f",
        criticality_stratum="S0", gear=1, mechanism="occ_ped_dart",
        v_ref=2048 / 157, m_safe=False, b0_safe=False, m_er_safe=False,
        obs_delay_s=0., sightline_m=50., hazard_near_m=61., hazard_far_m=67.,
        hazard_onset_tick=95, hazard_radius_m=.4, occ_near_m=None, occ_y_m=3.,
        hazard_y_m=[0. if occupied and 105 <= t <= 115 else 3. for t in range(157)],
        follower_gap_m=25., follower_speed_mps=12., follower_delay_s=1.3,
        completion_m=101., prehistory_s=3.5, b0_speed_mps=[12., 12.5] + [12.] * 155,
        b0_brake=[0.] * 157, b0_steer=[0.] * 157, b0_accel_mps2=[0.] * 157))


@pytest.mark.parametrize("fifo", [0, 6])
def test_exact_two_root_optimum_and_initial_boxes(fifo):
    roots = [_synthetic(0), _synthetic(1)]
    caps, _ = analysis._ceiling_and_delivery(roots[0], fifo)
    assert caps[:fifo + 2] == [12.] * (fifo + 2)
    assert caps[fifo + 2] == 12.5
    problem = analysis._TightLP(fifo)
    _, accel = problem.plan(roots[0], caps, True)
    assert problem.bounds[accel[0]] == ((0., 0.) if fifo else (-lp.SLEW, lp.SLEW))
    assert problem.bounds[accel[5]] == ((0., 0.) if fifo else (-lp.BRAKE, lp.ACCEL))
    result = analysis.solve_class(roots, fifo_ticks=fifo, shared=True)
    lo, hi = Fraction(result["dual_fraction_str"]), Fraction(result["primal_fraction_str"])
    assert lo == Fraction(2, 4096) <= hi < lo + Fraction(1, 10**8)
    assert result["acceleration_ties"] == fifo + 95
    assert lp.FIFO == 6


@pytest.mark.parametrize("fifo", [0, 6])
def test_synthetic_threat_forces_shared_cost_and_transitive_ties(fifo):
    roots = [_synthetic(0, occupied=True), _synthetic(1), _synthetic(2)]
    independent = analysis.solve_class(roots, fifo_ticks=fifo, shared=False)
    shared = analysis.solve_class(roots, fifo_ticks=fifo, shared=True)
    assert independent["acceleration_ties"] == fifo + 95
    assert shared["acceleration_ties"] == 4 * (fifo + 95)
    assert (Fraction(independent["dual_fraction_str"]) <= Fraction(independent["primal_fraction_str"])
            < Fraction(shared["dual_fraction_str"]) <= Fraction(shared["primal_fraction_str"]))


def test_exact_checker_rejects_sub_ulp_row_and_box_violations():
    matrix = csr_matrix([[1., 1.]])
    costs = [.1, .1]
    bounds = [(0., 1.), (0., 1.)]
    tiny = Fraction(1, 2**100)
    verify = analysis._verify_primal
    assert verify(matrix, [1.], costs, bounds, [1 - tiny, tiny]) == Fraction.from_float(.1)
    with pytest.raises(ArithmeticError, match="inequality 0"):
        verify(matrix, [1.], costs, bounds, [Fraction(1), tiny])
    with pytest.raises(ArithmeticError, match="box 0"):
        verify(matrix, [2.], costs, bounds, [1 + tiny, Fraction()])


def test_corrupt_projection_cannot_issue_a_certificate(monkeypatch):
    original = analysis._TightLP._project

    def corrupt(self, x):
        point = original(self, x)
        point[self.plans[0][0][1]] -= Fraction(1, 2**100)
        return point

    monkeypatch.setattr(analysis._TightLP, "_project", corrupt)
    with pytest.raises(ArithmeticError, match="inequality"):
        analysis.solve_class([_synthetic(0)], fifo_ticks=0, shared=True)
    assert lp.FIFO == 6


@pytest.mark.parametrize("places", [6, 8])
@pytest.mark.parametrize("endpoint", [Fraction("0.04085153"), Fraction("-0.1"), Fraction(0)])
def test_outward_floor_ceil_never_round_inward_even_below_one_ulp(places, endpoint):
    tiny = Fraction(1, 10**60)
    for lo, hi in ((endpoint - tiny, endpoint + tiny), (endpoint, endpoint)):
        low, high = map(lambda x: Fraction(str(x)), analysis.outward((lo, hi), places))
        assert low <= lo <= hi <= high
        assert max(lo - low, high - hi) < Fraction(1, 10**places)
    with pytest.raises(ValueError):
        analysis.outward((endpoint + tiny, endpoint), places)


def test_price_and_ratio_use_opposite_interval_endpoints():
    # Exercise interval algebra separately from numerical optimization.
    values = {(0, "independent_tight"): ("0.018889883570", "0.018889884110"),
              (0, "shared_tight"): ("0.025489718619", "0.025489719229"),
              (6, "independent_tight"): ("0.027441834883", "0.027441835478"),
              (6, "shared_tight"): ("0.040851534616", "0.040851535436")}
    bounds = {k: tuple(map(Fraction, v)) for k, v in values.items()}
    result = analysis._interaction(bounds)
    zero, six = result["P_share"]["0"], result["P_share"]["6"]
    assert zero["outward_8dp"] == [0.00659983, 0.00659984]
    assert six["outward_8dp"] == [0.01340969, 0.01340971]
    assert result["interaction"]["outward_8dp"] == [0.00680986, 0.00680987]
    assert result["interaction"]["outward_6dp"] == [0.006809, 0.006810]
    lo, hi = map(Fraction, result["amplification_ratio_interval"]["exact"])
    assert 2 < lo == Fraction(six["exact"][0]) / Fraction(zero["exact"][1])
    assert hi == Fraction(six["exact"][1]) / Fraction(zero["exact"][0])
    assert result["exceeds_2x"] is True
    bounds[0, "shared_tight"] = bounds[0, "independent_tight"]
    with pytest.raises(ArithmeticError, match="positivity"):
        analysis._interaction(bounds)


@pytest.mark.parametrize("flag", ["--o2-receipt", "--lp-receipt"])
def test_pin_before_decode_and_exclusive_cli_output(tmp_path, flag):
    changed, output = tmp_path / "dev.json", tmp_path / "result.json"
    changed.write_bytes(b"invalid JSON")
    args = [flag, str(changed), "--output", str(output)]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.main(args)
    assert not output.exists()
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert output.read_bytes() == b"existing"


@pytest.mark.parametrize("module", [frontier, lp])
def test_module_tamper_rejected_before_receipt_parse(monkeypatch, tmp_path, module):
    changed = tmp_path / "module.py"
    changed.write_bytes(Path(module.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(module, "__file__", str(changed))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        analysis.load_inputs()


def test_reject_stale_information_clock(inputs, monkeypatch):
    _, published, groups = inputs
    audit = dict(published["input_class_audit"], legacy_clock=True)
    monkeypatch.setattr(lp, "_dev_classes", lambda panel, historical_reproduction:
                        (groups, published["input_world_digest"], audit))
    with pytest.raises(ValueError, match="current-clock"):
        analysis.load_inputs()


def test_real_factorial_necessity_and_bank_brackets(inputs):
    panel, published, groups = inputs
    result = analysis._factorial_correction(panel, groups)
    assert result["total_replays"] == 320
    assert result["jointly_necessary"] == 14
    assert len(result["multiple_substitutions_required"]) == 15
    assert result["root_ids_by_category"]["brake_only_necessary"] == [29, 57]
    assert result["root_ids_by_category"]["delay_only_necessary"] == [63]
    assert result["root_ids_by_category"]["neither_individually_necessary_or_unresolved"] == [20, 41, 51]
    assert result["r57_alternative_minimal_sufficient_sets"] == [
        ["brake_response", "actor_dimensions"], ["brake_response", "actuation_delay"]]
    assert result["unresolved_root_ids"] == [20, 51]
    assert analysis._bank_brackets(panel, published) == {
        "without_ER": {"C_shared": [0.040851, 0.098296], "C_shared_gear": [0.040456, 0.109020]},
        "with_ER": {"C_shared": [0.040851, 0.134108], "C_shared_gear": [0.040456, 0.142047]}}


@pytest.mark.parametrize("ids", [[20, 21, 23], [60, 61, 63], [22]])
def test_real_current_clock_classes_and_published_duals(inputs, ids):
    panel, published, groups = inputs
    assert len(groups) == 43 and sum(map(len, groups)) == panel["N"] == 84
    index = next(i for i, row in enumerate(published["per_class"]) if row["root_ids"] == ids)
    reference = published["per_class"][index]["dual_verification"]
    for d in (6, 0):
        for name in analysis.PRIMARY:
            record = analysis.solve_class(groups[index], fifo_ticks=d, shared=name == "shared_tight")
            lower = Fraction(record["dual_fraction_str"])
            assert lower <= Fraction(record["primal_fraction_str"]) < lower + Fraction(1, 10**7)
            if d == 6:
                assert abs(lower - Fraction(reference[name]["dual_fraction_str"])) < Fraction(1, 10**13)
            if ids == [20, 21, 23]:
                assert record["optimistic_delivery_ticks"] == [104 if d else 103, 99, 113]
                assert record["acceleration_ties"] == ({6: 654, 0: 616} if name == "shared_tight"
                                                        else {6: 334, 0: 315})[d]
    free = analysis.solve_class(groups[index], fifo_ticks=0, shared=True, gear_hull=False)
    assert Fraction(free["dual_fraction_str"]) <= lower + Fraction(1, 10**13)
    assert lp.FIFO == 6
