"""Audit P1-1 and P1-2. All calibration and gate evidence here is synthetic."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hegel_machine.track_b import p1_planning as plan, power_sim as ps
from hegel_machine.track_b.protocol import CalibratedModel
from hegel_machine.track_b.simulator import LightTunnel, Pilot, Reference, pilot_from_calibration
from test_track_b_r55_r58 import _eligible_example


DESIGN = plan.P1Design(plan.ADAPTIVE)


@pytest.fixture(scope="module")
def eligible():
    inputs = SimpleNamespace(s_0=1., gamma_star=1., tau_one_sided=.8, tau_two_sided=1.6, motion_s_per_deg=.01)
    return _eligible_example(inputs)


@pytest.fixture(params=(DESIGN, plan.P1Design(plan.LOCKED, 2)), ids=("adaptive", "locked"))
def design(request):
    return request.param


def _evidence(pilot, design=DESIGN, **fields):
    # Build a complete matching row independently, even when eligibility fails early.
    digest = ps.calibration_fingerprint(pilot)
    contract = design.contract
    row = dict(calibration_fingerprint=digest, design_fingerprint=design.design_fingerprint(digest),
               design_version=design.design_version, estimand=design.estimand, design_contract=contract,
               probe_angle_deg=contract["probe_angle_deg"], execution_mode=contract["session_strategy"],
               batch_sizes=list(contract["horizons"]), guard=list(design.safeguards), N_cross=design.n,
               exploratory_only=False, power={"lcb95": .86}, boundary_type_i={"max_type_i": .04})
    row.update(fields)
    return {stress: {str(design.n): dict(row, stress=stress)} for stress in ps.P1_STRESSES}


def _accepts(pilot, evidence, design=DESIGN):
    return ps.select_p1_design(pilot, design=design, evidence=evidence)["qualified_for_p1"]


@pytest.mark.parametrize("changes", [
    dict(calibration_status="engineering_only"), dict(production_eligible=False),
    dict(reset_design="pending_review"),
    dict(calibration_status="engineering_only", production_eligible=False, reset_design="pending_review"),
])
def test_p1_1_reimported_source_disqualifies_fresh_matching_evidence(eligible, design, changes):
    source = deepcopy(eligible.diagnostics["calibration"])
    source.update(changes)
    candidate = pilot_from_calibration(source, seed=42)
    original = ps.calibration_fingerprint(eligible)
    changed = ps.calibration_fingerprint(candidate)
    assert original != changed and design.design_fingerprint(original) != design.design_fingerprint(changed)
    assert _accepts(eligible, _evidence(eligible, design), design) is True
    assert _accepts(candidate, _evidence(candidate, design), design) is False


@pytest.mark.parametrize("section", ["calibration", "diagnostics", "operating_contract"])
@pytest.mark.parametrize("changes", [
    dict(calibration_status="unqualified"), dict(production_eligible=False), dict(reset_design=None),
    dict(reset_design="pending_review"), dict(l4_full_complete=False), dict(l4a_status="incomplete"),
    dict(washout_unresolved=True),
])
def test_p1_1_disqualifier_in_any_provenance_section(eligible, section, changes):
    candidate = deepcopy(eligible)
    d = candidate.diagnostics
    target = d if section == "diagnostics" else d[section]
    target.update(changes)
    if section == "operating_contract":
        d["calibration"]["operating_contract"].update(changes)
    assert ps.calibration_fingerprint(candidate) != ps.calibration_fingerprint(eligible)
    assert _accepts(candidate, _evidence(candidate)) is False


@pytest.mark.parametrize("status", [None, "passed"])
def test_p1_1_explicit_qualified_metadata_is_allowed(eligible, status):
    source = deepcopy(eligible.diagnostics["calibration"])
    source.update(calibration_status="qualified", production_eligible=True, reset_design="within_session",
                  l4a_status=status, washout_unresolved=False)
    candidate = pilot_from_calibration(source, seed=42)
    assert _accepts(candidate, _evidence(candidate)) is True


@pytest.mark.parametrize("angle,expected", [
    (35., "52366c2857790af20ac20b096c6f16f64b841a90a9352b7794f4c69b8e4c3a5d"),
    (45., "c7c1e476e94a5ded9a666bb478909466c83dea286f1ef476dff2156bb15568e4"),
])
def test_p1_1_historical_fingerprint_bytes(angle, expected):
    model = CalibratedModel(.005, .5, 45., 50., .02, .03, .009, 1., 2., "one_sided", 1., 2.,
                            probe_angle_deg=angle)
    original = Pilot(model, Reference(1., 0., 0., 1., (0., 1.)), {})
    assert ps.calibration_fingerprint(original) == expected


def test_p1_1_doubled_vis_normalization_changes_reading_and_prevents_reuse(eligible):
    ref = eligible.reference
    changed = replace(eligible, reference=replace(ref, vis_parallel=2 * ref.vis_parallel))

    def reading(pilot):
        return LightTunnel(pilot, 17, 20).probe("A_plus", "one_sided")[0][0]

    assert reading(eligible) > 0 and reading(changed) == reading(eligible) / 2
    assert ps.calibration_fingerprint(eligible) != ps.calibration_fingerprint(changed)
    assert not _accepts(changed, _evidence(eligible))
    assert not plan._eligible_b255(changed)
    assert ps.calibration_fingerprint(eligible) != ps.calibration_fingerprint(
        replace(eligible, reference=replace(ref, ir_range=(0., 20.))))


@pytest.mark.parametrize("change", [
    "paired_1_4", "G255", "l3_failed", "partial_unreconciled", "partial", "unreconciled",
    "declared_only", "wrong_contract", "wrong_reference", "unqualified_status", "missing_source",
])
def test_p1_1_contradictions_reject_even_rebound_evidence(eligible, change):
    candidate = deepcopy(eligible)
    source = candidate.diagnostics["calibration"]
    if change == "paired_1_4":
        source["L4"]["paired_k_values"] = [1, 4]
    elif change == "G255":
        source["L3"]["authorized_illumination"] = "G255"
    elif change == "l3_failed":
        source["L3"]["l3_qualified"] = False
    elif change == "partial_unreconciled":
        source.update(acquisition_status="partial", wallet_reconciled=False)
    elif change == "partial":
        source["acquisition_status"] = "partial"
    elif change == "unreconciled":
        source["wallet_reconciled"] = False
    elif change == "declared_only":
        del source["L4"]["paired_trial"]["12"]
    elif change == "wrong_contract":
        source["operating_contract"]["settling_wait_ms"] = 500
    elif change == "wrong_reference":
        source["L2"]["qualified_reference"] = None
    elif change == "unqualified_status":
        source["L3"]["calibration_status"] = "engineering_only"
    elif change == "missing_source":
        del source["operating_contract"]
    assert ps.calibration_fingerprint(candidate) != ps.calibration_fingerprint(eligible)
    assert not _accepts(candidate, _evidence(eligible))
    assert not plan._eligible_b255(candidate)


@pytest.mark.parametrize("change", ["L3", "paired", "price", "washout", "request", "evaluator", "nonfinite"])
def test_p1_1_timing_must_agree_with_the_imported_diagnostics(eligible, change):
    candidate = deepcopy(eligible)
    d = candidate.diagnostics
    cal = d["calibration"]
    if change == "L3":
        cal["L3"]["diagnostic_seconds"]["one_sided"] += .01
    elif change == "paired":
        cal["L4"]["paired_trial"]["4"] = cal["L4"]["paired_trial"].pop("12")
    elif change == "price":
        cal["L4"]["gamma_star"] = 2.
    elif change == "washout":
        d["washout_seconds"] += 1.
    elif change == "request":
        cal["L4"]["request_overhead_s"] = False
    elif change == "evaluator":
        d["evaluator_overhead_s"] += .5
    elif change == "nonfinite":
        cal["L4"]["s_0"] = float("nan")
    assert not plan._eligible_b255(candidate)
    assert not _accepts(candidate, _evidence(eligible))


@pytest.mark.parametrize("fields", [
    dict(power={"lcb95": True}, boundary_type_i={"max_type_i": False}),
    dict(power={"lcb95": True}), dict(boundary_type_i={"max_type_i": False}),
    dict(power={"successes": 0, "replicates": 100, "lcb95": .86}),
    dict(boundary_type_i={"max_type_i": .04, "low_zero": {"rate": .31}, "high_zero": {"rate": .35}}),
    dict(boundary_type_i={"max_type_i": .04, "low_zero": {"hits": 32, "replicates": 100}}),
    dict(power={"hits": 90, "replicates": 100, "rate": .90, "lcb95": .86}),
    dict(power={"hits": 90, "replicates": 100, "rate": .98, "lcb95": .86}),
    dict(power={"hits": 101, "replicates": 100, "lcb95": .86}),
    dict(power={"hits": False, "replicates": 100, "lcb95": .86}),
    dict(power={"hits": 100, "replicates": float("inf"), "lcb95": .86}),
    dict(power={"lcb95": .86, "rate": .82}), dict(power={"lcb95": .86, "ucb95": float("nan")}),
    dict(boundary_type_i={"max_type_i": .04, "high_zero": {"rate": False}}),
    dict(boundary_type_i={"max_type_i": .04, "high_zero": {"rate": float("nan")}}),
    dict(budget={"p95_usd_with_reserve": True}), dict(budget={"p95_credits": float("inf")}),
    dict(replicates=False), dict(batch_sizes=[True, 12]), dict(guard=[False, 0.]),
    dict(completion_rate=True), dict(completion_rate=.7), dict(full_calendar_fits_fraction=float("nan")),
    dict(admission_adjusted_power={"rate": False}), dict(conditional_full_data_power={"rate": float("inf")}),
    dict(replicates=200, power=ps.binomial_summary(90, 100)),
])
def test_p1_2_malformed_or_inconsistent_evidence_cannot_qualify(eligible, fields):
    assert _accepts(eligible, _evidence(eligible))
    assert not _accepts(eligible, _evidence(eligible, **fields))


def test_p1_2_exact_limits_and_rates_are_accepted_only_when_consistent(eligible):
    power = ps.binomial_summary(90, 100)
    low = ps.binomial_summary(3, 100)
    high = ps.binomial_summary(4, 100)
    evidence = _evidence(eligible, power=power,
                         boundary_type_i=dict(max_type_i=.04, low_zero=low, high_zero=high))
    assert _accepts(eligible, evidence)
    high["ucb95"] += .01
    assert not _accepts(eligible, evidence)


@pytest.mark.parametrize("fields", [
    dict(negative_K1=ps.binomial_summary(0, 100), positive_K12=ps.binomial_summary(0, 100)),
    dict(conditional_full_data_power=ps.binomial_summary(0, 100)),
    dict(admission_adjusted_power=ps.binomial_summary(99, 100)),
    dict(full_data_power=ps.binomial_summary(89, 100)),
    dict(adjusted_power=ps.binomial_summary(91, 100)),
    # The rates alone are compatible, but these cannot be the same trials.
    dict(negative_K1=ps.binomial_summary(190, 200)),
    dict(full_data_power=ps.binomial_summary(190, 200)),
    dict(adjusted_power=ps.binomial_summary(80, 200)),
])
def test_p1_2_incompatible_success_counts(eligible, design, fields):
    evidence = _evidence(eligible, design, power=ps.binomial_summary(90, 100), **fields)
    assert _accepts(eligible, evidence, design) is False


def test_p1_2_compatible_success_counts(eligible, design):
    evidence = _evidence(eligible, design, power=ps.binomial_summary(90, 100),
                         negative_K1=ps.binomial_summary(90, 100), positive_K12=ps.binomial_summary(94, 100),
                         conditional_full_data_power=ps.binomial_summary(95, 100),
                         admission_adjusted_power=ps.binomial_summary(87, 100))
    assert _accepts(eligible, evidence, design) is True


@pytest.mark.parametrize("key,extra", [("negative_K1", -1), ("adjusted_power", 1)])
def test_p1_2_one_impossible_success_cannot_hide_in_rate_tolerance(eligible, design, key, extra):
    n = 10**13
    joint = ps.binomial_summary(n - 1, n)
    other = {"successes": n - 1 + extra, "replicates": n}
    assert abs(joint["rate"] - other["successes"] / n) < 1e-12
    evidence = _evidence(eligible, design, power=joint, **{key: other})
    assert _accepts(eligible, evidence, design) is False


@pytest.mark.parametrize("key", ["negative_K1", "positive_K12", "conditional_full_data_power",
                                 "full_data_power", "admission_adjusted_power", "adjusted_power"])
def test_p1_2_subset_rates_without_counts(eligible, design, key):
    direction = 1 if "adjusted" in key else -1
    for delta, expected in ((5e-13, True), (2e-12, False)):
        evidence = _evidence(eligible, design, power=dict(rate=.90, lcb95=.86),
                             **{key: {"rate": .90 + direction * delta}})
        assert _accepts(eligible, evidence, design) is expected


@pytest.mark.parametrize("options", [dict(draws=True), dict(planning_blocks=False), dict(replicates=float("inf"))])
def test_p1_2_invalid_selector_counts(eligible, options):
    result = ps.select_p1_design(eligible, design=DESIGN, evidence=_evidence(eligible), **options)
    assert not result["qualified_for_p1"]


@pytest.mark.parametrize("options", [dict(extra_wait_s_per_path=True), dict(overhead_s_per_request=True),
                                     dict(safeguards=(False, 0.))])
def test_p1_2_boolean_design_numbers(options):
    with pytest.raises(ValueError):
        plan.P1Design(plan.LOCKED, **options)
