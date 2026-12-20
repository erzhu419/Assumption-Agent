"""Audit P1-1 and P1-2. All calibration and gate evidence here is synthetic."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hegel_machine.track_b import p1_planning as plan, power_sim as ps
from hegel_machine.track_b.protocol import CalibratedModel
from hegel_machine.track_b.simulator import LightTunnel, Pilot, Reference, pilot_from_calibration
from test_track_b_r55_r58 import _eligible_example, _selector_evidence


DESIGN = plan.P1Design(plan.ADAPTIVE)


@pytest.fixture(scope="module")
def eligible():
    inputs = SimpleNamespace(s_0=1., gamma_star=1., tau_one_sided=.8, tau_two_sided=1.6, motion_s_per_deg=.01)
    return _eligible_example(inputs)


@pytest.fixture(params=(DESIGN, plan.P1Design(plan.LOCKED, 2)), ids=("adaptive", "locked"))
def design(request):
    return request.param


def _evidence(pilot, design=DESIGN, **fields):
    return _selector_evidence(pilot, design, **fields)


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


@pytest.mark.parametrize("section,key,value", [
    ("operating_contract", "reference_qualification_status", "unqualified"),
    ("operating_contract", "paired_k_execution_authorized", False),
    ("L2", "l2_ready", False),
    ("L4", "paired_timing_acquired", False),
    ("L2", "authorized_illumination", "G255"),
    ("L3", "diagnostic_acquisition_status", "partial"),
    ("L4", "l4_full_complete", False),
])
@pytest.mark.parametrize("remove", [False, True])
def test_turn18_qualification_holds_and_absent_affirmations(eligible, design, section, key, value, remove):
    assert isinstance(plan.QualificationRecord.validate(eligible), plan.QualificationRecord)
    assert _accepts(eligible, _evidence(eligible, design), design)
    source = deepcopy(eligible.diagnostics["calibration"])
    if remove:
        del source[section][key]
    else:
        source[section][key] = value
    fresh = pilot_from_calibration(source, seed=42)
    assert ps.calibration_fingerprint(fresh) != ps.calibration_fingerprint(eligible)
    assert not _accepts(fresh, _evidence(fresh, design), design)


@pytest.mark.parametrize("section", ["calibration", "diagnostics", "operating_contract", "L2", "L3", "L4"])
@pytest.mark.parametrize("changes", [
    dict(calibration_status="unqualified"), dict(production_eligible=False), dict(reset_design=None),
    dict(reset_design="pending_review"), dict(l4_full_complete=False), dict(l4a_status="incomplete"),
    dict(washout_unresolved=True),
    dict(status="partial"), dict(acquisition_status="partial"), dict(wallet_reconciled=False),
    dict(paired_k_execution_authorized=1), dict(l2_ready=False), dict(qualified_reference=None),
    dict(reference_qualification_status="unqualified"), dict(paired_timing_acquired=False),
    dict(reference_strategy="nominal_vis_3"), dict(reference_population_qualified=False),
    dict(reset_qualified=False), dict(unsupported_reference_extrapolation=True),
    dict(washout_s=None), dict(l3_qualified=False), dict(authorized_illumination="G255"),
    dict(paired_k_values=[True, 12]), dict(qualification_version="old"),
])
def test_p1_1_disqualifier_in_any_provenance_section(eligible, section, changes):
    candidate = deepcopy(eligible)
    d = candidate.diagnostics
    target = d if section == "diagnostics" else d.get(section, d["calibration"].get(section))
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


@pytest.mark.parametrize("section,fields", [
    *(("L2", {key: True}) for key in ("clipped", "low_clipped", "high_clipped", "operational_low_clipped",
                                       "operational_vis_low_clipped")),
    *(("L3", {key: False}) for key in ("diagnostics_acquired", "diagnostic_row_support_verified",
                                      "b255_entry_passed", "remedy_reference_consistent", "remedy_ordering_robust")),
    ("L3", dict(remedy_ordering_status="unresolved")),
    ("L3", dict(remedy_reference_consistency={"consistent": False})),
    ("L3", dict(b255_entry_check={"passed": False})),
    (None, dict(l4_scope="L4A_nominal_routine_and_1s_carryover")),
    (None, dict(interruption="UserError")),
])
def test_turn18_optional_historical_holds(eligible, design, section, fields):
    source = deepcopy(eligible.diagnostics["calibration"])
    (source[section] if section else source).update(fields)
    fresh = pilot_from_calibration(source, seed=42)
    assert ps.calibration_fingerprint(fresh) != ps.calibration_fingerprint(eligible)
    assert not _accepts(fresh, _evidence(fresh, design), design)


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


@pytest.mark.parametrize("per_delivery,total,ok", [
    (0., 0., True), (0., .01, False), (0., 1e-14, False), (.01, 0., False),
    (.01, .24, False), (False, 0., False), (0., False, False),
])
def test_turn18_simultaneous_ir_timing_cannot_be_overridden(eligible, design, per_delivery, total, ok):
    source = deepcopy(eligible.diagnostics["calibration"])
    source["L4"].update(evaluator_overhead_s_per_delivery=per_delivery,
                        evaluator_timing={"device_s": total})
    fresh = pilot_from_calibration(source, seed=42)
    assert _accepts(fresh, _evidence(fresh, design), design) is ok


def test_turn18_evaluator_sources_and_timing_copies_agree(eligible, design):
    source = deepcopy(eligible.diagnostics["calibration"])
    source["L2"].update(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    source["L4"].update(evaluator_overhead_s_per_delivery=.01, evaluator_timing={"device_s": .24})
    fresh = pilot_from_calibration(source, seed=42)
    assert _accepts(fresh, _evidence(fresh, design), design)
    fresh.diagnostics["calibration"]["L4"]["evaluator_timing"]["device_s"] += .001
    assert not _accepts(fresh, _evidence(fresh, design), design)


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
    low = ps.binomial_summary(0, 100)
    high = ps.binomial_summary(1, 100)
    evidence = _evidence(eligible, power=power,
                         boundary_type_i=dict(max_type_i=.01, low_zero=low, high_zero=high,
                                              corner=low, marginal_low=low, marginal_high=high))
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
                         negative_K1=ps.binomial_summary(95, 100), positive_K12=ps.binomial_summary(97, 100),
                         conditional_full_data_power=ps.binomial_summary(95, 100),
                         completion_rate=.95, full_calendar_fits_fraction=.96,
                         admission_adjusted_power=ps.binomial_summary(87, 100))
    assert _accepts(eligible, evidence, design) is True


@pytest.mark.parametrize("fields", [
    dict(full_calendar_fits_fraction=0., admission_adjusted_power=ps.binomial_summary(890, 1000)),
    dict(conditional_full_data_power=ps.binomial_summary(1000, 1000)),
    dict(negative_K1=ps.binomial_summary(1000, 1000), positive_K12=ps.binomial_summary(1000, 1000)),
    dict(power={"lcb95": .86}),
    dict(power={"successes": 900, "lcb95": ps.binomial_summary(900, 1000)["lcb95"]}),
    dict(power={"successes": 900, "hits": 899, "replicates": 1000}),
    dict(power={"successes": 900, "rejections": 899, "replicates": 1000}),
    dict(power={"successes": 900, "count": 899, "replicates": 1000}),
    dict(power={"successes": 900, "rate": .9000000000001, "replicates": 1000}),
    dict(endpoint_basis="completed"), dict(endpoint_basis="invalid"),
    dict(boundary_type_i={"max_type_i": .04}),
    dict(completed_trials=True), dict(admitted_calendars=True),
    dict(completion_rate=.9995), dict(full_calendar_fits_fraction=.9995),
    dict(completed_trials=999, completion_rate=1.),
    dict(admitted_calendars=999, full_calendar_fits_fraction=1.),
    dict(power_gate=False), dict(size_gate=False),
])
def test_turn18_inconsistent_or_incomplete_counts(eligible, design, fields):
    assert not _accepts(eligible, _evidence(eligible, design, **fields), design)


@pytest.mark.parametrize("cell", plan.NULL_CELLS)
@pytest.mark.parametrize("malformation", ["missing", "summary", "count", "denominator", "inflated_max"])
def test_turn18_requires_every_exact_null_cell(eligible, cell, malformation):
    boundary = dict(max_type_i=.04, **{key: ps.binomial_summary(40, 1000) for key in plan.NULL_CELLS})
    if malformation == "missing":
        del boundary[cell]
    elif malformation == "summary":
        boundary[cell] = {"rate": .04}
    elif malformation == "count":
        boundary[cell] = ps.binomial_summary(41, 1000)
    elif malformation == "denominator":
        boundary[cell] = ps.binomial_summary(4, 100)
    elif malformation == "inflated_max":
        boundary["max_type_i"] += 2e-12
    assert not _accepts(eligible, _evidence(eligible, boundary_type_i=boundary))


@pytest.mark.parametrize("event,lo,hi", [
    ("full_and_completed", 900, 940), ("joint_and_admitted", 840, 900),
    ("raw_endpoints", 900, 940), ("no_full_data", 900, 940),
    ("completed_endpoints", 890, 920),
])
@pytest.mark.parametrize("edge,offset", [("lo", -1), ("lo", 0), ("lo", 1),
                                         ("hi", -1), ("hi", 0), ("hi", 1)])
def test_turn18_event_intersection_edges(eligible, design, event, lo, hi, edge, offset):
    def count(x):
        return {"successes": x, "replicates": 1000}

    value = (lo if edge == "lo" else hi) + offset
    extras = {}
    if event == "full_and_completed":
        completed, full, joint, admitted, adjusted = 940, 960, value, 1000, value
    elif event == "joint_and_admitted":
        completed, full, joint, admitted, adjusted = 1000, 900, 900, 940, value
    elif event == "completed_endpoints":
        completed, full, joint, admitted, adjusted = 960, 925, value, 1000, value
        extras = dict(endpoint_basis="completed", negative_K1=count(930), positive_K12=count(920))
    else:
        completed, full, joint, admitted, adjusted = 1000, value, value, 1000, value
        extras = dict(negative_K1=count(940), positive_K12=count(960))
    evidence = _evidence(eligible, design, power=count(joint), completed_trials=completed,
                         conditional_full_data_power=count(full), admitted_calendars=admitted,
                         admission_adjusted_power=count(adjusted), **extras)
    if event == "no_full_data":
        for group in evidence.values():
            del group[str(design.n)]["conditional_full_data_power"]
    assert _accepts(eligible, evidence, design) is (lo <= value <= hi)


def test_turn18_zero_intersection_and_incomplete_calendar(eligible, design):
    rate = ps.binomial_summary
    fields = dict(completion_rate=.91, full_calendar_fits_fraction=.05, negative_K1=rate(960, 1000),
                  positive_K12=rate(970, 1000), conditional_full_data_power=rate(950, 1000),
                  admission_adjusted_power=rate(0, 1000))
    assert _accepts(eligible, _evidence(eligible, design, **fields), design)
    # Raw endpoints imply F >= 930, while only J=900 completed successes are required.
    fields["negative_K1"] = rate(949, 1000)
    assert not _accepts(eligible, _evidence(eligible, design, **fields), design)


def test_turn18_integer_count_aliases_and_consistent_duplicate_rates(eligible, design):
    fields = dict(completed_trials=940, admitted_calendars=930,
                  full_data_power=ps.binomial_summary(950, 1000),
                  adjusted_power=ps.binomial_summary(850, 1000))
    assert _accepts(eligible, _evidence(eligible, design, **fields), design)
    fields.update(completion_rate=.94, full_calendar_fits_fraction=.93)
    assert _accepts(eligible, _evidence(eligible, design, **fields), design)


@pytest.mark.parametrize("joint,worst,passes", [(40147, 2665, False), (40148, 2665, True),
                                                (40148, 2666, False), (40148, 2750, False),
                                                (40148, 2751, False)])
def test_turn18_recomputes_both_production_gates(eligible, design, joint, worst, passes):
    n = 50_000
    power = {"successes": joint, "replicates": n}
    boundary = {k: {"successes": worst - 1, "replicates": n} for k in plan.NULL_CELLS}
    boundary["corner"] = {"successes": worst, "replicates": n}
    boundary["max_type_i"] = worst / n - 5e-13
    evidence = _evidence(eligible, design, power=power, conditional_full_data_power=power,
                         admission_adjusted_power=power, boundary_type_i=boundary)
    assert _accepts(eligible, evidence, design) is passes


@pytest.mark.parametrize("alias,count", [("full_data_power", 950), ("adjusted_power", 850)])
def test_turn18_disagreeing_aliases_fail_even_when_each_is_possible(eligible, design, alias, count):
    fields = dict(conditional_full_data_power=ps.binomial_summary(950, 1000),
                  admission_adjusted_power=ps.binomial_summary(850, 1000),
                  completion_rate=.94, full_calendar_fits_fraction=.93)
    for delta in (-1, 0, 1):
        fields[alias] = ps.binomial_summary(count + delta, 1000)
        assert _accepts(eligible, _evidence(eligible, design, **fields), design) is (delta == 0)


@pytest.mark.parametrize("change", ["no_training", "no_validation", "reused", "shared_stream",
                                    "translated", "different_rule", "foreign_design", "foreign_stress"])
def test_turn18_validation_stream_manifests(eligible, design, change):
    evidence = _evidence(eligible, design)
    nominal = evidence["nominal"][str(design.n)]
    manifest = nominal["validation_manifest"]
    if change == "no_training":
        del nominal["training_manifest"]
    elif change == "no_validation":
        del nominal["validation_manifest"]
    elif change == "reused":
        manifest["power_stream"] = nominal["training_manifest"][0]
    elif change == "shared_stream":
        manifest["null_streams"]["corner"] = "slow_tail_timing-power"
    elif change == "translated":
        manifest["null_method"] = "translated"
    elif change == "different_rule":
        manifest["admission_rule"] = "unrestricted"
    elif change == "foreign_design":
        manifest["design_fingerprint"] = "foreign"
    elif change == "foreign_stress":
        manifest["stress"] = "combined"
    assert not _accepts(eligible, evidence, design)


@pytest.mark.parametrize("key,extra", [("negative_K1", -1), ("adjusted_power", 1)])
def test_p1_2_one_impossible_success_cannot_hide_in_rate_tolerance(eligible, design, key, extra):
    n = plan.MAX_PRODUCTION_REPLICATES
    joint = ps.binomial_summary(n - 1, n)
    other = {"successes": n - 1 + extra, "replicates": n}
    assert abs(joint["rate"] - other["successes"] / n) < 2e-9
    evidence = _evidence(eligible, design, power=joint, conditional_full_data_power=joint,
                         negative_K1=joint, positive_K12=joint, admission_adjusted_power=joint)
    assert _accepts(eligible, evidence, design)
    for group in evidence.values():
        row = group[str(design.n)]
        if key == "adjusted_power":
            del row["admission_adjusted_power"]
        row[key] = other
    assert not _accepts(eligible, evidence, design)


@pytest.mark.parametrize("key", ["negative_K1", "positive_K12", "conditional_full_data_power",
                                 "full_data_power", "admission_adjusted_power", "adjusted_power"])
def test_p1_2_subset_rates_without_counts(eligible, design, key):
    direction = 1 if "adjusted" in key else -1
    for delta in (5e-13, 2e-12):
        evidence = _evidence(eligible, design, **{key: {"rate": .90 + direction * delta}})
        assert not _accepts(eligible, evidence, design)


@pytest.mark.parametrize("options", [dict(draws=True), dict(planning_blocks=False), dict(replicates=float("inf"))])
def test_p1_2_invalid_selector_counts(eligible, options):
    result = ps.select_p1_design(eligible, design=DESIGN, evidence=_evidence(eligible), **options)
    assert not result["qualified_for_p1"]


def test_turn18_one_null_hit_above_ceiling_hidden_by_rounding(eligible):
    n = 10**18
    power = dict(successes=n-1, replicates=n)
    for extra in (0, 1):
        hits = 11 * n // 200 + extra
        assert hits / n == .055
        boundary = {k: dict(successes=hits, replicates=n) for k in plan.NULL_CELLS}
        evidence = _evidence(eligible, power=power, completed_trials=n, admitted_calendars=n,
                             conditional_full_data_power=power, admission_adjusted_power=power,
                             boundary_type_i=dict(boundary, max_type_i=.055))
        # Both are outside the validated range, including the exact boundary.
        assert not _accepts(eligible, evidence)


@pytest.mark.parametrize("bad", [
    dict(risk_model=plan.SESSION_RISK), dict(admission_rule="unrestricted"),
    dict(missing={"extra_booking_count_p95": 2}), dict(missing={"extra_booking_count_p95": 6.}),
    dict(missing={"model_completion_probability": .99}),
])
def test_turn18_explicit_cost_conflict_overrides_matching_fingerprint(eligible, bad):
    design = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    fields = dict(risk_model=plan.PAIR_RISK, admission_rule=plan.ADMISSION_RULE,
                  missing={"extra_booking_count_p95": 6})
    assert _accepts(eligible, _evidence(eligible, design, **fields), design)
    assert not _accepts(eligible, _evidence(eligible, design, **(fields | bad)), design)


@pytest.mark.parametrize("options", [dict(extra_wait_s_per_path=True), dict(overhead_s_per_request=True),
                                     dict(safeguards=(False, 0.))])
def test_p1_2_boolean_design_numbers(options):
    with pytest.raises(ValueError):
        plan.P1Design(plan.LOCKED, **options)


@pytest.mark.parametrize("section,changes", [
    ("operating_contract", dict(provisional_l3_reference=True)),
    ("L3", dict(entry_check_passed=False)),
    ("L3", dict(diagnostic_passes_planned=2, diagnostic_passes_acquired=0)),
    ("L4", dict(untested_washouts_s=[3])),
    ("L4", dict(wall_s=-1)),
    ("L4", dict(evaluator_timing=dict(reference="vis_3_symmetric_fallback", simultaneous_ir=False))),
    ("L3", dict(entry_check={"passed": False})),
    ("L3", dict(diagnostic_passes_acquired=True, diagnostic_passes_planned=True)),
    ("L3", dict(diagnostic_passes_acquired=0, diagnostic_passes_planned=0)),
    ("L4", dict(evaluator_timing=dict(reference="vis_3_symmetric_fallback"))),
    ("L4", dict(evaluator_timing=dict(simultaneous_ir=False))),
])
def test_turn19_nested_holds_reject_fresh_fingerprints(eligible, design, section, changes):
    source = deepcopy(eligible.diagnostics["calibration"])
    if "wall_s" in changes:
        source["L4"]["paired_trial"]["1"].update(changes)
    else:
        source[section].update(changes)
    fresh = pilot_from_calibration(source, seed=42)
    assert ps.calibration_fingerprint(fresh) != ps.calibration_fingerprint(eligible)
    assert not _accepts(fresh, _evidence(fresh, design), design)


def _carryover(key=str):
    challenges = ("hot", "probe_-1", "probe_1", "motion_-1", "motion_1")
    return {key(seconds): dict.fromkeys(challenges, 0.) for seconds in (1, 3)}


@pytest.mark.parametrize("bias", [0.25, 0.010, -0.010])
def test_turn19_failed_selected_carryover_rejects_fresh_evidence(eligible, design, bias):
    source = deepcopy(eligible.diagnostics["calibration"])
    source["L4"].update(washout_s=3, carryover=_carryover())
    source["L4"]["carryover"]["3"]["hot"] = bias
    fresh = pilot_from_calibration(source, seed=42)
    assert ps.calibration_fingerprint(fresh) != ps.calibration_fingerprint(eligible)
    assert _accepts(fresh, _evidence(fresh, design), design) is False


@pytest.mark.parametrize("key", [str, int])
def test_turn19_only_selected_washout_must_pass_carryover(eligible, design, key):
    source = deepcopy(eligible.diagnostics["calibration"])
    history = source["L4"]["carryover"] = _carryover(key)
    history[key(1)]["hot"] = 0.25
    history[key(3)]["motion_-1"] = -0.009999
    fresh = pilot_from_calibration(source, seed=42)
    assert _accepts(fresh, _evidence(fresh, design), design) is True


@pytest.mark.parametrize("bias", [None, False, float("nan"), float("inf"), -0.010])
def test_turn19_selected_carryover_requires_all_five_finite_biases(eligible, bias):
    candidate = deepcopy(eligible)
    history = candidate.diagnostics["calibration"]["L4"]["carryover"] = _carryover()
    if bias is None:
        del history["3"]["probe_1"]
    else:
        history["3"]["probe_1"] = bias
    assert not plan._eligible_b255(candidate)


@pytest.mark.parametrize("key", ("1", "12"))
@pytest.mark.parametrize("duration", (None, False, 0., -1., float("nan"), float("inf"), 19.))
def test_turn19_complete_positive_arm_durations_required(eligible, key, duration):
    candidate = deepcopy(eligible)
    arm = candidate.diagnostics["calibration"]["L4"]["paired_trial"][key]
    if duration is None:
        del arm["wall_s"]
    else:
        arm["wall_s"] = duration
    assert not _accepts(candidate, _evidence(eligible))


@pytest.mark.parametrize("n,joint", [(10**13, 8_000_002_080_573), (8*10**15, 6_400_000_045_000_000),
                                     (10**9 + 1, 10**9)])
def test_turn19_huge_denominator_rejected_before_quantiles(eligible, design, n, joint, monkeypatch):
    power = dict(successes=joint, replicates=n)
    nulls = {k: dict(successes=0, replicates=n) for k in plan.NULL_CELLS}
    evidence = _evidence(eligible, design, power=power, completed_trials=n, admitted_calendars=n,
                         conditional_full_data_power=power, admission_adjusted_power=power,
                         boundary_type_i=dict(nulls, max_type_i=0.))
    monkeypatch.setattr(ps.beta, "ppf", lambda *args: pytest.fail("unsupported denominator"))
    with pytest.raises(ValueError, match="trial counts"):
        ps.versioned_binomial_gates(joint, 0, n)
    assert not _accepts(eligible, evidence, design)


def test_turn19_exact_fifty_thousand_trial_gate(eligible, design):
    power = ps.binomial_summary(40_236, 50_000)
    size = ps.binomial_summary(2_615, 50_000)
    assert power["lcb95"] == pytest.approx(.8017809159367001, abs=1e-12)
    assert size["ucb95"] == pytest.approx(.0539669987824661, abs=1e-12)
    assert ps.binom.sf(40_235, 50_000, .8) == pytest.approx(.004149172493214533, abs=1e-12)
    assert ps.binom.cdf(2_615, 50_000, .055) == pytest.approx(.003951976197784346, abs=1e-12)
    nulls = {k: size for k in plan.NULL_CELLS}
    evidence = _evidence(eligible, design, power=power, conditional_full_data_power=power,
                         admission_adjusted_power=power, boundary_type_i=dict(nulls, max_type_i=size["rate"]))
    assert _accepts(eligible, evidence, design)


@pytest.mark.parametrize("method,value", [("sf", .050001), ("cdf", .050001),
                                          ("sf", float("nan")), ("cdf", float("inf")),
                                          ("ppf", float("nan"))])
def test_turn19_nonfinite_or_disagreeing_binomial_tests(eligible, design, method, value, monkeypatch):
    evidence = _evidence(eligible, design)
    monkeypatch.setattr(ps.beta if method == "ppf" else ps.binom, method, lambda *args: value)
    assert not _accepts(eligible, evidence, design)


@pytest.mark.parametrize("bad", [
    dict(cost=plan.packing_cost(4)),
    dict(cost_model={"risk_model": plan.SESSION_RISK}),
    dict(budget={"extra_booking_count_p95": 2}),
    dict(cost={"with_400_bridge_incl_reserve": 4688}),
    dict(budget={"confirmation_funded_incl_reserve": 4688}),
    dict(cost_model={"reserve": .10}),
    dict(cost={"unrecognized_credits": 1}),
    dict(cost=None),
])
def test_turn19_funding_sections_cannot_contradict_pair_risk(eligible, bad):
    design = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    price = plan.packing_cost(4, risk_model=plan.PAIR_RISK)
    assert price["extra_booking_count_p95"] == 6 and price["with_400_bridge_incl_reserve"] == 5892
    good = dict(cost=price, cost_model=design.contract["cost_model"], budget=dict(price))
    assert _accepts(eligible, _evidence(eligible, design, **good), design)
    assert not _accepts(eligible, _evidence(eligible, design, **bad), design)
    assert not _accepts(eligible, _evidence(eligible, design, **(good | bad)), design)
