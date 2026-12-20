"""Audit P1-1 and P1-2 with synthetic evidence and sealed calibration controls."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import nextafter
import sys
from types import SimpleNamespace

import pytest

from hegel_machine.track_b import p1_planning as plan, power_sim as ps
from hegel_machine.track_b.p0_closure import PILOT_DIR
from hegel_machine.track_b.protocol import CalibratedModel
from hegel_machine.track_b.simulator import LightTunnel, Pilot, Reference, pilot_from_calibration
from test_track_b_r55_r58 import _eligible_example, _selector_evidence, engineering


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


def _reimport_and_select(eligible, design, **changes):
    source = deepcopy(eligible.diagnostics["calibration"])
    for section, fields in changes.items():
        source[section].update(fields)
    fresh = pilot_from_calibration(source, seed=42)
    assert ps.calibration_fingerprint(fresh) != ps.calibration_fingerprint(eligible)
    return _accepts(fresh, _evidence(fresh, design), design)


@pytest.mark.parametrize("fields,ok", [
    (dict(max_prediction_error=.039999, max_observation_error=.039999,
          near_extinction_floor_rows={"max_error_bound": .039999}, max_first_obs_error=.039999,
          max_first_row_error=.039999, max_conditional_bias=-.009999,
          max_first_obs_conditional_bias=.009999, max_switch_transient=-.009999,
          cycle_bias_upper95={"A": .009999, "B": 0.}), True),
    *[({key: .040}, False) for key in ("max_prediction_error", "max_observation_error",
                                      "max_first_obs_error", "max_first_row_error")],
    (dict(max_prediction_error=-.001), False),
    (dict(near_extinction_floor_rows=[]), False),
    (dict(near_extinction_floor_rows={"max_error_bound": .04}), False),
    (dict(max_prediction_error=.02, max_observation_error=.021), False),
    (dict(max_observation_error=.039999, max_first_obs_error=0.), False),
    (dict(max_prediction_error=.020, max_observation_error=.020, max_first_obs_error=.039), False),
    (dict(max_prediction_error=.020, max_first_obs_error=.021), False),
    (dict(max_prediction_error=.020, max_first_row_error=.021), False),
    (dict(max_prediction_error=.02, near_extinction_floor_rows={"max_error_bound": .021}), False),
    (dict(max_conditional_bias=.010), False),
    (dict(max_first_obs_conditional_bias=-.010), False),
    (dict(max_switch_transient=-.010), False),
    (dict(cycle_bias_upper95={}), False),
    (dict(cycle_bias_upper95=[]), False),
    (dict(cycle_bias_upper95={"A": .009, "B": .010}), False),
])
def test_turn20_ir_acquisition_bounds(eligible, design, fields, ok):
    assert _reimport_and_select(eligible, design, L2=fields) is ok


def _archived_calibration(revision):
    path = PILOT_DIR / f"live_lt_aeon_dlpv_c3_{revision}/pilot_calibration.json"
    if not path.is_file():
        pytest.skip(f"Requires sealed C3-{revision} calibration")
    return json.loads(path.read_bytes())


def test_turn20_archived_conditional_bias_overrides_passing_summary(eligible, design):
    archive = _archived_calibration("v2")["L2"]
    cells = archive["conditional_bias"]
    assert max(abs(c["first_obs_bias"]) for c in cells if c["level"] == "B255") == .01017403308363697
    assert not _reimport_and_select(eligible, design, L2=dict(conditional_bias=cells, max_conditional_bias=.009,
                                                              max_first_obs_conditional_bias=.009))
    assert not _reimport_and_select(eligible, design, L2=dict(held_out=archive["held_out"]))


@pytest.mark.parametrize("key", ["checks", "held_out"])
def test_l2_cycle_bias_is_bounded_separately_by_mode(eligible, design, key):
    from hegel_machine.track_b.remote_pilot import _mean_bound

    rows = _archived_calibration("v2")["L2"]["held_out"]
    assert len(rows) == 108
    for row in rows:
        first = .030 * row["approach"]
        row.update(bias=first, first_obs_error=first, first_row_errors=[first], observation_errors=[first],
                   max_error=.030, settled_bias=first, switch_transient=0.)
    upper = {mode: _mean_bound([r["bias"] for r in rows if r["mode"] == mode]) for mode in "AB"}
    assert _reimport_and_select(eligible, design, L2={key: rows, "cycle_bias_upper95": upper})
    assert not _reimport_and_select(eligible, design, L2={key: rows, "cycle_bias_upper95": dict(upper, B=.001)})
    for mode in "AB":
        for row in rows:
            if row["mode"] == mode:
                first = .039 * row["approach"]
                row.update(bias=first, first_obs_error=first, first_row_errors=[first], observation_errors=[first],
                           max_error=.039, settled_bias=first)
        assert _mean_bound([r["bias"] for r in rows if r["mode"] == mode]) == pytest.approx(.010744905641132793)
        assert not _reimport_and_select(eligible, design, L2={key: rows, "cycle_bias_upper95": {"A": .009, "B": .009}})
        assert not _reimport_and_select(eligible, design, L2={key: rows})


def test_turn20_held_out_switch_and_bias_are_grouped_by_cell(eligible, design):
    check = dict(level="B255", angle=0., mode="A", supported=True, max_error=.019,
                 first_obs_error=.014, switch_transient=.012, first_row_errors=[.014])
    rows = [check, dict(check, first_obs_error=-.004, switch_transient=-.004)]
    fields = dict(held_out=rows, max_switch_transient=.004, max_conditional_bias=.005, max_prediction_error=.019)
    assert _reimport_and_select(eligible, design, L2=fields)
    for change in (dict(mode="B"), dict(angle=30.), dict(level="G255"), dict(first_obs_error=.020),
                   dict(first_row_errors=[-.020]), dict(supported=False), dict(switch_transient=.009)):
        assert not _reimport_and_select(eligible, design, L2=dict(fields, held_out=[check, rows[1] | change]))
    # The binary mean of .009 and .011 is just below the strict decimal limit.
    for field in ("first_obs_error", "switch_transient"):
        pair = [dict(rows[1], **{field: value}) for value in (.009, .011)]
        assert not _reimport_and_select(eligible, design, L2=dict(held_out=pair))


@pytest.mark.parametrize("change", [
    dict(conditional_bias=[]), dict(conditional_bias={}), dict(conditional_bias=[None]),
    dict(conditional_bias=[{"first_obs_bias": -.010}]), dict(conditional_bias=[{"bias": .010}]),
    dict(conditional_bias=[{"switch_transient": .010}]), dict(conditional_bias=[{"max_first_obs_error": .040}]),
    dict(max_conditional_bias=.007), dict(max_first_obs_conditional_bias=.007), dict(max_switch_transient=.004),
    dict(max_prediction_error=.018), dict(max_observation_error=.018), dict(max_first_obs_error=.018),
    dict(checks=[]), dict(checks=[None]), dict(checks=[{"max_error": .01}]),
    dict(checks=[{"max_error": .010, "switch_transient": .005, "supported": False}]),
    dict(checks=[{"max_error": .010, "switch_transient": .010}]),
    dict(checks=[{"max_error": .040, "switch_transient": .005}]),
    dict(checks=[{"max_error": .021, "switch_transient": .005}]),
    dict(checks=[{"max_error": .010, "switch_transient": -.006}]),
])
def test_turn20_ir_components_obey_physical_and_reported_maxima(eligible, design, change):
    fields = dict(max_conditional_bias=.008, max_first_obs_conditional_bias=.008, max_switch_transient=.005,
                  max_observation_error=.020, max_first_obs_error=.020, max_prediction_error=.020,
                  conditional_bias=[dict(first_obs_bias=-.008, bias=-.008, switch_transient=.005,
                                         max_first_obs_error=.020)],
                  checks=[dict(max_error=.020, switch_transient=-.005, supported=True)])
    assert _reimport_and_select(eligible, design, L2=fields)
    assert not _reimport_and_select(eligible, design, L2=fields | change)


@pytest.mark.parametrize("limit", ["max_prediction_error", "max_observation_error", "max_first_obs_error"])
def test_turn20_ir_cell_and_check_error_cannot_exceed_the_only_supplied_summary(eligible, design, limit):
    for detail in (dict(conditional_bias=[{"max_first_obs_error": .021}]),
                   dict(checks=[{"max_error": .021, "switch_transient": .001}])):
        assert not _reimport_and_select(eligible, design, L2={limit: .020, **detail})


@pytest.mark.parametrize("fields,ok", [
    (dict(remedy_loss_separation=.081, remedy_error_envelope=.080), True),
    (dict(remedy_loss_separation=.080, remedy_error_envelope=.080), False),
    (dict(remedy_loss_separation=.08, remedy_error_envelope=-.01), False),
    (dict(remedy_error_envelope=.080), False),
    (dict(remedy_loss_separation=.001), True),
    (dict(remedy_loss_separation=0.), False),
    (dict(metrics=[]), False),
    (dict(metrics={"two_sided": {"accuracy": 1, "min_gap": .5}}), False),
    (dict(metrics={"one_sided": {"accuracy": .99, "min_gap": .5}}), False),
    (dict(metrics={"one_sided": {"accuracy": 1, "min_gap": .04}}), False),
    (dict(metrics={"one_sided": {"accuracy": 1, "min_gap": .040001}}), True),
    (dict(crossed_remedy_censoring=[]), False),
    (dict(crossed_remedy_censoring=dict(within_epsilon_L=True, max_censored_error_bound=.040)), False),
    (dict(crossed_remedy_censoring=dict(within_epsilon_L=True, max_censored_error_bound=.039999)), True),
    (dict(remedy_reference_consistency=[]), False),
    *[(dict(remedy_reference_consistency={field: .040}), False)
      for field in ("max_nominal_remedy_abs_error", "max_b_to_sham_remedy_abs_error", "max_remedy_abs_error")],
])
def test_turn20_l3_measurements_override_robust_flag(eligible, design, fields, ok):
    assert _reimport_and_select(eligible, design, L3=dict(remedy_ordering_robust=True, **fields)) is ok


@pytest.mark.parametrize("branch", ["nominal", "b_to_sham"])
@pytest.mark.parametrize("matrix,ok", [
    ({}, False), ([None], False), ([{}], False), ([{"passed": False}], False), ([{"passed": 1}], False),
    ([dict(passed=True, abs_error=.040)], False), ([dict(passed=True, error=-.040)], False),
    ([dict(passed=True, abs_error=-.001)], False), ([dict(passed=True, signed_error=.031)], False),
    ([dict(passed=True, abs_error=.030, error=-.030)], True),
])
def test_turn20_l3_remedy_comparisons_require_passing_measurements(eligible, design, branch, matrix, ok):
    audit = {f"{branch}_error_matrix": matrix, f"max_{branch}_remedy_abs_error": .030, "max_remedy_abs_error": .031}
    assert _reimport_and_select(eligible, design, L3=dict(remedy_reference_consistency=audit)) is ok


@pytest.mark.parametrize("branch", ["nominal", "b_to_sham"])
def test_c3_v5_measured_counts_override_passing_l3_matrix(eligible, design, branch):
    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("remedy_reference_consistency", "remedy_reference_scale_counts")}
    assert _reimport_and_select(eligible, design, L3=fields)
    row = fields["remedy_reference_consistency"][branch + "_error_matrix"][0]
    # A small edit still inside the physical limit must agree with the recorded error.
    row["ir_pred"] += .1
    assert not _reimport_and_select(eligible, design, L3=fields)
    row["ir_pred"] = 512.
    assert not _reimport_and_select(eligible, design, L3=fields)


@pytest.mark.parametrize("branch,field,invalid", [
    ("nominal", "commands_matched", False), ("b_to_sham", "missing_partner", True),
    ("nominal", "finite", False), ("nominal", "passed", False),
    ("nominal", "key", "pass_0:A+:B"), ("b_to_sham", "key", "pass_0:sham:B"),
])
def test_c3_v5_remedy_rows_must_agree_with_acquisition(eligible, design, branch, field, invalid):
    from hegel_machine.track_b.remote_pilot import _verify_c3_v4_remedies

    archive = _archived_calibration("v5")
    fields = {k: archive["L3"][k] for k in ("remedy_reference_consistency", "remedy_reference_scale_counts")}
    _verify_c3_v4_remedies(archive)
    assert _reimport_and_select(eligible, design, L3=fields)
    original = plan.fingerprint(fields)
    fields["remedy_reference_consistency"][branch + "_error_matrix"][0][field] = invalid
    assert plan.fingerprint(fields) != original
    with pytest.raises(ValueError):
        _verify_c3_v4_remedies(archive)
    assert not _reimport_and_select(eligible, design, L3=fields)


@pytest.mark.parametrize("branch", ["nominal", "b_to_sham"])
def test_unscaled_remedy_errors_and_full_matrix_maximum_must_agree(eligible, design, branch):
    audit = _archived_calibration("v5")["L3"]["remedy_reference_consistency"]
    fields = dict(remedy_reference_consistency=audit)
    assert _reimport_and_select(eligible, design, L3=fields)
    row = audit[branch + "_error_matrix"][0]
    row["abs_error"] = 0.
    assert not _reimport_and_select(eligible, design, L3=fields)
    row["abs_error"] = abs(row["signed_error"])
    # A complete matrix still fixes its maximum without a completeness flag or global bound.
    del audit[branch + "_keys_complete_unique"], audit["max_remedy_abs_error"]
    assert _reimport_and_select(eligible, design, L3=fields)
    audit[f"max_{branch}_remedy_abs_error"] = .010 if branch == "b_to_sham" else .012
    assert not _reimport_and_select(eligible, design, L3=fields)


@pytest.mark.parametrize("branch", ["nominal", "b_to_sham"])
def test_remedy_keys_must_be_unique_and_complete_when_claimed(eligible, design, branch):
    rows = _archived_calibration("v5")["L3"]["remedy_reference_consistency"][branch + "_error_matrix"]

    def accepts(matrix, **flags):
        audit = {branch + "_error_matrix": matrix, **flags}
        return _reimport_and_select(eligible, design, L3=dict(remedy_reference_consistency=audit))

    row = rows[0]
    assert accepts(rows) and accepts([row]) and accepts([dict(abs_error=.01)])
    assert not accepts([row, row])
    assert not accepts(rows[:-1], **{branch + "_keys_complete_unique": True})
    assert not accepts(rows[:-1] + [dict(passed=True)])
    for change in ({"pass": False}, {"action_label": "A-"}, {"state": "invalid"},
                   {"commands_matched": 1}, {"missing_partner": 0}, {"finite": 1}):
        assert not accepts([row | change])
    for field in ("key", "pass", "action_label"):
        assert not accepts([{k: v for k, v in row.items() if k != field}])


@pytest.mark.parametrize("pred,scale,bound,ok", [
    (1.04, 1., .039999, False), (1.039999, 1., .039999, True), (1.03, 1., .02, False),
    (1., 0., .01, False), (1., True, .01, False),
])
def test_l3_count_differences_require_exact_threshold_and_summary(eligible, design, pred, scale, bound, ok):
    row = dict(passed=True, nominal_vis=1., ir_pred=pred)
    audit = dict(nominal_error_matrix=[row], max_nominal_remedy_abs_error=bound)
    assert _reimport_and_select(eligible, design, L3=dict(scale=scale, remedy_reference_consistency=audit)) is ok


def test_l3_counts_and_losses_reject_decimal_equalities_despite_float_rounding(eligible, design):
    row = dict(passed=True, ir_pred=1.4, sham_vis=1.36, scale=1.)
    assert row["ir_pred"] - row["sham_vis"] < .04
    audit = dict(b_to_sham_error_matrix=[row])
    assert not _reimport_and_select(eligible, design, L3=dict(remedy_reference_consistency=audit))
    margin = .28 - .2
    assert margin > .08
    trial = dict(state="B", remedy_losses={"A+": .28, "A-": .3, "B": .2}, wrong_minus_correct=margin)
    fields = dict(trials=[trial], remedy_error_envelope=.08, remedy_loss_separation=margin)
    assert not _reimport_and_select(eligible, design, L3=fields)


def test_c3_v5_remedy_actions_and_minimum_trial_margin(eligible, design):
    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "remedy_loss_separation", "remedy_error_envelope")}
    # The synthetic 0.8/1.6 second timings disagree with the supplied trial medians.
    assert not _reimport_and_select(eligible, design, L3=fields)
    fields["diagnostic_seconds"] = source["diagnostic_seconds"]
    assert _reimport_and_select(eligible, design, L3=fields)
    assert not _reimport_and_select(eligible, design, L3=dict(fields, remedy_loss_separation=.35))
    trial = fields["trials"][0]
    assert trial["state"] == "sham"
    trial["remedy_losses"]["A+"] = trial["remedy_losses"]["B"]
    assert not _reimport_and_select(eligible, design, L3=fields)
    trial["wrong_minus_correct"] = 0.
    assert not _reimport_and_select(eligible, design, L3=fields)


def test_c3_v5_selected_primitive_recomputed_with_stale_or_refreshed_metrics(eligible, design):
    from hegel_machine.track_b.remote_pilot import _separation

    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "metrics", "remedy_loss_separation", "remedy_error_envelope",
                                           "diagnostic_seconds", "remedy_target_signal_counts")}
    assert _reimport_and_select(eligible, design, L3=fields)
    original = plan.fingerprint(fields)
    trials = fields["trials"]
    trials[0]["one_sided"] = trials[1]["one_sided"]
    computed = _separation(trials, "one_sided")
    assert (computed["min_gap"], computed["accuracy"]) == (0., .5)
    assert plan.fingerprint(fields) != original
    assert not _reimport_and_select(eligible, design, L3=fields)
    fields["metrics"]["one_sided"] = computed
    assert not _reimport_and_select(eligible, design, L3=fields)
    del fields["metrics"]
    assert not _reimport_and_select(eligible, design, L3=fields)


def test_failed_c3_v5_diagnostic_cannot_be_hidden_by_an_invalid_pass(eligible, design):
    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "metrics", "diagnostic_seconds")}
    trials = fields["trials"]
    trials[-1]["one_sided"] = trials[-2]["one_sided"]
    assert not _reimport_and_select(eligible, design, L3=fields)
    del trials[-1]["pass"]
    assert not _reimport_and_select(eligible, design, L3=fields)
    trials[-1]["pass"] = 2
    assert not _reimport_and_select(eligible, design, L3=fields)


def test_c3_v5_failed_reading_cannot_broadcast_to_a_passing_vector(eligible, design):
    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "metrics", "diagnostic_seconds", "remedy_loss_separation",
                                           "remedy_error_envelope", "remedy_target_signal_counts")}
    assert _reimport_and_select(eligible, design, L3=fields)
    for reading in ([.5], [.5, 0., 0.]):
        fields["trials"][6]["one_sided"] = reading
        assert not _reimport_and_select(eligible, design, L3=fields)


@pytest.mark.parametrize("feature,width", [("one_sided", 1), ("two_sided", 2), ("other", 3)])
def test_diagnostic_dimensions_are_consistent_across_both_passes(feature, width):
    trials = [{"pass": j, "state": state, feature: [value] * width}
              for j in (0, 1) for state, value in (("sham", 0.), ("B", .1))]
    assert plan._diagnostic_metrics(trials, feature)["accuracy"] == 1.
    trials[0][feature].append(0.)
    with pytest.raises(ValueError, match="diagnostic reading"):
        plan._diagnostic_metrics(trials, feature)
    if feature != "other":
        for trial in trials[1:]:
            trial[feature].append(0.)
        with pytest.raises(ValueError, match="diagnostic reading"):
            plan._diagnostic_metrics(trials, feature)


def test_c3_v5_diagnostic_cannot_discard_a_duplicate_or_a_whole_pass(eligible, design):
    from hegel_machine.track_b.remote_pilot import _separation

    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "metrics", "diagnostic_seconds", "remedy_loss_separation",
                                           "remedy_error_envelope", "remedy_target_signal_counts")}
    assert _reimport_and_select(eligible, design, L3=fields)
    trials = fields["trials"]
    assert (trials[6]["pass"], trials[6]["state"]) == (1, "A-")
    failed = deepcopy(trials)
    failed[6]["one_sided"] = [.5]
    assert _separation(failed, "one_sided")["accuracy"] == .75
    for index in (1, 2, 0):
        failed[6]["pass"] = index
        assert not _reimport_and_select(eligible, design, L3=dict(fields, trials=failed))
    trials[6]["pass"] = 0
    assert not _reimport_and_select(eligible, design, L3=fields)
    for trial in trials:
        trial["pass"] = 0
    assert not _reimport_and_select(eligible, design, L3=fields)


@pytest.mark.parametrize("states", [("sham", "B"), ("sham", "B", "A+")])
def test_balanced_smaller_diagnostics_require_the_same_unique_states(eligible, design, states):
    trials = [{"pass": j, "state": state, "one_sided": [i * .1], "wrong_minus_correct": .1}
              for j in (0, 1) for i, state in enumerate(states)]
    assert _reimport_and_select(eligible, design, L3=dict(trials=trials))
    assert not _reimport_and_select(eligible, design, L3=dict(trials=trials + [trials[0]]))
    assert not _reimport_and_select(eligible, design, L3=dict(trials=trials[:-1]))
    trials[-1]["state"] = "A-"
    assert not _reimport_and_select(eligible, design, L3=dict(trials=trials))


def test_eight_diagnostic_trials_require_the_historical_state_set():
    trials = [{"pass": j, "state": state, "one_sided": [i * .1]}
              for j in (0, 1) for i, state in enumerate(("sham", "B", "A+", "other"))]
    with pytest.raises(ValueError):
        plan._diagnostic_metrics(trials, "one_sided")


@pytest.mark.parametrize("trial", [
    {"pass": True, "state": "B", "one_sided": [.2]}, {"pass": 1., "state": "B", "one_sided": [.2]},
    {"pass": 0, "state": 1, "one_sided": [.2]}, {"pass": 0, "state": "", "one_sided": [.2]},
    {"pass": 0, "state": "B"},
])
def test_diagnostic_validates_all_rows_before_filtering_by_pass(trial):
    first = [{"pass": 0, "state": "sham", "one_sided": [.1]}, {"pass": 0, "state": "B", "one_sided": [.2]}]
    with pytest.raises(ValueError, match="Invalid L3 diagnostic trial"):
        plan._diagnostic_metrics([*first, trial], "one_sided")


@pytest.mark.parametrize("field", ["one_sided", "two_sided", "min_gap", "accuracy"])
def test_c3_v5_trial_medians_and_metrics_match_to_absolute_tolerance(eligible, design, field):
    source = _archived_calibration("v5")["L3"]
    fields = {key: source[key] for key in ("trials", "metrics", "diagnostic_seconds")}
    summary = fields["metrics"]["one_sided"] if field in ("min_gap", "accuracy") else fields["diagnostic_seconds"]
    original = summary[field]
    for delta, valid in ((5e-13, True), (2e-12, False)):
        summary[field] = original - delta
        assert _reimport_and_select(eligible, design, L3=fields) is valid


@pytest.mark.parametrize("gap,noise,ok", [(.04, 0., False), (.0408, 3.4, False), (.040801, 3.4, True)])
def test_two_pass_diagnostic_without_summary_requires_strict_gap_and_correct_predictions(eligible, design,
                                                                                       gap, noise, ok):
    trials = [{"pass": j, "state": state, "wrong_minus_correct": .1, "one_sided": [value]}
              for j in (0, 1) for state, value in (("sham", 0.), ("B", gap))]
    fields = dict(trials=trials, remedy_target_signal_counts=500.)
    assert _reimport_and_select(eligible, design, L1=dict(noise_sd=noise), L3=fields) is ok
    trials[-1]["one_sided"] = [0.]
    assert not _reimport_and_select(eligible, design, L3=fields)


def test_diagnostic_requires_distinct_centers_and_finite_distances(eligible, design):
    trials = [{"pass": j, "state": state, "wrong_minus_correct": .1, "one_sided": [value]}
              for j in (0, 1) for state, value in (("sham", -1e308), ("B", 1e308))]
    metrics = dict(one_sided=dict(accuracy=1., min_gap=.1))
    assert not _reimport_and_select(eligible, design, L3=dict(trials=trials, metrics=metrics))
    assert not _reimport_and_select(eligible, design, L3=dict(trials=trials[1:], metrics=metrics))


@pytest.mark.parametrize("trials,ok", [
    ([], False), ([None], False), ([{}], False), ([dict(wrong_minus_correct=True)], False),
    ([dict(wrong_minus_correct=.08)], False), ([dict(wrong_minus_correct=.1)], True),
])
def test_l3_trial_margin_must_exceed_envelope(eligible, design, trials, ok):
    fields = dict(trials=trials, remedy_loss_separation=.1, remedy_error_envelope=.08)
    assert _reimport_and_select(eligible, design, L3=fields) is ok


@pytest.mark.parametrize("noise,signal,gap,ok", [
    (1., 100., .060, False), (1., 100., .060001, True),
    (3.4, 500., .0408, False), (3.4, 500., .040801, True),
])
def test_turn20_l3_primitive_must_exceed_six_sigma(eligible, design, noise, signal, gap, ok):
    metrics = {"one_sided": {"accuracy": 1., "min_gap": gap}}
    assert _reimport_and_select(eligible, design, L1=dict(noise_sd=noise),
                                L3=dict(metrics=metrics, remedy_target_signal_counts=signal)) is ok


@pytest.mark.parametrize("bad", [False, True, None, float("inf"), float("nan")])
def test_turn20_acquisition_measurements_require_finite_numbers(eligible, bad):
    for section, fields in (
        ("L2", {"max_prediction_error": bad}),
        ("L2", {"near_extinction_floor_rows": {"max_error_bound": bad}}),
        ("L2", {"max_switch_transient": bad}),
        ("L2", {"cycle_bias_upper95": {"A": bad}}),
        ("L2", {"conditional_bias": [{"first_obs_bias": bad}]}),
        ("L2", {"checks": [{"max_error": bad, "switch_transient": 0.}]}),
        ("L2", {"checks": [{"max_error": 0., "switch_transient": bad}]}),
        ("L3", {"remedy_loss_separation": bad}),
        ("L3", {"remedy_loss_separation": 2., "remedy_error_envelope": bad}),
        ("L3", {"metrics": {"one_sided": {"accuracy": bad, "min_gap": .1}}}),
        ("L3", {"metrics": {"one_sided": {"accuracy": 1, "min_gap": bad}}}),
        ("L3", {"crossed_remedy_censoring": {"max_censored_error_bound": bad}}),
        ("L3", {"remedy_reference_consistency": {"max_nominal_remedy_abs_error": bad}}),
        ("L3", {"remedy_reference_consistency": {"nominal_error_matrix": [dict(passed=True, abs_error=bad)]}}),
        ("L4", {"submissions": [{"label": "paired_setup_1", "wall_s": bad}]}),
        ("L4", {"submissions": [dict(label="paired_K1_0", wall_s=.2, request_overhead_s=bad)]}),
    ):
        candidate = deepcopy(eligible)
        candidate.diagnostics["calibration"][section].update(fields)
        assert not plan._eligible_b255(candidate), fields


@pytest.mark.parametrize("key,wall,overhead,evaluator,ok", [
    ("1", .1, 0., 0., False), ("1", 3., 0., 0., False), ("1", 3.000001, 0., 0., True),
    ("1", 7.5, .25, .125, False), ("1", 7.500001, .25, .125, True),
    ("1", 3.72, .06, 0., False), ("1", 3.720001, .06, 0., True),
    ("1", 3.60, .03, .02, False), ("1", 3.600001, .03, .02, True),
    ("12", 4.75, .25, .125, False), ("12", 4.750001, .25, .125, True),
])
def test_turn20_arm_encloses_washout_batches_and_deliveries(eligible, design, key, wall, overhead, evaluator, ok):
    arms = deepcopy(eligible.diagnostics["calibration"]["L4"]["paired_trial"])
    arms[key]["wall_s"] = wall
    l4 = dict(paired_trial=arms, request_overhead_s=overhead)
    l2 = {}
    if evaluator:
        l2.update(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True,
                  max_prediction_error=.04)
        l4.update(evaluator_timing={"device_s": 24 * evaluator})
    assert _reimport_and_select(eligible, design, L2=l2, L4=l4) is ok


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("overhead,wall,ok", [
    (.06, 4.32, False), (.06, 4.320001, True), (0., 3.599999, False), (0., 3.6, False), (0., 3.600001, True),
])
def test_vis_arm_bound_uses_exact_device_time(eligible, design, overhead, wall, explicit, ok):
    arms = deepcopy(eligible.diagnostics["calibration"]["L4"]["paired_trial"])
    arms["1"]["wall_s"] = wall
    l2 = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    l4 = dict(paired_trial=arms, request_overhead_s=overhead, evaluator_timing=dict(device_s=1.2))
    if explicit:
        l4["evaluator_overhead_s_per_delivery"] = .05
    assert _reimport_and_select(eligible, design, L2=l2, L4=l4) is ok


@pytest.mark.parametrize("restore,ok", [(.999999, True), (1., False), (1.000001, False), (-.001, False)])
def test_turn20_arm_submission_totals_are_separate(eligible, design, restore, ok):
    submissions = [dict(label="routine_0", wall_s=15.), dict(label="paired_setup_1", wall_s=3.5),
                   dict(label="paired_K1_0", wall_s=4.5), dict(label="paired_restore_1", wall_s=restore),
                   dict(label="paired_K12_0", wall_s=4.)]
    assert _reimport_and_select(eligible, design, L4=dict(submissions=submissions)) is ok


@pytest.mark.parametrize("changes,ok", [
    ({}, True), (dict(evaluator_device_s=.3), False), (dict(evaluator_device_s=.001), False),
    (dict(evaluator_device_s=False), False), (dict(evaluator_compute_s=-.001), False),
    (dict(evaluator_compute_s=True), False), (dict(request_overhead_s=.05), True),
    (dict(request_overhead_s=.05, wall_s=.055), True), (dict(request_overhead_s=.07), True),
    (dict(request_overhead_s=None), False), (dict(request_overhead_s=-.01), False),
    (dict(request_overhead_s=False), False), (dict(request_overhead_s=.2), False),
    (dict(request_overhead_s=.21), False),
])
def test_paired_submission_components_with_simultaneous_ir(eligible, design, changes, ok):
    # One observation need not equal the median across all requests.
    submission = dict(label="paired_K1_0", wall_s=.2, request_overhead_s=.06,
                      evaluator_device_s=0., evaluator_compute_s=0.)
    routine = dict(request_overhead_s=.06, submissions=[submission | changes])
    assert _reimport_and_select(eligible, design, L4=routine) is ok


def _paired_timings(varied, compute):
    from hegel_machine.track_b.remote_pilot import _timed_acquire

    routine = dict(evaluator_timing=dict(device_s=0., compute_s=compute))
    stub = SimpleNamespace(results={"L4": routine}, acquire=lambda label, commands: [])
    for k in (1, 12):
        layout = [(f"paired_setup_{k}", 3.25, .06)]
        for i in range(0, 12, k):
            overhead = {0: .05, 1: .07}.get(i, .06) if varied and k == 1 else .06
            layout.append((f"paired_K{k}_{i}", .2 if k == 1 else 2., overhead))
        layout.append((f"paired_restore_{k}", .2, .06))
        for label, wall, overhead in layout:
            stub.last_wall, stub.last_request_overhead_s = wall, overhead
            _, timing = _timed_acquire(stub, label, [])
            if label == "paired_K1_0":
                timing["evaluator_compute_s"] = compute
    assert routine["request_overhead_s"] == .06
    return routine


@pytest.mark.parametrize("varied,compute,median,ok", [
    (False, .1, .06, True), (False, 10., .06, False), (True, .1, .06, True),
    (True, .1, .060000000001, True), (True, .1, .060000000002, False),
    (True, 3.15, .06, True), (True, 3.150001, .06, False),
])
def test_complete_paired_submissions_check_median_and_post_request_compute(eligible, design, varied, compute,
                                                                          median, ok):
    routine = _paired_timings(varied, compute)
    routine["request_overhead_s"] = median
    # The 9 s K=1 arm has 3.15 s left after setup, 12 requests and restoration.
    assert _reimport_and_select(eligible, design, L4=routine) is ok


def test_complete_overhead_median_includes_requests_outside_both_arms(eligible, design):
    routine = _paired_timings(False, .1)
    submissions = routine["submissions"]
    for record in submissions[:8]:
        record["request_overhead_s"] = .04
    # This extra request changes the median from .06 to (.04 + .06) / 2.
    submissions.insert(0, dict(label="routine_0", wall_s=.2, request_overhead_s=.03))
    assert not _reimport_and_select(eligible, design, L4=routine)
    assert _reimport_and_select(eligible, design, L4=dict(routine, request_overhead_s=.05))
    del submissions[1]["request_overhead_s"]
    assert _reimport_and_select(eligible, design, L4=routine)


def test_paired_only_subset_of_full_optical_timing_is_partial(eligible, design):
    routine = _paired_timings(False, .1)
    routine["routine_seconds"] = [16., 16., 16.]
    routine["carryover"] = {3: {k: 0. for k in ("hot", "probe_-1", "probe_1", "motion_-1", "motion_1")}}
    submissions = routine["submissions"]
    for record in submissions[:8]:
        record["request_overhead_s"] = .04
    for i in range(3):
        submissions.insert(0, dict(label=f"routine_{i}", wall_s=16.1, request_overhead_s=.03))
    for name in ("hot", "probe_-1", "probe_1", "motion_-1", "motion_1"):
        submissions.insert(3, dict(label=f"reset_3_{name}", wall_s=4., request_overhead_s=.03))
    assert not _reimport_and_select(eligible, design, L4=routine)
    routine["request_overhead_s"] = .04
    assert _reimport_and_select(eligible, design, L4=routine)
    paired_only = deepcopy(routine)
    paired_only["submissions"] = [s for s in paired_only["submissions"] if s["label"].startswith("paired_")]
    assert _reimport_and_select(eligible, design, L4=paired_only)


@pytest.fixture
def declared_timings():
    routine = _paired_timings(False, .1)
    history = _carryover(int)
    history[1] = dict.fromkeys(history[1], .015)
    routine.update(routine_seconds=[16.] * 3, carryover=history)
    prior = [(f"routine_{i}", 17.) for i in range(3)]
    prior.extend((f"reset_{sec}_{name}", 6.) for sec, biases in history.items() for name in biases)
    routine["submissions"][:0] = [
        dict(label=label, wall_s=wall, request_overhead_s=.06, evaluator_device_s=0., evaluator_compute_s=0.)
        for label, wall in prior
    ]
    assert len(routine["submissions"]) == 30
    return routine


def test_median_bounds_exact_middle_ranks():
    bounds = plan.QualificationRecord._median_bounds
    low, mid, high = Fraction(".04"), Fraction(".05"), Fraction(".06")
    fixed = [(high, high), (low, low)]
    assert bounds(fixed, 0) == (mid, mid)
    assert bounds(fixed + [(low, low)], 0) == (low, low)
    assert bounds(fixed, 1) == (low, high)
    assert bounds(fixed, 2) == (low / 2, None)
    assert bounds([], 30) == (0, None)
    assert bounds(fixed + [(Fraction(0), None)], 0) == (low, high)
    wall, device = Fraction(".07"), Fraction(".02")
    assert bounds(fixed + [(Fraction(0), wall - device)], 0) == (low, mid)
    assert bounds([(low, low)] * 8 + [(high, high)] * 9, 13) == (low, high)


def test_shared_budget_median_bounds_and_attainment():
    bounds = plan.QualificationRecord._median_bounds
    x = Fraction(".08")
    fixed = [(x, x)]
    # Both middle ranks must share the same .16. Optimizing their
    # individual ranks separately would give (.08 + .16) / 2.
    assert bounds([], 0, arm_budgets=[(2, 2*x)], with_endpoint=True) == (0, x, False)
    assert bounds([], 0, arm_budgets=[(2, 2*x), (2, x)], with_endpoint=True) == (0, x, False)
    assert bounds([], 1, arm_budgets=[(2, x)], with_endpoint=True) == (0, x, False)
    assert bounds(fixed, 0, open_caps=[x], with_endpoint=True) == (x/2, x, False)
    assert bounds(fixed * 2, 0, open_caps=[x], with_endpoint=True) == (x, x, True)
    # Here an equal split beats putting the entire budget into one request.
    assert bounds([(0, 0), (2*x, 2*x)], 0, arm_budgets=[(2, 3*x)], with_endpoint=True) == (0, 3*x/2, False)


def test_even_median_shares_two_vis_walls_and_both_arm_residuals():
    # Both zeroes lie below the middle ranks. Four requests must share
    # .50 minus .09 for evaluation. The smallest is capped at .08, so
    # the other three can approach .11 each, with a strict total.
    unit = Fraction(1, 100)
    bounds = plan.QualificationRecord._median_bounds(
        [(0, 0)] * 2, 0, both_caps=[(8*unit, True), (12*unit, False)],
        arm_budgets=[(1, 14*unit), (1, 16*unit)], compute_need=4*unit, device_need=5*unit,
        with_endpoint=True)
    assert bounds == (0, Fraction(".095"), False)


def test_even_median_when_one_overhead_limits_both_compute_and_device():
    # The recorded overhead r reduces both the five-second device wall
    # and the three-second compute allowance. Together with the missing
    # request s this gives 2r + s < 5 + 3 + 16 - 4 - 18 = 2.
    arms = [(None, 8, 3, True, [], [(5, False)]), (1, 16, 4, True, [], [])]
    bounds = plan.QualificationRecord._median_bounds(
        [], 0, priced_arms=arms, compute_need=4, device_need=18, with_endpoint=True)
    assert bounds == (0, 1, False)


@pytest.mark.parametrize("service_missing,upper", [(True, 2), (False, 1)])
def test_missing_wall_device_time_in_vis_price(service_missing, upper):
    # P=6, Q=3. One second of compute always uses Q. One second of
    # device time also uses Q if the missing request is setup or restore.
    arm = (1, 6, 3, True, (), (), service_missing)
    bounds = plan.QualificationRecord._median_bounds
    assert bounds([], 0, priced_arms=[arm], compute_need=1, device_need=1,
                  with_endpoint=True) == (0, upper, False)
    if not service_missing:
        with pytest.raises(ValueError, match="evaluator totals"):
            bounds([], 0, priced_arms=[arm], compute_need=1, device_need=2)


@pytest.mark.parametrize("total,ok", [
    (3.15, True), (3.150000000001, True), (3.150000000002, False), (3.16, False), (100., False),
])
def test_missing_paired_compute_has_closed_arm_limit(eligible, design, declared_timings, total, ok):
    rows = {s["label"]: s for s in declared_timings["submissions"]}
    del rows["paired_K1_1"]["evaluator_compute_s"]
    declared_timings["evaluator_timing"]["compute_s"] = total
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok
    # An earlier computation can absorb the surplus outside both clocks.
    del rows["reset_3_hot"]["evaluator_compute_s"]
    assert _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.fixture
def missing_k1_service(declared_timings):
    rows = declared_timings["submissions"]
    rows.remove(next(r for r in rows if r["label"] == "paired_K1_1"))
    next(r for r in rows if r["label"] == "paired_setup_1")["wall_s"] = 6.42
    # K=1 has .08 left. With fifteen .06 and fourteen .14 requests, the
    # missing request needs .07 to make the reported median of .065.
    for row in rows[15:]:
        row["request_overhead_s"] = .14
    declared_timings["request_overhead_s"] = .065
    return declared_timings


@pytest.mark.parametrize("total,ok", [(.20, True), (.205, True), (.21, True), (.211, False)])
def test_compute_can_spill_between_arms_only_with_median_room(eligible, design, missing_k1_service, total, ok):
    rows = {s["label"]: s for s in missing_k1_service["submissions"]}
    del rows["paired_K12_0"]["evaluator_compute_s"]
    rows["paired_setup_12"]["wall_s"] = 6.7
    # .10 known, .10 available in K=12, then K=1 must absorb the rest.
    missing_k1_service["evaluator_timing"]["compute_s"] = total
    assert _reimport_and_select(eligible, design, L4=missing_k1_service) is ok


@pytest.mark.parametrize("sparse,median,total", [(False, .09, .12), (True, .07, .16)])
def test_missing_requests_in_both_arms_share_compute_and_median(
        eligible, design, missing_k1_service, sparse, median, total):
    routine = missing_k1_service
    rows = routine["submissions"]
    rows.remove(next(r for r in rows if r["label"] == "paired_restore_12"))
    next(r for r in rows if r["label"] == "paired_setup_12")["wall_s"] = 6.88
    if sparse:
        del routine["carryover"][1]
        rows[:] = [r for r in rows if not r["label"].startswith("reset_1_")]
    # The two residuals are .08 and .12. For 30 slots we need an unequal
    # split totaling .18. For 25 slots each request must reach .07.
    for i, row in enumerate(rows):
        row["request_overhead_s"] = .01 if i < (12 if sparse else 14) else .14
    routine["request_overhead_s"] = median
    routine["evaluator_timing"]["compute_s"] = total
    assert _reimport_and_select(eligible, design, L4=routine)
    routine["evaluator_timing"]["compute_s"] = total + .001
    assert not _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("device,compute,ok,lower_ok", [
    (0., .15, False, True), (.006, .104, True, True), (.006, .105, False, True), (.04, .15, False, False),
])
def test_missing_vis_service_spends_one_residual(eligible, design, missing_k1_service, device, compute, ok, lower_ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    missing_k1_service["evaluator_timing"].update(device_s=device, compute_s=compute)
    assert _reimport_and_select(eligible, design, L2=reference, L4=missing_k1_service) is ok
    # Lowering the median frees the request budget, but .04 + .05 still exceeds .08.
    missing_k1_service["request_overhead_s"] = .06
    assert _reimport_and_select(eligible, design, L2=reference, L4=missing_k1_service) is lower_ok


def _vis_service_rows(routine, device_1, device_12, total=2.4):
    routine["evaluator_timing"]["device_s"] = total
    rows = {s["label"]: s for s in routine["submissions"]}
    for i in range(12):
        rows[f"paired_K1_{i}"]["evaluator_device_s"] = device_1
    rows["paired_K12_0"]["evaluator_device_s"] = device_12
    return rows


@pytest.mark.parametrize("k,device_1,device_12,wall,tight,loose", [
    (1, .08, 1.2, .145, 6.88, 6.71), (12, .10, .96, 1.04, 7.64, 7.47),
])
@pytest.mark.parametrize("missing", ["setup", "restore"])
def test_vis_setup_and_restore_charge_device_even_when_absent(
        eligible, design, declared_timings, k, device_1, device_12, wall, tight, loose, missing):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, device_1, device_12)
    for i in range(0, 12, k):
        rows[f"paired_K{k}_{i}"]["wall_s"] = wall
    other = "setup" if missing == "restore" else "restore"
    wait = 3 if missing == "setup" else 0
    absent = rows[f"paired_{missing}_{k}"]
    absent.update(wall_s=wait + .25, evaluator_device_s=.24, request_overhead_s=0.)
    # Both physical residuals fit .24. Pricing leaves .10 or .27 after
    # reserving the washout, known compute, service overheads and 12 x .10.
    for filled in (True, False):
        if not filled:
            declared_timings["submissions"].remove(absent)
        for other_wall, ok in ((tight, False), (loose, True)):
            rows[f"paired_{other}_{k}"]["wall_s"] = other_wall - wait
            assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("compute,ok", [(.12, True), (.15, False)])
def test_vis_missing_restore_shares_price_with_compute(eligible, design, declared_timings, compute, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .10, .96)
    rows["paired_setup_12"]["wall_s"] = 7.47
    rows["paired_K12_0"]["wall_s"] = 1.04
    del rows["paired_K12_0"]["evaluator_compute_s"]
    declared_timings["submissions"].remove(rows["paired_restore_12"])
    # The .27 price residual must fit .24 device plus .02 or .05 compute.
    declared_timings["evaluator_timing"]["compute_s"] = compute
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("setup,compute,ok", [(6.88, .10, False), (6.82, .12, True), (6.82, .121, False)])
def test_vis_missing_restore_and_service_in_different_arms(
        eligible, design, declared_timings, setup, compute, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .08, 1.44)
    for i in range(12):
        rows[f"paired_K1_{i}"]["wall_s"] = .145
    rows["paired_setup_1"]["wall_s"] = setup
    rows["paired_setup_12"]["wall_s"] = 7.50
    for label in ("paired_restore_1", "paired_K12_0"):
        declared_timings["submissions"].remove(rows[label])
    # K=12 offers 1.30 physical seconds despite Q=.10. K=1 offers only
    # Q=.10 or .16. Together they owe 1.44 device plus any compute over .10.
    declared_timings["evaluator_timing"]["compute_s"] = compute
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("compute,ok", [(.13, True), (.131, False)])
def test_vis_recorded_service_overhead_limits_its_wall_and_missing_restore(
        eligible, design, declared_timings, compute, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .10, .96)
    del declared_timings["carryover"][1]
    submissions = declared_timings["submissions"]
    submissions[:] = [r for r in submissions if not r["label"].startswith("reset_1_")]
    submissions.remove(rows["paired_restore_12"])
    for row in submissions[12:]:
        row["request_overhead_s"] = .08
    rows["paired_setup_12"]["wall_s"] = 7.40
    service = rows["paired_K12_0"]
    service["wall_s"] = 1.04
    del service["request_overhead_s"], service["evaluator_device_s"]
    # Twelve .06 and eleven .08 observations force service r and restore s
    # to .07 or more. Device + compute must fit (1.04 - r) + (.40 - r - s).
    declared_timings["request_overhead_s"] = .07
    declared_timings["evaluator_timing"]["compute_s"] = compute
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("k,label,device_1,device_12,total,setup,over", [
    (12, "paired_K12_0", .1, 1.2, 2.4, 6.7, 7.61),
    (1, "paired_K1_1", .139, 1.668, 3.336, 6.29, 6.37),
])
def test_missing_vis_service_counts_device_once(eligible, design, declared_timings, k, label,
                                                 device_1, device_12, total, setup, over):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, device_1, device_12, total)
    rows[f"paired_setup_{k}"]["wall_s"] = setup
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    declared_timings["submissions"].remove(rows[label])
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    # Only 1.19 or .13 remains for a missing 1.20 or .139 of device time.
    rows[f"paired_setup_{k}"]["wall_s"] = over
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


def test_missing_vis_service_reserves_uniform_overhead_in_price(eligible, design, declared_timings):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .12, .96)
    declared_timings["submissions"].remove(rows["paired_K12_0"])
    for row in declared_timings["submissions"]:
        del row["request_overhead_s"]
    # .96 fits physically, but pricing needs strictly more than 1.20 + .06.
    rows["paired_setup_12"]["wall_s"] = 7.54
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    rows["paired_setup_12"]["wall_s"] = 7.539999
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.mark.parametrize("omit_device", [False, True])
@pytest.mark.parametrize("setup,compute,ok", [
    (7.55, None, False), (7.52, None, True), (7.52, .13, True), (7.52, .131, False),
])
def test_vis_price_includes_median_forced_overhead_and_compute(
        eligible, design, declared_timings, omit_device, setup, compute, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .12, .96)
    for row in declared_timings["submissions"][15:]:
        row["request_overhead_s"] = .075
    # Fifteen .06 and fourteen .075 requests force the remaining one to
    # .07. Pricing leaves .05 or .08 for that overhead plus K=12 compute.
    declared_timings["request_overhead_s"] = .065
    rows["paired_setup_12"]["wall_s"] = setup
    service = rows["paired_K12_0"]
    service.update(wall_s=1.24, request_overhead_s=.07)
    if compute is not None:
        # .10 known, .02 left on the physical K=1 clock, .01 in K=12 pricing.
        rows["paired_setup_1"]["wall_s"] = 6.28
        del rows["paired_K1_1"]["evaluator_compute_s"], service["evaluator_compute_s"]
        declared_timings["evaluator_timing"]["compute_s"] = compute
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok
    del service["request_overhead_s"]
    if omit_device:
        del service["evaluator_device_s"]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("compute,ok", [(.12, True), (.121, False)])
def test_vis_joint_demand_respects_price_on_compute_only_arm(eligible, design, declared_timings, compute, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .12, .96)
    del declared_timings["carryover"][1]
    submissions = declared_timings["submissions"]
    submissions[:] = [r for r in submissions if not r["label"].startswith("reset_1_")]
    submissions.remove(rows["paired_K1_1"])
    # Twelve .06 and eleven .075 requests force both unknowns to reach .07.
    for row in submissions[12:]:
        row["request_overhead_s"] = .075
    declared_timings["request_overhead_s"] = .07
    declared_timings["evaluator_timing"]["compute_s"] = compute
    # K=1 must fit .12 device and .07 overhead into .20. K=12 can absorb
    # only .01 compute after pricing, even though its physical slack is .04.
    rows["paired_setup_1"]["wall_s"] = 6.30
    rows["paired_setup_12"]["wall_s"] = 7.52
    service = rows["paired_K12_0"]
    service["wall_s"] = 1.24
    del service["request_overhead_s"], service["evaluator_compute_s"]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("setup,ok", [(6.62, False), (6.61, True)])
def test_vis_omitted_overheads_share_k1_price(eligible, design, declared_timings, setup, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .04, 1.92)
    for i in range(12):
        rows[f"paired_K1_{i}"]["wall_s"] = .12
    rows["paired_setup_1"]["wall_s"] = setup
    # Fourteen .06 and fourteen .075 requests force the two middle ranks
    # to sum to .14. After ten known service overheads, .13 or .14 remains.
    for row in declared_timings["submissions"][16:]:
        row["request_overhead_s"] = .075
    declared_timings["request_overhead_s"] = .07
    del rows["paired_K1_0"]["request_overhead_s"], rows["paired_K1_1"]["request_overhead_s"]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("total,ok", [(.12, True), (.120000000001, False)])
def test_missing_service_uniform_floor_is_reserved_once(eligible, design, missing_k1_service, total, ok):
    for row in missing_k1_service["submissions"]:
        del row["request_overhead_s"]
    missing_k1_service["request_overhead_s"] = .06
    missing_k1_service["evaluator_timing"]["compute_s"] = total
    assert _reimport_and_select(eligible, design, L4=missing_k1_service) is ok


@pytest.mark.parametrize("missing,wall,ceiling", [(1, 6.42, .07), (2, 6.54, .10)])
def test_missing_service_median_respects_residual_and_compute(eligible, design, declared_timings,
                                                              missing, wall, ceiling):
    rows = declared_timings["submissions"]
    del rows[15:15+missing]
    rows[13]["wall_s"] = wall
    for row in rows[16-missing:]:
        row["request_overhead_s"] = .14
    # With .08 left for one request the ceiling is open. With .16
    # for two, one can reach .14 and the other can stay below .06.
    declared_timings["request_overhead_s"] = ceiling
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    declared_timings["request_overhead_s"] = .070000000001 if missing == 1 else .100000000001
    assert _reimport_and_select(eligible, design, L4=declared_timings) is (missing == 2)
    declared_timings["request_overhead_s"] = .071 if missing == 1 else .14
    assert not _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("missing,wall", [
    ({"paired_setup_1", "paired_K1_1"}, 5.66),
    ({"paired_restore_1", "paired_K1_1"}, 5.71),
    ({"paired_K1_1", "paired_K1_2"}, 5.71),
    ({"paired_setup_1", "paired_restore_1", "paired_K1_1"}, 5.54),
])
@pytest.mark.parametrize("sparse", [True, False])
def test_odd_and_even_medians_share_setup_restore_and_service_budget(
        eligible, design, declared_timings, missing, wall, sparse):
    arms = deepcopy(eligible.diagnostics["calibration"]["L4"]["paired_trial"])
    arms["1"]["wall_s"] = wall
    declared_timings["paired_trial"] = arms
    if sparse:
        del declared_timings["carryover"][1]
    rows = declared_timings["submissions"]
    rows[:] = [r for r in rows if r["label"] not in missing and not (sparse and r["label"].startswith("reset_1_"))]
    # 25 or 30 slots. Reaching .08 requires every missing request to
    # consume .08, exactly exhausting the .16 or .24 residual.
    low_count = 12 if sparse else 14
    for i, row in enumerate(rows):
        row["request_overhead_s"] = .01 if i < low_count else .14
    declared_timings["request_overhead_s"] = .079
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    declared_timings["request_overhead_s"] = .080000000001
    assert not _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("label,wall", [("paired_K1_0", .06), ("paired_setup_1", 3.06), ("paired_restore_1", .06)])
def test_missing_request_has_open_wall_endpoint(eligible, design, label, wall):
    routine = _paired_timings(False, .1)
    rows = routine["submissions"]
    unknown = next(r for r in rows if r["label"] == label)
    unknown["wall_s"] = wall
    del unknown["request_overhead_s"]
    for i, row in enumerate(r for r in rows if r is not unknown):
        row["request_overhead_s"] = .04 if i < 8 else .08
    assert _reimport_and_select(eligible, design, L4=routine)
    routine["request_overhead_s"] = .060000000001
    assert not _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("mode", ["full", "missing_row", "missing_field", "paired_only", "missing_service"])
@pytest.mark.parametrize("reported", [.01, .06, .09])
def test_declared_overhead_median_fixed_by_observed_rows(eligible, design, declared_timings, mode, reported):
    rows = declared_timings["submissions"]
    if mode == "missing_row":
        del rows[1]
    elif mode == "missing_field":
        del rows[1]["request_overhead_s"]
    elif mode == "paired_only":
        del rows[:13]
    elif mode == "missing_service":
        rows.remove(next(row for row in rows if row["label"] == "paired_K1_0"))
    declared_timings["request_overhead_s"] = reported
    assert _reimport_and_select(eligible, design, L4=declared_timings) is (reported == .06)


@pytest.mark.parametrize("reported,ok", [
    (.039, False), (.04, True), (.05, True), (.06, True), (.061, False),
    (.039999999999, True), (.060000000001, True),
])
def test_declared_partial_median_range(eligible, design, declared_timings, reported, ok):
    rows = declared_timings["submissions"]
    del rows[:13]
    for row in rows[:8]:
        row["request_overhead_s"] = .04
    declared_timings["request_overhead_s"] = reported
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok


@pytest.mark.parametrize("reported", [0., .09])
def test_declared_population_with_no_observations(eligible, design, declared_timings, reported):
    declared_timings.update(submissions=[], request_overhead_s=reported)
    assert _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("declared", [True, False])
def test_missing_overhead_median_capped_by_wall_minus_device(eligible, design, declared_timings, declared):
    declared_timings["routine_seconds"][0] = .01
    if not declared:
        del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows = declared_timings["submissions"]
    # Fourteen .04 and fifteen .06 requests put the unknown at rank 15
    # when it lies between them. Leave .05 after any recorded routine span.
    for row in rows[1:15]:
        row["request_overhead_s"] = .04
    del rows[0]["request_overhead_s"]
    rows[0]["wall_s"] = .06 if declared else .05
    declared_timings["request_overhead_s"] = .055
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    assert not _reimport_and_select(eligible, design, L4=dict(declared_timings, request_overhead_s=.056))
    # With .01 spent on the device the middle two must be .04 and .06.
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    declared_timings["evaluator_timing"]["device_s"] = .01
    rows[0]["evaluator_device_s"] = .01
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    declared_timings["request_overhead_s"] = .05
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.mark.parametrize("declared", [True, False])
def test_vis_device_surplus_needs_an_available_wall(eligible, design, declared_timings, declared):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    if not declared:
        del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows = {s["label"]: s for s in declared_timings["submissions"]}
    rows["routine_0"]["evaluator_device_s"] = .01
    declared_timings["evaluator_timing"]["device_s"] = 1.2
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    del rows["paired_K12_0"]["evaluator_device_s"]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    # Exactly 1.19 + .06 leaves no time for the first exposure.
    rows["paired_K12_0"]["wall_s"] = 1.25
    declared_timings["evaluator_timing"]["device_s"] = 1.200000000001
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("device", [.03, .030000000003, .04])
def test_vis_missing_device_and_overhead_share_one_wall(eligible, design, declared_timings, declared, device):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    if not declared:
        del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows = declared_timings["submissions"]
    del rows[0]["evaluator_device_s"], rows[0]["request_overhead_s"]
    rows[0]["wall_s"] = 16.1 if declared else .1
    for row in rows[16:]:
        row["request_overhead_s"] = .14
    declared_timings["request_overhead_s"] = .065
    declared_timings["evaluator_timing"]["device_s"] = device
    # At .03 + 3e-12 both tolerances together leave exactly .10 required
    # (.07 - 2e-12 overhead plus .03 + 2e-12 device), leaving no setup time.
    ok = device == .03
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.fixture(params=[(), ("routine_seconds",), ("carryover",), ("routine_seconds", "carryover")],
                ids=["both", "no-durations", "no-carryover", "neither"])
def select_with_omissions(request, eligible, design):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    def select(routine, **changes):
        fields = {k: v for k, v in routine.items() if k not in request.param}
        return _reimport_and_select(eligible, design, L4=dict(fields, workload=list(WORKLOAD)), **changes)

    return select


@pytest.mark.parametrize("unknown,limit,excess", [
    (None, .10, 100.), ("paired_K1_1", 3.15, 3.16),
])
def test_exhausted_earlier_compute_limits(select_with_omissions, declared_timings, unknown, limit, excess):
    rows = {s["label"]: s for s in declared_timings["submissions"]}
    if unknown:
        del rows[unknown]["evaluator_compute_s"]
    declared_timings["evaluator_timing"]["compute_s"] = limit
    assert select_with_omissions(declared_timings)
    declared_timings["evaluator_timing"]["compute_s"] = excess
    assert not select_with_omissions(declared_timings)


@pytest.mark.parametrize("label", ["reset_3_hot", "routine_0"])
def test_exhausted_earlier_compute_can_still_be_unknown(select_with_omissions, declared_timings, label):
    row = next(s for s in declared_timings["submissions"] if s["label"] == label)
    del row["evaluator_compute_s"]
    declared_timings["evaluator_timing"]["compute_s"] = .15
    assert select_with_omissions(declared_timings)


def test_exhausted_earlier_missing_service_couples_compute_and_median(select_with_omissions, missing_k1_service):
    assert select_with_omissions(missing_k1_service)
    missing_k1_service["evaluator_timing"]["compute_s"] = .15
    assert not select_with_omissions(missing_k1_service)
    missing_k1_service["request_overhead_s"] = .06
    assert select_with_omissions(missing_k1_service)


def test_exhausted_earlier_missing_vis_service_needs_device_room(select_with_omissions, declared_timings):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = _vis_service_rows(declared_timings, .08, 1.44)
    declared_timings["submissions"].remove(rows["paired_K12_0"])
    # The absent service needs 1.44 device seconds. P drops from 1.50 to 1.32.
    rows["paired_setup_12"]["wall_s"] = 7.30
    assert select_with_omissions(declared_timings, L2=reference)
    rows["paired_setup_12"]["wall_s"] = 7.48
    assert not select_with_omissions(declared_timings, L2=reference)


@pytest.mark.parametrize("washout", [1, 3, 6])
def test_exhausted_earlier_needs_exact_labels_through_washout(eligible, design, declared_timings, washout):
    del declared_timings["routine_seconds"], declared_timings["carryover"]
    declared_timings.update(washout_s=washout, untested_washouts_s=[s for s in (1, 3, 6) if s > washout])
    rows = declared_timings["submissions"]
    if washout == 1:
        rows[:] = [r for r in rows if not r["label"].startswith("reset_3_")]
    elif washout == 6:
        rows.extend(dict(r, label=r["label"].replace("reset_3_", "reset_6_"), wall_s=7.)
                    for r in list(rows) if r["label"].startswith("reset_3_"))
    for row in rows:
        if row["label"].startswith("paired_setup_"):
            row["wall_s"] = washout + .25
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    declared_timings["evaluator_timing"]["compute_s"] = .15
    assert not _reimport_and_select(eligible, design, L4=declared_timings)
    # The row count is unchanged, but a missing canonical slot leaves uncertainty.
    next(r for r in rows if r["label"] == "routine_2")["label"] = "other"
    assert _reimport_and_select(eligible, design, L4=declared_timings)


def test_exhausted_earlier_uses_only_declared_sparse_resets(eligible, design, declared_timings):
    del declared_timings["routine_seconds"], declared_timings["carryover"][1]
    rows = declared_timings["submissions"]
    rows[:] = [r for r in rows if not r["label"].startswith("reset_1_")]
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    declared_timings["evaluator_timing"]["compute_s"] = .15
    assert not _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("label", ["other", "routine_3", "routine_00", "reset_6_hot"])
def test_exhausted_earlier_rejects_extra_rows_without_summaries(eligible, design, declared_timings, label):
    del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows = declared_timings["submissions"]
    rows.append(dict(rows[0], label=label))
    assert not _reimport_and_select(eligible, design, L4=declared_timings)
    # With incomplete history, arbitrary labels are possible outside the reserved namespaces.
    del rows[0]
    assert _reimport_and_select(eligible, design, L4=declared_timings) is (label == "other")


@pytest.mark.parametrize("omitted", ["routine_seconds", "carryover"])
def test_partial_declarations_need_all_declared_rows_for_median(eligible, design, declared_timings, omitted):
    del declared_timings[omitted]
    declared_timings["request_overhead_s"] = .09
    assert not _reimport_and_select(eligible, design, L4=declared_timings)
    # The other stage is unknown and a declared request is missing.
    del declared_timings["submissions"][3 if omitted == "routine_seconds" else 0]
    assert _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("omitted,missing", [
    ("routine_seconds", "routine_1"), ("routine_seconds", "routine_2"), ("routine_seconds", "routine_"),
    ("carryover", "reset_1_hot"), ("carryover", "reset_1_"),
])
def test_missing_undeclared_rows_complete_median_and_vis_device(
        eligible, design, declared_timings, omitted, missing):
    del declared_timings[omitted]
    rows = declared_timings["submissions"]
    for row in rows[:15]:
        row["request_overhead_s"] = .04
    rows[:] = [row for row in rows if not row["label"].startswith(missing)]
    # Only .04 rows were removed. Restoring them gives .05, while the
    # remaining rows alone have median .06 even for a whole missing group.
    for overhead, ok in ((.04, False), (.049999999998, False), (.05, True), (.06, True), (.09, False)):
        declared_timings["request_overhead_s"] = overhead
        assert _reimport_and_select(eligible, design, L4=declared_timings) is ok
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    declared_timings["request_overhead_s"] = .05
    declared_timings["evaluator_timing"]["device_s"] = 1.2
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("majority,minority", [(.04, .06), (.06, .04)])
@pytest.mark.parametrize("workload", [False, True])
def test_missing_reset_stage_preserves_routine_median_completion(
        eligible, design, declared_timings, count, majority, minority, workload):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    if workload:
        declared_timings.update(workload=list(WORKLOAD), q_0=1.)
    rows = declared_timings["submissions"]
    routines, resets, paired = rows[:3], rows[3:13], rows[13:]
    # Split the full record 15/15. The visible majority occupies 10 of 19
    # or 11 of 20 slots after the reset stage disappears.
    visible_majority = (len(paired) + count) // 2 + 1
    for row in rows:
        row["request_overhead_s"] = minority
    for row in paired[:visible_majority] + resets[:15 - visible_majority]:
        row["request_overhead_s"] = majority
    declared_timings["request_overhead_s"] = .05
    assert _reimport_and_select(eligible, design, L4=declared_timings)
    del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows[:] = routines[:count] + paired
    for reported, ok in ((.05, True), (majority, True), (.09, False)):
        declared_timings["request_overhead_s"] = reported
        assert _reimport_and_select(eligible, design, L4=declared_timings) is ok, reported


@pytest.mark.parametrize("count", [2, 3])
def test_missing_reset_stage_can_supply_vis_device_time(eligible, design, declared_timings, count):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = declared_timings["submissions"]
    reset = next(row for row in rows if row["label"] == "reset_3_hot")
    reset["evaluator_device_s"] = declared_timings["evaluator_timing"]["device_s"] = 1.2
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    del declared_timings["routine_seconds"], declared_timings["carryover"]
    rows[:] = rows[:count] + rows[13:]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.fixture(params=[
    ("routine_2", "carryover"), ("reset_1_hot", "routine_seconds"),
    ("routine_2", None), ("reset_1_hot", None),
])
def partial_earlier_timings(request, declared_timings):
    label, retained = request.param
    for summary in ("routine_seconds", "carryover"):
        if summary != retained:
            del declared_timings[summary]
    rows = declared_timings["submissions"]
    rows.remove(next(row for row in rows if row["label"] == label))
    return declared_timings


@pytest.mark.parametrize("paired", [
    "paired_setup_1", "paired_K1_1", "paired_restore_1",
    "paired_setup_12", "paired_K12_0", "paired_restore_12",
])
def test_missing_earlier_and_paired_rows_still_bound_median(
        eligible, design, partial_earlier_timings, paired):
    routine = partial_earlier_timings
    rows = routine["submissions"]
    rows.remove(next(row for row in rows if row["label"] == paired))
    assert len(rows) == 28 and all(row["request_overhead_s"] == .06 for row in rows)
    for reported, ok in ((.03, False), (.06, True), (.060000000001, True), (.09, False)):
        routine["request_overhead_s"] = reported
        assert _reimport_and_select(eligible, design, L4=routine) is ok, reported


def test_missing_paired_row_counts_once_with_an_earlier_omission(eligible, design, partial_earlier_timings):
    routine = partial_earlier_timings
    rows = routine["submissions"]
    rows.remove(next(row for row in rows if row["label"] == "paired_K1_1"))
    # Thirteen .04 and fifteen .06 observations need exactly two more
    # slots to reach .05. A third free slot would also permit .04.
    for row in rows[:13]:
        row["request_overhead_s"] = .04
    routine["request_overhead_s"] = .05
    assert _reimport_and_select(eligible, design, L4=routine)
    routine["request_overhead_s"] = .04
    assert not _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("service,setup,wall", [
    ("paired_K1_1", "paired_setup_1", 6.42), ("paired_K12_0", "paired_setup_12", 8.72),
])
def test_missing_earlier_and_service_reserve_uniform_cost_once(
        eligible, design, partial_earlier_timings, service, setup, wall):
    routine = partial_earlier_timings
    rows = routine["submissions"]
    rows.remove(next(row for row in rows if row["label"] == service))
    next(row for row in rows if row["label"] == setup)["wall_s"] = wall
    for row in rows:
        del row["request_overhead_s"]
    # With no measurements the report sets the uniform cost. The service
    # has .08 s for this cost and a strictly positive first exposure.
    for reported, ok in ((.06, True), (.060000000001, True), (.08, False), (.09, False)):
        routine["request_overhead_s"] = reported
        assert _reimport_and_select(eligible, design, L4=routine) is ok, reported


def test_other_label_keeps_partial_multistage_log_open(eligible, design, partial_earlier_timings):
    routine = partial_earlier_timings
    routine["request_overhead_s"] = .09
    assert not _reimport_and_select(eligible, design, L4=routine)
    routine["submissions"].append(dict(label="other", wall_s=.2, request_overhead_s=.06))
    assert _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("label", ["paired_K1_0", "paired_K2_0"])
def test_excess_wall_cannot_disappear_by_relabeling_arm(eligible, design, declared_timings, label):
    row = next(s for s in declared_timings["submissions"] if s["label"] == "paired_K1_0")
    row.update(label=label, wall_s=30.)
    assert not _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.mark.parametrize("label", [
    "paired_K2_0", "paired_K1_12", "paired_K12_1", "paired_K1_00",
    "paired_setup_2", "paired_restore_2", "paired_foo",
])
def test_partial_paired_rows_require_exact_slots(eligible, design, label):
    row = dict(label=label, wall_s=4., request_overhead_s=.06)
    assert not _reimport_and_select(eligible, design, L4=dict(submissions=[row]))


@pytest.mark.parametrize("label", ["paired_K1_0", "routine_0", "reset_3_hot", "other"])
def test_submission_labels_are_unique_even_without_declarations(eligible, design, label):
    row = dict(label=label, wall_s=4. if label == "reset_3_hot" else .2, request_overhead_s=.06)
    assert _reimport_and_select(eligible, design, L4=dict(submissions=[row]))
    assert not _reimport_and_select(eligible, design, L4=dict(submissions=[row, row.copy()]))


@pytest.mark.parametrize("label,omitted", [
    ("routine_3", "carryover"), ("reset_6_hot", "routine_seconds"),
    ("routine_3", None), ("reset_6_hot", None), ("other", None),
])
def test_undeclared_prior_slots_rejected(eligible, design, declared_timings, label, omitted):
    if omitted:
        del declared_timings[omitted]
    declared_timings["submissions"] = [dict(label=label, wall_s=4., request_overhead_s=.06)]
    assert not _reimport_and_select(eligible, design, L4=declared_timings)


@pytest.fixture
def arm_timing_inputs(eligible):
    paired = eligible.diagnostics["calibration"]["L4"]["paired_trial"]
    return plan.QualificationRecord.validate(eligible), {int(k): deepcopy(arm) for k, arm in paired.items()}


@pytest.mark.parametrize("fields,ok", [
    ({}, True), (dict(q_0=1), True), (dict(q_0=1.), True), (dict(q_0=2), False),
    (dict(q_0=0), False), (dict(q_0=-1), False), (dict(q_0=True), False),
    (dict(q_0=False), False), (dict(q_0=None), False), (dict(q_0="1"), False),
])
def test_optional_routine_quality_normalization(eligible, design, declared_timings, fields, ok):
    assert _reimport_and_select(eligible, design, L4=declared_timings | fields) is ok


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_routine_quality_normalization(arm_timing_inputs, value):
    record, arms = arm_timing_inputs
    with pytest.raises(ValueError, match="Invalid L4 quality normalization"):
        record._check_arm_times(arms, dict(q_0=value), Fraction(0))


@pytest.mark.parametrize("count,ok", [(1, True), (2, False)])
def test_omitted_routine_durations_limit_short_walls(eligible, design, declared_timings, count, ok):
    rows = [dict(label=f"routine_{i}", wall_s=1.) for i in range(count)]
    assert _reimport_and_select(eligible, design, L4=dict(submissions=rows)) is ok
    rows.append(dict(label="routine_2", wall_s=17.))
    assert _reimport_and_select(eligible, design, L4=dict(submissions=rows)) is ok
    del declared_timings["routine_seconds"]
    for row in declared_timings["submissions"][:count]:
        row["wall_s"] = 1.
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok


@pytest.mark.parametrize("wall,ok", [(16.059999999984, False), (16.059999999984003, True), (16.06, True)])
def test_omitted_routine_durations_require_strict_wall_room(eligible, design, declared_timings, wall, ok):
    del declared_timings["routine_seconds"]
    rows = declared_timings["submissions"]
    rows[0]["wall_s"] = .1
    rows[1]["wall_s"] = wall
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("wall", [.059999, .06, .060001, 8.10])
def test_each_routine_needs_positive_duration(eligible, design, declared_timings, index, declared, wall):
    row = declared_timings["submissions"][index]
    assert row["label"] == f"routine_{index}"
    row["wall_s"] = wall
    if declared:
        declared_timings["routine_seconds"][index] = 8. if wall == 8.10 else .0000005
    else:
        del declared_timings["routine_seconds"]
    assert _reimport_and_select(eligible, design, L4=declared_timings) is (wall > .06)


@pytest.mark.parametrize("wall,ok", [(.06, False), (.060001, True)])
def test_single_routine_needs_positive_duration(eligible, design, wall, ok):
    row = dict(label="routine_0", wall_s=wall, request_overhead_s=.06)
    assert _reimport_and_select(eligible, design, L4=dict(submissions=[row])) is ok


def test_three_routine_wall_grid(arm_timing_inputs):
    record, arms = arm_timing_inputs
    record = replace(record, request_overhead_s=.06)
    choices = (None, .059999, .06, .060001, .1, 16.059999999984, 16.059999999984003, 16.06, 16.061)
    for walls in product(choices, repeat=3):
        rows = [dict(label=f"routine_{i}", wall_s=wall, request_overhead_s=.06)
                for i, wall in enumerate(walls) if wall is not None]
        # Missing walls can be arbitrarily long. All three need positive
        # room and two must exceed .06 + 16 * (1 - 1e-12).
        positive = all(w is None or w > .06 for w in walls)
        long_enough = sum(w is None or w > 16.059999999984 for w in walls)
        try:
            record._check_arm_times(arms, dict(submissions=rows), Fraction(0))
        except ValueError as exc:
            assert "submission timing" in str(exc), walls
            assert not positive or long_enough < 2, walls
        else:
            assert positive and long_enough >= 2, walls


@pytest.mark.parametrize("device,ok", [(1.87, True), (1.9, False), (2., False)])
def test_omitted_routine_durations_share_vis_walls(eligible, design, declared_timings, device, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    del declared_timings["routine_seconds"]
    rows = declared_timings["submissions"]
    rows[0]["wall_s"] = .1
    # Both remaining walls must fit the productive span, leaving about
    # 2 * (17 - 16 - .06) seconds for the unrecorded device time.
    for row in rows[1:3]:
        del row["evaluator_device_s"]
    declared_timings["evaluator_timing"]["device_s"] = device
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


def test_omitted_routine_durations_allow_exact_binary_span(arm_timing_inputs):
    record, arms = arm_timing_inputs
    # The float 1e23 lies below its decimal rendering. Both large walls
    # fit the binary producer span even though they fall short of 16e23.
    record = replace(record, s_0=1e23, gamma_star=1 / 1e23)
    walls = [1., 16 * 10**23 - 1, 16 * 10**23 - 1]
    rows = [dict(label=f"routine_{i}", wall_s=wall) for i, wall in enumerate(walls)]
    record._check_arm_times(arms, dict(submissions=rows), Fraction(0))


def test_omitted_routine_durations_stay_strict_at_zero_bound(arm_timing_inputs):
    record, arms = arm_timing_inputs
    record = replace(record, s_0=1e-12, gamma_star=1e12)
    rows = [dict(label=f"routine_{i}", wall_s=.06, request_overhead_s=.06) for i in range(2)]
    with pytest.raises(ValueError, match="submission timing"):
        record._check_arm_times(arms, dict(submissions=rows), Fraction(0))


@pytest.mark.parametrize("count", [2, 3, 30])
@pytest.mark.parametrize("workload", [False, True])
def test_serialized_routine_duration_survives_omission(eligible, design, declared_timings, count, workload):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    duration, wall, overhead = 131072.0000000011, 131072.0300000011, .029999999998
    rate = duration / 16
    routine = declared_timings if count == 30 else dict(
        submissions=declared_timings["submissions"][:count], request_overhead_s=overhead)
    routine.update(s_0=rate, gamma_star=1 / rate, routine_seconds=[duration] * 3)
    if workload:
        routine["workload"] = list(WORKLOAD)
    # 131072.030000001098 rounds to wall. Use the next smaller float here.
    for current, ok in ((wall, True), (nextafter(wall, 0.), False)):
        for row in routine["submissions"][:3]:
            row.update(wall_s=current, request_overhead_s=overhead)
        assert _reimport_and_select(eligible, design, L4=routine) is ok
        omitted = {k: v for k, v in routine.items() if k != "routine_seconds"}
        assert _reimport_and_select(eligible, design, L4=omitted) is ok


def test_serialized_routine_duration_strict_endpoint(arm_timing_inputs):
    record, arms = arm_timing_inputs
    duration = 131072.0000000011
    record = replace(record, s_0=duration / 16, gamma_star=16 / duration, simultaneous_ir=False)
    rows = [dict(label=f"routine_{i}", wall_s=131072.0300000011, request_overhead_s=.029999999998)
            for i in range(2)]
    # Subtracting 2e-12 of device time gives exactly 131072.030000001098.
    for fields in (dict(routine_seconds=[duration] * 3), {}):
        for row in rows:
            row["evaluator_device_s"] = 1e-12
        record._check_arm_times(arms, dict(submissions=rows, **fields), Fraction(0))
        for row in rows:
            row["evaluator_device_s"] = 2e-12
        with pytest.raises(ValueError, match="submission timing"):
            record._check_arm_times(arms, dict(submissions=rows, **fields), Fraction(0))


@pytest.mark.parametrize("wall,ok", [(2**54, True), (2**54 - 1, False)])
def test_integer_routine_duration_survives_omission(eligible, design, wall, ok):
    duration = 2**54 - 1
    rate = duration / 16
    rows = [dict(label=f"routine_{i}", wall_s=wall, request_overhead_s=.1) for i in range(2)]
    routine = dict(s_0=rate, gamma_star=1 / rate, request_overhead_s=.1, submissions=rows,
                   routine_seconds=[duration] * 3)
    assert _reimport_and_select(eligible, design, L4=routine) is ok
    del routine["routine_seconds"]
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("count", range(4))
def test_finite_routine_producer_limit(eligible, design, count):
    limit = sys.float_info.max / 16
    rows = [dict(label=f"routine_{i}", wall_s=sys.float_info.max) for i in range(count)]
    for rate in (sys.float_info.max, nextafter(limit, float("inf"))):
        routine = dict(s_0=rate, gamma_star=1 / rate, submissions=rows)
        assert not _reimport_and_select(eligible, design, L4=routine)
    if count < 2:
        routine = dict(s_0=limit, gamma_star=1 / limit, submissions=rows)
        assert _reimport_and_select(eligible, design, L4=routine)


def test_subnormal_routine_rate_has_strict_zero_bound(arm_timing_inputs):
    record, arms = arm_timing_inputs
    record = replace(record, s_0=1e-320)
    rows = [dict(label=f"routine_{i}", wall_s=nextafter(0., 1.), request_overhead_s=0.) for i in range(2)]
    record._check_arm_times(arms, dict(submissions=rows), Fraction(0))
    for row in rows:
        row["request_overhead_s"] = row["wall_s"]
    with pytest.raises(ValueError, match="submission timing"):
        record._check_arm_times(arms, dict(submissions=rows), Fraction(0))


@pytest.mark.parametrize("durations", [
    None, [], (1.,), [1.], [1.] * 2, [1.] * 4, [16.] * 20, (1.,) * 3,
    [0] * 3, [-1] * 3, [True] * 3, ["1"] * 3, [float("inf")] * 3, [float("nan")] * 3,
])
def test_routine_slot_declaration_requires_positive_finite_list(arm_timing_inputs, durations):
    record, arms = arm_timing_inputs
    with pytest.raises(ValueError, match="routine"):
        record._check_arm_times(arms, dict(routine_seconds=durations), Fraction(0))


@pytest.mark.parametrize("workload,ok", [
    ([], False), (None, False), (((0, 1),) * 16, False), ([(0, 1)] * 15, False), ([(0, 1)] * 16, True),
    ([[0]] * 16, False), ([[0, "garbage"]] * 16, False), ([[0, 3]] * 16, False), ([[0, True]] * 16, False),
    ([(0, 1)] * 15 + [(False, 1)], False), ([(0, 1)] * 15 + [(0, 1.)], False),
])
def test_explicit_workload_sets_routine_time_per_delivery(eligible, design, declared_timings, workload, ok):
    declared_timings.update(workload=workload, routine_seconds=[.01, 16., 16.5])
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok


@pytest.mark.parametrize("workload", [False, True])
@pytest.mark.parametrize("s0,span,ok", [
    (1., 8., False), (1., 15., False), (1., 16., True), (.75, 16., False), (.75, 12., True),
    (1.000000000001, 16., True), (1.000000000002, 16., False),
    (.75, 12.000000000016, True), (.75, 12.000000000017, False),
    (.75, 11.999999999984, True), (.75, 11.999999999983, False),
])
def test_routine_rate_follows_median_with_or_without_workload(eligible, design, workload, s0, span, ok):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    # A 1e-12 per-delivery tolerance allows exactly 16e-12 on the middle trace.
    routine = dict(s_0=s0, gamma_star=1 / s0, routine_seconds=[17., 1., span])
    if workload:
        routine["workload"] = list(WORKLOAD)
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("workload", [False, True])
@pytest.mark.parametrize("span", [131072.0000000001, sys.float_info.max])
def test_exact_binary_routine_rate_and_lower_neighbor(eligible, design, workload, span):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    routine = dict(routine_seconds=[span] * 3)
    if workload:
        routine["workload"] = list(WORKLOAD)
    for rate, ok in ((span / 16, True), (nextafter(span / 16, 0.), False)):
        routine.update(s_0=rate, gamma_star=1 / rate)
        assert _reimport_and_select(eligible, design, L4=routine) is ok


def test_producer_workload_accepts_tuples_and_json_pairs(eligible, design):
    from hegel_machine.track_b.remote_pilot import WORKLOAD

    for workload in (list(WORKLOAD), json.loads(json.dumps(WORKLOAD))):
        assert _reimport_and_select(eligible, design, L4=dict(workload=workload))


@pytest.mark.parametrize("durations", [True, False])
@pytest.mark.parametrize("count", [1, 15, 16, 17])
def test_workload_count_is_independent_of_duration_ratio(eligible, design, count, durations):
    routine = _paired_timings(False, .1)
    routine["workload"] = [(0, 1)] * count
    if durations:
        routine["routine_seconds"] = [float(count)] * 3
    assert _reimport_and_select(eligible, design, L4=routine) is (count == 16)


@pytest.mark.parametrize("seconds,ok", [(1., True), (3., True), (6., True), (.001, False), (2., False)])
def test_selected_washout_without_carryover_history(eligible, design, seconds, ok):
    routine = _paired_timings(False, .1)
    routine.update(washout_s=seconds, untested_washouts_s=[t for t in (1, 3, 6) if t > seconds])
    for row in routine["submissions"]:
        if row["label"].startswith("paired_setup_"):
            row["wall_s"] = seconds + .25
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("label,minimum", [
    ("routine_0", 16.07), ("reset_3_hot", 3.07), ("paired_setup_1", 3.07),
    ("paired_restore_1", .07), ("paired_K1_0", .07),
])
def test_acquisition_needs_time_beyond_span_device_and_request(eligible, design, declared_timings, label, minimum):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    declared_timings["evaluator_timing"]["device_s"] = .01
    row = next(r for r in declared_timings["submissions"] if r["label"] == label)
    row.update(wall_s=minimum, evaluator_device_s=.01)
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    row["wall_s"] += .000001
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)


@pytest.mark.parametrize("label,wall,ok", [
    ("reset_1_hot", 1.061, True), ("reset_3_hot", .2, False), ("reset_3_hot", 3.06, False),
    ("reset_6_hot", 7., False), ("reset_03_hot", 4., False), ("reset_3_pad", 4., False),
])
def test_reset_without_history_still_obeys_wait_and_untested_list(eligible, design, label, wall, ok):
    row = dict(label=label, wall_s=wall, request_overhead_s=.06)
    assert _reimport_and_select(eligible, design, L4=dict(submissions=[row])) is ok


@pytest.mark.parametrize("history", [
    None, [], {1: []}, {1: {}, "1": {}}, {6: {}}, {"6": {}}, {"6.0": {}}, {"bad": {}}, {"NaN": {}},
])
def test_reset_slot_declaration_requires_distinct_tested_durations(arm_timing_inputs, history):
    record, arms = arm_timing_inputs
    with pytest.raises(ValueError, match="carryover"):
        record._check_arm_times(arms, dict(carryover=history), Fraction(0))


@pytest.mark.parametrize("key", [True, 1., 3., "01", "1.0", "1.5", "0", "-1", "2", "4", "5", "6", "１"])
def test_carryover_requires_canonical_candidate_keys(arm_timing_inputs, key):
    record, arms = arm_timing_inputs
    history = _carryover(int)
    history[1]["hot"] = .01
    history[key] = history.pop(3 if key == 3 else 1)
    with pytest.raises(ValueError, match="carryover"):
        record._check_arm_times(arms, dict(carryover=history), Fraction(0))


@pytest.mark.parametrize("change", ["duplicate", "late", "padding", "missing", "early_pass", "no_selection"])
def test_carryover_accepts_only_complete_challenges_through_first_pass(arm_timing_inputs, change):
    record, arms = arm_timing_inputs
    history = _carryover(int)
    history[1]["hot"] = -.01
    record._check_arm_times(arms, dict(carryover=history), Fraction(0))
    if change == "duplicate":
        history["1"] = history[1]
    elif change == "late":
        record = replace(record, untested_washouts_s=())
        history[6] = history[1]
    elif change == "padding":
        history[1].update({f"pad_{i}": 0. for i in range(4)})
    elif change == "missing":
        del history[1]["probe_1"]
    elif change == "early_pass":
        history[1]["hot"] = -.009999
    else:
        del history[3]
    with pytest.raises(ValueError, match="carryover"):
        record._check_arm_times(arms, dict(carryover=history), Fraction(0))


@pytest.mark.parametrize("bad", [None, "bad", False, float("inf"), float("nan")])
def test_earlier_carryover_requires_finite_biases(arm_timing_inputs, bad):
    record, arms = arm_timing_inputs
    history = _carryover()
    history["1"].update(hot=.02, probe_1=bad)
    with pytest.raises(ValueError, match="carryover"):
        record._check_arm_times(arms, dict(carryover=history), Fraction(0))


def test_reset_duration_keys_must_be_candidates_even_for_large_integers(arm_timing_inputs):
    record, arms = arm_timing_inputs
    history = _carryover()
    history["1"]["hot"] = .01
    for seconds in (2**53, 2**53 + 1):
        with pytest.raises(ValueError, match="carryover duration"):
            record._check_arm_times(arms, dict(carryover=history | {str(seconds): history["1"]}), Fraction(0))


def test_service_slot_count_must_match_public_batches(arm_timing_inputs):
    record, arms = arm_timing_inputs
    arms[1]["public_batches"].pop()
    with pytest.raises(ValueError, match="batch count"):
        record._check_arm_times(arms, {}, Fraction(0))


@pytest.mark.parametrize("changes", [
    dict(request_overhead_s=-.01), dict(request_overhead_s=4.01), dict(wall_s=0.),
    dict(evaluator_compute_s=-.01), dict(evaluator_device_s=-.01), dict(evaluator_device_s=.01),
])
def test_routine_submissions_obey_the_same_timing_limits(eligible, design, changes):
    routine = _paired_timings(False, .1)
    routine["submissions"].insert(0, dict(label="routine_0", wall_s=4., request_overhead_s=.06) | changes)
    assert not _reimport_and_select(eligible, design, L4=routine)


def test_nonpaired_vis_device_time_counts_toward_total_and_request_wall(eligible, design):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    routine = _paired_timings(False, .1)
    routine["evaluator_timing"]["device_s"] = 1.2
    routine["submissions"][1]["evaluator_device_s"] = .1
    record = dict(label="routine_0", wall_s=1.160001, request_overhead_s=.06, evaluator_device_s=1.1)
    routine["submissions"].insert(0, record)
    assert _reimport_and_select(eligible, design, L2=reference, L4=routine)
    for wall in (1.16, 1.15):
        record["wall_s"] = wall
        assert not _reimport_and_select(eligible, design, L2=reference, L4=routine)
    record.update(wall_s=4., evaluator_device_s=1.11)
    assert not _reimport_and_select(eligible, design, L2=reference, L4=routine)


@pytest.mark.parametrize("omission,total,ok", [
    (None, .100000000001, True), (None, .100000000002, False), (None, 100., False),
    ("field", .15, True), ("row", .15, True), ("row", .099999999998, False),
])
def test_compute_total_is_exact_only_with_complete_evidence(eligible, design, declared_timings, omission, total, ok):
    rows = declared_timings["submissions"]
    if omission == "field":
        del rows[0]["evaluator_compute_s"]
    elif omission == "row":
        del rows[4]
    declared_timings["evaluator_timing"]["compute_s"] = total
    assert _reimport_and_select(eligible, design, L4=declared_timings) is ok


@pytest.mark.parametrize("cost,ok", [(0., False), (.01, False), (.0375, True), (.05, True)])
def test_vis_per_delivery_bounds_observed_device_even_without_total(eligible, design, cost, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    row = dict(label="paired_K12_0", wall_s=2., request_overhead_s=.06, evaluator_device_s=.9)
    routine = dict(evaluator_timing={}, evaluator_overhead_s_per_delivery=cost, submissions=[row])
    assert _reimport_and_select(eligible, design, L2=reference, L4=routine) is ok


@pytest.mark.parametrize("total,ok", [
    (None, True), (2.8899999999999997, True), (2.89, True), (2.88, False), (3., False),
])
def test_vis_device_total_accepts_producer_sum(eligible, design, declared_timings, total, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    rows = declared_timings["submissions"]
    for row in rows:
        if row["label"].startswith("paired_K1_"):
            row["evaluator_device_s"] = .12
        elif row["label"] == "paired_K12_0":
            row["evaluator_device_s"] = 1.45
    if total is None:
        total = sum(row["evaluator_device_s"] for row in rows)
    declared_timings["evaluator_timing"]["device_s"] = total
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


@pytest.mark.parametrize("total,ok", [(None, True), (3.000000000002, True), (3.0000000000025, False)])
def test_vis_device_totals_require_a_common_sum(eligible, design, declared_timings, total, ok):
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    declared_timings["evaluator_overhead_s_per_delivery"] = .125
    timing = declared_timings["evaluator_timing"]
    del timing["device_s"]
    if total is not None:
        timing["device_s"] = total
    assert not _reimport_and_select(eligible, design, L2=reference, L4=declared_timings)
    # With ample room the two rounding intervals still have to intersect.
    for row in declared_timings["submissions"][:4]:
        del row["evaluator_device_s"]
    assert _reimport_and_select(eligible, design, L2=reference, L4=declared_timings) is ok


def test_reset_compute_counts_toward_total_but_precedes_paired_clock(eligible, design):
    routine = _paired_timings(False, .1)
    submissions = routine["submissions"]
    # Leave .01 s in each arm after paired evaluation.
    submissions[13]["wall_s"] = 3.24
    submissions[-1]["wall_s"] = 3.74
    submissions.insert(0, dict(label="reset_3_hot", wall_s=4., request_overhead_s=.06, evaluator_compute_s=.05))
    assert not _reimport_and_select(eligible, design, L4=routine)
    routine["evaluator_timing"]["compute_s"] = .15
    assert _reimport_and_select(eligible, design, L4=routine)
    del submissions[0]
    assert _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("median,wall,compute", [(.06, .02, 3.3), (.25, .02, 1.95), (.25, .16, 1.95)])
def test_missing_variable_request_can_be_shorter_than_the_median(eligible, design, median, wall, compute):
    routine = _paired_timings(False, compute)
    submissions = routine["submissions"]
    if median == .25:
        routine["request_overhead_s"] = median
        # Leave time for the setup exposure without changing either arm total.
        for record in submissions:
            record.update(wall_s=max(.3, record["wall_s"]), request_overhead_s=median)
            if record["label"].startswith("paired_setup_"):
                record["wall_s"] = 3.26
            elif record["label"].startswith("paired_restore_"):
                record["wall_s"] = .29
    submissions[2].update(wall_s=wall, request_overhead_s=.01)
    assert _reimport_and_select(eligible, design, L4=routine)
    del submissions[2]
    assert _reimport_and_select(eligible, design, L4=routine)


@pytest.mark.parametrize("setup,compute,ok", [
    (None, 11.219999, True), (None, 11.22, True), (8.2, .079999, True), (8.2, .08, False),
])
def test_post_request_compute_leaves_time_for_unrecorded_operations(eligible, design, setup, compute, ok):
    routine = dict(request_overhead_s=.06, evaluator_timing=dict(device_s=0., compute_s=compute))
    # An aggregate alone can include earlier resets. A recorded paired
    # computation must leave room for every unrecorded operation in its arm.
    if setup is not None:
        routine["submissions"] = [dict(label="paired_setup_1", wall_s=setup, evaluator_compute_s=compute)]
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("device,overhead,ok", [
    (.13999999999999999, True, True), (.14, True, False), (.14000000000000004, True, False),
    (.13999999999999999, False, True), (.14, False, False), (.2, False, False),
    (.20000000000000004, False, False), (-.01, False, False),
])
def test_partial_vis_submission_fits_wall_with_supplied_overhead(eligible, design, device, overhead, ok):
    submission = dict(label="paired_K1_0", wall_s=.2, evaluator_device_s=device)
    if overhead:
        submission["request_overhead_s"] = .06
    routine = dict(request_overhead_s=.06, submissions=[submission], evaluator_timing=dict(device_s=1.2))
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    assert _reimport_and_select(eligible, design, L2=reference, L4=routine) is ok


@pytest.mark.parametrize("device,compute,ok", [
    (.6, .1, True), (.61, .1, False), (.6, .1000000000005, True), (.6, .100000000002, False),
])
def test_evaluator_totals_cover_paired_submissions_across_arms(eligible, design, device, compute, ok):
    submissions = [dict(label="paired_setup_1", wall_s=4., evaluator_device_s=.6, evaluator_compute_s=.1),
                   dict(label="paired_K12_0", wall_s=1., evaluator_device_s=device, evaluator_compute_s=compute)]
    routine = dict(submissions=submissions, evaluator_timing=dict(device_s=1.2, compute_s=.2))
    reference = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    assert _reimport_and_select(eligible, design, L2=reference, L4=routine) is ok


@pytest.mark.parametrize("setup,overhead,services,ok", [
    (8.99, .06, [], False), (9., 0., [], False), (8.28, .06, [], False), (8.279999, .06, [], True),
    (7.84, .06, [.5], False), (7.839999, .06, [.5], True), (3.5, .06, [.1] * 13, False),
])
def test_measured_arm_submissions_must_leave_time_for_missing_operations(eligible, design, setup, overhead,
                                                                        services, ok):
    submissions = [dict(label="paired_setup_1", wall_s=setup)]
    submissions.extend(dict(label=f"paired_K1_{i}", wall_s=t) for i, t in enumerate(services))
    routine = dict(request_overhead_s=overhead, submissions=submissions)
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("label,wall", [("paired_setup_1", 3.5), ("paired_restore_12", .1), ("paired_K1_0", .2)])
def test_duplicate_arm_submissions_rejected(eligible, design, label, wall):
    assert not _reimport_and_select(eligible, design, L4=dict(submissions=[dict(label=label, wall_s=wall)] * 2))


@pytest.mark.parametrize("setup,complete,ok", [
    (7.68, False, False), (7.679999, False, True), (5.6, True, True), (5.600001, True, False),
])
def test_recorded_batches_include_vis_evaluation(eligible, design, setup, complete, ok):
    submissions = [dict(label="paired_setup_1", wall_s=setup)]
    if complete:
        submissions.extend(dict(label=f"paired_K1_{i}", wall_s=.2) for i in range(12))
        submissions.append(dict(label="paired_restore_1", wall_s=1.))
    l2 = dict(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
    l4 = dict(request_overhead_s=.06, evaluator_timing=dict(device_s=1.2), submissions=submissions)
    assert _reimport_and_select(eligible, design, L2=l2, L4=l4) is ok


@pytest.mark.parametrize("label,wall,overhead,ok", [
    ("paired_setup_1", .1, 0., False), ("paired_setup_12", 3., 0., False),
    ("paired_setup_1", 3.000001, 0., True), ("paired_K1_0", 0., 0., False),
    ("paired_K12_0", .06, .06, False), ("paired_K1_11", .060001, .06, True),
    ("paired_restore_12", 0., 0., False), ("paired_restore_1", .000001, 0., True),
])
def test_turn20_individual_submission_exceeds_mandatory_time(eligible, design, label, wall, overhead, ok):
    routine = dict(request_overhead_s=overhead, submissions=[dict(label=label, wall_s=wall)])
    assert _reimport_and_select(eligible, design, L4=routine) is ok


@pytest.mark.parametrize("recipe,ok", [
    (dict(authorized_illumination="B255", live_authorized=True, historical_dc_rgb_v1_candidate="G255",
          parent_recipe={"illumination": "G255"}, parent_illumination="G255", historical_parent="G255",
          candidate={"illumination": "B255", "recipes": ["G255", "B255", "C255"]}), True),
    (dict(authorized_illumination="G255", historical_dc_rgb_v1_candidate="G255"), False),
    (dict(illumination="G255"), False),
    (dict(active_illumination="G255"), False),
    (dict(candidate={"illumination": "G255"}), False),
    (dict(candidate={"authorized_illumination": "G255"}), False),
    (dict(live_authorized=False), False), (dict(live_authorized=1), False), (None, False),
    (dict(parent_illumination="G255", parent_certificate={"scope": "B255", "parent": "G255"},
          scope_certificate={"authorized_illumination": "B255", "parent_illumination": "G255"}), True),
    (dict(parent_illumination="G255", parent_certificate={"scope": "B255", "parent": "C255"}), False),
    (dict(historical_dc_rgb_v1_candidate="G255", scope_certificate={"scope": "B255", "parent": "G255"}), True),
    (dict(scope_certificate={"scope": "B255", "parent_certificate": {"scope": "G255", "parent": "G255"}}), False),
    (dict(parent_recipe={"illumination": "G255"},
          scope_certificate={"scope": {"illumination": "B255", "parent_illumination": "C255"}}), False),
    (dict(scope_certificate={"illumination": "B255", "parent": {}}), False),
    (dict(scope_certificate={"scope": "B255", "parent": "unknown"}), False),
    (dict(parent_illumination="G255", scope_certificate={"scope": {"illumination": "B255",
                                                                     "parent": "C255"}}), False),
    (dict(scope_certificate={"scope": {"illumination": "G255"}}), False),
    (dict(parent_certificate={"authorized_illumination": "G255"}), False),
    (dict(parent_certificate="G255"), False), (dict(scope_certificate={}), False),
])
def test_turn20_active_recipe_scope_distinct_from_historical_parent(eligible, design, recipe, ok):
    contract = dict(authorized_illumination="B255", recipe_promotion_contract=recipe)
    assert _reimport_and_select(eligible, design, operating_contract=contract) is ok


@pytest.mark.parametrize("wrapper", [tuple, list])
def test_recipe_certificate_sequence_preserves_active_scope(eligible, design, wrapper):
    child = dict(scope="B255", parent="G255")
    cert = dict(scope="B255", parent="G255", children=wrapper([{"parent_certificate": child}]))
    contract = dict(recipe_promotion_contract=dict(scope_certificate=cert))
    assert _reimport_and_select(eligible, design, operating_contract=contract)
    child["scope"] = "G255"
    assert not _reimport_and_select(eligible, design, operating_contract=contract)


def test_turn20_nested_certificate_traversal_handles_shared_and_cyclic_claims():
    cert = {"scope": "B255", "parent": "G255"}
    contract = {"recipe_promotion_contract": {"scope_certificate": cert, "historical_dc_rgb_v1_candidate": "G255"}}
    cert["parent_certificate"] = cert
    claim = {"scope": "B255", "parent": "G255"}
    cert["evidence"] = [claim, claim]
    claim["scope_certificate"] = cert
    plan._check_recipe_scope(contract)
    claim["parent_certificate"] = {"scope": "G255"}
    with pytest.raises(ValueError, match="illumination"):
        plan._check_recipe_scope(contract)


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


def test_turn20_perfect_raw_endpoints_allow_incomplete_calendars(eligible, design):
    perfect = ps.binomial_summary(1000, 1000)
    evidence = _evidence(eligible, design, completion_rate=.9, negative_K1=perfect,
                         positive_K12=perfect, conditional_full_data_power=perfect)
    assert _accepts(eligible, evidence, design)
    for group in evidence.values():
        del group[str(design.n)]["conditional_full_data_power"]
    assert _accepts(eligible, evidence, design)


@pytest.mark.parametrize("event,lo,hi", [("implicit", 870, 940), ("explicit", 880, 920), ("full", 910, 940)])
@pytest.mark.parametrize("upper,offset", [(upper, delta) for upper in (False, True) for delta in (-1, 0, 1)])
def test_turn20_raw_intersection_with_960_completions(eligible, design, event, lo, hi, upper, offset):
    value = (hi if upper else lo) + offset
    joint = ps.binomial_summary(905 if event == "full" else value, 1000)
    evidence = _evidence(eligible, design, completed_trials=960, power=joint, admission_adjusted_power=joint,
                         negative_K1=ps.binomial_summary(940, 1000), positive_K12=ps.binomial_summary(970, 1000),
                         conditional_full_data_power=ps.binomial_summary(value if event == "full" else 920, 1000))
    if event == "implicit":
        for group in evidence.values():
            del group[str(design.n)]["conditional_full_data_power"]
    assert _accepts(eligible, evidence, design) is (lo <= value <= hi)


@pytest.mark.parametrize("changes", [
    dict(missing=None), dict(missing={"unknown": 0}), dict(missing={"completed_paths": 0}),
    dict(missing={"reserve": False}), dict(missing={"risk_model": None}),
    dict(missing={"overhead_s_per_request": float("nan")}),
    dict(missing={"initial_slot_losses": False}), dict(missing={"incomplete_sessions": -1}),
    dict(missing={"completed_paths": 96000.}), dict(missing={"automatic_retries": 1}),
    dict(missing={"retained_effect_sum": [0]}), dict(missing={"retained_effect_sum": (0, 0)}),
    dict(missing={"retained_effect_sum": [False, 0]}), dict(missing={"retained_effect_sum": [0, float("inf")]}),
    dict(missing={"matched_units_on_incomplete_calendars": 0, "retained_effect_sum": [0., .1]}),
    dict(missing={"reserve_slot_losses": 2, "reserve_slots_used": 1}),
    dict(missing={"reserve_slots_used": 3, "reserve_slot_losses": 1, "completed_replacements": 1}),
    dict(missing={"extra_booking_count_p95": 1, "reserve_slots_used": 1001}),
    dict(missing={"whole_slot_losses": 1, "initial_slot_losses": 2}),
    dict(missing={"whole_slot_losses": 4, "initial_slot_losses": 2, "reserve_slot_losses": 1}),
    dict(accounting=None), dict(accounting={"unknown": 0}), dict(accounting={"mean_requests": False}),
    dict(accounting={"mean_device_s": -1}), dict(accounting={"mean_diagnostic_s": float("nan")}),
    dict(accounting={"fraction_bookings_over_cap": 1.}), dict(accounting={"fraction_watchdog_margin_failed": .1}),
    dict(resampling_unit="row"), dict(independent_clusters=1), dict(independent_clusters=True),
])
def test_turn20_auxiliary_contradictions_fail_even_without_design(eligible, design, changes):
    evidence = _evidence(eligible, design)
    row = evidence["exogenous_5pct_failure"][str(design.n)]
    row.update(changes)
    assert not _accepts(eligible, evidence, design)
    assert not plan.validate_gate_statistics(row, design=design)
    for key in ("estimand", "N_cross", "design_contract"):
        del row[key]
    assert not plan.validate_gate_statistics(row)


def test_turn20_one_incomplete_calendar_path_and_reserve_bounds(eligible, design):
    evidence = _evidence(eligible, design, completed_trials=999)
    row = evidence["exogenous_5pct_failure"][str(design.n)]
    paths = 1 if design.adaptive else 2 * design.pairs_per_booking
    retained = design.n - design.pairs_per_booking
    base = 999 * 96
    capacity = 9 if design.adaptive else 3
    row["missing"] = dict(initial_slot_losses=3, completed_replacements=2, reserve_slots_used=capacity,
                          reserve_slot_losses=capacity - 2, whole_slot_losses=capacity + 1, reserve_exhausted_trials=1,
                          incomplete_sessions=0, completed_paths=96000 - paths,
                          matched_units_on_incomplete_calendars=retained, retained_effect_sum=[.1, -.2])
    assert _accepts(eligible, evidence, design)
    invalid = [
        dict(completed_paths=base - 1), dict(completed_paths=96000),
        dict(matched_units_on_incomplete_calendars=design.n),
        dict(completed_paths=base + 1, matched_units_on_incomplete_calendars=1),
        dict(incomplete_sessions=design.bookings + 1),
        dict(incomplete_sessions=0, completed_paths_before_interruption=1),
        dict(incomplete_sessions=1, completed_paths_before_interruption=paths),
        dict(completed_paths=base, completed_paths_before_interruption=1),
        dict(reserve_exhausted_trials=2), dict(reserve_exhausted_trials=0, incomplete_sessions=0),
        dict(incomplete_sessions=0, initial_slot_losses=1, completed_paths=base),
        dict(incomplete_sessions=0, initial_slot_losses=1, completed_paths=96000 - paths,
             reserve_slots_used=1, reserve_slot_losses=0),
        dict(incomplete_sessions=0, initial_slot_losses=0, completed_paths=base),
        dict(incomplete_sessions=0, initial_slot_losses=design.bookings + 1, completed_paths=base),
    ]
    if not design.adaptive:
        invalid.append(dict(incomplete_sessions=0, completed_paths=base + 2, matched_units_on_incomplete_calendars=0))
    for missing in invalid:
        row["missing"] = missing
        assert not _accepts(eligible, evidence, design), missing


@pytest.mark.parametrize("field", ["fraction_bookings_over_cap", "fraction_watchdog_margin_failed"])
def test_turn20_booking_failure_counts_and_union(eligible, design, field):
    evidence = _evidence(eligible, design, admitted_calendars=998)
    row = evidence["exogenous_5pct_failure"][str(design.n)]
    accounting = row["accounting"] = dict(fraction_bookings_over_cap=0., fraction_watchdog_margin_failed=0.)
    for count, valid in [(1, False), (2, True), (2.5, False), (2 * design.bookings, True),
                         (2 * design.bookings + 1, False)]:
        accounting[field] = count / (1000 * design.bookings)
        assert _accepts(eligible, evidence, design) is valid
    row.update(admitted_calendars=0, admission_adjusted_power=ps.binomial_summary(0, 1000))
    accounting[field] = 1.
    assert _accepts(eligible, evidence, design)
    accounting[field] = 1.1
    assert not _accepts(eligible, evidence, design)


def test_turn20_real_whole_slot_losses_contradict_synthetic_power(eligible):
    import numpy as np
    from hegel_machine.track_b import p1_study as study

    design = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    stress = "exogenous_5pct_failure"
    completed, missing = study._availability(design, stress, np.random.default_rng([20261220, 4, 3]),
                                             np.zeros((1000, 48, 2)))
    assert (missing["completed_paths"], missing["matched_units_on_incomplete_calendars"], completed.sum()) == (
        78048, 35232, 79)
    evidence = _evidence(eligible, design)
    assert _accepts(eligible, evidence, design)
    evidence[stress]["48"]["missing"] = missing
    assert not _accepts(eligible, evidence, design)


def test_turn20_standalone_funding_reprices_supplied_contract(eligible):
    design = plan.P1Design(plan.LOCKED, 4, 4, prefix_decision_required=False, risk_model=plan.PAIR_RISK,
                           overhead_s_per_request=6., device_assumption="compact_allowance", extra_wait_s_per_path=1)
    price = plan.packing_cost(4, risk_model=plan.PAIR_RISK, overhead_s_per_request=6.,
                              device_assumption="compact_allowance", requests_per_pair=4, extra_wait_s_per_path=1)
    row = _evidence(eligible, design, missing=price)["nominal"]["48"]
    assert plan.validate_gate_statistics(row, design=design)
    assert plan.validate_gate_statistics(row)
    price["extra_booking_count_p95"] -= 1
    assert not plan.validate_gate_statistics(row, design=design)
    assert not plan.validate_gate_statistics(row)


STUDY_LAYOUTS = (DESIGN, *(plan.P1Design(plan.LOCKED, m, risk_model=risk)
                           for risk in (plan.SESSION_RISK, plan.PAIR_RISK) for m in plan.PACKING))


@pytest.mark.parametrize("layout", STUDY_LAYOUTS)
def test_turn20_genuine_comparison_auxiliary_evidence(engineering, layout):
    from hegel_machine.track_b import p1_study as study

    n = 128
    result = study.run_comparison(engineering, layout, seed=20261220, replicates=n, draws=20, pool_blocks=24)
    fitted = replace(layout, safeguards=result["guard"])
    assert result["design_contract"] == fitted.contract
    assert set(result["stresses"]) == set(study.STRESSES)
    # The exploratory size flag uses a point estimate. Check the actual calendar
    # evidence independently of the production confidence-bound decision.
    for stress, row in result["stresses"].items():
        completed = round(n * row["completion_rate"])
        admitted = round(n * row["full_calendar_fits_fraction"])
        assert plan._auxiliary_matches(row, fitted, stress, n, completed, admitted), stress


@pytest.mark.parametrize("layout", STUDY_LAYOUTS)
def test_turn20_study_summaries_all_stresses_and_funded_reserves(layout):
    import numpy as np
    from hegel_machine.track_b import p1_study as study

    assert plan._days(layout) == study._days(layout)
    n = 128
    effects = np.broadcast_to([-.125, .25], (n, layout.n, 2))
    units = layout.n if layout.adaptive else layout.bookings
    wall = np.zeros((n, layout.bookings))
    watchdog = np.zeros_like(wall)
    # Overlapping booking failures in two trials and a separate watchdog failure.
    wall[:2, :3] = 10000.
    watchdog[1:3, :2] = 54.
    samples = study.TrialSet(effects, np.resize([0, 1, 2, 2], layout.n), (np.arange(units),),
                             wall, watchdog, *(np.zeros_like(wall) for _ in range(4)), {})
    for stress in study.STRESSES:
        row = study._summarize(layout, samples, stress, 20, np.random.default_rng(93))
        row.update(design_version=layout.design_version, batch_sizes=[1, 12], replicates=n)
        assert plan.validate_gate_statistics(row, design=layout, stress=stress), stress
        assert plan.validate_gate_statistics(row), stress
        if stress in study.FUNDED_LAWS:
            del row["missing"]["completed_replacements"]
            assert plan.validate_gate_statistics(row, design=layout), stress
            assert plan.validate_gate_statistics(row), stress
        wrong = "day" if row["resampling_unit"] != "day" else "whole_booking"
        assert not plan.validate_gate_statistics(dict(row, resampling_unit=wrong), design=layout)
        assert not plan.validate_gate_statistics(dict(row, independent_clusters=row["independent_clusters"] + 1),
                                                 design=layout)


def _check_calendar_evidence(eligible, layout, missing, valid, completed=999):
    evidence = _evidence(eligible, layout, completed_trials=completed)
    row = evidence["exogenous_5pct_failure"][str(layout.n)]
    row["missing"] = missing
    assert plan.validate_gate_statistics(row) is valid
    assert plan.validate_gate_statistics(row, design=layout) is valid
    assert _accepts(eligible, evidence, layout) is valid


@pytest.mark.parametrize("used", [6, 7, 6000, 6001])
@pytest.mark.parametrize("include_price", [False, True])
def test_only_affected_trials_can_use_reserve_slots(eligible, used, include_price):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    missing = dict(initial_slot_losses=1, reserve_slots_used=used)
    if include_price:
        missing["extra_booking_count_p95"] = 6
    _check_calendar_evidence(eligible, layout, missing, used == 6, completed=1000)
    missing.update(whole_slot_losses=used, reserve_slot_losses=used - 1, completed_replacements=1,
                   reserve_exhausted_trials=0, completed_paths=96000, incomplete_sessions=0)
    _check_calendar_evidence(eligible, layout, missing, used == 6, completed=1000)
    del missing["reserve_slots_used"]
    _check_calendar_evidence(eligible, layout, missing, used == 6, completed=1000)


@pytest.mark.parametrize("layout,used,valid", [
    (DESIGN, 3, False), (DESIGN, 8, False), (DESIGN, 9, True),
    (plan.P1Design(plan.LOCKED, 2), 2, False), (plan.P1Design(plan.LOCKED, 2), 3, True),
])
def test_exhausted_trial_must_consume_all_its_reserve(eligible, layout, used, valid):
    missing = dict(initial_slot_losses=3, reserve_exhausted_trials=1, completed_replacements=2,
                   reserve_slot_losses=used - 2, reserve_slots_used=used, whole_slot_losses=used + 1)
    _check_calendar_evidence(eligible, layout, missing, valid)


@pytest.mark.parametrize("layout,counts,valid", [
    (plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK), dict(completed_paths=95904), False),
    (plan.P1Design(plan.LOCKED, 4), dict(completed_paths=95905), False),
    (plan.P1Design(plan.LOCKED, 4), dict(completed_paths=95906), True),
    (plan.P1Design(plan.LOCKED, 2), dict(incomplete_sessions=24, completed_paths_before_interruption=1), False),
    (plan.P1Design(plan.LOCKED, 2), dict(incomplete_sessions=24, completed_paths_before_interruption=2), True),
    (plan.P1Design(plan.LOCKED, 1), dict(incomplete_sessions=48), False),
    (DESIGN, dict(completed_paths=95907), False),
    (DESIGN, dict(completed_paths=95908), True),
    (DESIGN, dict(initial_slot_losses=93, incomplete_sessions=0), False),
    (DESIGN, dict(initial_slot_losses=92, incomplete_sessions=0), True),
])
def test_omitted_matched_count_cannot_hide_effects_without_complete_units(eligible, layout, counts, valid):
    _check_calendar_evidence(eligible, layout, dict(counts, retained_effect_sum=[0., 0.]), True)
    _check_calendar_evidence(eligible, layout, dict(counts, retained_effect_sum=[.1, -.1]), valid)


@pytest.mark.parametrize("layout,cap", [
    (plan.P1Design(plan.LOCKED, 2), 3528),
    (DESIGN, 24 * (126 + 131 + 77 + 81)),
    (replace(DESIGN, overhead_s_per_request=6.), 24 * (150 + 156 + 84 + 90)),
])
def test_fully_admitted_calendar_cannot_exceed_frozen_cap(eligible, layout, cap):
    evidence = _evidence(eligible, layout)
    row = evidence["exogenous_5pct_failure"][str(layout.n)]
    for duration, valid in ((cap, True), (cap + 1e-9, False), (cap + 1, False)):
        row["accounting"] = dict(fraction_bookings_over_cap=0., fraction_watchdog_margin_failed=0.,
                                 p95_synthetic_full_calendar_s=duration)
        assert plan.validate_gate_statistics(row) is valid
        assert plan.validate_gate_statistics(row, design=layout) is valid
        assert _accepts(eligible, evidence, layout) is valid


@pytest.mark.parametrize("missing", [
    dict(initial_slot_losses=2244, completed_replacements=0),
    dict(initial_slot_losses=2244, whole_slot_losses=2244, incomplete_sessions=0, completed_replacements=0,
         reserve_slots_used=0, reserve_slot_losses=0),
    dict(initial_slot_losses=2244, reserve_slots_used=0),
    dict(initial_slot_losses=2244, reserve_slots_used=2243),
    dict(whole_slot_losses=2245, reserve_slots_used=2244),
    dict(whole_slot_losses=3, reserve_slot_losses=1, completed_replacements=1),
    dict(whole_slot_losses=1, completed_replacements=2),
    dict(reserve_slots_used=1, reserve_slot_losses=1),
    dict(reserve_slots_used=1, completed_replacements=0),
    dict(completed_replacements=12001),
    dict(initial_slot_losses=0, reserve_slots_used=1, reserve_slot_losses=1),
    dict(whole_slot_losses=1, reserve_slots_used=1, completed_replacements=0),
    dict(initial_slot_losses=2, whole_slot_losses=3, reserve_slots_used=2, completed_replacements=2),
    dict(initial_slot_losses=2, whole_slot_losses=3, reserve_slots_used=0),
    dict(reserve_slots_used=1, completed_replacements=2),
])
def test_unrecovered_losses_reject_impossible_full_completion_without_paths(eligible, missing):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    _check_calendar_evidence(eligible, layout, missing, False, completed=1000)


@pytest.mark.parametrize("missing,valid", [
    (dict(initial_slot_losses=2, whole_slot_losses=3, reserve_slots_used=2), True),
    (dict(initial_slot_losses=2, whole_slot_losses=3, completed_replacements=1), True),
    (dict(whole_slot_losses=3, reserve_slots_used=2, reserve_slot_losses=1), True),
    (dict(initial_slot_losses=1, reserve_slots_used=0, reserve_exhausted_trials=0), False),
    (dict(initial_slot_losses=13, completed_replacements=0, reserve_exhausted_trials=1), False),
    (dict(initial_slot_losses=12, completed_replacements=0, reserve_exhausted_trials=1), True),
    (dict(initial_slot_losses=1, completed_replacements=0, reserve_exhausted_trials=2), False),
    (dict(initial_slot_losses=1, completed_replacements=0, incomplete_sessions=0), False),
    (dict(whole_slot_losses=3, reserve_slots_used=2, incomplete_sessions=1), True),
    (dict(whole_slot_losses=3, reserve_slots_used=2, incomplete_sessions=24), False),
    (dict(initial_slot_losses=0, reserve_exhausted_trials=1), False),
])
def test_missing_reserve_counters_resolve_transitively_across_two_incomplete_trials(eligible, missing, valid):
    _check_calendar_evidence(eligible, plan.P1Design(plan.LOCKED, 4), missing, valid, completed=998)


@pytest.mark.parametrize("missing", [
    dict(whole_slot_losses=1, completed_replacements=1, incomplete_sessions=0),
    dict(incomplete_sessions=0, matched_units_on_incomplete_calendars=45),
    dict(incomplete_sessions=1, completed_paths_before_interruption=2, matched_units_on_incomplete_calendars=46),
])
def test_locked_omitted_paths_cannot_hide_inconsistent_replacements_or_pair_counts(eligible, missing):
    _check_calendar_evidence(eligible, plan.P1Design(plan.LOCKED, 2), missing, False)


@pytest.mark.parametrize("broken,matched,valid", [
    (1, 0, False), (1, 23, True), (5, 18, False), (5, 19, True), (5, 22, True), (5, 23, False),
])
@pytest.mark.parametrize("with_paths", [False, True])
def test_adaptive_broken_bookings_bound_matched_blocks(eligible, broken, matched, valid, with_paths):
    missing = dict(whole_slot_losses=broken, matched_units_on_incomplete_calendars=matched)
    if with_paths:
        missing["completed_paths"] = 96000 - broken
    else:
        missing["incomplete_sessions"] = 0
    _check_calendar_evidence(eligible, DESIGN, missing, valid)


@pytest.mark.parametrize("initial,replaced,sessions,matched,valid", [
    (27, 3, 0, 0, True), (28, 4, 0, 1, True), (28, 4, 0, 0, False),
    (31, 8, 1, 0, False), (31, 8, 1, 1, True),
])
@pytest.mark.parametrize("explicit,with_paths", list(product((False, True), repeat=2)))
def test_adaptive_replacements_protect_the_first_blocks(eligible, initial, replaced, sessions, matched,
                                                       valid, explicit, with_paths):
    missing = dict(initial_slot_losses=initial, reserve_slots_used=9, completed_replacements=replaced,
                   incomplete_sessions=sessions, matched_units_on_incomplete_calendars=matched)
    if explicit:
        missing["reserve_exhausted_trials"] = 1
    if with_paths:
        missing["completed_paths"] = 95976
    _check_calendar_evidence(eligible, DESIGN, missing, valid)


@pytest.mark.parametrize("initial,replaced,exhausted,sessions,matched,valid", [
    # The sole interruption must occur on the calendar without a loss.
    (28, 4, 1, 1, 23, False), (28, 4, 1, 1, 24, True),
    # Recovering 17 bookings requires an 8+9 split, protecting four blocks.
    (62, 17, 2, 0, 3, False), (62, 17, 2, 0, 4, True),
    # After 9+9 replacements, 43 blocks can lose only 87+84 bookings.
    (190, 18, 2, 0, 5, False), (189, 18, 2, 0, 5, True), (190, 18, 2, 0, 4, True),
])
def test_adaptive_replacement_limits_per_calendar(eligible, initial, replaced, exhausted, sessions, matched, valid):
    missing = dict(initial_slot_losses=initial, reserve_slots_used=9 * exhausted, completed_replacements=replaced,
                   incomplete_sessions=sessions, matched_units_on_incomplete_calendars=matched)
    _check_calendar_evidence(eligible, DESIGN, missing, valid, completed=998)


def test_adaptive_fixed_order_matches_block_enumeration():
    # One exhausted calendar uses all nine reserves. Every possible set of
    # unresolved positions can be realized by putting the recovered losses
    # first. Interruptions may still strike those recovered positions.
    for replaced in range(10):
        reachable = {(0, 0, 0)}
        for start in range(0, 96, 4):
            available = sum(slot >= replaced for slot in range(start, start + 4))
            reachable = {(lost + a, interrupted + b, retained + (a == b == 0))
                         for lost, interrupted, retained in reachable
                         for a in range(available + 1)
                         for b in range(min(4 - a, 2 - interrupted) + 1)}
        for initial, sessions, matched in product(range(replaced + 1, 97), range(3), range(25)):
            valid = (initial - replaced, sessions, matched) in reachable
            missing = dict(initial_slot_losses=initial, reserve_slots_used=9, completed_replacements=replaced,
                           incomplete_sessions=sessions, matched_units_on_incomplete_calendars=matched)
            for row in (missing, dict(missing, reserve_exhausted_trials=1)):
                assert plan._missing_matches(row, DESIGN, 1000, 999, "exogenous_5pct_failure") is valid


@pytest.mark.parametrize("counters,valid", [
    (dict(incomplete_sessions=1, initial_slot_losses=1), False),
    (dict(incomplete_sessions=0, initial_slot_losses=1), True),
    (dict(incomplete_sessions=2), False),
    (dict(initial_slot_losses=2), False),
    (dict(completed_paths_before_interruption=1), False),
])
def test_adaptive_paths_identify_the_exact_number_of_broken_bookings(eligible, counters, valid):
    _check_calendar_evidence(eligible, DESIGN, dict(counters, completed_paths=95999), valid)


@pytest.mark.parametrize("paths,matched,valid", [
    (95999, 0, False), (95999, 46, False), (95996, 0, False), (95996, 46, True),
    (95992, 44, False), (None, 0, False), (None, 46, True),
])
def test_locked_interruption_at_the_first_path_keeps_only_full_bookings(eligible, paths, matched, valid):
    missing = dict(whole_slot_losses=0, incomplete_sessions=1, completed_paths_before_interruption=0,
                   matched_units_on_incomplete_calendars=matched)
    if paths is not None:
        missing["completed_paths"] = paths
    _check_calendar_evidence(eligible, plan.P1Design(plan.LOCKED, 2), missing, valid)


@pytest.mark.parametrize("before,lo,hi", [(None, 44, 46), (2, 44, 45), (3, 45, 45), (6, 46, 46)])
def test_locked_retained_pairs_allow_one_odd_path_per_interrupted_booking(before, lo, hi):
    layout = plan.P1Design(plan.LOCKED, 2)
    missing = dict(initial_slot_losses=0, incomplete_sessions=2)
    if before is not None:
        missing.update(completed_paths_before_interruption=before, completed_paths=95992 + before)
    for matched in range(lo - 1, hi + 2):
        missing["matched_units_on_incomplete_calendars"] = matched
        assert plan._missing_matches(missing, layout, 1000, 999) is (lo <= matched <= hi)


@pytest.mark.parametrize("matched,valid", [(40, False), (4, False), (5, True), (6, False)])
def test_locked_prefix_and_whole_losses_without_path_total(eligible, matched, valid):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    # One intact booking and one two-path prefix retain exactly five pairs.
    missing = dict(whole_slot_losses=10, incomplete_sessions=1, completed_paths_before_interruption=2,
                   matched_units_on_incomplete_calendars=matched)
    _check_calendar_evidence(eligible, layout, missing, valid)


def test_integer_projection_rounds_inward_and_keeps_only_tight_bounds():
    # 2x >= 1 and 2x <= 1 have no integer witness.
    assert plan._project_count([(-2, 0, -1), (2, 0, 1)]) == [(0, -1)]
    # Compare 6x >= y with 4x + y <= 9, alongside weaker bounds on y.
    assert plan._project_count([(-6, 1, 0), (4, 1, 9), (0, 1, 6), (0, 2, 15)]) == [(1, 5)]


def test_locked_whole_bookings_inferred_from_paths_without_complete_loss_counters():
    layout = plan.P1Design(plan.LOCKED, 2)
    missing = dict(completed_paths=95996, completed_paths_before_interruption=0)
    assert plan._missing_matches(missing, layout, 1000, 999)
    for changes in (dict(incomplete_sessions=2), dict(initial_slot_losses=2), dict(completed_paths=95997),
                    dict(matched_units_on_incomplete_calendars=0)):
        assert not plan._missing_matches(missing | changes, layout, 1000, 999)


def test_large_booking_denominator_preserves_integer_counts(eligible):
    layout = plan.P1Design(plan.LOCKED, 2)
    n, admitted = 1_000_000, 1000
    evidence = _evidence(eligible, layout, replicates=n, admitted_calendars=admitted,
                         admission_adjusted_power=ps.binomial_summary(admitted, n))
    row = evidence["nominal"]["48"]
    for fraction, valid in [(12000006 / 24000000, True), (12000006.5 / 24000000, False),
                            (.50000001, False), (.5000002500000041, False)]:
        row["accounting"] = dict(fraction_bookings_over_cap=fraction, fraction_watchdog_margin_failed=0.)
        assert plan.validate_gate_statistics(row) is valid
        assert plan.validate_gate_statistics(row, design=layout) is valid
        assert _accepts(eligible, evidence, layout) is valid
    total = plan.MAX_PRODUCTION_REPLICATES * layout.bookings
    for hits, valid in ((total // 2 + 3, True), (total // 2 + 3.5, False)):
        assert plan._accounting_matches({"fraction_watchdog_margin_failed": hits / total},
                                        layout, plan.MAX_PRODUCTION_REPLICATES, 0) is valid


def _check_turn21_statistics(eligible, layout, valid, **changes):
    evidence = _evidence(eligible, layout)
    row = evidence["exogenous_5pct_failure"][str(layout.n)]
    row.update(changes)
    assert plan.validate_gate_statistics(row) is valid
    assert plan.validate_gate_statistics(row, design=layout) is valid
    assert _accepts(eligible, evidence, layout) is valid


@pytest.mark.parametrize("used,matched,extra,valid", [
    (6, 88, {}, False), *[(6, 88, dict(reserve_exhausted_trials=e), False) for e in (0, 1, 2)],
    (6, 88, dict(completed_paths=95984), False), (6, 88, dict(incomplete_sessions=0), False),
    (6, 87, {}, True), (6, 87, dict(reserve_exhausted_trials=1), True),
    (12, 88, {}, True), (12, 88, dict(reserve_exhausted_trials=2), True), (12, 89, {}, False),
])
def test_retained_pairs_require_enough_reserves_to_avoid_interruptions(eligible, used, matched, extra, valid):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    missing = dict(initial_slot_losses=2, reserve_slots_used=used, completed_replacements=0,
                   matched_units_on_incomplete_calendars=matched, **extra)
    _check_turn21_statistics(eligible, layout, valid, completion_rate=.998, missing=missing)


def test_four_pair_calendar_totals_match_independent_enumeration():
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    # With zero replacements, each calendar with a primary loss spends all six slots.
    # A calendar without a loss must lose at least one pair to an interruption.
    one = {(losses, 6 if losses else 0, pairs) for losses in range(4)
           for pairs in range(1 + min(47, 48 - 4 * losses))}
    reachable = {(0, 0, 0)}
    for incomplete in (1, 2, 3):
        reachable = {(i + j, u + v, a + b) for i, u, a in reachable for j, v, b in one if i + j <= 3}
        for initial, used, matched in product(range(1, 4), range(19), range(48 * incomplete + 1)):
            valid = (initial, used, matched) in reachable
            missing = dict(initial_slot_losses=initial, reserve_slots_used=used, completed_replacements=0,
                           matched_units_on_incomplete_calendars=matched)
            for row in (missing, dict(missing, reserve_exhausted_trials=used // 6)):
                assert plan._missing_matches(row, layout, 1000, 1000 - incomplete, "exogenous_5pct_failure") is valid


@pytest.mark.parametrize("layout", [DESIGN, plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)])
def test_omitted_exhaustion_matches_any_explicit_count_on_two_calendars(layout):
    capacity = plan._funding_plan(layout)["extra_booking_count_p95"]
    per_booking = 1 if layout.adaptive else 8
    prefix = 0 if layout.adaptive else 3
    stress = "exogenous_5pct_funded_reserve"
    for counters in (
        dict(initial_slot_losses=0),
        dict(initial_slot_losses=2, incomplete_sessions=1),
        dict(initial_slot_losses=0, reserve_slots_used=0, incomplete_sessions=2),
        dict(initial_slot_losses=2, reserve_slots_used=capacity, completed_replacements=0),
        dict(initial_slot_losses=3, reserve_slots_used=capacity + 1, completed_replacements=1),
        dict(initial_slot_losses=3, reserve_slots_used=2 * capacity + 1, incomplete_sessions=1),
        dict(whole_slot_losses=capacity + 3, reserve_slot_losses=capacity, reserve_slots_used=capacity + 1,
             incomplete_sessions=1, completed_paths=96000 - 3 * per_booking + prefix,
             completed_paths_before_interruption=prefix),
    ):
        for matched in range(2 * layout.n + 1):
            missing = dict(counters, matched_units_on_incomplete_calendars=matched)
            explicit = any(plan._missing_matches(dict(missing, reserve_exhausted_trials=e), layout, 1000, 998, stress)
                           for e in (0, 1, 2))
            assert plan._missing_matches(missing, layout, 1000, 998, stress) is explicit


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("used", [5, 6, 7])
def test_reserve_uses_cover_exhaustion_and_other_trials(eligible, expanded, used):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    assert layout.bookings == 12 and plan._funding_plan(layout)["extra_booking_count_p95"] == 6
    missing = dict(initial_slot_losses=13, reserve_exhausted_trials=1,
                   reserve_slots_used=used, completed_replacements=1)
    if expanded:
        missing.update(whole_slot_losses=13 + used - 1, reserve_slot_losses=used - 1, extra_booking_count_p95=6,
                       matched_units_on_incomplete_calendars=0, incomplete_sessions=0,
                       completed_paths_before_interruption=0, completed_paths=95904,
                       retained_effect_sum=[0., 0.], automatic_retries=0)
    _check_turn21_statistics(eligible, layout, used == 7, completion_rate=.999, missing=missing)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("used", [100, 600])
def test_no_interruptions_force_exhaustion_even_when_count_omitted(eligible, explicit, used):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    missing = dict(initial_slot_losses=100, incomplete_sessions=0, reserve_slots_used=used,
                   completed_replacements=0, reserve_slot_losses=used, extra_booking_count_p95=6)
    if explicit:
        missing["reserve_exhausted_trials"] = 100
    _check_turn21_statistics(eligible, layout, used == 600, completion_rate=.90, missing=missing)


@pytest.mark.parametrize("pairs,initial,sessions,minimum", [(4, 25, 4, 13), (8, 7, 3, 8)])
def test_omitted_exhaustion_and_replacements_share_one_integer_solution(pairs, initial, sessions, minimum):
    # Capacity is below the number of bookings for m=4 and above it for exploratory m=8.
    layout = plan.P1Design(plan.LOCKED, pairs, risk_model=plan.PAIR_RISK)
    for used in (minimum - 1, minimum):
        missing = dict(initial_slot_losses=initial, incomplete_sessions=sessions, reserve_slots_used=used)
        assert plan._missing_matches(missing, layout, 1000, 996) is (used == minimum)


@pytest.mark.parametrize("rate,fields,invalid,valid", [
    (.998, dict(completed_paths=95984, completed_replacements=0), 6, 12),
    (.999, dict(completed_paths=95984, reserve_exhausted_trials=1, incomplete_sessions=0), 7, 6),
    (.997, dict(completed_paths=95976, completed_replacements=0, completed_paths_before_interruption=0), 6, 12),
])
def test_missing_paths_constrain_reserve_exhaustion_and_replacements(eligible, rate, fields, invalid, valid):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    for used in (invalid, valid):
        missing = dict(fields, initial_slot_losses=2, reserve_slots_used=used)
        _check_turn21_statistics(eligible, layout, used == valid, completion_rate=rate, missing=missing)


@pytest.mark.parametrize("paths,field,invalid,valid", [
    (95974, "reserve_slots_used", 13, 12),  # At least two unrecovered, at most one replacement.
    (95982, "reserve_slot_losses", 0, 4),  # At most two replacements, six uses required.
])
def test_path_intervals_bound_omitted_reserve_counts(eligible, paths, field, invalid, valid):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    for count in (invalid, valid):
        missing = dict(initial_slot_losses=3, incomplete_sessions=2, completed_paths=paths,
                       reserve_exhausted_trials=1, **{field: count})
        _check_turn21_statistics(eligible, layout, count == valid, completion_rate=.999, missing=missing)


@pytest.mark.parametrize("seconds", [3528., 3529.])
def test_watchdog_only_rejection_preserves_full_calendar_cap(eligible, seconds):
    layout = plan.P1Design(plan.LOCKED, 2)
    accounting = dict(fraction_bookings_over_cap=0., fraction_watchdog_margin_failed=1 / 24000,
                      p95_synthetic_full_calendar_s=seconds)
    _check_turn21_statistics(eligible, layout, seconds == 3528., full_calendar_fits_fraction=.999,
                             accounting=accounting)


def test_retained_prefix_forces_a_session_when_uses_and_replacements_are_omitted(eligible):
    layout = plan.P1Design(plan.LOCKED, 4, risk_model=plan.PAIR_RISK)
    # Six missing paths plus the two retained paths account for exactly one interruption.
    for lost in (5, 6):
        missing = dict(initial_slot_losses=1, reserve_slot_losses=lost, completed_paths=95994,
                       completed_paths_before_interruption=2)
        _check_turn21_statistics(eligible, layout, lost == 5, completion_rate=.999, missing=missing)
