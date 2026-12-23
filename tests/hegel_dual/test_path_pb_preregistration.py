"""Cycle 39 design checks. All quantities and trace examples are invented."""

import ast
import hashlib
import json
import re
import sys
from dataclasses import asdict, fields, replace
from fractions import Fraction
from pathlib import Path

import pytest

from hegel_dual.stage0 import path_pb_preregistration as pb


ROOT = Path(__file__).resolve().parents[2]
DRAFT = ROOT / "docs/architecture/HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md"
RULING = ROOT / "workflow/05_handoff/attachments_turn19_cycle38/Hegel_Dual_T19_Independent_Ruling.md"
MODULE = ROOT / "hegel_dual/stage0/path_pb_preregistration.py"
VIEWS = ("Valid", "Scope", "Corrupt", "None")


def test_g5_strict_accounting():
    budget = pb.native_g5_strict_accounting()
    assert budget.min_classes_per_arena == 21
    assert budget.min_classes_both_arenas == 42
    assert budget.losses_allowed_per_arena == 11
    assert budget.native_positions_per_arena == 370
    assert budget.native_positions_both_arenas == 740
    assert budget.c1_positions_per_arena == 40
    assert budget.dev_releases_min_per_arena == 25
    assert budget.peak_dev_positions_d4 == 62
    assert pb.native_g5_strict_accounting(d=6).losses_allowed_per_arena == 9


@pytest.mark.parametrize("updates", [
    {"protected": 11}, {"protected": 10}, {"protected": 0}, {"d": 3}, {"d": 4.0},
])
def test_no_reduced_protection_or_fractional_classes(updates):
    with pytest.raises(ValueError):
        pb.native_g5_strict_accounting(**updates)


def test_frozen_funnel_schema():
    assert pb.COVERAGE_FUNNEL_STAGES == (
        "NOMINATED", "ATTEMPTED", "IDENTITY_RESOLVED", "RIGHTS_AND_SPDX_ELIGIBLE",
        "ISSUER_AUTHENTICATED", "NATIVE_DATED_DEMAND_PRESERVED",
        "POST_DEPENDENCY_CLOSURE_CLASSES", "PRIOR_EXPOSURE_ELIGIBLE",
        "SIMULTANEOUS_ROLE_FEASIBLE_G5",
    )
    assert tuple(f.name for f in fields(pb.FunnelStageRow)) == (
        "stage", "denominator", "lower_bound", "upper_bound", "excluded_count",
        "unresolved_count", "skipped_count", "reason_codes",
    )


def _funnel(known=21, unresolved=0, skipped=0, matching="MATCHING_VERIFIED"):
    stages = pb.COVERAGE_FUNNEL_STAGES
    skipped_codes = ("SKIPPED_AFTER_GLOBAL_STOP",) if skipped else ()
    rows = [
        pb.FunnelStageRow(stages[0], 32, 32, 32, 0, 0, 0, ()),
        pb.FunnelStageRow(stages[1], 32, 32 - skipped, 32, 0, 0, skipped, skipped_codes),
    ]
    upper = known + unresolved + skipped
    codes = skipped_codes + (("UNRESOLVED",) if unresolved else ())
    if upper < 32:
        codes += ("EXCLUDED",)
    for stage in stages[2:]:
        reasons = codes + ((matching,) if stage == stages[-1] and matching else ())
        rows.append(pb.FunnelStageRow(
            stage, 32, known, upper, 32 - upper, unresolved, skipped, reasons,
        ))
    return rows


@pytest.mark.parametrize("arena", ["A-1", "B-CFG"])
def test_full_matching_can_only_support_a_separate_request(arena):
    decision = pb.validate_coverage_funnel(_funnel(), arena_label=arena)
    assert decision.native_arm_status == "ELIGIBLE_FOR_SEPARATE_G5_NATIVE_REQUEST_ONLY"
    assert pb.EXECUTION_AUTHORIZED is False


@pytest.mark.parametrize("known,unresolved,skipped", [
    (0, 0, 0), (19, 1, 0), (20, 0, 0), (21, 0, 0), (21, 1, 0), (0, 1, 31),
])
def test_zero_supply_shortfall_or_unverified_matching_keeps_report(known, unresolved, skipped):
    rows = _funnel(known, unresolved, skipped, "MATCHING_UNRESOLVED")
    decision = pb.validate_coverage_funnel(rows, arena_label="A-1")
    assert decision.native_arm_status == "STOP_REPORT_SUPPLY_ONLY"


@pytest.mark.parametrize("changes", [
    {"known": 0}, {"known": 20}, {"unresolved": 1}, {"skipped": 1},
    {"matching": None}, {"matching": "MATCHING_IMPOSSIBLE"},
])
def test_neither_the_count_nor_a_matching_marker_alone_is_sufficient(changes):
    rows = _funnel(**changes)
    assert pb.validate_coverage_funnel(rows, arena_label="B-CFG").native_arm_status == (
        "STOP_REPORT_SUPPLY_ONLY"
    )


@pytest.mark.parametrize("changes", [
    {"arena_label": "B-CT"}, {"denominator": 31}, {"native_target_classes": 20},
])
def test_cannot_change_the_frame_or_reduce_the_target(changes):
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(_funnel(), **({"arena_label": "A-1"} | changes))


@pytest.mark.parametrize("index,changes", [
    (0, {"denominator": 31}),
    (2, {"upper_bound": 22}),
    (2, {"excluded_count": 10}),
    (3, {"lower_bound": -1}),
    (4, {"lower_bound": 22, "upper_bound": 22, "excluded_count": 10}),
    (5, {"stage": "ISSUER_AUTHENTICATED"}),
    (6, {"reason_codes": ("EXCLUDED", "SOLUTION_FOUND")}),
    (6, {"reason_codes": ("EXCLUDED", "FEASIBLE")}),
    (6, {"reason_codes": ("EXCLUDED", "OPPORTUNITY")}),
    (7, {"unresolved_count": False}),
    (8, {"reason_codes": ("MATCHING_VERIFIED", "MATCHING_IMPOSSIBLE")}),
    (8, {"reason_codes": ("MATCHING_VERIFIED", "UNRESOLVED")}),
])
def test_funnel_rejects_wrong_order_counts_and_labels(index, changes):
    with pytest.raises(ValueError):
        rows = _funnel()
        rows[index] = replace(rows[index], **changes)
        pb.validate_coverage_funnel(rows, arena_label="B-CFG")


def test_funnel_rejects_extra_label_field_and_missing_row():
    rows = _funnel()
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(rows[:-1], arena_label="A-1")
    rows[3] = {**asdict(rows[3]), "solution_label": True}
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(rows, arena_label="A-1")


def test_upper_bound_cannot_rise_even_when_the_known_count_drops():
    rows = _funnel()
    rows[-1] = replace(rows[-1], lower_bound=20, upper_bound=22, unresolved_count=2,
                       excluded_count=10, reason_codes=("EXCLUDED", "UNRESOLVED", "MATCHING_UNRESOLVED"))
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(rows, arena_label="A-1")


@pytest.mark.parametrize("arena", ["A-1", "B-CFG"])
def test_funnel_requires_bidirectional_disposition_markers(arena):
    clean = [
        pb.FunnelStageRow(stage, 32, 32, 32, 0, 0, 0, ())
        for stage in pb.COVERAGE_FUNNEL_STAGES[:-1]
    ]
    missing_excluded = clean + [
        pb.FunnelStageRow(
            pb.COVERAGE_FUNNEL_STAGES[-1], 32, 21, 21, 11, 0, 0, ("MATCHING_VERIFIED",),
        )
    ]
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(missing_excluded, arena_label=arena)
    missing_unresolved = clean + [
        pb.FunnelStageRow(
            pb.COVERAGE_FUNNEL_STAGES[-1], 32, 20, 21, 11, 1, 0, ("EXCLUDED", "MATCHING_UNRESOLVED"),
        )
    ]
    with pytest.raises(ValueError):
        pb.validate_coverage_funnel(missing_unresolved, arena_label=arena)
    complete = clean + [
        pb.FunnelStageRow(
            pb.COVERAGE_FUNNEL_STAGES[-1], 32, 21, 21, 11, 0, 0, ("EXCLUDED", "MATCHING_VERIFIED"),
        )
    ]
    assert pb.validate_coverage_funnel(complete, arena_label=arena).native_arm_status == (
        "ELIGIBLE_FOR_SEPARATE_G5_NATIVE_REQUEST_ONLY"
    )


def test_equal_base_weights_reverse_the_sign_of_the_pooled_sentinel():
    scores = [(1,)] * 7 + [(-1,) * 8]
    bases = [{view: questions for view in VIEWS} for questions in scores]
    score = pb.score_equal_base_views(bases)
    assert type(score) is Fraction
    assert score == Fraction(3, 4)
    assert Fraction(sum(map(sum, scores)), sum(map(len, scores))) == Fraction(-1, 15)


def test_equal_weights_apply_after_question_means_in_each_view():
    base = dict(zip(VIEWS, [(0, 1), (0, 0), (-1, -1), (0, Fraction(1, 3))]))
    assert pb.score_equal_base_views([base]) == Fraction(-1, 12)


@pytest.mark.parametrize("bases", [
    [], [{"Valid": (1,)}], [dict.fromkeys(VIEWS, ())],
    [dict.fromkeys(VIEWS, (1,)) | {"Scope": (0, 1)}], [dict.fromkeys(VIEWS, (0.1,))],
])
def test_malformed_or_inexact_views_are_rejected(bases):
    with pytest.raises(ValueError):
        pb.score_equal_base_views(bases)


def test_timeout_keeps_its_full_charge_even_if_it_exceeds_the_share():
    assert pb.question_net_utility(0, Fraction(5, 6), Fraction(1, 3)) == Fraction(-5, 2)
    assert pb.question_net_utility(1, Fraction(2, 3), Fraction(5, 3)) == Fraction(3, 5)


@pytest.mark.parametrize("inputs", [(2, 0, 1), (True, 0, 1), (0, -1, 1), (1, 0, 0), (0, 0, -1)])
def test_invalid_question_inputs(inputs):
    with pytest.raises(ValueError):
        pb.question_net_utility(*inputs)


def test_both_interaction_contrasts_are_signed_and_exact():
    solve = pb.CausalCellOutcome(Fraction(5, 8), Fraction(3, 8), Fraction(1, 2), Fraction(7, 16))
    net = pb.CausalCellOutcome(Fraction(-1, 3), Fraction(-1, 2), Fraction(1, 3), Fraction(-1, 2))
    assert pb.compute_interaction(solve) == Fraction(3, 16)
    assert pb.compute_interaction(net) == Fraction(-2, 3)


@pytest.mark.parametrize("field", ["queries", "paid_replies", "invoices", "fits", "deployment"])
def test_open_loop_invariance_binds_every_component(field):
    def digest(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    parts = dict.fromkeys(("queries", "paid_replies", "invoices", "fits", "deployment"), "same")
    original = digest(parts)
    assert pb.check_open_loop_invariance(original, original) is True
    with pytest.raises(ValueError):
        pb.check_open_loop_invariance(original, digest(parts | {field: "changed"}))


def test_binary_k2_gains_and_parity_are_discrete():
    rule = pb.k2_binary_threshold_check()
    deltas = {Fraction(a - b, 2) for a in range(3) for b in range(3)}
    assert min(x for x in deltas if x >= Fraction(3, 100)) == rule.min_gain == Fraction(1, 2)
    assert {x for x in deltas if abs(x) <= Fraction(2, 100)} == {rule.parity_max_gap} == {0}


def _k3(**changes):
    criteria = dict(
        dispatch_checks_per_group=45, positive_paid_chains=2,
        mean_solve_interaction=Fraction(1, 100), mean_net_delta=Fraction(1, 1000),
        direct_net_delta=Fraction(1, 1000), source_ablation_net_delta=Fraction(1, 1000),
        open_loop_invariant=True, parity_clean=True, permutation_rank=5, permutation_support_size=2,
    )
    return pb.evaluate_k3_mechanism_criteria(**(criteria | changes))


def test_every_failed_k3_gate_has_its_own_reason():
    decision = _k3()
    assert decision.passed and not decision.failure_reasons
    failures = dict(
        dispatch_checks_per_group=44, positive_paid_chains=1,
        mean_solve_interaction=Fraction(999, 100_000), mean_net_delta=0,
        direct_net_delta=0, source_ablation_net_delta=0,
        open_loop_invariant=False, parity_clean=False, permutation_rank=6, permutation_support_size=1,
    )
    reasons = set()
    for field, value in failures.items():
        failed = _k3(**{field: value})
        assert not failed.passed, field
        assert len(failed.failure_reasons) == 1, field
        reasons.update(failed.failure_reasons)
    assert len(reasons) == len(failures)
    assert set(_k3(**failures).failure_reasons) == reasons


@pytest.mark.parametrize("changes", [
    {"direct_net_delta": -1}, {"source_ablation_net_delta": -1},
    {"dispatch_checks_per_group": 46}, {"permutation_rank": 0},
    {"permutation_support_size": 101}, {"open_loop_invariant": 1}, {"parity_clean": 1},
])
def test_k3_rejects_better_controls_and_invalid_evidence(changes):
    decision = _k3(**changes)
    assert not decision.passed
    assert decision.failure_reasons


def test_permutation_ties_count_against_the_observed_interaction():
    observed = Fraction(1, 100)
    worse = Fraction(0)
    rank = pb.adverse_tie_permutation_rank
    assert rank(observed, (worse,) * 99) == (1, 2)
    assert rank(observed, (observed,) * 4 + (worse,) * 95) == (5, 2)
    assert rank(observed, (observed,) * 4 + (worse,) * 94 + (2 * observed,)) == (6, 3)
    assert rank(observed, (observed,) * 99) == (100, 1)


@pytest.mark.parametrize("count", [98, 100])
def test_permutation_count_is_fixed(count):
    with pytest.raises(ValueError):
        pb.adverse_tie_permutation_rank(Fraction(1), (Fraction(0),) * count)


def _record(**changes):
    row = dict(ledger_id="L1", study_track="Q1", arena_or_suite="A-1", item_id="N01",
               exposure_kind="METADATA", exposed_at_stage="ATTEMPTED")
    return pb.ExposureRecord(**(row | changes))


def test_ledger_digest_commits_to_canonical_record_bytes_in_exposure_order():
    first = _record()
    second = _record(item_id="N02–alias")
    assert first.eligible_for_future_confirmation is False
    ledger = pb.ExposureLedger(records=(first, second))
    expected = json.dumps([asdict(first), asdict(second)], sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"))
    assert ledger.canonical_json() == expected
    assert ledger.sha256 == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert ledger.sha256 == pb.ExposureLedger(records=(first, second)).sha256
    assert ledger.sha256 != pb.ExposureLedger(records=(second, first)).sha256


@pytest.mark.parametrize("eligibility", [True, 0, None, "false"])
def test_ledger_requires_literal_false_for_future_confirmation(eligibility):
    with pytest.raises(ValueError):
        pb.ExposureLedger(records=(_record(eligible_for_future_confirmation=eligibility),))


def test_ledgers_cannot_mix_native_and_controlled_exposures():
    controlled = _record(study_track="Q2", arena_or_suite="M-CFG", item_id="M01",
                         exposure_kind="TAPE", exposed_at_stage="D1")
    assert pb.ExposureLedger(records=(controlled,)).sha256
    with pytest.raises(ValueError):
        pb.ExposureLedger(records=(_record(), controlled))


def test_ledger_revalidates_on_serialization_after_forced_mutation():
    first = _record()
    ledger = pb.ExposureLedger(records=(first,))
    assert ledger.sha256
    object.__setattr__(first, "eligible_for_future_confirmation", True)
    with pytest.raises(ValueError):
        ledger.canonical_json()
    with pytest.raises(ValueError):
        _ = ledger.sha256

    second = _record(item_id="N02")
    ledger_surrogate = pb.ExposureLedger(records=(second,))
    object.__setattr__(second, "item_id", "\ud800")
    with pytest.raises(ValueError):
        ledger_surrogate.canonical_json()

    third = _record(item_id="N03")
    ledger_list = pb.ExposureLedger(records=(third,))
    object.__setattr__(ledger_list, "records", [third])
    with pytest.raises(ValueError):
        ledger_list.canonical_json()


def _event(**changes):
    values = dict(
        origin_tick=100, setup_done_tick=101, wall_deadline_tick=2100,
        origin_utc_ns=0, precision_ns=1_000_000, uncertainty_ns=10, expiry_utc_ns=3_000_000_000,
        next_allowed_tick=101, pending_endpoint="N01:repo",
        dispatch_tick=110, observation_tick=111, return_tick=112,
        utc_low_ns=9_999_990, utc_high_ns=11_000_009,
        terminal_reason="COMPLETED", reader_stage="COMPLETED", reader_branch="JSON",
        event_bytes=100, cumulative_bytes=100, final_chunk_bytes=100,
    )
    merged = values | changes
    if "wait_ticks" not in changes:
        tick = merged["observation_tick"] if merged["dispatch_tick"] is None else merged["dispatch_tick"]
        merged["wait_ticks"] = tick - merged["setup_done_tick"]
    return pb.FutureTraceEventSpec(**merged)


def test_native_ticks_allow_conservative_pacing_and_strict_utc_interior():
    # precision_ns=1_000_000, uncertainty_ns=10 => required span = 501_000_019 ns => gap = 502 ticks.
    first = _event()
    later = _event(
        pending_endpoint="N01:releases", dispatch_tick=612, next_allowed_tick=612,
        observation_tick=613, return_tick=614, utc_low_ns=511_999_990, utc_high_ns=513_000_009,
        cumulative_bytes=200, wait_ticks=500,
    )
    assert later.utc_low_ns - first.utc_high_ns >= pb.PACING_NS
    assert pb.validate_future_trace_invariants((first, later)) is True
    assert pb.validate_future_trace_invariants((_event(wait_ticks=9),)) is True
    assert pb.validate_future_trace_invariants((_event(expiry_utc_ns=11_000_010),)) is True
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((first, replace(later, cumulative_bytes=100)))
    with pytest.raises(ValueError):
        # 501 ticks leaves worst-case elapsed time 499_999_981 ns < 500_000_000 ns.
        too_close = _event(
            pending_endpoint="N01:releases", dispatch_tick=611, next_allowed_tick=611,
            observation_tick=612, return_tick=613, utc_low_ns=510_999_990, utc_high_ns=512_000_009,
            cumulative_bytes=200, wait_ticks=499,
        )
        pb.validate_future_trace_invariants((first, too_close))
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((first, replace(later, next_allowed_tick=611)))
    with pytest.raises(ValueError):
        # Even a compensating UTC anchor change cannot reset the budget origin.
        shifted = replace(later, origin_tick=101, origin_utc_ns=1_000_000)
        pb.validate_future_trace_invariants((first, shifted))
    with pytest.raises(ValueError):
        stop = _event(terminal_reason="GLOBAL_IDENTITY_FAILURE", reader_stage="PROJECTION")
        pb.validate_future_trace_invariants((stop, later))


def test_conservative_pacing_millisecond_quantization_and_nanosecond_equality():
    # Millisecond clock with zero additional uncertainty: t1=0, t2=500 gives min elapsed 499_000_001 ns.
    ms_first = pb.FutureTraceEventSpec(
        origin_tick=0, setup_done_tick=0, wall_deadline_tick=2000,
        expiry_utc_ns=3_000_000_000, origin_utc_ns=0, precision_ns=1_000_000, uncertainty_ns=0,
        next_allowed_tick=0, pending_endpoint="N01:repo",
        dispatch_tick=0, utc_low_ns=0, utc_high_ns=999_999,
        observation_tick=0, return_tick=1, terminal_reason="COMPLETED",
        reader_stage="COMPLETED", reader_branch="JSON",
        event_bytes=10, cumulative_bytes=10, final_chunk_bytes=10, wait_ticks=0,
    )
    ms_ambiguous = replace(
        ms_first, pending_endpoint="N01:releases", next_allowed_tick=500, dispatch_tick=500,
        utc_low_ns=500_000_000, utc_high_ns=500_999_999, observation_tick=500, return_tick=501,
        cumulative_bytes=20, wait_ticks=499,
    )
    assert ms_ambiguous.utc_low_ns - ms_first.utc_high_ns == 499_000_001
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((ms_first, ms_ambiguous))
    ms_safe = replace(
        ms_first, pending_endpoint="N01:releases", next_allowed_tick=501, dispatch_tick=501,
        utc_low_ns=501_000_000, utc_high_ns=501_999_999, observation_tick=501, return_tick=502,
        cumulative_bytes=20, wait_ticks=500,
    )
    assert ms_safe.utc_low_ns - ms_first.utc_high_ns == 500_000_001
    assert pb.validate_future_trace_invariants((ms_first, ms_safe)) is True

    # Native nanosecond clock with zero uncertainty preserves exact 500_000_000 ns equality.
    ns_first = pb.FutureTraceEventSpec(
        origin_tick=0, setup_done_tick=0, wall_deadline_tick=2_000_000_000,
        expiry_utc_ns=3_000_000_000, origin_utc_ns=0, precision_ns=1, uncertainty_ns=0,
        next_allowed_tick=0, pending_endpoint="N01:repo",
        dispatch_tick=0, utc_low_ns=0, utc_high_ns=0,
        observation_tick=0, return_tick=10, terminal_reason="COMPLETED",
        reader_stage="COMPLETED", reader_branch="JSON",
        event_bytes=10, cumulative_bytes=10, final_chunk_bytes=10, wait_ticks=0,
    )
    ns_exact = replace(
        ns_first, pending_endpoint="N01:releases",
        next_allowed_tick=500_000_000, dispatch_tick=500_000_000,
        utc_low_ns=500_000_000, utc_high_ns=500_000_000,
        observation_tick=500_000_000, return_tick=500_000_010,
        cumulative_bytes=20, wait_ticks=499_999_990,
    )
    assert pb.validate_future_trace_invariants((ns_first, ns_exact)) is True
    ns_short = replace(
        ns_exact, next_allowed_tick=499_999_999, dispatch_tick=499_999_999,
        utc_low_ns=499_999_999, utc_high_ns=499_999_999,
        observation_tick=499_999_999, return_tick=500_000_009, wait_ticks=499_999_989,
    )
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((ns_first, ns_short))


@pytest.mark.parametrize("change", [
    {"expiry_utc_ns": 11_000_009},  # Upper endpoint equals exclusive expiry.
    {"expiry_utc_ns": 10_500_000},  # Dispatch uncertainty straddles expiry.
    {"wall_deadline_tick": 110},
    {"wait_ticks": None},
    {"wait_ticks": 8},
    {"wait_ticks": True},
    {"setup_done_tick": 111, "next_allowed_tick": 111},
    {"dispatch_tick": 110.0},
    {"origin_tick": True},
    {"utc_high_ns": 11_000_008},
    {"observation_tick": 109},
    {"return_tick": 110},
])
def test_trace_rejects_unlawful_or_ambiguous_dispatch(change):
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((_event(**change),))


def test_binary_reader_stops_by_the_fourth_byte_after_the_first_chunk():
    # Attainable maximum: 4-byte initial fragment followed by a 16_384-byte detecting chunk.
    binary = _event(
        terminal_reason="INCOMPLETE_EVIDENCE", reader_branch="BINARY", reader_stage="BODY_CHUNK",
        event_bytes=16_388, cumulative_bytes=16_388, final_chunk_bytes=16_384,
    )
    assert pb.validate_future_trace_invariants((binary,)) is True
    small_split = replace(binary, event_bytes=5, cumulative_bytes=5, final_chunk_bytes=1)
    assert pb.validate_future_trace_invariants((small_split,)) is True
    for bad_size, bad_last in ((16_388, 4), (16_388, 16_383), (6, 1), (16_389, 16_384)):
        with pytest.raises(ValueError):
            bad = replace(binary, event_bytes=bad_size, cumulative_bytes=bad_size,
                          final_chunk_bytes=bad_last)
            pb.validate_future_trace_invariants((bad,))


def test_headers_cannot_attest_to_pagination():
    headers = _event(
        reader_stage="HEADERS", reader_branch="HTTP_ERROR", terminal_reason="RATE_LIMIT",
        event_bytes=0, cumulative_bytes=0, final_chunk_bytes=0,
    )
    assert pb.validate_future_trace_invariants((headers,)) is True
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((replace(headers, link="NEXT"),))


def test_timeout_requires_evidence_of_which_deadline_was_reached():
    empty = dict(reader_stage="NONE", reader_branch="NONE", event_bytes=0,
                 cumulative_bytes=0, final_chunk_bytes=0)
    blocked = _event(
        **empty, dispatch_tick=None, terminal_reason="PRE_DISPATCH_TIMEOUT",
        observation_tick=2100, return_tick=2101, utc_low_ns=1_999_999_990, utc_high_ns=2_001_000_009,
    )
    assert pb.validate_future_trace_invariants((blocked,)) is True
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((replace(blocked, wait_ticks=None),))
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((replace(blocked, wall_deadline_tick=2102),))
    in_flight = _event(
        **empty, terminal_reason="IN_FLIGHT_TIMEOUT", observation_tick=2100, return_tick=2101,
    )
    assert pb.validate_future_trace_invariants((in_flight,)) is True
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((replace(in_flight, observation_tick=111),))
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants(())


def test_no_start_requires_a_definite_cutoff_or_an_incomplete_record():
    event = _event(
        dispatch_tick=None, reader_stage="NONE", reader_branch="NONE",
        event_bytes=0, cumulative_bytes=0, final_chunk_bytes=0,
        observation_tick=110, expiry_utc_ns=10_000_000, terminal_reason="INCOMPLETE_EVIDENCE",
    )
    assert pb.validate_future_trace_invariants((event,))
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((replace(event, terminal_reason="PRE_DISPATCH_TIMEOUT"),))
    definite = replace(event, expiry_utc_ns=event.utc_low_ns, terminal_reason="PRE_DISPATCH_TIMEOUT")
    assert pb.validate_future_trace_invariants((definite,))
    with pytest.raises(ValueError):
        bare = replace(event, dispatch_tick=110, expiry_utc_ns=20_000_000,
                       terminal_reason="GLOBAL_IDENTITY_FAILURE")
        pb.validate_future_trace_invariants((bare,))


def test_legal_start_does_not_authorize_late_completion_or_an_endpoint_retry():
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((_event(return_tick=2100),))
    later = _event(dispatch_tick=612, next_allowed_tick=612, observation_tick=613,
                   return_tick=614, utc_low_ns=511_999_990, utc_high_ns=513_000_009,
                   cumulative_bytes=200, wait_ticks=500)
    with pytest.raises(ValueError):
        pb.validate_future_trace_invariants((_event(), later))


def test_module_has_no_execution_authority_or_transport_dependencies():
    assert pb.EXECUTION_AUTHORIZED is False
    assert pb.SCHEMA_VERSION == "hegel_dual.stage0.path_pb_preregistration.v2_7"
    tree = ast.parse(MODULE.read_bytes())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imports.add(node.module.split(".")[0])
    assert imports <= sys.stdlib_module_names
    assert imports.isdisjoint({"network", "urllib", "http", "socket", "subprocess", "ssl", "ftplib"})


def test_document_binds_authorities_and_exact_checker_bytes():
    committed_pins = {
        DRAFT.with_name("HEGEL_DUAL_STAGE0_STATISTICAL_AMENDMENT_V2_6_DRAFT.md"):
            pb.V26_STATISTICAL_SHA256,
        DRAFT.with_name("HEGEL_DUAL_STAGE0_ARENA_B_V2_6_CFG_ROSTER_AND_FEASIBILITY.md"):
            pb.V26_B_CFG_ROSTER_SHA256,
        DRAFT.with_name("HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md"): pb.A1_V25_SHA256,
        DRAFT.with_name("HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md"): pb.SJER_V24_SHA256,
    }
    handoff_pins = {
        RULING: pb.TURN19_RULING_SHA256,
        RULING.with_name("Hegel_Dual_T19_Evidence_Check.py"): pb.TURN19_CHECKER_SHA256,
    }
    draft = DRAFT.read_text(encoding="utf-8")
    for path, pin in committed_pins.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == pin, path
        assert pin in draft
    for path, pin in handoff_pins.items():
        assert pin in draft
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == pin, path
    assert pb.RETIRED_PARSER_SHA256 == "6e3ca239156fb828f930eb8c6dd566e680c3b28a261e82280ff14496434beca6"
    assert pb.RETIRED_PARSER_SHA256 in draft
    assert "c2f0638cf8bcf32ff6d5b654ade49a92eee7a572e6d68c97fe36e2951c1e5d1c" in draft
    assert hashlib.sha256(MODULE.read_bytes()).hexdigest() in draft


def test_comparison_and_control_menus_are_complete():
    assert pb.PRIMARY_COMPARATORS == (
        "Flat-Strong", "Direct Proof-First", "Local-Only", "Withheld-Prior",
        "Permuted-Prior", "Same-Pool Refit", "Source-Ablation",
    )
    assert pb.ANCILLARY_CONTROLS == (
        "P000", "Open-Loop", "Batch", "Masked-Links", "Positive-Only",
        "Fixed-Old", "Failed-Sham", "Enlarged-From-Start",
    )
    assert pb.PRIOR_CONDITIONS == ("Aligned", "Withheld", "Permuted")
    draft = DRAFT.read_text(encoding="utf-8")
    for name in (*pb.PRIMARY_COMPARATORS, *pb.ANCILLARY_CONTROLS, *pb.PRIOR_CONDITIONS):
        assert name in draft


def test_local_draft_links_resolve():
    text = DRAFT.read_text(encoding="utf-8")
    matches = list(re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text))
    assert matches
    committed_count = 0
    packet_only_count = 0
    for match in matches:
        href = match.group(1)
        target = href.partition("#")[0]
        if not target or "://" in target:
            continue
        if target.startswith("../../workflow/"):
            packet_only_count += 1
            after = text[match.end():match.end() + 48]
            assert "*(packet/handoff evidence, Git-excluded)*" in after, href
            if (ROOT / "workflow/05_handoff").is_dir():
                assert (DRAFT.parent / target).is_file(), href
        else:
            committed_count += 1
            assert (DRAFT.parent / target).is_file(), href
    assert committed_count == 12
    assert packet_only_count == 6


def test_verbatim_turn_19_status_is_the_last_section():
    header = b"## Machine-readable Turn 19 status"
    draft = DRAFT.read_bytes()
    assert draft.count(header) == 1
    embedded = draft[draft.index(header):]
    keys = re.findall(rb"^([A-Z][A-Z0-9_]*) = .+$", embedded, re.MULTILINE)
    assert len(keys) == len(set(keys)) == 46
    assert b"TURN19_REVIEWED_HEAD = bdb1736d6e8803f13f1449da98d1910f8ba8b33e" in embedded
    assert b"STRATEGIC_PATH = P_B_DESCRIPTIVE_FEASIBILITY_AND_MECHANISM_DESIGN_ONLY" in embedded
    assert b"LIVE_LLM_SPEND = ZERO" in embedded
    if RULING.is_file():
        ruling = RULING.read_bytes()
        assert ruling.count(header) == 1
        assert embedded == ruling[ruling.index(header):]


def test_closed_findings_and_audit_history_remain_verbatim():
    draft = DRAFT.read_bytes()
    assert b"#### R46-P2-01" in draft and b"#### R46-P2-03" in draft
    embedded_closures = re.findall(rb"^\| R46-P2-0[13] \| \*\*CLOSED\*\* \|", draft, re.MULTILINE)
    assert len(embedded_closures) == 4
    handoff = RULING.parent.parent
    r46 = handoff / "09_round46_tier1_cycle38_audit.md"
    if r46.is_file():
        audit = r46.read_bytes().splitlines(keepends=True)
        for start, end in ((160, 178), (195, 203)):
            finding = b"".join(audit[start - 1:end])
            assert finding.startswith(b"#### R46-P2-")
            assert finding in draft
    for report in ("09_round47_tier1_cycle38_reaudit.md", "09_round48_tier1_cycle38_final_audit.md"):
        path = handoff / report
        if path.is_file():
            lines = path.read_bytes().splitlines()
            closures = [line for line in lines if re.match(rb"\| R46-P2-0[13] \| \*\*CLOSED\*\* \|", line)]
            assert len(closures) == 2
            assert all(closure in draft for closure in closures)
