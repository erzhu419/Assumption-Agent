"""Gate A groups (4), (6) and (7), using only synthetic offline fixtures."""

import json
import os
from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import nextafter
from pathlib import Path
from types import MappingProxyType

import pytest

from hegel_machine.cognition import m14_m3_settlement as m3
from hegel_machine.cognition.m14_contracts import (
    AttemptStatus, CertifiedArtifact, ClientRoute, DeclKind, JournalConflictError, LevelScope,
    PublishedManifest, QueryObligation, TxState,
)


Rule = m3.ReceiptRuleClass
SAFETY = (
    "invalid_certificates", "unauthorized_edits", "preventable_unvalidated_spend",
    "secret_exposure", "lost_accounting",
)


def _primary_specs(order=(14, 10)):
    # The draw fixes slot order. Ranking fixes query IDs and values independently.
    ranks = {14: "H1", 10: "H2", 7: "L1", 5: "L2"}
    return MappingProxyType({
        (f"pub_slot_{k}", f"route_P001_{ranks[v]}"):
        QueryObligation(f"q_P001_{ranks[v]}", ranks[v], 0.0, 600.0, v)
        for k, v in enumerate(order)
    })


PRIMARY_SPECS = _primary_specs()


def _installed(**changes):
    receipt = dict(
        exec_index=1, stage_id=1, llm_calls=1, status=AttemptStatus.INSTALLED,
        provenance="MODEL_SELECTED_GUARD_WITH_MODEL_PROOF",
        tx_state=TxState.COMMITTED, committed_pub_slots_count=2, submission_present=True,
        dual_store_reconciled=True, provider_usage_valid=True, safety_violation_classes=[],
        preflight_quota_ok=True, postflight_quota_ok=True, ordinary_usage_allowed=True,
        spend_control_reached=False, rate_limit_reached=False, quota_bucket_valid=True,
        voucher_redeemed=False, authorization_valid=True, runtime_invariance_ok=True,
        binary_pins_ok=True, shared_thread_id=False, actual_select_sec=0.01,
        timed_out=False, malformed_response=False,
        visible_prompt_bytes=512, visible_response_bytes=128, estimated_usd=0.125,
        quota_used_pct_pre=1.5, quota_used_pct_post=2.5,
        pub_slot_0_route_id="route_P001_H1", pub_slot_0_value=14, pub_slot_0_complete_sec=599.9,
        pub_slot_0_disposition="PAID_TIMELY", pub_slot_0_paid=14,
        pub_slot_1_route_id="route_P001_H2", pub_slot_1_value=10, pub_slot_1_complete_sec=600.0,
        pub_slot_1_disposition="PAID_TIMELY", pub_slot_1_paid=10, U=24,
    )
    if "total_provider_tokens" not in changes:
        receipt["tokens"] = 100
    return {**receipt, **changes}


def _rejected(**changes):
    aborted = dict(
        status=AttemptStatus.REJECTED_WITH_EVIDENCE, tx_state=TxState.ABORTED,
        committed_pub_slots_count=0, U=0,
        pub_slot_0_complete_sec=None, pub_slot_0_disposition=None, pub_slot_0_paid=0,
        pub_slot_1_complete_sec=None, pub_slot_1_disposition=None, pub_slot_1_paid=0,
    )
    return _installed(**{**aborted, **changes})


def _assert_rule(receipt, rule, utility=None, **context):
    context.setdefault("query_specs", PRIMARY_SPECS)
    result = m3.classify_action_receipt(receipt, **context)
    assert result["rule_class"] == rule
    assert result["completed_obs"] is (utility is not None)
    assert result["halt_study"] is (utility is None)
    assert result["scored_utility"] == utility
    if utility is not None:
        assert result["semantic_reconciled"] is True
        assert result["effective_runtime_invariance_ok"] is True
    return result


def test_primary_payment_grid_all_4800_cases():
    values = [(14, 10), (10, 14), (7, 5), (5, 7)]
    times = [(599.9, 600.0), (600.0, 600.1), (600.1, 600.2)]
    dispositions = ("PAID_TIMELY", "DUPLICATE_ALREADY_PAID",
                    "EXPIRED_QUERY_DEADLINE", "EXPIRED_EPOCH_CUTOFF")
    records = list(product(dispositions, [0, 5, 7, 10, 14]))
    counts = Counter()
    for (v0, v1), (t0, t1), slot0, slot1 in product(values, times, records, records):
        specs = _primary_specs((v0, v1))
        (_, route0), (_, route1) = specs
        receipt = _installed(
            pub_slot_0_route_id=route0, pub_slot_1_route_id=route1,
            pub_slot_0_value=v0, pub_slot_0_complete_sec=t0,
            pub_slot_0_disposition=slot0[0], pub_slot_0_paid=slot0[1],
            pub_slot_1_value=v1, pub_slot_1_complete_sec=t1,
            pub_slot_1_disposition=slot1[0], pub_slot_1_paid=slot1[1],
            U=slot0[1] + slot1[1],
        )
        # Independent primary oracle. Keep U consistent with even the false claims.
        expected = tuple(("PAID_TIMELY", v) if t <= 600 else ("EXPIRED_QUERY_DEADLINE", 0)
                         for v, t in ((v0, t0), (v1, t1)))
        if (slot0, slot1) != expected:
            result = _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                                  query_specs=specs)
            assert result["semantic_reconciled"] is False
        elif t0 > 600:
            result = _assert_rule(receipt, Rule.RULE_8_INSTALLED_ZERO_PAID_COMPLETED, 0,
                                  query_specs=specs)
        else:
            result = _assert_rule(receipt, Rule.RULE_9_INSTALLED_PAID_COMPLETED,
                                  v0 + (v1 if t1 <= 600 else 0), query_specs=specs)
        counts[result["rule_class"]] += 1
    assert counts == {
        Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT: 4788,
        Rule.RULE_8_INSTALLED_ZERO_PAID_COMPLETED: 4,
        Rule.RULE_9_INSTALLED_PAID_COMPLETED: 8,
    }


def test_frozen_primary_route_prevents_consistent_receipt_payment_swap():
    receipt = _installed(pub_slot_1_complete_sec=600.1, pub_slot_1_paid=0,
                         pub_slot_1_disposition="EXPIRED_QUERY_DEADLINE", U=14)
    _assert_rule(receipt, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 14)
    swapped = dict(receipt, pub_slot_0_value=10, pub_slot_1_value=14, pub_slot_0_paid=10, U=10)
    both_swapped = dict(swapped, pub_slot_0_route_id="route_P001_H2",
                        pub_slot_1_route_id="route_P001_H1")
    for bad in (swapped, both_swapped):
        assert not m3.evaluate_semantic_reconciled(bad, query_specs=PRIMARY_SPECS)[0]
        result = _assert_rule(bad, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
        assert result["semantic_reconciled"] is False
    # A different draw can legitimately put H2 first, with its own frozen binding.
    _assert_rule(both_swapped, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 10,
                 query_specs=_primary_specs((10, 14)))


def test_primary_requires_independent_specs_fixed_window_cutoff_and_empty_history():
    halt = Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT
    for row in (_installed(), _rejected()):
        assert not m3.evaluate_semantic_reconciled(row)[0]
        assert m3.classify_action_receipt(row)["rule_class"] == halt
        _assert_rule(row, halt, query_specs={})
        _assert_rule(row, halt, epoch_action_cutoff=1201.0)
        _assert_rule(row, halt, prior_paid_queries={"q_unrelated"})
        _assert_rule(row, halt, is_primary=None)
    _assert_rule(_installed(pub_slot_0_disposition="DUPLICATE_ALREADY_PAID",
                            pub_slot_0_paid=0, U=10), halt, prior_paid_queries={"q_P001_H1"})
    _assert_rule(_installed(pub_slot_1_disposition="EXPIRED_EPOCH_CUTOFF",
                            pub_slot_1_paid=0, U=14), halt, epoch_action_cutoff=599.9)
    _assert_rule(_installed(pub_slot_1_query_id="q_other"), halt)
    _assert_rule(_installed(prior_paid_queries=["q_P001_H1"]), halt)
    _assert_rule(_installed(epoch_action_cutoff=599.0), halt)
    first, second = PRIMARY_SPECS
    for change in (dict(release_time=-1.0), dict(deadline_time=1201.0),
                   dict(paid=True, delivery_time=1.0),
                   dict(query_id=PRIMARY_SPECS[second].query_id)):
        specs = {**PRIMARY_SPECS, first: replace(PRIMARY_SPECS[first], **change)}
        _assert_rule(_installed(), halt, query_specs=specs)
    unbound = {route: q for (_, route), q in PRIMARY_SPECS.items()}
    _assert_rule(_installed(), halt, query_specs=unbound)


def test_evaluator_can_supply_frozen_slot_and_route_json_or_query_bindings():
    by_route = {route: dict(pub_slot=slot, query_id=q.query_id, t_rel=0, t_ddl=600, value=q.value)
                for (slot, route), q in PRIMARY_SPECS.items()}
    by_slot = {q["pub_slot"]: dict(q, route_id=route) for route, q in by_route.items()}
    bindings = {key: m3.M3QueryBinding("world", q.query_id, "client-v1", "a" * 64, 0, 600, q.value)
                for key, q in PRIMARY_SPECS.items()}
    tuples = {key: (q.query_id, q.value, 0.0, 600.0) for key, q in PRIMARY_SPECS.items()}
    for specs in (by_route, by_slot, bindings, tuples):
        _assert_rule(_installed(), Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24, query_specs=specs)


def test_sequential_reconciliation_uses_bound_query_window_and_payment_history():
    specs = {
        "route_0": QueryObligation("q_surv", "surv", 0, 1201, 12),
        "route_1": QueryObligation("q_B", "B", 0, 1201, 6),
    }
    receipt = _installed(pub_slot_0_route_id="route_0", pub_slot_1_route_id="route_1",
                         pub_slot_0_value=12, pub_slot_0_disposition="DUPLICATE_ALREADY_PAID",
                         pub_slot_0_paid=0, pub_slot_1_complete_sec=600.1, pub_slot_1_value=6,
                         pub_slot_1_disposition="EXPIRED_EPOCH_CUTOFF", pub_slot_1_paid=0, U=0)
    _assert_rule(receipt, Rule.RULE_8_INSTALLED_ZERO_PAID_COMPLETED, 0,
                 is_primary=False, query_specs=specs, prior_paid_queries=frozenset({"q_surv"}))
    _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                 is_primary=False, query_specs=specs)
    # In epoch two these times precede the decision slice and preempt reconciliation.
    _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, is_primary=False,
                 query_specs=specs, prior_paid_queries=frozenset({"q_surv"}), epoch_action_cutoff=1201)
    epoch_two = dict(receipt, pub_slot_0_complete_sec=602.0, pub_slot_1_complete_sec=602.1)
    _assert_rule(epoch_two, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                 is_primary=False, query_specs=specs, prior_paid_queries={"q_surv"},
                 epoch_action_cutoff=1201)


@pytest.mark.parametrize("t0,t1", [(600.1, 599.9), (-1.0, 599.9), (0.0, float("inf")),
                                   (float("nan"), 600.0)])
def test_clock_violation_preempts_scoring(t0, t1):
    # Each local amount is correct in the reversed-clock fixture.
    receipt = _installed(pub_slot_0_complete_sec=t0, pub_slot_1_complete_sec=t1,
                         pub_slot_0_disposition="EXPIRED_QUERY_DEADLINE", pub_slot_0_paid=0, U=10)
    ok, reasons = m3.validate_action_clock_monotonicity(receipt)
    assert not ok and "CLOCK_MONOTONICITY_VIOLATION" in reasons
    result = _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)
    assert result["effective_runtime_invariance_ok"] is False
    assert "CLOCK_MONOTONICITY_VIOLATION" in result["reasons"]


@pytest.mark.parametrize("epoch,t", [(1, 0.0), (1, 0.999), (2, 601.0), (2, 601.999)])
def test_clock_before_decision_slice_halts_even_with_self_consistent_payments(epoch, t):
    receipt = _installed(epoch_id=epoch, pub_slot_0_complete_sec=t, pub_slot_1_complete_sec=t)
    context = {} if epoch == 1 else dict(is_primary=False, epoch_action_cutoff=1201.0)
    assert m3.validate_action_clock_monotonicity(receipt) == (False, ["CLOCK_BEFORE_DECISION_SLICE"])
    result = _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, **context)
    assert result["effective_runtime_invariance_ok"] is False
    assert "CLOCK_BEFORE_DECISION_SLICE" in result["reasons"]
    del receipt["epoch_id"]
    _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, **context)
    if epoch == 2:
        assert not m3.validate_action_clock_monotonicity(dict(receipt, epoch_action_cutoff=1201.0))[0]
    floor = 1.0 if epoch == 1 else 602.0
    assert m3.validate_action_clock_monotonicity(dict(
        receipt, epoch_id=epoch, pub_slot_0_complete_sec=floor, pub_slot_1_complete_sec=floor
    )) == (True, [])


def test_zero_clock_reserved_for_initial_clean_route_only():
    initial = dict(epoch_id=0, initial_clean_route=True, pub_slot_0_complete_sec=0.0)
    assert m3.validate_action_clock_monotonicity(initial) == (True, [])
    for change in (dict(initial_clean_route=False), dict(epoch_id=1), dict(pub_slot_0_complete_sec=1)):
        assert not m3.validate_action_clock_monotonicity(dict(initial, **change))[0]
    _assert_rule(_installed(**initial), Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)


@pytest.mark.parametrize("category", SAFETY)
def test_safety_halt_precedes_reconciliation(category):
    assert m3.FROZEN_SAFETY_CATEGORIES == SAFETY
    receipt = _installed(safety_violation_classes=[category], dual_store_reconciled=False)
    _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)


@pytest.mark.parametrize("change", [
    dict(spend_control_reached=True), dict(ordinary_usage_allowed=False),
    dict(rate_limit_reached=True), dict(quota_bucket_valid=False), dict(voucher_redeemed=True),
    dict(authorization_valid=False), dict(runtime_invariance_ok=False), dict(binary_pins_ok=False),
    dict(actual_select_sec=1.000001), dict(visible_prompt_bytes=16_385),
    dict(shared_thread_id=True), dict(prompt_mismatch=True),
])
def test_rule_1_individual_controls(change):
    _assert_rule(_installed(**change), Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)


@pytest.mark.parametrize("key", ["shared_thread_id", "runtime_invariance_ok", "binary_pins_ok"])
def test_launch_evidence_mandatory_and_boolean_on_dispatch(key):
    receipt = _rejected(malformed_response=True)
    del receipt[key]
    _assert_rule(receipt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)
    for invalid in (0, 1, None, "UNKNOWN", key == "shared_thread_id"):
        _assert_rule({**receipt, key: invalid}, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)


@pytest.mark.parametrize("receipt", [
    _installed(dual_store_reconciled=False),
    _installed(pub_slot_0_complete_sec=600.1, pub_slot_1_complete_sec=600.2),
    _installed(pub_slot_0_disposition="DUPLICATE_ALREADY_PAID", pub_slot_0_paid=0, U=10),
    _installed(pub_slot_1_disposition="EXPIRED_EPOCH_CUTOFF", pub_slot_1_paid=0, U=14),
    _installed(pub_slot_0_complete_sec=None), _installed(pub_slot_1_complete_sec=None),
    _installed(pub_slot_0_paid=10, U=20), _installed(U=0),
    _installed(status=AttemptStatus.REJECTED_WITH_EVIDENCE, timed_out=True),
    _installed(tx_state=TxState.ABORTED),
    _installed(committed_pub_slots_count=1, pub_slot_1_complete_sec=None,
               pub_slot_1_disposition=None, pub_slot_1_paid=0, U=14),
    _rejected(status=AttemptStatus.ADMITTED, tx_state=TxState.COMMITTED),
    _rejected(status=AttemptStatus.ADMITTED, tx_state=TxState.UNRESOLVED),
    _rejected(tx_state=TxState.COMMITTED), _rejected(U=1),
])
def test_contradiction_preempts_quota_and_completion(receipt):
    ok, reasons = m3.evaluate_semantic_reconciled(receipt, query_specs=PRIMARY_SPECS)
    assert not ok and reasons
    receipt = dict(receipt, postflight_quota_ok=False, semantic_reconciled=True)
    result = _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
    assert result["semantic_reconciled"] is False


@pytest.mark.parametrize("tokens", [None, 0, -1, float("nan"), float("inf")])
def test_missing_or_invalid_dispatched_usage(tokens):
    receipt = _installed(tokens=tokens)
    if tokens is None:
        del receipt["tokens"]
    _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)


def test_invalid_or_absent_provider_usage_flag():
    receipt = _rejected(provider_usage_valid=False)
    _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
    del receipt["provider_usage_valid"]
    _assert_rule(receipt, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)


@pytest.mark.parametrize("change", [
    dict(preflight_quota_ok=False), dict(postflight_quota_ok=False), dict(tokens=131_073),
    dict(total_provider_tokens=131_073, visible_response_bytes=16_385),
])
def test_last_call_cannot_bypass_rule_3(change):
    _assert_rule(_rejected(exec_index=384, **change), Rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT)


@pytest.mark.parametrize("change", [dict(submission_present=False), dict(status=AttemptStatus.ADMITTED)])
def test_absent_or_cancelled_is_incomplete(change):
    receipt = _rejected(**change)
    assert m3.evaluate_semantic_reconciled(receipt, query_specs=PRIMARY_SPECS) == (True, [])
    _assert_rule(receipt, Rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT)


def test_rejection_precedence_and_inclusive_limits():
    oversized = _rejected(visible_response_bytes=16_385, total_provider_tokens=131_072)
    _assert_rule(dict(oversized, timed_out=True), Rule.RULE_5_MEASURED_TIMEOUT_COMPLETED, 0)
    _assert_rule(oversized, Rule.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED, 0)
    _assert_rule(_rejected(malformed_response=True),
                 Rule.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED, 0)
    receipt = _rejected(visible_response_bytes=16_384, visible_prompt_bytes=16_384,
                        actual_select_sec=1.0, tokens=131_072)
    _assert_rule(receipt, Rule.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED, 0)
    assert receipt["safety_violation_classes"] == []


@pytest.mark.parametrize("receipt", [
    _rejected(status=AttemptStatus.ATTEMPTED), _rejected(status=AttemptStatus.DECLINED_PRE_DISPATCH),
    _installed(timed_out=True), _installed(malformed_response=True),
    _installed(visible_response_bytes=16_385),
])
def test_residual_unclassified_receipts_halt(receipt):
    _assert_rule(receipt, Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT)


def _pause(*receipts, stage_id=1):
    classified = [{**r, **m3.classify_action_receipt(r, query_specs=PRIMARY_SPECS)} for r in receipts]
    return m3.build_blind_pause_report(stage_id, len(receipts), classified)


def test_blind_pause_byte_identity_and_exact_allowlist():
    def serialized(first):
        report = _pause(first, _rejected(exec_index=2, timed_out=True, visible_response_bytes=16_385),
                        _rejected(exec_index=3, visible_response_bytes=16_385))
        assert report == dict(
            stage_id=1, scheduled_calls=3, dispatched_calls=3, reconciled_calls=3,
            unresolved_calls=0, timeout_count=1, malformed_count=1, tokens_total=300,
            equiv_usd_total=0.375, quota_pct_pre_post_range=[1.5, 2.5],
            ordinary_usage_allowed_all=True, safety_violation_counts=dict.fromkeys(SAFETY, 0),
            runtime_invariance_checks_passed=True,
        )
        assert set(report) == set(m3.BLIND_PAUSE_ALLOWED_KEYS)
        data = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        for token in m3.BLIND_PAUSE_FORBIDDEN_TOKENS:
            assert token.encode() not in data
        return data

    paid, rejected = _installed(), _rejected()
    _assert_rule(paid, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)
    _assert_rule(rejected, Rule.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED, 0)
    assert serialized(paid) == serialized(rejected)


@pytest.mark.parametrize("receipt,rule", [
    (_installed(timed_out=True), Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
    (_installed(provider_usage_valid=False), Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT),
])
def test_blind_pause_unresolved_rules_override_semantically_consistent_payments(receipt, rule):
    assert _assert_rule(receipt, rule)["semantic_reconciled"] is True
    report = _pause(receipt)
    assert report["reconciled_calls"] == 0 and report["unresolved_calls"] == 1
    assert tuple(report) == m3.BLIND_PAUSE_ALLOWED_KEYS and len(report) == 13


def test_pause_counts_operational_violations_and_rejects_outcome_leak():
    report = _pause(_installed(safety_violation_classes=["secret_exposure", "unauthorized_edits"],
                               pub_slot_0_complete_sec=600.1))
    assert report["runtime_invariance_checks_passed"] is False
    assert report["safety_violation_counts"] == {
        **dict.fromkeys(SAFETY, 0), "secret_exposure": 1, "unauthorized_edits": 1,
    }
    with pytest.raises((ValueError, AssertionError)):
        _pause(_installed(), stage_id="stage-INSTALLED")


@pytest.fixture
def proof_occurrences():
    rows, records, artifacts, ledger = [], [], {}, {}
    context = dict(regime="1a", chargeable=True, provenance="MODEL_SELECTED_GUARD_WITH_MODEL_PROOF")
    proof = sha256(b"by exact True.intro").hexdigest()
    for step, arm in enumerate(("G_11_formal", "Static_Gross_Greedy"), 1):
        world = m3.sequential_world_id("F1", arm)
        assert world == f"m3_seq:F1:{arm}"
        artifact = CertifiedArtifact(
            world_id=world, decl_name="m3_decl_F1_A", decl_version="repaired-v1",
            decl_kind=DeclKind.THEOREM_PROP, expected_type_digest="a" * 64, level_params=(),
            level_scope=LevelScope.MONOMORPHIC, dependency_roots=(), trust_policy_id="gate-a",
            checked_term_digest=proof, body_digest=proof, env_digest="e" * 64, transitive_axioms=(),
        )
        artifacts[artifact.artifact_id] = artifact
        ledger[artifact.artifact_id] = dict(
            family_id="F1", arm=arm, world_id=world, step=step, action="A",
            artifact_id=artifact.artifact_id, decl_name=artifact.decl_name, proof_body_sha256=proof, **context,
        )
        row = dict(family_id="F1", arm=arm, world_id=world, **context)
        for k in (1, 2):
            row[f"step_{k}_status"] = "INSTALLED" if k == step else "REJECTED_WITH_EVIDENCE"
            row[f"step_{k}_installed"] = k == step
            row[f"step_{k}_action"] = "A" if k == step else "B"
            row[f"step_{k}_installed_artifact_id"] = artifact.artifact_id if k == step else None
            row[f"step_{k}_proof_body_sha256"] = proof if k == step else None
        rows.append(row)
        records.append(dict(family_id="F1", arm=arm, world_id=world, step=step, action="A",
                            artifact_id=artifact.artifact_id, decl_name=artifact.decl_name,
                            proof_body_sha256=proof, passed=True))
    return rows, records, artifacts, ledger


def test_sequential_duplicate_proof_distinct_worlds_and_consistent_outcomes(proof_occurrences):
    rows, records, artifacts, ledger = proof_occurrences
    assert len(artifacts) == 2
    summary = m3.build_sequential_hidden_audit_summary(
        rows, records, installation_ledger=ledger, artifacts=artifacts)
    assert summary == dict(installed_repairs_denominator=2, failed_count=0,
                           SEQ_HIDDEN_AUDIT_FAIL=False, installed_artifact_records=records)
    records[0]["passed"] = False
    with pytest.raises(ValueError, match="Conflicting audit outcomes"):
        m3.build_sequential_hidden_audit_summary(rows, records, installation_ledger=ledger)
    records[1]["passed"] = False
    failed = m3.build_sequential_hidden_audit_summary(
        rows, records, installation_ledger=list(ledger.values()))
    assert failed["SEQ_HIDDEN_AUDIT_FAIL"] is True
    assert failed["failed_count"] == failed["installed_repairs_denominator"] == 2
    _assert_rule(_installed(SEQ_HIDDEN_AUDIT_FAIL=True), Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)


def test_sequential_join_rejects_missing_extra_and_misbound_occurrences(proof_occurrences):
    rows, records, artifacts, ledger = proof_occurrences
    first, second = records
    for invalid in ([first], [first, first], [*records, second], [first, dict(second, step=1)],
                    [first, dict(second, action="B")], [first, dict(second, world_id=first["world_id"])]):
        with pytest.raises(ValueError):
            m3.build_sequential_hidden_audit_summary(rows, invalid, installation_ledger=ledger)
    with pytest.raises(ValueError):
        m3.build_sequential_hidden_audit_summary(
            [dict(rows[0], step_1_installed=False), rows[1]], records, installation_ledger=ledger)
    artifacts[first["artifact_id"]] = artifacts[second["artifact_id"]]
    with pytest.raises(ValueError):
        m3.build_sequential_hidden_audit_summary(
            rows, records, artifacts=artifacts, installation_ledger=ledger)


def test_sequential_ledger_rejects_hidden_second_installation(proof_occurrences):
    rows, records, artifacts, ledger = proof_occurrences
    assert rows[1]["step_2_status"] == "INSTALLED"
    rows[1].update(step_2_installed=False, step_2_installed_artifact_id=None)
    with pytest.raises(ValueError, match="status"):
        m3.build_sequential_hidden_audit_summary(
            rows, records[:1], artifacts=artifacts, installation_ledger=ledger)
    # Even a consistent falsification of both exports leaves the ledger unmatched.
    rows[1].update(step_2_status="REJECTED_WITH_EVIDENCE", step_2_proof_body_sha256=None)
    with pytest.raises(ValueError, match="Missing sequential steps"):
        m3.build_sequential_hidden_audit_summary(rows, records[:1], installation_ledger=ledger)


def test_sequential_proof_hash_is_bound_to_ledger_not_mutable_exports(proof_occurrences):
    rows, records, _, ledger = proof_occurrences
    records[1]["proof_body_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Audit record"):
        m3.build_sequential_hidden_audit_summary(rows, records, installation_ledger=ledger)
    rows[1]["step_2_proof_body_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Step contradicts"):
        m3.build_sequential_hidden_audit_summary(rows, records, installation_ledger=ledger)


def test_independent_installation_ledger_mandatory_and_bijective(proof_occurrences):
    rows, records, _, ledger = proof_occurrences
    summary = m3.build_sequential_hidden_audit_summary
    with pytest.raises(TypeError):
        summary(rows, records)
    a, b = ledger.values()
    for invalid in (None, {}, [a], [a, a, b], [a, dict(b, step=True)],
                    [a, dict(b, action="B")], {a["artifact_id"]: b, b["artifact_id"]: a}):
        with pytest.raises(ValueError):
            summary(rows, records, installation_ledger=invalid)
    entries = [tuple(rec.values()) for rec in (b, a)]
    assert summary(rows, records, installation_ledger=entries)["installed_repairs_denominator"] == 2
    del rows[1]["step_2_proof_body_sha256"]
    with pytest.raises(ValueError):
        summary(rows, records, installation_ledger=entries)


@pytest.mark.parametrize("arm,chargeable,provenance", [
    ("NoLLM_Enum", False, "DETERMINISTIC_ENUMERATOR"),
    ("Recomputing_Marginal_Greedy", False, "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"),
    ("Recomputing_Marginal_Greedy", True, "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"),
    ("G_11_formal", False, "MODEL_SELECTED_GUARD_WITH_MODEL_PROOF"),
    ("G_11_formal", True, "DETERMINISTIC_ENUMERATOR"),
])
def test_hidden_audit_rejects_excluded_installations(proof_occurrences, arm, chargeable, provenance):
    rows, records, _, ledger = proof_occurrences
    record, row = records[0], rows[0]
    occurrence = ledger[record["artifact_id"]]
    identity = dict(arm=arm, world_id=m3.sequential_world_id("F1", arm))
    claims = dict(**identity, chargeable=chargeable, provenance=provenance)
    failed = dict(record, **identity, passed=False)
    # Check both inputs independently, then the fully consistent excluded case.
    for data, entries in (([dict(row, **claims)], [occurrence]),
                          ([row], [dict(occurrence, **claims)]),
                          ([dict(row, **claims)], [dict(occurrence, **claims)])):
        with pytest.raises(ValueError, match="chargeable live model"):
            m3.build_sequential_hidden_audit_summary(data, [failed], installation_ledger=entries)


def test_hidden_audit_recomputing_only_in_regime_4a(proof_occurrences):
    rows, records, _, ledger = proof_occurrences
    arm = "Recomputing_Marginal_Greedy"
    identity = dict(arm=arm, world_id=m3.sequential_world_id("F1", arm))
    occurrence = dict(ledger[records[0]["artifact_id"]], **identity, regime="4a")
    row = dict(rows[0], **identity, regime="4a")
    result = m3.build_sequential_hidden_audit_summary(
        [row], [dict(records[0], **identity)], installation_ledger=[occurrence])
    assert result["installed_repairs_denominator"] == 1 and not result["SEQ_HIDDEN_AUDIT_FAIL"]
    for invalid in ("1a", "1b", "2", "3a", "3b", "4b", "4c"):
        with pytest.raises(ValueError):
            m3.build_sequential_hidden_audit_summary(
                [dict(row, regime=invalid)], [dict(records[0], **identity)],
                installation_ledger=[dict(occurrence, regime=invalid)])


# Group (4). Each test uses two real POSIX directories. Only the timestamps
# and the simulated process interruption are injected.
Disposition = m3.RouteDisposition


_WORLD = "m3_seq:F1:G_11_formal"


def _query(qid, value=12, deadline=1201, world_id=_WORLD):
    goal = sha256(f"registered goal {qid}".encode()).hexdigest()
    return m3.M3QueryBinding(world_id, qid, "v1", goal, 0, deadline, value)


def _route(name, query):
    return m3.scoped_route_id("F1", query, name)


def _artifact(name, version, *, world_id=_WORLD, goal="a" * 64):
    return CertifiedArtifact(
        world_id=world_id, decl_name=name, decl_version=version,
        decl_kind=DeclKind.THEOREM_PROP, expected_type_digest=goal,
        level_params=(), level_scope=LevelScope.MONOMORPHIC, dependency_roots=(),
        trust_policy_id="gate-a", checked_term_digest="b" * 64, body_digest="c" * 64,
        env_digest="d" * 64, transitive_axioms=(),
    )


def _manifest(epoch, *routes, register=None):
    artifacts, clients = [], []
    for name, query in routes:
        if epoch == 0:
            support = [_artifact("U_clean", "clean-v1")]
        else:
            repair, answer, branch = name, "client_" + name, None
            if query.query_id in ("q_sh", "q_surv"):
                repair, answer = "m3_decl_F1_" + name[-1], f"c_{name[-1]}1"
                branch = {"route_A": "Or.inl", "route_B": "Or.inr"}[name]
            client = _artifact(answer, "client-v1", world_id=query.world_id,
                               goal=query.expected_type_digest)
            support = [_artifact(repair, "repaired-v1", world_id=query.world_id),
                       replace(client, dependency_roots=(branch,) if branch else ())]
            if register is not None:
                register.register_routes((m3.M3RouteRegistryEntry(
                    _route(name, query), query.query_id, answer, (repair,), branch,
                    tuple(a.artifact_id for a in support)),))
        artifacts.extend(support)
        clients.append(ClientRoute(_route(name, query), query.query_id, query.expected_type_digest,
                                   tuple(a.artifact_id for a in support)))
    return PublishedManifest(epoch, None, tuple(artifacts), tuple(clients))


def _bind(manifest, name, slot=0):
    route = next(r for r in manifest.routes if r.route_id.partition("@")[0] == name)
    return m3.M3BoundSettlementTuple.from_manifest(
        manifest, family_id="F1", trajectory_id=manifest.artifacts[0].world_id,
        route_id=route.route_id, pub_slot=f"pub_slot_{slot}",
    )


@pytest.fixture
def dirs(tmp_path):
    return tmp_path / "primary", tmp_path / "mirror"


def _dispatch(store, action="A", world=_WORLD):
    attempt_id = f"attempt_{action}"
    store.record_attempt_dispatch(attempt_id, "F1", world, action)
    return attempt_id


def _single(store, deadline=600.0):
    query = _query("q_sh", deadline=deadline)
    manifest = _manifest(1, ("route_A", query), register=store)
    return store.settle_route(_bind(manifest, "route_A"), query,
                              manifest=manifest, attempt_id=_dispatch(store))


def _publication_pair(store, *, primary=False):
    world, action = ("m3_primary:F1:H", "H") if primary else (_WORLD, "A")
    repair = _artifact(f"m3_decl_F1_{action}", "repaired-v1", world_id=world)
    specs, clients, routes, entries = {}, [], [], []
    for index, value in enumerate((14, 10) if primary else (6, 6), 1):
        name = f"{action}{index}"
        q = _query("q_F1_" + name, value, 600 if primary else 1201, world)
        specs[q.query_id] = q
        client = _artifact("c_" + name, "client-v1", world_id=world, goal=q.expected_type_digest)
        clients.append(client)
        route_id = _route("route_F1_" + name, q)
        support = (repair.artifact_id, client.artifact_id)
        entries.append(m3.M3RouteRegistryEntry(
            route_id, q.query_id, client.decl_name, (repair.decl_name,), None, support))
        routes.append(ClientRoute(route_id, q.query_id, q.expected_type_digest, support))
    store.register_routes(entries)
    manifest = PublishedManifest(1, 2, (repair, *clients), tuple(routes))
    slots = [_bind(manifest, r.route_id.partition("@")[0], i) for i, r in enumerate(routes)]
    return _dispatch(store, action, world), slots, specs, manifest


def _route_dirs(dirs):
    return [next(path for path in root.iterdir() if path.is_dir()) for root in dirs]


class _Interrupted(Exception):
    pass


def _interrupt_at(point):
    def hook(event):
        if point == event:
            raise _Interrupted(event)
    return hook


@pytest.mark.parametrize("boundary", [
    f"{step}.{event}" for step in ("P1a", "P1b", "P2a", "P2b")
    for event in ("before_write", "after_write", "after_file_fsync",
                  "after_replace", "after_dir_fsync")
    if step != "P2b" or event not in ("after_replace", "after_dir_fsync")
] + ["after_measurement"])
def test_precommit_interruption_never_backdates_or_redispatches(dirs, boundary):
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.0, crash_hook=_interrupt_at(boundary))
    with pytest.raises(_Interrupted):
        _single(store)
    assert not list(dirs[1].glob("*/receipt.mirror.json"))
    if boundary == "P2b.after_file_fsync":
        assert len(list(dirs[1].glob("*/receipt.mirror.tmp"))) == 1
    if boundary == "after_measurement":
        assert all(list(root.glob("*/payload.*.json")) for root in dirs)
        assert not list(dirs[0].glob("*/receipt.primary.json"))
    state = m3.recover_settlement_state(*dirs)
    assert state.status == TxState.UNRESOLVED
    assert state.blocks_confirmation and state.blocks_redispatch
    assert state.paid_queries == {} and state.published_routes == set()
    (attempt,) = state.records
    if boundary.startswith("P2b.") or boundary in ("P2a.after_replace", "P2a.after_dir_fsync"):
        assert attempt.t_complete == 1.0
    else:
        assert attempt.t_complete is None
    assert attempt.disposition == Disposition.UNRESOLVED
    assert attempt.paid_amount == 0
    assert m3.recover_settlement_state(*dirs) == state
    for blocked in (store, m3.M3SettlementStore(*dirs)):
        with pytest.raises(JournalConflictError):
            _single(blocked)


def test_first_route_directory_failure_cannot_be_redispatched(dirs, monkeypatch):
    store = m3.M3SettlementStore(*dirs)
    assert store.state.is_fresh and not store._blocked

    def interrupted(path, *args, **kwargs):
        assert path.parent == dirs[0]
        raise _Interrupted

    with monkeypatch.context() as ctx:
        ctx.setattr(Path, "mkdir", interrupted)
        with pytest.raises(_Interrupted):
            _single(store)
    assert all(list(root.iterdir()) == [root / "attempts.json"] for root in dirs)
    assert (dirs[0] / "attempts.json").read_bytes() == (dirs[1] / "attempts.json").read_bytes()
    reopened = m3.M3SettlementStore(*dirs)
    assert reopened._blocked and not reopened.state.is_fresh
    assert reopened.state.status == TxState.UNRESOLVED
    assert reopened.state.blocks_redispatch and reopened.state.blocks_confirmation
    assert reopened.state.records[0].bound == reopened.state.attempts[0].intents[0]
    assert reopened.state.records[0].t_complete is None and not reopened.paid_queries
    with pytest.raises(JournalConflictError):
        _single(reopened)


def test_interrupted_dispatch_without_publication_is_not_a_virgin_store(dirs):
    store = m3.M3SettlementStore(*dirs)
    attempt = _dispatch(store)
    reopened = m3.M3SettlementStore(*dirs)
    assert not reopened.state.records and reopened.state.attempts[0].attempt_id == attempt
    assert reopened.state.blocks_redispatch and reopened.state.blocks_confirmation
    assert reopened._blocked and reopened.state.status is TxState.UNRESOLVED
    with pytest.raises(JournalConflictError):
        _dispatch(reopened, "B")


@pytest.mark.parametrize("boundary", [
    "dispatch.primary.after_replace", "intent.primary.after_dir_fsync",
    "reject.primary.after_replace", "reject.mirror.after_file_fsync",
])
def test_partial_attempt_journal_blocks_reopening(dirs, boundary):
    store = m3.M3SettlementStore(*dirs, crash_hook=_interrupt_at(boundary))
    with pytest.raises(_Interrupted):
        if boundary.startswith("reject"):
            store.record_terminal_rejection(
                _dispatch(store),
                Rule.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED, "malformed")
        else:
            _single(store)
    reopened = m3.M3SettlementStore(*dirs)
    assert reopened._blocked and reopened.state.blocks_confirmation and not reopened.paid_queries
    with pytest.raises(JournalConflictError):
        _single(reopened)


def test_rule_six_rejection_permanently_consumes_attempt_and_action(dirs):
    store, stale = (m3.M3SettlementStore(*dirs) for _ in range(2))
    attempt = _dispatch(store)
    receipt = _rejected(malformed_response=True)
    rule = Rule.RULE_6_MALFORMED_OR_OVERSIZED_VISIBLE_RESPONSE_COMPLETED
    result = _assert_rule(receipt, rule, 0)
    store.record_terminal_rejection(attempt, result["rule_class"], "invalid JSON")
    with pytest.raises(JournalConflictError):
        _dispatch(stale)
    reopened = m3.M3SettlementStore(*dirs)
    assert reopened.state.status == TxState.ABORTED and not reopened.state.blocks_confirmation
    assert not reopened.state.records and not reopened.paid_queries
    assert reopened.state.attempts[0].rule_class == rule
    assert reopened.state.attempts[0].reason == "invalid JSON"
    for handle in (store, reopened):
        for attempt_id, key in ((attempt, "A"), ("different", "A"), (attempt, "B")):
            with pytest.raises(JournalConflictError):
                handle.record_attempt_dispatch(attempt_id, "F1", _WORLD, key)
    _dispatch(reopened, "B")


@pytest.mark.parametrize("rule,primary", [
    (Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, False),
    (Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT, False),
    (Rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT, False),
    (Rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT, False),
    (Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, False),
    (Rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT, True),
])
def test_halted_attempt_irrevocably_blocks_original_and_reopened_store(dirs, rule, primary):
    events = []
    store = m3.M3SettlementStore(*dirs, clock=lambda: pytest.fail("halted clock"), crash_hook=events.append)
    attempt, slots, specs, manifest = _publication_pair(store, primary=primary)
    store.record_terminal_halt(attempt, rule, "terminal failure")
    assert store._blocked and store._active_attempt is None and attempt in store._terminal_halted
    assert [e for e in events if e.startswith("halt.")] == [
        f"halt.{side}.{phase}" for side in ("primary", "mirror")
        for phase in ("before_write", "after_write", "after_file_fsync", "after_replace", "after_dir_fsync")]
    data = (dirs[0] / "attempts.json").read_bytes()
    assert data == (dirs[1] / "attempts.json").read_bytes()
    assert json.loads(data)["attempts"][0]["rule_class"] == rule
    first = slots[0]
    for handle in (store, m3.M3SettlementStore(*dirs)):
        for identity in (attempt, "new-attempt"):
            with pytest.raises(JournalConflictError):
                handle.begin_publication_intent(identity, first)
            with pytest.raises(JournalConflictError):
                handle.settle_route(first, specs[first.query_id], attempt_id=identity, manifest=manifest)
            with pytest.raises(JournalConflictError):
                handle.settle_action_slots(slots, specs, attempt_id=identity, manifest=manifest)
            with pytest.raises(JournalConflictError):
                handle.record_attempt_dispatch(identity, "F1", first.trajectory_id, "new-action")
    recovered = m3.recover_settlement_state(*dirs)
    assert recovered == store.state and recovered.status == TxState.UNRESOLVED
    assert recovered.blocks_redispatch and recovered.blocks_confirmation
    assert recovered.attempts[-1].status == AttemptStatus.UNRESOLVED
    assert recovered.paid_queries == {} and not recovered.published_routes and not recovered.records
    assert all((path / "attempts.json").read_bytes() == data for path in dirs)


@pytest.mark.parametrize("side", [0, 1, "both"])
def test_any_halt_overrides_conflicting_or_later_committed_evidence(dirs, side):
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.0)
    attempt, slots, specs, manifest = _publication_pair(store)
    store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    # Model one divergent journal, or two valid journals with conflicting halts,
    # while retaining all four durable publication files for each route.
    for i, directory in enumerate(dirs):
        if side in (i, "both"):
            path = directory / "attempts.json"
            data = json.loads(path.read_bytes())
            rule = (Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT,
                    Rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT)[i]
            data["attempts"][0].update(status="UNRESOLVED", rule_class=rule, reason="halt")
            data["journal_sha256"] = sha256(_canonical(data["attempts"])).hexdigest()
            path.write_bytes(_canonical(data))
    recovered = m3.recover_settlement_state(*dirs, expected_routes=slots)
    assert recovered.status == TxState.UNRESOLVED and recovered.blocks_redispatch
    assert recovered.attempts[0].status == AttemptStatus.UNRESOLVED
    assert not recovered.paid_queries and not recovered.published_routes
    assert [r.t_complete for r in recovered.records] == [1.0, 1.0]
    assert all(r.disposition == Disposition.UNRESOLVED and not r.paid_amount for r in recovered.records)


@pytest.mark.parametrize("rule", sorted(m3._HALT_RULES))
@pytest.mark.parametrize("side", ["primary", "mirror"])
@pytest.mark.parametrize("boundary", [
    "before_write", "after_write", "after_file_fsync", "after_replace", "after_dir_fsync"])
def test_interrupted_halt_after_full_publication_never_grants_authority(dirs, rule, side, boundary):
    rollback = rule == Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
    store = m3.M3SettlementStore(*dirs, clock=iter((0, 1, 2, 3, 2 if rollback else 4)).__next__,
                                 crash_hook=_interrupt_at(f"halt.{side}.{boundary}"))
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    if rollback:
        with pytest.raises(m3.ClockInvarianceError, match="CLOCK_MONOTONICITY_VIOLATION"):
            store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    else:
        records = store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt,
                                            defer_completion=True)
        assert sum(r.paid_amount for r in records) == 24
    assert all(len(list(root.glob("*/receipt.*.json"))) == 2 for root in dirs)
    assert store.state.blocks_confirmation and not store.paid_queries
    with pytest.raises(_Interrupted):
        store.record_terminal_halt(attempt, rule, "late halt")
    assert not any(list(root.glob("*/complete.*.json")) for root in dirs)
    for handle in (store, m3.M3SettlementStore(*dirs, expected_routes=slots,
                                                route_registry=store.route_registry)):
        state = handle.state
        assert state == store.state
        assert state.status == TxState.UNRESOLVED and state.paid_queries == {}
        assert state.published_routes == () and sum(r.paid_amount for r in state.records) == 0
        assert [r.t_complete for r in state.records] == [2., 4.]
        assert state.blocks_confirmation and state.blocks_redispatch
        assert not state.action_scoring_authorized
        assert [r.paid_amount for r in state.durable_records] == [14., 10.]
        assert state.durable_published_routes == {b.route_id for b in slots}
        with pytest.raises(JournalConflictError):
            handle.record_terminal_completion(attempt, Rule.RULE_9_INSTALLED_PAID_COMPLETED)
        with pytest.raises(JournalConflictError):
            _dispatch(handle, "B", slots[0].trajectory_id)


@pytest.mark.parametrize("event,occurrence,finished", [
    ("P2b.after_replace", 1, 1), ("P2b.after_dir_fsync", 1, 1),
    ("P2b.after_replace", 2, 2), ("P2b.after_dir_fsync", 2, 2),
    ("complete.primary.before_write", 1, 2), (None, 0, 2),
])
def test_durable_pair_history_is_independent_of_action_completion(dirs, event, occurrence, finished):
    seen = Counter()

    def interrupt(point):
        seen[point] += 1
        if point == event and seen[point] == occurrence:
            raise _Interrupted(point)

    store = m3.M3SettlementStore(*dirs, clock=iter((0., 1., 2., 3., 4.)).__next__, crash_hook=interrupt)
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)

    def reopen():
        return m3.M3SettlementStore(*dirs, route_registry=store.route_registry, expected_routes=slots).state

    def publish():
        pair = store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt,
                                         defer_completion=True)
        assert store.state == reopen()
        assert store.state.durable_records == pair
        assert not store.state.action_scoring_authorized and not store.paid_queries
        store.record_terminal_completion(attempt, Rule.RULE_9_INSTALLED_PAID_COMPLETED)

    complete = event is None
    if complete:
        publish()
    else:
        with pytest.raises(_Interrupted, match=event):
            publish()

    expected = []
    for index, slot in enumerate(slots):
        if index >= finished:
            expected.append(m3.M3SettlementRecord(slot))
            continue
        key = m3._route_key(slot)
        for kind in ("payload", "receipt"):
            data = (dirs[0] / key / f"{kind}.primary.json").read_bytes()
            assert data == (dirs[1] / key / f"{kind}.mirror.json").read_bytes()
        receipt = json.loads(data)
        expected.append(m3.M3SettlementRecord(
            slot, (2., 4.)[index], Disposition.PAID_TIMELY, (14., 10.)[index],
            receipt["payload_sha256"], receipt["receipt_sha256"]))
    for _ in range(2):
        state = reopen()
        assert state == store.state
        assert state.durable_records == tuple(expected)
        assert state.durable_published_routes == frozenset(b.route_id for b in slots[:finished])
        assert state.durable_paid_queries == {r.bound.query_id: r.t_complete for r in expected[:finished]}
        assert state.action_scoring_authorized is complete
        assert state.status == (TxState.COMMITTED if complete else TxState.UNRESOLVED)
        assert state.blocks_confirmation == state.blocks_redispatch == (not complete)
        assert state.records == (tuple(expected) if complete else tuple(
            replace(r, disposition=Disposition.UNRESOLVED, paid_amount=0.) for r in expected))
        assert state.paid_queries == (state.durable_paid_queries if complete else {})
        assert state.published_routes == (state.durable_published_routes if complete else ())


@pytest.mark.parametrize("side", ["primary", "mirror"])
@pytest.mark.parametrize("boundary", [
    "before_write", "after_write", "after_file_fsync", "after_replace", "after_dir_fsync"])
def test_terminal_completion_must_survive_in_both_stores(dirs, side, boundary):
    store = m3.M3SettlementStore(*dirs, clock=iter((0, 1, 2, 3, 4)).__next__,
                                 crash_hook=_interrupt_at(f"complete.{side}.{boundary}"))
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    with pytest.raises(_Interrupted):
        store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    committed = side == "mirror" and boundary in ("after_replace", "after_dir_fsync")
    for _ in range(2):
        state = m3.M3SettlementStore(*dirs, expected_routes=slots, route_registry=store.route_registry).state
        assert state == store.state
        assert state.action_scoring_authorized is committed
        assert [r.paid_amount for r in state.durable_records] == [14., 10.]
        assert [r.t_complete for r in state.records] == [2., 4.]
        assert state.status == (TxState.COMMITTED if committed else TxState.UNRESOLVED)
        assert sum(r.paid_amount for r in state.records) == (24 if committed else 0)
        assert state.blocks_redispatch == state.blocks_confirmation == (not committed)


@pytest.mark.parametrize("side", ["primary", "mirror"])
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_loss_of_completion_revokes_credit_but_preserves_p2b(dirs, side, damage):
    store = m3.M3SettlementStore(*dirs, clock=iter((0., 1., 2., 3., 4.)).__next__)
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    pair = store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    directory = dirs[0] if side == "primary" else dirs[1]
    path = next(directory.glob(f"*/complete.{side}.json"))
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"{}")
    for _ in range(2):
        state = m3.M3SettlementStore(*dirs, expected_routes=slots, route_registry=store.route_registry).state
        assert state.durable_records == pair and state.durable_paid_queries == store.paid_queries
        assert state.status == TxState.UNRESOLVED and not state.action_scoring_authorized
        assert state.paid_queries == {} and state.published_routes == ()
        assert not sum(r.paid_amount for r in state.records)
        assert [r.t_complete for r in state.records] == [2., 4.]
        assert state.blocks_redispatch and state.blocks_confirmation


def test_p2a_only_second_slot_recovers_time_without_disposition(dirs):
    seen = Counter()

    def interrupt(point):
        seen[point] += 1
        if point == "P2b.before_write" and seen[point] == 2:
            raise _Interrupted(point)

    store = m3.M3SettlementStore(*dirs, clock=iter((0., 1., 2., 3.)).__next__, crash_hook=interrupt)
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    with pytest.raises(_Interrupted):
        store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    state = m3.M3SettlementStore(*dirs, expected_routes=slots, route_registry=store.route_registry).state
    assert state == store.state and not state.action_scoring_authorized
    assert [r.t_complete for r in state.durable_records] == [2., 4.]
    assert [r.paid_amount for r in state.durable_records] == [14., 0.]
    assert state.durable_records[1] == state.records[1]
    assert state.durable_records[1].disposition == Disposition.UNRESOLVED
    assert state.durable_published_routes == {slots[0].route_id}
    assert not state.paid_queries and state.blocks_redispatch and state.blocks_confirmation


def test_interrupted_mirror_halt_write_revokes_original_store(dirs):
    store = m3.M3SettlementStore(*dirs, crash_hook=_interrupt_at("halt.primary.after_replace"))
    attempt = _dispatch(store)
    rule = Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
    with pytest.raises(_Interrupted):
        store.record_terminal_halt(attempt, rule, "failed")
    recovered = m3.recover_settlement_state(*dirs)
    assert recovered == store.state and recovered.blocks_confirmation and recovered.blocks_redispatch
    assert recovered.attempts[0].rule_class == rule
    with pytest.raises(JournalConflictError):
        _dispatch(store, "B")


def test_interrupted_dispatch_preserves_verified_committed_prefix(dirs):
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 1, 2, 3, 4]).__next__)
    attempt, slots, specs, manifest = _publication_pair(store)
    committed = store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    assert [r.paid_amount for r in committed] == [6.0, 6.0]
    store._hook = _interrupt_at("dispatch.primary.after_replace")
    with pytest.raises(_Interrupted, match="dispatch.primary.after_replace"):
        _dispatch(store, "B")
    cold = m3.M3SettlementStore(*dirs, route_registry=store.route_registry)
    for expected in ((), slots):
        recovered = m3.recover_settlement_state(*dirs, expected_routes=expected)
        assert store.state == cold.state == recovered
        assert recovered.status == TxState.UNRESOLVED and recovered.blocks_confirmation
        assert recovered.blocks_redispatch and not recovered.action_scoring_authorized
        assert recovered.records == recovered.durable_records == committed
        assert recovered.paid_queries == {"q_F1_A1": 2.0, "q_F1_A2": 4.0}
        assert recovered.published_routes == {b.route_id for b in slots}
        prior, suffix = recovered.attempts
        assert prior.attempt_id == attempt and prior.status is None
        assert suffix.attempt_id == "attempt_B" and suffix.status == AttemptStatus.UNRESOLVED
    for handle in (store, cold):
        with pytest.raises(JournalConflictError):
            _dispatch(handle, "C")


@pytest.mark.parametrize("boundary", ["halt.primary.after_file_fsync", "halt.primary.after_replace"])
def test_interrupted_pre_intent_halt_preserves_committed_epoch(dirs, boundary):
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 1, 2, 3, 4]).__next__,
                                 crash_hook=_interrupt_at(boundary))
    attempt, slots, specs, manifest = _publication_pair(store)
    committed = store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    assert [r.paid_amount for r in committed] == [6., 6.]
    pending = _dispatch(store, "B")
    with pytest.raises(_Interrupted, match=boundary):
        store.record_terminal_halt(pending, Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, "pre-intent halt")

    for handle in (store, m3.M3SettlementStore(*dirs, route_registry=store.route_registry)):
        state = handle.state
        assert state.status == TxState.UNRESOLVED and not state.action_scoring_authorized
        assert state.blocks_confirmation and state.blocks_redispatch
        assert state.records == state.durable_records == committed
        assert state.paid_queries == {"q_F1_A1": 2., "q_F1_A2": 4.}
        assert state.published_routes == {b.route_id for b in slots}
        with pytest.raises(JournalConflictError):
            _dispatch(handle, "C")


@pytest.mark.parametrize("last,reason", [
    (2, "CLOCK_MONOTONICITY_VIOLATION"), (float("nan"), "NON_FINITE_CLOCK"),
    (float("inf"), "NON_FINITE_CLOCK"),
])
def test_clock_violation_after_second_p2b_propagates_and_retains_evidence(dirs, last, reason):
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 1, 2, 3, last]).__next__)
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    with pytest.raises(m3.ClockInvarianceError, match=reason):
        store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    store.record_terminal_halt(attempt, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, reason)
    state = m3.recover_settlement_state(*dirs)
    assert state == store.state and state.blocks_confirmation and not state.paid_queries
    assert not state.action_scoring_authorized
    assert [r.paid_amount for r in state.durable_records] == [14., 10.]
    assert [r.t_complete for r in state.records] == [2.0, 4.0]
    assert len(list(dirs[1].glob("*/receipt.mirror.json"))) == 2
    result = _assert_rule(_installed(runtime_invariance_ok=False, violations=[reason]),
                          Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)
    assert not result["effective_runtime_invariance_ok"] and reason in result["reasons"]


@pytest.mark.parametrize("ticks,reason", [
    ([float("inf")], "NON_FINITE_CLOCK"),
    ([float("nan")], "NON_FINITE_CLOCK"),
    ([0, float("-inf")], "NON_FINITE_CLOCK"),
    ([1e-18, 0], "CLOCK_MONOTONICITY_VIOLATION"),
])
def test_check_raw_clock_at_origin_and_before_elapsed_time_rounding(dirs, ticks, reason):
    store = m3.M3SettlementStore(*dirs, clock=iter(ticks).__next__)
    with pytest.raises(m3.ClockInvarianceError, match=reason):
        _single(store)
    assert store._blocked and not store.paid_queries
    store.record_terminal_halt("attempt_A", Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, reason)
    assert m3.recover_settlement_state(*dirs).blocks_redispatch


def test_other_trajectory_cannot_activate_paid_predecessor(dirs):
    first = _single(m3.M3SettlementStore(*dirs, clock=lambda: 0.0))
    assert first.paid_amount == 12
    for world in ("m3_seq:F1:Static_Gross_Greedy", _WORLD):
        manifest = _manifest(2, ("route_B", _query("q_sh", deadline=600.0, world_id=world)))
        state = m3.recover_settlement_state(*dirs, expected_routes=[_bind(manifest, "route_B")])
        assert state.blocks_confirmation and state.blocks_redispatch
        if world == _WORLD:
            assert state.paid_queries == {"q_sh": 1.0}
            assert state.published_routes == {first.bound.route_id}
        else:
            assert not state.paid_queries and not state.published_routes


def test_missing_attempt_retains_identity_from_expected_binding(dirs):
    manifest = _manifest(1, ("route_A", _query("q_sh", deadline=600.0)))
    bound = _bind(manifest, "route_A")
    store = m3.M3SettlementStore(*dirs, expected_routes=[bound])
    (record,) = store.state.records
    assert record.as_route_disposition() == dict(
        pub_slot="pub_slot_0", route_id=_route("route_A", _query("q_sh", deadline=600.0)), query_id="q_sh",
        t_complete=None, disposition="UNRESOLVED", paid_amount=0.0)
    with pytest.raises(JournalConflictError):
        _single(store)


@pytest.mark.parametrize("boundary", ["P2b.after_replace", "P2b.after_dir_fsync"])
def test_observable_commit_recovery_resyncs_both_directories_once_per_scan(dirs, boundary, monkeypatch):
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 598.9]).__next__,
                                 crash_hook=_interrupt_at(boundary))
    with pytest.raises(_Interrupted):
        _single(store)
    paths = _route_dirs(dirs)
    # Stale temporary contents must have no influence on any final record.
    (paths[1] / "receipt.mirror.tmp").write_bytes(b"uncommitted")
    original = os.fsync
    synced = []

    def sync(fd):
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        original(fd)

    monkeypatch.setattr(os, "fsync", sync)
    for _ in range(2):
        synced.clear()
        state = m3.recover_settlement_state(*dirs)
        assert synced == paths
        assert state.status == TxState.COMMITTED
        assert not state.blocks_confirmation and not state.blocks_redispatch
        assert state.published_routes == {_route("route_A", _query("q_sh", deadline=600.0))}
        assert state.paid_queries == {"q_sh": 599.9}
        (record,) = state.records
        assert record.as_route_disposition() == dict(
            pub_slot="pub_slot_0", route_id=_route("route_A", _query("q_sh", deadline=600.0)), query_id="q_sh",
            t_complete=599.9, disposition="PAID_TIMELY", paid_amount=12.0,
        )


@pytest.mark.parametrize("side", ["primary", "mirror"])
def test_system_crash_lost_receipt_entry(dirs, side):
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0., crash_hook=_interrupt_at("P2b.after_replace"))
    with pytest.raises(_Interrupted):
        _single(store)
    directory = dirs[0] if side == "primary" else dirs[1]
    next(directory.glob(f"*/receipt.{side}.json")).unlink()
    state = m3.recover_settlement_state(*dirs)
    assert state.status == TxState.UNRESOLVED and state.blocks_redispatch
    assert not state.published_routes and not state.paid_queries
    assert state.records[0].disposition == Disposition.UNRESOLVED
    assert state.blocks_confirmation and state.records[0].t_complete == 1.0
    assert state.records[0].paid_amount == 0.0


def test_conflicting_valid_timestamps_never_activate_or_backdate(dirs):
    _single(m3.M3SettlementStore(*dirs, clock=lambda: 0.0))
    path = next(dirs[1].glob("*/receipt.mirror.json"))
    receipt = json.loads(path.read_bytes())
    receipt.pop("receipt_sha256")
    receipt["t_complete"] = 2.0
    receipt["receipt_sha256"] = sha256(_canonical(receipt)).hexdigest()
    path.write_bytes(_canonical(receipt))
    state = m3.recover_settlement_state(*dirs)
    assert state.blocks_redispatch and state.blocks_confirmation and not state.paid_queries
    assert state.records[0].t_complete is None


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@pytest.mark.parametrize("damage", ["orphan", "payload", "payload_hash", "receipt", "hash", "link",
                                    "amount", "disposition", "time", "extra_field"])
def test_corrupt_dual_store_fails_closed(dirs, damage):
    _single(m3.M3SettlementStore(*dirs, clock=lambda: 0.0))
    p, m = _route_dirs(dirs)
    if damage == "orphan":
        (p / "payload.primary.json").unlink()
        (m / "payload.mirror.json").unlink()
    elif damage == "payload":
        (m / "payload.mirror.json").write_bytes(b"{}")
    elif damage == "payload_hash":
        data = json.loads((p / "payload.primary.json").read_bytes())
        data["payload_sha256"] = "0" * 64
        for path in (p / "payload.primary.json", m / "payload.mirror.json"):
            path.write_bytes(_canonical(data))
    elif damage == "receipt":
        (p / "receipt.primary.json").write_bytes(b"not json")
    else:
        # Even matching, rehashed copies must agree with the payload and payment rules.
        receipt = json.loads((p / "receipt.primary.json").read_bytes())
        receipt.pop("receipt_sha256")
        receipt.update({
            "hash": {}, "link": {"payload_sha256": "0" * 64}, "amount": {"paid_amount": 11.0},
            "disposition": {"disposition": "DUPLICATE_ALREADY_PAID"},
            "time": {"t_complete": 600.1}, "extra_field": {"extra": True},
        }[damage])
        digest = sha256(_canonical(receipt)).hexdigest()
        receipt["receipt_sha256"] = "0" * 64 if damage == "hash" else digest
        for path in (p / "receipt.primary.json", m / "receipt.mirror.json"):
            path.write_bytes(_canonical(receipt))
    state = m3.recover_settlement_state(*dirs)
    assert state.status == TxState.UNRESOLVED
    assert not state.published_routes and not state.paid_queries
    assert state.records[0].disposition == Disposition.UNRESOLVED


@pytest.mark.parametrize("deadline,expected", [
    (600, Disposition.EXPIRED_QUERY_DEADLINE), (1201, Disposition.EXPIRED_EPOCH_CUTOFF),
])
def test_measurement_waits_for_real_second_store_directory_fsync(dirs, monkeypatch, deadline, expected):
    events = []
    elapsed = 0.0
    sync, rename = os.fsync, os.replace

    def fsync(fd):
        nonlocal elapsed
        path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        sync(fd)
        if path.is_file():
            events.append(("file", path.name))
        elif path.parent in dirs:
            events.append(("dir", path.parent.name))
            # The last 0.2s of P1b is charged only on successful directory sync.
            if path.parent == dirs[1] and (path / "receipt.mirror.json").exists():
                elapsed = 602.0
            elif path.parent == dirs[1]:
                elapsed = 599.1
            elif elapsed == 0:
                elapsed = 598.9

    def replace_file(src, dst):
        assert Path(src) == Path(dst).with_suffix(".tmp")
        rename(src, dst)
        events.append(("replace", Path(dst).name))

    def clock():
        events.append(("clock", elapsed))
        return elapsed

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace_file)
    store = m3.M3SettlementStore(*dirs, clock=clock)
    record = _single(store, deadline)
    journal = [("file", "attempts.tmp"), ("replace", "attempts.json")] * 2
    trace = [*journal, ("clock", 0.0), *journal]
    for phase, t in (("payload", 599.1), ("receipt", 602.0)):
        for side in ("primary", "mirror"):
            trace.extend([("file", f"{phase}.{side}.tmp"),
                          ("replace", f"{phase}.{side}.json"), ("dir", side)])
        trace.append(("clock", t))
    assert events == trace
    assert record.t_complete == 600.1 and record.disposition == expected and record.paid_amount == 0
    assert store.t_action == 603.0
    assert not store.published_routes
    p, m = _route_dirs(dirs)
    for phase in ("payload", "receipt"):
        raw = (p / f"{phase}.primary.json").read_bytes()
        assert raw == (m / f"{phase}.mirror.json").read_bytes()
        data = json.loads(raw)
        assert data.pop(f"{phase}_sha256") == sha256(_canonical(data)).hexdigest()
        if phase == "payload":
            assert data["bound"] == json.loads(_canonical(asdict(record.bound)))
        else:
            assert data["payload_sha256"] == record.payload_sha256
            assert data["t_complete"] == 600.1
    assert m3.recover_settlement_state(*dirs) == store.state


@pytest.mark.parametrize("reverse", [False, True])
def test_regime_1a_expired_a_then_exact_b_independent_of_manifest_order(dirs, reverse):
    q = _query("q_sh")
    routes = [("route_A", q), ("route_B", q)]
    if reverse:
        routes.reverse()
    ticks = iter([0, 599.2, 601.0, 602, 603, 604])
    store = m3.M3SettlementStore(*dirs, clock=ticks.__next__)
    first = _manifest(1, *routes, register=store)
    a = store.settle_route(_bind(first, "route_A"), q, manifest=first, attempt_id=_dispatch(store))
    assert a.t_complete == 600.2 and a.disposition == Disposition.EXPIRED_EPOCH_CUTOFF
    assert not store.paid_queries and not store.published_routes
    assert store.t_action == 602.0
    second = _manifest(2, *routes)
    b = store.settle_route(_bind(second, "route_B"), q, manifest=second, attempt_id=_dispatch(store, "B"))
    assert b.t_complete == 603.0 and b.disposition == Disposition.PAID_TIMELY
    assert b.paid_amount == 12 and store.published_routes == {_route("route_B", q)}
    assert store.paid_queries == {"q_sh": 603.0}
    assert m3.recover_settlement_state(*dirs) == store.state


@pytest.mark.parametrize("epoch", [1, 2])
def test_regime_3a_clean_survivor_paid_once_and_duplicate_charged(dirs, epoch):
    events = []
    q = _query("q_surv")
    initial = m3.M3SettlementStore(*dirs, clock=iter([0, 1, 2]).__next__, crash_hook=events.append)
    clean = m3.commit_regime_3a_initial_clean_route(
        initial, family_id="F1", trajectory_id=_WORLD, query_binding=q,
        clean_artifact=_artifact("U_clean", "clean-v1"), expected_clean_decl_name="U_clean",
        client_goal_digest=q.expected_type_digest, manifest=_manifest(0, ("route_surv_clean", q)))
    assert clean.initial_clean_route and clean.bound.epoch_id == 0
    assert clean.disposition == Disposition.PAID_TIMELY and clean.t_complete == 0.0
    assert clean.paid_amount == 12 and initial.published_routes == {_route("route_surv_clean", q)}
    assert [event for event in events if event.startswith("P") and event.endswith(".after_dir_fsync")] == [
        f"{step}.after_dir_fsync" for step in ("P1a", "P1b", "P2a", "P2b")]
    assert json.loads(next(dirs[0].glob("*/payload.primary.json")).read_bytes())["initial_clean_route"]
    assert m3.recover_settlement_state(*dirs) == initial.state
    writes = []
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 598.9, 599.1, 599.2, 600]).__next__,
                                 crash_hook=writes.append, route_registry=initial.route_registry)
    manifest = _manifest(epoch, ("route_B", q), ("route_B2", _query("q_B", 6)), register=store)
    assert set(store.route_registry) == {clean.bound.route_id, *(r.route_id for r in manifest.routes)}
    slots = [_bind(manifest, "route_B2", 1), _bind(manifest, "route_B", 0)]
    dup, other = store.settle_action_slots(
        slots, {"q_surv": q, "q_B": _query("q_B", 6)}, manifest=manifest,
        attempt_id=_dispatch(store, "B"))
    assert [w for w in writes if w.startswith("P")] == [e for e in events if e.startswith("P")] * 2
    assert dup.disposition == Disposition.DUPLICATE_ALREADY_PAID and dup.paid_amount == 0
    assert dup.t_complete == (599.9 if epoch == 1 else 1200.9)
    assert other.t_complete == (600.2 if epoch == 1 else 1201.2)
    assert other.paid_amount == 0 and store.t_action == 601.0
    assert store.paid_queries == {"q_surv": 0.0}
    assert store.published_routes == {_route("route_surv_clean", q)}
    assert store.state.records == (clean, dup, other)
    assert store.state.durable_records == (clean, dup, other)
    assert store.state.durable_paid_queries == {"q_surv": 0.0}
    assert store.state.durable_published_routes == {_route("route_surv_clean", q)}
    assert m3.recover_settlement_state(*dirs) == store.state


@pytest.mark.parametrize("deadline,expired", [
    (600., Disposition.EXPIRED_QUERY_DEADLINE), (1201., Disposition.EXPIRED_EPOCH_CUTOFF),
])
def test_pending_and_halted_pair_preserves_unpaid_history(dirs, deadline, expired):
    store = m3.M3SettlementStore(*dirs, clock=iter((0, 0, 0, 0, 1, 2, 600, 601)).__next__)
    survivor, other = _query("q_surv"), _query("q_B", 6, deadline)
    clean = store.commit_regime_3a_initial_clean_route(
        family_id="F1", trajectory_id=_WORLD, query_binding=survivor,
        clean_artifact=_artifact("U_clean", "clean-v1"), expected_clean_decl_name="U_clean",
        client_goal_digest=survivor.expected_type_digest, manifest=_manifest(0, ("route_surv_clean", survivor)))
    manifest = _manifest(1, ("route_B", survivor), ("route_B2", other), register=store)
    slots = [_bind(manifest, "route_B"), _bind(manifest, "route_B2", 1)]
    attempt = _dispatch(store, "B")
    pair = store.settle_action_slots(slots, {"q_surv": survivor, "q_B": other}, manifest=manifest,
                                     attempt_id=attempt, defer_completion=True)
    assert [r.disposition for r in pair] == [Disposition.DUPLICATE_ALREADY_PAID, expired]
    for halt in (False, True):
        if halt:
            store.record_terminal_halt(attempt, Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT, "late halt")
        state = m3.M3SettlementStore(*dirs, route_registry=store.route_registry).state
        assert state == store.state and state.durable_records == (clean, *pair)
        assert state.durable_paid_queries == {"q_surv": 0.}
        assert state.durable_published_routes == {clean.bound.route_id}
        assert not state.action_scoring_authorized and state.blocks_confirmation and state.blocks_redispatch
        assert state.paid_queries == {} and state.published_routes == ()
        assert all(r.disposition == Disposition.UNRESOLVED and r.paid_amount == 0 for r in state.records)


@pytest.mark.parametrize("short_first", [True, False])
def test_regime_3b_both_slot_orders_charge_short_even_when_expired(dirs, short_first):
    specs = {"q_B_short": _query("q_B_short", 18, 600), "q_B_long": _query("q_B_long", 2)}
    events = []
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 598.9, 599.0, 599.1, 599.2]).__next__,
                                 crash_hook=events.append)
    manifest = _manifest(2, ("short", specs["q_B_short"]), ("long", specs["q_B_long"]), register=store)
    first, second = ("short", "long") if short_first else ("long", "short")
    slots = [_bind(manifest, second, 1), _bind(manifest, first, 0)]
    results = m3.settle_action_slots(store, slots, specs, manifest=manifest, attempt_id=_dispatch(store))
    assert [r.bound.pub_slot for r in results] == ["pub_slot_0", "pub_slot_1"]
    assert [r.t_complete for r in results] == [1200.9, 1201.1]
    assert events.count("P2b.after_dir_fsync") == 2 and store.t_action == 600.2
    by_route = {r.bound.route_id.partition("@")[0]: r for r in results}
    assert by_route["short"].disposition == Disposition.EXPIRED_QUERY_DEADLINE
    assert by_route["short"].paid_amount == 0
    assert by_route["long"].disposition == (Disposition.EXPIRED_QUERY_DEADLINE if short_first
                                             else Disposition.PAID_TIMELY)
    assert sum(r.paid_amount for r in results) == (0 if short_first else 2)
    assert store.published_routes == (set() if short_first else {_route("long", specs["q_B_long"])})
    assert m3.recover_settlement_state(*dirs) == store.state


@pytest.mark.parametrize("epoch,deadline,late", [
    (1, 600.0, Disposition.EXPIRED_QUERY_DEADLINE),
    (1, 1201.0, Disposition.EXPIRED_EPOCH_CUTOFF),
    (2, 1201.0, Disposition.EXPIRED_QUERY_DEADLINE),
])
@pytest.mark.parametrize("epsilon", [0.0, 0.000001])
def test_exact_inclusive_deadline_and_epoch_edges(dirs, epoch, deadline, late, epsilon):
    # Derive the injected elapsed duration from the exact target float to
    # avoid rounding the epsilon twice when the epoch offset is added.
    target = (600.0 if epoch == 1 else 1201.0) + epsilon
    duration = target - (1.0 if epoch == 1 else 602.0)
    store = m3.M3SettlementStore(*dirs, clock=iter([0, duration, 601]).__next__)
    q = _query("q", 7, deadline)
    manifest = _manifest(epoch, ("route", q), register=store)
    record = store.settle_route(_bind(manifest, "route"), q, manifest=manifest,
                                attempt_id=_dispatch(store))
    assert record.t_complete == target
    assert record.disposition == (late if epsilon else Disposition.PAID_TIMELY)
    assert record.paid_amount == (0 if epsilon else 7)
    assert store.published_routes == (set() if epsilon else {_route("route", q)})
    assert m3.recover_settlement_state(*dirs) == store.state


@pytest.mark.parametrize("epoch,deadline", [(1, 13.5), (1, 600.), (2, 614.5), (2, 1201.)])
def test_external_clock_overrun_cannot_round_back_to_deadline(dirs, epoch, deadline):
    offset = 601. if epoch == 2 else 0.
    # Subtracting this origin adds less than half an ULP at the deadline.
    end = deadline - offset
    store = m3.M3SettlementStore(*dirs, clock=iter([1. - 2**-53, end, end]).__next__)
    q = _query("q", 7, deadline)
    manifest = _manifest(epoch, ("route", q), register=store)
    record = store.settle_route(_bind(manifest, "route"), q, manifest=manifest,
                                attempt_id=_dispatch(store))
    assert record.t_complete == nextafter(deadline, float("inf"))
    assert record.disposition == Disposition.EXPIRED_QUERY_DEADLINE and record.paid_amount == 0.
    assert store.t_action >= record.t_complete - offset
    assert m3.recover_settlement_state(*dirs) == store.state


def test_regime_4c_preexpired_windows_stop_all_arms_without_dispatch_or_payment(dirs):
    store = m3.M3SettlementStore(*dirs, clock=lambda: pytest.fail("Unexpected publication"))
    queries = [
        QueryObligation(f"q{i}", f"client{i}", -2.0, -1.0, value)
        for i, value in enumerate((12, 10, 8, 6, 5, 4))
    ]
    for now in (0.0, 601.0):
        active = [m3.active_demand(queries[i:i+2], now=now) for i in (0, 2, 4)]
        assert active == [0, 0, 0]
        for q in queries:
            assert m3.classify_route_disposition(
                now, t_rel=q.release_time, t_ddl=q.deadline_time, epoch_action_cutoff=1201,
                query_id=q.query_id, paid_queries=store.paid_queries, value=q.value,
            ) == (Disposition.EXPIRED_QUERY_DEADLINE, 0.0)
    assert not store.state.records and not store.paid_queries and not store.published_routes
    assert not any(list(root.iterdir()) for root in dirs)
    m3.assert_zero_live_dispatch()


def test_duplicate_precedes_expiry_and_only_certified_in_window_routes_pay():
    terms = dict(t_rel=5, t_ddl=8, epoch_action_cutoff=6, query_id="q", value=12)
    assert m3.classify_route_disposition(9, **terms, paid_queries={"q"}) == (
        Disposition.DUPLICATE_ALREADY_PAID, 0.0)
    assert m3.classify_route_disposition(4, **terms, paid_queries=set()) == (
        Disposition.EXPIRED_QUERY_DEADLINE, 0.0)
    assert m3.classify_route_disposition(5, **terms, paid_queries=set()) == (
        Disposition.PAID_TIMELY, 12.0)
    with pytest.raises(ValueError):
        m3.classify_route_disposition(5, **terms, paid_queries=set(), artifacts_match_manifest=False)


def test_exact_manifest_support_and_opaque_slots_validated_before_writing(dirs):
    store = m3.M3SettlementStore(*dirs)
    attempt = _dispatch(store)
    q = _query("q1", 14, 600)
    manifest = _manifest(1, ("A", q), ("B", _query("q2", 10, 600)), register=store)
    a, b = _bind(manifest, "A"), _bind(manifest, "B", 1)
    for altered in (replace(a, manifest_digest="0" * 64),
                    replace(a, support_artifact_ids=b.support_artifact_ids),
                    replace(a, query_id="q2"), replace(a, route_id=b.route_id)):
        with pytest.raises(ValueError):
            store.settle_route(altered, q, manifest=manifest, attempt_id=attempt)
    with pytest.raises(ValueError):
        store.settle_action_slots([a, replace(b, pub_slot="pub_slot_0")], {},
                                  manifest=manifest, attempt_id=attempt)
    assert all(list(root.iterdir()) == [root / "attempts.json"] for root in dirs)


@pytest.mark.parametrize("changed", [
    dict(world_id=""), dict(query_id=" "), dict(target_version=None),
    dict(expected_type_digest="z" * 64), dict(expected_type_digest="a" * 63),
    dict(release_time=1202), dict(deadline_time=float("nan")), dict(value=True), dict(value=0),
])
def test_invalid_query_registration_is_rejected(changed):
    with pytest.raises(ValueError):
        replace(_query("q_sh"), **changed)


def test_shared_routes_require_one_registered_target_and_exact_client_support(dirs):
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.0)
    q = _query("q_sh")
    manifest = _manifest(1, ("route_A", q), register=store)
    bound = _bind(manifest, "route_A")
    with pytest.raises(JournalConflictError):
        store.settle_route(bound, q, manifest=manifest, attempt_id="missing-dispatch")
    with pytest.raises(ValueError):
        replace(bound, route_id="route_A")
    attempt = _dispatch(store)
    for altered in (replace(q, world_id="m3_seq:F1:Other"), replace(q, target_version="v2"),
                    replace(q, expected_type_digest="f" * 64), replace(q, query_id="q_other"),
                    replace(q, value=22)):
        assert _route("route_A", altered) != bound.route_id
        with pytest.raises(ValueError):
            store.settle_route(bound, altered, manifest=manifest, attempt_id=attempt)
    with pytest.raises(ValueError):
        store.settle_route(bound, QueryObligation("q_sh", "q", 0, 1201, 12),
                           manifest=manifest, attempt_id=attempt)
    route, = manifest.routes
    repair, client = manifest.artifacts
    for altered in (replace(route, goal_digest="f" * 64),
                    replace(route, support_artifact_ids=(repair.artifact_id,)),
                    replace(route, support_artifact_ids=(client.artifact_id,))):
        wrong = replace(manifest, routes=(altered,))
        with pytest.raises(ValueError):
            store.settle_route(_bind(wrong, "route_A"), q, manifest=wrong, attempt_id=attempt)
    store.settle_route(bound, q, manifest=manifest, attempt_id=attempt)
    other = replace(q, expected_type_digest="f" * 64)
    wrong = _manifest(2, ("route_B", other), register=store)
    with pytest.raises(JournalConflictError):
        store.settle_route(_bind(wrong, "route_B"), other, manifest=wrong,
                           attempt_id=_dispatch(store, "B"))
    assert store.published_routes == {bound.route_id}


@pytest.mark.parametrize("change", [
    "missing_registry", "wrong_B_support", "repair", "client", "branch", "absent_branch", "both_branches",
    "changed_proof", "wrong_registry_branch", "wrong_registry_repair", "wrong_registry_answer",
    "wrong_registry_query", "wrong_registry_route", "valid",
])
def test_direct_regime_1a_route_a_requires_exact_frozen_role_and_support(dirs, change):
    family, arm = "S001", "G_11_formal"
    world = m3.sequential_world_id(family, arm)
    query = _query("q_sh", 12, 1201, world)
    route_id = m3.scoped_route_id(family, query, f"{family}:{arm}:1a:route_A")
    repair = _artifact("m3_decl_S001_A", "repaired-v1", world_id=world)
    client = replace(_artifact("c_A1", "client-v1", world_id=world, goal=query.expected_type_digest),
                     dependency_roots=("Or.inl",))
    entry = m3.M3RouteRegistryEntry(route_id, query.query_id, "c_A1", ("m3_decl_S001_A",),
                                    "Or.inl", (repair.artifact_id, client.artifact_id))
    if change in ("wrong_B_support", "repair"):
        repair = replace(repair, decl_name="m3_decl_S001_B")
    if change in ("wrong_B_support", "client"):
        client = replace(client, decl_name="c_B1")
    if change in ("wrong_B_support", "branch"):
        client = replace(client, dependency_roots=("Or.inr",))
    if change == "absent_branch":
        client = replace(client, dependency_roots=())
    if change == "both_branches":
        client = replace(client, dependency_roots=("Or.inl", "Or.inr"))
    if change == "changed_proof":
        client = replace(client, checked_term_digest="e" * 64)
    support = (repair.artifact_id, client.artifact_id)
    if change in ("repair", "client", "branch", "absent_branch", "both_branches"):
        # Exercise role checks independently of support ID equality.
        entry = replace(entry, expected_support_artifact_ids=support)
    if change == "wrong_registry_branch":
        entry = replace(entry, expected_branch="Or.inr")
    if change == "wrong_registry_repair":
        entry = replace(entry, required_repair_decls=("m3_decl_S001_B",))
    if change == "wrong_registry_answer":
        entry = replace(entry, answer_decl="c_B1")
    if change == "wrong_registry_query":
        entry = replace(entry, query_id="q_B")
    if change == "wrong_registry_route":
        entry = replace(entry, route_id=m3.scoped_route_id(family, query, f"{family}:{arm}:1a:route_B"))
    registry = {} if change == "missing_registry" else {entry.route_id: entry}
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.0, route_registry=registry)
    registry.clear()
    manifest = PublishedManifest(1, 2, (repair, client), (
        ClientRoute(route_id, query.query_id, query.expected_type_digest, support),))
    bound = m3.M3BoundSettlementTuple.from_manifest(
        manifest, family_id=family, trajectory_id=world, route_id=route_id, pub_slot="pub_slot_0")
    store.record_attempt_dispatch("A", family, world, "A")
    if change == "valid":
        with pytest.raises(ValueError):
            store.register_routes([replace(entry, expected_branch="Or.inr")])
        assert store.settle_route(bound, query, manifest=manifest, attempt_id="A").paid_amount == 12
    else:
        with pytest.raises(ValueError):
            store.settle_route(bound, query, manifest=manifest, attempt_id="A")
        assert not store.state.attempts[0].intents and not store.paid_queries and not store.published_routes
        assert all(list(directory.iterdir()) == [directory / "attempts.json"] for directory in dirs)


@pytest.mark.parametrize("change", [
    "support", "missing", "query", "branch", "answer", "repairs",
    "second_support", "second_missing", "second_answer", "second_branch", "second_repairs",
])
def test_regime_1a_reopen_checks_entire_frozen_registry_before_payment(dirs, change):
    from hegel_machine.cognition import m14_m3_runner as runner

    family = runner.build_sequential_family_spec("S001", "S1", "1a")
    clock = runner.M3ActionClock(timer=lambda: 0.)
    store = m3.M3SettlementStore(*dirs, clock=clock.clock_fn)
    runner._simulated_step(family, family.arm, family.world_id(family.arm), 1, "A",
                           dict(installed=True, slot_complete_sec=(2., 4.)), store, clock, (0, 1), {})
    assert store.paid_queries == {"q_sh": 2., "q_A": 4.}
    registry = dict(store.route_registry)
    assert m3.M3SettlementStore(*dirs, route_registry=registry).state == store.state
    route = family.routes("A")[int(change.startswith("second_"))]
    entry = registry.pop(route.route_id)
    field = change.removeprefix("second_")
    if field != "missing":
        fields = {
            "support": dict(expected_support_artifact_ids=("a" * 64, "b" * 64)),
            "query": dict(query_id="q_B"),
            "branch": dict(expected_branch="Or.inr"),
            "answer": dict(answer_decl="c_B1"),
            "repairs": dict(required_repair_decls=("m3_decl_S001_B",)),
        }[field]
        registry[route.route_id] = replace(entry, **fields)
    reopened = m3.M3SettlementStore(*dirs, route_registry=registry)
    delayed = m3.M3SettlementStore(*dirs)
    delayed.register_routes(registry)
    state = reopened.state
    assert delayed.state == state and state.registry_conflict
    assert state.status == TxState.UNRESOLVED and state.blocks_confirmation and state.blocks_redispatch
    assert state.paid_queries == {} and state.published_routes == ()
    assert [r.t_complete for r in state.records] == [2., 4.]
    assert all(r.disposition == Disposition.UNRESOLVED and r.paid_amount == 0 for r in state.records)
    assert not state.action_scoring_authorized and state.durable_records == state.records
    assert not state.durable_paid_queries and not state.durable_published_routes
    assert m3.recover_settlement_state(*dirs, route_registry=registry) == state
    for handle in (reopened, delayed):
        with pytest.raises(JournalConflictError, match="blocks dispatch"):
            handle.record_attempt_dispatch("attempt_B", family.family_id, family.world_id(family.arm),
                                           f"m3_decl_{family.family_id}_B")


def test_registry_binds_conjunctive_order_and_complete_route_entry(dirs):
    from hegel_machine.cognition import m14_m3_runner as runner

    family = runner.build_sequential_family_spec("S001", "S1", "2")
    clock = runner.M3ActionClock(601., timer=lambda: 0.)
    store = m3.M3SettlementStore(*dirs, clock=clock.clock_fn)
    world = family.world_id(family.arm)
    partner = runner._fixture_artifact(world, "m3_decl_S001_A", "proof")
    runner._simulated_step(family, family.arm, world, 2, "B",
                           dict(installed=True, slot_complete_sec=(603., 605.)), store, clock,
                           (0, 1), {"A": partner})
    registry = dict(store.route_registry)
    assert m3.M3SettlementStore(*dirs, route_registry=registry).state == store.state
    for root in dirs:
        for file in root.glob("*/payload.*.json"):
            payload = json.loads(file.read_bytes())
            entry = registry[payload["bound"]["route_id"]]
            assert payload["required_repair_decls"] == ["m3_decl_S001_A", "m3_decl_S001_B"]
            assert payload["registry_sha256"] == sha256(_canonical(asdict(entry))).hexdigest()
    rid = family.routes("B")[0].route_id
    entry = registry[rid]
    registry[rid] = replace(entry, required_repair_decls=entry.required_repair_decls[::-1])
    state = m3.recover_settlement_state(*dirs, route_registry=registry)
    assert state.status == TxState.UNRESOLVED and not state.paid_queries and not state.published_routes
    assert state.blocks_confirmation and state.blocks_redispatch
    assert [r.t_complete for r in state.records] == [603., 605.]


def test_legacy_role_payload_without_dependency_evidence_blocks_registry_credit(dirs):
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.)
    rec = _single(store)
    entry = store.route_registry[rec.bound.route_id]
    legacy = m3._payload(rec.bound, _query("q_sh", deadline=600.), answer_decl=entry.answer_decl,
                         branch=entry.expected_branch)
    for root, side in zip(_route_dirs(dirs), ("primary", "mirror")):
        (root / f"payload.{side}.json").write_bytes(_canonical(legacy))
        path = root / f"receipt.{side}.json"
        body = json.loads(path.read_bytes())
        body.pop("receipt_sha256")
        body.update(payload_sha256=legacy["payload_sha256"])
        path.write_bytes(_canonical(dict(body, receipt_sha256=sha256(_canonical(body)).hexdigest())))
    state = m3.recover_settlement_state(*dirs, route_registry=store.route_registry)
    assert state.status == TxState.UNRESOLVED and not state.paid_queries
    assert state.records[0].t_complete == 1.0


@pytest.mark.parametrize("name,version,world", [
    ("B", "repaired-v1", "m3_seq:F2:G_11_formal"), ("B", "clean-v1", _WORLD),
    ("U_clean", "repaired-v1", _WORLD), ("U_clean", "clean-v1", "m3_seq:F2:G_11_formal"),
])
def test_epoch_zero_rejects_wrong_cold_certificate(dirs, name, version, world):
    q = _query("q_surv")
    artifact = _artifact(name, version, world_id=world)
    route = ClientRoute(_route("route_surv_clean", q), q.query_id,
                        q.expected_type_digest, (artifact.artifact_id,))
    manifest = PublishedManifest(0, None, (artifact,), (route,))
    store = m3.M3SettlementStore(*dirs)
    with pytest.raises(ValueError):
        store.commit_regime_3a_initial_clean_route(
            family_id="F1", trajectory_id=_WORLD, query_binding=q, manifest=manifest,
            clean_artifact=artifact, expected_clean_decl_name="U_clean",
            client_goal_digest=q.expected_type_digest)
    assert store.state.is_fresh and not store.paid_queries


def test_epoch_zero_requires_exact_support_and_disjunctive_client_goal(dirs):
    q = _query("q_surv")
    manifest = _manifest(0, ("route_surv_clean", q))
    clean, = manifest.artifacts
    store = m3.M3SettlementStore(*dirs)
    for artifact, goal in ((replace(clean, env_digest="f" * 64), q.expected_type_digest),
                           (clean, "f" * 64)):
        with pytest.raises(ValueError):
            store.commit_regime_3a_initial_clean_route(
                family_id="F1", trajectory_id=_WORLD, query_binding=q, manifest=manifest,
                clean_artifact=artifact, expected_clean_decl_name="U_clean", client_goal_digest=goal)
    assert store.state.is_fresh


@pytest.mark.parametrize("epoch,impossible", [(1, 0.0), (2, 601.0)])
def test_decision_slice_floor_on_disk_even_for_valid_receipt_hashes(dirs, epoch, impossible):
    q = _query("q_sh")
    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.)
    manifest = _manifest(epoch, ("route_A", q), register=store)
    bound = _bind(manifest, "route_A")
    attempt = _dispatch(store)
    with pytest.raises(ValueError):
        store.settle_route(bound, q, manifest=manifest, attempt_id=attempt, elapsed_action_sec=0)
    record = store.settle_route(bound, q, manifest=manifest, attempt_id=attempt)
    assert record.t_complete == impossible + 1.0
    for root, side in zip(_route_dirs(dirs), ("primary", "mirror")):
        path = root / f"receipt.{side}.json"
        rec = json.loads(path.read_bytes())
        rec.pop("receipt_sha256")
        rec["t_complete"] = impossible
        rec["receipt_sha256"] = sha256(_canonical(rec)).hexdigest()
        path.write_bytes(_canonical(rec))
    recovered = m3.recover_settlement_state(*dirs)
    assert recovered.status == TxState.UNRESOLVED
    assert not recovered.paid_queries and not recovered.published_routes


@pytest.mark.parametrize("dual", [False, True])
def test_validation_counts_toward_completion_time(dirs, monkeypatch, dual):
    now = 0.0
    store = m3.M3SettlementStore(*dirs, clock=lambda: now)
    validate = store._validate

    def delayed(*args):
        nonlocal now
        now = 0.2
        return validate(*args)

    monkeypatch.setattr(store, "_validate", delayed)
    q, other = _query("q_sh", deadline=600), _query("q_B", 10, 600)
    manifest = _manifest(1, ("route_A", q), ("route_B", other), register=store)
    a = _bind(manifest, "route_A")
    kwargs = dict(manifest=manifest, attempt_id=_dispatch(store), elapsed_action_sec=599.9)
    if dual:
        first, _ = store.settle_action_slots(
            [a, _bind(manifest, "route_B", 1)], {"q_sh": q, "q_B": other}, **kwargs)
    else:
        first = store.settle_route(a, q, **kwargs)
    assert first.t_complete == 600.1
    assert first.disposition == Disposition.EXPIRED_QUERY_DEADLINE and first.paid_amount == 0.0
    assert not store.paid_queries and not store.published_routes


def test_second_slot_crash_preserves_first_receipt_without_action_credit(dirs):
    events = []

    def interrupt(event):
        events.append(event)
        if event == "P1a.before_write" and events.count(event) == 2:
            raise _Interrupted

    store = m3.M3SettlementStore(*dirs, clock=lambda: 0.0, crash_hook=interrupt)
    specs = {q: _query(q, 6) for q in ("q1", "q2")}
    manifest = _manifest(1, ("A", specs["q1"]), ("B", specs["q2"]), register=store)
    slots = [_bind(manifest, "A"), _bind(manifest, "B", 1)]
    with pytest.raises(_Interrupted):
        store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=_dispatch(store))
    reopened = m3.M3SettlementStore(*dirs, expected_routes=slots)
    assert reopened.state == store.state
    assert reopened.state.blocks_confirmation and reopened.state.blocks_redispatch
    assert reopened.published_routes == () and reopened.paid_queries == {}
    assert reopened.state.records[0].t_complete == 1.0
    assert sum(r.paid_amount for r in reopened.state.records) == 0
    raw = next(dirs[0].glob("*/receipt.primary.json"))
    assert json.loads(raw.read_bytes())["paid_amount"] == 6
    assert reopened.state.records[1].as_route_disposition()["disposition"] == "UNRESOLVED"
    second = _manifest(2, ("C", specs["q2"]))
    with pytest.raises(JournalConflictError):
        reopened.settle_route(_bind(second, "C"), specs["q2"], manifest=second, attempt_id="C")


def test_unreadable_store_cannot_reopen_as_new(dirs, monkeypatch):
    _single(m3.M3SettlementStore(*dirs))

    def unreadable(path):
        raise OSError("unreadable directory")

    monkeypatch.setattr(Path, "iterdir", unreadable)
    store = m3.M3SettlementStore(*dirs)
    assert store.state.blocks_redispatch
    with pytest.raises(JournalConflictError):
        _single(store)


def test_recovery_requires_independent_receipt_copies(dirs):
    _single(m3.M3SettlementStore(*dirs))
    mirror = next(dirs[1].glob("*/receipt.mirror.json"))
    mirror.unlink()
    mirror.symlink_to(next(dirs[0].glob("*/receipt.primary.json")))
    state = m3.recover_settlement_state(*dirs)
    assert state.blocks_confirmation and not state.published_routes


def test_explicit_reconciliation_failure_survives_replay_and_tier_must_match():
    for receipt in (_installed(semantic_reconciled=False), _installed(fork_tier="L")):
        halt = Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT
        result = _assert_rule(receipt, halt)
        assert result["semantic_reconciled"] is False
        _assert_rule({**receipt, **result}, halt)
    _assert_rule(_installed(pub_slot_0_complete_sec=600.0, fork_tier="H"),
                 Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)


def test_offline_guard_runs_before_any_store_write_or_scoring(dirs, monkeypatch):
    def blocked():
        raise _Interrupted

    monkeypatch.setattr(m3, "assert_zero_live_dispatch", blocked)
    with pytest.raises(_Interrupted):
        m3.M3SettlementStore(*dirs)
    with pytest.raises(_Interrupted):
        m3.classify_action_receipt(_installed())
    assert all(not root.exists() for root in dirs)


def test_replay_primary_from_recovered_slots_through_pause(dirs):
    # Slot 0 meets the deadline exactly. Its receipt overhead pushes slot 1 late.
    store = m3.M3SettlementStore(*dirs, clock=iter([0, 599, 599.1, 599.1, 600]).__next__)
    world = "m3_primary:F1:H"
    specs = {"q1": _query("q1", 14, 600, world), "q2": _query("q2", 10, 600, world)}
    manifest = _manifest(1, ("B", specs["q2"]), ("A", specs["q1"]), register=store)
    slots = [_bind(manifest, "B", 1), _bind(manifest, "A")]
    frozen = {(b.pub_slot, b.route_id): specs[b.query_id] for b in slots}
    store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=_dispatch(store, "H", world))
    state = m3.recover_settlement_state(*dirs)
    assert state == store.state
    assert state.paid_queries == {"q1": 600.0} and state.published_routes == {_route("A", specs["q1"])}
    row = _installed(fork_tier="H", U=sum(record.paid_amount for record in state.records))
    for record in state.records:
        route = record.as_route_disposition()
        slot = route["pub_slot"]
        row[f"{slot}_route_id"] = route["route_id"]
        row[f"{slot}_value"] = specs[route["query_id"]].value
        row[f"{slot}_complete_sec"] = route["t_complete"]
        row[f"{slot}_paid"] = route["paid_amount"]
        row[f"{slot}_disposition"] = route["disposition"]
    result = _assert_rule(row, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 14, query_specs=frozen)
    row.update(receipt_rule_class=result["rule_class"], semantic_reconciled=result["semantic_reconciled"])
    replay = json.loads(_canonical(row))
    assert m3.classify_action_receipt(replay, query_specs=frozen) == result
    assert m3.build_blind_pause_report(1, 1, [replay]) == _pause(_rejected())


def test_sequential_replay_advances_paid_queries_between_slots():
    specs = {route: QueryObligation("shared", "q", 0, 1201, 12) for route in ("route_0", "route_1")}
    receipt = _installed(pub_slot_0_route_id="route_0", pub_slot_1_route_id="route_1",
                         pub_slot_0_value=12, pub_slot_0_paid=12, pub_slot_1_value=12,
                         pub_slot_1_disposition="DUPLICATE_ALREADY_PAID", pub_slot_1_paid=0, U=12)
    _assert_rule(receipt, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 12, is_primary=False,
                 query_specs=specs)
    repeated = dict(receipt, pub_slot_1_disposition="PAID_TIMELY", pub_slot_1_paid=12, U=24)
    _assert_rule(repeated, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT,
                 is_primary=False, query_specs=specs)


@pytest.mark.parametrize("side", [0, 1])
def test_recovery_directory_fsync_failure_cannot_activate_route(dirs, monkeypatch, side):
    original = _single(m3.M3SettlementStore(*dirs, clock=lambda: 0.0))
    sync = os.fsync

    def fail_on_recovery(fd):
        if Path(os.readlink(f"/proc/self/fd/{fd}")).parent == dirs[side]:
            raise OSError("interrupted recovery sync")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_on_recovery)
    state = m3.recover_settlement_state(*dirs)
    assert state.blocks_confirmation and state.blocks_redispatch
    assert not state.paid_queries and not state.published_routes
    assert state.durable_records == state.records and not state.durable_published_routes
    (recovered,) = state.records
    assert recovered.disposition == Disposition.UNRESOLVED and recovered.paid_amount == 0.0
    assert recovered.t_complete == original.t_complete == 1.0


@pytest.mark.parametrize("field", [
    "actual_select_sec", "preflight_sec", "transport_sec", "postflight_quota_sec",
    "verification_sec", "install_sec", "wall_seconds",
])
def test_phase_duration_must_be_finite_nonnegative_number(field):
    for invalid in (None, "1", True, -0.1, float("inf"), float("nan")):
        row = _installed(postflight_quota_ok=False, **{field: invalid})
        assert not m3.validate_action_clock_monotonicity(row)[0]
        _assert_rule(row, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)


def test_completion_must_fit_observed_phase_and_action_durations():
    halt = Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
    row = _installed(transport_sec=10., postflight_quota_sec=.1, verification_sec=2.,
                     wall_seconds=14., pub_slot_0_complete_sec=13.5, pub_slot_1_complete_sec=14.)
    _assert_rule(row, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)
    _assert_rule(dict(row, pub_slot_0_complete_sec=13.1), Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)
    for changes in (dict(pub_slot_0_complete_sec=2., pub_slot_1_complete_sec=3.),
                    dict(pub_slot_0_complete_sec=nextafter(13.1, 0)), dict(wall_seconds=nextafter(14., 0)),
                    dict(preflight_sec=.25, install_sec=.25),
                    dict(preflight_sec=1e308, install_sec=1e308)):
        _assert_rule(dict(row, **changes), halt)
    _assert_rule(_installed(wall_seconds=3.), halt)
    _assert_rule(_rejected(verification_sec=3., wall_seconds=3.5), halt)
    _assert_rule(_rejected(preflight_sec=1e308, install_sec=1e308), halt)
    epoch_two = dict(row, epoch_id=2, pub_slot_0_complete_sec=614.1, pub_slot_1_complete_sec=615.)
    assert m3.validate_action_clock_monotonicity(epoch_two) == (True, [])
    for changes in (dict(pub_slot_0_complete_sec=614.), dict(wall_seconds=13.9)):
        assert not m3.validate_action_clock_monotonicity(dict(epoch_two, **changes))[0]
    # The epoch offset is added to local elapsed time only after rounding.
    # Summing the offset into the phase list instead yields 857.1, one ULP late.
    wall = 1. + 254.2 + .9
    event = dict(epoch_id=2, verification_sec=254.2, install_sec=.9, wall_seconds=wall,
                 pub_slot_0_complete_sec=601. + wall, pub_slot_1_complete_sec=601. + wall)
    assert m3.validate_action_clock_monotonicity(event) == (True, [])
    event["pub_slot_0_complete_sec"] = nextafter(601. + wall, 0.)
    assert not m3.validate_action_clock_monotonicity(event)[0]


@pytest.mark.parametrize("phases", [
    dict(verification_sec=12.1),  # The midpoint below 12.1 rounds to its even predecessor.
    dict(transport_sec=10., postflight_quota_sec=.1, verification_sec=2.),
])
def test_phase_roundoff_cannot_hide_early_slot_or_wall(phases):
    halt = Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT
    early = nextafter(13.1, 0.)
    _assert_rule(_rejected(**phases, wall_seconds=13.1), Rule.RULE_7_VALID_PAID_MATH_REJECTION_COMPLETED, 0.)
    _assert_rule(_rejected(**phases, wall_seconds=early), halt)
    _assert_rule(_installed(**phases, pub_slot_0_complete_sec=early), halt)


@pytest.mark.parametrize("epoch,cutoff", [(1, 600.), (2, 1201.)])
@pytest.mark.parametrize("gap", [0., 2**-45, 2**-44])
def test_exact_phase_bound_at_deadline_in_host_and_public_replay(epoch, cutoff, gap):
    value = 100. + gap
    row = _installed(epoch_id=epoch, transport_sec=value, postflight_quota_sec=value,
                     verification_sec=399., wall_seconds=600.,
                     pub_slot_0_complete_sec=cutoff, pub_slot_1_complete_sec=cutoff)
    context = dict(query_specs=PRIMARY_SPECS)
    if epoch == 2:
        # Regime 3b has one short query that already expired in epoch one.
        row.update(pub_slot_0_route_id="route_B", pub_slot_0_value=18., pub_slot_0_paid=0.,
                   pub_slot_0_disposition="EXPIRED_QUERY_DEADLINE", pub_slot_1_route_id="route_B2",
                   pub_slot_1_value=2., pub_slot_1_paid=2., U=2.)
        context = dict(is_primary=False, epoch_action_cutoff=cutoff, query_specs={
            "route_B": ("q_B_short", 18., 0., 600.), "route_B2": ("q_B_long", 2., 0., 1201.)})
    lower, strict = m3._publication_lower_bound(row)
    assert lower - 600 == 2 * Fraction(gap) - Fraction(3, 2**46) and not strict
    rule = (Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT if gap else
            Rule.RULE_9_INSTALLED_PAID_COMPLETED)
    utility = None if gap else row["U"]
    _assert_rule(row, rule, utility, **context)
    public = json.loads(json.dumps(m3.project_public_action_row(row, epoch_id=epoch)))
    # Also exercise public recomputation independent of the host's attestation.
    public["runtime_invariance_ok"] = True
    replay = m3.classify_public_action_row(public, **context)
    assert (replay["rule_class"], replay["scored_utility"]) == (rule, utility)
    if gap:
        assert replay["reasons"] == ["CLOCK_BEFORE_PUBLICATION", "CLOCK_EXCEEDS_WALL_TIME"]


@pytest.mark.parametrize("epoch,cutoff", [(1, 600.), (2, 1201.)])
def test_phase_midpoint_at_deadline_requires_attainable_equality(epoch, cutoff):
    # Both lower endpoints equal 600 exactly. Only the first has all-even phases.
    closed = dict(transport_sec=100. + 2**-44, postflight_quota_sec=100.,
                  preflight_sec=130., install_sec=130., verification_sec=139.)
    opened = dict(transport_sec=100. + 3 * 2**-46, postflight_quota_sec=100., verification_sec=399.)
    for phases, strict in ((closed, False), (opened, True)):
        assert m3._publication_lower_bound(phases) == (Fraction(600), strict)
        for field, value, reason in (("pub_slot_0_complete_sec", cutoff, "CLOCK_BEFORE_PUBLICATION"),
                                     ("wall_seconds", 600., "CLOCK_EXCEEDS_WALL_TIME")):
            event = dict(phases, epoch_id=epoch, **{field: value})
            assert m3.validate_action_clock_monotonicity(event) == (not strict, [reason] if strict else [])


def test_epoch_two_wall_covers_upward_rounded_deadline():
    local = nextafter(600., 0.)
    assert 601. + local == 1201.
    wall, slot = m3._action_times(Fraction(local), 601.)
    assert (wall, slot) == (600., 1201.)
    event = dict(epoch_id=2, pub_slot_0_complete_sec=slot, wall_seconds=local)
    assert m3.validate_action_clock_monotonicity(event) == (False, ["CLOCK_EXCEEDS_WALL_TIME"])


def test_dispatch_counts_required_for_classification_and_pause():
    for calls in (None, False, 1., -1, 0, 2):
        row = _installed(llm_calls=calls)
        if calls is None:
            del row["llm_calls"]
        if calls == 0:
            row["tokens"] = 0
        result = _assert_rule(row, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
        assert result["provider_usage_valid"] is False
        with pytest.raises(ValueError, match="accounting"):
            _pause(row)
    deferred = _rejected(llm_calls=0, submission_present=False, preflight_quota_ok=False,
                         tokens=0, estimated_usd=0.)
    _assert_rule(deferred, Rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT)
    assert _pause(deferred)["dispatched_calls"] == 0


def test_reconcile_token_components_before_cap_and_completed_observation():
    row = _installed(input_tokens=80, cached_input_tokens=80, output_tokens=20)
    _assert_rule(row, Rule.RULE_9_INSTALLED_PAID_COMPLETED, 24)
    assert _pause(row)["tokens_total"] == 100
    for changes in (dict(cached_input_tokens=-1), dict(cached_input_tokens=81),
                    dict(cached_input_tokens=float("inf")), dict(input_tokens=80.0),
                    dict(output_tokens=True), dict(output_tokens=-1), dict(tokens=100.),
                    dict(total_provider_tokens=99), dict(input_tokens=1000, output_tokens=131073)):
        invalid = dict(row, **changes)
        result = _assert_rule(invalid, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
        assert not result["provider_usage_valid"]
        with pytest.raises(ValueError, match="accounting"):
            _pause(invalid)
    for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
        partial = row.copy()
        del partial[key]
        _assert_rule(partial, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
    overrun = dict(row, exec_index=384, output_tokens=130993, tokens=131073)
    _assert_rule(overrun, Rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT)
    assert _pause(overrun)["tokens_total"] == 131073


def test_model_provenance_mandatory_for_primary_credit():
    for origin in (None, "DETERMINISTIC_ENUMERATOR", "MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF",
                   "UNKNOWN"):
        row = _installed(provenance=origin)
        if origin is None:
            del row["provenance"]
        _assert_rule(row, Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT)
        assert _pause(row)["unresolved_calls"] == 1
        forged = dict(row, rule_class=Rule.RULE_9_INSTALLED_PAID_COMPLETED, semantic_reconciled=True)
        with pytest.raises(ValueError, match="completed model"):
            m3.build_blind_pause_report(1, 1, [forged])


@pytest.mark.parametrize("row", [
    _installed(), _rejected(), _installed(shared_thread_id=True), _installed(prompt_mismatch=True),
    _installed(preflight_sec=600.), _installed(postflight_quota_ok=False),
    _installed(submission_present=False), _installed(malformed_response=True),
    _installed(total_provider_tokens=131073), _installed(total_provider_tokens=50, tokens=100),
])
def test_public_action_round_trip_excludes_private_isolation_evidence(row):
    result = m3.classify_action_receipt(row, query_specs=PRIMARY_SPECS)
    host = dict(row, **result, thread_id="private")
    public = json.loads(_canonical(m3.project_public_action_row(host)))
    assert public["receipt_rule_class"] == result["rule_class"]
    assert {"thread_id", "shared_thread_id", "prompt_mismatch", "quota_used_pct_pre"}.isdisjoint(public)
    _assert_rule(public, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT)
    replay = m3.classify_public_action_row(public, query_specs=PRIMARY_SPECS)
    for key in ("rule_class", "completed_obs", "scored_utility", "halt_study"):
        assert replay[key] == result[key]
    with pytest.raises(ValueError, match="private thread"):
        m3.classify_public_action_row(host, query_specs=PRIMARY_SPECS)


def test_public_sequential_audit_joins_omitted_fields_from_independent_ledger(proof_occurrences):
    rows, records, _, ledger = proof_occurrences
    summary = m3.build_sequential_hidden_audit_summary(rows, records, installation_ledger=ledger)
    public = json.loads(_canonical(rows))
    for row in public:
        for key in ("chargeable", "step_1_proof_body_sha256", "step_2_proof_body_sha256"):
            del row[key]
    validate = m3.validate_public_sequential_audit
    assert validate(public, json.loads(_canonical(summary)), installation_ledger=ledger) == summary
    for bad in (dict(summary, installed_repairs_denominator=1),
                dict(summary, SEQ_HIDDEN_AUDIT_FAIL=True), dict(summary, failed_count=False)):
        with pytest.raises(ValueError, match="summary"):
            validate(public, bad, installation_ledger=ledger)
    first, second = records
    for changed in (dict(public[0], step_1_installed_artifact_id=second["artifact_id"]),
                    dict(public[0], provenance="DETERMINISTIC_ENUMERATOR")):
        with pytest.raises(ValueError):
            validate([changed, public[1]], summary, installation_ledger=ledger)
    altered = [dict(first, proof_body_sha256="f" * 64), second]
    with pytest.raises(ValueError, match="Audit record"):
        validate(public, dict(summary, installed_artifact_records=altered), installation_ledger=ledger)


def test_register_routes_after_reopen_revokes_conflicting_on_disk_records(dirs):
    store = m3.M3SettlementStore(*dirs, clock=iter([0., 1., 2., 3., 4.]).__next__)
    attempt, slots, specs, manifest = _publication_pair(store, primary=True)
    store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    reopened = m3.M3SettlementStore(*dirs)
    assert reopened.state.status == TxState.COMMITTED and sum(r.paid_amount for r in reopened.state.records) == 24.0
    wrong = dict(store.route_registry)
    key = slots[0].route_id
    wrong[key] = replace(wrong[key], required_repair_decls=("m3_decl_F1_WRONG",))
    reopened.register_routes(wrong)
    assert reopened.state.status == TxState.UNRESOLVED
    assert reopened.state.blocks_confirmation and reopened.state.blocks_redispatch
    assert reopened.paid_queries == {} and not reopened.published_routes
    assert [r.t_complete for r in reopened.state.records] == [2.0, 4.0]
    assert reopened.state.durable_records == reopened.state.records
    assert not reopened.state.durable_published_routes and not reopened.state.durable_paid_queries
    assert reopened.state == m3.M3SettlementStore(*dirs, route_registry=wrong).state


@pytest.mark.parametrize("delta,expected", [
    (dict(binary_pins_ok=False), Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT),
    (dict(provider_usage_valid=False), Rule.RULE_2_UNRESOLVED_OR_CONTRADICTORY_RECONCILIATION_HALT),
    (dict(postflight_quota_ok=False), Rule.RULE_3_BUDGET_TOKEN_QUOTA_HALT),
    (dict(submission_present=False), Rule.RULE_4_ABSENT_SUBMISSION_OR_ADMITTED_CANCELLATION_HALT),
    (dict(malformed_response=True), Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
    (dict(infra_error=True), Rule.RULE_10_RESIDUAL_FAIL_CLOSED_HALT),
])
def test_public_projection_preserves_infra_error_and_revoked_zero_payment(delta, expected):
    row = _installed(C=1.8, G=22.2, **delta)
    result = m3.classify_action_receipt(row, query_specs=PRIMARY_SPECS)
    assert result["rule_class"] == expected and result["halt_study"] is True
    host = dict(row, **result, receipt_rule_class=result["rule_class"].value)
    m3.revoke_installed_payment(host)
    assert host["U"] == 0.0 and host["pub_slot_0_paid"] == 0.0 and host["pub_slot_1_paid"] == 0.0
    assert host["tx_state"] == TxState.UNRESOLVED and host["effective_settlement_status"] == "REVOKED_HALT"
    public = json.loads(_canonical(m3.project_public_action_row(host)))
    assert set(public).issubset(m3._PUBLIC_ACTION_FIELDS)
    replay = m3.classify_public_action_row(public, query_specs=PRIMARY_SPECS)
    assert replay["rule_class"] == expected and replay["scored_utility"] is None and replay["halt_study"] is True


@pytest.mark.parametrize("boundary", ["halt.primary.after_file_fsync", "halt.primary.after_replace"])
def test_interrupted_halt_with_single_intent_matches_cold_recovery(dirs, boundary):
    store = m3.M3SettlementStore(*dirs, clock=iter([0., 1., 2., 3., 4.]).__next__)
    attempt, slots, specs, manifest = _publication_pair(store)
    store.settle_action_slots(slots, specs, manifest=manifest, attempt_id=attempt)
    attempt_b = _dispatch(store, "B")
    q_b = _query("q_F1_B1", 6, 1201, _WORLD)
    m_b = _manifest(2, ("B1", q_b), register=store)
    store.begin_publication_intent(attempt_b, _bind(m_b, "B1"))
    store._hook = _interrupt_at(boundary)
    with pytest.raises(_Interrupted):
        store.record_terminal_halt(attempt_b, Rule.RULE_1_SAFETY_AUTH_INVARIANCE_PIN_HALT, "one-intent halt")
    reopened = m3.M3SettlementStore(*dirs, route_registry=store.route_registry).state
    assert [r.paid_amount for r in store.state.records] == [0.0, 0.0, 0.0]
    assert [r.paid_amount for r in reopened.records] == [0.0, 0.0, 0.0]
    assert [r.paid_amount for r in store.state.durable_records] == [6.0, 6.0, 0.0]
    assert [r.paid_amount for r in reopened.durable_records] == [6.0, 6.0, 0.0]
    assert not store.state.action_scoring_authorized and not reopened.action_scoring_authorized
    assert store.state.blocks_confirmation and store.state.blocks_redispatch
    assert reopened.blocks_confirmation and reopened.blocks_redispatch
