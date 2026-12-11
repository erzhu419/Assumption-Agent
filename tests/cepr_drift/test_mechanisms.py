from dataclasses import replace

import pytest

from cepr_drift.blanket import (
    compute_dependency_blanket,
    extract_ast_impact_edges,
    extract_resource_incidence_edges,
)
from cepr_drift.guard_support import (
    build_support_envelope,
    classify_three_way_routing,
    evaluate_guard,
    induce_guard,
)
from cepr_drift.sandbox import SandboxBundle, code_sha256
from cepr_drift.screening import (
    check_feasible_twin_soundness,
    check_slice_identifiability,
    check_structural_violation_trigger,
)
from cepr_drift.types import (
    GuardClause, HypothesisNode, LogicalGuard, ObservableContext, ProbeReceipt,
    VerifierVerdict, WithdrawalTicket, canonical_sha256, validate_withdrawal_ticket,
)


def verdict(passed=True, score=1.0, signatures=()):
    return VerifierVerdict(True, (), score, passed, signatures, "observed")


def receipts():
    passed = verdict()
    failed = verdict(False, 0.5, ("interaction",))
    def make(version, batch, result, step):
        codes = {k: canonical_sha256([version, k]) for k in ("a", "b")}
        nodes = {k: k + "-" + version for k in codes}
        return ProbeReceipt.create(canonical_sha256([nodes, codes]), canonical_sha256(codes), batch,
                                   result, step, codes, nodes)
    return [make("prior", "separable", passed, 1), make("prior", "separable", passed, 2),
            make("prior", "coupled", failed, 2), make("rewire", "coupled", passed, 2)]


def ticket_and_store(entries):
    return (WithdrawalTicket.create(("a", "b"), *(r.receipt_id for r in entries), step_idx=2),
            {r.receipt_id: r for r in entries})


def test_four_way_ticket_admits_genuine_scientific_withdrawal():
    assert validate_withdrawal_ticket(*ticket_and_store(receipts())) == (True, "ok")


@pytest.mark.parametrize("unchanged", [("a",), ("a", "b")])
def test_fresh_receipt_ids_cannot_withdraw_unchanged_members(unchanged):
    entries = receipts()
    old, new = entries[2:]
    codes = {k: old.component_digests[k] if k in unchanged else digest
             for k, digest in new.component_digests.items()}
    nid = canonical_sha256([new.component_node_ids, codes])
    entries[3] = ProbeReceipt.create(nid, new.node_digest, new.input_digest, new.verdict,
                                     new.step_idx, codes, new.component_node_ids)
    assert validate_withdrawal_ticket(*ticket_and_store(entries)) == (False, "identical_replacement_cut")


def test_withdrawal_checks_the_named_component_against_its_deployed_source():
    entries, blobs, provenance = [], {}, {}
    for i, template in enumerate(receipts()):
        bundle = {k: f"def apply_{k}(): return {int(i == 3)}" for k in ("a", "b")}
        codes = {k: code_sha256(source) for k, source in bundle.items()}
        blobs.update({codes[k]: source for k, source in bundle.items()})
        ids = template.component_node_ids
        nid, digest = canonical_sha256([ids, codes]), canonical_sha256(bundle)
        entries.append(ProbeReceipt.create(nid, digest, template.input_digest, template.verdict,
                                           template.step_idx, codes, ids))
        provenance[nid] = {"component_node_ids": ids, "component_digests": codes, "bundles": {digest: bundle}}
    ticket, store = ticket_and_store(entries)
    assert validate_withdrawal_ticket(ticket, store, blobs, node_provenance=provenance) == (True, "ok")
    new = entries[-1]
    blobs[new.component_digests["a"]] = "def apply_a(): return 0"
    assert validate_withdrawal_ticket(ticket, store, blobs) == (False, "backing_source_digest_mismatch")

    # Reissue a consistent bundle hash and receipt, retaining forged per-component claims.
    snapshot = provenance[new.node_id]
    actual = dict(snapshot["bundles"][new.node_digest], a=blobs[new.component_digests["a"]])
    digest = canonical_sha256(actual)
    snapshot["bundles"][digest] = actual
    entries[-1] = ProbeReceipt.create(new.node_id, digest, new.input_digest, new.verdict, new.step_idx,
                                      new.component_digests, new.component_node_ids)
    assert validate_withdrawal_ticket(*ticket_and_store(entries), node_provenance=provenance) == (
        False, "backing_source_digest_mismatch")


@pytest.mark.parametrize(("attack", "reason"), [
    ("duplicate", "duplicate_probe"),
    ("node_digest", "prior_vs_fail_node_digest_drift"),
    ("separable_input", "prior_vs_preserved_input_digest_mismatch"),
    ("coupled_input", "fail_vs_new_input_digest_mismatch"),
    ("infra", "infra_or_timeout"),
    ("polarity", "rho_fail_did_not_fail"),
    ("mutated_verdict", "tampered_receipt"),
    ("node_id", "tampered_receipt"),
    ("step", "tampered_receipt"),
    ("reissued", "invalid_receipt_chronology"),
    ("unrelated_cut", "withdrawn_cut_component_mismatch"),
    ("digest_map", "tampered_receipt"),
    ("miskeyed", "tampered_receipt"),
    ("mutated_ticket", "tampered_ticket"),
])
def test_withdrawal_rejects_forged_evidence(attack, reason):
    entries = receipts()

    def reissue(i, **changes):
        changed = replace(entries[i], **changes)
        entries[i] = ProbeReceipt.create(changed.node_id, changed.node_digest, changed.input_digest,
                                         changed.verdict, changed.step_idx, changed.component_digests,
                                         changed.component_node_ids)

    if attack == "reissued":
        reissue(1, step_idx=500)
    if attack == "duplicate":
        entries[1] = entries[0]
    elif attack == "node_digest":
        reissue(2, node_digest="different-code")
    elif attack == "separable_input":
        reissue(1, input_digest="different-input")
    elif attack == "coupled_input":
        reissue(3, input_digest="different-input")
    elif attack == "infra":
        reissue(2, verdict=replace(entries[2].verdict, is_infra_error=True))
    elif attack == "polarity":
        reissue(2, verdict=verdict())
    ticket, store = ticket_and_store(entries)
    if attack == "unrelated_cut":
        ticket = WithdrawalTicket.create(("b", "c"), *(r.receipt_id for r in entries), step_idx=2)
    elif attack == "digest_map":
        store[ticket.rho_new] = replace(entries[3], component_digests={"a":"wrong","b":"wrong"})
    elif attack == "node_id":
        store[ticket.rho_new] = replace(entries[3], node_id="unrelated")
    elif attack == "step":
        store[ticket.rho_new] = replace(entries[3], step_idx=500)
    elif attack == "mutated_verdict":
        store[ticket.rho_pres] = replace(entries[1], verdict=replace(entries[1].verdict, family_b_intact=False))
    elif attack == "miskeyed":
        store[ticket.rho_pres] = entries[0]
    elif attack == "mutated_ticket":
        ticket = replace(ticket, withdrawn_cut=("unrelated",))
    ok, message = validate_withdrawal_ticket(ticket, store)
    assert not ok and message.startswith(reason)


def test_dual_layer_route_and_revoked_node_exclusion():
    a, b, novel = [ObservableContext.from_mappings("known", {"region": region}, {"load": load})
                   for region, load in [("a", 10), ("b", 10), ("a", 100)]]
    node = HypothesisNode("n", "parser", "code", "digest", induce_guard([a], [b]),
                          build_support_envelope([a, b]), witness_contexts=(a, b))

    def route(ctx, **kwargs):
        return classify_three_way_routing({"parser": [node]}, [ctx], **kwargs)

    assert route(a)[:2] == ("IN_SUPPORT", {"parser": node})
    assert route(b)[0] == "REFUTED"
    status, _, detail = route(novel)
    assert status == "OUT_OF_SUPPORT"
    assert detail["parser"].novelty_reasons[0].startswith("numeric_ood_high")
    assert route(novel, enable_support_gate=False)[0] == "IN_SUPPORT"
    assert route(a, last_verdict=verdict(False))[0] == "REFUTED"
    node = replace(node, status="revoked_poisoned")
    assert route(a)[:2] == ("REFUTED", {})


def test_guard_induction_finds_smaller_cover_than_greedy():
    # a rejects negatives 0..3 but leaves 4 and 5 for separate clauses.
    # b and c each reject three and jointly reject all six.
    coverage = {"a": {0, 1, 2, 3}, "b": {0, 1, 4}, "c": {2, 3, 5}}
    def context(i):
        return ObservableContext.from_mappings("schema", {k: "bad" if i in v else "good" for k, v in coverage.items()})
    positive = context(6)
    negatives = [context(i) for i in range(6)]
    guard = induce_guard([positive], negatives)
    assert {clause.key for clause in guard.clauses} == {"b", "c"}
    assert evaluate_guard(guard, positive) and not any(evaluate_guard(guard, n) for n in negatives)


def test_identifiability_rejects_overfit_zero_gain_and_bloat():
    def evaluate(components):
        if components["f"] == "narrow":
            return verdict(False, 0.0)
        if components["f"] == "weak":
            return verdict(False, 1.0)
        return verdict()
    full = {"f": "general"}
    narrow = {"f": "narrow"}
    assert check_slice_identifiability(full, narrow, evaluate).score_delta == 1.0
    assert not check_slice_identifiability(narrow, full, evaluate).passed
    assert check_slice_identifiability(full, {"f": "weak"}, evaluate).reason == "vacuous_patch_zero_val_gain"
    assert check_slice_identifiability({"f": "x" * 6500}, full, evaluate).reason == "degenerate_wrapper_bloat"


def test_feasible_twins_test_the_guard_boundary():
    positive = ObservableContext.from_mappings("s", numeric={"load": 2.0})
    twin = ObservableContext.from_mappings("s", numeric={"load": 2.1})
    negative = ObservableContext.from_mappings("s", numeric={"load": 5.0})
    overfit = LogicalGuard((GuardClause("load", "<=", 2.0),))
    for guard, expected in [(overfit, 1), (induce_guard([positive], [negative]), 0)]:
        result = check_feasible_twin_soundness(lambda ctx: evaluate_guard(guard, ctx), [positive, twin])
        assert (result.passed, result.unsound_count) == (expected == 0, expected)


@pytest.mark.parametrize(("signals", "reason"), [
    (["dependency"] * 3, "structural_signature_cluster"),
    ([f"{stage}:residual:sign:+" for stage in "abc"], "directional_positive_sign_run"),
    ([f"{stage}:residual:sign:-" for stage in "abc"], "directional_negative_sign_run"),
    ([f"tail_anomaly:{i}" for i in range(3)], "tail_concentration_anomaly"),
])
def test_three_point_anomalies_trigger_even_if_mean_passes(signals, reason):
    assert not check_structural_violation_trigger(verdict(signatures=signals[:2])).triggered
    result = check_structural_violation_trigger(verdict(signatures=signals[-1:]), signals[:2])
    assert result.triggered and result.reason == reason


def test_hard_breach_triggers_immediately():
    breach = VerifierVerdict(False, ("deadline",), 0.0, False, (), "")
    assert check_structural_violation_trigger(breach).reason == "hard_safety_breach"


def test_behavioral_blanket_unions_ast_runtime_and_resource_incidence():
    components = {
        "parser": "def parse(x):\n    return x + 1",
        "entry": "from parser import parse\ndef run(x):\n    return parse(x)",
        "router": "def run(target, x):\n    return call_component(target, 'run', x)",
        "crane": "def cost(x):\n    return x",
        "sentinel": "def audit(x):\n    return x",
    }
    compiled = SandboxBundle(components)
    assert compiled.call("router", "run", "entry", 6) == 7
    static = extract_ast_impact_edges(components)
    assert ("parser", "entry") in static and ("entry", "router") not in static
    assert ("entry", "router") in compiled.dynamic_edges
    resources = extract_resource_incidence_edges({"router": ["machine"], "crane": ["machine"], "sentinel": ["log"]})
    blanket = compute_dependency_blanket(["parser"], components, static,
                                         list(compiled.dynamic_edges) + list(resources), ["sentinel"])
    assert blanket.reachable_components == {"parser", "entry", "router", "crane"}
    assert blanket.outside_sentinel_components == {"sentinel"}
