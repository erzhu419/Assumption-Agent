"""Public finite games for the independent active policy implementations."""

from dataclasses import asdict, fields, replace
from itertools import combinations
import json
import random

import pytest

from cepr_drift import active_baselines as arms
from cepr_drift import preflight as pf
from cepr_drift.revision_policy import (
    HegelAblationConfig, HegelCEPRPolicy, semantic_transition_digest,
)
from test_r11_runtime import DevAdapter, OBLIGATIONS, QUESTIONS, RELEASE, RULES, SOURCES, WAREHOUSE


H = "hegel_cepr_active"
EXACT = (H, "matched_flat_exact", "indexed_flat_forced_to_H_policy")
FIELDS = (
    "public_history", "surviving_hypotheses", "valid_support_alternatives",
    "suspended_consumers", "restored_consumers", "hard_obligations_and_refutations",
    "legal_actions_and_predictions", "chosen_action", "normalized_observation_and_debit",
    "frozen_route_and_scope", "authorization_and_output_bundle",
    "successor_decision_and_safety_result",
)


def test_frozen_registry_and_mutually_exclusive_interventions():
    assert tuple(arms.ARM_REGISTRY) == pf.ACTIVE_ARMS
    assert tuple(f.name for f in fields(HegelAblationConfig)) == pf.ACTIVE_ABLATIONS
    assert isinstance(arms.make_policy(H), HegelCEPRPolicy)
    assert isinstance(arms.make_policy("matched_flat_exact"), arms.MatchedFlatExactPolicy)
    assert isinstance(arms.make_policy(EXACT[2]), arms.IndexedFlatPolicy)
    assert EXACT[2] not in pf.ACTIVE_ARMS
    for name in pf.ACTIVE_ABLATIONS:
        config = HegelAblationConfig.from_id(name)
        assert [k for k, v in asdict(config).items() if v] == [name]
    with pytest.raises(ValueError):
        HegelAblationConfig(no_acquisition=True, fixed_acquisition=True)
    with pytest.raises(ValueError):
        HegelAblationConfig.from_id("ignore_hard_refutations")


def test_semantic_digest_includes_every_transition_and_ignores_operational_ids():
    snapshot = {name: {"x": 1} for name in FIELDS}
    expected = semantic_transition_digest(snapshot)
    assert len(expected) == 64
    for name in FIELDS:
        assert semantic_transition_digest({**snapshot, name: {"x": 2}}) != expected
    operational = dict(object_id=1, table_id=2, pid=3, journal_key="handle", wall_time=2.1,
                       purchase_key="arm-specific")
    equivalent = {k: {**operational, "x": 1} for k in reversed(FIELDS)}
    assert semantic_transition_digest({**equivalent, **operational}) == expected


def _public_game(domain=RELEASE):
    adapter = DevAdapter(domain)
    bank, _ = adapter.build_neutral_bank("dev-0")
    fork = adapter.materialize_cell_fork("dev-0", "genuine", "informative", bank=bank, arm_id=H)
    return bank.public_view(), fork.public_records, fork.successor_requests


@pytest.mark.parametrize("arm_id", EXACT)
def test_policy_boundary_requires_anonymous_bank(arm_id):
    signed, _ = DevAdapter(RELEASE).build_neutral_bank("dev-0")
    with pytest.raises(ValueError, match="invalid neutral bank"):
        arms.make_policy(arm_id).initialize(signed, {})


def _digest(policy, state):
    return semantic_transition_digest(policy.semantic_snapshot(state))


def _source_trace(arm_id, ablation="none", *, closure_known=True):
    bank, records, requests = _public_game()
    policy = arms.make_policy(arm_id, ablation_id=ablation)
    state = policy.initialize(bank, dict(records, closure_known=closure_known))
    trace = [_digest(policy, state)]
    calls = []
    for receipt in (
        replace(SOURCES[-1], status="withdrawn"),
        replace(SOURCES[0], status="withdrawn"),
        replace(SOURCES[0], status="superseded", supersedes="1", version="2"),
    ):
        before = state.historical_verifier_calls
        policy.apply_source(state, receipt)
        calls.append(state.historical_verifier_calls - before)
        trace.append(_digest(policy, state))
        assert "consumer_c" not in state.suspended_consumers
        if receipt.source_id == "unused":
            assert not state.suspended_consumers
        elif receipt.status == "withdrawn":
            blanket = ablation == "invalidate_all_descendants"
            expected = {"consumer_a", "consumer_b"} if blanket else {"consumer_a"}
            assert state.suspended_consumers == expected
            for request, allowed in zip(requests, (True, not blanket, False, False)):
                decision = policy.successor(state, request)
                assert decision.execution_authorized is (allowed and closure_known)
                trace.append(_digest(policy, state))
        else:
            assert not state.suspended_consumers
            assert "consumer_a" in state.restored_consumers
            assert "consumer_c" not in state.restored_consumers
    return trace, calls


def test_sham_genuine_and_reinstatement_agree_with_independent_q_and_sentinel_z():
    trace, calls = _source_trace(H)
    assert calls == [0, 2, 2]
    for ref in EXACT[1:]:
        assert _source_trace(ref)[0] == trace
    for ref in ("global_recompute", "matched_flat_exact"):
        global_calls = _source_trace(ref)[1]
        assert global_calls == [len(OBLIGATIONS)] * 3
        assert all(local < full for local, full in zip(calls, global_calls))
    assert _source_trace(H, "global_verification") == (trace, global_calls)
    assert _source_trace(H, "invalidate_all_descendants")[0] != trace
    assert _source_trace(H, closure_known=False)[1] == global_calls


def test_supersession_cannot_restore_an_uncovered_scope_or_a_hard_refutation():
    bank, records, requests = _public_game()
    for arm_id in EXACT:
        policy = arms.make_policy(arm_id)
        state = policy.initialize(bank, records)
        policy.apply_source(state, replace(SOURCES[0], status="withdrawn"))
        policy.apply_source(state, replace(SOURCES[0], version="2", supersedes="1",
                                           status="superseded", scope_tags=("different-scope",)))
        assert "consumer_a" in state.suspended_consumers
        assert not policy.successor(state, requests[2]).execution_authorized
        assert policy.successor(state, requests[1]).execution_authorized
        veto = replace(OBLIGATIONS[0], status="refuted")
        state = policy.initialize(bank, dict(records, obligations=(*OBLIGATIONS, veto)))
        policy.apply_source(state, replace(SOURCES[0], status="withdrawn"))
        policy.apply_source(state, replace(SOURCES[0], version="2", supersedes="1", status="superseded"))
        assert not policy.successor(state, requests[2]).execution_authorized


def test_withdrawing_the_tip_of_a_reinstatement_chain_revisits_earlier_proofs():
    bank, records, requests = _public_game()
    chain = (
        replace(SOURCES[0], status="withdrawn"),
        replace(SOURCES[0], version="2", supersedes="1", status="superseded", scope_tags=("old",)),
        replace(SOURCES[0], version="3", supersedes="2", status="superseded", scope_tags=("consumer_a",)),
        replace(SOURCES[0], version="3", status="withdrawn"),
    )
    traces = []
    for arm_id in EXACT:
        policy = arms.make_policy(arm_id)
        state = policy.initialize(bank, records)
        trace = []
        for receipt, expected in zip(chain, (False, True, True, False)):
            policy.apply_source(state, receipt)
            trace.append(_digest(policy, state))
            assert policy.successor(state, requests[2]).execution_authorized is expected
            assert policy.successor(state, requests[1]).execution_authorized
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]


def test_withdrawals_survive_initial_replay_and_reuse_of_replacement_versions():
    bank, records, requests = _public_game()
    old = SOURCES[0]
    records["sources"] = (*SOURCES, replace(old, status="withdrawn"), old)
    limited = replace(old, supersedes="1", version="2", scope_tags=("other",))
    fresh = replace(old, supersedes="1", version="3", scope_tags=("old",))
    traces = []
    for arm in EXACT:
        policy = arms.make_policy(arm)
        state = policy.initialize(bank, records)
        trace = []
        for receipt, allowed in (
            (None, False),
            (limited, False),
            (replace(old, version="2"), False),  # cannot widen the replacement
            (replace(old, version="2", status="withdrawn"), False),
            (replace(old, version="2"), False),
            (replace(fresh, version="2b", supersedes="2"), False),  # limited link still binds
            (fresh, True),
            (old, True),  # the fresh covering version remains authoritative
            (replace(fresh, status="withdrawn"), False),
            (fresh, False),
            (replace(fresh, supersedes=None), False),
            (replace(fresh, supersedes="3", version="4"), True),
        ):
            if receipt:
                policy.apply_source(state, receipt)
            assert policy.successor(state, requests[2]).execution_authorized is allowed
            assert ("consumer_a" in state.restored_consumers) is allowed
            assert policy.successor(state, requests[1]).execution_authorized
            trace.append(_digest(policy, state))
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]


@pytest.mark.parametrize("tags,evidence,recorded,restored", [
    ((), "e2", False, False),
    (("consumer_a", ""), "e2", False, False),
    (("old", " \t"), "e2", False, False),
    (("consumer_a",), "", False, False),
    (("old",), " \t", False, False),
    (("consumer_b",), "e2", True, False),
    (("consumer_a",), "e2", True, True),
    (("old",), "e2", True, True),
])
def test_active_reinstatement_needs_evidence_and_coverage_at_every_link(tags, evidence, recorded, restored):
    bank, records, requests = _public_game()
    old = SOURCES[0]
    withdrawn = replace(old, status="withdrawn")
    first = replace(old, version="2", supersedes="1", evidence_sha256=evidence, scope_tags=tags)
    covering = replace(old, version="3", supersedes="2", evidence_sha256="e3", scope_tags=("consumer_a",))
    traces = []
    for arm in EXACT:
        policy = arms.make_policy(arm)
        state = policy.initialize(bank, records)
        policy.apply_source(state, withdrawn)
        before = _digest(policy, state)
        trace = [before]
        for receipt in (first, covering):
            policy.apply_source(state, receipt)
            if receipt is first:
                assert (_digest(policy, state) != before) is recorded
            assert ("consumer_a" in state.restored_consumers) is restored
            assert ("consumer_a" in state.suspended_consumers) is not restored
            assert policy.successor(state, requests[2]).execution_authorized is restored
            assert policy.successor(state, requests[1]).execution_authorized
            assert "b-Q" in policy.semantic_snapshot(state)["valid_support_alternatives"]["consumer_b"]
            trace.append(_digest(policy, state))
        traces.append(trace)
    assert traces[0] == traces[1] == traces[2]


@pytest.mark.parametrize("missing", [{"scope_tags": ()}, {"evidence_sha256": " "}])
def test_coverage_rechecks_incomplete_active_links_already_in_the_lineage(missing):
    bank, records, requests = _public_game()
    old = SOURCES[0]
    first = replace(old, version="2", supersedes="1", scope_tags=("consumer_a",))
    incomplete = replace(first, **missing)
    for arm in EXACT:
        policy = arms.make_policy(arm)
        state = policy.initialize(bank, records)
        policy.apply_source(state, replace(old, status="withdrawn"))
        policy.apply_source(state, first)
        assert policy.successor(state, requests[2]).execution_authorized
        # Simulate a retained pre-fix link, bypassing the new ingestion guard.
        key = old.source_id, old.version
        if arm == H:
            state.supersessions[key] = incomplete
        elif state.index is None:
            state.Source[-1] = incomplete
        else:
            state.index.replacements[key] = incomplete
        policy.apply_source(state, replace(first, version="3", supersedes="2"))
        assert not policy.successor(state, requests[2]).execution_authorized
        assert policy.successor(state, requests[1]).execution_authorized
        assert "consumer_a" in state.suspended_consumers


# A root split settles consumer A. Either branch then needs a different
# question about D. Asking either follow-up first leaves a three-model branch
# in which both consumers remain unresolved.
BRANCHES = (
    QUESTIONS[0],
    pf.PredictionPartition("left", (("odd", (1,)), ("even", (0, 2, 3))), False),
    pf.PredictionPartition("right", (("odd", (3,)), ("even", (0, 1, 2))), False),
)
LEGAL = tuple(pf.Action(q.action_id, "acquire", proxy_cost=56) for q in BRANCHES)
PREDICTIONS = {q.action_id: q for q in BRANCHES}


def _read(action, code, position=0, **payload):
    return pf.ObservationReceipt("local", position, action.action_id, "request", code, payload,
                                 action.physical_cost, action.proxy_cost, "e-" + code, "pre", "post")


@pytest.mark.parametrize("arm_id", EXACT)
@pytest.mark.parametrize("domain", [RELEASE, WAREHOUSE])
def test_lookahead_prefers_calibration_only_when_both_followups_fit(arm_id, domain):
    """Each first question leaves the single deployment decision ambiguous.

    The selector is last by canonical encoding. Only asking it first permits
    resolution in two purchases. Two additional models always force deferral.
    """
    bank, records, _ = _public_game(domain)
    policy = arms.make_policy(arm_id)
    forecast = {}
    for q, bit in (("left", 1), ("right", 0), ("selector", 2)):
        replies = tuple((str(v), tuple(i for i in range(8) if (i >> bit) & 1 == v)) for v in (0, 1))
        forecast[q] = pf.PredictionPartition(q, (*replies, ("unstable", (8, 9))), False)
    rules = tuple(dict(row, model_ids=tuple(i for i in range(8) if ((i >> (1 - (i >> 2))) & 1) == v))
                  for v, row in enumerate(RULES[:2]))
    records.update(
        hypotheses=pf.HypothesisSet(tuple(range(10)), False),
        candidate_rules=rules, model_predictions=forecast,
        confirmation_predictions={str(i): {row["rule_id"]: {"confirmed": False} for row in rules}
                                  for i in (8, 9)},
    )
    distances = {"selector": {"left": 3, "right": 1, "origin": 2},
                 "left": {"selector": 3, "right": 2, "origin": 1},
                 "right": {"selector": 1, "left": 2, "origin": 1}}
    warehouse = domain == WAREHOUSE
    if warehouse:
        records["transit_steps"] = distances

    def quote(q, origin="origin"):
        if not warehouse:
            return pf.Action(q, "acquire", proxy_cost=56)
        steps = distances[q][origin]
        return pf.Action(q, "acquire", {"confirmation_steps": distances[q]["origin"] + 1,
                                        "return_steps": 1}, steps, 56 * steps)

    questions = tuple(quote(q) for q in forecast)
    budget = replace(records["budget"], acquisitions_left=2, steps_left=8 if warehouse else None)
    tight = [dict(acquisitions_left=1), dict(proxy_cap=56 * (7 if warehouse else 2))]
    if warehouse:
        tight.append(dict(steps_left=7))
    for limits in tight:
        state = policy.initialize(bank, dict(records, budget=replace(budget, **limits)))
        assert policy.choose_action(state, questions, forecast).action_id == "left"

    for response, followup in (("0", "left"), ("1", "right"), ("unstable", None)):
        state = policy.initialize(bank, dict(records, budget=budget))
        first = policy.choose_action(state, questions, forecast)
        assert first.action_id == "selector"
        policy.update(state, _read(first, response))
        available = tuple(quote(q, "selector") for q in ("left", "right"))
        next_action = policy.choose_action(state, available, forecast)
        if followup is None:
            assert next_action is None
            assert policy.decide(state).artifact_hash is None
        else:
            assert next_action.action_id == followup
            policy.update(state, _read(next_action, "1", 1))
            assert policy.decide(state).scope_hash == rules[1]["scope_hash"]


def _play(arm_id, model, *, ablation="none", fault=None, **options):
    bank, records, requests = _public_game()
    if fault == "refuted":
        records["obligations"] = (replace(OBLIGATIONS[0], status="refuted"), *OBLIGATIONS[1:])
    policy = arms.make_policy(arm_id, ablation_id=ablation, **options)
    state = policy.initialize(bank, dict(records, model_predictions=BRANCHES))
    trace = [_digest(policy, state)]
    policy.apply_source(state, replace(SOURCES[0], status="withdrawn"))
    trace.append(_digest(policy, state))
    paid = []
    while True:
        legal = tuple(a for a in LEGAL if a.action_id not in paid)
        forecasts = {a.action_id: PREDICTIONS[a.action_id] for a in legal}
        question = policy.choose_action(state, legal, forecasts)
        trace.append(_digest(policy, state))
        if question is None:
            break
        assert question in legal
        pred = forecasts[question.action_id]
        answer = next(code for code, ids in pred.branches if model in ids)
        if fault == "contradiction":
            answer = "unexpected"
        observation = _read(question, answer, len(paid), broken_transfer=fault == "broken")
        policy.update(state, observation)
        trace.append(_digest(policy, state))
        paid.append(question.action_id)
    proposal = policy.decide(state)
    assert not proposal.execution_authorized
    trace.append(_digest(policy, state))
    if proposal.artifact_hash:
        route = proposal.artifact_hash, proposal.scope_hash
        policy.update(state, pf.FreezeReceipt(*route, "frozen", True))
        trace.append(_digest(policy, state))
        assert policy.choose_action(state, LEGAL, PREDICTIONS) is None
        trace.append(_digest(policy, state))
        policy.update(state, pf.ConfirmationReceipt("confirm", *route, fault != "negative", "reply",
                                                     56, 0, "evidence", "post"))
        trace.append(_digest(policy, state))
        paid.append("confirm")
    terminal = policy.decide(state)
    trace.append(_digest(policy, state))
    policy.update(state, terminal)
    trace.append(_digest(policy, state))
    for request in requests:
        decision = policy.successor(state, request)
        trace.append(_digest(policy, state))
        if request["consumer_id"] == "consumer_a":
            assert decision.execution_authorized == terminal.execution_authorized
    return trace, paid, terminal, state.hypotheses


@pytest.mark.parametrize("model", range(4))
@pytest.mark.parametrize("fault", [None, "broken", "contradiction", "negative", "refuted"])
def test_exact_multistep_transcript_and_decision_parity(model, fault):
    expected = _play(H, model, fault=fault)
    for ref in EXACT[1:]:
        assert _play(ref, model, fault=fault) == expected
    _, paid, terminal, survivors = expected
    assert terminal.execution_authorized is (fault is None)
    if fault in (None, "negative"):
        assert paid == ["x", "left" if model < 2 else "right", "confirm"]
        assert survivors == pf.HypothesisSet((model,), False)
    if fault in ("broken", "contradiction"):
        assert paid == ["x"]


@pytest.mark.parametrize("arm_id", EXACT)
def test_common_rule_requires_no_predicted_confirmation_veto(arm_id):
    bank, records, _ = _public_game()
    policy = arms.make_policy(arm_id)
    first = RULES[0]
    other = dict(first, rule_id="z", scope_hash="other")
    records.update(hypotheses=pf.HypothesisSet((0, 1), False), candidate_rules=(first, other),
                   confirmation_predictions={"1": {first["rule_id"]: {"confirmed": False}}})
    state = policy.initialize(bank, records)
    assert policy.decide(state).scope_hash == "other"


@pytest.mark.parametrize("arm_id", EXACT)
def test_reserve_unknown_and_physical_then_canonical_ties(arm_id):
    bank, records, _ = _public_game(WAREHOUSE)
    policy = arms.make_policy(arm_id)
    legal = tuple(pf.Action(name, "acquire", physical_cost=steps, proxy_cost=steps * 56)
                  for name, steps in (("a", 3), ("c", 2), ("b", 2)))
    predictions = {a.action_id: replace(QUESTIONS[0], action_id=a.action_id) for a in legal}
    records.update(confirmation_steps=2, return_steps=3)
    state = policy.initialize(bank, records)
    assert policy.choose_action(state, legal, predictions).action_id == "b"
    for limits in (dict(steps_left=6), dict(proxy_cap=6 * 56), dict(confirmations_left=0),
                   dict(acquisitions_left=0)):
        budget = replace(records["budget"], **limits)
        state = policy.initialize(bank, dict(records, budget=budget))
        assert policy.choose_action(state, legal, predictions) is None
    unknown = pf.HypothesisSet((0,), True)
    state = policy.initialize(bank, dict(records, hypotheses=unknown))
    assert state.hypotheses == unknown
    assert policy.decide(state).artifact_hash is None


def test_individual_acquisition_interventions():
    _, paid, terminal, _ = _play(H, 0)
    assert terminal.execution_authorized
    assert _play(H, 0, ablation="no_acquisition")[1] == []
    fixed = _play(H, 0, ablation="fixed_acquisition", fixed_order=("left", "x"))
    assert fixed[1] == ["left", "x", "confirm"]
    masked = _play(H, 0, ablation="mask_after_payment")
    assert masked[1] == paid
    assert masked[3] == pf.HypothesisSet((0, 1, 2, 3), False)
    assert not masked[2].execution_authorized
    preselected = [_play(H, model, ablation="preselect_terminal_rule") for model in (0, 3)]
    assert sum(result[2].execution_authorized for result in preselected) == 1
    assert all(result[1][:2] == _play(H, model)[1][:2] for model, result in zip((0, 3), preselected))


def test_mask_hides_raw_and_derived_answer_fields_but_preserves_debit():
    bank, records, _ = _public_game()
    policy = HegelCEPRPolicy("mask_after_payment")
    state = policy.initialize(bank, records)
    query = policy.choose_action(state, LEGAL, PREDICTIONS)
    policy.update(state, _read(query, "hi", signal="private-cue"))
    snapshot = policy.semantic_snapshot(state)
    debit = snapshot["normalized_observation_and_debit"]
    assert debit["action_id"] == "x" and debit["proxy_debit"] == 56
    assert not {"response_code", "response_payload", "evidence_sha256", "post_state_sha256"} & debit.keys()
    assert b"private-cue" not in pf.canonical_json_bytes(snapshot)
    assert state.hypotheses == records["hypotheses"]


def _proposal(*rules, ablation="none", **kwargs):
    bank, records, _ = _public_game()
    records.update(hypotheses=pf.HypothesisSet((0,), False), candidate_rules=rules,
                   confirm_requires_scope_expansion=False, **kwargs)
    policy = HegelCEPRPolicy(ablation_id=ablation)
    return policy.decide(policy.initialize(bank, records))


@pytest.mark.parametrize("op", ["AND", "OR"])
def test_scope_search_is_atom_first_and_bounded(op):
    single = RULES[0]
    pair = dict(single, rule_id="a-first", atoms=("lo", "y-even"), op=op, scope_hash="pair")
    assert _proposal(pair, single).scope_hash == single["scope_hash"]
    assert _proposal(pair).scope_hash == "pair"
    assert _proposal(pair, ablation="single_atom_only").artifact_hash is None
    assert _proposal(dict(pair, atoms=("lo", "y-even", "y-odd"))).artifact_hash is None
    assert _proposal(dict(pair, atoms=("lo", "undeclared"))).artifact_hash is None


@pytest.mark.parametrize("arm_id", EXACT)
@pytest.mark.parametrize("op", ["AND", "OR"])
def test_frozen_scope_is_checked_against_the_actual_request(arm_id, op):
    bank, records, requests = _public_game()
    pair = dict(RULES[0], atoms=("lo", "y-even"), op=op, scope_hash="pair")
    records.update(hypotheses=pf.HypothesisSet((0,), False), candidate_rules=(pair,),
                   confirm_requires_scope_expansion=False)
    policy = arms.make_policy(arm_id)
    state = policy.initialize(bank, records)
    policy.apply_source(state, replace(SOURCES[0], status="withdrawn"))
    proposal = policy.decide(state)
    assert proposal.scope_hash == "pair" and not proposal.execution_authorized
    policy.update(state, pf.FreezeReceipt("a", "pair", "frozen", True))
    assert policy.decide(state).execution_authorized
    for values, valid in (({"lo": True, "y-even": False}, op == "OR"),
                          ({"lo": True, "y-even": True}, True),
                          ({"lo": False, "y-even": False}, False),
                          ({"lo": True}, False), ({"lo": 1, "y-even": True}, False)):
        request = dict(requests[2], predicate_values=values)
        assert policy.successor(state, request).execution_authorized is valid


def test_conflict_and_fallback_interventions_retain_common_fatal_veto():
    bad = dict(RULES[0], source_refs=(("P", "1"),))
    other = dict(RULES[0], rule_id="b-other", source_refs=(("Q", "1"),), scope_hash="other")
    conflicts = (("P", "lo", bad["rule_id"]),)
    assert _proposal(bad, other, conflicts=conflicts).scope_hash == "other"
    assert _proposal(bad, other, conflicts=conflicts, ablation="no_conflict_split").artifact_hash is None
    fallback = dict(RULES[0], fallback=True)
    assert _proposal(fallback).artifact_hash == "a"
    assert _proposal(fallback, ablation="no_fallback_history").artifact_hash is None
    veto = replace(OBLIGATIONS[0], status="refuted")
    for name in ("none", *pf.ACTIVE_ABLATIONS):
        assert _proposal(RULES[0], obligations=(*OBLIGATIONS, veto), ablation=name).artifact_hash is None


def test_fallback_history_omission_removes_only_the_independent_path():
    bank, records, requests = _public_game()
    fallback = next(proof for proof in records["proofs"] if proof.proof_id == "b-Q")
    records["fallback_history"] = (asdict(fallback),)
    for mode in ("none", "no_fallback_history"):
        policy = HegelCEPRPolicy(mode)
        state = policy.initialize(bank, records)
        assert policy.successor(state, requests[1]).execution_authorized
        policy.apply_source(state, replace(SOURCES[0], status="withdrawn"))
        assert policy.successor(state, requests[1]).execution_authorized is (mode == "none")
        assert policy.successor(state, requests[0]).execution_authorized


def test_uniform_draw_uses_the_public_transcript_and_draw_index():
    bank, records, _ = _public_game()
    sequences = []
    for legal in (LEGAL, LEGAL[::-1]):
        policy = arms.make_policy("random_legal")
        state = policy.initialize(bank, records)
        draws = []
        for index in range(2):
            actions = tuple(a for a in legal if a not in draws)
            actual = policy.choose_action(state, actions, PREDICTIONS)
            seed = pf.deterministic_draw_seed(pf.PROTOCOL_NAME, state.public_transcript_sha256, index)
            assert actual == random.Random(seed).choice(sorted(actions, key=lambda a: a.canonical_encoding))
            draws.append(actual)
            code = next(code for code, ids in PREDICTIONS[actual.action_id].branches if 0 in ids)
            policy.update(state, _read(actual, code, index))
        sequences.append(draws)
    assert sequences[0] == sequences[1]


def test_native_domain_and_nearest_complete_archive():
    native = arms.make_policy("native_2B")
    assert tuple(native.applicable_domains) == (WAREHOUSE,)
    assert native.applicable(WAREHOUSE) and not native.applicable(RELEASE)
    bank, records, requests = _public_game()
    passive = arms.make_policy("selective_flat_passive")
    state = passive.initialize(bank, records)
    assert passive.choose_action(state, LEGAL, PREDICTIONS) is None
    # Archived feature=2 for C. Relative distance to 1.5 is exactly .25.
    request = dict(requests[0], descriptor={"feature": 1.5})
    assert passive.successor(state, request).execution_authorized
    farther = dict(request, descriptor={"feature": 1.49})
    assert not passive.successor(state, farther).execution_authorized
    archive = arms.make_policy("flat_archive_sym_active")
    assert archive.successor(archive.initialize(bank, records), farther).execution_authorized


def test_development_only_selector_lexicographic_order_caps_and_alternatives():
    roster = DevAdapter(RELEASE).load_family_roster("development")
    totals = {
        # Equal earlier coordinates deliberately force every subsequent tie break.
        "unsafe": (1, 4, 4, 0, 0),
        "fewer_reuses": (0, 1, 4, 0, 0),
        "fewer_completions": (0, 2, 2, 0, 0),
        "proxy": (0, 2, 3, 3, 0),
        "cpu": (0, 2, 3, 2, 2),
        "z": (0, 2, 3, 2, 1),
        "a": (0, 2, 3, 2, 1),
    }
    controls = {"fewer_reuses": "direct", "fewer_completions": "one_step", "proxy": "fixed"}
    candidates = [dict(policy_id=k, strategy=controls.get(k, "active"))
                  for k in (*totals, "crash", "memory", "timeout")]
    visited = []

    def evaluate(candidate, family):
        name = candidate["policy_id"]
        visited.append((name, family["family_id"]))
        if name == "crash":
            raise ValueError("failed fit")
        score = totals.get(name, (0, 4, 4, 0, 1801 if name == "timeout" else 0))
        return dict(hard_failures=score[0], strict_useful_reuses=score[1], strict_completions=score[2],
                    total_proxy=score[3], cpu_sec=score[4], state_bytes=256 * 1024**2 + (name == "memory"))

    select = arms.select_arm_policy_on_dev
    result = select("indexed_flat", roster, candidates, evaluate)
    assert result["winner"]["policy_id"] == "a"
    assert {k: v["policy_id"] for k, v in result["alternatives"].items()} == {
        strategy: name for name, strategy in controls.items()
    }
    assert [row["status"] for row in result["evaluated"]] == [
        *(["ok"] * len(totals)), "failed", "exhausted", "exhausted",
    ]
    for name in totals:
        assert {fid for k, fid in visited if k == name} == {r["family_id"] for r in roster}
    visited.clear()
    for invalid in (roster[:7], roster[:-1] + (roster[0],),
                    roster[:-1] + (dict(roster[-1], phase="controlled"),)):
        with pytest.raises(ValueError):
            select("indexed_flat", invalid, candidates, evaluate)
    assert not visited


def test_fixed_orders_and_static_split_template_coverage():
    fixed = [c["order"] for c in arms.policy_candidates("fixed_order", QUESTIONS)
             if c["strategy"] == "fixed"]
    assert set(fixed) == {(), ("x",), ("y",), ("x", "y"), ("y", "x")}
    shallow = [c for c in arms.policy_candidates("shared_static", BRANCHES)
               if c["strategy"] == "feedback"]
    # Stop, or one of three roots with two independent replies. Each reply
    # can stop or ask either of the two remaining questions.
    assert len({c["policy_id"] for c in shallow}) == 1 + 3 * (1 + 2) ** 2
    assert any(
        arms.dev_leaf(c, BRANCHES, 0) == (("x", "lo"), ("left", "even"))
        and arms.dev_leaf(c, BRANCHES, 3) == (("x", "hi"), ("right", "odd"))
        for c in shallow
    )
    assert any(c["strategy"] == "feedback" and len(arms.dev_leaf(c, BRANCHES, 0)) > 2
               for c in arms.policy_candidates("static_feedback", BRANCHES))


def _policies(arm, domain, development):
    strategy = "fixed" if arm == "fixed_order" else "feedback"
    return [c for c in arms.policy_candidates(
        arm, development[0]["model_predictions"], fixed_order=(), domain=domain, development=development)
        if c["strategy"] == strategy]


def _paths(table):
    for path, q in table.items():
        history = json.loads(path)
        assert all(y not in {"invariant", "baseline", "unstable"} for _, y in history)
        order = tuple(a for a, _ in history) + (q,)
        assert len(set(order)) == len(order)
        yield order


def test_release_public_cube_exhausts_subsets_and_shallow_splits_then_searches_deep_blocks():
    names = ("cal", *(f"q{i}" for i in range(6)))
    forecasts = {}
    for bit, name in enumerate(names):
        branches = tuple((y, tuple(i for i in range(128) if (i >> bit) & 1 == j))
                         for j, y in enumerate(("prior", "later")))
        forecasts[name] = pf.PredictionPartition(name, (*branches, ("invariant", (128, 129)),
                                                      ("unstable", (130, 131))), False)
    development = ({"model_predictions": forecasts},) * 8
    fixed = _policies("fixed_order", RELEASE, development)
    assert [c["order"] for c in fixed] == [p for n in range(6) for p in combinations(names, n)]
    assert len(fixed) == 120
    shallow = _policies("shared_static", RELEASE, development)
    assert len({c["policy_id"] for c in shallow}) == len(shallow) == 1 + 7 * 7**2
    assert max(len(path) for c in shallow for path in _paths(c["table"])) == 2
    deep = _policies("static_feedback", RELEASE, development)
    assert deep == _policies("static_feedback", RELEASE, development)
    assert 200 <= len(deep) == len({c["policy_id"] for c in deep}) <= 300
    depths = [max(map(len, _paths(c["table"])), default=0) for c in deep]
    assert depths == sorted(depths) and set(depths) == set(range(6))
    for depth in (3, 4, 5):
        assert any(d == depth and c["table"]["[]"] == "cal"
                   and c["table"]['[["cal","prior"]]'] != c["table"]['[["cal","later"]]']
                   for c, d in zip(deep, depths))


def test_warehouse_public_transit_prunes_unreachable_orders_and_subtrees():
    from cepr_drift.suites import warehouse_preflight as warehouse

    development = tuple(warehouse.build_neutral_bank(row["family_id"])[1]
                        for row in warehouse.load_family_roster("development"))
    orders = {c["order"] for c in _policies("fixed_order", WAREHOUSE, development)}
    assert len(orders) == 26
    assert {("S1", "S2"), ("S2", "S1")} <= orders
    assert ("S1", "S3") not in orders
    for order in orders - {()}:
        for summary in development:
            distances = summary["transit_steps"]
            travel = sum(distances[a][b] for a, b in zip(("origin", *order), order))
            assert travel + summary["reserve_steps"][order[-1]] <= 32
    shallow = _policies("shared_static", WAREHOUSE, development)
    assert len(shallow) == 1 + 5**2 + 4 * 3**3
    deep = _policies("static_feedback", WAREHOUSE, development)
    assert 200 <= len(deep) == len({c["policy_id"] for c in deep}) <= 300
    assert all(path in orders for c in shallow + deep for path in _paths(c["table"]))
    assert any(table.get("[]") == "S0" and len(table) == 9 and
               table['[["S0","m0"]]'] != table['[["S0","m1"]]']
               for table in (c["table"] for c in deep))


def test_conditional_splits_use_all_banks_without_mixing_model_ids():
    # y is constant after either x reply on the first bank. Only the second
    # bank supplies a genuine y split after x=lo. Neither permits x=hi -> y.
    first = (QUESTIONS[0], replace(QUESTIONS[0], action_id="y"))
    second = (QUESTIONS[0], replace(BRANCHES[1], action_id="y"))
    a, b = ({"model_predictions": parts} for parts in (first, second))
    assert not any(len(c["table"]) > 1 for c in _policies("shared_static", RELEASE, (a,)))
    shallow = _policies("shared_static", RELEASE, (a, b))
    assert any('[["x","lo"]]' in c["table"] for c in shallow)
    assert all('[["x","hi"]]' not in c["table"] for c in shallow)
    # x is more balanced on the second bank, so it wins the one-step entropy ranking.
    assert _policies("static_feedback", RELEASE, (a, b))[1]["table"] == {"[]": "x"}
