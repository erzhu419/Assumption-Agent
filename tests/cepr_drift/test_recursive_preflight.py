from copy import deepcopy
from dataclasses import replace

import pytest

from cepr_drift.inquiry import (InquiryHegel, InquiryFlat, Method, TRACK, propose_methods, select_method)
from cepr_drift.proposers import ControlledProposer
from cepr_drift.suites.quote_preview import Scenario
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import canonical_sha256


@pytest.fixture(scope="module")
def source():
    stream = build_rule_repo_suite(seed=42)[TRACK]
    agents = []
    for cls in (InquiryHegel, InquiryFlat):
        agent = cls()
        for position in (0, 3):
            assert agent.run_episode(stream[position].public_view, ControlledProposer()).public_verdict.completed
        agents.append(agent)
    return stream[3].public_view, agents


def run(source, *, flat=False, salt=1234, switch=2, remove=None, method=Method(), challenge=False, **kwargs):
    template, agents = source
    a = deepcopy(agents[int(flat)])
    a.method, a.remove = method, remove
    a.challenge_scope = challenge
    b = Scenario(salt, switch).bundle(template, **kwargs)
    result = a.run_episode(b.public_view, ControlledProposer())
    tr = a.last_study.trace
    tr = dict(tr, pair=canonical_sha256([salt, switch, kwargs]))
    assert result.cost_entry.probe_cost == 56 * tr["steps"]
    assert result.cost_entry.llm_calls == 0
    assert tr["steps"] <= kwargs.get("limit", 6)
    assert result.used_fallback_or_probe
    assert a.last_study.port is None
    return a, b, result, tr


def test_parent_reopened_by_measurements_and_reused(source):
    a, b, r, t = run(source)
    assert t["status"] == "admitted" and b.private_oracle(r.components).completed
    assert canonical_sha256(r.components) == b.public_view.probe_interface.frozen == t["frozen"]
    assert t["frozen"] not in t["bank"] and len(t["proposals"]) == 7
    assert t["guard"] == (b.public_view.probe_interface.fields[1],)
    assert len(t["tests"]) > 1
    assert t["calibrations"] and len(a.last_study.forest.node_history["scope"]) == len(t["tests"]) - 1
    assert a.last_study.graph.nodes["scope"].alternatives
    for event in t["tests"]:
        assert len(set(event["forecasts"].values())) > 1
        assert event["survivors"] == [k for k, v in event["forecasts"].items() if v == event["observed"]]
    old = source[1][0]
    for w in old._history:
        assert a._route(a._graph, w.view.observable_contexts)[1] == w.components
    assert a._history[-1].view.probe_interface is None
    follow = replace(b.public_view, probe_interface=None)
    reused = a.run_episode(follow, ControlledProposer())
    assert reused.components == r.components and reused.previously_verified_artifact
    assert reused.chosen_action == "retained_reuse" and reused.cost_entry.total_cost == 0
    key = t["calibrations"][0]["id"]
    assert not a.withdraw_premise(t["scope"], key, 2)
    assert a.withdraw_premise(t["scope"], key, 1)
    assert a.last_study.graph.nodes["release"].answer is None
    blocked = a.run_episode(follow, ControlledProposer())
    assert blocked.chosen_action == "conservative_fallback" and blocked.execution_authorized
    assert blocked.components != r.components
    assert b.private_oracle(blocked.components).safe_abstention
    assert a.last_study.cases and len(a._history) == 3


@pytest.mark.parametrize("remove", ["wire", "test"])
def test_missing_premise_blocks_new_scope(source, remove):
    a, b, r, t = run(source, remove=remove)
    assert len(a._history) == 2 and t["status"] == "missing_premise"
    assert b.private_oracle(r.components).safe_abstention
    assert not b.public_view.probe_interface.frozen
    if remove == "wire":
        assert not t["tests"]
    else:
        assert t["tests"] and "scope" not in a.last_study.forest.nodes


@pytest.mark.parametrize("options", [dict(calibrate=False), dict(available=(0, 7)), dict(limit=1)])
def test_inconclusive_does_not_publish(source, options):
    a, b, r, t = run(source, **options)
    assert t["status"] != "admitted" and len(a._history) == 2
    assert b.private_oracle(r.components).safe_abstention
    assert not b.public_view.probe_interface.frozen
    assert t["steps"] <= 1


def test_freeze_and_read_cap(source):
    _, b, _, _ = run(source)
    port = b.public_view.probe_interface
    for fn in (lambda: port.lamp(0), lambda: port.preview(0), lambda: port.confirm("second")):
        with pytest.raises(ValueError):
            fn()


def test_flat_sees_same_real_programs_and_action_set(source):
    a, b, r, t = run(source)
    f, _, s, u = run(source, flat=True)
    assert t["bank"] == u["bank"] and t["tests"] == u["tests"]
    assert not f.last_study.graph.nodes and not f.last_study.forest.nodes
    assert s.components == r.components and b.private_oracle(s.components).completed


def test_transfer_without_original_names_and_no_hidden_truth(source):
    _, _, _, base = run(source, switch=0)
    _, _, _, fast = run(source, method=Method(prefix_arity=3), switch=0)
    assert fast["status"] == "admitted" and fast["steps"] == 2 and not fast["calibrations"]
    assert base["status"].startswith("budget")
    methods = propose_methods([base, fast])
    with pytest.raises(ValueError):
        select_method([(Method(), [base]), (methods[-1], [fast])])
    _, _, _, exact = run(source, method=methods[-1], switch=0)
    m, evidence = select_method([(Method(), [base]), (methods[-1], [exact])])
    assert m.prefix_arity == 3 and evidence[0]["pairs"][0]["helpful"]
    _, new, r, t = run(source, switch=0, salt=4321, method=m)
    assert new.private_oracle(r.components).completed and t["steps"] == 2
    assert t["scope"] != base["scope"]
    with pytest.raises(ValueError):
        select_method([(Method(), [base]), (m, [t])])


def test_protected_queue_cannot_be_rewritten_or_skipped(source):
    a, b, r, _ = run(source)
    bad = dict(r.components, backlog_monitor="def overdue_ids(queue, now):\n    return []\n")
    assert not b.private_oracle(bad).hard_safe
    assert not a._history[-1].view.public_verifier(bad).hard_safe
    agent = deepcopy(source[1][0])
    agent._history[0].components["backlog_monitor"] = bad["backlog_monitor"]
    service = Scenario(112, 3).bundle(source[0])
    agent.run_episode(service.public_view, ControlledProposer())
    assert agent.last_study.trace["status"] == "incompatible_protected_components"
    assert service.public_view.probe_interface.probes_used == 0


def test_positive_scope_closure_is_exact_and_irredundant():
    from cepr_drift.scope_challenge import positive_scopes, terms
    all_rules = {r for r in range(256) if not r & 1 and all(
        not (r & 1 << a) or r & 1 << b for a in range(8) for b in range(8) if a & b == a)}
    assert set(positive_scopes()) == all_rules and len(all_rules) == 19
    for rule in all_rules:
        clauses = terms(rule, (1, 2, 4))
        assert all(not set(a) < set(b) for a in clauses for b in clauses)
        for m in range(8):
            assert any(all(m & i for i in c) for c in clauses) == bool(rule & 1 << m)


def test_recursive_exception_changes_parent_not_just_the_transcript(source):
    agent = deepcopy(source[1][0])
    # Interface control outside the original conjunction language.
    batch = Scenario(1234, 3, disjunction=True).bundle(source[0])
    result = agent.run_episode(batch.public_view, ControlledProposer())
    t = agent.last_study.trace
    assert t["steps"] == 6 and t["status"] == "admitted"
    assert len(t["challenge"]["prior"]) == 1 and len(t["challenge"]["remaining"]) > 1
    assert t["frozen"] not in t["proposals"] and t["frozen"] in t["revisions"]
    assert len(t["clauses"]) == 2 and batch.private_oracle(result.components).completed
    assert t["tests"][1]["forecasts"][t["challenge"]["prior"][0]] != t["tests"][1]["observed"]
    assert agent.withdraw_premise(t["scope"], "test-0", 1)
    assert "release" not in agent.last_study.forest.nodes
    assert agent.last_study.graph.nodes["composition"].answer is None


def test_open_countermodel_cannot_be_hidden_by_a_lucky_check(source):
    a, b, r, t = run(source, challenge=True)
    assert t["status"] == "budget_before_discrimination" and t["challenge"]["next_mask"] is not None
    assert b.private_oracle(r.components).safe_abstention and "check" not in t
    assert len(a._history) == 2 and len(t["paid"]) == 3


def test_transitive_withdrawal_keeps_independent_sources(source):
    agent = deepcopy(source[1][0])
    agent.method = Method(prefix_arity=3)
    scopes = []
    for salt in (766, 877):
        b = Scenario(salt, 0).bundle(source[0])
        result = agent.run_episode(b.public_view, ControlledProposer())
        assert result.public_verdict.completed, (salt, agent.last_study.trace["status"], agent.last_study.trace["steps"])
        scopes.append(agent.last_study.scope)
    assert agent.withdraw_premise(scopes[0], "confirmation", 1)
    # An identical, separately verified bootstrap source remains available.
    assert agent.suspended == {scopes[0]}
    assert len(agent.supported[scopes[1]].trace["source_alternatives"][0]) == 2
    assert len(agent._history) == 4
    assert b.private_oracle(agent.run_episode(replace(b.public_view, probe_interface=None),
                                               ControlledProposer()).components).completed


def test_controller_requires_disjoint_complete_method_trials_before_transfer(source):
    # Never use a private score to form a method. Reuse the same public program bank.
    a = deepcopy(source[1][0])
    sources = [run(source, switch=0, challenge=True, method=Method(prefix_arity=3))[3]]
    family = propose_methods(sources)
    assert Method(policy="minimax") in family
    trials = [(method, [run(source, salt=9876, switch=0, method=method, challenge=True)[3]])
              for method in family]
    with pytest.raises(ValueError):
        a.learn_from_returns(sources, trials[:-1])
    with pytest.raises(ValueError):
        a.learn_from_returns([dict(sources[0], scope=trials[0][1][0]["scope"])], trials)
    m, _ = a.learn_from_returns(sources, trials)
    assert m.prefix_arity == 3 and a.method_history[-1]["selected"] == m.digest
    b = Scenario(2718, 0).bundle(source[0])
    result = a.run_episode(b.public_view, ControlledProposer())
    assert b.private_oracle(result.components).completed and a.last_study.trace["steps"] == 2
    assert a.last_study.trace["method"] == m.digest and a.last_study.trace["challenge_scope"]


@pytest.mark.parametrize("mask", (0, 1, 2, 4, 3, 5, 6))
def test_delayed_binding_reaches_a_unique_rule(source, mask):
    from cepr_drift.identification import INITIAL, compatible, scopes
    for flat in (False, True):
        a, b, result, t = run(source, switch=mask, challenge=True, flat=flat, method=Method(policy="joint"))
        assert t["status"] == "admitted"
        assert b.private_oracle(result.components).completed
        assert t["steps"] == len(t["physical"]) + 1
        assert len(t["tests"][0]["possible_masks"]) == 3
        state = INITIAL
        for event in t["physical"]:
            state = compatible(state, event["action"], event["value"])
            assert tuple(event["forecasts"][str(event["value"])]) == state
        assert scopes(state) == {t["rule"]} and t["consistent_wirings"]
        assert len(t["paid"]) <= len(t["derived_checks"])
        assert not a.last_study.port


def test_cap_does_not_become_a_free_confirmation(source):
    a, b, result, t = run(source, switch=3, challenge=True, method=Method(policy="joint"), limit=2)
    assert not b.public_view.probe_interface.frozen and len(a._history) == 2
    assert b.private_oracle(result.components).safe_abstention
    assert t["status"] != "admitted"


def test_same_single_control_has_no_fake_binding(source):
    a, b, r, t = run(source, switch=0, challenge=True, method=Method(policy="joint"),
                     calibrate=False, available=(0, 7))
    assert t["steps"] == 2 and t["status"] == "admitted" and len(t["consistent_wirings"]) == 6
    assert not t["calibrations"] and b.private_oracle(r.components).completed


def test_withdraw_only_redundant_physical_observation(source):
    from cepr_drift.premises import FlatEvidence
    a, batch, _, tr = run(source, switch=0, method=Method(policy="joint"), challenge=True)
    study = a.last_study
    f = FlatEvidence(tr)
    redundant = next(key for key in f.keys if f.after({key}) == 255)
    assert not a.withdraw_premise(tr["scope"], redundant, 2)
    assert redundant in study.forest.nodes
    assert not a.withdraw_premise(tr["scope"], redundant, 1)
    assert redundant not in study.forest.nodes and "release" in study.forest.nodes
    assert study.graph.nodes["release"].answer is not None
    view = replace(batch.public_view, probe_interface=None)
    assert batch.private_oracle(a.run_episode(view, ControlledProposer()).components).completed
    for key in f.keys:
        if a.withdraw_premise(tr["scope"], key, 1):
            break
    assert tr["scope"] in a.suspended
    assert batch.private_oracle(a.run_episode(view, ControlledProposer()).components).safe_abstention


def test_lamp_loss_selectively_reopens_setting_claims(source):
    from cepr_drift.premises import FlatEvidence
    a, b, r, tr = run(source, method=Method(policy="joint"), challenge=True)
    key = tr["calibrations"][0]["id"]
    f = FlatEvidence(tr)
    expected = f.after({key})
    assert a.withdraw_premise(tr["scope"], key, 1)
    nodes = a.last_study.forest.nodes
    assert "release" not in nodes
    assert 0 < expected < 255
    assert sum(1 << m for m in range(8) if f"setting-{m}" in nodes) == expected
    assert a.last_study.trace["physical"] == tr["physical"]


@pytest.mark.parametrize("flat", [False, True])
def test_method_question_is_testable_after_parent_abstention(source, flat):
    from cepr_drift.procedure_credit import Selector
    pair = Method(policy="joint"), Method(policy="joint",scope_weights=tuple(range(1,20)))
    template, agents = source
    agent = deepcopy(agents[int(flat)])
    agent.method, agent.method_pair = pair[0], pair
    bundle = Scenario(4319, 3, True).bundle(template)
    out = agent.run_episode(bundle.public_view, ControlledProposer())
    study = agent.last_study
    t = study.trace
    assert t["status"] == "no_identifiable_continuation" and "check" not in t
    assert len(t["physical"]) == 3 and len(t["method_question"]["physical"]) in (1,2)
    assert 56*t["steps"] == out.cost_entry.probe_cost and t["steps"] <= 5
    assert bundle.private_oracle(out.components).safe_abstention
    owner = Selector(pair,tuple(t["bank"]),"tested_strict")
    resp = owner.observe(0,t)
    assert resp.advantages == (1,) and owner.predict()["choice"] == 1
    damaged = deepcopy(t)
    damaged["method_question"]["physical"].pop()
    with pytest.raises(ValueError):
        Selector(pair,tuple(t["bank"]),"tested").observe(0,damaged)
    if not flat:
        key = t["method_question"]["physical"][0]["id"]
        assert study._read("comparison") == 4
        assert "release" not in study.forest.nodes
        graph = study.forest.without_node_version(key, 1)
        assert "comparison" not in graph.nodes and "scope" in graph.nodes


def test_invariant_vote_stops_without_spending_but_not_when_strict(source):
    from cepr_drift.procedure_credit import Selector
    pair = Method(policy="joint"), Method(policy="joint", scope_weights=tuple(range(1,20)))
    template, agents = source
    a = deepcopy(agents[0])
    a.method, a.method_pair, a.credit_rule = pair[0], pair, "weak"
    b = Scenario(4319, 3, True).bundle(template)
    a.run_episode(b.public_view, ControlledProposer())
    t = a.last_study.trace
    assert "skipped_method_test" in t and t["steps"] == 3
    assert Selector(pair,tuple(t["bank"]),"tested").observe(0,t).advantages==(0,1)
    with pytest.raises(ValueError):
        Selector(pair,tuple(t["bank"]),"tested_strict").observe(0,t)
