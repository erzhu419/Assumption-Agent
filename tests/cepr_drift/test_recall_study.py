from types import SimpleNamespace
import pytest
from cepr_drift.inquiry import QuestionSession, Unresolved
from cepr_drift.recall_study import single_edit


def test_coupled_predecessor_cannot_be_reactivated_one_piece_at_a_time():
    active=dict(a="y",b="z")
    candidate=dict(a="x",b="z")
    assert single_edit(active,candidate,{},set())
    assert not single_edit(active,candidate,{},{"a"})
    assert not single_edit(active,dict(a="x",b="x"),{},set())
    assert not single_edit(active,dict(a="x"),{},set())
    assert not single_edit(active,candidate,dict(b=SimpleNamespace(coupled_components=("a",))),set())


def test_withdrawn_evidence_blocks_parent_even_when_answer_is_cached():
    q=QuestionSession("transfer")
    q._ask("test","Is the prior code supported again?")
    q._ask("recover","Is reuse available?",depends_on=["test"])
    with pytest.raises(Unresolved):
        q._answer("recover",1,"root",{})
    q._answer("test",1,"leaf",{})
    q._answer("recover",q._read("test"),"root",{})
    assert q._read("recover")==1
    q.forest=q.forest.without_node_version("test",1)
    with pytest.raises(Unresolved):
        q._read("recover")


def test_same_witness_scopes_require_matching_contract_and_reject_revoked_support():
    from cepr_drift.recall_study import RecallStudy
    from cepr_drift.suites.rule_repo import build_rule_repo_suite
    from cepr_drift.types import canonical_sha256
    from cepr_drift.return_evidence import ReturnQuestion
    from dataclasses import replace
    agent=RecallStudy(dict(source="frozen",rules=["not_opposition_majority"]))
    agent.mode="learned"
    stream=build_rule_repo_suite(100)["1C_micro_repo"]
    a,b,c=[item.public_view for item in stream[:3]]
    old=dict(program="old")
    active=dict(program="current")
    q=ReturnQuestion(b,old,active)
    record=dict(inputs=sorted(a.observation_digests()|b.observation_digests()),
                raw=canonical_sha256(old),revised=canonical_sha256(active),
                origin=b.input_digest(),witnesses=[a.input_digest()],source="frozen",forecast="raw")
    agent.pending=[(q,record,canonical_sha256(record))]
    def unavailable(candidate):
        raise AssertionError("should not test a withdrawn candidate")
    agent._history=[SimpleNamespace(view=v,components=p,admittance=SimpleNamespace(completed=True),
                                    anchor=SimpleNamespace(revoked=v is a)) for v,p in [(a,old),(b,active)]]
    observed=SimpleNamespace(passed=False,safety_verified=True,safe_abstention=False,abstained_cases=0)
    assert agent._recover(replace(c,public_verifier=unavailable),active,observed) is None
    agent._history[0].anchor.revoked=False
    assert agent._recover(replace(c,public_verifier=unavailable,task_spec_text="changed"),active,observed) is None
    assert not agent.events


def test_prior_bundle_cannot_be_separated_by_later_ordinary_dispatch():
    prior=[("b",SimpleNamespace(coupled_components=("a","b")))]
    assert not single_edit(dict(a="x",b="b"),dict(a="y",b="b"),{},set(),prior)
