from cepr_drift.service_research import LANGUAGE, Return, schedule
from cepr_drift.service_design import Method
from cepr_drift.service_revision import revise


def test_failed_guess_does_not_refute_every_explanation():
    right = next(r for r in LANGUAGE if "second" in LANGUAGE[r])
    old = Method("staged",(right,))
    result = revise(old,[Return(((0,0),),schedule(0),2,False)])
    assert result["method"]==old.digest and not result["reopen"]
    assert result["retained"]==old.rules


def test_refutation_keeps_old_scope_and_preserves_empty_replacement():
    old = Method("joint",((4,)*25,))
    evidence = Return(((0,0),(4,0)),schedule(4),3,False)
    new = revise(old,[evidence])
    assert new["reopen"] and new["parent"]==old.digest
    assert new["retained"]==old.rules and new["rules"] and new["method"]!=old.digest
    other = Return(evidence.tape,schedule(4),3,True)
    failure = revise(old,[other,evidence])
    assert failure["reopen"] and not failure["rules"] and "method" not in failure
    assert failure["last_refuted_at"]==1


def test_blind_policy_cannot_know_a_counterfactual_regime():
    import pytest
    from scripts.cepr_drift.service_replication import compare
    from cepr_drift.suites.service_preview import Scenario
    from dataclasses import asdict
    def record(k):
        return dict(scenario=asdict(Scenario((2,4),k,1,(0,1))),
                    public=dict(tape=[]),digest="fixed",targets=[True]*4)
    with pytest.raises(ValueError,match="bound"):
        compare([record(2)],[record(4)])
    with pytest.raises(ValueError,match="choice"):
        compare([record(2)],[dict(record(4),digest="changed")])
    assert compare([record(2)],[dict(record(4),targets=[False]*4)])["upper_bound"]==1
