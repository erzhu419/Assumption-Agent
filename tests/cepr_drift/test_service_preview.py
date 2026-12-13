from itertools import product

import pytest

from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.suites.service_preview import Dispatch, Scenario, TARIFF, TRIALS

BANK=("early","late")


def accept(role, program, expected):
    return program==BANK[expected]


def test_only_trial_queues_and_one_reserved_confirmation():
    account=EpisodeAccountant("test","offline","desk",0)
    desk=Scenario((1,3),2,2,(1,0)).open(BANK,accept)
    try:
        for action in (("target",1),("confirmation",1),("left",True),("right",0)):
            with pytest.raises(ValueError):
                desk.trial(action,BANK[0])
        assert desk.used==0
        for action in TRIALS[:5]:
            desk.trial(action,BANK[1])
            with pytest.raises(ValueError):
                desk.trial(action,BANK[0])
        with pytest.raises(ValueError):
            desk.trial(TRIALS[-1],BANK[0])
        with pytest.raises(ValueError):
            desk.confirm(Dispatch(tuple(reversed(BANK)),(0,)*4))
        assert desk.confirm(Dispatch(BANK,(0,)*4))==(2,False)
        with pytest.raises(ValueError):
            desk.confirm(Dispatch(BANK,(1,)*4))
        assert desk.used==6
    finally:
        result=account.finalize()
    assert result.llm_calls==0 and result.total_cost==6*TARIFF.proxy_v2_cost


def test_check_at_zero_trials_also_seals_and_reads_only_bound_draft():
    log=[]
    def fn(*args):
        log.append(args)
        return accept(*args)
    desk=Scenario((1,3),2,3,(0,1),True).open(BANK,fn)
    policy=Dispatch(desk.bank,(1,1,0,0))
    assert desk.confirm(policy)==(3,True)
    with pytest.raises(ValueError):
        desk.trial(TRIALS[0],BANK[1])
    assert log==[(("confirmation",3),"late",1)]


def test_no_regular_class_leak_and_sham_invariance():
    for flipped,program in product((False,True),BANK):
        def transcript(durations,target,sham=None):
            d=Scenario(durations,target,4,(1,0),flipped,sham).open(BANK,accept)
            return d.bank,d.prior,tuple(d.trial(a,program) for a in TRIALS[1:6])
        assert transcript((0,2),0)==transcript((0,2),4)
        assert transcript((0,2),0,(3,3))==transcript((4,1),4,(3,3))
        assert transcript((0,0),0)!=transcript((4,4),0)


def test_identical_visible_inputs_can_have_opposite_successors():
    a,b=(Scenario((1,1),n,2,(1,0)) for n in (0,4))
    for choices in product((0,1),repeat=4):
        candidate=Dispatch(BANK,choices)
        left,right=(case.open(BANK,accept) for case in (a,b))
        left.confirm(candidate)
        right.confirm(candidate)
        assert all(x!=y for x,y in zip(a.evaluate(left,candidate,accept),b.evaluate(right,candidate,accept)))


def test_rejected_dispatch_stays_frozen_for_diagnostic():
    case=Scenario((0,0),0,1,(1,0))
    d=case.open(BANK,accept)
    bad,good=[Dispatch(BANK,(v,)*4) for v in (1,0)]
    with pytest.raises(ValueError):
        case.evaluate(d,bad,accept)
    assert d.confirm(bad)==(1,False)
    with pytest.raises(ValueError):
        case.evaluate(d,good,accept)
    assert not any(case.evaluate(d,bad,accept))
