from itertools import product

import pytest

from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.service_intervention import ShiftPlan, ShiftInquiry
from cepr_drift.service_research import CELLS, schedule
from cepr_drift.suites.service_preview import Dispatch, TARIFF, TRIALS
from cepr_drift.suites.service_shift import ShiftScenario, MENU

BANK = ("a","b")
RULES = tuple(tuple(f(l,r) for l,r in CELLS) for f in (lambda l,r:(l+r)//2,max))


def opened(cell, law, flip=False, target=None):
    t = RULES[law][CELLS.index(cell)] if target is None else target
    w = ShiftScenario(cell,t,1,(1,0),flip,trial_process=law)
    return w.open(BANK,lambda role,p,w: p==BANK[w])


def test_eligibility_never_queries_the_hidden_boundary():
    for n,index,flip in product(range(5),range(2),(True,False)):
        desk = opened((n,3),1,flip)
        program = desk.bank[index]
        for action in (("left",-1,1),("left",1,1),("target",2),("left",True,2)):
            with pytest.raises(ValueError):
                desk.trial(action,program)
        assert desk.used==0
        desk.trial(("left",2),program)
        allowed = -1 if n>=2 else 1
        with pytest.raises(ValueError):
            desk.trial(("left",-allowed,1),program)
        for t in range(1,5):
            assert desk.trial(("left",allowed,t),program)==(index==int(t<=max(n+allowed,3)))
        with pytest.raises(ValueError):
            desk.trial(("left",allowed,1),program)
        assert desk.used==5


def test_temporary_change_is_metered_not_a_regular_query():
    account = EpisodeAccountant("test","offline","shift",0)
    try:
        desk = opened((2,1),0)
        assert desk.trial(("left",2),BANK[1])
        assert not desk.trial(("left",-1,2),BANK[1])
        with pytest.raises(ValueError):
            desk.trial(("left",-1,2),BANK[0])
        assert desk.trial(("left",1),BANK[1])
        assert desk.confirm(Dispatch(BANK,schedule(1)))==(1,True)
        with pytest.raises(ValueError):
            desk.trial(("left",-1,3),BANK[1])
        with pytest.raises(ValueError):
            desk.confirm(Dispatch(BANK,schedule(2)))
    finally:
        bill=account.finalize()
    assert bill.total_cost==4*TARIFF.proxy_v2_cost


def test_private_target_independent_and_proxy_splits_forbidden():
    p = ShiftPlan(RULES)
    for cell,law in product(CELLS,(0,1)):
        draft,tape,notes = ShiftInquiry(opened(cell,law,target=0),p).run()
        assert (draft,tape,notes)==ShiftInquiry(opened(cell,law,target=4),p,flat=True).run()
        assert 1<=len(tape)<=5 and len(set(i for i,_ in tape))==len(tape)
        for (i,y),event in zip(tape,notes["trace"]):
            assert event["forecasts"][y] & (1 << (law*25+CELLS.index(cell)))
            if i>=len(TRIALS):
                assert all(m & event["prior"] not in event["forecasts"] for m in p.private)
    with pytest.raises(ValueError):
        ShiftInquiry(opened((0,4),1),ShiftPlan(RULES,strict=False))


@pytest.mark.parametrize("edits,expected",[(0,(10,30,188)),(1,(35,44,246)),(5,(37,45,241))])
def test_design_mass_and_execution_agree(edits,expected):
    p = ShiftPlan(RULES)
    solved = hits = cost = 0
    for cell,law in product(CELLS,(0,1)):
        draft,tape,notes = ShiftInquiry(opened(cell,law),p,edits=edits,flat=True).run()
        solved += int(notes["identified"])
        hits += int(draft.choices==schedule(RULES[law][CELLS.index(cell)]))
        cost += len(tape)
        assert sum(a>=8 for a,_ in tape)<=edits
    result,n = p.choose(p.initial,0,5,edits)
    assert (solved,hits,cost)==(result.identified_mass,n,result.weighted_cost)==expected


def test_mask_before_planning_cannot_leak_trial_process():
    p=ShiftPlan(RULES)
    for cell in CELLS:
        a,b=[ShiftInquiry(opened(cell,k),p,erase=True,flat=True).run() for k in (0,1)]
        assert a==b
        assert all(v==-1 for i,v in a[1] if i>=8)
