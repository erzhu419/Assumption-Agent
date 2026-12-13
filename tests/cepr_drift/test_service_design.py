from itertools import product
import pytest

from cepr_drift.inquiry import Unresolved
from cepr_drift.service_research import INITIAL, CELLS, LANGUAGE, schedule
from cepr_drift.service_design import Method, design, ServiceInquiry
from cepr_drift.suites.service_preview import Scenario

BANK = ("a","b")
RULE = tuple((a+b)//2 for a,b in CELLS)


def item(cell, method, flat=False):
    d = Scenario(cell,0,4,(0,1)).open(BANK, lambda role,p,n: p==BANK[n])
    return ServiceInquiry(d,method,flat=flat)


def test_design_information_bounds():
    assert RULE in LANGUAGE
    p = design(Method("joint",(RULE,)))
    assert p.panel(5)[:2] == (13,21)
    assert p.choose(INITIAL,4)[0].identified_mass == 21
    x, y = p.choose(INITIAL,5)
    assert (x.identified_mass,x.weighted_cost,y)==(25,100,25)


def test_same_tape_flat_and_dependency_chain():
    for strategy in ("static","staged","greedy","joint"):
        m = Method(strategy,(RULE,))
        cost = solved = exact = 0
        for c,r in zip(CELLS,RULE):
            q = item(c,m)
            draft,tape,notes = q.run()
            assert (draft,tape,notes) == item(c,m,True).run()
            solved += int(notes['identified'])
            exact += int(draft.choices==schedule(r))
            cost += len(tape)
            assert len(tape) <= 5 and (not notes['identified'] or draft.choices==schedule(r))
            if tape:
                with pytest.raises(Unresolved):
                    q.invalidate("trial0")
        if strategy == "joint":
            assert cost==100
        if strategy in ("joint","staged"):
            assert solved==exact==25
        if strategy=="static":
            assert (solved,exact)==(13,21)


def test_disagreement_stops_without_false_certainty():
    m = Method("joint", ((0,)*25,(4,)*25))
    q = item((3,4),m)
    _,tape,notes = q.run()
    assert not tape and not notes["identified"] and notes["feasible"]==[0,4]


def test_recovery_and_false_pass_accounting(tmp_path):
    from scripts.cepr_drift.service_benchmark import run, researcher, withdrawal
    from scripts.cepr_drift.service_lab import PAIR
    class Mock:
        def accept(self, role, p, n):
            return p==PAIR[n]
    m = Method("staged",(RULE,))
    scenarios = [Scenario((2,2),n,1,(1,0)) for n in (2,4)]
    rows,s = run(Mock(),tmp_path,"small",scenarios,researcher(m,withdraw=True))
    assert (s['exact'],s['checks'],s['wrong_release'])==(1,2,1)
    assert withdrawal(rows)["blocked"]==2
    assert rows[0]['public']==rows[1]['public']
    assert s["reads"] <= 12
