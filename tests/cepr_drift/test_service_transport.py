from itertools import product

import pytest

from cepr_drift.service_research import schedule
from cepr_drift.service_transport import ALL,SAME,MAPS,Predictions
from scripts.cepr_drift.service_transport import integrate


def test_compatibility_across_delayed_decisions():
    x=Predictions(schedule(1),tuple(frozenset([1+2*f[0]]) for f in MAPS))
    y=Predictions(schedule(3),tuple(frozenset([1+2*f[1]]) for f in MAPS))
    assert x.check(ALL,1,True)==(False,ALL)
    allowed,prior=x.check(ALL,2,True)
    assert allowed and prior.bit_count()==2
    assert y.check(prior,3,True)==(True,SAME)
    assert x.check(SAME,1,True)==(True,SAME)
    assert x.check(SAME,2,False)==(False,0)
    assert x.check(0,1,True)==(False,0)
    with pytest.raises(ValueError):
        x.check(SAME,0,True)


def test_integrated_paths_equal_explicit_short_sequence():
    rows={}
    for i,k,slot,t in product(range(3),range(2),range(1,5),range(2)):
        pred=Predictions(schedule(1),tuple(frozenset([1+2*f[k]]) for f in MAPS))
        rows[i,k,slot,t]=pred,t==0 or slot in (1,4),t==0
    s=integrate(rows,"iid","infer",0,1,0,n=3)
    accepted=errors=0
    for worlds in product(product(range(1,5),range(2)),repeat=3):
        prior=ALL
        for i,(slot,t) in enumerate(worlds):
            prediction,passed,correct=rows[i,i%2,slot,t]
            release,prior=prediction.check(prior,slot,passed)
            accepted+=release
            errors+=release and not correct
    assert (s["paths"],s["released"],s["wrong"])==(8**3,accepted,errors)
