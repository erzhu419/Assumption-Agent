import pytest
from cepr_drift.service_local_revision import refine

P = [('00',1,(5,0)),('01',1,(0,4)),('10',1,(0,5)),('11',1,(0,2))]
Q = [('00',1,(4,1)),('01',1,(0,3)),('10',1,(0,3)),('11',1,(1,2))]

def test_positive_child_and_blocked_return():
    src={'b':Q,'a':P}
    full,reports=refine(src,2,2,0,(0,1))
    flat,checks=refine(src,2,2,0,(0,1),blocked=True)
    assert reports==checks and full.total-flat.total==7
    assert full.select('01')==1 and flat.select('01')==0
    assert reports[0].challenges[0].gains==(3,4)
    assert reports[1].selected is None
    assert refine({'a':P,'b':Q},2,2,0,(0,1))==(full,reports)
    solo,none=refine({'a':P},2,2,0,(0,1))
    assert not none and solo.tree.field is None and full.select('01')==1

def test_child_cannot_overrule_parent_on_one_source_or_tie():
    for r,why in [(Q[:1]+Q[2:],'uncovered'),(Q[:1]+[('01',1,(4,0))]+Q[2:],'conflict')]:
        p,c=refine({'a':P,'b':r},2,2,0,(0,1),fields=(1,-1))
        assert p.select('01')==0 and c[0].findings[1][1].reason==why
    tie=[('00',1,(4,4)),('01',1,(3,3))]
    p,c=refine({'a':tie,'b':tie},2,2,0,(1,0),fields=(1,-1))
    assert p.select('01')==1 and c[0].result.field is None

def test_no_imputation_or_malformed_choices():
    for fields in [(0,1), (2,1), (True,1)]:
        with pytest.raises(ValueError):
            refine({'a':P,'b':Q},2,2,0,(0,1),fields=fields)
    with pytest.raises(ValueError):
        refine({'a':P,'b':Q+Q},2,2,0,(0,1))
