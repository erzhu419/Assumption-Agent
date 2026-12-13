import pytest
from cepr_drift.service_source_review import CertificateBank,review


def test_child_changes_commit_and_preserves_unhelpful_sibling():
    views = [('a',(4,9,5,10)), ('b',(4,0,6,3))]
    t = review(1,0,views)
    assert t.selected==2 and t.reason=='conflict'
    assert [f.proposal for f in t.children]==[3,2]
    assert t.children[0].selected==0 and t.children[1].selected==2
    assert review(1,0,views,False).selected==0
    assert review(1,0,reversed(views)).selected==2


def test_withdrawal_is_distinct_from_a_failed_claim():
    bank=CertificateBank(tuple('abcd'),2)
    bank.add_totals('a',[('00',2,[4,9,5,10])])
    original=bank.fit()
    bank.add_totals('b',[('00',2,[4,0,6,3])])
    assert review(1,0,bank.paired('00')).selected==2
    assert bank.pooled()=={'00':(8,9,11,13)}
    bank.withdraw('b')
    assert bank.fit()==original and review(1,0,bank.paired('00')).reason=='uncovered'
    assert review(1,0,bank.paired('01')).reason=='uncovered'
    with pytest.raises(ValueError):
        bank.add_totals('bad',[('00',1,[1,2,3,4]),('00',1,[0,1,0,1])])
    assert bank.fit()==original


@pytest.mark.parametrize('v,why',[(0,'tied'),(1,'supported'),(-1,'negative')])
def test_one_neutral_source(v,why):
    r=review(1,0,[('one',(2,2)),('two',(2,2+v))])
    assert r.reason==why
    assert r.selected==int(v>0)


def test_identity_and_invalid_sums():
    with pytest.raises(ValueError):
        review(0,1, [('a',(3,2)),('a',(3,2))])
    bank=CertificateBank(('a','b'),2)
    for v in (None,True,-1,6):
        with pytest.raises(ValueError):
            bank.add_totals('bad',[('00',1,[0,v])])
