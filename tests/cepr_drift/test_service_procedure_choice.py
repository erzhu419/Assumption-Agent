import pytest
from cepr_drift.service_procedure_choice import ResearchReturns, Return


def test_xor_zero_immediate_gain_enables_second_question():
    learner = ResearchReturns(('retain', 'replace'), 2)
    learner.add('source', (Return(s, (2, 0) if s[0] == s[1] else (0, 2))
                           for s in ('00', '01', '10', '11')))
    assert learner.fit(1).total == 4
    assert learner.fit(1).tree.field is None
    model = learner.fit()
    assert model.total == 8
    assert model.select('10') == 'replace'
    with pytest.raises(ValueError):
        model.select('0')


def test_revision_and_retraction_leave_frozen_rule_intact():
    learner = ResearchReturns(('a','b','c'),2)
    learner.add('one',[Return('01',(0,1,0),2)])
    old = learner.fit()
    learner.add('two',[Return('01',(0,0,3))])
    assert learner.fit().select('01') == 'c'
    assert old.select('01') == 'b'
    with pytest.raises(ValueError):
        learner.add('two',[Return('01',(0,0,3))])
    learner.withdraw('two')
    assert learner.fit() == old
    learner.withdraw('one')
    assert learner.fit().select('00') == 'a'


@pytest.mark.parametrize('bad',[Return('01',(0,)),Return('0x',(0,0)),Return('10',(6,0)),
                                 Return('00',(True,0)),Return('00',(0,0),-1)])
def test_reject_invalid_evidence_atomically(bad):
    learner = ResearchReturns(('a','b'),2)
    with pytest.raises(ValueError):
        learner.add('one', [Return('01',(1,0)),bad])
    assert not learner.fit().sources
