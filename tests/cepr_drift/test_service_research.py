from itertools import product
import pytest

from cepr_drift.service_research import (
    LANGUAGE, Return, calibrate, induce, schedule, support)
from cepr_drift.suites.service_preview import Scenario

BANK = ("a","b")


def test_aliases_and_mixed_public_returns():
    assert sum(map(len, LANGUAGE.values())) > len(LANGUAGE)
    a = Return(((1,1),), schedule(4), 2, True)
    b = Return(a.tape, schedule(0), 2, False)
    assert a.surviving(LANGUAGE) == b.surviving(LANGUAGE)
    # The right queue remains unobserved, both outcomes of a check can be compatible.
    right = next(r for r in LANGUAGE if "second" in LANGUAGE[r])
    assert induce([a, Return(a.tape,a.assignment,2,False)], (right,))['rules'] == (right,)
    assert induce([a, Return(a.tape,a.assignment,2,False)], ((0,)*25,))['rules'] == ()
    with pytest.raises(ValueError):
        induce([])


def test_theory_elimination_cannot_silently_relabel_measurements():
    with pytest.raises(ValueError):
        support(((0,1),(0,0)))
    with pytest.raises(ValueError, match="prefix"):
        induce([Return(((0,0),(1,1)), schedule(1), 1, True)])


def test_calibration_cannot_read_target_and_obeys_history_symmetry():
    for pair in product(range(5), repeat=2):
        tapes, policies = set(), set()
        for k, flip in product((0,4),(True,False)):
            world = Scenario(pair, k, 2, (int(flip), int(not flip)), flip)
            desk = world.open(BANK, lambda role, p, n: p == BANK[n])
            d, tape = calibrate(desk)
            assert desk.used == len(tape) <= 5
            assert (5*pair[0]+pair[1]) in support(tape)
            tapes.add(tape)
            policies.add(d.choices)
        assert len(tapes) == len(policies) == 1
