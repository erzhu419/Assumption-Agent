import pytest

from cepr_drift.identification import INITIAL, RULES, compatible, scopes
from cepr_drift.inquiry import Method
from cepr_drift.procedure_credit import credit, estimate, profile, Selector


def test_support_is_sound_for_every_world_including_weak_cases():
    # Distinct positive priors. No hidden labels or evaluation fixtures needed.
    pair = Method(policy="joint"), Method(policy="joint", scope_weights=tuple(1+i for i in range(len(RULES))))
    for c, m in enumerate(pair):
        for w in INITIAL:
            tape, found = profile(m)[w]
            result = credit(pair, c, tape)
            expected = int(profile(pair[1])[w][1])-int(profile(pair[0])[w][1])
            assert expected in result.advantages
            live = INITIAL
            for a, v in tape:
                live = compatible(live, a, v)
            assert result.identified == found == (len(scopes(live)) == 1)
            if len(tape) > 1:
                with pytest.raises(ValueError):
                    credit(pair, c, tape[:-1])


def test_transition_competes_with_stationarity():
    assert estimate([])[0] == .5
    assert estimate([0, 1]*5)[0] < .5
    assert estimate([1, 0]*5)[0] > .5
    assert estimate([0, 1]*5)[1] > .9
    assert estimate([0]*10)[0] < .1
    with pytest.raises(ValueError):
        Selector((Method(), Method()), ())


def test_selector_consumes_only_real_measurements_before_next_decision():
    from cepr_drift.types import canonical_sha256
    pair = Method(policy="joint"), Method(policy="joint", scope_weights=tuple(1+i for i in range(len(RULES))))
    s = Selector(pair, ("a", "b"))
    raw, _ = profile(pair[0])[0]
    events = [dict(action=a, value=v, invoice={"v": v}, observed=v) for a,v in raw]
    t = dict(physical=events, instrument=[6, True, list(range(8))], bank=s.bank,
             method=pair[0].digest, body_predictions=[canonical_sha256({"v": v}) for v in (0, 1)])
    before = s.predict()
    other = Selector(pair, s.bank)
    r = s.observe(1, t)
    assert other.observe(1, dict(t, surviving=[], check=False, status="failed", score=0)) == r
    assert other.predict() == s.predict() and before["signals"] == 0
    with pytest.raises(ValueError):
        s.observe(1, t)
    clean = Selector(pair, s.bank)
    with pytest.raises(ValueError):
        clean.observe(2, dict(t, bank=list(reversed(s.bank))))
    events[0]["value"] = -1
    with pytest.raises(ValueError):
        clean.observe(3, t)
    assert clean.predict() == before


def test_fixed_marginals_and_new_renamed_scopes():
    from collections import Counter
    from scripts.cepr_drift.procedure_stream import streams
    groups = dict(streams())
    assert len(groups) == 4
    assert len({s.salt for g in groups.values() for s in g}) == 72
    expected = Counter((s.switch, s.disjunction) for s in groups["forward"])
    for g in groups.values():
        assert Counter((s.switch, s.disjunction) for s in g) == expected


def test_grade_does_not_control_method_selection():
    from scripts.cepr_drift.compare_feedback import replay
    def stream(score):
        return [{j:({"credit":y}, score, 5) for j in (0,1)} for y in (1,1,0,None,1,0,1)]
    assert replay(stream(1), "credit")[2] == replay(stream(0), "credit")[2]


def test_withdrawing_monotonicity_produces_unobserved_rivals():
    from scripts.cepr_drift.check_guard_scope import agreement, possible, EXCEPTION, GENERAL
    from cepr_drift.identification import RULES
    tape = ((3,0),(5,0),(6,0),(7,0))
    assert agreement(possible(tape, RULES)) == 255
    for family in (EXCEPTION, GENERAL):
        more = possible(tape, family, (1,0))
        assert (1 << 2, (0,1,2)) in more
        assert agreement(more) == sum(1<<i for i in (0,1,3,5,6,7))
        assert not possible(tape, family, (7,1))
    with pytest.raises(ValueError):
        agreement([])


def test_known_bits_are_invariant_to_wiring_disagreement():
    from scripts.cepr_drift.check_guard_scope import agreement, possible, GENERAL
    tape = ((1,1),)
    assert agreement(possible(tape, GENERAL)) == 1
    assert agreement(possible(tape+((8,2),), GENERAL)) == 17


def test_contrast_audits_full_world_table():
    from scripts.cepr_drift.verify_contrast import check
    pair = Method(policy="joint"), Method(policy="joint",scope_weights=tuple(range(1,20)))
    audit = check(pair)
    assert audit["0_resolved"] == 36 and audit["1_resolved"] == 24
    assert audit["0_identified"] == audit["1_identified"] == 66


def test_expected_no_advantage_under_independent_resampling():
    from scripts.cepr_drift.decision_value import two_step
    pair = Method(policy="joint"), Method(policy="joint",scope_weights=tuple(range(1,20)))
    report = two_step(pair)
    assert report["vote_changes"]["tested"] == 0
    for arm in report["pairs"].values():
        iid = arm["independent"]
        assert iid["n"] == 114**2 and iid["gains"] == iid["losses"]


def test_source_free_dual_covers_distinct_worlds():
    from scripts.cepr_drift.source_necessity import dual, orientations, compare
    assert {dual(r) for r in RULES} == set(RULES)
    low, high = orientations()
    assert all(dual(dual(r)) == r for r in RULES)
    assert compare(low,high)["coverage_changed"] == 84
