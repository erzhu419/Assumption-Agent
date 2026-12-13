import pytest

from cepr_drift.identification import (Planner, RULES, certify, compatible, forecast, scopes)


@pytest.mark.parametrize("mode", ["bound", "joint", "ideal"])
def test_identifiable_certificates_are_exact(mode):
    plan = Planner(mode)
    assert 0 < certify(plan)["identified"] <= len(plan.initial)
    assert plan.choose(plan.initial, 0).action is None
    assert plan.choose(plan.initial, 4).identified_mass <= plan.choose(plan.initial, 5).identified_mass


def test_unsupported_actions_and_no_silent_prior_filter():
    p = Planner(available=(0, 7), lamps=False)
    assert p.choose(p.initial, 5).action == 7
    assert scopes(compatible(p.initial, 7, 0)) == {0}
    assert p.choose(compatible(p.initial, 7, 1), 4).action is None
    with pytest.raises(ValueError):
        Planner(weights=[0] + [1] * (len(RULES) - 1))


def test_wiring_is_one_global_witness():
    p = Planner()
    state = compatible(p.initial, 1, 1)
    state = compatible(state, 8, 2)
    assert state and all(forecast(w, 1) == 1 and forecast(w, 8) == 2 for w in state)
    assert all(rule & 1 << 4 for rule in scopes(state))


def test_ambiguous_returns_are_one_vote_and_invariant_to_field_names():
    from cepr_drift.identification import posterior_weights
    partial = dict(status="budget_before_discrimination", surviving=[0, 170])
    weights = posterior_weights([partial])
    assert weights[RULES.index(170)] == weights[RULES.index(204)] == weights[RULES.index(240)]
    assert weights[RULES.index(0)] > weights[RULES.index(240)] > min(weights)
    assert posterior_weights([partial], True) == (1,) * 19
    with pytest.raises(ValueError):
        posterior_weights([dict(partial, surviving=[])])


def test_archival_reconstruction_does_not_drop_the_strong_baseline():
    from cepr_drift.inquiry import Method, propose_methods
    past = [dict(status="admitted", tests=[{"logical": k}], arity=1, surviving=[170],
                 reconstructed_from="archived") for k in (1, 3, 7)]
    family = propose_methods(past)
    assert Method(policy="minimax") in family
    assert all(Method(prefix_arity=k) in family for k in (1, 2, 3))


def test_reloaded_instrument_is_equivalent_but_changed_cap_is_not():
    import json
    from cepr_drift.inquiry import Method, select_method
    m = Method()
    row = dict(method=m.digest, scope="s", pair="p", bank=["a", "b"], instrument=[6, True, (0, 7)],
               status="admitted", work=12, steps=4)
    saved = json.loads(json.dumps(row))
    select_method([(m, [saved]), (m, [row])])
    saved["instrument"][0] = 5
    with pytest.raises(ValueError):
        select_method([(m, [saved]), (m, [row])])


def test_joint_coverage_bound_preserves_all_compatible_worlds():
    from scripts.cepr_drift.coverage_frontier import coverage, verify, skyline
    result = coverage()
    assert result["worlds"] == [42, 18, 54]
    assert max(x+y for x, y, _ in result["frontier"]) == 42
    assert (42, 0, 24) in result["frontier"]
    assert (24, 18, 24) in result["frontier"]
    assert verify(result)["(1, 1, 1)"] == 66
    assert skyline((p for r in result["roots"].values() for p in r)) == result["frontier"]
    for i, j in ((1, 2), (1, 4), (3, 5), (3, 6), (8, 9), (8, 10)):
        assert result["roots"][i] == result["roots"][j]
