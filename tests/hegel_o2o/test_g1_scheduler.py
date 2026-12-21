"""Compare public decisions at identical prices and verify the actual kernel spend."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o import ActionVerb as V, EpisodeState, ProbeQuery, TariffTable, WireAction
from hegel_o2o._g1_families import REGIMES
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.g1_env import (
    LiveDeterministicScheduler, MixtureAwareBlindPolicy, PublicEpisodeState,
    make_episode, make_family_spec, run_episode,
)


def _action_cost(state, action):
    """Reprice the scheduled action independently, using the pre-action menu."""
    if action.verb is V.PROBE:
        return next(q.price for q in state.probes if q.query == action.payload)
    if action.verb is V.ROUTE_TREE:
        return state.route_costs[action.target_id]
    if action.verb is V.ABSTAIN:
        return state.price("abstain")
    if action.verb is V.COMMIT:
        return len(state.obligations) * state.price("verify")
    assert action.verb in (V.REFUTE, V.AUFHEBUNG_LIFT)
    lift = action.verb is V.AUFHEBUNG_LIFT and action.payload.mode == "schema_lift"
    return state.price("verify") + (state.price("schema_lift") if lift else 0)


@pytest.mark.parametrize("domain,regime", [(d, r) for d in REGIMES for r in REGIMES[d]])
@pytest.mark.parametrize("depth", [1, 2])
def test_live_scheduler_pays_for_every_action(monkeypatch, domain, regime, depth):
    env = make_episode(make_family_spec(domain, regime, seed=3))
    scheduler = LiveDeterministicScheduler(depth)
    scheduled, executed, costs = [], [], []
    execute = env.kernel.execute

    def schedule(state):
        assert type(state) is PublicEpisodeState
        action = scheduler.choose(state)
        scheduled.append(action)
        costs.append(_action_cost(state, action))
        return action

    def record(action):
        executed.append(action)
        return execute(action)

    monkeypatch.setattr(env.kernel, "execute", record)
    result = run_episode(env, schedule, check_rebuild=True)
    assert scheduled == executed
    assert result.parse_ok and result.exec_ok and not result.truncated
    assert result.state is not EpisodeState.ACTIVE
    assert [r.cost for r in env.public_state().receipts] == costs
    assert sum(costs) == result.total_cost == env.kernel.journal.reconstructed_tariff_spend(env.tariffs)
    assert result.net_utility == result.delivery_accuracy - env.lambda_c * sum(costs)
    assert -env.lambda_c * env.spec.budget <= result.net_utility <= 1
    assert env.kernel.full_rebuild_verify()
    if depth == 2:
        if regime == "confounded":
            assert result.state is EpisodeState.SEALED_ABSTAINED
        else:
            assert result.delivery_accuracy == 1
    if regime == "xor_twin":
        assert result.mechanism_activations["probe"] == (2 if depth == 2 else 0)


@pytest.mark.parametrize("domain,regime,probes", [
    ("D1", "shift_primary", 1), ("D2", "shift_both", 2), ("D3", "mechanism", 2),
])
def test_public_probe_price_changes_live_purchases(domain, regime, probes):
    spec = make_family_spec(domain, regime)
    key = f"{domain}.probe"
    for price, count in ((F(1, 100), probes), (F(2), 0)):
        tariffs = TariffTable(overrides={key: price})
        env = make_episode(replace(spec, tariffs=tariffs))
        result = run_episode(env, LiveDeterministicScheduler(), check_rebuild=True)
        assert result.mechanism_activations["probe"] == count
        assert env.kernel.journal.cost_counts.get(key, 0) == count
        assert result.lift_admitted is bool(count)
        assert (result.delivery_accuracy == 1) is bool(count)


@pytest.mark.parametrize("domain", REGIMES)
def test_demand_swap_under_one_probe_budget_preserves_submission_cost(domain):
    tariffs = TariffTable()
    budget = tariffs.probe + 2 * tariffs.verify
    spec = make_family_spec(domain, "demand_twin", budget=budget, tariffs=tariffs)
    first, second = spec.obligations_spec
    swapped = (replace(first, weight=second.weight), replace(second, weight=first.weight))
    choices = []
    for clients in (spec.obligations_spec, swapped):
        env = make_episode(replace(spec, obligations_spec=clients))
        state = env.public_state()
        result = run_episode(env, LiveDeterministicScheduler(), check_rebuild=True)
        assert result.total_cost == budget and result.state is EpisodeState.SEALED_COMMITTED
        assert result.mechanism_activations["probe"] == 1
        purchase = env.public_state().receipts[0]
        bit = next(q.inputs[1] for q in state.probes if q.handle == purchase.handle)
        assert bit == max(state.obligations, key=lambda o: o.weight).query[1]
        choices.append(bit)
    assert set(choices) == {0, 1}


def test_only_public_states_and_bounded_depth_are_supported():
    env = make_episode(make_family_spec("D3", "mechanism"))
    with pytest.raises(TypeError):
        LiveDeterministicScheduler().choose(env)
    with pytest.raises(ValueError):
        LiveDeterministicScheduler(depth=3)


@pytest.mark.parametrize("adapter", [D1Contracts, D2FormalSpecs, D3Dynamics])
def test_blind_policy_expected_utility_on_the_preserved_four_family_mixture(adapter):
    policy = MixtureAwareBlindPolicy()
    scenarios = ("xor", "sham", "rare", "nuisance")
    expected = F()
    for family in scenarios:
        prior = adapter().decision_family(family).prior
        for world, probability in enumerate(prior):
            env = adapter(world=world, budget=F(1, 5))
            view = env.observe(family)
            assert all(env.observe(other) == view for other in scenarios)
            receipts = []
            for _ in range(3):
                choice = policy.choose(view, receipts=tuple(receipts), remaining=env.kernel.remaining_budget)
                if isinstance(choice, tuple):
                    env.seal_family(family, choice)
                    expected += probability * env.evaluate_family(family, choice) / len(scenarios)
                    break
                assert isinstance(choice, ProbeQuery) and choice in view.probes
                value = env.kernel.execute(WireAction(V.PROBE, payload=choice))
                receipts.append((choice, value))
            assert env.kernel.state is EpisodeState.SEALED_COMMITTED
            assert env.kernel.full_rebuild_verify()
    assert expected >= F(745, 1000)


def test_blind_policy_conditions_on_paid_receipts_and_rejects_inconsistency():
    env = D1Contracts(world=2, budget=F(1, 10))
    view = env.observe("xor")
    query = view.probes[0]
    value = env.kernel.execute(WireAction(V.PROBE, payload=query))
    receipts = ((query, value),)
    policy = MixtureAwareBlindPolicy()
    assert policy.choose(view, receipts=receipts, remaining=env.kernel.remaining_budget) == (0,)
    with pytest.raises(ValueError):
        policy.choose(view, receipts=receipts + ((query, 1 - value),), remaining=F())
    assert env.kernel.full_rebuild_verify()
