"""End-to-end verification, public information flow and parent-family isolation."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random
import re

import pytest

from hegel_o2o.domains import (
    D1Contracts, D2FormalSpecs, D3Dynamics, Split, SplitCustodyError, SplitManifest,
)
from hegel_o2o.domains import d1_contracts, d2_formal_specs, d3_dynamics, d4_custody_stub
from hegel_o2o.domains.base import family_hash, parent_for_split
from hegel_o2o.domains.d2_formal_specs import check_conjecture
from hegel_o2o.domains.d3_dynamics import LinearRidge, NonlinearDynamics, diagnose
from hegel_o2o.reward_and_replay import CounterfactualForkReplay
from hegel_o2o.schema_lift import eval_ast
from hegel_o2o.types import ActionVerb, EvidenceKind, NodeStatus, ProbeQuery, TariffTable, WireAction

DOMAINS = (D1Contracts, D2FormalSpecs, D3Dynamics)


@pytest.mark.parametrize("adapter", DOMAINS)
def test_domain_probe_verification_and_rebuild_parity(adapter):
    env = adapter()
    assert env.kernel.full_rebuild_verify()
    before = env.observe()
    assert any(o.untouched_sentinel for o in env.obligations)
    for query in before.probes:
        assert env.probe(query) == env.probe(query)
    assert env.kernel.journal.cost_counts["probe"] == 2 * len(before.probes)
    result = env.verify()
    assert result.kind is EvidenceKind.DISPROVED
    assert result.parity and result.counterexamples
    for target, _ in result.counterexamples:
        assert env.kernel.nodes[target].status is NodeStatus.REFUTED
    assert "fallback.client" in env.kernel.grounded
    assert any(n.status is NodeStatus.SUSPECT for n in env.kernel.nodes.values())
    assert env.kernel.full_rebuild_verify()
    assert env.observe() == before


@pytest.mark.parametrize("module", (d1_contracts, d2_formal_specs, d3_dynamics))
def test_executable_domain_lift(module):
    fixture = module.schema_fixture()
    assert fixture.verify().passed
    for obs in (*fixture.witness, *fixture.held_out):
        assert eval_ast(fixture.ast, obs) in fixture.safe_decisions(obs)


@pytest.mark.parametrize("adapter", DOMAINS)
def test_public_projection_is_closed_and_family_specific(adapter, monkeypatch):
    parent = "R2-fault-prevalence"
    env = adapter(parent, world=0)
    other = adapter(parent, world=3)
    view = env.observe()
    assert view == other.observe()
    assert env.observe("rare") == other.observe("sham") == env.observe("nuisance")
    assert {q.name for q in view.probes}.isdisjoint(q.name for q in adapter("next").observe().probes)
    assert all(re.fullmatch("p[0-9a-f]{20}", q.name) and not q.arguments for q in view.probes)
    assert all(re.fullmatch("c[0-9a-f]{20}", key) for key, _ in view.channels)
    fields = dict(env._observables(), regime="R1", culprit_id="fault", prevalence=F(1, 10),
                  post_decision=42, y_next=13)
    monkeypatch.setattr(env, "_observables", lambda: fields)
    assert env.observe() == view
    fields[env.public_channels[0]] = "R2"
    with pytest.raises(TypeError):
        env.observe()
    with pytest.raises(ValueError):
        env.probe(ProbeQuery("culprit_id"))
    with pytest.raises(ValueError):
        env.probe(ProbeQuery(view.probes[0].name, {"field": "y_next"}))


@pytest.mark.parametrize("adapter", DOMAINS)
def test_public_demand_links_survive_probe_randomization(adapter):
    env = adapter("twin")
    demand, swap = env.observe("demand"), env.observe("swap")
    assert demand == replace(swap, weights=tuple(reversed(swap.weights)))
    assert demand == adapter("twin", world=3).observe("demand")
    assert set(demand.client_probe_aliases) == {q.name for q in demand.probes}
    assert demand.client_probe_aliases != adapter("other").observe("swap").client_probe_aliases
    family = env.decision_family("demand")
    for key, (vector, _) in zip(demand.client_probe_aliases, family.clients):
        assert family.tests[key] == vector


@pytest.mark.parametrize("adapter", DOMAINS)
def test_all_active_families_use_executable_measurements(adapter):
    for world in range(4):
        env = adapter(world=world)
        a, b = divmod(world, 2)
        for name in ("demand", "swap", "xor", "rare", "sham", "nuisance"):
            task = env.decision_family(name)
            assert sum(task.prior) == 1
            assert env.observe(name).probes == tuple(task.queries.values())
            for key, query in task.queries.items():
                assert env.probe(query) == task.tests[key][world]
        assert env.score_family("demand", (a, 1 - b)) == 8
        assert env.score_family("swap", (a, 1 - b)) == 2
        assert env.score_family("xor", (a ^ b,)) == 1
        assert env.score_family("sham", (0,)) == 1
        assert env.score_family("nuisance", (a,)) == 1
        assert sum(env.decision_family("rare").prior[2:]) == F(1, 50)
        with pytest.raises(ValueError):
            env.score_family("demand", (a,))


def test_split_custody_and_frozen_accounting():
    clients = D1Contracts.obligations
    tariffs = TariffTable()
    train = parent_for_split("A", Split.TRAIN)
    dev_id = parent_for_split("B", Split.DEV)
    confirm = parent_for_split("C", Split.CONFIRM)
    mapping = {Split.TRAIN: (train,), Split.DEV: (dev_id,), Split.CONFIRM: (confirm,)}
    manifest = SplitManifest.freeze(mapping, tariffs, clients)
    assert all(len(key) == 64 for key, _ in manifest.assignments)
    assert (family_hash(train), Split.TRAIN) in manifest.assignments
    assert manifest.digest() == SplitManifest.freeze(mapping, tariffs, reversed(clients)).digest()
    dev = D1Contracts(dev_id, manifest=manifest)
    assert dev.split is Split.DEV
    with pytest.raises(AttributeError):
        dev.split = Split.TRAIN
    with pytest.raises(SplitCustodyError):
        D1Contracts(dev_id, split=Split.TRAIN, manifest=manifest)
    with pytest.raises(SplitCustodyError):
        D1Contracts("missing", manifest=manifest)
    with pytest.raises(SplitCustodyError):
        SplitManifest.freeze({**mapping, Split.LOCKED_PILOT: (train,)}, tariffs, clients)
    with pytest.raises(SplitCustodyError):
        SplitManifest.freeze({Split.SEALED_D4: ("X",)}, tariffs, clients)
    with pytest.raises(SplitCustodyError):
        manifest.check(replace(tariffs, verify=F(5)), clients)
    with pytest.raises(SplitCustodyError):
        manifest.check(tariffs, (replace(clients[0], weight=7), *clients[1:]))
    with pytest.raises(SplitCustodyError):
        manifest.check(tariffs, (replace(clients[0], query="changed"), *clients[1:]))
    for parent in ("A", "B", "C", "D"):
        assert len({factory(parent).split for factory in DOMAINS}) == 1


def test_d1_silent_shift_callers_and_dispatch_guards():
    env = D1Contracts(unit="cent")
    assert 15 <= len(env.kernel.nodes) <= 40
    assert ("units.primary", "cart.quote") in env.kernel.edges
    assert ("dispatch.default", "cart.quote") in env.kernel.edges
    assert ("cart", "cart.quote") in env.kernel.edges
    assert env.verify().kind is EvidenceKind.BOUNDED_PASS
    before = env.observe()
    env.mutate_upstream("dollar")
    assert env.observe() == before
    assert env.check_clients() == {"checkout": False, "return": False, "audit": True}
    assert env.verify().parity
    assert "payments.debit" not in env.kernel.grounded
    assert "audit.archive" in env.kernel.grounded


def test_d2_symbolic_finite_timeout_and_counterexample_retention():
    env = D2FormalSpecs()
    timeout = env.verify(timeout_ms=0)
    assert timeout.kind is EvidenceKind.TIMEOUT and not timeout.counterexamples
    assert check_conjecture("square.increment").kind is EvidenceKind.PROVED
    assert check_conjecture("square.increment", use_z3=True).kind is EvidenceKind.PROVED
    assert check_conjecture("sort.ranked").kind is EvidenceKind.BOUNDED_PASS
    result = env.verify()
    assert {key for key, _ in result.counterexamples} == {"sort.lexical", "square.crossless"}
    for target, witness in result.counterexamples:
        assert env.results[target].counterexample == witness
        assert env.kernel.nodes[target].artifact == target
        assert any(e.verified and e.target_id == target and e.payload == witness
                   for e in env.kernel.journal.entries)


def test_d3_active_discrimination_and_underidentification():
    cases = {"mechanism": "law.memoryless", "sensor": "sensor.zero"}
    for shift, target in cases.items():
        env = D3Dynamics(shift=shift)
        assert env.observe() == D3Dynamics(shift="stationary").observe()
        result = env.verify()
        assert result.parity
        ((refuted, trials),) = result.counterexamples
        assert refuted == target and diagnose(trials) == shift
    ambiguous = D3Dynamics(shift="confounded")
    result = ambiguous.verify()
    assert result.kind is EvidenceKind.DISPROVED and result.parity
    assert ambiguous.diagnosis == "unidentifiable"
    assert "law.memoryless" in ambiguous.kernel.grounded
    assert "sensor.zero" in ambiguous.kernel.grounded
    assert ambiguous.kernel.nodes["forecast"].status is NodeStatus.SUSPECT
    assert D3Dynamics(shift="stationary").verify().kind is EvidenceKind.BOUNDED_PASS


def test_d3_multistep_resets_and_linear_ridge_failure():
    world = NonlinearDynamics()
    world.reset(0, 1)
    assert world.rollout((0, 1)) == (F(7, 4), F(49, 16) + 1 + F(9, 16))
    sensor = NonlinearDynamics(beta=0, sensor_bias=F(1, 2))
    sensor.reset(1, 1)
    assert sensor.rollout((0, 0)) == (F(3, 2), F(3, 2))
    trials = tuple(world.intervene(x - d, x, a)
                   for x, d, a in product(range(-2, 3), (-1, 0, 1), (-1, 1)))
    ridge = LinearRidge.fit(trials)
    assert max(abs(ridge.predict(t) - t.observed) for t in trials) > F(1, 4)
    ast = d3_dynamics.schema_fixture().ast
    for t in trials:
        assert eval_ast(ast, {"x": t.x, "a": t.action}, {"prev_x": t.previous}) == t.observed


def test_d4_mock_interface_only():
    stub = d4_custody_stub.D4CustodyStub()
    assert d4_custody_stub.mock_conformance(("observe", "probe", "verify"))
    assert not d4_custody_stub.mock_conformance(("observe",))
    for operation in (d4_custody_stub.unseal, stub.unseal, stub.scored_fixtures,
                      stub.training_data, stub.evaluation_episodes, stub.evaluate,
                      stub.observe, stub.probe, stub.verify, stub.load):
        with pytest.raises(d4_custody_stub.SealedDomainError):
            operation()


def _guess_measured_bit(view, receipts, rng, remaining):
    return (receipts[-1][1],)


@pytest.mark.parametrize("split", (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM))
def test_replay_checks_split_before_cache_or_policy_use(split):
    parent = parent_for_split("reserved", split)
    manifest = SplitManifest.freeze({split: (parent,)}, TariffTable(), D1Contracts.obligations)
    env = D1Contracts(parent, manifest=manifest)
    with pytest.raises(SplitCustodyError):
        CounterfactualForkReplay(env, "xor", Random(), _guess_measured_bit, cached_queries=())
    with pytest.raises(AttributeError):
        env.split = Split.TRAIN


@pytest.mark.parametrize("adapter", DOMAINS)
def test_paired_replay_isolated_observations_and_full_tariff_on_every_cache_hit(adapter):
    env = adapter(world=2, budget=1)
    env.probe(env.observe().probes[0])
    before = env.kernel.journal.entries
    menu = env.observe("nuisance").probes
    useful = next(q for q in menu if env.decision_family("nuisance").tests[q.name][2] == 1)
    nuisance = next(q for q in menu if q != useful)
    rng = Random(92)
    original = rng.getstate()
    replay = CounterfactualForkReplay(env, "nuisance", rng, _guess_measured_bit, cached_queries=menu)
    result = replay.fork(WireAction(ActionVerb.PROBE, payload=useful), nuisance)
    assert result.left.evidence == result.right.evidence == EvidenceKind.FINITE_WITNESS
    assert result.left.value == F(9, 10) and result.right.value == -F(1, 10)
    assert result.delta == 1 and replay.fork(nuisance, useful).delta == -1
    assert result.left.remaining_budget == result.right.remaining_budget == F(4, 5)
    assert rng.getstate() == original and env.kernel.journal.entries == before
    env._world = 1
    env.probe(menu[0])
    assert replay.fork(useful, nuisance) == result


def test_fork_unsupported_uncached_and_out_of_budget_results_are_unknown():
    env = D1Contracts(budget=F(1, 10))
    a, b = env.observe("xor").probes
    replay = CounterfactualForkReplay(env, "xor", Random(11), _guess_measured_bit, cached_queries=(a,))
    for query in (b, ProbeQuery("missing"), WireAction(ActionVerb.ROUTE_TREE, "n0")):
        result = replay.fork(a, query)
        assert result.delta is result.right.value is None
        assert result.right.evidence is EvidenceKind.UNKNOWN
    abstain = replay.fork(a, WireAction(ActionVerb.ABSTAIN))
    assert abstain.right.cost == env.kernel.tariffs.abstain
    env.probe(a)
    spent = CounterfactualForkReplay(env, "xor", Random(11), _guess_measured_bit, cached_queries=(b,))
    assert spent.fork(a, b).right.evidence is EvidenceKind.UNKNOWN


def test_fork_continuations_receive_prior_receipts_and_matching_noise_and_state():
    class StatefulPolicy:
        def __init__(self):
            self.count = 0

        def __call__(self, view, receipts, rng, remaining):
            self.count += 1
            assert not hasattr(view, "prior") and not hasattr(view, "_world")
            assert self.count == 1 and len(receipts) == 2 and remaining == F(3, 10)
            return (rng.randrange(2),)

    env = D2FormalSpecs(budget=F(1, 2))
    a, b = env.observe("xor").probes
    env.probe(a)
    policy = StatefulPolicy()
    replay = CounterfactualForkReplay(env, "xor", Random(4), policy, cached_queries=(b,))
    policy.count = 22
    pair = replay.fork(b, b)
    assert pair.delta == 0 and pair.left == pair.right
    assert policy.count == 22 and env.kernel.remaining_budget == F(2, 5)


def test_fork_pays_for_continuation_and_isolates_mutable_function_captures():
    env = D3Dynamics(world=2, budget=1)
    a, b = env.observe("xor").probes

    def policy(view, receipts, rng, remaining):
        if len(receipts) == 1:
            return next(q for q in view.probes if q != receipts[0][0])
        return (receipts[0][1] ^ receipts[1][1],)

    replay = CounterfactualForkReplay(env, "xor", Random(4), policy, cached_queries=(a, b))
    pair = replay.fork(a, b)
    assert pair.left.cost == pair.right.cost == F(1, 5)
    assert pair.left.value == pair.right.value == F(4, 5)
    mutable = []

    def invalid(*_):
        mutable.append(1)
        return (len(mutable) % 2,)

    isolated = CounterfactualForkReplay(env, "xor", Random(4), invalid, cached_queries=(a, b))
    assert isolated.fork(a, a).delta == 0
    assert mutable == []


def test_fork_cannot_reuse_a_mutating_nonlocal_between_branches():
    counter = 0

    def invalid(*_):
        nonlocal counter
        counter += 1
        return (counter % 2,)

    env = D1Contracts()
    a, b = env.observe("xor").probes
    replay = CounterfactualForkReplay(env, "xor", Random(4), invalid, cached_queries=(a, b))
    assert replay.fork(a, a).delta == 0
    assert counter == 0
