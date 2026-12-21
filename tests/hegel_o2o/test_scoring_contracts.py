"""Reproductions of replay, frozen scoring, comparator and accounting failures."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from random import Random

import pytest

from hegel_o2o.domains import (
    D1Contracts, D2FormalSpecs, D3Dynamics, ExperimentManifest, Split, SplitCustodyError,
    SplitManifest,
)
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.manifest import FAMILIES, family_hash
from hegel_o2o.reward_and_replay import (
    CONSTRAINTS, CounterfactualForkReplay, compute_downstream_utility,
    compute_lagrangian_surrogate, demand, update_dual_multipliers,
)
from hegel_o2o.scheduler_baseline import (
    DeterministicScheduler, ExactOracleCalibrator, FlatNoBlanketControl, run_scheduler,
)
from hegel_o2o.types import EpisodeState, EvidenceKind, FrozenMap, TariffTable


def _increment_default(counts=[]):
    counts.append(1)
    return len(counts)


@pytest.mark.parametrize("storage", ("class", "helper", "closure"))
def test_stateful_forks_match_reverse_and_repeat(storage):
    class Policy:
        counter = 0

        def __call__(self, view, receipts, rng, remaining):
            type(self).counter += 1
            return (receipts[-1][1] ^ (self.counter % 2),)

    nested = {"outer": ([{"values": []}],)}

    def closure(view, receipts, rng, remaining):
        values = nested["outer"][0][0]["values"]
        values.append(1)
        return (receipts[-1][1] ^ (len(values) % 2),)

    def helper(view, receipts, rng, remaining):
        return (receipts[-1][1] ^ (_increment_default() % 2),)

    policy = {"class": Policy(), "helper": helper, "closure": closure}[storage]
    env = D1Contracts(world=2)
    menu = env.observe("nuisance").probes
    replay = CounterfactualForkReplay(env, "nuisance", Random(7), policy, cached_queries=menu)
    a, b = menu
    same = replay.fork(a, a)
    assert same.left == same.right and same.delta == 0
    assert same.left.evidence is EvidenceKind.FINITE_WITNESS
    forward, reverse = replay.fork(a, b), replay.fork(b, a)
    assert abs(forward.delta) == 1 and reverse.delta == -forward.delta
    assert forward.left == reverse.right and forward.right == reverse.left
    assert replay.fork(a, b) == forward
    assert Policy.counter == 0 and _increment_default.__defaults__[0] == []
    assert nested == {"outer": ([{"values": []}],)}
    assert env.kernel.state is EpisodeState.ACTIVE and not env.kernel.journal.entries


def test_manifest_rejects_reassignment_subset_denominator_and_unbound_journals():
    env = D1Contracts()
    m = env.manifest
    assert m.split_for("g0") is Split.TRAIN
    journal = env.kernel.journal
    assert compute_downstream_utility(m, {"checkout": True}, journal) == F(8, 11)
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(m.obligations[:1], {"checkout": True}, journal)
    with pytest.raises(SplitCustodyError):
        SplitManifest.freeze({Split.DEV: ("g0",)}, m.tariffs, m.obligations)
    subset = SplitManifest.allocate(("g0",), m.tariffs, m.obligations[:1])
    with pytest.raises(SplitCustodyError):
        ExperimentManifest(subset, "D1", m.tariffs)
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(m, {}, D1Contracts("another").kernel.journal)
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(m, {}, D1Contracts(tariffs=TariffTable(probe=1)).kernel.journal)
    with pytest.raises(SplitCustodyError):
        D1Contracts(manifest=m, tariffs=TariffTable(verify=1))
    with pytest.raises(FrozenInstanceError):
        m.obligations = m.obligations[:1]


@pytest.mark.parametrize("field", ("targets", "prices", "prior", "outcomes"))
def test_frozen_manifest_authenticates_every_decision_family_component(field):
    cohort = ("g0", "second")
    m = ExperimentManifest.allocate(cohort, "D2")
    original = m.manifest_digest()
    assert len(bytes.fromhex(original)) == 32
    assert ExperimentManifest.allocate(reversed(cohort), "D2").manifest_digest() == original
    assert {name for _, name in m.families} == set(FAMILIES)
    assert len(m.families) == len(cohort) * len(FAMILIES)
    assert m.manifest_digest() != ExperimentManifest.allocate(cohort, "D2", TariffTable(probe=3)).manifest_digest()
    faulty = deepcopy(m)
    task = faulty.decision_family("g0", "demand")
    if field == "targets":
        task = replace(task, clients=tuple(reversed(task.clients)))
    elif field == "prices":
        task = replace(task, clients=tuple((v, w + 1) for v, w in task.clients))
    elif field == "prior":
        task = replace(task, prior=(F(1), F(), F(), F()))
    else:
        task = replace(task, tests={k: tuple(reversed(v)) for k, v in task.tests.items()})
    corrupt = dict(faulty.families)
    corrupt[family_hash("g0"), "demand"] = task
    object.__setattr__(faulty, "families", FrozenMap(corrupt))
    assert faulty.manifest_digest() != original
    with pytest.raises(SplitCustodyError):
        D2FormalSpecs(manifest=faulty)


@pytest.mark.parametrize("bad_key", ("", " ", ".probe", "probe.", "probe..id", "probe. x", " probe"))
def test_malformed_tariffs_are_rejected_at_declaration_and_resolution(bad_key):
    with pytest.raises(ValueError):
        TariffTable(overrides={bad_key: 0})
    with pytest.raises(ValueError):
        TariffTable().resolve(bad_key)


def test_score_reprices_all_receipts_and_rejects_corrupted_spending():
    env = D1Contracts(tariffs=TariffTable(overrides={"D1.probe": F(1, 7)}))
    env.probe(env.observe("demand").probes[0])
    env.kernel.charge("verify")
    journal = env.kernel.journal
    assert journal.total_spend == journal.reconstructed_tariff_spend(env.manifest.tariffs) == F(27, 140)
    assert compute_downstream_utility(env.manifest, {}, journal) == -journal.total_spend
    journal._spent = F()
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(env.manifest, {}, journal)


@pytest.mark.parametrize("adapter", (D1Contracts, D2FormalSpecs, D3Dynamics))
def test_scheduler_and_actor_share_public_task_estimate_without_family_access(adapter, monkeypatch):
    families = ("rare", "sham", "nuisance", "xor")
    env = adapter(world=2)
    views = {env.observe(name) for name in families}
    assert len(views) == 1
    privileged = {ExactOracleCalibrator(env, name).bounded_depth2_policy()[0] for name in families}
    assert privileged == {F(49, 50), 1, F(9, 10), F(4, 5)}

    def forbidden(*_):
        pytest.fail("The comparable scheduler requested privileged calibration data")

    monkeypatch.setattr(adapter, "decision_family", forbidden)
    policies = [DeterministicScheduler(env.observe(name)) for name in families]
    assert len({p.bounded_depth2_policy() for p in policies}) == 1
    assert all(not hasattr(p, "kernel") and not hasattr(p, "adapter") for p in policies)
    results = [run_scheduler(adapter(world=2), name) for name in families]
    assert len({(r.probes, r.decisions) for r in results}) == 1
    assert len({r.cumulative_episode_utility for r in results}) == 2


@pytest.mark.parametrize("price,lambda_c", ((1, 1), (F(1, 10), 1), (1, F(1, 10))))
def test_normalized_demand_matches_design_a_design_b_and_privileged_plan(price, lambda_c):
    env = D1Contracts(world=3, tariffs=TariffTable(probe=price))
    view = env.observe("demand", lambda_c=lambda_c)
    a, b = (next(q for q in view.probes if q.name == key) for key in view.client_probe_aliases)
    policies = (DeterministicScheduler(view),
                ExactOracleCalibrator(env, "demand", lambda_c=lambda_c))
    purchase = F(9, 10) - lambda_c * price
    expected = (purchase, (a.name,)) if purchase > F(1, 2) else (F(1, 2), ("stop",))
    assert all(p.one_step_evsi_policy() == expected for p in policies)
    historical, choices = demand(8, 2, sum(view.weights) * lambda_c * price)
    aliases = {"a": a.name, "b": b.name, "stop": "stop"}
    assert (historical / sum(view.weights), tuple(aliases[k] for k in choices)) == expected

    def predict(view, receipts, rng, remaining):
        assert view.lambda_c == lambda_c
        return tuple(int(receipts[-1][0].name == name) for name in view.client_probe_aliases)

    replay = CounterfactualForkReplay(env, "demand", Random(3), predict, cached_queries=(a, b),
                                      lambda_c=lambda_c)
    pair = replay.fork(a, b)
    assert pair.left.value == F(8, 10) - lambda_c * price
    assert pair.right.value == F(2, 10) - lambda_c * price
    assert pair.delta == F(3, 5)
    result = run_scheduler(env, "demand", 1, lambda_c=lambda_c)
    assert result.probes == ((a,) if purchase > F(1, 2) else ())
    outcomes = {"checkout": F(4, 5), "return": F(4, 5), "audit": F(4, 5)} if result.probes else {}
    utility = compute_downstream_utility(env.manifest, outcomes, env.kernel.journal, lambda_c)
    assert result.cumulative_episode_utility == utility


def test_repeat_scheduler_report_never_erases_costs_or_reopens_episode():
    env = D2FormalSpecs()
    first = run_scheduler(env, "xor")
    ledger = env.kernel.journal.entries
    second = run_scheduler(env, "xor")
    assert env.kernel.state is EpisodeState.SEALED_COMMITTED
    assert second.probes == () and second.decisions == first.decisions
    assert first.cumulative_episode_utility == second.cumulative_episode_utility == F(4, 5)
    assert first.continuation_utility == F(4, 5) and second.continuation_utility == 1
    with pytest.raises(ValueError):
        run_scheduler(env, "nuisance")
    with pytest.raises(ValueError):
        run_scheduler(env, "xor", lambda_c=0)
    assert env.kernel.journal.entries == ledger


def test_flat_verification_bills_before_each_check_without_support_refresh(monkeypatch):
    env = D3Dynamics()
    kernel = env.kernel
    calls = []

    def forbidden(*args):
        pytest.fail("Flat direct checks must be independent of support refresh")

    def contradicts(node):
        calls.append(node.node_id)
        assert kernel.journal.total_spend == len(calls) * kernel.tariffs.verify
        return False

    monkeypatch.setattr(kernel, "refute", forbidden)
    monkeypatch.setattr(kernel, "_refresh", forbidden)
    report = FlatNoBlanketControl(kernel).run(contradicts)
    assert report.passed == frozenset(kernel.nodes) and not report.contradicted
    assert report.spend == len(kernel.nodes) * kernel.tariffs.verify
    assert calls == sorted(kernel.nodes)
    with pytest.raises(BudgetExceeded):
        FlatNoBlanketControl(D1Contracts(budget=0).kernel).run(forbidden)


def test_mandatory_constraint_vocabulary_and_interval_are_checked_on_every_call():
    compliant = dict.fromkeys(CONSTRAINTS.keys, F(1))
    assert CONSTRAINTS.keys == {"collateral_harm", "unsupported_attempts", "coverage_deficit"}
    for violations, duals in (
        ({}, {}), ({"harm": 1}, {"harm": 1}), (compliant, {}),
        (compliant, {**compliant, "unsupported_attempts": -1}),
        (compliant, {**compliant, "coverage_deficit": CONSTRAINTS.upper + 1}),
    ):
        with pytest.raises(ValueError):
            compute_lagrangian_surrogate(0, violations, duals)
        with pytest.raises(ValueError):
            update_dual_multipliers(duals, violations, F(1, 10))
    with pytest.raises(ValueError):
        update_dual_multipliers(compliant, compliant, 1, CONSTRAINTS.upper + 1)
    with pytest.raises(FrozenInstanceError):
        CONSTRAINTS.upper = F(99)
