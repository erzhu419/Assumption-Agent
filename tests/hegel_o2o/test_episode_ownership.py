"""An experiment cohort can be reused, but its episodes have distinct ledgers."""

from copy import deepcopy
from fractions import Fraction as F

import pytest

from hegel_o2o.domains import (
    D1Contracts, D2FormalSpecs, D3Dynamics, ExperimentManifest, SplitCustodyError,
)
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.reward_and_replay import compute_downstream_utility
from hegel_o2o.scheduler_baseline import run_scheduler
from hegel_o2o.types import EpisodeState


@pytest.mark.parametrize("adapter", (D1Contracts, D2FormalSpecs, D3Dynamics))
def test_exhausted_budget_cannot_be_replenished_with_a_sibling_journal(adapter, monkeypatch):
    cohort = ExperimentManifest.allocate(("g0",), adapter.domain)
    env = adapter(manifest=cohort, budget=F(1, 10))
    sibling = adapter(manifest=cohort, budget=F(1, 10))
    kernel, fresh = env.kernel, sibling.kernel.journal
    assert env.manifest.manifest_digest() == sibling.manifest.manifest_digest()
    assert kernel.episode_id == kernel.journal.episode_id != fresh.episode_id
    for owner in (kernel, kernel.journal):
        with pytest.raises(AttributeError):
            owner.episode_id = fresh.episode_id

    first, second = env.observe("xor").probes
    env.probe(first)
    ledger = kernel.journal
    assert kernel.remaining_budget == 0
    with pytest.raises(AttributeError):
        kernel.journal = fresh
    with pytest.raises(BudgetExceeded):
        env.probe(second)
    assert kernel.journal is ledger and kernel.remaining_budget == 0

    # Simulate a faulty integration bypassing the read-only public property.
    with monkeypatch.context() as patch:
        patch.setattr(kernel, "_journal", fresh)
        with pytest.raises(SplitCustodyError):
            _ = kernel.remaining_budget
        with pytest.raises(SplitCustodyError):
            env.probe(second)
        with pytest.raises(SplitCustodyError):
            env.seal_family("xor", (0,))
        with pytest.raises(SplitCustodyError):
            kernel.full_rebuild_verify()
    assert kernel.state is EpisodeState.ACTIVE and not fresh.entries
    assert ledger.spent == F(1, 10) and kernel.full_rebuild_verify()


@pytest.mark.parametrize("adapter", (D1Contracts, D2FormalSpecs, D3Dynamics))
def test_same_decision_sealed_sibling_cannot_erase_xor_spend(adapter, monkeypatch):
    env = adapter(world=2)
    sibling = adapter(world=2, manifest=env.manifest)
    decision = run_scheduler(env, "xor").decisions
    sibling.seal_family("xor", decision)
    assert sibling.evaluate_family("xor", decision) == 1
    assert env.evaluate_family("xor", decision) == F(4, 5)
    assert run_scheduler(env, "xor").cumulative_episode_utility == F(4, 5)
    ledger, other = env.kernel.journal, sibling.kernel.journal
    assert ledger.entries[-1].target_id == env.kernel.episode_id
    assert other.entries[-1].target_id == sibling.kernel.episode_id
    with pytest.raises(SplitCustodyError):
        env.manifest.expenditure(other)
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(env.manifest, {}, other)
    with monkeypatch.context() as patch:
        patch.setattr(env.kernel, "_journal", other)
        with pytest.raises(SplitCustodyError):
            env.evaluate_family("xor", decision)
        with pytest.raises(SplitCustodyError):
            run_scheduler(env, "xor")
    assert compute_downstream_utility(env.manifest, {}, ledger) == -F(1, 5)
    assert env.kernel.full_rebuild_verify() and sibling.kernel.full_rebuild_verify()


def test_independent_snapshot_cannot_lend_its_journal_to_the_live_episode(monkeypatch):
    env = D1Contracts()
    snapshot = deepcopy(env)
    assert snapshot.kernel.episode_id == env.kernel.episode_id
    assert snapshot.manifest.expenditure(snapshot.kernel.journal) == 0
    with pytest.raises(SplitCustodyError):
        compute_downstream_utility(env.manifest, {}, snapshot.kernel.journal)
    monkeypatch.setattr(env.kernel, "_journal", snapshot.kernel.journal)
    with pytest.raises(SplitCustodyError):
        _ = env.kernel.remaining_budget  # Ownership also applies to unlimited budgets.


def test_seal_from_sibling_is_rejected_during_reconstruction_and_scoring():
    env = D1Contracts()
    sibling = D1Contracts(manifest=env.manifest)
    for episode in (env, sibling):
        episode.seal_family("xor", (0,))
    env.kernel.journal._entries[-1] = sibling.kernel.journal.entries[-1]
    with pytest.raises(SplitCustodyError):
        env.kernel.full_rebuild_verify()
    with pytest.raises(SplitCustodyError):
        env.evaluate_family("xor", (0,))
