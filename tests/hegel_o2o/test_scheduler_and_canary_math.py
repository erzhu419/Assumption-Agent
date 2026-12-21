"""Equal-price controls, utility invariants and CPU-only chunked-head checks."""

from fractions import Fraction as F

import pytest
import torch

from hegel_o2o import TariffTable
from hegel_o2o.canary import (
    chunked_actor_logprobs_and_kl, predicted_hours, tiny_batch_parity, trajectory_loss,
)
from hegel_o2o.domains import D1Contracts, D2FormalSpecs, D3Dynamics
from hegel_o2o.reward_and_replay import (
    compute_downstream_utility, compute_lagrangian_surrogate, compute_rloo_advantages,
    update_dual_multipliers,
)
from hegel_o2o.scheduler_baseline import (
    DeterministicScheduler, ExactOracleCalibrator, FlatNoBlanketControl, FullRebuildBaseline,
    run_scheduler,
)


@pytest.mark.parametrize("adapter", (D1Contracts, D2FormalSpecs, D3Dynamics))
def test_complementary_lookahead_and_actual_purchase(adapter):
    for world in range(4):
        env = adapter(world=world)
        scheduler = DeterministicScheduler(env.observe("xor"))
        menu = env.observe("xor").probes
        assert scheduler.one_step_evsi_policy() == (F(1, 2), ("stop",))
        assert scheduler.bounded_depth2_policy() == (F(4, 5), tuple(q.name for q in menu))
        assert env.kernel.journal.spent == 0
        result = run_scheduler(env, "xor", 2)
        assert result.cumulative_episode_utility == result.continuation_utility == F(4, 5)
        assert result.probes == menu and result.decisions == ((world >> 1) ^ (world & 1),)
        assert env.kernel.journal.spent == F(1, 5)
        assert env.kernel.full_rebuild_verify()


def test_prior_receipt_survives_revision_and_updates_scheduler_posterior():
    env = D1Contracts(budget=F(1, 5), world=2)
    a, b = env.observe("xor").probes
    env.kernel.begin_transaction()
    env.probe(b)
    env.kernel.rollback_transaction()
    scheduler = DeterministicScheduler(env.observe("xor"), ((b, 0),), env.kernel.remaining_budget)
    assert scheduler.one_step_evsi_policy() == (F(9, 10), (a.name,))
    first = run_scheduler(env, "xor", 1)
    assert first.decisions == (1,) and first.continuation_utility == F(9, 10)
    assert env.kernel.remaining_budget == 0
    second = run_scheduler(env, "xor", 1)
    assert second.probes == () and second.continuation_utility == 1
    assert first.cumulative_episode_utility == second.cumulative_episode_utility == F(4, 5)


def test_demand_swaps_change_the_probe_and_high_prices_stop():
    env = D1Contracts()
    a, b = env.observe("demand").client_probe_aliases
    assert DeterministicScheduler(env.observe("demand")).one_step_evsi_policy() == (F(4, 5), (a,))
    assert DeterministicScheduler(env.observe("swap")).one_step_evsi_policy() == (F(4, 5), (b,))
    costly = D1Contracts(tariffs=TariffTable(probe=1))
    assert run_scheduler(costly, "demand").probes == ()
    for name in ("sham", "rare"):
        assert ExactOracleCalibrator(env, name).bounded_depth2_policy()[1] == ("stop",)
    assert ExactOracleCalibrator(env, "nuisance").one_step_evsi_policy()[1] == (a,)


def test_price_override_and_per_path_budget():
    assert not run_scheduler(D1Contracts(budget=F(19, 100)), "xor").probes
    base = D1Contracts()
    a, b = base.observe("demand").client_probe_aliases
    tariffs = TariffTable(overrides={"D1.probe." + a: 10, "D1.probe." + b: F(1, 20)})
    env = D1Contracts(tariffs=tariffs)
    assert run_scheduler(env, "demand", 1).probes[0].name == b
    assert env.kernel.journal.spent == F(1, 20)
    assert env.kernel.journal.cost_counts == {"D1.probe." + b: 1}
    assert compute_downstream_utility(env.manifest, {}, env.kernel.journal) == -F(1, 20)


def test_comparators_share_verification_and_tariffs():
    kernel = D1Contracts().kernel
    assert "cart.quote" in kernel.grounded
    flat = FlatNoBlanketControl(kernel).run(lambda node: node.node_id == "units.primary")
    assert "cart.quote" not in kernel.grounded
    rebuilt = FullRebuildBaseline(kernel).run()
    assert "cart.quote" in flat.passed and flat.contradicted == {"units.primary"}
    assert rebuilt.grounded == kernel.grounded and "fallback" in rebuilt.grounded
    assert kernel.journal.spent == kernel.tariffs.rebuild + flat.spend
    assert flat.spend == len(kernel.nodes) * kernel.tariffs.verify
    assert kernel.full_rebuild_verify()


def test_design_a_fixed_denominator_bounded_duals_and_scale():
    env = D1Contracts()
    for query in env.observe().probes:
        env.probe(query)
    result = compute_downstream_utility(env.manifest, {"checkout": 1}, env.kernel.journal, F(1, 2))
    assert result == F(8, 11) - F(3, 20)
    g = {"coverage_deficit": F(1, 4), "collateral_harm": F(-1), "unsupported_attempts": F(1)}
    duals = {"coverage_deficit": 1, "collateral_harm": F(1, 2), "unsupported_attempts": 4}
    assert compute_lagrangian_surrogate(result, g, duals) == result - F(15, 4)
    assert update_dual_multipliers(duals, g, 2, 5) == {
        "coverage_deficit": F(3, 2), "collateral_harm": 0, "unsupported_attempts": 5,
    }
    advantages = compute_rloo_advantages([1, 0, 0, 0])
    assert advantages == (1, -F(1, 3), -F(1, 3), -F(1, 3))
    assert compute_rloo_advantages([2, 0, 0, 0]) == tuple(2 * a for a in advantages)
    with pytest.raises(ValueError):
        compute_rloo_advantages([1])
    with pytest.raises(ValueError):
        compute_downstream_utility(env.obligations * 2, {}, env.kernel.journal)
    with pytest.raises(ValueError):
        compute_lagrangian_surrogate(result, {"harm": 1}, {"harm": -1})


def test_cpu_chunked_head_sparse_actor_loss_and_all_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        hidden = torch.randn(2, 11, 5, requires_grad=True)
        reference = torch.randn_like(hidden, requires_grad=True)
        head = torch.nn.Linear(5, 13)
        mask = torch.arange(22).reshape(2, 11) % 3 != 1
        ids = torch.randint(13, mask.shape)
        ids[~mask] = -100
        calls = []
        handle = head.register_forward_pre_hook(lambda _, inputs: calls.append(len(inputs[0])))
        lp, kl = chunked_actor_logprobs_and_kl(hidden, head, ids, mask, reference, chunk_size=4)
        assert max(calls) <= 4 and sum(calls) == 2 * int(mask.sum())
        handle.remove()

        def dense(h):
            logits = head(h).float() / 0.8
            return logits.log_softmax(-1)[mask].gather(1, ids[mask].unsqueeze(1)).squeeze(1)

        def gradients(loss):
            return torch.autograd.grad(loss, (hidden, *head.parameters(), reference), allow_unused=True)

        target = dense(hidden)
        expected_kl = target - dense(reference).detach()
        # Each sparse trajectory has its own causal horizon.
        def batch_loss(logp, ratio):
            lengths = mask.sum(dim=1).tolist()
            paths = zip(logp.split(lengths), ratio.split(lengths))
            return sum(trajectory_loss(path, path - difference, 1.2, len(lengths))
                       for path, difference in paths)

        expected_loss = batch_loss(target, expected_kl)
        actual_loss = batch_loss(lp, kl)
        assert (actual_loss - expected_loss).abs() < 1e-5
        assert (kl - expected_kl).abs().max() < 1e-5
        actual, expected = gradients(actual_loss), gradients(expected_loss)
        assert actual[-1] is expected[-1] is None
        for lhs, rhs in zip(actual[:-1], expected[:-1]):
            assert (lhs - rhs).abs().max() < 1e-5
        assert not actual[0][~mask].any()


def test_empty_actor_mask_and_head_canary_math():
    assert max(tiny_batch_parity().values()) < 1e-5
    hidden = torch.randn(2, 3, 4, requires_grad=True)
    mask = torch.zeros((2, 3), dtype=torch.bool)
    logp, ratio = chunked_actor_logprobs_and_kl(hidden, torch.nn.Linear(4, 5), mask.long(), mask)
    assert logp.numel() == 0 and ratio is None
    assert not torch.autograd.grad(logp.sum(), hidden)[0].any()
    assert predicted_hours(1_572_864, 9_437_184, 6_291_456) == 3 / 3600
