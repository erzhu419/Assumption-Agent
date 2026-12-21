"""Deterministic RLOO replay and DDP smoke pass criteria."""

import json
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import canary
from hegel_o2o._g1_objective import _future, trajectory_backward, variable_length_rloo_loss
from hegel_o2o._g1_smoke import finish_phase


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_deterministic_rloo_suffix_and_multiturn_backward(device):
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        actor = torch.tensor([-1., -3., -5.], device=device, requires_grad=True)
        ref = torch.tensor([-2., -1., -12.], device=device, requires_grad=True)
        suffix = _future(actor.detach() - ref.detach())
        torch.testing.assert_close(suffix, actor.new_tensor([6., 5., 7.]))

        # The empty second sibling still contributes to the group divisor.
        loss = variable_length_rloo_loss(
            [(actor[:2], actor[2:]), []], [ref, []], [1., -1.], kl_coef=.5)
        loss.backward()
        expected = (.5 * suffix - 1.) / (2 * 384)
        torch.testing.assert_close(actor.grad, expected)
        actor.grad = None

        def score(prefix, tokens, *, temperature, reference=False):
            start = prefix[0]
            return (ref if reference else actor)[start:start + len(tokens)]

        scaler = torch.amp.GradScaler(device, enabled=False)
        result = trajectory_backward(
            SimpleNamespace(score=score), [([0], [1, 2]), ([2], [3])], 1., scaler,
            divisor=2, kl_coef=.5)
        torch.testing.assert_close(actor.grad, expected)
        assert ref.grad is None
        assert result["loss"] == pytest.approx(2 * loss.item())
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("gap, grad_norm, passed", [
    (.049, 1., True), (.05, 1., False), (100., 1., False),
    (.01, 0., False), (.01, None, False),
])
def test_smoke_requires_aligned_replay_and_positive_gradients(tmp_path, gap, grad_norm, passed):
    valid = dict(updated=True, tokens=48, trajectories=16, grad_norm=1.,
                 max_abs_sampling_replay_logprob_diff=.01)
    report = dict(world_size=2, device_type="cpu", synchronized_overflow=True,
                  checkpoint_sha256="checkpoint", next_sha256="next",
                  first=dict(valid, max_abs_sampling_replay_logprob_diff=gap),
                  next=dict(valid, grad_norm=grad_norm))
    memory = [dict.fromkeys(canary.PEAKS) for _ in range(2)]
    finish_phase(tmp_path, report, memory, resume=False)
    assert finish_phase(tmp_path, report, memory, resume=True) is passed
    saved = json.loads((tmp_path / "ddp_smoke_report.json").read_text())
    assert saved["checkpoint_parity"] and saved["next_step_parity"]
    assert saved["passed"] is passed
