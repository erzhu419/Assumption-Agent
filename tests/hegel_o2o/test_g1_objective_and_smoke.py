"""Deterministic RLOO replay and DDP smoke pass criteria."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import canary, train_rloo
from hegel_o2o._g1_objective import _future, trajectory_backward, variable_length_rloo_loss
from hegel_o2o._g1_smoke import finish_phase
from hegel_o2o.g1_data import build_release_manifest, save_release_manifest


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


@pytest.mark.parametrize("save_peak,resume_peak,passed", [
    (5_540_000_000, 5_540_000_000, True),
    (canary.G0_VRAM_LIMIT, 5_540_000_000, False),
    (5_540_000_000, 10_810_000_000, False),
])
def test_smoke_checks_cuda_peaks_across_both_lifetimes(tmp_path, save_peak, resume_peak, passed):
    step = dict(updated=True, tokens=48, trajectories=16, grad_norm=1.,
                max_abs_sampling_replay_logprob_diff=.04609)
    report = dict(world_size=2, device_type="cuda", synchronized_overflow=True,
                  checkpoint_sha256="checkpoint", next_sha256="next", first=step, next=step)

    def memory(peak):
        rows = [dict.fromkeys(canary.PEAKS, 4_740_000_000) for _ in range(2)]
        rows[1]["nvml_peak_bytes"] = peak
        return rows

    finish_phase(tmp_path, report, memory(save_peak), resume=False, use_execve=False)
    assert finish_phase(tmp_path, report, memory(resume_peak), resume=True, use_execve=False) is passed
    final = json.loads((tmp_path / "ddp_smoke_report.json").read_text())
    assert final["memory_ok"] is passed and final["nvml_peak_bytes"] == max(save_peak, resume_peak)


def test_smoke_save_and_resume_in_separate_torchrun_jobs(tmp_path, monkeypatch):
    assert train_rloo._parse_args(["--mode", "ddp-smoke"]).smoke_phase == "execve"
    save_release_manifest(build_release_manifest(0, 8, 0, 0), tmp_path / "manifest.json")
    worker = Path(__file__).with_name("test_g1_training.py").resolve()
    monkeypatch.setenv("PYTHONPATH", str(worker.parents[2]))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
               worker, "--ckpt-dir", tmp_path, "--max-turns", "2", "--max-new-tokens", "2",
               "--smoke-phase"]
    path = tmp_path / "ddp_smoke_report.json"
    subprocess.run([*command, "save"], check=True, timeout=120)
    saved = json.loads(path.read_text())
    assert saved["phase"] == "save_complete" and saved["passed"] is False
    assert "replay_drift_warning" not in saved["first"]
    assert saved["synchronized_overflow"] and saved["first"]["updated"] and saved["next"]["updated"]
    assert saved["checkpoint_sha256"] != saved["next_sha256"]
    assert torch.load(tmp_path / "smoke.pt", weights_only=True)["global_step"] == 1

    subprocess.run([*command, "resume"], check=True, timeout=120)
    final = json.loads(path.read_text())
    assert final["phase"] == "resume_complete" and final["passed"] is True
    assert final["checkpoint_parity"] is True and final["next_step_parity"] is True
    assert len(final["memory"]) == len(final["restart_memory"]) == final["world_size"] == 2
