"""Five independent one-step delta regressors for the passive H1 screen.

The evaluator supplies only the h1-train traces. Each resample is over
whole episodes, including all transitions up to an absorbing end.
"""

from hashlib import sha256
from math import cos, sin

import numpy as np
import torch
from torch import nn

from .contracts import CrossBackendAction, ObservationPacket
from .detection import residual
from .hegel_symbolic import measurement
from .seeding import derive_seed


N_HEADS, N_TRAIN, N_SCALE = 5, 120, 32
EPOCHS, BATCH_SIZE, LEARNING_RATE = 72, 256, .003


def features(packet: ObservationPacket, action: CrossBackendAction, history):
    """Ego-relative x is identically zero, so omit its constant column.

    The 22 retained inputs are 8 ego, 8 relative traffic, 2 applied and
    4 previous command values (oldest first, left-padded at reset).
    """
    p = packet
    lead, adjacent = p.neighbors
    previous = history[-2:]
    past = tuple(v for a in previous for v in (a.accel_mps2, a.steer_or_lane))
    return (p.y, sin(p.psi), cos(p.psi), p.vx, p.vy, p.r, p.delta_meas, p.a_meas,
            *lead, *adjacent, action.accel_mps2, action.steer_or_lane,
            *((0., 0.) * (2 - len(previous))), *past)


def training_rows(trace):
    history = ()
    for step in trace:
        yield (features(step.packet, step.action, history),
               residual(measurement(step.arrived), measurement(step.packet)))
        history = (*history[-1:], step.action)


def bootstrap_indices(m, n):
    rng = np.random.default_rng(derive_seed("h1-head", m, 0, "episodes", "bootstrap"))
    return tuple(rng.integers(n, size=n).tolist())


class DeltaHead(nn.Module):
    """Standardizers belong to this head's bootstrap sample alone."""

    def __init__(self, x, y):
        super().__init__()
        for name, values in (("x", x), ("y", y)):
            self.register_buffer(name + "_mean", values.mean(dim=0))
            self.register_buffer(name + "_std", values.std(dim=0, correction=0).clamp_min(1e-6))
        self.net = nn.Sequential(nn.Linear(22, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 9))

    def normalize(self, x):
        return ((x - self.x_mean) / self.x_std).float()

    def forward(self, x):
        return self.net(self.normalize(x)) * self.y_std + self.y_mean


def fit_head(m, episodes, *, epochs=EPOCHS, device="cpu"):
    """Deterministic builder from ordered P0 traces. Return a frozen CPU head."""
    indices = bootstrap_indices(m, len(episodes))
    rows = (row for i in indices for row in training_rows(episodes[i]))
    inputs, deltas = zip(*rows)
    x = torch.tensor(inputs, dtype=torch.float64)
    y = torch.tensor(deltas, dtype=torch.float64)
    init_seed = derive_seed("h1-head", m, 0, "torch", "init")
    torch.manual_seed(init_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(init_seed)
    order = torch.Generator().manual_seed(derive_seed("h1-head", m, 0, "torch", "order"))
    head = DeltaHead(x, y)
    x = head.normalize(x).to(device)
    y = ((y - head.y_mean) / head.y_std).float().to(device)
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    head.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(x), generator=order).to(device)
        for batch in permutation.split(BATCH_SIZE):
            loss = nn.functional.mse_loss(head.net(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return head.cpu().eval().requires_grad_(False)


def build_ensemble(episodes, *, device="cpu"):
    """Rebuild the prospective ensemble without any scale or scored data."""
    if len(episodes) != N_TRAIN or not all(episodes):
        raise ValueError("expected 120 nonempty h1-train traces")
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[] if device == "cpu" else None):
            return tuple(fit_head(m, episodes, device=device) for m in range(N_HEADS))
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_num_threads(threads)


def head_manifest(heads):
    """Fingerprint parameters and normalization buffers in state_dict order."""
    manifest = []
    for m, head in enumerate(heads):
        if head.training or any(p.requires_grad for p in head.parameters()):
            raise ValueError("unfrozen neural head")
        digest = sha256()
        for value in head.state_dict().values():
            digest.update(value.numpy().tobytes())
        manifest.append(dict(head=m, init_seed=derive_seed("h1-head", m, 0, "torch", "init"),
                             episode_indices=bootstrap_indices(m, N_TRAIN),
                             sha256=digest.hexdigest()))
    return manifest


@torch.inference_mode()
def predictions(heads, packet, action, history):
    """Absolute nine-channel forecasts, using only the pre-step information."""
    x = torch.tensor(features(packet, action, history), dtype=torch.float64)
    deltas = torch.stack([head(x) for head in heads]).numpy()
    return deltas + measurement(packet)
