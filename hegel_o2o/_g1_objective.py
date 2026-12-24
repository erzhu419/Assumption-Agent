"""Fixed-normalizer score gradients for variable-length tool trajectories."""

from __future__ import annotations

import math
from fractions import Fraction

from ._g1_training import sync_errors, world_size
from .reward_and_replay import CONSTRAINTS


def _flat(tokens):
    import torch

    parts = [tokens] if isinstance(tokens, torch.Tensor) else list(tokens)
    if any(t.ndim != 1 for t in parts):
        raise ValueError("Expected one-dimensional turn log probabilities")
    return torch.cat(parts) if parts else None


def _future(ratio):
    import torch

    # CUDA floating-point cumsum can fail in deterministic mode. Only the
    # short, detached vector of log ratios needs to cross the device boundary.
    values = ratio.to(device="cpu", dtype=torch.float64) if ratio.is_cuda else ratio
    return values.flip(-1).cumsum(-1).flip(-1).to(ratio)


def _loss(logps, future, advantage, kl_coef, length_normalizer):
    adv = advantage.detach() if hasattr(advantage, "detach") else float(advantage)
    return ((kl_coef * future - adv) * logps).sum() / length_normalizer


def variable_length_rloo_loss(actor_logps, ref_logps, advantages, *,
                              kl_coef=0.01, length_normalizer=384.0):
    """Average over siblings, including empty ones. Never average over sampled lengths."""
    import torch

    size = len(actor_logps)
    if (size < 2 or len(ref_logps) != size or len(advantages) != size
            or not math.isfinite(length_normalizer) or length_normalizer <= 0
            or not math.isfinite(kl_coef) or kl_coef < 0):
        raise ValueError("Invalid RLOO group or coefficients")
    losses = []
    for actor, ref, advantage in zip(actor_logps, ref_logps, advantages):
        a, r = _flat(actor), _flat(ref)
        if (0 if a is None else a.numel()) != (0 if r is None else r.numel()):
            raise ValueError("Misaligned reference trajectory")
        if a is not None:
            if a.numel() == 0:
                losses.append(a.sum())
            else:
                future = _future(a.detach() - r.detach())
                losses.append(_loss(a, future, advantage, kl_coef, length_normalizer))
    return sum(losses) / size if losses else torch.zeros((), requires_grad=True)


def trajectory_backward(bundle, turns, advantage, scaler, *, divisor,
                        kl_coef=0.01, temperature=0.8, replay_micro_batch_size=1):
    """Backpropagate one turn at a time with an exact detached suffix.

    Visit turns backwards to know every future KL cost before releasing the
    current graph. Keep only O(actor tokens) detached scalars across turns.
    """
    import torch

    if divisor <= 0:
        raise ValueError("Expected a positive number of local trajectories")
    if replay_micro_batch_size < 1:
        raise ValueError("Expected a positive replay microbatch size")
    active = [(prefix, tokens) for prefix, tokens in reversed(turns) if len(tokens)]

    def references():
        for start in range(0, len(active), replay_micro_batch_size):
            pairs = active[start:start + replay_micro_batch_size]
            with torch.no_grad():
                if replay_micro_batch_size == 1:
                    scores = [bundle.score(*pairs[0], temperature=temperature, reference=True)]
                else:
                    scores = bundle.score_batch(pairs, temperature=temperature, reference=True)
            yield from scores

    actor, reference, losses, suffix = [], [], [], None
    for (prefix, tokens), ref in zip(active, references(), strict=True):
        ref = ref.detach()
        logps = bundle.score(prefix, tokens, temperature=temperature)
        if logps.shape != ref.shape or logps.shape != (len(tokens),):
            raise ValueError("Misaligned replay scores")
        ratio = logps.detach() - ref
        suffix = ratio if suffix is None else torch.cat((ratio, suffix))
        loss = _loss(logps, _future(suffix)[:len(tokens)], advantage, kl_coef, 384.)
        scaler.scale(loss / divisor).backward()
        actor.append(logps.detach())
        reference.append(ref)
        losses.append(loss.detach())
    if not losses:
        return dict(actor_logprobs=[], reference_logprobs=[], loss=0.)
    return dict(actor_logprobs=torch.cat(actor[::-1]).tolist(),
                reference_logprobs=torch.cat(reference[::-1]).tolist(),
                loss=torch.stack(losses).sum().item())


def mean_violations(outcomes, device):
    """Reduce integer sealed-host counters, preserving exact rational means."""
    import torch
    import torch.distributed as dist

    with sync_errors():
        keys = sorted(CONSTRAINTS.keys)
        totals = [sum(o.violations[k] for o in outcomes) for k in keys]
        if any(int(t) != t for t in totals):
            raise ValueError("Expected integer host counts")
        counts = torch.tensor([len(outcomes), *map(int, totals)], device=device, dtype=torch.long)
    if world_size() > 1:
        dist.all_reduce(counts)
    n, *values = counts.tolist()
    if not n:
        raise ValueError("Empty global training batch")
    return {key: Fraction(value, n) for key, value in zip(keys, values)}
