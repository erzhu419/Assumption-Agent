"""Matched numerical experiments on frozen, public TRAIN continuations.

Each block of eight distinct parents contributes four siblings per parent.
Only public prompts and fixed wire strings travel in the fixture. Every run
reexecutes them on a fresh host to obtain rewards and paid observations.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from ._g1_option_a import PROTOCOLS, closed_menu_prompt, parse_closed_menu_v2_output
from ._g1_public import encode_turn
from ._g1_training import (
    gather, make_optimizer, optimizer_step, rank, sync_errors, sync_gradients, weights_sha256,
    world_size, write_json,
)
from .canary import G0_DIGESTS
from .g1_data import _train, training_families
from .g1_env import (
    LiveDeterministicScheduler, PublicReferenceSolver, make_episode, run_episode,
    serialize_episode_prompt,
)
from .manifest import Split, SplitCustodyError
from .reward_and_replay import (
    CONSTRAINTS, compute_lagrangian_surrogate, compute_rloo_advantages, update_dual_multipliers,
)
from .types import ActionVerb, WireAction


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(data):
    return hashlib.sha256(_json(data).encode()).hexdigest()


def _cohort(manifest, count):
    """Rotate domains, then regimes within a domain, then price levels."""
    if type(count) is not int or not 32 <= count <= 64:
        raise ValueError("Expected 32 to 64 distinct bridge parents")
    pool = list(training_families(manifest))
    if not pool:
        raise SplitCustodyError("Precision bridge requires training parents")
    for spec in pool:
        _train(spec)
    if len(pool) < count:
        raise ValueError("Insufficient distinct training parents")
    domains, regimes, prices = Counter(), Counter(), Counter()

    def priority(spec):
        return (domains[spec.domain], spec.domain, regimes[spec.domain, spec.regime],
                prices[spec.lambda_c], spec.parent_id)

    result = []
    for _ in range(count):
        spec = min(pool, key=priority)
        pool.remove(spec)
        domains[spec.domain] += 1
        regimes[spec.domain, spec.regime] += 1
        prices[spec.lambda_c] += 1
        result.append(spec)
    return result


def _fixture(spec):
    initial = make_episode(spec).public_state()
    continuations = []
    for policy, prefix in (
        (PublicReferenceSolver(), ()),
        (LiveDeterministicScheduler(depth=1), ()),
        (PublicReferenceSolver(), (WireAction(ActionVerb.ABSTAIN),)),
        (PublicReferenceSolver(), (initial.probes[0].action(),)),
    ):
        actions = []
        result = run_episode(make_episode(spec), policy, prefix=prefix,
                             on_turn=lambda _, wire, *_rest: actions.append(wire))
        if not actions or result.truncated or not result.parse_ok or not result.exec_ok:
            raise ValueError(f"Incomplete bridge trace for {spec.parent_id}")
        continuations.append(actions)
    return dict(parent_id=spec.parent_id, domain=spec.domain, regime=spec.regime,
                split=spec.split.value, prefix=serialize_episode_prompt(initial),
                continuations=continuations)


def build_precision_bridge(manifest, path=None, *, count=32, split=Split.TRAIN):
    """Save a hardware-independent file of balanced prefixes with fixed continuations."""
    if split is not Split.TRAIN:
        raise SplitCustodyError("Precision bridge data must be TRAIN")
    rows = [_fixture(spec) for spec in _cohort(manifest, count)]
    data = dict(manifest_digest=manifest.manifest_digest(), prefixes=rows)
    data["bridge_sha256"] = _digest(data)
    if path is not None:
        write_json(path, data)
    return data


def load_precision_bridge(manifest, path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["manifest_digest"] != manifest.manifest_digest():
        raise SplitCustodyError("Bridge release mismatch")
    rows = data["prefixes"]
    for spec, row in zip(_cohort(manifest, len(rows)), rows):
        if (row["parent_id"] != spec.parent_id or row["split"] != Split.TRAIN.value
                or row["domain"] != spec.domain or row["regime"] != spec.regime):
            raise SplitCustodyError("Expected the frozen training cohort")
        if len(row["continuations"]) != 4:
            raise ValueError("Expected four siblings for every bridge prefix")
    digest = data.pop("bridge_sha256")
    if digest != _digest(data):
        raise ValueError("Bridge digest mismatch")
    data["bridge_sha256"] = digest
    return data


def _replay(spec, row, actions, tokenizer, *, protocol="legacy"):
    turns = []

    def capture(messages, wire, sizes, forced):
        if not forced or (not turns and messages[0]["content"] != row["prefix"]):
            raise ValueError("Bridge prefix or continuation mismatch")
        if protocol == "closed_menu_v2":
            # The frozen fixture contains bare, host-validated continuations.
            if parse_closed_menu_v2_output("hegel_o2o", wire)[1] != wire:
                raise ValueError("Closed-menu bridge wire mismatch")
            messages = [dict(role="user", content=closed_menu_prompt("hegel_o2o", messages[0]["content"]))]
        turns.append(encode_turn(tokenizer, messages, wire))

    result = run_episode(make_episode(spec), prefix=actions, on_turn=capture, tokenizer=tokenizer)
    if (not turns or len(turns) != len(actions) or result.truncated
            or not result.parse_ok or not result.exec_ok):
        raise ValueError("Invalid fixed continuation")
    return turns, result


def _delta(before, trainable):
    # Only one parameter at a time needs a temporary difference tensor, on CPU.
    squares, maximum = 0., 0.
    for name, parameter in trainable.items():
        diff = parameter.detach().cpu() - before[name]
        squares += diff.double().square().sum().item()
        maximum = max(maximum, diff.abs().max().item())
    return math.sqrt(squares), maximum


def run_precision_bridge(manifest, path, bundle, *, updates=1, lr=1e-5, protocol="legacy"):
    """Replay up to four global 32-trajectory batches with a fresh optimizer."""
    import torch

    from ._g1_objective import mean_violations, trajectory_backward

    with sync_errors():
        if protocol not in PROTOCOLS:
            raise ValueError("Unknown bridge protocol")
        if type(updates) is not int or not 1 <= updates <= 4 or 8 % world_size():
            raise ValueError("Choose 1 to 4 updates and 1, 2, 4 or 8 ranks")
        if rank() == 0 and not Path(path).exists():
            build_precision_bridge(manifest, path)
    with sync_errors():
        data = load_precision_bridge(manifest, path)
        specs = {spec.parent_id: spec for spec in training_families(manifest)}
        optimizer, scaler, scheduler = make_optimizer(bundle, lr, updates)
        optimizer.zero_grad(set_to_none=True)
        dual = dict.fromkeys(CONSTRAINTS.keys, F())
        profile = dict(manifest_digest=data["manifest_digest"], bridge_sha256=data["bridge_sha256"],
                       reference_sha256=bundle.verify_reference(),
                       initial_sha256=weights_sha256(bundle.trainable), lr=lr, updates=updates,
                       temperature=0.8, kl_coef=0.01, batch_size=32)
        if protocol == "closed_menu_v2":
            profile["protocol"] = protocol
        if profile["initial_sha256"] != profile["reference_sha256"]:
            raise ValueError("Bridge requires identical initial and frozen adapters")
    if any(p != profile for p in gather(profile)):
        raise ValueError("Bridge initial states differ between ranks")
    report = dict(profile=profile, dtype=str(bundle.dtype), digests=bundle.digests,
                  world_size=world_size(), overflow_count=0, updates=[])
    for step in range(updates):
        with sync_errors():
            before = {k: p.detach().to("cpu", copy=True) for k, p in bundle.trainable.items()}
            records, outcomes, probes = [], [], []
        for group in range(rank(), 8, world_size()):
            with sync_errors():
                row = data["prefixes"][step * 8 + group]
                spec = specs[row["parent_id"]]
                siblings = [_replay(spec, row, actions, bundle.tokenizer, protocol=protocol)
                            for actions in row["continuations"]]
                scores = [compute_lagrangian_surrogate(o.net_utility, o.violations, dual)
                          for _, o in siblings]
                advantages = compute_rloo_advantages(scores)
            with bundle.no_sync():
                replay = [trajectory_backward(bundle, turns, adv, scaler, divisor=32 // world_size())
                          for (turns, _), adv in zip(siblings, advantages, strict=True)]
            with sync_errors():
                for i, ((turns, outcome), adv, stats) in enumerate(zip(siblings, advantages, replay)):
                    actor, reference = stats["actor_logprobs"], stats["reference_logprobs"]
                    kl = math.fsum(a - r for a, r in zip(actor, reference, strict=True))
                    records.append(dict(group=group, sibling=i, parent_id=spec.parent_id,
                                        tokens_sha256=_digest(turns), advantage=float(adv),
                                        actor_logprobs=actor, kl=kl, loss=stats["loss"]))
                    outcomes.append(outcome)
                    probes.append(turns)
        sync_gradients(bundle)
        success, norm = optimizer_step(optimizer, scaler, scheduler)
        if success:
            dual = update_dual_multipliers(dual, mean_violations(outcomes, bundle.device), F(1, 100))
        else:
            report["overflow_count"] += 1
        with sync_errors(), torch.no_grad():
            l2, maximum = _delta(before, bundle.trainable)
            for record, turns in zip(records, probes):
                record["post_update_probe_logprobs"] = [
                    value for prefix, actor in turns for value in bundle.score(prefix, actor).tolist()
                ]
        batch = sorted((r for shard in gather(records) for r in shard),
                       key=lambda r: (r["group"], r["sibling"]))
        report["updates"].append(dict(
            step=step + 1, overflow=not success, grad_norm=norm if math.isfinite(norm) else None,
            param_delta_l2=l2, param_delta_max=maximum, trajectories=batch,
            rloo_loss=math.fsum(r["loss"] for r in batch) / 32,
        ))
    with sync_errors():
        if bundle.verify_reference() != profile["reference_sha256"]:
            raise ValueError("Bridge reference changed during updates")
    return report


def compare_precision_bridges(report_a, report_b):
    """Compute maximum absolute discrepancies at matching token positions."""
    if report_a["profile"] != report_b["profile"]:
        raise ValueError("Bridge profile mismatch")
    for key in G0_DIGESTS:
        if report_a["digests"].get(key) != report_b["digests"].get(key):
            raise ValueError(f"Bridge {key} mismatch")
    deltas = {"overflow_step_mismatches": 0, "unavailable_grad_norm_steps": 0}

    def compare(key, x, y):
        name = f"max_abs_{key}_diff"
        deltas[name] = max(deltas.get(name, 0.), abs(x - y))

    for a, b in zip(report_a["updates"], report_b["updates"], strict=True):
        deltas["overflow_step_mismatches"] += a["overflow"] != b["overflow"]
        if a["grad_norm"] is None or b["grad_norm"] is None:
            deltas["unavailable_grad_norm_steps"] += 1
        else:
            compare("grad_norm", a["grad_norm"], b["grad_norm"])
        for key in ("param_delta_l2", "param_delta_max", "rloo_loss"):
            compare(key, a[key], b[key])
        for left, right in zip(a["trajectories"], b["trajectories"], strict=True):
            for key in ("group", "sibling", "parent_id", "tokens_sha256"):
                if left[key] != right[key]:
                    raise ValueError(f"Unmatched bridge {key}")
            for key in ("advantage", "kl", "loss"):
                compare(key, left[key], right[key])
            for key in ("actor_logprobs", "post_update_probe_logprobs"):
                for x, y in zip(left[key], right[key], strict=True):
                    compare(key.removesuffix("s"), x, y)
    deltas.setdefault("max_abs_grad_norm_diff", None)
    deltas["overflow_count_diff"] = abs(report_a["overflow_count"] - report_b["overflow_count"])
    return deltas
