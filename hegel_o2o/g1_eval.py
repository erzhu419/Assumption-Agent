"""Public-only G1 policies, live host execution and paired selection metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean

from ._g1_model import TokenBudgetError
from ._g1_training import atomic_file, load_manifest, weights_sha256, write_json
from .canary import DEFAULT_MODEL
from .g1_data import _plain, dev_families, iter_split
from .g1_env import (
    EpisodeOutcome, LiveDeterministicScheduler, PublicReferenceSolver, make_episode, score_sealed_episode,
    serialize_episode_prompt,
)
from .manifest import Split, SplitCustodyError, _assignment, family_hash
from .types import ActionVerb, EpisodeState, parse_wire_actions


@dataclass(frozen=True)
class InferenceProfile:
    precision: str = "auto"
    temperature: float = 0.8
    greedy: bool = True
    seed: int = 0
    max_turns: int = 12
    max_new_tokens: int = 384

    def __post_init__(self):
        if (self.precision not in ("auto", "fp16", "bf16") or not math.isfinite(self.temperature)
                or self.temperature <= 0 or type(self.max_turns) is not int
                or type(self.max_new_tokens) is not int
                or not 1 <= self.max_new_tokens <= 384 or self.max_turns < 1):
            raise ValueError("Invalid inference profile")


@dataclass(frozen=True)
class BaselineDriver:
    """G1b public prompt adapter. Only a complete reasoning envelope can be removed."""

    instruction: str
    reasoning_tag: str = ""
    flat: bool = False

    def messages(self, prompt):
        if self.flat:
            # Retain observations, visible handles and prices, hide parent links.
            prompt = "\n".join(line.partition(" p=")[0] if " role=" in line else line
                               for line in prompt.split("\n"))
        return [dict(role="user", content=self.instruction + "\n" + prompt)]

    def wire(self, raw):
        tag = self.reasoning_tag
        if tag and raw.lstrip().startswith(f"<{tag}>") and f"</{tag}>" in raw:
            return raw.split(f"</{tag}>", 1)[1].strip()
        return raw


BASELINES = {
    "base_cot": BaselineDriver("Reason in <reason>...</reason>, then emit one wire action.", "reason"),
    "standard_r1": BaselineDriver("Check your plan in <think>...</think>, then emit one wire action.", "think"),
    "flat_memory": BaselineDriver("Use the event log. Emit one wire action.", flat=True),
}
PUBLIC_POLICIES = {"reference": PublicReferenceSolver, "live_scheduler": LiveDeterministicScheduler}
ARMS = (*PUBLIC_POLICIES, "frozen_hegel_tree", "hegel_o2o", *BASELINES)


def _check_eval_split(split, allow_locked_pilot):
    if split is Split.DEV:
        return
    if (type(split) is Split and split in (Split.LOCKED_PILOT, Split.CONFIRM)
            and allow_locked_pilot is True):
        return
    raise SplitCustodyError("Selection requires DEV or an explicitly unlocked evaluation split")


@dataclass(frozen=True)
class _Generation:
    prompt: str
    raw: str
    wire: str
    actor_ids: tuple[int, ...]


def run_live_episode(spec, driver, *, tokenizer=None, max_turns=12, split=Split.DEV,
                     allow_locked_pilot=False):
    """Shared wire loop. Trainers pass TRAIN explicitly. Only public data reach the driver."""
    if split is not Split.TRAIN:
        _check_eval_split(split, allow_locked_pilot)
    if spec.split is not split or _assignment(family_hash(spec.parent_id)) is not split:
        raise SplitCustodyError("Parent does not belong to the requested split")
    if max_turns < 1:
        raise ValueError("Positive turn limit required")
    episode = make_episode(spec)
    traces = []
    for _ in range(max_turns):
        if episode.kernel.state is not EpisodeState.ACTIVE:
            break
        state = episode.public_state()
        try:
            prompt = serialize_episode_prompt(state, tokenizer)
        except SplitCustodyError:
            raise
        except ValueError:
            # Repeated actions can exhaust the receipt section before the turn limit.
            episode.truncated = True
            break
        try:
            generated = driver(state, [dict(role="user", content=prompt)])
        except TokenBudgetError:
            episode.truncated = True
            break
        if isinstance(generated, str):
            generated = _Generation(prompt, generated, generated, ())
        entry = dict(prompt=generated.prompt, raw_output=generated.raw, actor_ids=generated.actor_ids,
                     wire_action=generated.wire, executed_wire_action=None)
        traces.append(entry)
        try:
            episode.step_wire(generated.wire)
        except SplitCustodyError:
            raise
        except (ValueError, PermissionError, KeyError) as exc:
            # Keep malformed outputs in the denominator, including the failing turn.
            entry["error"] = type(exc).__name__
            if not episode.parse_errors:
                entry["executed_wire_action"] = generated.wire
            break
        entry["executed_wire_action"] = generated.wire
        action, = parse_wire_actions(generated.wire)
        if action.verb is ActionVerb.PROBE:
            probe = next(p for p in state.probes if p.handle == action.payload.name)
            if probe.kind == "bit":
                entry["probe_bit"] = probe.inputs[1]
    else:
        episode.truncated = episode.kernel.state is EpisodeState.ACTIVE
    return score_sealed_episode(episode), traces


def _driver(arm, profile, model, parent_id):
    if arm in PUBLIC_POLICIES:
        policy = PUBLIC_POLICIES[arm]()
        return lambda state, messages: policy.next_action(state)

    import torch

    # Independent per-parent streams permit reordering, sharding and matched demand swaps.
    seed = hashlib.sha256(f"{profile.seed}/{parent_id}".encode()).digest()[:8]
    rng = torch.Generator(device=model.device).manual_seed(int.from_bytes(seed, "big"))
    baseline = BASELINES.get(arm)

    def generate(state, messages):
        if baseline:
            messages = baseline.messages(messages[0]["content"])
        output = model.generate(messages, temperature=profile.temperature, greedy=profile.greedy,
                                max_new_tokens=profile.max_new_tokens, generator=rng,
                                frozen=arm != "hegel_o2o")
        wire = baseline.wire(output.text) if baseline else output.text
        return _Generation(output.prompt, output.text, wire, output.actor_ids)

    return generate


def _cluster_means(outcomes):
    """Accept parent -> utility/outcome/replicates, or a sequence of raw trajectory rows."""
    groups = defaultdict(list)
    items = outcomes.items() if isinstance(outcomes, Mapping) else (
        (row["parent_id"], row) if isinstance(row, Mapping) else row for row in outcomes)
    for parent, values in items:
        replicates = values if isinstance(values, (tuple, list)) else (values,)
        if not replicates:
            raise ValueError("Cannot bootstrap an empty cluster")
        for value in replicates:
            if isinstance(value, Mapping):
                value = value.get("outcome", value)["net_utility"]
            score = float(Fraction(value) if isinstance(value, str) else getattr(value, "net_utility", value))
            if not math.isfinite(score):
                raise ValueError("Non-finite outcome")
            groups[parent].append(score)
    return {key: fmean(values) for key, values in groups.items()}


def paired_family_bootstrap_ci(outcomes_a, outcomes_b, n_boot=2000, seed=0):
    """Percentile interval for A minus B, weighting each matched parent equally."""
    a, b = map(_cluster_means, (outcomes_a, outcomes_b))
    if not a or a.keys() != b.keys() or n_boot < 1:
        raise ValueError("Need nonempty, exactly paired families and a positive replicate count")
    deltas = [a[key] - b[key] for key in sorted(a)]
    rng = Random(seed)
    samples = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(n_boot))

    def quantile(p):
        index = p * (n_boot - 1)
        lower, upper = math.floor(index), math.ceil(index)
        return samples[lower] + (index - lower) * (samples[upper] - samples[lower])

    return fmean(deltas), quantile(0.025), quantile(0.975)


@dataclass(frozen=True)
class _Result:
    domain: str
    regime: str
    outcome: EpisodeOutcome
    demand_swap: bool | None
    xor_complement: bool | None


def _metrics(rows):
    outcomes = [row.outcome for row in rows]
    metrics = {"episodes": len(rows)}
    for field, name in (("net_utility", "mean_net_utility"),
                        ("delivery_accuracy", "mean_delivery_accuracy"), ("total_cost", "mean_cost"),
                        ("parse_ok", "parse_rate"), ("exec_ok", "exec_rate"),
                        ("lift_attempted", "lift_attempted_rate"), ("lift_admitted", "lift_admitted_rate"),
                        ("immediate_valid", "immediate_valid_rate"), ("truncated", "truncation_rate"),
                        ("budget_exhausted", "budget_exhausted_rate")):
        metrics[name] = fmean(getattr(outcome, field) for outcome in outcomes)
    metrics["collateral_harm_rate"] = fmean(o.violations["collateral_harm"] for o in outcomes)
    metrics["mean_unsupported_attempts"] = fmean(o.violations["unsupported_attempts"] for o in outcomes)
    metrics["coverage_rate"] = fmean(1 - o.violations["coverage_deficit"] for o in outcomes)
    metrics["mechanism_activations"] = {}
    for verb in ActionVerb:
        counts = [o.mechanism_activations[verb.value] for o in outcomes]
        metrics["mechanism_activations"][verb.value] = {
            "total": sum(counts), "active_episode_fraction": fmean(c > 0 for c in counts),
        }
    for field, name in (("demand_swap", "demand_swap_crossover"),
                        ("xor_complement", "xor_complement_accuracy")):
        eligible = [getattr(row, field) for row in rows if getattr(row, field) is not None]
        metrics[name] = fmean(eligible) if eligible else None
        metrics[name + "_n"] = len(eligible)
    return metrics


def _run_parent(spec, arm, profile, model, split, allow_locked_pilot):
    def run(parent):
        driver = _driver(arm, profile, model, parent.parent_id)
        outcome, turns = run_live_episode(
            parent, driver, tokenizer=model.tokenizer if arm not in PUBLIC_POLICIES else None,
            max_turns=profile.max_turns, split=split, allow_locked_pilot=allow_locked_pilot)
        bits = [t["probe_bit"] for t in turns if "probe_bit" in t]
        return outcome, dict(turns=turns, outcome=_plain(outcome)), bits

    outcome, raw, bits = run(spec)
    raw.update(arm=arm, parent_id=spec.parent_id, split=spec.split.value,
               domain=spec.domain, regime=spec.regime)
    crossover = complement = None
    if spec.regime == "demand_twin":
        # Change only the two public weights. The second trace is diagnostic and
        # does not count as an independent parent or alter the mean utility.
        a, b = spec.obligations_spec
        swapped = (replace(a, weight=b.weight), replace(b, weight=a.weight))
        _, raw["demand_swap"], other = run(replace(spec, obligations_spec=swapped))
        high = max((a, b), key=lambda o: o.weight).query[1]
        crossover = bits[:1] == [high] and other[:1] == [1 - high]
        raw["demand_swap_crossover"] = crossover
    if spec.regime == "xor_twin":
        # A lucky answer without the two complementary purchases is not evidence.
        complement = set(bits) == {0, 1} and outcome.delivery_accuracy == 1
        raw["xor_complement_accuracy"] = complement
    return _Result(spec.domain, spec.regime, outcome, crossover, complement), raw


def evaluate_arms(manifest, arms, *, output_dir, profile=None, model=None,
                  split=Split.DEV, allow_locked_pilot=False):
    """Run matched arms and retain one raw record per primary parent and arm."""
    _check_eval_split(split, allow_locked_pilot)
    parents = dev_families(manifest) if split is Split.DEV else tuple(
        iter_split(manifest, split, allow_locked=allow_locked_pilot))
    if not parents:
        raise SplitCustodyError("Empty evaluation split")
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Expected distinct supported arms")
    if model is None and set(arms) - PUBLIC_POLICIES.keys():
        raise ValueError("Neural evaluation requires a loaded model")
    profile = profile or InferenceProfile()
    metadata = dict(split=split.value, manifest_digest=manifest.manifest_digest(),
                    profile=asdict(profile))
    if model is not None:
        requested = {"fp16": "float16", "bf16": "bfloat16"}.get(profile.precision)
        if requested and str(model.dtype).split(".")[-1] != requested:
            raise ValueError("Model precision differs from the requested inference profile")
        metadata.update(dtype=str(model.dtype), snapshot_digests=model.digests)
        if "hegel_o2o" in arms and hasattr(model, "trainable"):
            metadata["adapter_sha256"] = weights_sha256(model.trainable)
    path = Path(output_dir)
    summaries, paired = {}, {}
    with atomic_file(path / "raw_traces.jsonl") as tmp, tmp.open("w", encoding="utf-8") as stream:
        for arm in arms:
            results = []
            paired[arm] = {}
            for spec in parents:
                row, raw = _run_parent(spec, arm, profile, model, split, allow_locked_pilot)
                results.append(row)
                paired[arm][spec.parent_id] = row.outcome
                stream.write(json.dumps(raw, ensure_ascii=False, allow_nan=False) + "\n")
            summary = _metrics(results)
            for field in ("domain", "regime"):
                groups = defaultdict(list)
                for result in results:
                    groups[getattr(result, field)].append(result)
                summary["per_" + field] = {key: _metrics(rows) for key, rows in groups.items()}
            summaries[arm] = summary
    if len(arms) == 1:
        report = dict(metadata, arm=arms[0], **summaries[arms[0]])
    else:
        intervals = {f"{a} - {b}": list(paired_family_bootstrap_ci(paired[a], paired[b]))
                     for a, b in combinations(arms, 2)}
        report = dict(metadata, arms=summaries, paired_family_bootstrap_ci=intervals)
    write_json(path / "eval_summary.json", report)
    return report


def evaluate(manifest, arm="reference", *, output_dir, profile=None, model=None,
             split=Split.DEV, allow_locked_pilot=False):
    return evaluate_arms(manifest, (arm,), output_dir=output_dir, profile=profile, model=model,
                         split=split, allow_locked_pilot=allow_locked_pilot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--manifest-digest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--arm", action="append", choices=ARMS, help="Repeat for paired evaluation")
    parser.add_argument("--split", type=Split, default=Split.DEV)
    parser.add_argument("--allow-locked-pilot", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--expected-digests", type=Path, help="JSON file of pinned SHA-256 digests")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args(argv)
    _check_eval_split(args.split, args.allow_locked_pilot)
    arms = args.arm or ["reference"]
    if "hegel_o2o" in arms and not args.adapter:
        parser.error("hegel_o2o requires --adapter")
    manifest = load_manifest(args.manifest_path, args.manifest_digest)
    profile = InferenceProfile(args.precision, args.temperature, args.greedy, args.seed,
                               args.max_turns, args.max_new_tokens)
    model = None
    if set(arms) - PUBLIC_POLICIES.keys():
        from ._g1_model import load_model
        expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
        model = load_model(args.model, adapter=args.adapter, precision=args.precision,
                           expected_digests=expected)
    report = evaluate_arms(manifest, arms, output_dir=args.output_dir, profile=profile, model=model,
                           split=args.split, allow_locked_pilot=args.allow_locked_pilot)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
