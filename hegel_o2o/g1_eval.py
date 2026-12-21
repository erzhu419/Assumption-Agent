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

from ._g1_model import TokenBudgetError, adapter_metadata
from ._g1_rivals import (
    MEMORY_OPS, RIVAL_ARMS, RIVAL_INSTRUCTIONS, FlatMemoryBank, RivalSession,
    build_offline_flat_memory_bank, parse_rival_output, strip_tree_parent_links,
)
from ._g1_training import atomic_file, load_manifest, weights_sha256, write_json
from .canary import DEFAULT_MODEL
from .g1_data import _plain, dev_families, iter_split
from .g1_env import (
    EpisodeOutcome, LiveDeterministicScheduler, PublicReferenceSolver, make_episode, score_sealed_episode,
    serialize_episode_prompt,
)
from .kernel import HegelKernel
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
            prompt = strip_tree_parent_links(prompt)
        return [dict(role="user", content=self.instruction + "\n" + prompt)]

    def wire(self, raw):
        tag = self.reasoning_tag
        if tag in ("think", "mem"):
            return parse_rival_output("standard_r1" if tag == "think" else "flat_memory", raw)[1]
        if tag and raw.lstrip().startswith(f"<{tag}>") and f"</{tag}>" in raw:
            return raw.split(f"</{tag}>", 1)[1].strip()
        return raw


BASELINES = {
    "base_cot": BaselineDriver("Reason in <reason>...</reason>, then emit one wire action.", "reason"),
    "standard_r1": BaselineDriver(RIVAL_INSTRUCTIONS["standard_r1"], "think", flat=True),
    "flat_memory": BaselineDriver(RIVAL_INSTRUCTIONS["flat_memory"], "mem", flat=True),
}
PUBLIC_POLICIES = {"reference": PublicReferenceSolver, "live_scheduler": LiveDeterministicScheduler}
PRIMARY_ARMS = ("base_cot", "standard_r1", "flat_memory", "frozen_hegel_tree",
                "live_scheduler", "hegel_o2o")
ABLATION_ARMS = ("hegel_o2o_no_lift", "hegel_o2o_no_quarantine")
ARMS = ("reference", *PRIMARY_ARMS, *ABLATION_ARMS)
_TRAINABLE = frozenset(("hegel_o2o", *RIVAL_ARMS))


def _policy_arm(arm):
    return "hegel_o2o" if arm in ABLATION_ARMS else arm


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
    stop_reason: str | None = None
    mem_op: str | None = None
    mem_op_valid: bool | None = None


class _UngatedDelivery:
    """Run the ordinary terminal vector against an evaluation-only delivery view.

    Only the commit routine sees all targets as eligible. The real host retains
    its journal, grounding and certificate checks, including contradictions
    discovered during terminal verification. Never deploy a stale answer there.
    """

    def __init__(self, host):
        self._host = host
        self._registry = replace(host._registry, verify_delivery=self._verify)
        self._active = host.nodes
        self._stale = set()
        self.deployed = {}

    def __getattr__(self, name):
        return getattr(self._host, name)

    def execute(self, action):
        if action.verb is not ActionVerb.COMMIT:
            return self._host.execute(action)
        return HegelKernel.execute(self, action)

    # Reuse vector completeness, exposure, charging and seal-before-verification.
    _commit_vector = HegelKernel._commit_vector

    @property
    def _checking_terminal(self):
        return self._host._checking_terminal

    @_checking_terminal.setter
    def _checking_terminal(self, value):
        self._host._checking_terminal = value

    def _verify(self, node, answer):
        if node.node_id not in self._host.grounded:
            self._stale.add(answer.obligation_id)
        return self._host._registry.verify_delivery(node, answer)

    def _deliver(self, node, answer):
        # Only answers passing the actual domain verifier reach this method.
        self.deployed[answer.obligation_id] = answer.value
        if node.node_id in self._host.grounded:
            self._host._deliver(node, answer)
        else:
            # A later row in the same vector may have invalidated this answer.
            self._stale.add(answer.obligation_id)

    @property
    def stale_target_commits(self):
        return len(self._stale)


def _evaluation_episode(spec, ablation_mode=None):
    if ablation_mode is not None:
        if spec.split is Split.TRAIN:
            raise SplitCustodyError("Causal ablations are evaluation-only")
        if ablation_mode not in ABLATION_ARMS:
            raise ValueError("Unknown evaluation ablation")
    episode = make_episode(spec)
    if ablation_mode == "hegel_o2o_no_lift":
        # Retain the usual attempt, pricing, refusal receipt and patch checks.
        registry = episode.kernel._registry

        def without_schema_lift(original, candidate, *args):
            return candidate.mode != "schema_lift" and registry.verify_lift(original, candidate, *args)

        episode.kernel._registry = replace(registry, verify_lift=without_schema_lift)
    elif ablation_mode == "hegel_o2o_no_quarantine":
        episode.kernel = _UngatedDelivery(episode.kernel)
    return episode


@dataclass(frozen=True)
class _AblationOutcome(EpisodeOutcome):
    refused_schema_lifts: int
    stale_target_commits: int


def run_live_episode(spec, driver, *, tokenizer=None, max_turns=12, split=Split.DEV,
                     allow_locked_pilot=False, ablation_mode=None):
    """Shared wire loop. Trainers pass TRAIN explicitly. Only public data reach the driver."""
    if split is not Split.TRAIN:
        _check_eval_split(split, allow_locked_pilot)
    if spec.split is not split or _assignment(family_hash(spec.parent_id)) is not split:
        raise SplitCustodyError("Parent does not belong to the requested split")
    if max_turns < 1:
        raise ValueError("Positive turn limit required")
    episode = _evaluation_episode(spec, ablation_mode)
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
        if generated.stop_reason is not None:
            entry["stop_reason"] = generated.stop_reason
        if generated.mem_op_valid is not None:
            entry.update(mem_op=generated.mem_op, mem_op_valid=generated.mem_op_valid)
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
        if (ablation_mode == "hegel_o2o_no_lift" and action.verb is ActionVerb.AUFHEBUNG_LIFT
                and action.payload.mode == "schema_lift"):
            entry["refused_schema_lift"] = True
        if ablation_mode == "hegel_o2o_no_quarantine" and action.verb is ActionVerb.COMMIT:
            entry["stale_target_commits"] = episode.kernel.stale_target_commits
        if action.verb is ActionVerb.PROBE:
            probe = next(p for p in state.probes if p.handle == action.payload.name)
            if probe.kind == "bit":
                entry["probe_bit"] = probe.inputs[1]
    else:
        episode.truncated = episode.kernel.state is EpisodeState.ACTIVE
    outcome = score_sealed_episode(episode)
    if ablation_mode:
        outcome = _AblationOutcome(
            **vars(outcome),
            refused_schema_lifts=sum(t.get("refused_schema_lift", False) for t in traces),
            stale_target_commits=getattr(episode.kernel, "stale_target_commits", 0))
    return outcome, traces


def _driver(arm, profile, model, parent_id, trained_arms, flat_memory_bank):
    if arm in PUBLIC_POLICIES:
        policy = PUBLIC_POLICIES[arm]()
        return lambda state, messages: policy.next_action(state)

    import torch

    # Independent per-parent streams permit reordering, sharding and matched demand swaps.
    seed = hashlib.sha256(f"{profile.seed}/{parent_id}".encode()).digest()[:8]
    rng = torch.Generator(device=model.device).manual_seed(int.from_bytes(seed, "big"))
    baseline = BASELINES.get(arm)
    rival = RivalSession(arm, flat_memory_bank) if arm in RIVAL_ARMS else None

    def generate(state, messages):
        if rival:
            messages = rival.messages(state, model.tokenizer)
        elif baseline:
            messages = baseline.messages(messages[0]["content"])
        output = model.generate(messages, temperature=profile.temperature, greedy=profile.greedy,
                                max_new_tokens=profile.max_new_tokens, generator=rng,
                                frozen=arm not in trained_arms, allow_mem=arm == "flat_memory",
                                allow_short_schema=arm in RIVAL_ARMS)
        if rival:
            op, wire, valid = rival.consume(state, output.text)
            return _Generation(output.prompt, output.text, wire, output.actor_ids, output.stop_reason, op,
                               valid if arm == "flat_memory" else None)
        wire = baseline.wire(output.text) if baseline else output.text
        return _Generation(output.prompt, output.text, wire, output.actor_ids, output.stop_reason)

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
    return _paired_family_bootstrap_quantiles(
        outcomes_a, outcomes_b, (0.025, 0.975), n_boot=n_boot, seed=seed)


def _paired_family_bootstrap_quantiles(outcomes_a, outcomes_b, probabilities, *, n_boot, seed):
    """Compute the paired mean and requested percentiles from the same draws."""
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

    return (fmean(deltas), *(quantile(p) for p in probabilities))


@dataclass(frozen=True)
class _Result:
    domain: str
    regime: str
    outcome: EpisodeOutcome
    demand_swap: bool | None
    xor_complement: bool | None
    turns: int
    token_cap_turns: int


def _metrics(rows):
    outcomes = [row.outcome for row in rows]
    metrics = {"episodes": len(rows)}
    if isinstance(outcomes[0], _AblationOutcome):
        for key in ("refused_schema_lifts", "stale_target_commits"):
            metrics[key] = sum(getattr(o, key) for o in outcomes)
    turns = sum(row.turns for row in rows)
    metrics["token_cap_turn_rate"] = sum(row.token_cap_turns for row in rows) / turns if turns else None
    metrics["token_cap_episode_rate"] = fmean(row.token_cap_turns > 0 for row in rows)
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


def _swap_demand(spec):
    a, b = spec.obligations_spec
    swapped = (replace(a, weight=b.weight), replace(b, weight=a.weight))
    return replace(spec, obligations_spec=swapped)


def _run_parent(spec, arm, profile, model, split, allow_locked_pilot, trained_arms, flat_memory_bank):
    def run(parent):
        # Start a new memory session even for the diagnostic weight swap.
        driver = _driver(_policy_arm(arm), profile, model, parent.parent_id, trained_arms, flat_memory_bank)
        outcome, turns = run_live_episode(
            parent, driver, tokenizer=model.tokenizer if arm not in PUBLIC_POLICIES else None,
            max_turns=profile.max_turns, split=split, allow_locked_pilot=allow_locked_pilot,
            ablation_mode=arm if arm in ABLATION_ARMS else None)
        bits = [t["probe_bit"] for t in turns if "probe_bit" in t]
        return outcome, dict(turns=turns, outcome=_plain(outcome)), bits

    outcome, raw, bits = run(spec)
    raw.update(arm=arm, parent_id=spec.parent_id, split=spec.split.value,
               domain=spec.domain, regime=spec.regime,
               sentinel_bearing=any(o.untouched_sentinel for o in spec.obligations_spec))
    crossover = complement = None
    if spec.regime == "demand_twin":
        # Change only the two public weights. The second trace is diagnostic and
        # does not count as an independent parent or alter the mean utility.
        _, raw["demand_swap"], other = run(_swap_demand(spec))
        high = max(spec.obligations_spec, key=lambda o: o.weight).query[1]
        crossover = bits[:1] == [high] and other[:1] == [1 - high]
        raw["demand_swap_crossover"] = crossover
    if spec.regime == "xor_twin":
        # A lucky answer without the two complementary purchases is not evidence.
        complement = set(bits) == {0, 1} and outcome.delivery_accuracy == 1
        raw["xor_complement_accuracy"] = complement
    turns = raw["turns"]
    capped = sum(t.get("stop_reason") == "max_new_tokens" for t in turns)
    return _Result(spec.domain, spec.regime, outcome, crossover, complement, len(turns), capped), raw


def _evaluation_bank(manifest, *, adapter=None, path=None, expected_sha256=None):
    if path is None and adapter is not None:
        directory = Path(adapter)
        if directory.is_file():
            # save_checkpoint writes the bank alongside the .pt file.
            directory = directory.parent
        path = directory / "flat_memory_bank.json"
    if expected_sha256 is not None and (path is None or not Path(path).is_file()):
        raise ValueError("Trained flat_memory evaluation requires the saved flat_memory_bank.json "
                         "matching the checkpoint digest")
    if path is not None:
        return FlatMemoryBank.load(path, expected_sha256=expected_sha256)
    # Small zero-shot evaluation releases may have no training parents at all.
    return (build_offline_flat_memory_bank(manifest) if manifest.split_counts[Split.TRAIN]
            else FlatMemoryBank())


def evaluate_arms(manifest, arms, *, output_dir, profile=None, model=None,
                  split=Split.DEV, allow_locked_pilot=False,
                  trained_arms: frozenset[str] | None = None,
                  adapter_path=None,
                  flat_memory_bank: FlatMemoryBank | None = None):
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
    policies = {_policy_arm(a) for a in arms}
    loaded_arm = getattr(model, "adapter_arm", None)
    # Online DEV selection supplies the current export instead of the initial SFT weights.
    if adapter_path is None:
        adapter_path = getattr(model, "adapter_path", None)
    if trained_arms is None:
        # A supplied checkpoint cannot silently fall back to a frozen rival.
        if loaded_arm in policies:
            trained_arms = {loaded_arm}
        elif adapter_path is not None or loaded_arm is not None:
            trained_arms = _TRAINABLE.intersection(policies)
        else:
            trained_arms = frozenset()
    trained_arms = _TRAINABLE.intersection(policies, {"hegel_o2o", *trained_arms})
    metadata = dict(split=split.value, manifest_digest=manifest.manifest_digest(),
                    profile=asdict(profile), trained_arms=sorted(trained_arms), adapter_sha256=None)
    if split is Split.DEV:
        # Recreate just the generated DEV cohort for offline diagnostics. Custom
        # releases must supply the frozen manifest if this split digest differs.
        metadata["dev_replay"] = _plain(dict(
            seed=manifest.seed, dev_count=len(parents), split_digest=manifest.split_digests[split],
            lambda_c_grid=manifest.lambda_c_grid, tariffs=manifest.tariffs, budget=parents[0].budget))
    stamp = {}
    if trained_arms:
        if len(trained_arms) != 1 or (loaded_arm is not None and loaded_arm not in trained_arms):
            raise ValueError("Adapter arm mismatch for trained evaluation")
        if adapter_path is None:
            raise ValueError("Trained evaluation requires an adapter with stage and manifest metadata")
        stamp = adapter_metadata(adapter_path, arm=next(iter(trained_arms)),
                                 manifest_digest=metadata["manifest_digest"])
        metadata["adapter_sha256"] = weights_sha256(model.trainable)
        if stamp.get("adapter_sha256") != metadata["adapter_sha256"]:
            raise ValueError("Trained adapter SHA-256 mismatch")
    if model is not None:
        requested = {"fp16": "float16", "bf16": "bfloat16"}.get(profile.precision)
        if requested and str(model.dtype).split(".")[-1] != requested:
            raise ValueError("Model precision differs from the requested inference profile")
        metadata.update(dtype=str(model.dtype), snapshot_digests=model.digests)
    if "flat_memory" in arms:
        adapter = expected_bank = None
        if "flat_memory" in trained_arms:
            adapter = adapter_path
            expected_bank = stamp["flat_memory_bank_sha256"]
            loaded_bank = getattr(model, "flat_memory_bank_sha256", None)
            if loaded_bank is not None and loaded_bank != expected_bank:
                raise ValueError("Loaded adapter and flat memory bank SHA-256 mismatch")
        if flat_memory_bank is None:
            bank_path = getattr(model, "flat_memory_bank_path", None) if adapter is not None else None
            flat_memory_bank = _evaluation_bank(manifest, adapter=adapter, path=bank_path,
                                                expected_sha256=expected_bank)
        elif expected_bank is not None and flat_memory_bank.bank_sha256() != expected_bank:
            raise ValueError("Adapter and flat memory bank SHA-256 mismatch")
        metadata["flat_memory_bank_sha256"] = flat_memory_bank.bank_sha256()
    path = Path(output_dir)
    summaries, paired = {}, {}
    with atomic_file(path / "raw_traces.jsonl") as tmp, tmp.open("w", encoding="utf-8") as stream:
        for arm in arms:
            results = []
            paired[arm] = {}
            operations = dict.fromkeys((*MEMORY_OPS, "invalid"), 0)
            for spec in parents:
                row, raw = _run_parent(spec, arm, profile, model, split, allow_locked_pilot,
                                       trained_arms, flat_memory_bank)
                results.append(row)
                paired[arm][spec.parent_id] = row.outcome
                if arm == "flat_memory":
                    for turn in raw["turns"]:
                        operations[turn["mem_op"] if turn["mem_op_valid"] else "invalid"] += 1
                stream.write(json.dumps(raw, ensure_ascii=False, allow_nan=False) + "\n")
            summary = _metrics(results)
            if arm == "flat_memory":
                summary["flat_memory_ops"] = operations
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
             split=Split.DEV, allow_locked_pilot=False,
             trained_arms: frozenset[str] | None = None,
             adapter_path=None,
             flat_memory_bank: FlatMemoryBank | None = None):
    return evaluate_arms(manifest, (arm,), output_dir=output_dir, profile=profile, model=model,
                         split=split, allow_locked_pilot=allow_locked_pilot,
                         trained_arms=trained_arms, adapter_path=adapter_path,
                         flat_memory_bank=flat_memory_bank)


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
    parser.add_argument("--flat-memory-bank", type=Path)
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
    policies = {_policy_arm(a) for a in arms}
    if "hegel_o2o" in policies and not args.adapter:
        parser.error("hegel_o2o and its evaluation ablations require --adapter")
    trained_arms = _TRAINABLE.intersection(policies) if args.adapter else frozenset()
    if len(trained_arms) > 1:
        parser.error("A single --adapter cannot serve multiple trained arms")
    manifest = load_manifest(args.manifest_path, args.manifest_digest)
    stamp = {}
    if trained_arms:
        stamp = adapter_metadata(args.adapter, arm=next(iter(trained_arms)),
                                 manifest_digest=manifest.manifest_digest())
    bank = None
    if "flat_memory" in arms:
        bank = _evaluation_bank(manifest, adapter=args.adapter, path=args.flat_memory_bank,
                                expected_sha256=stamp["flat_memory_bank_sha256"] if trained_arms else None)
    profile = InferenceProfile(args.precision, args.temperature, args.greedy, args.seed,
                               args.max_turns, args.max_new_tokens)
    model = None
    if set(arms) - PUBLIC_POLICIES.keys():
        from ._g1_model import load_model
        expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
        model = load_model(args.model, adapter=args.adapter, precision=args.precision,
                           expected_digests=expected, expected_stage=stamp.get("stage"),
                           flat_memory_bank_path=args.flat_memory_bank,
                           expected_manifest_digest=stamp.get("manifest_digest"))
    report = evaluate_arms(manifest, arms, output_dir=args.output_dir, profile=profile, model=model,
                           split=args.split, allow_locked_pilot=args.allow_locked_pilot,
                           trained_arms=trained_arms, adapter_path=args.adapter, flat_memory_bank=bank)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
