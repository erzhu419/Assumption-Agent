"""Public-only G1 policies, live host execution and paired selection metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import fmean

from . import _g1_training as training
from ._g1_model import TokenBudgetError, adapter_metadata
from ._g1_option_a import PROTOCOLS, closed_menu_prompt, parse_closed_menu_v2_output
from ._g1_policy import _commit_cost
from ._g1_rivals import (
    MEMORY_OPS, RIVAL_ARMS, RIVAL_INSTRUCTIONS, FlatMemoryBank, RivalSession,
    build_offline_flat_memory_bank, parse_rival_output, strip_tree_parent_links,
)
from ._g1_training import atomic_file, load_manifest, weights_sha256, write_json
from .canary import DEFAULT_MODEL
from .g1_data import _plain, dev_families, iter_split, load_release_manifest
from .g1_env import (
    EpisodeOutcome, LiveDeterministicScheduler, PublicReferenceSolver, make_episode, score_sealed_episode,
    serialize_episode_prompt,
)
from .kernel import HegelKernel
from .manifest import Split, SplitCustodyError, _assignment, family_hash
from .reward_and_replay import A, B, FAIR, finite_bellman
from .types import ActionVerb, EpisodeState, FrozenMap, _unique, parse_wire_actions


@dataclass(frozen=True)
class InferenceProfile:
    precision: str = "auto"
    temperature: float = 0.8
    greedy: bool = True
    seed: int = 0
    max_turns: int = 12
    max_new_tokens: int = 384
    protocol: str = "legacy"
    syntax_only: bool = False

    def __post_init__(self):
        if (self.protocol not in PROTOCOLS or self.precision not in ("auto", "fp16", "bf16")
                or type(self.syntax_only) is not bool or (self.syntax_only and self.protocol != "closed_menu_v2")
                or not math.isfinite(self.temperature)
                or self.temperature <= 0 or type(self.max_turns) is not int
                or type(self.max_new_tokens) is not int
                or not 1 <= self.max_new_tokens <= 384 or self.max_turns < 1):
            raise ValueError("Invalid inference profile")

    def metadata(self):
        """Keep raw profiles byte-compatible with existing summaries and shards."""
        data = asdict(self)
        if not self.syntax_only:
            del data["syntax_only"]
        return data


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
        if tag == "mem":
            return parse_rival_output("flat_memory", raw)[1]
        if self.flat and tag == "reason":
            return parse_rival_output("standard_r1", raw)[1]
        if tag and raw.lstrip().startswith(f"<{tag}>") and f"</{tag}>" in raw:
            return raw.split(f"</{tag}>", 1)[1].strip()
        return raw


BASELINES = {
    "base_cot": BaselineDriver("Reason in <reason>...</reason>, then emit one wire action.", "reason"),
    "standard_r1": BaselineDriver(RIVAL_INSTRUCTIONS["standard_r1"], "reason", flat=True),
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


def _evaluation_protocol(metadata):
    """Only unversioned legacy profiles may omit the inference protocol."""
    profile = metadata.get("profile") or {}
    if not isinstance(profile, dict):
        raise ValueError("Invalid evaluation profile")
    protocol = profile.get("protocol", "legacy")
    if protocol not in PROTOCOLS or metadata.get("protocol", protocol) != protocol:
        raise ValueError("Unknown or inconsistent evaluation protocol")
    return protocol


def _check_eval_split(split, allow_locked_pilot, *, protocol="legacy"):
    if split is Split.DEV:
        return
    if protocol == "closed_menu_v2":
        raise SplitCustodyError("Closed-menu evaluation requires DEV")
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
    retrieval_truncations: int | None = None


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
    def single(indices, states, messages):
        try:
            return [driver(states[0], messages[0])]
        except TokenBudgetError:
            return [None]

    return run_live_episodes([spec], single, tokenizer=tokenizer, max_turns=max_turns, split=split,
                             allow_locked_pilot=allow_locked_pilot, ablation_mode=ablation_mode)[0]


def run_live_episodes(specs, batch_driver, *, tokenizer=None, max_turns=12, split=Split.DEV,
                      allow_locked_pilot=False, ablation_mode=None):
    """Drive independent hosts one turn at a time, preserving each episode's original index.

    The driver receives active indices, public states and messages. A None response
    truncates just that row when its formatted prompt exceeds the token budget.
    """
    if split is not Split.TRAIN:
        _check_eval_split(split, allow_locked_pilot)
    if max_turns < 1:
        raise ValueError("Positive turn limit required")
    active = {}
    for i, spec in enumerate(specs):
        if spec.split is not split or _assignment(family_hash(spec.parent_id)) is not split:
            raise SplitCustodyError("Parent does not belong to the requested split")
        active[i] = _live_episode(spec, tokenizer, max_turns, ablation_mode)
    results = [None] * len(active)
    replies = [None] * len(active)
    while active:
        states, messages = [], []
        for i, host in list(active.items()):
            try:
                state, request = host.send(replies[i])
            except StopIteration as done:
                results[i] = done.value
                del active[i]
                continue
            states.append(state)
            messages.append(request)
        if active:
            outputs = batch_driver(list(active), states, messages)
            for i, output in zip(active, outputs, strict=True):
                replies[i] = output
    return results


def _live_episode(spec, tokenizer, max_turns, ablation_mode):
    """Yield each public decision and return the sealed outcome and ordered trace."""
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
        generated = yield state, [dict(role="user", content=prompt)]
        if generated is None:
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
        if generated.retrieval_truncations is not None:
            entry["retrieval_truncations"] = generated.retrieval_truncations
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


def _parent_generator(model, profile, parent_id):
    import torch

    # Independent per-parent streams permit reordering, sharding and matched demand swaps.
    seed = hashlib.sha256(f"{profile.seed}/{parent_id}".encode()).digest()[:8]
    return torch.Generator(device=model.device).manual_seed(int.from_bytes(seed, "big"))


def _driver(arm, profile, model, parent_id, trained_arms, flat_memory_bank):
    if arm in PUBLIC_POLICIES:
        policy = PUBLIC_POLICIES[arm]()
        return lambda state, messages: policy.next_action(state)

    generator = _parent_generator(model, profile, parent_id)
    generate, _ = _neural_batch_driver(arm, profile, model, [generator], trained_arms, flat_memory_bank,
                                       batched=False)
    return lambda state, messages: generate([0], [state], [messages])[0]


def _generate_batch(model, requests, *, generators, **options):
    """Isolate oversized prompts. The bundle validates all prefixes before sampling."""
    try:
        return model.generate_batch(requests, generators=generators, **options)
    except TokenBudgetError:
        if len(requests) == 1:
            return [None]
        mid = len(requests) // 2
        return (_generate_batch(model, requests[:mid], generators=generators[:mid], **options)
                + _generate_batch(model, requests[mid:], generators=generators[mid:], **options))


def _neural_batch_driver(arm, profile, model, generators, trained_arms, flat_memory_bank, *,
                         sampled_turns=None, batched=True):
    """Share public prompts and wire parsing between evaluation and sampled RLOO turns."""
    closed = profile.protocol == "closed_menu_v2"
    baseline = BASELINES.get(arm)
    rivals = [RivalSession(arm, flat_memory_bank, protocol=profile.protocol)
              if arm in RIVAL_ARMS else None for _ in generators]
    options = dict(temperature=profile.temperature, greedy=profile.greedy,
                   max_new_tokens=profile.max_new_tokens, frozen=arm not in trained_arms,
                   allow_mem=arm == "flat_memory", allow_short_schema=arm in RIVAL_ARMS)
    if closed:
        options.update(protocol=profile.protocol, arm=arm)
        if profile.syntax_only:
            options["syntax_only"] = True
    # Older single-turn drivers have no return_logprobs keyword.
    if batched or hasattr(model, "generate_batch"):
        options["return_logprobs"] = sampled_turns is not None

    def generate(indices, states, messages):
        results = [None] * len(indices)
        pending, requests, streams = [], [], []
        for slot, i in enumerate(indices):
            state, request, rival = states[slot], messages[slot], rivals[i]
            dropped = None
            if rival:
                before = rival.retrieval_truncations
                try:
                    request = rival.messages(state, model.tokenizer)
                except TokenBudgetError:
                    continue
                if closed and arm == "flat_memory":
                    dropped = rival.retrieval_truncations - before
            elif closed:
                prompt = request[0]["content"]
                if arm == "base_cot":
                    prompt = strip_tree_parent_links(prompt)
                request = [dict(role="user", content=closed_menu_prompt(arm, prompt))]
            elif baseline:
                request = baseline.messages(request[0]["content"])
            pending.append((slot, i, dropped))
            requests.append(request)
            streams.append(generators[i])
        if not pending:
            return results
        if batched:
            outputs = _generate_batch(model, requests, generators=streams, **options)
        else:
            try:
                outputs = [model.generate(requests[0], generator=streams[0], **options)]
            except TokenBudgetError:
                return results
        for (slot, i, dropped), output in zip(pending, outputs, strict=True):
            if output is None:
                continue
            if sampled_turns is not None:
                sampled_turns[i].append(output)
            op = valid = None
            if rivals[i]:
                op, wire, valid = rivals[i].consume(states[slot], output.text)
            elif closed:
                _, wire, _ = parse_closed_menu_v2_output(arm, output.text)
            else:
                wire = baseline.wire(output.text) if baseline else output.text
            results[slot] = _Generation(output.prompt, output.text, wire, output.actor_ids,
                                        output.stop_reason, op, valid if arm == "flat_memory" else None,
                                        dropped)
        return results

    return generate, rivals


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
    demand_swap_strict: bool | None = None
    binding_demand_crossover: bool | None = None
    binding_demand_first_action_regret: Fraction | None = None


def _metrics(rows, *, protocol="legacy"):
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
    if protocol == "closed_menu_v2":
        strict = [r.demand_swap for r in rows if r.demand_swap_strict]
        binding = [r for r in rows if r.binding_demand_crossover is not None]
        regret = sum(r.binding_demand_first_action_regret for r in binding)
        metrics.update(
            demand_swap_strict_n=len(strict),
            demand_swap_strict_crossover=fmean(strict) if strict else None,
            binding_demand_crossover_n=len(binding),
            binding_demand_crossover=fmean(r.binding_demand_crossover for r in binding) if binding else None,
            binding_demand_mean_first_action_regret=float(regret / len(binding)) if binding else None)
    return metrics


def _swap_demand(spec):
    a, b = spec.obligations_spec
    swapped = (replace(a, weight=b.weight), replace(b, weight=a.weight))
    return replace(spec, obligations_spec=swapped)


def _demand_menu(state):
    total = sum(o.weight for o in state.obligations)
    clients = [((A, B)[o.query[1]], o.weight / total) for o in state.obligations]
    tests = {str(q.inputs[1]): ((A, B)[q.inputs[1]], q.price) for q in state.probes}
    return clients, tests, state.remaining_budget - _commit_cost(state)


def _demand_values(state):
    """Optimal value and first moves after reserving the common delivery bill."""
    clients, tests, funds = _demand_menu(state)
    if funds < 0:
        return Fraction(), ("stop",)
    best, choices = finite_bellman(clients, tests, 2, FAIR, lambda_c=state.lambda_c, remaining=funds)
    return best, tuple(int(k) if k != "stop" else k for k in choices)


_BINDING_VIEWS = ("binding_demand_original", "binding_demand_swapped")


def _binding_views(spec):
    original = replace(spec, budget=Fraction(1, 5))
    return original, _swap_demand(original)


def _binding_score(state, first_bit, outcome):
    """Score the first action under optimal continuation, independently of the realized bit."""
    best, choices = _demand_values(state)
    high = max(state.obligations, key=lambda o: o.weight).query[1]
    if choices != (high,):
        raise ValueError("Binding demand budget must have a unique high-first optimum")
    # Condition on both possible results of the purchased bit. The canonical
    # tariffs leave only the delivery bill after a single purchase.
    clients, tests, funds = _demand_menu(state)
    probe = tests.pop(str(first_bit), None)
    # Missing or invalid first probes forfeit the full public Bellman value.
    value = Fraction()
    if probe is not None and probe[1] <= funds:
        observations, cost = probe
        for result in (0, 1):
            posterior = tuple(Fraction(int(bit == result), 2) for bit in observations)
            continuation, _ = finite_bellman(clients, tests, 1, posterior, lambda_c=state.lambda_c,
                                             remaining=funds - cost)
            value += continuation / 2
        value -= state.lambda_c * cost
    success = (first_bit == high and outcome.state is EpisodeState.SEALED_COMMITTED
               and outcome.parse_ok and outcome.exec_ok and not outcome.budget_exhausted)
    return success, best - value


def _run_parent(spec, arm, profile, model, split, allow_locked_pilot, trained_arms, flat_memory_bank):
    return _run_parents([spec], arm, profile, model, split, allow_locked_pilot, trained_arms,
                        flat_memory_bank, 1)[0]


def _run_parents(specs, arm, profile, model, split, allow_locked_pilot, trained_arms,
                 flat_memory_bank, batch_size):
    # Run primary views together, then pack the auxiliary views into their own batches.
    # Every view starts a fresh session with its parent's original RNG stream.
    views = [(i, "primary", spec) for i, spec in enumerate(specs)]
    for i, spec in enumerate(specs):
        if spec.regime == "demand_twin":
            views.append((i, "demand_swap", _swap_demand(spec)))
            if profile.protocol == "closed_menu_v2":
                views.extend((i, name, view) for name, view in zip(_BINDING_VIEWS, _binding_views(spec)))
    results = [{} for _ in specs]
    options = dict(tokenizer=model.tokenizer if arm not in PUBLIC_POLICIES else None,
                   max_turns=profile.max_turns, split=split, allow_locked_pilot=allow_locked_pilot,
                   ablation_mode=arm if arm in ABLATION_ARMS else None)
    for start in range(0, len(views), batch_size):
        chunk = views[start:start + batch_size]
        parents = [view for _, _, view in chunk]
        if batch_size == 1:
            driver = _driver(_policy_arm(arm), profile, model, parents[0].parent_id,
                             trained_arms, flat_memory_bank)
            rows = [run_live_episode(parents[0], driver, **options)]
        else:
            generators = [_parent_generator(model, profile, p.parent_id) for p in parents]
            driver, _ = _neural_batch_driver(_policy_arm(arm), profile, model, generators,
                                             trained_arms, flat_memory_bank)
            rows = run_live_episodes(parents, driver, **options)
        for (i, name, _), row in zip(chunk, rows, strict=True):
            results[i][name] = row
    return [_parent_result(spec, arm, profile, rows) for spec, rows in zip(specs, results, strict=True)]


def _parent_result(spec, arm, profile, rows):
    def read(name):
        outcome, turns = rows[name]
        bits = [t["probe_bit"] for t in turns if "probe_bit" in t]
        trace = dict(turns=turns, outcome=_plain(outcome))
        # Prompt overflow stops the live loop before another turn can be recorded.
        if outcome.truncated and len(turns) < profile.max_turns:
            trace["prompt_overflow"] = True
        return outcome, trace, bits

    outcome, raw, bits = read("primary")
    raw.update(arm=arm, parent_id=spec.parent_id, split=spec.split.value,
               domain=spec.domain, regime=spec.regime,
               sentinel_bearing=any(o.untouched_sentinel for o in spec.obligations_spec))
    if spec.regime == "demand_twin":
        # Change only the two public weights. The second trace is diagnostic and
        # does not count as an independent parent or alter the mean utility.
        _, raw["demand_swap"], other = read("demand_swap")
        high = max(spec.obligations_spec, key=lambda o: o.weight).query[1]
        raw["demand_swap_crossover"] = bits[:1] == [high] and other[:1] == [1 - high]
        if profile.protocol == "closed_menu_v2":
            _, choices = _demand_values(make_episode(spec).public_state())
            raw["demand_swap_strict"] = choices == (high,)
            pair, scores = {}, []
            for name, view in zip(_BINDING_VIEWS, _binding_views(spec)):
                result, trace, _ = read(name)
                pair[name] = trace
                first = trace["turns"][0].get("probe_bit") if trace["turns"] else None
                scores.append(_binding_score(make_episode(view).public_state(), first, result))
            raw["binding_demand_pair"] = pair
            raw["binding_demand_crossover"] = all(success for success, _ in scores)
            raw["binding_demand_first_action_regret"] = str(sum(regret for _, regret in scores) / 2)
    if spec.regime == "xor_twin":
        # A lucky answer without the two complementary purchases is not evidence.
        raw["xor_complement_accuracy"] = set(bits) == {0, 1} and outcome.delivery_accuracy == 1
    return _result(outcome, raw), raw


def _result(outcome, raw):
    turns = raw["turns"]
    capped = sum(t.get("stop_reason") == "max_new_tokens" for t in turns)
    regret = raw.get("binding_demand_first_action_regret")
    return _Result(raw["domain"], raw["regime"], outcome, raw.get("demand_swap_crossover"),
                   raw.get("xor_complement_accuracy"), len(turns), capped,
                   raw.get("demand_swap_strict"), raw.get("binding_demand_crossover"),
                   Fraction(regret) if regret is not None else None)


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


def _prepare_evaluation(manifest, arms, *, profile, model, split, allow_locked_pilot,
                        trained_arms, adapter_path, flat_memory_bank, eval_batch_size=1):
    profile = profile or InferenceProfile()
    if type(eval_batch_size) is not int or eval_batch_size < 1:
        raise ValueError("Positive evaluation batch size required")
    _check_eval_split(split, allow_locked_pilot, protocol=profile.protocol)
    parents = dev_families(manifest) if split is Split.DEV else tuple(
        iter_split(manifest, split, allow_locked=allow_locked_pilot))
    if not parents:
        raise SplitCustodyError("Empty evaluation split")
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Expected distinct supported arms")
    if model is None and set(arms) - PUBLIC_POLICIES.keys():
        raise ValueError("Neural evaluation requires a loaded model")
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
                    profile=profile.metadata(), trained_arms=sorted(trained_arms), adapter_sha256=None)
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
        if stamp.get("protocol", "legacy") != profile.protocol:
            raise ValueError("Adapter protocol differs from the inference profile")
        if profile.protocol == "closed_menu_v2":
            metadata.update(training.training_provenance(stamp))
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

    def run(arm, indices):
        if eval_batch_size > 1 and arm not in PUBLIC_POLICIES:
            for start in range(0, len(indices), eval_batch_size):
                chunk = indices[start:start + eval_batch_size]
                rows = _run_parents([parents[i] for i in chunk], arm, profile, model, split,
                                    allow_locked_pilot, trained_arms, flat_memory_bank, eval_batch_size)
                for i, (row, raw) in zip(chunk, rows, strict=True):
                    yield i, row, raw
            return
        for i in indices:
            row, raw = _run_parent(parents[i], arm, profile, model, split, allow_locked_pilot,
                                   trained_arms, flat_memory_bank)
            yield i, row, raw

    return arms, metadata, parents, run


def _trace_line(raw):
    return json.dumps(raw, ensure_ascii=False, allow_nan=False) + "\n"


class _ArmMetrics:
    """Use the same primary outcomes and group reduction for writing and checking summaries."""

    def __init__(self, arm, protocol, *, recorded=None):
        self.arm = arm
        self.protocol = protocol
        self.results = []
        self.operations = dict.fromkeys((*MEMORY_OPS, "invalid"), 0)
        self.dropped = 0
        # Some legacy comparison inputs declare only a unique parent count.
        self.count_only = recorded is not None and not any(
            k.startswith(("mean_", "per_", "demand_swap", "binding_demand", "xor_complement"))
            or k.endswith("_rate") or k in ("mechanism_activations", "flat_memory_ops",
                                            "retrieval_truncations", "refused_schema_lifts", "stale_target_commits")
            for k in recorded)

    def add(self, raw, result=None):
        if self.count_only:
            return
        try:
            if result is None:
                result = _result(_shard_outcome(raw), raw)
            self.results.append(result)
            if self.arm == "flat_memory":
                for turn in raw["turns"]:
                    self.operations[turn["mem_op"] if turn["mem_op_valid"] else "invalid"] += 1
                    self.dropped += turn.get("retrieval_truncations", 0)
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Invalid trace for {self.arm} during summary reconciliation: {exc}") from exc

    def summary(self):
        summary = _metrics(self.results, protocol=self.protocol)
        if self.arm == "flat_memory":
            summary["flat_memory_ops"] = self.operations
            if self.protocol == "closed_menu_v2":
                summary["retrieval_truncations"] = self.dropped
        for field in ("domain", "regime"):
            groups = defaultdict(list)
            for result in self.results:
                groups[getattr(result, field)].append(result)
            summary["per_" + field] = {
                key: _metrics(rows, protocol=self.protocol) for key, rows in groups.items()}
        return summary

    def mismatches(self, recorded):
        """Compare every published aggregate, allowing archived runs without token-cap rates."""
        if self.count_only:
            return []
        try:
            expected = self.summary()
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Invalid trace aggregates for {self.arm}: {exc}") from exc
        if (self.protocol == "legacy" and "token_cap_turn_rate" not in recorded
                and "token_cap_episode_rate" not in recorded):
            expected.pop("token_cap_turn_rate")
            expected.pop("token_cap_episode_rate")
            for groups in ("per_domain", "per_regime"):
                for row in expected[groups].values():
                    row.pop("token_cap_turn_rate")
                    row.pop("token_cap_episode_rate")
        complete = "per_domain" in recorded or "per_regime" in recorded
        return [k for k, value in expected.items()
                if (complete and k not in recorded) or (k in recorded and recorded[k] != value)]


def _summarize_arm(arm, rows, stream, *, protocol="legacy"):
    metrics, paired = _ArmMetrics(arm, protocol), {}
    for row, raw in rows:
        metrics.add(raw, row)
        paired[raw["parent_id"]] = row.outcome
        stream.write(_trace_line(raw))
    return metrics.summary(), paired


def _check_output_track(header_path, metadata):
    if header_path.exists():
        previous = json.loads(header_path.read_text(encoding="utf-8"))
        if previous.get("profile", {}).get("syntax_only", False) != metadata["profile"].get("syntax_only", False):
            raise ValueError("Use separate output directories for raw and syntax-only evaluations")


def _write_evaluation(output_dir, arms, metadata, rows_for_arm, *, distributed=False):
    """Use the same ordered, streaming reduction for local, gathered and merged traces."""
    writer = not distributed or training.rank() == 0
    sync = training.sync_errors if distributed else nullcontext
    summaries, paired = {}, {}
    # Synchronize open, each arm, and publication failures before peers advance.
    with ExitStack() as files:
        with sync():
            if writer:
                path = Path(output_dir)
                _check_output_track(path / "eval_summary.json", metadata)
                tmp = files.enter_context(atomic_file(path / "raw_traces.jsonl"))
                stream = files.enter_context(tmp.open("w", encoding="utf-8"))
        for arm in arms:
            # Distributed row collection has its own synchronization and gather.
            rows = rows_for_arm(arm)
            with sync():
                if writer:
                    summaries[arm], paired[arm] = _summarize_arm(
                        arm, rows, stream, protocol=metadata["profile"].get("protocol", "legacy"))
        # Flush and atomically publish on success. ExitStack rolls back on error.
        with sync():
            files.close()
    report = None
    with sync():
        if writer:
            report = _report(arms, metadata, summaries, paired)
            write_json(path / "eval_summary.json", report)
    return report


def _report(arms, metadata, summaries, paired):
    if len(arms) == 1:
        return dict(metadata, arm=arms[0], **summaries[arms[0]])
    intervals = {f"{a} - {b}": list(paired_family_bootstrap_ci(paired[a], paired[b]))
                 for a, b in combinations(arms, 2)}
    return dict(metadata, arms=summaries, paired_family_bootstrap_ci=intervals)


def evaluate_arms(manifest, arms, *, output_dir, profile=None, model=None,
                  split=Split.DEV, allow_locked_pilot=False,
                  trained_arms: frozenset[str] | None = None,
                  adapter_path=None,
                  flat_memory_bank: FlatMemoryBank | None = None,
                  distributed_eval: bool = False, eval_batch_size: int = 1):
    """Run matched arms. In distributed mode only rank zero publishes and returns the report."""
    world = training.world_size() if distributed_eval else 1
    if world > 1 and any(other != trained_arms for other in training.gather(trained_arms)):
        raise ValueError("Caller-supplied trained_arms differ across ranks")
    with training.sync_errors() if world > 1 else nullcontext():
        arms, metadata, parents, run = _prepare_evaluation(
            manifest, arms, profile=profile, model=model, split=split, allow_locked_pilot=allow_locked_pilot,
            trained_arms=trained_arms, adapter_path=adapter_path, flat_memory_bank=flat_memory_bank,
            eval_batch_size=eval_batch_size)
        if world > 1:
            # CLI models are loaded locally, so also check the initial reference weights here.
            identity = json.dumps([arms, metadata, eval_batch_size, getattr(model, "reference_sha256", None)],
                                  sort_keys=True, allow_nan=False)
    if world == 1:
        def rows_for_arm(arm):
            return ((row, raw) for _, row, raw in run(arm, range(len(parents))))

        return _write_evaluation(output_dir, arms, metadata, rows_for_arm)

    import torch.distributed as dist

    if len(set(training.gather(identity))) != 1:
        raise ValueError("Evaluation arms, profile, manifest, split or model differ across ranks")
    rank = training.rank()

    def ordered_rows(shards):
        # The writer consumes this generator inside the per-arm error exchange.
        rows = sorted((item for shard in shards for item in shard), key=lambda item: item[0])
        if [i for i, _, _ in rows] != list(range(len(parents))):
            raise ValueError("Missing or duplicate distributed evaluation parent")
        for _, row, raw in rows:
            yield row, raw

    def gather_arm(arm):
        with training.sync_errors():
            local = list(run(arm, range(rank, len(parents), world)))
            shards = [None] * world if rank == 0 else None
        # gather_object decodes on the destination after peers finish the collective.
        error = None
        try:
            dist.gather_object(local, shards, dst=0)
        except BaseException as exc:
            error = exc
        with training.sync_errors():
            if error is not None:
                raise error
            if rank == 0:
                return ordered_rows(shards)

    return _write_evaluation(output_dir, arms, metadata, gather_arm, distributed=True)


def evaluate(manifest, arm="reference", *, output_dir, profile=None, model=None,
             split=Split.DEV, allow_locked_pilot=False,
             trained_arms: frozenset[str] | None = None,
             adapter_path=None,
             flat_memory_bank: FlatMemoryBank | None = None,
             distributed_eval: bool = False, eval_batch_size: int = 1):
    return evaluate_arms(manifest, (arm,), output_dir=output_dir, profile=profile, model=model,
                         split=split, allow_locked_pilot=allow_locked_pilot,
                         trained_arms=trained_arms, adapter_path=adapter_path,
                         flat_memory_bank=flat_memory_bank, distributed_eval=distributed_eval,
                         eval_batch_size=eval_batch_size)


def _write_shard(manifest, arms, output_dir, shard_index, num_shards, **options):
    arms, metadata, parents, run = _prepare_evaluation(manifest, arms, **options)
    path = Path(output_dir) / f"shard_{shard_index}_of_{num_shards}"
    _check_output_track(path.with_suffix(".json"), metadata)
    indices = range(shard_index, len(parents), num_shards)
    digest = hashlib.sha256()
    with atomic_file(path.with_suffix(".jsonl")) as tmp, tmp.open("wb") as stream:
        for arm in arms:
            for _, _, raw in run(arm, indices):
                line = _trace_line(raw).encode("utf-8")
                digest.update(line)
                stream.write(line)
    # Retain the actual manifest order, including for custom and non-DEV releases.
    header = dict(metadata, arms=list(arms), parent_ids=[p.parent_id for p in parents],
                  shard_index=shard_index, num_shards=num_shards, traces_sha256=digest.hexdigest())
    write_json(path.with_suffix(".json"), header)
    return header


def _shard_headers(paths):
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    for path in map(Path, paths):
        if path.is_dir():
            files = sorted(path.glob("shard_*_of_*.json"))
            if not files:
                raise ValueError(f"No evaluation shards in {path}")
            yield from files
        elif path.suffix in (".json", ".jsonl"):
            yield path.with_suffix(".json")
        else:
            raise ValueError(f"Expected a shard directory, JSON or JSONL file: {path}")


def _shard_outcome(raw):
    # _plain serializes exact quantities as strings. Rehydrate them before
    # computing coverage, subgroup means and paired bootstrap intervals.
    fields = raw["outcome"].copy()
    fields["state"] = EpisodeState(fields["state"])
    for key in ("net_utility", "delivery_accuracy", "total_cost"):
        fields[key] = Fraction(fields[key])
    for key in ("utilities", "violations"):
        fields[key] = FrozenMap({k: Fraction(v) for k, v in fields[key].items()})
    fields["mechanism_activations"] = FrozenMap(fields["mechanism_activations"])
    cls = _AblationOutcome if raw["arm"] in ABLATION_ARMS else EpisodeOutcome
    return cls(**fields)


def _read_shards(paths):
    shards = {}
    for path in _shard_headers(paths):
        header = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        index, count = header.pop("shard_index"), header["num_shards"]
        digest = header.pop("traces_sha256")
        if type(index) is not int or type(count) is not int or not 0 <= index < count:
            raise ValueError("Invalid evaluation shard index or count")
        if index in shards:
            raise ValueError(f"Duplicate evaluation shard {index}")
        # A dataclass export may spell out the raw default omitted by older writers.
        profile = header.get("profile")
        if isinstance(profile, dict) and profile.get("syntax_only") is False:
            del profile["syntax_only"]
        # Type-sensitive comparison matters for the per-parent seed string.
        identity = json.dumps(header, sort_keys=True, allow_nan=False)
        if not shards:
            metadata, expected = header, identity
        elif identity != expected:
            raise ValueError("Evaluation shard metadata mismatch")
        shards[index] = path.with_suffix(".jsonl"), digest
    if not shards or len(shards) != metadata.pop("num_shards"):
        raise ValueError("Missing evaluation shards")
    arms, parents = metadata.pop("arms"), metadata.pop("parent_ids")
    split = Split(metadata["split"])
    metadata["profile"]["protocol"] = _evaluation_protocol(metadata)
    if metadata["profile"]["protocol"] == "closed_menu_v2":
        _check_eval_split(split, False, protocol="closed_menu_v2")
    if (not arms or len(arms) != len(set(arms)) or not set(arms) <= set(ARMS)
            or not parents or len(parents) != len(set(parents))
            or split not in (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM)
            or any(_assignment(family_hash(p)) is not split for p in parents)):
        raise ValueError("Invalid evaluation shard arms, split or parent order")
    if (not metadata["manifest_digest"]
            or bool(metadata["adapter_sha256"]) != bool(metadata["trained_arms"])
            or ("flat_memory" in arms and not metadata["flat_memory_bank_sha256"])
            or InferenceProfile(**metadata["profile"]).metadata() != metadata["profile"]):
        raise ValueError("Incomplete evaluation shard metadata")
    return shards, arms, parents, metadata


def merge_eval_shards(shard_dirs_or_files, output_dir, *, manifest=None, expected_manifest_digest=None):
    """Interleave complete strided shard pairs in manifest order without loading a model."""
    try:
        shards, arms, parents, metadata = _read_shards(shard_dirs_or_files)
        split = metadata["split"]
        if isinstance(manifest, (str, os.PathLike)):
            if metadata["profile"]["protocol"] == "closed_menu_v2":
                training.check_unlocked_manifest(manifest)
            manifest = load_release_manifest(manifest)
        if expected_manifest_digest is not None and metadata["manifest_digest"] != expected_manifest_digest:
            raise ValueError("Evaluation shard manifest digest mismatch")
        if manifest is not None and (
                manifest.manifest_digest() != metadata["manifest_digest"] or
                parents != [p.parent_id for p in manifest.families if p.split.value == split]):
            raise ValueError("Evaluation shards differ from supplied manifest")
        with ExitStack() as files:
            streams = {i: files.enter_context(path.open("rb")) for i, (path, _) in shards.items()}
            digests = {i: hashlib.sha256() for i in shards}

            def rows_for_arm(arm):
                for i, parent in enumerate(parents):
                    index = i % len(shards)
                    line = streams[index].readline()
                    digests[index].update(line)
                    raw = json.loads(line, object_pairs_hook=_unique)
                    if (raw["arm"], raw["parent_id"], raw["split"]) != (arm, parent, split):
                        raise ValueError("Wrong or duplicate evaluation shard parent, arm or split")
                    yield _result(_shard_outcome(raw), raw), raw
                if arm == arms[-1]:
                    for index, stream in streams.items():
                        if stream.read(1) or digests[index].hexdigest() != shards[index][1]:
                            raise ValueError(f"Extra or corrupted traces in evaluation shard {index}")

            return _write_evaluation(output_dir, arms, metadata, rows_for_arm)
    except (FileNotFoundError, KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        raise ValueError(f"Missing or malformed evaluation shard: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path")
    parser.add_argument("--manifest-digest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--merge-shards", nargs="+", type=Path, metavar="PATH",
                        help="Merge shard directories or files without running inference")
    # An explicitly supplied default (including --greedy or --seed 0) still conflicts with merge.
    run = parser.add_argument_group("Evaluation", argument_default=argparse.SUPPRESS)
    run.add_argument("--distributed", action="store_true", help="Automatic under torchrun")
    run.add_argument("--shard-index", type=int, help="Zero-based manual shard index")
    run.add_argument("--num-shards", type=int, help="Total number of independent evaluation shards")
    run.add_argument("--arm", action="append", choices=ARMS, help="Repeat for paired evaluation")
    run.add_argument("--split", type=Split)
    run.add_argument("--allow-locked-pilot", action="store_true")
    run.add_argument("--model")
    run.add_argument("--adapter")
    run.add_argument("--flat-memory-bank", type=Path)
    run.add_argument("--expected-digests", type=Path, help="JSON file of pinned SHA-256 digests")
    run.add_argument("--precision", choices=("auto", "bf16", "fp16"))
    run.add_argument("--protocol", choices=PROTOCOLS)
    run.add_argument("--syntax-only-constraint", dest="syntax_only", action="store_true",
                     help="Apply fixed closed_menu_v2 syntax constraints to all neural arms. "
                          "Use a separate output directory from raw evaluation.")
    run.add_argument("--temperature", type=float)
    run.add_argument("--greedy", action=argparse.BooleanOptionalAction)
    run.add_argument("--seed", type=int)
    run.add_argument("--max-turns", type=int)
    run.add_argument("--max-new-tokens", type=int)
    training.add_performance_args(run, suppress_defaults=True)
    args = parser.parse_args(argv)
    torchrun = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if args.merge_shards:
        if torchrun and training.world_size() == 1:
            parser.error("--merge-shards cannot be used with torchrun")
        for key, value in vars(args).items():
            if key not in {"manifest_path", "manifest_digest", "output_dir", "merge_shards"}:
                flag = "no-greedy" if key == "greedy" and not value else key.replace("_", "-")
                if key == "syntax_only":
                    flag = "syntax-only-constraint"
                parser.error(f"--merge-shards cannot be used with --{flag}")
        with training.sync_errors():
            if training.rank() == 0:
                report = merge_eval_shards(args.merge_shards, args.output_dir, manifest=args.manifest_path,
                                           expected_manifest_digest=args.manifest_digest)
                print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
    else:
        if not args.manifest_path:
            parser.error("--manifest-path is required for evaluation")
        defaults = dict(distributed=False, shard_index=None, num_shards=None, arm=None, split=Split.DEV,
                        allow_locked_pilot=False, model=DEFAULT_MODEL, adapter=None, flat_memory_bank=None,
                        expected_digests=None, eval_batch_size=1, **asdict(InferenceProfile()))
        args = argparse.Namespace(**(defaults | vars(args)))
        if args.syntax_only and args.protocol != "closed_menu_v2":
            parser.error("--syntax-only-constraint requires --protocol closed_menu_v2")
        distributed = args.distributed or torchrun or training.world_size() > 1
        manual = args.shard_index is not None or args.num_shards is not None
        if manual and distributed:
            parser.error("Choose only one of torchrun and manual sharding")
        if manual and (args.shard_index is None or args.num_shards is None
                       or not 0 <= args.shard_index < args.num_shards):
            parser.error("Require 0 <= --shard-index < --num-shards")
        with training.distributed() if distributed else nullcontext():
            report = _run_cli(parser, args, distributed)
            with training.sync_errors():
                if report is not None:
                    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


def _run_cli(parser, args, distributed):
    parallel = distributed and training.world_size() > 1
    with training.sync_errors() if parallel else nullcontext():
        _check_eval_split(args.split, args.allow_locked_pilot, protocol=args.protocol)
        arms = args.arm or ["reference"]
        policies = {_policy_arm(a) for a in arms}
        if "hegel_o2o" in policies and not args.adapter:
            parser.error("hegel_o2o and its evaluation ablations require --adapter")
        trained_arms = _TRAINABLE.intersection(policies) if args.adapter else frozenset()
        if len(trained_arms) > 1:
            parser.error("A single --adapter cannot serve multiple trained arms")
        if parallel:
            training.ensure_manifest(args.manifest_path, protocol=args.protocol)

    local = training.local_eval_setup if parallel else nullcontext
    with local():
        manifest = load_manifest(args.manifest_path, args.manifest_digest, protocol=args.protocol)
        stamp = {}
        if trained_arms:
            stamp = adapter_metadata(args.adapter, arm=next(iter(trained_arms)),
                                     manifest_digest=manifest.manifest_digest())
            if stamp.get("protocol", "legacy") != args.protocol:
                raise ValueError("Adapter protocol differs from the inference profile")
        bank = None
        if "flat_memory" in arms:
            bank = _evaluation_bank(manifest, adapter=args.adapter, path=args.flat_memory_bank,
                                    expected_sha256=stamp["flat_memory_bank_sha256"] if trained_arms else None)
        profile = InferenceProfile(args.precision, args.temperature, args.greedy, args.seed,
                                   args.max_turns, args.max_new_tokens, args.protocol, syntax_only=args.syntax_only)
        neural = bool(set(arms) - PUBLIC_POLICIES.keys())
        expected = json.loads(args.expected_digests.read_text()) if neural and args.expected_digests else None
    with local():
        model = None
        if neural:
            from ._g1_model import load_model
            model = load_model(args.model, adapter=args.adapter, precision=args.precision,
                               expected_digests=expected, expected_stage=stamp.get("stage"),
                               flat_memory_bank_path=args.flat_memory_bank,
                               expected_manifest_digest=stamp.get("manifest_digest"))
    options = dict(profile=profile, model=model, split=args.split, allow_locked_pilot=args.allow_locked_pilot,
                   trained_arms=trained_arms, adapter_path=args.adapter, flat_memory_bank=bank,
                   eval_batch_size=args.eval_batch_size)
    if args.shard_index is not None:
        return _write_shard(manifest, arms, args.output_dir, args.shard_index, args.num_shards, **options)
    return evaluate_arms(manifest, arms, output_dir=args.output_dir, distributed_eval=distributed, **options)


if __name__ == "__main__":
    main()
