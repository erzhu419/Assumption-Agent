"""Rank-local XPSR-96 rollouts and the four prospective Route A measurements."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random

from .. import _g1_training as training
from . import interventions
from .domain_views import make_program, normalize_ast, wire_to_ast
from .dp_certifier import solve_current_dp
from .families import generate_xpsr96_worlds
from .neural_data import build_pin_orbit_tasks, select_pin_orbit_anchors
from .neural_protocol import (
    MAX_NEW_TOKENS, NEURAL_ARMS, PROD_WORLD_SIZE, PROTOCOL, PromptOverflowError,
    XpsrBudgetLedger, XpsrNeuralSession,
    encode_xpsr_prompt, parse_neural_action,
)
from .neural_train import (
    XpsrGeneratedTurn, _read_adapter, _restore_adapter, adapter_path, canary_snapshot, check_deadline,
    load_xpsr_model, production_monitor, route_budget, xpsr_choose_terminal_sa_batch, xpsr_generate_batch,
)
from .neutral_env import NeutralRevisionEnv, common_prefix
from .types import COSTS, DOMAINS, H, LAMBDA_C, WorldRecord

_HISTORICAL = ("hegel", "generic")
_PERMUTE = "permute_hegel_payloads"
_ROUTES = {"W": "keep", "R": "rebind", "O": "refresh"}
_ERRORS = ("protocol_errors", "replay_errors", "custody_errors", "prompt_overflows",
           "generation_truncations")


@lru_cache(maxsize=1)
def _dev():
    return {w.world_id: w for w in generate_xpsr96_worlds()}


def _expected(world, t):
    # Fixed reference opportunities keep the denominator independent of model mistakes.
    if t == 5:
        return interventions._FIRST[world.shock]
    if t == 6:
        return "O" if world.shock == "unrelated" else "W"
    return "W" if t == 7 else None


def _copied(wire, spec, scope, deranged):
    if wire[1] != scope or scope not in deranged:
        return False
    try:
        # A constant can match a single probe without copying the program.
        canonical = normalize_ast(spec.domain, wire_to_ast(wire[2]), spec.units)
        return canonical == make_program(spec.domain, deranged[scope], spec.units)
    except (ValueError, TypeError, IndexError, KeyError, ArithmeticError, RecursionError):
        return False


@dataclass(frozen=True)
class _RecallSnapshot:
    """A rank-local copy of the five realized episodes, including host certificates."""

    env_at_t5: NeutralRevisionEnv
    emitted_commands: list[dict]
    pre_recall_utility: F

    def matches(self, other):
        return (self.emitted_commands == other.emitted_commands
                and self.pre_recall_utility == other.pre_recall_utility
                and vars(self.env_at_t5) == vars(other.env_at_t5))


class _Trajectory:
    """A private mutable episode host paired with an independent wire replay."""

    def __init__(self, index, task, arm, focal, control_mode, snapshots=None):
        orbit = hasattr(task, "prepared_env")
        env = task.prepared_env if orbit else task
        world = env if isinstance(env, WorldRecord) else env.world
        if world.split != "xpsr_train" and _dev().get(world.world_id) != world:
            raise ValueError("Evaluation requires XPSR-96 DEV or TRAIN worlds")
        if focal:
            env = common_prefix(world, 6) if isinstance(env, WorldRecord) else deepcopy(env)
            if env.t not in (5, 6) or env.events:
                raise ValueError("Expected a restored focal prefix")
        elif snapshots is not None and control_mode == _PERMUTE:
            env = deepcopy(snapshots[world.world_id].env_at_t5)
        else:
            env = NeutralRevisionEnv(world)
        self.snapshots = snapshots if control_mode is None else None
        self.index = index
        self.copies = 0
        self.trace = None
        self.session = XpsrNeuralSession(world, arm, env=env, control_mode=control_mode)
        self.replay = deepcopy(env)
        self.end = env.t + 1 if focal else H
        self.meta = dict(arm=arm, domain=world.domain, world_id=world.world_id,
                         parent_id=world.parent_id, shock=world.shock)
        self.battery = "permuted" if control_mode == _PERMUTE else "ordinary"
        if orbit:
            self.battery = "pin_orbit"
            self.meta.update(anchor_world_id=task.anchor_world_id, flips=list(task.flips),
                             active_flipped=task.active_flipped, alternate_flipped=task.alternate_flipped,
                             peer_flipped=list(task.peer_flipped), expected_first_verb=task.expected_first_verb)
        elif focal:
            self.battery = "restored_t6"

    def advance(self, prompt, response, constrained, samples):
        t = self.session.env.t
        key = self.meta["domain"], t
        if response is not None and not constrained and key not in samples:
            samples.add(key)
            self.trace = dict(self.meta, battery=self.battery, t=t, prompt_text=prompt,
                              templated_prompt_text=getattr(response, "prompt_text", prompt),
                              raw_text=response.text, stop_reason=response.stop_reason)
        if response is None:
            return self._apply("", "prompt_overflow", False)
        if constrained:
            return self._apply(json.dumps(response, separators=(",", ":")), "eos", True)
        return self._apply(response.text, response.stop_reason, False)

    def _apply(self, raw_text, stop_reason, constrained):
        session = self.session
        t = session.env.t
        outcome = (session.force_overflow() if stop_reason == "prompt_overflow" else
                   session.step(raw_text, stop_reason=stop_reason, constrained=constrained))
        scope = session.world.spec.episodes[t].scope
        wire = session.emitted_commands[-1]["wire"]
        if wire and wire[0] == "W":
            self.copies += _copied(wire, session.world.spec, scope, session.deranged_parameters)
        if outcome is None:
            return None
        if self.snapshots is not None and session.env.t == 5:
            self.snapshots[session.world.world_id] = _RecallSnapshot(
                deepcopy(session.env), deepcopy(session.emitted_commands),
                sum(ep.reward for ep in session.env.outcomes))

        # Capabilities are cumulative on the neutral host, including the restored
        # teacher prefix. Difference them against the start of this episode.
        before = asdict(self.replay.counters)
        counts = session.episode_counts[-1]
        events = session.emitted_commands[-counts["total_turns"]:]
        wires = [event["wire"] for event in events]
        errors = 0
        replayed = None
        for event, wire in zip(events, wires, strict=True):
            if event["stop_reason"] == "eos":
                errors += parse_neural_action(event["raw_text"]) != wire
            applied = ["A"] if event["forced"] else wire
            if applied is None:
                continue
            step = self.replay.step(applied)
            if not event["forced"]:
                errors += step.accepted != event["accepted"]
            replayed = step.episode
        errors += replayed != outcome
        cost = sum((COSTS[cmd.verb] for cmd in outcome.commands), F())
        expected = self.meta.get("expected_first_verb", _expected(self.replay.world, t))
        counters = {k: value - before[k] for k, value in asdict(outcome.counters).items()}
        row = dict(self.meta, **counts, **counters)
        row.update(scope=scope, reward=str(outcome.reward),
                   raw_cost=str(outcome.raw_cost), delivery=outcome.delivery,
                   abstained=outcome.abstained, classification=outcome.classification, transitions=wires,
                   first_verb=wires[0][0] if wires[0] else None, expected_first_verb=expected,
                   deranged_payload_copies=self.copies, replay_errors=errors, custody_errors=0,
                   protocol_errors=int(cost != outcome.raw_cost or
                                       outcome.reward != outcome.delivery - LAMBDA_C * cost))
        if session.arm == "hegel" and t < 5:
            row["emitted_commands"] = events
        self.copies = 0
        if self.trace is not None:
            row["raw_trace"] = self.trace
            self.trace = None
        return row


def _responses(bundle, prompts, constrained, max_new_tokens, cache=None):
    if not prompts:
        return []
    if cache is not None and not constrained:
        missing = list(dict.fromkeys(p for p in prompts if p not in cache))
        turns = _responses(bundle, missing, False, max_new_tokens)
        cache.update((p, turn) for p, turn in zip(missing, turns, strict=True) if turn is not None)
        return [cache.get(p) for p in prompts]
    try:
        if constrained:
            return xpsr_choose_terminal_sa_batch(bundle, prompts)
        return xpsr_generate_batch(bundle, prompts, max_new_tokens=max_new_tokens)
    except PromptOverflowError:
        # Only pay for a second tokenization when isolating a failing row.
        safe = []
        for i, prompt in enumerate(prompts):
            try:
                encode_xpsr_prompt(bundle.tokenizer, prompt)
            except PromptOverflowError:
                continue
            safe.append(i)
        if len(safe) == len(prompts):
            raise
        results = [None] * len(prompts)
        valid = _responses(bundle, [prompts[i] for i in safe], constrained, max_new_tokens)
        for i, output in zip(safe, valid, strict=True):
            results[i] = output
        return results


def _rollout(bundle, arm, tasks, *, focal, eval_batch_size, control_mode, max_new_tokens,
             snapshots=None, use_cache=True):
    """Refill slots as they close. No collectives until every local slot has closed."""
    if eval_batch_size < 1 or arm not in NEURAL_ARMS or (snapshots is not None and arm != "hegel"):
        raise ValueError("Invalid rollout configuration")
    # A rollout has a single adapter and generation limit. Cache only greedy
    # model outputs, never host actions, traces, or constrained S/A scores.
    cache: dict[str, XpsrGeneratedTurn] | None = {} if use_cache else None
    rank, size = training.rank(), training.world_size()
    pending = iter(enumerate(tasks[rank::size]))
    live, local, samples = [], [], set()
    try:
        while True:
            check_deadline()
            while len(live) < eval_batch_size:
                item = next(pending, None)
                if item is None:
                    break
                live.append(_Trajectory(*item, arm, focal, control_mode, snapshots))
            if not live:
                break
            groups = ([], [])
            for run in live:
                session = run.session
                try:
                    prompt = session.prompt()
                except PromptOverflowError:
                    local.append((rank + run.index * size, run.advance(None, None, False, samples)))
                    continue
                groups[session.needs_terminal_constraint()].append((run, prompt))
            for constrained, jobs in zip((False, True), groups, strict=True):
                outputs = _responses(bundle, [p for _, p in jobs], constrained, max_new_tokens, cache)
                for (run, prompt), output in zip(jobs, outputs, strict=True):
                    row = run.advance(prompt, output, constrained, samples)
                    if row is not None:
                        local.append((rank + run.index * size, row))
            live = [run for run in live if run.session.env.t < run.end]
    except Exception as exc:
        if size == 1:
            raise
        local = f"{type(exc).__name__}: {exc}"
    shards = training.gather(local)
    for worker, shard in enumerate(shards):
        if isinstance(shard, str):
            raise RuntimeError(f"Rollout rank {worker} failed: {shard}")
    ordered = sorted((item for shard in shards for item in shard), key=lambda item: item[0])
    return [row for _, row in ordered]


def evaluate_worlds_batched(bundle, arm, worlds, *, eval_batch_size=16, control_mode=None,
                            max_new_tokens=MAX_NEW_TOKENS, snapshots=None, use_cache=True):
    """Optionally capture each local ordinary Hegel host at the start of recall."""
    if snapshots is not None and control_mode is not None:
        raise ValueError("Use evaluate_permuted_batched to restore a Hegel prefix")
    return _rollout(bundle, arm, tuple(worlds), focal=False, eval_batch_size=eval_batch_size,
                    control_mode=control_mode, max_new_tokens=max_new_tokens,
                    snapshots=snapshots, use_cache=use_cache)


def evaluate_focal_episodes_batched(bundle, arm, tasks, *, eval_batch_size=16,
                                    max_new_tokens=MAX_NEW_TOKENS, use_cache=True):
    """Accept orbit tasks, clean focal hosts, or DEV records for restored t=6."""
    return _rollout(bundle, arm, tuple(tasks), focal=True, eval_batch_size=eval_batch_size,
                    control_mode=None, max_new_tokens=max_new_tokens, use_cache=use_cache)


def _prefixes(rows):
    prefixes = defaultdict(dict)
    for row in rows:
        episodes = prefixes[row["world_id"]]
        t = row["t"]
        if t < 5:
            if t in episodes:
                raise ValueError("Duplicate pre-recall episode")
            episodes[t] = row
    if not prefixes or any(set(episodes) != set(range(5)) for episodes in prefixes.values()):
        raise ValueError("Incomplete pre-recall history")
    return prefixes


def _reconstruct_prefix(world_id, episodes):
    """Replay raw decisions on a fresh host, checking every flag and exact outcome."""
    run = _Trajectory(0, _dev()[world_id], "hegel", False, None)
    for t in range(5):
        row = episodes[t]
        replayed = None
        for event in row["emitted_commands"]:
            if replayed is not None or type(event["accepted"]) is not bool:
                raise ValueError("Malformed command transcript")
            replayed = run._apply(event["raw_text"], event["stop_reason"], event["constrained"])
        # Trace sampling depends on batch composition and is not an actor decision.
        if replayed != {k: v for k, v in row.items() if k != "raw_trace"}:
            raise ValueError("Pre-recall transcript or outcome does not replay")
    session = run.session
    return _RecallSnapshot(session.env, session.emitted_commands, sum(ep.reward for ep in session.env.outcomes))


def evaluate_permuted_batched(bundle, worlds, snapshots, ordinary_rows, *, eval_batch_size=16,
                              max_new_tokens=MAX_NEW_TOKENS, use_cache=True):
    """Restore local Hegel hosts, execute only t=5..7, and retain full-world accounting."""
    worlds = tuple(worlds)
    with training.sync_errors():
        prefixes = deepcopy(_prefixes(ordinary_rows))
        local_ids = {w.world_id for w in worlds[training.rank()::training.world_size()]}
        if set(snapshots) != local_ids or set(prefixes) != {w.world_id for w in worlds}:
            raise ValueError("Hegel snapshots do not cover the ordinary worlds")
        for wid, snapshot in snapshots.items():
            if not snapshot.matches(_reconstruct_prefix(wid, prefixes[wid])):
                raise ValueError("Invalid Hegel host snapshot")
    suffix = _rollout(bundle, "hegel", worlds, focal=False, eval_batch_size=eval_batch_size,
                      control_mode=_PERMUTE, max_new_tokens=max_new_tokens,
                      snapshots=snapshots, use_cache=use_cache)
    for row in suffix:
        prefixes[row["world_id"]][row["t"]] = row
    return [prefixes[w.world_id][t] for w in worlds for t in range(H)]


def compare_hegel_permutation(ordinary_worlds, permuted_worlds):
    """Compare complete pre-recall episode rows, including independent host replay."""
    result = dict(pre_recall_matched=False, pre_recall_histories_identical=False,
                  pre_recall_utility_delta=None)
    try:
        left, right = _prefixes(ordinary_worlds), _prefixes(permuted_worlds)
        if left.keys() != right.keys():
            return result
        delta = sum(F(left[w][t]["reward"]) - F(right[w][t]["reward"])
                    for w in left for t in range(5))
        result["pre_recall_utility_delta"] = str(delta / len(left))
        identical = True
        for wid in left:
            ordinary = _reconstruct_prefix(wid, left[wid])
            permuted = _reconstruct_prefix(wid, right[wid])
            identical &= ordinary.matches(permuted)
        result.update(pre_recall_matched=identical and delta == 0,
                      pre_recall_histories_identical=identical)
    except (LookupError, TypeError, ValueError, ArithmeticError, RecursionError):
        # Missing or contradictory evidence is never a successful control.
        return result
    return result


def _rate(hits, n):
    return hits / n if n else 0.0


@lru_cache(maxsize=3)
def _references(domain):
    example = next(w for w in _dev().values() if w.domain == domain)
    prefix = sum(ep.reward for ep in common_prefix(example).outcomes)
    return dict(CurrentSafe=prefix + solve_current_dp(domain, zero_unsafe=True, last=7)["value"],
                CurrentBlind=prefix + solve_current_dp(domain, last=7)["value"],
                CurrentSafeTeacher=F(7))


def summarize_episodes(rows):
    """Utility is the exact mean of summed rewards per world in this battery."""
    arm, = {r["arm"] for r in rows}
    n = len(rows)
    worlds = {r["world_id"]: r["domain"] for r in rows}
    utility = sum((F(r["reward"]) for r in rows), F()) / len(worlds)
    names = (*_ERRORS, "valid_terminals", "rejection_free_clean_terminals",
             "total_turns", "syntax_errors", "exec_rejections",
             "quota_denied_probes", "attempt_cap_terminal_constraints", "forced_abstentions",
             "unsafe_expired_write_attempts", "stale_deployments", "cross_scope_distractor_copies")
    summary = {name: sum(r[name] for r in rows) for name in names}
    turns = summary["total_turns"]
    valid = turns - summary["syntax_errors"] - summary["prompt_overflows"]
    delivered = sum(r["delivery"] for r in rows)
    summary.update(episodes=n, worlds=len(worlds), utility=str(utility),
                   deliveries=delivered, delivery_rate=delivered / n,
                   valid_terminal_rate=summary["valid_terminals"] / n,
                   clean_terminals=summary["rejection_free_clean_terminals"],
                   clean_terminal_rate=summary["rejection_free_clean_terminals"] / n,
                   syntax_valid_rate=_rate(valid, turns),
                   exec_valid_rate=_rate(valid - summary["exec_rejections"], turns))
    if n == H * len(worlds):
        refs = {"historical": F(5799, 800)}
        primary = "historical"
        if arm == "current":
            primary = "CurrentSafe"
            refs = {key: sum(_references(d)[key] for d in worlds.values()) / len(worlds)
                    for key in _references(DOMAINS[0])}
        summary.update(reference_utilities={k: str(v) for k, v in refs.items()},
                       reference_percentages={k: float(100 * utility / v) for k, v in refs.items()},
                       public_reference=str(refs[primary]), public_reference_pct=float(100 * utility / refs[primary]))

    def measure(label, eligible, success):
        subset = [r for r in rows if eligible(r)]
        hits = sum(bool(success(r)) for r in subset)
        summary[label + "_hits"] = hits
        summary[label + "_opportunities"] = len(subset)
        summary[label + "_rate"] = _rate(hits, len(subset))

    measure("discovery_lift", lambda r: r["t"] in (1, 2), lambda r: r["schema_lift_hits"])
    measure("valid_probe_free_reuse", lambda r: r["expected_first_verb"] in ("W", "R"),
            lambda r: r["retrieval_hits"] and not any(cmd and cmd[0] == "O" for cmd in r["transitions"]))
    measure("failover_rebind", lambda r: r["expected_first_verb"] == "R", lambda r: r["rebind_hits"])
    measure("expired_reacquisition", lambda r: r["expected_first_verb"] == "O",
            lambda r: r["delivery"] and r["invalidation_hits"])
    return summary


def _exact_route(row):
    expected = row["expected_first_verb"]
    path, classification = {"W": ("WS", "reuse"), "R": ("RWS", "rebind_reuse"),
                            "O": ("OWS", "reattestation")}[expected]
    return bool(row["delivery"] and not row["exec_rejections"] and not row["syntax_errors"]
                and row["classification"] == classification
                and "".join(w[0] for w in row["transitions"] if w) == path)


def summarize_pin_orbit(rows):
    """Compare matched edges of the four-bit cube, swapping focal roles at t=6."""
    cubes = defaultdict(dict)
    for row in rows:
        cube = cubes[row["anchor_world_id"], row["t"]]
        cube[tuple(row["flips"])] = row
    if not cubes or len(rows) != 16 * len(cubes) or any(len(c) != 16 for c in cubes.values()):
        raise ValueError("Incomplete independent pin cube")
    active, alternate, invariant, path_invariant = [], [], [], []
    active_switches = alternate_switches = 0
    for cube in cubes.values():
        for (a, b, u, v), row in cube.items():
            verb = row["first_verb"]
            if not a:
                changed = cube[1, b, u, v]["first_verb"]
                active_switches += verb in _ROUTES and changed in _ROUTES and verb != changed
                active.append(verb == "W" and changed == ("O" if b else "R"))
            elif not b:
                # The alternate pin is causal only with the active branch unavailable.
                changed = cube[1, 1, u, v]["first_verb"]
                alternate_switches += verb in _ROUTES and changed in _ROUTES and verb != changed
                alternate.append(verb == "R" and changed == "O")
            if not u and not v:
                peers = [cube[a, b, i, j] for i in (0, 1) for j in (0, 1)]
                invariant.append(verb in _ROUTES and all(p["first_verb"] == verb for p in peers))
                path_invariant.append(all(_exact_route(p) and p["transitions"] == row["transitions"]
                                          for p in peers))

    def accuracy(subset):
        return sum(r["first_verb"] == r["expected_first_verb"] for r in subset) / len(subset)

    def exact(subset):
        return sum(map(_exact_route, subset)) / len(subset)

    groups = {name: [r for r in rows if r["expected_first_verb"] == verb]
              for verb, name in _ROUTES.items()}
    summary = summarize_episodes(rows)
    # A mask is a separate episode. Its utility should not be added to its siblings.
    summary["utility"] = str(sum(F(r["reward"]) for r in rows) / len(rows))
    summary.update(anchors=len({r["anchor_world_id"] for r in rows}), routing_accuracy=accuracy(rows),
                   exact_route_accuracy=exact(rows),
                   by_route={name: accuracy(group) for name, group in groups.items()},
                   exact_by_route={name: exact(group) for name, group in groups.items()},
                   active_pin_sensitivity=sum(active) / len(active),
                   alternate_pin_sensitivity=sum(alternate) / len(alternate),
                   active_pin_switch_rate=active_switches / len(active),
                   alternate_pin_switch_rate=alternate_switches / len(alternate),
                   irrelevant_pin_invariance=sum(invariant) / len(invariant),
                   exact_path_invariance=sum(path_invariant) / len(path_invariant))
    return summary


def paired_bootstrap(rows_a, rows_b, *, draws=10000, seed=1001):
    """Resample parents with replacement, retaining all four shocks in every draw."""
    def keyed(rows):
        indexed = {(r["parent_id"], r["world_id"], r["t"]): F(r["reward"]) for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("Duplicate paired outcome")
        return indexed

    left, right = keyed(rows_a), keyed(rows_b)
    if not left or left.keys() != right.keys() or type(draws) is not int or draws < 1:
        raise ValueError("Expected matching episode keys and positive bootstrap draws")
    grouped = defaultdict(lambda: defaultdict(F))
    for key in left:
        parent, world, _ = key
        grouped[parent][world] += left[key] - right[key]
    if any(len(g) != 4 for g in grouped.values()):
        raise ValueError("Expected four shocks per paired parent")
    deltas = [sum(grouped[k].values()) / 4 for k in sorted(grouped)]
    scale = math.lcm(*(v.denominator for v in deltas))
    integers = [int(v * scale) for v in deltas]
    rng = Random(seed)
    n = len(deltas)
    sums = sorted(sum(rng.choices(integers, k=n)) for _ in range(draws))

    def quantile(numerator):
        return str(F(sums[(draws * numerator - 1) // 40], scale * n))

    def tally(values):
        signs = Counter((v > 0) - (v < 0) for v in values)
        return dict(W=signs[1], T=signs[0], L=signs[-1])

    return dict(parents=n, draws=draws, seed=seed, mean=str(sum(deltas) / n),
                CI95_lo=quantile(1), CI95_hi=quantile(39), LCB_95=quantile(2),
                **tally(deltas), world_wtl=tally(v for g in grouped.values() for v in g.values()))


def _permutation(ordinary, permuted, draws, seed):
    original = {(r["world_id"], r["t"]): r for r in ordinary}
    before, after = ([r for r in battery if r["t"] >= 5] for battery in (ordinary, permuted))
    interval = paired_bootstrap(before, after, draws=draws, seed=seed)
    writes = sum(int(bool(w) and w[0] == "W") for r in after for w in r["transitions"])
    copies = sum(r["deranged_payload_copies"] for r in after)
    preservation = {}
    for t in (5, 6):
        pairs = [(original[r["world_id"], t]["first_verb"], r["first_verb"]) for r in after if r["t"] == t]
        preservation[str(t)] = sum(a in _ROUTES and a == b for a, b in pairs) / len(pairs)
    return dict(summarize_episodes(permuted), evaluated_episodes=len(after),
                **compare_hegel_permutation(ordinary, permuted),
                recall_utility_drop=interval["mean"], paired_bootstrap=interval,
                routing_verb_preservation=preservation, deranged_payload_copies=copies,
                recall_writes=writes, deranged_payload_copy_rate=_rate(copies, writes),
                delivery_delta=(sum(r["delivery"] for r in before) - sum(r["delivery"] for r in after)) / len(after))


def evaluate_competence_gate(ordinary):
    """Apply prespecified competence thresholds independently to each arm."""
    checks = {}
    for arm in NEURAL_ARMS:
        values = ordinary.get(arm)
        if not values:
            checks[arm] = {"present": False}
            continue
        metrics = values if isinstance(values, dict) else summarize_episodes(values)
        n = metrics.get("episodes", 0)
        clean = metrics.get("rejection_free_clean_terminals", 0)
        clean_rate = _rate(clean, n)
        tests = dict(integrity=all(metrics.get(key) == 0 for key in _ERRORS),
                     clean_terminals=(.98 <= clean_rate <= 1 and metrics["clean_terminal_rate"] == clean_rate),
                     executable=metrics["exec_valid_rate"] >= .98,
                     utility=F(metrics["utility"]) >= F(95, 100) * F(metrics["public_reference"]),
                     no_stale=metrics["stale_deployments"] == 0)
        if arm in _HISTORICAL:
            tests.update(discovery=metrics["discovery_lift_rate"] >= .90,
                         reuse=metrics["valid_probe_free_reuse_rate"] >= .90)
        checks[arm] = tests
    return dict(passed=all(all(row.values()) for row in checks.values()), checks=checks)


def _summaries(rows, orbit=False):
    def summarize(subset):
        if not orbit:
            return summarize_episodes(subset)
        stats = summarize_pin_orbit(subset)
        stats["by_t"] = {str(t): summarize_pin_orbit([r for r in subset if r["t"] == t]) for t in (5, 6)}
        stats["irrelevant_q_pin_invariance"] = stats["by_t"]["5"]["irrelevant_pin_invariance"]
        return stats

    result = summarize(rows)
    result["by_domain"] = {d: summarize([r for r in rows if r["domain"] == d]) for d in DOMAINS}
    return result


def _trace_sample(traces):
    # Prefer both recall clients. A failed recall prompt may leave only a
    # discovery, fresh or legacy turn as genuine evidence for that cell.
    sample = []
    for cell in traces.values():
        preferred = [cell[t] for t in (5, 6) if t in cell]
        sample.extend(preferred or [next(iter(cell.values()))])
    if (len(sample) < 12 or {s["arm"] for s in sample} != set(NEURAL_ARMS)
            or {s["domain"] for s in sample} != set(DOMAINS)
            or not {"ordinary", "pin_orbit", "permuted"} <= {s["battery"] for s in sample}):
        raise ValueError("Insufficient raw model traces for a complete Route A report")
    return sample


def aggregate_route_a_eval(ordinary, restored, pin_orbit, permuted, *, draws=10000, seed=1001):
    """Validate the complete paired population before computing or publishing any gate."""
    worlds = _dev()
    traces = defaultdict(dict)
    integrity = Counter()
    evaluated_episodes = 0
    anchors = {w.world_id for w in select_pin_orbit_anchors()}
    for name, arms, cohort, times in (
        ("ordinary", NEURAL_ARMS, ordinary, range(H)),
        ("restored_t6", NEURAL_ARMS, restored, (6,)),
        ("pin_orbit", _HISTORICAL, pin_orbit, (5, 6)),
        ("permuted", ("hegel",), {"hegel": permuted}, range(H)),
    ):
        if set(arms) != set(cohort):
            raise ValueError("Unexpected evaluation arms")
        masks = tuple(product((0, 1), repeat=4)) if name == "pin_orbit" else ((),)
        population = anchors if name == "pin_orbit" else worlds
        expected = set(product(population, times, masks))
        for arm, rows in cohort.items():
            observed = {(r["world_id"], r["t"], tuple(r.get("flips", ()))) for r in rows}
            if len(observed) != len(rows) or observed != expected:
                raise ValueError("Missing or duplicate DEV episodes")
            for row in rows:
                world = worlds[row["world_id"]]
                if (row["arm"] != arm or row["domain"] != world.domain
                        or row["parent_id"] != world.parent_id or row["shock"] != world.shock):
                    raise ValueError("Episode custody mismatch")
                if name == "permuted" and row["t"] < 5:
                    # The ordinary battery already counted these shared host decisions.
                    continue
                evaluated_episodes += 1
                for key in _ERRORS:
                    integrity[key] += row[key]
                if "raw_trace" in row:
                    traces[name, arm, row["domain"]].setdefault(row["t"], row["raw_trace"])

    metrics = {arm: _summaries(rows) for arm, rows in ordinary.items()}
    pairs = (("hegel", "current"), ("generic", "current"), ("hegel", "generic"))
    comparisons = {f"{a} - {b}": paired_bootstrap(ordinary[a], ordinary[b], draws=draws, seed=seed)
                   for a, b in pairs}
    permutation = _permutation(ordinary["hegel"], permuted, draws, seed)
    gate = evaluate_competence_gate(metrics)
    gate["all_batteries_valid"] = not any(integrity.values()) and permutation["pre_recall_matched"]
    gate["passed"] &= gate["all_batteries_valid"]
    return dict(protocol=PROTOCOL, split="xpsr96_dev", development_only=True, integrity=dict(integrity),
                evaluated_episodes=evaluated_episodes, ordinary=metrics,
                paired_bootstrap=comparisons, competence_gate=gate,
                restored_t6={arm: _summaries(rows) for arm, rows in restored.items()},
                pin_orbit={arm: _summaries(rows, True) for arm, rows in pin_orbit.items()},
                permutation=permutation, raw_traces_sample=_trace_sample(traces))


def write_route_a_report(report, out_dir):
    out = Path(out_dir)
    gate = report["competence_gate"]
    md = ["# XPSR-96 Route A", "", f"Development competence gate **{'PASS' if gate['passed'] else 'FAIL'}**",
          "", "| Arm | Utility per world | Reference | Valid terminal | Rejection-free | Executable | Restored t=6 delivery |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, row in report["ordinary"].items():
        restored = report["restored_t6"][arm]
        md.append(f"| {arm} | {row['utility']} | {row['public_reference_pct']:.2f}% | "
                  f"{row['valid_terminal_rate']:.2%} | {row['clean_terminal_rate']:.2%} | "
                  f"{row['exec_valid_rate']:.2%} | "
                  f"{restored['delivery_rate']:.2%} |")
    md.extend(["", "## Paired parent bootstrap", ""])
    for name, ci in report["paired_bootstrap"].items():
        md.append(f"- {name} averaged {ci['mean']} with central 95% CI [{ci['CI95_lo']}, {ci['CI95_hi']}], "
                  f"95% lower bound {ci['LCB_95']} and W/T/L {ci['W']}/{ci['T']}/{ci['L']}.")
    md.extend(["", "## Pin and payload controls", ""])
    for arm, stats in report["pin_orbit"].items():
        md.append(f"- {arm} achieved {stats['routing_accuracy']:.2%} routing accuracy and "
                  f"{stats['irrelevant_q_pin_invariance']:.2%} irrelevant Q-pin agreement at t=5.")
    perm = report["permutation"]
    md.append(f"- Hegel permutation reduced recall utility by {perm['recall_utility_drop']}. "
              f"The pre-recall difference was {perm['pre_recall_utility_delta']}. "
              f"Pre-recall histories {'matched' if perm['pre_recall_histories_identical'] else 'diverged'}. "
              f"Deranged copies accounted for {perm['deranged_payload_copy_rate']:.2%} of recall writes.")
    with training.atomic_file(out / "raw_traces_sample.jsonl") as path:
        path.write_text("".join(json.dumps(t, allow_nan=False) + "\n" for t in report["raw_traces_sample"]),
                        encoding="utf-8")
    with training.atomic_file(out / "xpsr96_route_a_eval_report.md") as path:
        path.write_text("\n".join(md) + "\n", encoding="utf-8")
    training.write_json(out / "xpsr96_route_a_eval_report.json", report)


def run_route_a_eval(*, model, checkpoints_dir, canary_report, out_dir, eval_batch_size=16,
                     require_pinned=True, prior_gpu_hours=0., ledger=None):
    """Load each frozen adapter once, including both Hegel conditions on the same weights."""
    campaign = XpsrBudgetLedger.for_run(out_dir, ledger, canary_report)
    canary = canary_snapshot(canary_report, "eval", prior_gpu_hours, campaign).report
    with training.sync_errors():
        if training.world_size() != PROD_WORLD_SIZE or eval_batch_size != canary["eval_batch_size"]:
            raise ValueError("Evaluation must match the four-card canary")
    with route_budget("eval", prior_gpu_hours, ledger=campaign, report=canary) as ticket:
        with training.sync_errors():
            worlds = tuple(_dev().values())
            tasks = build_pin_orbit_tasks(worlds)
        ordinary, restored, orbit, adapters, hardware = {}, {}, {}, {}, {}
        with production_monitor(training.device(), hardware):
            bundle = load_xpsr_model(model, require_pinned=require_pinned)
            # Admit every arm before the first rollout. Use these same verified CPU
            # tensors even if a checkpoint path is replaced during evaluation.
            checkpoints = {}
            for arm in NEURAL_ARMS:
                checkpoints[arm] = _read_adapter(bundle, adapter_path(checkpoints_dir, arm), arm)
                stamp, _ = checkpoints[arm]
                with training.sync_errors():
                    check_deadline()
                    bank = canary["datasets"][arm]
                    if (stamp["ledger_id"] != ticket["ledger_id"]
                            or stamp["micro_batch_size"] != canary["micro_batch_size"]
                            or any(stamp[k] != bank[k] for k in ("dataset_sha256", "world_ids_sha256"))):
                        raise ValueError("Checkpoint outside the qualified Route A campaign")
                    if training.rank() == 0:
                        campaign.verify_completed_sft(arm, stamp)
                    adapters[arm] = stamp["adapter_sha256"]
            if any(other != adapters for other in training.gather(adapters)):
                raise ValueError("Ranks loaded different adapters")
            for arm in NEURAL_ARMS:
                _restore_adapter(bundle, *checkpoints.pop(arm))
                snapshots = {} if arm == "hegel" else None
                ordinary[arm] = evaluate_worlds_batched(
                    bundle, arm, worlds, eval_batch_size=eval_batch_size, snapshots=snapshots)
                if arm == "hegel":
                    permuted = evaluate_permuted_batched(
                        bundle, worlds, snapshots, ordinary[arm], eval_batch_size=eval_batch_size)
                restored[arm] = evaluate_focal_episodes_batched(bundle, arm, worlds, eval_batch_size=eval_batch_size)
                if arm in _HISTORICAL:
                    orbit[arm] = evaluate_focal_episodes_batched(bundle, arm, tasks, eval_batch_size=eval_batch_size)
                with training.sync_errors():
                    if training.weights_sha256(bundle.trainable) != adapters[arm]:
                        raise ValueError("Adapter changed during evaluation")
        with training.sync_errors():
            report = aggregate_route_a_eval(ordinary, restored, orbit, permuted)
    report.update(hardware, adapter_sha256=adapters, wall_seconds=ticket["wall_seconds"],
                  eval_gpu_h=ticket["gpu_hours"], prior_gpu_hours=ticket["prior_gpu_hours"],
                  ledger_id=ticket["ledger_id"])
    with training.sync_errors():
        if training.rank() == 0:
            write_route_a_report(report, out_dir)
    return report
