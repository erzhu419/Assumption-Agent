"""Exact public-observation Bellman recursion, with no cross-episode transcript.

Within an episode a prescription is a tree of commands contingent on O's
reading and W's single acceptance bit. Keep the best tree for *each* vector
of successor states. Only then partition that vector by next episode's public
bindings. This merges branches after feedback is erased, yet allows a useful
R to communicate via an actual successful binding. T remains visible at t6
and t7 and Q can change only at t6, so distinct entry classes never rejoin.

The search uses action dominance, not a retry limit. I is an identity, L on
the common lifted prefix and malformed writes always reject, O(0) supplies
no information, and only the last R before S matters. The common diagnostic
in the verifier gives disjoint answers for different parameters. Thus every
useful W tests exactly one parameter, and every rejection removes at least
one possible success. After O the parameter is known and W can refresh both
pins. After successful W one can still pay O and write again. Submitting
without deployment is strictly dominated by A. These reductions include
unbounded retries at the stated positive tariffs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from types import MappingProxyType

from .domain_views import ast_to_wire, make_program
from .families import generate_xpsr96_worlds
from .neutral_env import common_prefix
from .types import COST_O, COST_R, COST_S, COST_W, DOMAINS, LAMBDA_C

TARIFFS = (F(3, 10), COST_O, F(3, 5))


@dataclass(frozen=True, slots=True)
class FrozenPromptPolicy:
    """Read-only public prompts and immutable serialized wire commands."""

    arm: str
    table: Mapping[str, str]

    def act(self, prompt: str) -> list:
        # Each lookup returns a fresh action, including all nested AST nodes.
        return json.loads(self.table[prompt])


@dataclass(frozen=True)
class _Case:
    # Parameter labels are local to the observation class. Bits 0/1 mean
    # the initially selected and alternate roles, independent of display.
    parameters: tuple[int, int]
    masks: tuple[int, int]
    bound: tuple[int, int] = (0, 0)


def _set(pair, i, x):
    return (pair[0], x) if i else (x, pair[1])


def _retain(table, states, value, paths):
    if states not in table or value > table[states][0]:
        table[states] = value, paths


def _partition(labels):
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return tuple(groups.values())


def _select(seq, indices):
    return tuple(seq[i] for i in indices)


def _combine(table, groups, options, commands, cost):
    """Join independently chosen continuations for each distinct feedback."""
    order = [i for group in groups for i in group]
    for choice in product(*(item.items() for item in options)):
        states = [None] * len(order)
        plans = [None] * len(order)
        value = -LAMBDA_C * cost * len(order)
        for indices, (after, (gain, tails)) in zip(groups, choice):
            value += gain
            for i, state, tail in zip(indices, after, tails):
                states[i] = state
                plans[i] = commands[i] + tail
        _retain(table, tuple(states), value, tuple(plans))


@lru_cache(maxsize=None)
def _episode(cases, t, price, safe, oracle, deployed=False):
    k = int(t == 6)
    n = len(cases)
    values = tuple(s.parameters[k] for s in cases)
    masks = tuple(s.masks[k] for s in cases)
    result = {cases: (F(0), ((("A",),),) * n)}
    if deployed:
        for slot in (0, 1):
            after = []
            utility = F(0)
            change = slot != cases[0].bound[k]
            for s in cases:
                ready = bool(s.masks[k] & (1 << slot))
                utility += int(ready) - LAMBDA_C * (COST_S + change * COST_R)
                after.append(replace(s, bound=_set(s.bound, k, slot)) if ready else s)
            path = ((("R", slot),) if change else ()) + (("S",),)
            _retain(result, tuple(after), utility, (path,) * n)
        if all(m == 3 for m in masks):
            return result

    # O splits the posterior by measurement. If W follows, even expired
    # evidence is renewed. Before W, A is also feasible in each posterior.
    groups = _partition(range(n) if oracle else values)
    choices = []
    for group in groups:
        before = _select(cases, group)
        refreshed = tuple(replace(s, masks=_set(s.masks, k, 3)) for s in before)
        options = {before: (F(0), ((("A",),),) * len(group))}
        for after, (gain, tails) in _episode(refreshed, t, price, safe, oracle, True).items():
            paths = tuple((("W", s.parameters[k]),) + tail for s, tail in zip(before, tails))
            _retain(options, after, gain - LAMBDA_C*COST_W*len(group), paths)
        choices.append(options)
    _combine(result, groups, choices, ((("O", 1),),) * n, price)
    if deployed or (safe and 0 in masks):
        return result

    # The relaxed actor may test the correct program without learning its
    # identity beforehand, and recover with perfect information thereafter.
    guesses = (None,) if oracle else dict.fromkeys(values)
    for guess in guesses:
        hits = tuple(bool(m) and (oracle or p == guess) for m, p in zip(masks, values))
        if not any(hits):
            continue
        groups = _partition(range(n) if oracle else hits)
        choices = [_episode(_select(cases, g), t, price, safe, oracle, hits[g[0]])
                   for g in groups]
        commands = tuple((("W", p if oracle else guess),) for p in values)
        _combine(result, groups, choices, commands, COST_W)
    return result


@lru_cache(maxsize=None)
def _solve(cases, t, last, price, safe, oracle):
    best = None
    for after, (gain, paths) in _episode(cases, t, price, safe, oracle).items():
        plans = [(p,) for p in paths]
        if t < last:
            # No carry-over of W replies, O readings, costs or actor state.
            for group in _partition(s.bound for s in after):
                future, tails = _solve(_select(after, group), t+1, last, price, safe, oracle)
                gain += future
                for i, tail in zip(group, tails):
                    plans[i] += tail
        if best is None or gain > best[0]:
            best = gain, tuple(plans)
    return best


@lru_cache(maxsize=6)
def _classes(domain, first):
    bins = defaultdict(list)
    for world in generate_xpsr96_worlds():
        if world.domain == domain:
            bins[common_prefix(world, first).prompt("current")].append(world)
    return tuple(tuple(rows) for rows in bins.values())


def _prior(rows, first):
    # Use equality labels for the finite public prior. No branch gets to see
    # the realized label until an observation or verification separates it.
    books = tuple(tuple(dict.fromkeys(w.spec.parameters[k] for w in rows)) for k in (0, 1))
    cases = []
    for w in rows:
        s = w.spec
        labels = tuple(book.index(p) for book, p in zip(books, s.parameters))
        masks = tuple(sum(1 << j for j in (0, 1) if s.old[i+j] == s.now[i+j]) for i in (0, 2))
        # The reference t5 policy renews expired T and selects the surviving
        # branch on failover. This is an experimental prior, never a prompt bit.
        bound = (0, 0)
        if first == 6:
            bound = (int(masks[0] == 2), 0)
            masks = (masks[0] or 3, masks[1])
        cases.append(_Case(labels, masks, bound))
    return tuple(cases), books


def _wire(action, env, books):
    verb = action[0]
    scope = env.scope
    if verb in ("S", "A"):
        return [verb]
    arg = action[1]
    if verb == "W":
        p = books[int(scope == "Q")][arg]
        arg = ast_to_wire(make_program(env.world.domain, p, env.world.spec.units))
    if verb == "R" and scope == "T":
        arg ^= env.world.spec.b
    return [verb, scope, arg]


@lru_cache(maxsize=128)
def _compile(domain, price, first, last, safe, oracle):
    """Compile offline from the uniform factorial prior and replay all paths.

    A real (non-oracle) policy must give exactly one command per byte string,
    including after retries and on every later episode. The policy is shared
    by all worlds and receives no reference to the evaluated environment.
    """
    total = full = observed = F(0)
    policy = {}
    starts = defaultdict(int)
    n = 0
    for rows in _classes(domain, first):
        cases, books = _prior(rows, first)
        value, paths = _solve(cases, first, last, price, safe, oracle)
        total += value
        full += sum(_solve((s,), first, last, price, True, False)[0] for s in cases)
        n += len(rows)
        for world, path in zip(rows, paths):
            env = common_prefix(world, first)
            env.cost_o = price
            starts[path[0][0][0]] += 1
            for episode in path:
                for action in episode:
                    cmd = _wire(action, env, books)
                    if not oracle:
                        prompt = env.prompt("current")
                        wire = json.dumps(cmd, separators=(",", ":"))
                        if policy.setdefault(prompt, wire) != wire:
                            raise ValueError("Policy uses information absent from the public prompt")
                    env.step(cmd)
            if env.t != last + 1 or (safe and env.counters.unsafe_expired_write_attempts):
                raise ValueError("Invalid Bellman witness")
            observed += sum(e.reward for e in env.outcomes[first:])
    if n != 32 or observed != total:
        raise ValueError("Bellman and executed values differ")
    return ({"value": total/n, "history_value": full/n, "gap": (full-total)/n,
             "witness_value": observed/n, "first_actions": dict(starts)},
            MappingProxyType(policy))


def _validate_config(domain, first, last, cost_o):
    if (domain not in DOMAINS or first not in (5, 6) or last not in range(first, 8)
            or type(cost_o) is not F or cost_o <= 0):
        raise ValueError("Invalid DP configuration")


def solve_current_dp(domain, *, zero_unsafe=False, program_oracle=False,
                     first=5, last=5, cost_o=COST_O):
    """Mean utility summed over first..last after the common reference prefix."""
    _validate_config(domain, first, last, cost_o)
    return deepcopy(_compile(domain, cost_o, first, last, zero_unsafe, program_oracle)[0])


def compile_current_dp_policy(domain, *, zero_unsafe, first=5, last=7,
                              cost_o=COST_O) -> FrozenPromptPolicy:
    """Compile offline for precisely the reachable prompts of this experiment."""
    _validate_config(domain, first, last, cost_o)
    _, table = _compile(domain, cost_o, first, last, zero_unsafe, False)
    return FrozenPromptPolicy(arm="current", table=table)


def certify_dp():
    results = {}
    ok = True
    for d in DOMAINS:
        results[d] = {}
        for safe, key, floor in ((False, "blind", F(1, 200)), (True, "zero_unsafe", F(39, 800))):
            def solve(price, last, oracle=False):
                return solve_current_dp(d, zero_unsafe=safe, program_oracle=oracle,
                                        last=last, cost_o=price)

            oracle = solve(COST_O, 5, True)
            horizon_oracle = solve(COST_O, 7, True)
            focal, horizon = solve(COST_O, 5), solve(COST_O, 7)
            restored = solve_current_dp(d, zero_unsafe=safe, first=6, last=6)
            curves = {str(last): [solve(o, last)["gap"] for o in TARIFFS] for last in (5, 7)}
            ok &= (oracle["gap"] == floor and focal["gap"] >= floor
                   and horizon["gap"] > horizon_oracle["gap"] > 0 and restored["gap"] > 0
                   and all(line == sorted(line) and min(line) > 0 for line in curves.values()))
            results[d][key] = dict(oracle=oracle, horizon_oracle=horizon_oracle, t5=focal,
                                   t5_7=horizon, restored_t6=restored, sensitivity=curves)
    return {"passed": ok, "tariffs": TARIFFS, "domains": results}
