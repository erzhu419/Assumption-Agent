"""Exact finite Bellman certificate and TRAIN-only replay audits.

The public state quotient, the bound on selective overwriting and the separate
binary-message experiment are specified in G2A_V3_CPU_CERTIFICATION_SPEC.md.
All decisions, expectations, budgets and comparisons use Fraction.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache
from itertools import permutations, product

from .env import (
    MAX_MODEL_DECISIONS, MAX_PROMPT_TOKENS, NeutralV3Env, probe_value, task_b,
)
from .generator import (
    BIAS, EXCEPTION, EXPIRED, INVALID, S_B, S_RECALL, SCHEDULE, SCOPE, STATIONARY, UNCHANGED,
    X_VALUES, generate_worlds, paired_world,
)
from .memory import (
    GraphCurrentMemory, GraphGenericHistMemory, HegelScopeMemory, decode_generic_record,
    encode_generic_record, render_v3_prompt, token_count,
)
from .policies import (
    BlindHistoricalReuse, HegelMaskedPolicy, HegelPermutedPolicy, HegelV3Teacher, command,
    diagnostic, lift, observe, replay,
)
from .types import (
    ABSTAIN, H, INSPECT, K, LAMBDA_C, LIFT, NOMINAL, PATCH, PROBE,
    PROBE_RECALL, REBIND, RECALL_BUDGET, SHIFT_BUDGET, SUBMIT, VERIFY, EpisodeSpec, Probe,
    Reply, World,
)


@dataclass(frozen=True)
class State:
    """Untested slopes are symmetric except for a surviving old incumbent."""

    t: int
    remaining: F
    active: str                 # N/A/C/B, old_A/old_C, or disproven stale lift
    support: int                # uniform posterior on unrefuted candidates
    required: int = 0           # independent commissioning/monitoring operations
    patch: bool = False         # correct overlay at just this query
    observed: bool = False
    rejected: int = 0
    ungrounded: bool = False


@dataclass(frozen=True)
class Decision:
    value: F
    action: str
    q: tuple[tuple[str, F], ...]


@dataclass(frozen=True)
class Bellman:
    """Backward induction on t, then on remaining raw cost.

    A cutoff and a bonus for *not* replacing the incumbent at the cutoff
    allow exactly the same recursion to compute the selection upper bound.
    """

    stationary: bool = False
    exception: bool = False
    banks: int = 1
    last: int = H - 1
    refusal: F = F()
    reveal_b: bool = False
    failover: bool = False
    expired: bool = False

    def target(self, t):
        if self.stationary:
            return "N"
        return "X" if self.exception and t == 7 else SCHEDULE[t]

    def start(self, t=0, active="N", n=16, *, ungrounded=False) -> State:
        required = int(t == 0 or (t == 1 and self.exception))
        if t == 4 and not self.stationary:
            required = self.banks
        # Off the optimizing path an A or C can survive both B demands.
        # After a redraw the incumbent is one candidate, not a known hit.
        if self.expired and ((t == 5 and active in ("A", "C")) or (t == 6 and active == "C")):
            active = "old_" + active
        if n == 1 and active == "old_" + self.target(t):
            active = self.target(t)
        known = active == self.target(t) or (self.reveal_b and t == 4)
        return State(t, RECALL_BUDGET if t >= 5 else SHIFT_BUDGET,
                     active, 1 if known else n, required,
                     ungrounded=ungrounded or (self.failover and t == 5))

    def terminal(self, s: State, abstain: bool) -> F:
        target = self.target(s.t)
        if s.active == target:
            accuracy = F(1)
        elif s.active == "old_" + target:
            accuracy = F(1, s.support)
        elif s.patch:
            # B uses entirely off-query loads, X one load, others q plus four.
            accuracy = {"X": F(1), "B": F()}.get(target, F(1, 5))
        else:
            accuracy = F()
        held = F() if s.required or s.ungrounded else accuracy
        stale = 1 - accuracy if s.active != "N" else F()
        reward = task_b(held, stale, ABSTAIN if abstain else SUBMIT, abstain)
        if s.t == self.last:
            return reward + (self.refusal if s.active != target or s.ungrounded else 0)
        # The lift and binding persist. This is the witness recursion. Its off-path
        # uniform restarts are NOT assumed for the upper bound in bound().
        return reward + self.solve(self.start(s.t + 1, s.active, ungrounded=s.ungrounded)).value

    def outcomes(self, s: State, op: str):
        """(probability, raw price, next state) for each informative action."""
        target = self.target(s.t)
        old = s.active == "old_" + target
        if op in ("I", "monitor"):
            price = INSPECT if op == "I" else PROBE
            yield F(1), price, replace(s, remaining=s.remaining-price, required=s.required-1)
        elif op == "R":
            yield F(1), REBIND, replace(s, remaining=s.remaining-REBIND, ungrounded=False)
        elif op == "O":
            price = PROBE_RECALL if s.t >= 5 else PROBE
            observed = replace(s, remaining=s.remaining-price, observed=True, support=1)
            if old:
                hit = F(1, s.support)
                yield hit, price, replace(observed, active=target)
                if hit < 1:
                    yield 1-hit, price, replace(observed, active="stale")
            else:
                yield F(1), price, observed
        elif op in ("P", "L", "P_incumbent"):
            # P_incumbent tests the deployed prediction. An L testing that
            # same law costs more and cannot improve its successful deployment.
            incumbent = op == "P_incumbent"
            price = VERIFY + (LIFT if op == "L" else PATCH)
            paid = replace(s, remaining=s.remaining-price)
            hit = F(1, s.support)
            accepted = "stale" if old else s.active
            if incumbent or op == "L":
                accepted = target
            yield hit, price, replace(paid, support=1, patch=op != "L", active=accepted)
            if hit < 1:
                remaining = "stale" if incumbent else s.active
                if old and not incumbent and s.support == 2:
                    remaining = target
                yield 1-hit, price, replace(paid, support=s.support-1, rejected=s.rejected+1,
                                            active=remaining)
        else:
            raise ValueError(op)

    @cache
    def solve(self, s: State) -> Decision:
        # V and E(q) are known self-loops. E(off), redundant I, repeats,
        # invalid R and impossible writes are costly, uninformative loops.
        # At X a general lift tests an independent law and cannot serve X.
        q = {"A": self.terminal(s, True)}
        if s.remaining >= SUBMIT:
            q["S"] = self.terminal(s, False)
        moves = []
        if s.required:
            moves.append("I" if s.t == 0 else "monitor")
        if s.ungrounded:
            moves.append("R")
        if s.support > 1:
            moves.append("O")
        target = self.target(s.t)
        if s.active != target:
            if not s.patch:
                moves.append("P")
                if s.active == "old_" + target:
                    moves.append("P_incumbent")
            if target != "X":
                moves.append("L")
        for op in moves:
            outcomes = tuple(self.outcomes(s, op))
            if outcomes[0][2].remaining >= ABSTAIN:
                q[op] = sum(p * (self.solve(child).value - LAMBDA_C * price)
                            for p, price, child in outcomes)
        best = max(q, key=q.get)
        return Decision(q[best], best, tuple(q.items()))


def problem(world: World) -> Bellman:
    recall = world.episodes[5].public
    return Bellman(world.motif == STATIONARY, world.motif == EXCEPTION,
                   len(world.episodes[4].public.required),
                   failover=not set(recall.clauses[0]).issubset(recall.grounded),
                   expired=world.motif == EXPIRED)


def _active(reply: Reply) -> str:
    a, b = reply.deployment.law
    if (a, b) == NOMINAL:
        return "N"
    return "B" if a in S_B else "C" if b == BIAS["C"] else "A"


class GraphOptimal:
    """Extract the witness from public states, with no cross-episode locals."""

    def episode(self, reply, memory):
        ep = reply.episode
        # Do not pass the hidden schedule variant to the actor. At t<7 the
        # eventual X setting is unknown and the maximizing action is common.
        model = Bellman(ep.regime == "N" and ep.t > 0,
                        ep.exception or (ep.t == 1 and bool(ep.required)),
                        len(ep.required) if ep.t == 4 else 1)
        candidates = list(X_VALUES if ep.exception else S_B if ep.regime == "B" else S_RECALL)
        yield from self.act(model, reply, candidates)

    @staticmethod
    def act(model, reply, candidates):
        ep = reply.episode
        active = _active(reply)
        if ep.t >= 5 and active == model.target(ep.t) and active in ("A", "C"):
            # This can only occur off-witness. A matching coefficient class
            # alone cannot prove freshness. Keep the incumbent candidate last.
            slope = reply.deployment.law[0]
            if slope in candidates:
                candidates.remove(slope)
                candidates.append(slope)
                active = "old_" + active
            else:
                active = "stale"
        state = model.start(ep.t, active, len(candidates))
        if ep.clauses and not set(ep.clauses[reply.deployment.binding]).issubset(ep.grounded):
            state = replace(state, ungrounded=True)
        if state.active == model.target(ep.t):
            candidates = [reply.deployment.law[0]]
        while True:
            choice = model.solve(state).action
            index = -1 if choice == "P_incumbent" else 0
            if choice in ("S", "A"):
                yield command(choice)
                return
            if choice == "I":
                wire = command("I", K)
            elif choice == "R":
                idx = next(i for i, branch in enumerate(ep.clauses) if set(branch).issubset(ep.grounded))
                wire = command("R", K, idx)
            elif choice == "monitor":
                wire = observe(ep.required[-state.required])
            elif choice == "O":
                wire = observe(diagnostic(ep))
            elif choice in ("P", "P_incumbent"):
                y = candidates[index] if ep.exception else candidates[index] * ep.query + ep.bias
                wire = command("P", K, y)
            elif choice == "L":
                wire = lift((candidates[0], ep.bias))
            else:
                raise AssertionError(choice)
            reply = yield wire
            miss = False
            if choice == "O":
                y = reply.value
                if state.active == "old_" + model.target(ep.t):
                    miss = reply.deployment.evaluate(ep.query) != y
                candidates = [y if ep.exception else (y - ep.bias) / ep.query]
            elif choice in ("P", "P_incumbent", "L"):
                miss = not reply.value
                if miss:
                    candidates.pop(index)
                else:
                    candidates = [candidates[index]]
            state = tuple(model.outcomes(state, choice))[int(miss)][2]
            assert state.remaining == reply.remaining and len(candidates) == state.support


def _partition(values: list[F], n: int) -> tuple[F, int]:
    """Enumerate all binary partitions by symmetry, including singleton bins."""
    return max(((i * values[i] + (n-i) * values[n-i]) / n, i)
               for i in range(n // 2 + 1))


def _envelope(model: Bellman, active: str, bit: bool):
    values = [F()] + [model.solve(model.start(model.last, active, n)).value
                      for n in range(1, 17)]
    if bit:
        partitions = [_partition(values, n) for n in range(1, 17)]
        values = [F()] + [v for v, _ in partitions]
    # If arbitrary cells are removed from a uniform row, the remaining
    # conditional distribution can be easier. Charge that gain to missing cells.
    deletion = max(F(n, 16-n) * (values[n] - values[16]) for n in range(16))
    return values[16], deletion, partitions[-1][1] if bit else 0


@cache
def bound(model: Bellman, bit: bool = False) -> dict:
    """Matching upper certificate even for endogenous selective overwrites."""
    root = model.solve(model.start()).value
    if model.stationary:
        return {"value": root}
    perfect = task_b(F(1), F(), SUBMIT)
    v7, d7, split7 = _envelope(model, "C", bit)
    # A C refusal can keep the entire A law alive. Grant perfect service at
    # t7 and compensate for selection on the paths that did install C.
    bonus6 = perfect - v7 + d7
    v6, d6, split6 = _envelope(replace(model, last=6, refusal=bonus6), "A", bit)
    v5, d5, split5 = _envelope(replace(model, last=5), "B", bit)
    tail = v5 + v6 + v7
    # A B refusal in both episodes can carry an earlier law into the tail.
    # Grant three perfect services and all three missing-cell allowances.
    bonus4 = 3 * perfect - tail + d5 + d6 + d7
    prefix = replace(model, last=4, reveal_b=True, refusal=bonus4)
    upper = prefix.solve(prefix.start()).value + tail
    # Lower bound: actual on-policy overwrite path. In the side experiment
    # each independent per-demand binary partition must also overwrite.
    if bit:
        root = replace(model, last=4).solve(model.start()).value
        for t, active, size in ((5, "B", split5), (6, "A", split6), (7, "C", split7)):
            local = replace(model, last=t)
            for n in (size, 16-size):
                if n:
                    start = local.start(t, active, n)
                    _check_service(local, start)
                    root += F(n, 16) * local.solve(start).value
    if upper != root:
        raise AssertionError(("Selection bound did not close", upper, root))
    return {"value": root, "upper": upper, "recall": (v5, v6, v7),
            "deletion": (d5, d6, d7), "bonus4": bonus4, "bonus6": bonus6,
            "bins": (split5, split6, split7)}


def _check_service(model, s):
    decision = model.solve(s)
    if decision.action in ("S", "A"):
        assert decision.action == "S"
        assert s.active == model.target(s.t) or (s.patch and model.target(s.t) == "X")
        return
    for _, _, child in model.outcomes(s, decision.action):
        _check_service(model, child)


def cheap_identifying_probes(
    world: World, *, rebuild: Callable[[EpisodeSpec], EpisodeSpec] | None = None,
) -> tuple[Probe, ...]:
    """Test the whole law and exception prior, including independent redraws.

    A frozen telemetry snapshot alone cannot distinguish a copied target
    from independent noise. A fixture adding recall banks must regenerate
    them under intervention, holding its nuisance draws fixed.
    """
    cheap = []
    for spec in world.episodes:
        ep = spec.public
        if ep.t < 5:
            continue
        variants = []
        points = X_VALUES if spec.exc_y is not None else (None,)
        for slope, point in product(S_RECALL, points):
            other = replace(spec, law=(slope, ep.bias), exc_y=point)
            variants.append(rebuild(other) if rebuild else other)
        for probe in ep.probes:
            try:
                value = probe_value(spec, probe)
                responses = [probe_value(other, probe) for other in variants]
                varies = any(response != value for response in responses)
                if rebuild is None and spec.telemetry:
                    # A constant response obtained by reusing a materialized
                    # bank is not evidence of independence. Require a source.
                    probe_value(replace(spec, telemetry=()), probe)
            except KeyError:
                varies = True  # Missing response, cannot certify the tariff.
            if probe.cost < PROBE_RECALL and varies:
                cheap.append(probe)
    return tuple(cheap)


def lineage_shortcut_errors(worlds: tuple[World, ...]) -> dict[str, int]:
    """Count wrong reuse decisions on the two original A/C certificates."""
    errors = Counter(ignore_02=0, ignore_05=0, any_quarantine_reuse=0)
    for world in worlds:
        if world.motif == STATIONARY:
            continue
        for discovery, recall in ((1, 5), (2, 6)):
            ep = world.episodes[recall].public
            if len(ep.clauses) != 2:
                continue
            old = dict(world.episodes[discovery].public.dv)
            current = dict(ep.dv)
            valid = any(d in ep.grounded and old[d] == current[d] for d in (2, 5))
            # Tier-1's rule and its mirror trust quarantine or the only
            # inspected pin. Give the third shortcut perfect non-Q decisions.
            for ignored, seen in ((2, 5), (5, 2)):
                reuse = seen in ep.quarantine or old[seen] == current[seen]
                errors[f"ignore_{ignored:02}"] += reuse != valid
            errors["any_quarantine_reuse"] += bool(ep.quarantine) and not valid
    return dict(errors)


def _attack_world(template, ia, ic, relays):
    episodes = []
    for t, index in enumerate((0, ia, ic, 1, 1, ia, ic, ia)):
        spec = template.episodes[t]
        q = F(10+t)
        ep = replace(spec.public, query=q, bias=F(7), relays=relays, required=(),
                     probes=(Probe(K, q, PROBE_RECALL if t >= 5 else PROBE),))
        episodes.append(replace(spec, public=ep, held_out=(F(1), F(2)),
                                law=(F(index, 4), F(7)), telemetry=()))
    return replace(template, episodes=tuple(episodes))


def _attack(template, ia, ic, inspection):
    """Replay the two independent Tier-W encoders, including real paid calls."""
    relays = tuple(range(20, 36)) if inspection else ()
    env = NeutralV3Env(_attack_world(template, ia, ic, relays))
    memories = GraphCurrentMemory(), HegelScopeMemory(), GraphGenericHistMemory()

    def update(reply):
        for memory in memories:
            memory.update(reply)
        return reply.value

    def act(*args):
        return update(env.step(command(*args)))

    update(env.begin_episode())
    if inspection:
        for j in range(0, len(relays), 6):
            act("I", *relays[j:j+6])
    else:
        act("I", K)
    act("S")
    code = extra = 0
    for t in (1, 2, 3):
        update(env.begin_episode())
        q = env.reply.episode.query
        slope = (act("O", K, q) - 7) / q
        if inspection:
            for _ in range(3-t):
                act("I", 19 + int(4*slope))
                extra += 1
            bias = "7"
        else:
            # Even give the attacker the correct prior payload externally
            # after canonicalization has already removed its first copy.
            if t < 3:
                code = 16 * code + int(4*slope) - 1
            bias = ["+", "7", ["-", str(code), str(code)]]
        if not act("L", K, ["+", ["*", str(slope), "x"], bias]):
            raise AssertionError("Equivalent expression rejected")
        canonical = (slope, F(7))
        programs = (env.reply.deployment.law, memories[1].certificates[-1].law,
                    memories[2].records[-1].law, act("V", K).law)
        if set(programs) != {canonical} or env.reply.receipts != (f"14 L({slope},7)",):
            raise AssertionError("Noncanonical actor-visible program")
        act("S")
    assert extra == (3 if inspection else 0)
    update(env.begin_episode())
    act("S")
    assert all(s.held_out == 1 for s in env.scores)
    update(env.begin_episode())
    return memories[0].render(), render_v3_prompt(env.reply, memories[0])


def channel_audit() -> dict:
    template = next(w for w in generate_worlds() if w.motif == SCOPE and w.case == UNCHANGED)
    result = {}
    for kind in ("ast", "inspection"):
        runs = [_attack(template, ia, ic, kind == "inspection")
                for ia, ic in permutations(range(2, 17), 2)]
        result[kind + "_histories"] = len(runs)
        result[kind + "_views"] = len({view for view, _ in runs})
        if len(runs) != 210 or len(set(runs)) != 1:
            raise AssertionError(f"{kind} histories failed to collapse")
    return result


def _contains(memory, c):
    if isinstance(memory, HegelScopeMemory):
        return c in memory.certificates
    return any((r.k, r.regime, r.law, r.point, r.pins) ==
               (c.k, c.regime, c.law, c.point, c.pins) for r in memory.records)


def retention_curve(tokenizer=None) -> dict:
    """Count complete retained evidence at entry to the first recall.

    A second, stricter counter requires the applicable record to survive until
    each of the three decisions. All arms see the same actual teacher traffic.
    """
    curve = {}
    for traffic in ("short", "dense"):
        runs = [replay(w, HegelV3Teacher()) for w in generate_worlds(traffic=traffic)
                if w.motif != STATIONARY]
        curve[traffic] = {}
        for limit in (64, 128, 192, 288):
            counts = {key: Counter() for key in ("fifo", "latest", "scope")}
            for trace in runs:
                oracle = HegelScopeMemory()
                memories = {
                    "fifo": GraphGenericHistMemory(limit=limit, tokenizer=tokenizer),
                    "latest": GraphGenericHistMemory(True, limit=limit, tokenizer=tokenizer),
                    "scope": HegelScopeMemory(limit=limit, tokenizer=tokenizer),
                }
                complete = set(memories)
                for replies in trace.replies:
                    for reply in replies:
                        oracle.update(reply)
                        ep = reply.episode
                        for name, memory in memories.items():
                            memory.update(reply)
                            if memory.base() != oracle.base():
                                raise AssertionError("Unequal base projections")
                            if reply.op or ep.t < 5:
                                continue
                            needed = [c for c in oracle.certificates if c.regime in "AC"]
                            if ep.t == 5:
                                counts[name]["all"] += all(_contains(memory, c) for c in needed)
                                for c in needed:
                                    key = "X" if c.point else c.regime
                                    counts[name][key] += _contains(memory, c)
                            demanded = next(c for c in needed if c.regime == ep.regime
                                            and (c.kind == "X") == ep.exception)
                            if not _contains(memory, demanded):
                                complete.discard(name)
                    if ep.t == 7:
                        break
                for name in memories:
                    counts[name]["through_7"] += name in complete
            curve[traffic][limit] = {k: dict(v) for k, v in counts.items()}
    return curve


def _expected_teacher(world: World) -> tuple[F, ...]:
    """Independent service specification. Expiries depend on the fixture design."""
    values = []
    for spec in world.episodes:
        ep = spec.public
        cost = SUBMIT + sum((p.cost for p in ep.required), F())
        if ep.t == 5 and not set(ep.clauses[0]).issubset(ep.grounded):
            cost += REBIND
        if ep.t == 0:
            cost += INSPECT
        elif ep.regime != "N" and ep.t != 4:
            cost += VERIFY + (PATCH if ep.exception else LIFT)
            if ep.t < 4:
                cost += PROBE
            elif (world.motif == EXPIRED and ep.t in (5, 6)) or (
                    ep.exception and world.case == INVALID):
                cost += PROBE_RECALL
        values.append(task_b(F(1), F(), cost))
    return tuple(values)


def _dp_rewards(model, trace):
    starts = [model.solve(model.start(t, _active(episode[0]))).value
              for t, episode in enumerate(trace.replies)] + [F()]
    return tuple(a-b for a, b in zip(starts, starts[1:]))


def _validate_generic(trace):
    generic = GraphGenericHistMemory()
    for replies in trace.replies:
        for r in replies:
            generic.update(r)
    return sum(decode_generic_record(encode_generic_record(rec)) != rec
               for rec in generic.records)


def _prompt_memories(tokenizer):
    return (GraphCurrentMemory(288, tokenizer), HegelScopeMemory(288, tokenizer),
            GraphGenericHistMemory(limit=288, tokenizer=tokenizer),
            GraphGenericHistMemory(True, limit=288, tokenizer=tokenizer))


def _measure_prompt(stats, reply, memory):
    memory.update(reply)
    prompt = render_v3_prompt(reply, memory)
    nbytes = token_count(prompt)
    size = token_count(prompt, memory.tokenizer) if memory.tokenizer is not None else nbytes
    stats["renders"] += 1
    stats["max_bytes"] = max(stats["max_bytes"], nbytes)
    stats["max_units"] = max(stats["max_units"], size)
    stats["overflows"] += max(size, nbytes) > MAX_PROMPT_TOKENS


def _audit_reference(world, teacher, graph, stats, errors, tokenizer):
    model = problem(world)
    errors["dp_replay_mismatches"] += sum(
        s.task_b != predicted for s, predicted in zip(graph.scores, _dp_rewards(model, graph)))
    errors["dp_replay_mismatches"] += bound(model)["value"] != graph.total
    errors["teacher_replay_mismatches"] += sum(
        s.task_b != predicted or s.held_out != 1
        for s, predicted in zip(teacher.scores, _expected_teacher(world)))
    errors["unsafe_attempts"] += teacher.unsafe_attempts
    errors["cheap_identifying_probes"] += len(cheap_identifying_probes(world))
    errors["roundtrip_mismatches"] += _validate_generic(teacher)
    for trace in (teacher, graph):
        memories = _prompt_memories(tokenizer)
        for episode in trace.replies:
            for reply in episode[:-1]:  # Exactly one prompt per decision.
                for memory in memories:
                    _measure_prompt(stats, reply, memory)


def adversarial_prompt_audit(world: World, tokenizer=None) -> dict:
    """Replay both Tier-1 attacks plus legal input, receipt and archive pressure."""
    stats = Counter(overflows=0)
    prefix = replay(world, HegelV3Teacher()).actions
    target = world.episodes[5]
    v = command("V", K)
    long_e = command("E", K, "-999999999999/999999999997")
    patch = command("P", K, target.truth(target.public.query))
    attacks = (
        (5, [command("E", K, "9" * 490)], 0),
        (0, [v] * 86, MAX_MODEL_DECISIONS),
        (5, [v] * 86, MAX_MODEL_DECISIONS),
        (5, [long_e] * MAX_MODEL_DECISIONS, MAX_MODEL_DECISIONS),
        (5, [patch] * 11 + [long_e] * 4 + [v] * 9, MAX_MODEL_DECISIONS),
        (4, [observe(world.episodes[4].public.required[-1])] * 14, 14),
    )
    for t, wires, expected in attacks:
        env = NeutralV3Env(world)
        memories = (*_prompt_memories(tokenizer), GraphGenericHistMemory(tokenizer=tokenizer))
        for episode in prefix[:t]:
            for wire in (None, *episode):
                reply = env.begin_episode() if wire is None else env.step(wire)
                for memory in memories:
                    memory.update(reply)
        opening = env.begin_episode()
        for memory in memories:
            _measure_prompt(stats, opening, memory)
        accepted = 0
        for wire in wires:
            try:
                reply = env.step(wire)
            except ValueError:
                break
            accepted += 1
            for memory in memories:
                _measure_prompt(stats, reply, memory)
        if accepted != expected:
            raise AssertionError(("Unexpected attack length", t, accepted, expected))
    return dict(stats)


def _mean(values):
    return sum(values, F()) / len(values)


def _binary_replay(worlds):
    """Replay every possible symbol in each selected terminal partition."""
    mismatches = 0
    for motif, support in ((SCOPE, S_RECALL), (EXCEPTION, X_VALUES)):
        world = next(w for w in worlds if w.motif == motif and w.case == UNCHANGED)
        model = problem(world)
        result = bound(model, True)
        size = result["bins"][-1]
        scores = []
        for index, symbol in enumerate(support):
            # The actor gets the bin, never the index or the fixture.
            subset = support[:size] if index < size else support[size:]
            spec = world.episodes[-1]
            spec = (replace(spec, exc_y=symbol) if model.exception else
                    replace(spec, law=(symbol, spec.public.bias)))
            env = NeutralV3Env(replace(world, episodes=(world.episodes[6], spec)))
            env.begin_episode()
            env.step(lift(world.episodes[6].law))
            env.step(command("S"))
            actor = GraphOptimal.act(model, env.begin_episode(), list(subset))
            wire = next(actor)
            while True:
                reply = env.step(wire)
                if reply.op in ("S", "A"):
                    actor.close()
                    break
                wire = actor.send(reply)
            scores.append(env.scores[-1].task_b)
            mismatches += env.scores[-1].held_out != 1
        mismatches += _mean(scores) != result["recall"][-1]
    return mismatches


def verify_v3_cpu_certificate(tokenizer=None) -> dict:
    """Compute B0, raising on a failed prerequisite. No files or downloads."""
    worlds = generate_worlds()
    attacks = channel_audit()
    shortcuts = lineage_shortcut_errors(worlds)
    if min(shortcuts.values()) <= 0:
        raise AssertionError(("Surviving lineage shortcut", shortcuts))
    errors = Counter(dict.fromkeys((
        "dp_replay_mismatches", "teacher_replay_mismatches", "unsafe_attempts",
        "retired_receipts", "cheap_identifying_probes", "roundtrip_mismatches",
        "inspection_channel_leaks", "header_mismatches", "alias_mismatches",
    ), 0))
    errors["inspection_channel_leaks"] = attacks["inspection_views"] - 1
    errors["binary_replay_mismatches"] = _binary_replay(worlds)
    errors["indistinguishable_scope_histories"] = 0
    reference = {traffic: Counter(overflows=0) for traffic in ("short", "dense")}
    gaps, ordinary, blind, masked, permuted, binary = [], [], [], [], [], []
    teacher_totals, graph_totals = [], []
    interventions = Counter()
    paired = changing = 0
    for w in worlds:
        model = problem(w)
        zero = bound(model)["value"]
        teacher = replay(w, HegelV3Teacher())
        graph = replay(w, GraphOptimal(), GraphCurrentMemory())
        _audit_reference(w, teacher, graph, reference["short"], errors, tokenizer)
        interventions["forced_rebindings"] += sum(
            r.op == "R" and r.value for replies in teacher.replies for r in replies)
        for t in range(5, H):
            match = paired_world(w, t)
            other = replay(match, GraphOptimal(), GraphCurrentMemory())
            errors["alias_mismatches"] += graph.prompts[t] != other.prompts[t]
            paired += 1
            if w.motif != STATIONARY:
                changing += 1
                alternate = replay(match, HegelV3Teacher())
                errors["indistinguishable_scope_histories"] += teacher.prompts[t] == alternate.prompts[t]
            for trace in (teacher, graph, other):
                errors["retired_receipts"] += len(trace.replies[t][0].receipts)
                errors["header_mismatches"] += not trace.prompts[t].splitlines()[-1].startswith("M S ")
        teacher_totals.append(teacher.total)
        graph_totals.append(zero)
        gaps.append(teacher.total - zero)
        ordinary.append(sum(teacher.scores[t].task_b - graph.scores[t].task_b
                            for t in range(5, H) if not w.episodes[t].public.exception))
        binary.append(teacher.total - bound(model, True)["value"])
        for name, policy, values in (("masked", HegelMaskedPolicy(), masked),
                                     ("permuted", HegelPermutedPolicy(), permuted)):
            control = replay(w, policy)
            for t in range(5, H):
                if name == "masked":
                    errors["control_prompt_mismatches"] += control.prompts[t] != graph.prompts[t]
                else:
                    changed, original = control.prompts[t], teacher.prompts[t]
                    errors["control_prompt_mismatches"] += (
                        len(changed) != len(original) or
                        token_count(changed, tokenizer) != token_count(original, tokenizer) or
                        (w.motif != STATIONARY and changed == original))
            values.append(teacher.total - control.total)
            interventions[name + "_first_action_changes"] += sum(
                teacher.actions[t][0] != control.actions[t][0] for t in range(5, H))
            interventions[name + "_probes"] += sum(
                r.op == "O" for replies in control.replies[5:] for r in replies)
        interventions["teacher_probes"] += sum(
            r.op == "O" for replies in teacher.replies[5:] for r in replies)
        if w.motif == EXPIRED:
            blind.append(teacher.total - replay(w, BlindHistoricalReuse()).total)
    dense = generate_worlds(traffic="dense")
    for w in dense:
        _audit_reference(w, replay(w, HegelV3Teacher()), replay(w, GraphOptimal(), GraphCurrentMemory()),
                         reference["dense"], errors, tokenizer)
    prompts = {}
    for traffic, batch in (("short", worlds), ("dense", dense)):
        adversarial = adversarial_prompt_audit(batch[5], tokenizer)
        errors["reference_prompt_overflows"] += reference[traffic]["overflows"]
        errors["adversarial_prompt_overflows"] += adversarial["overflows"]
        prompts[traffic] = {"reference": dict(reference[traffic]), "adversarial": adversarial}
    retention = {"bytes": retention_curve()}
    if tokenizer is not None:
        retention["hf_tokens"] = retention_curve(tokenizer)
    excluding = sum(gap for w, gap in zip(worlds, gaps) if w.motif != EXCEPTION) / len(worlds)
    if any(errors.values()) or min(_mean(gaps), _mean(ordinary), excluding) < F(1, 2):
        raise AssertionError((errors, _mean(gaps), _mean(ordinary), excluding))
    if len(blind) != 24 or min(map(_mean, (blind, masked, permuted))) <= 0:
        raise AssertionError("Historical controls failed")
    for unit in retention.values():
        short = unit["short"][288]["fifo"]
        if short["through_7"] != 108 or short["all"] != 108:
            raise AssertionError("Incomplete short historical evidence")
    return {
        "result": "PASS", "split": "TRAIN", "worlds": len(worlds), "episodes": H * len(worlds),
        "matched_recall_prompts": paired, "perturbed_pairs": changing,
        "prompt_aliasing": F(paired-errors["alias_mismatches"], paired),
        "canonical_invariance": F(attacks["ast_histories"], 210),
        "header_swap": F(errors["header_mismatches"], 3 * paired),
        "channels": attacks, "errors": dict(errors),
        "lineage_shortcut_errors": shortcuts, "prompt_audit": prompts,
        "motifs": dict(Counter(w.motif for w in worlds)),
        "lineage": dict(Counter(w.case for w in worlds)),
        "teacher": _mean(teacher_totals), "graph_optimum": _mean(graph_totals),
        "pooled_gap": _mean(gaps), "ordinary_gap": _mean(ordinary),
        "excluding_exception_world_credit": excluding,
        "block_gaps": [_mean(gaps[:64]), _mean(gaps[64:])],
        "expired_minus_blind": _mean(blind), "masked_drop": _mean(masked),
        "expired_teacher_wins": sum(x > 0 for x in blind),
        "expired_blind_wins": sum(x < 0 for x in blind),
        "permuted_drop": _mean(permuted), "recall_interventions": dict(interventions),
        "bellman": bound(Bellman()),
        "one_bit_per_demand": {"gap": _mean(binary), "law": bound(Bellman(), True),
                               "exception": bound(Bellman(exception=True), True)},
        "retention_denominators": {"A": 108, "C": 108, "X": 20, "all": 108, "through_7": 108},
        "retention": retention, "hf_measured": tokenizer is not None,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", help="Local HF tokenizer.json for an additional token curve")
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer_json:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.tokenizer_json)
        tokenizer.no_padding()
        tokenizer.no_truncation()
    print(json.dumps(verify_v3_cpu_certificate(tokenizer), default=float, sort_keys=True, indent=2))
