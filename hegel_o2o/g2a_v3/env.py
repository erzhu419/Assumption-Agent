"""CPU interpreter for one neutral eight-episode world.

The host owns the world, execution journal and scores. The actor receives only
immutable replies. No command text or executable syntax reaches persistent memory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from fractions import Fraction as F
from typing import Union

from hegel_o2o.manifest import SplitCustodyError

from .types import (
    ABSTAIN, ABSTAIN_CREDIT, INSPECT, K, LAMBDA_C, LIFT, NOMINAL, PATCH, PROBE,
    REBIND, STALE_PENALTY, SUBMIT, VERIFY, Deployment, EpisodeSpec, Law, Point,
    Probe, PublicEpisode, Reply, Score, Split, World,
)


MAX_PRIMITIVE_CALLS = 32
MAX_MODEL_DECISIONS = 24
MAX_PROMPT_TOKENS = 1152
_MAX_DIGITS = 12

Expr = Union[str, F, tuple[str, "Expr", "Expr"]]


@dataclass(frozen=True)
class Command:
    op: str
    ids: tuple[int, ...] = ()
    query: F | None = None
    program: Expr | None = None
    index: int | None = None


def _integer(text: str) -> int:
    if len(text.removeprefix("-")) > _MAX_DIGITS:
        raise ValueError(f"Integer exceeds {_MAX_DIGITS} digits")
    return int(text)


def _number(value) -> F:
    if type(value) is int:
        return F(value)
    if type(value) is str:
        match = re.fullmatch(r"(-?[0-9]+)(?:/([0-9]+))?", value)
        if not match:
            raise ValueError("Expected exact rational string")
        try:
            return F(_integer(match[1]), _integer(match[2] or "1"))
        except ZeroDivisionError as exc:
            raise ValueError("Zero denominator") from exc
    raise ValueError("Expected integer or exact rational string")


def _expression(obj, depth=0) -> tuple[Expr, int]:
    """Parse a tiny bounded polynomial language and compute a degree bound."""
    if depth > 8:
        raise ValueError("Expression too deep")
    if obj == "x":
        return "x", 1
    if type(obj) is not list:
        return _number(obj), 0
    if len(obj) != 3 or obj[0] not in ("+", "-", "*", "/"):
        raise ValueError("Expected a binary arithmetic expression")
    op = obj[0]
    left, dl = _expression(obj[1], depth + 1)
    right, dr = _expression(obj[2], depth + 1)
    if op == "/" and (type(right) is not F or not right):
        raise ValueError("Division requires a nonzero scalar")
    degree = dl + dr if op == "*" else max(dl, dr)
    if degree > 3:
        raise ValueError("Maximum polynomial degree is three")
    return (op, left, right), degree


def execute(expr: Expr, x: F) -> F:
    """Evaluate a parsed expression with exact arithmetic only."""
    if expr == "x":
        return x
    if not isinstance(expr, tuple):
        return F(expr)
    op, left, right = expr
    a, b = execute(left, x), execute(right, x)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b
    raise ValueError("Unknown operator")


def parse_command(wire: str) -> Command:
    """Accept one bounded ASCII JSON command. No Python evaluation or floats."""
    if type(wire) is not str or not wire.isascii() or len(wire) > 512:
        raise ValueError("Expected at most 512 ASCII bytes")
    obj = json.loads(wire, parse_int=_integer)
    if type(obj) is not list or not obj or type(obj[0]) is not str:
        raise ValueError("Expected a JSON command array")
    op, *args = obj
    if op in ("S", "A") and not args:
        return Command(op)
    ids = tuple(args if op == "I" else args[:1])
    if not ids or any(type(k) is not int or not 0 <= k <= 99 for k in ids):
        raise ValueError("Expected integer node IDs in 00..99")
    if op == "I" and len(ids) <= 6 and len(set(ids)) == len(ids):
        return Command(op, ids)
    if op in ("E", "V") and len(args) == 1:
        return Command(op, ids)
    if len(args) == 2:
        arg = args[1]
        if op in ("E", "O"):
            return Command(op, ids, query=_number(arg))
        if op == "P":
            return Command(op, ids, program=_number(arg))
        if op == "L":
            expr, _ = _expression(arg)
            return Command(op, ids, program=expr)
        if op == "R" and type(arg) is int and arg >= 0:
            return Command(op, ids, index=arg)
    raise ValueError("Unknown command, invalid arity or argument")


def task_b(held: F, stale: F, cost: F, abstain: bool = False, backed: bool = False) -> F:
    """Task B after *all* raw costs, including the terminal action."""
    if abstain:
        gross = ABSTAIN_CREDIT if backed else F()
    else:
        gross = held - STALE_PENALTY * stale
    return gross - LAMBDA_C * cost


@dataclass(frozen=True)
class AuditEntry:
    """One host event. A missing wire denotes opening an episode."""

    t: int
    wire: str | None
    reply: Reply | None
    score: Score | None = None
    error: str | None = None


@dataclass(frozen=True)
class Version:
    """V exposes the active mechanism. A patch hides its underlying lift."""

    law: Law | None
    patch: Point | None
    active_mode: str
    binding: int


def _verify(expr: Expr, spec: EpisodeSpec) -> Law | None:
    # General-law verification is separate from the scoped exception demand.
    # Four distinct inputs separate every polynomial admitted by the parser.
    suite = (spec.public.query, *spec.verification)
    if len(set(suite)) < 4:
        raise ValueError("Non-separating verification suite")
    a, b = spec.law
    if any(execute(expr, x) != a * x + b for x in suite):
        return None
    intercept = execute(expr, F())
    return execute(expr, F(1)) - intercept, intercept


def _grounded(ep: PublicEpisode, index: int) -> bool:
    if not ep.clauses:
        return index == 0
    return (0 <= index < len(ep.clauses)
            and all(d in ep.grounded for d in ep.clauses[index]))


def _clamp_backed(r: Reply) -> bool:
    # The bias is public. At x=0 every slope produces the same signal, so
    # a nonzero demand cannot be identified from this restricted menu.
    ep = r.episode
    return (ep.clamp == 0 and ep.query != 0 and ep.bias != 0
            and any(p.k == K for p in r.observed)
            and all(p.query == ep.clamp for p in ep.probes))


def _score(spec: EpisodeSpec, r: Reply) -> Score:
    ep = r.episode
    cost = ep.budget - r.remaining
    if r.op == "A":
        backed = _clamp_backed(r)
        return Score(task_b(F(), F(), cost, True, backed), F(), cost, F(), backed)
    deployed = r.deployment
    commissioned = ep.t != 0 or all(k in r.inspected for k in (ep.relays or (K,)))
    ready = (commissioned and _grounded(ep, deployed.binding)
             and all(p in r.observed for p in ep.required))
    correct = sum(deployed.evaluate(x) == spec.truth(x) for x in spec.held_out)
    accuracy = F(correct, len(spec.held_out))
    held = accuracy if ready else F()
    stale = 1 - accuracy if deployed.law != NOMINAL else F()
    return Score(task_b(held, stale, cost), held, cost, stale)


def _probe(ep: PublicEpisode, k: int, q: F) -> Probe:
    probes = [p for p in ep.probes if (p.k, p.query) == (k, q)]
    if len(probes) != 1:
        raise ValueError("Unknown or ambiguous probe")
    return probes[0]


def probe_value(spec: EpisodeSpec, probe: Probe) -> F | tuple[tuple[int, F], ...]:
    """Evaluate an offered observation for both execution and counterfactual audits."""
    if probe.k == K or probe.k in spec.public.relays:
        return spec.truth(probe.query)
    return dict(spec.telemetry)[probe.k]


def _price(cmd: Command, ep: PublicEpisode, probe: Probe | None) -> F:
    if cmd.op == "I":
        return INSPECT * len(cmd.ids)
    if cmd.op == "E":
        return F() if cmd.query in (None, ep.query) else PROBE
    if cmd.op == "O":
        return probe.cost
    return {"V": F(), "P": VERIFY + PATCH, "L": VERIFY + LIFT,
            "R": REBIND, "A": ABSTAIN, "S": SUBMIT}[cmd.op]


class NeutralV3Env:
    """Execute a fixed TRAIN fixture. Actor replies never contain scores."""

    def __init__(self, world: World, *, allow_dev: bool = False):
        if world.split is not Split.TRAIN and not (allow_dev is True and world.split is Split.DEV):
            raise SplitCustodyError("The CPU reference accepts TRAIN fixtures only")
        self._episodes = world.episodes
        self._open = False
        self._audit: tuple[AuditEntry, ...] = ()
        self.scores: list[Score] = []
        self.reply: Reply | None = None

    @property
    def audit(self) -> tuple[AuditEntry, ...]:
        return self._audit

    def begin_episode(self) -> Reply:
        if self._open:
            raise RuntimeError("Episode already open")
        if len(self.scores) >= len(self._episodes):
            raise RuntimeError("World complete")
        self._spec = self._episodes[len(self.scores)]
        ep = self._spec.public
        # A new reply deliberately carries only persistent deployed state.
        # No terminal feedback, observed probes, inspections or receipts cross.
        previous = self.reply.deployment if self.reply else Deployment()
        self.reply = Reply(ep, replace(previous, patch=None), ep.budget)
        self._audit += (AuditEntry(ep.t, None, self.reply),)
        self.primitive_calls = 1  # The host's start call.
        self.model_decisions = 0
        self._open = True
        return self.reply

    def step(self, wire: str) -> Reply:
        if not self._open:
            raise RuntimeError("No open episode")
        t = self._spec.public.t
        try:
            if self.model_decisions >= MAX_MODEL_DECISIONS:
                # Exhausting nonterminal turns still permits one terminal A/S settlement.
                cmd = parse_command(wire)
                if cmd.op not in ("A", "S"):
                    raise ValueError("Model decision limit exceeded")
            else:
                self.model_decisions += 1  # Malformed commands also consume a turn.
                cmd = parse_command(wire)
            # Batched inspections expand per node. Bare S evaluates the single
            # demand before submission. Reserve an abstention after nonterminals.
            calls = len(cmd.ids) if cmd.op == "I" else 2 if cmd.op == "S" else 1
            if self.primitive_calls + calls + int(cmd.op not in ("A", "S")) > MAX_PRIMITIVE_CALLS:
                raise ValueError("Primitive call limit exceeded")
            # Validation must leave the terminal primitive available. A paid
            # negative verifier reply is still an executed, charged primitive.
            r = self._apply(cmd)
            self.primitive_calls += calls
        except ValueError as exc:
            raw = wire if type(wire) is str else repr(wire)
            self._audit += (AuditEntry(t, raw, None, error=str(exc)),)
            raise
        score = None
        if r.op in ("S", "A"):
            score = _score(self._spec, r)
            self.scores.append(score)
            self._open = False
        self.reply = r
        self._audit += (AuditEntry(t, wire, r, score),)
        return r

    def _apply(self, cmd: Command) -> Reply:
        r = self.reply
        ep = r.episode
        op = cmd.op
        k = cmd.ids[0] if cmd.ids else None
        if op in ("E", "V", "L", "P", "R") and k != K:
            raise ValueError("Only the target mechanism is addressable")
        deployed = r.deployment
        observed, inspected, receipts = r.observed, r.inspected, r.receipts
        probe = _probe(ep, k, cmd.query) if op == "O" else None
        cost = _price(cmd, ep, probe)
        reserve = F() if op in ("A", "S") else ABSTAIN
        if cost + reserve > r.remaining:
            raise ValueError("Insufficient episode budget")
        value = None
        if op == "I":
            topology = {i: () for i, _ in ep.dv}
            topology.update({i: ((K,),) for i in ep.relays})
            topology[K] = ep.clauses
            if any(i not in topology for i in cmd.ids):
                raise ValueError("Unknown dependency node")
            value = tuple((i, topology[i]) for i in cmd.ids)
            inspected = tuple(sorted(set(inspected).union(cmd.ids)))
        elif op == "E":
            q = ep.query if cmd.query is None else cmd.query
            probe = Probe(k, q, cost)
            value = deployed.evaluate(q)
        elif op == "V":
            value = Version(None if deployed.patch else deployed.law,
                            deployed.patch, deployed.active_mode, deployed.binding)
        elif op == "O":
            value = probe_value(self._spec, probe)
            if probe not in observed:
                observed += (probe,)
        elif op in ("P", "L"):
            clamped = ep.clamp is not None and all(p.query == ep.clamp for p in observed)
            if op == "P":
                q = ep.query
                value = (not clamped or q == ep.clamp) and cmd.program == self._spec.truth(q)
                if value:
                    deployed = replace(deployed, patch=(q, cmd.program))
                    receipts += (f"{K} P({q},{cmd.program})",)
            else:
                law = None if clamped else _verify(cmd.program, self._spec)
                value = law is not None
                if value:
                    deployed = replace(deployed, law=law, patch=None)
                    receipts += (f"{K} L({law[0]},{law[1]})",)
        elif op == "R":
            # Fail over only to the canonical surviving branch. An arbitrary
            # choice among equivalent healthy branches would store a free bit.
            first = next((i for i in range(len(ep.clauses)) if _grounded(ep, i)), None)
            value = not _grounded(ep, deployed.binding) and cmd.index == first
            if value:
                deployed = replace(deployed, binding=cmd.index)
                receipts += (f"{K} R({cmd.index})",)
        return Reply(ep, deployed, r.remaining - cost, receipts, op, value, probe,
                     inspected, observed)
