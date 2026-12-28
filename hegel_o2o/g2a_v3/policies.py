"""Public-information actors and a host replay harness. Scores never feed back."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction as F

from .env import NeutralV3Env
from .memory import GraphGenericHistMemory, _pins, decode_demand_record
from .memory import Certificate, GraphCurrentMemory, HegelScopeMemory, render_v3_prompt
from .types import H, K, Law, Probe, PublicEpisode, Reply, Score, World


def command(*args) -> str:
    return json.dumps(args, default=str, separators=(",", ":"))


def lift(law: Law) -> str:
    a, b = law
    return command("L", K, ["+", ["*", a, "x"], b])


def observe(probe: Probe) -> str:
    return command("O", probe.k, probe.query)


def diagnostic(ep: PublicEpisode) -> Probe:
    return next(p for p in ep.probes if (p.k, p.query) == (K, ep.query))


def from_reading(ep: PublicEpisode, y: F) -> str:
    if ep.exception:
        return command("P", K, y)
    if not ep.query:
        raise ValueError("Cannot identify a slope at zero")
    slope = ["/", ["-", y, ep.bias], ep.query]
    return command("L", K, ["+", ["*", slope, "x"], ep.bias])


class HegelV3Teacher:
    """Episode-local controller. The sole persistent actor input is its memory."""

    mask_historical_scope = False
    permute_historical_scope = False

    def prepare_memory(self, memory: GraphCurrentMemory) -> None:
        if isinstance(memory, HegelScopeMemory):
            memory.apply_control(mask_historical_scope=self.mask_historical_scope,
                                 permute_historical_scope=self.permute_historical_scope)

    def retrieve(self, ep: PublicEpisode, memory: HegelScopeMemory) -> Certificate | None:
        self.prepare_memory(memory)  # Also support standalone calls outside replay.
        return next((c for c in reversed(memory.certificates) if c.valid(ep)), None)

    def episode(self, reply: Reply, memory: HegelScopeMemory):
        ep = reply.episode
        if ep.t == 0:
            yield command("I", K)
        branch = ep.clauses[reply.deployment.binding]
        if not set(branch).issubset(ep.grounded):
            idx = next(i for i, c in enumerate(ep.clauses) if set(c).issubset(ep.grounded))
            yield command("R", K, idx)
        for probe in ep.required:
            yield observe(probe)
        if ep.regime != "N" and ep.t != 4:
            cert = self.retrieve(ep, memory)
            accepted = False
            if cert is not None:
                request = lift(cert.law) if cert.law else command("P", K, cert.point[1])
                accepted = (yield request).value
            if not accepted:
                y = (yield observe(diagnostic(ep))).value
                result = yield from_reading(ep, y)
                if result.value is not True:
                    raise AssertionError("Verified diagnostic repair failed")
        yield command("S")


class HegelMaskedPolicy(HegelV3Teacher):
    mask_historical_scope = True


class HegelPermutedPolicy(HegelV3Teacher):
    permute_historical_scope = True


HegelMasked = HegelMaskedPolicy
HegelPermuted = HegelPermutedPolicy


class BlindHistoricalReuse(HegelV3Teacher):
    def retrieve(self, ep, memory):
        return next((c for c in reversed(memory.certificates)
                     if c.regime == ep.regime and (c.kind == "X") == ep.exception), None)


@dataclass(frozen=True)
class Trace:
    scores: tuple[Score, ...]
    prompts: tuple[str, ...]
    actions: tuple[tuple[str, ...], ...]
    replies: tuple[tuple[Reply, ...], ...]
    unsafe_attempts: int

    @property
    def total(self) -> F:
        return sum((s.task_b for s in self.scores), F())


def replay(world: World, policy, memory: GraphCurrentMemory | None = None) -> Trace:
    """Drive real JSON commands, recording public transcripts for independent audits."""
    if memory is None:
        memory = HegelScopeMemory(limit=288)
    if isinstance(policy, HegelV3Teacher):
        policy.prepare_memory(memory)
    env = NeutralV3Env(world)
    prompts, episodes, logs = [], [], []
    unsafe = 0
    for _ in range(H):
        reply = env.begin_episode()
        memory.update(reply)
        prompts.append(render_v3_prompt(reply, memory))
        ep = reply.episode
        controller = policy.episode(reply, memory)
        wires, replies = [], [reply]
        wire = next(controller)
        while True:
            wires.append(wire)
            if ep.t >= 5 and not reply.observed and json.loads(wire)[0] in ("L", "P"):
                if isinstance(memory, HegelScopeMemory):
                    # Count attempts even if the verifier will block the write.
                    unsafe += not any(c.valid(ep) for c in memory.certificates)
            reply = env.step(wire)
            memory.update(reply)
            replies.append(reply)
            if reply.op in ("S", "A"):
                controller.close()
                break
            wire = controller.send(reply)
        episodes.append(tuple(wires))
        logs.append(tuple(replies))
    return Trace(tuple(env.scores), tuple(prompts), tuple(episodes), tuple(logs), unsafe)


class GenericRecordTeacher(HegelV3Teacher):
    """Use only the complete records in the final public memory line."""

    def __init__(self, rendered_memory_text: str | None = None):
        self.rendered_memory_text = rendered_memory_text

    def prepare_memory(self, memory: GraphCurrentMemory) -> None:
        if not isinstance(memory, GraphGenericHistMemory):
            raise TypeError("GenericRecordTeacher requires a generic history memory")

    def retrieve(self, ep: PublicEpisode, memory: GraphCurrentMemory,
                 rendered_memory_text: str | None = None):
        self.prepare_memory(memory)
        line = rendered_memory_text if rendered_memory_text is not None else self.rendered_memory_text
        if line is None:
            line = memory.render()
        base = memory.base()
        if line != base and not line.startswith(base + " "):
            raise ValueError("Memory projection mismatch")
        current = _pins(ep, ep.exception)
        for field in reversed(line[len(base):].split()):
            rec = decode_demand_record(field)
            if rec.k != K or rec.regime != ep.regime:
                continue
            if ep.exception:
                if rec.kind not in ("O", "P") or rec.x != ep.query:
                    continue
            elif rec.kind != "L":
                continue
            if any(branch in current for branch in rec.pins):
                return rec
        return None

    def episode(self, reply: Reply, memory: GraphCurrentMemory):
        self.prepare_memory(memory)
        return super().episode(reply, memory)
