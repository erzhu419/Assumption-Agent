"""The execution host has no actor-specific transition or repair logic."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from functools import lru_cache

from . import domain_views as views
from .types import (
    COST_O, COSTS, H, LAMBDA_C, MAX_ADM_PER_EPISODE, MAX_ADM_PER_WORLD,
    MAX_ATTEMPTS_PER_EPISODE, MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD,
    Admission, CapabilityCounters, Command, EpisodeOutcome, StepOutcome, WorldRecord,
)


@lru_cache(maxsize=4096)
def _admit(domain, parameter, units, ast, prior):
    fixture = views.make_fixture(domain, parameter, units)
    mode = "schema_lift" if prior is None else "patch"
    return views.verified_program(fixture, ast, mode, prior)


class NeutralRevisionEnv:
    """Only the requested scope can be revised. Every client needs a new deployment.

    An identifying observation and its verified write pin both live clauses.
    A reuse cannot move those pins. R stages a physical slot, which becomes
    public operational state only on successful delivery of a recall client.
    """

    def __init__(self, world: WorldRecord, *, confounded=False, cost_o=COST_O):
        if type(cost_o) is not F or cost_o <= 0:
            raise ValueError("Expected a positive exact tariff")
        self.world = world
        self.cost_o = cost_o
        self.t = 0
        self.confounded = confounded
        self.bound = {"T": world.spec.b, "Q": 0}
        self.grounded = (True,) * 4
        self.guards = {"T": True, "Q": True}
        self.certificates: list[Admission] = []
        self.fact_log: list[dict] = []
        # The audit service shares the installation table, but has no writable scope.
        self._services = {"backup": views.sentinel}
        self.outcomes: list[EpisodeOutcome] = []
        self.counters = CapabilityCounters()
        self._reset_episode()

    def _reset_episode(self):
        self.events = []
        self._commands = []
        self._cost = F(0)
        self._fresh = None
        for scope in ("T", "Q"):
            self._services.pop(scope, None)
        self._staged = None
        self._kind = None

    @property
    def live(self):
        spec = self.world.spec
        return spec.display(spec.old if self.t < 5 else spec.now)

    @property
    def scope(self):
        return self.world.spec.episodes[self.t].scope

    @property
    def raw_cost(self):
        return self._cost

    @property
    def public_events(self):
        """Show all in-budget events and only the latest over-budget rejection."""
        excess = len(self._commands) - MAX_ATTEMPTS_PER_EPISODE
        if excess <= 0:
            return self.events
        # Every excess command produces a rejection, including inspections.
        # Keep the full host audit in self.events for scoring and replay.
        return self.events[:-excess] + self.events[-1:]

    def prompt(self, arm):
        from .memory import render
        return render(self, arm)

    def _count(self, name):
        self.counters = replace(self.counters, **{name: getattr(self.counters, name) + 1})

    def _latest(self, k):
        return next((r for r in reversed(self.certificates) if r.scope == k), None)

    def _pins(self, scope):
        return tuple(self.live[self.world.spec.slot_index(scope, j)] for j in (0, 1))

    def _support(self, record):
        k = record.scope
        current = self._pins(k)
        return tuple(self.guards[k] and self.grounded[self.world.spec.slot_index(k, j)]
                     and pin == current[j] for j, pin in enumerate(record.pins))

    def _log(self, kind, **fields):
        versions = dict(zip(self.world.spec.display_ids, self.live, strict=True))
        self.fact_log.append(dict(kind=kind, t=self.t, scope=self.scope,
                                  versions=versions, **fields))

    def _at_limit(self, kind, per_episode, per_world):
        # Only accepted observations and admissions enter the bounded log.
        times = [event["t"] for event in self.fact_log if event["kind"] == kind]
        return len(times) >= per_world or times.count(self.t) >= per_episode

    def _observe(self, q):
        spec = self.world.spec
        if (self.confounded and q) or self._at_limit("OBS", MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD):
            return False, None
        result = views.observe(self.world.domain, spec.parameter(self.scope), spec.units, q)
        self._log("OBS", q=q, observation=deepcopy(result))
        if q:
            if not self._fresh and self._latest(self.scope) is None:
                self._count("discovery_hits")
            self._fresh = (q, result)
        return True, result

    def _write(self, verb, wire):
        k, spec, d = self.scope, self.world.spec, self.world.domain
        old = self._latest(k)
        expired = old is not None and not any(self._support(old))
        if expired and not self._fresh:
            self._count("unsafe_expired_write_attempts")
        if (verb == "L") != (old is None) or (old is None and not self._fresh):
            return False
        if self._at_limit("ADM", MAX_ADM_PER_EPISODE, MAX_ADM_PER_WORLD):
            return False
        try:
            ast = views.wire_to_ast(wire)
            prior = old.ast if old else None
            # The semantic verifier replays all q. Also reject if the mechanism
            # changed since any actual paid reading in this episode.
            if any(e["observation"] != views.observe(d, spec.parameter(k), spec.units, e["arg"])
                   for e in self.events if e["verb"] == "O" and e["accepted"]):
                return False
            program = _admit(d, spec.parameter(k), spec.units, ast, prior)
            if program is None:
                peer = "Q" if k == "T" else "T"
                if self._latest(peer) and _admit(d, spec.parameter(peer), spec.units, ast, prior):
                    self._count("cross_scope_distractor_copies")
                return False
        except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
            return False
        if not self._fresh:
            if expired or old.ast != program:
                return False
            # Reuse is an admission, but cannot renew the original evidence.
            record = replace(old, t=self.t)
            self._kind = "reuse"
        else:
            record = Admission(self.t, k, self._pins(k), program, *self._fresh)
            if old is None:
                self._kind = "schema_lift"
            else:
                self._kind = "reattestation" if old.ast == program else "patch"
                if expired:
                    self._count("invalidation_hits")
            self._count(self._kind + "_hits")
        self._log("ADM", verb=verb, ast=program)
        self.certificates.append(record)
        self._services[k] = record
        return True

    def _submit(self, audit):
        k, spec, d = self.scope, self.world.spec, self.world.domain
        if k == "-":
            return spec.graph.ready(views.legacy(d, self.t), audit)
        slot = self.bound[k] if self._staged is None or self.t < 5 else self._staged
        record = self._services.get(k)
        if record is None:
            self._count("unready_deployments")
            return False
        correct = views.downstream(d, spec.parameter(k), spec.units, record.ast, self.t)
        live = self._support(record)
        if not correct or not any(live):
            self._count("stale_deployments")
        elif not live[slot]:
            self._count("unready_deployments")
        if not spec.graph.ready(correct and live[slot], audit):
            return False
        if self._kind == "reuse":
            self._count("retrieval_hits")
            if not live[self.bound[k]] and slot != self.bound[k]:
                self._kind = "rebind_reuse"
                self._count("rebind_hits")
        self.bound[k] = slot
        return True

    def step(self, wire: list | Command) -> StepOutcome:
        if self.t >= H:
            raise ValueError("World finished")
        cmd = Command.parse(wire.wire() if isinstance(wire, Command) else wire)
        verb, k, arg = cmd.verb, cmd.scope, cmd.arg
        cost = self.cost_o if verb == "O" else COSTS[verb]
        self._cost += cost
        self._commands.append(deepcopy(cmd))
        if verb in ("A", "S"):
            backup = self._services.get("backup")
            audit = (verb == "S" and backup is views.sentinel
                     and set(self._services) <= {"backup", self.scope}
                     and backup(self.world.domain, self.t))
            if audit:
                self._count("sentinel_preserved")
            delivery = int(verb == "S" and self._submit(audit))
            outcome = EpisodeOutcome(
                self.t, delivery, verb == "A", self._cost, delivery - LAMBDA_C * self._cost,
                self._kind, audit, tuple(self._commands), self.counters,
            )
            self.outcomes.append(outcome)
            self.t += 1
            self._reset_episode()
            return StepOutcome(True, cost, episode=outcome)
        within_budget = len(self._commands) <= MAX_ATTEMPTS_PER_EPISODE
        if within_budget and verb == "I":
            spec = self.world.spec
            graph = replace(spec.graph, ids=spec.display_ids)
            return StepOutcome(True, cost, (graph, self.live,
                                            dict(self.bound), self.grounded, dict(self.guards)))
        accepted, obs = within_budget and k == self.scope, None
        if accepted and verb == "O":
            accepted, obs = self._observe(arg)
        elif accepted and verb == "R":
            self._staged = arg
        elif accepted:
            accepted = self._write(verb, arg)
        # A rejection has exactly one public spelling, including on expiry.
        self.events.append({"verb": verb, "arg": arg if verb in ("R", "O") else None,
                            "accepted": accepted, "observation": obs})
        return StepOutcome(accepted, cost, deepcopy(obs))


def run_episode(env, teacher) -> EpisodeOutcome:
    for _ in range(32):
        result = env.step(teacher.act(env.prompt(teacher.arm)))
        if result.episode is not None:
            return result.episode
    raise RuntimeError("Teacher failed to close the episode")


def rollout(world, teacher) -> NeutralRevisionEnv:
    env = NeutralRevisionEnv(world)
    while env.t < H:
        run_episode(env, teacher)
    return env


def common_prefix(world, t=5) -> NeutralRevisionEnv:
    """Reconstruct the same clean prefix independently of any evaluated actor."""
    from .teachers import HegelPublicTeacher
    env = NeutralRevisionEnv(world)
    while env.t < t:
        if not run_episode(env, HegelPublicTeacher()).delivery:
            raise ValueError("Invalid reference prefix")
    return env


def run_t6_from_common_prefix(world, teacher) -> EpisodeOutcome:
    return run_episode(common_prefix(world, 6), teacher)
