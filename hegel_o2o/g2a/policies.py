"""Deterministic CPU actors. The only external capability passed to play is step."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from fractions import Fraction as F

from .architectures import (
    BlanketIndex, BlindClauseIndex, DependencyIndex, EvidenceLog, FlatBank, HegelTree,
    ParentOverlapIndex,
)
from .types import (
    H, INSPECT, LIFT, PATCH, PROBE, REBIND, VERIFY, Action, Reply, affine,
)


UNOPTIMIZED_REACTIVE = "graph_cache_reactive_lift_unoptimized"
LIFT_CACHES = ("graph_cache_naive_lift", "graph_cache_reactive_lift", "graph_cache_patch_on_lift",
               UNOPTIMIZED_REACTIVE)
OR_CONTROLS = ("naive_blanket_invalidation", "blind_clause_1", "parent_overlap_or")
ARCHITECTURES = (
    "hegel_o2o", "graph_cache_patch", *LIFT_CACHES,
    *OR_CONTROLS, "public_value_matcher",
    "flat_rl", "r1_tool", "neutral_oracle",
    "topology_blind", "local_patch_only", "episode_reset",
)
PATCH_PRICE, LIFT_PRICE = PATCH + VERIFY, LIFT + VERIFY


class _Session:
    """Shared demand-driven search, inference and reserve accounting."""

    def __init__(self, step, memory, name):
        self.step, self.memory, self.name = step, memory, name
        self.reply = step(Action("start"))
        self.ep = self.reply.episode
        memory.begin(self.ep)
        self.index = memory if isinstance(memory, DependencyIndex) else None
        self.can_lift = name not in ("graph_cache_patch", "local_patch_only")
        self.nodes = {n.node_id: n for n in self.ep.nodes}
        self.sensors = {p.node_id: p for p in self.ep.probes
                        if not p.aggregate and p.query == self.ep.query}
        self.demand = sorted(self.ep.obligations, key=lambda o: -o.weight)

    def send(self, verb, key="", **fields):
        action = Action(verb, key, **fields)
        self.reply = self.step(action)
        self.memory.record(action, self.reply)
        return self.reply.value

    def evaluate(self, key):
        q = self.ep.query
        if self.index and (key, q) in self.index.values:
            return self.index.values[key, q]
        return self.send("evaluate", key, query=q)

    def commit(self):
        answers = {o.node_id: self.evaluate(o.node_id) for o in self.demand}
        self.send("submit", deliveries=answers)

    def trace(self, key, reserve):
        """Trace a whole support proof before assigning its demand to a source."""
        stack, seen, sources = [key], set(), []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in self.sensors:
                sources.append(node)
                continue
            dep = self.memory.lookup(node)
            if dep is None:
                if self.reply.spendable < INSPECT + reserve:
                    return ()
                dep = self.send("inspect_dep", node)
            if not dep.support_clauses:
                sources.append(node)
            stack.extend(reversed([p for c in dep.support_clauses for p in c]))
        return tuple(sources)

    def install(self, key, measured, law, *, local=False):
        # At a single setting a scalar repair serves the entire batch. Compare
        # repeated fees only when both choices give identical coverage.
        amortizes = not self.ep.single_setting or (H - self.ep.t) * PATCH_PRICE > LIFT_PRICE
        lift = self.name in LIFT_CACHES or (amortizes and not local)
        if self.name == "graph_cache_patch_on_lift":
            lift = self.send("read", key).active_mode != "schema_lift"
        if self.can_lift and lift and self.reply.spendable >= LIFT_PRICE:
            return self.send("write", key, mode="schema_lift", program_spec=law)
        if self.reply.spendable >= PATCH_PRICE:
            return self.send("write", key, mode="local_patch",
                             program_spec=measured, scope=self.ep.query)
        return False

    def clamped(self):
        key = self.demand[0].node_id
        if self.send("read", key).active_mode == "schema_lift":
            self.commit()
            return
        base = next(p for p in self.ep.probes if p.node_id == key and p.query == self.ep.clamp)
        r = self.send("observe", probe_id=base.probe_id)
        release = next((p for p in self.ep.probes if p.query != base.query), None)
        price = LIFT_PRICE if self.can_lift else PATCH_PRICE
        if release is None or release.cost + price > self.reply.spendable:
            self.send("abstain")
            return
        y = self.send("observe", probe_id=release.probe_id)
        gain = (y - r) / (release.query - base.query)
        bias = r - gain * base.query
        self.install(key, gain * self.ep.query + bias, affine(gain, bias))
        self.commit()

    def quarantine(self, source):
        if self.index:
            self.index.quarantine({source}, set(self.sensors))
        # Unstructured actors can also prove a fallback explicitly using their
        # current working evidence, without any automatic graph propagation.
        def supported(key):
            if key in self.sensors:
                return key != source
            dep = self.memory.lookup(key)
            return dep is not None and any(all(supported(p) for p in clause)
                                           for clause in dep.support_clauses)

        for ob in self.demand:
            key = ob.node_id
            if self.index:
                choices = self.index.alternatives(key)
            else:
                dep = self.memory.lookup(key)
                if dep is None or len(dep.support_clauses) < 2:
                    continue
                choices = tuple(i for i, clause in enumerate(dep.support_clauses)
                                if all(supported(p) for p in clause))
            if choices and self.reply.spendable >= REBIND:
                if self.send("read", key).active_clause_idx not in choices:
                    self.send("rebind", key, clause_idx=choices[0])

    def localized(self, key):
        if self.name in LIFT_CACHES or not self.can_lift:
            return False
        witness = next((p for p in self.ep.probes
                        if p.node_id == key and p.query != self.ep.query), None)
        if witness is None or self.reply.spendable < witness.cost + PATCH_PRICE:
            return False
        # Only test the range of an already deployed generalization. A persistent
        # scope retains the expression and the two paid measurements.
        if isinstance(self.memory, HegelTree) and key in self.memory.scopes:
            self.send("observe", probe_id=witness.probe_id)
            return self.memory.corroborates(key, witness.query)
        if self.send("read", key).active_mode != "schema_lift":
            return False
        # These policies install affine sensor laws with the public intercept.
        # Extrapolate the installed prediction locally, then buy the witness.
        bias = self.nodes[key].offset
        gain = (self.evaluate(key) - bias) / self.ep.query
        prediction = gain * witness.query + bias
        return self.send("observe", probe_id=witness.probe_id) == prediction

    def monitor(self, key):
        p = self.sensors.get(key)
        if p is None or self.reply.spendable < p.cost:
            return False
        if (self.name == "graph_cache_naive_lift"
                and self.send("read", key).active_mode == "schema_lift"):
            return False
        predicted = self.evaluate(key)
        observed = self.send("observe", probe_id=p.probe_id)
        if observed == predicted:
            return False
        return self.correct(key, observed)

    def correct(self, key, observed):
        self.quarantine(key)
        b = self.nodes[key].offset
        law = affine((observed - b) / self.ep.query, b)
        accepted = self.install(key, observed, law, local=self.localized(key))
        if accepted and self.index:
            self.index.quarantine(set(), set(self.sensors))
        return accepted

    def search(self):
        # Skip the whole search only while public demand has stayed fixed.
        # The naive cache retains its per-source rule in monitor().
        if (self.index and self.can_lift and not self.index.demand_changed
                and self.name not in ("graph_cache_naive_lift", UNOPTIMIZED_REACTIVE)
                and any(self.send("read", k).active_mode == "schema_lift" for k in self.sensors)):
            return
        weights = Counter()
        for ob in self.demand:
            for key in self.trace(ob.node_id, PROBE + PATCH_PRICE):
                weights[key] += ob.weight
        for key, _ in weights.most_common():
            if self.monitor(key):
                break

    def blind(self):
        # A detectable response to a prior repair is enough to avoid a
        # second unnecessary installation on successful twin orientations.
        keys = list(self.sensors)
        offset = (self.ep.t - 1) % len(keys)
        for key in keys[offset:] + keys[:offset]:
            if self.memory.responsive and key not in self.memory.responsive:
                continue
            before = [self.evaluate(o.node_id) for o in self.demand]
            if self.monitor(key):
                if before != [self.evaluate(o.node_id) for o in self.demand]:
                    self.memory.responsive.add(key)
                break

    def adapt(self):
        if self.ep.clamp is not None:
            self.clamped()
            return
        if self.name == "public_value_matcher":
            self.memory.search(self)
        elif self.ep.t == 0:
            # Public nominal commissioning. Only memories that survive the
            # episode boundary spend commissioning budget on topology.
            if self.name != "episode_reset" and (self.index or isinstance(self.memory, FlatBank)):
                for ob in self.demand:
                    self.trace(ob.node_id, F())
        elif self.name == "topology_blind":
            self.blind()
        else:
            if self.index:
                for ob in self.demand:
                    self.evaluate(ob.node_id)
            self.search()
        self.commit()


def play(step: Callable[[Action], Reply], name: str, *, top_k=4) -> None:
    """Run a policy to completion without exposing the simulator to the actor."""
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}")
    if name == "public_value_matcher":
        from .benchmark import PublicValueMatcher

        memory = PublicValueMatcher()
    elif name == "flat_rl":
        memory = FlatBank(top_k)
    elif name in ("r1_tool", "topology_blind"):
        memory = EvidenceLog()
        memory.responsive = set()
    elif name == "naive_blanket_invalidation":
        memory = BlanketIndex()
    elif name == "blind_clause_1":
        memory = BlindClauseIndex()
    elif name == "parent_overlap_or":
        memory = ParentOverlapIndex()
    elif name.startswith("graph_cache_") or name == "neutral_oracle":
        memory = DependencyIndex()
    else:
        memory = HegelTree()
    for _ in range(H):
        if name == "episode_reset":
            memory = HegelTree()
        _Session(step, memory, name).adapt()


def run_world(world, name, *, top_k=4, counts=None):
    """Host driver. Scores, audit counts and private states never enter play."""
    from .env import NeutralPersistentEnv

    env = NeutralPersistentEnv(world)

    def step(action):
        reply = env.step(action)
        if counts is not None:
            counts[action.verb] += 1
            if action.verb == "evaluate" and action.query != reply.episode.query:
                counts["synthetic_evaluate"] += 1
            if action.verb == "observe" and reply.episode.clamp is None:
                probe = next(p for p in reply.episode.probes if p.probe_id == action.probe_id)
                if probe.query != reply.episode.query:
                    counts["scope_witness"] += 1
            if action.verb == "write" and reply.value:
                counts[action.mode] += 1
            if action.verb == "rebind" and reply.value:
                counts["accepted_rebind"] += 1
        return reply

    play(step, name, top_k=top_k)
    return tuple(env.scores)
