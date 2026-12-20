"""One online decision path for arena controls and cached trajectory anchors."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import hypot, inf, isfinite
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from hegel_machine.cognition.m13_contracts import PolicyContract
from hegel_machine.cognition.m13_observation_design import ProspectiveRisk

from .adapters.execution import Action, Expansion, KinematicLimits
from .adapters.scene import PolicyMemory, Scene
from .predicate_dsl import DrivingPredicate
from .theory_graph import DrivingTheoryGraph


@dataclass(frozen=True)
class LocalSupport:
    center: tuple[float, ...]
    radii: tuple[float, ...]

    def __post_init__(self):
        if (not self.center or len(self.center) != len(self.radii)
                or not all(map(isfinite, self.center)) or not all(0 < r < inf for r in self.radii)):
            raise ValueError("Expected finite local support with positive radii")

    def distance(self, point: tuple[float, ...]) -> float:
        return hypot(*((x - c) / r for x, c, r in zip(point, self.center, self.radii)))


@dataclass(frozen=True)
class KnowledgeGuard:
    dimensions: tuple[str, ...]
    supports: tuple[LocalSupport, ...]
    enter: float = .7
    exit: float = .9

    def __post_init__(self):
        if (not 0 < self.enter <= self.exit <= 1 or not self.supports
                or len(set(self.dimensions)) != len(self.dimensions)
                or any(len(s.center) != len(self.dimensions) for s in self.supports)):
            raise ValueError("Invalid support dimensions or thresholds")

    def assess(self, z_hat: Mapping[str, float], was_active: bool = False) -> str:
        point = tuple(z_hat.get(d) for d in self.dimensions)
        if any(x is None or not isfinite(x) for x in point):
            return "OUT"
        # The union has holes. No convex interpolation between local supports.
        distance = min(s.distance(point) for s in self.supports)
        if distance <= (self.exit if was_active else self.enter):
            return "ACTIVE"
        return "GRAY" if distance <= 1 else "OUT"


@dataclass(frozen=True)
class Rule:
    decision_id: str
    guard: KnowledgeGuard
    allowed: frozenset[str]
    predicate: DrivingPredicate
    risk: Callable[[Mapping[str, float], Scene], ProspectiveRisk]
    policy: PolicyContract | None = None

    def __post_init__(self):
        object.__setattr__(self, "allowed", frozenset(self.allowed))
        if not self.allowed or self.predicate.result_type is not bool:
            raise ValueError("Rules need a Boolean predicate and admissible actions")
        if self.policy is not None:
            expected = self.predicate.compile_scalar_contract().digest()
            if self.policy.support_envelope.get("decoder_digest") != expected:
                raise ValueError("Policy and predicate provenance disagree")

    def assess(self, graph: DrivingTheoryGraph, z_hat: Mapping[str, float], scene: Scene,
               history: tuple[Scene, ...], was_active: bool):
        predicate = self.predicate
        value = predicate.evaluate(scene, history)
        state = self.guard.assess(z_hat, was_active)
        if state != "ACTIVE":
            return value, state, {}
        key = self.decision_id
        chain = graph.assumptions.get(key)
        if (not value or not graph.is_eligible(key)
                or chain.predicate != f"{predicate.name}@{predicate.version}"
                or chain.sensor != predicate.sensor):
            return value, "ABSTAIN", {}
        # A different expression cannot borrow an existing version's certificate.
        decoder = predicate.compile_scalar_contract()
        registry = graph.hybrid.contracts
        if registry.get((type(decoder), predicate.name, predicate.version)) != decoder:
            return value, "ABSTAIN", {}
        if self.policy is not None:
            policy_id = self.policy.policy_id
            # A policy can be bound to the predicate or to this specific
            # local decision. A sibling decision cannot lend its policy.
            if ((policy_id != predicate.name and f"{policy_id}@{predicate.version}" != key)
                    or registry.get((PolicyContract, policy_id, predicate.version)) != self.policy):
                return value, "ABSTAIN", {}
        point = {d: z_hat[d] for d in self.guard.dimensions}
        if not self.risk(point, scene).may_deploy_passive:
            return value, "ABSTAIN", {}
        if self.policy is None:
            return value, state, {}
        try:
            scores = self.policy.action_scores(scene.public_view(), {predicate.name: float(value)},
                                               {predicate.name: 0.})
        except (KeyError, ValueError, ArithmeticError):
            return value, "ABSTAIN", {}
        return value, state, scores


@dataclass(frozen=True)
class ActionSafetyShield:
    """Deployable one-primitive clearance check using constant peer velocities."""

    limits: KinematicLimits = KinematicLimits()
    clearance: float = .5

    def __post_init__(self):
        if not 0 < self.clearance < inf:
            raise ValueError("A finite positive clearance is required")

    @staticmethod
    def _min_gap(gap, relative_speed, acceleration, duration):
        times = [0., duration]
        if acceleration > 0:
            times.append(max(0., min(duration, -relative_speed / acceleration)))
        return min(gap + t * (relative_speed + acceleration * t / 2) for t in times)

    def risk(self, action: Action, scene: Scene) -> float:
        """Maximum clearance deficit in metres, including unknown-corridor restrictions."""
        if not self.limits.feasible(scene.speed, action):
            return inf
        a, duration = action.acceleration, action.duration
        moving = min(duration, -scene.speed / a) if a < 0 else duration
        deficit = (abs(action.lateral_offset) + self.clearance - scene.lateral_clearance
                   if action.lateral_offset else 0.)
        if scene.front_gap is None:
            deficit = max(deficit, a * duration**2 / 2)
        else:
            front = self._min_gap(scene.front_gap, scene.front_speed - scene.speed, -a, moving)
            deficit = max(deficit, self.clearance - front)
        if scene.rear_gap is None:
            # Without rear coverage disallow merges and braking harder than 2 m/s².
            deficit = max(deficit, abs(action.lateral_offset), (-a - 2) * duration**2 / 2)
        else:
            rear = self._min_gap(scene.rear_gap, scene.speed - scene.rear_speed, a, moving)
            if moving < duration:
                rear = min(rear, scene.rear_gap + scene.speed * moving / 2
                           - scene.rear_speed * duration)
            deficit = max(deficit, self.clearance - rear)
        return max(0., deficit)

    def allows(self, action: Action, scene: Scene) -> bool:
        return self.risk(action, scene) == 0


class OracleSafetyShield:
    """Diagnostic only. Read a complete private rollout, never deploy this check."""

    @staticmethod
    def allows(action: Action, hidden_clearances: Callable[[Action], Sequence[float]]) -> bool:
        gaps = hidden_clearances(action)
        return bool(gaps) and all(gap > 0 for gap in gaps)


@dataclass(frozen=True)
class Decision:
    action: Action
    regime: str
    reason: str
    authorized: bool
    guards: Mapping[str, str]
    scores: Mapping[str, float]
    values: Mapping[str, bool | None]
    conflicts: tuple[str, ...] = ()


class RuntimePolicy:
    """Use one instance per episode. A0 is the highest frozen candidate score."""

    def __init__(self, rules: Sequence[Rule] = (), *, graph: DrivingTheoryGraph | None = None,
                 regime: str = "A1", shield: ActionSafetyShield = ActionSafetyShield(),
                 expansions: Sequence[Expansion] = ()):
        if regime not in {"A0", "A1", "A2", "A3"} or type(shield) is not ActionSafetyShield:
            raise ValueError("Invalid arm or nondeployable shield")
        self.rules = tuple(rules)
        self.graph = graph
        self.regime = regime
        self.shield = shield
        self.expansions = tuple(expansions)
        if (self.rules and graph is None) or len({r.decision_id for r in self.rules}) != len(self.rules):
            raise ValueError("Rules require a theory graph and distinct decision IDs")
        self.memory = PolicyMemory()

    def fork(self, memory: PolicyMemory | None = None) -> RuntimePolicy:
        """Share the theory while preserving this episode's immutable guard memory."""
        branch = copy(self)
        if memory is not None:
            branch.memory = memory
        return branch

    def _fallback(self, scene: Scene) -> Action:
        """Independent minimum-deficit longitudinal fallback with least-effort ties."""
        controls = (Action(f"fallback/{a}", a) for a in (0., -1., -2., -4., -6., -8., 1., 2., 3.))
        return min(controls, key=lambda c: (self.shield.risk(c, scene), abs(c.acceleration)))

    def __call__(self, z_hat: Mapping[str, float], candidates: Sequence[Action],
                 scene: Scene, *, preferred: str | None = None) -> Decision:
        """An unscoped comparator may nominate one primitive, never override a rule."""
        if preferred is not None and (self.rules or self.regime not in {"A1", "A2"}):
            raise ValueError("External ranking is restricted to rule-free A1/A2 policies")
        if not candidates or len({a.name for a in candidates}) != len(candidates):
            raise ValueError("Expected distinct named candidates")
        base = max(candidates, key=lambda a: a.score)
        values, guards = {}, {}
        scores = {a.name: a.score for a in candidates}
        previous = self.memory.previous
        history = (previous,) if previous and previous.time < scene.time else ()
        active = []
        if self.regime in {"A1", "A2"}:
            for rule in self.rules:
                key = rule.decision_id
                values[key], guards[key], output = rule.assess(
                    self.graph, z_hat, scene, history, key in self.memory.active,
                )
                if guards[key] != "ACTIVE":
                    continue
                for name, score in output.items():
                    scores[name] = scores.get(name, 0.) + score
                active.append(rule)
        action, regime, reason, conflicts = base, "A0", "BASE", ()
        if self.regime == "A3":
            action, regime, reason = self._fallback(scene), "A3", "FALLBACK"
        elif active or preferred is not None:
            allowed = (frozenset({preferred}) if preferred is not None else
                       frozenset.intersection(*(r.allowed for r in active)))
            pool = list(candidates)
            if self.regime == "A2":
                for spec in self.expansions:
                    expanded = spec.apply(base, scene.speed)
                    if any(a.name == expanded.name for a in pool):
                        raise ValueError("Duplicate expansion name")
                    scores[expanded.name] = expanded.score + scores.get(expanded.name, 0.)
                    pool.append(expanded)
            scores = {a.name: scores[a.name] for a in pool}
            if preferred is not None and preferred not in scores:
                raise ValueError("Ranking must select a member of the shared library")
            if not all(map(isfinite, scores.values())):
                raise ValueError("Nonfinite aggregate score")
            feasible = [a for a in pool if a.name in allowed and self.shield.allows(a, scene)]
            if feasible:
                action = max(feasible, key=lambda a: scores[a.name])
                regime, reason = self.regime, "RERANK" if action in candidates else "EXPAND"
            else:
                action, regime = self._fallback(scene), "A3"
                reason = "NO_FEASIBLE_ACTION" if allowed else "CONFLICT"
                if not allowed:
                    conflicts = tuple(sorted(r.decision_id for r in active))
        if regime != "A3" and not self.shield.allows(action, scene):
            action, regime, reason = self._fallback(scene), "A3", "SHIELD"
        self.memory = PolicyMemory(frozenset(r.decision_id for r in active), scene)
        return Decision(action, regime, reason, self.shield.allows(action, scene),
                        MappingProxyType(guards), MappingProxyType(scores),
                        MappingProxyType(values), conflicts)
