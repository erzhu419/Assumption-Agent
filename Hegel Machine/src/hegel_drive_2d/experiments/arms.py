"""Matched online controllers and offline counterfactual action tables.

Each encounter offers one discretionary primitive after one observation interval.
The common reactive controller checks remaining clearance every tick, both during
execution and after handback. An unavoidable A3 action is logged as unauthorized.
Only Scene objects cross the simulator-to-controller boundary.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import dist
from statistics import fmean

from ..adapters.execution import Action, Expansion
from ..adapters.scene import Scene
from ..arena.rollout import Rollout, rollout
from ..arena.world import Snapshot, public_scene
from ..predicate_dsl import (
    ConflictGraphDiscoverer, DecisionInterface, DecisionWorld, DrivingPredicate,
    PrefixInvarianceVerifier, Probe,
)
from ..runtime_policy import ActionSafetyShield, Decision, RuntimePolicy
from .scenarios import HORIZON, bottleneck
from .stats import Outcome, from_rollout

EPSILON = .01
SHIELD = ActionSafetyShield()
PRIMITIVE_DURATION = 1.6
LIBRARY = (Action("coast", 0., duration=PRIMITIVE_DURATION, score=1.),
           Action("yield", -3., duration=PRIMITIVE_DURATION),
           Action("brake", -6., duration=PRIMITIVE_DURATION))
EXPANSIONS = (Expansion("ease", speed_delta=-2.4),
              Expansion("pulse", time_scale=.5, speed_delta=-2.4),
              Expansion("short", time_scale=2/3, speed_delta=-4.))
Q_DIMS = ("speed_bin", "front_bin", "occlusion_bin", "side_bin", "rear_bin")


def library(regime, speed):
    if regime == "A1":
        return LIBRARY
    if regime != "A2":
        raise ValueError("Expected A1 or A2")
    return (*LIBRARY, *(s.apply(LIBRARY[0], speed) for s in EXPANSIONS))


def features(scene, vertical):
    point = dict(zip(Q_DIMS, bottleneck(scene)))
    if vertical:
        point.update(scene.public_view())
    return point


class Arm:
    name = "Counterfactual"
    vertical = False

    def __init__(self, regime="A1", *, choice=None):
        self.regime = regime
        self.choice = choice
        self.rules = ()
        self.graph = None
        self.predicates = ()

    def rank(self, scene, history):
        return self.choice

    def handback(self, scene):
        return None

    def policy(self):
        return RuntimePolicy(self.rules, graph=self.graph, regime=self.regime,
                             shield=SHIELD, expansions=EXPANSIONS)


class FrozenBaseArm(Arm):
    name = "Frozen Base"

    def rank(self, scene, history):
        # An unmodified ranking leaves the shared runtime on its A0 path.
        return None


class BaseSharedShieldArm(Arm):
    name = "Base + Shared Shield"

    def rank(self, scene, history):
        return self.handback(scene)

    def handback(self, scene):
        # Try a library substitute before the common independent A3 fallback.
        return next((a.name for a in library(self.regime, scene.speed)
                     if SHIELD.allows(a, scene)), None)


class GenericOcclusionCautionArm(Arm):
    name = "Base + Generic Occlusion Caution"

    def rank(self, scene, history):
        return "yield" if scene.occluder_gap < 32. else None


class Episode:
    """Fresh feedback state per fork. No root identifiers or latent inputs."""

    def __init__(self, arm):
        self.arm = arm
        self.runtime = arm.policy()
        self.feedback = RuntimePolicy(regime=arm.regime, shield=SHIELD, expansions=EXPANSIONS)
        self.trace: list[Decision] = []
        self.scenes: list[Scene] = []

    def __call__(self, scene):
        if len(self.trace) == 1:
            self.runtime.memory = self.feedback.memory
            preferred = self.arm.rank(scene, tuple(self.scenes))
            decision = self.runtime(features(scene, self.arm.vertical), LIBRARY,
                                    scene, preferred=preferred)
        else:
            candidates = LIBRARY
            if len(self.trace) > 1:
                chosen = self.trace[1].action
                remaining = self.scenes[1].time + chosen.duration - scene.time
                if remaining > 1e-9 and self.trace[-1].action.name == chosen.name:
                    candidates = (replace(chosen, duration=remaining),)
            preferred = self.arm.handback(scene) if candidates is LIBRARY else None
            decision = self.feedback({}, candidates, scene, preferred=preferred)
        self.scenes.append(scene)
        self.trace.append(decision)
        return decision.action


@dataclass(frozen=True)
class Trial:
    run: Rollout
    outcome: Outcome
    decisions: tuple[Decision, ...]
    scenes: tuple[Scene, ...]


def simulate(root: Snapshot, arm: Arm, track="Candidate") -> Trial:
    pilot = Episode(arm)
    run = rollout(root, HORIZON, pilot, track=track)
    changes = sum(d.action.acceleration != 0 or d.action.lateral_offset != 0 for d in pilot.trace)
    return Trial(run, from_rollout(run, changes), tuple(pilot.trace), tuple(pilot.scenes))


@dataclass(frozen=True)
class Sample:
    world: DecisionWorld
    outcomes: dict[str, Outcome]
    reference: Trial
    search_ticks: int


def rescore(root, regime):
    """Run each admissible action with identical prefix, handback and shield."""
    base = simulate(root, FrozenBaseArm(regime), "Reference")
    scene = base.scenes[1]
    outcomes = {}
    ticks = 0
    for action in library(regime, scene.speed):
        if SHIELD.allows(action, scene):
            trial = base if action.name == "coast" else simulate(root, Arm(regime, choice=action.name))
            outcomes[action.name] = trial.outcome
            ticks += len(trial.decisions)
    # A2 stores the common expansion recipe. Reconstructing it at a fixed speed
    # avoids leaking real-valued speed via rounding of the terminal velocity.
    interface = DecisionInterface(bottleneck(scene), library(regime, 10.), (), ())
    losses = {name: 1. - result.utility for name, result in outcomes.items()}
    return Sample(DecisionWorld(interface, scene, losses, base.scenes[:1]), outcomes, base, ticks)


def winner(world):
    return min(world.losses, key=world.losses.get)


def rank_mean(worlds):
    """Order commonly admissible actions by mean loss, preserving library ties."""
    costs = {a: fmean(w.losses[a] for w in worlds) for a in worlds[0].losses
             if all(a in w.losses for w in worlds)}
    return sorted(costs, key=costs.get)


def best_mean(worlds):
    return next(iter(rank_mean(worlds)), "coast")


class FlatM00Arm(Arm):
    name = "M_00"

    def fit(self, samples):
        cells = defaultdict(list)
        for sample in samples:
            cells[sample.world.interface.summary].append(sample.world)
        self.table = {q: best_mean(rows) for q, rows in cells.items()}

    def rank(self, scene, history):
        return self.table.get(bottleneck(scene))


class StrongFlatArm(Arm):
    """Exact-cell memory backed by distance-weighted nearest-neighbor voting."""

    name = "Strong Flat"
    dense = False

    def encode(self, scene, history):
        return (*bottleneck(scene), *(int(bool(p.evaluate(scene, history))) for p in self.predicates))

    def fit(self, samples):
        self.bank = []
        self.strata = defaultdict(int)
        for sample in samples:
            w = sample.world
            point = self.encode(w.scene, w.history)
            base = sample.reference.outcome
            avoidable = not base.safe and any(o.safe for o in sample.outcomes.values())
            close = base.safe and base.min_margin < 2.
            label = "avoidable" if avoidable else "near_miss" if close else "nominal"
            self.strata[label] += 1
            # Dense replay emphasizes recoverable mistakes and informative
            # successes, retaining nominal evidence and the full action vector.
            weight = 1. + 2. * avoidable + close if self.dense else 1.
            self.bank.append((point, w, weight))

    def rank(self, scene, history):
        point = self.encode(scene, history)
        neighbors = sorted(((dist(point, p), w, weight) for p, w, weight in self.bank),
                           key=lambda row: row[0])
        radius = 0. if neighbors[0][0] == 0. else neighbors[min(4, len(neighbors)-1)][0]
        scores = defaultdict(float)
        for distance, w, weight in neighbors:
            if distance > radius:
                break
            vote = weight / (1. + distance**2)
            if self.dense:
                for name, loss in w.losses.items():
                    scores[name] += vote * (1. - loss)
            else:
                scores[winner(w)] += vote
        return max(scores, key=scores.get)


class StrongFlatDenseArm(StrongFlatArm):
    name = "Strong Flat + Informative Densification"
    dense = True


class StrongFlatTransplantArm(StrongFlatArm):
    name = "Strong Flat + Transplanted Predicates"


# A fixed proposal grammar. No expression becomes a feature by its name alone.
PROPOSALS = (
    ("shadow_zone", "public.occluder_present > 0 and public.conflict_zone_present > 0 "
     "and public.occluder_gap < public.conflict_zone_gap"),
    ("lateral_closing", "public.merge_visible > 0 "
     "and previous.lateral_clearance - public.lateral_clearance > 0.1"),
    ("lead_hard_brake", "public.front_known > 0 and public.front_empty == 0 "
     "and previous.front_speed - public.front_speed > 1.2"),
    ("nearby", "public.occluder_present > 0 and public.occluder_gap < 32"),
    ("parallel", "public.lateral_clearance < 2.5"),
    ("fast", "public.speed >= 15"),
)


def verify_prefix(arm, predicates, trial):
    """Replay raw records through the entire controller with a hostile suffix."""
    records = [asdict(scene) for scene in (*trial.scenes, public_scene(trial.run.final))]
    original = [dict(row, terminal=trial.run.status, contacts=trial.run.contacts)
                for row in records]
    mutated = [*records[:2], *(dict(row, speed=0., cross_visible=0.) for row in records[2:])]

    def replay(frames, t):
        pilot = Episode(arm)
        for record in frames[:t+1]:
            pilot(Scene.from_raw(record))
        values = tuple(p.evaluate(pilot.scenes[-1], pilot.scenes[:-1]) for p in predicates)
        return values, pilot.trace, pilot.runtime.memory

    return PrefixInvarianceVerifier.verify(replay, original, mutated, 1)


class VerticalOnlyM10Arm(Arm):
    name = "M_10"
    vertical = True

    def __init__(self, regime="A1"):
        super().__init__(regime)
        self.actions = {}
        self.discovery = []
        self._worlds = []

    def discover(self, train, validation):
        worlds = tuple(s.world for s in train)
        graph = ConflictGraphDiscoverer(worlds, [s.world for s in validation], epsilon=EPSILON)
        probes = [Probe(DrivingPredicate(name, source), 1., .1) for name, source in PROPOSALS
                  if name not in self.actions]
        selected = graph.discover(probes, budget=3 * 1.1)
        self._worlds.extend(worlds)
        self.predicates += tuple(selected)
        # Refit every global action on all discovery evidence seen so far.
        # This includes earlier predicates that fire on the new stream.
        for p in self.predicates:
            supporting = [w for w in self._worlds if p.evaluate(w.scene, w.history)]
            if not supporting:
                raise ValueError("No positive decision support for discovered probe")
            self.actions[p.name] = best_mean(supporting)
        for i, p in enumerate(selected):
            audit = [s for s in validation if p.evaluate(s.world.scene, s.world.history)]
            checks = [verify_prefix(self, (p,), s.reference) for s in audit]
            if not checks or not all(checks):
                raise ValueError("Missing prefix-invariance evidence")
            self.discovery.append(dict(name=p.name, expression=p.expression,
                                       cell_information_gain=graph.cell_information_gain(p, selected[:i]),
                                       edges=len(graph.edges), separated=len(graph.separated(p)),
                                       coverage=graph.coverage(selected[:i+1]),
                                       prefix_checks=len(checks), prefix_invariant=all(checks),
                                       action=self.actions[p.name]))
        return selected

    def rank(self, scene, history):
        for p in self.predicates:
            if p.evaluate(scene, history):
                return self.actions[p.name]
        return None


class HorizontalOnlyM01Arm(Arm):
    name = "M_01"

    def __init__(self, regime="A1"):
        super().__init__(regime)
        from .revision import HorizontalBridge
        self.bridge = HorizontalBridge(self)


class HegelDrive2DM11Arm(VerticalOnlyM10Arm):
    name = "M_11"

    def __init__(self, regime="A1"):
        super().__init__(regime)
        from .revision import HorizontalBridge
        self.bridge = HorizontalBridge(self)

    def rank(self, scene, history):
        # Only RuntimePolicy may activate graph-authorized, in-support rules.
        return None
