"""Layer-specific candidate sources. Both call the same online executor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from ..arena.world import Snapshot, public_scene
from ..runtime_policy import Decision, RuntimePolicy
from .execution import Action
from .scene import PolicyMemory, Scene


@dataclass(frozen=True)
class ArenaAdapter:
    candidates: tuple[Action, ...]

    def decide(self, policy: RuntimePolicy, z_hat: Mapping[str, float], state: Snapshot) -> Decision:
        return policy(z_hat, self.candidates, public_scene(state))

    def controller(self, policy: RuntimePolicy,
                   estimate: Callable[[Scene], Mapping[str, float]]) -> "ArenaController":
        return ArenaController(policy.fork(), self.candidates, estimate)


@dataclass(frozen=True)
class ArenaController:
    """Advance explicit memory, keeping branches independent of call order."""

    policy: RuntimePolicy
    candidates: tuple[Action, ...]
    estimate: Callable[[Scene], Mapping[str, float]]

    def advance(self, scene: Scene, memory: PolicyMemory | None) -> tuple[Action, PolicyMemory]:
        branch = self.policy.fork(memory)
        decision = branch(self.estimate(scene), self.candidates, scene)
        if not decision.authorized:
            raise ValueError("No authorized action for this observation")
        return decision.action, branch.memory


@dataclass(frozen=True)
class WoTECache:
    """One cached frame of 256 named anchor controls in the ego frame."""

    candidates: tuple[Action, ...]

    def __post_init__(self):
        if len(self.candidates) != 256 or len({a.name for a in self.candidates}) != 256:
            raise ValueError("Expected 256 distinct anchors")

    @classmethod
    def from_profiles(cls, scene: Scene, profiles: Sequence[tuple[float, float, float, float]]):
        """Project (terminal speed, lateral displacement, duration, score) to controls."""
        actions = []
        for i, (speed, offset, duration, score) in enumerate(profiles):
            if duration <= 0 or speed < 0:
                raise ValueError("Invalid anchor kinematics")
            actions.append(Action(str(i), (speed - scene.speed) / duration, offset, duration, score))
        return cls(tuple(actions))

    def decide(self, policy: RuntimePolicy, z_hat: Mapping[str, float], scene: Scene) -> Decision:
        return policy(z_hat, self.candidates, scene)
