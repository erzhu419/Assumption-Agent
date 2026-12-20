"""Named longitudinal acceleration and smooth lateral displacement primitives."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Action:
    name: str
    acceleration: float
    lateral_offset: float = 0.
    duration: float = 1.
    score: float = 0.

    def __post_init__(self):
        if (not self.name or self.duration <= 0
                or not all(map(isfinite, (self.acceleration, self.lateral_offset,
                                          self.duration, self.score)))):
            raise ValueError("Invalid action")


@dataclass(frozen=True)
class KinematicLimits:
    max_braking: float = 8.
    max_acceleration: float = 3.
    max_lateral_acceleration: float = 3.
    max_offset: float = 1.5
    max_speed: float = 50.
    max_duration: float = 8.

    def feasible(self, speed: float, action: Action) -> bool:
        # Longitudinal braking saturates at rest. For y=d(3u²-2u³),
        # u=t/T, peak lateral acceleration is 6|d|/T².
        return (0 <= speed <= self.max_speed
                and action.duration <= self.max_duration
                and -self.max_braking <= action.acceleration <= self.max_acceleration
                and speed + action.acceleration * action.duration <= self.max_speed
                and abs(action.lateral_offset) <= self.max_offset
                and 6 * abs(action.lateral_offset)
                <= self.max_lateral_acceleration * action.duration**2)


@dataclass(frozen=True)
class Expansion:
    """Bounded changes to the duration, terminal speed and lateral target of pi_0."""

    name: str
    time_scale: float = 1.
    speed_delta: float = 0.
    lateral_delta: float = 0.

    def apply(self, base: Action, speed: float) -> Action:
        if not (.5 <= self.time_scale <= 2 and abs(self.speed_delta) <= 4
                and abs(self.lateral_delta) <= 1):
            raise ValueError("Expansion outside the local search envelope")
        duration = self.time_scale * base.duration
        terminal_speed = max(0., speed + base.acceleration * base.duration + self.speed_delta)
        return Action(self.name, (terminal_speed - speed) / duration,
                      base.lateral_offset + self.lateral_delta, duration, base.score)
