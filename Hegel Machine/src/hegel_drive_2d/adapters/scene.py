"""Whitelist the observation fields available at a single decision time."""

from dataclasses import dataclass, fields
from math import inf, isfinite
from typing import Mapping


@dataclass(frozen=True)
class Scene:
    """SI units. Unknown gaps are None, observed empty corridors have infinite gap."""

    speed: float
    front_gap: float | None = None
    rear_gap: float | None = None
    front_speed: float = 0.
    rear_speed: float = 0.
    lateral_clearance: float = 3.
    time: float = 0.

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            gap = field.name.endswith("_gap")
            if gap and value is None:
                continue
            if (type(value) not in (float, int) or value < 0
                    or not (isfinite(value) or (gap and value == inf))):
                raise ValueError(f"Invalid observation: {field.name}")

    @classmethod
    def from_raw(cls, frame: Mapping) -> "Scene":
        return cls(**{f.name: frame[f.name] for f in fields(cls) if f.name in frame})

    def public_view(self) -> dict[str, float]:
        """No invented distances or velocities when a sensor has no return."""
        view = dict(speed=self.speed, time=self.time, lateral_clearance=self.lateral_clearance)
        for direction in ("rear", "front"):
            gap = getattr(self, direction + "_gap")
            view[direction + "_known"] = float(gap is not None)
            view[direction + "_empty"] = float(gap == inf)
            if gap is not None and isfinite(gap):
                view[direction + "_gap"] = gap
                view[direction + "_speed"] = getattr(self, direction + "_speed")
        return view


PUBLIC_FIELDS = frozenset(f.name for f in fields(Scene)) | {
    "front_known", "front_empty", "rear_known", "rear_empty",
}


@dataclass(frozen=True)
class PolicyMemory:
    """Complete causal state of the online executor at a decision boundary."""

    active: frozenset[str] = frozenset()
    previous: Scene | None = None
