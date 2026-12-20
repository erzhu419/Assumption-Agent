"""Whitelist the observation fields available at a single decision time."""
from __future__ import annotations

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
    occluder_gap: float = inf
    occluder_lateral: float = inf
    occluder_width: float = 0.
    conflict_zone_gap: float = inf
    cross_visible: float = 0.
    cross_gap: float = inf
    cross_lateral: float = inf
    cross_speed: float = 0.
    merge_gap: float = inf
    merge_lateral: float = inf
    merge_speed: float = 0.

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            distance = field.name.endswith(("_gap", "_lateral"))
            if field.name in ("front_gap", "rear_gap") and value is None:
                continue
            if (type(value) not in (float, int) or value < 0
                    or not (isfinite(value) or (distance and value == inf))):
                raise ValueError(f"Invalid observation: {field.name}")
        if self.cross_visible not in (0., 1.):
            raise ValueError("Expected a binary crossing visibility indicator")
        if not self.cross_visible:
            # Raw records may retain a stale track after loss of line of sight.
            object.__setattr__(self, "cross_gap", inf)
            object.__setattr__(self, "cross_lateral", inf)
            object.__setattr__(self, "cross_speed", 0.)
        if self.merge_gap == inf:
            object.__setattr__(self, "merge_lateral", inf)
            object.__setattr__(self, "merge_speed", 0.)

    @classmethod
    def from_raw(cls, frame: Mapping) -> "Scene":
        return cls(**{f.name: frame[f.name] for f in fields(cls) if f.name in frame})

    def public_view(self) -> dict[str, float]:
        """No invented distances or velocities when a sensor has no return."""
        # Presence bits let finite-only scalar contracts short-circuit missing distances.
        view = dict(speed=self.speed, time=self.time, lateral_clearance=self.lateral_clearance,
                    occluder_gap=self.occluder_gap, occluder_lateral=self.occluder_lateral,
                    occluder_width=self.occluder_width, conflict_zone_gap=self.conflict_zone_gap,
                    cross_visible=self.cross_visible, cross_gap=self.cross_gap,
                    cross_lateral=self.cross_lateral, cross_speed=self.cross_speed,
                    merge_gap=self.merge_gap, merge_lateral=self.merge_lateral,
                    merge_speed=self.merge_speed, merge_visible=float(isfinite(self.merge_gap)),
                    occluder_present=float(isfinite(self.occluder_gap)),
                    conflict_zone_present=float(isfinite(self.conflict_zone_gap)))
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
    "occluder_present", "conflict_zone_present", "merge_visible",
}


@dataclass(frozen=True)
class PolicyMemory:
    """Complete causal state of the online executor at a decision boundary."""

    active: frozenset[str] = frozenset()
    previous: Scene | None = None
