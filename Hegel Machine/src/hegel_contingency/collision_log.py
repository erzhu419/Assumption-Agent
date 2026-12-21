"""Evaluator-only CARLA collision recorder, independent of official scoring.

Attach one instance per run with sensor.listen(log). Stop the sensor and
synchronize outstanding callbacks before taking the final snapshot. Join
against separate world snapshots by run and frame for kinematics. Impulse
is neither an impact speed nor a measurement of vehicle velocity change.
"""

from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True, slots=True)
class RawCollision:
    run_id: str
    frame: int
    timestamp: float
    actor_id: int | None
    other_actor_id: int | None
    normal_impulse: tuple[float, float, float]


class CollisionLog:
    """Store every callback in append order, including unresolved actor IDs."""

    def __init__(self, run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a nonempty string")
        self._run_id = run_id
        self._events: list[RawCollision] = []
        self._lock = Lock()

    def __call__(self, event) -> None:
        impulse = event.normal_impulse
        row = RawCollision(
            run_id=self._run_id,
            frame=int(event.frame),
            timestamp=float(event.timestamp),
            actor_id=getattr(event.actor, "id", None),
            other_actor_id=getattr(event.other_actor, "id", None),
            normal_impulse=(float(impulse.x), float(impulse.y), float(impulse.z)),
        )
        with self._lock:
            self._events.append(row)

    def snapshot(self) -> tuple[RawCollision, ...]:
        """Return a non-destructive snapshot. Delivery can lag simulation time."""
        with self._lock:
            return tuple(self._events)
