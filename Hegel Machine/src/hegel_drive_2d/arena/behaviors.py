"""Causal opponent models and pre-intervention joint coverage cells."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from .world import Actor, Controller, Intent, Snapshot


def eligible_h(root: Snapshot, actor: Actor) -> bool:
    """Freeze hesitation eligibility at the initial, untreated intersection."""
    ego = root.actor("ego")
    if (root.tick or root.mechanism != "occluded_intersection"
            or actor.actor_id != "cross" or min(ego.vx, actor.vy) <= 0):
        return False
    distance = ego.y - actor.y - (ego.width + actor.width) / 2
    # Project the untreated approach to the last possible cue for the longest delay.
    latest = (distance - actor.vy**2 / 10) / actor.vy - 1.2
    return (latest > 0 and actor.closing(ego, 5.)
            and root.visible(actor.advance(latest), ego.advance(latest)))


def _cue(state: Snapshot, actor: Actor, ego: Actor) -> bool:
    if not state.visible(actor, ego):
        return False
    if actor.actor_id == "rear":
        # Observable brake lamps or looming, never a future command or controller type.
        return actor.x < ego.x and (ego.ax < 0 or actor.closing(ego, 2.))
    return actor.closing(ego, 4.)


def _hesitation(state: Snapshot, actor: Actor, memory: Controller, delay: float) -> Controller:
    """B2-H reads only the previous tick. Hold for at least .6 s and confirm release."""
    t, ego = state.time, state.actor("ego")
    phase = memory.phase
    if phase in {"RESUMED", "DEADLOCK"}:
        return memory
    if phase == "COMMITTED":
        if _cue(state, actor, ego):
            return replace(memory, phase="CUE_PENDING", since=t, cue_at=t)
        return memory
    age = t - memory.since + 1e-10
    if phase == "CUE_PENDING":
        return replace(memory, phase="HESITATING", since=t) if age >= delay else memory
    clear = (ego.x > actor.x + (actor.length + ego.length) / 2 and state.visible(actor, ego))
    if phase == "RELEASE_PENDING":
        if not clear:
            return replace(memory, phase="HESITATING", since=t)
        return replace(memory, phase="RESUMED", since=t) if age >= .4 else memory
    if clear and age >= .6:
        return replace(memory, phase="RELEASE_PENDING", since=t)
    stopped = memory.stopped_at
    if max(abs(actor.vy), ego.vx) > .05:
        stopped = None
    elif stopped is None:
        stopped = t
    elif t - stopped >= 2. - 1e-10:
        return replace(memory, phase="DEADLOCK", since=t)
    return replace(memory, stopped_at=stopped)


def _committed(actor: Actor, target: float, dt: float) -> Actor:
    """Track the intended speed or lane independently of the ego response."""
    if actor.actor_id == "merge":
        return replace(actor, vy=-min(target, max(actor.y, 0.) / dt), ay=0.)
    speed = actor.vy if actor.actor_id == "cross" else actor.vx
    acceleration = max(-5., min(2.5, (target-speed)/dt))
    return replace(actor, ay=acceleration) if actor.actor_id == "cross" else replace(actor, ax=acceleration)


def opponent_step(state: Snapshot, actor: Actor, intent: Intent, visible_ego: Actor
                  ) -> tuple[Actor, Controller]:
    """Return motion inputs for this interval plus the new opponent memory."""
    memory = state.controller(actor.actor_id)
    if intent.mode == "B0-Log":
        _, ax, vy = max(row for row in intent.log if row[0] <= state.time + 1e-10)
        return replace(actor, ax=ax, vy=vy, ay=0.), memory
    nominal = _committed(actor, intent.target_speed, state.dt)
    if intent.mode == "B2-H" and intent.eligible_h:
        memory = _hesitation(state, actor, memory, intent.tau)
        reacting = memory.phase in {"HESITATING", "RELEASE_PENDING", "DEADLOCK"}
    elif intent.mode == "B1":
        if memory.cue_at is None and _cue(state, nominal, visible_ego):
            memory = replace(memory, cue_at=state.time)
        reacting = memory.cue_at is not None and state.time + 1e-10 >= memory.cue_at + intent.tau
    else:
        reacting = False
    if not reacting:
        return nominal, memory
    if actor.actor_id == "rear":
        return replace(actor, ax=-5.), memory
    # Brake the lateral motion without instantaneously moving back to the starting lane.
    ay = (5. if actor.vy < 0 else -5.) if abs(actor.vy) > 1e-10 else 0.
    return replace(actor, ay=ay), memory


@dataclass(frozen=True)
class BehaviorCell:
    cell_id: str
    intents: tuple[Intent, ...]
    source: Snapshot

    def apply(self, root: Snapshot) -> Snapshot:
        if root.tick or root != self.source:
            raise ValueError("Assign behavior at the matching untreated root only")
        return replace(root, latent=self.intents)


def mandatory_cells(root: Snapshot) -> tuple[BehaviorCell, ...]:
    """Factor by actor role. Non-responsive lead actors retain the scheduled maneuver."""
    if root.tick or not root.latent:
        raise ValueError("Expected a pre-intervention root with response roles")
    modes = (("B0-Log", .8), ("B0-Intent", .8), ("B1", .4), ("B1", 1.2), ("B2-H", .8))
    return tuple(BehaviorCell(f"C{i}", tuple(
        replace(z, mode="B1" if mode == "B2-H" and not z.eligible_h else mode, tau=tau)
        for z in root.latent), root) for i, (mode, tau) in enumerate(modes, 1))


def allocate_roots(roots: Iterable[Snapshot], budget: int, *,
                   delay_sweep: tuple[float, ...] = ()) -> tuple[tuple[str, tuple[BehaviorCell, ...]], ...]:
    """Admit complete roots first, then add available role-specific B1 sensitivity trials."""
    if type(budget) is not int or budget < 0 or any(not .4 <= t <= 1.2 for t in delay_sweep):
        raise ValueError("Invalid evaluation budget or response delay")
    admitted = {}
    for root in sorted(roots, key=lambda r: r.world_id):
        if root.world_id in admitted:
            raise ValueError("Duplicate world")
        cells = mandatory_cells(root)
        if budget < len(cells):
            break
        admitted[root.world_id] = list(cells)
        budget -= len(cells)
    for tau in sorted(set(delay_sweep)):
        for cells in admitted.values():
            for z in cells[1].intents:
                if budget == 0:
                    break
                joint = tuple(replace(a, mode="B1", tau=tau) if a == z else a for a in cells[1].intents)
                if not any(c.intents == joint for c in cells):
                    cells.append(BehaviorCell(f"{z.actor_id}/B1/{tau}", joint, cells[1].source))
                    budget -= 1
    return tuple((key, tuple(cells)) for key, cells in admitted.items())
