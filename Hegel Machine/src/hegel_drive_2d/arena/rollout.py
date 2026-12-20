"""Synchronous physical forks, event detection and frozen-reference visibility checks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from math import hypot, isclose, isfinite, sqrt
from typing import Callable, Iterable, Union

from ..adapters.execution import Action
from ..adapters.scene import Scene
from ..adapters.simulator import ArenaController
from .behaviors import opponent_step
from .world import Actor, Snapshot, indexed_rng, public_scene

Command = Union[float, Action, ArenaController, None]
Policy = Callable[[Scene], Command]


@dataclass(frozen=True)
class Contact:
    pair: tuple[str, str]
    time: float
    severity: float


def _first_contact(a: Actor, b: Actor, dt: float) -> Contact | None:
    """Find first footprint contact including pass-through between discrete observations."""
    half_x, half_y = (a.length+b.length)/2, (a.width+b.width)/2
    # A stop can only reduce the acceleration magnitude. Reject a pair only
    # when even the maximum relative displacement cannot close one axis.
    for gap, speed, acc in (
        (abs(a.x-b.x) - half_x, a.vx-b.vx, abs(a.ax) + abs(b.ax)),
        (abs(a.y-b.y) - half_y, a.vy-b.vy, abs(a.ay) + abs(b.ay)),
    ):
        if gap > (abs(speed) + .5 * acc * dt) * dt + 1e-9:
            return None
    boundaries = {0., dt}
    for body in (a, b):
        for speed, acceleration in ((body.vx, body.ax), (body.vy, body.ay)):
            if speed*acceleration < 0 and -speed/acceleration < dt:
                boundaries.add(-speed/acceleration)
    times = sorted(boundaries)
    # Between stops the relative position is quadratic on both axes.
    probes = set(times)
    for start, end in zip(times, times[1:]):
        p, q = a.advance(start), b.advance(start)
        r, s = a.advance(end), b.advance(end)
        for position, v0, v1, half in (
            (p.x-q.x, p.vx-q.vx, r.vx-s.vx, half_x),
            (p.y-q.y, p.vy-q.vy, r.vy-s.vy, half_y),
        ):
            acc = (v1-v0)/(end-start)
            for offset in (position-half, position+half):
                discriminant = v0*v0 - 2*acc*offset
                if abs(acc) < 1e-10:
                    roots = (-offset/v0,) if v0 else ()
                elif discriminant >= -1e-10:
                    d = sqrt(max(discriminant, 0.))
                    roots = ((-v0-d)/acc, (-v0+d)/acc)
                else:
                    roots = ()
                probes.update(start+t for t in roots if 0 < t < end-start)
    for t in sorted(probes):
        p, q = a.advance(t), b.advance(t)
        if abs(p.x-q.x) <= half_x+1e-9 and abs(p.y-q.y) <= half_y+1e-9:
            return Contact(tuple(sorted((a.actor_id, b.actor_id))), t, hypot(p.vx-q.vx, p.vy-q.vy))
    return None


def _ego_motion(state: Snapshot, command: Command):
    ego, plan, start = state.actor("ego"), state.ego_plan, state.plan_at
    if isinstance(command, Action):
        if command != plan:
            plan, start = command, state.time
    elif command is not None:
        return replace(ego, ax=command, vy=0.), None, state.time
    if plan is None:
        return ego, None, start
    elapsed = state.time - start
    if elapsed >= plan.duration - 1e-10:
        return replace(ego, ax=0., vy=0.), None, start

    def offset(t):
        u = min(1., t/plan.duration)
        return plan.lateral_offset*u*u*(3-2*u)

    # Use the secant over this tick so each sampled pose follows the specified cubic.
    duration = min(state.dt, plan.duration-elapsed)
    vy = (offset(elapsed + duration) - offset(elapsed))/duration
    return replace(ego, ax=plan.acceleration, vy=vy), plan, start


def _advance(state: Snapshot, command: Command):
    online = state.policy_memory
    if isinstance(command, ArenaController):
        command, online = command.advance(public_scene(state), online)
    due = {p.actor_id: p.acceleration for p in state.pending if p.due <= state.time+1e-10}
    queued = tuple(p for p in state.pending if p.due > state.time+1e-10)
    ego, plan, start = _ego_motion(state, due.get("ego", command))
    motion = {a.actor_id: a for a in state.actors}
    memory = {m.actor_id: m for m in state.memory}
    motion["ego"] = ego
    # Brake lamps are visible now. Motion over the upcoming interval is private.
    visible_ego = replace(state.actor("ego"), ax=ego.ax)
    for intent in state.latent:
        key = intent.actor_id
        motion[key], memory[key] = opponent_step(state, state.actor(key), intent, visible_ego)
    for key, actor in motion.items():
        ax = due.get(key, actor.ax)
        if state.noise and key != "ego":
            ax += state.noise*(2*indexed_rng(state.world_id, key, state.tick, "acceleration")-1)
        motion[key] = replace(actor, ax=ax)
    # An action can expire between samples. Coast through the unused fraction of the tick.
    active = state.dt if plan is None else min(state.dt, plan.duration-(state.time-start))
    intervals = [(0., active, tuple(motion.values()))]
    actors = tuple(actor.advance(active) for actor in motion.values())
    if plan is not None and state.time+state.dt >= start+plan.duration-1e-10:
        actors = tuple(replace(a, ax=0., vy=0.) if a.actor_id == "ego" else a for a in actors)
        plan = None
        if active < state.dt-1e-10:
            intervals.append((active, state.dt-active, actors))
            actors = tuple(a.advance(state.dt-active) for a in actors)
    elif plan is not None:
        u = (state.time+state.dt-start)/plan.duration
        vy = 6 * u * (1-u) * plan.lateral_offset / plan.duration
        actors = tuple(replace(a, vy=vy) if a.actor_id == "ego" else a for a in actors)
    next_state = replace(state, tick=state.tick+1, actors=actors, memory=tuple(memory.values()),
                         pending=queued, ego_plan=plan, plan_at=start, policy_memory=online)
    return next_state, intervals


def step(snapshot: Snapshot, command: Command = None) -> Snapshot:
    return _advance(snapshot, command)[0]


@dataclass(frozen=True)
class Rollout:
    track: str
    states: tuple[Snapshot, ...]
    contacts: tuple[Contact, ...]
    status: str
    exposure: float
    duration: float

    @property
    def final(self):
        return self.states[-1]

    @property
    def live(self):
        return not any(m.phase == "DEADLOCK" for m in self.final.memory)

    @property
    def progress(self):
        return self.final.actor("ego").x - self.states[0].actor("ego").x


def _ticks(duration: float, dt: float) -> int:
    if not isfinite(duration) or duration < 0 or not isclose(round(duration/dt)*dt, duration, abs_tol=1e-10):
        raise ValueError("Duration must be a nonnegative whole number of ticks")
    return round(duration/dt)


def _unresolved(state: Snapshot) -> bool:
    scene = public_scene(state)
    if scene.rear_gap is None or scene.front_gap is None or state.pending:
        return True
    if any(m.phase in {"CUE_PENDING", "HESITATING", "RELEASE_PENDING"} for m in state.memory):
        return True
    for a, b in combinations(state.actors, 2):
        if a.closing(b):
            return True
        front, back = (a, b) if a.x > b.x else (b, a)
        if (abs(front.y-back.y) <= (a.width+b.width)/2
                and front.vx > 0 and front.ax < back.ax and front.vx <= back.vx):
            return True
    return False


def _command_at(state: Snapshot, first_tick: int, command: Command | Policy) -> Command:
    if callable(command):
        return command(public_scene(state))
    if isinstance(command, Action) and state.tick != first_tick:
        return None
    return command


def rollout(snapshot: Snapshot, duration: float, command: Command | Policy = None, *,
            track: str = "Reference") -> Rollout:
    """Execute a one-shot action, a constant acceleration or a prefix feedback policy."""
    if track not in {"Factual", "Reference", "Candidate"}:
        raise ValueError("Unknown rollout track")
    states = [snapshot]
    contacts = ()
    exposure = 0.
    status = "CLEAR"
    for _ in range(_ticks(duration, snapshot.dt)):
        state = states[-1]
        control = _command_at(state, snapshot.tick, command)
        future, intervals = _advance(state, control)
        states.append(future)
        ego = state.actor("ego")
        if any(a != ego and a.closing(ego, 3.) for a in state.actors):
            exposure += state.dt
        hits = [replace(hit, time=offset+hit.time)
                for offset, dt, bodies in intervals for a, b in combinations(bodies, 2)
                if (hit := _first_contact(a, b, dt)) is not None]
        if hits:
            first = min(hit.time for hit in hits)
            contacts = tuple(replace(c, time=state.time+c.time) for c in hits
                             if isclose(c.time, first, abs_tol=1e-9))
            status = "COLLISION"
            break
        if any(m.phase == "DEADLOCK" for m in future.memory):
            status = "DEADLOCK"
            break
    else:
        if _unresolved(states[-1]):
            status = "HORIZON_CENSORED"
    return Rollout(track, tuple(states), contacts, status, exposure, duration)


@dataclass(frozen=True)
class Cohort:
    """Determine eligibility from initial roots, then require a paired result for each."""
    roots: tuple[Snapshot, ...]

    def __post_init__(self):
        if (not self.roots or any(s.tick for s in self.roots)
                or len({s.world_id for s in self.roots}) != len(self.roots)):
            raise ValueError("Require distinct pre-intervention roots")

    def check_method(self, results: Iterable[Rollout]):
        initial = tuple(r.states[0] for r in results)
        if len(initial) != len(self.roots) or set(initial) != set(self.roots):
            raise ValueError("Missing, duplicated or changed cohort root")


@dataclass(frozen=True)
class VisibilityClock:
    geo: float
    pixel: float
    detect: float
    available: float
    effective: float

    def __post_init__(self):
        if not 0 <= self.geo <= self.pixel <= self.detect <= self.available <= self.effective < float("inf"):
            raise ValueError("Invalid physical observation and response clock")


@dataclass(frozen=True)
class ReactiveReport:
    response_state: Snapshot
    immediate_margin: float | None
    delayed_margin: float | None
    verdict: str
    tier: str


def classify_visibility(initial: Snapshot, stop_line: float, braking: float,
                        clock: VisibilityClock | None, *, reference: Command | Policy = None,
                        longitudinal_only=True) -> ReactiveReport:
    """Evaluate reference margins against a fixed stop line for the ego center.

    A maximum-braking miss only certifies necessity in the constrained longitudinal
    model. With lateral options the same miss leaves unavoidability unresolved.
    """
    if not isfinite(stop_line) or not 0 < braking < float("inf"):
        raise ValueError("Invalid stop line or braking bound")
    unknown = "REACTIVE_UNKNOWN"
    if clock is None:
        return ReactiveReport(initial, None, None, unknown, "NO-EXPOSURE")

    def advance_to(state, t):
        for _ in range(_ticks(t-state.time, state.dt)):
            state = step(state, _command_at(state, initial.tick, reference))
        return state

    def margin(state):
        ego = state.actor("ego")
        return stop_line - ego.x - ego.vx**2/(2*braking)

    exposed = advance_to(initial, clock.geo)
    delayed = advance_to(exposed, clock.effective)
    immediate, remaining = margin(exposed), margin(delayed)
    if any(p.actor_id == "ego" for p in delayed.pending):
        verdict, tier = unknown, "UNKNOWN"
    elif remaining >= 0:
        verdict, tier = "REACTIVE_AVOIDABLE_WITNESS", "REACTIVE-AVOIDABLE"
    elif not longitudinal_only:
        verdict, tier = unknown, "UNKNOWN"
    else:
        verdict = "REACTIVE_UNAVOIDABLE_CERTIFIED"
        tier = ("P-UNAVOIDABLE" if margin(initial) < 0 else
                "VISIBILITY-LIMITED" if immediate < 0 else "LATENCY-LIMITED")
    return ReactiveReport(delayed, immediate, remaining, verdict, tier)
