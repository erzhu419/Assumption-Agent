"""Metric, axis-aligned arena geometry and immutable branch state."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import blake2b
from json import dumps
from math import inf, isfinite

from ..adapters.execution import Action
from ..adapters.scene import PolicyMemory, Scene


def indexed_rng(world_id: str, actor_id: str, tick: int, channel: str, k: int = 0) -> float:
    """Address an exogenous uniform variate independently of iteration and policy."""
    key = dumps([world_id, actor_id, tick, channel, k], separators=(",", ":")).encode()
    bits = int.from_bytes(blake2b(key, digest_size=8).digest(), "big")
    return (bits >> 11) / 2**53


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    length: float
    width: float

    def __post_init__(self):
        if (not all(map(isfinite, (self.x, self.y, self.length, self.width)))
                or min(self.length, self.width) <= 0):
            raise ValueError("Invalid footprint")

    def intersects_ray(self, x, y, vx, vy, horizon=inf) -> bool:
        """Intersect a time-bounded ray with the x and y slabs."""
        lo, hi = 0., horizon
        for distance, speed, size in ((self.x - x, vx, self.length),
                                      (self.y - y, vy, self.width)):
            if speed == 0:
                if abs(distance) > size / 2:
                    return False
            else:
                center, radius = distance / speed, size / (2 * abs(speed))
                lo, hi = max(lo, center - radius), min(hi, center + radius)
        return lo <= hi


def axis_motion(x, v, a, dt):
    """Constant acceleration up to a stop. A braking command cannot reverse travel."""
    moving = min(dt, -v / a) if v * a < 0 else dt
    return x + moving * (v + a * moving / 2), (0. if moving < dt else v + a * moving)


@dataclass(frozen=True)
class Actor:
    actor_id: str
    x: float
    y: float
    vx: float
    vy: float = 0.
    length: float = 4.
    width: float = 2.
    ax: float = 0.
    ay: float = 0.

    def __post_init__(self):
        if (not self.actor_id or self.vx < 0 or min(self.length, self.width) <= 0
                or not all(map(isfinite, (self.x, self.y, self.vx, self.vy, self.ax, self.ay,
                                          self.length, self.width)))):
            raise ValueError("Invalid actor")

    @property
    def footprint(self):
        return Box(self.x, self.y, self.length, self.width)

    def advance(self, dt):
        x, vx = axis_motion(self.x, self.vx, self.ax if self.vx else max(self.ax, 0.), dt)
        y, vy = axis_motion(self.y, self.vy, self.ay, dt)
        return replace(self, x=x, y=y, vx=max(vx, 0.), vy=vy)

    def closing(self, other: Actor, horizon=inf) -> bool:
        contact = Box(other.x, other.y, self.length + other.length, self.width + other.width)
        return contact.intersects_ray(self.x, self.y, self.vx-other.vx, self.vy-other.vy, horizon)


@dataclass(frozen=True, order=True)
class PendingCommand:
    due: float
    actor_id: str
    acceleration: float


@dataclass(frozen=True)
class Controller:
    actor_id: str
    phase: str = "COMMITTED"
    since: float = 0.
    cue_at: float | None = None
    stopped_at: float | None = None

    def __post_init__(self):
        if self.phase not in {"COMMITTED", "CUE_PENDING", "HESITATING",
                              "RELEASE_PENDING", "RESUMED", "DEADLOCK"}:
            raise ValueError("Invalid controller phase")


@dataclass(frozen=True)
class Intent:
    actor_id: str
    mode: str
    tau: float
    target_speed: float
    eligible_h: bool = False
    # Time, longitudinal acceleration and lateral speed in the factual replay.
    log: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        if self.mode not in {"B0-Log", "B0-Intent", "B1", "B2-H"} or not .4 <= self.tau <= 1.2:
            raise ValueError("Invalid response envelope or delay")
        if not 0 <= self.target_speed < inf:
            raise ValueError("Expected a finite nonnegative speed")
        schedule = tuple(tuple(row) for row in self.log)
        if (any(len(row) != 3 or not all(map(isfinite, row)) for row in schedule)
                or (self.mode == "B0-Log" and (not schedule or schedule[0][0] != 0))
                or any(a[0] >= b[0] for a, b in zip(schedule, schedule[1:]))):
            raise ValueError("Invalid factual control schedule")
        object.__setattr__(self, "log", schedule)


@dataclass(frozen=True)
class RuleDeviation:
    speed: float = 0.
    gap: float = 0.
    priority: float = 0.
    lane: float = 0.


@dataclass(frozen=True)
class Snapshot:
    """X, controller memory, pending commands, latent intentions and indexed RNG keys."""
    actors: tuple[Actor, ...]
    world_id: str = "world"
    tick: int = 0
    dt: float = .1
    memory: tuple[Controller, ...] = ()
    pending: tuple[PendingCommand, ...] = ()
    latent: tuple[Intent, ...] = ()
    occluders: tuple[Box, ...] = ()
    mechanism: str = "custom"
    delta_rule: RuleDeviation = RuleDeviation()
    rear_observed: bool = True
    noise: float = 0.
    ego_plan: Action | None = None
    plan_at: float = 0.
    policy_memory: PolicyMemory | None = None
    conflict_zones: tuple[float, ...] = ()  # Static map x coordinates, even on an empty road.

    def __post_init__(self):
        if (not self.world_id or type(self.tick) is not int or self.tick < 0 or
                not isfinite(self.dt) or self.dt <= 0 or not isfinite(self.noise) or self.noise < 0):
            raise ValueError("Invalid clock or exogenous parameters")
        for name in ("actors", "memory", "latent"):
            items = tuple(sorted(getattr(self, name), key=lambda a: a.actor_id))
            if len({a.actor_id for a in items}) != len(items):
                raise ValueError("Duplicate actor key")
            object.__setattr__(self, name, items)
        ids = {a.actor_id for a in self.actors}
        dependencies = (*self.memory, *self.latent, *self.pending)
        if ("ego" not in ids or any(x.actor_id not in ids for x in dependencies)
                or any(z.actor_id == "ego" for z in self.latent)):
            raise ValueError("Inconsistent actor ids")
        if (any(not 0 <= p.due < inf or not isfinite(p.acceleration) for p in self.pending)
                or len({(p.actor_id, p.due) for p in self.pending}) != len(self.pending)):
            raise ValueError("Invalid pending command")
        object.__setattr__(self, "pending", tuple(sorted(self.pending)))
        object.__setattr__(self, "occluders", tuple(self.occluders))
        zones = tuple(sorted(self.conflict_zones))
        if not all(map(isfinite, zones)):
            raise ValueError("Expected finite map coordinates")
        object.__setattr__(self, "conflict_zones", zones)

    @property
    def time(self):
        return self.tick * self.dt

    def actor(self, actor_id):
        return next(a for a in self.actors if a.actor_id == actor_id)

    def controller(self, actor_id):
        return next((m for m in self.memory if m.actor_id == actor_id), Controller(actor_id))

    def visible(self, observer: Actor, target: Actor):
        return not any(box.intersects_ray(observer.x, observer.y, target.x-observer.x,
                                          target.y-observer.y, 1.) for box in self.occluders)


def public_scene(state: Snapshot) -> Scene:
    """Project visible tracks and static map geometry into ego-relative SI units.

    Gaps measure footprint separation. The occluder offset is the distance
    from the ego centerline to the nearest lateral edge of the obstruction.
    """
    ego = state.actor("ego")
    front, rear, lateral = (inf, 0.), (inf, 0.), 3.
    cross = merge = (inf, inf, 0.)
    bumper = ego.x + ego.length / 2
    zone = next((max(0., x - bumper) for x in state.conflict_zones if x >= ego.x), inf)
    block = min(((max(0., b.x - b.length / 2 - bumper),
                  max(0., abs(b.y - ego.y) - b.width / 2), b.width)
                 for b in state.occluders if b.x + b.length / 2 >= ego.x),
                default=(inf, inf, 0.))
    for actor in state.actors:
        if (actor == ego or (actor.x < ego.x and not state.rear_observed)
                or not state.visible(ego, actor)):
            continue
        dy = abs(actor.y - ego.y) - (actor.width + ego.width) / 2
        gap = max(0., abs(actor.x - ego.x) - (actor.length + ego.length) / 2)
        # Classify measured motion, without reading identity, mechanism or latent intent.
        if abs(actor.vy) > actor.vx or (not actor.vx and actor.x in state.conflict_zones):
            cross = min(cross, (gap, max(0., dy), abs(actor.vy)))
        elif 0 < dy <= 4 and actor.x >= ego.x:
            merge = min(merge, (gap, dy, actor.vx))
            # Lateral motion of a visible lane neighbor is measurable even
            # when its longitudinal gap makes the lane change harmless.
            lateral = min(lateral, dy)
        if dy > 0:
            if gap < 10:
                lateral = min(lateral, dy)
        elif actor.x >= ego.x:
            front = min(front, (gap, actor.vx))
        elif state.rear_observed:
            rear = min(rear, (gap, actor.vx))
    # Occlusion is determined from sensor geometry even if the hidden corridor is empty.
    if front[0] == inf and any(b.intersects_ray(ego.x, ego.y, 1., 0.) for b in state.occluders):
        front = (None, 0.)
    if not state.rear_observed or (rear[0] == inf and any(
            b.intersects_ray(ego.x, ego.y, -1., 0.) for b in state.occluders)):
        rear = (None, 0.)
    return Scene(speed=ego.vx, front_gap=front[0], rear_gap=rear[0], front_speed=front[1],
                 rear_speed=rear[1], lateral_clearance=lateral, time=state.time,
                 occluder_gap=block[0], occluder_lateral=block[1], occluder_width=block[2],
                 conflict_zone_gap=zone, cross_visible=float(isfinite(cross[0])),
                 cross_gap=cross[0], cross_lateral=cross[1], cross_speed=cross[2],
                 merge_gap=merge[0], merge_lateral=merge[1], merge_speed=merge[2])


MECHANISMS = ("occluded_crossing", "occluded_intersection", "lateral_cut_in", "coupled_lead_rear")
VARIANTS = ("Positive", "Hard Negative", "Boundary", "Ambiguous")


def generate(mechanism: str, variant: str = "Positive", *, mode="B1", tau=.8, dt=.1,
             world_id: str | None = None, delta_rule: RuleDeviation = RuleDeviation(),
             visibility_limited: bool = False) -> Snapshot:
    """Generate a timing conflict, near miss, grazing boundary or hidden intention."""
    from .behaviors import eligible_h

    if mechanism not in MECHANISMS or variant not in VARIANTS:
        raise ValueError("Unknown mechanism or stratum")
    if visibility_limited and not mechanism.startswith("occluded"):
        raise ValueError("A visibility-limited slice requires a crossing")
    key = world_id or f"{mechanism}/{variant}" + ("/late" if visibility_limited else "")
    # The ambiguous stratum hides the safety-relevant variation behind the same initial view.
    hidden = indexed_rng(key, "opponent", 0, "intention")
    index = VARIANTS.index(variant)
    d = delta_rule
    actors = [Actor("ego", 0., 0., 10.)]
    blocks = ()
    queue = ()
    if mechanism.startswith("occluded"):
        car = mechanism == "occluded_intersection"
        length, width, speed = (2., 4., 5.) if car else (.6, .6, 2.)
        edge = (width + 2) / 2 + (length + 4) / 2 * speed / 10
        distance = (3*speed, 4*speed + edge, 3*speed + edge, 3*speed)[index] - d.gap
        opponent = Actor("cross", 30. - d.lane, -distance, 0., speed + d.speed, length, width)
        if visibility_limited:
            # Keep the lane clear, but hide the crossing until the stopping margin is lost.
            blocks = (Box(26., -12.3, 2., 20.) if car else Box(26., -5.2, 2., 8.),)
        else:
            blocks = (Box(11., -6.5 if car else -2.55, 2., 6. if car else 2.5),)
        target = (speed * (.6 + .8*hidden) if index == 3 else speed) + d.speed + d.priority
        log = ((0., 0., target),)
    elif mechanism == "lateral_cut_in":
        # At y=2 the footprints first touch laterally. Encroachment then persists to y=0.
        gap = (9., -2., -1., 9.)[index] - d.gap
        opponent = Actor("merge", gap, 4. - d.lane, 12. + d.speed)
        actors[0] = replace(actors[0], vx=15.)
        target = (1. + 3.*hidden if index == 3 else 2.) + d.priority
        if target <= 0:
            raise ValueError("Merge speed must be positive")
        log = ((0., 0., -target), (opponent.y / target, 0., 0.))
    else:
        actors[0] = replace(actors[0], vx=15.)
        actors.append(Actor("lead", 14., 0., 15., ax=-5.))
        if variant == "Hard Negative":
            queue = (PendingCommand(.6, "lead", 5.), PendingCommand(1.2, "lead", 0.))
        gap = (8., 18., 12., 8.)[index] - d.gap
        opponent = Actor("rear", -4.-gap, d.lane, 15.+d.speed)
        target = 15. + d.speed + d.priority
        if index == 3:
            tau = .4 + .8*hidden
        log = ((0., 0., 0.),)
    actors.append(opponent)
    root = Snapshot(tuple(actors), key, dt=dt, occluders=blocks, pending=queue,
                    mechanism=mechanism, delta_rule=d,
                    conflict_zones=(opponent.x,) if mechanism.startswith("occluded") else ())
    intent = Intent(opponent.actor_id, mode, tau, target, eligible_h(root, opponent), log)
    return replace(root, latent=(intent,), memory=(Controller(opponent.actor_id),))


def twins(mechanism: str, variant="Positive", **kwargs) -> tuple[Snapshot, Snapshot]:
    root = generate(mechanism, variant, mode="B0-Intent", **kwargs)
    return root, replace(root, latent=tuple(replace(z, mode="B1") for z in root.latent))
