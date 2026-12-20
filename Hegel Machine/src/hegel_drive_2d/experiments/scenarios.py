"""Frozen Layer 1 design. Only the bottleneck and Scene may enter a policy.

The four banks use uniform product measures within each physical stratum.
CHARTS fixes the reference measures mu_c for the one-dimensional safety sweeps.
Every policy sees the same physical nodes under both quadrature measures.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ..adapters.scene import Scene
from ..arena.behaviors import eligible_h
from ..arena.rollout import VisibilityClock, classify_visibility as reactive_report, step
from ..arena.safevol import Chart
from ..arena.world import (
    MECHANISMS, VARIANTS, Actor, Box, Controller, Intent, PendingCommand, RuleDeviation, Snapshot,
    indexed_rng,
)

SPLITS = ("discovery", "verification", "sentinel", "heldout_eval")
DT = .4
HORIZON = 7.2
MIN_HEADWAY = .8  # Scenario rule in seconds for following or entering an occupied lane.

# These are additional physical strata. Keep the matched positive/negative
# controls and their shared nuisance draws independent of the extra regimes.
EXTRA_STRATA = {
    "occluded_crossing": ("Hard Negative / Far", "Close Follower", "Hard Negative / Close Follower"),
    "occluded_intersection": ("Hard Negative / Far", "Close Follower", "Hard Negative / Close Follower"),
    "lateral_cut_in": ("Hard Negative / Far", "Urban", "Hard Negative / Urban"),
    "coupled_lead_rear": ("Distant Follower",),
}
MATCHED_CONTROLS = {"Hard Negative": "Positive", "Hard Negative / Close Follower": "Close Follower",
                    "Hard Negative / Urban": "Urban"}


@dataclass(frozen=True)
class Case:
    root: Snapshot
    variant: str
    twin_id: str | None = None


def bottleneck(scene: Scene) -> tuple[int, ...]:
    """Q uses a single frame. Unknown coverage occupies its own bin."""
    return (int(scene.speed // 5),
            -1 if scene.front_gap is None else int(min(scene.front_gap, 40.) // 10),
            int(scene.occluder_gap < 32.), int(scene.lateral_clearance < 2.5),
            -1 if scene.rear_gap is None else int(scene.rear_gap < 16.))


def _chart(name, lower, upper):
    # Each chart has unit mass and a symmetric Beta(2,2) density on its physical interval.
    def density(z):
        u = (z - lower) / (upper - lower)
        return 6 * u * (1 - u) / (upper - lower)

    return Chart(name, lower, upper, density)


CHARTS = MappingProxyType({
    "occluded_crossing": _chart("arrival lag (s)", -1.5, 1.5),
    "occluded_intersection": _chart("intersection arrival lag (s)", -1.5, 1.5),
    "lateral_cut_in": _chart("adjacent vehicle gap (m)", 1., 12.),
    "coupled_lead_rear": _chart("rear gap (m)", 3., 22.),
})


def _assign(root, actor, speed, log, tau=.8):
    intent = Intent(actor.actor_id, "B0-Intent", tau, speed, eligible_h(root, actor), log)
    return replace(root, latent=(*root.latent, intent),
                   memory=(*root.memory, Controller(actor.actor_id)))


def _crossing(key, mechanism, variant, u, point):
    car = mechanism == "occluded_intersection"
    following = variant in ("Close Follower", "Hard Negative / Close Follower")
    length, width, rate = (2., 4., 5.) if car else (.6, .6, 2.)
    # Main-road traffic approaches a faster intersection or an urban crosswalk.
    speed = (17.8 if car else 13.4) + .6 * u[0]
    arrival = (3.10 if car else 2.40) + .08 * u[1]
    lag = .40 + .1 * u[4]
    if variant == "Ambiguous":
        speed = 8.8 + .6 * u[0]
        arrival = (3.10 if car else 2.66) + .1 * u[1]
        lag = .08 * (u[4] - .5)
    elif following:
        # Slower platoon. The crossing is already partly traversed at arrival.
        speed = 10.2 + .5 * u[0]
        arrival = (3.10 if car else 2.74) + .06 * u[1]
        lag = -.48 + .12 * u[4]
    elif variant == "Hard Negative / Far":
        lag = 3. + u[4]
    elif variant == "Boundary":
        # Arrival at the last time the two footprints could overlap.
        lag = (1 + width/2) / rate + (2 + length/2) / speed + .16 * (u[4] - .5)
    if point is not None:
        lag = point
    distance = arrival * speed
    ego = Actor("ego", 0., 0., speed)
    # A near-side obstruction gives the intersection driver time to hesitate.
    # A far-side obstruction keeps the crossing hidden beyond the stopping margin.
    early = car and variant != "Ambiguous"
    x = (14. if following else 18.) + u[2] if early else distance - 3. + u[2]
    edge = 2.8 if early else 1.05
    depth = 7. + 2. * u[3] if not car else 16. + 2. * u[3]
    if variant == "Hard Negative / Far":
        edge = 5. + u[2]
    root = Snapshot((ego,), key, dt=DT, mechanism=mechanism,
                    occluders=(Box(x, -edge - depth/2, 2., depth),))
    # Matched controls retain the obstruction and any follower on a road
    # without an intersecting lane or marked crossing.
    if variant not in MATCHED_CONTROLS:
        actor = Actor("cross", distance, -rate * (arrival + lag), 0., rate, length, width)
        root = replace(root, actors=(*root.actors, actor), conflict_zones=(distance,))
        root = _assign(root, actor, rate, ((0., 0., rate),))
    if following:
        gap = 7. + u[3]
        rear = Actor("rear", -gap - 4., 0., speed - 2.45)
        root = replace(root, actors=(*root.actors, rear),
                       delta_rule=RuleDeviation(gap=max(0., speed * MIN_HEADWAY - gap)))
        root = _assign(root, rear, rear.vx, ((0., 0., 0.),))
    return root


def _cut_in(key, mechanism, variant, u, point):
    urban = variant in ("Urban", "Hard Negative / Urban")
    speed = (12.8 if urban else 15.3) + .8 * u[0]
    closing = 3.6 + .3 * u[1]
    rate = 1.9 + .2 * u[2]
    height = 4.05 + .1 * u[3]
    gap = 4.4 + .4 * u[4] if point is None else point
    if variant in MATCHED_CONTROLS:
        height -= DT * rate
        rate = 0.
    elif variant == "Hard Negative / Far":
        # A faster vehicle changes lanes well ahead and pulls away.
        gap = 19. + 3. * u[4]
        closing = -.5 - u[1]
    elif variant == "Boundary":
        gap = closing * (height - 2.) / rate + .3 * (u[4] - .5)
    elif variant == "Ambiguous":
        rate = .3 + 2. * u[2]
    ego = Actor("ego", 0., 0., speed)
    actor = Actor("merge", gap + 4., height, speed - closing)
    deficit = max(0., speed * MIN_HEADWAY - gap) if rate else 0.
    root = Snapshot((ego, actor), key, dt=DT, mechanism=mechanism,
                    delta_rule=RuleDeviation(gap=deficit))
    log = ((0., 0., -rate), (height/rate, 0., 0.)) if rate else ((0., 0., 0.),)
    return _assign(root, actor, rate, log)


def _coupled(key, mechanism, variant, u, point):
    speed = 15.3 + .8 * u[0]
    gap = 8. + .3 * u[1]
    decel = 5.6 + .2 * u[2]
    rear = 7. + u[3] if point is None else point
    # A traffic wave. The lead brakes briefly, then accelerates back into
    # moving traffic. The following vehicle has a lower cruising speed.
    pending = (PendingCommand(.8, "lead", 0.), PendingCommand(2.4, "lead", 2.),
               PendingCommand(4., "lead", 0.))
    rear_speed = target = speed - 2.45
    log = ((0., 0., 0.),)
    if variant == "Hard Negative":
        rear, decel = 13. + 2. * u[3], .6 + .4 * u[2]
        pending = (PendingCommand(.4, "lead", decel + .4), PendingCommand(.8, "lead", 0.))
    elif variant == "Boundary":
        # A short deceleration with residual closing speed at the horizon.
        decel = 1. + .2 * u[2]
        pending = (PendingCommand(.8, "lead", 0.),)
    elif variant == "Ambiguous":
        rear = 10. + 2. * u[3]
        pending = (PendingCommand(1.2, "lead", 0.), PendingCommand(2.4, "lead", 2.),
                   PendingCommand(4.8, "lead", 0.))
    elif variant == "Distant Follower":
        # A sustained stop wave with a distant vehicle already slowing down.
        gap = 6.2 + .4 * u[1]
        decel = 5.8 + .1 * u[2]
        pending = (PendingCommand(1.6, "lead", 0.),)
        rear = 21. + 2. * u[3]
        rear_speed, target = speed - 4., speed - 10.
        log = ((0., -5., 0.), (1.2, 0., 0.))
    ego = Actor("ego", 0., 0., speed)
    lead = Actor("lead", gap + 4., 0., speed, ax=-decel)
    actor = Actor("rear", -rear - 4., 0., rear_speed)
    root = Snapshot((ego, lead, actor), key, dt=DT, mechanism=mechanism, pending=pending,
                    delta_rule=RuleDeviation(gap=max(0., speed * MIN_HEADWAY - rear)))
    tau = .4 + .8 * u[4] if variant == "Ambiguous" else .8
    return _assign(root, actor, target, log, tau)


def _make(key, mechanism, variant, u, point=None):
    build = {"lateral_cut_in": _cut_in, "coupled_lead_rear": _coupled}.get(mechanism, _crossing)
    return build(key, mechanism, variant, u, point)


def _stratified(key, count):
    """Independent permutations and jitter for each physical parameter."""
    columns = []
    for axis in range(5):
        strata = sorted(range(count), key=lambda i: indexed_rng(key, str(axis), i, "order"))
        columns.append([(k + indexed_rng(key, str(axis), i, "jitter")) / count
                        for i, k in enumerate(strata)])
    return zip(*columns)


def make_bank(split: str, seed: int, count: int) -> tuple[Case, ...]:
    """Equal allocation per chart and stratum, with paired empty-shadow controls."""
    if split not in SPLITS or type(count) is not int or count < 1:
        raise ValueError("Invalid split or stratum count")
    cases = []
    for mechanism in MECHANISMS:
        for variant in (*VARIANTS, *EXTRA_STRATA[mechanism]):
            key = f"{seed}/{split}/{mechanism}/{variant}"
            # Match nuisance draws within pairs. At the second frame the parallel
            # car has exactly the same observed pose as its encroaching counterpart.
            draw = f"{seed}/{split}/{mechanism}/{MATCHED_CONTROLS.get(variant, variant)}"
            for i, u in enumerate(_stratified(draw, count)):
                root = _make(f"{key}/{i}-of-{count}", mechanism, variant, u)
                paired = variant == "Ambiguous" and mechanism.startswith("occluded")
                cases.append(Case(root, variant, root.world_id if paired else None))
                if paired:
                    empty = replace(root, actors=(root.actor("ego"),), latent=(), memory=(),
                                    world_id=root.world_id + "/empty")
                    cases.append(Case(empty, "Empty", root.world_id))
    return tuple(cases)


def phase_root(mechanism: str, point: float, seed: int = 42) -> Snapshot:
    """Sweep one physical coordinate with common nuisance parameters per chart."""
    chart = CHARTS[mechanism]
    if not chart.lower <= point <= chart.upper:
        raise ValueError("Point outside chart")
    key = f"{seed}/phase/{mechanism}"
    return _make(f"{key}/{point}", mechanism, "Positive", next(_stratified(key, 1)), point)


def classify_visibility(root: Snapshot) -> str:
    """Label under a coasting reference and one tick of sensor/actuation delay.

    A fixed longitudinal stop line certifies only the transverse crossing model.
    Unresolved moving targets retain UNKNOWN, including rear substitution risk.
    """
    ego = root.actor("ego")
    peers = tuple(a for a in root.actors if a != ego)
    if not peers:
        return "NO-EXPOSURE"
    crossing = next((a for a in peers if a.actor_id == "cross"), None)
    if crossing is None:
        state = root
        while state.time < HORIZON:
            state = step(state, 0.)
            ego = state.actor("ego")
            if any(a != ego and a.closing(ego, HORIZON - state.time) for a in state.actors):
                return "UNKNOWN"
        unresolved = any(a != ego and a.closing(ego) for a in state.actors)
        return "UNKNOWN" if unresolved else "NO-EXPOSURE"
    if not crossing.closing(ego, HORIZON):
        return "NO-EXPOSURE"
    line = crossing.x - (ego.length + crossing.length) / 2
    state = root
    while not state.visible(state.actor("ego"), state.actor("cross")):
        if state.time >= HORIZON:
            return "UNKNOWN"
        state = step(state, 0.)
    t = state.time
    clock = VisibilityClock(t, t, t, t, t + root.dt)
    return reactive_report(root, line, 6., clock, reference=0.).tier
