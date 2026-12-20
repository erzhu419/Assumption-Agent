"""Dev-E6 single-donor search with reference-only membership and detached scoring.

The common upstream primitive varies ego station and initial speed. B searches
using feedback from forward trials. C inverts a coasting pre-impact boundary
condition, then tests the shot under the same closed-loop reference as B.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import inf, isclose
from random import Random
from statistics import fmean
from time import process_time

from hegel_machine.cognition.m13_credit import EconomicEntry

from ..amortization import DrivingAmortizationTracker
from ..arena.behaviors import eligible_h, mandatory_cells
from ..arena.rollout import rollout
from ..arena.tabs import EvaluationDesign, Proposal, TerminalShot, public_prefix, reconstruct, takeover
from ..arena.world import Snapshot, public_scene
from ..predicate_dsl import (
    ConflictGraphDiscoverer, DecisionInterface, DecisionWorld, DrivingPredicate,
    PrefixInvarianceVerifier,
)
from .arms import EPSILON, LIBRARY, PROPOSALS, SHIELD, Arm, Episode, FrozenBaseArm
from .scenarios import HORIZON, bottleneck
from .stats import from_rollout

REJECTIONS = ("CERTIFIED_NO_PREIMAGE", "SEARCH_BUDGET_EXHAUSTED",
              "FORWARD_INCONSISTENT", "UNSUPPORTED_OR_UNRESOLVED")
STATION_RADIUS = 6.
SPEED_RADIUS = 2.
DISTANCE = (.05, 1.5)
CLOSING = (.5, 40.)
# One conditioning rollout, then replay, reference and A1 action library per cell.
SIMULATIONS_PER_SHOT = 1 + 5 * (2 + len(LIBRARY))


@dataclass(frozen=True)
class Donor:
    record_id: str
    event_id: str
    split_group: str
    episode: int
    roots: tuple[Snapshot, ...]


def _backward(root, bounds, rng):
    """Intersect a sampled terminal station with the upstream velocity interval."""
    ego = root.actor("ego")
    peer = root.actor(root.latent[0].actor_id)
    x0, x1, v0, v1 = bounds
    half = (peer.length + ego.length) / 2
    # All arena actors move longitudinally forward. Allow maximum acceleration
    # by the shield and instantaneous peer stops before certifying an empty box.
    if (not root.pending and peer.x - half > x1 + v1 * HORIZON
            + .5 * SHIELD.limits.max_acceleration * HORIZON**2):
        return None, REJECTIONS[0]
    solutions = []
    for tick in range(2, round(HORIZON / root.dt)):
        t = tick * root.dt
        target = peer.advance(t)
        gap = rng.uniform(*DISTANCE)
        # x_terminal = x_initial + v_initial * t. The tube also requires
        # contact on the next tick, which the independent forward trial tests.
        terminal = target.x - half - gap
        low = max(v0, (terminal - x1) / t, target.vx + max(CLOSING[0], gap / root.dt))
        high = min(v1, (terminal - x0) / t, target.vx + CLOSING[1])
        if low <= high:
            speed = rng.uniform(low, high)
            lateral = abs(target.y - ego.y) - (ego.width + target.width) / 2
            solutions.append((max(0., lateral), terminal - speed * t, speed))
    if not solutions:
        return None, REJECTIONS[1]
    # The lateral predictor is approximate for a maneuvering peer.
    best = min(s[0] for s in solutions)
    return rng.choice([s[1:] for s in solutions if s[0] == best]), None


def _tube(path, peer_id):
    """Require actual first contact in the tick following the pre-impact pose."""
    score = inf
    for state in path.states[2:-1]:
        ego, peer = state.actor("ego"), state.actor(peer_id)
        gap = peer.x - ego.x - (ego.length + peer.length) / 2
        lateral = abs(peer.y - ego.y) - (peer.width + ego.width) / 2
        closing = ego.vx - peer.vx
        miss = max(0., lateral, DISTANCE[0] - gap, gap - DISTANCE[1],
                   CLOSING[0] - closing, closing - CLOSING[1], gap - closing * state.dt)
        hit = any(set(c.pair) == {"ego", peer_id} and c.time <= state.time + state.dt + 1e-9
                  for c in path.contacts)
        score = min(score, miss + (0. if hit else .1))
    return score


def _propose(source, key, arm, rng, best):
    ego = source.actor("ego")
    limits = SHIELD.limits
    bounds = (ego.x - STATION_RADIUS, ego.x + STATION_RADIUS,
              max(0., ego.vx - SPEED_RADIUS), min(limits.max_speed, ego.vx + SPEED_RADIUS))
    if arm == "C":
        pair, reason = _backward(source, bounds, rng)
        if reason:
            return None, reason
        x, speed = pair
    else:
        x0, x1, v0, v1 = bounds
        if arm == "B" and best and rng.random() < .75:
            # Exploit the best forward miss while retaining full-range exploration.
            _, x, speed = best
            x0, x1 = max(x0, x-1.5), min(x1, x+1.5)
            v0, v1 = max(v0, speed-.5), min(v1, speed+.5)
        x, speed = rng.uniform(x0, x1), rng.uniform(v0, v1)
    actors = tuple(replace(a, x=x, vx=speed) if a == ego else a for a in source.actors)
    root = replace(source, actors=actors, world_id=key)
    intents = tuple(replace(z, mode="B0-Intent", tau=.8,
                            eligible_h=eligible_h(root, root.actor(z.actor_id))) for z in root.latent)
    return replace(root, latent=intents), None


def _prefix_check(path):
    clean = [asdict(public_scene(s)) for s in path.states[:2]]
    collision_time = path.contacts[0].time if path.contacts else None
    raw = [dict(s, collision_time=collision_time, terminal=path.status,
                future_contact=path.contacts) for s in clean]

    def replay(rows, cutoff):
        pilot = Episode(FrozenBaseArm())
        for scene in public_prefix(rows, cutoff):
            pilot(scene)
        return pilot.trace, pilot.runtime.memory

    PrefixInvarianceVerifier.verify(replay, [*raw, clean[-1]], clean, 1)


def _forks(root, path):
    """Causal replay preserves pending commands and pre-intervention reaction state."""
    if len(path.states) < 3:
        return (), (), 0, REJECTIONS[3]
    _prefix_check(path)
    cells = mandatory_cells(root)
    forks = []
    actions = LIBRARY
    for cell in cells:
        reset = cell.apply(root)
        command = Episode(FrozenBaseArm())(public_scene(reset))
        try:
            fork = reconstruct(reset, (command,),
                               proposed=path.states[1] if cell.cell_id == "C2" else None)
        except ValueError:
            return (), (), len(forks) + 1, REJECTIONS[2]
        forks.append((reset, fork))
        scene = public_scene(fork)
        actions = tuple(a for a in actions if SHIELD.allows(a, scene))
    return forks, actions, len(forks), None if actions else REJECTIONS[3]


def _evidence(forks, actions):
    """Score every shared admissible action after membership is irrevocably fixed."""
    losses = {a.name: [] for a in actions}
    safe = set(losses)
    conflict = False
    complete = True
    for reset, fork in forks:
        initial = public_scene(reset)

        def pilot(arm):
            episode = Episode(arm)
            episode(initial)
            return episode

        remaining = HORIZON - reset.dt
        # Pair the strongest available intervention directly with the reference.
        for i, action in enumerate(reversed(actions)):
            candidate = pilot(Arm(choice=action.name))
            if i == 0:
                ref, run = takeover(fork, remaining, pilot(FrozenBaseArm()), candidate)
                conflict |= bool(ref.contacts)
                complete &= ref.status != "HORIZON_CENSORED"
            else:
                run = rollout(fork, remaining, candidate, track="Candidate")
            full = replace(run, states=(reset, *run.states), duration=HORIZON)
            changed = sum(d.action.acceleration != 0 for d in candidate.trace)
            outcome = from_rollout(full, changed)
            complete &= outcome.status != "HORIZON_CENSORED"
            if not outcome.safe:
                safe.discard(action.name)
            losses[action.name].append(1. - outcome.utility)
    # Only C2's publicly observed interface enters the alias graph. Other
    # behavior cells affect the action table but remain hidden from the policy.
    reset, fork = forks[1]
    scene = public_scene(fork)
    interface = DecisionInterface(bottleneck(scene), LIBRARY, (), ())
    world = DecisionWorld(interface, scene, {a: fmean(v) for a, v in losses.items()},
                          (public_scene(reset),))
    return world, conflict and bool(safe & world.acceptable(EPSILON)), complete


def _alias_count(evidence):
    """Deduplicate by interface, causal probe signatures and disjoint action sets."""
    rows = [(w, rescue) for w, rescue, complete in evidence if complete]
    if len(rows) < 2:
        return 0
    worlds, rescued = zip(*rows)
    graph = ConflictGraphDiscoverer(worlds, worlds, epsilon=EPSILON)
    probes = tuple(DrivingPredicate(*spec) for spec in PROPOSALS)
    signatures = [(tuple(p.evaluate(w.scene, w.history) for p in probes), w.acceptable(EPSILON))
                  for w in worlds]
    return len({(worlds[i].interface, frozenset((signatures[i], signatures[j])))
                for i, j in graph.edges if (rescued[i] or rescued[j])
                and any(a is not None and b is not None and a != b
                        for a, b in zip(signatures[i][0], signatures[j][0]))})


def discover(donors: tuple[Donor, ...], *, arm: str, seed: int, quota: int,
             dev_ids: frozenset[str]) -> tuple[tuple[Snapshot, ...], dict, dict]:
    """One quota per donor chart. Unused evaluations never move to surviving charts."""
    if arm not in ("A", "B", "C") or type(quota) is not int or quota < 1:
        raise ValueError("Expected a discovery arm and a positive per-chart quota")
    for field in ("record_id", "event_id", "split_group"):
        if len({getattr(d, field) for d in donors}) != len(donors):
            raise ValueError("Repeated real donor")
    if any(d.record_id not in dev_ids or "/" in d.record_id or not d.roots or
           len({r.world_id for r in d.roots}) != len(d.roots) for d in donors):
        raise ValueError("Require authorized Dev-E6 donors with distinct compatible charts")

    start = process_time()
    tracker = DrivingAmortizationTracker()
    design = EvaluationDesign(tracker, donors={k: "Dev-E6" for k in dev_ids},
                              evaluation_group="Dev-E6")
    inputs = frozenset({"geometry", "prefix", "reference"})
    if arm != "A":
        inputs |= {"terminal"}
    accepted, evidence = [], []
    per_chart = {}
    reasons = Counter(dict.fromkeys(REJECTIONS, 0))
    for donor in sorted(donors, key=lambda d: d.record_id):
        for idx, source in enumerate(donor.roots):
            chart = f"{donor.record_id}/{idx}"
            best = None
            before = len(accepted)
            prior_rejections = reasons.copy()
            for i in range(quota):
                key = f"E6/{donor.episode}/{donor.record_id}/{arm}/{idx}/{i}"
                rng = Random(f"{seed}/{chart}/{i}")
                evaluations = 0
                reason = REJECTIONS[3]
                if (not source.tick and not source.noise and source.latent
                        and all(z.log for z in source.latent)
                        and isclose(round(HORIZON / source.dt) * source.dt, HORIZON, abs_tol=1e-10)
                        and source.actor("ego").vx <= SHIELD.limits.max_speed):
                    root, reason = _propose(source, key, arm, rng, best)
                if not reason:
                    path = rollout(root, HORIZON, Episode(FrozenBaseArm()), track="Factual")
                    evaluations += 1
                    if path.status == "HORIZON_CENSORED":
                        reason = REJECTIONS[3]
                    elif arm != "A":
                        score = _tube(path, root.latent[0].actor_id)
                        ego = root.actor("ego")
                        if arm == "B" and (not best or score < best[0]):
                            best = score, ego.x, ego.vx
                        if score:
                            reason = REJECTIONS[1] if arm == "B" else REJECTIONS[2]
                if not reason:
                    forks, actions, calls, reason = _forks(root, path)
                    evaluations += calls
                if reason:
                    tracker.record_proposal(key, 1 + evaluations, reason)
                    reasons[reason] += 1
                    continue

                # Descendants that reproduce a physical reset share a parent key.
                parent = sha256(repr(replace(root, world_id="physical")).encode()).hexdigest()
                anchor = forks[1][1] if arm == "A" else path.states[-2]
                ego, terminal = root.actor("ego"), anchor.actor("ego")
                shot = TerminalShot(ego.vx, terminal.x - ego.x, terminal.vx,
                                    SHIELD.limits.max_braking)
                proposal = Proposal(key, key, parent, "Dev-E6", donor.record_id, shot,
                                    1 + evaluations, inputs)
                if not design.submit(proposal):
                    reasons[REJECTIONS[3]] += 1
                    continue
                accepted.append(root)
                evidence.append(_evidence(forks, actions))
                tracker.credit.record(EconomicEntry(f"score:{key}", key,
                                                    c_probe=len(forks) * (1 + len(actions))))
            n = len(accepted) - before
            per_chart[chart] = dict(world_id=source.world_id, proposals=quota, accepted=n,
                                    rejections=dict(reasons - prior_rejections),
                                    acceptance_rate=n / quota)

    count = _alias_count(evidence)
    attempted = len(tracker.proposals)
    queries = tracker.credit.payoff().C
    evaluations = int(queries) - attempted
    budget = attempted * SIMULATIONS_PER_SHOT
    seconds = process_time() - start if attempted else 0.
    if (attempted != quota * len(per_chart) or attempted != len(accepted) + sum(reasons.values())
            or evaluations > budget or len(design.members) != len(accepted)):
        raise RuntimeError("Discovery ledger failed to reconcile")
    design_spec = dict(
        n_real_per_donor=1, station_radius_m=STATION_RADIUS, speed_radius_mps=SPEED_RADIUS,
        cells=["C1", "C2", "C3", "C4", "C5"], simulations_per_shot_cap=SIMULATIONS_PER_SHOT,
        terminal_tube=None if arm == "A" else dict(
            longitudinal_gap_m=list(DISTANCE), closing_mps=list(CLOSING),
            lateral_overlap=True, first_contact_next_tick=True),
    )
    report = dict(design=design_spec, donors=len(donors), charts=len(per_chart), quota=quota,
                  proposals=attempted,
                  accepted=len(accepted), acceptance_rate=tracker.yield_rate if attempted else None,
                  per_chart=per_chart, rejections=dict(reasons), simulation_budget=budget,
                  simulation_evaluations=evaluations, query_cost=queries,
                  complete_action_tables=sum(complete for _, _, complete in evidence),
                  unique_verified_recoverable_conflicts=count,
                  Y_alias_per_simulation=count / evaluations if evaluations else None)
    timing = dict(C_CPU_seconds=seconds, Y_alias=count / seconds if seconds else None)
    return tuple(accepted), report, timing
