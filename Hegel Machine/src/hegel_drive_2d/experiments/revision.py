"""Local repair proposals, held bridge tests, and transactional authorization."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from json import dumps
from math import isfinite
from statistics import fmean, stdev

from hegel_machine.cognition.m13_calibration_graph import DecisionMarginCertificate
from hegel_machine.cognition.m13_contracts import ContractLifecycle, DecoderContract, MeasurementReceipt
from hegel_machine.cognition.m13_credit import AssetKey, EconomicEntry, StructuralBits
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_observation_design import ProspectiveRisk, RiskAssessment

from ..amortization import DrivingAmortizationTracker
from ..arena.behaviors import mandatory_cells
from ..bridges import DrivingBridgeVerifier, PairedEffect, WorldHypothesis
from ..counterexample_store import CounterexampleStore, ScopeStatus
from ..predicate_dsl import DrivingPredicate
from ..runtime_policy import KnowledgeGuard, LocalSupport, Rule
from ..theory_graph import DrivingAssumption, DrivingTheoryGraph
from .scenarios import HORIZON
from .arms import (
    Arm, FrozenBaseArm, Q_DIMS, SHIELD, features, library, rank_mean, simulate, verify_prefix,
)

# Local bandwidths in metres. Coverage bits keep an empty corridor distinct
# from an unknown one without manufacturing a finite distance for either.
RANGES = {"occluder_gap": 5., "occluder_lateral": 2., "conflict_zone_gap": 6.,
          "merge_gap": 2., "rear_gap": 2., "front_gap": 2.}
COVERAGE = ("occluder_present", "conflict_zone_present", "merge_visible",
            "rear_known", "rear_empty", "front_known", "front_empty")
BUDGET_PER_ROOT = 5


@dataclass(frozen=True)
class Proposal:
    predicate: DrivingPredicate
    guard: KnowledgeGuard
    action: str
    margin: float
    regret: float
    standard_error: float

    def applies(self, scene, history, vertical):
        return (self.guard.assess(features(scene, vertical)) == "ACTIVE"
                and self.predicate.evaluate(scene, history))

    def risk(self, point, scene):
        # The passive measurement model has no noise in these charts. Require
        # finite local coverage and a positive observed advantage over coasting.
        coords = tuple(point[k] for k in self.guard.dimensions)
        distances = [support.distance(coords) for support in self.guard.supports]
        nearby = sum(d <= 1 for d in distances)
        failures = set()
        if not nearby:
            failures.add("geometry")
        if self.margin <= 0:
            failures.add("decision")
        return ProspectiveRisk(RiskAssessment(min(distances), 1 / max(nearby, 1), 0.,
                                              frozenset(failures), self.margin), None)


def _clusters(samples, predicate, vertical):
    """Group measured centers contained in one another's local support.

    Overlap in unobserved space alone supplies no evidence of connectivity.
    The runtime still checks every applicable guard and intersects actions.
    """
    groups = defaultdict(list)
    for sample in samples:
        w = sample.world
        if not predicate.evaluate(w.scene, w.history):
            continue
        point = features(w.scene, vertical)
        dims = Q_DIMS
        if vertical:
            measured = tuple(k for k in RANGES if k in point and isfinite(point[k]))
            dims = (*dims, *COVERAGE, *measured)
        ball = LocalSupport(tuple(point[k] for k in dims), tuple(RANGES.get(k, .5) for k in dims))
        groups[dims].append((ball, sample))

    for dims, rows in groups.items():
        remaining = dict(enumerate(rows))
        while remaining:
            component = [remaining.pop(next(iter(remaining)))]
            for ball, _ in component:
                neighbors = [i for i, (other, _) in remaining.items()
                             if ball.distance(other.center) <= 1.]
                component.extend(remaining.pop(i) for i in neighbors)
            guard = KnowledgeGuard(dims, tuple(dict.fromkeys(b for b, _ in component)))
            yield guard, [s for _, s in component]


def _proposals(arm, samples, predicates):
    """Freeze each local ranking on discovery data before consulting held roots."""
    if not arm.vertical:
        predicates = (DrivingPredicate("incumbent", "True"),)
    for p in predicates:
        for guard, rows in _clusters(samples, p, arm.vertical):
            local = [s.world for s in rows]
            if any("coast" not in w.losses for w in local):
                continue
            choices = []
            for action in rank_mean(local):
                if action == "coast":
                    break
                advantages = [w.losses["coast"] - w.losses[action] for w in local]
                margin = fmean(advantages)
                if margin <= 0:
                    continue
                regret = fmean(w.losses[action] - min(w.losses.values()) for w in local)
                error = stdev(advantages) / len(local)**.5 if len(local) > 1 else 0.
                choices.append(Proposal(p, guard, action, margin, regret, error))
            if choices:
                top = choices[0].action
                witness = max(rows, key=lambda s: s.world.losses["coast"] - s.world.losses[top])
                yield choices, witness


def _reading(key, scene, value, tag):
    return MeasurementReceipt(f"{key}/{tag}/{scene.time}", "prefix", "scene@1", 1, 1,
                              key, key, key, scene.time, None, (), {"time": scene.time},
                              {"value": value}, None, 1., False)


def _observations(verifier, proposal, sample, vertical):
    """Fit each dependency at reset and test its second, held measurement.

    The exact simulated sensors admit a product of scalar motion envelopes.
    Every factor must pass. No joint velocity or acceleration is fitted on held
    data, and no retrospective evidence is supplied to this prospective test.
    """
    before, now = sample.world.history[-1], sample.world.scene
    first, second = (features(s, vertical) for s in (before, now))
    key = sample.reference.run.states[0].world_id
    dims = set(proposal.guard.dimensions)
    dims.update(d.split(".")[1] for d in proposal.predicate.dependencies())
    for dim in sorted(dims):
        # The static map approaches at ego speed. Q and presence bits are
        # locally constant. Dynamic tracks use a fixed 0.2 SI grid.
        if dim in {"occluder_gap", "conflict_zone_gap"}:
            velocities = (-before.speed,)
        elif dim in {"merge_gap", "rear_gap", "front_gap"}:
            peer = getattr(before, dim.removesuffix("_gap") + "_speed")
            closing = before.speed - peer
            # Fit a relative speed envelope from the reset frame. Average
            # speed over a tick differs by at most a_max * dt / 2.
            rate = closing if dim == "rear_gap" else -closing
            velocities = tuple(rate + i / 5 for i in range(-8, 9))
        elif dim in {"front_speed", "lateral_clearance"}:
            velocities = tuple(i / 5 for i in range(-40, 21))
        else:
            velocities = (0.,)
        x0, x1 = first.get(dim), second.get(dim)
        observed = all(v is not None and isfinite(v) for v in (x0, x1))
        bank = ([WorldHypothesis(f"{key}/{dim}/{v}", dim, "prefix", x0, v)
                 for v in velocities] if observed else [])
        decoder = DecoderContract(dim, 1, "scene@1", {}, None,
                                  {"z_hat": "raw.value", "z_var": "0", "valid": "True"},
                                  {}, ContractLifecycle.VALIDATED)
        yield verifier.verify_obs(
            decoder, bank, fit=[_reading(key, before, x0, dim)] if observed else [],
            held=[_reading(key, now, x1, dim)] if observed else [], cutoff=now.time,
            required_charts={dim}, exhaustive=True,
        )


def _timing(verifier, scene, primitive):
    """Intersect the free execution window with constant-velocity deadlines.

    Require completion before coasting to a mapped zone. For moving peers a
    delay d consumes d times closing speed of the primitive's minimum margin.
    This yields the last possible start with clearance on both longitudinal
    sides. The rollout still tests nonlinear behavior independently.
    """
    start = scene.time
    duration = primitive.duration
    latest = HORIZON - duration
    if scene.speed:
        latest = min(latest, start + scene.conflict_zone_gap / scene.speed - duration)
    feasible = SHIELD.allows(primitive, scene)
    for gap, closing, acceleration in (
        (scene.front_gap, scene.speed - scene.front_speed, -primitive.acceleration),
        (scene.rear_gap, scene.rear_speed - scene.speed, primitive.acceleration),
    ):
        if gap is None:
            feasible = False
        elif closing > 0 and isfinite(gap):
            margin = SHIELD._min_gap(gap, -closing, acceleration, duration) - SHIELD.clearance
            latest = min(latest, start + margin / closing)
    windows = [(start, latest + duration)] if feasible and latest >= start else []
    return verifier.verify_exec(windows, start, duration)


class HorizontalBridge:
    """Authorize only edits passing mandatory cells and both sentinel anchors."""

    def __init__(self, arm):
        self.arm = arm
        arm.graph = DrivingTheoryGraph(Hegel2DHybridEngine(vertical_enabled=arm.vertical))
        self.store = CounterexampleStore(arm.graph)
        self.tracker = DrivingAmortizationTracker(arm.graph.hybrid.credit)
        self.verifier = DrivingBridgeVerifier()
        self.audit = []
        self.queries = 0
        self.rollouts = 0

    def _run(self, root, arm, track="Candidate"):
        self.rollouts += 1
        return simulate(root, arm, track)

    def revise(self, train, held, predicates, sentinel, base, previous, budget):
        """Give each cluster a first attempt before spending spare cells on retries."""
        current = dict(previous)
        pending = deque()
        for choices, sample in _proposals(self.arm, train, predicates):
            top = choices[0]
            eligible = [s for s in held if top.applies(s.world.scene, s.world.history,
                                                       self.arm.vertical)]
            pending.append((choices, sample, eligible, 1, None))
        while pending:
            choices, sample, eligible, rank, witness = pending.popleft()
            proposal = choices[rank - 1]
            cost = BUDGET_PER_ROOT * len(eligible)
            if not eligible or self.queries + cost > budget:
                self.audit.append(dict(predicate=proposal.predicate.name, released=False,
                                       action=proposal.action, rank=rank,
                                       reason="NO_SUPPORT" if not eligible else "BUDGET"))
                continue
            if witness is None:
                witness = self._record(proposal, sample)
            released = self._verify(proposal, witness, rank, eligible, sentinel, base,
                                    previous, current)
            if not released and rank < len(choices):
                pending.append((choices, sample, eligible, rank + 1, witness))

    def _record(self, proposal, sample):
        """Keep one discovery witness through all attempts at the same repair."""
        p = proposal.predicate
        source = sample.reference.run.states[0].world_id
        key = f"{p.name}_{len(self.audit)}"
        point = features(sample.world.scene, self.arm.vertical)
        receipt = _reading(source, sample.world.scene, point[proposal.guard.dimensions[-1]], key)
        return self.store.record(
            receipt, event_id=source, split_group="discovery", parent_drive_id=source,
            state_origin="arena", failed_bridge="do", proposed_action="coast",
            observed_outcome=sample.reference.run.status, predicate_versions=(f"{p.name}@{p.version}",),
        )

    def _verify(self, proposal, witness, rank, held, sentinel, base, previous, current):
        arm, verifier = self.arm, self.verifier
        p, action = proposal.predicate, proposal.action
        policy_id = f"{p.name}_{len(self.audit)}"
        key = f"{policy_id}@{p.version}"
        source = witness.event_id
        candidate = Arm(arm.regime, choice=action)
        effects, observations, timings = [], [], []
        roots = set()
        build_ticks = 0
        for row in held:
            observations.extend(_observations(verifier, proposal, row, arm.vertical))
            scene = row.world.scene
            primitive = next(a for a in library(arm.regime, scene.speed) if a.name == action)
            timings.append(_timing(verifier, scene, primitive))
            root = row.reference.run.states[0]
            roots.add(root.world_id)
            # Without peers all cells reduce to the same physical assignment.
            cells = ([(cell.cell_id, cell.apply(root)) for cell in mandatory_cells(root)]
                     if root.latent else [(f"C{i+1}", root) for i in range(BUDGET_PER_ROOT)])
            for cell, frozen in cells:
                ref = self._run(frozen, FrozenBaseArm(arm.regime), "Reference")
                new = self._run(frozen, candidate)
                effects.append(PairedEffect.from_rollouts(cell, ref.run, new.run))
                build_ticks += len(ref.decisions) + len(new.decisions)
                self.queries += 1

        # At least half the finite reference mass is uniform, the remainder
        # can concentrate on the least favorable mandatory pair.
        gains = [e.gain for e in effects]
        lower = .5 * (fmean(gains) + min(gains))
        proposed = {}
        for root in sentinel:
            ref = current[root.world_id]
            if proposal.applies(ref.scenes[1], ref.scenes[:1], arm.vertical):
                proposed[root.world_id] = self._run(root, candidate)
            else:
                proposed[root.world_id] = ref

        def retains(anchor):
            deltas = []
            for event, trial in proposed.items():
                old, new = anchor[event].outcome, trial.outcome
                change = PairedEffect(event, new.utility - old.utility, old.contacts, new.contacts)
                if (change.contact_vetoes(verifier.severe, verifier.escalation)
                        or (old.safe and not new.safe)):
                    return False
                deltas.append(change.gain)
            return fmean(deltas) >= 0

        anchors = dict(pi_0=retains(base), pi_previous=retains(previous))
        verdict = verifier.verify_all(
            min(observations, key=lambda obs: obs.passed), effects,
            min(timings, key=lambda timing: timing.passed), mandatory_roots=roots,
            lcb_pop=lower, dual_anchor_pass=all(anchors.values()),
            core_only=True, scope_observable=True,
        )
        # Disjoint decisions share the measured predicate and have independent
        # action contracts. Neither can replace the other in the frozen registry.
        contract = replace(p.compile_policy({action: f"z.{p.name}"}), policy_id=policy_id)
        rule = Rule(key, proposal.guard, {action}, p, proposal.risk, contract)

        def stage(graph):
            for name, item in ((p.name, p.compile_scalar_contract()), (policy_id, contract)):
                identity = type(item), name, p.version
                if identity not in graph.hybrid.contracts:
                    graph.hybrid.register_contract(item)
                elif graph.hybrid.contracts[identity] != item:
                    raise ValueError("Conflicting contract")
            chain = DrivingAssumption(p.sensor, f"decode_{p.name}@{p.version}", f"{p.name}@{p.version}",
                                      f"scope_{key}", key)
            # This certificate concerns the sign of the finite-sample mean.
            # It makes no worst-case or population-level safety claim.
            cert = DecisionMarginCertificate(
                key, action, proposal.margin, chain.premises, proposal.standard_error,
                dict.fromkeys(chain.premises, 1.), 0., proposal.regret, len(effects),
                dict.fromkeys(chain.premises, source), guarantee="posterior_sign")
            graph.register_assumption(chain, cert)

        def validate(graph):
            if not graph.authorize(key, verdict):
                return False
            # Check the deployed graph against the very same intervention
            # that was verified, including any older overlapping rules.
            old = arm.rules
            arm.rules = (*old, rule)
            try:
                for row in held:
                    trial = self._run(row.reference.run.states[0], arm)
                    if (trial.decisions[1].action.name != action
                            or not verify_prefix(arm, (p,), trial)):
                        return False
                for root in sentinel:
                    k = root.world_id
                    if proposed[k] is not current[k]:
                        actual = self._run(root, arm)
                        if actual.outcome != proposed[k].outcome:
                            return False
                        proposed[k] = actual
                return True
            finally:
                arm.rules = old

        repair = self.store.repair(witness.receipt.receipt_id, p.expression,
                                   repr(proposal.guard), stage, validate)
        released = repair.scope.status == ScopeStatus.ACTIVE
        reason = verdict.intervention.release_decision.value
        if verdict.passed and not released:
            reason = "POLICY_REPLAY_MISMATCH"
        self.tracker.record_proposal(key, build_ticks, None if released else reason)
        if released:
            current.update(proposed)
            arm.rules += (rule,)
            self._account(key, proposal, held, build_ticks)
        self.audit.append(dict(decision=key, predicate=p.name, action=action,
                               witness=witness.receipt.receipt_id, rank=rank,
                               dimensions=list(proposal.guard.dimensions),
                               supports=len(proposal.guard.supports), roots=len(held),
                               mean_advantage=proposal.margin, expected_regret=proposal.regret,
                               cells=len(effects), lower_gain=lower, anchors=anchors,
                               observation_checks=len(observations),
                               censored=sum(not e.resolved for e in effects),
                               windows=[list(t.windows) for t in timings],
                               obs=verdict.obs.state.value, execution=verdict.execution.passed,
                               effect=verdict.intervention.effect_direction.value,
                               veto=verdict.intervention.safety_veto,
                               veto_pairs=sorted(verdict.intervention.veto_pairs),
                               reason=reason,
                               released=released))
        return released

    def _account(self, key, proposal, held, cost):
        """Compare measured controller ticks on the identical physical root."""
        asset = AssetKey(key, 1, repr(proposal.guard), 1)
        pred = proposal.predicate
        bits = StructuralBits(8 * len(pred.expression), 8 * len(asset.scope),
                              8 * len(dumps(pred.compile_scalar_contract().to_dict(), sort_keys=True)))
        self.tracker.register_asset(asset, bits, built_at=0, build_cost=cost)
        for i, row in enumerate(held, 1):
            event = f"{key}/{i}"
            root = row.reference.run.states[0]
            fast = self._run(root, self.arm)
            step_cost = len(fast.decisions)
            slow = EconomicEntry(f"search/{event}", event,
                                 utility=max(o.utility for o in row.outcomes.values()),
                                 c_probe=row.search_ticks, step=i)
            deployed = EconomicEntry(f"reuse/{event}", event, utility=fast.outcome.utility,
                                     c_probe=step_cost, step=i)
            self.tracker.record_pair(asset, slow, deployed, elapsed=step_cost,
                                     budget=round(fast.run.duration / root.dt))
