"""E6 matched interventions and clip-level safety accounting.

A bridge probes a fixed brake request against the frozen controller. The
runtime shield remains active in both branches. The execution bridge also
requires that the request reached the actuator and passed the timing check.
Only an independently observed rear corridor can certify hard braking.
"""
from __future__ import annotations

from math import hypot
from statistics import fmean
from typing import Mapping

from ..arena.behaviors import mandatory_cells
from ..arena.rollout import Rollout
from ..arena.world import Snapshot
from ..bridges import Burden, BurdenStatus, DrivingBridgeVerifier, ObservationVerdict, PairedEffect
from .arms import LIBRARY, Arm, FrozenBaseArm, simulate, verify_prefix
from .revision import _timing
from .stats import Outcome, behavior_metrics, evaluate

_BRAKE = next(a for a in LIBRARY if a.name == "brake")
_CENSORED = "HORIZON_CENSORED"
_CELLS = frozenset(("C1", "C2", "C3", "C4", "C5"))


def _burdens(run: Rollout) -> tuple[Burden, ...]:
    """A clear trajectory witnesses an upper bound, never a lower bound.

    Use the arena response limit of 5 m/s² for normalized peer effort.
    An unobserved follower has no measured maneuver in the library.
    """
    root = run.states[0]
    burdens = []
    for intent in root.latent:
        actor = intent.actor_id
        effort = ()
        if run.status == "CLEAR":
            path = [state.actor(actor) for state in run.states]
            peak = max(hypot(a.vx - b.vx, a.vy - b.vy) for a, b in zip(path, path[1:]))
            effort = (peak / (root.dt * 5.),)
        burdens.append(Burden.from_library(actor, effort))
    if not root.rear_observed:
        burdens.append(Burden.from_library("unobserved_rear", ()))
    return tuple(burdens)


def sensitivity(effects: list[PairedEffect]) -> dict:
    """Stress each root and behavior with half uniform, half point mass.

    Report the two extremes of this entire family of priors. A sign flip
    requires opposite strict signs. Ties do not count as reversals.
    """
    gains = {(p.root_id, p.cell): p.gain for p in effects if p.valid and p.resolved}
    roots = {p.root_id for p in effects}
    complete = (bool(roots) and len(gains) == len(effects)
                and gains.keys() == {(key, cell) for key in roots for cell in _CELLS})
    if not complete:
        return dict(prior_sensitive=None, prior_status="UNRESOLVED", prior_gains=None,
                    intent_b1_flip=None, intent_b1_by_delay=None)
    mean = fmean(gains.values())
    lower, upper = (mean + min(gains.values())) / 2, (mean + max(gains.values())) / 2
    flip = lower < 0 < upper
    by_delay = {tau: any(gains[key, "C2"] * gains[key, cell] < 0 for key in roots)
                for tau, cell in (("0.4", "C3"), ("1.2", "C4"))}
    return dict(prior_sensitive=flip,
                prior_status="SUSPENDED_PRIOR_SENSITIVE" if flip else "STABLE",
                prior_gains=dict(uniform=mean, least_favorable=lower, most_favorable=upper),
                intent_b1_flip=any(by_delay.values()), intent_b1_by_delay=by_delay)


def evaluate_bank(obs: ObservationVerdict, roots: tuple[Snapshot, ...]) -> dict:
    """Verify the complete supplied bank without selecting on policy outcome."""
    ids = frozenset(w.world_id for w in obs.theta_pre)
    if (len(ids) != len(obs.theta_pre) or len(ids) != len(roots)
            or ids != {r.world_id for r in roots}):
        raise ValueError("The observation and rollout banks must match exactly")
    verifier = DrivingBridgeVerifier()
    base, candidate = FrozenBaseArm("A0"), Arm("A1", choice=_BRAKE.name)
    effects, timings = [], []
    requested = b2 = 0
    for root in roots:
        for cell in mandatory_cells(root):
            world = cell.apply(root)
            ref = simulate(world, base, "Reference")
            new = simulate(world, candidate)
            b2 += any(z.mode == "B2-H" for z in world.latent)
            effects.append(PairedEffect.from_rollouts(
                cell.cell_id, ref.run, new.run, burdens=_burdens(new.run)))
            if (len(new.decisions) > 1 and new.decisions[1].authorized
                    and new.decisions[1].action == _BRAKE):
                requested += 1
                timings.append(_timing(verifier, new.scenes[1], _BRAKE))
            else:
                # First-tick contact or a shield fallback precludes execution.
                timings.append(verifier.verify_exec((), root.dt, _BRAKE.duration))

    timing = min(timings, key=lambda t: t.passed, default=verifier.verify_exec((), 0.))
    prior = sensitivity(effects)
    # The first revision has one incumbent for both anchors. The prior
    # envelope bounds only this finite bank, with no population extrapolation.
    lower = prior["prior_gains"]["least_favorable"] if prior["prior_gains"] else 0.
    retains = bool(effects) and all(p.resolved and p.gain >= 0 for p in effects)
    verdict = verifier.verify_all(obs, effects, timing, mandatory_roots=ids,
                                  lcb_pop=lower, dual_anchor_pass=retains)
    iv = verdict.intervention
    statuses = {b.status for b in iv.burdens}
    burden = next((s for s in (BurdenStatus.FAIL, BurdenStatus.UNKNOWN, BurdenStatus.PASS)
                   if s in statuses), BurdenStatus.UNKNOWN)
    return dict(
        obs_state=obs.state.value, b_obs=obs.passed, b_do=iv.passed, b_exec=timing.passed,
        effect_direction=iv.effect_direction.value, safety_veto=iv.safety_veto,
        veto_pairs=sorted(iv.veto_pairs), release_decision=iv.release_decision.value,
        resolved=verdict.passed and prior["prior_sensitive"] is False,
        burden_status=burden.value, coverage_complete=iv.coverage_complete,
        mandatory_cells=len(effects), b2_h_cells=b2, authorized_brake_cells=requested,
        horizon_censored=sum(not p.resolved for p in effects),
        min_mandatory_gain=iv.min_mandatory_gain, **prior,
    )


WorldBank = dict[str, dict[str, Outcome]]
Cohort = Mapping[str, WorldBank]


def policy_outcomes(roots: tuple[Snapshot, ...], arm: Arm) -> WorldBank:
    """Run a fresh online controller for each fixed world and behavior."""
    if len({r.world_id for r in roots}) != len(roots):
        raise ValueError("Duplicate world")
    outcomes = {}
    for root in roots:
        cells = outcomes[root.world_id] = {}
        for cell in mandatory_cells(root):
            trial = simulate(cell.apply(root), arm)
            if cell.cell_id == "C2" and len(trial.scenes) >= 2:
                verify_prefix(arm, arm.predicates, trial)
            cells[cell.cell_id] = trial.outcome
    return outcomes


def _envelope(bank: WorldBank) -> Outcome:
    """One conservative bound per metric per clip, with no extra sample mass."""
    rows = [o for cells in bank.values() for o in cells.values()]
    status = next(s for s in ("COLLISION", "DEADLOCK", _CENSORED, "CLEAR")
                  if any(o.status == s for o in rows))
    return Outcome(status, max(o.progress_loss for o in rows), max(o.peak_braking for o in rows),
                   min(o.min_margin for o in rows), max(o.intervention_rate for o in rows),
                   any(o.rear_risk for o in rows))


def _flatten(cohort):
    return {(clip, key, cell): o for clip, bank in cohort.items()
            for key, cells in bank.items() for cell, o in cells.items()}


def policy_metrics(current: Cohort, base: Cohort, *, denominator: int) -> dict:
    """Use the frozen denominator and expose the mass without observed outcomes.

    L1 checks every paired world-cell directly. L2 through L5 use one
    conservative envelope per observed clip against the single incumbent.
    Rates are documented contributions divided by the entire denominator.
    Bounds include all possible contributions from unobserved clips.
    """
    if current.keys() != base.keys() or len(current) > denominator:
        raise ValueError("Unpaired clip cohort or reduced denominator")
    for clip, bank in current.items():
        if (bank.keys() != base[clip].keys()
                or any(cells.keys() != _CELLS for b in (bank, base[clip]) for cells in b.values())):
            raise ValueError("Missing world or mandatory behavior cell")

    now = {k: _envelope(bank) for k, bank in current.items() if bank}
    ref = {k: _envelope(bank) for k, bank in base.items() if bank}
    n = len(now)
    unknown = denominator - n
    measurements = _flatten(current)
    anchor = _flatten(base)
    levels = ("L1", "L2", "L3", "L4", "L5")
    stats = (evaluate(now, ref, ref, sentinel=measurements, sentinel_base=anchor,
                      sentinel_previous=anchor) if n else dict.fromkeys(levels))
    harm = sum(ref[k].safe and not o.safe for k, o in now.items())
    rescue = sum(o.safe and not ref[k].safe for k, o in now.items())
    rates = dict(R_harm=harm, R_rescue=rescue, net_delta_R=harm - rescue,
                 R_coop=sum(behavior_metrics(current[k])["R_coop"] for k in sorted(now)),
                 R_robust_safe=sum(o.safe for o in now.values()))
    bounds = {}
    for key, count in rates.items():
        lower = count - unknown if key == "net_delta_R" else count
        bounds[key] = [lower / denominator, (count + unknown) / denominator] if denominator else None
    return dict(
        denominator=denominator, n_evaluated=n, n_unknown=unknown,
        n_censored=len({k for (k, _, _), o in measurements.items() if o.status == _CENSORED}),
        n_cells=len(measurements), n_harm=harm, n_rescue=rescue,
        identification_bounds=bounds,
        **{k: value / denominator if n else None for k, value in rates.items()},
        **{k: stats[k] for k in levels},
    )
