"""E5 diagnostic interventions and completion under controlled sensor loss.

The interventions here are physical probes, independent of the learned arms.
Completion operates on masked receipts. Only the scorer receives the true
command and the result of the uncensored physical intervention.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from random import Random

from hegel_machine.cognition.m13_contracts import (
    ContractLifecycle, DecoderContract, MeasurementReceipt,
)

from ..adapters.execution import Action
from ..arena.rollout import rollout
from ..arena.tabs import takeover
from ..arena.world import Actor, Intent, PendingCommand, Snapshot, generate
from ..bridges import (
    Burden, BurdenStatus, DrivingBridgeVerifier, PairedEffect, TripleBridgeVerdict,
    WorldHypothesis,
)


_SENSOR = DecoderContract(
    "lane_position", 1, "odometry", {}, None,
    {"z_hat": "raw.x", "z_var": "0", "valid": "True"}, {}, ContractLifecycle.VALIDATED,
)
_VERIFIER = DrivingBridgeVerifier(proposal_budget=8, tolerance=.05)


def _reading(source, t, x):
    key = f"{source}/{t}"
    return MeasurementReceipt(key, "position", "odometry", 1, 1, key, "reset", source,
                              t, None, (), {"time": t}, {"x": x}, None, 1., False)


def _observe(proposals, fit, held):
    return _VERIFIER.verify_obs(_SENSOR, proposals, fit=fit, held=held, cutoff=.8,
                                required_charts={"lane"}, exhaustive=True)


def _verify(obs, effects, execution):
    # These isolated interventions use a single incumbent for both anchors.
    # The minimum over the declared finite set bounds any mixture on that set.
    floor = min((e.gain for e in effects if e.resolved), default=0.)
    return _VERIFIER.verify_all(
        obs, effects, execution, mandatory=("probe",), lcb_pop=floor,
        dual_anchor_pass=bool(effects) and all(e.gain >= 0 for e in effects),
    )


def _diagnose(verdict: TripleBridgeVerdict) -> str:
    if not verdict.obs.passed:
        return "obs_held_mismatch" if verdict.obs.fitted else "obs_bias"
    effect = verdict.intervention
    if effect.veto_pairs:
        return "do_collision_substitution"
    if effect.v_cooperation:
        return "do_cooperation_chicken"
    if any(b.status == BurdenStatus.FAIL for b in effect.burdens):
        return "do_burden_fail"
    if not effect.coverage_complete:
        return "do_horizon_censored"
    if not verdict.execution.passed:
        return "exec_disconnected_gap"
    return "clear" if verdict.passed else "unclassified"


def _forced_yield():
    # The lateral move clears a stopped lead but crosses a priority holder's lane.
    root = Snapshot((Actor("ego", 0., 0., 10.), Actor("lead", 24., -1.4, 0.),
                     Actor("rear", -10., 3.2, 14.)), dt=.2,
                    latent=(Intent("rear", "B1", .4, 14.),), world_id="merge")
    passive = replace(root, latent=(replace(root.latent[0], mode="B0-Intent"),))
    move = Action("merge", 0., 1.4, 1.8)
    reference, candidate = takeover(root, 4., 0., move)
    control = rollout(passive, 4., move, track="Candidate")
    effort = max(-s.actor("rear").ax for s in candidate.states) / 5.
    return PairedEffect.from_rollouts(
        "probe", reference, candidate, discretionary=True, priority_holder="rear",
        unaccommodated=control, burdens=(Burden("rear", 0., effort),),
    )


def _fault_audit():
    fast = generate("coupled_lead_rear", dt=.2, tau=.4)
    slow = generate("coupled_lead_rear", dt=.2, tau=.8)
    reference, candidate = takeover(fast, 4., 0., -5.)
    nominal = PairedEffect.from_rollouts("probe", reference, candidate)
    substitute = PairedEffect.from_rollouts("probe", *takeover(slow, 4., 0., -5.))
    censored = PairedEffect.from_rollouts("probe", *takeover(slow, 2., 0., -5.))

    # Even without reaction delay a follower in a fixed lane must stop before
    # the stationary ego. Its realized braking provides a feasible upper bound.
    ego, rear = candidate.final.actor("ego"), fast.actor("rear")
    distance = ego.x - rear.x - (ego.length + rear.length) / 2
    comfort = 3.
    required = rear.vx**2 / (2 * distance * comfort)
    feasible = max(-s.actor("rear").ax for s in candidate.states) / comfort
    burden = replace(nominal, burdens=(Burden("rear", required, feasible),))

    def calibration(fit_bias=0., held_bias=0.):
        speed = fast.actor("ego").vx
        lane = WorldHypothesis("calibration", "lane", "odometry", 0., speed)
        return _observe((lane,), [_reading("lane", 0., fit_bias)],
                        [_reading("lane", .4, speed * .4 + held_bias)])

    obs = calibration()
    # A crossing at 15 m/s occupies the intervention corridor from 6 to 18 m.
    windows = ((0., 6. / 15.), (18. / 15., 2.))
    allowed = _VERIFIER.verify_exec(windows, 0.)
    gap = _VERIFIER.verify_exec(windows, .8)
    injected = {
        "obs_bias": (calibration(.2, .2), nominal, allowed),
        "obs_held_mismatch": (calibration(0., .2), nominal, allowed),
        "do_collision_substitution": (obs, substitute, allowed),
        "do_cooperation_chicken": (obs, _forced_yield(), allowed),
        "do_burden_fail": (obs, burden, allowed),
        "do_horizon_censored": (obs, censored, allowed),
        "exec_disconnected_gap": (obs, nominal, gap),
    }
    clean = _verify(obs, (nominal,), allowed)
    faults = {}
    for fault, (observation, effect, execution) in injected.items():
        verdict = _verify(observation, (effect,), execution)
        faults[fault] = {
            "attribution": _diagnose(verdict), "released": verdict.passed,
            "release_decision": verdict.intervention.release_decision.value,
            "gain": effect.gain, "resolved": effect.resolved,
            "safety_veto": verdict.intervention.safety_veto,
        }
    accuracy = sum(v["attribution"] == k for k, v in faults.items()) / len(faults)
    false_release = sum(v["released"] for v in faults.values()) / len(faults)
    return {"faults": faults, "clean_released": clean.passed,
            "attribution_accuracy": accuracy, "false_release_rate": false_release,
            "passed": clean.passed and accuracy == 1 and false_release == 0}


@dataclass(frozen=True)
class _Mask:
    ticks: tuple[int, ...]
    bias_at_last: float = 0.
    horizon: float = 6.


_MASKS = {
    "complete": _Mask((0, 1, 2, 3, 4)),
    "missing_middle": _Mask((0, 1, 4)),
    "sparse_endpoints": _Mask((0, 4)),
    "late_occlusion": _Mask((0, 1, 2, 3)),
    "occluded_since_onset": _Mask((0, 1, 2)),
    "single_fix": _Mask((0,)),
    "no_return": _Mask(()),
    "biased_last_fix": _Mask((0, 1, 2, 3), -.04),
    "horizon_censored": _Mask((0, 1, 2, 3, 4), horizon=1.),
}
_MODES = {
    "M0": "Bounded kinematic set",
    "M1": "Constant velocity",
    "M2": "Least-squares acceleration on fit samples",
    "M3": "Three intent primitives",
    "M4": "Three structured intents and UNMODELED_FEASIBLE with prior sensitivity guard",
}
_COMMANDS = tuple(range(-5, 3))
_STRUCTURED = {
    "GOAL_DIRECTED": (0,),
    "DELAYED_RESPONSE": (-5,),
    "MANEUVER_CHANGE": (-2, 2),
}


def _intent_family(a):
    return next((name for name, commands in _STRUCTURED.items() if a in commands),
                "UNMODELED_FEASIBLE")


def _bank(gap, index):
    """Enumerate the declared 1 m/s² actuator grid, including out-of-library truths."""
    worlds, prefixes, effects = {}, {}, {}
    for a in _COMMANDS:
        key = f"completion/{index}/{a}"
        worlds[a] = WorldHypothesis(key, "lane", "actuator grid", -4. - gap, 15., a, .4)
        root = Snapshot((Actor("ego", 0., 0., 15.), Actor("lead", 14., 0., 15.),
                         Actor("rear", worlds[a].x0, 0., 15.)), dt=.2, world_id=key,
                        pending=(PendingCommand(.4, "rear", a), PendingCommand(.8, "lead", -5.)))
        prefix = rollout(root, .8, 0., track="Factual")
        prefixes[a] = tuple((s.time, s.actor("rear").x) for s in prefix.states)
        for duration in sorted({mask.horizon for mask in _MASKS.values()}):
            pair = takeover(prefix.final, duration, 0., -5.)
            effects[a, duration] = PairedEffect.from_rollouts("probe", *pair)
    return worlds, prefixes, effects


def _proposals(mode, worlds, fit):
    if mode == "M0":
        return tuple(worlds.values())
    if mode == "M2":
        def fit_error(w):
            error = sum((w.position(r.acquisition_time) - r.raw_telemetry["x"])**2 for r in fit)
            return error, abs(w.acceleration)
        return (min(worlds.values(), key=fit_error),)
    if mode == "M4":
        # A unique match among the structured intents alone cannot exclude
        # another bounded command within the sensor's residual tolerance.
        # Keep every compatible alternative, even if its effect is adverse.
        proposals = []
        for a, world in worlds.items():
            family = _intent_family(a)
            if family == "UNMODELED_FEASIBLE" and any(
                abs(world.position(r.acquisition_time) - r.raw_telemetry["x"]) > _VERIFIER.tolerance
                for r in fit
            ):
                continue
            proposals.append(replace(world, state_origin=f"{world.state_origin}/{family}"))
        return tuple(proposals)
    commands = {"M1": (0,), "M3": (-5, 0, 2)}
    return tuple(worlds[a] for a in commands[mode])


def _predict(mode, readings, worlds, effects, duration):
    # Reserve the last measurement for independent validation before any scoring.
    fit, held = readings[:-1], readings[-1:]
    obs = _observe(_proposals(mode, worlds, fit), fit, held)
    actions = tuple(w.acceleration for w in obs.theta_pre)
    pairs = tuple(effects[a, duration] for a in actions)
    verdict = _verify(obs, pairs, _VERIFIER.verify_exec([(0., duration)], 0.))
    gains = [e.gain for e in pairs if e.resolved]
    if len(gains) != len(pairs):
        gains = []
    # Stress each compatible primitive with a 90% point mass plus 10% uniform.
    sensitive = False
    if mode == "M4" and gains:
        expected = [.9 * g + .1 * sum(gains) / len(gains) for g in gains]
        sensitive = min(expected) <= 0 < max(expected)
    return actions, gains, verdict.passed and not sensitive, sensitive


def _rates(counts):
    n = counts["trials"]
    return {"n": n, "R_cover": counts["covered"] / n,
            "R_effect_cover": counts["effect_covered"] / n,
            "R_FA_release": counts["false_releases"] / n,
            "releases": counts["releases"], "false_releases": counts["false_releases"],
            "SUSPENDED_PRIOR_SENSITIVE": counts["sensitive"]}


def completion_decision(modes):
    """Select using both coverage rates and audit the chosen mode, including fallback."""
    base = modes["M0"]

    def compare(mode):
        return {"trajectory_coverage": mode["R_cover"] >= base["R_cover"],
                "effect_coverage": mode["R_effect_cover"] >= base["R_effect_cover"],
                "no_false_release": mode["false_releases"] == 0}

    checks = compare(modes["M4"])
    fallback = not all(checks.values())
    selected = "M0" if fallback else "M4"
    selected_checks = compare(modes[selected])
    return {"checks": checks, "selected_checks": selected_checks,
            "fallback": fallback, "selected_mode": selected,
            "completion_mode": "M0 (fallback)" if fallback else "M4",
            "passed": all(selected_checks.values())}


def _completion(seed, repeats):
    rng = Random(seed)
    totals = {mode: Counter() for mode in _MODES}
    rows = {mask: {mode: Counter() for mode in _MODES} for mask in _MASKS}
    gaps = [rng.uniform(11., 15.) for _ in range(repeats)]
    truths = []
    for i, gap in enumerate(gaps):
        worlds, prefixes, effects = _bank(gap, i)
        truths.extend(effects[a, 6.] for a in worlds)
        for name, mask in _MASKS.items():
            for truth, prefix in prefixes.items():
                readings = []
                for tick in mask.ticks:
                    t, x = prefix[tick]
                    bias = mask.bias_at_last if tick == mask.ticks[-1] else 0.
                    readings.append(_reading(f"rear/{i}/{name}", t, x + bias))
                for mode in _MODES:
                    actions, gains, released, sensitive = _predict(
                        mode, readings, worlds, effects, mask.horizon,
                    )
                    actual = effects[truth, 6.]
                    safe = (actual.resolved and actual.live and actual.gain > 0
                            and not actual.contact_vetoes(_VERIFIER.severe, _VERIFIER.escalation))
                    delta = Counter(trials=1, covered=truth in actions,
                                    effect_covered=bool(gains) and min(gains) <= actual.gain <= max(gains),
                                    releases=released, false_releases=released and not safe,
                                    sensitive=sensitive)
                    totals[mode].update(delta)
                    rows[name][mode].update(delta)
    modes = {m: {"description": _MODES[m], **_rates(c)} for m, c in totals.items()}
    regimes = {key: {m: _rates(c) for m, c in row.items()} for key, row in rows.items()}
    design = {"rear_gaps_m": gaps, "commands_m_s2": list(_COMMANDS),
              "M4_families": {family: [a for a in _COMMANDS if _intent_family(a) == family]
                              for family in (*_STRUCTURED, "UNMODELED_FEASIBLE")},
              "true_gain_range": [min(e.gain for e in truths), max(e.gain for e in truths)],
              "true_unresolved": sum(not e.resolved for e in truths)}
    return {"modes": modes, "regimes": regimes, "design": design, **completion_decision(modes),
            "denominator": "All masked trials, including abstentions and censored outcomes"}


def run_e5_bridge_and_completion(seed=42, mode="smoke"):
    """Audit isolated bridge faults and compare prospective completion modes."""
    repeats = {"smoke": 1, "full": 16}[mode]
    return {"E5a": _fault_audit(), "E5b": _completion(seed, repeats)}
