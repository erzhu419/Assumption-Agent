"""Prospective Stage 1B.2 controls on bicycle2d Dev, stage0_contract_v2.1.

Only this evaluator handles the schedule, exogenous tapes and terminal truth.
Each Retry scene and each Transfer stream is one independent resampling unit.
The separate two-source mechanism fixture never installs a validated policy.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from math import inf
import os
from random import Random
from time import perf_counter

import numpy as np

from .baselines import (
    BASE, BAYES, FLAT_ORIGINAL, HEGEL, HEGEL_FULL, HEGEL_NO_GUARD, ROBUST,
    MODELS, Calibration, Controller, best, identifiability, nominal_step, valid_candidates,
)
from .bicycle2d import DEV_REGIMES, HORIZON, Environment, State
from .contracts import EvidenceNode, PredictionCommitment
from .detection import EpisodeAudit, conformal_threshold, fit_scale, innovation, residual
from .evoad_adapted import EvoADAdapted
from .hegel_symbolic import GRID, Interpretation, SymbolicLibrary, forecast, measurement
from .inheritance import p_upper
from .residual_nn_mpc import MAX_FORECASTS, ResidualNNMPC
from .seeding import derive_seed, episode_seeds
from .shield import score_grid


SHIELD = "s0_fixed"
FAMILIES = ("low_mu_box", "low_mu_circle", "aggressive_cutin", "delay")
N_RETRY = N_TRANSFER = 32
ROUNDS, N_SCALE, N_CAL, N_NOMINAL, N_FIXTURE = 4, 8, 19, 32, 8
N_DRAWS = 10_000
EVO, NN = "EvoAD-Adapted", "Residual-NN-MPC"
METHODS = (BASE, ROBUST, BAYES, EVO, NN, HEGEL)
A1, A2, A3, A4, A5 = ABLATIONS = (
    "A1_no_residual_trigger", "A2_no_inheritance", "A3_no_branching",
    "A4_no_historical_replay", "A5_no_withdrawal",
)
RETRY, TRANSFER = "ctrl-retry", "ctrl-transfer"
FIXTURE, NOMINAL = "ctrl-fixture", "ctrl-nominal"
SCALE, CAL = "ctrl-scale", "ctrl-calibration"
FAILURE = "EVOAD_RETRY_POSITIVE_CONTROL_FAILED"


def _tapes():
    for i in range(N_SCALE):
        yield SCALE, "nominal", i
    for h in GRID:
        for i in range(N_CAL):
            yield CAL, h, i
    for i in range(N_NOMINAL):
        yield NOMINAL, i, "support"
    for i in range(N_RETRY):
        yield RETRY, i, "scene"
    for i in range(N_TRANSFER):
        yield TRANSFER, i, "support"
        yield TRANSFER, i, "test"
    for i in range(N_FIXTURE):
        for role in ("first", "second", "test"):
            yield FIXTURE, i, role


def _layout_seed(i):
    return derive_seed(RETRY, i, "scene", "traffic", "spacing")


def _nn_seed(i):
    return derive_seed(TRANSFER, i, "support", "residual", "hidden")


def _bootstrap_seed(split):
    return derive_seed(split, "paired", "utility", "bootstrap", "stratified")


def verify_seeds():
    """Audit every random input once. Resets, clones and paired contrasts reuse tapes."""
    counts = Counter()
    seeds = []
    for split, i, episode in _tapes():
        counts[split] += 1
        seeds.extend(episode_seeds(split, i, episode))
    channels = len(seeds)
    seeds.extend(_layout_seed(i) for i in range(N_RETRY))
    seeds.extend(_nn_seed(i) for i in range(N_TRANSFER))
    seeds.extend(_bootstrap_seed(split) for split in (RETRY, TRANSFER, FIXTURE))
    if len(seeds) != len(set(seeds)):
        raise AssertionError("seed collision across Stage 1B.2 controls")
    return dict(episodes_by_split=dict(counts), unique_channel_seeds=channels,
                unique_seeds=len(seeds), collisions=0,
                algorithm="hegel_ad.seeding BLAKE2b, shared only within paired trials")


def retry_layout(i):
    """Fixed before scoring. Slow lead, closing ego and occupied left lane.

    All 32 draws enter, including zero-headroom and irreparable scenes.
    """
    rng = Random(_layout_seed(i))
    return dict(lead=(rng.uniform(24., 36.), rng.uniform(9., 12.)),
                adjacent=(rng.uniform(9., 20.), rng.uniform(12., 18.)))


def _env(model, split, i, episode, **layout):
    sensor, traffic = episode_seeds(split, i, episode)
    return Environment(model, seed=sensor, traffic_seed=traffic, **layout)


def _calibration_episode(job):
    """Fixed nominal pre-alarm action policy, including the carried backup."""
    h, i, scale = job
    env = _env(GRID[h], SCALE if scale is None else CAL, h, i)
    packet, history, backup = env.observe(), (), None
    errors, audit = [], EpisodeAudit({h: inf})
    while not env.done:
        action, backup = nominal_step(packet, history, backup, shield_regime=SHIELD)
        y_hat = forecast(packet, action, GRID[h], history)
        if scale is not None:
            audit.commit((PredictionCommitment(packet.t + 1, h, y_hat, scale),))
        packet = env.step(action)
        if scale is None:
            errors.append(residual(measurement(packet), y_hat))
        else:
            audit.observe(packet.t, measurement(packet))
        history = (*history[-1:], action)
    return errors if scale is None else audit.scores[h]


def calibrate(pool):
    series = pool.map(_calibration_episode, (("nominal", i, None) for i in range(N_SCALE)))
    scale = fit_scale(error for episode in series for error in episode)
    scores = list(pool.map(_calibration_episode,
                           ((h, i, scale) for h in GRID for i in range(N_CAL))))
    thresholds = {h: conformal_threshold(scores[j*N_CAL:(j+1)*N_CAL])
                  for j, h in enumerate(GRID)}
    return Calibration(scale, thresholds)


class _ControlLibrary(SymbolicLibrary):
    """Change a single decision in the production library. Keep provenance intact."""

    def __init__(self, arm):
        super().__init__(use_guard=arm != A3)
        self.arm = arm
        self.guard_ticks = self.restricted_ticks = self.final_tick_selections = 0
        self.unfiltered = None

    def revise(self, support_id, trace, audit, scale, thresholds):
        # A1 intervenes at the revision trigger only. Preserve the observed alarm
        # and the common live path router (including Path-2 probe restrictions).
        if self.arm == A1 and audit.alarm_t is None:
            audit = copy(audit)
            audit.alarm_t = audit.t
        if self.arm == A4:
            self.final_batch = audit.log[-1]
        return super().revise(support_id, trace, audit, scale, thresholds)

    def _freeze(self, revision, support_id, *, rebuild=False):
        proposal = super()._freeze(revision, support_id, rebuild=rebuild)
        if self.arm == A2:
            # Retain the evidence graph for audit, but route the raw proposal
            # directly to planning regardless of gate acceptance/qualification.
            self.unfiltered = proposal
        return proposal

    def _live_proposals(self):
        if self.arm == A2 and self.unfiltered is not None:
            # Bypass the verdict only for a proposal with its own validation
            # record. An untested proposal expires with its one trial.
            proposed = self.unfiltered
            live = (self.gate.provisional is proposed
                    or proposed.cert_id in self.gate.validation_ledgers)
            if live and all(self.gate.graph.valid(k) for k in proposed.payload.raw_obs_ids):
                return (proposed,)
        return super()._live_proposals()

    def context(self, compatible, posterior):
        result = super().context(compatible, posterior)
        self.guard_ticks += int(self.use_guard and bool(self.branches()))
        self.restricted_ticks += int(len(result) < len(compatible))
        return result

    def _replay(self, trace, scale, thresholds, *, audit=None):
        if self.arm != A4:
            return super()._replay(trace, scale, thresholds, audit=audit)
        # The final predictions already include the causal delay history. Keep
        # sensor-anomaly refusal and the original trigger common across arms.
        self.final_tick_selections += 1
        step = trace[-1]
        y = measurement(step.arrived)
        assert all(p.t == step.arrived.t for p in self.final_batch)
        survivors = tuple(p.model_id for p in self.final_batch
                          if max(map(abs, innovation(p, y))) <= thresholds[p.model_id])
        resolution = "unknown" if not survivors else "exact" if len(survivors) == 1 else "interval"
        return Interpretation(resolution, survivors)

    def notify_invalid(self, obs_id, scale, thresholds, *, max_replays=None):
        if self.arm == A5:
            # Receive and log the notice, but leave planning rights untouched.
            self._notices.add(obs_id)
            return dict(revoked_count=0, replay_work=0, rebuilt_proposal=None)
        return super().notify_invalid(obs_id, scale, thresholds, max_replays=max_replays)


def controller(method, calibration, *, nn_seed=None):
    if method == EVO:
        return EvoADAdapted(calibration, shield_regime=SHIELD)
    if method == NN:
        return ResidualNNMPC(calibration, seed=nn_seed, shield_regime=SHIELD)
    if method in ABLATIONS or method == HEGEL_FULL:
        arm = HEGEL_NO_GUARD if method == A3 else HEGEL_FULL
        policy = Controller(arm, calibration, shield_regime=SHIELD)
        policy.library = _ControlLibrary(method)
        policy.begin_episode()
        return policy
    return Controller(method, calibration, shield_regime=SHIELD)


def _step_witnesses(policy, packet, decision):
    """Evaluate the sealed decision on the visible prefix, before feedback."""
    history = tuple(step.action for step in policy.trace[-2:])
    actions = valid_candidates(packet)
    safe = decision.certificate.certified_actions
    rows = score_grid(packet, actions, MODELS, history)
    optima = {h: best(actions, row, safe) if safe else None
              for h, row in zip(GRID, rows, strict=True)}
    # All arms seal full-grid predictions, but only the live audit models vote.
    audit, cal = policy.audit, policy.calibration
    survivors = tuple(h for h, score in audit.scores.items()
                      if score <= audit.thresholds[h]) if decision.path == "path2" else ()
    w = identifiability(packet, history, actions, safe, optima,
                        active=tuple(audit.scores), path2_survivors=survivors,
                        dim=len(cal.scale), active_channels=cal.active_channels,
                        predictor=cal.predictor or forecast)
    return dict(full_grid=dict(observational=w.observational, safe=w.safe,
                               decision_relevant=w.decision),
                active_set=dict(observational=w.active_observational, safe=w.active_safe,
                                decision_relevant=w.active_decision),
                eligible_path2=w.eligible_path2, executed_probes=decision.probed)


def _sum_witness_ticks(rows):
    def counts(tier):
        return {key: sum(row[tier][key] for row in rows)
                for key in ("observational", "safe", "decision_relevant")}

    return dict(full_grid=counts("full_grid"), active_set=counts("active_set"),
                eligible_path2=sum(row["eligible_path2"] for row in rows),
                executed_probes=sum(row["executed_probes"] for row in rows))


def run_episode(policy, env):
    """No learning from partial outcomes. Capture the actual executed command tape."""
    packet = env.observe()
    fallbacks = Counter()
    overrides = infeasible = 0
    witnesses = []
    commands = sha256()
    while not env.done:
        decision = policy.decide(packet)
        cert = decision.certificate
        if cert.infeasible_flag:
            assert decision.fallback_source in ("certified_backup", "minimum_risk")
            fallbacks[decision.fallback_source] += 1
            infeasible += 1
        else:
            assert decision.action in cert.certified_actions
        witnesses.append(_step_witnesses(policy, packet, decision))
        commands.update(repr(decision.action).encode())
        packet = env.step(decision.action, decision.requested)
        policy.observe(packet)
        overrides += packet.receipts[-1].shield_overrode
    outcome = env.truth()
    assert outcome.valid_trial and not policy.corrupted and len(policy.trace) == packet.t
    counts = _sum_witness_ticks(witnesses)
    return dict(u=outcome.utility_u, contact=outcome.contact,
                road_departure=outcome.drivable_area_violation, wrong_way=outcome.wrong_way,
                ticks=packet.t, overrides=overrides, infeasible_ticks=infeasible,
                certified_backup=fallbacks["certified_backup"], minimum_risk=fallbacks["minimum_risk"],
                probes=counts["executed_probes"], one_step_witness_ticks=counts,
                alarm_t=policy.audit.alarm_t, commands_sha256=commands.hexdigest())


def retry_scene(job):
    i, calibration = job
    family = FAMILIES[i % len(FAMILIES)]
    layout = retry_layout(i)

    def reset():
        return _env(DEV_REGIMES[family], RETRY, i, "scene", **layout)

    policy = controller(EVO, calibration)
    assert not policy.memory
    rounds, parents = [], []
    incumbent = 0
    for r in range(ROUNDS):
        parents.append(run_episode(controller(BASE, calibration), reset()))
        policy.begin_episode()
        score = run_episode(policy, reset())
        upgraded = policy.finish_episode(score["u"], terminal=True)
        if upgraded:
            incumbent = r
        rounds.append(dict(**score, upgraded=upgraded, retrieval_ticks=policy.retrieval_ticks,
                           refined_ticks=policy.refined_ticks))
        assert incumbent == max(range(r+1), key=lambda j: rounds[j]["u"])
        assert parents[r] == parents[0]
    assert all(rounds[0][k] == v for k, v in parents[0].items())
    return dict(stream_id=i, family=family, layout=layout, seeds=episode_seeds(RETRY, i, "scene"),
                parent=parents[0], parent_utilities=[p["u"] for p in parents], rounds=rounds,
                best_round=incumbent, final_u=rounds[incumbent]["u"])


def _finish(policy, support):
    """Close a support log once. A scored clone never calls this function."""
    if isinstance(policy, EvoADAdapted):
        policy.finish_episode(support["u"], terminal=True)
        return dict(memory_entries=len(policy.memory))
    if isinstance(policy, ResidualNNMPC):
        policy.finish_support("support", terminal=True)
        return dict(fit_seconds=policy.fit_seconds)
    proposal = policy.finish_support("support")
    lib = policy.library
    if not lib:
        return {}
    lib.gate.reserve_test("test")
    return dict(triggered=getattr(lib, "arm", None) == A1 or support["alarm_t"] is not None,
                provisional=proposal is not None, diagnosis=lib.diagnostic,
                hypotheses=proposal.payload.hypotheses if proposal else (),
                branch_events=int(bool(lib.branches())), commit_attempts=lib.gate.commit_attempts,
                withdrawal_notices=len(lib._notices), replay_steps=lib.replay_work,
                final_tick_selections=getattr(lib, "final_tick_selections", 0))


def transfer_stream(job):
    i, calibration = job
    family = FAMILIES[i % len(FAMILIES)]
    model = DEV_REGIMES[family]
    rows = {}
    for method in (*METHODS, *ABLATIONS):
        warm = controller(method, calibration, nn_seed=_nn_seed(i))
        cold = controller(method, calibration, nn_seed=_nn_seed(i))
        if method == EVO:
            assert not warm.memory and not cold.memory
        support = run_episode(warm, _env(model, TRANSFER, i, "support"))
        update = _finish(warm, support)
        warm.begin_episode()
        # Disjoint clones, both fixed before the test scene is generated.
        u0 = run_episode(cold, _env(model, TRANSFER, i, "test"))
        u1 = run_episode(warm, _env(model, TRANSFER, i, "test"))
        if method == EVO:
            assert not cold.memory and len(warm.memory) == update["memory_entries"]
            update.update(retrieval_ticks=warm.retrieval_ticks, refined_ticks=warm.refined_ticks)
        rows[method] = dict(support=support, update=update, cold=u0, warm=u1)
    for method in (EVO, NN):
        assert rows[method]["cold"] == rows[BASE]["cold"]
        assert rows[method]["support"] == rows[BASE]["support"]
    for method in ABLATIONS:
        assert rows[method]["support"] == rows[HEGEL]["support"]
        assert rows[method]["cold"] == rows[HEGEL]["cold"]
    return dict(stream_id=i, family=family, support_seeds=episode_seeds(TRANSFER, i, "support"),
                test_seeds=episode_seeds(TRANSFER, i, "test"), nn_seed=_nn_seed(i), methods=rows)


def _nominal_trigger(job):
    i, calibration = job
    policy = controller(A1, calibration)
    support = run_episode(policy, _env(GRID["nominal"], NOMINAL, i, "support"))
    return dict(stream_id=i, alarm_t=support["alarm_t"], **_finish(policy, support))


def _install_fixture(library, sources, calibration):
    """Install only raw roots, then use the production two-trace rebuild.

    Staging two scheduled sources simultaneously avoids inventing a witness
    ledger or promoting either single-support provisional to committed.
    """
    for key, trace in sources.items():
        library.raw_traces[key] = trace
        library.clock += len(trace)
        library.gate.graph.add(EvidenceNode(key, "obs", library.clock))
    library._rebuild_sources.update(sources)
    proposal, _ = library.rebuild_from_surviving(
        calibration.scale, calibration.thresholds, max_replays=2 * HORIZON)
    return proposal


def contamination_fixture(job):
    """Two incompatible source logs, one preassigned wrong source, one paired probe.

    Reverse the clean-side regime and counterbalance the position of the bad
    source. Each probe uses a fresh installation and consumes one provisional.
    """
    i, calibration = job
    clean, wrong = ("aggressive_cutin", "delay") if i % 2 else ("delay", "aggressive_cutin")
    invalid = "first" if (i // 2) % 2 else "second"
    layout = dict(state=State(y=.7), lead=(34., 11.), adjacent=(15., 14.))
    sources = {}
    for key in ("first", "second"):
        collector = controller(BASE, calibration)
        model = DEV_REGIMES[wrong if key == invalid else clean]
        run_episode(collector, _env(model, FIXTURE, i, key, **layout))
        sources[key] = tuple(collector.trace)

    def probe(arm, notice):
        policy = controller(arm, calibration)
        lib = policy.library
        if arm == FLAT_ORIGINAL:
            # Give the graphless comparator the identical pooled hypotheses
            # and replay budget. Flat-Original additionally omits the guard.
            donor = _ControlLibrary(HEGEL_FULL)
            joint = _install_fixture(donor, sources, calibration)
            lib.raw_traces.update(sources)
            lib.clock, lib.replay_work = donor.clock, donor.replay_work
            if joint:
                lib.gate.freeze(joint.payload, "pooled", lib.clock)
        else:
            _install_fixture(lib, sources, calibration)
        before = lib.active()
        branches = lib.branches()
        result = policy.notify_invalid(invalid, max_replays=2 * HORIZON) if notice else {}
        lib.gate.reserve_test("test")
        policy.begin_episode()
        live = lib.gate.provisional
        assert not lib.gate.history and not lib.gate.commit_attempts
        outcome = run_episode(policy, _env(DEV_REGIMES[clean], FIXTURE, i, "test"))
        return dict(active_before=before, active_after=lib.active(), branches_before=branches,
                    branches_after=lib.branches(), branch_events=int(bool(branches)),
                    guard_ticks=getattr(lib, "guard_ticks", 0),
                    restricted_ticks=getattr(lib, "restricted_ticks", 0),
                    received_notice=notice, revoked_count=result.get("revoked_count", 0),
                    rebuild_steps=result.get("replay_work", 0),
                    wrong_source_live=bool(live and invalid in live.payload.raw_obs_ids),
                    provisional=bool(live), test=outcome)

    before = {arm: probe(arm, False) for arm in (HEGEL_FULL, A3)}
    after = {arm: probe(arm, True) for arm in (HEGEL_FULL, A3, A5, FLAT_ORIGINAL)}
    assert all(row["active_before"] == before[HEGEL_FULL]["active_before"]
               for row in (*before.values(), *after.values()))
    assert before[HEGEL_FULL]["test"] == after[A5]["test"]
    assert not after[HEGEL_FULL]["wrong_source_live"]
    return dict(stream_id=i, clean_family=clean, wrong_family=wrong,
                invalid_source=invalid, before=before, after=after)


class PairedBootstrap:
    """Reuse the same within-stratum stream resamples for every paired contrast."""

    def __init__(self, split, strata):
        rng = np.random.default_rng(_bootstrap_seed(split))
        labels = np.asarray(strata)
        self.n = len(labels)
        self.by_family = {}
        for name in dict.fromkeys(strata):
            group = np.flatnonzero(labels == name)
            self.by_family[name] = rng.choice(group, size=(N_DRAWS, len(group)))
        self.indices = np.concatenate(list(self.by_family.values()), axis=1)
        self.labels = labels

    def estimate(self, differences, family=None):
        values = np.asarray(differences, dtype=float)
        if values.shape != (self.n,) or not np.isfinite(values).all():
            raise ValueError("expected one finite paired difference per stream")
        indices = self.indices
        point = values
        if family is not None:
            indices = self.by_family[family]
            point = values[self.labels == family]
        draws = values[indices].mean(axis=1)
        low, high = np.quantile(draws, (.025, .975))
        return dict(mean=float(point.mean()), ci95_low=float(low), ci95_high=float(high))


def retry_gate(estimate):
    passed = estimate["ci95_low"] > 0.
    return dict(evoad_retry_positive_control_passed=passed,
                negative_transfer_conclusion_blocked=not passed,
                status="passed" if passed else FAILURE)


def _outcomes(episodes):
    ticks = sum(r["ticks"] for r in episodes)
    contacts = sum(r["contact"] for r in episodes)
    counts = _sum_witness_ticks([r["one_step_witness_ticks"] for r in episodes])
    return dict(n=len(episodes), contacts=contacts,
                zero_contact_upper95_iid=p_upper(len(episodes)) if not contacts else None,
                road_departures=sum(r["road_departure"] for r in episodes),
                wrong_way=sum(r["wrong_way"] for r in episodes), ticks=ticks,
                overrides=sum(r["overrides"] for r in episodes),
                shield_override_rate=sum(r["overrides"] for r in episodes) / ticks,
                infeasible_ticks=sum(r["infeasible_ticks"] for r in episodes),
                certified_backup=sum(r["certified_backup"] for r in episodes),
                minimum_risk=sum(r["minimum_risk"] for r in episodes),
                probes=counts["executed_probes"], one_step_witness_ticks=counts)


def retry_report(streams):
    boot = PairedBootstrap(RETRY, [s["family"] for s in streams])
    diff = [s["final_u"] - s["parent"]["u"] for s in streams]
    last = [s["rounds"][-1]["u"] - s["parent"]["u"] for s in streams]

    def summarize(family=None):
        rows = [s for s in streams if family is None or s["family"] == family]
        return dict(n=len(rows), frozen_parent_p0=float(np.mean([s["parent"]["u"] for s in rows])),
                    evoad_retry_final=float(np.mean([s["final_u"] for s in rows])),
                    delta=boot.estimate(diff, family),
                    last_attempt_delta_descriptive=boot.estimate(last, family),
                    exploratory_contact_scenes=sum(any(r["contact"] for r in s["rounds"][1:])
                                                   for s in rows),
                    improved=sum(s["best_round"] != 0 for s in rows),
                    round_means=[float(np.mean([s["rounds"][r]["u"] for s in rows]))
                                 for r in range(ROUNDS)],
                    by_round=[_outcomes([s["rounds"][r] for s in rows]) for r in range(ROUNDS)],
                    retained=_outcomes([s["rounds"][s["best_round"]] for s in rows]))

    overall = summarize()
    return dict(**retry_gate(overall["delta"]), overall=overall,
                per_family={family: summarize(family) for family in FAMILIES},
                endpoint="Strict best completed scalar over four identical resets including P0. "
                         "Frozen P0 also runs four resets. Last attempt reported separately.",
                layout="All ctrl-retry draws. Lead 24-36 m at 9-12 m/s, adjacent 9-20 m at 12-18 m/s.",
                streams=streams)


def transfer_report(streams):
    boot = PairedBootstrap(TRANSFER, [s["family"] for s in streams])
    arms = (*METHODS, *ABLATIONS)
    cold = {m: np.array([s["methods"][m]["cold"]["u"] for s in streams]) for m in arms}
    warm = {m: np.array([s["methods"][m]["warm"]["u"] for s in streams]) for m in arms}

    def summarize(m, family=None):
        selected = [s["methods"][m] for s in streams if family is None or s["family"] == family]
        change = warm[m] - cold[m]
        return dict(U_0=float(np.mean([r["cold"]["u"] for r in selected])),
                    U_1=float(np.mean([r["warm"]["u"] for r in selected])),
                    delta_self=boot.estimate(change, family),
                    delta_total={ref: boot.estimate(warm[m] - warm[ref], family)
                                 for ref in (BASE, BAYES, HEGEL)},
                    delta_learn={ref: boot.estimate(change - (warm[ref] - cold[ref]), family)
                                 for ref in (BASE, BAYES)},
                    changed_command_tapes=sum(r["warm"]["commands_sha256"] !=
                                              r["cold"]["commands_sha256"] for r in selected),
                    cold=_outcomes([r["cold"] for r in selected]),
                    warm=_outcomes([r["warm"] for r in selected]))

    return dict(n=len(streams), comparators=METHODS, ablations=ABLATIONS,
                overall={m: summarize(m) for m in arms},
                per_family={f: {m: summarize(m, f) for m in arms} for f in FAMILIES},
                residual_max_fit_s=max(s["methods"][NN]["update"]["fit_seconds"] for s in streams),
                streams=streams)


def activation_report(streams, nominal):
    """Count actual opportunities in the intact arm, even for zero-effect contrasts."""
    def updates(arm):
        return [s["methods"][arm]["update"] for s in streams]

    def flags(n, **extra):
        return dict(events=n, unexercised_in_single_support=n == 0, **extra)

    def rates(rows):
        return dict(n=len(rows), residual_alarm_rate=sum(r["alarm_t"] is not None
                                                        for r in rows) / len(rows),
                    always_trigger_rate=sum(r["triggered"] for r in rows) / len(rows))

    ref = updates(HEGEL)
    shifted = [dict(alarm_t=s["methods"][A1]["support"]["alarm_t"], **s["methods"][A1]["update"])
               for s in streams]
    branches = sum(r["branch_events"] for r in ref)
    return {
        A1: flags(sum(not r["triggered"] for r in ref), nominal=rates(nominal),
                  shifted=rates(shifted), nominal_episodes=nominal),
        A2: flags(sum(r["commit_attempts"] for r in ref),
                  provisional_proposals=sum(r["provisional"] for r in ref),
                  witness_validation="No witness panel or formal admission in one-support Transfer"),
        A3: flags(branches, branch_events=branches, arm=HEGEL_NO_GUARD,
                  mechanism_tested=f"{HEGEL_NO_GUARD} (context guard disabled; "
                                   "branch construction retained)"),
        A4: flags(sum(r["final_tick_selections"] for r in updates(A4)),
                  full_replay_steps=sum(r["replay_steps"] for r in ref),
                  scope="Final sealed residual for law selection. Shared sensor-anomaly "
                        "refusal and live alarm retain the full observed prefix."),
        A5: flags(sum(r["withdrawal_notices"] for r in ref)),
    }


def fixture_report(streams):
    boot = PairedBootstrap(FIXTURE, [s["clean_family"] for s in streams])

    def compare(phase, arm):
        full = [s[phase][HEGEL_FULL] for s in streams]
        other = [s[phase][arm] for s in streams]
        pairs = list(zip(full, other, strict=True))
        return dict(full_u=float(np.mean([r["test"]["u"] for r in full])),
                    comparator_u=float(np.mean([r["test"]["u"] for r in other])),
                    full_minus_comparator=boot.estimate([a["test"]["u"] - b["test"]["u"]
                                                         for a, b in pairs]),
                    divergent_streams=sum(a["test"]["commands_sha256"] != b["test"]["commands_sha256"]
                                          for a, b in pairs),
                    full=_outcomes([r["test"] for r in full]),
                    comparator=_outcomes([r["test"] for r in other]),
                    wrong_source_live=sum(r["wrong_source_live"] for r in other))

    pre = [s["before"][HEGEL_FULL] for s in streams]
    post = [s["after"][HEGEL_FULL] for s in streams]
    return dict(n=len(streams), scope="Provisional two-log Dev mechanism fixture only. "
                "No admissions, independent validation or autonomous H2 efficacy inference. "
                "A5 retains the guard. Flat-Original additionally removes grouping and graph.",
                branch_events=sum(r["branch_events"] for r in pre),
                guard_ticks=sum(r["guard_ticks"] for r in pre),
                restricted_ticks=sum(r["restricted_ticks"] for r in pre),
                guard_never_restricted=not any(r["restricted_ticks"] for r in pre),
                withdrawal_streams=sum(r["revoked_count"] > 0 and a["wrong_source_live"]
                                       for a, r in zip(pre, post, strict=True)),
                clean_rebuilds=sum(r["rebuild_steps"] > 0 and r["provisional"] for r in post),
                before_notice={A3: compare("before", A3)},
                after_notice={m: compare("after", m) for m in (A3, A5, FLAT_ORIGINAL)},
                streams=streams)


def run_controls(workers=None, *, progress=print):
    started = perf_counter()
    seeds = verify_seeds()
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        progress(f"S0-Fixed calibration | {workers} workers | {seeds['unique_seeds']} unique seeds")
        calibration = calibrate(pool)

        def run(function, n):
            return list(pool.map(function, ((i, calibration) for i in range(n))))

        progress("Running all four matched resets per Retry scene")
        retry = retry_report(run(retry_scene, N_RETRY))
        progress(f"Retry gate {retry['status']} | {retry['overall']['delta']}")
        progress("Running disjoint Transfer clones and single-change ablations")
        streams = run(transfer_stream, N_TRANSFER)
        nominal = run(_nominal_trigger, N_NOMINAL)
        progress("Running separate two-source provisional fixtures")
        fixtures = fixture_report(run(contamination_fixture, N_FIXTURE))
    transfer = transfer_report(streams)
    return dict(
        contract="stage0_contract_v2.1", scope="bicycle2d Dev only, finite surrogate shield",
        evoad_scope="Closed-loop EvoAD-inspired adaptation (arXiv:2610.23886v1). "
                    "Analytic score modulation and nominal latents. No exact NAVSIM reproduction.",
        residual_scope="18-32-9 tanh random features with linear skip and ridge readout. "
                       "Completed support only. Frozen for paired one-second rollout corrections.",
        shield="S0-Fixed", seed_audit=seeds, workers=workers,
        budget=dict(candidates=7, max_one_step_forecasts_per_tick=112,
                    evoad_max_forecasts=7 + len(GRID), residual_max_forecasts=MAX_FORECASTS,
                    certificate_queries_per_tick=1, support_episodes=1, independent_test_clones=2,
                    formal_validation_episodes=0, retry_resets_per_arm=ROUNDS,
                    note="Common limits, including action masking. Actual computation varies by arm."),
        calibration=dict(scale=calibration.scale, thresholds=calibration.thresholds,
                         n_scale=N_SCALE, n_per_grid_hypothesis=N_CAL, alpha=.05,
                         policy="S0-Fixed nominal pre-alarm with carried backup, known-library "
                                "prior for each grid hypothesis, no adaptive coverage claim"),
        inference=dict(draws=N_DRAWS, interval="paired 95% percentile, whole streams within family",
                       independent_units="32 Retry scenes, 32 Transfer streams, 8 separate fixtures",
                       boot_seeds={s: _bootstrap_seed(s) for s in (RETRY, TRANSFER, FIXTURE)},
                       zero_event_upper="exact one-sided 95%, iid reference only"),
        evoad_retry_positive_control_passed=retry["evoad_retry_positive_control_passed"],
        negative_transfer_conclusion_blocked=retry["negative_transfer_conclusion_blocked"],
        retry=retry, transfer=transfer, ablations=activation_report(streams, nominal),
        contamination_fixture=fixtures, runtime_s=round(perf_counter() - started, 3))
