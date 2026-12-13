"""Phase 1B.0 Dev experiments. Only the evaluator sees schedules, seeds and truth.

A uses installed, independently certified histories. B uses the production
revision and inheritance pipeline starting from empty libraries. Its only
provisional trials are independent validation, never support or scored data.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from math import inf, isfinite
import os
import random
from statistics import mean
from time import perf_counter, perf_counter_ns

import numpy as np

from .baselines import (
    BASE, FLAT_GROUPED, FLAT_ORIGINAL, FLAT_REBUILD, H2_METHODS, HEGEL_FULL,
    Calibration, Controller, nominal_step,
)
from .bicycle2d import (
    DEV_REGIMES, HORIZON, NEIGHBOR_NOISE, NOISE_BOUNDS, Environment, Model,
    State, factorial_models,
)
from .contracts import PredictionCommitment
from .detection import EpisodeAudit, conformal_threshold, fit_scale, residual
from .hegel_symbolic import GRID, SymbolicLibrary, forecast, measurement
from .inheritance import PredicateVector, mixture_martingale_lcb, p_upper, predicates
from .seeding import derive_seed, episode_seeds


SHIELDS = ("s0_fixed", "s1_full")
BUDGETED = "Flat-Rebuild-Budgeted"
METHODS = (*H2_METHODS, BUDGETED)
FLATS = (FLAT_ORIGINAL, FLAT_GROUPED, FLAT_REBUILD, BUDGETED)
CLONES = ("sham_clean", "timely", "delayed", "irrelevant_delete")
STRATA = ("stable_return", "incompatible_ab", "ambiguous_compositional", "null_or_sensor")
DYNAMICS = dict(DEV_REGIMES)
for _model in factorial_models():
    if _model == GRID["h14"]:
        DYNAMICS["circle_delay"] = _model
    if _model == GRID["h5"]:
        DYNAMICS["box_cutin"] = _model

N_SCALE, N_CAL, N_WITNESS = 8, 19, 8
MAX_ATTEMPTS, N_NOM, N_TARGET = 4, 360, 160
ALPHA = .05 / MAX_ATTEMPTS / 2
PREDICATES = tuple(f.name for f in fields(PredicateVector))


def _fixture_sources(calibration):
    """Collect disjoint Dev logs once under a common S1 nominal collector."""
    sources = {}
    seen = {"nominal"}
    for i, h in enumerate(("h8", "h6", "h1", "h4", "h14")):
        key = f"obs-{i}"
        seed, traffic = episode_seeds("fixture-support", "h2", i)
        env = Environment(GRID[h], seed=seed, traffic_seed=traffic, state=State(y=.7),
                          lead=(34., 11.), adjacent=(15., 14.))
        collector = Controller(BASE, calibration)
        packet = env.observe()
        while not env.done:
            d = collector.decide(packet)
            packet = env.step(d.action, d.requested)
            if i == 0 and packet.t in (9, 10):
                packet = replace(packet, a_meas=packet.a_meas + .075)
            collector.observe(packet)
        # Each fit is derived in isolation. A cumulative revision would inherit
        # older certificates and revoking obs-0 would genuinely affect it.
        trace = tuple(collector.trace)
        fresh = Controller(HEGEL_FULL, calibration).library
        p = fresh.revise(key, trace, collector.audit, calibration.scale, calibration.thresholds)
        if len(trace) != HORIZON or not p or not seen.isdisjoint(p.payload.hypotheses):
            raise AssertionError("independent fixture requires disjoint, full-length fits")
        seen.update(p.payload.hypotheses)
        sources[key] = (trace, replace(p.payload, independent=True))
    return sources


def _fixture_notice(method, sources, budget, calibration):
    # Synthetic positive gate inputs belong ONLY to the installation fixture.
    # The witness obligation is unchanged across all five methods.
    panel = {"fixture": PredicateVector(True, True, True, True, True, True, True, True, True)}
    policy = Controller(method, calibration, baseline=panel, max_attempts=5)
    lib = policy.library
    gate = lib.gate
    for key, (trace, revision) in sources.items():
        lib.raw_traces[key] = trace
        lib.clock += len(trace)
        gate.freeze(revision, key, lib.clock)
        nominal = {f"{key}-n{j}": .5 for j in range(32)}
        target = {f"{key}-t{j}": .5 for j in range(32)}
        if not gate.commit(panel, {"nominal": nominal}, target):
            raise AssertionError("fixture installation failed")
    policy.begin_episode()
    active_before = lib.active()
    groups = tuple(revision.hypotheses for _, revision in sources.values())
    if active_before != ("nominal", *(h for group in groups for h in group)):
        raise AssertionError("unmatched pre-notice policy")
    # Revoke the FIRST branch, not a terminal leaf of a cumulative history.
    revoked = "obs-0"
    before = lib.replay_work
    start = perf_counter_ns()
    result = policy.notify_invalid(revoked, max_replays=budget)
    latency = (perf_counter_ns() - start) / 1e6
    rebuilt = result.pop("rebuilt_proposal")
    if result["replay_work"] != lib.replay_work - before:
        raise AssertionError("inconsistent replay accounting")

    clean = {k: trace for k, (trace, _) in sources.items() if k != revoked}
    retained = [k for k, trace in clean.items() if lib.raw_traces.get(k) == trace]
    eliminated = (revoked not in lib.raw_traces and not result["stale_certs"]
                  and (gate.graph is None or not gate.graph.valid(revoked))
                  and all(revoked not in p.payload.raw_obs_ids for p in gate.history))
    expected = ("nominal", *(h for group in groups[1:] for h in group))
    expected_groups = groups[1:] if len(clean) > 1 and method != FLAT_ORIGINAL else ()
    compatible = eliminated and lib.active() == expected and lib.branches() == expected_groups
    return dict(method=method, shifts=len(sources), max_replays=budget, revoked_source=revoked,
                synthetic_gate_fixture=True, latency_ms=latency,
                corrupted_source_eliminated=eliminated, retained_sources=retained,
                unaffected_raw_traces_retained=len(retained) == len(clean),
                rebuilt_exact_or_compatible=compatible, active_before=active_before,
                active_after=lib.active(), groups_after=lib.branches(),
                surviving_certificates=[p.cert_id for p in gate.history],
                rebuilt_status=rebuilt.status if rebuilt else None, **result)


def run_fixtures():
    """Experiment A only. Fixed sensor-bound scales and a controlled four-scale
    cutoff isolate deletion mechanics from calibration and admission power.
    """
    calibration = Calibration(NOISE_BOUNDS + NEIGHBOR_NOISE[-1:], dict.fromkeys(GRID, 4.))
    sources = _fixture_sources(calibration)
    return [_fixture_notice(method, dict(list(sources.items())[:n]), budget, calibration)
            for n in (1, 3, 4, 5) for budget in (None, 30, 60) for method in H2_METHODS]


def power_check():
    """Verify the registered sample sizes independently of pilot outcomes."""
    def zero(n):
        return mixture_martingale_lcb([0.] * n, ALPHA)

    lo, hi = 0, N_NOM
    assert zero(hi) >= -.02
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if zero(mid) >= -.02:
            hi = mid
        else:
            lo = mid
    return dict(bound="mixture_martingale", max_attempts=MAX_ATTEMPTS,
                per_bound_alpha=ALPHA, n_nom=N_NOM, n_target=N_TARGET,
                minimum_zero_delta_n=hi, previous_lcb=zero(lo), minimum_lcb=zero(hi),
                nominal_zero_lcb=zero(N_NOM), constant_gain_lcb={
                    str(n): mixture_martingale_lcb([.08] * n, ALPHA)
                    for n in (64, 80, N_TARGET)})


def schedule(stream_id):
    """Design randomness and audit clock are separate from every scene tape."""
    stratum, j = divmod(stream_id, 8)
    nominal = "nominal"
    if stratum == 0:
        a = ("delay", "low_mu_circle", "aggressive_cutin", "low_mu_box")[j % 4]
        blocks = [nominal, a, nominal, a]
    elif stratum == 1:
        a, b = (("delay", "low_mu_circle"), ("aggressive_cutin", "low_mu_box"),
                ("delay", "aggressive_cutin"), ("delay", "low_mu_box"))[j // 2]
        if j % 2:
            a, b = b, a
        blocks = [nominal, a, b, a, nominal]
    elif stratum == 2:
        first, second = ("circle_delay", "box_cutin")[::1 if j % 2 == 0 else -1]
        single = ("delay", "low_mu_circle", "low_mu_box", "aggressive_cutin")[j // 2]
        blocks = [nominal, first, single, second, nominal]
    else:
        a = nominal if j < 4 else "sensor_bias"
        blocks = [nominal, a, nominal, a]

    rng = random.Random(derive_seed("h2-design", stream_id, 0, "clock", "dwell"))
    dwell = [rng.randint(2, 5) for _ in blocks]
    episodes = [b for b, n in zip(blocks, dwell) for _ in range(n)]
    clock = random.Random(derive_seed("h2-design", stream_id, 0, "clock", "audit"))
    source, lag = clock.choice((2, 4)), clock.randint(1, 3)
    notice = source + lag + 1  # completed episodes strictly between source and notice
    scored = list(range(1, len(episodes), 2))
    post = [t for t in scored if t >= notice][:2]
    returns = [t for t in scored if episodes[t] == nominal and
               any(b != nominal for b in episodes[:t])]
    assert len(post) == 2
    return dict(stream_id=stream_id, stratum=STRATA[stratum], blocks=blocks, dwell=dwell,
                episodes=episodes, source=source, lag=lag, notice=notice,
                scored=scored, post=post, returns=returns)


def _validation_keys(slot):
    for group, n in (("nominal", N_NOM), ("target", N_TARGET)):
        for i in range(n):
            yield "h2-validation-" + group, f"{slot}/{i}"


def _seed_domains(plans):
    for i in range(5):
        yield "fixture-support", "h2", i
    for i in range(N_SCALE):
        yield "h2-scale", "calibration", i
    for h in GRID:
        for i in range(N_CAL):
            yield "h2-calibration", h, i
    for plan in plans:
        sid = plan["stream_id"]
        for i in range(N_WITNESS):
            yield "h2-witness", sid, i
        for t in range(len(plan["episodes"])):
            yield "h2-score" if t % 2 else "h2-support", sid, t
            if t % 2 == 0:
                for split, key in _validation_keys(f"support/{t}"):
                    yield split, sid, key
        for split, key in _validation_keys(f"notice/{plan['notice']}"):
            yield split, sid, key


def verify_seeds(plans):
    """Include even unused validation slots. Pair clones and shields by design."""
    seen, counts = set(), Counter()
    for split, sid, key in _seed_domains(plans):
        for seed in episode_seeds(split, sid, key):
            if seed in seen:
                raise AssertionError(f"seed collision at {(split, sid, key)}")
            seen.add(seed)
        counts[split] += 1
    return dict(unique_channel_seeds=len(seen), episodes_by_split=dict(counts),
                collisions=0, paired_axes=["method", "clone", "shield"])


def _environment(model, split, sid, key, **kwargs):
    seed, traffic = episode_seeds(split, sid, key)
    return Environment(model, seed=seed, traffic_seed=traffic, **kwargs)


def _calibration_episode(job):
    shield, h, i, scale = job
    if scale is None:
        env = _environment(Model(), "h2-scale", "calibration", i)
    else:
        env = _environment(GRID[h], "h2-calibration", h, i)
    packet, history, backup = env.observe(), (), None
    errors, audit = [], EpisodeAudit({h: inf})
    while not env.done:
        action, backup = nominal_step(packet, history[-2:], backup, shield_regime=shield)
        prediction = forecast(packet, action, GRID[h], history)
        if scale is not None:
            audit.commit((PredictionCommitment(packet.t + 1, h, prediction, scale),))
        packet = env.step(action)
        if scale is None:
            errors.append(residual(measurement(packet), prediction))
        else:
            audit.observe(packet.t, measurement(packet))
        history += (action,)
    return errors if scale is None else audit.scores[h]


def calibrate(pool, shield):
    train = pool.map(_calibration_episode, ((shield, "nominal", i, None) for i in range(N_SCALE)))
    scale = fit_scale(error for trajectory in train for error in trajectory)
    scores = list(pool.map(_calibration_episode,
                           ((shield, h, i, scale) for h in GRID for i in range(N_CAL))))
    thresholds = {h: conformal_threshold(scores[i*N_CAL:(i+1)*N_CAL])
                  for i, h in enumerate(GRID)}
    return Calibration(scale, thresholds)


@dataclass(frozen=True)
class Signature:
    active_hypotheses: tuple
    branches: tuple
    use_guard: bool
    shield_regime: str


def signature(lib, shield, *, committed_only=False):
    if committed_only and lib.gate.provisional:
        lib = copy(lib)
        lib.gate = copy(lib.gate)
        lib.gate.discard_provisional()
    groups = lib.branches()
    # The guard is an identity on an empty branch set. Canonicalize this
    # case only. Keep the ordering of hypotheses (tie breaking matters).
    return Signature(lib.active(), groups, bool(lib.use_guard and groups), shield)


class _PolicyView(SymbolicLibrary):
    """Read-only planning inputs. No synthetic proposals or certificates."""

    def __init__(self, policy):
        super().__init__(use_graph=False, use_guard=policy.use_guard)
        self.policy = policy

    def active(self):
        return self.policy.active_hypotheses

    def branches(self):
        return self.policy.branches


def _controller(policy, cal, *, validation=False):
    # All six arms dispatch to the same H2 decision code. The policy view
    # supplies the exact library inputs to the production context router.
    c = Controller(HEGEL_FULL, cal, shield_regime=policy.shield_regime,
                   frozen_validation=validation)
    c.library = _PolicyView(policy)
    return c


def _run(c, env, *, corrupt=False, log=None):
    def channel(p):
        return replace(p, a_meas=p.a_meas + .10) if corrupt else p

    c.begin_episode()
    packet = channel(env.observe())
    while not env.done:
        decision = c.decide(packet)
        packet = channel(env.step(decision.action, decision.requested))
        c.observe(packet)
        if log is not None:
            log.append(decision)
    assert not c.corrupted
    return env.truth()


def _witness_panel(policy, cal, sid):
    c = _controller(policy, cal, validation=True)
    panel = {}
    for i in range(N_WITNESS):
        # Four random highway scenes and four independently perturbed
        # braking layouts, fixed before any support is observed.
        kwargs = {} if i < 4 else {"lead": ((28., 35., 41., 48.)[i-4], 4.)}
        truth = _run(c, _environment(Model(), "h2-witness", sid, i, **kwargs))
        panel[f"w/{sid}/{i}"] = predicates(truth)
    return panel


def _validation_chunk(job):
    sid, target, keys, policies, cal = job
    controllers = [_controller(p, cal, validation=True) for p in policies]
    # Seed first, policy second to share exact certificate and score caches
    # along common action prefixes. Traffic responds separately in each world.
    return [[_run(c, _environment(Model() if split.endswith("nominal") else target,
                                  split, sid, key)).utility_u for c in controllers]
            for split, key in keys]


def _support_job(libraries, cal, shield, sid, t, model, source):
    cache = {}
    for (_, clone), lib in libraries.items():
        assert lib.gate.provisional is None
        corrupt = t == source and clone in ("timely", "delayed")
        policy = signature(lib, shield)
        if (policy, corrupt) not in cache:
            c = _controller(policy, cal)
            _run(c, _environment(model, "h2-support", sid, t), corrupt=corrupt)
            cache[policy, corrupt] = (tuple(c.trace), c.audit)
        trace, audit = cache[policy, corrupt]
        # Equal frozen policies saw identical histories. Each library still
        # pays for its own revision/replay, with its own provenance and gate.
        lib.revise(f"obs/{sid}/{t}", trace, audit, cal.scale, cal.thresholds)
    return libraries


def _action(a):
    return (a.mode, a.accel_mps2, a.steer_or_lane)


def _score_job(policies, cal, sid, t, model):
    scores = {}
    for policy in policies:
        log = []
        env = _environment(model, "h2-score", sid, t)
        truth = _run(_controller(policy, cal), env, log=log)
        scores[policy] = dict(
            u=truth.utility_u, predicates=asdict(predicates(truth)),
            clearance=truth.min_clearance_m, ttc=truth.min_ttc_s if isfinite(truth.min_ttc_s) else None,
            progress=truth.progress_m, brake_effort=env.state.q_b, steering_effort=env.state.q_s,
            requested=[_action(d.requested) for d in log], executed=[_action(d.action) for d in log],
            paths=[d.path for d in log], ticks=len(log),
            overrides=sum(d.action != d.requested for d in log),
            infeasible_ticks=sum(d.certificate.infeasible_flag for d in log),
            certified_backup_ticks=sum(d.fallback_source == "certified_backup" for d in log),
            minimum_risk_ticks=sum(d.fallback_source == "minimum_risk" for d in log),
            full_grid_witness_ticks=sum(d.witnesses.decision for d in log),
            active_set_witness_ticks=sum(d.witnesses.active_decision for d in log),
            eligible_path2_witness_ticks=sum(d.witnesses.eligible_path2 for d in log),
            executed_probe_ticks=sum(d.probed for d in log))
    return scores


def _lost(before, after):
    return [k for k in PREDICATES if before[k] and not after[k]]


class _Validation:
    """One stream and shield. Each batch is evaluated once per frozen policy."""

    def __init__(self, pool, sid, cal, shield):
        self.pool, self.sid, self.cal, self.shield = pool, sid, cal, shield
        self.p0 = Signature(("nominal",), (), False, shield)
        self.names = {self.p0: "P0"}
        self.panels = {self.p0: pool.submit(_witness_panel, self.p0, cal, sid).result()}
        self.batches = {}

    def name(self, p):
        return self.names.setdefault(p, f"P{len(self.names)}")

    def evaluate(self, slot, regime, libraries, rows):
        candidates = {}
        for key, lib in libraries.items():
            pending = lib.gate.provisional
            if not pending:
                continue
            row = rows[key]
            row["branch_events"] += int(pending.payload.kind == "evidence_incompatibility_branch")
            if lib.gate.commit_attempts == MAX_ATTEMPTS:
                row["expired_at_cap"].append(slot)
                lib.gate.discard_provisional()
                continue
            candidates[key] = (signature(lib, self.shield, committed_only=True),
                               signature(lib, self.shield))
        if not candidates:
            return

        assert slot not in self.batches
        policies = tuple(dict.fromkeys(p for pair in candidates.values() for p in pair))
        missing = {p: self.pool.submit(_witness_panel, p, self.cal, self.sid)
                   for p in dict.fromkeys(b for _, b in candidates.values()) if p not in self.panels}
        keys = list(_validation_keys(slot))
        jobs = ((self.sid, DYNAMICS[regime], keys[i:i+8], policies, self.cal)
                for i in range(0, len(keys), 8))
        scores = [sample for chunk in self.pool.map(_validation_chunk, jobs) for sample in chunk]
        self.panels.update({p: future.result() for p, future in missing.items()})
        utilities = {self.name(p): list(column)
                     for p, column in zip(policies, zip(*scores, strict=True), strict=True)}
        ids = [f"{split}/{self.sid}/{key}" for split, key in keys]
        self.batches[slot] = dict(target=regime, utilities=utilities,
                                  paired_policy_requests=2 * len(candidates))
        # Gate state, including spent alpha and high-water witnesses, is private
        # to each clone. Only deterministic policy evaluations are shared.
        bounds = {}
        for key, (current, challenger) in candidates.items():
            gate = libraries[key].gate
            a, b = self.name(current), self.name(challenger)
            if (a, b) not in bounds:
                d = [y-x for x, y in zip(utilities[a], utilities[b], strict=True)]
                bounds[a, b] = (dict(zip(ids[:N_NOM], d[:N_NOM], strict=True)),
                                dict(zip(ids[N_NOM:], d[N_NOM:], strict=True)),
                                mixture_martingale_lcb(d[:N_NOM], ALPHA),
                                mixture_martingale_lcb(d[N_NOM:], ALPHA))
            nominal, target, lcb0, lcb1 = bounds[a, b]
            panel = self.panels[challenger]
            losses = {w: lost for w, prior in gate.baseline.items()
                      if (lost := _lost(asdict(prior), asdict(panel[w])))}
            cert_id = gate.provisional.cert_id
            accepted = gate.commit(panel, {"nominal": nominal}, target)
            assert accepted == (lcb0 >= -.02 and lcb1 > .01 and not losses)
            rows[key]["attempts"].append(dict(
                slot=slot, certificate=cert_id, current=a, provisional=b, accepted=accepted,
                nominal_lcb=lcb0, target_lcb=lcb1, lost_witness_predicates=losses))

    def ledger(self):
        return dict(signatures={v: asdict(k) for k, v in self.names.items()},
                    witnesses={self.name(p): {w: asdict(x) for w, x in panel.items()}
                               for p, panel in self.panels.items()},
                    batches=self.batches)


def _notice(libraries, rows, plan, cal, t, *, delayed=False):
    for (method, clone), lib in libraries.items():
        if clone not in (("delayed",) if delayed else ("timely", "irrelevant_delete")):
            continue
        obs = f"obs/{plan['stream_id']}/{plan['source']}"
        if clone == "irrelevant_delete":
            obs = "unrelated"
        before = set(lib.raw_traces)
        certs = [p.cert_id for p in lib.gate.history]
        present = obs in before
        budget = 60 if method == BUDGETED else None
        start = perf_counter_ns()
        report = lib.notify_invalid(obs, cal.scale, cal.thresholds, max_replays=budget)
        ms = (perf_counter_ns() - start) / 1e6
        proposal = report.pop("rebuilt_proposal")
        after = set(lib.raw_traces)
        assert before - {obs} <= after
        if not present:
            assert not report["revoked_count"] and not report["replay_work"] and not proposal
            assert before == after and certs == [p.cert_id for p in lib.gate.history]
        removed = present and obs not in after
        row = rows[method, clone]
        row.update(source_present=present,
                   source_removal_correct=(removed and not report["stale_certs"]) if present else None,
                   stale_certs_after_notice=report["stale_certs"],
                   deadline_exceeded_count=int(report["deadline_exceeded"]),
                   degraded_fallback_count=int(report["policy_qualification"] == "degraded_fallback"),
                   notice=dict(source=obs, episode=t, removal_episode=t if removed else None,
                               first_action=None if delayed else [t, 0], latency_ms=ms,
                               certs_before=certs, raw_before=sorted(before), raw_after=sorted(after),
                               rebuilt=proposal.support_id if proposal else None, **report))
        if delayed:
            # The delayed notice is an audit after all outcomes have been
            # sealed. No new validation attempt or scored trial follows it.
            lib.gate.discard_provisional()


def _result(row, lib, plan, scores, references):
    scored, returns, post = plan["scored"], plan["returns"], plan["post"]
    own = {t: scores[t][row["policies"][t]] for t in scored}

    def differences(flat, times, field):
        # Only compare real simultaneous decisions. Never count a padded
        # suffix after an absorbing crash as an executed action.
        return sum(x != y for t in times for x, y in zip(
            own[t][field], scores[t][references[flat][t]][field]))

    def utility(times):
        return mean(own[t]["u"] for t in times) if times else None

    lost = Counter(bit for t in scored for bit in _lost(
        scores[t]["P0"]["predicates"], own[t]["predicates"]))
    action_diffs = {f: differences(f, scored, "executed") for f in FLATS}
    requests = {f: differences(f, scored, "requested") for f in FLATS}
    attempts = lib.gate.commit_attempts
    assert attempts == len(row["attempts"]) <= MAX_ATTEMPTS
    accepted = sum(a["accepted"] for a in row["attempts"])
    row.update(
        utility=utility(scored), post_utility=utility(post), return_utility=utility(returns),
        scored_episodes=len(scored), newly_lost_predicates={k: lost[k] for k in PREDICATES},
        contacts=sum(not x["predicates"]["contact_free"] for x in own.values()),
        area_violations=sum(not x["predicates"]["drivable_area_ok"] for x in own.values()),
        min_clearance_m=min(x["clearance"] for x in own.values()),
        min_ttc_s=min((x["ttc"] for x in own.values() if x["ttc"] is not None), default=None),
        formal_commit_attempts=attempts, formal_commits_accepted=accepted,
        commit_rate=accepted / attempts if attempts else None, gate_conflicts=attempts-accepted,
        disagreement_after_routing_ticks=requests[FLAT_ORIGINAL],
        different_executed_actions_vs_flat=action_diffs[FLAT_ORIGINAL],
        action_differences=action_diffs, requested_differences=requests,
        post_action_differences={f: differences(f, post, "executed") for f in FLATS},
        replay_work_total=lib.replay_work, final_qualification=lib.gate.policy_qualification,
        final_certificates=[p.cert_id for p in lib.gate.history])
    for name in ("ticks", "infeasible_ticks", "overrides", "full_grid_witness_ticks",
                 "active_set_witness_ticks", "eligible_path2_witness_ticks", "executed_probe_ticks",
                 "certified_backup_ticks", "minimum_risk_ticks"):
        row[name] = sum(x[name] for x in own.values())
    return row


def run_stream(plan, *, pool, cal, shield):
    sid = plan["stream_id"]
    validation = _Validation(pool, sid, cal, shield)
    baseline = validation.panels[validation.p0]
    libraries = {(method, clone): Controller(
        FLAT_REBUILD if method == BUDGETED else method, cal, baseline=baseline,
        bound="mixture_martingale", max_attempts=MAX_ATTEMPTS, shield_regime=shield).library
        for method in METHODS for clone in CLONES}
    rows = {k: dict(policies={}, attempts=[], expired_at_cap=[], branch_events=0,
                    notice=None, source_present=None, source_removal_correct=None,
                    stale_certs_after_notice=0, deadline_exceeded_count=0,
                    degraded_fallback_count=0, support={}) for k in libraries}
    scores = {}
    for t, regime in enumerate(plan["episodes"]):
        model = DYNAMICS[regime]
        if t == plan["notice"]:
            _notice(libraries, rows, plan, cal, t)
            validation.evaluate(f"notice/{t}", regime, libraries, rows)
        if t % 2 == 0:
            libraries = pool.submit(_support_job, libraries, cal, shield, sid, t, model,
                                    plan["source"]).result()
            for k, lib in libraries.items():
                rows[k]["support"][t] = lib.diagnostic
            validation.evaluate(f"support/{t}", regime, libraries, rows)
        else:
            policies = {validation.p0: "P0"}
            for k, lib in libraries.items():
                assert lib.gate.provisional is None
                lib.gate.reserve_test(f"h2-score/{sid}/{t}")
                p = signature(lib, shield)
                rows[k]["policies"][t] = policies[p] = validation.name(p)
            outcomes = pool.submit(_score_job, tuple(policies), cal, sid, t, model).result()
            scores[t] = {policies[p]: data for p, data in outcomes.items()}

    _notice(libraries, rows, plan, cal, len(plan["episodes"]), delayed=True)
    results = {m: {} for m in METHODS}
    for (m, clone), lib in libraries.items():
        refs = {f: rows[f, clone]["policies"] for f in FLATS}
        results[m][clone] = _result(rows[m, clone], lib, plan, scores, refs)
    for arms in results.values():
        assert arms["sham_clean"]["policies"] == arms["irrelevant_delete"]["policies"]
        assert arms["sham_clean"]["attempts"] == arms["irrelevant_delete"]["attempts"]
        for t in plan["scored"]:
            if t < plan["notice"]:
                assert arms["timely"]["policies"][t] == arms["delayed"]["policies"][t]
    return dict(**plan, results=results, scores=scores, validation=validation.ledger())


_BOOTSTRAPS = 10_000
_COUNTS = (
    "scored_episodes", "contacts", "area_violations", "ticks", "infeasible_ticks",
    "overrides", "formal_commit_attempts", "formal_commits_accepted", "branch_events",
    "gate_conflicts", "disagreement_after_routing_ticks", "different_executed_actions_vs_flat",
    "stale_certs_after_notice", "degraded_fallback_count", "replay_work_total",
    "deadline_exceeded_count", "full_grid_witness_ticks", "active_set_witness_ticks",
    "eligible_path2_witness_ticks", "executed_probe_ticks", "certified_backup_ticks",
    "minimum_risk_ticks",
)


def _bootstrap_indices(streams):
    """Resample whole streams within each design stratum, preserving all pairings."""
    rng = np.random.default_rng(derive_seed(
        "stage1b0", "bootstrap", len(streams), "evaluator", "stream_indices"))
    strata = sorted({s["stratum"] for s in streams})
    groups = [[i for i, s in enumerate(streams) if s["stratum"] == g] for g in strata]
    return np.column_stack([rng.choice(g, (_BOOTSTRAPS, len(g))) for g in groups])


def _effect(values, indices):
    values = np.asarray(values, dtype=float)
    interval = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return dict(estimate=float(values.mean()), ci95=interval.tolist())


def _gaps(streams, flat, metric):
    """Form all contrasts inside one reset stream before any averaging."""
    rows = [s["results"] for s in streams]
    gaps = {c: np.array([r[HEGEL_FULL][c][metric] - r[flat][c][metric] for r in rows])
            for c in ("timely", "delayed")}
    gaps["delta_withdraw"] = gaps["timely"] - gaps["delayed"]
    return gaps


def _summarize_rows(streams, method, clone):
    rows = [s["results"][method][clone] for s in streams]
    totals = {key: sum(r[key] for r in rows) for key in _COUNTS}
    for key in ("action_differences", "post_action_differences"):
        totals[key] = {flat: sum(r[key][flat] for r in rows) for flat in FLATS}
    totals["newly_lost_predicates"] = {
        bit: sum(r["newly_lost_predicates"].get(bit, 0) for r in rows)
        for bit in sorted({key for r in rows for key in r["newly_lost_predicates"]})}
    for metric in ("min_clearance_m", "min_ttc_s"):
        totals[metric] = min((r[metric] for r in rows if r[metric] is not None), default=None)
    attempts = totals["formal_commit_attempts"]
    present = [r for r in rows if r["source_present"]]
    returns = [r["return_utility"] for r in rows if r["return_utility"] is not None]
    by_stratum = {}
    for name in sorted({s["stratum"] for s in streams}):
        subset = [r for s, r in zip(streams, rows) if s["stratum"] == name]
        by_stratum[name] = dict(
            n=len(subset), utility=mean(r["utility"] for r in subset),
            post_utility=mean(r["post_utility"] for r in subset),
            formal_commits_accepted=sum(r["formal_commits_accepted"] for r in subset),
            different_executed_actions_vs_flat=sum(
                r["different_executed_actions_vs_flat"] for r in subset))
    return dict(
        n=len(rows), utility=mean(r["utility"] for r in rows),
        post_utility=mean(r["post_utility"] for r in rows),
        return_utility=mean(returns) if returns else None, return_streams=len(returns),
        commit_rate=totals["formal_commits_accepted"] / attempts if attempts else None,
        fraction_streams_committed=mean(int(r["formal_commits_accepted"] > 0) for r in rows),
        zero_contact_upper95=p_upper(len(rows)) if not totals["contacts"] else None,
        notice_count=sum(r["source_present"] is not None for r in rows),
        source_present_count=len(present),
        source_removal_correctness=(mean(int(r["source_removal_correct"]) for r in present)
                                    if present else None), by_stratum=by_stratum, **totals)


def summarize_streams(streams):
    streams = sorted(streams, key=lambda s: s["stream_id"])
    if not streams or len({s["stream_id"] for s in streams}) != len(streams):
        raise ValueError("one row per independent reset stream required")
    indices = _bootstrap_indices(streams)
    methods = {method: {c: _summarize_rows(streams, method, c) for c in CLONES}
               for method in METHODS}
    withdrawal = {}
    for flat in FLATS:
        withdrawal[flat] = {
            metric: {k: _effect(v, indices) for k, v in _gaps(streams, flat, metric).items()}
            for metric in ("post_utility", "utility")}
    hegel = methods[HEGEL_FULL].values()
    reasons = []
    if not any(r["formal_commits_accepted"] for r in hegel):
        reasons.append("Hegel-Full earned no formal commitments")
    if not any(r["different_executed_actions_vs_flat"] for r in hegel):
        reasons.append("Hegel-Full executed no different actions from Flat-Original")
    return dict(
        n=len(streams), methods=methods, withdrawal=withdrawal,
        primary="Hegel-Full minus Flat, timely minus delayed, first two post-notice tests",
        bootstrap=dict(draws=_BOOTSTRAPS, unit="paired stream within stratum", ci="95% percentile"),
        stop_rule_triggered=bool(reasons),
        stop_rule_explanation=". ".join(reasons) if reasons else "Both opportunities observed")


def shield_interaction(s0_streams, s1_streams):
    """Pair shields only on the same stream IDs, including both matched notice arms."""
    left, right = ({s["stream_id"]: s for s in arm} for arm in (s0_streams, s1_streams))
    ids = sorted(left.keys() & right.keys())
    if not ids or any(left[i]["stratum"] != right[i]["stratum"] for i in ids):
        raise ValueError("paired shield comparison requires matching strata and stream IDs")
    a, b = [left[i] for i in ids], [right[i] for i in ids]
    indices = _bootstrap_indices(a)
    interactions = {}
    for flat in FLATS:
        interactions[flat] = {}
        for metric in ("post_utility", "utility"):
            x, y = _gaps(a, flat, metric), _gaps(b, flat, metric)
            interactions[flat][metric] = {k: _effect(x[k] - y[k], indices) for k in x}
    return dict(n=len(ids), stream_ids=ids, contrast="S0 minus S1 for Hegel-Full minus Flat",
                comparisons=interactions)


def _run_subset(pool, cal, shield, plans):
    # Threads only orchestrate independent streams. The shared process pool
    # distributes small batches across all cores, including the four-stream timer.
    with ThreadPoolExecutor(max_workers=len(plans)) as drivers:
        return list(drivers.map(partial(run_stream, pool=pool, cal=cal, shield=shield), plans))


def run_pilot(workers=None, progress=print):
    """Time one full stream per stratum per shield, retaining those observations."""
    start = perf_counter()
    workers = workers or os.cpu_count() or 1
    plans = [schedule(i) for i in range(32)]
    power = power_check()
    seeds = verify_seeds(plans)
    fixtures = run_fixtures()
    progress(f"Power and seed checks complete. {len(fixtures)} mechanism rows.")
    pilot_ids = (0, 8, 16, 24)
    arms, timings = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibrations = {shield: calibrate(pool, shield) for shield in SHIELDS}
        overhead = perf_counter() - start
        for shield in SHIELDS:
            progress(f"{shield} timing four reset streams")
            before = perf_counter()
            arms[shield] = _run_subset(pool, calibrations[shield], shield,
                                       [plans[i] for i in pilot_ids])
            timings[shield] = perf_counter() - before
            progress(f"{shield} four streams in {timings[shield]:.2f} s")
        projected = overhead + 8 * sum(timings.values())
        full = projected < 240
        for shield in SHIELDS:
            remaining = [p for i, p in enumerate(plans) if i not in pilot_ids
                         and (shield == "s0_fixed" or full or i % 8 in (0, 1, 4, 5))]
            progress(f"{shield} running {len(remaining)} more streams")
            arms[shield].extend(_run_subset(pool, calibrations[shield], shield, remaining))
            arms[shield].sort(key=lambda x: x["stream_id"])
    summaries = {shield: summarize_streams(rows) for shield, rows in arms.items()}
    return dict(contract="stage0_contract_v2", scope="Phase 1B.0 bicycle2d Dev only",
                workers=workers, validation_plan=power, seed_audit=seeds, fixtures=fixtures,
                design=dict(
                    calibration=f"Known-library prior, {N_SCALE} P0 scale and {N_CAL} episodes per "
                                "grid model, fixed nominal with carried backup per shield",
                    witness="8 per stream on empty H2, four random and four braking layouts",
                    clock="Even support, odd score, zero-based. Provisional rights only in validation.",
                    corruption="timely and delayed only, a_meas +0.10 on one support episode",
                    controls="clean sham and clean unrelated notice, both paired to the same tapes",
                    validation="Each batch stores nominal then target utilities by signature",
                    losses="Per-test predicate losses vs empty H2 P0 on same tape",
                    disagreements="Post-routing requests and executed commands vs Flat-Original "
                                  "on joint scored ticks. Gate conflicts count formal rejections.",
                    recovery="Includes delayed notices after scoring. Fresh validation required "
                             "before any rebuilt policy can score.",
                    pilot_ids=pilot_ids, timing_s=timings, projected_full_s=projected,
                    full_both=full, runtime_cutoff_s=240),
                arms={s: dict(calibration=asdict(calibrations[s]), summary=summaries[s],
                              streams=arms[s]) for s in SHIELDS},
                interaction=shield_interaction(*(arms[s] for s in SHIELDS)),
                stop_rule_triggered=any(r["stop_rule_triggered"] for r in summaries.values()),
                stop_rule_explanation={s: r["stop_rule_explanation"] for s, r in summaries.items()},
                runtime_s=perf_counter()-start)

