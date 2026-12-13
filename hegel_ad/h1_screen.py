"""Prospective Phase 1B.2 H1 screen on passive bicycle2d Dev trajectories.

Only the evaluator knows the change point, hidden model and terminal flags.
The scorer replays the same immutable applied-action trace for all detectors.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from math import inf
import os
from random import Random
from time import perf_counter

import numpy as np
import torch

from .baselines import nominal_step
from .bicycle2d import DEV_REGIMES, SUBSTEPS, Environment, Model, TransportDelay
from .contracts import PredictionCommitment
from .detection import WINDOWS, EpisodeAudit, conformal_threshold, fit_scale, residual
from .hegel_symbolic import GRID, Transition, forecast, measurement
from .neural_heads import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, N_SCALE, N_TRAIN,
    build_ensemble, head_manifest, predictions,
)
from .seeding import derive_seed, episode_seeds


PHYS, DISAGREE, SURPRISE = DETECTORS = (
    "Physics-Conformal-Residual", "Neural-InterHead-Disagreement", "Neural-Ensemble-Surprise",
)
FAMILIES = ("low_mu_box", "low_mu_circle", "aggressive_cutin", "delay")
ONSETS = (6, 8, 10, 12)
N_CAL, N_NOM_EVAL, PER_FAMILY = 199, 400, 32
N_SHIFT = PER_FAMILY * len(FAMILIES)
NOMINAL_SPLITS = {"h1-train": N_TRAIN, "h1-scale": N_SCALE, "h1-cal": N_CAL,
                  "h1-nom-eval": N_NOM_EVAL}
N_DRAWS = 10_000
BOOTSTRAP_SEED = derive_seed("h1-bootstrap", "hit5", 0, "paired", "stratified")


@dataclass(frozen=True, slots=True)
class Trial:
    split: str
    family: str
    index: int

    def __post_init__(self):
        if self.split == "h1-shift" and self.family in FAMILIES:
            n = PER_FAMILY
        elif self.split in NOMINAL_SPLITS and self.family == "nominal":
            n = NOMINAL_SPLITS[self.split]
        else:
            raise ValueError("invalid split or family")
        if not 0 <= self.index < n:
            raise ValueError("out of split")

    @property
    def seeds(self):
        return episode_seeds(self.split, self.family, self.index)

    @property
    def onset(self):
        if self.split == "h1-shift":
            seed = derive_seed("h1-shift-onset", self.family, self.index, "clock", "onset")
            return Random(seed).choice(ONSETS)
        return None


def design():
    plan = {split: tuple(Trial(split, "nominal", i) for i in range(n))
            for split, n in NOMINAL_SPLITS.items()}
    plan["h1-shift"] = tuple(Trial("h1-shift", family, j)
                             for family in FAMILIES for j in range(PER_FAMILY))
    return plan


def verify_seeds(plan):
    counts = {split: len(trials) for split, trials in plan.items()}
    seen = set()
    for split, trials in plan.items():
        for trial in trials:
            if trial.split != split:
                raise AssertionError("misassigned trial")
            for seed in trial.seeds:
                if seed in seen:
                    raise AssertionError(f"seed collision at {trial}")
                seen.add(seed)
    if counts != {**NOMINAL_SPLITS, "h1-shift": N_SHIFT} or len(seen) != 1758:
        raise AssertionError("incomplete H1 design")
    return dict(episodes_by_split=counts, unique_episodes=sum(counts.values()),
                unique_channel_seeds=len(seen), collisions=0)


@dataclass(frozen=True, slots=True)
class Episode:
    trace: tuple[Transition, ...]
    terminal_failure: bool
    physical_divergence: bool


def _switch(env, family, trace):
    model = DEV_REGIMES[family]
    if model.delay != env._model.delay:
        # The queue owns the delay, independently of _model. Recover the
        # longer ring from *every* previously issued substep, without a reset.
        queue = TransportDelay(model.delay, env.dt)
        for step in trace:
            for _ in range(SUBSTEPS):
                queue.push(step.action.accel_mps2, step.action.steer_or_lane)
        env._queue = queue
    env._model = model


def _true_channels(env):
    return env.state.measurements() + (env.adjacent.vy,)


def run_onset_episode(seed, traffic_seed, family="nominal", t_onset=None):
    """Change dynamics only for transitions starting at or after t_onset.

    A shadow nominal plant is used only to label actual physical divergence.
    It replays the identical applied commands and exogenous tapes for up to
    five steps, so changing a model label alone cannot count as divergence.
    """
    if not ((family == "nominal" and t_onset is None)
            or (family in FAMILIES and t_onset in ONSETS)):
        raise ValueError("expected nominal or a scheduled Dev shift")
    env = Environment(Model(), seed=seed, traffic_seed=traffic_seed)
    packet, history, backup = env.observe(), (), None
    trace = []
    shadow, diverged = None, False
    while not env.done:
        action, backup = nominal_step(packet, history, backup, shield_regime="s0_fixed")
        if env.t == t_onset:
            shadow = deepcopy(env)
            _switch(env, family, trace)
        arrived = env.step(action)
        trace.append(Transition(packet, action, arrived))
        if shadow is not None:
            shadow.step(action)
            diverged = any(abs(a - b) > 1e-10 for a, b in
                           zip(_true_channels(env), _true_channels(shadow), strict=True))
            if diverged or shadow.done or arrived.t == t_onset + 5:
                shadow = None
        packet, history = arrived, (*history[-1:], action)
    truth = env.truth()
    failed = truth.contact or truth.drivable_area_violation or truth.wrong_way
    return Episode(tuple(trace), failed, diverged)


def collect(trial):
    return run_onset_episode(*trial.seeds, trial.family, trial.onset)


def ensemble_moments(values):
    """Population RMS about the mean, with wrapped offsets from circular yaw."""
    mean = values.mean(axis=0)
    yaw = values[:, 2]
    mean[2] = np.arctan2(np.sin(yaw).sum(), np.cos(yaw).sum())
    offsets = values - mean
    angles = offsets[:, 2]
    offsets[:, 2] = np.arctan2(np.sin(angles), np.cos(angles))
    return tuple(mean.tolist()), np.sqrt(np.mean(offsets ** 2, axis=0))


def _forecasts(trace, heads):
    history = ()
    for step in trace:
        packet, action = step.packet, step.action
        physics = forecast(packet, action, GRID["nominal"], history)
        mean, spread = ensemble_moments(predictions(heads, packet, action, history))
        yield step, physics, mean, spread
        history = (*history[-1:], action)


def fit_scales(episodes, heads):
    phys, ens = [], []
    for episode in episodes:
        for step, physics, mean, _ in _forecasts(episode.trace, heads):
            y = measurement(step.arrived)
            phys.append(residual(y, physics))
            ens.append(residual(y, mean))
    return fit_scale(phys), fit_scale(ens)


@dataclass(frozen=True, slots=True)
class Tick:
    scores: dict[str, float]
    disagreement: float
    error_norm: float


def score_trace(trace, heads, scale_phys, scale_ens):
    """Replay one common prefix at a time, without access to evaluator labels.

    For arrival t, commit both predictors and compute d_t at t-1. Release
    all three scores at t. Each detector crosses its own threshold separately.
    """
    audit = EpisodeAudit({PHYS: inf, SURPRISE: inf})
    ticks = []
    peak = 0.
    for step, physics, mean, spread in _forecasts(trace, heads):
        t = step.packet.t + 1
        audit.commit((PredictionCommitment(t, PHYS, physics, scale_phys),
                      PredictionCommitment(t, SURPRISE, mean, scale_ens)))
        disagreement = float(np.max(spread / scale_ens))
        peak = max(peak, disagreement)
        errors = audit.observe(step.arrived.t, measurement(step.arrived))
        ticks.append(Tick({**audit.scores, DISAGREE: peak}, disagreement,
                          float(np.linalg.norm(errors[SURPRISE]))))
    return tuple(ticks)


def calibrate(maxima):
    if len(maxima) != N_CAL:
        raise ValueError("need 199 whole-episode maxima per detector")
    return {d: conformal_threshold([row[d] for row in maxima], alpha=.05) for d in DETECTORS}


def first_alarm(scores, q):
    return next((t for t, score in enumerate(scores, 1) if score > q), None)


def classify(tau, t_onset, final_t, terminal_failure):
    # A hard event latches during a physics substep, before the final packet.
    # That packet still contributes to the whole-episode maximum.
    censored = terminal_failure and (tau is None or tau >= final_t)
    pre = tau is not None and tau <= t_onset
    hit = tau is not None and t_onset < tau <= final_t and not censored
    return dict(tau=tau, hit5=hit and tau <= t_onset + 5, hit_any=hit,
                pre_onset_fa=pre, censored=censored, lead_ticks=tau - t_onset if hit else None)


def consensus_error(ticks, t_onset, q_disagree, physical_divergence):
    """Window-local spread and neural L2 error, independent of the physics audit."""
    window = ticks[t_onset:t_onset + 5]
    spread = max((tick.disagreement for tick in window), default=None)
    norm = max((tick.error_norm for tick in window), default=None)
    consensus = len(window) == 5 and spread <= q_disagree
    error = norm is not None and norm > 4.
    return dict(window_ticks=len(window), max_disagreement=spread, max_error_norm=norm,
                consensus=consensus, neural_error=error, physical_divergence=physical_divergence,
                unanimous_neural_consensus_error=consensus and (error or physical_divergence))


def far_matched(fa_a, fa_b):
    """Compare counts out of 400 exactly, including the four-alarm boundary."""
    return (100 * max(fa_a, fa_b) <= 5 * N_NOM_EVAL
            and 100 * abs(fa_a - fa_b) <= N_NOM_EVAL)


def stratified_ci(a, b):
    """Paired percentile interval. Resample whole episodes within each family."""
    if np.shape(a) != np.shape(b) or np.shape(a) != (len(FAMILIES), PER_FAMILY):
        raise ValueError("expected four strata of 32 paired hits")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(PER_FAMILY, size=(N_DRAWS, *diff.shape))
    draws = diff[np.arange(len(FAMILIES))[:, None], indices].mean(axis=(1, 2))
    return tuple(np.quantile(draws, (.025, .975)).tolist())


def _score_split(pool, trials, heads, scales, thresholds=None):
    rows = []
    for trial, episode in zip(trials, pool.map(collect, trials), strict=True):
        ticks = score_trace(episode.trace, heads, *scales)
        row = dict(index=trial.index, family=trial.family, ticks=len(ticks),
                   terminal_failure=episode.terminal_failure, maxima=ticks[-1].scores)
        if trial.split == "h1-shift":
            onset = trial.onset
            alarms = {d: first_alarm((tick.scores[d] for tick in ticks), thresholds[d])
                      for d in DETECTORS}
            row.update(t_onset=onset, detectors={
                d: classify(tau, onset, len(ticks), episode.terminal_failure)
                for d, tau in alarms.items()
            }, consensus=consensus_error(ticks, onset, thresholds[DISAGREE],
                                         episode.physical_divergence))
        rows.append(row)
    return rows


def _lead_times(times):
    if not times:
        return None
    q1, median, q3 = np.quantile(times, (.25, .5, .75)).tolist()
    return dict(median=median, q1=q1, q3=q3, iqr=q3 - q1)


def summarize(rows):
    """Every scheduled episode contributes to each rate, including failures."""
    summary = {}
    for d in DETECTORS:
        results = [row["detectors"][d] for row in rows]
        times = [r["lead_ticks"] for r in results if r["hit_any"]]
        early = [r["lead_ticks"] for r in results if r["hit5"]]
        summary[d] = dict(
            n=len(rows), hit5=len(early), hit5_rate=len(early) / len(rows),
            hit_any=len(times), hit_any_rate=len(times) / len(rows),
            pre_onset_fa=sum(r["pre_onset_fa"] for r in results),
            censored=sum(r["censored"] for r in results),
            lead_ticks=_lead_times(times), hit5_lead_ticks=_lead_times(early))
    return summary


def _consensus_summary(rows):
    cases = [r for r in rows if r["consensus"]["unanimous_neural_consensus_error"]]
    return dict(
        n=len(cases), scheduled=len(rows),
        incomplete_windows=sum(r["consensus"]["window_ticks"] < 5 for r in rows),
        consensus=sum(r["consensus"]["consensus"] for r in rows),
        neural_error=sum(r["consensus"]["neural_error"] for r in cases),
        physical_divergence=sum(r["consensus"]["physical_divergence"] for r in cases),
        detectors=summarize(cases) if cases else None)


PAIRS = (
    ("h1_beats_disagreement", PHYS, DISAGREE),
    ("h1_beats_surprise", PHYS, SURPRISE),
    ("surprise_beats_disagreement", SURPRISE, DISAGREE),
)


def comparisons(by_family, false_alarms):
    hits = {d: [[r["detectors"][d]["hit5"] for r in by_family[f]] for f in FAMILIES]
            for d in DETECTORS}
    results = {}
    for name, a, b in PAIRS:
        lo, hi = stratified_ci(hits[a], hits[b])
        matched = far_matched(false_alarms[a], false_alarms[b])
        results[name] = dict(
            a=a, b=b, far_matched=matched, status="MATCHED" if matched else "UNMATCHED",
            far_gap=abs(false_alarms[a] - false_alarms[b]) / N_NOM_EVAL,
            hit5_difference=float(np.mean(hits[a]) - np.mean(hits[b])),
            ci95_low=lo, ci95_high=hi, superiority_claim_allowed=matched and lo > 0.)
    return results


def run_screen(workers=None, progress=print):
    start = perf_counter()
    plan = design()
    audit = verify_seeds(plan)
    workers = min(16, os.cpu_count() or 1) if workers is None else workers
    with ProcessPoolExecutor(max_workers=workers) as pool:
        progress(f"Verified seeds. Collecting {N_TRAIN} passive P0 training episodes.")
        training = [ep.trace for ep in pool.map(collect, plan["h1-train"])]
        fit_start = perf_counter()
        heads = build_ensemble(training)
        training_s = perf_counter() - fit_start
        manifest = head_manifest(heads)
        progress(f"Five heads frozen after {training_s:.2f} s. Fitting P0 scales.")
        scale_episodes = list(pool.map(collect, plan["h1-scale"]))
        scales = fit_scales(scale_episodes, heads)
        calibration = _score_split(pool, plan["h1-cal"], heads, scales)
        thresholds = calibrate([r["maxima"] for r in calibration])
        progress(f"Thresholds frozen at rank 190/{N_CAL}. Evaluating nominal FAR.")
        nominal = _score_split(pool, plan["h1-nom-eval"], heads, scales)
        false_alarms = {d: sum(r["maxima"][d] > thresholds[d] for r in nominal)
                        for d in DETECTORS}
        progress(f"Scoring {N_SHIFT} paired Dev episodes.")
        shifted = _score_split(pool, plan["h1-shift"], heads, scales, thresholds)
    if head_manifest(heads) != manifest:
        raise AssertionError("frozen ensemble changed")
    groups = {f: [r for r in shifted if r["family"] == f] for f in FAMILIES}
    pairs = comparisons(groups, false_alarms)
    return dict(
        screen="stage1b2_h1", contract="stage0_contract_v2.1", scope="simulation-only Dev",
        seed_audit=audit, workers=workers,
        protocol=dict(
            policy="nominal_step(s0_fixed) with carried backup, no takeover",
            onset_choices=ONSETS, families=FAMILIES, windows=WINDOWS,
            alignment="forecast and spread from t-1, all detectors scored on arrival t",
            disagreement="max channel population RMS about ensemble mean / scale_ens",
            yaw="circular mean and wrapped deviations",
            alarm="first strict exceedance of whole-episode calibration threshold",
            hit5="onset < first alarm <= onset+5, excluding hard failure arrival and later",
            lead_ticks="tau - onset on post-onset hits, including hits after five ticks",
            consensus_error="five local spreads <= q_disagree and (max standardized neural "
                            "L2 error > 4 or true channel differs from same-command nominal "
                            "shadow by > 1e-10)",
            bootstrap=dict(draws=N_DRAWS, seed=BOOTSTRAP_SEED, paired=True,
                           strata=FAMILIES, interval="95% percentile"),
            far_gate="both <= 20/400 alarms and absolute gap <= 4/400"),
        ensemble=dict(
            device="cpu", training_threads=1, torch_version=torch.__version__,
            numpy_version=np.__version__,
            training_s=training_s, train_transitions=sum(map(len, training)),
            scale_transitions=sum(len(ep.trace) for ep in scale_episodes),
            architecture="22-64-64-9 SiLU, bootstrap-standardized inputs and delta targets",
            epochs=EPOCHS, batch_size=BATCH_SIZE, optimizer="AdamW", lr=LEARNING_RATE,
            schedule="cosine", heads=manifest),
        scale_phys=scales[0], scale_ens=scales[1],
        calibration=dict(n=len(calibration), alpha=.05, rank=190, thresholds=thresholds,
                         episodes=calibration),
        nominal=dict(n=len(nominal), false_alarms=false_alarms,
                     far={d: n / N_NOM_EVAL for d, n in false_alarms.items()}, episodes=nominal),
        shifted=dict(n=len(shifted), overall=summarize(shifted), episodes=shifted,
                     by_family={f: summarize(rows) for f, rows in groups.items()}),
        consensus_error=dict(overall=_consensus_summary(shifted),
                             by_family={f: _consensus_summary(rows) for f, rows in groups.items()}),
        comparisons=pairs, verdict={k: v["superiority_claim_allowed"] for k, v in pairs.items()},
        runtime_s=perf_counter() - start)
