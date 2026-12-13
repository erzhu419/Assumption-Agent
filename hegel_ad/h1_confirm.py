"""Stage 1C passive bicycle2d confirmation, preregistration Section 2.

The manifest and rebuild use only seed metadata and nominal R4 traces. Only
the released evaluator can construct a sealed model. Detectors receive the
common applied-action trace, with no access to the assignment or truth.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from inspect import getsource
from itertools import combinations
import json
from math import inf, isfinite
from pathlib import Path
import platform
from random import Random
import re
from time import perf_counter

import numpy as np
import scipy
from scipy.stats import beta
import torch

from . import bicycle2d, detection, h1_screen, neural_heads, shield
from .baselines import nominal_step
from .contracts import PredictionCommitment
from .hegel_symbolic import GRID, Transition, forecast, measurement
from .seeding import derive_seed, episode_seeds


P, S, D_STAR, D = DETECTORS = (
    h1_screen.PHYS, h1_screen.SURPRISE, "Neural-Disagreement-Star", h1_screen.DISAGREE,
)
PRIMARY = (P, S, D_STAR)
FAMILIES = ("ellipse_aniso", "lon_priority")
ONSETS = (6, 8, 10, 12)
CAL, NOMINAL, SHIFT = "h1c-cal", "h1c-nom-eval", "h1c-shift"
N_CAL, N_NOM_EVAL, PER_FAMILY = 15_999, 16_000, 512
RANK, NI_MARGIN = 15_520, -.03
CHANNELS = ("x", "y", "psi", "vx", "vy", "r", "delta", "a", "adjacent_vy")

# Exact state_dict hashes from the untouched stage1b2_h1_screen.json.
# Section 2.2 as published transcribed hex digit 45 of head 4 as d instead
# of e. Never accept that alternate digest or silently release on a mismatch.
R4_LEDGER_SHA256 = "f1aac3082c4aa9a9d22b7d09f2eea617832f17ce74b17133959637c9a89cd8db"
WEIGHT_SHA256 = (
    "3e2a911839ae6c9c2dd55637ec90f76fc2db71dd740c770498605f148d7ad7dc",
    "86ff3e33aa50dd4347fdb12ba968634b1af90dc3821639a8080d3f0812d3f85c",
    "5904c281cc40d14fd51d7c1dad9dbe87a717d9009d7ee916c29d211c1d49800b",
    "eb08ac1d7a5320739ae7d636522555bd8108f44edb8954d803dbdefad8ba96fc",
    "13dd491c3d5b1cccf2b186070d5fad2d2e25236cd487e6872e0b76659cf50f99",
)
PUBLISHED_SHA256 = (
    *WEIGHT_SHA256[:4],
    "13dd491c3d5b1cccf2b186070d5fad2d2e25236cd487d6872e0b76659cf50f99",
)
SCALE_PHYS = (
    0.025247674583786548, 0.01671509821269812, 0.0008159322612622207,
    0.03219772369062656, 0.011902469501948296, 0.0019941015319948087,
    0.000590922028456422, 0.0240660883630843, 0.02613880229878394,
)
SCALE_ENS = (
    0.026903025300556084, 0.016699908527249382, 0.0008628887702071098,
    0.03228633152301423, 0.012271620534848135, 0.0026515258781393343,
    0.0008343987898058126, 0.030617793646429532, 0.04912213015529653,
)

# Pin unchanged R4 dependencies and the actual S0 policy. The shared
# baselines and detection modules also host separate Round 5 changes.
R4_SOURCES = {
    "bicycle2d": "354eebc39834860c0483adb292ad35642859f5da43ead4ec677136c8bbead023",
    "contracts": "754d6e6adb8dd07782934239f833ff92cedf82987f14fa5e47a4839c484cf94a",
    "h1_screen": "c79c5e8ce4bad4fd5b9f0c387cb6e1f5a0a1f655ef6216c8e8daa346b15cd5e6",
    "hegel_symbolic": "aeb60af50f31319b89442cd6d7742ed6a9681fe7e26cd413e04292362ec53371",
    "neural_heads": "e0c1b155448382a4fa9c0c5123effd835b59a6fbfa7bc7298d5a302bcf9e0189",
    "seeding": "a2c0057ddc17691598d4b5901f06ab92aa3d90a647e109ab2bf7b4524cfcdda2",
    "shield": "c321c72a03d099e3f6e94a1e0557cd2786cb2d80f46a35ed72ac31fb396fd9a9",
}
POLICY_SHA256 = "2e2bc25a77278543bcdc86e52e662101c9947b647a7a06292fa6d68ddff91363"


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def verify_environment():
    root = Path(__file__).resolve().parents[1]
    modules = (*R4_SOURCES, "baselines", "detection", "inheritance", "h1_confirm")
    paths = [f"hegel_ad/{name}.py" for name in modules]
    paths.append("scripts/hegel_ad/run_stage1c_h1_confirm.py")
    hashes = {p: sha256((root / p).read_bytes()).hexdigest() for p in paths}
    for name, expected in R4_SOURCES.items():
        if hashes[f"hegel_ad/{name}.py"] != expected:
            raise RuntimeError(f"R4 source hash mismatch for {name}")
    policy_hash = sha256(getsource(nominal_step).encode()).hexdigest()
    if (policy_hash != POLICY_SHA256 or bicycle2d.HORIZON != 30
            or bicycle2d.CONTROL_DT != .20 or len(bicycle2d.MODES) != 7
            or bicycle2d.SEALED_CONFIRMATION_FAMILIES != set(FAMILIES)
            or detection.WINDOWS != (1, 4, 16)
            or (neural_heads.N_HEADS, neural_heads.N_TRAIN, neural_heads.N_SCALE) != (5, 120, 32)):
        raise RuntimeError("Stage 1C frozen environment or policy mismatch")
    return dict(backend="bicycle2d", horizon=30, control_dt=.20, actions=bicycle2d.MODES,
                policy="nominal_step", shield_regime="s0_fixed", carried_backup=True,
                detector_takeover=False, nominal_step_sha256=policy_hash, code_sha256=hashes,
                source_manifest_sha256=_digest(hashes), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__)


def preregistration_audit():
    path = (Path(__file__).resolve().parents[1] / "docs/hegel_autopilot_v2"
            / "06_r4_erratum_and_r5_r6_preregistration.md")
    doc = path.read_text(encoding="utf-8")
    section = doc.split("### 2.2 ", 1)[-1].split("### 2.3 ", 1)[0]
    pins = re.findall(r"`head (\d+)`:\s*`([0-9a-f]{64})`", section)
    declared = tuple(value for _, value in pins)
    if ([idx for idx, _ in pins] != list("01234")
            or declared not in (WEIGHT_SHA256, PUBLISHED_SHA256)):
        raise RuntimeError("unexpected Section 2.2 weight hash mismatch")
    for name, vector in (("scale_phys", SCALE_PHYS), ("scale_ens", SCALE_ENS)):
        match = re.search(rf"`{name}`:\s*`(\[.*?\])`", section)
        if not match or json.loads(match[1]) != list(vector):
            raise RuntimeError(f"unexpected Section 2.2 {name} mismatch")
    return dict(section="2.2", declared_sha256=dict(pins), r4_ledger_sha256=R4_LEDGER_SHA256,
                matches=sum(a == b for a, b in zip(declared, WEIGHT_SHA256, strict=True)),
                pins_match=declared == WEIGHT_SHA256, document_sha256=sha256(doc.encode()).hexdigest())


@dataclass(frozen=True, slots=True)
class Trial:
    split: str
    family: str
    index: int

    @property
    def seeds(self):
        return episode_seeds(self.split, self.family, self.index)

    @property
    def onset_seed(self):
        if self.split == SHIFT:
            return derive_seed("h1c-shift-onset", self.family, self.index, "clock", "onset")
        return None

    @property
    def onset(self):
        return Random(self.onset_seed).choice(ONSETS) if self.split == SHIFT else None


def design():
    return {
        CAL: tuple(Trial(CAL, "nominal", i) for i in range(N_CAL)),
        NOMINAL: tuple(Trial(NOMINAL, "nominal", i) for i in range(N_NOM_EVAL)),
        SHIFT: tuple(Trial(SHIFT, f, i) for f in FAMILIES for i in range(PER_FAMILY)),
    }


def verify_stage1c_seeds():
    """Hash ordered compact JSON rows, including a null for unscheduled clocks."""
    dev = h1_screen.design()
    h1_screen.verify_seeds(dev)
    dev_channels = [s for trials in dev.values() for t in trials for s in t.seeds]
    dev_clocks = [derive_seed("h1-shift-onset", t.family, t.index, "clock", "onset")
                  for t in dev["h1-shift"]]
    dev_seeds = set(dev_channels + dev_clocks)
    plan = design()
    counts = {split: len(trials) for split, trials in plan.items()}
    rows = [(t.split, t.family, t.index, *t.seeds, t.onset_seed)
            for trials in plan.values() for t in trials]
    seeds = {s for row in rows for s in row[3:] if s is not None}
    if (counts != {CAL: 15_999, NOMINAL: 16_000, SHIFT: 1024}
            or len(seeds) != 67_070 or len(dev_seeds) != 1886
            or not dev_seeds.isdisjoint(seeds) or not plan.keys().isdisjoint(dev)):
        raise RuntimeError("incomplete or overlapping Stage 1C / Dev seed manifest")
    return dict(episodes_by_split=counts, unique_episodes=len(rows), unique_seeds=len(seeds),
                unique_channel_seeds=2 * len(rows), onset_seeds=counts[SHIFT],
                dev_channel_seeds=len(dev_channels), dev_onset_seeds=len(dev_clocks),
                collisions=0, dev_overlap=0, manifest_sha256=_digest(rows),
                manifest_columns=("split", "family", "index", "sensor", "traffic", "onset_seed"),
                split_order=tuple(plan), family_order=FAMILIES)


def _check_heads(heads):
    manifest = neural_heads.head_manifest(heads)
    if tuple(row["sha256"] for row in manifest) != WEIGHT_SHA256:
        raise RuntimeError("R4 weight SHA-256 mismatch")
    return manifest


def _check_scales(scale_phys, scale_ens):
    for name, actual, expected in (("scale_phys", scale_phys, SCALE_PHYS),
                                   ("scale_ens", scale_ens, SCALE_ENS)):
        if len(actual) != 9 or not np.allclose(actual, expected, rtol=0., atol=1e-12):
            raise RuntimeError(f"R4 {name} mismatch")


def rebuild(workers):
    """Only the original ordered R4 nominal train and scale splits enter fitting."""
    start = perf_counter()
    dev = h1_screen.design()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = [e.trace for e in pool.map(h1_screen.collect, dev["h1-train"])]
        fit_start = perf_counter()
        heads = neural_heads.build_ensemble(train, device="cpu")
        training_s = perf_counter() - fit_start
        manifest = _check_heads(heads)
        scale = list(pool.map(h1_screen.collect, dev["h1-scale"]))
    fit_start = perf_counter()
    scales = h1_screen.fit_scales(scale, heads)
    _check_scales(*scales)
    scale_s = perf_counter() - fit_start
    counts = [sum(p.numel() for p in head.parameters()) for head in heads]
    info = dict(
        device="cpu", threads=1, heads=manifest, weight_hashes_matched=len(manifest),
        scale_phys=scales[0], scale_ens=scales[1], scale_atol=1e-12,
        train_episodes=len(train), train_transitions=sum(map(len, train)),
        scale_episodes=len(scale), scale_transitions=sum(len(e.trace) for e in scale),
        calibration_episodes_planned=N_CAL,
        parameters=dict(per_head=counts, neural_total=sum(counts), scale_phys=9, scale_ens=9,
                        thresholds_planned=4, total_after_calibration=sum(counts) + 22),
        training_s=training_s, fit_scales_s=scale_s, rebuild_s=perf_counter() - start)
    return heads, info


def _batched_head(head, x):
    # Plain [T, in] @ W.T uses GEMM and changes the R4 float32 reductions.
    # A batch of [1, in] products keeps the exact one-row reduction order.
    z = head.normalize(x)
    for layer in head.net:
        if isinstance(layer, torch.nn.Linear):
            weights = layer.weight.T.expand(len(x), -1, -1)
            z = torch.baddbmm(layer.bias, z[:, None, :], weights).squeeze(1)
        else:
            z = layer(z)
    return z * head.y_std + head.y_mean


@torch.inference_mode()
def batched_predictions(trace, heads):
    """One forward per head, shape [decisions, heads, channels]. No arrivals."""
    history = ()
    inputs, base = [], []
    for step in trace:
        inputs.append(neural_heads.features(step.packet, step.action, history))
        base.append(measurement(step.packet))
        history = (*history[-1:], step.action)
    x = torch.tensor(inputs, dtype=torch.float64)
    deltas = torch.stack([_batched_head(head, x) for head in heads], dim=1)
    return deltas.numpy() + np.asarray(base)[:, None, :]


def ensemble_moments(values):
    """Circular yaw and wrapped, unstandardized deviations at each decision."""
    if values.ndim != 3 or values.shape[1:] != (5, 9) or not np.isfinite(values).all():
        raise ValueError("expected finite [T, 5, 9] forecasts")
    mean = values.mean(axis=1)
    yaw = values[:, :, 2]
    mean[:, 2] = np.arctan2(np.sin(yaw).sum(axis=1), np.cos(yaw).sum(axis=1))
    offsets = values - mean[:, None, :]
    angles = offsets[:, :, 2]
    offsets[:, :, 2] = np.arctan2(np.sin(angles), np.cos(angles))
    return mean, offsets


def disagreement_star(offsets, scale_ens):
    """Decision-local D★. Sum each head over a complete window before squaring."""
    b = offsets / scale_ens
    scores = np.zeros(len(b))
    for w in detection.WINDOWS:
        if w <= len(b):
            windows = np.lib.stride_tricks.sliding_window_view(b, w, axis=0)
            sums = windows.sum(axis=-1)
            rms = np.sqrt((sums ** 2).sum(axis=1) / (5 * w))
            scores[w - 1:] = np.maximum(scores[w - 1:], rms.max(axis=1))
    return scores


@dataclass(frozen=True, slots=True)
class Tick:
    decision_t: int
    arrival_t: int
    raw_scores: dict[str, float]
    scores: dict[str, float]


def score_trace(trace, heads, scale_phys=SCALE_PHYS, scale_ens=SCALE_ENS, *, include_raw=True):
    """Independent batched replay for numerical parity checks only."""
    means, offsets = ensemble_moments(batched_predictions(trace, heads))
    star = disagreement_star(offsets, scale_ens)
    one_step = (np.sqrt(np.mean(offsets ** 2, axis=1)) / scale_ens).max(axis=1)
    audit = detection.EpisodeAudit({P: inf, S: inf})
    history, ticks = (), []
    peak_star = peak_d = 0.
    for t, step in enumerate(trace):
        if step.packet.t != t:
            raise ValueError("expected an ordered episode starting at decision 0")
        physics = forecast(step.packet, step.action, GRID["nominal"], history)
        audit.commit((PredictionCommitment(t + 1, P, physics, scale_phys),
                      PredictionCommitment(t + 1, S, tuple(means[t].tolist()), scale_ens)))
        peak_star = max(peak_star, float(star[t]))
        audit.observe(step.arrived.t, measurement(step.arrived))
        peak_d = max(peak_d, float(one_step[t]))
        # EpisodeAudit exposes the running peak. Also retain the local statistic
        # for replay of first crossings and independent readback.
        raw = {}
        if include_raw:
            raw = {d: max(v.score for v in detection._ending_at(audit.errors[d], t + 1))
                   for d in (P, S)}
            raw.update({D_STAR: float(star[t]), D: float(one_step[t])})
        ticks.append(Tick(t, t + 1, raw, {**audit.scores, D_STAR: peak_star, D: peak_d}))
        history = (*history[-1:], step.action)
    return tuple(ticks)


class OnlineMonitor:
    """One passive monitor per plant, with separate decision and arrival clocks."""

    def __init__(self, heads, *, thresholds=None, include_raw=True):
        self.heads = heads
        self.thresholds = thresholds
        self.include_raw = include_raw
        self.audit = detection.EpisodeAudit({P: inf, S: inf})
        self.standardized = np.empty((bicycle2d.HORIZON, 5, 9))
        self.decision_t, self.arrival_t = [], []
        self.raw_scores = {d: [] for d in DETECTORS}
        self.maxima = dict.fromkeys(DETECTORS, 0.)
        self.first_alarm_t = dict.fromkeys(DETECTORS)
        self.inference_s = 0.

    def _issue(self, detector, t, score):
        if self.include_raw or detector == D_STAR:
            self.raw_scores[detector].append(score)
        self.maxima[detector] = max(self.maxima[detector], score)
        if (self.thresholds is not None and self.first_alarm_t[detector] is None
                and score > self.thresholds[detector]):
            self.first_alarm_t[detector] = t

    def decide(self, packet, action, history):
        """Seal both arrival forecasts and issue D★ before the plant advances."""
        start = perf_counter()
        t = packet.t
        values = neural_heads.predictions(self.heads, packet, action, history)
        means, offsets = ensemble_moments(values[None, :, :])
        physics = forecast(packet, action, GRID["nominal"], history)
        self.audit.commit((PredictionCommitment(t + 1, P, physics, SCALE_PHYS),
                           PredictionCommitment(t + 1, S, tuple(means[0].tolist()), SCALE_ENS)))
        self.standardized[t] = offsets[0] / SCALE_ENS
        # Only complete windows ending at this decision can contribute.
        peak_sq = 0.
        for w in detection.WINDOWS:
            if w <= t + 1:
                sums = self.standardized[t + 1 - w:t + 1].sum(axis=0)
                peak_sq = max(peak_sq, (sums ** 2).sum(axis=0).max() / (5 * w))
        self.decision_t.append(t)
        self._issue(D_STAR, t, float(np.sqrt(peak_sq)))
        self._pending_d = float((np.sqrt(np.mean(offsets[0] ** 2, axis=0)) / SCALE_ENS).max())
        self.inference_s += perf_counter() - start

    def observe(self, arrived):
        start = perf_counter()
        t = arrived.t
        self.audit.observe(t, measurement(arrived))
        self.arrival_t.append(t)
        for d in (P, S):
            # Running peaks suffice for calibration and nominal first crossings.
            score = (max(v.score for v in detection._ending_at(self.audit.errors[d], t))
                     if self.include_raw else self.audit.scores[d])
            self._issue(d, t, score)
        self._issue(D, t, self._pending_d)
        self.inference_s += perf_counter() - start


def calibrate(maxima):
    if len(maxima) != N_CAL:
        raise ValueError("need 15,999 whole-episode maxima per detector")
    result = {}
    for d in DETECTORS:
        values = sorted(row[d] for row in maxima)
        if not all(isfinite(v) and v >= 0 for v in values):
            raise ValueError("invalid calibration maximum")
        result[d] = values[RANK - 1]
    return result


def far_gate(counts):
    primary = [counts[d] for d in PRIMARY]
    return 0 <= min(primary) and max(primary) <= 800 and max(primary) - min(primary) <= 160


def cp_lower(k, n, alpha):
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("invalid binomial count or tail probability")
    return 0. if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k, n, alpha):
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("invalid binomial count or tail probability")
    return 1. if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def stratified_cp_lcb(strata):
    """Equal-family lower bound for (A-only, B-only, assigned) triples."""
    strata = tuple(strata)
    if not strata or any(w + l > n for w, l, n in strata):
        raise ValueError("expected disjoint paired discordances in each stratum")
    alpha_s = .05 / (2 * len(strata))
    return sum(cp_lower(w, n, alpha_s) - cp_upper(l, n, alpha_s)
               for w, l, n in strata) / len(strata)


def _primary_passed(false_alarms, l_p_star, l_s_star):
    return far_gate(false_alarms) and l_p_star > 0 and l_s_star > 0


def decision_flags(false_alarms, l_p_star, l_s_star, l_p_s):
    matched = far_gate(false_alarms)
    primary = _primary_passed(false_alarms, l_p_star, l_s_star)
    return dict(far_gate_passed=matched, h1c_primary_passed=primary,
                h1c_ni_tested=primary, h1c_ni_passed=primary and l_p_s > NI_MARGIN)


def _failures(env):
    truth = env.truth()
    return dict(contact=truth.contact, drivable_area_violation=truth.drivable_area_violation,
                wrong_way=truth.wrong_way)


def paired_episode(seeds, onset, model, *, monitor=None):
    """Independently run the nominal prefix, then replay the exact commands.

    Only the tire law changes. Both plants keep their original transport queues
    and exogenous tapes. Compare every paired arrival, even after divergence.
    """
    if model.confirmation or model.coupling in FAMILIES:
        _require_release(_WORKER_RELEASE)
        if monitor is None:
            raise RuntimeError("confirmation requires online scoring")
    if model.delay != bicycle2d.Model().delay or onset not in ONSETS:
        raise ValueError("expected a scheduled shift with unchanged transport")
    seed, traffic = seeds
    env = bicycle2d.Environment(seed=seed, traffic_seed=traffic)
    shadow = bicycle2d.Environment(seed=seed, traffic_seed=traffic)
    packet, reference = env.observe(), shadow.observe()
    backup = shadow_backup = None
    history = ()
    trace, prefix, nominal_prefix, differences = [], [], [], []
    while not env.done:
        action, backup = nominal_step(packet, history, backup, shield_regime="s0_fixed")
        if env.t <= onset:
            command, shadow_backup = nominal_step(reference, history, shadow_backup,
                                                  shield_regime="s0_fixed")
            if (packet, action) != (reference, command):
                raise RuntimeError(f"nominal prefix mismatch at decision {env.t}")
            prefix.append((asdict(packet), asdict(action)))
            nominal_prefix.append((asdict(reference), asdict(command)))
        if monitor is not None:
            monitor.decide(packet, action, history)
        if env.t == onset:
            env._model = model  # a_o and its forecasts are already frozen
        arrived = env.step(action)
        if monitor is not None:
            monitor.observe(arrived)
        trace.append(Transition(packet, action, arrived))
        if not shadow.done:
            reference = shadow.step(action)
            if env.t <= onset and (arrived != reference or env.done != shadow.done):
                raise RuntimeError(f"nominal prefix mismatch at arrival {env.t}")
            if env.t > onset:
                differences.append(tuple(abs(a - b) for a, b in zip(
                    h1_screen._true_channels(env), h1_screen._true_channels(shadow), strict=True)))
        packet, history = arrived, (*history[-1:], action)
    failures, reference_failures = _failures(env), _failures(shadow)
    pre_terminal = env.t <= onset
    if pre_terminal:
        # The last arrival has no following decision to bind it into the prefix.
        if (not shadow.done or shadow.t != env.t or not any(failures.values())
                or failures != reference_failures):
            raise RuntimeError("nominal prefix mismatch at terminal failure")
        prefix.append((asdict(packet), None))
        nominal_prefix.append((asdict(reference), None))
    observed_hash, reference_hash = _digest(prefix), _digest(nominal_prefix)
    if len(prefix) != min(env.t, onset) + 1 or observed_hash != reference_hash:
        raise RuntimeError("could not verify the complete visible prefix")
    channel_max = tuple(map(max, zip(*differences))) if differences else (0.,) * len(CHANNELS)
    excursion = max(channel_max)
    first5 = max(map(max, differences[:5]), default=0.)
    evidence = dict(
        prefix_matched=True, prefix_sha256=observed_hash, nominal_prefix_sha256=reference_hash,
        pre_onset_terminal=pre_terminal, exposed_to_onset=not pre_terminal,
        onset_action=prefix[-1][1], failures=failures, paired_arrivals=len(differences),
        shadow_final_t=shadow.t, shadow_terminal_failure=any(reference_failures.values()),
        shadow_abs_diff=differences, max_abs_diff_by_channel=channel_max,
        max_abs_diff=excursion, physical_excitation=excursion > 1e-10,
        max_abs_diff_first5=first5, physical_excitation_first5=first5 > 1e-10)
    return tuple(trace), any(failures.values()), evidence


def classify(tau, onset, final_t, terminal_failure):
    """First crossing only. A failure latches before the last arrival."""
    censored = terminal_failure and (final_t <= onset or tau is None or tau >= final_t)
    hit_any = tau is not None and onset < tau <= final_t and not censored
    hit = hit_any and tau <= onset + 5
    return dict(tau=tau, hit5=hit, hit_any=hit_any, censored=censored,
                pre_onset_fa=tau is not None and tau <= onset,
                detection_delay=tau - onset if hit else None,
                restricted_detection_delay=tau - onset if hit else 6)


def record_shift(row, thresholds):
    """Classify directly from the exported clocks and local score arrays."""
    raw, onset = row["raw_scores"], row["t_onset"]
    results = {}
    for d in DETECTORS:
        clock = row["decision_t"] if d == D_STAR else row["arrival_t"]
        tau = next((t for t, v in zip(clock, raw[d], strict=True) if v > thresholds[d]), None)
        if "first_alarm_t" in row and tau != row["first_alarm_t"][d]:
            raise RuntimeError(f"online and replayed first alarm differ for {d}")
        results[d] = classify(tau, onset, row["ticks"], row["terminal_failure"])
    before = max(raw[D_STAR][:onset + 1], default=0.)
    row.update(detectors=results, pre_onset_max_d_star=before,
               pre_onset_low_spread=before <= thresholds[D_STAR])


def _require_release(release_confirmation):
    if release_confirmation is not True:
        raise PermissionError("sealed confirmation requires explicit --release-confirmation")


def _check_release_pins(preregistration):
    if not preregistration["pins_match"]:
        raise RuntimeError("release blocked: Section 2.2 and the frozen R4 hashes disagree")


_WORKER_HEADS = None
_WORKER_RELEASE = False


def _init_worker(states, release_confirmation=False):
    """Load the frozen CPU state_dicts once, including all float64 standardizers."""
    global _WORKER_HEADS, _WORKER_RELEASE
    torch.set_num_threads(1)
    if release_confirmation:
        _check_release_pins(preregistration_audit())
    heads = []
    for state in states:
        head = neural_heads.DeltaHead(torch.zeros(1, 22, dtype=torch.float64),
                                      torch.zeros(1, 9, dtype=torch.float64))
        head.load_state_dict(state)
        heads.append(head.eval().requires_grad_(False))
    _check_heads(heads)
    _WORKER_HEADS, _WORKER_RELEASE = tuple(heads), release_confirmation


def _score_trial(trial, *, thresholds=None):
    """Collect and score in the same worker. Only compact ledger rows leave it."""
    start = perf_counter()
    seeds = trial.seeds
    monitor = OnlineMonitor(_WORKER_HEADS, thresholds=thresholds, include_raw=trial.split == SHIFT)
    if trial.split == SHIFT:
        _require_release(_WORKER_RELEASE)
        if thresholds is None:
            raise ValueError("shift evaluation requires calibrated thresholds")
        if trial.family not in FAMILIES or not 0 <= trial.index < PER_FAMILY:
            raise ValueError("unregistered confirmation assignment")
        onset = trial.onset
        model = bicycle2d.Model(mu=.32, delay=.05, coupling=trial.family, confirmation=True)
        _, failed, evidence = paired_episode(seeds, onset, model, monitor=monitor)
    elif trial.family == "nominal":
        if trial.split == NOMINAL and thresholds is None:
            raise ValueError("nominal evaluation requires calibrated thresholds")
        env = bicycle2d.Environment(seed=seeds[0], traffic_seed=seeds[1])
        packet, history, backup = env.observe(), (), None
        while not env.done:
            action, backup = nominal_step(packet, history, backup, shield_regime="s0_fixed")
            monitor.decide(packet, action, history)
            packet = env.step(action)
            monitor.observe(packet)
            history = (*history[-1:], action)
        failed = any(_failures(env).values())
    else:
        raise ValueError("unregistered nominal assignment")
    # Preserve cache reuse through the matched prefix, then release the
    # previous episode's packets before collecting independent tapes.
    shield.certify.cache_clear()
    shield.score_grid.cache_clear()
    ticks = monitor.audit.t
    row = dict(index=trial.index, family=trial.family, seeds=seeds, ticks=ticks,
               terminal_failure=failed, maxima=monitor.maxima,
               collection_s=perf_counter() - start - monitor.inference_s,
               inference_s=monitor.inference_s)
    if trial.split == SHIFT:
        row.update(evidence, onset_seed=trial.onset_seed, t_onset=onset,
                   decision_t=monitor.decision_t, arrival_t=monitor.arrival_t,
                   first_alarm_t=monitor.first_alarm_t, raw_scores=monitor.raw_scores,
                   scores={d: np.maximum.accumulate(v).tolist()
                           for d, v in monitor.raw_scores.items()})
    elif thresholds is not None:
        row["detectors"] = {d: dict(false_alarm=t is not None, tau=t)
                            for d, t in monitor.first_alarm_t.items()}
    return row


def _paired_counts(a, b):
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    return dict(w=wins, l=losses, n=len(a), difference=(wins - losses) / len(a))


def nominal_summary(rows, thresholds):
    if len(rows) != N_NOM_EVAL:
        raise ValueError("incomplete nominal evaluation")
    alarms = {d: [r["maxima"][d] > thresholds[d] for r in rows] for d in DETECTORS}
    counts = {d: sum(values) for d, values in alarms.items()}
    stats = {d: dict(count=k, far=k / len(rows),
                     ci95=(cp_lower(k, len(rows), .025), cp_upper(k, len(rows), .025)))
             for d, k in counts.items()}
    paired = []
    for a, b in combinations(DETECTORS, 2):
        pair = _paired_counts(alarms[a], alarms[b])
        # One nominal stratum. Split .05 across two tails for each of the
        # two discordant probabilities, then subtract opposite endpoints.
        w, l, n = pair["w"], pair["l"], pair["n"]
        ci = (cp_lower(w, n, .0125) - cp_upper(l, n, .0125),
              cp_upper(w, n, .0125) - cp_lower(l, n, .0125))
        paired.append(dict(a=a, b=b, **pair, ci95=ci))
    return dict(n=len(rows), false_alarms=counts, primary={d: stats[d] for d in PRIMARY},
                sensitivity={D: stats[D]}, paired_far_differences=paired,
                ci95_method="two-sided Clopper-Pearson",
                paired_ci95_method="Clopper-Pearson discordance bounds, 0.0125 per tail",
                far_gate_passed=far_gate(counts))


def summarize(rows):
    results = {}
    for d in DETECTORS:
        alarms = [r["detectors"][d] for r in rows]
        delays = [a["detection_delay"] for a in alarms if a["hit5"]]
        restricted = [a["restricted_detection_delay"] for a in alarms]
        results[d] = dict(
            hit5=len(delays), hit5_rate=len(delays) / len(rows) if rows else None,
            pre_onset_fa=sum(a["pre_onset_fa"] for a in alarms),
            censored=sum(a["censored"] for a in alarms),
            no_alarm=sum(a["tau"] is None for a in alarms),
            mean_detection_delay=sum(delays) / len(delays) if delays else None,
            mean_restricted_detection_delay=sum(restricted) / len(rows) if rows else None)
    return dict(n=len(rows), detectors=results,
                terminal_failures=sum(r["terminal_failure"] for r in rows),
                pre_onset_terminal=sum(r["pre_onset_terminal"] for r in rows),
                exposed_to_onset=sum(r["exposed_to_onset"] for r in rows),
                matched_prefixes=sum(r["prefix_matched"] for r in rows),
                physical_excitation=sum(r["physical_excitation"] for r in rows),
                max_abs_diff=max((r["max_abs_diff"] for r in rows), default=None))


def _contrast(groups, a, b, *, bound):
    by_family = {}
    for family, rows in groups.items():
        hits_a = [r["detectors"][a]["hit5"] for r in rows]
        hits_b = [r["detectors"][b]["hit5"] for r in rows]
        by_family[family] = _paired_counts(hits_a, hits_b)
    deltas = [v["difference"] for v in by_family.values()]
    triples = [(v["w"], v["l"], v["n"]) for v in by_family.values()]
    return dict(a=a, b=b, by_family=by_family, hit5_difference=sum(deltas) / len(deltas),
                heterogeneity_gap=max(deltas) - min(deltas),
                lcb=stratified_cp_lcb(triples) if bound else None)


def shifted_summary(rows, false_alarms):
    groups = {f: [r for r in rows if r["family"] == f] for f in FAMILIES}
    if (len(rows) != PER_FAMILY * len(groups)
            or any(sorted(r["index"] for r in g) != list(range(PER_FAMILY))
                   for g in groups.values())
            or not all(r["prefix_matched"] for r in rows)):
        raise RuntimeError("incomplete assignment or unmatched nominal prefix")
    p_star = _contrast(groups, P, D_STAR, bound=True)
    s_star = _contrast(groups, S, D_STAR, bound=True)
    ni_tested = _primary_passed(false_alarms, p_star["lcb"], s_star["lcb"])
    p_s = _contrast(groups, P, S, bound=ni_tested)
    verdict = decision_flags(false_alarms, p_star["lcb"], s_star["lcb"], p_s["lcb"])
    by_family = {f: summarize(group) for f, group in groups.items()}
    rates = {d: [s["detectors"][d]["hit5_rate"] for s in by_family.values()] for d in DETECTORS}
    low = [r for r in rows if r["pre_onset_low_spread"]]
    return dict(
        overall=summarize(rows), by_family=by_family,
        hit5_heterogeneity_gap={d: max(v) - min(v) for d, v in rates.items()},
        pre_onset_low_spread=dict(overall=summarize(low), by_family={
            f: summarize([r for r in low if r["family"] == f]) for f in FAMILIES}),
        comparisons=dict(P_minus_D_star=p_star, S_minus_D_star=s_star, P_minus_S=p_s),
        sensitivity=[_contrast(groups, d, D, bound=False) for d in PRIMARY],
        verdict=verdict)


def _score_split(pool, trials, *, thresholds=None):
    start = perf_counter()
    rows = list(pool.map(partial(_score_trial, thresholds=thresholds), trials, chunksize=2))
    timing = dict(wall_s=perf_counter() - start,
                  collection_worker_s=sum(r["collection_s"] for r in rows),
                  inference_worker_s=sum(r["inference_s"] for r in rows))
    timing["mean_episode_inference_wall_s"] = timing["inference_worker_s"] / len(rows)
    return rows, timing


def _prepare(workers, *, release_confirmation=False):
    start = perf_counter()
    preregistration = preregistration_audit()
    if release_confirmation:
        _check_release_pins(preregistration)
    environment = verify_environment()
    audit = verify_stage1c_seeds()
    heads, ensemble = rebuild(workers)
    ledger = dict(
        stage="1C", contract="stage0_contract_v2.2", workers=workers, environment=environment,
        preregistration=preregistration, seed_audit=audit, ensemble=ensemble,
        setup_s=perf_counter() - start,
        protocol=dict(primary=PRIMARY, sensitivity=D, channels=CHANNELS,
                      windows=detection.WINDOWS, decision_clock=(D_STAR,), arrival_clock=(P, S, D),
                      alarms="first strict exceedance", onset_choices=ONSETS,
                      hit5="onset < tau <= onset + 5 and before terminal failure arrival",
                      restricted_miss_ticks=6, excitation_tolerance=1e-10,
                      calibration_rank=RANK, far_target=.03, far_cap=800, far_range=160,
                      per_family=PER_FAMILY, alpha_s=.0125, ni_margin=NI_MARGIN))
    return ledger, heads


def dry_run_manifest(workers=24):
    ledger, _ = _prepare(workers)
    return dict(ledger, mode="dry-run-manifest", confirmation_episodes_executed=0)


def run_confirmation(workers=24, *, release_confirmation=False):
    """Run the entire fixed design. No subset, retries, or adaptive stopping."""
    _require_release(release_confirmation)
    ledger, heads = _prepare(workers, release_confirmation=release_confirmation)
    plan = design()
    states = tuple(head.state_dict() for head in heads)
    timings = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(states, release_confirmation)) as pool:
        cal, timings[CAL] = _score_split(pool, plan[CAL])
        thresholds = calibrate([r["maxima"] for r in cal])
        nominal, timings[NOMINAL] = _score_split(pool, plan[NOMINAL], thresholds=thresholds)
        shifted, timings[SHIFT] = _score_split(pool, plan[SHIFT], thresholds=thresholds)
    _check_heads(heads)
    for row in shifted:
        record_shift(row, thresholds)
    far = nominal_summary(nominal, thresholds)
    shift = shifted_summary(shifted, far["false_alarms"])
    ledger.update(
        mode="release-confirmation",
        confirmation_episodes_executed=len(cal) + len(nominal) + len(shifted),
        calibration=dict(n=len(cal), transitions=sum(r["ticks"] for r in cal),
                         rank=RANK, thresholds=thresholds, fitted_parameters=len(thresholds)),
        nominal=far, verdict=shift.pop("verdict"), shifted=shift,
        timings_by_split=timings,
        collection_and_inference_wall_s=sum(t["wall_s"] for t in timings.values()),
        per_episode={CAL: cal, NOMINAL: nominal, SHIFT: shifted})
    return ledger
