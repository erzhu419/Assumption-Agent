"""Stage 2 passive Cologne8 experiment. Only the evaluator owns SUMO and the clock.

The dry manifest enumerates keys without starting a simulator. Registered
collection, including individual worker jobs, requires explicit release.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from inspect import getsource
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
import re
from time import perf_counter

import libsumo as sumo
import numpy as np
from scipy.special import betaincinv
import torch
from torch import nn

from .baselines import nominal_step
from .contracts import CommandReceipt, validate_observation_packet
from .detection import WINDOWS, fit_scale, residual
from .h1_screen import ONSETS, design as dev_design
from .neural_heads import BATCH_SIZE, EPOCHS, LEARNING_RATE, N_HEADS
from .seeding import derive_seed, episode_seeds
from .sumo_adapter import (
    DEFAULT_CFG, DEFAULT_ROUTE, DT, EGO, EGO_LENGTH, _ego_events, _observe,
    action_to_sumo, sumo_forecast, sumo_map_hashes,
)


PINNED_HASHES = {
    "sumocfg": "cb042af478605473ad3fb063b619a6f8825ff84846c145b06bdd22eb9430a8f3",
    "net.xml": "51194519fd4d69726612d38b44606637c31389b86079f909139ba8f1aaffd2a8",
    "rou.xml": "25cab1cc0d98d91bc12176743b57bc9710cd18d712f46c221b54131ee35ca646",
}
BEGIN_TIME, WARMUP_STEPS, HORIZON, CONTROL_SUBSTEPS = 25200, 150, 30, 2
SPLITS = {
    "s2-train": (60, 60), "s2-scale": (16, 16), "s2-cal": (500, 499),
    "s2-nom-eval": (500, 500), "s2-pair-eval": (128, 128),
}
RANK = 970
SUMO_ZERO_TOL = 1e-9
P, S, STAR, D = DETECTORS = ("P", "S", "D*", "D")
CHANNELS = ("x_m", "y_m", "vx_mps", "a_mps2", "lead_present", "lead_gap_m",
            "lead_rel_speed_mps")


def verify_environment():
    version = sumo.getVersion()[1]
    if not re.search(r"(?<![\d.])1\.27\.1(?![\d.])", version):
        raise RuntimeError(f"expected SUMO 1.27.1, got {version}")
    hashes = sumo_map_hashes()
    if hashes != PINNED_HASHES:
        raise RuntimeError(f"Cologne8 hash mismatch: {hashes}")
    if DEFAULT_ROUTE != ("-186623965#18", "-186623965#16", "-186623965#14") or DT != .1:
        raise RuntimeError("unexpected SUMO route or step length")
    return dict(version=version, hashes=hashes, route=DEFAULT_ROUTE, begin_time=BEGIN_TIME,
                warmup_steps=WARMUP_STEPS, dt=DT, control_substeps=CONTROL_SUBSTEPS,
                decisions=HORIZON)


def _digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def _candidate_seeds(split, lane, index):
    layout = derive_seed(split, lane, index, "layout", "initial")
    traffic = derive_seed(split, lane, index, "traffic", "motion")
    # libsumo takes a signed 32-bit seed. Check the actual inputs as well.
    return layout, traffic, traffic % (2**31)


def _onset_seed(split, lane, slot):
    return derive_seed(split.removesuffix("-eval") + "-onset", lane, slot, "clock", "onset")


def _head_seeds(m, smoke=False):
    domain = "s2-smoke-head" if smoke else "s2-head"
    return dict(bootstrap=derive_seed(domain, m, 0, "episodes", "bootstrap"),
                init=derive_seed(domain, m, 0, "torch", "init"),
                order=derive_seed(domain, m, 0, "torch", "order"))


def _bicycle_seeds():
    """Key expansion only. No confirmation evaluator or plant is needed."""
    dev = dev_design()
    channels = [s for trials in dev.values() for trial in trials for s in trial.seeds]
    clocks = [derive_seed("h1-shift-onset", t.family, t.index, "clock", "onset")
              for t in dev["h1-shift"]]
    stage1c = [s for key, n in (("h1c-cal", 15999), ("h1c-nom-eval", 16000))
               for i in range(n) for s in episode_seeds(key, "nominal", i)]
    for family in ("ellipse_aniso", "lon_priority"):
        for i in range(512):
            stage1c.extend(episode_seeds("h1c-shift", family, i))
            stage1c.append(derive_seed("h1c-shift-onset", family, i, "clock", "onset"))
    if (len(channels), len(clocks), len(stage1c)) != (1758, 128, 67070):
        raise AssertionError("incomplete bicycle2d manifest")
    return dict(dev_channels=channels, dev_onsets=clocks, stage1c=stage1c)


def verify_stage2_seeds():
    """Hash ordered primary and reserve lists, slot clocks and head seeds."""
    references = _bicycle_seeds()
    seen = set()

    def check(seeds):
        for seed in seeds:
            if seed in seen:
                raise AssertionError(f"seed collision: {seed}")
            seen.add(seed)

    for group in references.values():
        check(group)
    plans = {}
    for split, counts in SPLITS.items():
        plans[split] = []
        for lane, n in enumerate(counts):
            candidates = [_candidate_seeds(split, lane, i) for i in range(3 * n)]
            for seeds in candidates:
                check(seeds)
            clocks = ([_onset_seed(split, lane, i) for i in range(n)]
                      if split == "s2-pair-eval" else [])
            check(clocks)
            plans[split].append(dict(lane=lane, primary=candidates[:n],
                                     reserve=candidates[n:], onset=clocks))
    heads = [_head_seeds(m) for m in range(N_HEADS)]
    for seeds in heads:
        check(seeds.values())
    manifest = dict(columns=("layout", "traffic", "sumo_31bit"), splits=plans, heads=heads)
    lanes = [group for groups in plans.values() for group in groups]
    primary, reserve, clocks = (sum(len(group[key]) for group in lanes)
                                for key in ("primary", "reserve", "onset"))
    if (primary, reserve, clocks) != (2407, 4814, 256):
        raise AssertionError("incomplete Stage 2 manifest")
    return dict(manifest=manifest, manifest_sha256=_digest(manifest),
                episodes_by_split={k: sum(v) for k, v in SPLITS.items()},
                reference_counts={k: len(v) for k, v in references.items()},
                reference_sha256=_digest(references), primary_slots=primary, reserve_slots=reserve,
                paired_clocks=clocks, scheduled_runs=primary + clocks,
                collisions=0, bicycle_overlap=0)


def dry_run_manifest():
    """Bind the same preflight inputs for dry verification and a released run."""
    root = Path(__file__).resolve().parents[1]
    modules = ("__init__", "baselines", "bicycle2d", "contracts", "detection", "h1_screen",
               "hegel_symbolic", "inheritance", "neural_heads", "seeding", "shield",
               "sumo_adapter", "sumo_h1_external")
    paths = [f"hegel_ad/{name}.py" for name in modules]
    paths.append("scripts/hegel_ad/run_stage2_sumo_external.py")
    hashes = {p: sha256((root / p).read_bytes()).hexdigest() for p in paths}
    manifest = dict(environment=verify_environment(), seed_audit=verify_stage2_seeds(),
                    code_sha256=hashes, source_manifest_sha256=_digest(hashes),
                    nominal_step_sha256=sha256(getsource(nominal_step).encode()).hexdigest())
    return dict(manifest, manifest_sha256=_digest(manifest), released=False, registered_runs=0)


@dataclass(frozen=True, slots=True)
class Candidate:
    split: str
    lane: int
    slot: int
    candidate_idx: int

    def check(self, release_stage2):
        if self.split in SPLITS:
            if release_stage2 is not True:
                raise PermissionError("registered episodes require --release-stage2")
        elif not self.split.startswith("s2-smoke-"):
            raise ValueError("unknown split")
        if self.lane not in (0, 1) or min(self.slot, self.candidate_idx) < 0:
            raise ValueError("invalid lane or index")
        if self.split in SPLITS:
            n = SPLITS[self.split][self.lane]
            reserve = n <= self.candidate_idx < 3 * n
            if self.slot >= n or not (self.slot == self.candidate_idx or reserve):
                raise ValueError("candidate outside the registered plan")

    @property
    def onset(self):
        if self.split.endswith("-pair-eval"):
            return Random(_onset_seed(self.split, self.lane, self.slot)).choice(ONSETS)
        return None


def _layout(seed):
    rng = Random(seed)
    ego = rng.uniform(16., 24.)
    speed = rng.uniform(7.5, 9.5)
    lead = ego + EGO_LENGTH + rng.uniform(16., 24.)
    front = lead + EGO_LENGTH + rng.uniform(12., 18.)
    return dict(ego_pos_m=ego, depart_speed_mps=speed, lead_pos_m=lead,
                front_pos_m=front, front_speed_factor=rng.uniform(.62, .72))


def _clip(x, lo, hi):
    return min(hi, max(lo, x))


def public_channels(packet, lead):
    """Use native bumper gaps. Contract neighbors encode center distances."""
    leader = ((1., _clip(lead.bumper_gap_m, 0., 120.), _clip(lead.rel_speed_mps, -30., 30.))
              if lead.present else (0., 120., 0.))
    return (packet.x, packet.y, packet.vx, packet.a_meas, *leader)


def physics_forecast(packet, action, channels):
    x, y, _, v2, _, _, _, accel, *_ = sumo_forecast(packet, action, None, ())
    present, gap, rel = channels[4:]
    if not present:
        return x, y, v2, accel, 0., 120., 0.
    v1 = max(0., packet.vx + DT * _clip(action.accel_mps2, -6., 3.))
    lead_speed = packet.vx + rel
    gap_next = gap + .2 * lead_speed - DT * (v1 + v2)
    return (x, y, v2, accel, 1., _clip(gap_next, 0., 120.),
            _clip(lead_speed - v2, -30., 30.))


def physics_error(arrived, predicted):
    return tuple(0. if abs(e) <= SUMO_ZERO_TOL else e
                 for e in residual(arrived, predicted, angle_index=None))


def features(packet, channels, action, history):
    previous = history[-2:]
    commands = tuple(v for a in (action, *previous)
                     for v in (a.accel_mps2, float(action_to_sumo(a).lane_delta)))
    return (*channels, *commands[:2], *((0., 0.) * (2 - len(previous))), *commands[2:],
            float(packet.valid_action_mask[3]), float(packet.valid_action_mask[4]),
            packet.lane_max_speed_mps)


class _Head(nn.Module):
    """Per-bootstrap standardizers, including the seven linear delta targets."""

    def __init__(self, x, y):
        super().__init__()
        for name, values in (("x", x), ("y", y)):
            self.register_buffer(name + "_mean", values.mean(0))
            self.register_buffer(name + "_std", values.std(0, correction=0).clamp_min(1e-6))
        self.net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 7))

    def forward(self, x):
        return self.net(((x - self.x_mean) / self.x_std).float()) * self.y_std + self.y_mean


def _fit_head(episodes, seeds):
    rng = np.random.default_rng(seeds["bootstrap"])
    indices = rng.integers(len(episodes), size=len(episodes)).tolist()
    inputs, deltas = zip(*(row for i in indices for row in episodes[i]))
    x = torch.tensor(inputs, dtype=torch.float64)
    y = torch.tensor(deltas, dtype=torch.float64)
    torch.manual_seed(seeds["init"])
    order = torch.Generator().manual_seed(seeds["order"])
    head = _Head(x, y)
    x = ((x - head.x_mean) / head.x_std).float()
    y = ((y - head.y_mean) / head.y_std).float()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x), generator=order).split(BATCH_SIZE):
            loss = nn.functional.mse_loss(head.net(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return head.eval().requires_grad_(False), indices


def _fingerprint(head):
    digest = sha256()
    for tensor in head.state_dict().values():
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def build_ensemble(rows, *, release_stage2=False):
    split = "s2-train" if release_stage2 is True else "s2-smoke-train"
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError("only nominal training episodes are allowed")
    if release_stage2 and len(rows) != sum(SPLITS[split]):
        raise ValueError("expected 120 nominal training episodes")
    episodes = [row["nominal"]["training"] for row in rows]
    heads, manifest = [], []
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            for m in range(N_HEADS):
                seeds = _head_seeds(m, smoke=not release_stage2)
                head, indices = _fit_head(episodes, seeds)
                heads.append(head)
                manifest.append(dict(head=m, **seeds, episode_indices=indices,
                                     sha256=_fingerprint(head)))
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_num_threads(threads)
    return tuple(heads), manifest


@torch.inference_mode()
def _predictions(heads, inputs, channels):
    x = torch.tensor(inputs, dtype=torch.float64)
    return torch.stack([head(x) for head in heads]).numpy() + channels


def disagreement_star(offsets):
    """Standardized, centered forecasts through the current decision, shape (t+1,5,7)."""
    def ending(w):
        sums = np.sum(offsets[-w:], axis=0)
        return sqrt(float(np.max(np.sum(sums ** 2, axis=0))) / (N_HEADS * w))

    return max(ending(w) for w in WINDOWS if w <= len(offsets))


def _window_score(errors, scale):
    # EpisodeAudit wraps channel 2 as yaw. Here it is linear speed, and P
    # requires zeroing in SI units before division even during scale fitting.
    return max(abs(sum(e / s for e in column)) / sqrt(w)
               for w in WINDOWS if w <= len(errors)
               for column, s in zip(zip(*errors[-w:]), scale, strict=True))


class Monitor:
    """One outstanding forecast. No trial, traffic identity or onset input."""

    def __init__(self, heads, scales=None):
        self.heads = heads
        self.scales = scales
        self.offsets = []
        self.errors = {P: [], S: []}
        self.scores = {d: [] for d in DETECTORS}
        self.pending = None

    def decide(self, packet, channels, action, inputs):
        if self.pending is not None:
            raise RuntimeError("unobserved forecast")
        forecasts = _predictions(self.heads, inputs, channels)
        mean = forecasts.mean(axis=0)
        centered = forecasts - mean
        one_step = None
        if self.scales is not None:
            scale_ens = self.scales[1]
            self.offsets.append(centered / scale_ens)
            self.scores[STAR].append(disagreement_star(self.offsets))
            one_step = float(np.max(np.sqrt(np.mean(centered ** 2, axis=0)) / scale_ens))
        self.pending = physics_forecast(packet, action, channels), tuple(mean.tolist()), one_step

    def observe(self, arrived):
        if self.pending is None:
            raise RuntimeError("missing forecast")
        physics, mean, one_step = self.pending
        self.pending = None
        self.errors[P].append(physics_error(arrived, physics))
        self.errors[S].append(residual(arrived, mean, angle_index=None))
        if self.scales is not None:
            for name, scale in zip((P, S), self.scales, strict=True):
                self.scores[name].append(_window_score(self.errors[name], scale))
            self.scores[D].append(one_step)


def fit_scales(rows, *, release_stage2=False):
    split = "s2-scale" if release_stage2 is True else "s2-smoke-scale"
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError("expected nominal scale episodes")
    if release_stage2 and len(rows) != sum(SPLITS[split]):
        raise ValueError("expected 32 nominal scale episodes")
    return tuple(fit_scale(error for row in rows for error in row["nominal"]["errors"][name])
                 for name in (P, S))


class _Traffic:
    """Own the only intervention. Validate each entrant, even if it leaves early."""

    def __init__(self):
        self.active_tau = 1.
        self.departures = 0

    def _set(self, vid):
        sumo.vehicle.setTau(vid, self.active_tau)
        if sumo.vehicle.getTau(vid) != self.active_tau:
            raise RuntimeError("SUMO tau readback failed")

    def advance(self):
        sumo.simulationStep()
        for vid in sumo.simulation.getDepartedIDList():
            if vid != EGO:
                self._set(vid)
                self.departures += 1

    def intervene(self):
        self.active_tau = .65
        for vid in sumo.vehicle.getIDList():
            if vid != EGO:
                self._set(vid)

    def readback(self, expected):
        values = [sumo.vehicle.getTau(v) for v in sumo.vehicle.getIDList() if v != EGO]
        if self.active_tau != expected or any(value != expected for value in values):
            raise RuntimeError("SUMO tau readback failed")
        return dict(min_tau_readback=min(values, default=None),
                    max_tau_readback=max(values, default=None), n_non_ego_set=len(values),
                    departed_checked=self.departures)


def _insert(traffic, lane, layout):
    sumo.route.add("ego_route", DEFAULT_ROUTE)
    for _ in range(WARMUP_STEPS):
        traffic.advance()
    v = sumo.vehicle
    vehicles = {"nat_front": layout["front_pos_m"], "nat_lead": layout["lead_pos_m"],
                EGO: layout["ego_pos_m"]}
    for vid, pos in vehicles.items():
        v.add(vid, "ego_route", typeID="pkw", depart="now", departLane=str(lane),
              departPos=str(pos), departSpeed=str(layout["depart_speed_mps"]))
    traffic.advance()
    if vehicles.keys() & set(sumo.simulation.getCollidingVehiclesIDList()):
        return None, "tick_0_collision"
    if vehicles.keys() & set(sumo.simulation.getArrivedIDList()):
        return None, "tick_0_arrival"
    if not vehicles.keys() <= set(v.getIDList()):
        return None, "blocked_departure"
    v.setSpeedFactor("nat_front", layout["front_speed_factor"])
    v.setSpeedMode(EGO, 96)
    v.setLaneChangeMode(EGO, 0)
    v.setSpeedFactor(EGO, 1.)
    obs = _observe(0)
    if not obs.lead.present:
        return None, "no_initial_leader"
    return obs, None


def _step(traffic, obs, action):
    """The adapter's nominal actuation without its unrelated safety diagnostics."""
    v = sumo.vehicle
    command = action_to_sumo(action)
    if action.duration_s != CONTROL_SUBSTEPS * DT or not -6. <= command.accel_mps2 <= 3.:
        raise ValueError("unexpected nominal action")
    for substep in range(CONTROL_SUBSTEPS):
        v.setSpeed(EGO, max(0., v.getSpeed(EGO) + DT * command.accel_mps2))
        if not substep and command.lane_delta:
            v.changeLane(EGO, obs.lane_index + command.lane_delta, DT)
        traffic.advance()
        events = _ego_events()
        if events.arrived or events.collision:
            break
    after = None if events.arrived else _observe(obs.t + 1)
    return after, events, substep + 1


def _packet(obs, receipts=()):
    packet = validate_observation_packet(obs.to_contract_dict(receipts=receipts))
    return packet, public_channels(packet, obs.lead)


def _drive(traffic, obs, onset, native, heads, scales):
    packet, channels = _packet(obs)
    observations, commands, training = [channels], [], []
    actual_substeps = []
    prefix = dict(decisions=[]) if onset is not None else None
    monitor = Monitor(heads, scales) if heads else None
    history, backup = (), None
    last_leader = sumo.vehicle.getLeader(EGO)[0]
    turnovers = missing = 0
    prefix_hash = onset_readback = terminal_t = terminal_time_s = None
    for t in range(HORIZON):
        action, backup = nominal_step(packet, history, backup, shield_regime="s0_fixed")
        inputs = features(packet, channels, action, history)
        commands.append((action.accel_mps2, action.steer_or_lane, action.duration_s, action.mode))
        if onset is not None and t <= onset:
            prefix["decisions"].append(dict(observation=asdict(obs), packet=asdict(packet),
                                            channels=channels, inputs=inputs, command=commands[-1]))
        if monitor:
            monitor.decide(packet, channels, action, inputs)
        if t == onset:
            prefix_hash = _digest(prefix)
            if native:
                traffic.intervene()
            onset_readback = traffic.readback(.65 if native else 1.)
        obs, events, steps = _step(traffic, obs, action)
        actual_substeps.append(steps)
        if events.collision or events.arrived:
            # Censor at the first integer alarm tick at or after the event.
            # Keep the simulator timestamp even for a mid-interval failure.
            terminal_t = t + 1
            terminal_time_s = sumo.simulation.getTime()
        if obs is None:
            break
        receipt = CommandReceipt(t, action, action, "accepted", False, t)
        packet, arrived = _packet(obs, (receipt,))
        observations.append(arrived)
        if obs.lead.present:
            leader = sumo.vehicle.getLeader(EGO)[0]
            turnovers += leader != last_leader
            last_leader = leader
        else:
            missing += 1
        # Keep the pre-step D* and terminal telemetry, even if the 0.2 s
        # forecast never matures. Only full intervals have a matching target.
        if steps == CONTROL_SUBSTEPS:
            if monitor:
                monitor.observe(arrived)
            else:
                training.append((inputs, residual(arrived, channels, angle_index=None)))
        history, channels = (*history[-1:], action), arrived
        if terminal_t is not None:
            break

    # A terminal event before the clock fires is retained as unexposed.
    if onset is not None and prefix_hash is None:
        prefix["terminal"] = dict(collision=events.collision, arrival=events.arrived,
                                  time_s=terminal_time_s,
                                  observation=asdict(obs) if obs is not None else None,
                                  packet=asdict(packet) if obs is not None else None,
                                  channels=channels if obs is not None else None)
        prefix_hash = _digest(prefix)
    final = traffic.readback(.65 if native and onset_readback is not None else 1.)
    result = dict(observations=observations, commands=commands, terminal_t=terminal_t,
                  actual_substeps=actual_substeps, terminal_failure=terminal_t is not None,
                  terminal_time_s=terminal_time_s,
                  collision=events.collision, arrival=events.arrived,
                  leader_turnover_count=turnovers, missing_leader_ticks=missing,
                  prefix_sha256=prefix_hash, onset_readback=onset_readback, final_readback=final,
                  subsequent_departures=(traffic.departures - onset_readback["departed_checked"]
                                         if onset_readback else 0))
    if prefix is not None:
        result["visible_prefix"] = prefix
    if monitor is None:
        result["training"] = training
    elif scales is None:
        result["errors"] = monitor.errors
    else:
        result["scores"] = monitor.scores
        result["maxima"] = {d: max(scores, default=0.) for d, scores in monitor.scores.items()}
    return result


def _divergence(sham, native, start, end=None):
    # Observation t follows interval t-1. A partial terminal observation
    # retains that index but arrives one simulator step early.
    arrivals = zip(sham["observations"][1:], native["observations"][1:],
                   sham["actual_substeps"], native["actual_substeps"])
    pairs = [(a, b) for t, (a, b, steps_a, steps_b) in enumerate(arrivals, 1)
             if start <= t and (end is None or t < end)
             and steps_a == steps_b == CONTROL_SUBSTEPS]

    def difference(j):
        return max((abs(a[j] - b[j]) for a, b in pairs), default=0.)

    return dict(ticks=len(pairs), max_abs_lead_gap_diff=difference(5),
                max_abs_lead_rel_speed_diff=difference(6))


def collect_candidate(candidate, *, heads=(), scales=None, release_stage2=False):
    """Return a complete assigned scene or a pre-intervention exclusion reason."""
    candidate.check(release_stage2)
    verify_environment()
    seed, _, sumo_seed = _candidate_seeds(candidate.split, candidate.lane, candidate.candidate_idx)
    layout = _layout(seed)
    onset = candidate.onset

    def run_arm(native):
        if sumo.isLoaded():
            raise RuntimeError("libsumo session already active")
        try:
            sumo.start([
                "sumo", "-c", DEFAULT_CFG, "--seed", str(sumo_seed), "--begin", str(BEGIN_TIME),
                "--step-length", str(DT), "--no-warnings", "--no-step-log",
                "--duration-log.disable", "--collision.action", "warn",
                "--collision.check-junctions", "true", "--collision.mingap-factor", "0",
                "--time-to-teleport", "-1",
            ])
            traffic = _Traffic()
            obs, reason = _insert(traffic, candidate.lane, layout)
            if reason:
                return None, reason
            return _drive(traffic, obs, onset, native, heads, scales), None
        finally:
            if sumo.isLoaded():
                sumo.close()

    first, reason = run_arm(False)
    if reason:
        return dict(**asdict(candidate), reason=reason)
    row = dict(**asdict(candidate), layout=layout, sumo_seed=sumo_seed)
    if onset is None:
        return dict(**row, nominal=first)
    native, reason = run_arm(True)
    if (reason or first["prefix_sha256"] != native["prefix_sha256"]
            or bool(first["onset_readback"]) != bool(native["onset_readback"])):
        raise RuntimeError(f"unequal paired prefix at {candidate}")
    return dict(**row, onset=onset, sham=first, native=native,
                divergence_5=_divergence(first, native, onset + 1, onset + 6),
                divergence_full=_divergence(first, native, 1))


def recruit(split, counts, dispatch):
    """Dispatch primaries in parallel. Consume reserves in fixed lane/slot order.

    dispatch maps a sequence of candidates to results in input order. Never
    submit a speculative reserve, including when multiple primaries fail.
    """
    plan = [Candidate(split, lane, i, i) for lane, n in enumerate(counts) for i in range(n)]
    reserves = [iter(range(n, 3 * n)) for n in counts]
    rows, exclusions, missing = [], [], []
    for job, result in zip(plan, dispatch(plan), strict=True):
        while "reason" in result:
            exclusions.append(result)
            index = next(reserves[job.lane], None)
            if index is None:
                missing.append(dict(split=split, lane=job.lane, slot=job.slot))
                break
            result, = dispatch([Candidate(split, job.lane, job.slot, index)])
        else:
            rows.append(result)
    return dict(episodes=rows, exclusion_log=exclusions, missing_slots=missing,
                incomplete_execution=bool(missing))


def calibrate(maxima):
    if len(maxima) != 999:
        raise ValueError("expected 999 calibration maxima")
    if any(not isfinite(row[d]) or row[d] < 0 for row in maxima for d in DETECTORS):
        raise ValueError("invalid calibration score")
    return {d: sorted(row[d] for row in maxima)[RANK - 1] for d in DETECTORS}


def first_alarm(scores, threshold, detector):
    start = 0 if detector == STAR else 1
    return next((t for t, score in enumerate(scores, start) if score > threshold), None)


def classify(tau, onset, terminal_t):
    censored = terminal_t is not None and (tau is None or tau >= terminal_t)
    post = tau is not None and tau > onset and not censored
    hit = post and tau <= onset + 5
    return dict(tau=tau, hit5=hit, pre_onset_fa=tau is not None and tau <= onset,
                censored=censored, detection_delay=tau - onset if post else None,
                restricted_detection_delay=tau - onset if hit else 6)


def _cp(k, n, tail):
    lo = 0. if k == 0 else float(betaincinv(k, n - k + 1, tail))
    hi = 1. if k == n else float(betaincinv(k + 1, n - k, 1. - tail))
    return lo, hi


def paired_contrast(a, b):
    """Rows are lanes, columns are matched slots. No pooling of discordances."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != (2, 128) or b.shape != a.shape or a.dtype != bool or b.dtype != bool:
        raise ValueError("expected two lanes of 128 paired hit indicators")
    tail = .05 / (2 * 2)
    lanes = []
    for lane in (0, 1):
        w = int(np.count_nonzero(a[lane] & ~b[lane]))
        loss = int(np.count_nonzero(b[lane] & ~a[lane]))
        lo = _cp(w, 128, tail)[0]
        hi = _cp(loss, 128, tail)[1]
        lanes.append(dict(lane=lane, n=128, wins=w, losses=loss, cp_lo_w=lo, cp_hi_l=hi,
                          difference=(w - loss) / 128, lower_bound=lo - hi))
    return dict(alpha_s=tail, by_lane=lanes,
                difference=sum(row["difference"] for row in lanes) / 2,
                lower_bound=sum(row["lower_bound"] for row in lanes) / 2)


def external_decision(false_alarms, native, sham):
    counts = [false_alarms[d] for d in (P, S, STAR)]
    if any(type(n) is not int or not 0 <= n <= 1000 for n in counts):
        raise ValueError("invalid nominal counts")
    matched = max(counts) <= 50 and max(counts) - min(counts) <= 10
    comparisons = {d: paired_contrast(native[d], native[STAR]) for d in (P, S)}
    differences = {d: paired_contrast(native[d], sham[d]) for d in DETECTORS}
    passed = matched and all(comparisons[d]["lower_bound"] > 0
                             and differences[d]["lower_bound"] > 0 for d in (P, S))
    return dict(far_gate_passed=matched, native_minus_disagreement=comparisons,
                native_minus_sham=differences, stage2_external_passed=passed)


def _summarize_arm(rows, arm):
    episodes = [r[arm] for r in rows]
    summary = dict(n=len(rows), collisions=sum(e["collision"] for e in episodes),
                   arrivals=sum(e["arrival"] for e in episodes),
                   leader_turnovers=sum(e["leader_turnover_count"] for e in episodes),
                   missing_leader_ticks=sum(e["missing_leader_ticks"] for e in episodes),
                   final_readbacks=sum(e["final_readback"] is not None for e in episodes),
                   onset_readbacks=sum(e["onset_readback"] is not None for e in episodes),
                   subsequent_departures=sum(e["subsequent_departures"] for e in episodes))
    if arm == "nominal" or not rows:
        return summary
    summary["detectors"] = {}
    for d in DETECTORS:
        alarms = [e["detectors"][d] for e in episodes]
        hits = sum(a["hit5"] for a in alarms)
        summary["detectors"][d] = dict(
            hit5=hits, hit5_rate=hits / len(rows),
            pre_onset_fa=sum(a["pre_onset_fa"] for a in alarms),
            censored=sum(a["censored"] for a in alarms),
            mean_restricted_detection_delay=sum(a["restricted_detection_delay"]
                                                for a in alarms) / len(rows))
    return summary


def _summarize_pairs(rows, thresholds):
    for row in rows:
        for arm in ("native", "sham"):
            e = row[arm]
            e["detectors"] = {
                d: classify(first_alarm(e["scores"][d], thresholds[d], d),
                            row["onset"], e["terminal_t"]) for d in DETECTORS
            }
    summary = {arm: _summarize_arm(rows, arm) for arm in ("native", "sham")}
    summary["matched_prefixes"] = sum(
        r["native"]["onset_readback"] is not None
        and r["native"]["prefix_sha256"] == r["sham"]["prefix_sha256"] for r in rows)
    summary["matched_truncated_prefixes"] = sum(
        r["native"]["onset_readback"] is None
        and r["native"]["prefix_sha256"] == r["sham"]["prefix_sha256"] for r in rows)
    summary["exposed"] = summary["native"]["onset_readbacks"]
    for key in ("divergence_5", "divergence_full"):
        summary[key] = sum((r[key]["max_abs_lead_gap_diff"] or 0.) > 0.
                           or (r[key]["max_abs_lead_rel_speed_diff"] or 0.) > 0. for r in rows)
    return summary


def _hits(rows, arm):
    return {d: [[r[arm]["detectors"][d]["hit5"] for r in rows if r["lane"] == lane]
                for lane in (0, 1)] for d in DETECTORS}


# Install frozen weights once per process. Each process owns one libsumo
# session at a time, including both sequential arms of a paired job.
_worker_heads = ()


def _init_worker(heads):
    global _worker_heads
    torch.set_num_threads(1)
    _worker_heads = heads


def _worker(candidate, *, scales, release_stage2):
    return collect_candidate(candidate, heads=_worker_heads, scales=scales,
                             release_stage2=release_stage2)


def _collect_split(pool, split, counts, scales=None, *, release_stage2=False):
    job = partial(_worker, scales=scales, release_stage2=release_stage2)
    return recruit(split, counts, partial(pool.map, job))


def run_stage2(*, release_stage2=False, workers=20):
    if release_stage2 is not True:
        raise PermissionError("registered execution requires --release-stage2")
    if workers < 1:
        raise ValueError("workers must be positive")
    start = perf_counter()
    ledger = dry_run_manifest()
    ledger.update(released=True, contract="stage0_contract_v2.2", workers=workers,
                  channels=CHANNELS, windows=WINDOWS, onsets=ONSETS, sumo_zero_tol=SUMO_ZERO_TOL,
                  policy="nominal_step(s0_fixed), carried backup, no takeover",
                  decision_clock=[STAR], arrival_clock=[P, S, D], sensitivity_only=[D],
                  splits={}, exclusion_log=[], missing_slots=[], incomplete_execution=False,
                  stage2_external_passed=False)

    def collect(pool, split, scales=None):
        group = _collect_split(pool, split, SPLITS[split], scales, release_stage2=release_stage2)
        rows = group["episodes"]
        ledger["exclusion_log"].extend(group["exclusion_log"])
        ledger["missing_slots"].extend(group["missing_slots"])
        ledger["incomplete_execution"] |= group["incomplete_execution"]
        paired = split == "s2-pair-eval"
        ledger["registered_runs"] += len(rows) * (2 if paired else 1)
        ledger["splits"][split] = dict(
            n=len(rows), episodes=rows,
            summary=(_summarize_pairs(rows, ledger["thresholds"]) if paired
                     else _summarize_arm(rows, "nominal")),
            episodes_sha256=_digest(rows))
        return rows

    # Exhaustion freezes the available rows. Never fit or adjudicate a
    # reduced design, top up an exhausted lane, or tune on a failed FAR gate.
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=((),)) as pool:
        training = collect(pool, "s2-train")
    if ledger["incomplete_execution"]:
        return ledger
    fit_start = perf_counter()
    heads, manifest = build_ensemble(training, release_stage2=release_stage2)
    ledger["ensemble"] = dict(heads=manifest, epochs=EPOCHS, batch_size=BATCH_SIZE,
                              lr=LEARNING_RATE, optimizer="AdamW", schedule="cosine",
                              architecture="16-64-64-7 SiLU", training_threads=1, device="cpu",
                              torch_version=torch.__version__, training_s=perf_counter() - fit_start)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(heads,)) as pool:
        scale_rows = collect(pool, "s2-scale")
        if ledger["incomplete_execution"]:
            return ledger
        scales = fit_scales(scale_rows, release_stage2=release_stage2)
        ledger["scale_phys"], ledger["scale_ens"] = scales
        calibration = collect(pool, "s2-cal", scales)
        if ledger["incomplete_execution"]:
            return ledger
        thresholds = calibrate([r["nominal"]["maxima"] for r in calibration])
        ledger.update(calibration_rank=RANK, thresholds=thresholds)
        nominal = collect(pool, "s2-nom-eval", scales)
        false_alarms = {d: sum(r["nominal"]["maxima"][d] > thresholds[d] for r in nominal)
                        for d in DETECTORS}
        ledger["false_alarms"] = false_alarms
        if nominal:
            ledger["far"] = {d: n / len(nominal) for d, n in false_alarms.items()}
            ledger["far_ci95"] = {d: _cp(n, len(nominal), .025) for d, n in false_alarms.items()}
        pairs = collect(pool, "s2-pair-eval", scales)
    if [_fingerprint(h) for h in heads] != [m["sha256"] for m in manifest]:
        raise AssertionError("ensemble changed after training")
    if not ledger["incomplete_execution"]:
        ledger.update(external_decision(false_alarms, _hits(pairs, "native"), _hits(pairs, "sham")))
    ledger["runtime_s"] = perf_counter() - start
    return ledger
