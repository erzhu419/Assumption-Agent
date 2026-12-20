"""Frozen Phase 5B R2 observations and conditional monocular world banks.

Coordinates are surface points in the clip world frame. Only the camera pose
at the decision tick places them relative to the ego vehicle. No interpolation
across a missing return, substitution of an empty rear, or synthetic reset.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from math import dist, fsum, hypot, isclose, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, median

from hegel_machine.cognition.m13_contracts import ContractLifecycle, DecoderContract, MeasurementReceipt

from ..arena.behaviors import eligible_h
from ..arena.tabs import public_prefix
from ..arena.world import Actor, Controller, Intent, RuleDeviation, Snapshot, public_scene
from ..bridges import DrivingBridgeVerifier, ObservationState, ObservationVerdict, WorldHypothesis
from ..predicate_dsl import DrivingPredicate, PrefixInvarianceVerifier
from ..runtime_policy import RuntimePolicy
from .arms import LIBRARY
from .e6_bridges import evaluate_bank
from .scenarios import MIN_HEADWAY, classify_visibility

SHA256 = "cd2007bebe61e1c85e05866f3505271d8315d111bc3db9ee2fa885de2bc39e59"
DEV, TEST = "Dev-E6", "Test-Real"
TIERS = ("P-UNAVOIDABLE", "VISIBILITY-LIMITED", "LATENCY-LIMITED",
         "REACTIVE-AVOIDABLE", "NO-EXPOSURE", "UNKNOWN")
DELTAS = ("delta_rule == 0", "delta_rule > 0", "UNKNOWN")
STATES = tuple(s.value for s in ObservationState)
IDENTITY = ("record_id", "event_id", "split_group", "episode")
# Nominal footprint hypotheses only. Track surfaces are not box centers.
DIMENSIONS = {"car": (4., 2.), "suv": (4.6, 2.), "person": (.6, .6),
              "bus": (12., 2.5), "truck": (8., 2.5), "motorcycle": (2., .8),
              "bicycle": (1.8, .6), "van": (5., 2.)}
# Normalize source label tokens at the ingestion boundary. Ambiguous vehicle
# classes without a supported footprint are excluded from the motion fit.
ALIASES = {
    "\u4eba": "person", "\u884c\u4eba": "person", "\u516c\u4ea4\u8f66": "bus",
    "\u5361\u8f66": "truck", "\u8d27\u8f66": "truck", "\u6469\u6258\u8f66": "motorcycle",
    "\u6c7d\u8f66": "car", "\u8f7f\u8f66": "car", "\u767d\u8272\u8f7f\u8f66": "car",
    "\u767d\u8272suv": "suv", "\u81ea\u884c\u8f66": "bicycle", "\u9762\u5305\u8f66": "van",
}
DECODER = DecoderContract("surface", 1, "bev@1", {}, None, {
    "z_hat": "raw.value", "z_var": "raw.variance", "valid": "True",
}, {}, ContractLifecycle.VALIDATED)


def load_bundle(path):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise ValueError("Frozen Phase 5B R2 bundle SHA-256 mismatch")
    bundle = json.loads(gzip.decompress(raw))
    clips = bundle["clips"]
    manifest = bundle["source_freeze_manifest"]
    hashes = {key: v["sha256"] for key, v in manifest["files"].items()}
    representatives = [c for c in clips if c["in_representative_500"]]
    if (len(clips) != bundle["n_r2_clips"] or len(clips) != 109
            or [len({c[k] for c in clips}) for k in IDENTITY] != [109, 109, 109, 104]
            or any(c["audit"]["reconstruction_tier"] != "R2" or
                   any(c[k] != c["audit"][k] for k in IDENTITY) for c in clips)
            or len(representatives) != 8 or bundle["rep500_n_denominator"] != 500
            or bundle["rep500_total_weight_sum"] != 26973.
            or not isclose(fsum(weight(c) for c in representatives), bundle["rep500_r2_weight_sum"])
            or manifest["audit_violations"] or hashes["dual_queue_manifest"] != bundle["dual_queue_manifest_sha256"]):
        raise ValueError("Frozen cohort or source manifest mismatch")
    return tuple(sorted(clips, key=lambda c: c["record_id"])), dict(
        sha256=digest, version=bundle["bundle_version"], frozen_at=manifest["frozen_at"],
        source_freeze_manifest=hashes, rep500_total_weight_sum=bundle["rep500_total_weight_sum"],
        rep500_r2_weight_sum=bundle["rep500_r2_weight_sum"], rep500_n_denominator=500,
        n_r2_clips=109, episodes=104, n_r2_in_rep500=8)


def weight(clip):
    return clip["representative_500_meta"]["ht_weight"] if clip["in_representative_500"] else 0.


def header(clip, split):
    return dict(**{k: clip[k] for k in IDENTITY}, split=split, ht_weight=weight(clip),
                scene_mechanism=clip["scenario"]["scene_mechanism"],
                time_status=clip["audit"]["time_status"])


def check_disjoint(left, right):
    for key in IDENTITY:
        if {c[key] for c in left}.intersection(c[key] for c in right):
            raise ValueError(f"Split leakage through {key}")


def split_clips(clips, seed=42):
    """Balance joint strata by episode swaps using only frozen design fields."""
    groups = defaultdict(Counter)
    for c in clips:
        groups[c["episode"]][c["scenario"]["scene_mechanism"], c["audit"]["time_status"]] += 1
    counts = sum(groups.values(), Counter())
    episodes = sorted(groups)
    if len(episodes) < 2:
        raise ValueError("Need at least two distinct episodes")
    Random(seed).shuffle(episodes)
    target = max(1, round(.4 * len(episodes)))
    dev = set(episodes[:target])

    def loss(hist):
        return fsum((hist[k] - .4 * n) ** 2 / n for k, n in sorted(counts.items()))

    while True:
        hist = sum((groups[e] for e in sorted(dev)), Counter())
        score = loss(hist)
        best = None
        for a in episodes:
            if a in dev:
                for b in episodes:
                    if b not in dev:
                        value = loss(hist - groups[a] + groups[b])
                        if value < score - 1e-12:
                            best, score = (a, b), value
        if best is None:
            break
        dev.remove(best[0])
        dev.add(best[1])
    left = tuple(c for c in clips if c["episode"] in dev)
    right = tuple(c for c in clips if c["episode"] not in dev)
    check_disjoint(left, right)
    return left, right


def fork_time(clip):
    """The fifth geometry tick triggers once. Peak is an exclusion audit only."""
    frames = clip["geometry"]
    if len(frames) < 5:
        return None
    t = frames[4]["t"]
    if not all(a["t"] < b["t"] for a, b in zip(frames[:4], frames[1:5])):
        raise ValueError("Expected chronological camera samples")
    return t if t < clip["scenario"]["event_peak_sec"] else None


def _finite(x):
    return isinstance(x, (int, float)) and isfinite(x)


def _xy(frame):
    pose = frame.get("c2w")
    return (pose[0][3], pose[1][3]) if pose else None


def _hud(clip, cutoff, *, exclude=None):
    # The full-clip scale audit can depend on the suffix. Check readings here.
    readings = {}
    for rows in (clip["hud_backfill_frames"], clip["scenario"]["hud_speed_series"]):
        for row in rows:
            if row["t"] <= cutoff and row["t"] != exclude:
                value = row.get("speed_kmh")
                if _finite(value) and 0 <= value <= 250:
                    readings[row["t"]] = value / 3.6
    pairs = sorted(readings.items())
    # A single OCR value is not corroboration. Allow one km/h quantization.
    return {t: v for (s, u), (t, v) in zip(pairs, pairs[1:])
            if 0 < t - s <= 1. and abs(v-u) <= 12 * (t-s) + 1/3.6}


def _vo(frames):
    for before, now in zip(frames, frames[1:]):
        dt = now["t"] - before["t"]
        pose = now.get("pose") or {}
        if (dt > 0 and _xy(now) and _xy(before) and pose.get("translation_metric")
                and not pose.get("forward_pair") and now.get("segment_id") == before.get("segment_id")):
            yield now["t"], dist(_xy(now), _xy(before)) / dt


@dataclass(frozen=True)
class SpeedProfile:
    source: str
    samples: tuple[tuple[float, float], ...]
    origin: str

    def speed(self, alpha, scale):
        value = median(v for _, v in self.samples[-3:])
        return value if self.source == "HUD" else value * scale / alpha


def ego_profile(clip, cutoff):
    readings = _hud(clip, cutoff)
    if readings and cutoff - max(readings) <= .6:
        return SpeedProfile("HUD", tuple(sorted(readings.items())), "MEASURED")
    profile = tuple(_vo([f for f in clip["geometry"] if f["t"] <= cutoff]))
    if profile and profile[-1][0] == cutoff:
        return SpeedProfile("VO_MEDIA", profile, "FILTERED")
    return None


def _calibrate(clip, frames, held_time):
    """Fit-only depth spread from road-plane height and HUD/VO disagreement.

    Bound relative scale by the observed height range and plane-fit covariance.
    HUD speed times physical elapsed time supplies an independent scale check.
    Without it, the VO envelope is conditional and cannot certify metric scale.
    """
    planes = [f["plane"] for f in frames if f.get("plane") and f["plane"].get("d", 0) > 0]
    if not planes:
        return None
    height = median(p["d"] for p in planes)
    spread = max((abs(p["d"] - height) + sqrt(max(0., p["covariance"][3][3]))) / height
                 for p in planes)
    hud = _hud(clip, frames[-1]["t"], exclude=held_time)
    ratios = [hud[t] / v for t, v in _vo(frames) if t in hud and v > .1 and hud[t] > .1]
    return spread, ratios


def _track_rows(clip, ticks, retro):
    grouped = defaultdict(dict)
    for r in clip["tracks_offline"]:
        if r["t"] not in ticks:
            continue
        point = r.get("offline_surface_xy_m") if retro else None
        point = point or r.get("surface_xy_m")
        edge = r.get("nearest_intrusion_edge")
        if not point and edge and edge.get("polyline_xy_m"):
            eye = _xy(ticks[r["t"]])
            if eye:
                point = min(edge["polyline_xy_m"], key=lambda p: dist(eye, p))
        label = r["label"].lower()
        label = ALIASES.get(label, label)
        if not point or not all(map(_finite, point)) or label not in DIMENSIONS:
            continue
        key = (r["source"], r["segment_id"], r["track_id"], label)
        grouped[key][r["t"]] = (point, r)
    return grouped


def _relative(frame, p):
    """Rotate world XY into the camera's horizontal forward/left axes."""
    mat = frame["c2w"]
    u, v = mat[0][2], mat[1][2]
    norm = hypot(u, v)
    dx, dy = (a-b for a, b in zip(p, _xy(frame)))
    return ((u * dx + v * dy) / norm, (u * dy - v * dx) / norm)


def _primary(tracks, frames, fork):
    # Rank on fit returns alone. Loss at the held tick cannot select a replacement.
    candidates = []
    for key, rows in tracks.items():
        times = sorted(t for t in rows if t < fork and _xy(frames[t]))
        if len(times) < 2:
            continue
        t = times[-1]
        xy, r = rows[t]
        x, y = _relative(frames[t], xy)
        if x > 0:
            candidates.append((fork - t, hypot(x, 3*y), r["partial"], -len(times), key))
    return min(candidates)[-1] if candidates else None


def _line(samples):
    t0, p0 = map(fmean, zip(*samples))
    slope = fsum((t-t0)*(p-p0) for t, p in samples) / fsum((t-t0)**2 for t, _ in samples)
    return p0 - t0 * slope, slope


def _axis(key, chart, origin, times, held_time, values, errors, verifier):
    x0, v = _line([(t, values[t]) for t in times])
    world = WorldHypothesis(key, chart, origin, x0, v)

    def receipt(t):
        return MeasurementReceipt(f"{key}/{t}", "r2", "bev@1", 1, 1, key, key, key,
                                  t, None, (), {}, dict(value=values[t], variance=errors[t]**2),
                                  None, 1., False)
    return verifier.verify_obs(DECODER, [world], fit=[receipt(t) for t in times],
                               held=[receipt(held_time)], cutoff=max(values),
                               required_charts={chart})


def _root(key, frame, point, velocity, label, speed, scale):
    # The rear surface is shifted forward by half a nominal body length.
    # These dimensions are model assumptions, never measured track centers.
    x, y = _relative(frame, point)
    eye = _xy(frame)
    vx, vy = _relative(frame, (eye[0]+velocity[0], eye[1]+velocity[1]))
    x, y = x * scale, y * scale
    if vx < 0 or x <= 0:
        return None
    length, width = DIMENSIONS[label]
    crossing = abs(vy) > vx
    merging = not crossing and abs(y) > 1 + width/2 and y * vy < 0
    if crossing:
        length, width = width, length
        if vy < 0:
            y, vy = -y, -vy
        role = "cross"
        # A transverse velocity alone cannot establish an occluded intersection.
        mechanism = "crossing"
        target = vy
    elif merging:
        if y < 0:
            y, vy = -y, -vy
        role, mechanism, target = "merge", "lateral_cut_in", -vy
    else:
        role, mechanism, target = "lead", "longitudinal", vx
    ego = Actor("ego", 0., 0., speed)
    peer = Actor(role, x+length/2, y, vx, vy, length, width)
    following = merging or (not crossing and abs(y) <= 1 + width/2)
    deficit = max(0., speed * MIN_HEADWAY - (x-ego.length/2)) if following else 0.
    root = Snapshot((ego, peer), key, mechanism=mechanism, rear_observed=False,
                    delta_rule=RuleDeviation(gap=deficit))
    # C1 holds the last prefix motion open loop. No future control is logged.
    intent = Intent(role, "B0-Intent", .8, target, eligible_h(root, peer), ((0., 0., vy),))
    return replace(root, latent=(intent,), memory=(Controller(role),))


def _excludes_forward(frame, rows, errors, clock, scale):
    """A strictly decreasing displacement interval rules out all forward speeds."""
    intervals = []
    u, v = frame["c2w"][0][2], frame["c2w"][1][2]
    projection = (abs(u) + abs(v)) / hypot(u, v)
    for t, (point, _) in sorted(rows.items()):
        x, _ = _relative(frame, point)
        radius = projection * (errors[clock[t]] + DrivingBridgeVerifier().tolerance)
        intervals.append((x * scale - radius, x * scale + radius))
    return any(lo > future_hi for i, (lo, _) in enumerate(intervals)
               for _, future_hi in intervals[i+1:])


@dataclass(frozen=True)
class Bank:
    obs: ObservationVerdict
    roots: tuple[Snapshot, ...]
    evidence: dict


def world_bank(clip, fork, *, retro=False):
    """Fit two axes independently and require a common validated chart.

    The held tick is always the fork. Retrospective fitting additionally
    requires actual returns of the same track after that tick.
    """
    evidence = dict(reason=None, rate_bounds=clip["audit"]["rate_bounds"])

    def empty(reason):
        return Bank(ObservationVerdict(ObservationState.INSUFFICIENT_OBSERVATION, (), (), (), (), ()),
                    (), dict(evidence, reason=reason))

    if fork is None:
        return empty("NO_PRE_PEAK_TRIGGER")
    prefix = {f["t"]: f for f in clip["geometry"] if f["t"] <= fork}
    profile = ego_profile(clip, fork)
    if not profile or not _xy(prefix[fork]):
        return empty("MISSING_EGO_MOTION")
    origin = "RETROSPECTIVE_SMOOTHED" if retro else profile.origin
    evidence.update(speed_source=profile.source, speed_samples=profile.samples, state_origin=origin)
    primary = _primary(_track_rows(clip, prefix, False), prefix, fork)
    if not primary:
        return empty("MISSING_TRACK_FIT")
    frames = dict(prefix)
    if retro:
        frames.update({f["t"]: f for f in clip["geometry"] if fork < f["t"] <= fork + .8})
    rows = _track_rows(clip, frames, retro).get(primary, {})
    evidence.update(track_source=primary[0], track_id=primary[2], label=primary[-1])
    if fork not in rows:
        return empty("MISSING_HELD_SURFACE")
    point, track = rows[fork]
    evidence.update(contact_type=track["contact_type"], partial=track["partial"],
                    surface_xy_m=point, nearest_intrusion_edge=track.get("nearest_intrusion_edge"),
                    tangential_speed_mps=track.get("tangential_speed_mps"))
    times = sorted(t for t in rows if t != fork)
    if len(times) < 2 or (retro and max(times) <= fork):
        return empty("MISSING_SMOOTHING_EVIDENCE" if retro else "MISSING_TRACK_FIT")
    calibration = _calibrate(clip, [frames[t] for t in times], fork)
    if not calibration:
        return empty("MISSING_DEPTH_SCALE")
    spread, ratios = calibration
    lo, hi = evidence["rate_bounds"]
    if not 0 < lo <= hi < float("inf"):
        return empty("INVALID_TIME_SCALE")
    # Physical seconds per media second. Both rate endpoints are mandatory.
    # Use a positive multiplicative scale interval, including the nominal VO.
    factor = 1 + spread
    evidence.update(plane_relative_error=spread, hud_vo_ratios=ratios,
                    fit_times=times, fit_surface_xy_m=[rows[t][0] for t in times],
                    held_times=[fork], scale_bounds={})
    required, fitted, admitted, roots = set(), [], [], []
    verifier = DrivingBridgeVerifier()
    incompatible = 0
    for alpha in sorted({lo, hi}):
        bounds = (min([1., *(r*alpha for r in ratios)]) / factor,
                  max([1., *(r*alpha for r in ratios)]) * factor)
        evidence["scale_bounds"][str(alpha)] = bounds
        for scale in sorted(set(bounds)):
            chart = f"{alpha}/{scale}"
            required.add(chart)
            key = f"{clip['record_id']}/{'retro' if retro else 'pre'}/{chart}"
            # Reuse the same independent physical timestamps across charts.
            clock = {t: (t-times[0])*alpha for t in rows}
            errors = {clock[t]: scale * spread * dist(_xy(frames[t]), p)
                      for t, (p, _) in rows.items() if _xy(frames[t])}
            if len(errors) != len(rows):
                return empty("MISSING_CAMERA_POSE")
            axes = [_axis(key, chart, origin, [clock[t] for t in times], clock[fork],
                          {clock[t]: p[i]*scale for t, (p, _) in rows.items()}, errors, verifier)
                    for i in range(2)]
            if all(a.fitted for a in axes):
                fitted.append(axes[0].fitted[0])
            if not all(a.theta_pre for a in axes):
                continue
            velocity = tuple(a.theta_pre[0].velocity for a in axes)
            # The held actor return can veto a chart but cannot move it.
            fitted_point = tuple(a.theta_pre[0].position(clock[fork]) / scale for a in axes)
            root = _root(key, frames[fork], fitted_point, velocity, primary[-1],
                         profile.speed(alpha, scale), scale)
            if root is None:
                incompatible += _excludes_forward(frames[fork], rows, errors, clock, scale)
                continue
            admitted.append((axes[0].theta_pre[0], all(a.passed for a in axes)))
            roots.append(root)
    certified = (ratios and not any(r["partial"] or r["contact_type"] in {"UNKNOWN", "IMAGE_BOUNDARY"}
                                    for _, r in rows.values()))
    if len(admitted) == len(required) and certified and all(ok for _, ok in admitted):
        state = ObservationState.COMPATIBLE_SET_AVAILABLE
    elif roots:
        state = ObservationState.PARTIALLY_IDENTIFIED
    elif incompatible == len(required):
        state = ObservationState.STRUCTURAL_MODEL_MISMATCH
    else:
        # A finite grid miss is not a proof of structural impossibility.
        state = ObservationState.INFERENCE_BUDGET_EXHAUSTED
    evidence.update(charts=len(required), incompatible_charts=incompatible,
                    reason=state.value, b0_log="PREFIX_OPEN_LOOP",
                    worlds=[dict(world_id=r.world_id, ego_mps=r.actor("ego").vx,
                                 peer=asdict(r.actor(r.latent[0].actor_id))) for r in roots])
    obs = ObservationVerdict(state, tuple(fitted), tuple(w for w, _ in admitted), (),
                             tuple(f"{clip['record_id']}/{t}" for t in times),
                             (f"{clip['record_id']}/{fork}",))
    return Bank(obs, tuple(roots), evidence)


def prefix_check(root):
    """Exercise the policy, predicate and guard memory after T47 projection."""
    public = asdict(public_scene(root))
    raw = [dict(public, terminal_anchor="private", collision_time=1., future_contact=True),
           dict(public, speed=50.)]
    stripped = [public, dict(public, speed=0.)]
    predicate = DrivingPredicate("approach", "public.front_known > 0 and public.front_empty == 0")

    def trace(records, t):
        scene, = public_prefix(records, t)
        policy = RuntimePolicy(regime="A0")
        return predicate.evaluate(scene), policy({}, LIBRARY, scene), policy.memory

    return PrefixInvarianceVerifier.verify(trace, raw, stripped, 0)


@dataclass(frozen=True)
class Event:
    row: dict
    roots: tuple[Snapshot, ...]


def _consensus(values):
    labels = set(values)
    return next(iter(labels)) if len(labels) == 1 else "UNKNOWN"


def extract(clip, split):
    fork = fork_time(clip)
    pre = world_bank(clip, fork)
    retro = world_bank(clip, fork, retro=True)
    prospective = evaluate_bank(pre.obs, pre.roots)
    retrospective = evaluate_bank(retro.obs, retro.roots)
    support = ("PROSPECTIVE_SUPPORT" if prospective["resolved"] else
               "RETROSPECTIVE_SUPPORT / PROSPECTIVE_UNRESOLVED" if retrospective["resolved"]
               else "PROSPECTIVE_UNRESOLVED")
    tiers = _consensus(classify_visibility(root) for root in pre.roots)
    delta = _consensus(DELTAS[int(root.delta_rule.gap > 0)] if root.mechanism == "lateral_cut_in"
                       or (root.mechanism == "longitudinal" and isfinite(public_scene(root).front_gap))
                       else "UNKNOWN"
                       for root in pre.roots)
    row = dict(header(clip, split), **prospective, terminal_state=pre.obs.state.value,
               t_fork=fork, visibility_tier=tiers, delta_rule=delta, support=support,
               state_origin=pre.evidence.get("state_origin"), rate_bounds=clip["audit"]["rate_bounds"],
               prefix_checks=sum(prefix_check(r) for r in pre.roots),
               theta_pre=len(pre.roots), theta_retro=len(retro.roots),
               prospective=pre.evidence, retrospective=dict(retrospective, evidence=retro.evidence))
    return Event(row, pre.roots)
