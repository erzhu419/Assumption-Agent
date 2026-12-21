"""Gate 0A on canonical G5a ego-front traffic records.

The G5a input is a JSONL ledger (or JSON array) under --g5a-dir. Identity
fields are record_id, event_id, split_group, episode and clip_num. Provide
ego_front_traffic, is_intro, event_peak_sec, clip start/end, clean_start/end
or labelled intervals, and context (predecision strata). See load_events for
aliases, including audit/scenario envelopes and 1b updates. Times are seconds
on the **episode** presentation timeline. A separate ffprobe packet index
handles variable frame rates and B-frame reordering without decoding frames.
Only extraction of uncached windows requires OpenCV and Ultralytics.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Event
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency import firewall, placebo_suite, prefix_audit, risk_sets
from hegel_contingency.locus_features import (
    B3ResidualModel, B3RuleSpec, DetectionBox, FrameDetections, extract_causal_locus_tensor,
)
from hegel_contingency.offline_synthesis import (
    BVID_PATTERN as _BVID, lineage_components, physical_bvid as _bvid,
    physical_episode, physical_video_keys, physical_window,
)


ROOT = Path("/mnt/data/erzhu419/navsim_evoad")
COCO = {0: "vru", 1: "vru", 3: "vru", 2: "vehicle", 5: "heavy_occluder", 7: "heavy_occluder"}
POSITION_EDGES = (2., 2.5, 3., 3.5, 4., 5., 6.5, 8.5, 11.)
MATCH_CONTEXT = ("road_topology_prefix", "lighting_prefix", "weather_prefix", "camera_family",
                 "source_era", "front_occlusion_bin", "coarse_motion_bin")
_LEGACY_MATCH_CONTEXT = ("road_type", "weather", "lighting", "day_night", "scene_mechanism", "hud_speed")
_EDIT_BLOCKLIST = {"JUMP_CUT", "INTERSTITIAL_CARD", "REPLAY", "FREEZE", "DIGITAL_ZOOM"}
_FORBIDDEN_CONTEXT = re.compile(r"t_critical|BV[A-Za-z0-9]{10}|scene_mechanism|hud_speed", re.I)
_SEEK_GAP = 180
_PTS_TOLERANCE = .004


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g5a-dir", type=Path, default=ROOT / "exp/g5a_triage_full")
    parser.add_argument("--mp4-dir", type=Path, default=ROOT / "dataset/bilibili_crash_pilot50")
    parser.add_argument("--g5b-dir", type=Path, default=ROOT / "exp/g5b_geom_v1")
    parser.add_argument("--yolo-weights", type=Path, default=ROOT / "ckpts/crash_extract/yolo11m.pt")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "exp/gate0a_cache")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "exp/gate0a")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--decode-workers", type=int, default=6,
                        help="parallel video decoders (1 disables prefetch)")
    parser.add_argument("--caliper", type=float, default=.35)
    parser.add_argument("--max-pairs", type=int, default=0, help="smoke cap (0 selects all)")
    parser.add_argument("--legacy-match-context", action="store_true",
                        help="reproduce the original matching fields, including scene mechanism and HUD")
    parser.add_argument("--full-exclusion-followup", action="store_true",
                        help="require observed clean footage through t + 3.5 s for quiet controls")
    args = parser.parse_args(argv)
    if args.decode_workers < 1:
        parser.error("--decode-workers must be at least 1")
    if (args.batch_size < 1 or args.max_pairs < 0
            or not isfinite(args.caliper) or args.caliper < 0):
        parser.error("check batch size, pair cap and matching caliper")
    return args


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n",
                   encoding="utf8")
    tmp.replace(path)


def _get(row, *names, default=None):
    return next((row[k] for k in names if row.get(k) is not None), default)


def _number(value):
    x = float(value)
    if not isfinite(x):
        raise ValueError("expected a finite number")
    return x


def _episode_number(episode):
    number = physical_episode({"episode": episode})
    if number is None:
        raise ValueError(f"unrecognized episode: {episode!r}")
    return number


def _bounds(row, peak):
    """Keep the non-edit peak interval and walk adjacent NORMAL_CANDIDATE spans."""
    intervals = _get(row, "state_intervals", "intervals", "shot_intervals", "segments", "time_intervals")
    if intervals is None:
        if "clean_start" not in row or "clean_end" not in row:
            raise ValueError(f"missing audited clean bounds for {row['record_id']}")
        return _number(row["clean_start"]), _number(row["clean_end"])
    spans = []
    for seg in intervals:
        if isinstance(seg, dict):
            label = _get(seg, "state", "status", "label", "kind", "type", "time_status")
            a = _get(seg, "start", "start_sec", "t0")
            b = _get(seg, "end", "end_sec", "t1")
        else:
            a, b, label = seg
        a, b = _number(a), _number(b)
        if b > a:
            spans.append((a, b, label))
    spans.sort(key=lambda s: s[0])
    # At a shared boundary the interval starting there owns the peak.
    i = next((i for i, (a, b, _) in enumerate(spans) if a <= peak < b), None)
    if i is None:
        i = next((i for i, (a, b, _) in enumerate(spans) if a - 1e-6 <= peak <= b + 1e-6), None)
    if i is None:
        return peak, peak
    lo, hi, state = spans[i]
    if not state or state in _EDIT_BLOCKLIST:
        return peak, peak
    for a, b, state in reversed(spans[:i]):
        if state != "NORMAL_CANDIDATE" or b < lo - 1e-6:
            break
        lo = a
    for a, b, state in spans[i + 1:]:
        if state != "NORMAL_CANDIDATE" or a > hi + 1e-6:
            break
        hi = max(hi, b)
    return lo, hi


def _records(path):
    with path.open(encoding="utf8") as stream:
        if path.suffix == ".jsonl":
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        else:
            payload = json.load(stream)
            if isinstance(payload, dict):
                payload = _get(payload, "records", "rows", "clips", default=[payload])
            yield from payload


def _prefix_bin(value):
    """Only scalar bins under explicit prefix keys may enter matching."""
    if isinstance(value, str):
        if _FORBIDDEN_CONTEXT.search(value):
            raise ValueError("forbidden match context value")
        return bool(value.strip()) and not re.search(r"[:=]", value)
    return type(value) in (int, float) and isfinite(value)


def _match_context(row, legacy):
    """Use only prefix bins for named context. Missing bins match other missing bins."""
    supplied = row.get("context")
    if isinstance(supplied, (list, tuple)):
        # Positional bins have no verifiable meaning. Accept only explicit
        # key=value strata, and never let a forbidden value hide in a list.
        bins = {}
        for value in supplied:
            if not isinstance(value, str):
                continue
            if _FORBIDDEN_CONTEXT.search(value):
                raise ValueError("forbidden positional match context")
            key, *rest = re.split(r"[:=]", value, maxsplit=1)
            if rest and key.strip() in MATCH_CONTEXT and _prefix_bin(rest[0]):
                bins[key.strip()] = rest[0].strip()
        supplied = bins
    if legacy:
        return supplied or {k: row[k] for k in _LEGACY_MATCH_CONTEXT if k in row}
    values = supplied if isinstance(supplied, dict) else {}
    context = {k: values.get(k, row.get(k)) for k in MATCH_CONTEXT}
    return {k: v for k, v in context.items() if _prefix_bin(v)}


def load_events(g5a_dir, *, legacy_match_context=False):
    """Merge 1b updates and deduplicate events on each physical video."""
    paths = [p for p in Path(g5a_dir).rglob("*.json*")
             if p.suffix in (".json", ".jsonl") and "dev_ep1990" not in str(p)]
    records = {}
    for path in sorted(paths, key=lambda p: ("1b" in str(p).lower(), p)):
        for raw in _records(path):
            if not isinstance(raw, dict) or not raw.get("record_id"):
                continue
            record = records.setdefault(raw["record_id"], {})
            for key in ("audit", "scenario", "triage"):
                if isinstance(raw.get(key), dict):
                    record.update(raw[key])
            record.update({k: v for k, v in raw.items() if not isinstance(v, dict)
                           or k not in ("audit", "scenario", "triage")})
    candidates = []
    for rid, row in sorted(records.items()):
        tag = _get(row, "category", "bucket", "cohort", "triage", "label", "scene_type")
        camera = _get(row, "view_name", "camera", "view", "camera_view")
        is_traffic = row.get("is_traffic", row.get("traffic") == 1 or tag == "traffic")
        eligible = row.get("ego_front_traffic", tag == "ego_front_traffic" or
                           (camera == "ego_front" and is_traffic))
        if not eligible or _get(row, "is_intro_clip1", "is_intro", "intro", default=False):
            continue
        root, eid = row.get("split_group"), row.get("event_id")
        if not all(isinstance(x, str) and x.strip() for x in (root, eid)):
            raise ValueError(f"missing lineage for {rid}: split_group and event_id must be nonempty strings")
        if row.get("event_peak_sec") is None:
            continue
        ep = physical_episode(row)
        identity = dict(record_id=rid, event_id=eid, split_group=root, ep=ep,
                        episode=row.get("episode"), bvid=_bvid(row))
        for key in ("video_key", "repost_component", "repost_component_id"):
            if row.get(key) is not None:
                identity[key] = row[key]
        peak = _number(row["event_peak_sec"])
        if row.get("is_canonical") is False:
            # Discarded copies still veto quiet windows on their own video.
            candidates.append(dict(identity, event_peak_sec=peak, eligible_for_matching=False))
            continue
        if ep is None and identity["bvid"] is None:
            raise ValueError(f"unrecognized episode for {rid}")
        lo, hi = _bounds(row, peak)
        start = _number(_get(row, "clip_start_sec", "start_sec", "start", default=lo))
        end = _number(_get(row, "clip_end_sec", "end_sec", "end", default=hi))
        # Intersect the two audited spans without changing the observed peak.
        lo, hi = max(start, lo), min(end, hi)
        if hi <= lo or not lo - 1e-6 <= peak <= hi + 1e-6:
            continue
        hud = _get(row, "hud_clk", "hud_clock_visible", "has_hud_clock", "hud_clock")
        context = _match_context(row, legacy_match_context)
        if legacy_match_context and not context and hud is None:
            raise ValueError(f"missing predecision context and HUD indicator for {rid}")
        candidates.append(dict(
            identity,
            era=row.get("era", ep // 500 if ep is not None else "unknown"), camera=camera or "ego_front",
            source=row.get("source", "bilibili/539418077"), clock=row.get("clock", "media_1x"),
            clip_num=int(row.get("clip_num") or 1), hud_clk=int(bool(hud)) if hud is not None else -1,
            context=context, event_peak_sec=peak, start=start, end=end, clean_start=lo, clean_end=hi))
    canonical, vetoes = {}, []
    for event, video in zip(candidates, physical_video_keys(candidates), strict=True):
        key = event["event_id"], video
        event.update(video_key=video, partition_root=event["split_group"])
        if not event.get("eligible_for_matching", True):
            vetoes.append(event)
        elif key not in canonical:
            canonical[key] = event
        else:
            if records[event["record_id"]].get("is_canonical"):
                canonical[key], event = event, canonical[key]
            # A montage can replay the same incident at a second timestamp.
            if event["event_peak_sec"] != canonical[key]["event_peak_sec"]:
                vetoes.append(dict(event, eligible_for_matching=False))
    if not canonical:
        raise ValueError(f"no canonical ego_front_traffic records found in {g5a_dir}")
    return [*canonical.values(), *vetoes]


def _split(video_key):
    percentile = int(sha256(video_key.encode()).hexdigest(), 16) % 100
    return "train" if percentile < 70 else "dev" if percentile < 85 else "holdout"


def _repost_keys(row):
    for field in ("split_group", "event_id", "record_id", "repost_component", "repost_component_id"):
        if row.get(field) is not None:
            yield ("repost_component" if field == "repost_component_id" else field, row[field])


def assert_partition_disjoint(rows):
    """Check every physical video and the lineage of every matchable observation."""
    rows = list(rows)
    seen = {}
    for row, video in zip(rows, physical_video_keys(rows), strict=True):
        split = row.get("split")
        if video is None or split not in ("train", "dev", "holdout"):
            raise ValueError("missing physical video or partition")
        for key in (video, row.get("video_key")):
            if key is not None and seen.setdefault(("video", str(key)), split) != split:
                raise ValueError("CROSS_PARTITION_VIDEO_LEAKAGE")
        if row.get("eligible_for_matching", True):
            for key in _repost_keys(row):
                if seen.setdefault(key, split) != split:
                    raise ValueError("CROSS_PARTITION_VIDEO_LEAKAGE")


def partition_events(events):
    """Hash videos independently. Reposts can veto matches but never move videos."""
    events = list(events)
    videos = physical_video_keys(events)
    if None in videos:
        raise ValueError("missing physical video")
    splits = {video: _split(video) for video in set(videos)}
    rows, owners = [], {}
    for event, video in zip(events, videos, strict=True):
        group = event.get("split_group")
        if not isinstance(group, str) or not group.strip():
            raise ValueError("missing split_group")
        rows.append(dict(event, video_key=video, partition_root=group, split=splits[video]))
        for key in _repost_keys(event):
            owners[key] = min(owners.get(key, video), video)
    for row in rows:
        row["eligible_for_matching"] = (
            row.get("eligible_for_matching", True) and row.get("is_canonical") is not False
            and all(row["split"] == splits[owners[key]] for key in _repost_keys(row)))
    assert_partition_disjoint(rows)
    return rows


def _decision_grid(clean_start, clean_end):
    """Freeze a common cadence with 1.5 s history and 2.5 s follow-up."""
    first = Decimal(str(clean_start)) + Decimal("1.5")
    last = Decimal(str(clean_end)) - Decimal("2.5")
    count = 1 + int(2 * (last - first)) if last >= first else 0
    return [first + Decimal(k) / 2 for k in range(count)]


def _opportunities(event, peaks, *, full_exclusion_followup=False):
    """Attach outcomes to the frozen grid using all sorted peaks in this video."""
    grid = _decision_grid(event["clean_start"], event["clean_end"])
    peak = Decimal(str(event["event_peak_sec"]))
    cases = [t for t in grid if abs(t + 2 - peak) <= Decimal(".25")]
    if len(cases) == 1:  # An exact tie has no unique nearest decision.
        yield cases[0], 1
    quiet = []
    clean_end = Decimal(str(event["clean_end"]))
    for t in grid:
        exclusion_end = t + Decimal("3.5")
        if full_exclusion_followup and exclusion_end > clean_end:
            break
        i = bisect_left(peaks, t - Decimal(".5"))
        if i == len(peaks) or peaks[i] > exclusion_end:
            quiet.append(t)
    for i in np.linspace(0, len(quiet) - 1, min(len(quiet), 8), dtype=int):
        yield quiet[i], 0


def _labeled_opportunities(events, *, full_exclusion_followup=False):
    """Adjudicate each shot against all peaks on its video in this partition."""
    events = list(events)
    if any("split" in e for e in events):
        assert_partition_disjoint(events)
    keyed = list(zip(events, physical_video_keys(events), strict=True))
    episode_peaks = defaultdict(list)
    for e, video_key in keyed:
        episode_peaks[video_key].append(Decimal(str(e["event_peak_sec"])))
    for peaks in episode_peaks.values():
        peaks.sort()
    for e, video_key in keyed:
        if not e.get("eligible_for_matching", True):
            continue
        opportunities = _opportunities(e, episode_peaks[video_key],
                                       full_exclusion_followup=full_exclusion_followup)
        for i, (decision, y) in enumerate(opportunities):
            yield e, f"{e['record_id']}/{i}", decision, y


def opaque_proposer_id(row):
    """Identify a causal window independently of pair order, label and control reuse."""
    video, = physical_video_keys([row])
    if video is not None:
        identity = ("gate0a/window/2", *physical_window(video, row["t_decision"]))
    else:
        identity = ("gate0a/window/1", row["event_id"], _number(row["t_decision"]))
    return sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


def _matching_metadata(args):
    return dict(lead_s=2, guard_s=.5, caliper_s=args.caliper, reuse_cap=2,
                legacy_match_context=args.legacy_match_context,
                match_context=_LEGACY_MATCH_CONTEXT if args.legacy_match_context else MATCH_CONTEXT,
                full_exclusion_followup=args.full_exclusion_followup,
                quiet_followup_s=3.5 if args.full_exclusion_followup else 2.5)


def _write_panel(args, panel):
    """Private audit ledger. Raw detections live in the cache keyed by detection_key."""
    rows = [{k: v for k, v in row.items() if k not in ("frames", "tensor", "hud_border")}
            for row in panel]
    write_json(args.out_dir / "matched_panel.json", dict(_matching_metadata(args), rows=rows))


def matched_panel(args, events=None):
    """Freeze all partitions, then label and match each one independently."""
    if events is None:
        events = load_events(args.g5a_dir, legacy_match_context=args.legacy_match_context)
    else:
        # Enforce the same projection for callers supplying a preloaded panel.
        events = (dict(e, context=_match_context(e, args.legacy_match_context)) for e in events)
    partitions = defaultdict(list)
    for e in partition_events(events):
        partitions[e["split"]].append(e)
    rows = []
    for split in ("train", "dev", "holdout"):
        if split in partitions:
            rows.extend(_matched_partition(args, partitions[split]))
    if not rows:
        raise ValueError("no N2 matches within the requested caliper")
    assert_partition_disjoint(rows)
    _write_panel(args, rows)
    return rows


def _matched_partition(args, events):
    wins, data, seen = [], {}, set()
    for e, key, decision, y in _labeled_opportunities(
            sorted(events, key=lambda e: e["record_id"]),
            full_exclusion_followup=args.full_exclusion_followup):
        window = physical_window(e["video_key"], float(decision))
        if window in seen:
            continue
        seen.add(window)
        root, split = e["partition_root"], e["split"]
        context = (json.dumps(e["context"], sort_keys=True),)
        if args.legacy_match_context:
            context += (str(e["hud_clk"]),)
        # Subtract before converting to float so a 2.5 s follow-up stays eligible.
        elapsed = float(decision - Decimal(str(e["clean_start"])))
        remaining = float(Decimal(str(e["clean_end"])) - decision)
        bins = (str(bisect_right(POSITION_EDGES, elapsed)),
                str(bisect_right(POSITION_EDGES, remaining)),
                "e" if e["clip_num"] <= 8 else ("m" if e["clip_num"] <= 18 else "l"))
        wins.append(risk_sets.Window(
            key, root, split, e["source"], e["camera"], str(e["era"]), e["clock"],
            bins, context, 2, remaining, "target" if y else "quiet", True))
        # BVID-only uploads have no numeric episode for the position audit.
        ep = physical_episode(e)
        data[key] = dict(e, ep=ep if ep is not None else -1, split=split, t_decision=float(decision), elapsed=elapsed,
                         remaining=remaining, y=y)
    pools = risk_sets.pools(wins, guard=.5)
    used = Counter()
    rows = []
    for key in sorted(pools, key=lambda k: (len(pools[k]["n2"]), k)):
        case = data[key]
        candidates = []
        for other in pools[key]["n2"]:
            quiet = data[other]
            if (case["video_key"] == quiet["video_key"]
                    or case["split_group"] == quiet["split_group"]
                    or used[quiet["split_group"]] >= 2):
                continue
            dist = max(abs(case[k] - quiet[k]) for k in ("elapsed", "remaining"))
            if dist <= args.caliper + 1e-9:
                ep_dist = (abs(case["ep"] - quiet["ep"]) if min(case["ep"], quiet["ep"]) >= 0
                           else float("inf"))
                candidates.append((dist, abs(case["clip_num"] - quiet["clip_num"]),
                                   ep_dist, other))
        if candidates:
            quiet = data[min(candidates)[-1]]
            used[quiet["split_group"]] += 1
            rows.extend(dict(x, pair_id=key, proposer_id=opaque_proposer_id(x), status="pending")
                        for x in (case, quiet))
    return rows


def split_components(rows):
    """Attach component IDs and return private lineage for all evaluated pair memberships."""
    rows = list(rows)
    groups = defaultdict(list)
    members = []
    columns = ("component_id", "split", "split_group", "partition_root", "video_key",
               "event_id", "record_id", "pair_id",
               "t_decision", "y", "proposer_id", "detection_key")
    # Aggregate score tables may carry an ep nuisance bin without any
    # physical window identity. Only panel rows can use it as a video alias.
    sources = [row if "tensor" not in row or any(k in row for k in ("record_id", "event_id", "t_decision"))
               else {k: v for k, v in row.items() if k != "ep"} for row in rows]
    for row, component_id in zip(rows, lineage_components(sources), strict=True):
        row["component_id"] = component_id
        groups[component_id].append(row)
        members.append({k: row[k] for k in columns if k in row})
    components = []
    for cid, group in sorted(groups.items()):
        summary = {k + "s": sorted({r[k] for r in group if k in r})
                   for k in ("split_group", "event_id", "pair_id", "proposer_id")}
        components.append(dict(component_id=cid, split=group[0]["split"], **summary))
    members.sort(key=lambda r: (r.get("proposer_id", ""), r.get("pair_id", "")))
    return dict(schema="gate0a-split-components/1", components=components, rows=members)


def smoke_subset(rows, max_pairs):
    """Sample whole pairs, preserving each split when the cap allows it."""
    if not max_pairs or len(rows) <= 2 * max_pairs:
        return rows
    by_split = defaultdict(list)
    for r in rows:
        if r["y"]:
            by_split[r["split"]].append(r["pair_id"])
    rng = np.random.default_rng(0)
    for ids in by_split.values():
        rng.shuffle(ids)
    first = [ids.pop() for ids in by_split.values()]
    rest = [key for ids in by_split.values() for key in ids]
    rng.shuffle(rest)
    selected = set((first + rest)[:max_pairs])
    return [r for r in rows if r["pair_id"] in selected]


def episode_paths(mp4_dir):
    """Index exact BVIDs and retain numeric aliases only for unique episodes."""
    paths = {}
    root = Path(mp4_dir)
    candidates = sorted(root.glob("*.mp4")) or sorted(root.rglob("*.mp4"))
    for path in candidates:
        match = _BVID.search(path.stem)
        if match:
            if match[0] in paths:
                raise ValueError(f"ambiguous BVID {match[0]}: {paths[match[0]]} and {path}")
            paths[match[0]] = path
        try:
            ep = _episode_number(path.stem)
        except ValueError:
            if match:
                continue
            raise
        paths[ep] = None if ep in paths else path
    return paths


def _resolve_video(paths, row):
    """Never substitute another upload for a known BVID."""
    bvid = _bvid(row)
    if bvid:
        return paths.get(bvid)
    ep = physical_episode(row)
    if ep in paths and paths[ep] is None:
        raise ValueError(f"ambiguous episode {ep}: BVID required")
    return paths.get(ep)


@lru_cache(maxsize=None)
def _packet_index(path):
    """Index non-discarded MP4 samples and their keyframes in presentation order."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=time_base:packet=pts,flags", "-of", "json", str(path)]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if result.stderr.strip():
        raise ValueError(f"packet errors in {path}: {result.stderr[:250]}")
    index = json.loads(result.stdout)
    num, den = map(int, index["streams"][0]["time_base"].split("/"))
    packets = sorted((int(p["pts"]) * num / den, "K" in p.get("flags", ""))
                     for p in index["packets"] if "D" not in p.get("flags", ""))
    pts = np.asarray([t for t, _ in packets])
    if not len(pts) or np.any(pts[1:] <= pts[:-1]):
        raise ValueError(f"missing or ambiguous video timestamps in {path}")
    return pts, np.flatnonzero([key for _, key in packets])


def packet_times(path):
    return _packet_index(path)[0]


def frame_indices(pts, t_decision, clean_start=0.):
    """Latest frame at or before each tick, never nearest-neighbour rounding."""
    end = Decimal(str(t_decision))
    indices = []
    for j in range(16):
        target = float(end - Decimal(15 - j) / 10)
        i = bisect_right(pts, target) - 1
        if (i < 0 or pts[i] < clean_start or target - pts[i] > .08 + 1e-9
                or (indices and i <= indices[-1])):
            return None
        indices.append(i)
    return indices


def _decode_batches_sequential(path, targets, batch_size):
    """One sequential decoder per episode. Retrieve only selected causal frames."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    images = []
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open {path}")
        for i in range(max(targets) + 1):
            if not cap.grab():
                raise OSError(f"video truncated in {path} before frame {i}")
            if i in targets:
                ok, image = cap.retrieve()
                if not ok:
                    raise OSError(f"decode failed in {path} at frame {i}")
                images.append((i, image))
                if len(images) == batch_size:
                    yield images
                    images = []
        if images:
            yield images
    finally:
        cap.release()


def _seek_frames(path, indices, pts, keyframes, batch_size):
    """Yield whole verified clusters. Stop at the first unreliable timestamp."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return
        previous = -float("inf")
        start = 0
        while start < len(indices):
            end = start + 1
            while end < len(indices) and indices[end] - indices[end - 1] <= _SEEK_GAP:
                end += 1
            k = bisect_right(keyframes, indices[start]) - 1
            if k < 0:
                return
            keyframe = int(keyframes[k])
            position = indices[start - 1] if start else 0
            if keyframe - position > _SEEK_GAP:
                if not cap.set(cv2.CAP_PROP_POS_MSEC, float(pts[keyframe]) * 1000.0):
                    return
                position = keyframe

            # A dense cluster can span a whole video. Spill only the excess
            # prefix so at most one batch (or one 16-frame window) stays in RAM.
            spill_end = end - max(16, batch_size)
            with TemporaryFile() if spill_end > start else nullcontext() as spool:
                cluster = []
                cursor = start
                # Forward grabs must also cover the gap up to the keyframe.
                for _ in range(indices[end - 1] - position + 30):
                    if not cap.grab():
                        return
                    pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    target = indices[cursor]
                    delta = pos_s - pts[target]
                    if not isfinite(pos_s) or pos_s <= previous or delta > _PTS_TOLERANCE:
                        return
                    previous = pos_s
                    if abs(delta) > _PTS_TOLERANCE:
                        continue
                    ok, image = cap.retrieve()
                    if not ok:
                        return
                    if cursor < spill_end:
                        np.save(spool, image, allow_pickle=False)
                    else:
                        cluster.append((target, image))
                    cursor += 1
                    if cursor == end:
                        break
                else:
                    return
                if spool is not None:
                    spool.seek(0)
                    for i in range(start, spill_end):
                        yield indices[i], np.load(spool, allow_pickle=False)
                yield from cluster
            start = end
    except (cv2.error, OSError):
        return
    finally:
        cap.release()


def _decode_batches(path, targets, batch_size):
    """Seek sparse targets by PTS and recover any unverified suffix by frame count."""
    if not len(targets):
        return
    last = max(targets)
    pts, keyframes = (), ()
    if last > _SEEK_GAP and Path(path).exists():
        try:
            pts, keyframes = _packet_index(path)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, LookupError, ArithmeticError):
            # Only seeking is optional. Grid construction still requires packet_times.
            pass
    if not len(keyframes) or last >= len(pts):
        yield from _decode_batches_sequential(path, targets, batch_size)
        return

    indices = sorted(targets)
    verified = 0
    batch = []
    for frame in _seek_frames(path, indices, pts, keyframes, batch_size):
        batch.append(frame)
        verified += 1
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
        del batch
    if verified < len(indices):
        yield from _decode_batches_sequential(path, set(indices[verified:]), batch_size)


def _boxes(result):
    boxes = []
    h, w = result.orig_shape
    for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist():
        if cls not in COCO:
            continue
        x1, y1 = max(0., x1 / w), max(0., y1 / h)
        x2, y2 = min(1., x2 / w), min(1., y2 / h)
        if x1 < x2 and y1 < y2:
            boxes.append(DetectionBox(x1, y1, x2, y2, COCO[cls], conf))
    return tuple(boxes)


def _hud_border(image):
    """Audit-only brightness/contrast of the top and bottom 12% of the image."""
    depth = max(1, int(.12 * len(image)))
    return [float(f(strip)) / 255 for strip in (image[:depth:4, ::4], image[-depth::4, ::4])
            for f in (np.mean, np.std)]


def _covers(reference, row):
    return (reference["t_decision"] == row["t_decision"]
            and reference["clean_start"] >= row["clean_start"])


def _shared_grid(pts, reference, copies):
    """Rounding cannot authorize a future frame or weaken an audited clean bound."""
    grid = frame_indices(pts, reference["t_decision"], reference["clean_start"])
    if grid is None:
        return None
    for row in copies:
        if _covers(reference, row):
            continue
        other = frame_indices(pts, row["t_decision"], row["clean_start"])
        if other is None:
            return None
        if other != grid:
            raise ValueError("conflicting PTS grids for one physical window")
    return grid


def _restore(cache, pending, legacy, paths):
    """Only an interrupted final write can be discarded. Treat other corruption as fatal."""
    rejected = set()
    cache.seek(0)
    while line := cache.readline():
        if not line.endswith(b"\n"):
            cache.truncate(cache.tell() - len(line))
            break
        item = json.loads(line)
        key, reference = legacy.get(item["key"], (item["key"], item))
        if key in pending:
            copies = pending.pop(key)
            if not all(_covers(reference, r) for r in copies):
                pts = packet_times(_resolve_video(paths, copies[0]))
                if _shared_grid(pts, reference, copies) is None:
                    rejected.update(r["pair_id"] for r in copies)
                    continue
            frames = [FrameDetections.from_dict(x) for x in item["frames"]]
            if [f.frame_index for f in frames] != list(range(16)):
                raise ValueError("invalid cached frame sequence")
            for r in copies:
                # The offline join must point to the key actually on disk.
                r["detection_key"] = item["key"]
                r["frames"] = frames
                r["hud_border"] = item["hud_border"]
    cache.seek(0, os.SEEK_END)
    return rejected


def _video_batches(path, keys, pending, batch_size):
    pts = packet_times(path)
    targets = defaultdict(list)
    rejected = set()
    for key in keys:
        row = pending[key][0]
        grid = _shared_grid(pts, row, pending[key])
        if grid is None:
            rejected.update(r["pair_id"] for r in pending[key])
            continue
        for j, index in enumerate(grid):
            targets[index].append((key, j))
    if rejected:
        yield path, (), targets, rejected
    if targets:
        for batch in _decode_batches(path, targets, batch_size):
            yield path, batch, targets, ()
            del batch


def _prefetch_batches(videos, pending, args):
    """Preserve per-video order while overlapping CPU decoding with inference."""
    if len(videos) <= 1 or args.decode_workers == 1:
        for path, keys in sorted(videos.items()):
            yield from _video_batches(path, keys, pending, args.batch_size)
        return

    ready = queue.Queue(maxsize=max(4, args.decode_workers))
    stopped = Event()

    def send(item):
        while not stopped.is_set():
            try:
                ready.put(item, timeout=.1)
                return True
            except queue.Full:
                continue
        return False

    def produce(path, keys):
        if stopped.is_set():
            return
        try:
            for item in _video_batches(path, keys, pending, args.batch_size):
                if not send(item):
                    return
                del item
        finally:
            # Even an empty or failed video must wake the consumer.
            send((path, None, None, ()))

    with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
        try:
            futures = {path: pool.submit(produce, path, keys)
                       for path, keys in sorted(videos.items())}
            while futures:
                item = ready.get()
                if item[1] is None:
                    futures.pop(item[0]).result()
                else:
                    yield item
        finally:
            # Unblock producers on inference, cache or worker errors before joining.
            stopped.set()


def extract_detections(rows, args):
    """Attach detections in place. Exclude whole pairs if a clean PTS grid is unavailable."""
    if any("split" in r for r in rows):
        assert_partition_disjoint(rows)
    paths = episode_paths(args.mp4_dir)
    weights = sha256(args.yolo_weights.read_bytes()).hexdigest()
    pending, legacy = defaultdict(list), {}
    for row, video in zip(rows, physical_video_keys(rows), strict=True):
        # Bare decoder requests predate the panel and have no verified video
        # identity. Gate 0A panel rows always carry a physical video_key.
        panel = _bvid(row) is not None or any(
            k in row for k in ("video_key", "bvid", "episode", "event_id", "split_group", "split"))
        if panel:
            row["video_key"] = video
        path = _resolve_video(paths, row)
        if path is None:
            raise ValueError(f"missing mp4 for {row['record_id']}")
        stat = path.stat()
        source = (weights, str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        old = ("gate0a/1", *source, row["record_id"], row["t_decision"], row["clean_start"])
        old_key = sha256(json.dumps(old).encode()).hexdigest()
        key = old_key
        if panel:
            identity = ("gate0a/2", *source, *physical_window(video, row["t_decision"]))
            key = sha256(json.dumps(identity).encode()).hexdigest()
        legacy[old_key] = key, row
        row["detection_key"] = key
        pending[key].append(row)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    detector = None
    with (args.cache_dir / "causal_dets.jsonl").open("a+b") as cache:
        rejected = _restore(cache, pending, legacy, paths)
        videos = defaultdict(list)
        for key, copies in pending.items():
            videos[_resolve_video(paths, copies[0])].append(key)
        windows = defaultdict(list)
        borders = defaultdict(list)
        cached = 0
        started = monotonic()
        with closing(_prefetch_batches(videos, pending, args)) as batches:
            for path, batch, targets, rejected_pairs in batches:
                rejected.update(rejected_pairs)
                if not batch:
                    continue
                if detector is None:
                    from ultralytics import YOLO
                    detector = YOLO(str(args.yolo_weights))
                results = detector.predict([image for _, image in batch], device=args.device,
                                           classes=list(COCO), batch=args.batch_size, verbose=False)
                for (i, image), result in zip(batch, results, strict=True):
                    boxes = _boxes(result)
                    border = _hud_border(image)
                    for key, j in targets[i]:
                        frames = windows[key]
                        if len(frames) != j:
                            raise ValueError(f"out-of-order window in {path} at frame {i}")
                        frames.append(FrameDetections(j, boxes))
                        borders[key].append(border)
                        if j == 15:
                            hud = np.mean(borders.pop(key), axis=0).tolist()
                            del windows[key]
                            first = pending[key][0]
                            item = dict(key=key, frames=[f.to_dict() for f in frames], hud_border=hud,
                                        t_decision=first["t_decision"], clean_start=first["clean_start"])
                            if "video_key" in first:
                                item["video_key"] = first["video_key"]
                            cache.write((json.dumps(item, allow_nan=False) + "\n").encode())
                            cache.flush()
                            os.fsync(cache.fileno())
                            for row in pending[key]:
                                row["frames"] = frames
                                row["hud_border"] = hud
                            cached += 1
                            if cached % 250 == 0:
                                rate = cached / (monotonic() - started)
                                print(f"[gate0a] cached {cached}/{len(pending)} windows ({rate:.1f} win/s)",
                                      file=sys.stderr, flush=True)
    rows[:] = [r for r in rows if r["pair_id"] not in rejected]
    return sorted(rejected)


def _clock_seconds(value):
    """Accept explicit integer seconds and time-of-day OCR, never speed or media time."""
    if isinstance(value, str):
        match = re.fullmatch(r"(?:\d{4}[-/]\d\d[-/]\d\d[ T])?(\d\d?):(\d\d):(\d\d)", value.strip())
        if match:
            h, m, s = map(int, match.groups())
            return 3600*h + 60*m + s if h < 24 and m < 60 and s < 60 else None
        if value.isdecimal():
            return int(value)
    if type(value) in (int, float) and isfinite(value) and value >= 0 and int(value) == value:
        return int(value)
    return None


def _clock_fit(samples):
    """Fit integer clock readings and bound the slope over *all* feasible offsets.

    Each reading c constrains intercept + r*t to [c,c+1). For a pair of
    readings the bounds are (dc-1)/dt and (dc+1)/dt. Within a given second
    only the first and last times can be binding. Inconsistent OCR fails
    closed, with no pruning for agreement with 1x playback.
    """
    times, values, day = [], [], 0
    for t, clock in sorted(set(samples)):
        if values and values[-1] - day >= 23*3600 and clock < 3600:
            day += 86400
        if values and (t <= times[-1] or clock + day < values[-1]):
            return None
        times.append(t)
        values.append(clock + day)
    if len(times) < 2 or values[-1] - values[0] < 2:
        return None
    keep = [i for i, v in enumerate(values) if i == 0 or i == len(times)-1
            or values[i-1] != v or values[i+1] != v]
    lower, upper = Fraction(0), None
    # Preserve exact OCR bounds through the inclusive 80 ms screen.
    pts = [Fraction(str(t)) for t in times]
    for k, j in enumerate(keep):
        for i in keep[:k]:
            dt, dc = pts[j] - pts[i], values[j] - values[i]
            lower = max(lower, (dc - 1) / dt)
            ceiling = (dc + 1) / dt
            upper = ceiling if upper is None else min(upper, ceiling)
    if lower <= 0 or upper <= lower:
        return None
    centered = np.asarray(times) - np.mean(times)
    slope = float(centered @ (np.asarray(values) - np.mean(values)) / (centered @ centered))
    width = float((upper/lower - 1) * Fraction(7, 2))
    return dict(start=times[0], end=times[-1], readings=len(times), ols=slope,
                rate_min=float(lower), rate_max=float(upper), width_s=width,
                rate_ok=width <= .08 + 1e-12)


def audit_hud_clocks(g5b_dir, events, mp4_dir):
    """Separate the necessary rate screen from actual 16-PTS survival at h=2."""
    population = {e["record_id"]: e for e in events}
    samples = defaultdict(list)
    counts = Counter()
    seen = set()
    files = list(Path(g5b_dir).glob("*/hud_ocr_backfill.jsonl"))
    for path in sorted(files):
        for row in _records(path):
            for frame in _get(row, "hud_backfill_frames", "frames", "readings", default=[row]):
                rid = frame.get("record_id", row.get("record_id", path.parent.name))
                if rid not in population:
                    counts["unmatched_readings"] += 1
                    continue
                seen.add(rid)
                e = population[rid]
                t = _get(frame, "t", "pts_sec", "media_sec", "t_sec")
                c = _clock_seconds(_get(frame, "clock_sec", "hud_clock_sec", "clock",
                                        "hud_clock", "clock_text", "time_of_day"))
                if c is None or t is None:
                    counts["unreadable"] += 1
                elif e["clean_start"] <= _number(t) <= e["clean_end"]:
                    samples[rid].append((float(t), c))
                else:
                    counts["outside_shot"] += 1
    paths = episode_paths(mp4_dir)
    results, statuses = {}, Counter()
    for rid in sorted(seen):
        e = population[rid]
        peak = e["event_peak_sec"]
        fit = _clock_fit(samples[rid])
        if fit is None:
            status = "no_feasible_rate"
        elif not fit["rate_ok"]:
            status = "rate_too_wide"
        elif not fit["start"] <= peak <= fit["end"]:
            status = "peak_outside_readings"
        elif (path := _resolve_video(paths, e)) is None:
            status = "missing_mp4"
        else:
            pts = packet_times(path)
            start = fit["start"]
            shot = [float(t) for t in pts[bisect_left(pts, start):bisect_right(pts, peak)]]
            row = dict(label="target", clean_to_event=True, event=[peak, peak], start=start,
                       clock=[[start, fit["end"], fit["rate_min"], fit["rate_max"]]], pts=shot)
            status = prefix_audit.assess(row, tolerance=.08)["2"]["status"]
        results[rid] = dict(fit or {}, status=status)
        statuses[status] += 1
    def surviving_roots(ids):
        return len({population[k]["split_group"] for k in ids})

    rate_ok = [rid for rid, r in results.items() if r.get("rate_ok")]
    grid_ok = [rid for rid, r in results.items() if r["status"] == "grid_ok"]
    return dict(status="measured" if seen else "no_matching_backfill",
                files=len(files), canonical=len(events), backfilled=len(seen),
                without_backfill=len(events) - len(seen), reading_exclusions=dict(counts),
                rate_survivors=len(rate_ok), rate_roots=surviving_roots(rate_ok),
                physical_grid_survivors=len(grid_ok), physical_grid_roots=surviving_roots(grid_ok),
                statuses=dict(statuses), records=results)


def _partition(rows, split):
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"no matched {split} pairs. Increase --max-pairs or check the panel")
    return tuple([r[k] for r in selected] for k in ("tensor", "y", "split_group"))


def _chronological_panel(rows):
    """Reserve the latest fifth of distinct eras among hash-held-out components.

    A separate fit excludes all newer train and dev rows. No row changes its
    original split. A single era cannot substantiate chronological transfer.
    """
    try:
        eras = sorted({float(r["era"]) for r in rows})
    except (TypeError, ValueError):
        return []
    if len(eras) < 2 or not all(map(isfinite, eras)):
        return []
    cutoff = eras[-((len(eras) + 4) // 5)]
    selected = [r for r in rows if (float(r["era"]) >= cutoff) == (r["split"] == "holdout")]
    return selected if len({r["split"] for r in selected}) == 3 else []


def fit_and_evaluate(rows, out_dir):
    """Freeze before scoring. Each run has one holdout evaluation and no reselection."""
    for row in rows:
        row["tensor"] = extract_causal_locus_tensor(row["frames"])
    train = _partition(rows, "train")
    dev = _partition(rows, "dev")
    holdout = _partition(rows, "holdout")
    if set(holdout[2]).intersection(train[2] + dev[2]):
        raise ValueError("holdout root seen in training or selection")
    spec = B3RuleSpec()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "b3_v1.json").write_text(spec.to_json(), encoding="utf8")
    filenames = {"b3_only": "b3_only_model.json", "static_t15": "static_t15_model.json",
                 "temporal_residual": "b3_residual_model.json"}
    models = {m: B3ResidualModel.fit(*train, spec=spec, mode=m, dev=dev) for m in filenames}
    for mode, fitted in models.items():
        (out_dir / filenames[mode]).write_text(fitted.to_json(), encoding="utf8")
    model = models["temporal_residual"]
    chrono = _chronological_panel(rows)
    chrono_model = None
    if chrono:
        chrono_model = B3ResidualModel.fit(*_partition(chrono, "train"), spec=spec,
                                           dev=_partition(chrono, "dev"))
    tensors, labels, groups = holdout
    results, predictions = {}, {}
    for mode, fitted in models.items():
        # Rank logits to preserve strict order even for saturated probabilities.
        scores = predictions[mode] = [fitted.logit(t) for t in tensors]
        results[mode] = dict(placebo_suite.evaluate_scores(labels, scores, groups),
                             l2=fitted.l2, selection=fitted.selection,
                             b3_scale=fitted.b3_scale, b3_bias=fitted.b3_bias)
    lifts = {baseline: placebo_suite.evaluate_lift(
        labels, predictions[baseline], predictions["temporal_residual"], groups)
        for baseline in ("b3_only", "static_t15")}
    probes = placebo_suite.run_full_placebo_suite(rows, model, chronological_rows=chrono,
                                                chronological_model=chrono_model)
    return dict(b3_sha256=spec.digest(), holdout=results, temporal_lift=lifts, probes=probes,
                chronological_l2=chrono_model.l2 if chrono_model else None)


def main(argv=None):
    args = parse_args(argv)
    for path in (args.g5a_dir, args.mp4_dir, args.g5b_dir, args.yolo_weights,
                 args.cache_dir, args.out_dir):
        firewall.assert_no_forbidden_eval_path(path)
    events = load_events(args.g5a_dir, legacy_match_context=args.legacy_match_context)
    panel = matched_panel(args, events)
    # Only the local quiet-window veto consumes quarantined peak records.
    events = [e for e in partition_events(events) if e["eligible_for_matching"]]
    position = placebo_suite.probe_position_only(panel)
    report = dict(schema="bilibili-gate0a/1", canonical_events=len(events),
                  matched_pairs=len(panel)//2, position_gate=position,
                  max_pairs=args.max_pairs, seed=0, clock="media_1x", **_matching_metadata(args))
    report_path = args.out_dir / "gate0a_report.json"
    if position["status"] != "PASS":
        write_json(report_path, report)
        raise ValueError(f"position-only gate requires five folds and AUROC <= 0.55: {position}")
    # Extraction removes rejected pairs in place. Keep the original panel for audit.
    rows = list(smoke_subset(panel, args.max_pairs))
    selected = {r["pair_id"] for r in rows}
    rejected = extract_detections(rows, args)
    report.update(pts_rejected_pairs=rejected, evaluated_pairs=len(rows)//2,
                  windows_per_split=dict(Counter(r["split"] for r in rows)))
    if rejected and not args.max_pairs:
        report["survivor_position_gate"] = placebo_suite.probe_position_only(rows)
        if report["survivor_position_gate"]["status"] != "PASS":
            write_json(report_path, report)
            raise ValueError("position gate failed after PTS exclusions")
    # Publish the cache join only once all applicable position checks pass.
    rejected_ids = set(rejected)
    for row in panel:
        if row["pair_id"] not in selected:
            row["status"] = "smoke_excluded"
        elif row["pair_id"] in rejected_ids:
            row["status"] = "pts_rejected"
            row.pop("detection_key", None)
        else:
            row["status"] = "evaluated"
    write_json(args.out_dir / "split_components.json", split_components(rows))
    _write_panel(args, panel)
    if args.max_pairs and len(report["windows_per_split"]) < 3:
        report.update(status="DIAGNOSTIC", reason="smoke panel lacks train, dev or holdout pairs")
        write_json(report_path, report)
        print(json.dumps(dict(report=str(report_path), reason=report["reason"])))
        return
    report.update(fit_and_evaluate(rows, args.out_dir))
    report["hud_clock_audit"] = audit_hud_clocks(args.g5b_dir, events, args.mp4_dir)
    write_json(report_path, report)
    print(json.dumps(dict(report=str(report_path), pairs=len(rows)//2,
                          probes={k: v["status"] for k, v in report["probes"].items()})))


if __name__ == "__main__":
    main()
