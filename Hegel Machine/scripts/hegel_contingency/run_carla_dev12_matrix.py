"""Run firewalled DEV episodes on a dedicated, idle CARLA 0.9.15 server.

Use separate ports and JSONL files for each --roots shard. The Python 3.8
evaluator sends only hc-ipc/1 observations to an isolated Python 3.11 worker.
Merge the shards with --aggregate-only --in-jsonl shard1.jsonl shard2.jsonl.
To prepare a cache without a server, supply --xodr-root and --roots-cache
without --out-jsonl. Each shard rechecks cached corridors against its XMLs.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))
import run_carla_8fixtures as fixtures
from hegel_contingency.firewall import (
    OfficialFirewall, assert_no_forbidden_eval_path, assert_official_xml_path, normalize_town,
)
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, decode_msg, encode_msg, make_packet_digest,
)


def policy_seal(arm, config):
    """Record the actual decision stack at collection time, including local changes."""
    settings = dict(config, arm=arm)
    prior = settings.pop("prior_model_path", None)
    if prior:
        assert_no_forbidden_eval_path(prior)
        settings["prior_sha256"] = hashlib.sha256(Path(prior).read_bytes()).hexdigest()
    files = sorted((SRC / "hegel_contingency").glob("*.py")) + [Path(__file__), Path(fixtures.__file__)]
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        import os
        stamp = HERE / ".code_commit"
        commit = (os.environ.get("HEGEL_CODE_COMMIT") or
                  (stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""))
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit.lower()):
            raise RuntimeError("missing git checkout or valid 40-hex HEGEL_CODE_COMMIT/.code_commit")
    return dict(code_commit=commit, settings=settings, sources=sources)


def iter_jsonl(path):
    assert_no_forbidden_eval_path(path)
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield decode_msg(line)
                except ValueError as exc:
                    raise ValueError("%s:%d: %s" % (path, number, exc)) from exc


def _trace(decisions, arm, prior_sha256=None):
    """Rebuild packet-bound observations and four-command receipts after feedback."""
    from hegel_contingency.contracts import Command, Observation, Packet
    from hegel_contingency.ipc_protocol import validate_step
    from hegel_contingency.receipts import CommandReceipt, TickReceipt, canonical_digest

    if not decisions:
        raise ValueError("empty episode")
    trace, seen, last_ns = [], set(), -1
    for tick in decisions:
        step, final = tick["observation"], tick["receipt"]
        if final.get("arm") != arm:
            raise ValueError("feedback arm disagrees with run")
        validate_step(step, last_ns=last_ns, seen=seen)
        if final.get("observation_digest") != canonical_digest(step):
            raise ValueError("logged observation disagrees with worker receipt")
        if "prior_sha256" not in final or final["prior_sha256"] != prior_sha256:
            raise ValueError("feedback prior disagrees with worker reset")
        if (not tick.get("offered_trace") or not final.get("decision_state_digest")
                or not final.get("front_history_digest")):
            raise ValueError("missing offer or causal digest")
        last_ns = step["decision_ns"]
        packets = tuple(Packet(**p) for p in step["packets"])
        seen.update((p.sensor, p.capture_ns) for p in packets)
        controls = [Command(**final[k]) for k in ("u_base", "u_proposed", "u_selected", "u_applied")]
        receipt = CommandReceipt(*controls, final["arbitration_reason"], final["guard_state"],
                                 final["trace_digest"])
        bindings = {k: final[k] for k in ("observation_digest", "front_history_digest", "prior_sha256")}
        # Before actuation the worker provisionally records the selected command.
        offer = replace(receipt, u_applied=receipt.u_selected, trace_digest=tick["offered_trace"])
        try:
            offer.verify_trace(causal_state=dict(bindings,
                                                 decision_state_digest=final["decision_state_digest"]))
            receipt.verify_trace(causal_state=dict(bindings, decision=offer.trace_digest,
                                                   memory_after=final["controller_memory_digest"]))
        except AssertionError as exc:
            raise ValueError("worker trace disagrees with logged decision") from exc
        trace.append(TickReceipt(Observation(last_ns, packets), receipt,
                                 final["controller_memory_digest"]))
    return trace


def _couple(base, trial):
    from hegel_contingency.contracts import first_applied_divergence
    from hegel_contingency.receipts import EpisodeCouplingOutcome, analyze_applied_divergence

    left, right = base["trace"], trial.pop("trace")
    try:
        tick = first_applied_divergence([r.as_tick() for r in left], [r.as_tick() for r in right])
    except ValueError:
        return analyze_applied_divergence(left, right)  # locate the failed prefix tick
    if tick is not None:
        return EpisodeCouplingOutcome(True, True, tick, None, "applied_divergence")
    if base["safe"] != trial["safe"] or base["contacts"] != trial["contacts"]:
        return EpisodeCouplingOutcome(False, False, None, len(left), "outcome_mismatch")
    return EpisodeCouplingOutcome(True, False, None, None, "no_divergence")


def _recorded_seal(arm, run, manifest):
    from hegel_contingency.seal import PARTS, PolicySeal

    config = dict(run["config"])
    prior = config.pop("prior_model_path", None)
    if "prior_sha256" not in run or run["prior_sha256"] != manifest["settings"].get("prior_sha256"):
        raise ValueError("worker prior_sha256 disagrees with policy manifest")
    if prior:
        assert_no_forbidden_eval_path(prior)
        # Shard merging does not require the original model to be on disk.
        digest = run["prior_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("missing or invalid prior_sha256")
        config["prior_sha256"] = digest
    if config.get("arm") != arm or config != manifest["settings"]:
        raise ValueError("run config disagrees with policy manifest")
    # Bind every component to the entire frozen stack, independent of outcomes.
    components = tuple((part, hashlib.sha256(encode_msg(
        dict(part=part, manifest=manifest)).encode()).hexdigest()) for part in PARTS)
    return PolicySeal("S", manifest["code_commit"], components)


def _benign_burden(base, trial):
    """Count extra decelerations >=1 m/s² for >=0.3 s on the shared 20 Hz clock."""
    streak = count = 0
    last_end = -math.inf
    deficit = 0.
    for i, ((base_a, base_v), (a, v)) in enumerate(zip(base, trial)):
        deficit += max(0., base_v - v) * fixtures.DT
        streak = streak + 1 if base_a - a >= 1. else 0
        if streak >= round(.3 / fixtures.DT):
            if streak == round(.3 / fixtures.DT) and (i - streak - last_end) * fixtures.DT >= 1.:
                count += 1
            last_end = i
    return dict(nuisance_events=count, speed_deficit_m=deficit,
                common_seconds=min(len(base), len(trial)) * fixtures.DT)


def _load_panels(paths):
    """Stream shards, discarding snapshots, rays and paired candidate traces."""
    from hegel_contingency.certification import REGIMES

    panels, roots, seals, failures = {}, {}, {}, {}
    stack = None
    parity = dict(ticks=0, parity_checked=0, false_safe=0, false_unsafe=0, parity_unresolved=0)
    for path in paths:
        for row in iter_jsonl(path):
            root, regime, timing, arm = str(row["root_id"]), row["regime"], row["timing"], row["arm"]
            if regime not in REGIMES or timing not in ("exogenous", "native"):
                raise ValueError("unknown regime or timing")
            key = root, regime, timing
            panel = panels.setdefault(key, {})
            if row["status"] == "FAIL":
                failures[key, arm] = row.get("error", "unspecified failure")
                continue
            if row["status"] != "PASS":
                raise ValueError("unknown run status")
            run, manifest = row["run"], row["seal"]
            current = (manifest["code_commit"], manifest["sources"], run.get("versions"))
            if stack is None:
                stack = current
            elif stack != current:
                raise ValueError("inconsistent sources or CARLA versions across shards")
            identity = (row["root"], row["mechanism"], run["seed"])
            if roots.setdefault(root, identity) != identity:
                raise ValueError("inconsistent root or seed: " + root)
            seal = _recorded_seal(arm, run, manifest)
            if seals.setdefault(arm, seal) != seal:
                raise ValueError("mixed policy revisions for " + arm)
            if arm in panel:
                raise ValueError("duplicate completed root/regime/timing/arm")
            roles = {aid: role for role, aid in run["actors"].items()}
            contacts = {roles.get(e["other_actor_id"], "external") for e in run["collisions"]}
            metrics = row.get("metrics", {})
            executed = metrics.get("script_executed", True)
            tracking = _follower_tracking_ok(regime, run.get("timeline", {}), metrics)
            invalid = (contacts or not executed or not tracking or not metrics.get("legal", True)
                       or not metrics.get("completed", True) or metrics.get("timeout", False))
            if type(row["safe"]) is not bool or (invalid and row["safe"]):
                raise ValueError("invalid safety adjudication")
            decisions = run["decisions"]
            trial = panel[arm] = dict(safe=row["safe"], contacts=contacts,
                                      rescue_eligible=bool(contacts and executed and tracking),
                                      trace=_trace(decisions, arm, run["prior_sha256"]))
            if regime in ("N", "R"):
                trial["motion"] = [(ego["accel_mps2"], ego["speed_mps"])
                                   for ego in (d["observation"]["ego"] for d in decisions)]
            if arm == "Bforward":
                for tick in decisions:
                    parity["ticks"] += 1
                    parity["parity_checked"] += tick["receipt"]["parity_checked"]
                    for key in ("false_safe", "false_unsafe", "parity_unresolved"):
                        parity[key] += len(tick["receipt"][key])
            if arm == "B0":
                trial["prefix"] = decisions[0]["observation"]
                for name, other in panel.items():
                    if name != "B0":
                        other["coupling"] = _couple(trial, other)
            elif "B0" in panel:
                trial["coupling"] = _couple(panel["B0"], trial)
    if not seals:
        raise ValueError("no completed episodes")
    failed = [dict(episode_id="/".join(k), arm=a, error=error)
              for (k, a), error in sorted(failures.items()) if a not in panels[k]]
    return panels, seals, parity, failed


def _conflict_groups(panels, arms):
    """Use first B0 frame observables. Never select predicates on the held-out T tail."""
    from hegel_contingency.conflict import (ConflictWorld, FrozenGrouping, detect_joint_conflict,
                                           rank_predicate_splits)

    grouping = FrozenGrouping({"speed": (10., 15.), "front_gap": (15., 30., 45.)})
    groups = {}
    for key, panel in sorted(panels.items()):
        root, regime, timing = key
        if regime == "T" or not arms.issubset(panel) or "B0" not in panel:
            continue
        if any(not panel[a]["coupling"].coupled_through_divergence for a in arms if a != "B0"):
            continue
        step = panel["B0"]["prefix"]
        front = step["visible_front_tracks"]
        features = dict(speed=step["ego"]["speed_mps"],
                        front_gap=min((t["gap_m"] for t in front), default=1000.))
        predicates = dict(tight_rear=any(t["gap_m"] < 25 for t in step["visible_rear_tracks"]),
                          occupied_side=bool(step["visible_side_tracks"]),
                          occluder=any(t.get("kind") == "occluder" for t in front),
                          front_cue=any(c["score"] >= .6 for c in step["front_cues"]))
        group = timing, grouping.group_key(features)
        losses = {a: int(not panel[a]["safe"]) for a in arms}
        world = ConflictWorld("/".join(key), root, group, losses,
                              frozenset(a for a in arms if not losses[a]), predicates)
        groups.setdefault(group, []).append(world)
    return [dict(timing=timing, bins=asdict(group)["bins"], worlds=[w.world_id for w in rows],
                 conflict=asdict(detect_joint_conflict(rows)),
                 splits=[asdict(s) for s in rank_predicate_splits(rows)])
            for (timing, group), rows in groups.items()]


def _paired_outcome(key, panel, arm):
    from hegel_contingency.certification import PairedEpisodeOutcome

    base, ref, trial = panel["B0"], panel["B5"], panel[arm]
    b5_rescued = base["rescue_eligible"] and ref["safe"] and ref["coupling"].diverged
    return PairedEpisodeOutcome("/".join(key), key[0], key[1], base["safe"], trial["safe"],
                                b5_rescued, trial["coupling"],
                                protected_harm=bool(trial["contacts"] - base["contacts"]))


def aggregate_jsonl(paths, summary_json=None):
    """DEV engineering diagnostics. Never pool native timing into the primary panel."""
    from hegel_contingency.certification import REGIMES, certify_composed_policy

    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    panels, seals, parity, failed = _load_panels(paths)
    limits = {r: .05 for r in REGIMES}
    timings = sorted({k[2] for k in panels})
    summary = dict(scope="DEV engineering only", failed_runs=failed,
                   delta_by_regime=limits, primary_timing=timings[0],
                   arms={}, parity=parity, conflicts=_conflict_groups(panels, set(seals) - {"B5"}))
    if failed:
        print("Incomplete runs without a successful retry:", len(failed), file=sys.stderr)
    print("Arm         Timing      Pairs Missing Wins Losses Retained/B5   Harm UCB")
    for arm in sorted(set(seals) - {"B0"}):
        reports, outcomes, missing, uncredited = {}, [], [], []
        burden = {}
        for timing in timings:
            rows, absent = [], []
            for key, panel in sorted(panels.items()):
                if key[2] != timing:
                    continue
                needed = sorted({"B0", "B5", arm} - panel.keys())
                if needed:
                    absent.append(dict(episode_id="/".join(key), missing=needed))
                    continue
                pair = _paired_outcome(key, panel, arm)
                outcomes.append(asdict(pair))
                if "motion" in panel["B0"] and pair.coupling.coupled_through_divergence:
                    burden[pair.episode_id] = _benign_burden(panel["B0"]["motion"], panel[arm]["motion"])
                # Preserve the raw pair. Credit only B0 contacts with executed
                # scripts, retaining all other trials in harm/exposure denominators.
                if pair.win and not panel["B0"]["rescue_eligible"]:
                    uncredited.append(pair.episode_id)
                    pair = replace(pair, candidate_safe=False)
                rows.append(pair)
            verdict = certify_composed_policy(seals[arm], rows, delta_by_regime=limits,
                                              min_b5_retention=.70, coupling_guaranteed_by_design=False)
            reports[timing] = asdict(verdict)
            # A missing candidate must not silently shrink the B5 denominator.
            # Keep the observed-pair certificate and report coverage separately.
            reports[timing]["panel_complete"] = not absent
            reports[timing]["panel_b5_rescues"] = sum(
                _paired_outcome(k, p, "B5").b5_rescued for k, p in panels.items()
                if k[2] == timing and "B0" in p and "B5" in p)
            missing.extend(absent)
            stats = verdict.regime_reports.values()
            retained = "%d/%d" % (sum(r.retained_b5_rescues for r in stats),
                                  sum(r.b5_rescues for r in stats))
            print("%-11s %-10s %6d %7d %4d %6d %11s %10.4f" % (
                arm, timing, len(rows), len(absent), sum(r.candidate_rescues for r in stats),
                sum(len(r.newly_lost) for r in stats), retained, verdict.exposure_bound.ucb_harm))
        summary["arms"][arm] = dict(pairs=outcomes, missing_pairs=missing,
                                    benign_burden=burden,
                                    uncredited_noncontact_or_suppressed=uncredited,
                                    certification=reports[timings[0]], by_timing=reports)
    # Frozen result sets are serialized in deterministic order.
    data = json.dumps(summary, default=sorted, allow_nan=False, sort_keys=True, indent=2)
    if summary_json is not None:
        dest = Path(summary_json)
        assert_no_forbidden_eval_path(dest)
        if dest.resolve() in {Path(p).resolve() for p in paths}:
            raise ValueError("summary cannot overwrite an input shard")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(data + "\n", encoding="utf-8")
    return json.loads(data)


# LIVE MATRIX

TOWNS = ("Town06", "Town11", "Town12", "Town13", "Town15")
PRIOR_ARMS = ("B4a", "B4b", "B4c", "G1", "G4", "G6", "Bforward")
REAR_DELAYS = {"R": 1.3, "E_R": 1.3, "T": 1.45}
MECHANISMS = ("occ_ped_dart", "adj_cut_in", "lead_hard_brake", "occ_cross_emerg")
DEFAULT_ARMS = "B0,B1,B1+,B2,B3,B4a,B4b,B4c,B5,G0,G1,G2,G3,G4,G5,G6"
DEFAULT_REGIMES = "E,N,R,E_R,T"
WORKER_SCRIPT = SRC / "hegel_contingency" / "contingency_arms.py"


def parse_roots(spec):
    """Accept an inclusive range (0-5), half-open slice (0:6) or index list."""
    result = []
    for part in spec.split(","):
        if ":" in part:
            fields = [int(x) if x else None for x in part.split(":")]
            values = range(12)[slice(*fields)]
        elif "-" in part:
            start, end = map(int, part.split("-"))
            values = range(start, end + 1)
        else:
            values = [int(part)]
        if not values or any(i not in range(12) or i in result for i in values):
            raise ValueError("expected distinct root IDs in 0-11")
        result.extend(values)
    return result


def _idle(world):
    fixtures.check(not world.get_settings().synchronous_mode, "expected an idle async server")
    fixtures.check(not any(actor.type_id.startswith(("vehicle.", "walker.", "sensor.", "controller."))
                           for actor in world.get_actors()), "map change requires an idle server")


def _load_town(client, town, *, fresh=False):
    current = client.get_world()
    _idle(current)
    if Path(current.get_map().name).name == town:
        if not fresh:
            return current
        current = client.reload_world(True)
    else:
        current = client.load_world(town)
    for _ in range(20):
        if Path(current.get_map().name).name == town:
            return current
        time.sleep(.25)
        current = client.get_world()
    fixtures.check(Path(current.get_map().name).name == town, "unexpected discovery map")
    return current


def _straight_candidates(road_map):
    """Use the F01-F08 45 m rear + 80 m front geometry and rank paved lanes first."""
    for start in road_map.generate_waypoints(5.):
        origin = start.transform
        heading = origin.rotation.yaw
        path = [start]
        drift = 0.
        for i in range(1, 26):
            choices = path[-1].next(5.)
            if not choices:
                break
            wp = min(choices, key=lambda w: (abs(fixtures.angle_delta(w.transform.rotation.yaw, heading)),
                                              w.road_id, w.lane_id, w.s))
            tf = wp.transform
            along, across = fixtures.project(origin, tf.location)
            drift = max(drift, abs(across))
            if (drift > .45 or abs(along - i * 5.) > .5 or wp.lane_width < 2.8
                    or abs(fixtures.angle_delta(tf.rotation.pitch, 0.)) > 2.
                    or abs(fixtures.angle_delta(tf.rotation.yaw, heading)) > 1.5):
                break
            path.append(wp)
        if len(path) != 26:
            continue
        for sign in (-1, 1):
            offsets = {}
            for i in range(12, 19):
                wp = path[i]
                adj = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
                if adj and str(adj.lane_type).lower() == "driving" and adj.lane_width >= 2.8:
                    _, y = fixtures.project(wp.transform, adj.transform.location)
                    if 2.9 <= y * sign <= 4.5:
                        offsets[i] = y
            # Require a continuous paved neighbour from 20 to 40 m, including
            # both the van and the emerging actor's full initial footprints.
            if not all(i in offsets for i in range(13, 18)):
                continue
            paved = len(offsets)
            score = (-paved, sum(w.is_junction for w in path[8:19]),
                     sum(w.is_junction for w in path), drift,
                     start.road_id, start.lane_id, start.s, sign)
            yield score, path, sign, offsets


def _check_corridor(firewall, town, route, rotations):
    """Check the centreline and both outer edges, including on cache hits."""
    receipt = firewall.assert_dev_segment_allowed(town, [p[:2] for p in route])
    for edge in (-6., 6.):
        firewall.assert_dev_segment_allowed(town, [
            (x - edge * math.sin(math.radians(yaw)), y + edge * math.cos(math.radians(yaw)))
            for (x, y, _), (_, yaw, _) in zip(route, rotations)])
    return receipt


def _overlaps(town, route, chosen):
    # The extra 5 m covers interpolation on both sampled centrelines.
    return any(math.hypot(x - a, y - b) < 25. for other in chosen if other["town"] == town
               for x, y, _ in route for a, b, _ in other["route"])


def _town_corridors(road_map, town, firewall):
    chosen = []
    for _, path, sign, offsets in sorted(_straight_candidates(road_map), key=lambda item: item[0]):
        route = [fixtures.xyz(w.transform.location) for w in path]
        if _overlaps(town, route, chosen):
            continue
        rotations = [(r.pitch, r.yaw, r.roll) for r in (w.transform.rotation for w in path)]
        try:
            # Cheap single-point rejection for densely covered official towns.
            firewall.assert_dev_segment_allowed(town, [route[9][:2]])
            receipt = _check_corridor(firewall, town, route, rotations)
        except ValueError as exc:
            if not str(exc).startswith("FIREWALL_VIOLATION:"):
                raise
            continue
        # Keep data only. A CARLA waypoint must never outlive its source map.
        chosen.append(dict(town=town, route=route, sign=sign, firewall=receipt,
                           rotations=rotations,
                           lane_widths=[wp.lane_width for wp in path],
                           adjacent_m=offsets[15], emergence_m=offsets[16]))
        if len(chosen) == 12:
            break
    return chosen


def _xodr_map(directory, town):
    import carla

    # AdditionalMaps installs some towns under their own OpenDrive subdirectory.
    paths = list(Path(directory).rglob(town + ".xodr"))
    if not paths and town.endswith("_Opt"):
        paths = list(Path(directory).rglob(town[:-4] + ".xodr"))
    if len(paths) != 1:
        raise ValueError("expected exactly one OpenDRIVE map for %s under %s" % (town, directory))
    assert_no_forbidden_eval_path(paths[0])
    return carla.Map(town, paths[0].read_text(encoding="utf-8"))


def _cached_roots(path, towns, firewall):
    data = decode_msg(path.read_text(encoding="utf-8"))
    digest = data.pop("sha256", None)
    if (digest != make_packet_digest(data) or data.get("schema") != "dev12-roots/1"
            or data.get("towns") != list(towns)):
        raise ValueError("invalid roots cache seal or town selection")
    roots = data.get("roots")
    if not isinstance(roots, list) or len(roots) != 12:
        raise ValueError("expected 12 cached roots")
    for i, root in enumerate(roots):
        if (not isinstance(root, dict) or root.get("root_id") != i or root.get("town") not in towns
                or root.get("mechanism") != MECHANISMS[i % len(MECHANISMS)]
                or root.get("sign") not in (-1, 1)
                or any(len(root.get(k, ())) != 26 for k in ("route", "rotations", "lane_widths"))):
            raise ValueError("malformed cached root %d" % i)
        for k in ("route", "rotations"):
            root[k] = [tuple(p) for p in root[k]]
        receipt = _check_corridor(firewall, root["town"], root["route"], root["rotations"])
        if receipt != root.get("firewall"):
            raise ValueError("cached root firewall receipt changed")
        if _overlaps(root["town"], root["route"], roots[:i]):
            raise ValueError("overlapping cached corridors")
    if len({r["town"] for r in roots}) < 2:
        raise ValueError("expected cached roots across multiple towns")
    return roots


def _save_roots(path, towns, roots):
    data = dict(schema="dev12-roots/1", towns=list(towns), roots=roots)
    data["sha256"] = make_packet_digest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(encode_msg(data).encode("utf-8"))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def discover_firewalled_dev12_roots(client, official_xmls, towns=TOWNS, *, xodr_root=None,
                                    roots_cache=None):
    """Rank independently of arm, requested shard, outcomes and worker state."""
    firewall = OfficialFirewall(official_xmls, min_clearance_m=150.)
    if (not towns or any(not re.fullmatch(r"Town\d+(?:HD)?(?:_Opt)?", t) for t in towns)
            or len({normalize_town(t) for t in towns}) != len(towns)):
        raise ValueError("expected distinct CARLA town names")
    if xodr_root is not None:
        assert_no_forbidden_eval_path(xodr_root)
    if roots_cache is not None:
        assert_no_forbidden_eval_path(roots_cache)
        roots_cache = Path(roots_cache)
        if roots_cache.exists():
            return _cached_roots(roots_cache, towns, firewall)
    pools = []
    for town in towns:
        road_map = (_xodr_map(xodr_root, town) if xodr_root is not None
                    else _load_town(client, town).get_map())
        pool = _town_corridors(road_map, town, firewall)
        if pool:
            pools.append(pool)
    roots = [pool[i] for i in range(12) for pool in pools if i < len(pool)][:12]
    if len(roots) < 12 or len({r["town"] for r in roots}) < 2:
        raise RuntimeError("insufficient disjoint, paved, firewalled corridors across multiple towns")
    for i, root in enumerate(roots):
        root.update(root_id=i, mechanism=MECHANISMS[i % len(MECHANISMS)])
    if roots_cache is not None:
        _save_roots(roots_cache, towns, roots)
    return roots


class _Episode(fixtures.Episode):
    """Reuse the validated sensors, actuator feedback, raw rays and collision log."""

    min_speed_limit_mps = fixtures.F08_EGO_SPEED

    def policy(self, mode, config):
        self.worker = WorkerProcessClient(self.worker_python, WORKER_SCRIPT)
        # WorkerProcessClient calls validate_request for reset, step, feedback and close.
        ack = self.worker.request(dict(cmd="reset", episode_id="episode", mode=mode, config=config))
        fixtures.check(ack["schema"] == SCHEMA_VERSION, "incompatible worker protocol")
        self.run["prior_sha256"] = ack["prior_sha256"]
        self.origin_frame = self.frame
        self.run.update(mode=mode, origin_frame=self.frame, origin_m=self.position(self.ego)[0])

    def tick(self, controls=(), target_velocities=()):
        # Queue scripted vehicle controls in the SAME apply_batch_sync(..., True)
        # as the worker command. Parent tick also logs the complete world snapshot.
        batch = list(controls) + getattr(self, "scripted", [])
        self.scripted = []
        try:
            return super().tick(batch, target_velocities)
        except AssertionError as exc:
            # A struck walker can disappear during the physics step. Preserve
            # the actual last frame and finish the pending ego feedback. Only a
            # matching raw contact, checked after drain, can explain this loss.
            if self.worker is None or not str(exc).startswith("actor missing from snapshot:"):
                raise
            snapshot = self.world.get_snapshot()
            if snapshot.frame != self.frame + 1 or snapshot.find(self.ego.id) is None:
                raise
            rows, missing = [], []
            for role, actor in list(self.actors.items()):
                sample = snapshot.find(actor.id)
                if sample is None:
                    missing.append(actor.id)
                    if not actor.is_alive:
                        del self.actors[role]
                    continue
                tf, vel = sample.get_transform(), sample.get_velocity()
                rows.append(dict(frame=snapshot.frame, actor_id=actor.id, x=tf.location.x,
                                 y=tf.location.y, z=tf.location.z, vx=vel.x, vy=vel.y, vz=vel.z,
                                 yaw=tf.rotation.yaw, pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                                 angular_velocity=fixtures.xyz(sample.get_angular_velocity()),
                                 extent=fixtures.xyz(actor.bounding_box.extent),
                                 box_offset=fixtures.xyz(actor.bounding_box.location)))
            self.frame = snapshot.frame
            self.run["missing_actor_ids"] = missing
            self.run["snapshots"].append(dict(frame=self.frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                               actors=rows, missing_actor_ids=missing))
            return self.frame

    def position(self, actor):
        return fixtures.project(self.path[9].transform, actor.get_location())

    def gap(self, actor):
        # A crossing car presents its side to the camera. Project its box
        # onto ego's forward axis, including the changing yaw during cut-in.
        own, other = self.ego.get_transform(), actor.get_transform()
        yaw = math.radians(fixtures.angle_delta(other.rotation.yaw, own.rotation.yaw))
        c, s = math.cos(yaw), math.sin(yaw)
        box, ego = actor.bounding_box, self.ego.bounding_box
        centre = fixtures.project(own, other.location)[0] + c * box.location.x - s * box.location.y
        return (abs(centre - ego.location.x) - ego.extent.x
                - abs(c) * box.extent.x - abs(s) * box.extent.y)


@contextmanager
def _episode(api, client, world, args, root, run, transparent_cache=None):
    _idle(world)
    path = [
        SimpleNamespace(transform=api.Transform(api.Location(x=x, y=y, z=z),
                                                api.Rotation(pitch=p, yaw=h, roll=r)),
                        lane_width=w)
        for (x, y, z), (p, h, r), w in zip(root["route"], root["rotations"], root["lane_widths"])
    ]
    # Depth proof on the empty map before spawning actors. Episode.sight retains
    # unassigned NONE hits and third parties as opaque, logging all raw_hits.
    key = (root["town"], root["root_id"]) if transparent_cache is not None else None
    if transparent_cache is None or key not in transparent_cache:
        triggers = fixtures.verify_corridor_transparent_triggers(api, world, path, root["sign"])
        if transparent_cache is not None:
            # Freeze the nested points so each episode gets its own evidence list.
            transparent_cache[key] = json.dumps(triggers, allow_nan=False)
    else:
        triggers = json.loads(transparent_cache[key])
    run["verified_transparent_triggers"] = triggers
    harness = SimpleNamespace(api=api, client=client, args=args, world=world, path=path,
                              sign=root["sign"], transparent_triggers=triggers)
    previous = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = settings.substepping = True
    settings.fixed_delta_seconds = fixtures.DT
    settings.max_substep_delta_time = .01
    settings.max_substeps = 10
    manager = None
    try:
        world.apply_settings(settings)
        world.reset_all_traffic_lights()
        world.set_pedestrians_seed(run["seed"])
        manager = client.get_trafficmanager(args.tm_port)
        manager.set_synchronous_mode(True)
        manager.set_random_device_seed(run["seed"])
        e = _Episode(harness, run)
        try:
            e.spawn("ego", fixtures.SEDAN, 0.)
            yield e
        finally:
            e.close()
    finally:
        try:
            if manager is not None:
                manager.set_synchronous_mode(False)
        finally:
            world.apply_settings(previous)


def _setup(e, root, tight):
    """Identical physical prefix for threats and non-emerging lookalikes."""
    m = root["mechanism"]
    # At 13 m/s, wheel spin-up and the two bumper offsets leave about
    # 23 m to the van. The 25 m spawn would start inside the no-solution zone.
    van = e.spawn("van", fixtures.VAN, 30., root["adjacent_m"])
    if m == "occ_ped_dart":
        actor = e.spawn("pedestrian", fixtures.PERSON, 35., root["emergence_m"])
    elif m == "lead_hard_brake":
        actor = e.spawn("lead", fixtures.SEDAN, 19.)
    elif m == "adj_cut_in":
        actor = e.spawn("cut_in", fixtures.SEDAN, 37., root["emergence_m"])
    else:
        actor = e.spawn("cross", "vehicle.micro.microlino", 35., root["emergence_m"])
        lane = e.path[16].transform
        tf = e.api.Transform(fixtures.transformed(e.api, lane, 0., root["emergence_m"], .25),
                             e.api.Rotation(yaw=lane.rotation.yaw - e.sign * 90.))
        response, = e.client.apply_batch_sync([e.api.command.ApplyTransform(actor.id, tf)], False)
        fixtures.check(not response.error, "cannot orient crossing vehicle")
    targets = [(e.ego, fixtures.F08_EGO_SPEED)]
    if m == "lead_hard_brake":
        targets.append((actor, fixtures.F08_EGO_SPEED))
    if tight:
        closing = fixtures.SPINUP_TICKS * fixtures.DT * (fixtures.F08_REAR_SPEED - fixtures.F08_EGO_SPEED)
        rear = e.spawn("rear", fixtures.SEDAN, -18. - closing - 2 * e.ego.bounding_box.extent.x)
        targets.append((rear, fixtures.F08_REAR_SPEED))
    e.settle()
    for _ in range(fixtures.SPINUP_TICKS):
        e.tick([(a, e.api.VehicleControl()) for a, _ in targets], targets)
    for a, v in targets:
        fixtures.check(abs(fixtures.speed(a) - v) < .5, "launch speed out of range")
    if tight:
        fixtures.check(abs(e.gap(rear) - 18.) < .5, "rear gap out of range")
    e.policy("contingency", e.run["config"])
    return van, actor


def _hazard(e, mechanism, actor, elapsed):
    """Return longitudinal velocity targets. Before launch elapsed is None."""
    if mechanism == "lead_hard_brake":
        # Brake hard, then pull away again so that a successful stop can recover.
        if elapsed is None:
            return [(actor, 13.)]
        brake = elapsed < 1.3
        e.scripted.append((actor, e.api.VehicleControl(brake=1. if brake else 0.,
                                                       throttle=0. if brake else .8)))
    elif elapsed is not None:
        _, y = e.position(actor)
        if mechanism == "occ_ped_dart":
            direction = e.path[9].transform.get_right_vector() * -e.sign
            control = e.api.WalkerControl(direction=direction, speed=2.4 if e.sign * y > -3. else 0.)
            cmd = e.api.command.ApplyWalkerControl(actor.id, control)
            response, = e.client.apply_batch_sync([cmd], False)
            fixtures.check(not response.error, "walker command failed")
        elif mechanism == "adj_cut_in":
            # Move from the parked position into the lane and accelerate away.
            yaw = fixtures.angle_delta(actor.get_transform().rotation.yaw, e.path[9].transform.rotation.yaw)
            steering = (math.atan2(-y, 4.) - math.radians(yaw)) / .65
            e.scripted.append((actor, e.api.VehicleControl(steer=max(-1., min(1., steering)))))
            return [(actor, min(13., 4. + max(0., elapsed - 1.8) * 3.))]
        else:
            e.scripted.append((actor, e.api.VehicleControl()))
            return [(actor, 6. if e.sign * y > -3.5 else 0.)]
    return []


def _follower_tracking_ok(regime, timeline, metrics=None):
    """Recheck the measured onset and speed envelope, including during aggregation."""
    if regime not in REAR_DELAYS:
        return True
    if metrics is not None and metrics.get("follower_tracking_ok") is not True:
        return False
    delay = REAR_DELAYS[regime]
    error = timeline.get("rear_speed_error_mps")
    prebrake = timeline.get("rear_prebrake_error_mps")
    if (timeline.get("rear_response_delay_s") != delay
            or type(error) not in (int, float) or not 0. <= error <= .5
            or type(prebrake) not in (int, float) or not 0. <= prebrake < .2
            or "ego_brake_frame" not in timeline or "rear_brake_frame" not in timeline):
        return False
    ego = timeline["ego_brake_frame"]
    if ego is not None and (type(ego) is not int or ego < 0):
        return False
    expected = None if ego is None else ego + round(delay / fixtures.DT)
    return timeline["rear_brake_frame"] == expected


def _lane_footprint(ego, path):
    """Return lateral position and legality of all four box corners in the lane frame."""
    tf = ego.get_transform()
    lane = min(path, key=lambda wp: tf.location.distance(wp.transform.location))
    lateral = fixtures.project(lane.transform, tf.location)[1]
    yaw = math.radians(fixtures.angle_delta(tf.rotation.yaw, lane.transform.rotation.yaw))
    box = ego.bounding_box
    # The vehicle reference point can differ from the centre of its bounding box.
    centre = lateral + box.location.x * math.sin(yaw) + box.location.y * math.cos(yaw)
    yaw += math.radians(box.rotation.yaw)
    max_lat = abs(centre) + box.extent.x * abs(math.sin(yaw)) + box.extent.y * abs(math.cos(yaw))
    return lateral, max_lat <= lane.lane_width / 2. + .10


def _rollout(e, root, regime, timing):
    tight = regime in REAR_DELAYS
    present = regime in ("E", "E_R", "T")
    delay = REAR_DELAYS.get(regime)
    m = root["mechanism"]
    van, actor = _setup(e, root, tight)
    phase_s = {"occ_ped_dart": 1.15, "adj_cut_in": .95,
               "lead_hard_brake": .75, "occ_cross_emerg": 1.85}[m]
    timeline = e.run["timeline"] = dict(launch_frame=None, first_los_frame=None,
                                        rear_response_delay_s=delay,
                                        ego_brake_frame=None, rear_brake_frame=None,
                                        rear_stop_frame=None)
    if tight:
        previous_speed = fixtures.speed(e.actors["rear"])
        decel = fixtures.F08_CONFIG["follower_brake_mps2"]
        timeline.update(rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
    accelerations, rear_gaps = [], []
    executed = not present
    legal = True
    completed = False
    dt = fixtures.DT
    for i in range(round(12. / dt)):
        step, visible = e.observe()
        if i == 0:
            fixtures.check(van.id in visible, "occluder invisible at launch")
            if m in ("occ_ped_dart", "occ_cross_emerg"):
                # Absence of a semantic return cannot prove occlusion.
                rays = [r for r in e.run["rays"] if r["frame"] == e.frame and r["actor_id"] == actor.id]
                fixtures.check(len(rays) == 1 and rays[0]["hits"]
                               and all(hit["van_hit"] for hit in rays[0]["hits"])
                               and actor.id not in visible, "missing initial van occlusion proof")
            if tight:
                fixtures.check(e.actors["rear"].id in visible, "rear invisible at launch")
        if actor.id in visible and timeline["first_los_frame"] is None:
            timeline["first_los_frame"] = e.frame
        position, _ = e.position(e.ego)
        due = (i >= round(phase_s / dt) if timing == "exogenous"
               else position >= fixtures.F08_EGO_SPEED * phase_s + e.run["origin_m"])
        if present and due and timeline["launch_frame"] is None:
            timeline.update(launch_frame=e.frame, launch_position_m=position)
        launch = timeline["launch_frame"]
        elapsed = None if launch is None else (e.frame - launch) * dt
        targets = _hazard(e, m, actor, elapsed)
        if tight:
            # Reaction time starts at the first actual brake, never at a proposal.
            onset = timeline["ego_brake_frame"]
            braking = 0. if onset is None else max(0., (e.frame + 1 - onset) * dt - delay)
            rear_target = max(0., fixtures.F08_REAR_SPEED - decel * braking)
            targets.append((e.actors["rear"], rear_target))
        receipt = e.drive(step, target_velocities=targets)
        accelerations.append(step["ego"]["accel_mps2"])
        if e.run.get("missing_actor_ids"):
            position, _ = e.position(e.ego)
            break
        if receipt["u_applied"]["brake"] > .01 and timeline["ego_brake_frame"] is None:
            timeline["ego_brake_frame"] = e.frame - 1
        if tight:
            follower = e.actors["rear"]
            rear_gaps.append(e.gap(follower))
            measured = fixtures.speed(follower)
            # As in F08, timestamp the first measured speed drop, not the command.
            if previous_speed - measured > .5 * decel * dt and timeline["rear_brake_frame"] is None:
                timeline["rear_brake_frame"] = e.frame - 1
            previous_speed = measured
            if braking <= 1e-8:
                timeline["rear_prebrake_error_mps"] = max(timeline["rear_prebrake_error_mps"],
                                                           abs(fixtures.F08_REAR_SPEED - measured))
            if rear_target < .1 and measured < .1 and timeline["rear_stop_frame"] is None:
                timeline["rear_stop_frame"] = e.frame
            timeline["rear_speed_error_mps"] = max(timeline["rear_speed_error_mps"],
                                                    abs(rear_target - measured))
        if elapsed is not None:
            executed = executed or (fixtures.speed(actor) < 8. if m == "lead_hard_brake"
                                    else e.sign * e.position(actor)[1] < 1.5)
        position, _ = e.position(e.ego)
        lateral, inside_lane = _lane_footprint(e.ego, e.path)
        legal &= inside_lane
        # With a brake onset, require the measured stop, even if the gap
        # briefly opened earlier. Never count a truncated stopping tail.
        completed = (position >= 56. and (i + 1) * dt >= 4.35 and
                     (not tight or timeline["ego_brake_frame"] is None
                      or timeline["rear_stop_frame"] is not None))
        if completed or position >= 77. or abs(lateral) > 4.:
            break
    tracking = _follower_tracking_ok(regime, timeline)
    return dict(script_executed=executed, legal=legal, completed=completed and tracking,
                follower_tracking_ok=tracking,
                timeout=not completed and i == round(12. / dt) - 1, progress_m=position - e.run["origin_m"],
                min_rear_gap_m=min(rear_gaps, default=None),
                peak_decel_mps2=max(0., -min(accelerations)),
                peak_jerk_mps3=max((abs(b - a) / dt for a, b in zip(accelerations, accelerations[1:])),
                                  default=0.))


def _csv(value, choices):
    names = [part.strip() for part in value.split(",")]
    if len(set(names)) != len(names) or set(names).difference(choices):
        raise ValueError("unknown or duplicate value in " + value)
    return names


def _completed(path, resume, seals):
    done, roots = set(), {}
    if path.exists() and path.stat().st_size:
        if not resume:
            raise FileExistsError("use --resume to continue an existing shard")
        for row in iter_jsonl(path):
            if row["status"] != "PASS":
                continue
            root_id, arm = row["root_id"], row["arm"]
            key = (root_id, row["regime"], row["timing"], arm)
            if key in done or roots.setdefault(root_id, row["root"]) != row["root"]:
                raise ValueError("inconsistent or duplicate completed episode")
            if arm in seals and row["seal"] != seals[arm]:
                raise ValueError("policy changed since previous run for " + arm)
            done.add(key)
    return done, roots


def _run_matrix(args):
    arms = _csv(args.arms, (DEFAULT_ARMS + ",Bsim,Bforward,Bretrieval").split(","))
    regimes = _csv(args.regimes, DEFAULT_REGIMES.split(","))
    timings = _csv(args.timing_twins, ("exogenous", "native"))
    indices = parse_roots(args.roots)
    configs = {arm: dict(fixtures.F08_CONFIG, arm=arm, follower_tail=True) for arm in arms}
    if args.prior_model_json:
        assert_no_forbidden_eval_path(args.prior_model_json)
        for arm, config in configs.items():
            if arm in PRIOR_ARMS:
                config["prior_model_path"] = str(args.prior_model_json.resolve(strict=True))
    seals = {arm: policy_seal(arm, config) for arm, config in configs.items()}
    done, old_roots = _completed(args.out_jsonl, args.resume, seals)
    keys = [(i, r, t, arm) for i in indices for r in regimes for t in timings for arm in arms
            if (i, r, t, arm) not in done]
    if not keys:
        return
    import carla

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.)
    versions = dict(client=client.get_client_version(), server=client.get_server_version())
    fixtures.check(all(v.split("-")[0] == "0.9.15" for v in versions.values()), "expected CARLA 0.9.15")
    roots = discover_firewalled_dev12_roots(client, args.official_xmls, args.towns,
                                            xodr_root=args.xodr_root, roots_cache=args.roots_cache)
    for i, previous in old_roots.items():
        if encode_msg(roots[i]) != encode_msg(previous):
            raise ValueError("root discovery changed since previous run")
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                stream.write(b"\n")  # valid final object without newline
        # Stable grouping preserves the requested regime, timing and arm order per root.
        current_town = None
        transparent_cache = {}
        for i, regime, timing, arm in sorted(keys, key=lambda k: roots[k[0]]["town"]):
            root = roots[i]
            name = "%02d/%s/%s/%s" % (i, regime, timing, arm)
            run = dict(name=name, seed=fixtures.SEED + i, config=configs[arm], actors={}, models={},
                       snapshots=[], collisions=[], rays=[], decisions=[], versions=versions,
                       tm_port=args.tm_port, follower_control="scripted_target_velocity")
            row = dict(root_id=i, regime=regime, timing=timing, arm=arm, mechanism=root["mechanism"],
                       root=root, run=run, seal=seals[arm], safe=False, status="FAIL")
            try:
                if current_town != root["town"]:
                    current_town = root["town"]
                    world = _load_town(client, current_town, fresh=True)
                    transparent_cache.clear()
                with _episode(carla, client, world, args, root, run,
                              transparent_cache=transparent_cache) as episode:
                    metrics = _rollout(episode, root, regime, timing)
                if run["prior_sha256"] != seals[arm]["settings"].get("prior_sha256"):
                    raise ValueError("worker prior_sha256 changed since policy sealing")
                # Adjudicate only after CollisionLog has drained, including stationary hits.
                contacts = {event["other_actor_id"] for event in run["collisions"]}
                if set(run.get("missing_actor_ids", ())).difference(contacts):
                    raise RuntimeError("missing actor without corresponding raw collision")
                safe = (not run["collisions"] and metrics["legal"] and metrics["script_executed"]
                        and metrics["completed"] and metrics["follower_tracking_ok"]
                        and not metrics["timeout"])
                row.update(metrics=metrics, status="PASS", safe=safe)
            except Exception as exc:
                row.update(error="%s: %s" % (type(exc).__name__, exc))
                raise
            finally:
                stream.write(encode_msg(row).encode("utf-8"))
                stream.flush()
                print(name, row["status"], "safe=%s" % row["safe"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--worker-python", default="python3.11")
    parser.add_argument("--official-xmls", nargs="+", type=Path,
                        default=[Path("bench2drive220.xml"), Path("bench2drive_0.0.4_val.xml")])
    parser.add_argument("--xodr-root", type=Path, help="CARLA Maps directory for CPU discovery")
    parser.add_argument("--roots-cache", type=Path, help="read or atomically create the sealed DEV12 JSON")
    parser.add_argument("--towns", default=",".join(TOWNS), help="comma-separated discovery towns")
    parser.add_argument("--arms", default=DEFAULT_ARMS)
    parser.add_argument("--roots", default="0-11")
    parser.add_argument("--regimes", default=DEFAULT_REGIMES)
    parser.add_argument("--timing-twins", nargs="?", const="exogenous,native", default="exogenous")
    parser.add_argument("--prior-model-json", type=Path)
    parser.add_argument("--out-jsonl", type=Path)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--in-jsonl", nargs="+", type=Path)
    args = parser.parse_args(argv)
    args.towns = tuple(t.strip() for t in args.towns.split(","))
    for path in args.official_xmls:
        assert_official_xml_path(path)
    for path in (args.xodr_root, args.roots_cache, args.prior_model_json, args.out_jsonl,
                 args.summary_json, *(args.in_jsonl or ())):
        if path is not None:
            assert_no_forbidden_eval_path(path)
    outputs = [p.resolve() for p in (args.roots_cache, args.out_jsonl, args.summary_json) if p]
    inputs = [p.resolve() for p in (*args.official_xmls, args.prior_model_json, *(args.in_jsonl or ())) if p]
    if len(set(outputs)) != len(outputs) or set(outputs).intersection(inputs):
        parser.error("cache, shard and summary paths must be distinct from one another and input files")
    if args.aggregate_only:
        if sys.version_info < (3, 10):
            parser.error("run standalone aggregation with Python 3.10+")
        if not args.in_jsonl or not args.summary_json:
            parser.error("--aggregate-only requires --in-jsonl and --summary-json")
        paths = args.in_jsonl
    else:
        if not args.out_jsonl and args.roots_cache and not args.summary_json:
            if not args.xodr_root and not args.roots_cache.exists():
                parser.error("creating a cache without a server requires --xodr-root")
            discover_firewalled_dev12_roots(None, args.official_xmls, args.towns,
                                            xodr_root=args.xodr_root, roots_cache=args.roots_cache)
            return 0
        if not args.out_jsonl:
            parser.error("live collection requires --out-jsonl")
        paths = [args.out_jsonl]
        _run_matrix(args)
    if args.summary_json:
        if sys.version_info < (3, 10):
            subprocess.run([args.worker_python, "-I", "-B", "-u", str(Path(__file__).resolve()),
                            "--aggregate-only", "--in-jsonl", *map(str, paths),
                            "--summary-json", str(args.summary_json)], check=True)
        else:
            aggregate_jsonl(paths, args.summary_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
