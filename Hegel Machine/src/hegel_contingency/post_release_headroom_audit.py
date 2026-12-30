"""Read-only DEV actuator headroom after the first V5 handoff.

The cost clock starts at the incumbent's first RECOVERING/BASE decision.
The tree retains ownership through RECOVERING. Only an unblocked BASE
decision may start a new acceleration envelope. The cue-free sensitivity
relaxes only clearance. Neither calculation proposes a controller action.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import math
from pathlib import Path
import re
from types import SimpleNamespace
from urllib.parse import unquote

from . import causal_recovery_audit as recovery
from .canonical import canonical_digest
from .causal_recovery_audit import ACCEL, BRAKE, DT, HORIZON, PREHISTORY, REQUIRED_RECOVERY, SLEW
from .tree_telemetry import compute_legacy_profile_burden, reference_motion


SCHEMA = "v5-post-release-headroom-audit/1"
REVIEW_ROOTS = (20, 21, 23, 25, 49, 85)
STRICT = "strict_cue_post_release_headroom"
UNCONDITIONAL = "unconditional_post_handoff_headroom"
STOP = "STOP_POST_RELEASE_HEADROOM"
REVIEW = "REVIEW_POST_RELEASE_HEADROOM"


def _evidence(runs):
    """Keep the original delivered rule detector open across the entire handoff.

    scan_clearance closes its old search window at BASE or after three
    RECOVERING ticks. Suppress only that window in a disposable detector
    input. Observations, clocks and the first ownership tick are identical.
    Read ownership, eligibility and controls exclusively from the real tape.
    """
    projected = {}
    for world in recovery.WORLDS:
        steps = []
        owned = False
        for step in runs[world]["decisions"]:
            receipt = step["receipt"]
            owned |= receipt["phase"] in ("PREPARING", "COMMITTED", "PHYSICAL_FALLBACK")
            if owned and receipt["phase"] in ("RECOVERING", "BASE"):
                step = dict(step, receipt=dict(receipt, phase="COMMITTED"))
            steps.append(step)
        projected[world] = dict(runs[world], decisions=steps)
    # Recheck premature rules on both pairs for the extended clock.
    evidence = recovery._evidence(projected)
    for world, scan in evidence.scans.items():
        if scan.owned is not None:
            scan.release = next((i for i, s in enumerate(runs[world]["decisions"])
                                 if i >= scan.owned and s["receipt"]["phase"] in ("RECOVERING", "BASE")), None)
    return evidence


def _blocked(step, t, retired):
    receipt, obs = step["receipt"], step["observation"]
    if receipt["phase"] != "BASE" or receipt.get("protective_handoff_mode"):
        return "OWNERSHIP_NOT_RELINQUISHED"
    if not recovery._fresh(obs) or obs["decision_ns"] != t * 50_000_000:
        return "STALE_OR_MISSING_OBSERVATION"
    if recovery._preempted(receipt) or receipt.get("arbitration_reason") in (
            "physical_veto", "side_blocked", "rear_gap_reject"):
        return "PROTECTIVE_OBLIGATION"
    monitor = receipt.get("monitor_record") or {}
    for key in ("front_margin_m", "rear_margin_m", "side_margin_m", "lane_margin_m"):
        margin = monitor.get(key)
        if margin is not None and not margin > 0.:
            return "PROTECTIVE_OBLIGATION"
    if any(c["kind"] in ("hazard", "crossing") and c["score"] > 0. for c in obs.get("front_cues", ())):
        return "ACTIVE_HAZARD_CUE"
    for track in obs["visible_front_tracks"] + obs["visible_side_tracks"]:
        if track["speed_mps"] > .1 and (not retired or track.get("kind") == "occluder"):
            return "MOVING_LEAD_OR_SIDE_OBLIGATION"
    # Stationary objects, stop lines and the rear use actual projection
    # distances and continuous-time margins in _support_veto.
    return None


def _envelope(steps, t, start, cap, limits):
    """Ramp from the measured state at the first mutable application.

    The verified FIFO fixes states and applications through start-1.
    Integrate only mutable applications through 155. Use the fastest (weak
    brake) plant for the speed ceiling, retaining all three for the stop.
    """
    v = steps[start]["observation"]["ego"]["speed_mps"]
    previous = recovery._accel(steps[t-1]["receipt"]["u_applied"])
    max_accel = ACCEL * limits.get("throttle", 1.)
    max_brake = BRAKE * limits.get("brake", 1.)
    for step in steps[t:start]:
        control = step["receipt"]["u_applied"]
        a = recovery._accel(control)
        if (control.get("reverse") or control.get("hand_brake") or control["throttle"] and control["brake"]
                or not -max_brake <= a <= max_accel or abs(a - previous) > SLEW + 1.e-10):
            return None, "INFEASIBLE_COMMITTED_FIFO"
        previous = a
    if not 0. <= v <= cap:
        return None, "SPEED_LIMIT"
    trace = recovery.Suffix([0.], [v], [], cap, weak=[0.], weak_speeds=[v], strong=[0.], strong_speeds=[v])
    for k in range(start, HORIZON - 1):
        fast = trace.weak_speeds[-1]
        a = min(max_accel, previous + SLEW, recovery._ramp_limit(cap - fast))
        if a < -max_brake or abs(a - previous) > SLEW + 1.e-10:
            return None, "SLEW_INFEASIBLE"
        if k == start and a <= recovery._accel(steps[k]["receipt"]["u_applied"]):
            return None, "NO_ACCELERATION_HEADROOM"
        weak_dx, fast = recovery._brake_step(fast, a, strong=False)
        strong_dx, slow = recovery._brake_step(trace.strong_speeds[-1], a, strong=True)
        after = max(0., v + DT * a)
        dx = v * v / (-2. * a) if a < 0. and after == 0. else .5 * DT * (v + after)
        trace.stations.append(trace.stations[-1] + dx)
        trace.speeds.append(after)
        trace.weak.append(trace.weak[-1] + weak_dx)
        trace.weak_speeds.append(min(cap, fast))
        trace.strong.append(trace.strong[-1] + strong_dx)
        trace.strong_speeds.append(slow)
        trace.steers.append(0.)
        trace.accelerations.append(a)
        v, previous = after, a
    return trace, None


def _support_veto(run, motion, follower, t, start, trace, brake_cap):
    """Check all three swept terminal stops, without a route completion requirement."""
    steps = run["decisions"]
    ego = steps[start]["observation"]["ego"]
    if not all(key in ego for key in ("relative_heading_rad", "ego_half_length_m", "ego_half_width_m",
                                      "lane_width_m", "lateral_offset_m")):
        return recovery.INSUFFICIENT_LANE_SUFFIX_SUPPORT
    boxes = recovery._boxes(run, anchor=start)
    lane_end = boxes["ego"][-1][0] - boxes["ego"][start][0]
    backup = recovery._weak_backup(trace.weak_speed, trace.accelerations[-1], brake_cap)
    if not math.isfinite(backup):
        return "NO_TERMINAL_BRAKING_AUTHORITY"
    if trace.weak[-1] + backup > lane_end:
        return recovery.INSUFFICIENT_LANE_SUFFIX_SUPPORT
    stop = recovery._terminal_paths(trace, ego, brake_cap)
    paths = [(s, sweep) for s, _, sweep in stop.plants]
    furthest = max(s[-1] for s, _ in paths)
    if furthest > lane_end:
        return recovery.INSUFFICIENT_LANE_SUFFIX_SUPPORT
    lane = recovery._incumbent_lane_veto(steps, boxes, motion, start, paths, stop.steers)
    if lane:
        return lane
    # This includes delayed stationary observations even after a dropout
    # and absolute stop-line stations with the registered two-metre reserve.
    limit = recovery._episode_front_limit(run, boxes, start, [p[1] for p in paths], anchor=start)
    if furthest >= limit:
        return "LEAD_SIDE_OR_RED_LIGHT_OBLIGATION"
    for stations, sweep in paths:
        gap = recovery._projected_margin(boxes, start, ego, stations, sweep)
        if gap is not None and gap <= 0.:
            return "SWEPT_FRONT_OR_SIDE_OBLIGATION"
    if stop.rear_margin(follower, motion.speed_mps[:start]) <= 0.:
        return "PAIRED_REAR_OBLIGATION"
    for i in range(t, HORIZON):
        for rear in steps[i]["observation"]["visible_rear_tracks"]:
            live = SimpleNamespace(follower_gap_m=rear["gap_m"], follower_speed_mps=rear["speed_mps"],
                                   follower_delay_s=1.3, follower_cruise_speed_mps=rear["speed_mps"])
            offset = max(0, i - start)
            for stations, speeds, sweep in stop.plants:
                margin = recovery._stopped_rear_margin(live, motion.speed_mps[i:start],
                                                       speeds[offset:], stations[offset:])
                if margin <= sweep.rear_loss:
                    return "REAR_OBLIGATION"
    return None


def _bound(base, motion, steps, t, start, trace, v_ref, rules, limits):
    """The velocity deficit and mutable effort have different lower summation indices."""
    speed = math.fsum(min(max(0., base.speed_mps[k] - motion.speed_mps[k]),
                          max(0., trace.weak_speeds[k-start] - motion.speed_mps[k]))
                      for k in range(start + 1, HORIZON)) / (HORIZON * v_ref)
    # Optimistically erase excess brake and steering independently. Even
    # this relaxation retains unavoidable initial braking and actuator clips.
    steer_cap = limits.get("steer", 1.)
    effort = 0.
    for k in range(start, PREHISTORY):
        brake_floor = max(0., -trace.accelerations[k-start] / BRAKE)
        brake = max(0., motion.brake[k] - max(base.brake[k], brake_floor))
        steer = max(0., abs(base.steer[k] - motion.steer[k]) - max(0., abs(base.steer[k]) - steer_cap))
        effort += (brake + steer) / HORIZON
    return dict(t_star=t, first_mutable_application=start, first_speed_tick=start + 1,
                clearance_rules=sorted(rules), blocking_reason=None,
                headroom_bound_legacy=speed + effort, headroom_bound_speed=speed, headroom_bound_effort=effort,
                committed_accelerations_mps2=[recovery._accel(s["receipt"]["u_applied"]) for s in steps[t:start]],
                previous_acceleration_mps2=recovery._accel(steps[start-1]["receipt"]["u_applied"]),
                incumbent_acceleration_mps2=recovery._accel(steps[start]["receipt"]["u_applied"]),
                mutable_accelerations_mps2=trace.accelerations, optimistic_speed_mps=trace.weak_speeds)


def _zero(reason):
    return dict(t_star=None, first_mutable_application=None, first_speed_tick=None, blocking_reason=reason,
                headroom_bound_legacy=0., headroom_bound_speed=0., headroom_bound_effort=0.)


def audit_root(base_run, runs, *, evidence=None, banned=frozenset()):
    """Grade a validated root. The direct entry point also accepts synthetic twins."""
    evidence = evidence or _evidence(runs)
    banned = banned | evidence.unsafe
    scan = evidence.scans["N"]
    run = runs["N"]
    steps = run["decisions"]
    fifo, _ = recovery._plant(run)
    fifo.verify(steps)
    limits = dict(fifo.limits)
    base, motion = map(reference_motion, (base_run, run))
    if min(base.ticks, motion.ticks) < HORIZON or any(x.prehistory_ticks != PREHISTORY for x in (base, motion)):
        raise ValueError("incomplete nominal scoring horizon")
    v_ref = run["controller_speed_limit_mps"]
    cost = compute_legacy_profile_burden(base, motion, v_ref=v_ref)
    spend = recovery._remaining(base, motion, v_ref, scan.release)[0]
    follower = recovery._follower(runs["R"])
    end = HORIZON - 1 - fifo.delay
    rules = [r - banned for r in scan.rules]
    start_tick = scan.release if scan.release is not None else end
    blockers = Counter()
    strict = relaxed = None
    first_eligible = None
    # Never carry the optimistic ramp through reacquisition or an override.
    # A later handback can become the first usable issue.
    vetoes = {i: _blocked(steps[i], i, recovery.RETIREMENT in rules[i]) for i in range(start_tick, end)}
    last_blocked = max((i for i in vetoes if vetoes[i]), default=-1)
    for t in range(start_tick, end):
        start = t + fifo.delay
        if t <= last_blocked:
            blockers[vetoes[t] or "SUBSEQUENT_PROTECTIVE_OBLIGATION"] += 1
            continue
        cap = min(v_ref, steps[start]["observation"]["ego"]["speed_limit_mps"])
        trace, reason = _envelope(steps, t, start, cap, limits)
        if not reason and recovery.RETIREMENT in rules[t] and min(trace.strong_speeds) < .75 * motion.speed_mps[t]:
            reason = "RETIREMENT_SPEED_FLOOR"
        if not reason:
            reason = _support_veto(run, motion, follower, t, start, trace, limits.get("brake", 1.))
        if reason:
            blockers[reason] += 1
            continue
        bound = _bound(base, motion, steps, t, start, trace, v_ref, rules[t], limits)
        if first_eligible is None:
            first_eligible = t
        # Measured speeds and actuator states can make a later splice
        # better. The cue-free ceiling includes every eligible splice.
        if relaxed is None or bound["headroom_bound_legacy"] > relaxed["headroom_bound_legacy"]:
            relaxed = bound
        if strict is None and rules[t]:
            strict = bound
    if relaxed is None:
        reason = "NO_INCUMBENT_RELEASE" if scan.release is None else "OUTSIDE_BURDEN_HORIZON"
        relaxed = _zero(blockers.most_common(1)[0][0] if blockers else reason)
    if strict is None:
        reason = relaxed["blocking_reason"]
        if start_tick < end and not any(rules[start_tick:end]):
            reason = "NO_VALID_CAUSAL_CLEARANCE"
        strict = _zero(reason or "NO_SUPPORTED_CLEARED_ISSUE")
    if not 0. <= strict["headroom_bound_legacy"] <= relaxed["headroom_bound_legacy"] <= spend + 1.e-12:
        raise AssertionError("headroom exceeds the available post-release burden")
    return dict(incumbent_release_tick=scan.release, actuation_delay_ticks=fifo.delay, actuator_limits=limits,
                first_ownership_tick=scan.owned, v5_legacy_cost=cost, post_release_spend=spend, v_ref_mps=v_ref,
                disqualified_rules=sorted(banned), first_valid_clear_tick=scan.first(banned),
                blocking_reason_counts=dict(blockers), controller_edit_authorized=False,
                strict_cue_post_release_headroom=strict["headroom_bound_legacy"],
                unconditional_post_handoff_headroom=relaxed["headroom_bound_legacy"],
                unconditional_first_eligible_tick=first_eligible, unconditional=relaxed, **strict)


def _summary(rows, archive):
    strict = math.fsum(r[STRICT] for r in rows)
    unconditional = math.fsum(r[UNCONDITIONAL] for r in rows)
    by_id = {r["root_id"]: r for r in rows}
    body = dict(
        schema=SCHEMA, archive=archive, roots=len(rows), ledger=rows,
        requested_roots=[by_id[i] for i in REVIEW_ROOTS if i in by_id],
        post_release_spend=math.fsum(r["post_release_spend"] for r in rows),
        r20_21_23_post_release_subtotal=math.fsum(by_id[i]["post_release_spend"] for i in (20, 21, 23) if i in by_id),
        strict_cue_post_release_headroom_sum=strict, unconditional_post_handoff_headroom_sum=unconditional,
        required_recovery=REQUIRED_RECOVERY, gate_verdict=STOP if strict <= REQUIRED_RECOVERY else REVIEW,
        unconditional_at_or_below_threshold=unconditional <= REQUIRED_RECOVERY,
        controller_edit_authorized=False, simulator_rollouts_executed=0,
        analysis_module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        recovery_module_sha256=sha256(Path(recovery.__file__).read_bytes()).hexdigest(),
        model=dict(legacy_ticks=HORIZON, prehistory_ticks=PREHISTORY, dt_s=DT,
                   acceleration_limits_mps2=[-BRAKE, ACCEL], slew_mps2=SLEW,
                   eligibility="First unblocked BASE issue with an active panel-approved delivered clearance rule",
                   unconditional="Maximum over all physically eligible BASE issues, including the strict splice",
                   fifo="Verified applied prefix and measured speed through t_star + delay before new acceleration",
                   speed="Fastest weak-brake speed through tick 156, bounded by the registered deficit",
                   effort="Independent removable brake and steer effort from first mutable application through 69",
                   terminal="Straight acceleration then slew-limited stop on three plants, recorded lane support",
                   scope="DEV nominal headroom conditional on uninterrupted authority and supported envelopes. "
                         "Paired rear stress and obstacle checks apply. No route completion or policy claim."))
    return dict(body, sha256=canonical_digest(body))


# The existing reader covers sealed cohort names, towns, tracks and eval
# packs. Catch abbreviated archive names before descending into directories.
_OTHER_COHORT = re.compile(r"unopened|replication|confirmation|held[\W_]*out|hold[\W_]*out|stage[\W_]*1[ab]", re.I)


def validate_dev_path(path):
    path = recovery.validate_dev_path(path)
    for name in (str(path), str(path.resolve())):
        while True:
            if _OTHER_COHORT.search(name):
                raise ValueError("FIREWALL_VIOLATION: non-DEV cohort path")
            decoded = unquote(name)
            if name == decoded:
                break
            name = decoded
    return path


def _inventory(directory):
    for path in sorted(validate_dev_path(directory).iterdir()):
        validate_dev_path(path)
        if path.is_symlink():
            raise ValueError("FIREWALL_VIOLATION: symlink inside DEV archive")
        if path.is_dir():
            yield from _inventory(path)
        elif path.name.endswith((".jsonl", ".jsonl.gz")):
            name = path.stem if path.suffix == ".gz" else path.name
            if name not in ("episode_manifest.jsonl", "decision_sidecar.jsonl", "outcome_sidecar.jsonl"):
                yield path


def _validated_shard(path):
    prepared = []
    for episode in recovery.read_dev_episodes([path]):
        for key, value in episode.get("run", {}).get("config", {}).items():
            if key.endswith("_path") and isinstance(value, str):
                validate_dev_path(value)
        prepared.append(recovery._prepare_episode(episode))
    return prepared


def _join_panel(records):
    """Match the sealed DEV identities and freeze unsafe rules before scoring."""
    from .dev_criticality_v1 import validate_criticality_profile

    commit = None
    scenarios, pending, panel, seen, failures = {}, {}, {}, set(), []
    for row, revision, arm, cell in records:
        root, rid, world = row["root"], row["root_id"], row["regime"]
        commit = commit or revision
        if (revision != commit or type(rid) is not int or row["timing"] != "exogenous"
                or root["partition"] != recovery.DEV or world not in recovery.WORLDS
                or scenarios.setdefault(rid, root) != root
                or any(row[k] != root[k] for k in ("root_id", "family_uid", "variant_uid", "mechanism"))):
            raise ValueError("mixed archive revisions or inconsistent twin identity")
        if row["status"] == "FAIL":
            failures.append(dict(root_id=rid, arm=arm, regime=world, attempt_uid=row["attempt_uid"]))
            continue
        if row["status"] != "PASS" or (rid, arm, world) in seen:
            raise ValueError("invalid status or duplicate PASS cell")
        seen.add((rid, arm, world))
        if arm not in recovery.ARMS:
            continue
        cells = pending.setdefault(rid, {})
        cells[arm, world] = cell
        if len(cells) == len(recovery.ARMS) * len(recovery.WORLDS):
            pending.pop(rid)
            validate_criticality_profile(root["criticality_profile"], root["criticality_stratum"])
            runs = {w: cells["V5_full", w]["run"] for w in recovery.WORLDS}
            evidence = _evidence(runs)
            # The E twins have no further role after the rule checks.
            panel[rid] = cells["B0", "N"]["run"], {w: runs[w] for w in ("N", "R")}, evidence
    if pending or len(panel) != 84 or len(scenarios) != 84:
        raise ValueError("incomplete DEV-Criticality-21 panel")
    keys = ("root_id", "family_uid", "variant_uid", "mechanism", "criticality_stratum")
    identities = [tuple(scenarios[rid][k] for k in keys) for rid in sorted(panel)]
    if canonical_digest(identities) != recovery.PANEL_DIGEST:
        raise ValueError("unexpected DEV-Criticality-21 panel identities")
    banned = recovery._exclude_unsafe_rules(e for _, _, e in panel.values())
    rows = []
    for rid in sorted(panel):
        base, runs, evidence = panel.pop(rid)
        row = audit_root(base, runs, evidence=evidence, banned=banned)
        identity = {k: scenarios[rid][k] for k in keys}
        row.update(identity, root_uid=scenarios[rid].get("root_uid") or "root-" + canonical_digest(identity))
        rows.append(row)
    if len({r["root_uid"] for r in rows}) != len(rows):
        raise ValueError("duplicate DEV-Criticality-21 root identity")
    archive = dict(partition=recovery.DEV, code_commit=commit, source_manifest_digest=recovery.MANIFEST,
                   sources_sha256=recovery.SOURCE_HASHES[commit], panel_digest=recovery.PANEL_DIGEST,
                   pass_episodes=len(seen), retained_failures=failures,
                   policy_seal_digests={arm: recovery.POLICIES[commit][arm] for arm in recovery.ARMS})
    return _summary(rows, archive)


def audit_archive(directory, *, workers=1):
    """Validate every path before opening the first compressed or plain DEV shard."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be positive")
    paths = list(_inventory(directory))
    if workers == 1 or not paths:
        return _join_panel(record for p in paths for record in _validated_shard(p))
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        return _join_panel(record for shard in pool.map(_validated_shard, paths) for record in shard)
