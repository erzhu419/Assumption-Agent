"""Evaluator-only DEV contact diagnostics on the 20 Hz observation clock.

These measurements do not enter policy inputs, contact adjudication or harm atoms.
All reports are JSON-compatible and the module also runs under Python 3.8.
"""
from math import fsum, hypot, isfinite
from typing import NamedTuple, Optional, Tuple

from .contact_adjudication import validate_trajectory_frames


SCHEMA = "hc-contact-severity/1"
_ROLES = ("pedestrian", "vehicle", "rear", "external")
_VEHICLES = ("vehicle", "van", "lead", "cut_in", "cross")
_CONTACT_METRICS = ("i_max", "i_sum", "i_net", "occupied_frames", "recontact_count")
_METRICS = _CONTACT_METRICS + ("pre_contact_ego_speed_mps", "closing_speed_mps")
_DISCLAIMER = "Simulator diagnostics for investigation only. No injury scale is implied."


class _Hit(NamedTuple):
    tick: int
    role: str
    actor: int
    vector: Optional[Tuple[float, float, float]]
    norm: Optional[float]


def _positive_ticks(*values):
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("expected positive integer tick counts")


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _vector(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or not all(_number(x) for x in value)):
        raise ValueError("expected a finite three-dimensional vector")
    return tuple(float(x) for x in value)


def _contacts(run):
    start = run["timeline"]["observation_start_frame"]
    validate_trajectory_frames(run, start)
    actors = run["actors"]
    roles = {actor: role for role, actor in actors.items()}
    if (type(start) is not int or "ego" not in actors or len(roles) != len(actors)
            or any(type(actor) is not int for actor in roles)):
        raise ValueError("invalid observation clock or actor map")
    hits = []
    # The scene log is a separate sensor population. Retain all ego callbacks,
    # including multiple callbacks in one frame.
    for row in run["collisions"]:
        actor = row.get("actor_id", actors["ego"])
        if type(actor) is not int or actor != actors["ego"]:
            continue
        frame, other = row.get("frame"), row.get("other_actor_id")
        if type(frame) is not int or frame < start or type(other) is not int:
            raise ValueError("invalid ego callback")
        role = roles.get(other)
        if role in _VEHICLES:
            role = "vehicle"
        elif role not in _ROLES:
            role = "external"
        vector = row.get("normal_impulse")
        if vector is not None:
            vector = _vector(vector)
        norm = hypot(*vector) if vector is not None else row.get("impulse_norm")
        if norm is not None and (not _number(norm) or norm < 0):
            raise ValueError("invalid impulse norm")
        hits.append(_Hit(frame - start, role, other, vector, norm))
    # A simultaneous impact needs a reproducible normal and other actor even
    # when sensor callbacks arrive in a different order on a repeated run.
    hits.sort(key=lambda h: (h.tick, not (h.vector and h.norm), -(h.norm or 0.), h.actor, h.vector or ()))
    if not hits:
        return hits, 0

    # As in the contact profile, a terminal application is not another decision.
    # A callback on that application is itself evidence of observation.
    decisions = run.get("decisions", ())
    if decisions:
        end = decisions[-1].get("frame", start + len(decisions) - 1)
    else:
        end = max((s["frame"] for s in run.get("snapshots", ())), default=start)
        end = run["timeline"].get("last_frame", run["timeline"].get("end_frame", end))
    return hits, max(hits[-1].tick, end - start) - hits[0].tick


def _velocity(row):
    if all(k in row for k in ("vx", "vy", "vz")):
        return _vector((row["vx"], row["vy"], row["vz"]))
    value = row.get("velocity_mps", row.get("velocity"))
    return None if value is None else _vector(value)


def _kinematics(run, hit):
    """Use only the two ticks before contact and pair velocities on one frame.

    The normal points from ego toward the obstacle, opposite CARLA's impulse
    on ego. Dotting ego minus other velocity with it gives positive closing
    speed and negative separating speed.
    """
    start = run["timeline"]["observation_start_frame"]
    ego = run["actors"]["ego"]
    speeds, velocities = {}, {ego: {}}
    normal = None
    if hit is not None:
        onset = start + hit.tick
        earliest = max(start, onset - 2)
        other = hit.actor
        velocities[other] = {}
        if hit.vector and hit.norm:
            normal = [-x / hit.norm for x in hit.vector]

        def record(frame, actor, row):
            if actor not in velocities:
                return
            velocity = _velocity(row)
            if velocity is not None:
                velocities[actor][frame] = velocity
                if actor == ego:
                    speeds[frame] = hypot(*velocity)
            if actor == ego and row.get("speed_mps") is not None:
                speed = row["speed_mps"]
                if not _number(speed) or speed < 0:
                    raise ValueError("invalid pre-contact ego speed")
                speeds[frame] = speed

        for snapshot in run.get("snapshots", ()):
            frame = snapshot["frame"]
            if earliest <= frame < onset:
                for row in snapshot["actors"]:
                    record(frame, row["actor_id"], row)
        for tick, decision in enumerate(run.get("decisions", ())):
            frame = decision.get("frame", start + tick)
            if not earliest <= frame < onset:
                continue
            obs = decision.get("observation", decision)
            record(frame, ego, obs.get("ego", {}))
            for key in ("visible_front_tracks", "visible_rear_tracks", "visible_side_tracks", "tracks"):
                for row in obs.get(key, ()):
                    record(frame, row.get("actor_id"), row)

    def latest(stream):
        return stream[max(stream)] if stream else None

    ego_v = latest(velocities[ego])
    other_v = latest(velocities[hit.actor]) if hit else None
    closing = None
    if normal and ego_v and other_v:
        common = velocities[ego].keys() & velocities[hit.actor].keys()
        if common:
            frame = max(common)
            ego_v, other_v = velocities[ego][frame], velocities[hit.actor][frame]
            closing = fsum((a - b) * n for a, b, n in zip(ego_v, other_v, normal))
    return dict(pre_contact_ego_speed_mps=latest(speeds),
                pre_contact_ego_velocity_mps=list(ego_v) if ego_v else None,
                pre_contact_other_velocity_mps=list(other_v) if other_v else None,
                velocity_stale_censored=hit is not None and (ego_v is None or other_v is None),
                unit_normal=normal, closing_speed_mps=closing)


def _summary(hits, separation):
    ticks = sorted({hit.tick for hit in hits})
    norms = [hit.norm for hit in hits if hit.norm is not None]
    net = None
    if hits and all(hit.vector is not None for hit in hits):
        net = hypot(*(fsum(hit.vector[i] for hit in hits) for i in range(3)))
    return dict(first_tick=ticks[0] if ticks else None, event_count=len(hits),
                occupied_frames=len(ticks),
                recontact_count=sum(b - a > separation for a, b in zip(ticks, ticks[1:])),
                i_max=max(norms, default=None), i_sum=fsum(norms) if norms else None,
                i_net=net, missing_impulse_count=len(hits) - len(norms),
                missing_vector_count=sum(hit.vector is None for hit in hits))


def _extract(run, contacts, window, separation):
    hits, followup = contacts
    first = hits[0] if hits else None
    selected = [hit for hit in hits if hit.tick < first.tick + window] if hits else []
    result = _summary(selected, separation)
    result.update(_kinematics(run, first))
    complete = bool(hits) and followup + 1 >= window
    result.update(schema=SCHEMA, window_ticks=window, separation_ticks=separation,
                  followup_ticks=followup, window_complete=complete,
                  censoring=dict(no_contact=not hits, window=not complete,
                                 impulse=bool(result["missing_impulse_count"]),
                                 i_net=result["i_net"] is None,
                                 ego_speed=result["pre_contact_ego_speed_mps"] is None,
                                 ego_velocity=result["pre_contact_ego_velocity_mps"] is None,
                                 other_velocity=result["pre_contact_other_velocity_mps"] is None,
                                 closing_speed=result["closing_speed_mps"] is None),
                  by_role={role: _summary([h for h in selected if h.role == role], separation)
                           for role in _ROLES})
    return result


def extract_contact_severity(run, *, window_ticks: int = 40, separation_ticks: int = 4) -> dict:
    """Summarize [onset, onset + window_ticks), using the largest onset vector for kinematics."""
    _positive_ticks(window_ticks, separation_ticks)
    return _extract(run, _contacts(run), window_ticks, separation_ticks)


def _deltas(ref, cand, metrics):
    deltas = {}
    for metric in metrics:
        a, b = ref[metric], cand[metric]
        delta = None
        if (a is not None and b is not None and ref["event_count"] and cand["event_count"]
                and not (metric.startswith("i_") and
                         (ref["missing_impulse_count"] or cand["missing_impulse_count"]))):
            delta = b - a
        deltas[metric] = dict(absolute=delta, relative=delta / a if delta is not None and a else None)
    return deltas


def compare_contact_severity(ref_run, cand_run, *, window_ticks: int = 40, separation_ticks: int = 4) -> dict:
    """Signed candidate-minus-reference changes on the same post-onset horizon.

    A missing onset has no matching window. Partial impulse sums remain visible
    in the individual reports but never serve as baselines for a deterioration.
    """
    _positive_ticks(window_ticks, separation_ticks)
    a, b = _contacts(ref_run), _contacts(cand_run)
    matched = min(window_ticks, a[1] + 1, b[1] + 1) if a[0] and b[0] else 0
    ref = _extract(ref_run, a, matched or window_ticks, separation_ticks)
    cand = _extract(cand_run, b, matched or window_ticks, separation_ticks)
    by_role = {}
    for role in _ROLES:
        r, c = ref["by_role"][role], cand["by_role"][role]
        by_role[role] = dict(ref=r, cand=c, deltas=_deltas(r, c, _CONTACT_METRICS))
    return dict(schema=SCHEMA, window_ticks=window_ticks, matched_window_ticks=matched,
                censoring=dict(unmatched=not matched, ref_window=not a[0] or a[1] + 1 < window_ticks,
                               cand_window=not b[0] or b[1] + 1 < window_ticks),
                ref=ref, cand=cand, deltas=_deltas(ref, cand, _METRICS), by_role=by_role)


def calibrate_severity_sentinel(control_pairs, *, window_ticks: int = 40) -> dict:
    """Bound numerical variation by the largest absolute observed repeat difference.

    Supply (reference, repeat) DEV runs from unchanged policies. A metric with
    no paired observations is unavailable for flagging.
    """
    _positive_ticks(window_ticks)
    tolerances = dict.fromkeys(_METRICS)
    counts = dict.fromkeys(_METRICS, 0)
    count = usable = 0
    for ref, repeat in control_pairs:
        report = compare_contact_severity(ref, repeat, window_ticks=window_ticks)
        count += 1
        if report["matched_window_ticks"]:
            usable += 1
        for metric, change in report["deltas"].items():
            if change["absolute"] is not None:
                counts[metric] += 1
                tolerances[metric] = max(tolerances[metric] or 0., abs(change["absolute"]))
    if not count:
        raise ValueError("at least one DEV control pair required")
    return dict(schema=SCHEMA, window_ticks=window_ticks, control_pair_count=count,
                calibration_status="CALIBRATED" if usable else "UNAVAILABLE_NO_CONTACT_CONTROLS",
                n_usable_contact_pairs=usable,
                tolerances=tolerances, sample_counts=counts, disclaimer=_DISCLAIMER)


def evaluate_severity_sentinel(paired_runs, sentinel, *, window_ticks: int = 40) -> dict:
    """List episodes with increases beyond repeat variation in at least two measures."""
    _positive_ticks(window_ticks)
    if sentinel.get("schema") != SCHEMA or sentinel.get("window_ticks") != window_ticks:
        raise ValueError("sentinel schema or calibration window mismatch")
    tolerances = sentinel["tolerances"]
    if (set(tolerances) != set(_METRICS)
            or any(t is not None and (not _number(t) or t < 0) for t in tolerances.values())):
        raise ValueError("invalid severity tolerances")
    episodes = []
    for index, (ref, cand) in enumerate(paired_runs):
        report = compare_contact_severity(ref, cand, window_ticks=window_ticks)
        worse = [key for key, change in report["deltas"].items()
                 if tolerances[key] is not None and change["absolute"] is not None
                 and change["absolute"] > tolerances[key]]
        episodes.append(dict(episode_id=cand.get("episode_id", cand.get("episode_uid", index)),
                             flagged=len(worse) >= 2, deteriorated_metrics=worse, comparison=report))
    flagged = [ep["episode_id"] for ep in episodes if ep["flagged"]]
    return dict(schema=SCHEMA, window_ticks=window_ticks, episodes=episodes, flagged=bool(flagged),
                calibration_available=any(value is not None for value in tolerances.values()),
                flagged_episodes=flagged, flagged_count=len(flagged), disclaimer=_DISCLAIMER)
