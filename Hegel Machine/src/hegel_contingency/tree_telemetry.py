"""CARLA evaluator records. Only the decision record contains policy telemetry.

This module is also loaded by Python 3.8. Keep worker-only imports out of it.
Builders accept matrix rows or the corresponding fields as keyword arguments.
Missing optional measurements stay null, including tree data on legacy arms.
"""
from copy import deepcopy
from math import ceil, fsum, inf, isclose, isfinite
from typing import Any, Mapping
from uuid import uuid4

from .canonical import canonical_digest
from .ipc_protocol import make_packet_digest
from .tree_identity import canonical_leaf_uid


HZ = 20
DT = 1. / HZ
leaf_uid = canonical_leaf_uid
JOIN_KEYS = ("episode_uid", "attempt_uid", "family_uid", "corridor_uid", "variant_uid", "twin_uid")
_COMPONENTS = ("revision", "policy", "tree", "parent", "prior", "support", "feature_catalog",
               "follower_model", "source_manifest")
_DECISION_FIELDS = (
    "history_ready", "history_valid_count", "bound", "snapshot", "occluder_sign",
    "node_path", "leaf_uid", "owner_leaf", "route_status", "mask", "leaf_support_state",
    "trigger_status", "w_wait_full", "rear_margin_m", "emergency_active",
    "monitor_record", "continuation_mode", "physically_feasible",
    "diagnostic_scope", "j_base", "j_imm", "j_000", "j_025", "j_050", "vop_b0", "vop_d",
    "front_prior_score", "raw_shrinkage", "hard_stop_rear_gap_m", "rear_feasible",
    "u_base", "u_proposed", "u_selected", "u_applied", "arbitration_reason", "plan_ms",
    "observation_digest", "controller_memory_digest", "decision_state_digest", "settings_digest",
    "front_history_digest", "trace_digest", "guard_state", "command_guard_state", "trigger_activate",
    "trigger_reason", "selected_contract_id", "phase",
)
_WAIT_FIELDS = (
    "wait_mode", "j_imm_full", "library_complete", "full_wait_utility", "masked_wait_utility",
    "executable_wait_utility", "phantom_wait_gap", "best_wait_policy_id", "best_wait_contract_id",
    "best_wait_delay_s", "best_wait_utility", "best_wait_allowed_by_leaf",
    "best_immediate_masked_id", "best_immediate_masked_utility",
)
_OUTCOME_FIELDS = (
    "launch_frame", "first_los_frame", "ego_brake_frame", "rear_brake_frame", "rear_stop_frame",
    "prehistory_ready_frame", "min_rear_gap_m", "follower_cohort", "follower_tracking_ok",
    "rear_response_delay_s", "rear_speed_error_mps", "rear_prebrake_error_mps",
    "posted_speed_limit_mps", "controller_speed_limit_mps", "completed", "script_executed",
    "timeout", "legal", "progress_m", "peak_decel_mps2", "peak_jerk_mps3", "status", "safe", "error",
)


def _first(key, *sources):
    return next((source[key] for source in sources if key in source), None)


def _join(manifest):
    ids = {key: manifest[key] for key in JOIN_KEYS}
    if not all(isinstance(value, str) and value.strip() for value in ids.values()):
        raise ValueError("expected six nonempty telemetry identifiers")
    return ids


def build_episode_manifest(row=None, *, attempt_uid=None, track="S", **fields):
    """Bind a logical run to its inputs. Generate a fresh attempt ID on each retry.

    Prefer the crossed manifest's existing lineage. On legacy roots derive it
    from geometry and mechanism, independently of arm, timing, regime and result.
    """
    row = dict(row or {}, **fields)
    root, run, seal = row.get("root", {}), row.get("run", {}), row.get("seal", {})
    settings = seal.get("settings", run.get("config", {}))
    sources = (row, root, seal, settings, run)
    manifest = dict(schema="hc-episode-manifest/1", track=row.get("track", track),
                    code_commit=seal.get("code_commit"))
    for key in ("mechanism", "regime", "timing", "seed", "arm", "partition", "follower_cohort",
                "prehistory_s", "library_version", "rear_mode", "clean_projection", "action_consistent"):
        manifest[key] = _first(key, *sources)
    for key in ("monitor_version", "conditional_recovery"):
        if key in settings:
            manifest[key] = settings[key]
    for component in _COMPONENTS:
        key = component + "_digest"
        manifest[key] = _first(key, *sources) or _first(component + "_sha256", *sources)
    if manifest["support_digest"] is None:
        manifest["support_digest"] = _first("leaf_support_sha256", *sources)
    if manifest["revision_digest"] is None:
        manifest["revision_digest"] = manifest["code_commit"]
    if manifest["policy_digest"] is None and seal:
        manifest["policy_digest"] = make_packet_digest(seal)
    hashes = seal.get("sources", {})
    if manifest["follower_model_digest"] is None and "follower_control" in run:
        model = {key: value for key, value in settings.items() if key.startswith("follower_")}
        model.update(follower_control=run["follower_control"], cohort=manifest["follower_cohort"],
                     source=hashes.get("run_carla_dev12_matrix.py"),
                     response_delay_s=run.get("follower_response_delay_s"))
        manifest["follower_model_digest"] = make_packet_digest(model)
    if manifest["feature_catalog_digest"] is None:
        manifest["feature_catalog_digest"] = hashes.get("tree_schema.py", hashes.get("locus_features.py"))

    geometry = dict(town=root.get("town"), route=root.get("route"), sign=root.get("sign"))
    if geometry["route"] is None:
        geometry["root_id"] = _first("root_id", row, root)
    corridor = _first("corridor_uid", row, root) or make_packet_digest(geometry)
    family = _first("family_uid", row, root) or make_packet_digest(dict(corridor=corridor))
    variant = _first("variant_uid", row, root) or make_packet_digest(
        dict(corridor=corridor, mechanism=manifest["mechanism"], variant=root.get("variant")))
    twin = _first("twin_uid", row, root) or make_packet_digest(dict(variant=variant))
    manifest.update(family_uid=family, corridor_uid=corridor, variant_uid=variant, twin_uid=twin)
    manifest["episode_uid"] = row.get("episode_uid") or make_packet_digest(manifest)
    if attempt_uid is None:
        attempt_uid = row.get("attempt_uid", uuid4().hex)
    manifest["attempt_uid"] = attempt_uid
    _join(manifest)
    return manifest


def control_diverged(applied, base):
    """Ignore automatic shifts and CARLA's float32 VehicleControl rounding (<= 2^-24 rel)."""
    return (any(not isclose(applied[k], base[k], rel_tol=5e-7, abs_tol=1e-8)
                for k in ("throttle", "brake", "steer"))
            or any(applied.get(k, False) != base.get(k, False) for k in ("hand_brake", "reverse")))


def control_diverged_v44(left, right):
    """Compare arms on exactly the non-gear channels committed by PhysicalPrefixV44."""
    return (any(left[k] != right[k] for k in ("throttle", "brake", "steer"))
            or any(left.get(k, False) != right.get(k, False)
                   for k in ("reverse", "hand_brake", "manual_gear_shift")))


def control_diverged_v4(applied, base, *, exact=False) -> dict:
    """Compare raw decisions, receipts or bare controls with a separate gear channel.

    A bare command represents both selection and actuation. With feedback receipts,
    only an explicit selection can establish a policy change.
    """
    left, right = (d.get("receipt", d) for d in (applied, base))
    a, b = (r.get("u_applied", r) for r in (left, right))
    sa, sb = (r.get("u_selected") if "u_applied" in r else r for r in (left, right))
    if (sa is None) != (sb is None):
        raise ValueError("unpaired selected commands")
    if any("gear" in u and type(u["gear"]) is not int for u in (a, b)):
        raise ValueError("invalid applied gear")
    differs = control_diverged_v44 if exact else control_diverged
    return dict(policy_command_diverged=sa is not None and differs(sa, sb),
                physical_applied_diverged=differs(a, b),
                transmission_gear_diverged=a.get("gear") != b.get("gear"))


def append_front_observation_v44(history, step, *, require_fresh=True):
    """Mirror the worker's two-second window of delivered front observations."""
    ns = step["decision_ns"]
    if not require_fresh or any(p["sensor"] == "front" and p["capture_ns"] == ns for p in step["packets"]):
        history.append((ns, dict(visible_front_tracks=step["visible_front_tracks"], front_cues=step["front_cues"])))
    while history and history[0][0] < ns - 2_000_000_000:
        history.pop(0)


_EMPTY_FRONT_V44 = canonical_digest([])


def observation_feedback_v44(decisions):
    """Yield the pre-actuation observation and post-feedback memory on a common clock."""
    history = []
    plain_pid = None
    for step in decisions:
        receipt = step.get("receipt", step)
        observation = step.get("observation")
        before = canonical_digest((observation, _first("observation_digest", receipt, step),
                                   _first("feedback_state", receipt, step)))
        memory = receipt.get("controller_memory_digest")
        front = receipt.get("front_history_digest")
        # B0 and non-predictive B0_emg omit front history from their PID
        # seal. Reconstruct the extended encoding from this arm's own input
        # so the same commitment works against every predictive peer.
        if plain_pid is None:
            # This is an episode-wide encoding, even if the predictive window later expires.
            plain_pid = receipt.get("arm") in ("B0", "B0_emg") and front == _EMPTY_FRONT_V44
        if plain_pid and front == _EMPTY_FRONT_V44 and memory and observation and "packets" in observation:
            append_front_observation_v44(history, observation)
            front = canonical_digest(history)
            memory = canonical_digest(dict(planner=memory, front_history_digest=front))
        yield before, (memory, front)


def observation_feedback_digest_v44(sequence, *, tick=None):
    """At an applied difference include its observation but exclude its resulting feedback."""
    if tick is None:
        return canonical_digest(sequence)
    return canonical_digest((*sequence[:tick], (sequence[tick][0], None)))


def classify_trace_divergence_v4(base_decisions, cand_decisions, *, common_primary_tick=None,
                                 observation_sequences=None, exact=False) -> dict:
    """Compare aligned 20 Hz decisions on their relative observation clocks.

    Decision d generates applied frame d+1. Observation differences precede
    command changes on that decision. PID feedback follows actuation and can
    itself be a consequence of a command or gear change.
    """
    if common_primary_tick is not None and (type(common_primary_tick) is not int or common_primary_tick < 0):
        raise ValueError("invalid common primary tick")
    paired = min(len(base_decisions), len(cand_decisions))
    if not paired and len(base_decisions) == len(cand_decisions):
        raise ValueError("empty decision traces")
    policy = physical = gear = observation = None
    if observation_sequences is None:
        observation_sequences = observation_feedback_v44(base_decisions), observation_feedback_v44(cand_decisions)
    observations = zip(*observation_sequences)
    for tick, (a, b) in enumerate(zip(base_decisions, cand_decisions)):
        left, right = a.get("receipt", a), b.get("receipt", b)
        delta = control_diverged_v4(left, right, exact=exact)
        if policy is None and delta["policy_command_diverged"]:
            policy = tick
        if physical is None and delta["physical_applied_diverged"]:
            physical = tick
        if gear is None and delta["transmission_gear_diverged"]:
            gear = tick
        same_applied = not (delta["physical_applied_diverged"] or delta["transmission_gear_diverged"])
        if observation is None:
            (pre_a, post_a), (pre_b, post_b) = next(observations)
            if pre_a != pre_b or same_applied and post_a != post_b:
                observation = tick

    end = paired if len(base_decisions) != len(cand_decisions) else None
    first = min((t for t in (observation, policy, physical, gear, end) if t is not None), default=None)
    prefix = min(t for t in (paired, physical, gear) if t is not None)
    if first is None:
        classification = "none"
    elif (first == observation and common_primary_tick is not None
          and first >= common_primary_tick and prefix >= common_primary_tick):
        classification = "post_contact_numerical_divergence"
    elif first == observation or first == end:
        classification = "observation_divergence"
    elif first == policy:
        classification = "policy_command_divergence"
    elif first == physical:
        classification = "physical_applied_command_divergence"
    else:
        classification = "autonomous_transmission_state_divergence"
    return dict(classification=classification, first_mismatch_tick=first,
                prefix_end_applied_frame=prefix, first_policy_divergence_tick=policy,
                first_physical_divergence_tick=physical, first_gear_divergence_tick=gear,
                first_observation_divergence_tick=observation)


class DiagnosticAnchorTracker:
    """Track first occurrences and recovery transitions within one ordered attempt."""

    def __init__(self):
        self._attempt = None
        self._last_ns = -1
        self._seen = set()
        self._recovering = False

    def mark(self, decision, *, b0_applied=None):
        attempt = decision["attempt_uid"]
        if self._attempt is not None and attempt != self._attempt:
            raise ValueError("use a new anchor tracker for each attempt")
        if decision["decision_ns"] <= self._last_ns:
            raise ValueError("expected strictly increasing decision times")
        self._attempt, self._last_ns = attempt, decision["decision_ns"]
        phase, reason = decision["phase"], decision["arbitration_reason"]
        base, proposed, applied = (decision[key] for key in ("u_base", "u_proposed", "u_applied"))
        veto = phase == "PHYSICAL_FALLBACK" or reason in (
            "rear_gap_reject", "side_blocked", "physical_veto", "physical_override")
        candidates = (
            ("first_leaf_entry", decision["leaf_uid"] is not None),
            ("first_guard_activation", decision["guard_state"] == "ACTIVE"),
            ("first_trigger_crossing", decision["trigger_activate"] is True),
            ("first_non_base_proposal", base is not None and proposed is not None and proposed != base),
            ("first_divergence_from_b0", b0_applied is not None and applied is not None
             and control_diverged(applied, b0_applied)),
            ("first_physical_veto", veto),
            ("first_emergency_brake", decision["emergency_active"] is True or
             applied is not None and applied.get("brake") == 1.),
        )
        reasons = [key for key, active in candidates if active and key not in self._seen]
        self._seen.update(reasons)
        recovering = phase == "RECOVERING" or reason == "recovery_handoff"
        if recovering != self._recovering:
            reasons.append("recovery_start" if recovering else "recovery_end")
        self._recovering = recovering
        return reasons


def build_decision_sidecar(manifest, tick=None, tracker=None, *, b0_applied=None, full_bank=None,
                           **fields):
    """Project a feedback tick onto an allowlist, excluding evaluator truth.

    Reuse one tracker per attempt. Pass the aligned applied B0 command when
    available. A requested base command alone cannot establish divergence.
    """
    tick = dict(tick or {}, **fields)
    receipt, observation = tick.get("receipt", {}), tick.get("observation", {})
    ns = _first("decision_ns", observation, tick)
    if type(ns) is not int or ns < 0:
        raise ValueError("missing or invalid decision_ns")
    decision = dict(_join(manifest), schema="hc-decision/1", frame=tick.get("frame"),
                    decision_ns=ns, tick=ns // 50_000_000)
    for key in _DECISION_FIELDS:
        decision[key] = deepcopy(_first(key, receipt, tick))
    for key in _WAIT_FIELDS:
        if key in receipt or key in tick:
            decision[key] = deepcopy(_first(key, receipt, tick))
    if "command_guard_state" not in receipt and "command_guard_state" not in tick:
        decision["command_guard_state"] = decision["guard_state"]
    if decision["history_ready"] is None and manifest.get("prehistory_s") is not None:
        decision["history_ready"] = ns >= round(manifest["prehistory_s"] * 1e9)
    # An unsupported leaf is still terminal. UNKNOWN stops at an internal node.
    tree_sha256 = manifest.get("tree_digest") or _first("tree_sha256", receipt, tick, manifest)
    if tree_sha256 and decision["node_path"] is not None:
        terminal = decision["route_status"] in ("PASS", "REQUEST", "UNSUPPORTED_LEAF_PASS")
        decision["leaf_uid"] = (canonical_leaf_uid(tree_sha256, decision["node_path"])
                                if terminal else None)
    if decision["hard_stop_rear_gap_m"] is None:
        decision["hard_stop_rear_gap_m"] = receipt.get("rear_min_gap_m")
    if tracker is None:
        tracker = DiagnosticAnchorTracker()
    reasons = tracker.mark(decision, b0_applied=b0_applied)
    decision.update(is_diagnostic_anchor=bool(reasons), anchor_reasons=reasons)
    if reasons:
        if full_bank is None:
            full_bank = _first("full_bank", receipt, tick)
        decision["full_bank"] = deepcopy(full_bank)
    return decision


def _finite_row_value(value):
    """Encode unbounded margins and interval endpoints as JSON null."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_finite_row_value(item) for item in value]
    return float(value) if isfinite(value) else None


def bank_diagnostics(step, previous_step, receipt, *, config, is_anchor, prior_history=()):
    """Offline supplement for a Python 3.10+ worker. Never load a prior here.

    The mask and j_imm cover admitted preventive contracts starting immediately.
    V3's nested j_000 also admits waiting and the base or mitigation slot. B0
    and heuristic arms have no runtime lattice, so label their reference grid
    separately. The original worker receipt remains authoritative for VoP.
    """
    from dataclasses import fields, replace
    from . import contingency_arms as arms
    from .lattice import BASE, DELAYS, GRID, build_nested_delay_library
    from .track_s import TrackSConfig, TrackSObservation

    arm = receipt.get("arm", config.get("arm"))
    if arm not in arms.ALL_ARMS or config.get("arm", arm) != arm:
        raise ValueError("expected a matching worker arm")
    arm = getattr(arms, "_ALIASES", {}).get(arm, arm)
    v2 = config.get("library_version") == "v2"
    predictive = config.get("monitor_version") == "predictive_v1"
    recovery = config.get("conditional_recovery", predictive)
    conditioned = (arm == "HEGEL_TREE" or predictive or recovery
                   or config.get("rear_mode") == "candidate_conditioned")
    monitor = (v2 or conditioned or arm == "B0_emg" or config.get("action_consistent")
               or config.get("clean_projection") or config.get("require_full_history"))
    params = TrackSConfig(**{f.name: config[f.name] for f in fields(TrackSConfig) if f.name in config})
    previous = None if previous_step is None else TrackSObservation.from_step(previous_step)
    obs = TrackSObservation.from_step(step, last_ns=previous.decision_ns if previous else -1)
    options = dict(follower_tail=config.get("follower_tail", False), previous=previous)
    if conditioned:
        options["rear_mode"] = "candidate_conditioned"
    scene = arms.observation_to_scene_geometry(obs, params, **options)
    if scene is None:
        result = dict(diagnostic_scope="no_locus", mask=[], j_base=None, j_imm=None,
                      j_000=None, j_025=None, j_050=None)
        if is_anchor:
            result["full_bank"] = dict(diagnostic_scope=result["diagnostic_scope"], evaluations=[],
                                       pools={str(delay): {} for delay in DELAYS})
        return result

    if arm in arms._NO_REAR and not conditioned:
        scene = replace(scene, rear=None)
    if conditioned and scene.rear and prior_history:
        scene = replace(scene, rear=replace(scene.rear, prior_history=prior_history))
    grid = arms.GRID_V2 if v2 else GRID
    contracts = arms._LONGITUDINAL if arm in ("B4a", "B4b") else grid
    library = build_nested_delay_library(scene, contracts=contracts, forward=arm == "Bforward",
                                         conditional_recovery=recovery)
    library = arms._side_filtered(library, obs, ego=scene.ego) if monitor else arms._side_filtered(library, obs)
    weighted = "j_base" in receipt or arm in arms._GUARDED + arms._UNGUARDED_G6
    if weighted:
        pools, base = library.weighted_pools(receipt["front_prior_score"])
    else:
        pools, base = library.pools, library.base_utility
    now = pools[0.]
    immediate = [now[r.policy_id] for r in library.evaluations
                 if r.delay_s == 0. and r.contract_id != BASE and r.policy_id in now]
    best = {d: max(u for _, u in pool.values()) for d, pool in pools.items()}
    reference = arm in ("B0", "B0_emg") or arm in arms._HEURISTIC and not config.get("action_consistent")
    scope = "reference_grid" if reference else "lattice_replay"
    result = dict(diagnostic_scope=scope, mask=[q for q, _ in immediate], j_base=base,
                  j_imm=max((u for _, u in immediate), default=None),
                  j_000=best[0.], j_025=best[.25], j_050=best[.5])
    if is_anchor:
        evaluations = []
        for row in library.evaluations:
            item = {k: _finite_row_value(v) for k, v in row._asdict().items()}
            item["status"] = row.status.value
            item["admitted_delays_s"] = [d for d in DELAYS if row.policy_id in pools[d]]
            evaluations.append(item)
        # Keep mitigation distinct from the infeasible base evaluation.
        admission = {str(d): {key: utility for key, (_, utility) in pools[d].items()}
                     for d in DELAYS}
        prior = _finite_row_value(receipt.get("front_prior_score"))
        result["full_bank"] = dict(diagnostic_scope=scope, complete=bool(library.complete),
                                   weighted=weighted, front_prior_score=prior,
                                   evaluations=evaluations, pools=admission)
    return result


class _ReferenceMotion(list):
    """Preserve list-of-pairs consumers and retain full applied motion for comparison."""

    def __init__(self, decisions, prehistory_ticks, completed):
        egos = [d["observation"]["ego"] for d in decisions]
        controls = [d.get("receipt", {}).get("u_applied") or {} for d in decisions]
        self.accel_mps2 = [ego["accel_mps2"] for ego in egos]
        self.speed_mps = [ego["speed_mps"] for ego in egos]
        super().__init__(zip(self.accel_mps2, self.speed_mps))
        self.brake = [u.get("brake") for u in controls]
        self.steer = [u.get("steer") for u in controls]
        self.lateral_offset_m = [ego.get("lateral_offset_m") for ego in egos]
        self.ticks, self.dt, self.completed = len(self), DT, completed
        self.prehistory_ticks = prehistory_ticks
        self.prehistory_controls = controls[:prehistory_ticks]


def reference_motion(run):
    """Return ego (acceleration, speed) pairs from tick zero, including preparation."""
    seconds = run.get("prehistory_s", 0.)
    if not isfinite(seconds) or seconds < 0.:
        raise ValueError("invalid prehistory_s")
    completed = _first("completed", run, run.get("metrics", {}), run.get("timeline", {}))
    return _ReferenceMotion(run.get("decisions", ()), ceil(seconds * HZ - 1e-9), completed)


def _task_run(run, metrics):
    decisions, timeline = run.get("decisions", ()), run.get("timeline", {})
    # /4 may keep driving to measure late contacts after the task ended.
    task = metrics.get("task_terminal_tick", timeline.get("task_terminal_tick"))
    if (type(task) is not int or not 1 <= task <= len(decisions)
            or any(source.get("task_terminal_tick", task) != task
                   or source.get("task_burden_ticks", task) != task
                   or source.get("evidence_terminal_tick", len(decisions)) != len(decisions)
                   for source in (metrics, timeline))):
        raise ValueError("invalid task burden horizon")
    return dict(run, decisions=decisions[:task])


def validate_duplicate_completion_fields(row) -> None:
    """Reject stale or non-Boolean copies of finalized completion outcomes."""
    if (not isinstance(row, Mapping) or not isinstance(row.get("run"), Mapping)
            or not isinstance(row.get("metrics"), Mapping)):
        raise ValueError("expected a finalized row with run and metrics")
    metrics = row["metrics"]
    for field in ("completed", "geometric_completed", "follower_tracking_ok", "timeout"):
        if type(metrics.get(field)) is not bool:
            raise ValueError("missing or non-Boolean metrics." + field)
        for source in (row, row["run"]):
            if field in source and source[field] is not metrics[field]:
                raise ValueError("conflicting duplicate completion field " + field)


def reference_motion_from_final_row(row, *, use_task_horizon: bool = False):
    """Use the metrics finalized after contact drain and rear tracking cutoff."""
    validate_duplicate_completion_fields(row)
    run, metrics = row["run"], row["metrics"]
    completed = metrics["completed"]
    if completed != (metrics["geometric_completed"] and metrics["follower_tracking_ok"]):
        raise ValueError("completed disagrees with geometry or follower tracking")
    if completed and metrics["timeout"]:
        raise ValueError("completed trajectory cannot time out")
    if use_task_horizon:
        run = _task_run(run, metrics)
    return reference_motion(dict(run, completed=completed, metrics=metrics))


def compute_full_horizon_burden(base_motion, trial_motion, *, v_ref=13.0, include_effort_sums=False):
    """Compare all paired 20 Hz ticks. Only an explicit completion earns credit.

    Jerk is the positive increase in mean absolute jerk over paired intervals.
    The scalar includes only progress, brake and steering. It is independent of
    the legacy fixed-horizon score used for formal admission.
    """
    if type(v_ref) not in (int, float) or not isfinite(v_ref) or v_ref <= 0:
        raise ValueError("expected a positive finite reference speed")
    base, trial = base_motion, trial_motion
    if not all(isinstance(m, _ReferenceMotion) and m.dt == DT for m in (base, trial)):
        raise ValueError("expected reference_motion traces on the same 20 Hz clock")
    n = min(base.ticks, trial.ticks)
    if not n:
        raise ValueError("empty common motion horizon")
    for m in (base, trial):
        for series in (m.accel_mps2, m.speed_mps, m.brake, m.steer):
            if any(type(x) not in (int, float) or not isfinite(x) for x in series[:n]):
                raise ValueError("missing or invalid full-horizon motion or applied control")
        if any(v < 0 for v in m.speed_mps[:n]) or any(
                x is not None and (type(x) not in (int, float) or not isfinite(x))
                for x in m.lateral_offset_m[:n]):
            raise ValueError("invalid speed or lateral offset")

    def mean_abs_jerk(m):
        a = m.accel_mps2
        return (fsum(abs(a[i] - a[i - 1]) for i in range(1, n)) / ((n - 1) * DT)
                if n > 1 else 0.)

    # dt / H is exactly 1 / n for each sample, including the entire approach.
    progress = fsum(max(0., base.speed_mps[i] - trial.speed_mps[i]) for i in range(n)) / (n * v_ref)
    brake_delta = [max(0., trial.brake[i] - base.brake[i]) for i in range(n)]
    steer_delta = [abs(trial.steer[i] - base.steer[i]) for i in range(n)]
    brake, steer = fsum(brake_delta) / n, fsum(steer_delta) / n
    sums = {}
    if include_effort_sums:
        split = base.prehistory_ticks
        sums = dict(legacy_brake_sum=fsum(brake_delta[:split]), legacy_steer_sum=fsum(steer_delta[:split]),
                    post_prehistory_brake_sum=fsum(brake_delta[split:]),
                    post_prehistory_steer_sum=fsum(steer_delta[split:]))
    lateral = max((abs(x - y) for x, y in zip(base.lateral_offset_m, trial.lateral_offset_m)
                   if x is not None and y is not None), default=0.)
    return dict(C_progress=progress, C_brake=brake, C_steer=steer,
                C_jerk=max(0., mean_abs_jerk(trial) - mean_abs_jerk(base)), C_lateral=lateral,
                C_completion=0. if trial.completed is True else 1., horizon_seconds=n * DT,
                full_horizon_scalar=progress + brake + steer, **sums)


def _control_delta(base, trial, key, magnitude):
    """Integrate matched applied controls. Steering can change without speed loss."""
    pairs = zip(getattr(base, "prehistory_controls", ()), getattr(trial, "prehistory_controls", ()))
    deltas = [right[key] - left[key] for left, right in pairs if key in left and key in right]
    if any(not isfinite(d) for d in deltas):
        raise ValueError("invalid applied control")
    return fsum(magnitude(d) for d in deltas) * DT if deltas else None


def compute_fixed_horizon_burden(base_motion, trial_motion, horizon_ticks=87):
    """Compare two 20 Hz (acceleration, speed) traces over a fixed reference span.

    Count the whole approach before the fixed post-prehistory window. This
    preserves both ends of the window and merges braking across its boundary.
    Plain lists of pairs are legacy traces with no prehistory.
    Hold the last B0 speed if its trace ends. Charge each missing trial tick
    the full reference distance with a 1 m/s floor, even at a stopped B0.
    Only paired accelerations can establish nuisance events. Flag censoring
    explicitly when the event count is a lower bound.
    """
    if type(horizon_ticks) is not int or horizon_ticks < 1:
        raise ValueError("horizon_ticks must be a positive integer")
    prehistory = getattr(base_motion, "prehistory_ticks", 0)
    if prehistory != getattr(trial_motion, "prehistory_ticks", 0):
        raise ValueError("mismatched prehistory clocks")
    horizon_ticks += prehistory
    base, trial = base_motion[:horizon_ticks], trial_motion[:horizon_ticks]
    for motion in (base, trial):
        for a, v in motion:
            if not isfinite(a) or not isfinite(v) or v < 0.:
                raise ValueError("invalid acceleration or speed")
    common = min(len(base), len(trial))
    streak = count = 0
    last_end = -inf
    base_v = 0.
    deficits = []
    for i in range(horizon_ticks):
        if i < len(base):
            base_a, base_v = base[i]
        if i >= len(trial):
            deficits.append(max(1., base_v) * DT)
            continue
        a, v = trial[i]
        deficits.append(max(0., base_v - v) * DT)
        if i >= common:
            continue
        streak = streak + 1 if base_a - a >= 1. else 0
        if streak >= round(.3 / DT):
            if streak == round(.3 / DT) and (i - streak - last_end) * DT >= 1.:
                count += 1
            last_end = i
    return dict(nuisance_events=count, nuisance_censored=common < horizon_ticks,
                prehistory_ticks=prehistory, prehistory_speed_deficit_m=fsum(deficits[:prehistory]),
                prehistory_extra_brake_s=_control_delta(base_motion, trial_motion, "brake", lambda d: max(0., d)),
                prehistory_steer_delta_s=_control_delta(base_motion, trial_motion, "steer", abs),
                speed_deficit_m=fsum(deficits), observed_speed_deficit_m=fsum(deficits[:common]),
                imputed_speed_deficit_m=fsum(deficits[common:len(trial)]),
                noncompletion_penalty_m=fsum(deficits[len(trial):]),
                common_seconds=common / HZ, horizon_ticks=horizon_ticks, horizon_seconds=horizon_ticks / HZ,
                missing_base_ticks=horizon_ticks - len(base),
                missing_trial_ticks=horizon_ticks - len(trial))


def compute_legacy_profile_burden(
    base_motion: Mapping[str, Any],
    trial_motion: Mapping[str, Any],
    *,
    v_ref: float = 13.0,
    horizon_ticks: int = 87,
) -> float:
    """Normalize fixed-horizon lost distance at the profile's cruise speed."""
    if type(v_ref) not in (int, float) or not isfinite(v_ref) or v_ref <= 0:
        raise ValueError("expected a positive finite reference speed")
    fixed = compute_fixed_horizon_burden(base_motion, trial_motion, horizon_ticks=horizon_ticks)
    effort = (fixed["prehistory_extra_brake_s"] or 0.) + (fixed["prehistory_steer_delta_s"] or 0.)
    return (fixed["speed_deficit_m"] / float(v_ref) + effort) / fixed["horizon_seconds"]


def paired_observed_horizon_burden_diagnostics(base_row, trial_row, *, horizon_ticks=87,
                                               include_legacy_components=True,
                                               use_task_horizon: bool = False) -> dict:
    """Keep matched observations distinct from the fixed-window admission score."""
    base, trial = (reference_motion_from_final_row(row, use_task_horizon=use_task_horizon)
                   for row in (base_row, trial_row))
    speeds = [source["criticality_profile"]["ego_speed_mps"]
              for row in (base_row, trial_row) for source in (row["run"], row.get("root", {}))
              if "criticality_profile" in source]
    speed = speeds[0] if speeds else 13.
    if any(v != speed for v in speeds):
        raise ValueError("mismatched reference speeds")
    paired = min(base.ticks, trial.ticks)
    costs = compute_full_horizon_burden(base, trial, v_ref=speed, include_effort_sums=include_legacy_components)
    costs["paired_observed_horizon_burden"] = costs.pop("full_horizon_scalar")
    if include_legacy_components:
        fixed = compute_fixed_horizon_burden(base, trial, horizon_ticks=horizon_ticks)
        # Use the same summation order when both windows cover exactly the same samples.
        deficit = (costs["C_progress"] if paired == fixed["horizon_ticks"] else
                   fixed["speed_deficit_m"] / speed / fixed["horizon_seconds"])
        effort = ((fixed["prehistory_extra_brake_s"] or 0.) +
                  (fixed["prehistory_steer_delta_s"] or 0.)) / fixed["horizon_seconds"]
        costs.update(legacy_speed_deficit=deficit, legacy_effort=effort, legacy_profile_burden=deficit + effort)
    else:
        # Retain the original wire fields and floating point operation order for v4/2.
        costs["legacy_profile_burden"] = compute_legacy_profile_burden(
            base, trial, v_ref=speed, horizon_ticks=horizon_ticks)
    metrics = trial_row["metrics"]
    return dict(base_ticks=base.ticks, candidate_ticks=trial.ticks, paired_ticks=paired,
                unmatched_base_ticks=base.ticks - paired, unmatched_candidate_ticks=trial.ticks - paired,
                geometric_completed=metrics["geometric_completed"],
                follower_tracking_ok=metrics["follower_tracking_ok"],
                completed=metrics["completed"], timeout=metrics["timeout"], **costs)


def build_outcome_sidecar(manifest, row=None, *, base_motion=None, trial_motion=None,
                          horizon_ticks=87, **fields):
    """Record evaluator facts after collision drain, even on a failed attempt."""
    row = dict(row or {}, **fields)
    run, metrics = row.get("run", {}), row.get("metrics", {})
    timeline = run.get("timeline", row.get("timeline", {}))
    outcome = dict(_join(manifest), schema="hc-outcome/1")
    for key in _OUTCOME_FIELDS:
        outcome[key] = _first(key, row, metrics, timeline, run, manifest)
    contacts = run.get("collisions", row.get("raw_contacts", row.get("collisions", [])))
    outcome["raw_contacts"] = deepcopy(contacts)
    outcome["raw_contact_count"] = len(contacts)
    outcome["raw_contact_harm"] = bool(contacts)
    if contacts:
        outcome["safe"] = False
    if outcome["controller_speed_limit_mps"] is None and run.get("decisions"):
        ego = run["decisions"][0].get("observation", {}).get("ego", {})
        outcome["controller_speed_limit_mps"] = ego.get("speed_limit_mps")
    outcome["fixed_horizon_burden"] = None
    if base_motion is not None:
        if trial_motion is None:
            trial_motion = reference_motion(run)
        outcome["fixed_horizon_burden"] = compute_fixed_horizon_burden(
            base_motion, trial_motion, horizon_ticks)
    return outcome
