"""Turn 17 adversarial cases for the prospective fourth overlay adjudicator.

The last case is the full signed integration ladder. The others use compact
fixtures, the committed receipts or an in-memory CARLA callback stream.
"""
from contextlib import closing, nullcontext
from copy import deepcopy
from functools import lru_cache, partial
import gzip
import json
from math import atan2, cos, hypot, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from hegel_contingency import certification as cert, overlay_screen as screen, overlay_v4 as v4
from hegel_contingency import tree_promotion as promotion, tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import contact_censoring_metadata, extract_contact_profile
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import DirectEdgeEvidenceV4
from hegel_contingency.seal import PARTS, PolicySeal
import test_overlay_v4_protocol as historical
from test_overlay_v4_protocol import signed_matrix_chain_v43, worker_backend


matrix = historical.matrix
B, M, B5, P, V = v4.ROSTER_V4_3
VERSION = "overlay-protocol-v4/4"
DOCS = screen.PROJECT / "docs/hegel_contingency"
GEOMETRY = "6d0fd561465daa39d690a226f2b85524641f975af5fa6e2732f2fe7db98b7291"
COHORT = historical.COHORT
KEY, PUBLIC = historical.KEY, historical.PUBLIC_KEY
E = "1/E/exogenous"
STRAIGHT_STATIONS = range(-45, 155, 5)


def _manifest():
    return json.loads((DOCS / "turn16_receipts/t16_stage1b_manifest_v4_2.json").read_bytes())


def test_t17_01_protocol_digests_and_v44_spec():
    expected = {
        "V2": "a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c",
        "V3": "ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051",
        "V4": "8da8fc898eb26e4f7f40a6b1eeb87e9ce1124a0f6d389fb284977c8180d3e478",
        "V4_2": "4121526e0cd4d0a99e62d20bf7bd1a2f09a6dc889fb9f5ee6c962659f5a04e7e",
        "V4_3": "52db1e6aeb75e2d8fc0e23a65a455c863a00b1398abed2d9bac0cb8174322a3d",
        "V4_4": "c2c020c1377d16b1623834028f01f422fb4606e8758d1b4f9c69ccc0c16d5e2e",
    }
    for version, digest in expected.items():
        name = "OVERLAY_PROTOCOL_" + version
        assert canonical_digest(getattr(promotion, name + "_SPEC")) == getattr(promotion, name + "_DIGEST") == digest
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    assert spec["version"] == VERSION and spec["predecessor_digest"] == expected["V4_3"]
    assert all(spec[k] for k in ("legality_semantics", "joint_harm_containment", "applied_contact_boundary",
                                "attempt_recovery_policy", "post_contact_observation", "dev_registration_readiness"))
    assert spec["candidate"] == V and spec["parent"] == P and v4.ROSTER_V4_4 == v4.ROSTER_V4_3
    assert not spec["automatic_stage3"] and not spec["parameter_search_allowed"]
    assert spec["alternative_promotable_candidate_count"] == 0
    assert [spec["burden"][k] for k in ("eps_n", "eps_r", "original_eps_n")] == [.055, .050, .050]


def test_t17_01_historical_digests_and_v43_verdicts_reproduce():
    archive = DOCS / "turn17_receipts"
    summary = json.loads((archive / "t17_v43_dev_3panel_complete_forensic_summary.json").read_bytes())
    reg = dict(selection_manifest=_manifest(), selection_public_key=summary["selection_public_key"])
    for panel, status in (("dev_criticality", "STOP_INVALID_PANEL"), ("discover", "STOP_NO_WINNER")):
        receipt = json.loads((archive / f"t17_v43_dev_qual_{panel}_6arm_signed.json").read_bytes())
        v4._verify_signature(reg, receipt)
        families = receipt["root_families"]
        limits = v4._compact_limits_v43(reg, panel, families)
        ledger = v4._replay_ledger(receipt, panel, families, v4.ROSTER_V4_3 + ("V4.2",), limits)
        score = v4._score(ledger, panel, expected_roots=families, protocol_version=historical.V43)
        assert score["status"] == receipt["status"] == status
        # Include nested compatibility diagnostics, harms and both burden sensitivities.
        assert canonical_digest(score) == canonical_digest({k: receipt[k] for k in score})


_historical_snapshots = historical._snapshots_v43


def _snapshots_v44(*args, ego_throttle=0.):
    """Extend only the synthetic /4 templates before sharing them across cells."""
    frames = _historical_snapshots(*args)
    for snapshot in frames:
        for state in snapshot["actors"]:
            # The ladder workers cruise at target speed. Compact fixtures apply .2 throttle.
            throttle = ego_throttle if state["actor_id"] == 1 else .2
            state.update(angular_velocity=[0., 0., 0.], command=dict(
                throttle=throttle, steer=0., brake=0., gear=1, hand_brake=False, reverse=False, manual_gear_shift=False))
    return frames


def _walker_snapshots_v44(run, cache):
    # Actor 2 shares historical templates with vehicles in other mechanisms.
    # Copy only the affected state and preserve sharing across pedestrian cells.
    pedestrian = run["actors"]["pedestrian"]
    frames = []
    for frame in run["snapshots"]:
        key = id(frame), pedestrian
        if key not in cache:
            walker = dict(speed=0., direction=[0., 1., 0.], jump=False)
            cache[key] = dict(frame, actors=[dict(s, command=walker) if s["actor_id"] == pedestrian else s
                                             for s in frame["actors"]])
        frames.append(cache[key])
    return frames


def _stamp_ego_commands_v44(run):
    """Mirror the applied frame without writing into the shared approach templates."""
    frames = run["snapshots"] = run["snapshots"].copy()
    for tick, step in enumerate(run["decisions"], 1):
        u = step["receipt"]["u_applied"]
        frame = frames[tick]
        ego = frame["actors"][0]
        assert ego["actor_id"] == run["actors"]["ego"]
        if ego["command"] != u:
            frames[tick] = dict(frame, actors=[dict(ego, command=dict(u)), *frame["actors"][1:]])


def _approach_x_v44(tick):
    return 57. * min(tick, 157) / 157


def _straight_route_v44(x, y):
    return [[px - x, 0. - y] for px in STRAIGHT_STATIONS if 0. < px - x <= 30.]


def _move_ego_v44(row, tick, **position):
    """Move a straight-corridor sample and its pre-drive observation together."""
    run = row["run"]
    state = run["snapshots"][tick]["actors"][0]
    state.update(position)
    if tick < len(run["decisions"]):
        obs = run["decisions"][tick]["observation"]
        obs["ego"]["lateral_offset_m"] = state["y"]
        obs["route_waypoints_local"] = _straight_route_v44(state["x"], state["y"])


def _row(name, hits=(), *, regime="E", ticks=157, changes=(), delay=0, departure=None,
         start=1000, scene=False, family="family", root_id=1):
    """Straight corridor. The box is 1 m wide on either side of its centre."""
    row = historical._row(start, hits, ticks=ticks)
    run, metrics = row["run"], row["metrics"]
    root = dict(root_id=root_id, family_uid=family, mechanism="lead_hard_brake",
                route=[[x, 0., 0.] for x in STRAIGHT_STATIONS],
                rotations=[[0., 0., 0.]] * 40, lane_widths=[3.5] * 40)
    uid = f"{root_id}/{regime}/{name}"
    row.update(arm=name if name in screen.COMPARATORS else screen.TREE, status="PASS", attempt_uid=uid,
               root_id=root_id, root=root, regime=regime, mechanism=root["mechanism"], follower_cohort=COHORT)
    rear = regime in matrix.REAR_DELAYS
    roles = dict(ego=1, lead=2, van=4)
    if rear:
        roles["rear"] = 3
    snapshots = _snapshots_v44(start, ticks, 14. if rear else None, ego_throttle=.2)
    run.update(attempt_uid=uid, actors=roles, snapshots=snapshots, follower_cohort=COHORT,
               prehistory_s=3.5, origin_m=0., reference_m=0., seed=123 + root_id)
    for i, frame in enumerate(snapshots):
        y = 1. if departure is not None and i >= departure else 0.
        x = _approach_x_v44(i)
        _move_ego_v44(row, i, x=x, y=y)
        if rear:
            frame["actors"][2]["x"] = x - 25.5
        if i < ticks:
            run["decisions"][i]["receipt"]["u_applied"].update(
                reverse=False, hand_brake=False, manual_gear_shift=False)
            obs = run["decisions"][i]["observation"]
            obs["decision_ns"] = i * 50_000_000
            obs["ego"].update(lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75,
                              geometry_source="map", geometry_valid=True, speed_limit_mps=13., curvature_inv_m=0.,
                              relative_heading_rad=0., yaw_rad=0., ego_box_yaw_rad=0.,
                              ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_half_width_m=1., ego_half_length_m=2.)
    for hit in run["collisions"]:
        hit.update(actor_id=1, normal_impulse=[125., 0., 0.], impulse_norm=125.)
    if scene:
        run["scene_contacts"] = [dict(frame=start+37, actor_id=2, other_actor_id=4,
                                      normal_impulse=[14., 0., 0.], impulse_norm=14., raw_event_count=1)]
    historical._delay(row, delay)
    if delay:
        root.update(partition="certification", criticality_stratum="S0",
                    criticality_profile=dict(matrix.criticality.STRATA["S0"], actuation_delay_s=delay * .05))
        run.update(criticality_stratum="S0", criticality_profile=root["criticality_profile"])
    for s in changes:
        run["decisions"][s]["receipt"]["u_selected"]["brake"] = .4
        historical._brake(row, s+delay, selected=False)
    impact = min((hit["frame"] for hit in run["collisions"]), default=None)
    run["timeline"].update(follower_cohort=COHORT, rear_response_delay_s=matrix._response_delay(regime, COHORT),
                           ego_brake_frame=None if not changes else start+min(changes)+delay,
                           rear_brake_frame=None, rear_stop_frame=None, rear_speed_error_mps=0.,
                           rear_prebrake_error_mps=0., tracking_cutoff_frame=impact if rear else None)
    metrics.update(ticks=ticks, horizon_seconds=ticks * .05, legal=departure is None,
                   min_rear_gap_m=21.5 if rear else None, peak_jerk_mps3=0., peak_decel_mps2=0., progress_m=57.)
    row["safe"] = not hits and departure is None
    matrix._bind_attempt_protocol_v4(row, v4._attempt_pins(dict(protocol_version=VERSION)), stamp=True)
    _finalize(row)
    return row


def _finalize(row, *, pose_cache=None):
    run, metrics = row["run"], row["metrics"]
    _stamp_ego_commands_v44(run)
    run["scene_sensor_roles"] = sorted(set(run["actors"]) - {"ego"})
    start = run["timeline"]["observation_start_frame"]
    poses = None
    if pose_cache is not None:
        # The producer shares one approach across regimes on the same root.
        # Check the private terminal sample too. Replay validates each row afresh.
        frames = run["snapshots"]
        key = id(frames[0]), run["reference_m"], run["actors"]["ego"]
        previous, poses = pose_cache.get(key, (None, None))
        if previous != frames:
            poses = tuple(matrix._applied_poses_v44(row))
            pose_cache[key] = frames, poses
    metrics.update(matrix._contact_aware_legality_v44(row, poses=poses))
    matrix._stamp_task_v44(run, metrics, metrics["first_ego_contact_frame"],
                           start + metrics["ticks"], len(run["collisions"]))
    matrix._reconcile_terminal_callback_v44(run, metrics)


def _legality_arm(departure, contact=75):
    row = _row(V, () if contact is None else [(contact, 2)], departure=departure, scene=True)
    return dict(row["metrics"], contact_profile=extract_contact_profile(row["run"]),
                observation_start_frame=1000, scene_contact_events=[[1037, "lead", "van"]])


def test_t17_02_pre_impact_lane_departure_fails_even_with_later_collision():
    arm = _legality_arm(74)
    assert (arm["first_illegal_applied_frame"], arm["first_ego_contact_frame"],
            arm["first_scene_contact_frame"]) == (74, 75, 37)
    assert not arm["legal_full"] and not arm["legal_pre_contact"]
    assert arm["contact_legality_class"] == "PRE_CONTACT_ILLEGAL"
    assert arm["max_lane_excess_pre_contact_m"] == pytest.approx(.25)
    assert v4._legality_decision_v44(arm, "E")["binding_failure"]
    for regime in cert.REGIMES:
        assert v4._legality_decision_v44(_legality_arm(74, None), regime)["binding_failure"]


def test_t17_03_same_frame_legality_contact_ambiguity_fails_closed():
    same = _legality_arm(75)
    assert same["contact_legality_class"] == "SAME_FRAME_BOUNDARY_AMBIGUITY"
    assert v4._legality_decision_v44(same, "E")["binding_failure"]
    post, emergency = _legality_arm(77), _legality_arm(None)
    assert post["contact_legality_class"] == "POST_CONTACT_ONLY"
    assert post["legal_pre_contact"] and not post["legal_full"]
    assert post["max_lane_excess_pre_contact_m"] == pytest.approx(-.75)
    assert post["max_lane_excess_post_contact_m"] == pytest.approx(.25)
    for diff in (None, 77, 100):
        result = v4._legality_decision_v44(post, "E_R", emergency=post, first_applied_diff_vs_emg=diff)
        assert not result["binding_failure"] and not result["candidate_post_contact_departure_veto"]
    result = v4._legality_decision_v44(post, "T", emergency=emergency, first_applied_diff_vs_emg=76)
    assert result["binding_failure"] and result["candidate_post_contact_departure_veto"]
    for regime in ("N", "R"):
        assert v4._legality_decision_v44(post, regime)["binding_failure"]
    with pytest.raises(ValueError):
        v4._legality_decision_v44(dict(post, first_illegal_applied_frame=None), "E")


def _witness(left, right):
    return screen.build_physical_identity_witness_v44(left, right)


def _comparison_rows(case, *, family="family", root_id=1):
    # All three cases share a primary. In the last two, only the timing of the
    # native secondary event differs from the candidate's.
    c = 114 if case == "post" else 115
    common = [(c, 2)]
    base = common + ([] if case == "rescue" else [(151, 4)])
    emergency = common + ([] if case == "rescue" else [(149, 4)])
    trial = [] if case == "rescue" else emergency
    offers = {"identity": (114,), "post": (114, 128), "rescue": (63,)}
    return {n: _row(n, hits, changes=changes, family=family, root_id=root_id, start=1000*(i+1))
            for i, (n, hits, changes) in enumerate(((B, base, ()), (M, emergency, (114,)),
                                                     (B5, (), (59,)), (V, trial, offers[case])))}


def _arm(row, trace=None):
    run, metrics = row["run"], row["metrics"]
    profile = extract_contact_profile(run)
    start, ticks = run["timeline"]["observation_start_frame"], metrics["ticks"]
    censor = contact_censoring_metadata(profile, last_applied_frame=ticks)
    trace = trace or screen._physical_trace_v44(row)
    arm = dict(metrics, observation_start_frame=start, last_applied_frame=start+ticks, max_ticks=310,
               safe=row["safe"], attempt_uid=row["attempt_uid"], contact_profile=profile, censoring=censor,
               rescue_eligible=bool(profile.event_count) and not censor["right_censored"],
               **trace.compact_evidence(start))
    arm.update(matrix._terminal_evidence_v44(row, profile))
    arm.update(matrix._follower_evidence_v43(row, profile))
    if row["arm"] == screen.TREE:
        arm["tree_artifacts"] = promotion.OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]["tree_artifacts"]
    return arm


def _cell(rows):
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    panel = {}
    for name, row in rows.items():
        trace = screen._physical_trace_v44(row)
        panel[name] = row, trace, _arm(row, trace)
    return v4._matched_cell_v4(panel, rows[B]["root"]["family_uid"], rows[B]["regime"],
                               spec["downstream_roster"], v4._pairs("certification", V), spec)


def _edge_arms_v44(edge, left, right):
    """Mirror matched-cell commitments for tests replaying just one direct edge."""
    traces = [screen._physical_trace_v44(row) for row in (left, right)]
    arms = [_arm(row, trace) for row, trace in zip((left, right), traces)]
    if v4._needs_non_gear_prefixes_v44(edge.strict_receipt, *arms):
        horizon = min(arm["ticks"] for arm in arms)
        tick = v4._first_applied_diff_v44(edge.strict_receipt)
        numerical_end = (edge.prefix_end_applied_frame
                         if edge.coupling.reason == "post_contact_numerical_divergence" else None)
        for trace, arm in zip(traces, arms):
            trace.bind_non_gear_prefixes(arm, horizon, tick, prefix_verified=edge.strict_receipt["prefix_verified"],
                                         numerical_end=numerical_end, gear=v4._first_gear_diff_v44(edge.strict_receipt))
    return arms


def test_t17_04_identical_emergency_candidate_physics_removes_duplicated_inherited_uncertainty():
    cell = _cell(_comparison_rows("identity"))
    witness = cell["emergency_candidate_identity_witness"]
    assert witness["verified"] and witness["ref_attempt_uid"] != witness["cand_attempt_uid"]
    assert witness["ref_physical_digest"] == witness["cand_physical_digest"]
    assert witness["witness_digest"] == canonical_digest({k: v for k, v in witness.items() if k != "witness_digest"})
    edge = cell["edges"]["native_to_emergency"]
    assert edge.classification == "IMPACT_INTERVAL_AMBIGUITY"
    result = v4.evaluate_episode_joint_containment_v44(E, cell)
    assert result["status"] == "CONTAINED" and not result["extra_atoms"] and not result["inherited_lower"]
    assert edge.classification == "IMPACT_INTERVAL_AMBIGUITY"
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)
    rows = _comparison_rows("identity")
    rows[V]["run"]["snapshots"][-1]["actors"][-1]["x"] += 1e-8
    ambiguous = v4.evaluate_episode_joint_containment_v44(E, _cell(rows))
    assert ambiguous["status"] == "UNRESOLVED" and ambiguous["extra_atoms"]


def test_t17_05_mutating_secondary_contact_or_onset_invalidates_identity_witness():
    ref = _row(M, [(65, 2), (91, 4)], scene=True)
    candidate = _row(V, [(65, 2), (91, 4)], scene=True, start=2000)
    run = candidate["run"]
    # Relative frame and role identify events even under a fresh simulator spawn.
    run["actors"] = {role: actor + 50 for role, actor in run["actors"].items()}
    for snapshot in run["snapshots"]:
        for state in snapshot["actors"]:
            state["actor_id"] += 50
    for hit in run["collisions"] + run["scene_contacts"]:
        hit["actor_id"] += 50
        hit["other_actor_id"] += 50
    assert _witness(ref, candidate)["verified"]
    for path, field, value in (("collisions", "other_actor_id", 52), ("collisions", "frame", 2092),
                               ("collisions", "impulse_norm", 125.0000001), ("scene_contacts", "frame", 2036),
                               ("scene_contacts", "raw_event_count", 2)):
        altered = deepcopy(candidate)
        altered["run"][path][-1][field] = value
        result = _witness(ref, altered)
        assert not result["verified"] and result["mismatch_reason"]
    for mutate in ("trajectory", "gear"):
        altered = deepcopy(candidate)
        if mutate == "trajectory":
            altered["run"]["snapshots"][-2]["actors"][-1]["vz"] += 1e-10
        else:
            altered["run"]["decisions"][-2]["receipt"]["u_applied"]["gear"] += 1
        assert not _witness(ref, altered)["verified"]


def _panel(emergency):
    delay = emergency[B]["run"]["timeline"]["actuation_delay_ticks"]
    rows = {f"1/{r}/exogenous": {n: _row(n, regime=r, delay=delay) for n in emergency}
            for r in cert.REGIMES if r != "E"}
    rows[E] = emergency
    return rows


def test_t17_06_zero_fifo_and_one_extra_fifo_at_114_116_receive_distinct_classifications():
    for s, q, expected in ((114, 0, "IMPACT_INTERVAL_AMBIGUITY"),
                            (114, 1, "COMMON_PRIMARY_ONLY"), (113, 0, "STRICT_CAUSAL")):
        left, right = (_row(n, [(115, 2)], changes=() if n == M else (s,), delay=q) for n in (M, V))
        edge = screen.reconstruct_direct_edge_v44(left, right)
        assert edge.classification == expected
        receipt = edge.strict_receipt
        assert [receipt[k] for k in ("selection_tick", "fifo_delay", "applied_decision_tick",
                                     "effective_state_frame", "contact_frame")] == [s, q, s+q, s+q+1, 115]
        assert DirectEdgeEvidenceV4.from_dict(edge.to_dict()) == edge
        if expected != "STRICT_CAUSAL":
            assert edge.primary_verified and not edge.suffix_verified
            assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)
            assert receipt["verified_post_primary_policy_divergence"] is (q == 1)
        altered = deepcopy(right)
        altered["run"]["decisions"][95]["observation"]["ego"]["speed_mps"] -= .001
        assert screen.reconstruct_direct_edge_v44(left, altered).classification == "UNRESOLVED"
    rows = _panel(_comparison_rows("rescue"))
    ledger = {k: _cell(panel) for k, panel in rows.items()}
    edges = ledger[E]["edges"]
    assert edges["native_to_emergency"].classification == "IMPACT_INTERVAL_AMBIGUITY"
    for edge in ("emergency_to_candidate", "native_to_candidate"):
        assert edges[edge].classification == "STRICT_CAUSAL" and edges[edge].rescue_credit_allowed
    score = v4._score(ledger, "certification", protocol_version=VERSION)
    assert score["net_verified_E"] == 1 and score["unresolved_binding_edges"] == 0
    assert score["inherited_harm_containment"] == "CONTAINED" and not score["invalid_evidence"]

    # One uncoupled family remains in the denominator even if containment
    # succeeds. An exact one-sided bound crosses the limit between 12 and 18.
    post = _cell(_comparison_rows("post"))
    for count, compatible in ((12, False), (18, True)):
        panel = {f"{i}/E/exogenous": dict(ledger[E], family_uid=f"control-{i}") for i in range(2, count+1)}
        panel[E] = post
        for diagnose in (v4.diagnose_common_primary_cert_compatibility_v4_4, v4.diagnose_final_panel_compatibility_v4_4):
            result = diagnose(panel)
            assert result["common_primary_exposure_failures"] == [E]
            assert result["exposure_failure_families"] == ["family"] and not result["zero_exposure_failures"]
            assert result["exposure_failure_ucb_95"] == cert.clopper_pearson_upper(1, count)
            assert result["unresolved_binding_edges"] == 0
            assert result["compatible"] is result["exposure_bound_compatible"] is compatible


def _attempts(rows, *, shared_tapes=False):
    """Produce every checkpoint. Raw reconciliation always replays each tape independently."""
    producer = matrix._AttemptLedgerV44()
    manifest, templates = [], {}
    for row in rows:
        manifest.append(producer.start(row))
        run = row["run"]
        if shared_tapes:
            # The ladder shares immutable worker offers and snapshot templates.
            # Only reuse producer work on equal tapes, including the private terminal sample.
            key = (id(run["decisions"]), id(run["snapshots"][0]), tuple(sorted(run["actors"].items())),
                   run["timeline"]["observation_start_frame"], tuple(run["scene_sensor_roles"]),
                   tuple(matrix.encode_msg(hit) for hit in run["collisions"]))
            previous, template = templates.get(key, (None, None))
        if (shared_tapes and previous is not None and previous["decisions"] is run["decisions"]
                and previous["snapshots"] == run["snapshots"] and not run["scene_contacts"]
                and not previous["scene_contacts"]):
            chain = []
            for cp in template:
                body = deepcopy(cp)
                body["attempt_uid"] = row["attempt_uid"]
                del body["sha256"]
                chain.append(dict(body, sha256=canonical_digest(body)))
        else:
            chain = matrix._tape_checkpoints_v44(run)
            if shared_tapes:
                templates[key] = run, chain
        row.setdefault("checkpoint", chain[-1])
        manifest.append(dict(producer.record(row, chain), checkpoints=chain))
    return manifest


def _retry(*, failures=1, contacts=True, mutation=None):
    hits = [(35, 2), (79, 4)] if contacts else []
    passed = _row(B, hits, scene=contacts)
    rows = []
    for i in range(failures):
        failed = deepcopy(passed)
        uid = f"failed-{i}"
        run = failed["run"]
        run["attempt_uid"] = uid
        run["decisions"] = run["decisions"][:100]
        run["snapshots"] = run["snapshots"][:101]
        failed.pop("metrics")
        failed.pop("safe")
        failed.update(attempt_uid=uid, status="FAIL", error="CARLA RPC timeout",
                      infra_failure_class="CARLA_RPC_TIMEOUT",
                      unobserved_final_rpc_effect=mutation == "unobserved",
                      attempt_class="INFRA_TIMEOUT_CONTACT_BEARING" if contacts else "INFRA_TIMEOUT_ZERO_CONTACT")
        failed["checkpoint"] = matrix._attempt_checkpoint_v44(run, 100, attempt_uid=uid)
        if mutation == "controller":
            failed.update(attempt_class="CONTROLLER_OR_MODEL_EXCEPTION", error="worker ValueError")
            failed.pop("infra_failure_class")
        rows.append(failed)
    if mutation == "impulse":
        rows[0]["run"]["collisions"][-1].update(impulse_norm=1., normal_impulse=[1., 0., 0.])
        rows[0].pop("checkpoint")
        passed["run"]["collisions"][-1].update(impulse_norm=9999., normal_impulse=[9999., 0., 0.])
    if mutation == "secondary":
        passed["run"]["collisions"][-1]["frame"] += 1
    if mutation == "scene":
        passed["run"]["scene_contacts"][0]["other_actor_id"] = 1
    if mutation == "applied":
        historical._brake(passed, 30)
        _stamp_ego_commands_v44(passed["run"])
    if mutation == "actor":
        passed["run"]["snapshots"][41]["actors"][1]["vz"] = .00001
    rows.append(passed)
    manifest = _attempts(rows)
    if mutation == "orphan":
        del manifest[1]
    if mutation == "missing_checkpoint":
        rows[0].pop("checkpoint")
    return screen.reconcile_attempt_history_v4(
        rows, {(1, "E", B)}, attempt_manifest=manifest,
        protocol_version=VERSION, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST)


def test_t17_07_contact_bearing_timeout_replay_changed_secondary_or_scene_fails():
    accepted, inventory, digest = _retry(failures=2)
    assert accepted[1, "E", B]["status"] == "PASS"
    assert len(inventory) == 3 and canonical_digest(inventory) == digest
    assert screen.validate_attempt_inventory_v44(inventory, {(1, "E", B)})[1, "E", B]["attempt_index"] == 3
    assert _retry(contacts=False)[0][1, "E", B]["status"] == "PASS"
    for mutation in ("secondary", "scene", "applied", "actor", "controller"):
        with pytest.raises(ValueError):
            _retry(mutation=mutation)
    with pytest.raises(ValueError):
        _retry(contacts=False, mutation="applied")
    with pytest.raises(ValueError):
        _retry(failures=3)

    # Simulate dispatched callbacks between periodic checkpoints. The sink
    # captures the bytes' signed payload without waiting for simulator IO.
    run = _row(B)["run"]
    ego = matrix.fixtures.CollisionLog("ego")
    scene = matrix.fixtures.CollisionLog("lead")
    van = matrix.fixtures.CollisionLog("van")
    ego.drain = scene.drain = van.drain = lambda: None
    writer = matrix._CheckpointWriterV44(None, run)
    with patch.object(matrix, "_append_durable_v44") as sink:
        writer.attach(SimpleNamespace(log=ego, scene_logs={"lead": scene, "van": van}))
        writer.confirm(20)
        assert sink.call_args.args[1]["last_confirmed_frame"] == 20
        for tick, log, actor, other in ((21, ego, 1, 2), (22, scene, 2, 4)):
            writer.confirm(tick)
            count = sink.call_count
            log(SimpleNamespace(frame=1000+tick, timestamp=tick*.05, actor=SimpleNamespace(id=actor),
                                other_actor=SimpleNamespace(id=other), normal_impulse=SimpleNamespace(x=1., y=0., z=0.)))
            assert sink.call_count == count + 1
        assert sink.call_args.args[1]["pending_contacts"] == [[22, "scene", "lead", "van", [1., 0., 0.]]]
        van(_contact_event(1023, 4, 2, -1.))
        writer.confirm(23)
        assert writer.chain[-2]["pending_contacts"] == [[23, "scene", "van", "lead", [1., 0., 0.]]]
        assert sink.call_args.args[1]["observed_contacts"] == [
            [21, "ego", "ego", "lead", [1., 0., 0.]], [22, "scene", "lead", "van", [1., 0., 0.]],
            [23, "scene", "van", "lead", [1., 0., 0.]]]
        finish = dict(attempt_uid=run["attempt_uid"], checkpoint_digest=writer.chain[-1]["sha256"],
                      checkpoint_chain_digest=canonical_digest([cp["sha256"] for cp in writer.chain]))
        matrix._validate_checkpoint_chain_v44(finish, writer.chain)


def test_t17_08_incomplete_worker_death_and_orphan_start_fail():
    for mutation in ("orphan", "missing_checkpoint", "unobserved"):
        with pytest.raises(ValueError):
            _retry(mutation=mutation)


def test_t17_09_followup_windows_39_40_41_and_terminal_frame_contact_boundaries():
    start, a = 831, 157
    for after in (0, 39, 40, 41):
        row = _row(M, [(a, 2)], ticks=a+after, start=start)
        profile = extract_contact_profile(row["run"])
        result = contact_censoring_metadata(profile, last_applied_frame=start+a+after, observation_start_frame=start)
        assert result == dict(right_censored=after < 40, observed_post_contact_frames=after,
                              terminal_frame_contact=after == 0)
    for c in (None, 115, 117, 118, a):
        row = _row(M, [] if c is None else [(c, 2)])
        expected = a if c is None else max(a, c+40)
        assert matrix._stamp_task_v44(row["run"], row["metrics"], c, 1000+a, int(c is not None)) == expected


def _simulate_terminal(mode="live", *, timeout=False):
    """Dispatch the terminal callback during drain, before the final log is copied."""
    start, a = 1000, 310 if timeout else 157
    row = _row(V, ticks=a+40, start=start)
    run = row["run"]
    decisions, frames = run["decisions"], run["snapshots"]
    if timeout:
        for i in range(a + 1):
            _move_ego_v44(row, i, x=35. * i / a)
    run.update(decisions=[], snapshots=frames[:1], collisions=[], scene_contacts=[])
    van, lead = SimpleNamespace(id=4), SimpleNamespace(id=2)
    lead.get_velocity = lambda: SimpleNamespace(x=7., y=0., z=0.)
    log = matrix.fixtures.CollisionLog("live")
    scene = matrix.fixtures.CollisionLog("scene")
    e = SimpleNamespace(frame=start, run=run, path=[], sign=1, ego=SimpleNamespace(id=1),
                        log=log, scene_logs={"lead": scene})
    e.position = lambda actor: (frames[e.frame-start]["actors"][0]["x"], 0.)
    e.observe = lambda: (decisions[e.frame-start]["observation"], {2, 4})

    def drive(step, target_velocities):
        d = decisions[e.frame-start]
        assert d["observation"] is step
        assert target_velocities == [(lead, 7.)]
        run["decisions"].append(d)
        e.frame += 1
        run["snapshots"].append(frames[e.frame-start])
        return d["receipt"]

    e.drive = drive
    contact = SimpleNamespace(frame=start+a, timestamp=(start+a)*.05, actor=e.ego, other_actor=lead,
                              normal_impulse=SimpleNamespace(x=100., y=0., z=0.))

    def drain():
        assert not run["collisions"]
        if mode == "live" and not log.snapshot():
            assert e.frame == start+a
            log(contact)

    log.drain = drain
    scene.drain = lambda: None
    if mode == "scene":
        scene(SimpleNamespace(**dict(vars(contact), actor=lead, other_actor=van)))
    with (patch.object(matrix, "_setup", return_value=(van, lead)),
          patch.object(matrix, "_hazard", return_value=[(lead, 7.)]) as hazard,
          patch.object(matrix, "_lane_footprint", return_value=(0., True))):
        metrics = matrix._rollout(e, row["root"], row["regime"], "exogenous", protocol_version=VERSION)
    assert hazard.call_count == len(run["decisions"]) == metrics["ticks"]
    assert not run["collisions"]
    assert len(log.snapshot()) == int(mode == "live")
    if mode == "late":
        log(contact)
    run.update(collisions=log.snapshot(), scene_contacts=scene.snapshot())
    matrix._reconcile_terminal_callback_v44(run, metrics)
    row.update(metrics=metrics, safe=metrics["completed"] and metrics["legal"] and not run["collisions"])
    metrics.update(matrix._contact_aware_legality_v44(row, extract_contact_profile(run)))
    return row


def test_t17_10_terminal_frame_live_callback_checkpoint_cannot_escape_observation():
    live = _simulate_terminal()
    metrics = live["metrics"]
    assert metrics["live_ego_contact_first_tick"] == metrics["task_terminal_tick"] == 157
    assert metrics["evidence_terminal_tick"] == 197 and metrics["post_contact_extension_ticks"] == 40
    assert metrics["terminal_callback_reconciliation_ok"]
    arm = _arm(live)
    assert not arm["censoring"]["right_censored"]
    assert matrix._verify_terminal_clock_v44(arm, arm["contact_profile"], "E", COHORT)
    for change in (dict(task_terminal_tick=158), dict(evidence_terminal_tick=198),
                   dict(post_contact_extension_ticks=39)):
        with pytest.raises(ValueError):
            v4._verify_terminal_clock(dict(arm, **change), "E", COHORT, v44=True)
    late = _simulate_terminal("late")
    assert late["metrics"]["evidence_terminal_tick"] == 157
    assert not late["run"]["timeline"]["terminal_callback_reconciliation_ok"]
    assert contact_censoring_metadata(extract_contact_profile(late["run"]), last_applied_frame=157)["right_censored"]
    scene = _simulate_terminal("scene")
    assert scene["run"]["scene_contacts"] and scene["metrics"]["live_ego_contact_first_tick"] is None
    assert scene["metrics"]["evidence_terminal_tick"] == 157


def test_t17_11_extended_observation_preserves_latched_task_outcome_and_burden():
    for timeout in (False, True):
        row = _simulate_terminal(timeout=timeout)
        arm = _arm(row)
        metrics = row["metrics"]
        a = 310 if timeout else 157
        assert metrics["task_burden_ticks"] == metrics["task_terminal_tick"] == a
        assert metrics["evidence_terminal_tick"] == a + 40
        assert arm["completed"] is metrics["task_completed"] is (not timeout)
        assert arm["timeout"] is metrics["task_timeout"] is timeout
        assert metrics["progress_m"] == metrics["task_progress_m"] == (35. if timeout else 57.)
        assert row["run"]["snapshots"][-1]["actors"][0]["x"] == 57.
        for regime in ("N", "R"):
            base = deepcopy(row)
            trial = deepcopy(row)
            base["regime"] = trial["regime"] = regime
            before = telemetry.paired_observed_horizon_burden_diagnostics(base, trial, use_task_horizon=True)
            for d in trial["run"]["decisions"][a:]:
                d["receipt"]["u_applied"].update(brake=1., steer=1.)
                d["observation"]["ego"].update(accel_mps2=-9., speed_mps=0.)
            _stamp_ego_commands_v44(trial["run"])
            after = telemetry.paired_observed_horizon_burden_diagnostics(base, trial, use_task_horizon=True)
            assert before == after and after["paired_ticks"] == a
            assert after["legacy_profile_burden"] == after["paired_observed_horizon_burden"] == 0.
            assert after["C_completion"] == float(timeout)


@lru_cache(maxsize=None)
def _dev_template_v44(regime, variant=None):
    """Adjudicate each distinct synthetic drive once, including the optional comparator."""
    roster = v4.ROSTER_V4_4 + ("V4.2",)
    rows = {}
    for name in roster:
        if variant == "censored" and name == "V4.2":
            row = _row(name, [(155, 2)], regime=regime, ticks=161)
            _latch_earlier_task(row, 157)
            run = row["run"]
            last = run["snapshots"][-1]
            last["actors"].pop(1)
            last["missing_actor_ids"] = run["missing_actor_ids"] = [2]
        elif variant == "horizon":
            row = _r20_horizon_row(name, regime)
        elif variant == "parent":
            if name == P:
                row = _row(P, regime=regime, ticks=310, changes=(40,))
                for i, frame in enumerate(row["run"]["snapshots"][:-1]):
                    ego, _, rear, _ = frame["actors"]
                    _move_ego_v44(row, i, x=min(55., ego["x"]))
                    rear["x"] = ego["x"] - 25.5
            else:
                row = _row(name, [(115, 2)], regime=regime)
        elif variant == "impact":
            row = _row(name, [(115, 2)], regime=regime, changes=(114,) if name == V else ())
        elif variant == "burden":
            row = _row(name, regime=regime, changes=range(40, 65) if name in (V, "V4.2") else ())
        else:
            row = _row(name, regime=regime)
        rows[name] = row
    with _synthetic_producer_clock():
        manifests = [_attempts([r]) for r in rows.values()]
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows.items(), {(1, regime, n) for n in rows}, attempt_manifest=manifests, protocol_version=VERSION)
    panel = {}
    for name, row in rows.items():
        trace = screen._physical_trace_v44(row)
        panel[name] = row, trace, _arm(row, trace)
    cell = v4._matched_cell_v4(panel, "family", regime, roster, v4._direct_pairs(V), v4._SPEC_4)
    for item in inventory:
        proof = screen._compact_non_gear_digest_v44(cell["arms"][item["arm"]])
        if proof is not None:
            item["compact_non_gear_digest"] = proof
    return cell, {item["arm"]: item for item in inventory}


def _dev_pass_v44(template, uid, root):
    """Bind the template's compact checkpoint to a synthetic single-attempt shard."""
    item = dict(template, root_id=int(root), attempt_uid=uid, manifest_first_uid=uid,
                row_digest=canonical_digest([uid, template["row_digest"]]))
    item["checkpoint"] = dict(template["checkpoint"])
    _reseal_attempt(item["checkpoint"], attempt_uid=uid)
    for field in ("start", "finish"):
        event = item[field] = dict(template[field])
        if field == "finish":
            event.update(row_digest=item["row_digest"], checkpoint_digest=item["checkpoint"]["sha256"],
                         checkpoint_chain_digest=canonical_digest([uid, event["checkpoint_chain_digest"]]))
        _reseal_attempt(event, root_id=int(root), attempt_uid=uid, manifest_first_uid=uid,
                        cell=[int(root), item["regime"], event["arm"]])
    return item


@lru_cache(maxsize=1)
def _dev_sources_v44():
    docs = _manifest()["exclusion_sources"]
    sources = dict(dev_criticality=docs["dev_criticality_v1"], discover=docs["dev_manifest_v2"],
                   dev_stress=historical._production_stress(docs))
    # The amended adjudicator deliberately uses the same frozen workers.
    workers = json.loads((DOCS / "turn17_receipts/t17_v43_dev_qual_discover_6arm_signed.json").read_bytes())
    return sources, workers


@lru_cache(maxsize=None)
def _dev_qualification_v44(partition, roster, variant=None):
    sources, workers = _dev_sources_v44()
    source = sources[partition]
    families = v4._families(v4._roots(source, partition))
    seals = {name: workers["policy_seals"][name] for name in roster}
    options = dict(protocol_version=VERSION, executable_commit=workers["executable_commit"],
                   runtime_dependency_digest=workers["runtime_dependency_digest"],
                   native_backend_seal=workers["native_backend_seal"], selection_public_key=PUBLIC,
                   follower_cohort=COHORT)
    reg = dict(options, active_seals=seals, tree_artifacts=workers["tree_artifacts"])
    ledger, inventory = {}, []
    variant_root = next(iter(families))
    for root, family in families.items():
        for regime in v4._regimes(partition):
            # One failed family in Discover exceeds the rehearsal limit while
            # leaving all 48 mandatory E outcomes safe.
            case = variant if regime == "E_R" and root == variant_root else None
            if variant == "burden":
                case = variant if regime == "N" else None
            template, passes = _dev_template_v44(regime, case)
            cell = dict(template, family_uid=family, arms={})
            if "V4.2" not in roster:
                cell.pop("v42_comparator_burden", None)
            for name in roster:
                uid = f"{partition}/{root}/{regime}/{name}"
                item = _dev_pass_v44(passes[name], uid, root)
                inventory.append(item)
                cell["arms"][name] = dict(template["arms"][name], attempt_uid=uid, trajectory_digest=item["row_digest"])
            witness = cell["emergency_candidate_identity_witness"]
            cell["emergency_candidate_identity_witness"] = screen.PhysicalIdentityWitnessV44(
                witness["ref_physical_digest"], witness["cand_physical_digest"], cell["arms"][M]["attempt_uid"],
                cell["arms"][V]["attempt_uid"], witness["mismatch_reason"]).to_dict()
            ledger[f"{root}/{regime}/exogenous"] = cell
    inventory.sort(key=lambda item: item["attempt_uid"])
    score = v4._score(ledger, partition, expected_roots=families, protocol_version=VERSION)
    receipt = dict(v4._dev_metadata(reg, partition, source["sha256"], families), **score,
                   tree_workers={n: w for n, w in workers["tree_workers"].items() if n in roster},
                   episodes=v4._serialize(ledger), attempt_inventory=inventory,
                   attempt_inventory_digest=canonical_digest(inventory))
    v4._sign_receipt(reg, receipt, KEY)
    return receipt, seals, options


def _registration_panels_v44(roster=v4.ROSTER_V4_4):
    panels = {}
    for panel in v4._DEV:
        panels[panel], seals, options = _dev_qualification_v44(panel, roster)
    return panels, seals, options


def _readiness_exposure_panel_v44():
    panels, _, _ = _registration_panels_v44()
    receipt, _, _ = _dev_qualification_v44("discover", v4.ROSTER_V4_4, "impact")
    return dict(panels, discover=receipt), receipt


@pytest.mark.parametrize("roster", [v4.ROSTER_V4_4, v4.ROSTER_V4_4 + ("V4.2",)])
def test_r19_complete_signed_dev_panels_authorize_registration(roster):
    panels, _, _ = _registration_panels_v44(roster)
    for name, roots in (("dev_criticality", 84), ("discover", 48), ("dev_stress", 72)):
        receipt = panels[name]
        assert len(receipt["root_families"]) == roots
        assert len(receipt["episodes"]) == roots * 4
        assert len(receipt["attempt_inventory"]) == roots * 4 * len(roster)
    assert v4.ready_for_stage_1b_registration(panels, selection_public_key=PUBLIC, return_reasons=True) == (True, [])


def test_r22_p0_06_readiness_requires_an_independently_trusted_dev_signer():
    panels, seals, options = _registration_panels_v44()
    ready = v4.ready_for_stage_1b_registration
    assert ready(panels) is False
    assert ready(panels, return_reasons=True) == (False, ["selection_public_key"])
    for invalid in ("g"*64, "0"*64):
        assert ready(panels, selection_public_key=invalid, return_reasons=True) == (False, ["selection_public_key"])

    other = historical.ed.ed25519_public_key_from_seed(bytes(32)).hex()
    assert ready(panels, selection_public_key=other, return_reasons=True) == (
        False, [panel + ".selection_public_key" for panel in panels])
    with pytest.raises(ValueError, match=r"discover\.selection_public_key"):
        v4.build_overlay_registration_v4({}, stage="1B", active_seals=seals, dev_qualification_receipts=panels,
                                         **dict(options, selection_public_key=other))


def test_t17_12_dev_qualification_with_failed_final_compatibility_cannot_authorize_registration():
    panels, receipt = _readiness_exposure_panel_v44()
    assert receipt["status"] == v4._QUALIFIED and not receipt["failed_gates"]
    assert len(receipt["impact_interval_exposure_failures"]) == 1
    key, = receipt["impact_interval_exposure_failures"]
    assert receipt["episodes"][key]["edges"]["emergency_to_candidate"]["classification"] == "IMPACT_INTERVAL_AMBIGUITY"
    assert receipt["exposure_failure_ucb_95"] == cert.clopper_pearson_upper(1, 12) > .25
    for report in ("common_primary_cert_compatibility", "final_panel_compatibility_v4_4"):
        assert receipt[report]["compatible"] is False
    assert v4.ready_for_stage_1b_registration(panels, selection_public_key=PUBLIC, return_reasons=True) == (False, [
        "discover.exposure_bound_compatible", "discover.exposure_failure_ucb_95",
        "discover.common_primary_cert_compatibility", "discover.final_panel_compatibility_v4_4"])
    _, seals, options = _registration_panels_v44()
    with pytest.raises(ValueError, match="not ready for Stage 1B registration"):
        v4.build_overlay_registration_v4({}, stage="1B", active_seals=seals,
                                         dev_qualification_receipts=panels, **options)


def _resigned_discover_v44(panels, receipt):
    changed = dict(receipt)
    changed.pop("signature")
    v4._sign_receipt(changed, changed, KEY)
    return v4.ready_for_stage_1b_registration(dict(panels, discover=changed), selection_public_key=PUBLIC,
                                              return_reasons=True)


@pytest.mark.parametrize("field", [
    "episodes", "edges", "burden", "physical_evidence_digest", "completed", "timeout",
    "emergency_candidate_identity_witness", "terminal_reason", "task_terminal_reason", "attempt_inventory",
    "tree_workers", "unverified_field",
])
def test_r19_signed_dev_projections_and_extensions_are_never_ready(field):
    panels, _, _ = _registration_panels_v44()
    changed = dict(panels["discover"])
    if field == "unverified_field":
        changed[field] = True
    elif field in changed:
        del changed[field]
    else:
        episodes = changed["episodes"] = dict(changed["episodes"])
        key = next(k for k in episodes if "/N/" in k)
        cell = episodes[key] = deepcopy(episodes[key])
        del (cell if field in cell else cell["arms"][V])[field]
    assert _resigned_discover_v44(panels, changed) == (False, ["discover.invalid_signature_or_receipt"])


@pytest.mark.parametrize("field,value", [
    ("net_verified_E", 1), ("c_n_full_horizon", .01), ("Pass_55", False), ("c_n", .01),
    ("exposure_failure_ucb_95", .1), ("status", v4._STOP), ("direct_edge_count", 0),
    ("LostT1", False), ("final_panel_compatibility_v4_4", {"compatible": True}),
])
def test_r19_resigned_score_must_match_every_recomputed_field(field, value):
    panels, _, _ = _registration_panels_v44()
    changed = dict(panels["discover"], **{field: value})
    assert _resigned_discover_v44(panels, changed) == (False, ["discover.invalid_signature_or_receipt"])


def test_r19_readiness_binds_design_execution_and_producer_passes(tmp_path):
    panels, _, _ = _registration_panels_v44()
    ready = partial(v4.ready_for_stage_1b_registration, selection_public_key=PUBLIC)
    assert ready(list(panels.values()))
    assert ready([panels["discover"]] * 3, return_reasons=True) == (False, ["dev_panel_coverage"])
    assert ready(panels, geometry_commitment_sha256="f"*64, return_reasons=True) == (
        False, ["geometry_commitment_sha256"])
    receipt = panels["discover"]
    broken = dict(receipt, signature="0"*128)
    assert ready(dict(panels, discover=broken), return_reasons=True) == (False, ["discover.invalid_signature_or_receipt"])
    inventory = receipt["attempt_inventory"][1:]
    for changes in (dict(attempt_inventory=inventory, attempt_inventory_digest=canonical_digest(inventory)),
                    dict(manifest_sha256="0"*64), dict(root_families={}), dict(automatic_stage3=True)):
        assert _resigned_discover_v44(panels, dict(receipt, **changes)) == (
            False, ["discover.invalid_signature_or_receipt"])
    # The cached limits must be invalidated even if an altered design repeats the original seal.
    path = tmp_path / "docs/hegel_contingency/turn16_receipts/t16_stage1b_manifest_v4_2.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(sha256=v4._READINESS["geometry_manifest_sha256"])))
    with patch.object(screen, "PROJECT", tmp_path):
        assert ready(panels, return_reasons=True) == (False, ["geometry_manifest_sha256"])


def test_r19_readiness_replays_both_terminal_reasons_against_the_task_outcome():
    arm = _dev_template_v44("N")[0]["arms"][V]
    assert arm["completed"] and not arm["timeout"]
    for key in ("terminal_reason", "task_terminal_reason"):
        with pytest.raises(ValueError, match="terminal clock"):
            v4._verify_terminal_clock(dict(arm, **{key: "timeout"}), "N", COHORT, v44=True)
    with pytest.raises(ValueError, match="terminal clock"):
        v4._verify_terminal_clock(dict(arm, terminal_reason="timeout", task_terminal_reason="timeout"),
                                  "N", COHORT, v44=True)


def test_r20_p0_08_completed_parent_cannot_be_relabeled_timeout_to_remove_lost_t1():
    receipt, _, _ = _dev_qualification_v44("discover", v4.ROSTER_V4_4, "parent")
    families = receipt["root_families"]
    limits = v4._compact_limits_v43(dict(selection_manifest=_manifest(), protocol_version=VERSION),
                                    "discover", families)
    ledger = v4._replay_ledger(receipt, "discover", families, v4.ROSTER_V4_4, limits)
    key, = receipt["lost_parent_episodes"]
    parent = ledger[key]["arms"][P]
    assert receipt["LostT1"] == 1 and parent["safe"] and "/E_R/" in key
    assert parent["task_terminal_tick"] == 310 and parent["task_route_position_m"] == 57.
    parent.update(safe=False, timeout=True, task_timeout=True, completed=False, geometric_completed=False,
                  task_completed=False, task_geometric_completed=False, task_terminal_reason="timeout",
                  terminal_reason="timeout")
    score = v4._score(ledger, "discover", expected_roots=families, protocol_version=VERSION)
    assert score["LostT1"] == 0
    forged = dict(receipt, episodes=v4._serialize(deepcopy(ledger)), **score)
    with pytest.raises(ValueError, match="terminal clock"):
        v4._replay_ledger(forged, "discover", families, v4.ROSTER_V4_4, limits)
    panels, _, _ = _registration_panels_v44()
    assert _resigned_discover_v44(panels, forged) == (False, ["discover.invalid_signature_or_receipt"])

    # A legacy brake still awaiting rear rest can legitimately time out at this station.
    legacy = "irreversible_legacy"
    v4._verify_terminal_clock(dict(parent, ego_brake_frame=1300), "E_R", legacy, v44=True)
    with pytest.raises(ValueError, match="terminal clock"):
        v4._verify_terminal_clock(dict(parent, rear_stop_frame=1310), "E_R", legacy, v44=True)
    old = historical._cell_v43("E_R", timeout=V)["arms"][V]
    v4._verify_terminal_clock(old, "E_R", COHORT)
    with pytest.raises(ValueError, match="terminal snapshot"):
        v4._verify_terminal_clock(dict(old, route_position_m=57.), "E_R", COHORT)


def test_r19_optional_comparator_is_bound_across_panels_and_replayed_for_censoring():
    roster = v4.ROSTER_V4_4 + ("V4.2",)
    panels, _, _ = _registration_panels_v44(roster)
    # Each panel qualifies by itself. The missing V4.2 match is the only difference.
    five, _, _ = _registration_panels_v44()
    mixed = dict(panels, dev_stress=five["dev_stress"])
    assert v4.ready_for_stage_1b_registration(mixed, selection_public_key=PUBLIC, return_reasons=True) == (
        False, ["dev_stress.policy_seals"])
    receipt = panels["discover"]
    seals = {**receipt["policy_seals"], "V4.2": "a"*64}
    ready, reasons = _resigned_discover_v44(panels, dict(receipt, policy_seals=seals))
    assert not ready and "discover.policy_seals" in reasons
    censored, _, _ = _dev_qualification_v44("discover", roster, "censored")
    assert any(issue[1:] == ["V4.2", "right_censored_harm_ambiguity"] for issue in censored["invalid_evidence"])
    # Re-sign the originally qualifying score with the censored attempt and its actual endpoint.
    changes = {k: censored[k] for k in ("episodes", "attempt_inventory", "attempt_inventory_digest")}
    assert _resigned_discover_v44(panels, dict(receipt, **changes)) == (False, ["discover.invalid_signature_or_receipt"])


def _synthetic_producer_clock():
    """Keep sequential producer events ordered across host wall-clock corrections."""
    from datetime import datetime, timedelta
    from itertools import count

    events = count()

    class ProducerClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, tzinfo=tz) + timedelta(seconds=next(events))

    return patch.object(matrix, "datetime", ProducerClock)


def _compact_certificate(case, *, stage="certification", censored=False, emergency=None, retry=False):
    """Build a single-root receipt through producer reconciliation, without invoking the worker backend."""
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    roster = spec["downstream_roster"]
    registration = dict(protocol_version=VERSION, schema=spec["registration"], follower_cohort=COHORT)
    pins = v4._attempt_pins(registration, stage)
    rows = _panel(_comparison_rows(case) if emergency is None else emergency)
    if censored:
        # Keep the E rescue intact. A separate mandatory B5 trajectory loses
        # the struck actor during evidence extension after completing the task.
        row = _row(B5, [(155, 2)], regime="E_R", ticks=161, changes=(59,))
        run = row["run"]
        for source in (row["metrics"], run["timeline"]):
            source.update(task_terminal_tick=157, task_burden_ticks=157, live_ego_drained_frame=1157,
                          post_contact_extension_ticks=4)
        last = run["snapshots"][-1]
        last["actors"].pop(1)
        last["missing_actor_ids"] = run["missing_actor_ids"] = [2]
        rows["1/E_R/exogenous"][B5] = row
    rows = {k: panel for k, panel in rows.items() if k.split("/")[1] in v4._regimes(stage)}
    for panel in rows.values():
        for row in panel.values():
            row.update(pins)
            row["run"].update(pins)
    raw = list(v4._raw_rows(rows))
    if retry:
        for row in rows[E].values():
            for i in range(3):
                row["run"]["decisions"][i]["observation"] = _wire_step_v44(i)
        discarded = _tierl_discard(rows[E][B5], rows[E][M])
        raw.insert(0, (B5, discarded))
    with _synthetic_producer_clock():
        attempts = [_attempts(row for name, row in raw if name == n) for n in roster]

    def synthetic_arm(matrix, reg, name, row, root, regime, *, physical_prefix, attempt_pins):
        trace = screen._physical_trace_v44(row, physical_prefix=physical_prefix)
        return trace, _arm(row, trace), canonical_digest(name)

    with patch.object(v4, "_arm_evidence", synthetic_arm), patch.object(screen, "source_hashes_at", return_value={}):
        ledger, _, history = v4._collect(registration, stage, {"1": rows[E][B]["root"]}, raw,
                                         attempt_manifest=attempts)
    score = v4._score(ledger, stage, protocol_version=VERSION)
    report = dict(pins, **score, schema=v4._receipt_schema(stage, VERSION),
                  partition=stage, candidate=V, parent=P, follower_cohort=COHORT,
                  policy_seals={n: canonical_digest(n) for n in roster},
                  adjudicator_version=spec["adjudicator_version"], tree_artifacts=spec["frozen_workers"]["tree_artifacts"],
                  **history, episodes=v4._serialize(deepcopy(ledger)))
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    return ledger, json.loads(json.dumps(report))


@pytest.fixture(scope="module")
def identity_certificate_v44():
    return _compact_certificate("identity")


@pytest.fixture(scope="module")
def post_certificate_v44():
    return _compact_certificate("post")


def test_t17_13_direct_certification_and_serialized_replay_reproduce_identical_containment(
        identity_certificate_v44, post_certificate_v44):
    seal = PolicySeal("S", "a"*40, tuple((part, "9"*64) for part in PARTS))
    roster = promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"]

    def replay(report):
        return v4._replay_ledger(report, "certification", {"1": "family"}, roster, {"1": [14., 3.5]})

    for case, certificate in (("identity", identity_certificate_v44), ("post", post_certificate_v44)):
        live, report = deepcopy(certificate)
        v4._verify_signature(dict(selection_public_key=PUBLIC), report)
        compact = replay(report)
        direct = cert._cert_containment_v4(ledger_v44=live)
        assert direct == cert._cert_containment_v4(ledger_v44=compact)
        assert direct["status"] == report["inherited_harm_containment"] == "CONTAINED"
        assert not direct["extra_atoms"] and not report["extra_native_harm_atoms"]
        for ledger in (live, compact):
            rows, edges = cert._matrix_pairs_v4(ledger, V, seal.digest(), None)
            stats = cert.compute_incremental_overlay_statistics_v4(
                seal, rows, direct_edges=edges, expected_episode_ids=ledger.keys(),
                delta_by_regime=dict.fromkeys(cert.REGIMES, .05), ledger_v44=ledger)
            assert stats["native_harm_atoms"] and not stats["extra_native_harm_atoms"]
            assert not stats["incremental_harm_atoms"] and not stats["unresolved_edges"]
            joint = v4.evaluate_episode_joint_containment_v44(E, ledger[E])
            assert joint["identity_verified"] is (case == "identity")
            if case == "post":
                (atom,) = joint["inherited_lower"]
                assert atom.kind == "earlier_secondary" and atom.onset_tick == 149
                edge = ledger[E]["edges"]["emergency_to_candidate"]
                assert edge.strict_receipt["verified_post_primary_policy_divergence"]
                assert not edge.exposure_verified
        # The compact verifier must independently bind the witness even if a signer
        # changes the physical commitment and recomputes the outer signature.
        report["episodes"][E]["arms"][M]["physical_evidence_digest"] = "0"*64
        report.pop("signature")
        v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
        with pytest.raises(ValueError):
            replay(report)


def _replay_certificate_v44(report):
    v4._verify_signature(dict(selection_public_key=PUBLIC), report)
    return v4._replay_ledger(report, "certification", {"1": "family"},
                             promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"], {"1": [14., 3.5]})


def _r9_feedback(row, *, obs=6, policy=8, gear=None):
    """Perturb ego velocity, then mirror a PID steering response through the FIFO."""
    run = row["run"]
    steps = run["decisions"]
    steps[obs]["observation"]["ego"]["speed_mps"] += 3.58e-7
    run["snapshots"][obs]["actors"][0]["vx"] += 3.58e-7
    if policy is not None:
        steps[policy]["receipt"]["u_selected"]["steer"] = 3e-6
        applied = policy + run["timeline"]["actuation_delay_ticks"]
        if applied < len(steps):
            steps[applied]["receipt"]["u_applied"]["steer"] = 3e-6
    if gear is not None:
        steps[gear]["receipt"]["u_applied"]["gear"] = 2
    _stamp_ego_commands_v44(run)


@pytest.mark.parametrize("ticks", (157, 158))
def test_r11_p0_04_resigned_departure_cannot_move_or_erase_first_response(ticks):
    rows = {n: _row(n, [(4, 2)]) for n in (B, M, B5)}
    trial = rows[V] = _row(V, [(4, 2)], ticks=ticks, departure=12)
    if ticks == 158:
        _move_ego_v44(trial, 157, x=55.9)
    _r9_feedback(trial, obs=6, policy=8)
    live, report = _compact_certificate(None, emergency=rows)
    replay = _replay_certificate_v44(report)
    for ledger in (live, replay):
        assert ledger[E]["candidate_post_contact_departure_veto"]
        assert ledger[E]["first_applied_diff_vs_emg"] == 8
        assert "compact_non_gear_prefixes" not in ledger[E]["arms"][B5]
        assert all("compact_non_gear_ticks" not in a for a in ledger["1/N/exogenous"]["arms"].values())
        assert all("compact_observation_prefixes" not in a for a in ledger["1/N/exogenous"]["arms"].values())
    cell = report["episodes"][E]
    arms, edges = cell["arms"], cell["edges"]
    assert arms[B]["applied_without_gear_digest"] == arms[M]["applied_without_gear_digest"]
    assert edges["native_to_candidate"]["strict_receipt"]["post_drift_applied_decision_tick"] == 8
    for name in (B, M, V):
        assert arms[name]["compact_non_gear_prefixes"].keys() == {"8", "157"}
        assert arms[name]["compact_non_gear_ticks"].keys() == {"8"}
        assert arms[name]["compact_observation_prefixes"].keys() == {"8"}
    assert arms[M]["compact_non_gear_prefixes"]["157"] != arms[V]["compact_non_gear_prefixes"]["157"]

    def reject(replacement, tick, reason):
        edges["emergency_to_candidate"] = historical._redigest(replacement)
        cell.update(first_applied_diff_vs_emg=tick, binding_failure=False,
                    candidate_post_contact_departure_veto=False, candidate_post_contact_departure_ok=True)
        report.pop("signature")
        v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
        with pytest.raises(ValueError, match=reason):
            _replay_certificate_v44(report)

    altered = deepcopy(edges["emergency_to_candidate"])
    receipt = altered["strict_receipt"]
    if ticks == 157:
        receipt["post_drift_applied_decision_tick"] = 12
        reject(altered, 12, "command commitments")
        # Even a locally consistent pair of substituted prefix proofs cannot
        # contradict the independent native comparison with an identical tape.
        for name in (M, V):
            for field in ("compact_non_gear_prefixes", "compact_non_gear_ticks", "compact_observation_prefixes",
                          "compact_applied_prefixes"):
                arms[name][field]["12"] = arms[name][field]["8"]
            item = next(i for i in report["attempt_inventory"] if i["attempt_uid"] == arms[name]["attempt_uid"])
            item["compact_non_gear_digest"] = screen._compact_non_gear_digest_v44(arms[name])
        report["attempt_inventory_digest"] = canonical_digest(report["attempt_inventory"])
        reject(altered, 12, "across identical command commitments")
    else:
        del receipt["post_drift_applied_decision_tick"]
        reject(altered, None, "command commitments")
        del receipt["matched_horizon"]
        reject(altered, None, "matched horizon")


def _r15_worker_row(name, contact, *, speed=13., delay=0, perturb=0., terminal_front=()):
    """Feed the frozen worker its own delayed, float32 CARLA commands."""
    from ctypes import c_float

    worker = _r13_worker_episode(name)[0].worker.request.side_effect
    row = _row(name, [(contact, 2)], delay=delay)
    run = row["run"]
    queue = [run["decisions"][0]["receipt"]["u_applied"]] * delay
    prefix = None
    for tick, item in enumerate(run["decisions"]):
        measured = speed + (perturb if tick == 6 else 0.)
        run["snapshots"][tick]["actors"][0]["vx"] = measured
        step = _wire_step_v44(tick, speed=measured)
        if terminal_front and tick == len(run["decisions"]) - 1:
            step = make_step(step["decision_ns"], step["ego"], terminal_front, [], [], step["route_waypoints_local"], [])
        offer = worker(step)
        queue.append(offer["u_selected"])
        applied = dict(queue.pop(0), gear=1)
        for key in ("throttle", "steer", "brake"):
            applied[key] = c_float(applied[key]).value
        item.update(observation=step, offered_trace=offer["trace_digest"], worker_prefix_digest=prefix,
                    receipt=worker(dict(cmd="feedback", applied=applied)))
        prefix = matrix.fixtures._next_worker_prefix_v44(prefix, item["receipt"])
    _finalize(row)
    return row


def test_r16_p0_01_b0_worker_prefix_survives_transport_wrapper_reuse():
    def step(t, offset=0.):
        ego = dict(_wire_step_v44(t)["ego"], lateral_offset_m=offset)
        front = [dict(kind="pedestrian", lateral_m=3., gap_m=15. - .65*t, speed_mps=2.4)]
        return make_step(t * 50_000_000, ego, front, [], [], [[10., 0.]], [])

    left, right, replay = (_r13_worker_episode(B)[0] for _ in range(3))
    a, b = left.drive(step(0)), right.drive(step(0, .1))
    assert a["controller_memory_digest"] == b["controller_memory_digest"]
    assert a["observation_digest"] != b["observation_digest"]
    left.worker.request.side_effect = right.worker.request.side_effect
    with pytest.raises(ValueError, match="controller memory prefix"):
        left.drive(step(1))
    assert left.client.apply_batch_sync.call_count == 1
    replay.drive(step(0, .1))
    replay.drive(step(1))
    tape = replay.run["decisions"]

    def verify(ticks):
        return matrix._trace(ticks, B, settings_digest=replay.run["settings_digest"], protocol_version=VERSION)

    assert len(verify(tape)) == 2
    splice = left.run["decisions"] + tape[1:]
    for invalid in (splice, tape):
        with pytest.raises(ValueError, match="controller memory prefix"):
            verify([{k: v for k, v in d.items() if k != "worker_prefix_digest"} for d in invalid])
    with pytest.raises(ValueError, match="controller memory prefix"):
        verify(splice)


@pytest.mark.parametrize("startup", [True, False])
def test_r16_p0_02_attempt_backend_matches_reset_on_reconciliation_and_resume(tmp_path, startup):
    passed = _timeout_worker_row_v44(B)
    if startup:
        failed, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
        failed["run"]["server_confirmed_rpc_timeouts"] = [
            dict(prev_frame=1000, observed_frame=1000, effect="not_applied")]
    else:
        failed = _tierl_discard(passed, None, kind="infra")
    failed["seal"] = dict(native_backend=deepcopy(passed["run"]["native_backend"]))
    failed["run"]["native_backend"]["compiled_binary_sha256"] = "0" * 64
    rows = [deepcopy(failed), passed]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="native_backend"):
        screen.reconcile_attempt_history_v4(rows, {(1, "E", B)}, attempt_manifest=_attempts(rows),
                                            protocol_version=VERSION)
    with pytest.raises(ValueError, match="native_backend"):
        _r15_resume_one(tmp_path / "resume.jsonl", failed)


def test_r16_p0_03_pass_fifo_binds_observation_start_ego_command():
    episode, row, _ = _r13_worker_episode(B)
    run = row["run"]
    launch = run["snapshots"][0]["actors"][0]["command"]
    episode.actuation_queue = matrix.deque([launch])
    for tick in range(3):
        episode.drive(_wire_step_v44(tick))
    run["decisions"][0]["launch_control"] = dict(launch)
    run["timeline"].update(actuation_delay_ticks=1, actuation_delay_s=.05)
    run["criticality_profile"] = row["root"]["criticality_profile"] = dict(actuation_delay_s=.05)
    matrix._verify_attempt_fifo_v44(row)
    launch["throttle"] = .875
    assert run["decisions"][0]["receipt"]["u_applied"]["throttle"] == .2
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="FIFO"):
        screen.reconcile_attempt_history_v4([row], {(1, "E", B)}, attempt_manifest=_attempts([row]),
                                            protocol_version=VERSION)


@pytest.mark.parametrize("version", [promotion.OVERLAY_PROTOCOL_V4_2_VERSION, historical.V43])
def test_r16_p0_11_load_panels_replays_historical_worker_without_v44_prefix(version):
    run, seal, _ = historical._v43_worker(M, ticks=2)
    start = run["decisions"][0]["frame"]
    run.update(seed=1, collisions=[], timeline=dict(observation_start_frame=start, follower_cohort=COHORT))
    row = dict(root_id=1, root={}, arm=M, regime="E", timing="exogenous", mechanism="lead_hard_brake",
               status="PASS", safe=True, run=run, seal=seal, protocol_version=version)

    def load():
        return matrix._load_panels([[row]], iter_rows=iter, require_fifo=True)[0]

    assert len(load()[("1", "E", "exogenous")][M]["trace"]) == 2
    row["protocol_version"] = "unknown"
    with pytest.raises(ValueError, match="protocol_version"):
        load()


def test_r15_p0_08_distinct_float32_responses_follow_observation_drift():
    left, right = _r15_worker_row(M, 4, speed=10.), _r15_worker_row(V, 4, speed=10., perturb=2**-20)
    a, b = (row["run"]["decisions"][6]["receipt"]["u_applied"] for row in (left, right))
    assert (a["throttle"], b["throttle"]) == (.9800000190734863, .9799995422363281)
    assert not telemetry.control_diverged(a, b)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "COMMON_PRIMARY_ONLY"
    assert edge.coupling.reason == "post_contact_numerical_divergence"
    assert edge.prefix_end_applied_frame == edge.strict_receipt["post_drift_applied_decision_tick"] == 6
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


def test_r15_p0_09_pending_terminal_offer_is_unresolved():
    front = [dict(kind="pedestrian", gap_m=19., lateral_m=2.1, speed_mps=2.4)]
    left, right = (_r15_worker_row(name, 115, delay=1, terminal_front=front) for name in (B, M))
    a, b = (row["run"]["decisions"][-1]["receipt"] for row in (left, right))
    assert (a["u_selected"]["brake"], b["u_selected"]["brake"]) == (0., .25)
    assert a["u_applied"] == b["u_applied"]
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and edge.first_mismatch_tick == 156
    assert edge.coupling.reason == "unmatched_prefix"
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


def test_r15_p0_13_impact_interval_allows_actuated_primary_impulse_and_binds_common_primary(impact_pair_v44):
    left, right = impact_pair_v44
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "IMPACT_INTERVAL_AMBIGUITY"
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge
    # At f == common (115), ego already applied a different control during
    # [114, 115], so the collision impulse at frame 115 legitimately differs.
    with patch.dict(right["run"]["collisions"][0], normal_impulse=[0., 125., 0.]):
        changed = screen.reconstruct_direct_edge_v44(left, right)
        assert changed.classification == "IMPACT_INTERVAL_AMBIGUITY"
        assert v4._replay_edge(changed.to_dict(), *_edge_arms_v44(changed, left, right), v44=True) == changed
    # Any callback mismatch strictly before f (e.g., frame 114) is still rejected.
    pre_hit = dict(frame=right["run"]["timeline"]["observation_start_frame"] + 114,
                   actor_id=2, other_actor_id=4, raw_event_count=1,
                   normal_impulse=[14., 0., 0.], impulse_norm=14.)
    with patch.dict(right["run"], scene_contacts=[pre_hit]):
        assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"
    # On COMMON_PRIMARY_ONLY (f > common), frame common precedes ego actuation
    # and its 3D impulse vector MUST still match on both raw and compact paths.
    post_left, post_right = _row(M, [(4, 2)]), _row(V, [(4, 2)], changes=(4,))
    post_edge = screen.reconstruct_direct_edge_v44(post_left, post_right)
    assert post_edge.classification == "COMMON_PRIMARY_ONLY"
    with patch.dict(post_right["run"]["collisions"][0], normal_impulse=[0., 125., 0.]):
        assert screen.reconstruct_direct_edge_v44(post_left, post_right).classification == "UNRESOLVED"
        arms = _edge_arms_v44(post_edge, post_left, post_right)
        with pytest.raises(ValueError, match="physical callback"):
            v4._replay_edge(post_edge.to_dict(), *arms, v44=True)


@pytest.mark.parametrize("ticks", (157, 158))
def test_r12_signed_replay_cannot_replace_post_contact_feedback_with_policy(ticks):
    # A later native brake keeps all three command tapes distinct, so no
    # identical-tape chronology check can reject the substitution for us.
    rows = {n: _row(n, [(4, 2)], changes=(24,)) for n in (B, B5)}
    hits = [(4, 2), (20, 4)]
    rows[M] = _row(M, hits, ticks=ticks)
    rows[V] = _row(V, hits, departure=12)
    if ticks == 158:
        _move_ego_v44(rows[M], 157, x=55.9)
    _r9_feedback(rows[M], obs=6, policy=8)
    live, report = _compact_certificate(None, emergency=rows)
    replay = _replay_certificate_v44(report)
    for ledger in (live, replay):
        cell = ledger[E]
        assert cell["candidate_post_contact_departure_veto"]
        joint = v4.evaluate_episode_joint_containment_v44(E, cell)
        assert joint["inherited_atoms"] and not joint["inherited_lower"]
        for label in ("native_to_emergency", "emergency_to_candidate"):
            edge = cell["edges"][label]
            assert edge.coupling.reason == "post_contact_numerical_divergence"
            assert edge.first_mismatch_tick == 6 and edge.strict_receipt["post_drift_applied_decision_tick"] == 8

    for tick in (8, 12):
        policy = _row(M, hits, ticks=ticks, changes=(tick,))
        for label, left, right in (("native_to_emergency", rows[B], policy),
                                   ("emergency_to_candidate", policy, _row(V, hits))):
            replacement = screen.reconstruct_direct_edge_v44(left, right)
            assert replacement.coupling.reason == "post_primary_policy_divergence"
            assert replacement.strict_receipt["applied_decision_tick"] == tick
            forged = deepcopy(report)
            cell = forged["episodes"][E]
            cell["edges"][label] = replacement.to_dict()
            # The episode sweep also rejects a forged observation at the
            # applied tick, before it can affect the inherited harm bound.
            error = "compact_observation_prefixes" if tick == 8 else "three command tapes"
            with pytest.raises(ValueError, match=error):
                v4.evaluate_episode_joint_containment_v44(E, cell)
            forged.pop("signature")
            v4._sign_receipt(dict(selection_public_key=PUBLIC), forged, KEY)
            error = "observation prefixes" if tick == 8 else "matched command commitments"
            with pytest.raises(ValueError, match=error):
                _replay_certificate_v44(forged)


def test_r12_observation_prefix_is_bound_to_pass_inventory(post_certificate_v44):
    report = deepcopy(post_certificate_v44[1])
    report["episodes"][E]["arms"][M]["compact_observation_prefixes"]["114"] = "0"*64
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="compact physical commitments"):
        _replay_certificate_v44(report)


@pytest.mark.parametrize("tick,shifted,classification", [
    (2, 3, "STRICT_CAUSAL"), (3, 4, "IMPACT_INTERVAL_AMBIGUITY"), (4, 2, "COMMON_PRIMARY_ONLY")])
def test_r12_equal_horizon_effect_binds_applied_tick_and_inclusive_observations(tick, shifted, classification):
    left = _row(M, [(4, 2)])
    right = _row(V, [(4, 2)], changes=(tick,))
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == classification
    a, b = _edge_arms_v44(edge, left, right)
    before = [canonical_digest((step["observation"], None, None)) for step in right["run"]["decisions"][:tick+1]]
    expected = canonical_digest([(value, (None, None)) for value in before[:-1]] + [(before[-1], None)])
    assert a["compact_observation_prefixes"] == b["compact_observation_prefixes"] == {str(tick): expected}
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge
    moved = screen.reconstruct_direct_edge_v44(left, _row(V, [(4, 2)], changes=(shifted,)))
    with pytest.raises(ValueError, match="matched command commitments"):
        v4._replay_edge(moved.to_dict(), a, b, v44=True)
    for proof, error in (({}, "command commitments"), ({str(tick): "z"*64}, "SHA-256"),
                         ({str(tick): "0"*64}, "observation prefixes")):
        with patch.dict(b, compact_observation_prefixes=proof), pytest.raises(ValueError, match=error):
            v4._replay_edge(edge.to_dict(), a, b, v44=True)


@pytest.fixture(scope="module")
def impact_pair_v44():
    rows = _comparison_rows("rescue")
    left, right = rows[B], rows[M]
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "IMPACT_INTERVAL_AMBIGUITY"
    assert edge.strict_receipt["applied_decision_tick"] == 114
    assert edge.strict_receipt["effective_state_frame"] == edge.common_primary_tick == 115
    return left, right


def _assert_lead_mismatch_v44(left, right, tick, field):
    frame = right["run"]["snapshots"][tick]
    lead = frame["actors"][1]
    assert lead["actor_id"] == right["run"]["actors"]["lead"]
    if field == "missing_actor_ids":
        edit = patch.dict(frame, missing_actor_ids=[lead["actor_id"]], actors=frame["actors"][::2])
    else:
        changed = dict(lead[field], steer=.01) if field == "command" else [1., 2., 3.]
        edit = patch.dict(lead, {field: changed})
    with edit:
        edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED"
    assert edge.coupling.reason == "pre_divergence_physics_mismatch"
    assert not edge.strict_receipt["prefix_verified"]


@pytest.mark.parametrize("field", ("command", "extent", "box_offset", "missing_actor_ids"))
def test_r11_p0_05_scripted_actor_must_match_at_effective_impact_frame(impact_pair_v44, field):
    _assert_lead_mismatch_v44(*impact_pair_v44, 115, field)


@pytest.mark.parametrize("common", (4, None))
@pytest.mark.parametrize("field", ("command", "extent", "box_offset", "missing_actor_ids"))
def test_r12_non_ego_must_match_at_effective_frame_before_impact_or_rescue(common, field):
    left = _row(M, [(4, 2)], ticks=10)
    right = _row(V, [(common, 2)] if common else (), ticks=10, changes=(2,))
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "STRICT_CAUSAL" and edge.strict_receipt["effective_state_frame"] == 3
    assert edge.rescue_credit_allowed is (common is None)
    _assert_lead_mismatch_v44(left, right, 3, field)


@pytest.mark.parametrize("field", ("extent", "box_offset"))
def test_r12_after_effective_frame_rear_control_can_change_but_geometry_cannot(field):
    left = _row(M, [(4, 2)], regime="E_R", ticks=10)
    right = _row(V, regime="E_R", ticks=10, changes=(2,))
    run = right["run"]
    rear = run["snapshots"][4]["actors"][2]
    assert rear["actor_id"] == run["actors"]["rear"]
    rear["command"]["steer"] = 3e-6
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "STRICT_CAUSAL" and edge.rescue_credit_allowed

    start, finish = _attempts([right])
    rear[field][2] += 1e-7
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed
    assert edge.coupling.reason == "missing_physical_evidence"
    # Re-seal the changed row so reconciliation reaches the physical tape.
    chain = finish["checkpoints"]
    finish = matrix._attempt_event_v44(right, "FINISH", 1, None, chain)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="rigid actor geometry"):
        screen.reconcile_attempt_history_v4(
            [(V, right)], {(1, "E_R", V)}, attempt_manifest=[start, dict(finish, checkpoints=chain)],
            protocol_version=VERSION)


def test_r11_p0_06_gear_only_cannot_replace_a_strict_effect_in_signed_replay():
    rows = {n: _row(n) for n in (B, M, B5, V)}
    rows[V]["run"]["decisions"][2]["receipt"]["u_applied"]["gear"] = 2
    _stamp_ego_commands_v44(rows[V]["run"])
    _, report = _compact_certificate(None, emergency=rows)
    assert _replay_certificate_v44(report)[E]["edges"]["native_to_candidate"].classification == "UNRESOLVED"
    cell = report["episodes"][E]
    left, right = (cell["arms"][n] for n in (B, V))
    assert left["applied_commands_digest"] != right["applied_commands_digest"]
    assert left["applied_without_gear_digest"] == right["applied_without_gear_digest"]
    effect = screen.reconstruct_direct_edge_v44(rows[B], _row(V, changes=(2,)))
    assert effect.classification == "STRICT_CAUSAL" and effect.coupling.reason == "applied_divergence"
    cell["edges"]["native_to_candidate"] = effect.to_dict()
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="command commitments"):
        _replay_certificate_v44(report)


@pytest.mark.parametrize("tick,classification", [
    (2, "STRICT_CAUSAL"), (3, "IMPACT_INTERVAL_AMBIGUITY"), (4, "COMMON_PRIMARY_ONLY")])
def test_r11_p0_06_unequal_horizon_effect_needs_actual_non_gear_change_at_tick(tick, classification):
    left = _row(M, [(4, 2)])
    right = _row(V, [(4, 2)], ticks=158, changes=(tick,))
    _move_ego_v44(right, 157, x=55.9)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == classification
    a, b = _edge_arms_v44(edge, left, right)
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge
    for field, index, value in (
            ("compact_non_gear_prefixes", "157", a["compact_non_gear_prefixes"]["157"]),
            ("compact_non_gear_prefixes", str(tick), "0"*64),
            ("compact_non_gear_ticks", str(tick), a["compact_non_gear_ticks"][str(tick)])):
        with patch.dict(b[field], {index: value}), pytest.raises(ValueError, match="command commitments"):
            v4._replay_edge(edge.to_dict(), a, b, v44=True)


@pytest.mark.parametrize("regime,common,obs,applied,departure,veto", [
    ("E", 114, 115, 116, 116, False),
    ("E_R", 114, 115, 116, 116, False),
    ("E_R", 116, 119, 121, 119, False),
    ("E", 4, 6, 8, 12, True),
])
def test_r10_p0_04_post_drift_departure_uses_original_applied_tick(regime, common, obs, applied, departure, veto):
    ref = _row(M, [(common, 2)], regime=regime)
    trial = _row(V, [(common, 2)], regime=regime, departure=departure)
    _r9_feedback(trial, obs=obs, policy=applied)
    edge = screen.reconstruct_direct_edge_v44(ref, trial)
    assert edge.classification == "COMMON_PRIMARY_ONLY"
    assert edge.strict_receipt["applied_decision_tick"] is None
    assert edge.strict_receipt["post_drift_applied_decision_tick"] == applied
    arms = dict(zip((M, V), _edge_arms_v44(edge, ref, trial)))
    assert v4._replay_edge(edge.to_dict(), arms[M], arms[V], v44=True) == edge
    cell = dict(regime=regime, arms=arms, edges=dict(emergency_to_candidate=edge))
    result = v4._departure_v44(cell, dict(incremental_atoms=()))
    assert result["first_applied_diff_vs_emg"] == applied
    assert result["candidate_post_contact_departure_veto"] is result["binding_failure"] is veto


def test_r10_p0_04_reject_missing_or_forged_drift_tick_allow_gear_only_and_unequal_lengths():
    left, right = (_row(n, [(4, 2)]) for n in (M, V))
    _r9_feedback(right)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    arms = _edge_arms_v44(edge, left, right)
    for tick in (False, None, 5, 157, "omit"):
        data = edge.to_dict()
        if tick == "omit":
            del data["strict_receipt"]["post_drift_applied_decision_tick"]
        else:
            data["strict_receipt"]["post_drift_applied_decision_tick"] = tick
            with pytest.raises(ValueError, match="post-drift"):
                DirectEdgeEvidenceV4.from_dict(historical._redigest(data))
        with pytest.raises(ValueError, match="post-drift|outside matched"):
            v4._replay_edge(historical._redigest(data), *arms, v44=True)
    data = edge.to_dict()
    data["strict_receipt"].update(matched_horizon=158, post_drift_applied_decision_tick=157)
    with pytest.raises(ValueError, match="outside matched"):
        v4._replay_edge(historical._redigest(data), *arms, v44=True)
    for ticks, gear in ((157, 7), (158, None)):
        right = _row(V, [(4, 2)], ticks=ticks)
        _r9_feedback(right, policy=None, gear=gear)
        if ticks > 157:
            # Reach the 56 m completion threshold one tick later.
            _move_ego_v44(right, 157, x=55.9)
        edge = screen.reconstruct_direct_edge_v44(left, right)
        assert edge.coupling.reason == "post_contact_numerical_divergence"
        assert "post_drift_applied_decision_tick" not in edge.strict_receipt
        assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


@pytest.mark.parametrize("field", ("command", "extent", "box_offset"))
def test_r10_p0_05_exact_actor_prefix_includes_impact_even_after_ego_pose_drift(field):
    left, right = (_row(n, [(4, 2)], ticks=10) for n in (M, V))
    _r9_feedback(right)
    frames = right["run"]["snapshots"]
    frames[4]["actors"][0]["y"] = .05
    for tick in (3, 4, 5, 9):
        actor = frames[tick]["actors"][1]
        changed = dict(actor[field], steer=.01) if field == "command" else [1., 2., 3.]
        with patch.dict(actor, {field: changed}):
            edge = screen.reconstruct_direct_edge_v44(left, right)
            if tick in (5, 9) and field == "command":
                # After the shared primary contact, post-contact numerical drift
                # may already affect non-ego commands through post_drift + 1.
                assert edge.coupling.reason == "post_contact_numerical_divergence"
            else:
                assert edge.classification == "UNRESOLVED"
                assert edge.coupling.reason == "pre_divergence_physics_mismatch"
    # A pure state mismatch reaches the no-policy branch of the classifier.
    right = _row(V, [(4, 2)], ticks=10)
    actor = right["run"]["snapshots"][4]["actors"][1]
    actor[field] = dict(actor[field], steer=.01) if field == "command" else [1., 2., 3.]
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"


def test_r10_p0_06_compact_applied_commitments_bind_every_effect_and_no_divergence():
    left, twin = (_row(n, [(4, 2), (12, 4)]) for n in (M, V))
    twin["run"]["snapshots"][1]["actors"][0]["roll"] = 1e-7
    same = screen.reconstruct_direct_edge_v44(left, twin)
    arms = _arm(left), _arm(twin)
    assert same.coupling.reason == "no_divergence"
    assert v4._replay_edge(same.to_dict(), *arms, v44=True) == same
    for tick, classification in ((2, "STRICT_CAUSAL"), (3, "IMPACT_INTERVAL_AMBIGUITY"), (4, "COMMON_PRIMARY_ONLY")):
        right = _row(V, [(4, 2), (12, 4)], changes=(tick,))
        effect = screen.reconstruct_direct_edge_v44(left, right)
        assert effect.classification == classification
        with pytest.raises(ValueError, match="command commitments"):
            v4._replay_edge(effect.to_dict(), *arms, v44=True)
        with pytest.raises(ValueError, match="command commitments"):
            v4._replay_edge(same.to_dict(), arms[0], _arm(right), v44=True)
    for index, vector in ((0, [125.00001, 0., 0.]), (1, [0., 125., 0.])):
        with patch.dict(twin["run"]["collisions"][index], normal_impulse=vector, impulse_norm=hypot(*vector)):
            actual = screen.reconstruct_direct_edge_v44(left, twin)
            assert actual.classification == "COMMON_PRIMARY_ONLY"
            assert v4._replay_edge(actual.to_dict(), *_edge_arms_v44(actual, left, twin), v44=True) == actual
            with pytest.raises(ValueError, match="physical callback"):
                v4._replay_edge(same.to_dict(), arms[0], _arm(twin), v44=True)


@pytest.mark.parametrize("numerical", (True, False))
def test_r10_p1_03_standalone_primary_vectors_match_through_common(numerical):
    rows = {n: _row(n, [(4, 2)], changes=(8,) if n == V and not numerical else ())
            for n in (B, M, B5, V)}
    if numerical:
        _r9_feedback(rows[V])
    cell = _cell(rows)
    edge = cell["edges"]["emergency_to_candidate"]
    assert edge.classification == "COMMON_PRIMARY_ONLY"
    for impulse, valid in (([125.00001, 0., 0.], True), ([0., 125., 0.], False)):
        rows[V]["run"]["collisions"][0].update(normal_impulse=impulse, impulse_norm=hypot(*impulse))
        cell["arms"][V].update(_arm(rows[V]))
        cell["emergency_candidate_identity_witness"] = _witness(rows[M], rows[V])
        result = v4.diagnose_final_panel_compatibility_v4_4({E: cell})
        assert bool(result["invalid_evidence"]) is not valid
        if not valid:
            assert "physical callback" in result["invalid_evidence"][0][-1]


def test_r10_p1_04_expanded_external_scene_callbacks_agree_for_diagnostic_identity_and_replay():
    rows = _comparison_rows("identity")
    for name, row in rows.items():
        run = row["run"]
        count = 2 if name == V else 1
        run["scene_contacts"] = [
            dict(frame=run["timeline"]["observation_start_frame"] + 37, actor_id=2,
                 other_actor_id=external, normal_impulse=[14., 0., 0.], raw_event_count=count,
                 raw_impulses=[[14., 0., 0.]] * count)
            for external in ((98,) if count == 2 else (98, 99))]
        _finalize(row)
    cell = _cell(rows)
    for name, arm in cell["arms"].items():
        assert len(arm["scene_contact_events"]) == 2
        attempt = dict(checkpoint=matrix._attempt_checkpoint_v44(rows[name]["run"]),
                       raw_scene_callbacks=2, scene_contacts=len(rows[name]["run"]["scene_contacts"]))
        screen.verify_attempt_contacts_v44(arm, attempt)
        assert v4._scene_clock_matches(arm, attempt)
    assert cell["emergency_candidate_identity_witness"]["verified"]
    assert v4.evaluate_episode_joint_containment_v44(E, cell)["identity_verified"]
    assert not v4.diagnose_final_panel_compatibility_v4_4({E: cell})["invalid_evidence"]


@pytest.mark.parametrize("delay,gear", [(0, None), (0, 9), (1, None), (1, 7)])
def test_r9_post_contact_pid_response_replays_without_credit(delay, gear):
    left = _row(M, [(4, 2)], delay=delay)
    right = _row(V, [(4, 2)], delay=delay, start=2000)
    _r9_feedback(right, gear=gear)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    receipt = edge.strict_receipt
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.common_primary_tick == 4
    assert edge.coupling.reason == receipt["divergence_kind"] == "post_contact_numerical_divergence"
    assert edge.first_mismatch_tick == edge.coupling.coupling_failure_tick == edge.prefix_end_applied_frame == 6
    assert receipt["prefix_verified"] and receipt["fifo_delay"] == delay
    assert all(receipt[k] is None for k in ("selection_tick", "actuation_source_tick", "applied_decision_tick",
                                            "effective_state_frame", "first_gear_divergence_tick"))
    assert not receipt["verified_post_primary_policy_divergence"]
    assert edge.primary_verified and not edge.suffix_verified
    assert not (edge.rescue_credit_allowed or edge.retention_credit_allowed or edge.exposure_verified)
    assert not _witness(left, right)["verified"]
    arms = _edge_arms_v44(edge, left, right)
    tapes = {row["attempt_uid"]: matrix.physical_callbacks_v44(row["run"]) for row in (left, right)}
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True, observed_contacts=tapes) == edge
    tapes[right["attempt_uid"]][0][4] = [0., 125., 0.]
    with pytest.raises(ValueError, match="compact physical callback"):
        v4._replay_edge(edge.to_dict(), *arms, v44=True, observed_contacts=tapes)


@pytest.mark.parametrize("obs,policy,first", [(4, 4, 4), (6, 8, 5), (6, None, 4)])
def test_r9_numerical_drift_precedes_unequal_horizons(obs, policy, first):
    left = _row(M, [(4, 2)], ticks=11)
    right = _row(V, [(4, 2), (5, 4)] if first == 5 else [(4, 2)], ticks=10)
    _r9_feedback(right, obs=obs, policy=policy, gear=obs)
    if first == 4:
        right["run"]["snapshots"][4]["actors"][0]["y"] = .05
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "COMMON_PRIMARY_ONLY"
    assert edge.coupling.reason == "post_contact_numerical_divergence"
    assert edge.first_mismatch_tick == first and edge.prefix_end_applied_frame == obs
    assert v4._edge_within_matched_horizon(edge, left["metrics"], right["metrics"])
    # Both the bounded scan (including p == common) and the full scan must catch this.
    right["run"]["collisions"][0]["normal_impulse"] = [0., 125., 0.]
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"


def test_r9_post_contact_pid_containment_and_exposure_survive_signed_replay():
    # Both interventions precede impact and introduce the same secondary contact.
    rows = {n: _row(n, [(4, 2)], delay=1) for n in (B, B5)}
    rows.update({n: _row(n, [(4, 2), (20, 4)], delay=1, changes=(1,)) for n in (M, V)})
    _r9_feedback(rows[V], gear=9)
    live, report = _compact_certificate(None, emergency=rows)
    replay = _replay_certificate_v44(report)
    assert live[E]["edges"] == replay[E]["edges"]
    edges = live[E]["edges"]
    assert edges["native_to_emergency"].classification == edges["native_to_candidate"].classification == "STRICT_CAUSAL"
    assert edges["emergency_to_candidate"].classification == "COMMON_PRIMARY_ONLY"
    assert not live[E]["emergency_candidate_identity_witness"]["verified"]
    joint = v4.evaluate_episode_joint_containment_v44(E, live[E])
    assert joint == v4.evaluate_episode_joint_containment_v44(E, replay[E])
    assert joint["status"] == "CONTAINED" and not joint["identity_verified"]
    assert joint["native_atoms"] == joint["inherited_lower"] and not joint["incremental_atoms"]
    assert [atom.kind for atom in joint["native_atoms"]] == ["secondary_role"]
    diagnostics = v4.diagnose_final_panel_compatibility_v4_4(live)
    assert diagnostics == v4.diagnose_final_panel_compatibility_v4_4(replay)
    assert not diagnostics["out_of_horizon_edges"]
    for result in (report, diagnostics):
        assert not result["invalid_evidence"] and result["unresolved_binding_edges"] == 0
        assert result["inherited_harm_containment"] == "CONTAINED"
        assert result["common_primary_exposure_failures"] == [E]
        assert result["exposure_failure_families"] == ["family"]

    # R10 P0-04 and P0-06. Re-sign both substitutions while retaining the
    # independently reconciled command tapes and the original outcomes.
    altered = edges["emergency_to_candidate"].to_dict()
    assert altered["strict_receipt"].pop("post_drift_applied_decision_tick") == 9
    same = screen.reconstruct_direct_edge_v44(rows[M], rows[M])
    for replacement in (historical._redigest(altered), same.to_dict()):
        report["episodes"][E]["edges"]["emergency_to_candidate"] = replacement
        report["episodes"][E]["first_applied_diff_vs_emg"] = None
        report.pop("signature")
        v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
        with pytest.raises(ValueError, match="command commitments"):
            _replay_certificate_v44(report)
    # A gear-only explanation also has to agree with the PASS inventory.
    arms = report["episodes"][E]["arms"]
    arms[V]["applied_without_gear_digest"] = arms[M]["applied_without_gear_digest"]
    report["episodes"][E]["edges"]["emergency_to_candidate"] = historical._redigest(altered)
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="compact physical commitments"):
        _replay_certificate_v44(report)


@pytest.mark.parametrize("fault,reason", [
    ("observation", "observation_mismatch"),
    ("state", "pre_divergence_physics_mismatch"),
    ("primary_impulse", "pre_divergence_contact_mismatch"),
    ("primary_role", "pre_divergence_contact_mismatch"),
    ("scene", "pre_divergence_contact_mismatch"),
    ("gear", "autonomous_transmission_state_divergence"),
    ("missing_gear", "missing_applied_gear"),
    ("unexplained", "unexplained_physical_divergence"),
    ("scenario", "scenario_identity_mismatch"),
])
def test_r9_post_contact_pid_requires_a_verified_prefix(fault, reason):
    left, right = (_row(n, [(4, 2)], ticks=10) for n in (M, V))
    run = right["run"]
    if fault == "observation":
        _r9_feedback(right, obs=3, policy=5)
    else:
        _r9_feedback(right, gear=5 if fault == "gear" else None)
    if fault == "state":
        run["snapshots"][3]["actors"][0]["y"] = .05
    elif fault == "primary_impulse":
        run["collisions"][0]["normal_impulse"] = [0., 125., 0.]
    elif fault == "primary_role":
        run["collisions"][0]["other_actor_id"] = 4
    elif fault == "scene":
        run["scene_contacts"] = [dict(frame=1003, actor_id=2, other_actor_id=4, normal_impulse=[14., 0., 0.],
                                      impulse_norm=14., raw_event_count=1)]
    elif fault == "missing_gear":
        del run["decisions"][9]["receipt"]["u_applied"]["gear"]
    elif fault == "unexplained":
        run["decisions"][8]["receipt"]["u_selected"]["steer"] = 0.
    elif fault == "scenario":
        run["seed"] += 1
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and edge.coupling.reason == reason
    assert not edge.strict_receipt["prefix_verified"]


@pytest.mark.parametrize("policy,delay", [(3, 1), (5, 1), (5, 6)])
def test_r9_earlier_policy_is_not_post_contact_feedback(policy, delay):
    left, right = (_row(n, [(4, 2)], ticks=10, delay=delay) for n in (M, V))
    _r9_feedback(right, policy=policy)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.first_mismatch_tick == policy
    if policy == 3:
        assert edge.coupling.reason == "post_primary_policy_divergence"
        assert edge.strict_receipt["applied_decision_tick"] == 4
        assert edge.strict_receipt["verified_post_primary_policy_divergence"]
    else:
        # The earlier offer is applied at obs or is still queued at the horizon.
        assert edge.classification == "UNRESOLVED" and edge.coupling.reason == "observation_mismatch"


def test_r3_p0_01_resigned_rotated_primary_contradicts_compact_prefix(post_certificate_v44):
    live, report = deepcopy(post_certificate_v44)
    edge = live[E]["edges"]["native_to_emergency"]
    assert edge.strict_receipt["effective_state_frame"] == 115
    assert report["inherited_harm_containment"] == "CONTAINED" and report["unresolved_binding_edges"] == 0
    rows = _comparison_rows("post")
    base = rows[B]
    hit = base["run"]["collisions"][0]
    assert hit["frame"] - base["run"]["timeline"]["observation_start_frame"] == 114
    assert hit["normal_impulse"] == [125., 0., 0.]
    hit["normal_impulse"] = [0., 125., 0.]
    raw = _cell(rows)
    joint = v4.evaluate_episode_joint_containment_v44(E, raw)
    assert joint["status"] == "UNRESOLVED" and len(v4._binding_edges_v44(raw, joint)) == 3

    # Reacquire just B0, preserving the old judgments and signing the changed inventory.
    pins = {k: report[k] for k in ("protocol_version", "protocol_digest", "registration_digest")}
    base.update(pins)
    base["run"].update(pins)
    _, (attempt,), _ = screen.reconcile_attempt_history_v4(
        [(B, base)], {(1, "E", B)}, attempt_manifest=_attempts([base]), **pins)
    inventory = report["attempt_inventory"]
    index = next(i for i, a in enumerate(inventory) if a["attempt_uid"] == attempt["attempt_uid"])
    # Rotating the impulse leaves the original commands and observations
    # unchanged. Retain their proofs for the judgments under test.
    arm = raw["arms"][B]
    for field in ("compact_non_gear_prefixes", "compact_non_gear_ticks", "compact_observation_prefixes",
                  "compact_applied_prefixes"):
        arm[field] = live[E]["arms"][B][field]
    attempt["compact_non_gear_digest"] = inventory[index]["compact_non_gear_digest"]
    inventory[index] = attempt
    report["attempt_inventory_digest"] = canonical_digest(inventory)
    report["episodes"][E]["arms"][B] = dict(arm, contact_profile=arm["contact_profile"].to_dict(),
                                            trajectory_digest=attempt["row_digest"])
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="compact physical callback direction/prefix mismatch"):
        _replay_certificate_v44(report)

    for vector in ([-125., 0., 0.], [0., 125., -0.], [0, 125, 0]):
        edited = deepcopy(attempt["checkpoint"])
        edited["observed_contacts"][0][4] = vector
        del edited["sha256"]
        edited["sha256"] = canonical_digest(edited)
        assert not matrix._verified_checkpoint_v44(edited)


@pytest.mark.parametrize("post_contact_drift", (False, True))
def test_r3_p0_01_no_effect_compares_entire_tape_or_through_primary(post_contact_drift):
    left, right = (_row(name, [(114, 2), (149, 4)]) for name in (B, M))
    if post_contact_drift:
        right["run"]["snapshots"][115]["actors"][1]["vy"] += .002
        right["run"]["collisions"][1]["normal_impulse"] = [0., 125., 0.]
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == ("COMMON_PRIMARY_ONLY" if post_contact_drift else "STRICT_CAUSAL")
    assert edge.strict_receipt["effective_state_frame"] is None
    arms = _edge_arms_v44(edge, left, right)
    tapes = {row["attempt_uid"]: matrix.physical_callbacks_v44(row["run"]) for row in (left, right)}
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True, observed_contacts=tapes) == edge
    tapes[right["attempt_uid"]][0 if post_contact_drift else 1][4] = [0., 125., 0.]
    with pytest.raises(ValueError, match="compact physical callback direction/prefix mismatch"):
        v4._replay_edge(edge.to_dict(), *arms, v44=True, observed_contacts=tapes)


def test_r3_p1_03_terminal_snapshot_drift_replays_as_unresolved():
    rows = {name: _row(name) for name in promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"]}
    snapshots = rows[V]["run"]["snapshots"]
    snapshots[1]["actors"][1]["vy"] += 4e-5
    snapshots[157]["actors"][1]["vy"] += .002
    raw, report = _compact_certificate(None, emergency=rows)
    for ledger in (raw, _replay_certificate_v44(report)):
        edge = ledger[E]["edges"]["native_to_candidate"]
        assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed
        assert edge.coupling.reason == "pre_divergence_physics_mismatch"
        assert edge.first_mismatch_tick == edge.coupling.coupling_failure_tick == 157
    arms = raw[E]["arms"]
    for field, tick in (("first_mismatch_tick", 158), ("coupling_failure_tick", 158),
                        ("first_gear_divergence_tick", 157)):
        data = edge.to_dict()
        target = data if field == "first_mismatch_tick" else data["strict_receipt"]
        target[field] = tick
        with pytest.raises(ValueError, match="outside matched"):
            v4._replay_edge(historical._redigest(data), arms[B], arms[V], v44=True)


def test_t17_14_stress_family_8fc33634_receives_no_episode_specific_exception():
    for directory in ("src", "scripts"):
        for path in (screen.PROJECT / directory).rglob("*.py"):
            source = path.read_text()
            assert not any(token in source for token in ("8fc33634", "56/E", "59/E", "59/E_R", "35/E")), path
    classifications = []
    for uid, family in ((59, "8fc33634"), (902, "unrelated")):
        cell = _cell(_comparison_rows("post", root_id=uid, family=family))
        result = v4.evaluate_episode_joint_containment_v44(f"{uid}/E/exogenous", cell)
        classifications.append(canonical_digest(dict(
            edges={k: e.to_dict() for k, e in cell["edges"].items()},
            status=result["status"], lower=sorted((a.kind, a.onset_tick) for a in result["inherited_lower"]),
            legality={n: arm["contact_legality_class"] for n, arm in cell["arms"].items()})))
    assert classifications[0] == classifications[1]


def _observed_lane_v44(geometry, state):
    _, _, offset, lane = matrix._snapshot_route_v43(geometry, state)
    width = lane.lane_width
    return dict(lateral_offset_m=offset, lane_width_m=width, left_boundary_m=-width/2, right_boundary_m=width/2,
                relative_heading_rad=radians(matrix.fixtures.angle_delta(state["yaw"], lane.rotation.yaw)))


def _observed_route_v44(geometry, state):
    tf = SimpleNamespace(location=SimpleNamespace(x=state["x"], y=state["y"]),
                         rotation=SimpleNamespace(yaw=state["yaw"]))
    projected = (matrix.fixtures.project(tf, wp.location) for wp in geometry[1])
    return [[x, y] for x, y in projected if 0. < x <= 30.]


def _observed_curvature_v44(route):
    if len(route) < 3:
        return 0.
    p, q, r = route[:3]
    a = atan2(q[1] - p[1], q[0] - p[0])
    b = atan2(r[1] - q[1], r[0] - q[0])
    return atan2(sin(b - a), cos(b - a)) / 5.


def _acquire(workers, doc, partition, reg=None):
    """Issue worker receipts for each distinct /4 approach on the registered geography."""
    with patch.object(historical, "_snapshots_v43", _snapshots_v44):
        episodes = historical._worker_episodes(workers, doc, partition, registration=reg or dict(protocol_version=VERSION))
    walker_frames, pose_cache, linked_tapes = {}, {}, {}
    current_root = None
    for key, panel in episodes.items():
        for name, row in panel.items():
            run, metrics = row["run"], row["metrics"]
            if row["root"] is not current_root:
                current_root = row["root"]
                pose_cache.clear()
            if metrics["timeout"]:
                # The historical fixture includes a 310-tick timeout with a
                # different interpolation from launch. Use the same root's
                # measured 157-tick approach for all roles in this ladder.
                twin = episodes[f"{row['root_id']}/N/exogenous"][name]
                run.update(decisions=twin["run"]["decisions"], snapshots=twin["run"]["snapshots"])
                metrics.update(ticks=157, completed=True, geometric_completed=True,
                               timeout=False, horizon_seconds=157*.05)
            # Give the worker the projected route before it authenticates each packet.
            speed = matrix._root_physics(row["root"])["ego_speed_mps"]
            approach = name, row["root"]["corridor_uid"], speed
            if approach not in linked_tapes:
                geometry = matrix._route_geometry_v43(row)
                states = [dict(_observed_lane_v44(geometry, s["actors"][0]), speed_mps=speed, speed_limit_mps=speed)
                          for s in run["snapshots"][:-1]]

                def corridor_step(ns, ego, front, rear, side, route, cues):
                    state = run["snapshots"][ns // 50_000_000]["actors"][0]
                    route = _observed_route_v44(geometry, state)
                    ego = dict(ego, yaw_rad=radians(state["yaw"]), curvature_inv_m=_observed_curvature_v44(route))
                    return make_step(ns, ego, front, rear, side, route, cues)

                with patch.object(historical.historical, "make_step", corridor_step):
                    tape = historical._v43_worker(name, ticks=len(states), ego_at=states.__getitem__)[0]["decisions"]
                linked, prefix = [], None
                for tick in tape:
                    receipt = tick["receipt"]
                    if name == B:
                        receipt = dict(receipt, worker_prefix_digest=prefix)
                    linked.append(dict(tick, worker_prefix_digest=prefix, receipt=receipt))
                    prefix = matrix.fixtures._next_worker_prefix_v44(prefix, receipt)
                linked_tapes[approach] = linked
            run["decisions"] = linked_tapes[approach]
            run["timeline"]["ego_brake_frame"] = matrix._first_applied_brake_frame(run)
            metrics.update(progress_m=57., min_rear_gap_m=21.5 if row["regime"] in matrix.REAR_DELAYS else None,
                           peak_decel_mps2=0., peak_jerk_mps3=0.)
            if "pedestrian" in run["actors"]:
                run["snapshots"] = _walker_snapshots_v44(run, walker_frames)
            for hit in run["collisions"]:
                hit.update(actor_id=run["actors"]["ego"], normal_impulse=[90., 0., 0.], impulse_norm=90.)
            _finalize(row, pose_cache=pose_cache)
    with _synthetic_producer_clock():
        return episodes, [_attempts((panel[n] for panel in episodes.values()), shared_tapes=True)
                          for n in next(iter(episodes.values()))]


def test_t17_15_both_historical_v43_and_amended_v44_synthetic_ladders_pass_independently(
        signed_matrix_chain_v43, monkeypatch):
    historical_reg, _, old, workers = signed_matrix_chain_v43
    assert old["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_3_DIGEST
    assert old["incremental_certification"]["approved"] and len(old["episodes"]) == 2400
    selection = _manifest()
    raw = json.loads((DOCS / "turn16_receipts/t16_stage1b_carla_map_crossval_v2_receipt.json").read_bytes())
    geometry = v4.canonical_geometry_receipt_v4(raw)
    committed = v4.selection_v4._committed_geometry_evidence_v4(selection["sha256"])
    assert committed == v4.selection_v4.geometry_evidence_bundle_v4(geometry)
    assert committed["sha256"] == GEOMETRY
    # _v43_worker issues each ladder's distinct first brake via a synthetic
    # planner. Give the independent replay planner the same test policy.
    frozen_replay = matrix._frozen_replay_v44
    brakes = {run["settings_digest"]: run["decisions"][0]["receipt"]["u_base"]["brake"]
              for run, _, _ in workers.values()}

    def ladder_replay(arm, digest):
        server = frozen_replay(arm, digest)
        propose = server.planner.propose

        def synthetic_offer(observation):
            base = propose(observation)
            return historical.replace(base, brake=brakes[digest]) if observation.decision_ns == 0 else base

        server.planner.propose = synthetic_offer
        return server

    monkeypatch.setattr(matrix, "_frozen_replay_v44", ladder_replay)
    historical._cache_worker_traces(monkeypatch)
    docs = selection["exclusion_sources"]
    seals = {n: matrix._recorded_seal(run["arm"], run, plan).digest() for n, (run, plan, _) in workers.items()}
    plan = workers[B][1]
    options = dict(protocol_version=VERSION, active_seals=seals, selection_public_key=PUBLIC,
                   executable_commit=plan["code_commit"], native_backend_seal=plan["native_backend"],
                   follower_cohort=COHORT, runtime_dependency_digest=screen.compute_runtime_dependency_digest_v3(
                       screen.PROJECT))
    receipts = {}
    for panel, doc in (("dev_criticality", docs["dev_criticality_v1"]), ("discover", docs["dev_manifest_v2"]),
                       ("dev_stress", historical._production_stress(docs))):
        episodes, attempts = _acquire(workers, doc, panel)
        result = v4.evaluate_dev_qualification_v4(panel, doc, episodes, attempt_manifest=attempts,
                                                  signing_key=KEY, **options)
        assert result["status"] == v4._QUALIFIED, (result["failed_gates"], result["invalid_evidence"][:3])
        assert result["Pass_50"] and result["Pass_55"]
        receipts[panel] = result
    assert v4.ready_for_stage_1b_registration(receipts, selection_public_key=PUBLIC)
    reg = v4.build_overlay_registration_v4(selection, stage="1B", external_geometry_replay_receipt=geometry,
                                            dev_qualification_receipts=receipts, **options)
    assert reg["stage_mode"] == "stage_1b_12_2a" and len(reg["root_families"]["selection_v4"]) == 48
    assert reg["protocol_digest"] != historical_reg["protocol_digest"]
    chain, counts = {}, []
    for stage, doc, n in (("selection_v4", selection, 192),
                          ("replication_sealed", docs["dev_criticality_v1"], 192),
                          ("unopened_confirmation", docs["dev_manifest_v2"], 240),
                          ("certification", v4.certification_projection_v3(docs["cert_cohort_n120_v1"]), 2400)):
        episodes, attempts = _acquire(workers, doc, stage, reg)
        report = v4.evaluate_overlay_stage_v4(stage, doc, episodes, registration=reg, signing_key=KEY,
                                              attempt_manifest=attempts, **chain)
        assert report["status"] == v4._passed(stage, VERSION), (report["failed_gates"], report["invalid_evidence"][:3])
        assert report["Pass_50"] and report["Pass_55"] and not report["automatic_stage3"]
        assert report["winner_name"] == V and len(report["episodes"]) == n
        assert report["protocol_digest"] == promotion.OVERLAY_PROTOCOL_V4_4_DIGEST
        counts.append(len(report["attempt_inventory"]))
        field = v4._RECEIPTS[stage]
        signed = dict(report)
        digest = signed.pop(field + "_digest")
        assert canonical_digest(signed) == digest
        v4._verify_signature(reg, signed)
        if stage == "selection_v4":
            assert report["status"] == "PASSED_SELECTION_V4_4"
            chain["expected_lock_digest"] = digest
        if stage != "certification":
            chain[field] = report
        else:
            families = reg["root_families"][stage]
            compact = v4._replay_ledger(report, stage, families, v4._roster(reg, stage),
                                        v4._compact_limits_v43(reg, stage, families))
            score = v4._score(compact, stage, protocol_version=VERSION)
            cert._verify_compact_certification_v4(report, compact, score)
            assert report["incremental_certification"]["approved"] and report["W_net"] == 480
    assert counts == [960, 768, 960, 9600] and sum(counts) == 12288


def test_r1_p0_01_earlier_or_worse_post_contact_departure_binds():
    rows = {n: _row(n, [(75, 2)], departure=80 if n == V else 100,
                    changes=(60,) if n == V else ()) for n in (B, M, B5, V)}
    cell = _cell(rows)
    joint = v4.evaluate_episode_joint_containment_v44(E, cell)
    assert not joint["incremental_atoms"]
    result = v4._departure_v44(cell, joint)
    assert result["first_applied_diff_vs_emg"] == 60
    assert result["candidate_post_contact_departure_ok"] is False and result["binding_failure"]
    arm, emergency = cell["arms"][V], cell["arms"][M]
    for diff in (None, 80, 128):
        assert not v4._legality_decision_v44(arm, "E", emergency=emergency,
                                            first_applied_diff_vs_emg=diff)["binding_failure"]
    comparison = dict(emergency, first_illegal_applied_frame=80)
    for extra, veto in ((1e-6, False), (2e-6, True)):
        comparison["max_lane_excess_post_contact_m"] = .25 - extra
        assert v4._legality_decision_v44(arm, "E", emergency=comparison,
                                         first_applied_diff_vs_emg=60)["binding_failure"] is veto


def test_r1_p0_02_pre_contact_tolerance_preserves_raw_measurement():
    row = _row(V, [(75, 2)], departure=80)
    _move_ego_v44(row, 30, y=.8)
    _finalize(row)
    arm = _arm(row)
    assert arm["legal_pre_contact"] and arm["first_illegal_applied_frame"] == 80
    assert arm["max_lane_excess_pre_contact_m"] == pytest.approx(.05)
    assert arm["max_tolerated_lane_excess_pre_contact_m"] == pytest.approx(-.05)
    assert arm["max_lane_excess_post_contact_m"] == pytest.approx(.25)
    assert not v4._legality_decision_v44(arm, "E", emergency=arm)["binding_failure"]


def test_r20_p0_07_task_departure_cannot_be_erased_by_legal_extension_endpoint():
    rows = {name: _row(name, [(155, 2)], ticks=195, changes=(40,) if name == V else ())
            for name in (B, M, B5, V)}
    trial = rows[V]
    _move_ego_v44(trial, 157, y=3.)
    trial["metrics"]["legal"] = False
    _finalize(trial)
    for row in rows.values():
        _latch_earlier_task(row, 157)
    _, report = _compact_certificate(None, emergency=rows)
    assert _replay_certificate_v44(report)[E]["candidate_post_contact_departure_veto"]
    cell = report["episodes"][E]
    arm, emergency = cell["arms"][V], cell["arms"][M]
    assert arm["task_route_lateral_m"] == 3. and arm["route_lateral_m"] == 0.
    assert arm["first_illegal_applied_frame"] == 157 and arm["contact_legality_class"] == "POST_CONTACT_ONLY"
    for field in matrix._contact_aware_legality_v44(trial):
        arm[field] = emergency[field]
    arm["legal"] = True
    cell.update(binding_failure=False, candidate_post_contact_departure_ok=True,
                candidate_post_contact_departure_veto=False)
    _r14_resign_compact_proofs(report)
    with pytest.raises(ValueError, match="terminal lateral offset"):
        _replay_certificate_v44(report)


def test_r20_p0_07_impact_sample_uses_post_window_and_relative_departure_clock():
    arm = _arm(_simulate_terminal())
    profile = arm["contact_profile"]
    arm.update(legal=False, legal_full=False, first_illegal_applied_frame=157,
               contact_legality_class="SAME_FRAME_BOUNDARY_AMBIGUITY", task_route_lateral_m=3.,
               max_lane_excess_post_contact_m=1.25, max_tolerated_lane_excess_post_contact_m=1.15)
    assert v4._legality_decision_v44(arm, "E")["binding_failure"]
    v4._verify_compact_lateral_bounds_v44(arm, profile, 3.5)
    with pytest.raises(ValueError, match="precedes"):
        v4._verify_compact_lateral_bounds_v44(dict(arm, first_illegal_applied_frame=158), profile, 3.5)
    with pytest.raises(ValueError, match="lane excess"):
        v4._verify_compact_lateral_bounds_v44(dict(arm, route_lateral_m=-3.1), profile, 3.5)


def _fake_episode(amended=True):
    api, world, client = Mock(), Mock(), Mock()
    world.get_blueprint_library.return_value.find.return_value.has_attribute.return_value = False
    world.try_spawn_actor.side_effect = [SimpleNamespace(id=i, destroy=lambda: True) for i in range(1, 8)]
    world.spawn_actor.side_effect = lambda *args, **kwargs: Mock()
    client.apply_batch_sync.return_value = [SimpleNamespace(error=None)]
    path = [SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(z=0.), rotation=None))] * 12
    harness = SimpleNamespace(api=api, world=world, client=client, args=SimpleNamespace(worker_python=None),
                              path=path, sign=1)
    run = dict(name="setup", actors={}, models={}, timeline={}, snapshots=[], decisions=[], collisions=[],
               scene_contacts=[], attempt_uid="startup")
    return matrix.fixtures.Episode(harness, run, instrument_all_scene_actors=amended)


def _contact_event(frame, actor, other, impulse):
    return SimpleNamespace(frame=frame, timestamp=frame*.05, actor=SimpleNamespace(id=actor),
                           other_actor=SimpleNamespace(id=other),
                           normal_impulse=SimpleNamespace(x=impulse, y=0., z=0.))


def test_r1_p0_03_every_spawn_has_coverage_and_bilateral_callbacks_survive_close():
    roles = ["ego", "lead", "rear", "van", "cross", "cut_in", "pedestrian"]
    for amended in (False, True):
        episode = _fake_episode(amended)
        with patch.object(matrix.fixtures, "transformed", return_value=SimpleNamespace(z=0.)):
            for role in roles:
                episode.spawn(role, matrix.fixtures.PERSON if role == "pedestrian" else matrix.fixtures.SEDAN, 0.)
        assert set(episode.scene_sensors) == (set(roles[1:]) if amended else {"rear"})
        run = episode.run
        run["timeline"]["observation_start_frame"] = 1000
        for log in (episode.log, *episode.scene_logs.values()):
            log.drain = lambda: None
            log(_contact_event(990, 2, 0, .1))
        matrix.fixtures.clear_settle_contacts(episode)
        assert all(not log.snapshot() for log in episode.scene_logs.values())
        if amended:
            assert run["scene_sensor_roles"] == sorted(roles[1:])
            for actor, other, magnitude in ((2, 4, 2.), (2, 4, 1.), (4, 2, -2.)):
                episode.scene_logs[roles[actor-1]](_contact_event(1037, actor, other, magnitude))
        episode.close()
        if amended:
            assert run["scene_contacts"][0]["raw_impulses"] == [[1., 0., 0.], [2., 0., 0.]]
            assert run["scene_contacts"][0]["raw_event_count"] == 2
            assert matrix.physical_callbacks_v44(run) == [
                [37, "scene", "lead", "van", [1., 0., 0.]], [37, "scene", "lead", "van", [2., 0., 0.]],
                [37, "scene", "van", "lead", [2., 0., 0.]]]
    left, right = _row(M), _row(V)
    right["run"]["scene_sensor_roles"] = ["lead"]
    assert not _witness(left, right)["verified"]
    with pytest.raises(ValueError, match="coverage"):
        matrix._attempt_checkpoint_v44(right["run"])


def test_r1_p0_04_complete_actor_state_and_individual_impulse_vectors():
    left, right = (_row(name, [(65, 2), (91, 4)], scene=True) for name in (M, V))
    for row in (left, right):
        run = row["run"]
        run["scene_contacts"][0].update(impulse_norm=1., normal_impulse=[1., 0., 0.], raw_event_count=2,
                                        raw_impulses=[[1., 0., 0.], [2., 0., 0.]])
    assert _witness(left, right)["verified"]
    state = right["run"]["snapshots"][44]["actors"][1]
    for field, value in (("angular_velocity", [0., 0., .1]), ("command", dict(state["command"], steer=.2)),
                         ("extent", [2., 1., .9]), ("box_offset", [0., 0., .4])):
        with patch.dict(state, {field: value}):
            assert not _witness(left, right)["verified"]
            if field in ("extent", "box_offset"):
                with pytest.raises(ValueError, match="rigid actor geometry"):
                    matrix._attempt_checkpoint_v44(right["run"])
            else:
                assert matrix._attempt_checkpoint_v44(left["run"])["actor_states_digest"] != (
                    matrix._attempt_checkpoint_v44(right["run"])["actor_states_digest"])
    with patch.dict(right["run"]["collisions"][-1], normal_impulse=[0., 125., 0.]):
        assert not _witness(left, right)["verified"]
    right["run"]["scene_contacts"][0]["raw_impulses"][1] = [99., 0., 0.]
    assert not _witness(left, right)["verified"]
    with pytest.raises(ValueError, match="prefix recovery"):
        _retry(mutation="impulse")


def test_r1_p0_05_censored_mandatory_arm_blocks_replication_and_compact_replay():
    stage = "replication_sealed"
    live, report = _compact_certificate("rescue", stage=stage, censored=True)
    key = "1/E_R/exogenous"
    arm = live[key]["arms"][B5]
    assert (arm["first_ego_contact_frame"], arm["task_terminal_tick"], arm["ticks"]) == (155, 157, 161)
    assert arm["first_ego_contact_frame"] + 40 == 195 and arm["censoring"]["right_censored"]
    assert live[key]["edges"]["native_to_b5"].classification == "STRICT_CAUSAL"
    assert [key, B5, "right_censored_harm_ambiguity"] in report["invalid_evidence"]
    assert report["status"] == "STOP_INVALID_PANEL"
    args = stage, {"1": "family"}, promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"], {"1": [14., 3.5]}
    compact = v4._replay_ledger(report, *args)
    assert v4._score(compact, stage, protocol_version=VERSION)["status"] == report["status"]
    with pytest.raises(ValueError, match="right_censored"):
        v4._replay_ledger(dict(report, status="PASSED_OVERLAY_REPLICATION_V4"), *args)


def test_r1_p0_06_dev_resume_requires_both_flags_even_for_a_failed_row_or_sidecar(tmp_path):
    path = tmp_path / "dev.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(matrix.encode_msg(dict(protocol_version=VERSION, status="FAIL",
                                            unobserved_final_rpc_effect=True)))
    for options in ({}, dict(protocol_version=historical.V43), dict(protocol_version=VERSION)):
        with pytest.raises(ValueError):
            matrix._completed(path, True, {}, **options)
    for ext, record in ((".attempt_manifest.jsonl", dict(schema="attempt-manifest-v4/4")),
                        (".checkpoints.jsonl", {})):
        other = tmp_path / (ext + ".jsonl.gz")
        (tmp_path / (other.name + ext)).write_text(matrix.encode_msg(record))
        with pytest.raises(ValueError):
            matrix._completed(other, True, {})


def test_r9_tick_queues_one_batch_and_checks_frame_ownership():
    episode = _fake_episode()
    actor = Mock(id=1)
    actor.get_transform.return_value.get_forward_vector.return_value = 1.
    commands = episode.api.command
    commands.ApplyVehicleControl.return_value = "control"
    commands.ApplyTargetVelocity.return_value = "velocity"
    rpc = Mock()
    rpc.attach_mock(episode.client.apply_batch_sync, "batch")
    rpc.attach_mock(episode.world.tick, "tick")
    rpc.attach_mock(episode.world.get_snapshot, "snapshot")
    episode.world.tick.return_value = 42
    episode.world.get_snapshot.return_value = SimpleNamespace(
        frame=42, timestamp=SimpleNamespace(delta_seconds=matrix.fixtures.DT, elapsed_seconds=2.1))
    assert episode.tick([(actor, object())], [(actor, 13.)]) == 42
    assert episode._rpc_stage is None
    assert rpc.mock_calls == [call.batch(["control", "velocity"], False), call.tick(), call.snapshot()]

    rpc.reset_mock()
    episode.world.tick.return_value = 43
    with pytest.raises(AssertionError, match="lost ownership of world tick"):
        episode.tick()
    assert rpc.mock_calls == [call.tick(), call.snapshot()]
    assert [s["frame"] for s in episode.run["snapshots"]] == [42]


@pytest.mark.parametrize("timeout_at", ["batch", "tick"])
def test_r1_p0_07_spinup_rpc_timeout_blocks_startup_retry(timeout_at):
    episode = _fake_episode()
    row = dict(run=episode.run, attempt_index=1)
    writer = matrix._CheckpointWriterV44(None, episode.run)
    rpc = episode.client.apply_batch_sync if timeout_at == "batch" else episode.world.tick
    rpc.side_effect = TimeoutError("CARLA RPC timeout")
    with pytest.raises(TimeoutError) as failed:
        episode.tick([(SimpleNamespace(id=1), object())])
    assert episode.client.apply_batch_sync.call_count == 1
    assert episode.client.apply_batch_sync.call_args.args[1] is False
    assert episode.world.tick.call_count == int(timeout_at == "tick")
    episode.world.get_snapshot.assert_not_called()
    assert episode.run["unobserved_final_rpc_effect"] is True
    assert not matrix._failed_attempt_v44(row, failed.value, episode, writer)
    assert row["unobserved_final_rpc_effect"] and row["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT"


def test_r1_p0_08_checkpoint_chain_requires_cadence_and_replays_every_prefix(tmp_path):
    row = _row(B, ticks=41)
    start, finish = _attempts([row])
    chain = finish.pop("checkpoints")
    assert [cp["last_confirmed_frame"] for cp in chain] == [0, 20, 40, 41]
    path = tmp_path / "probe.jsonl.gz"

    def publish(checkpoints):
        # Re-seal even the incomplete histories to exercise cadence and prefix checks independently.
        finish["checkpoint_digest"] = checkpoints[-1]["sha256"]
        finish["checkpoint_chain_digest"] = canonical_digest([cp["sha256"] for cp in checkpoints])
        finish["sha256"] = canonical_digest({k: v for k, v in finish.items() if k != "sha256"})
        matrix._attempt_manifest_path_v4(path).write_text(matrix.encode_msg(start) + matrix.encode_msg(finish))
        matrix._checkpoint_path_v44(path).write_text("".join(map(matrix.encode_msg, checkpoints)))
        return matrix.read_attempt_manifest_v4(path)

    matrix._AttemptManifestV4(publish(chain)).verify(row, matrix.make_packet_digest(row))
    for broken in (chain[-1:], [chain[0], chain[2], chain[1], chain[-1]]):
        with pytest.raises(ValueError, match="checkpoint"):
            publish(broken)
    for field in ("actor_states_digest", "applied_commands_digest"):
        changed = deepcopy(chain)
        changed[1][field] = "9"*64
        changed[1]["sha256"] = canonical_digest({k: v for k, v in changed[1].items() if k != "sha256"})
        with pytest.raises(ValueError, match="prefix"):
            matrix._AttemptManifestV4(publish(changed)).verify(row, matrix.make_packet_digest(row))
    contacts = _attempts([_row(B, [(13, 2)], ticks=41, scene=True)])[1]["checkpoints"]
    assert [cp["last_confirmed_frame"] for cp in contacts] == [0, 13, 20, 37, 40, 41]
    with pytest.raises(ValueError, match="checkpoint"):
        publish([cp for cp in contacts if cp["last_confirmed_frame"] != 37])
    first, twin = _row(B, ticks=41), _row(B, ticks=41, regime="N")
    twin["run"].update(decisions=first["run"]["decisions"], snapshots=first["run"]["snapshots"])
    shared = _attempts([first, twin], shared_tapes=True)
    reader = matrix._AttemptManifestV4(shared)
    for attempt in (first, twin):
        prefix = matrix.PhysicalPrefixV44(attempt["run"], retain_trace=True)
        reader.verify(attempt, matrix.make_packet_digest(attempt), physical_prefix=prefix)
        trace = screen._physical_trace_v44(attempt, physical_prefix=prefix)
        assert trace.actor_states_digest == attempt["checkpoint"]["actor_states_digest"]
        assert trace.applied_commands_digest == attempt["checkpoint"]["applied_commands_digest"]
    reader.finish()


def test_r1_p1_01_resigned_identity_cannot_contradict_checkpoint(identity_certificate_v44):
    live, report = deepcopy(identity_certificate_v44)
    assert live[E]["emergency_candidate_identity_witness"]["verified"]
    for field in ("actor_states_digest", "applied_commands_digest", "physical_callbacks_digest"):
        with patch.dict(live[E]["arms"][M], {field: "0"*64}), pytest.raises(ValueError):
            cert._cert_containment_v4(ledger_v44=live)
        with patch.dict(report["episodes"][E]["arms"][M], {field: "0"*64}):
            report.pop("signature")
            v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
            v4._verify_signature(dict(selection_public_key=PUBLIC), report)
            with pytest.raises(ValueError):
                v4._replay_ledger(report, "certification", {"1": "family"},
                                  promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"], {"1": [14., 3.5]})


def test_r1_p1_02_ineffective_steer_selection_is_strict_only_after_symmetric_clipping():
    left, right = _row(B, [(115, 2)]), _row(M, [(115, 2)])
    for row in (left, right):
        row["run"]["actuation_limits"] = {"steer": 0.}
        step = row["run"]["decisions"][114]
        step["u_clipped"] = dict(step["receipt"]["u_applied"])
    step["receipt"]["u_selected"]["steer"] = .6
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "STRICT_CAUSAL" and edge.coupling.reason == "no_divergence"
    assert edge.strict_receipt["clipped_ineffective_policy_diff_tick"] == 114
    assert DirectEdgeEvidenceV4.from_dict(edge.to_dict()) == edge
    right["run"]["actuation_limits"]["steer"] = .2
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"


def test_r1_p1_03_uncoupled_family_bound_cannot_replace_factorized_harm():
    pairs = []
    cells = {}
    for i in range(120):
        coupled = i < 100
        outcome = (historical.EpisodeCouplingOutcome(True, True, 10, None, "applied_divergence", 11)
                   if coupled else historical.EpisodeCouplingOutcome(False, False, None, 10, "unmatched_prefix"))
        pairs.append(cert.PairedEpisodeOutcome(str(i), str(i), "E", True, True, False, outcome))
        edge = SimpleNamespace(coupling=outcome, exposure_verified=coupled,
                               classification="STRICT_CAUSAL" if coupled else "UNRESOLVED")
        cells[str(i)] = dict(family_uid=str(i), edges=dict(emergency_to_candidate=edge))
    diagnostics = v4._exposure_v44(cells)
    assert diagnostics["coupling_failure_ucb_95"] == pytest.approx(.232898, abs=1e-6)
    assert len(diagnostics["exposure_failure_families"]) == 20
    assert diagnostics["exposure_bound"]["upper_bound"] == pytest.approx(.288575, abs=1e-6)
    assert not v4._exposure_v44(cells, certification_gate=True)["exposure_bound_compatible"]
    verdict = cert.certify_composed_policy(
        PolicySeal("S", "a"*40, tuple((part, "9"*64) for part in PARTS)), pairs,
        delta_by_regime=dict.fromkeys(cert.REGIMES, .05), max_exposure_harm=.25)
    assert verdict.exposure_bound.upper_bound == diagnostics["exposure_bound"]["upper_bound"] > .25
    assert not verdict.approved and "exposure_harm_ucb" in verdict.failed_gates


def _latch_earlier_task(row, task):
    for source in (row["run"]["timeline"], row["metrics"]):
        source.update(task_terminal_tick=task, task_burden_ticks=task,
                      live_ego_drained_frame=row["run"]["timeline"]["observation_start_frame"] + task,
                      post_contact_extension_ticks=row["metrics"]["ticks"] - task)


def test_r1_p1_04_historical_burden_ignores_task_fields():
    base, trial = _row(B, ticks=190), _row(V, ticks=190, changes=(178,))
    for row in (base, trial):
        _latch_earlier_task(row, 157)
        row["protocol_version"] = row["run"]["protocol_version"] = historical.V43
    historical_cost = telemetry.paired_observed_horizon_burden_diagnostics(base, trial)
    assert historical_cost["paired_ticks"] == 190
    assert historical_cost["C_brake"] == pytest.approx(.4 / 190)
    for row in (base, trial):
        row["protocol_version"] = row["run"]["protocol_version"] = VERSION
    task_cost = telemetry.paired_observed_horizon_burden_diagnostics(base, trial, use_task_horizon=True)
    assert task_cost["paired_ticks"] == 157 and task_cost["C_brake"] == 0.


def test_r1_p1_05_extended_telemetry_matches_task_deficit(tmp_path):
    base, trial = _row(B), _row(V, [(117, 2)])
    _latch_earlier_task(trial, 120)
    baseline = matrix._baseline(base["run"], final_row=base)
    assert len(matrix._baseline(trial["run"], final_row=trial)["motion"]) == 120
    with patch.object(matrix, "_decision_records", return_value=()):
        matrix._write_telemetry(tmp_path, telemetry.build_episode_manifest(trial), trial, baseline, None)
    sidecar, = matrix.iter_jsonl(tmp_path / matrix.SIDECARS[2])
    fixed = sidecar["fixed_horizon_burden"]
    assert fixed == telemetry.compute_fixed_horizon_burden(
        baseline["motion"], telemetry.reference_motion_from_final_row(trial, use_task_horizon=True))
    assert fixed["missing_trial_ticks"] == 37 and fixed["speed_deficit_m"] == pytest.approx(24.05)


def test_r1_p1_06_archived_stress_keeps_official_discarded_contact_rejection():
    item = dict(root_id=1, regime="E", arm=B, follower_cohort=COHORT, row_digest="a"*64,
                scene_contacts=0, collisions=0, discarded_retry_attempts=[], status="PASS",
                attempt_uid="pass", attempt_index=1, previous_attempt_uid=None)
    expected = {(1, "E", B)}
    assert v4._official_v43_attempt_history_status([item], expected) == "VALID_ATTEMPT_HISTORY_V4"
    for status in ("DISCARDED", "FAIL"):
        discarded = dict(item, status=status, attempt_uid="lost", scene_contacts=1)
        passed = dict(item, attempt_index=2, previous_attempt_uid="lost",
                      discarded_retry_attempts=["lost"] if status == "DISCARDED" else [])
        assert v4._official_v43_attempt_history_status([discarded, passed], expected) == (
            "REJECTED_INVALID_ATTEMPT_HISTORY_V4: contact_bearing_discarded_attempt")


def test_r1_p1_07_benign_legality_is_separate_from_common_primary_readiness():
    benign = _cell({n: _row(n, regime="N", departure=120) for n in (B, M, B5, V)})
    ledger = {f"{i}/N/exogenous": dict(benign, family_uid=str(i)) for i in range(12)}
    common = v4.diagnose_common_primary_cert_compatibility_v4_4(ledger)
    final = v4.diagnose_final_panel_compatibility_v4_4(ledger)
    assert common["compatible"] and not common["exposure_failure_families"]
    assert not final["compatible"] and ["1/N/exogenous", V] in final["binding_legality_failures"]


def test_r1_p1_08_largemap_calibration_has_separate_durable_attempts_and_resume_cap(tmp_path):
    args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort=COHORT, out_jsonl=tmp_path / "b0.jsonl",
                           v4_protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)))
    inputs = (None, None, None, args, dict(root_id=0, town="Town12"), "N", "exogenous", {}, "digest",
              {"arm": B}, {})
    episode = SimpleNamespace(frame=1, callback_drain_complete=True)
    with (patch.object(matrix, "_episode", side_effect=lambda *a, **k: nullcontext(episode)),
          patch.object(matrix, "_setup") as setup,
          patch.object(matrix, "_corridor_observation", side_effect=[(dict(x=i), set()) for i in range(3)])):
        assert matrix._canonical_largemap_t0(*inputs) is None
        del args.calibration_history_v44
        assert matrix._canonical_largemap_t0(*inputs) is None and setup.call_count == 3
    records = list(matrix.iter_jsonl(matrix._calibration_path_v44(args.out_jsonl)))
    assert [r["phase"] for r in records] == ["START", "FINISH"] * 3
    assert len({r["calibration_uid"] for r in records}) == 3
    assert all(r["event_type"] == "CALIBRATION" and r["timestamp_utc"] for r in records)
    assert not matrix._attempt_manifest_path_v4(args.out_jsonl).exists()


@pytest.mark.parametrize("fault", ["missing", "incomplete", "truthy", "late_ego", "late_scene"])
def test_r10_p1_02_largemap_calibration_requires_clean_drain(tmp_path, fault):
    args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort=COHORT, out_jsonl=tmp_path / "b0.jsonl",
                           v4_protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)))
    episode = _fake_episode()
    episode.frame = 1
    episode.scene_logs["van"] = matrix.fixtures.CollisionLog("van")
    if fault != "missing":
        episode.callback_drain_complete = {"incomplete": False, "truthy": 1}.get(fault, True)
    if fault.startswith("late_"):
        log = episode.log if fault == "late_ego" else episode.scene_logs["van"]
        log.freeze()
        log(_contact_event(1, 1, 4, 125.))
    with (patch.object(matrix, "_episode", return_value=nullcontext(episode)),
          patch.object(matrix, "_setup"),
          patch.object(matrix, "_corridor_observation", return_value=(dict(x=0.), set())),
          pytest.raises(RuntimeError, match="drain")):
        matrix._canonical_largemap_t0(None, None, None, args, dict(root_id=0, town="Town12"), "N",
                                      "exogenous", {}, "digest", {"arm": B}, {})
    start, finish = matrix.iter_jsonl(matrix._calibration_path_v44(args.out_jsonl))
    assert start["phase"] == "START" and finish["phase"] == "FINISH"
    assert finish["status"] == "FAILED" and finish["observation"] is None
    assert finish["unobserved_final_rpc_effect"] is True
    with pytest.raises(ValueError, match="calibration"):
        matrix._calibration_history_v44(args.out_jsonl, args.v4_protocol_pins)


@pytest.mark.parametrize("fault", ["settle_close", "setup_close", "settle_finish", "repeat_finish", "error_finish"])
def test_r11_p1_02_largemap_late_callback_blocks_calibration_and_reload(tmp_path, fault):
    args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort=COHORT, out_jsonl=tmp_path / "b0.jsonl",
                           v4_protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)))
    inputs = (None, None, None, args, dict(root_id=0, town="Town12"), "N", "exogenous", {}, "digest",
              {"arm": B}, {})
    episodes = []
    event = _contact_event(1, 4, 1, 125.)
    append = matrix._append_durable_v44

    def open_episode(api, client, world, options, root, run, **kwargs):
        ep = _fake_episode()
        ep.run, ep.frame = run, 1
        van = ep.scene_logs["van"] = matrix.fixtures.CollisionLog("van")
        ep.log.drain = van.drain = Mock()
        if fault.endswith("_close"):
            ep.actors["van"] = SimpleNamespace(destroy=lambda: van(event))
        episodes.append(ep)
        return closing(ep)

    def write(stream, record):
        append(stream, record)
        if fault.endswith("_finish") and record["phase"] == "FINISH" and len(episodes) == 2:
            episodes[-1].scene_logs["van"](event)
            if fault == "error_finish":
                raise OSError("flush failed after FINISH")

    mismatch = matrix._PhysXT0Mismatch("settle failed")
    setup = {"settle_close": mismatch, "setup_close": RuntimeError("setup failed"),
             "settle_finish": [None, mismatch]}.get(fault)
    error, message = {"setup_close": (RuntimeError, "setup failed"),
                      "error_finish": (OSError, "flush failed")}.get(fault, (RuntimeError, "drain"))
    with (patch.object(matrix, "_episode", side_effect=open_episode),
          patch.object(matrix, "_setup", side_effect=setup),
          patch.object(matrix, "_corridor_observation", return_value=(dict(x=0.), set())),
          patch.object(matrix, "_append_durable_v44", write),
          pytest.raises(error, match=message)):
        matrix._canonical_largemap_t0(*inputs)
    assert episodes[-1].scene_logs["van"].late_after_freeze
    assert episodes[-1].run["unobserved_final_rpc_effect"] is True
    records = list(matrix.iter_jsonl(matrix._calibration_path_v44(args.out_jsonl)))
    failure = records[-1]
    if fault.endswith("_finish"):
        assert failure["phase"] == "INVALIDATE" and failure["invalidated_digest"] == records[-2]["sha256"]
        assert records[-2]["status"] == ("SETTLE_MISMATCH" if fault == "settle_finish" else "OBSERVED")
    else:
        assert failure["phase"] == "FINISH" and len(records) == 2
    assert failure["status"] == "FAILED" and failure["observation"] is None
    assert failure["unobserved_final_rpc_effect"] is True
    with pytest.raises(ValueError, match="calibration"):
        matrix._canonical_largemap_t0(*inputs)
    with pytest.raises(ValueError, match="calibration"):
        matrix._calibration_history_v44(args.out_jsonl, args.v4_protocol_pins)


@pytest.mark.parametrize("omission,reason", [
    ("secondary", "normal_impulse"), ("scene", "normal_impulse"),
    ("grouped", "three measured components"), ("command", "vehicle command"),
])
def test_r2_p0_01_incomplete_evidence_rejected_at_checkpoint_identity_replay_and_recovery(omission, reason):
    left, right = (_row(name, [(115, 2), (149, 4)], scene=True) for name in (M, V))
    for row in (left, right):
        row["run"]["scene_contacts"][0].update(raw_event_count=2, raw_impulses=[[14., 0., 0.], [125., 0., 0.]])
    traces = [screen._physical_trace_v44(row) for row in (left, right)]
    assert _witness(left, right)["verified"]
    manifest = _attempts([left])
    ledger = matrix._AttemptLedgerV44()
    ledger.prefixes[1, "E", right["arm"]] = [left["checkpoint"]]
    ledger.verify_recovery(right)
    for row in (left, right):
        run = row["run"]
        if omission == "secondary":
            del run["collisions"][-1]["normal_impulse"]  # Retain only the 125 norm at tick 149.
        elif omission == "scene":
            del run["scene_contacts"][0]["normal_impulse"]
        elif omission == "grouped":
            run["scene_contacts"][0]["raw_impulses"][1] = [125.]
        else:
            run["snapshots"][44]["actors"][1]["command"] = {"bogus": None}
        with pytest.raises(ValueError, match=reason):
            matrix._attempt_checkpoint_v44(run)
    assert not _witness(left, right)["verified"]
    assert not screen.build_physical_identity_witness_v44(left, right, *traces)["verified"]
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"
    with pytest.raises(ValueError, match=reason):
        ledger.verify_recovery(right)

    # Recommit the altered row so raw replay reaches the measurement checks.
    finish = manifest[1]
    chain = finish.pop("checkpoints")
    finish["row_digest"] = matrix.make_packet_digest(left)
    del finish["sha256"]
    finish.update(sha256=canonical_digest(finish), checkpoints=chain)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=reason):
        screen.reconcile_attempt_history_v4([left], {(1, "E", M)}, attempt_manifest=manifest, protocol_version=VERSION)


def test_r2_p0_01_vector_shape_in_grouped_and_sealed_callbacks():
    run = _row(B, [(1, 2)], ticks=38, scene=True)["run"]
    scene = run["scene_contacts"][0]
    scene.update(raw_event_count=2, raw_impulses=[[14., 0., 0.], [125., 0., 0.]])
    cp = matrix._attempt_checkpoint_v44(run)
    for bad in ([], [125.], [125., 0.], [125., 0., 0., 0.], [125., False, 0.], [125., 0., float("inf")]):
        scene["raw_impulses"][1] = bad
        with pytest.raises(ValueError):
            matrix.physical_callbacks_v44(run)
    for pending in (False, True):
        edited = deepcopy(cp)
        hit = edited["observed_contacts"][-1]
        hit[4] = [125.]
        if pending:
            hit[0] = 39
            edited["pending_contacts"] = [edited["observed_contacts"].pop()]
        del edited["sha256"]
        edited["sha256"] = canonical_digest(edited)
        assert not matrix._verified_checkpoint_v44(edited, allow_pending=True)


def test_r2_p0_01_live_vehicle_and_walker_commands_are_exact_and_typed():
    run = _row(B, ticks=1)["run"]
    run["actors"]["pedestrian"] = run["actors"].pop("lead")
    run["scene_sensor_roles"] = ["pedestrian", "van"]
    vehicle_frames = run["snapshots"]
    run["snapshots"] = _walker_snapshots_v44(run, {})
    assert set(vehicle_frames[0]["actors"][1]["command"]) == set(matrix.fixtures.CONTROL_FIELDS)
    ego, walker, van = run["snapshots"][0]["actors"]
    matrix._attempt_checkpoint_v44(run)
    logs = [matrix.fixtures.CollisionLog(role) for role in ("ego", "pedestrian", "van")]
    for log in logs:
        log.drain = lambda: None
    episode = SimpleNamespace(log=logs[0], scene_logs=dict(zip(run["scene_sensor_roles"], logs[1:])))
    for actor, changes in (
            (ego, [dict(gear=True), dict(throttle=float("nan")), dict(reverse=1), dict(brake="0")]),
            (van, [dict(hand_brake=None), dict(manual_gear_shift=0), dict(steer=float("inf"))]),
            (walker, [dict(speed=False), dict(direction=[0., 1.]), dict(direction=[0., 1., float("nan")]),
                      dict(direction=[0., 1., True]), dict(jump=0)])):
        control = actor["command"]
        missing = dict(control)
        missing.pop(next(iter(missing)))
        for bad in [missing, dict(control, bogus=None), {"bogus": None}, *(dict(control, **c) for c in changes)]:
            with patch.dict(actor, command=bad), pytest.raises(ValueError, match="command"):
                matrix._CheckpointWriterV44(None, run).attach(episode)


def test_r2_p0_01_archive_flags_cannot_enable_scalar_recovery_or_identity():
    row = _row(M, [(1, 2)], ticks=42)
    run = row["run"]
    del run["collisions"][0]["normal_impulse"]
    run.update(diagnostic_only=True, archived_scene_sensor_coverage=["rear"])
    with pytest.raises(ValueError):
        matrix.physical_callbacks_v44(run, archived_diagnostic=True)
    run["protocol_version"] = row["protocol_version"] = historical.V43
    with pytest.raises(ValueError, match="diagnostic"):
        screen._physical_trace_v44(row)
    diagnostic = screen._physical_trace_v44(row, archived_diagnostic=True)
    assert diagnostic.diagnostic_only and diagnostic.contacts[0][0][-1] == (125.,)
    assert not screen.build_physical_identity_witness_v44(row, row, diagnostic, diagnostic)["verified"]
    with pytest.raises(ValueError, match="archived"):
        matrix._attempt_checkpoint_v44(run)


@pytest.mark.parametrize("delivery", ["before", "during", "after"])
def test_r2_p1_01_tick_zero_van_pedestrian_drain_and_durable_finish(tmp_path, delivery):
    row, episode = _row(B, ticks=21), _fake_episode()
    episode.run = run = row["run"]
    row["root"]["mechanism"] = row["mechanism"] = "occ_ped_dart"
    run["actors"]["pedestrian"] = run["actors"].pop("lead")
    run["snapshots"] = _walker_snapshots_v44(run, {})
    run["scene_sensor_roles"] = ["pedestrian", "van"]
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    episode.sensor = Mock()
    episode.scene_sensors = {role: Mock() for role in episode.scene_logs}
    logs = (episode.log, *episode.scene_logs.values())
    for log in logs:
        log.drain = Mock()
    van = episode.scene_logs["van"]
    event = _contact_event(1000, 4, 2, 125.)
    expected = [[0, "scene", "van", "pedestrian", [125., 0., 0.]]]
    path = tmp_path / "live.jsonl"
    ledger = matrix._AttemptLedgerV44()
    with (matrix._attempt_manifest_path_v4(path).open("wb") as manifest,
          matrix._checkpoint_path_v44(path).open("wb") as checkpoints, path.open("wb") as stream):
        entry = SimpleNamespace(out_jsonl=path, attempt_ledger=ledger, attempt_stream=manifest, telemetry_dir=None)
        matrix._append_durable_v44(manifest, ledger.start(row))
        writer = matrix._CheckpointWriterV44(checkpoints, run)
        if delivery == "before":
            van(event)
        if delivery == "during":
            van.drain.side_effect = lambda: van(event)
        writer.attach(episode)
        van.drain.side_effect = None
        assert all(log.drain.call_count == 1 for log in logs)
        assert writer.chain[0]["observed_contacts"] == ([] if delivery == "after" else expected)
        if delivery == "during":
            # The log can notify the writer after the locked snapshot included the hit.
            van.on_contact(van.snapshot()[0])
        if delivery == "after":
            van(event)
            assert writer.watermark_violation and run["unobserved_final_rpc_effect"] is True
        writer.confirm(20)
        writer.confirm(21)
        episode.close()
        _finalize(row)
        with pytest.raises(ValueError, match="watermark") if delivery == "after" else nullcontext():
            matrix._publish_attempt_v4(entry, stream, row, None, writer=writer)
        start, finish = matrix.read_attempt_manifest_v4(path)
        assert [start["event_type"], finish["event_type"]] == ["START", "FINISH"]
        saved, = matrix.iter_jsonl(path)
        assert finish["row_digest"] == matrix.make_packet_digest(saved)
        assert matrix.physical_callbacks_v44(saved["run"]) == expected
        if delivery == "after":
            assert saved["status"] == finish["status"] == "FAIL"
            assert finish["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT"
            assert saved["unobserved_final_rpc_effect"] is finish["unobserved_final_rpc_effect"] is True
            assert (1, "E", B) in ledger.blocked
        else:
            assert finish["status"] == "PASS" and finish["unobserved_final_rpc_effect"] is False
            assert [cp["last_confirmed_frame"] for cp in finish["checkpoints"]] == [0, 20, 21]
        with pytest.raises(screen.InvalidAttemptHistoryV4) if delivery == "after" else nullcontext():
            screen.reconcile_attempt_history_v4(
                [saved], {(1, "E", B)}, attempt_manifest=[start, finish],
                protocol_version=VERSION, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST)


@pytest.mark.parametrize("delivery", ["after_close", "actor_teardown", "lost_pending", "missing_vector", "before_record"])
def test_r3_p1_01_delayed_scene_callbacks_publish_durable_invalid_finish(tmp_path, delivery):
    row, episode = _row(B), _fake_episode()
    episode.run = run = row["run"]
    episode.sensor = Mock()
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    episode.scene_sensors = {role: Mock() for role in episode.scene_logs}
    logs = (episode.log, *episode.scene_logs.values())
    for log in logs:
        log.drain = Mock()
    van = episode.scene_logs["van"]
    event = _contact_event(1000 if delivery == "after_close" else 1157, 4, 2, 125.)
    path, ledger = tmp_path / "late.jsonl", matrix._AttemptLedgerV44()
    with (matrix._attempt_manifest_path_v4(path).open("wb") as manifest,
          matrix._checkpoint_path_v44(path).open("wb") as checkpoints, path.open("wb") as stream):
        entry = SimpleNamespace(out_jsonl=path, attempt_ledger=ledger, attempt_stream=manifest, telemetry_dir=None)
        matrix._append_durable_v44(manifest, ledger.start(row))
        writer = matrix._CheckpointWriterV44(checkpoints, run)
        writer.attach(episode)
        for tick in (*range(20, 157, 20), 157):
            writer.confirm(tick)
        if delivery == "actor_teardown":
            episode.actors["van"] = SimpleNamespace(destroy=lambda: van(event))
        if delivery in ("lost_pending", "missing_vector"):
            van(event)
            van(event)
            assert len(writer.chain[-1]["pending_contacts"]) == 2
        last = writer.chain[-1]
        orders = []
        for sensor, log in zip((episode.sensor, *episode.scene_sensors.values()), logs):
            order = []
            orders.append(order)
            sensor.stop.side_effect = lambda events=order: events.append("stop")
            log.drain.side_effect = lambda events=order: events.append("drain")
            sensor.destroy.side_effect = lambda events=order: events.append("destroy")
        episode.close()
        assert all(order == ["stop", "drain", "destroy", "drain"] for order in orders)
        assert episode.callback_drain_complete is (delivery != "actor_teardown")
        if delivery == "after_close":
            writer.close()
            van(event)
        if delivery in ("lost_pending", "missing_vector"):
            # Lose one of two indistinguishable callbacks, with or without updating the count.
            hit, = run["scene_contacts"]
            hit["raw_impulses"].pop()
            if delivery == "lost_pending":
                hit["raw_event_count"] -= 1
        assert row["status"] == "PASS" and row["safe"] is True
        build = matrix.telemetry.build_episode_manifest

        def join(record):
            if delivery == "before_record":
                assert writer.closed
                van(event)
            return build(record)

        with patch.object(matrix.telemetry, "build_episode_manifest", join), pytest.raises(ValueError, match="watermark"):
            matrix._publish_attempt_v4(entry, stream, row, None, writer=writer)
    if delivery not in ("lost_pending", "missing_vector"):
        assert van.late_after_freeze and van.snapshot() == run["scene_contacts"] == []
    if delivery != "before_record":
        assert last == writer.chain[-1]
    start, finish = matrix.iter_jsonl(matrix._attempt_manifest_path_v4(path))
    saved, = matrix.iter_jsonl(path)
    assert [start["event_type"], finish["event_type"]] == ["START", "FINISH"]
    assert saved["checkpoint"] == list(matrix.iter_jsonl(matrix._checkpoint_path_v44(path)))[-1]
    assert finish["checkpoint_digest"] == saved["checkpoint"]["sha256"]
    assert finish["row_digest"] == matrix.make_packet_digest(saved)
    assert saved["status"] == finish["status"] == "FAIL" and saved["safe"] is False
    assert saved["attempt_class"] == finish["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT"
    assert saved["unobserved_final_rpc_effect"] is finish["unobserved_final_rpc_effect"] is True
    assert "callback" in saved["error"] and ledger.active is None and (1, "E", B) in ledger.blocked
    with pytest.raises(ValueError, match="ineligible retry"):
        ledger.start(row)


@pytest.mark.parametrize("arrival", ["before_finish", "during_finish", "during_row", "startup"])
def test_r10_p0_03_late_callback_cannot_publish_a_replayable_pass(tmp_path, arrival):
    row, episode = _row(B, ticks=2), _fake_episode()
    episode.run = run = row["run"]
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    van = episode.scene_logs["van"]
    for log in (episode.log, *episode.scene_logs.values()):
        log.drain = Mock()
    path = tmp_path / "late.jsonl"
    ledger = matrix._AttemptLedgerV44()
    with (matrix._attempt_manifest_path_v4(path).open("wb") as manifest,
          matrix._checkpoint_path_v44(path).open("wb") as checkpoints, path.open("wb") as stream):
        entry = SimpleNamespace(out_jsonl=path, attempt_ledger=ledger, attempt_stream=manifest, telemetry_dir=None)
        matrix._append_durable_v44(manifest, ledger.start(row))
        writer = matrix._CheckpointWriterV44(checkpoints, run)
        if arrival == "startup":
            row.pop("metrics")
            run.update(decisions=[], snapshots=run["snapshots"][:1])
        else:
            writer.attach(episode)
            writer.confirm(2)
        episode.close()
        if arrival == "startup":
            error = matrix.fixtures.ActorFloorDrop("actor floor-drop during settle: van")
            assert matrix._failed_attempt_v44(row, error, episode, writer, ledger=ledger)
            assert row["status"] == "DISCARDED"
        record, append = ledger.record, matrix._append_jsonl_row

        def deliver():
            assert writer.closed and not writer.watermark_violation
            van(_contact_event(1002, 4, 2, 125.))
            assert van.late_after_freeze and writer.watermark_violation

        def finish(*args, **kwargs):
            result = record(*args, **kwargs)
            if arrival in ("before_finish", "startup"):
                deliver()
            return result

        def write(target, data, compressed):
            append(target, data, compressed)
            if data.get("status") == "PASS" and (
                    arrival == "during_finish" and target is manifest or arrival == "during_row" and target is stream):
                deliver()

        with (patch.object(ledger, "record", finish), patch.object(matrix, "_append_jsonl_row", write),
              pytest.raises(ValueError, match="watermark")):
            matrix._publish_attempt_v4(entry, stream, row, object(), writer=writer)
    events = list(matrix.iter_jsonl(matrix._attempt_manifest_path_v4(path)))
    assert events[-1]["status"] == row["status"] == "FAIL"
    assert events[-1]["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT"
    assert events[-1]["row_digest"] == matrix.make_packet_digest(row)
    if arrival in ("before_finish", "startup"):
        assert len(events) == 2 and list(matrix.iter_jsonl(path))[0]["status"] == "FAIL"
        with pytest.raises(screen.InvalidAttemptHistoryV4):
            screen.reconcile_attempt_history_v4([row], {(1, "E", B)}, protocol_version=VERSION,
                                                attempt_manifest=matrix.read_attempt_manifest_v4(path))
    else:
        with pytest.raises(ValueError, match="MISSING_OR_ORPHAN_ATTEMPT"):
            matrix.read_attempt_manifest_v4(path)


def _truncate_attempt_v44(run, tick):
    """Drop the later task latch and callbacks when simulating an interrupted drive."""
    run.update(decisions=run["decisions"][:tick], snapshots=run["snapshots"][:tick+1])
    run["timeline"]["ego_brake_frame"] = matrix._first_applied_brake_frame(run)
    end = run["snapshots"][-1]["frame"]
    run["collisions"] = [hit for hit in run["collisions"] if hit["frame"] <= end]
    if tick < run["timeline"]["task_terminal_tick"]:
        run.pop("missing_actor_ids", None)
        for key in matrix._CLOCK_FIELDS_V44:
            run["timeline"].pop(key)


def _startup_attempt_v44(passed, exc, *, worker_failed=False):
    row = deepcopy(passed)
    row.pop("metrics")
    row.update(attempt_uid="0-startup", attempt_index=1)
    run = row["run"]
    run["attempt_uid"] = row["attempt_uid"]
    _truncate_attempt_v44(run, 0)
    retry = matrix._failed_attempt_v44(row, exc, None, matrix._CheckpointWriterV44(None, run),
                                       worker_failed=worker_failed)
    return row, retry


@pytest.mark.parametrize("exc,reason", [
    (matrix._PhysXT0Mismatch("t=0 observation differed from frozen initial state"), "physx_t0_mismatch"),
    (matrix._PhysXT0Mismatch("actor floor-drop during settle: lead"), "actor_floor_drop"),
    (matrix.fixtures.ActorFloorDrop("actor floor-drop during settle: van"), "actor_floor_drop"),
    (TimeoutError("CARLA RPC timed out"), "carla_infra_startup_failure"),
])
def test_r2_p1_02_startup_cause_is_bound_to_finish_and_inventory(exc, reason):
    passed = _row(B, ticks=2)
    discarded, retry = _startup_attempt_v44(passed, exc)
    assert retry and discarded["status"] == "DISCARDED"
    rows = [discarded, passed]
    records = _attempts(rows)
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, {(1, "E", B)}, attempt_manifest=records, protocol_version=VERSION)
    for evidence in (discarded, records[1], inventory[0], inventory[0]["finish"]):
        assert evidence["startup_discard_reason"] == reason
        assert evidence["error"] == f"{type(exc).__name__}: {exc}"
    for field in ("startup_discard_reason", "error"):
        changed = deepcopy(inventory)
        finish = changed[0]["finish"]
        del finish[field], finish["sha256"]
        finish["sha256"] = canonical_digest(finish)
        with pytest.raises(ValueError, match="startup discard"):
            screen.validate_attempt_inventory_v44(changed, {(1, "E", B)})


def _reject_relabelled_worker_v44(tmp_path, arm, exc, *, worker_failed=False):
    path = tmp_path / "attempts.jsonl"
    pins = v4._attempt_pins(dict(protocol_version=VERSION))
    cells = {(1, "E", arm)}
    passed = _sealed_worker_row_v44(P if arm == screen.TREE else arm, ticks=2)
    valid, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    records = _attempts([valid, passed])

    def resume(first, events):
        path.write_text(matrix.encode_msg(first) + matrix.encode_msg(passed))
        manifest = [dict(e) for e in events]
        chain = [cp for e in manifest for cp in e.pop("checkpoints", ())]
        matrix._checkpoint_path_v44(path).write_text("".join(map(matrix.encode_msg, chain)))
        matrix._attempt_manifest_path_v4(path).write_text("".join(map(matrix.encode_msg, manifest)))
        return matrix._completed(path, True, {arm: passed["seal"]}, cohort=COHORT, protocol_version=VERSION,
                                 protocol_pins=pins, attempt_ledger=matrix._AttemptLedgerV44())

    assert resume(valid, records)[0] == {(1, "E", "exogenous", arm)}
    _, inventory, _ = screen.reconcile_attempt_history_v4([valid, passed], cells, attempt_manifest=records, **pins)
    worker, retry = _startup_attempt_v44(passed, exc, worker_failed=worker_failed)
    assert not retry and worker["status"] == "FAIL" and worker["attempt_class"] == "CONTROLLER_OR_MODEL_EXCEPTION"
    raw_error = f"{type(exc).__name__}: {exc}"
    assert worker["error"] == ("worker: " if worker_failed else "") + raw_error
    worker.update(status="DISCARDED", attempt_class="STARTUP_BEFORE_EXPOSURE")
    cases = [(worker["error"], "carla_infra_startup_failure")]
    if worker_failed:
        # Even stripping the producer's phase marker must leave these causes ineligible.
        cases.append((raw_error, "carla_infra_startup_failure"))
    else:
        cases.extend(((worker["error"], None),
                      ("RuntimeError: controller CARLA RPC timeout", "carla_infra_startup_failure"),
                      ("RuntimeError: model connection lost", "carla_infra_startup_failure"),
                      ("RuntimeError: unknown", "physx_t0_mismatch"),
                      (valid["error"], None), (valid["error"], "actor_floor_drop"),
                      (valid["error"], "other"), (None, "carla_infra_startup_failure")))
    for error, reason in cases:
        row = dict(worker)
        del row["error"]
        if error is not None:
            row["error"] = error
        if reason is not None:
            row["startup_discard_reason"] = reason
        ledger = matrix._AttemptLedgerV44()
        ledger.start(row)
        entry = SimpleNamespace(v4_protocol_pins=pins, telemetry_dir=None, out_jsonl=path,
                                attempt_ledger=ledger, attempt_stream=None)
        writer = matrix._CheckpointWriterV44(None, row["run"])
        with patch.object(matrix, "_append_durable_v44"), pytest.raises(ValueError, match="startup discard"):
            matrix._publish_attempt_v4(entry, Mock(), row, None, writer=writer)

        # Forge matching event and row seals so replay must reclassify the error independently.
        forged = deepcopy(records)
        finish = forged[1]
        chain = finish.pop("checkpoints")
        for key in ("error", "startup_discard_reason"):
            del finish[key]
            if key in row:
                finish[key] = row[key]
        finish["row_digest"] = matrix.make_packet_digest(row)
        del finish["sha256"]
        finish.update(sha256=canonical_digest(finish), checkpoints=chain)
        with pytest.raises(ValueError, match="startup discard"):
            resume(row, forged)
        with pytest.raises(screen.InvalidAttemptHistoryV4, match="startup discard") as invalid:
            screen.reconcile_attempt_history_v4([row, passed], cells, attempt_manifest=forged, **pins)
        item = invalid.value.attempt_inventory[0]
        assert item["error"] == error and item["startup_discard_reason"] == reason
        with pytest.raises(ValueError, match="startup discard"):
            screen.validate_attempt_inventory_v4([item, inventory[1]], cells, protocol_pins=pins)


def test_r2_p1_02_relabelled_worker_timeout_rejected_at_publication_resume_and_replay(tmp_path):
    _reject_relabelled_worker_v44(tmp_path, B, TimeoutError("policy worker timed out"))


@pytest.mark.parametrize("exc", [
    ConnectionResetError(104, "Connection reset by peer", "leaf_support.json"),
    TimeoutError("HEGEL_TREE planner RPC timed out"),
])
def test_r3_p1_02_shared_worker_failure_before_episode_cannot_be_discarded(tmp_path, exc):
    entry = SimpleNamespace(worker_python="python3.11")
    config = dict(arm=screen.TREE, tree_json_path="tree.json", leaf_support_path="leaf_support.json")
    plan = SimpleNamespace(arm=screen.TREE, config=config)
    pool, state = Mock(), SimpleNamespace()
    worker = pool.acquire.return_value
    worker.request.side_effect = matrix._tree_worker().handle if isinstance(exc, ConnectionResetError) else exc
    with (patch.object(matrix, "_prefix_decisions", return_value=[{}]),
          patch.object(matrix.Path, "read_bytes", side_effect=exc) as support,
          pytest.raises(type(exc)) as raised, matrix._worker_phase(state)):
        matrix._try_shared_prefix_reuse(entry, {}, "test", "E", "exogenous", plan,
                                        dict(run={}, arm=M), {}, "a" * 64, pool)
    assert raised.value is exc and state.worker_request_pending
    if isinstance(exc, ConnectionResetError):
        support.assert_called_once()
    assert matrix._infra_failure_class_v44(f"{type(exc).__name__}: {exc}") is None
    _reject_relabelled_worker_v44(tmp_path, screen.TREE, exc, worker_failed=state.worker_request_pending)


@pytest.mark.parametrize("fault,reason", [
    ("clean", None), ("diverge", None),
    ("emergency", "worker offer disagrees"), ("guard", "worker offer trace"),
    ("feedback", "offer and feedback decision"), ("prefix", "controller memory prefix"),
    ("memory", "worker feedback disagrees"),
])
def test_r20_p0_02_shared_prefix_verifies_live_worker_and_closes_replay(fault, reason):
    reference = _sealed_worker_row_v44(B, ticks=2)
    source = reference["run"]["decisions"]
    seal = _worker_plan_v44(M)
    plan = SimpleNamespace(arm=M, config=dict(seal["settings"]), seal=seal)
    server, pool = matrix.fixtures._local_replay_server_v44(M), Mock()
    if fault in ("diverge", "guard"):
        # Even an offer that would end reuse must be authenticated first.
        source[0]["receipt"]["u_selected"]["brake"] = .5

    def request(message):
        if message["cmd"] == "feedback" and fault == "memory":
            # The worker seals a valid trace over the wrong feedback transition.
            server.planner.memory = matrix.replace(server.planner.memory, tick_count=4)
        reply = server.handle(message)
        if message["cmd"] == "step":
            if fault == "emergency":
                reply["emergency_active"] = True
            if fault == "guard":
                reply.update(command_guard_state="ACTIVE", guard_state="ACTIVE")
        if message["cmd"] == "feedback":
            if fault == "feedback":
                reply["emergency_active"] = True
            if fault == "prefix":
                reply["worker_prefix_digest"] = "f" * 64
        return reply

    worker = pool.acquire.return_value
    worker.request.side_effect = request
    isolated = fault in ("clean", "diverge", "feedback")
    entry = SimpleNamespace(worker_python=matrix.sys.executable if isolated else None)
    clients = []

    def start(*args):
        clients.append(matrix.WorkerProcessClient(*args))
        return clients[-1]

    with (patch.object(matrix, "_prefix_decisions", return_value=source),
          patch.object(matrix.fixtures, "WorkerProcessClient", side_effect=start),
          patch.object(matrix, "_verify_shared_prefix") as verify,
          pytest.raises((ValueError, AssertionError), match=reason) if reason else nullcontext()):
        row = matrix._try_shared_prefix_reuse(entry, reference["root"], "trial", "E", "exogenous",
                                              plan, reference, {}, "a" * 64, pool)
        if fault == "diverge":
            assert row is None
        elif not reason:
            first, second = row["run"]["decisions"]
            assert first["worker_prefix_digest"] is None
            assert second["worker_prefix_digest"] == matrix.fixtures._next_worker_prefix_v44(None, first["receipt"])
    assert verify.call_count == int(fault == "clean")
    assert len(clients) == int(isolated) and all(client.process.poll() is not None for client in clients)
    pool.release.assert_called_once_with(entry.worker_python, matrix.WORKER_SCRIPT, worker, healthy=reason is None)


def test_r3_p1_02_worker_origin_overrides_transport_errors_and_startup_requires_simulator_context():
    passed = _row(B, ticks=2)
    for exc, worker_failed in ((TimeoutError("CARLA RPC timed out"), True),
                               (ConnectionResetError(104, "Connection reset by peer", "input.dat"), False)):
        failed, retry = _startup_attempt_v44(passed, exc, worker_failed=worker_failed)
        assert not retry and failed["status"] == "FAIL"
        assert failed["attempt_class"] == "CONTROLLER_OR_MODEL_EXCEPTION"
        assert matrix._startup_discard_reason_v44(failed["error"]) is None
    episode = SimpleNamespace(worker_pool=Mock(), worker_python="python3.11")
    episode.worker_pool.acquire.side_effect = TimeoutError("CARLA RPC timed out")
    with pytest.raises(TimeoutError) as raised:
        matrix._Episode.policy(episode, "contingency", dict(arm=B))
    assert not matrix._failed_attempt_v44(passed, raised.value, episode, SimpleNamespace(failed=False))
    assert passed["attempt_class"] == "CONTROLLER_OR_MODEL_EXCEPTION"


def test_r4_physx_normal_impulse_unsigned_line_of_action_canonicalization():
    ref = _row(M, [(114, 2)], scene=True)
    twin = _row(V, [(114, 2)], scene=True, start=2000)
    trial = _row(V, [(114, 2)], scene=True, start=3000, changes=(114,))
    # The first grouped measurement can itself be reported in the opposite direction.
    for row, sign in ((ref, 1.), (twin, -1.), (trial, -1.)):
        row["run"]["scene_contacts"][0].update(
            normal_impulse=[14.*sign, 0., 0.], raw_event_count=2,
            raw_impulses=[[-14.*sign, 0., 0.], [-0., -5.*sign, 2.*sign]])

    vectors = [
        [-4507.15185546875, 3602.703125, -188.73858642578125],
        [5667.85693359375, 483.5163879394531, 495.35845947265625],
        [5891.7734375, -335.87591552734375, -520.2924194335938],
        [512.6968994140625, 5718.58447265625, -322.1923828125],
        [-0., 0., -2.], [0., -0., 0.],
    ]
    ledger = matrix._AttemptLedgerV44()
    pairs = [(v, [-x for x in v], True) for v in vectors]
    pairs.extend([([125., 0., 0.], [0., 125., 0.], False),
                  ([100., 50., 0.], [100., -50., 0.], False)])
    for left, right, match in pairs:
        for row, vector in ((ref, left), (twin, right), (trial, right)):
            row["run"]["collisions"][0].update(normal_impulse=list(vector), impulse_norm=hypot(*vector))
        raw = json.dumps([ref["run"]["collisions"], ref["run"]["scene_contacts"]])
        checkpoint = matrix._attempt_checkpoint_v44(ref["run"])
        ledger.prefixes[1, "E", twin["arm"]] = [checkpoint]
        assert _witness(ref, twin)["verified"] is match
        edge = screen.reconstruct_direct_edge_v44(ref, trial)
        if match:
            ledger.verify_recovery(twin)
            assert edge.classification == "COMMON_PRIMARY_ONLY"
            assert checkpoint["observed_contacts"][:2] == [
                [37, "scene", "lead", "van", [0., 5., -2.]], [37, "scene", "lead", "van", [14., 0., 0.]]]
            impulse = checkpoint["observed_contacts"][-1][-1]
            assert impulse in (left, right) and next((c for c in impulse if c), 0.) >= 0.
            assert "-0.0" not in json.dumps(checkpoint["observed_contacts"])
        else:
            with pytest.raises(ValueError, match="recovery changed"):
                ledger.verify_recovery(twin)
            assert edge.classification == "UNRESOLVED"
            assert edge.coupling.reason == "pre_divergence_contact_mismatch"
        assert json.dumps([ref["run"]["collisions"], ref["run"]["scene_contacts"]]) == raw

    hit = twin["run"]["collisions"][0]
    for bad in (125., [125.], [125., 0.], [125., 0., 0., 0.], [125., False, 0.],
                [125., float("nan"), 0.], [125., 0., float("inf")]):
        with patch.dict(hit, normal_impulse=bad), pytest.raises(ValueError):
            matrix.physical_callbacks_v44(twin["run"])
    del hit["normal_impulse"]
    with pytest.raises(ValueError, match="normal_impulse"):
        ledger.verify_recovery(twin)


def test_r4_physx_pre_divergence_substep_tolerance_and_strict_bounds():
    for role, tick, p, jitter in (
            ("lead", 95, 96, dict(z=1.53e-5, vx=1.67e-5, vy=1.38e-4, vz=2.44e-4,
                                 yaw=9.16e-5, pitch=1.23e-4, roll=2.81e-4, angular_velocity=[0., .0214, 0.])),
            ("cut_in", 102, 103, dict(z=1.53e-5, vx=2.84e-5, vy=2.17e-5, vz=5.8e-5,
                                     yaw=1.68e-4, pitch=2.46e-4, roll=6.11e-5, angular_velocity=[0., 0., .0088])),
            ("cross", 114, 114, dict(vx=9.5e-7, vy=4.8e-7, vz=8e-8, angular_velocity=[6.68e-6, 0., 0.]))):
        hits = [(113, 2)] if role == "cross" else []
        regime = "E_R" if hits else "E"
        ref = _row(M, hits, regime=regime)
        trial = _row(V, hits, regime=regime, start=2000, changes=(p,))
        for row in (ref, trial):
            run = row["run"]
            run["actors"][role] = run["actors"].pop("lead")
            run["scene_sensor_roles"] = sorted(set(run["actors"]) - {"ego"})
        snapshots = trial["run"]["snapshots"]
        ego, other = snapshots[tick]["actors"][:2]
        for key, delta in jitter.items():
            other[key] = delta if key == "angular_velocity" else other[key] + delta
        if role == "cross":
            ego.update(roll=2.**-23, angular_velocity=[3.4e-6, 0., 0.])
        else:
            ref["run"]["snapshots"][tick]["actors"][0]["yaw"] = 179.99995
            ego["yaw"] = -179.99995
        snapshots[p+1]["actors"][0]["x"] += 1.  # Already affected by the applied command.
        # Only the candidate has a settle sample before the observation clock.
        settle = deepcopy(snapshots[0])
        settle["frame"] -= 1
        for actor in settle["actors"]:
            actor["frame"] -= 1
        snapshots.insert(0, settle)
        edge = screen.reconstruct_direct_edge_v44(ref, trial)
        assert edge.classification == ("COMMON_PRIMARY_ONLY" if hits else "STRICT_CAUSAL")
        assert edge.first_mismatch_tick == p

    ref, trial = (_row(name, ticks=6) for name in (M, V))
    snapshots = trial["run"]["snapshots"]
    snapshots[1]["actors"][0]["roll"] = 1e-7
    assert screen.reconstruct_direct_edge_v44(ref, trial).coupling.reason == "no_divergence"
    assert not _witness(ref, trial)["verified"]
    ledger = matrix._AttemptLedgerV44()
    ledger.prefixes[1, "E", trial["arm"]] = [matrix._attempt_checkpoint_v44(ref["run"])]
    with pytest.raises(ValueError, match="recovery changed"):
        ledger.verify_recovery(trial)

    # Clipped policy differences still require exact state identity.
    for row in (ref, trial):
        row["run"]["actuation_limits"] = {"steer": 0.}
        step = row["run"]["decisions"][4]
        step["u_clipped"] = dict(step["receipt"]["u_applied"])
    with patch.dict(step["receipt"]["u_selected"], steer=.6):
        edge = screen.reconstruct_direct_edge_v44(ref, trial)
        assert edge.classification == "UNRESOLVED"
        assert "clipped_ineffective_policy_diff_tick" not in edge.strict_receipt
    for row in (ref, trial):
        del row["run"]["actuation_limits"], row["run"]["decisions"][4]["u_clipped"]

    # Terminal actor loss is valid evidence, but it breaks physical coupling.
    with patch.dict(trial["run"], missing_actor_ids=[2]), patch.dict(
            snapshots[-1], missing_actor_ids=[2], actors=snapshots[-1]["actors"][::2]):
        edge = screen.reconstruct_direct_edge_v44(ref, trial)
        assert edge.classification == "UNRESOLVED"
        assert edge.coupling.reason == "pre_divergence_physics_mismatch"
        assert edge.first_mismatch_tick == 6

    # A tolerable first difference must not hide a later breach before f = 5.
    historical._brake(trial, 4)
    _stamp_ego_commands_v44(trial["run"])
    ego, other = snapshots[3]["actors"][:2]
    with patch.dict(ego, y=1e-4, vy=1e-4, yaw=1e-4, angular_velocity=[1e-3, 0., 0.]), patch.dict(
            other, y=1e-3, vz=1e-3, pitch=1e-3, angular_velocity=[0., 0., .05]):
        assert screen.reconstruct_direct_edge_v44(ref, trial).classification == "STRICT_CAUSAL"
    for state, changes in (
            (ego, dict(x=ego["x"]+2e-4, vy=2e-4, yaw=2e-4, angular_velocity=[0., 2e-3, 0.])),
            (other, dict(x=other["x"]+2e-3, vz=2e-3, pitch=2e-3, angular_velocity=[0., 0., .06],
                         command=dict(other["command"], steer=1e-7), extent=[2., 1., .8000001],
                         box_offset=[0., 0., .3000001])),
            (snapshots[3], dict(missing_actor_ids=[2]))):
        for field, value in changes.items():
            with patch.dict(state, {field: value}):
                edge = screen.reconstruct_direct_edge_v44(ref, trial)
                assert edge.classification == "UNRESOLVED", field
                assert edge.coupling.reason == "pre_divergence_physics_mismatch", field
                assert edge.first_mismatch_tick == 3, field

    # Post-contact numerical drift with no policy difference stays COMMON_PRIMARY_ONLY,
    # while drift strictly before the common primary contact remains UNRESOLVED.
    left_c, right_c = (_row(name, [(4, 2)], ticks=10) for name in (B, M))
    right_c["run"]["snapshots"][6]["actors"][0]["y"] = 0.05
    edge_post = screen.reconstruct_direct_edge_v44(left_c, right_c)
    assert edge_post.classification == "COMMON_PRIMARY_ONLY"
    assert edge_post.coupling.reason == "post_contact_numerical_divergence"
    assert edge_post.first_mismatch_tick == 6
    right_c["run"]["snapshots"][2]["actors"][0]["y"] = 0.05
    edge_pre = screen.reconstruct_direct_edge_v44(left_c, right_c)
    assert edge_pre.classification == "UNRESOLVED"
    assert edge_pre.coupling.reason == "pre_divergence_physics_mismatch"
    assert edge_pre.first_mismatch_tick == 2

    # Role-aligned terminal missing actors match even with distinct CARLA actor IDs.
    left_m, right_m = (_row(name, ticks=6) for name in (B, M))
    for row, offset in ((left_m, 0), (right_m, 100)):
        run = row["run"]
        run["actors"] = {r: i + offset for r, i in run["actors"].items()}
        for snap in run["snapshots"]:
            for st in snap["actors"]:
                st["actor_id"] += offset
        run["missing_actor_ids"] = [2 + offset]
        last = run["snapshots"][-1]
        last["missing_actor_ids"] = [2 + offset]
        last["actors"] = [st for st in last["actors"] if st["actor_id"] != 2 + offset]
    right_m["run"]["snapshots"][1]["actors"][0]["roll"] = 1e-7
    assert screen.reconstruct_direct_edge_v44(left_m, right_m).coupling.reason == "no_divergence"

    # The archived diagnostic can lack box measurements on both tapes.
    for row in (ref, trial):
        row["run"].update(protocol_version=historical.V43, diagnostic_only=True,
                          archived_scene_sensor_coverage=["rear"])
        for frame in row["run"]["snapshots"]:
            for state in frame["actors"]:
                del state["extent"], state["box_offset"]
    traces = [screen._physical_trace_v44(row, archived_diagnostic=True) for row in (ref, trial)]
    assert screen._reconstruct_validated_edge_v44(ref, trial, *traces).classification == "STRICT_CAUSAL"


def _retry_horizons_v44():
    passed = _row(B, [(12, 2)], ticks=51)
    attempts = []
    for end in (33, 17):  # Neither timeout is on the successful tape's checkpoint cadence.
        failed = _row(B, [(12, 2)], ticks=end)
        uid = f"failed-{end}"
        failed["run"]["attempt_uid"] = uid
        failed.update(attempt_uid=uid, status="FAIL", error="CARLA RPC timeout",
                      infra_failure_class="CARLA_RPC_TIMEOUT", unobserved_final_rpc_effect=False,
                      attempt_class="INFRA_TIMEOUT_CONTACT_BEARING")
        attempts.append(failed)
    manifest = _attempts([*attempts, passed])
    return passed, attempts, manifest


def test_r4_retry_horizons_reuse_one_independent_pass_per_trajectory():
    passed, attempts, manifest = _retry_horizons_v44()
    original = matrix.PhysicalPrefixV44._state
    visits = []

    def observe(prefix, tick, snapshot, applied):
        visits.append((prefix.run["attempt_uid"], tick))
        return original(prefix, tick, snapshot, applied)

    def ingest(name, row, *, physical_prefix):
        return screen._physical_trace_v44(row, physical_prefix=physical_prefix)

    with patch.object(matrix.PhysicalPrefixV44, "_state", observe):
        accepted, inventory, _ = screen.reconcile_attempt_history_v4(
            [passed, *attempts], {(1, "E", B)}, attempt_manifest=manifest, transform_pass=ingest,
            use_physical_prefix=True, protocol_version=VERSION, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST)
    assert len(visits) == len(set(visits)) == 52 + 34 + 18
    assert accepted[1, "E", B].actor_states_digest == passed["checkpoint"]["actor_states_digest"]
    recovered = next(i["recovered_prefixes"] for i in inventory if i["status"] == "PASS")
    for attempt in attempts:
        assert recovered[attempt["attempt_uid"]] == matrix._attempt_checkpoint_v44(
            passed["run"], len(attempt["run"]["decisions"]))


def test_r3_p0_02_rescue_requires_measured_ego_brake_on_applied_frame():
    rows = _comparison_rows("rescue")
    base, trial = rows[B], rows[V]
    assert screen.reconstruct_direct_edge_v44(base, trial).rescue_credit_allowed
    start, finish = _attempts([trial])
    run = trial["run"]
    assert run["decisions"][63]["receipt"]["u_applied"]["brake"] == .4
    measured = run["snapshots"][64]["actors"][0]["command"]
    measured["brake"] = 0.
    assert [s["actors"][0]["command"] for s in run["snapshots"]] == [
        s["actors"][0]["command"] for s in base["run"]["snapshots"]]
    reason = "ego snapshot command contradicts applied feedback"
    with pytest.raises(ValueError, match=reason):
        matrix._attempt_checkpoint_v44(run)
    with pytest.raises(ValueError, match=reason):
        screen._physical_trace_v44(trial)
    edge = screen.reconstruct_direct_edge_v44(base, trial)
    assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed
    # Re-seal the outer row so replay reaches the inconsistent applied frame.
    chain = finish["checkpoints"]
    finish = matrix._attempt_event_v44(trial, "FINISH", 1, None, chain)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=reason):
        screen.reconcile_attempt_history_v4(
            [(V, trial)], {(1, "E", V)}, attempt_manifest=[start, dict(finish, checkpoints=chain)],
            protocol_version=VERSION)


@pytest.mark.parametrize("flag", ["reverse", "hand_brake", "manual_gear_shift"])
def test_r3_p0_02_missing_applied_flag_blocks_identity_and_recovery(flag):
    ref, trial = (_row(name, ticks=3) for name in (M, V))
    assert _witness(ref, trial)["verified"]
    run = trial["run"]
    ledger = matrix._AttemptLedgerV44()
    checkpoint = matrix._attempt_checkpoint_v44(ref["run"])
    ledger.prefixes[1, "E", trial["arm"]] = [checkpoint]
    ledger.verify_recovery(trial)
    del run["decisions"][1]["receipt"]["u_applied"][flag]
    with pytest.raises(ValueError, match="vehicle command"):
        matrix._attempt_checkpoint_v44(run)
    assert not _witness(ref, trial)["verified"]
    with pytest.raises(ValueError, match="vehicle command"):
        ledger.verify_recovery(trial)
    run.update(protocol_version=historical.V43, diagnostic_only=True, archived_scene_sensor_coverage=["rear"])
    for snap in run["snapshots"]:
        for state in snap["actors"]:
            del state["command"]
    archived = screen._physical_trace_v44(trial, archived_diagnostic=True)
    assert archived.applied_commands_digest == checkpoint["applied_commands_digest"]


def test_r3_p0_02_typed_feedback_and_terminal_ego_required():
    run = _row(B, ticks=1)["run"]
    applied = run["decisions"][0]["receipt"]["u_applied"]
    for change in (dict(brake=0), dict(steer=-1.1), dict(throttle=1.1), dict(gear=True),
                   dict(reverse=0), dict(bogus=False)):
        with patch.dict(applied, change), pytest.raises(ValueError, match="vehicle command"):
            matrix._attempt_checkpoint_v44(run)
    applied["steer"] = -0.
    matrix._attempt_checkpoint_v44(run)
    last = run["snapshots"][1]
    last["actors"].pop(0)
    last["missing_actor_ids"] = run["missing_actor_ids"] = [1]
    with pytest.raises(ValueError, match="ego snapshot command contradicts applied feedback"):
        matrix._attempt_checkpoint_v44(run)


def test_r3_p0_02_stamping_keeps_shared_worker_frames_intact():
    ref, trial = (_row(name, ticks=3)["run"] for name in (B, V))
    shared = ref["snapshots"] = trial["snapshots"] = _snapshots_v44(1000, 3, None)
    for run in (ref, trial):
        for step in run["decisions"]:
            step["receipt"]["u_applied"]["throttle"] = 0.
    changed = trial["decisions"][1]["receipt"]["u_applied"]
    changed["brake"] = .4
    _stamp_ego_commands_v44(trial)
    frames = trial["snapshots"]
    assert frames[1] is shared[1] and frames[3] is shared[3]
    assert frames[2]["actors"][1] is shared[2]["actors"][1]
    assert shared[2]["actors"][0]["command"]["brake"] == 0.
    stamped = frames[2]["actors"][0]["command"]
    assert stamped == changed and stamped is not changed
    for run in (ref, trial):
        matrix._attempt_checkpoint_v44(run)


def test_r3_p1_04_stream_cannot_restore_mutated_candidate_after_trace_sealing():
    rows = _comparison_rows("rescue")
    lead = rows[V]["run"]["snapshots"][1]["actors"][1]
    original = lead["x"]
    lead["x"] += 2.
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    reg = dict(protocol_version=VERSION, schema=spec["registration"], follower_cohort=COHORT)
    pins = v4._attempt_pins(reg, "certification")
    for row in rows.values():
        row.update(pins)
        row["run"].update(pins)
    attempts = [_attempts([row]) for row in rows.values()]
    with pytest.raises(TypeError):
        screen.PRE_DIVERGENCE_PHYSX_TOLERANCE_V44["non_ego"]["pos_m"] = 3.
    limits = spec["applied_contact_boundary"]["pre_divergence_physx_tolerance"]["non_ego"]
    with patch.dict(limits, pos_m=3.):
        fresh = screen.reconstruct_direct_edge_v44(rows[B], rows[V])
        assert fresh.classification == "UNRESOLVED" and fresh.first_mismatch_tick == 1

    def stream():
        yield V, rows[V]
        lead["x"] = original
        for name in (B, M, B5):
            yield name, rows[name]

    def synthetic_arm(matrix, reg, name, row, root, regime, *, attempt_pins, physical_prefix):
        trace = screen._physical_trace_v44(row, physical_prefix=physical_prefix)
        return trace, _arm(row, trace), canonical_digest(name)

    with (patch.object(v4, "_arm_evidence", synthetic_arm),
          patch.object(v4, "_regimes", return_value=("E",))):
        ledger, _, _ = v4._collect(reg, "certification", {"1": rows[B]["root"]}, stream(),
                                   attempt_manifest=attempts)
    assert ledger[E]["arms"][V]["actor_states_digest"] != screen._physical_trace_v44(rows[V]).actor_states_digest
    for name in ("native_to_candidate", "emergency_to_candidate"):
        edge = ledger[E]["edges"][name]
        assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed
        assert edge.coupling.reason == "missing_physical_evidence"


def test_r3_p1_05_recovered_and_pending_callbacks_have_independent_vectors():
    passed, attempts, manifest = _retry_horizons_v44()
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        [passed, *attempts], {(1, "E", B)}, attempt_manifest=manifest, protocol_version=VERSION)
    success = next(i for i in inventory if i["status"] == "PASS")
    first, second = (success["recovered_prefixes"][f"failed-{end}"] for end in (33, 17))
    first["observed_contacts"][0][4][0] = 999.
    first["observed_contacts"][0][2] = "van"
    assert second["observed_contacts"] == [[12, "ego", "ego", "lead", [125., 0., 0.]]]
    assert matrix._verified_checkpoint_v44(second)
    run = passed["run"]
    callbacks = matrix.physical_callbacks_v44(run)
    pending = [matrix._attempt_checkpoint_v44(run, 0, pending=callbacks) for _ in range(2)]
    pending[0]["pending_contacts"][0][4][0] = 999.
    assert pending[1]["pending_contacts"] == callbacks == second["observed_contacts"]


def test_r3_p1_05_reject_pass_mutated_before_streaming_failures():
    passed, attempts, manifest = _retry_horizons_v44()

    def stream():
        yield passed
        del passed["run"]["snapshots"][2]["actors"][1]["command"]["gear"]
        yield from attempts

    with pytest.raises(screen.InvalidAttemptHistoryV4, match="PASS row changed during recovery"):
        screen.reconcile_attempt_history_v4(
            stream(), {(1, "E", B)}, attempt_manifest=manifest, protocol_version=VERSION)


def test_r5_physx_contact_impulse_ulp_tolerance_and_compact_parity():
    # Exact real CARLA 0.9.15 DEV-Stress 23/E_R tick-113/114 vectors (1 float32 ULP at tick 114).
    v113_a = [6799.19091796875, -1455.1492919921875, 411.1640625]
    v113_b = [-6799.19091796875, 1455.1492919921875, -411.1640625]
    v114_a = [2734.4931640625, -623.9778442382812, 169.78030395507812]
    v114_b = [-2734.493408203125, 623.9779052734375, -169.78033447265625]
    left = _row(B, [(113, 2), (114, 2)], ticks=157)
    right = _row(M, [(113, 2), (114, 2)], ticks=157, changes=(114,))
    for row, v1, v2 in ((left, v113_a, v114_a), (right, v113_b, v114_b)):
        row["run"]["collisions"][0].update(normal_impulse=list(v1), impulse_norm=None)
        row["run"]["collisions"][0].pop("impulse_norm")
        row["run"]["collisions"][1].update(normal_impulse=list(v2), impulse_norm=None)
        row["run"]["collisions"][1].pop("impulse_norm")
        _finalize(row)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "COMMON_PRIMARY_ONLY"
    assert edge.coupling.reason == "post_primary_policy_divergence"
    assert edge.strict_receipt["effective_state_frame"] == 115

    # Compact replay agrees with raw reconstruction on the 1-ULP vector pair.
    obs = {
        left["attempt_uid"]: matrix.physical_callbacks_v44(left["run"]),
        right["attempt_uid"]: matrix.physical_callbacks_v44(right["run"]),
    }
    arms = _edge_arms_v44(edge, left, right)
    assert v4._verify_edge_endpoints(edge, *arms, v44=True, observed_contacts=obs) == edge

    # Physical identity witness and recovery checkpoints remain 100% bit-exact (no impulse tolerance).
    twin = _row(V, [(113, 2), (114, 2)], ticks=157)
    twin["run"]["collisions"][0].update(normal_impulse=list(v113_b))
    twin["run"]["collisions"][0].pop("impulse_norm", None)
    twin["run"]["collisions"][1].update(normal_impulse=list(v114_b))
    twin["run"]["collisions"][1].pop("impulse_norm", None)
    _finalize(twin)
    assert not _witness(left, twin)["verified"]
    ledger = matrix._AttemptLedgerV44()
    ledger.prefixes[1, "E", twin["arm"]] = [matrix._attempt_checkpoint_v44(left["run"])]
    with pytest.raises(ValueError, match="recovery changed"):
        ledger.verify_recovery(twin)

    # Exceeding registered 1e-5 relative impulse tolerance fails BOTH raw and compact replay.
    v114_bad = [-2734.493408203125 * 1.0001, 623.9779052734375, -169.78033447265625]
    right["run"]["collisions"][1]["normal_impulse"] = list(v114_bad)
    _finalize(right)
    bad_edge = screen.reconstruct_direct_edge_v44(left, right)
    assert bad_edge.classification == "UNRESOLVED"
    assert bad_edge.coupling.reason == "pre_divergence_contact_mismatch"
    obs_bad = {
        left["attempt_uid"]: matrix.physical_callbacks_v44(left["run"]),
        right["attempt_uid"]: matrix.physical_callbacks_v44(right["run"]),
    }
    with pytest.raises(ValueError, match="compact physical callback"):
        v4._verify_edge_endpoints(edge, *_edge_arms_v44(edge, left, right), v44=True, observed_contacts=obs_bad)

    # Multi-callback permutation matching handles swapped tie-break order within tolerance.
    a_cb = [[10, "scene", "lead", "van", [100.0, 1.0, 0.0]], [10, "scene", "lead", "van", [100.0, 1.00001, 0.0]]]
    b_cb = [[10, "scene", "lead", "van", [100.0, 1.0000105, 0.0]], [10, "scene", "lead", "van", [100.0, 0.9999995, 0.0]]]
    assert screen.first_contact_mismatch_v44(a_cb, b_cb) is None
    b_cb[1][4][1] = 1.05
    assert screen.first_contact_mismatch_v44(a_cb, b_cb) == 10
    with pytest.raises(TypeError):
        promotion.PRE_DIVERGENCE_PHYSX_TOLERANCE_V44["impulse"]["rel"] = 1.0


def test_r5_tier_l_r4_production_edge_cases():
    # R4-P1-07: Iterative bipartite matching handles >1000 callbacks without RecursionError.
    left_big = [[37, "scene", "lead", "van", [1., 0., 0.]]] * 1000 + [[37, "scene", "lead", "van", [1., 1., 0.]]]
    right_big = [[37, "scene", "lead", "van", [1.000100016593933, 0., 0.]]] * 1000 + [[37, "scene", "lead", "van", [1., 1., 0.]]]
    assert screen.first_contact_mismatch_v44(left_big, right_big) is None

    # R4-P1-05: Terminal tick-157 scene impulse rotation replays cleanly as UNRESOLVED / unmatched_prefix.
    left_t, right_t = _row(B, ticks=157), _row(M, ticks=157)
    for row, vec in ((left_t, [14., 0., 0.]), (right_t, [0., 14., 0.])):
        row["run"]["scene_contacts"] = [dict(
            frame=row["run"]["timeline"]["observation_start_frame"] + 157,
            actor_id=2, other_actor_id=4, normal_impulse=vec, impulse_norm=14., raw_event_count=1)]
        _finalize(row)
    edge_t = screen.reconstruct_direct_edge_v44(left_t, right_t)
    assert edge_t.classification == "UNRESOLVED" and edge_t.first_mismatch_tick == 157
    assert v4._edge_within_matched_horizon(edge_t, _arm(left_t), _arm(right_t))

    # R4-P1-06: Compact replay matches expanded scene callback multiplicity across different external groupings.
    left_g = _row(B, [(114, 2)], ticks=157)
    right_g = _row(M, [(114, 2)], ticks=157, changes=(114,))
    left_g["run"]["scene_contacts"] = [
        dict(frame=1037, actor_id=2, other_actor_id=98, normal_impulse=[14., 0., 0.],
             impulse_norm=14., raw_event_count=1, raw_impulses=[[14., 0., 0.]]),
        dict(frame=1037, actor_id=2, other_actor_id=99, normal_impulse=[14., 0., 0.],
             impulse_norm=14., raw_event_count=1, raw_impulses=[[14., 0., 0.]]),
    ]
    right_g["run"]["scene_contacts"] = [
        dict(frame=1037, actor_id=2, other_actor_id=98, normal_impulse=[14., 0., 0.],
             impulse_norm=14., raw_event_count=2, raw_impulses=[[14., 0., 0.], [14., 0., 0.]]),
    ]
    for row in (left_g, right_g):
        _finalize(row)
    edge_g = screen.reconstruct_direct_edge_v44(left_g, right_g)
    assert edge_g.classification == "COMMON_PRIMARY_ONLY"
    obs_g = {
        left_g["attempt_uid"]: matrix.physical_callbacks_v44(left_g["run"]),
        right_g["attempt_uid"]: matrix.physical_callbacks_v44(right_g["run"]),
    }
    arms_g = _edge_arms_v44(edge_g, left_g, right_g)
    assert v4._verify_edge_endpoints(edge_g, *arms_g, v44=True, observed_contacts=obs_g) == edge_g

    # R4-P1-01 pre-attach & R4-P1-02 nonfinite impulse durable invalid FINISH.
    ep = _fake_episode()
    ep.log.late_after_freeze = True
    row_f = dict(_row(B, ticks=1), status="FAIL", attempt_index=1)
    row_f["run"]["decisions"] = []
    row_f["run"]["snapshots"] = row_f["run"]["snapshots"][:1]
    row_f["run"]["collisions"] = []
    writer = matrix._CheckpointWriterV44(None, row_f["run"])
    assert not matrix._failed_attempt_v44(row_f, matrix.fixtures.ActorFloorDrop("drop"), ep, writer)
    assert row_f["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT" and row_f["status"] == "FAIL"

    row_nan = _row(B, [(10, 2)], ticks=10)
    row_nan["run"]["collisions"][0]["normal_impulse"] = [float("nan"), 0., 0.]
    row_nan.update(status="FAIL", safe=False, attempt_class="UNOBSERVED_FINAL_RPC_EFFECT",
                   unobserved_final_rpc_effect=True, attempt_index=1, previous_attempt_uid=None,
                   parent_attempt_uid=None)
    finish = matrix._attempt_event_v44(row_nan, "FINISH", 1, None, [])
    assert finish["status"] == "FAIL" and finish["unobserved_final_rpc_effect"] is True
    assert row_nan["nonfinite_sensor_measurement"] is True and isinstance(finish["row_digest"], str)


def test_r6_unobserved_rpc_manifest_readable_and_parallel_log_drain(tmp_path):
    # Live CARLA apply_batch_sync timeout with pending contacts produces a readable UNOBSERVED FINISH.
    row = _row(B, [(114, 2)], ticks=113)
    uid = row["attempt_uid"]
    path = tmp_path / "v5.jsonl.gz"
    ledger = matrix._AttemptLedgerV44()
    start = ledger.start(row)
    prefix = matrix.PhysicalPrefixV44(row["run"])
    chain = [matrix._attempt_checkpoint_v44(row["run"], t, prefix=prefix, callbacks=[]) for t in (0, 20, 40, 60, 80, 100)]
    pending = [[114, "ego", "ego", "lead", [125., 0., 0.]]]
    chain.append(matrix._attempt_checkpoint_v44(row["run"], 100, prefix=prefix, callbacks=[], pending=pending))
    row.update(status="FAIL", safe=False, attempt_class="UNOBSERVED_FINAL_RPC_EFFECT",
               unobserved_final_rpc_effect=True, checkpoint=chain[-1],
               error="RuntimeError: time-out of 180000ms")
    finish = ledger.record(row, chain)
    matrix._attempt_manifest_path_v4(path).write_text(matrix.encode_msg(start) + matrix.encode_msg(finish))
    matrix._checkpoint_path_v44(path).write_text("".join(matrix.encode_msg(cp) for cp in chain))
    loaded = matrix.read_attempt_manifest_v4(path)
    assert len(loaded) == 2 and loaded[1]["attempt_uid"] == uid and loaded[1]["unobserved_final_rpc_effect"] is True
    with pytest.raises(screen.InvalidAttemptHistoryV4):
        screen.reconcile_attempt_history_v4(
            [row], {(1, "E", B)}, attempt_manifest=[loaded],
            protocol_version=VERSION, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST)

    # Parallel drain sleeps one shared quiet interval across all 7 sensor logs.
    import time
    logs = [matrix.fixtures.CollisionLog(f"s{i}") for i in range(7)]
    t0 = time.monotonic()
    matrix.fixtures.drain_collision_logs(logs, quiet_s=.05, timeout_s=1.)
    assert time.monotonic() - t0 < .20


def test_r7_foreign_sensor_thread_nonblocking_and_v44_post_exposure_prefix_guard(tmp_path):
    import threading
    import time

    # 1. Foreign CARLA C++ sensor thread must return immediately even if fsync blocks.
    row = _row(B, ticks=25)
    run = row["run"]
    ego = matrix.fixtures.CollisionLog("ego")
    lead = matrix.fixtures.CollisionLog("lead")
    van = matrix.fixtures.CollisionLog("van")
    ego.drain = lead.drain = van.drain = lambda: None
    path = tmp_path / "async_cp.jsonl"
    entered, release = threading.Event(), threading.Event()
    orig_append = matrix._append_durable_v44

    def slow_append(stream, data):
        if data.get("pending_contacts"):
            entered.set()
            assert release.wait(timeout=3.)
        return orig_append(stream, data)

    with path.open("wb") as cp_stream, patch.object(matrix, "_append_durable_v44", side_effect=slow_append):
        writer = matrix._CheckpointWriterV44(cp_stream, run)
        writer.attach(SimpleNamespace(log=ego, scene_logs={"lead": lead, "van": van}))
        writer.confirm(20)
        t_start = time.monotonic()
        done_on_foreign = []

        def carla_asio_thread():
            lead(_contact_event(1021, 2, 4, 15.))
            done_on_foreign.append(time.monotonic() - t_start)

        worker = threading.Thread(target=carla_asio_thread)
        worker.start()
        worker.join(timeout=2.)
        assert done_on_foreign and done_on_foreign[0] < 0.2
        assert entered.wait(timeout=2.)
        release.set()
        writer.confirm(21)
        assert writer.chain[-2]["pending_contacts"] == [[21, "scene", "lead", "van", [15., 0., 0.]]]
        assert writer.chain[-1]["observed_contacts"] == [[21, "scene", "lead", "van", [15., 0., 0.]]]
        writer.close()
        assert writer._bg_thread is not None and not writer._bg_thread.is_alive()
    persisted = list(matrix.iter_jsonl(path))
    assert len(persisted) == len(writer.chain) and persisted[-1] == writer.chain[-1]


def _wire_step_v44(tick, speed=13.):
    ego = dict(speed_mps=speed, accel_mps2=0., yaw_rad=0., lateral_offset_m=0., speed_limit_mps=13.,
               curvature_inv_m=0., red_light_stop_dist_m=None, ego_box_yaw_rad=0., lane_width_m=3.5,
               left_boundary_m=-1.75, right_boundary_m=1.75, relative_heading_rad=0.,
               ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_half_width_m=1., ego_half_length_m=2.,
               geometry_source="map", geometry_valid=True)
    return make_step(tick * 50_000_000, ego, [], [], [], _straight_route_v44(_approach_x_v44(tick), 0.), [])


def _retry_row_v44(name, *args, **kwargs):
    row = _row(name, *args, **kwargs)
    for i, d in enumerate(row["run"]["decisions"]):
        d["observation"] = _wire_step_v44(i)
    return row


def test_tierl_p1_01_live_prefix_guard_stops_at_reference_contact_or_control_difference():
    ref_step0, ref_step1 = _wire_step_v44(0), _wire_step_v44(1)
    obs_step1_ulp = _wire_step_v44(1, 13.000001)
    control = dict(throttle=0., brake=0., steer=0.)
    receipt = dict(u_selected=control, u_applied=control)
    source = [dict(observation=step, receipt=receipt) for step in (ref_step0, ref_step1)]
    root = dict(root_id=4, mechanism="lead_hard_brake", ego_speed_mps=13., rear_speed_mps=13.,
                obs_delay_s=0., prehistory_s=0.)

    runs = []

    def _run_two_ticks(proto, *, step0=ref_step0, feedback=receipt, contact=None):
        run_local = dict(origin_m=0., reference_m=0., decisions=[], rays=[], collisions=[], scene_contacts=[],
                         verified_transparent_triggers=None, actors=dict(ego=1, lead=2, van=3))
        runs.append(run_local)
        prefix_refs = [(B, source, None, "frozen-B0", contact)] if proto == VERSION else [(B, source, None)]

        def drive(step, target_velocities=()):
            run_local["decisions"].append(dict(observation=step, receipt=feedback))
            return feedback

        ep = SimpleNamespace(
            frame=100, run=run_local, path=[], actors=dict(ego=SimpleNamespace(id=1), lead=SimpleNamespace(id=2),
                                                           van=SimpleNamespace(id=3)),
            ego=SimpleNamespace(id=1), log=matrix.fixtures.CollisionLog("ego"), scene_logs={},
            position=lambda a: (10., 0.),
            drive=drive,
        )
        ep.log.drain = lambda: None
        obs_seq = iter([(step0, {2}), (obs_step1_ulp, {2}), None])

        def fake_obs(_e):
            nxt = next(obs_seq)
            if nxt is None:
                raise matrix.fixtures.SampledRouteExit("stop")
            _e.frame += 1
            return nxt

        with (patch.object(matrix, "_setup", return_value=(ep.actors["van"], ep.actors["lead"])),
              patch.object(matrix, "_check_ego_floor"),
              patch.object(matrix, "_lane_footprint", return_value=(0., True)),
              patch.object(matrix.fixtures, "clear_settle_contacts"),
              patch.object(matrix, "_corridor_observation", side_effect=fake_obs),
              patch.object(matrix, "_hazard", return_value=[])):
            return matrix._rollout(ep, root, "E", "exogenous", prefix_refs=prefix_refs, protocol_version=proto)

    with pytest.raises(matrix._PhysXT0Mismatch, match="pre-divergence B0 observation mismatch at tick 1"):
        _run_two_ticks(None)
    with pytest.raises(matrix._PhysXT0Mismatch, match="pre-divergence B0 observation mismatch at tick 0"):
        _run_two_ticks(VERSION, step0=obs_step1_ulp)
    assert "pre_divergence_ref" not in runs[-1]
    with pytest.raises(matrix._PhysXT0Mismatch, match="pre-divergence B0 observation mismatch at tick 1"):
        _run_two_ticks(VERSION)
    assert runs[-1]["t0_observation_diff"] and len(runs[-1]["decisions"]) == 1
    assert runs[-1]["pre_divergence_ref"] == dict(
        ref_arm=B, ref_attempt_uid="frozen-B0", mismatch_tick=1, mismatch_observation=obs_step1_ulp,
        ref_obs_digest=canonical_digest(ref_step1))
    for contact in (0, 1):
        assert _run_two_ticks(VERSION, contact=contact)["ticks"] == 2
        assert "pre_divergence_ref" not in runs[-1]
    with pytest.raises(matrix._PhysXT0Mismatch, match="pre-divergence"):
        _run_two_ticks(VERSION, contact=2)
    for field in ("u_selected", "u_applied"):
        altered = dict(receipt, **{field: dict(control, steer=4e-7)})
        assert _run_two_ticks(VERSION, feedback=altered)["ticks"] == 2
        assert "pre_divergence_ref" not in runs[-1]


def _r8_interruption(passed, ref, kind="physx", uid="discard", tick=2):
    row = deepcopy(passed)
    row.pop("metrics")
    run = row["run"]
    row["attempt_uid"] = run["attempt_uid"] = uid
    if kind == "startup":
        tick = 0
        exc = matrix._PhysXT0Mismatch("t=0 observation differed from frozen initial state")
    elif kind == "infra":
        exc = RuntimeError("CARLA RPC timeout")
    else:
        arm = P if ref["arm"] == screen.TREE else ref["arm"]
        exc = matrix._PhysXT0Mismatch(f"pre-divergence {arm} observation mismatch at tick {tick}")
        obs = _wire_step_v44(tick, 13. + 2. ** -20)
        run["pre_divergence_ref"] = dict(ref_arm=arm, ref_attempt_uid=ref["attempt_uid"],
                                         mismatch_tick=tick, mismatch_observation=obs,
                                         ref_obs_digest=canonical_digest(_wire_step_v44(tick)))
        run["snapshots"][tick]["actors"][0]["vx"] += 2. ** -20
    _truncate_attempt_v44(run, tick)
    return row, exc


def _tierl_discard(passed, ref, *, kind="physx", tick=2, uid="discard"):
    row, exc = _r8_interruption(passed, ref, kind, uid=uid, tick=tick)
    row["attempt_index"] = 1
    assert matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    return row


def _reseal_attempt(event, **changes):
    event.update(changes)
    event["sha256"] = canonical_digest({k: v for k, v in event.items() if k not in ("sha256", "checkpoints")})


@pytest.mark.parametrize("fault", ["arm", "future_finish", "same_timestamp_later_index"])
def test_tierl_p0_07_retry_requires_prior_pass_of_named_arm_in_raw_and_inventory(fault):
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (B, B5))
    discard = _tierl_discard(passed, ref)
    rows = [ref, discard, passed]
    cells = {(1, "E", B), (1, "E", B5)}
    if fault == "arm":
        discard["run"]["pre_divergence_ref"]["ref_arm"] = M
        discard.update(pre_divergence_ref_arm=M,
                       error=f"_PhysXT0Mismatch: pre-divergence {M} observation mismatch at tick 2")
        manifest = _attempts(rows)
    elif fault == "future_finish":
        manifest = [_attempts([ref]), _attempts([discard, passed])]
        _reseal_attempt(manifest[0][1], timestamp_utc="2099-01-01T00:00:00Z")
    else:
        # Identical wall-clock timestamps still leave an unambiguous producer order.
        manifest = _attempts([discard, ref, passed])
        for event in manifest:
            _reseal_attempt(event, timestamp_utc="2026-01-01T00:00:00Z")
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="PASS reference") as invalid:
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=manifest, protocol_version=VERSION)
    with pytest.raises(ValueError, match="PASS reference"):
        screen.validate_attempt_inventory_v44(invalid.value.attempt_inventory, cells)


def test_r11_p0_07_equal_timestamp_cross_shard_pass_reference_cycle():
    ref_n, ref_er = (_retry_row_v44(B, regime=r, ticks=5) for r in ("N", "E_R"))
    pass_n, pass_er = (_retry_row_v44(M, regime=r, ticks=5) for r in ("N", "E_R"))
    discard_n = _tierl_discard(pass_n, ref_n, uid="discard_N")
    discard_er = _tierl_discard(pass_er, ref_er, uid="discard_E_R")
    rows = [ref_n, ref_er, discard_n, discard_er, pass_n, pass_er]
    cells = {(1, row["regime"], row["arm"]) for row in rows}

    def reconcile(second):
        shards = [_attempts([discard_er, ref_n, pass_er]), _attempts(second)]
        for shard in shards:
            for event in shard:
                _reseal_attempt(event, timestamp_utc="2026-01-01T00:00:00Z")
        return screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=shards, protocol_version=VERSION)

    reconcile([ref_er, discard_n, pass_n])
    # discard_E_R < B0_N < discard_N < B0_E_R < discard_E_R
    message = "cyclic v4/4 attempt or pre-divergence reference order"
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=message) as invalid:
        reconcile([discard_n, ref_er, pass_n])
    with pytest.raises(ValueError, match=message):
        screen.validate_attempt_inventory_v4(invalid.value.attempt_inventory, cells, protocol_version=VERSION)


@pytest.fixture(scope="module")
def retry_certificate_v44():
    return _compact_certificate("identity", retry=True)


def test_tierl_p0_08_compact_replay_checks_pass_prefix_and_observation_independently(retry_certificate_v44):
    live, report = retry_certificate_v44
    replay = _replay_certificate_v44(report)
    proofs = replay[E]["arms"][M]["referenced_prefix_digests"]
    assert proofs == live[E]["arms"][M]["referenced_prefix_digests"]
    assert "referenced_prefix_digests" not in replay[E]["arms"][B5]
    item = next(i for i in report["attempt_inventory"] if i["status"] == "DISCARDED")
    assert proofs == {"2": dict(prefix_digest=item["pre_divergence_prefix_digest"],
                                applied_commands_prefix_digest=item["checkpoint"]["applied_commands_digest"],
                                obs_digest=canonical_digest(_wire_step_v44(2)))}
    assert item["pre_divergence_ref_obs_digest"] != item["pre_divergence_mismatch_obs_digest"]
    for field, value in (("pre_divergence_prefix_digest", "0" * 64),
                         ("pre_divergence_ref_obs_digest", "1" * 64),
                         ("pre_divergence_mismatch_obs_digest", proofs["2"]["obs_digest"]),
                         ("pre_divergence_prefix_digest", "z" * 64), ("arm_proof", {})):
        forged = deepcopy(report)
        if field == "arm_proof":
            forged["episodes"][E]["arms"][M]["referenced_prefix_digests"] = value
        else:
            record = next(i for i in forged["attempt_inventory"] if i["status"] == "DISCARDED")
            record[field] = value
            _reseal_attempt(record["finish"], **{field: value})
            forged["attempt_inventory_digest"] = canonical_digest(forged["attempt_inventory"])
        forged.pop("signature")
        v4._sign_receipt(dict(selection_public_key=PUBLIC), forged, KEY)
        with pytest.raises(ValueError, match="pre-divergence"):
            _replay_certificate_v44(forged)


def test_r11_p0_08_resigned_discard_checkpoint_must_match_pass_applied_prefix(retry_certificate_v44):
    report = deepcopy(retry_certificate_v44[1])
    item = next(i for i in report["attempt_inventory"] if i["status"] == "DISCARDED")
    proof = report["episodes"][E]["arms"][M]["referenced_prefix_digests"]["2"]
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (M, B5))
    discard = _tierl_discard(passed, ref)
    run = discard["run"]
    assert matrix.PhysicalPrefixV44(ref["run"]).advance(2)[0] == proof["applied_commands_prefix_digest"]
    run["decisions"][1]["receipt"]["u_applied"]["steer"] = 4e-7
    _stamp_ego_commands_v44(run)
    chain = matrix._tape_checkpoints_v44(run)
    item["checkpoint"] = chain[-1]
    assert item["checkpoint"]["applied_commands_digest"] != proof["applied_commands_prefix_digest"]
    # Keep the old observation/control commitment but reseal the altered checkpoint chain and receipt.
    _reseal_attempt(item["finish"], checkpoint_digest=chain[-1]["sha256"],
                    checkpoint_chain_digest=canonical_digest([cp["sha256"] for cp in chain]))
    report["attempt_inventory_digest"] = canonical_digest(report["attempt_inventory"])
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="pre-divergence observation or control prefix"):
        _replay_certificate_v44(report)


@pytest.mark.parametrize("fault", ["empty", "partial", "clock", "digest", "stale_packet", "order", "kinematics"])
def test_tierl_p0_09_resealed_mismatch_requires_synchronous_wire_step(fault):
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (B, M))
    discard = _tierl_discard(passed, ref)
    rows = [ref, discard, passed]
    manifest = _attempts(rows)
    obs = discard["run"]["pre_divergence_ref"]["mismatch_observation"]
    if fault == "empty":
        obs.clear()
    elif fault == "partial":
        del obs["visible_side_tracks"]
    elif fault == "clock":
        obs.update(_wire_step_v44(3))
    elif fault == "digest":
        obs["packets"][0]["digest"] = "0" * 64
    elif fault == "stale_packet":
        obs["packets"][0]["capture_ns"] -= 1
    elif fault == "order":
        obs["packets"].reverse()
    else:
        obs["ego"]["speed_mps"] = "NaN"
        obs["packets"][0]["digest"] = matrix.make_packet_digest(obs["ego"])
    discard["pre_divergence_mismatch_obs_digest"] = canonical_digest(obs)
    _reseal_attempt(manifest[3], row_digest=matrix.make_packet_digest(discard),
                    pre_divergence_mismatch_obs_digest=canonical_digest(obs))
    with pytest.raises(ValueError):
        matrix._validate_pre_divergence_discard_v44(discard, manifest[3])
    with pytest.raises(screen.InvalidAttemptHistoryV4):
        screen.reconcile_attempt_history_v4(rows, {(1, "E", B), (1, "E", M)},
                                            attempt_manifest=manifest, protocol_version=VERSION)


def test_r11_p0_10_empty_profile_and_pre_observation_ground_hits_allow_discard():
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (B, M))
    passed["run"]["timeline"]["settle_ground_contacts_cleared"] = 1
    passed["contact_profile"] = extract_contact_profile(passed["run"]).to_dict()
    for kind in ("startup", "physx"):
        assert _tierl_discard(passed, ref, kind=kind)["status"] == "DISCARDED"


@pytest.mark.parametrize("kind", ["startup", "physx"])
@pytest.mark.parametrize("source,field,value", [
    ("timeline", "first_collision_frame", 1000), ("timeline", "live_ego_contact_first_tick", 0),
    ("timeline", "first_scene_collision_frame", 1001), ("timeline", "rear_collision_frame", 1001),
    ("timeline", "tracking_cutoff_frame", 1001), ("timeline", "post_contact_extension_ticks", 1),
    ("timeline", "other_contact_frame", 0), ("timeline", "other_collision_count", 1),
    ("timeline", "live_ego_snapshot_count", 1), ("timeline", "post_collision_route_exit", True),
    ("timeline", "post_collision_route_exit_frame", 1001), ("run", "post_collision_route_exit", True),
    ("run", "post_collision_route_exit_frame", 1001),
    ("metrics", "first_ego_contact_frame", 0), ("metrics", "first_scene_contact_frame", 1),
    ("metrics", "contact_profile", dict(event_count=1, raw_events=[])),
    ("row", "contact_profile", dict(event_count=0, raw_events=[[1, "lead", 2, 125.]])),
    ("row", "contact_profile", dict(event_count=1, raw_events=[[1, "lead", 2, 125.]])),
])
def test_tierl_p0_10_zero_contact_discard_rejects_retained_chronology(kind, source, field, value):
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (B, M))
    discard = _tierl_discard(passed, ref, kind=kind)
    rows = [ref, discard, passed]
    with _synthetic_producer_clock():
        manifest = _attempts(rows)
    run = discard["run"]
    {"timeline": run["timeline"], "run": run, "metrics": discard.setdefault("metrics", {}),
     "row": discard}[source][field] = value
    exc = matrix._PhysXT0Mismatch(discard["error"].partition(": ")[2])
    assert not matrix._failed_attempt_v44(deepcopy(discard), exc, None, SimpleNamespace(failed=False))
    _reseal_attempt(manifest[3], row_digest=matrix.make_packet_digest(discard))
    check = matrix._validate_startup_discard_v44 if kind == "startup" else matrix._validate_pre_divergence_discard_v44
    with pytest.raises(ValueError, match="zero-contact"):
        check(discard, manifest[3])
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="zero-contact"):
        screen.reconcile_attempt_history_v4(rows, {(1, "E", B), (1, "E", M)},
                                            attempt_manifest=manifest, protocol_version=VERSION)


@pytest.mark.parametrize("channel", ["ego", "scene"])
def test_tierl_p1_01_retries_require_contact_free_reference_through_mismatch(channel):
    ref = _retry_row_v44(B, [(3, 2)] if channel == "ego" else [], ticks=5)
    if channel == "scene":
        ref["run"]["scene_contacts"] = [dict(frame=1003, actor_id=2, other_actor_id=4, raw_event_count=1,
                                             normal_impulse=[14., 0., 0.], impulse_norm=14.)]
        _finalize(ref)
    assert matrix._first_contact_tick_v44(ref) == 3
    passed = _retry_row_v44(M, ticks=5)
    cells = {(1, "E", B), (1, "E", M)}

    def reconcile(t):
        rows = [ref, _tierl_discard(passed, ref, tick=t), passed]
        return screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_attempts(rows),
                                                    protocol_version=VERSION)

    _, inventory, _ = deepcopy(reconcile(2))
    item = next(i for i in inventory if i["arm"] == B)
    item["checkpoint"]["observed_contacts"][0][0] = 2
    _reseal_attempt(item["checkpoint"])
    _reseal_attempt(item["finish"], checkpoint_digest=item["checkpoint"]["sha256"])
    with pytest.raises(ValueError, match="contact through mismatch"):
        screen.validate_attempt_inventory_v44(inventory, cells)
    for tick in (3, 4):
        with pytest.raises(screen.InvalidAttemptHistoryV4, match="contact through mismatch"):
            reconcile(tick)


def test_r8_town13_reloads_only_after_unconfirmed_infrastructure_failure(tmp_path):
    args = matrix._matrix_parser().parse_args([
        "--roots", "0", "--regimes", "E", "--retain-dev-retries", "--protocol-version", VERSION])
    shards = [(SimpleNamespace(**dict(vars(args), arm_batch_label=arm, out_jsonl=tmp_path / f"{arm}.jsonl")),
               [arm]) for arm in (B, M)]
    base, trial = (_timeout_worker_row_v44(arm, root_id=0, ticks=4) for arm in (B, M))
    root = dict(base["root"], town="Town13")
    loads = Mock(return_value=object())
    retries = iter(("startup", "physx", "confirmed", "lost", "pass"))

    def rollout(ep, *args, checkpoint_writer, prefix_refs=(), **kwargs):
        run = ep.run
        uid = run["attempt_uid"]
        if run["config"]["arm"] == B:
            base["attempt_uid"] = uid
            sample, exc = base, None
        else:
            assert prefix_refs == [(B, base["run"]["decisions"], None, base["attempt_uid"], None)]
            kind = next(retries)
            assert loads.call_count == (2 if kind == "pass" else 1)
            if kind == "pass":
                sample, exc = trial, None
            else:
                sample, exc = _r8_interruption(trial, base, "infra" if kind in ("confirmed", "lost") else kind, uid)
                if kind == "confirmed":
                    run["server_confirmed_rpc_timeouts"] = [
                        dict(prev_frame=1002, observed_frame=1002, effect="not_applied")]
                    exc = TimeoutError("timed out")
                elif kind == "lost":
                    exc = ConnectionError("connection lost")
        run.update(sample["run"], attempt_uid=uid)
        ep.log = matrix.fixtures.CollisionLog("ego")
        ep.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
        for log in (ep.log, *ep.scene_logs.values()):
            log.drain = lambda: None
        checkpoint_writer.attach(ep)
        if exc:
            raise exc
        return sample["metrics"]

    def plan(entry, arms):
        arm, = arms
        seal = _worker_plan_v44(arm)
        return {arm: seal["settings"]}, {arm: seal}

    with patch.multiple(
            matrix, _plan_seals=plan, _connect=lambda _: (None, None, {}),
            _preflight_seals=lambda **kw: dict(v4._attempt_pins(dict(protocol_version=VERSION)), reset_digests=[B, M]),
            discover_firewalled_dev12_roots=Mock(return_value=[root]), _load_rollout_town=loads,
            _stabilize_largemap_origin=Mock(), _try_shared_prefix_reuse=Mock(return_value=None),
            _prefix_decisions=lambda *a: a[5]["run"]["decisions"],
            _episode=lambda *a, **kw: nullcontext(SimpleNamespace(run=a[5])),
            _rollout=rollout, _finalize_rollout=Mock(return_value=True)):
        matrix._collect_matrix(args, shards, batch=True)
    assert [call.args[1] for call in loads.call_args_list] == ["Town13", "Town13"]
    paths = [entry.out_jsonl for entry, _ in shards]
    rows = [row for path in paths for row in matrix.iter_jsonl(path)]
    assert [r["status"] for r in rows] == ["PASS", "DISCARDED", "DISCARDED", "FAIL", "FAIL", "PASS"]
    screen.reconcile_attempt_history_v4(rows, {(0, "E", B), (0, "E", M)}, protocol_version=VERSION,
                                        attempt_manifest=[matrix.read_attempt_manifest_v4(p) for p in paths])


def test_r8_independent_retry_caps_survive_resume_and_only_infra_requires_prefix(tmp_path):
    policy = promotion.OVERLAY_PROTOCOL_V4_4_SPEC["attempt_recovery_policy"]
    assert policy["max_infra_retries_per_cell"] == matrix.MAX_INFRA_RETRIES_V44 == screen.MAX_INFRA_RETRIES_V44 == 2
    assert (policy["max_startup_discards_per_cell"]
            == matrix.MAX_STARTUP_DISCARDS_V44 == screen.MAX_STARTUP_DISCARDS_V44 == 8)
    assert (policy["max_pre_divergence_physx_retries_per_cell"]
            == matrix.MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44 == screen.MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44 == 16)
    ref, passed = (_sealed_worker_row_v44(arm, ticks=5) for arm in (B, M))
    ref_events = _attempts([ref])
    cell = (1, "E", M)
    ledger = matrix._AttemptLedgerV44()
    rows, events = [], []

    def interrupt(producer, kind, uid, tick=2):
        row, exc = _r8_interruption(passed, ref, kind, uid, tick)
        start = producer.start(row)
        retry = matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False), ledger=producer)
        chain = matrix._tape_checkpoints_v44(row["run"])
        finish = producer.record(row, chain)
        return row, retry, [start, dict(finish, checkpoints=chain)]

    for i, kind in enumerate(["startup"] * 8 + ["physx"] * 16 + ["infra"] * 2):
        row, retry, pair = interrupt(ledger, kind, f"attempt-{i}", 2 + i % 2)
        assert retry
        if kind == "physx":
            assert row["status"] == "DISCARDED"
            assert row["attempt_class"] == "PRE_DIVERGENCE_PHYSX_BISTABILITY_ZERO_CONTACT"
            assert all(pair[1][k] == row[k] for k in matrix._PRE_DIV_FIELDS_V44)
        rows.append(row)
        events.extend(pair)

    # Resume the interrupted shard before its first PASS, with all three budgets at their limits.
    path = tmp_path / "v44.jsonl"
    path.write_text("".join(map(matrix.encode_msg, rows)))
    manifest = [dict(event) for event in events]
    checkpoints = [cp for event in manifest for cp in event.pop("checkpoints", ())]
    matrix._checkpoint_path_v44(path).write_text("".join(map(matrix.encode_msg, checkpoints)))
    matrix._attempt_manifest_path_v4(path).write_text("".join(map(matrix.encode_msg, manifest)))
    resumed = matrix._AttemptLedgerV44()
    assert not matrix._completed(path, True, {M: passed["seal"]}, cohort=COHORT, protocol_version=VERSION,
                                 protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)),
                                 attempt_ledger=resumed)[0]
    for producer in (ledger, resumed):
        assert (producer.startup_discards[cell], producer.pre_div_discards[cell], producer.infra_failures[cell]) == (
            8, 16, 2)
        assert producer.prefixes[cell] == [row["checkpoint"] for row in rows[-2:]]
        producer.verify_recovery(passed)

    for kind in ("startup", "physx", "infra"):
        exhausted = deepcopy(resumed)
        _, retry, last = interrupt(exhausted, kind, "one-too-many")
        assert not retry
        with pytest.raises(ValueError, match="retry cap"):
            exhausted.start(passed)
        with pytest.raises(ValueError, match="retry cap"):
            list(matrix._manifest_pairs_v44(events + last))

    events.append(resumed.start(passed))
    chain = matrix._tape_checkpoints_v44(passed["run"])
    passed["checkpoint"] = chain[-1]
    events.append(dict(resumed.record(passed, chain), checkpoints=chain))
    expected = {cell, (1, "E", B)}
    accepted, inventory, digest = screen.reconcile_attempt_history_v4(
        [passed, *reversed(rows), ref], expected, attempt_manifest=[ref_events, events],
        protocol_version=VERSION, transform_pass=lambda name, row: row["attempt_uid"])
    assert accepted[cell] == passed["attempt_uid"] and digest == canonical_digest(inventory)
    success = screen.validate_attempt_inventory_v44(inventory, expected)[cell]
    assert success["attempt_index"] == 27 and set(success["recovered_prefixes"]) == {"attempt-24", "attempt-25"}
    for key in ("MAX_STARTUP_DISCARDS_V44", "MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44", "MAX_INFRA_RETRIES_V44"):
        with patch.object(screen, key, getattr(screen, key) - 1), pytest.raises(ValueError, match="limit exceeded"):
            screen.validate_attempt_inventory_v44(inventory, expected)


@pytest.mark.parametrize("fault", [
    "collision", "scene_contact", "missing_uid", "empty_uid", "unknown_arm", "wrong_tick",
    "missing_observation", "unobserved", "error",
])
def test_r8_discard_requires_zero_contact_and_complete_evidence(fault):
    ref = _row(B, ticks=4)
    row, exc = _r8_interruption(_row(M, ticks=4), ref)
    row["attempt_index"] = 1
    run = row["run"]
    evidence = run["pre_divergence_ref"]
    if fault == "collision":
        run["collisions"] = _row(M, [(2, 2)], ticks=4)["run"]["collisions"]
    elif fault == "scene_contact":
        run["scene_contacts"] = [dict(frame=1002, actor_id=2, other_actor_id=4, raw_event_count=1,
                                      normal_impulse=[14., 0., 0.], impulse_norm=14.)]
    elif fault == "missing_uid":
        del evidence["ref_attempt_uid"]
    elif fault == "empty_uid":
        evidence["ref_attempt_uid"] = " "
    elif fault == "unknown_arm":
        evidence["ref_arm"] = "B5"
    elif fault == "wrong_tick":
        evidence["mismatch_tick"] = 1
    elif fault == "missing_observation":
        del evidence["mismatch_observation"]
    elif fault == "unobserved":
        run["unobserved_final_rpc_effect"] = True
    elif fault == "error":
        exc = matrix._PhysXT0Mismatch("pre-divergence B0 observation mismatch at tick 3")
    assert not matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    assert row["status"] == "FAIL"
    if fault in ("collision", "scene_contact"):
        assert row["checkpoint"]["observed_contacts"]
    # Even an otherwise valid startup reason cannot hide an exposed tick.
    with pytest.raises(ValueError, match="exposed startup discard"):
        matrix._validate_startup_discard_v44(dict(row, status="DISCARDED", attempt_class="STARTUP_BEFORE_EXPOSURE",
                                                  error="_PhysXT0Mismatch: t=0 mismatch",
                                                  startup_discard_reason="physx_t0_mismatch"))


@pytest.mark.parametrize("fault", [
    "u_selected", "u_applied", "observation", "identical_mismatch", "unknown_uid", "own_uid",
    "own_pass", "other_root", "other_regime", "past_end",
])
def test_r8_independent_raw_verification_rejects_resealed_discard(fault):
    ref, passed = _retry_row_v44(B, ticks=2 if fault == "past_end" else 4), _retry_row_v44(M, ticks=4)
    row, exc = _r8_interruption(passed, ref)
    row["attempt_index"] = 1
    run = row["run"]
    evidence = run["pre_divergence_ref"]
    if fault in ("u_selected", "u_applied"):
        run["decisions"][1]["receipt"][fault]["steer"] = 4e-7
        _stamp_ego_commands_v44(run)
    elif fault == "observation":
        run["decisions"][1]["observation"]["ego"]["speed_mps"] += 2. ** -20
    elif fault == "identical_mismatch":
        evidence["mismatch_observation"] = ref["run"]["decisions"][2]["observation"]
        evidence["ref_obs_digest"] = "0" * 64  # Locally distinct, so independent replay must catch it.
    elif fault == "unknown_uid":
        evidence["ref_attempt_uid"] = "unavailable"
    elif fault == "own_uid":
        evidence["ref_attempt_uid"] = row["attempt_uid"]
    elif fault == "own_pass":
        evidence["ref_attempt_uid"] = passed["attempt_uid"]
    elif fault == "other_root":
        ref = _retry_row_v44(B, root_id=2, ticks=4)
        evidence["ref_attempt_uid"] = ref["attempt_uid"]
    elif fault == "other_regime":
        ref = _retry_row_v44(B, regime="N", ticks=4)
        evidence["ref_attempt_uid"] = ref["attempt_uid"]
    assert matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    rows = [ref, row, passed]
    manifest = _attempts(rows)
    cells = {(r["root_id"], r["regime"], r["arm"]) for r in rows}
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="pre-divergence"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=manifest, protocol_version=VERSION)


def test_r8_inventory_binds_reference_and_all_finish_fields_even_on_a_single_arm():
    ref, passed = (_retry_row_v44(arm, ticks=4) for arm in (M, B5))
    row, exc = _r8_interruption(passed, ref)
    row["attempt_index"] = 1
    assert matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    cells = {(1, "E", B5)}
    rows = [row, passed]
    ref_events = _attempts([ref])
    events = _attempts(rows)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="pre-divergence PASS reference"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=events, protocol_version=VERSION)
    cells.add((1, "E", M))
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        [*rows, ref], cells, attempt_manifest=[events, ref_events], protocol_version=VERSION)
    with pytest.raises(ValueError, match="PASS reference"):
        screen.validate_attempt_inventory_v44([x for x in inventory if x["arm"] == B5], {(1, "E", B5)})
    item = next(i for i in inventory if i["status"] == "DISCARDED")
    for field in matrix._PRE_DIV_FIELDS_V44:
        assert item[field] == item["finish"][field] == row[field]
        with patch.dict(item["finish"]):
            del item["finish"][field], item["finish"]["sha256"]
            item["finish"]["sha256"] = canonical_digest(item["finish"])
            with pytest.raises(ValueError, match="pre-divergence"):
                screen.validate_attempt_inventory_v44(inventory, cells)
    for uid in (row["attempt_uid"], passed["attempt_uid"]):
        with patch.dict(item, pre_divergence_ref_attempt_uid=uid), patch.dict(item["finish"]):
            item["finish"]["pre_divergence_ref_attempt_uid"] = uid
            del item["finish"]["sha256"]
            item["finish"]["sha256"] = canonical_digest(item["finish"])
            with pytest.raises(ValueError, match="PASS reference"):
                screen.validate_attempt_inventory_v44(inventory, cells)


def test_r8_parent_reference_resolves_distinct_policies_on_the_same_worker_arm():
    parent, candidate = (_retry_row_v44(arm, ticks=4) for arm in (P, V))
    assert parent["arm"] == candidate["arm"] == screen.TREE
    row, exc = _r8_interruption(candidate, parent)
    row["attempt_index"] = 1
    assert matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    assert row["pre_divergence_ref_arm"] == P
    manifests = [_attempts([parent]), _attempts([row, candidate])]
    cells = {(1, "E", P), (1, "E", V)}
    raw = [(P, parent), (V, row), (V, candidate)]
    accepted, _, _ = screen.reconcile_attempt_history_v4(
        raw, cells, attempt_manifest=manifests, protocol_version=VERSION)
    assert accepted.keys() == cells


def _r8_server_snapshot(episode, frame):
    """Expose the clean retry's next sample through the CARLA actor/snapshot API."""
    def vector(x, y, z):
        return SimpleNamespace(x=x, y=y, z=z)

    samples = {}
    roles = {actor_id: role for role, actor_id in episode.run["actors"].items()}
    for state in frame["actors"]:
        actor_id = state["actor_id"]
        box = SimpleNamespace(extent=vector(*state["extent"]), location=vector(*state["box_offset"]))
        actor = episode.actors[roles[actor_id]] = Mock(id=actor_id, bounding_box=box)
        actor.get_control.return_value = SimpleNamespace(**state["command"])
        sample = samples[actor_id] = Mock()
        sample.get_transform.return_value = SimpleNamespace(
            location=vector(state["x"], state["y"], state["z"]),
            rotation=SimpleNamespace(yaw=state["yaw"], pitch=state["pitch"], roll=state["roll"]))
        sample.get_velocity.return_value = vector(state["vx"], state["vy"], state["vz"])
        sample.get_angular_velocity.return_value = vector(*state["angular_velocity"])
    episode.ego = episode.actors["ego"]
    timestamp = SimpleNamespace(delta_seconds=matrix.fixtures.DT, elapsed_seconds=frame["timestamp"])
    return SimpleNamespace(frame=frame["frame"], timestamp=timestamp, find=samples.get)


def _drive_pair_v44(decision, run):
    """Obtain both command/1 receipts for the control seen by the mock CARLA actor."""
    worker = matrix._b0_worker_v44()
    config = dict(matrix.fixtures.F08_CONFIG, arm=B, follower_tail=True)
    run.update(worker.handle(dict(cmd="reset", episode_id="drive", mode="contingency", config=config)),
               config=config)
    for t, prior in enumerate(run["decisions"]):
        step = _wire_step_v44(t)
        offer = worker.handle(step)
        final = worker.handle(dict(cmd="feedback", applied=prior["receipt"]["u_applied"]))
        prior.update(observation=step, receipt=final, offered_trace=offer["trace_digest"],
                     worker_prefix_digest=offer["worker_prefix_digest"])
    step = _wire_step_v44(decision["observation"]["decision_ns"] // 50_000_000)
    offer = worker.handle(step)
    final = worker.handle(dict(cmd="feedback", applied=decision["receipt"]["u_applied"]))
    decision.update(observation=step, receipt=final, offered_trace=offer["trace_digest"])
    return offer, final


@pytest.mark.parametrize("fault", ["none", "offer_trace", "feedback_trace", "previous_trace", "selected",
                                   "partial_selected", "applied", "not_mapping", "stripped_digests",
                                   "missing_traces", "previous_pair", "wrong_offer_observation",
                                   "missing_offer_binding"])
def test_r10_p0_02_drive_verifies_unified_worker_offer_and_feedback_before_commit(fault):
    episode = _fake_episode()
    run = episode.run = _row(B, ticks=1)["run"]
    decision, = run.pop("decisions")
    run["decisions"] = []
    sample = _r8_server_snapshot(episode, run["snapshots"].pop())
    episode.frame = sample.frame - 1
    episode.world.tick.return_value = sample.frame
    episode.world.get_snapshot.return_value = sample
    offer, feedback = _drive_pair_v44(decision, run)
    assert offer["trace_digest"] != feedback["trace_digest"]
    if fault in ("stripped_digests", "missing_traces"):
        for response in (offer, feedback):
            del response["trace_digest"]
            if fault == "stripped_digests":
                del response["observation_digest"]
    elif fault == "previous_pair":
        # The previous pair is internally valid and the applied control is unchanged.
        decision["observation"] = _wire_step_v44(1)
    elif fault == "wrong_offer_observation":
        offer["observation_digest"] = canonical_digest(_wire_step_v44(1))
    elif fault == "missing_offer_binding":
        del offer["decision_state_digest"]
    elif fault == "offer_trace":
        offer["trace_digest"] = "4" * 64
    elif fault == "feedback_trace":
        feedback["trace_digest"] = "4" * 64
    elif fault == "previous_trace":
        feedback["trace_digest"] = offer["trace_digest"]
    elif fault == "selected":
        feedback["u_selected"]["brake"] = .1
    elif fault == "partial_selected":
        del feedback["u_selected"]["gear"]
        del offer["u_selected"]["gear"]
    elif fault == "applied":
        feedback["u_applied"]["steer"] = .1
    elif fault == "not_mapping":
        feedback = []
    episode.worker = Mock()
    episode.worker.request.side_effect = [offer, feedback]
    if fault == "none":
        assert episode.drive(decision["observation"]) == feedback
        assert run["decisions"][0]["offered_trace"] == offer["trace_digest"]
        assert not episode.applied_rpc_pending and "unobserved_final_rpc_effect" not in run
    else:
        with pytest.raises((AssertionError, ValueError)):
            episode.drive(decision["observation"])
        assert run["decisions"] == []
        if fault in ("stripped_digests", "missing_traces", "previous_pair", "wrong_offer_observation",
                     "missing_offer_binding", "offer_trace", "partial_selected"):
            assert episode.worker_request_pending and not getattr(episode, "applied_rpc_pending", False)
            assert not run.get("unobserved_final_rpc_effect")
            episode.world.get_snapshot.assert_not_called()
            episode.client.apply_batch_sync.assert_not_called()
            return
        assert episode.applied_rpc_pending and run["unobserved_final_rpc_effect"] is True
    episode.world.get_snapshot.assert_called_once_with()
    episode.client.set_timeout.assert_not_called()


@pytest.mark.parametrize("timeout_at,outcome", [
    ("batch", "not_applied"), ("tick", "not_applied"), ("tick", "applied_and_observed"),
    ("batch", "unowned_tick"), ("snapshot", "stale_snapshot"), ("snapshot", "applied_and_observed"),
    ("tick", "drain_advanced"), ("tick", "drain_advanced_again"), ("tick", "drain_future_callback"),
    ("tick", "post_snapshot_error"), ("tick", "noninteger_post_frame"),
    ("tick", "dead_server"), ("tick", "skipped_frame"), ("tick", "noninteger_frame"),
    ("tick", "bad_delta"), ("tick", "missing_actor"), ("tick", "feedback_error"),
    ("tick", "feedback_mismatch"), ("tick", "drain_error"), ("tick", "late_callback"),
    ("tick", "feedback_missing_selected"), ("tick", "feedback_wrong_selected"),
    ("tick", "feedback_missing_trace"), ("tick", "feedback_wrong_trace"),
    ("tick", "feedback_not_mapping"), ("tick", "feedback_partial_applied"),
])
def test_r8_drive_timeout_requires_server_frame_feedback_and_drain(tmp_path, timeout_at, outcome):
    applied = outcome == "applied_and_observed"
    confirmed = applied or outcome in ("not_applied", "late_callback")
    passed = _row(B, [(2, 2)] if applied else (), ticks=3)
    row, episode = deepcopy(passed), _fake_episode()
    row.pop("metrics")
    episode.run = run = row["run"]
    row["attempt_uid"] = run["attempt_uid"] = "lost-reply"
    run.update(decisions=run["decisions"][:1], snapshots=run["snapshots"][:2], collisions=[])
    prev = episode.frame = run["snapshots"][-1]["frame"]
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    logs = (episode.log, *episode.scene_logs.values())
    for log in logs:
        log.drain = Mock()
    snapshot = _r8_server_snapshot(episode, passed["run"]["snapshots"][2])
    episode.world.get_snapshot.return_value = snapshot
    if outcome == "dead_server":
        episode.world.get_snapshot.side_effect = RuntimeError("server unavailable")
    elif outcome in ("not_applied", "late_callback", "stale_snapshot", "drain_advanced", "drain_future_callback"):
        snapshot.frame = prev
    elif outcome == "skipped_frame":
        snapshot.frame = prev + 2
    elif outcome == "noninteger_frame":
        snapshot.frame = float(prev + 1)
    elif outcome == "bad_delta":
        snapshot.timestamp.delta_seconds *= 2
    elif outcome == "missing_actor":
        snapshot.find = lambda actor_id: None

    decision = passed["run"]["decisions"][1]
    offer, final = _drive_pair_v44(decision, run)
    feedback = deepcopy(final)
    if outcome == "feedback_error":
        feedback = RuntimeError("feedback failed")
    elif outcome == "feedback_mismatch":
        feedback = dict(final, u_applied=dict(final["u_applied"], steer=.1))
    elif outcome == "feedback_not_mapping":
        feedback = None
    elif outcome == "feedback_missing_selected":
        del feedback["u_selected"]
    elif outcome == "feedback_wrong_selected":
        feedback["u_selected"]["steer"] = .1
    elif outcome == "feedback_missing_trace":
        del feedback["trace_digest"]
    elif outcome == "feedback_wrong_trace":
        feedback["trace_digest"] = "wrong"
    elif outcome == "feedback_partial_applied":
        del feedback["u_applied"]["gear"]
    episode.worker = Mock()
    episode.worker.request.side_effect = [offer, feedback]
    timeout = RuntimeError("time-out of 180000ms while waiting for the simulator")
    if outcome == "not_applied":
        timeout = RuntimeError("CARLA RPC timeout")
    elif applied:
        timeout = TimeoutError("CARLA RPC timed out")
    if timeout_at == "snapshot":
        episode.world.tick.return_value = prev + 1
        episode.world.get_snapshot.side_effect = [timeout, snapshot, snapshot]
    else:
        rpc = episode.client.apply_batch_sync if timeout_at == "batch" else episode.world.tick
        rpc.side_effect = timeout
    calls = Mock()
    calls.attach_mock(episode.client.set_timeout, "set_timeout")
    calls.attach_mock(episode.world.get_snapshot, "snapshot")
    ledger = matrix._AttemptLedgerV44()
    ledger.start(row)
    with (tmp_path / "checkpoints.jsonl").open("wb") as stream:
        writer = matrix._CheckpointWriterV44(stream, run)
        writer.attach(episode)
        writer.confirm(1)
        for log in logs:
            log.drain.reset_mock()
        if applied or outcome in ("late_callback", "drain_future_callback"):
            # The callback either belongs to the recovered tick or predates a sealed watermark.
            def deliver():
                episode.log.drain.side_effect = None
                episode.log(_contact_event(prev - 1 if outcome == "late_callback" else prev + 1, 1, 2, 125.))
            episode.log.drain.side_effect = deliver
        elif outcome in ("drain_advanced", "drain_advanced_again", "post_snapshot_error", "noninteger_post_frame"):
            def change_world():
                episode.log.drain.side_effect = None
                if outcome == "post_snapshot_error":
                    episode.world.get_snapshot.side_effect = RuntimeError("post-drain snapshot failed")
                else:
                    frame = float(snapshot.frame) if outcome == "noninteger_post_frame" else snapshot.frame + 1
                    episode.world.get_snapshot.return_value = SimpleNamespace(frame=frame)
            episode.log.drain.side_effect = change_world
        elif outcome == "drain_error":
            episode.log.drain.side_effect = [RuntimeError("collision drain failed"), None, None]
        with pytest.raises(type(timeout)) as raised:
            episode.drive(decision["observation"])
        assert raised.value is timeout
        assert episode.client.apply_batch_sync.call_count == 1
        assert episode.client.apply_batch_sync.call_args.args[1] is False
        assert episode.world.tick.call_count == int(timeout_at != "batch")
        assert episode._rpc_stage == timeout_at
        post_read = confirmed or outcome in ("drain_advanced", "drain_advanced_again", "drain_future_callback",
                                              "post_snapshot_error", "noninteger_post_frame")
        assert calls.mock_calls == ([call.snapshot()] * int(timeout_at == "snapshot") + [call.set_timeout(15.)]
                                    + [call.snapshot()] * (1 + int(post_read))
                                    + [call.set_timeout(matrix.fixtures.rpc_timeout_s(180.))])
        if outcome.startswith("feedback_"):
            assert len(run["decisions"]) == 1
        assert episode.applied_rpc_pending is (not confirmed)
        if confirmed:
            assert "unobserved_final_rpc_effect" not in run
            assert run["server_confirmed_rpc_timeouts"] == [
                dict(prev_frame=prev, observed_frame=snapshot.frame,
                     effect="applied_and_observed" if applied else "not_applied")]
            assert episode.frame == snapshot.frame and all(log.drain.called for log in logs)
            assert not episode.worker_request_pending
            assert episode.worker.request.call_count == 1 + int(applied)
            # The timed-out RPC is over. The separate cleanup tick advances once.
            episode.world.get_snapshot.side_effect = episode.world.tick.side_effect = None
            episode.world.tick.return_value = snapshot.frame + 1
        else:
            assert run["unobserved_final_rpc_effect"] and not run.get("server_confirmed_rpc_timeouts")
        episode.close()
        assert episode.world.tick.call_count == int(timeout_at != "batch") + int(confirmed)
        retryable = confirmed and outcome != "late_callback"
        assert matrix._failed_attempt_v44(row, raised.value, episode, writer, ledger=ledger) is retryable
        chain = writer.finish(row)
        ledger.record(row, chain, writer=writer)
    assert row["status"] == "FAIL" and row["unobserved_final_rpc_effect"] is (not retryable)
    if not retryable:
        assert row["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT"
        return
    assert row["attempt_class"] == ("INFRA_TIMEOUT_CONTACT_BEARING" if applied else "INFRA_TIMEOUT_ZERO_CONTACT")
    assert len(run["decisions"]) == row["checkpoint"]["last_confirmed_frame"] == 1 + int(applied)
    assert len(run["snapshots"]) == len(run["decisions"]) + 1
    if applied:
        assert episode.worker.request.call_args.args == (dict(cmd="feedback", applied=final["u_applied"]),)
        recovered = run["decisions"][-1]
        assert recovered["policy_ns"] >= 0
        prefix = canonical_digest([None, run["decisions"][0]["receipt"]["trace_digest"]])
        assert recovered == dict(decision, policy_ns=recovered["policy_ns"], worker_prefix_digest=prefix)
        assert row["checkpoint"]["observed_contacts"] == [[2, "ego", "ego", "lead", [125., 0., 0.]]]
        assert any(cp.get("pending_contacts") == row["checkpoint"]["observed_contacts"] for cp in chain)
    ledger.verify_recovery(passed)
    # Recovery includes the entire last confirmed actor sample and its callback.
    state = passed["run"]["snapshots"][1 + int(applied)]["actors"][-1]
    with patch.dict(state, vz=.000001), pytest.raises(ValueError, match="prefix"):
        ledger.verify_recovery(passed)
    if applied:
        with patch.dict(passed["run"], collisions=[]), pytest.raises(ValueError, match="prefix"):
            ledger.verify_recovery(passed)


@pytest.mark.parametrize("fault", [
    "stop_tick", "noninteger_pre", "snapshot_error", "future_scene_hit",
    "double_tick", "stalled_tick", "missing_tick", "tick_error", "destroy_error",
])
def test_r22_p0_01_confirmed_timeout_must_survive_cleanup(fault):
    row, episode = _row(B, ticks=1), _fake_episode()
    episode.run = run = row["run"]
    episode.frame = run["snapshots"][-1]["frame"]
    episode.sensor = Mock()
    lead = episode.scene_logs["lead"] = matrix.fixtures.CollisionLog("lead")
    episode.log.drain = lead.drain = Mock()
    world = episode.world
    snapshot = world.get_snapshot.return_value = SimpleNamespace(frame=1001)
    episode._confirm_timeout_frame_v44(1001, None, None, 0, rpc_stage="tick")
    assert run["server_confirmed_rpc_timeouts"][-1]["effect"] == "not_applied"
    assert not episode.applied_rpc_pending

    world.tick.return_value = 1002
    if fault == "stop_tick":
        episode.sensor.stop.side_effect = lambda: setattr(snapshot, "frame", 1002)
        world.tick.return_value = 1003
    elif fault == "noninteger_pre":
        snapshot.frame = 1001.
    elif fault == "snapshot_error":
        world.get_snapshot.side_effect = RuntimeError("snapshot unavailable")
    elif fault == "future_scene_hit":
        episode.sensor.destroy.side_effect = lambda: lead(_contact_event(1002, 2, 4, 1.))
    elif fault == "double_tick":
        world.tick.return_value = 1003
    elif fault == "stalled_tick":
        world.tick.return_value = 1001
    elif fault == "missing_tick":
        del world.tick
    elif fault == "tick_error":
        world.tick.side_effect = RuntimeError("tick failed")
    elif fault == "destroy_error":
        episode.sensor.destroy.side_effect = RuntimeError("destroy failed")
    error = {"tick_error": RuntimeError, "destroy_error": AssertionError}.get(fault)
    with pytest.raises(error) if error else nullcontext():
        episode.close(tick_world=True)
    assert run["unobserved_final_rpc_effect"] is episode.applied_rpc_pending is True
    timeout = RuntimeError("CARLA RPC timeout")
    assert not matrix._failed_attempt_v44(row, timeout, episode, SimpleNamespace(failed=False))
    assert row["attempt_class"] == "UNOBSERVED_FINAL_RPC_EFFECT" and row["unobserved_final_rpc_effect"]
    relabeled = dict(row, attempt_class="INFRA_TIMEOUT_ZERO_CONTACT", infra_failure_class="CARLA_RPC_TIMEOUT")
    with pytest.raises(ValueError, match="UNOBSERVED_FINAL_RPC_EFFECT"):
        matrix._validate_infra_failure_v44(relabeled)


@pytest.mark.parametrize("failure", ["finish", "row", "partial_row"])
def test_r13_callback_during_failed_write_revokes_pass(tmp_path, failure):
    row, episode = _row(B, ticks=2), _fake_episode()
    episode.run = run = row["run"]
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    for log in (episode.log, *episode.scene_logs.values()):
        log.drain = Mock()
    path, ledger = tmp_path / "late.jsonl", matrix._AttemptLedgerV44()
    with (matrix._attempt_manifest_path_v4(path).open("wb") as manifest,
          matrix._checkpoint_path_v44(path).open("wb") as checkpoints, path.open("wb") as stream):
        entry = SimpleNamespace(out_jsonl=path, attempt_ledger=ledger, attempt_stream=manifest, telemetry_dir=None)
        matrix._append_durable_v44(manifest, ledger.start(row))
        writer = matrix._CheckpointWriterV44(checkpoints, run)
        writer.attach(episode)
        writer.confirm(2)
        episode.close()
        append = matrix._append_jsonl_row

        def write(target, data, compressed):
            if target is stream and failure == "partial_row":
                target.write(b"{")
            else:
                append(target, data, compressed)
            if data.get("status") == "PASS" and target is (manifest if failure == "finish" else stream):
                episode.log(_contact_event(1002, 1, 2, 125.))
                raise OSError("flush failed")

        with patch.object(matrix, "_append_jsonl_row", write), pytest.raises(OSError, match="flush failed"):
            matrix._publish_attempt_v4(entry, stream, row, None, writer=writer)
    start, passed, failed = matrix.iter_jsonl(matrix._attempt_manifest_path_v4(path))
    assert start["attempt_uid"] == passed["attempt_uid"] == failed["attempt_uid"]
    assert passed["status"] == "PASS" and failed["status"] == "FAIL"
    assert failed["unobserved_final_rpc_effect"] is run["unobserved_final_rpc_effect"] is True
    with pytest.raises(ValueError, match="MISSING_OR_ORPHAN_ATTEMPT"):
        matrix.read_attempt_manifest_v4(path)


def test_r13_discard_requires_canonical_empty_contact_profile():
    row = _row(B, ticks=2)
    profile = extract_contact_profile(row["run"]).to_dict()
    timeline = row["run"]["timeline"]
    timeline["contact_profile"] = profile
    matrix._require_zero_contact_v44(row)
    for changes in (dict(followup_ticks=1), dict(raw_events_digest="0" * 64),
                    dict(window_roles=[[100, ["lead"]], *profile["window_roles"][1:]])):
        timeline["contact_profile"] = dict(profile, **changes)
        with pytest.raises(ValueError, match="zero-contact"):
            matrix._require_zero_contact_v44(row)


def test_r13_earlier_probe_callback_during_repeat_invalidates_calibration(tmp_path):
    args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort=COHORT, out_jsonl=tmp_path / "b0.jsonl",
                           v4_protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)))
    inputs = (None, None, None, args, dict(root_id=0, town="Town12"), "N", "exogenous", {}, "digest", {"arm": B}, {})
    episodes, append = [], matrix._append_durable_v44

    def open_probe(api, client, world, options, root, run, **kwargs):
        probe = SimpleNamespace(frame=1, run=run, callback_drain_complete=True, log=matrix.fixtures.CollisionLog("ego"))
        probe.log.freeze()
        episodes.append(probe)
        return nullcontext(probe)

    def write(stream, record):
        append(stream, record)
        if record["phase"] == "FINISH" and len(episodes) == 2:
            episodes[0].log(_contact_event(1, 1, 4, 125.))

    with (patch.object(matrix, "_episode", side_effect=open_probe), patch.object(matrix, "_setup"),
          patch.object(matrix, "_corridor_observation", return_value=(dict(x=0.), set())),
          patch.object(matrix, "_append_durable_v44", write),
          pytest.raises(RuntimeError, match="drain")):
        matrix._canonical_largemap_t0(*inputs)
    _, first, _, repeated, invalid = matrix.iter_jsonl(matrix._calibration_path_v44(args.out_jsonl))
    assert first["observation"] == repeated["observation"] and invalid["phase"] == "INVALIDATE"
    assert invalid["calibration_uid"] == first["calibration_uid"] and invalid["invalidated_digest"] == first["sha256"]
    assert invalid["unobserved_final_rpc_effect"] is episodes[0].run["unobserved_final_rpc_effect"] is True
    with pytest.raises(ValueError, match="calibration"):
        matrix._canonical_largemap_t0(*inputs)
    with pytest.raises(ValueError, match="calibration"):
        matrix._calibration_history_v44(args.out_jsonl, args.v4_protocol_pins)
    for tail in (dict(phase="INVALIDATE"), dict(status="FAILED"), dict(unobserved_final_rpc_effect=True)):
        with pytest.raises(ValueError, match="calibration"):
            matrix._calibrated_t0_v44([first, repeated, dict(first, **tail)])


@pytest.mark.parametrize("end,applied", [(0, False), (2, False), (2, True)])
def test_r13_timeout_confirmation_matches_terminal_exposure_in_raw_and_inventory(end, applied):
    passed = _timeout_worker_row_v44(B)
    failed = (_tierl_discard(passed, None, kind="infra", tick=end) if end else
              _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))[0])
    final = 1000 + end
    event = dict(prev_frame=final - applied, observed_frame=final,
                 effect="applied_and_observed" if applied else "not_applied")
    failed["run"]["server_confirmed_rpc_timeouts"] = [event]
    rows, cells = [failed, passed], {(1, "E", B)}
    manifest = _attempts(rows)

    def reconcile(records):
        return screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, protocol_version=VERSION)

    _, inventory, _ = reconcile(manifest)
    item = next(i for i in inventory if i["status"] != "PASS")
    assert item["server_confirmed_rpc_timeouts"] == item["finish"]["server_confirmed_rpc_timeouts"] == [event]
    bad = [None, dict(event, effect="unknown"), dict(event, prev_frame=float(event["prev_frame"])),
           dict(event, observed_frame=float(final)), dict(event, prev_frame=final - (not applied)),
           dict(event, prev_frame=event["prev_frame"] + 1, observed_frame=final + 1)]
    if not end:
        bad.append(dict(event, prev_frame=final - 1, effect="applied_and_observed"))
    for entry in bad:
        with patch.dict(failed["run"], server_confirmed_rpc_timeouts=[entry]), patch.dict(manifest[1]):
            _reseal_attempt(manifest[1], row_digest=matrix.make_packet_digest(failed),
                            server_confirmed_rpc_timeouts=[entry])
            with pytest.raises(screen.InvalidAttemptHistoryV4, match="RPC timeout"):
                reconcile(manifest)
        with patch.dict(item, server_confirmed_rpc_timeouts=[entry]), patch.dict(item["finish"]):
            _reseal_attempt(item["finish"], server_confirmed_rpc_timeouts=[entry])
            with pytest.raises(ValueError, match="RPC timeout"):
                screen.validate_attempt_inventory_v44(inventory, cells)
    del item["server_confirmed_rpc_timeouts"]
    with pytest.raises(ValueError, match="RPC timeout"):
        screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("retry", [False, True])
def test_r13_previous_finish_cannot_follow_next_start_in_raw_or_inventory(retry):
    passed = _row(B, ticks=3)
    previous = _tierl_discard(passed, None, kind="infra") if retry else _row(M, ticks=3)
    rows = [previous, passed]
    cells = {(1, "E", row["arm"]) for row in rows}
    records = _attempts(rows)
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=records, protocol_version=VERSION)
    stamp = "2099-01-01T00:00:00Z"
    _reseal_attempt(records[1], timestamp_utc=stamp)
    with pytest.raises(ValueError, match="timestamps"):
        list(matrix._manifest_pairs_v44(records))
    item = next(i for i in inventory if i["attempt_uid"] == previous["attempt_uid"])
    _reseal_attempt(item["finish"], timestamp_utc=stamp)
    with pytest.raises(ValueError, match="timestamps"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r13_pass_only_shards_bind_first_uid_position_and_directory():
    rows = [_row(n, regime=regime, ticks=2) for regime in ("E", "N") for n in (B, M)]
    cells = {(1, row["regime"], row["arm"]) for row in rows}
    shards = [_attempts(rows[:2]), _attempts(rows[2:])]
    for shard in shards:
        for event in shard:
            _reseal_attempt(event, timestamp_utc="2026-01-01T00:00:00Z")
    _, inventory, _ = screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=shards, protocol_version=VERSION)
    left, right = [item for item in inventory if item["arm"] == M]
    with (patch.dict(left, manifest_first_uid=right["manifest_first_uid"]),
          patch.dict(right, manifest_first_uid=left["finish"]["manifest_first_uid"]),
          pytest.raises(ValueError, match="producer")):
        screen.validate_attempt_inventory_v44(inventory, cells)
    for change in (dict(total_attempts_recorded=1), dict(total_attempts_recorded=3), dict(telemetry_dir="other")):
        with patch.dict(left["start"]), patch.dict(left["finish"]):
            for record in (left["start"], left["finish"]):
                _reseal_attempt(record, **change)
            with pytest.raises(ValueError, match="producer"):
                screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("end", [2, 3])
def test_r13_one_recovered_physical_checkpoint_per_pass_frame(end):
    passed = _row(B, ticks=3)
    rows = [_tierl_discard(passed, None, kind="infra", tick=end, uid=f"fail-{i}") for i in range(2)]
    rows.append(passed)
    cells = {(1, "E", B)}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=_attempts(rows), protocol_version=VERSION)
    success = next(i for i in inventory if i["status"] == "PASS")
    # Keep every failed checkpoint consistent with its named recovery.
    for failure in (i for i in inventory if i["status"] == "FAIL"):
        for cp in (failure["checkpoint"], success["recovered_prefixes"][failure["attempt_uid"]]):
            _reseal_attempt(cp, actor_states_digest="f"*64)
        _reseal_attempt(failure["finish"], checkpoint_digest=failure["checkpoint"]["sha256"])
        if end < 3:
            break
    with pytest.raises(ValueError, match="same frame"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r15_p0_10_full_numerical_prefix_requires_equal_observations():
    left, right = (_row(name, [(115, 2)]) for name in (M, V))
    _r9_feedback(right, obs=116, policy=None)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    arms = _edge_arms_v44(edge, left, right)
    assert edge.prefix_end_applied_frame == 116 and v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    for row, arm in zip((left, right), arms):
        screen._physical_trace_v44(row).bind_non_gear_prefixes(arm, 157, None, numerical_end=157)
    moved = dict(edge.to_dict(), prefix_end_applied_frame=157)
    with pytest.raises(ValueError, match="numerical divergence"):
        v4._replay_edge(historical._redigest(moved), *arms, v44=True)


def test_r15_p0_11_sparse_prefix_transitivity_and_applied_implications():
    # No common long key between the endpoints. The parent links their
    # applied and observation prefixes without retaining a proof at 119.
    arms = {}
    for name, late, ticks in ((B, 131, (119, 129)), (P, 132, (128, 129)), ("V4.2", 133, (119, 128))):
        row = _row(name, changes=(late,))
        _r9_feedback(row, obs=late, policy=None)
        trace = screen._physical_trace_v44(row)
        arm = arms[name] = _arm(row, trace)
        for tick in ticks:
            trace.bind_non_gear_prefixes(arm, 157, tick)
    del arms[P]["compact_non_gear_prefixes"], arms[P]["compact_non_gear_ticks"]
    v4._verify_shared_commitments_v44(arms, {})
    for field in ("compact_applied_prefixes", "compact_observation_prefixes",
                  "compact_non_gear_prefixes", "compact_non_gear_ticks"):
        with patch.dict(arms[B][field], {"119": "f"*64}), pytest.raises(ValueError, match=field):
            v4._verify_shared_commitments_v44(arms, {})


def test_r15_p0_12_comparator_physical_commitments_imply_commands(identity_certificate_v44):
    cell = deepcopy(identity_certificate_v44[0][E])
    arms = cell["arms"]
    for field in ("physical_evidence_digest", "actor_states_digest", "applied_commands_digest"):
        with patch.dict(arms[B5], {field: arms[B][field]}), pytest.raises(ValueError):
            v4.evaluate_episode_joint_containment_v44(E, cell)


@pytest.mark.parametrize("field", ["actor_states_digest", "applied_commands_digest", "reference"])
def test_r15_p0_15_equal_pass_tapes_bind_other_recoveries_and_references(field):
    ref, trial = (_retry_row_v44(n, ticks=5) for n in (B, B5))
    failure = _tierl_discard(ref, None, kind="infra", uid="failed")
    interrupted = _tierl_discard(trial, ref if field == "reference" else None,
                                 kind="physx" if field == "reference" else "infra")
    rows, cells = [failure, ref, interrupted, trial], {(1, "E", B), (1, "E", B5)}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=_attempts(rows), protocol_version=VERSION)
    items = {i["attempt_uid"]: i for i in inventory}
    # Keep the first PASS internally consistent with its own failed attempt.
    key = "applied_commands_digest" if field == "reference" else field
    for checkpoint in (items["failed"]["checkpoint"], items[ref["attempt_uid"]]["recovered_prefixes"]["failed"]):
        _reseal_attempt(checkpoint, **{key: "f"*64})
    _reseal_attempt(items["failed"]["finish"], checkpoint_digest=items["failed"]["checkpoint"]["sha256"])
    with pytest.raises(ValueError, match="same frame"):
        screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("fault", ["guard", "extra_guard", "emergency", "missing_emergency", "feedback_only"])
def test_r19_p0_02_live_and_resumed_worker_guard_and_emergency(tmp_path, fault):
    episode, row, _ = _r13_worker_episode(B, 1)
    worker = episode.worker.request.side_effect

    def alter(reply):
        if fault == "guard":
            reply.update(command_guard_state=reply["guard_state"], guard_state="ACTIVE")
        elif fault == "extra_guard":
            reply["command_guard_state"] = reply["guard_state"]
        elif fault == "missing_emergency":
            del reply["emergency_active"]
        else:
            reply["emergency_active"] = True
        return reply

    def corrupt(message):
        reply = worker(message)
        return alter(reply) if fault != "feedback_only" or message["cmd"] == "feedback" else reply

    episode.worker.request.side_effect = corrupt
    with pytest.raises((ValueError, AssertionError), match="command guard|worker offer"):
        episode.drive(_wire_step_v44(0))
    assert episode.client.apply_batch_sync.call_count == int(fault == "feedback_only")
    assert not row["run"]["decisions"]

    passed = _sealed_worker_row_v44(B, ticks=1)
    run = passed["run"]
    alter(run["decisions"][0]["receipt"])
    with pytest.raises(ValueError, match="command guard|worker offer"):
        _r15_resume_one(tmp_path / "resume.jsonl", passed)
    if fault == "missing_emergency":
        for version in (promotion.OVERLAY_PROTOCOL_V4_2_VERSION, historical.V43):
            assert matrix._trace(run["decisions"], B, settings_digest=run["settings_digest"], protocol_version=version)


def test_r19_p0_02_feedback_replay_binds_decision_fields_even_with_unchanged_hashes():
    episode, _, _ = _r13_worker_episode(B, 1)
    step = _wire_step_v44(0)
    final = episode.drive(step)
    expected = dict(final)
    for key in ("arbitration_reason", "guard_state", "u_base", "u_proposed", "u_selected", "u_applied",
                "decision_state_digest", "front_history_digest", "command_guard_state", "emergency_active"):
        history = matrix.fixtures._WorkerHistoryV44(B, episode.run["settings_digest"], replay=lambda _: expected)
        # False and 0 must stay distinct on the wire, as must absent and null.
        altered = dict(final, **{key: 0 if key == "emergency_active" else None})
        with pytest.raises(ValueError, match="worker feedback disagrees"):
            history.feedback(step, altered)


@pytest.mark.parametrize("reason", ["unsupported_leaf", "locus_latched"])
def test_r19_p0_02_tree_denial_retains_both_guard_states(reason):
    denied = dict(arm=screen.TREE, route_status="UNSUPPORTED_LEAF_PASS", raw_route_status="REQUEST",
                  raw_mask=1, mask=0, guard_state="INSUFFICIENT_SUPPORT", command_guard_state="OUT",
                  trigger_activate=False, trigger_status="PASS", trigger_reason=reason, phase="BASE",
                  selected_contract_id=None)
    assert matrix._unsupported_request(denied) and matrix.fixtures._command_guard(denied) == "OUT"
    with pytest.raises(ValueError, match="unsupported leaf"):
        matrix.fixtures._command_guard(dict(denied, trigger_activate=True))
    with pytest.raises(ValueError, match="command guard"):
        matrix.fixtures._command_guard(dict(denied, arm=B))


def _r13_worker_episode(name, ticks=3, *, root_id=1):
    from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer

    pins = promotion.OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]
    config = dict(pins["settings"][name])
    tree = config["arm"] == screen.TREE
    if tree:
        folder = DOCS / "frozen_v4_3_artifacts"
        for key in ("tree_sha256", "tree_file_sha256", "leaf_support_sha256"):
            del config[key]
        config.update(tree_json_path=str(folder / "empty_v3_T1_tree.json"),
                      leaf_support_path=str(folder / "empty_v3_T1_support.json"))
    server = matrix._tree_worker() if tree else matrix._b0_worker_v44() if name == B else UnifiedPolicyWorkerServer()
    reset = dict(cmd="reset", config=config, episode_id="r13", mode="contingency")
    episode, row = _fake_episode(), _row(name, ticks=ticks, root_id=root_id)
    run = episode.run = row["run"]
    run.update(server.handle(reset), config=config, decisions=[])
    assert run["settings_digest"] == pins["settings_digest"][name]
    frames = run["snapshots"]
    run["snapshots"] = frames[:1]
    episode.frame = frames[0]["frame"]
    episode.world.tick.side_effect = [f["frame"] for f in frames[1:]]
    episode.world.get_snapshot.side_effect = [_r8_server_snapshot(episode, f) for f in frames[1:]]
    episode.worker = Mock()
    episode.worker.request.side_effect = server.handle

    def control(**selected):
        episode.ego.get_control.return_value = SimpleNamespace(**dict(selected, gear=1))
        return selected

    episode.api.VehicleControl.side_effect = control
    return episode, row, reset


def _timeout_worker_row_v44(name, ticks=3, *, root_id=1, step_at=_wire_step_v44):
    # A confirmed drive RPC requires a genuine reset, including at tick zero.
    episode, row, _ = _r13_worker_episode(name, ticks, root_id=root_id)
    for tick in range(ticks):
        episode.drive(step_at(tick))
    return row


def _worker_plan_v44(name):
    return dict(settings=promotion.OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]["settings"][name],
                native_backend=matrix._worker_native_backend_seal())


def _r20_lose_lead(row):
    run = row["run"]
    last = run["snapshots"][-1]
    lead = run["actors"]["lead"]
    last["actors"] = [s for s in last["actors"] if s["actor_id"] != lead]
    run["missing_actor_ids"] = last["missing_actor_ids"] = [lead]
    row["safe"] = False
    row["metrics"].update(completed=False, geometric_completed=False)
    _finalize(row)


def _sealed_worker_row_v44(name, ticks, *, step_at=_wire_step_v44):
    row = _timeout_worker_row_v44(name, ticks, step_at=step_at)
    row["run"]["timeline"]["ego_brake_frame"] = matrix._first_applied_brake_frame(row["run"])
    # A short PASS needs a real stopping event before it can be resumed.
    if ticks < matrix._history_ticks(row["run"]["prehistory_s"]) + 87:
        run = row["run"]
        run["collisions"] = [dict(frame=run["snapshots"][-1]["frame"], actor_id=1,
                                  other_actor_id=run["actors"]["lead"], normal_impulse=[125., 0., 0.])]
        _r20_lose_lead(row)
    row["run"]["include_lane_geometry"] = True
    row["seal"] = _worker_plan_v44(name)
    return row


def _register_b0_pass_v44(row):
    run, root = row["run"], row["root"]
    run["source_manifest_digest"] = root["source_manifest_digest"] = "a"*64
    run["seed"] = matrix.fixtures.SEED + root["root_id"]
    seal = row["seal"] = matrix.policy_seal(B, run["config"])
    reg = dict(protocol_version=VERSION, follower_cohort=COHORT, executable_commit=seal["code_commit"],
               native_backend_seal=seal["native_backend"], active_seals={B: matrix._recorded_seal(B, run, seal).digest()})
    _attempts([row])
    return reg


@pytest.mark.parametrize("field", ["worker_reply", "brake_frame"])
def test_r22_p0_02_p0_04_frozen_pass_rejects_inconsistent_feedback_and_onset(tmp_path, field):
    row = _sealed_worker_row_v44(B, 157)
    run, root = row["run"], row["root"]
    reg = _register_b0_pass_v44(row)
    _, arm, _ = v4._arm_evidence(matrix, reg, B, row, root, "E")
    assert arm["ego_brake_frame"] is None
    if field == "worker_reply":
        run["decisions"][0]["receipt"]["ok"] = False
        reason = "unsuccessful worker reply"
    else:
        run["timeline"]["ego_brake_frame"] = 1000
        reason = "ego brake frame"
        with pytest.raises(ValueError, match=reason):
            matrix._verify_resumed_pass_v44(row)
    with pytest.raises(ValueError, match=reason):
        v4._arm_evidence(matrix, reg, B, row, root, "E")
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=reason):
        screen.reconcile_attempt_history_v4([row], {(1, "E", B)}, attempt_manifest=_attempts([row]),
                                            protocol_version=VERSION)
    with pytest.raises(ValueError, match=reason):
        _r15_resume_one(tmp_path / "resume.jsonl", row)


def test_r22_p0_02_worker_success_must_be_explicit_only_for_v44():
    row = _sealed_worker_row_v44(B, 2)
    run = row["run"]
    reply = run["decisions"][1]["receipt"]
    assert reply.pop("ok") is True
    for version in (historical.V43, promotion.OVERLAY_PROTOCOL_V4_2_VERSION):
        assert len(matrix._trace(run["decisions"], B, settings_digest=run["settings_digest"],
                                 protocol_version=version)) == 2
    for changes in ({}, {"ok": 1}):
        reply.update(changes)
        with pytest.raises(ValueError, match="unsuccessful worker reply"):
            matrix._verify_attempt_worker_v44(row, B)
        with pytest.raises(ValueError, match="unsuccessful worker reply"):
            matrix._trace(run["decisions"], B, settings_digest=run["settings_digest"], protocol_version=VERSION)


def test_r22_p0_03_pre_contact_departure_cannot_be_moved_past_contact():
    row = _row(V, [(115, 2)], departure=90)
    run = row["run"]
    profile = extract_contact_profile(run)
    before = matrix._terminal_evidence_v44(row, profile)
    assert (before["contact_legality_class"], before["first_illegal_applied_frame"]) == ("PRE_CONTACT_ILLEGAL", 90)
    for snapshot in run["snapshots"][90:130]:
        snapshot["actors"][0]["y"] = 0.
    _finalize(row)
    assert row["metrics"]["contact_legality_class"] == "POST_CONTACT_ONLY"
    assert row["metrics"]["first_illegal_applied_frame"] == 130
    with pytest.raises(ValueError, match="observed lane geometry.*1090"):
        matrix._terminal_evidence_v44(row, profile)


def test_r22_p0_03_lane_width_boundaries_and_lateral_precision():
    row = _row(B)
    profile = extract_contact_profile(row["run"])
    ego = row["run"]["decisions"][0]["observation"]["ego"]
    with patch.dict(ego, lateral_offset_m=2**-40):  # Exact after adding the 1 m half-width.
        matrix._terminal_evidence_v44(row, profile)
    for field in ("lateral_offset_m", "relative_heading_rad", "lane_width_m", "left_boundary_m",
                  "right_boundary_m", "ego_box_offset_x_m", "ego_box_offset_y_m", "ego_half_length_m",
                  "ego_half_width_m"):
        with patch.dict(ego, {field: ego[field] + 2e-12}), pytest.raises(ValueError, match="lane .*1000"):
            matrix._terminal_evidence_v44(row, profile)


@pytest.mark.parametrize("observed,shifted,reason", [
    (.8500009775, .8499990105, "lane geometry"),
    (.85 + 4e-13, .85, "lane footprint"),  # Within tolerance, but on opposite sides of the boundary.
])
def test_r23_p0_a_snapshot_cannot_erase_a_pre_contact_departure(observed, shifted, reason):
    row = _row(V, [(115, 2)], departure=130)
    _move_ego_v44(row, 90, y=observed)
    _finalize(row)
    before = _arm(row)
    assert before["contact_legality_class"] == "PRE_CONTACT_ILLEGAL"
    assert v4._legality_decision_v44(before, "E")["binding_failure"]
    row["run"]["snapshots"][90]["actors"][0]["y"] = shifted
    _finalize(row)
    assert row["metrics"]["contact_legality_class"] == "POST_CONTACT_ONLY"
    with pytest.raises(ValueError, match=reason + ".*1090"):
        matrix._terminal_evidence_v44(row, before["contact_profile"])


def test_r23_p0_a_post_contact_excess_and_oriented_extent_are_bound_to_ipc():
    row = _row(V, [(115, 2)], departure=130)
    run = row["run"]
    before = _arm(row)
    profile = before["contact_profile"]
    ego = run["decisions"][135]["observation"]["ego"]
    with patch.dict(ego, ego_box_yaw_rad=2e-7), pytest.raises(ValueError, match="lane footprint.*1135"):
        matrix._terminal_evidence_v44(row, profile)
    run["snapshots"][135]["actors"][0]["y"] = 1.0000020265579224
    _finalize(row)
    shifted = dict(before, **row["metrics"])
    assert v4._legality_decision_v44(shifted, "E", emergency=before, first_applied_diff_vs_emg=129)[
        "candidate_post_contact_departure_veto"]
    with pytest.raises(ValueError, match="lane geometry.*1135"):
        matrix._terminal_evidence_v44(row, profile)


def test_r23_p0_b_route_binds_corridor_exit_and_burden_during_contact_extension():
    row = _row(V, [(115, 2)], ticks=155)
    run, metrics = row["run"], row["metrics"]
    profile = extract_contact_profile(run)
    for i in range(156):
        _move_ego_v44(row, i, x=77.1 * i / 148)
    metrics.update(completed=False, geometric_completed=False, progress_m=77.1)
    _finalize(row)
    _latch_earlier_task(row, 148)
    assert matrix._terminal_evidence_v44(row, profile)["task_burden_ticks"] == 148

    # Moving the stop to the next sample leaves all six waypoints in the window.
    run["snapshots"][148]["actors"][0]["x"] = 76.9
    metrics["progress_m"] = run["snapshots"][149]["actors"][0]["x"]
    _finalize(row)
    _latch_earlier_task(row, 149)
    with pytest.raises(ValueError, match="route waypoint.*1148"):
        matrix._terminal_evidence_v44(row, profile)
    _move_ego_v44(row, 148, x=76.9)
    assert matrix._terminal_evidence_v44(row, profile)["task_burden_ticks"] == 149


def test_r23_p0_b_route_requires_ordered_finite_pairs_on_launch_and_last_decision():
    row = _row(B)
    run = row["run"]
    profile = extract_contact_profile(run)
    assert run["decisions"][0]["observation"]["route_waypoints_local"] == [[x, 0.] for x in range(5, 31, 5)]
    for tick in (0, 156):
        obs = run["decisions"][tick]["observation"]
        route = obs["route_waypoints_local"]
        x, y = route[0]
        for bad in (route[:-1], route[::-1], [[x], *route[1:]], [[x, False], *route[1:]],
                    [[x, float("nan")], *route[1:]], [[x, y + 2e-9], *route[1:]]):
            with patch.dict(obs, route_waypoints_local=bad), pytest.raises(ValueError, match="observed route"):
                matrix._terminal_evidence_v44(row, profile)


@pytest.mark.parametrize("regime", ["E", "E_R", "N", "R", "T"])
def test_r22_p0_04_brake_clock_includes_post_contact_extension(regime):
    row = _row(V, [(155, 2)], ticks=195, changes=(170,), regime=regime)
    run, metrics = row["run"], row["metrics"]
    for key in ("u_selected", "u_applied"):
        run["decisions"][0]["receipt"][key]["brake"] = .01
    _finalize(row)
    _latch_earlier_task(row, 157)
    profile = extract_contact_profile(run)
    metrics["ego_brake_frame"] = 1170
    matrix._terminal_evidence_v44(row, profile)
    for source in (run["timeline"], metrics):
        with patch.dict(source, ego_brake_frame=None), pytest.raises(ValueError, match="ego brake frame"):
            matrix._terminal_evidence_v44(row, profile)
    del run["timeline"]["ego_brake_frame"]
    with pytest.raises(ValueError, match="ego brake frame"):
        matrix._terminal_evidence_v44(row, profile)


@pytest.mark.parametrize("name", [B, M, B5, "V4.2", P, V])
def test_r13_f01_f03_frozen_worker_round_trip_and_reset_splice(name):
    episode, row, reset = _r13_worker_episode(name)
    run = row["run"]

    def replay(decisions):
        return matrix._trace(decisions, run["arm"], run["prior_sha256"], run["tree_sha256"],
                             settings_digest=run["settings_digest"])

    for tick in range(3):
        episode.drive(_wire_step_v44(tick, speed=13. + tick * .1))
    assert len(replay(run["decisions"])) == 3
    # A fresh worker offers a valid receipt for the same observation, with the wrong history.
    server = episode.worker.request.side_effect
    server(reset)
    step = _wire_step_v44(3)
    with pytest.raises(ValueError, match="controller memory|front history"):
        episode.drive(step)
    assert episode.worker_request_pending and episode.client.apply_batch_sync.call_count == 3
    server(reset)
    offer = server(step)
    final = server(dict(cmd="feedback", applied=offer["u_selected"]))
    splice = dict(observation=step, offered_trace=offer["trace_digest"], receipt=final)
    with pytest.raises(ValueError, match="controller memory|front history"):
        replay([*run["decisions"], splice])


@pytest.mark.parametrize("fault", ["mapping", "u_base", "u_proposed", "u_selected", "u_applied",
                                   "arm", "prior_sha256", "settings_digest"])
def test_r13_f01_f02_invalid_offer_never_reaches_timeout_or_fifo(fault):
    episode, row, _ = _r13_worker_episode(V)
    step = _wire_step_v44(0)
    offer = episode.worker.request.side_effect(step)
    if fault == "mapping":
        offer = []
    elif fault.startswith("u_"):
        del offer[fault]["gear"]
    else:
        offer[fault] = B if fault == "arm" else "0" * 64
    episode.worker.request.side_effect = [offer]
    episode.actuation_queue = matrix.deque(["unchanged"])
    episode.client.apply_batch_sync.side_effect = TimeoutError("CARLA RPC timeout")
    with pytest.raises((ValueError, AssertionError)) as error:
        episode.drive(step)
    assert list(episode.actuation_queue) == ["unchanged"]
    episode.client.apply_batch_sync.assert_not_called()
    episode.world.tick.assert_not_called()
    episode.world.get_snapshot.assert_not_called()
    assert not matrix._failed_attempt_v44(row, error.value, episode, SimpleNamespace(failed=False))
    assert row["attempt_class"] == "CONTROLLER_OR_MODEL_EXCEPTION"


def test_r13_f02_failed_attempt_cannot_relabel_tree_worker():
    episode, passed, _ = _r13_worker_episode(V)
    for tick in range(3):
        episode.drive(_wire_step_v44(tick))
    failed = _tierl_discard(passed, passed, kind="infra")
    rows = [(V, failed), (V, passed)]
    cells = {(1, "E", V)}
    screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_attempts([failed, passed]),
                                        protocol_version=VERSION)
    # The parent and candidate both report HEGEL_TREE, with distinct settings.
    failed["run"]["decisions"][0]["receipt"]["settings_digest"] = (
        promotion.OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]["settings_digest"][P])
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="settings_digest"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_attempts([failed, passed]),
                                            protocol_version=VERSION)


@pytest.mark.parametrize("ticks", (157, 158))
@pytest.mark.parametrize("field", ("feedback_state", "observation_digest", "controller_memory_digest", "front_history_digest"))
def test_r13_feedback_before_response_matches_raw_and_compact(ticks, field):
    left = _row(M, [(4, 2)])
    right = _row(V, [(4, 2)], changes=(8,), ticks=ticks)
    if ticks == 158:
        _move_ego_v44(right, 157, x=55.9)
    policy = screen.reconstruct_direct_edge_v44(left, right)
    assert policy.coupling.reason == "post_primary_policy_divergence"
    decision = right["run"]["decisions"][6]
    assert decision["observation"] == left["run"]["decisions"][6]["observation"]
    if field == "feedback_state":
        decision[field] = {"gear": 2}
    else:
        decision["receipt"][field] = "a" * 64
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.coupling.reason == "post_contact_numerical_divergence"
    assert edge.first_mismatch_tick == 6 and edge.strict_receipt["post_drift_applied_decision_tick"] == 8
    a, b = _edge_arms_v44(edge, left, right)
    assert a["compact_observation_prefixes"]["8"] != b["compact_observation_prefixes"]["8"]
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge
    with pytest.raises(ValueError, match="observation prefixes"):
        v4._replay_edge(policy.to_dict(), a, b, v44=True)


def test_r13_plain_and_extended_pid_seals_agree_until_applied_difference():
    left, right = _retry_row_v44(B), _retry_row_v44(V, changes=(8,))
    history = []
    for tick, (a, b) in enumerate(zip(left["run"]["decisions"], right["run"]["decisions"])):
        history.append((tick * 50_000_000, dict(visible_front_tracks=[], front_cues=[])))
        front, pid = canonical_digest(history[-41:]), canonical_digest(tick)
        a["receipt"].update(arm=B, front_history_digest=canonical_digest([]), controller_memory_digest=pid)
        memory = canonical_digest(dict(planner=pid, front_history_digest=front))
        b["receipt"].update(arm=screen.TREE, front_history_digest=front,
                            controller_memory_digest=memory if tick < 8 else "f" * 64)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.coupling.reason == "applied_divergence"
    a, b = _edge_arms_v44(edge, left, right)
    assert a["compact_observation_prefixes"] == b["compact_observation_prefixes"]
    assert a["observation_feedback_digest"] != b["observation_feedback_digest"]
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge


def test_r13_no_divergence_binds_full_feedback_and_pass_inventory(identity_certificate_v44):
    left, right = (_row(n, [(4, 2)]) for n in (M, V))
    same = screen.reconstruct_direct_edge_v44(left, right)
    right["run"]["decisions"][-1]["receipt"]["controller_memory_digest"] = "a" * 64
    drift = screen.reconstruct_direct_edge_v44(left, right)
    assert drift.coupling.reason == "post_contact_numerical_divergence"
    arms = _edge_arms_v44(drift, left, right)
    assert v4._replay_edge(drift.to_dict(), *arms, v44=True) == drift
    with pytest.raises(ValueError, match="no divergence"):
        v4._replay_edge(same.to_dict(), *arms, v44=True)
    report = identity_certificate_v44[1]
    arm = report["episodes"]["1/N/exogenous"]["arms"][M]
    attempt = next(i for i in report["attempt_inventory"] if i["attempt_uid"] == arm["attempt_uid"])
    assert arm["observation_feedback_digest"] == attempt["observation_feedback_digest"]
    assert "compact_applied_prefixes" not in arm and "compact_observation_prefixes" not in arm
    with pytest.raises(ValueError, match="compact physical commitments"):
        screen.verify_attempt_contacts_v44(dict(arm, observation_feedback_digest="0" * 64), attempt)


def test_r13_earlier_gear_shift_disallows_verified_later_policy():
    left = _row(M, [(4, 2)])
    right = _row(V, [(4, 2)], changes=(8,))
    policy = screen.reconstruct_direct_edge_v44(left, right)
    right["run"]["decisions"][5]["receipt"]["u_applied"]["gear"] = 2
    _stamp_ego_commands_v44(right["run"])
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"
    a, b = _edge_arms_v44(policy, left, right)
    assert a["compact_non_gear_prefixes"]["8"] == b["compact_non_gear_prefixes"]["8"]
    assert a["compact_applied_prefixes"]["8"] != b["compact_applied_prefixes"]["8"]
    with pytest.raises(ValueError, match="gear"):
        v4._replay_edge(policy.to_dict(), a, b, v44=True)


def test_r13_unresolved_edge_binds_first_response_and_missing_impulse():
    left = _row(M, [(4, 2)])
    left["run"]["decisions"][2]["feedback_state"] = {"gear": 4}
    right = _row(V, [(4, 2)], changes=(8,))
    edge = screen.reconstruct_direct_edge_v44(left, right)
    moved = screen.reconstruct_direct_edge_v44(left, _row(V, [(4, 2)], changes=(12,)))
    assert edge.classification == moved.classification == "UNRESOLVED"
    arms = _edge_arms_v44(edge, left, right)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    with pytest.raises(ValueError, match="command commitments"):
        v4._replay_edge(moved.to_dict(), *arms, v44=True)
    reference = _row(M, [(4, 2)])
    verified = screen.reconstruct_direct_edge_v44(reference, right)
    for source, endpoints in ((edge, arms), (verified, _edge_arms_v44(verified, reference, right))):
        assert v4._replay_edge(source.to_dict(), *endpoints, v44=True) == source
        data = source.to_dict()
        data["strict_receipt"]["missing_contact_impulse"] = True
        with pytest.raises(ValueError, match="missing_contact_impulse"):
            v4._replay_edge(historical._redigest(data), *endpoints, v44=True)


def test_r13_three_arm_command_chronology_and_fifo_delay():
    rows = {n: _row(n, changes=changes) for n, changes in ((B, (24,)), (M, (8,)), (B5, ()), (V, ()))}
    cell = _cell(rows)
    edges = cell["edges"]
    moved = screen.reconstruct_direct_edge_v44(_row(M, changes=(12,)), rows[V])
    with patch.dict(edges, emergency_to_candidate=moved), pytest.raises(ValueError, match="three command tapes"):
        v4.evaluate_episode_joint_containment_v44(E, cell)
    data = edges["native_to_emergency"].to_dict()
    data["strict_receipt"].update(fifo_delay=1, selection_tick=7, actuation_source_tick=7)
    data["first_mismatch_tick"] = data["strict_receipt"]["first_divergence_tick"] = 7
    with patch.dict(edges, native_to_emergency=historical._redigest(data)), pytest.raises(ValueError, match="FIFO delay"):
        v4.evaluate_episode_joint_containment_v44(E, cell)
    with pytest.raises(ValueError, match="FIFO delay"):
        v4.evaluate_episode_joint_containment_v44(E, cell, registered_fifo_delay=1)


def test_r13_numerical_first_mismatch_cannot_exceed_end():
    left, right = (_row(n, [(4, 2)]) for n in (M, V))
    _r9_feedback(right)
    data = screen.reconstruct_direct_edge_v44(left, right).to_dict()
    assert data["prefix_end_applied_frame"] == 6
    data["first_mismatch_tick"] = data["strict_receipt"]["coupling_failure_tick"] = 7
    with pytest.raises(ValueError, match="matched horizon"):
        DirectEdgeEvidenceV4.from_dict(historical._redigest(data))


@pytest.mark.parametrize("name", [B, M, B5, "V4.2", P, V])
def test_r15_p0_01_previous_ego_offset_binds_worker_and_retained_tape(name):
    def step(t, offset=0.):
        ego = dict(_wire_step_v44(t)["ego"], lateral_offset_m=offset)
        front = [dict(kind="pedestrian", lateral_m=3., gap_m=15. - .65*t, speed_mps=2.4)]
        return make_step(t * 50_000_000, ego, front, [], [], [[10., 0.]], [])

    left, _, _ = _r13_worker_episode(name)
    right, _, _ = _r13_worker_episode(name, ticks=46)
    prior = left.drive(step(0))
    initial = right.drive(step(0, .1))
    assert prior["u_base"] == initial["u_base"] and prior["u_base"]["steer"] == 0.
    assert prior["controller_memory_digest"] == initial["controller_memory_digest"]
    assert prior["front_history_digest"] == initial["front_history_digest"]
    # Exercise the executor itself even if the transport object stays put.
    # B0 does not consume previous_front, so only its connection and
    # retained prefix distinguish the otherwise identical decisions.
    if name == B:
        left.worker = right.worker
    else:
        left.worker.request.side_effect = right.worker.request.side_effect
    with pytest.raises(ValueError, match="controller memory"):
        left.drive(step(1))
    assert left.client.apply_batch_sync.call_count == 1 and left.worker_request_pending
    # The rejected offer is still outstanding on the substituted worker.
    right, _, _ = _r13_worker_episode(name, ticks=46)
    right.drive(step(0, .1))
    for t in range(1, 46):
        right.drive(step(t) if t < 3 else _wire_step_v44(t))
    run = right.run

    def replay(tape):
        return matrix._trace(tape, run["arm"], run["prior_sha256"], run["tree_sha256"],
                             settings_digest=run["settings_digest"], causal_config=run["config"])

    assert len(replay(run["decisions"])) == right.client.apply_batch_sync.call_count == 46
    splice = left.run["decisions"] + run["decisions"][1:3]
    with pytest.raises(ValueError, match="controller memory"):
        replay(splice)
    if name != B:
        assert splice[1]["receipt"]["u_selected"]["brake"] == 1.
        # Even older tapes without evaluator prefix links must reproduce
        # the frozen decision digest from the preceding ego observation.
        with pytest.raises(ValueError, match="executor state"):
            replay([{k: v for k, v in d.items() if k != "worker_prefix_digest"} for d in splice])


def test_r15_p0_01_historical_synthetic_brake_is_not_a_frozen_offer():
    run, _, _ = historical._v43_worker(M, ticks=2)
    args = run["decisions"], run["arm"], run["prior_sha256"], run["tree_sha256"]
    assert len(matrix._trace(*args, settings_digest=run["settings_digest"], protocol_version=historical.V43)) == 2
    with pytest.raises(ValueError, match="controller memory"):
        matrix._trace(*args, settings_digest=run["settings_digest"], protocol_version=VERSION)


@pytest.mark.parametrize("observed,moved", [(6, 8), (8, 6)])
def test_r16_p0_05_intermediate_observation_constrains_numerical_boundary(observed, moved):
    left, right = (_row(name, [(4, 2)]) for name in (M, V))
    _r9_feedback(right, obs=observed, policy=9)
    right["run"]["snapshots"][4]["actors"][1]["vy"] = .002
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.first_mismatch_tick == 4 and edge.prefix_end_applied_frame == observed
    arms = _edge_arms_v44(edge, left, right)
    for row, arm in zip((left, right), arms):
        screen._physical_trace_v44(row).bind_non_gear_prefixes(arm, 157, 7, numerical_end=moved)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    forged = dict(edge.to_dict(), prefix_end_applied_frame=moved)
    with pytest.raises(ValueError, match="observation prefixes"):
        v4._replay_edge(historical._redigest(forged), *arms, v44=True)


@pytest.mark.parametrize("ticks", (157, 158))
def test_r16_p0_06_equal_commands_extend_sparse_prefix_to_matched_horizon(ticks):
    arms = {}
    for row in (_row(B5), _row(M, changes=(156,), ticks=ticks)):
        if row["metrics"]["ticks"] > 157:
            _move_ego_v44(row, 157, x=55.9)
        trace = screen._physical_trace_v44(row)
        arm = arms[row["arm"]] = _arm(row, trace)
        for tick in (155, 156):
            trace.bind_non_gear_prefixes(arm, 157, tick)
        # The proof at 156 must be inferred before extending to 157.
        del arm["compact_non_gear_prefixes"]["156"], arm["compact_applied_prefixes"]["156"]
    v4._verify_shared_commitments_v44(arms, {})
    arms[M]["compact_non_gear_ticks"]["156"] = arms[B5]["compact_non_gear_ticks"]["156"]
    with pytest.raises(ValueError, match="compact_non_gear_prefixes"):
        v4._verify_shared_commitments_v44(arms, {})


@pytest.mark.parametrize("field", ("compact_applied_prefixes", "compact_non_gear_prefixes"))
def test_r16_p0_07_empty_command_prefix_is_canonical(field):
    left, right = _row(M), _row(V, changes=(0,))
    edge = screen.reconstruct_direct_edge_v44(left, right)
    arms = _edge_arms_v44(edge, left, right)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    for arm in arms:
        assert arm[field]["0"] == v4.make_packet_digest([])
        arm[field]["0"] = "a" * 64
        with pytest.raises(ValueError, match="empty command prefix"):
            screen._compact_non_gear_digest_v44(arm)
    with pytest.raises(ValueError, match="empty command prefix"):
        v4._replay_edge(edge.to_dict(), *arms, v44=True)


def test_r16_p0_08_identical_applied_tapes_agree_on_gear_against_third_arm(identity_certificate_v44):
    report = deepcopy(identity_certificate_v44[1])
    edges = report["episodes"][E]["edges"]
    forged = edges["native_to_emergency"]
    forged["strict_receipt"]["first_gear_divergence_tick"] = 120
    edges["native_to_emergency"] = historical._redigest(forged)
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="gear"):
        _replay_certificate_v44(report)


def test_r16_p0_08_gear_chronology_across_three_distinct_tapes():
    rows = {name: _row(name) for name in (B, M, B5, V)}
    for name, tick in ((M, 9), (V, 11)):
        run = rows[name]["run"]
        run["decisions"][tick]["receipt"]["u_applied"]["gear"] = 2
        _stamp_ego_commands_v44(run)
    cell = _cell(rows)
    edge = cell["edges"]["native_to_emergency"]
    a, b = cell["arms"][B], cell["arms"][M]
    assert edge.classification == "UNRESOLVED"
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge
    with pytest.raises(ValueError, match="gear"):
        v4._replay_edge(edge.to_dict(), a, dict(b, applied_commands_digest=a["applied_commands_digest"]), v44=True)
    forged = edge.to_dict()
    forged["strict_receipt"]["first_gear_divergence_tick"] = 10
    cell["edges"]["native_to_emergency"] = historical._redigest(forged)
    with pytest.raises(ValueError, match="three command tapes"):
        v4.evaluate_episode_joint_containment_v44(E, cell)


def test_r16_p0_08_unmatched_end_requires_gear_inclusive_prefix():
    left, right = _row(M, [(4, 2)]), _row(V, [(4, 2)], ticks=158)
    _move_ego_v44(right, 157, x=55.9)
    unmatched = screen.reconstruct_direct_edge_v44(left, right)
    assert unmatched.coupling.reason == "unmatched_end" and unmatched.classification == "COMMON_PRIMARY_ONLY"
    assert v4._replay_edge(unmatched.to_dict(), *_edge_arms_v44(unmatched, left, right), v44=True) == unmatched
    right["run"]["decisions"][8]["receipt"]["u_applied"]["gear"] = 2
    _stamp_ego_commands_v44(right["run"])
    gear = screen.reconstruct_direct_edge_v44(left, right)
    a, b = _edge_arms_v44(gear, left, right)
    assert gear.classification == "UNRESOLVED" and v4._replay_edge(gear.to_dict(), a, b, v44=True) == gear
    assert a["compact_applied_prefixes"]["9"] != b["compact_applied_prefixes"]["9"]
    with pytest.raises(ValueError, match="gear"):
        v4._replay_edge(unmatched.to_dict(), a, b, v44=True)
    b["compact_applied_prefixes"]["157"] = a["compact_applied_prefixes"]["157"]
    with pytest.raises(ValueError, match="compact_applied_prefixes"):
        v4._replay_edge(unmatched.to_dict(), a, b, v44=True)


@pytest.mark.parametrize("phase", ["step", "feedback"])
@pytest.mark.parametrize("field", ["tree_sha256", "support_digest", "leaf_support_digest", "leaf_support_sha256",
                                   "compiled_bytecode_digest", "authority_mode", "node_path"])
def test_r14_p0_01_tree_binding_precedes_rpc_and_feedback_commit(phase, field):
    episode, row, _ = _r13_worker_episode(V)
    worker = episode.worker.request.side_effect

    def corrupt(message):
        reply = worker(message)
        if message["cmd"] == phase:
            reply[field] = "0" * 64
            if field == "compiled_bytecode_digest":
                # Even a self-consistent routing digest cannot change the reset authority.
                reply["decision_state_digest"] = matrix._tree_decision_digest(reply)
        return reply

    episode.worker.request.side_effect = corrupt
    with pytest.raises(ValueError, match="worker tree") as error:
        episode.drive(_wire_step_v44(0))
    assert episode.client.apply_batch_sync.call_count == episode.world.tick.call_count == int(phase == "feedback")
    assert not row["run"]["decisions"] and episode.worker_request_pending
    assert not matrix._failed_attempt_v44(row, error.value, episode, SimpleNamespace(failed=False))
    assert row["attempt_class"] == "CONTROLLER_OR_MODEL_EXCEPTION"


@pytest.mark.parametrize("failed", [True, False])
def test_r14_p0_02_b0_requires_registered_reset_on_failure_and_pass(failed):
    good, passed, _ = _r13_worker_episode(B)
    other, changed, reset = _r13_worker_episode(B)
    config = dict(reset["config"], ego_brake_mps2=5.)
    changed["run"].update(other.worker.request.side_effect(dict(reset, config=config)), config=config)
    assert changed["run"]["settings_digest"] != passed["run"]["settings_digest"]
    for tick in range(3):
        for episode in (good, other):
            assert "settings_digest" not in episode.drive(_wire_step_v44(tick))

    def reconcile(row):
        rows = [_tierl_discard(row, None, kind="infra"), passed] if failed else [row]
        return screen.reconcile_attempt_history_v4([(B, r) for r in rows], {(1, "E", B)},
                                                   attempt_manifest=_attempts(rows), protocol_version=VERSION)

    reconcile(passed)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="registered attempt role"):
        reconcile(changed)
    del changed["run"]["settings_digest"]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="reset identity"):
        reconcile(changed)


@pytest.mark.parametrize("name", [B, M, B5, "V4.2", P, V])
def test_r14_p0_03_46_tick_drive_and_trace_reject_same_age_splice(name):
    left, _, _ = _r13_worker_episode(name)
    right, _, _ = _r13_worker_episode(name, ticks=46)
    left.drive(_wire_step_v44(0, speed=8.))
    right.drive(_wire_step_v44(0, speed=9.))
    # Both PID outputs saturate on tick 0. Only the derivative exposes the
    # discarded speed error once tick 1's feedback overwrites it.
    worker = right.worker.request.side_effect
    responses = []

    def capture(message):
        responses.append(worker(message))
        return responses[-1]

    right.worker.request.side_effect = capture
    right.drive(_wire_step_v44(1))
    right.worker.request.side_effect = worker
    for tick in range(2, 46):
        step = _wire_step_v44(tick, speed=13. + (tick % 12) * .25)
        right.drive(make_step(step["decision_ns"], step["ego"], [], [], [], [[10., .1 * (tick % 3)]], []))
    run = right.run

    def replay(tape):
        return matrix._trace(tape, run["arm"], run["prior_sha256"], run["tree_sha256"],
                             settings_digest=run["settings_digest"])

    assert len(replay(run["decisions"])) == right.client.apply_batch_sync.call_count == 46
    if name != B:
        front = right._worker_history_v44.front
        assert [ns for ns, _ in front] == [tick * 50_000_000 for tick in range(5, 46)]
    first, second, third = run["decisions"][:3]
    prior, = left.run["decisions"]
    assert prior["receipt"]["u_applied"] == first["receipt"]["u_applied"]
    left.worker.request.side_effect = responses
    with pytest.raises(ValueError, match="controller memory"):
        left.drive(second["observation"])
    assert left.worker_request_pending and left.client.apply_batch_sync.call_count == 1
    with pytest.raises(ValueError, match="controller memory"):
        replay([prior, second, third])


@pytest.mark.parametrize("cause", ["floor", "physx", "connection"])
def test_r14_p0_04_confirmed_timeout_requires_timeout_cause_in_raw_and_inventory(cause):
    passed = _timeout_worker_row_v44(B)
    startup = cause != "connection"
    failed = (_startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))[0] if startup else
              _tierl_discard(passed, None, kind="infra"))
    failed["run"]["server_confirmed_rpc_timeouts"] = [
        dict(prev_frame=1000, observed_frame=1000, effect="not_applied") if startup else
        dict(prev_frame=1001, observed_frame=1002, effect="applied_and_observed")]
    rows, cells = [failed, passed], {(1, "E", B)}
    events = _attempts(rows)
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=events, protocol_version=VERSION)
    item = next(i for i in inventory if i["status"] != "PASS")
    changes = {
        "floor": dict(error="ActorFloorDrop: actor dropped through largemap floor", startup_discard_reason="actor_floor_drop"),
        "physx": dict(error="_PhysXT0Mismatch: t=0 differed", startup_discard_reason="physx_t0_mismatch"),
        "connection": dict(error="ConnectionError: connection lost", infra_failure_class="CONNECTION_LOST"),
    }[cause]
    failed.update(changes)
    item.update(changes)
    for finish in (events[1], item["finish"]):
        _reseal_attempt(finish, row_digest=matrix.make_packet_digest(failed), **(changes if startup else {}))
    item["row_digest"] = events[1]["row_digest"]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="RPC timeout"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=events, protocol_version=VERSION)
    with pytest.raises(ValueError, match="RPC timeout"):
        screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("channel", ["ego", "lead", "van"])
def test_r14_p0_05_frozen_dispatch_revokes_published_attempt_once(tmp_path, channel):
    from concurrent.futures import ThreadPoolExecutor

    row, episode = _row(B, ticks=2), _fake_episode()
    episode.run = run = row["run"]
    episode.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
    logs = dict(episode.scene_logs, ego=episode.log)
    for log in logs.values():
        log.drain = Mock()
    path, ledger = tmp_path / "late.jsonl", matrix._AttemptLedgerV44()
    with (matrix._attempt_manifest_path_v4(path).open("ab") as manifest,
          matrix._checkpoint_path_v44(path).open("ab") as checkpoints, path.open("wb") as stream):
        entry = SimpleNamespace(out_jsonl=path, attempt_ledger=ledger, attempt_stream=manifest, telemetry_dir=None)
        matrix._append_durable_v44(manifest, ledger.start(row))
        writer = matrix._CheckpointWriterV44(checkpoints, run)
        writer.attach(episode)
        writer.confirm(2)
        episode.close()
        matrix._publish_attempt_v4(entry, stream, row, None, writer=writer)
    saved, = matrix.iter_jsonl(path)
    start, finish = matrix.read_attempt_manifest_v4(path)
    assert saved["status"] == finish["status"] == "PASS"
    screen.reconcile_attempt_history_v4([saved], {(1, "E", B)}, attempt_manifest=[start, finish],
                                        protocol_version=VERSION)
    event = _contact_event(1002, run["actors"][channel], 2, 125.)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(logs[channel], [event] * 4))
    for log in logs.values():
        log(event)
    _, _, invalid = matrix.iter_jsonl(matrix._attempt_manifest_path_v4(path))
    assert writer.watermark_violation and invalid["event_type"] == "INVALIDATE"
    assert invalid["attempt_uid"] == saved["attempt_uid"] and invalid["invalidated_digest"] == finish["sha256"]
    assert invalid["unobserved_final_rpc_effect"] is run["unobserved_final_rpc_effect"] is True
    assert invalid["sha256"] == canonical_digest({k: v for k, v in invalid.items() if k != "sha256"})
    with pytest.raises(ValueError, match="invalidated"):
        matrix.read_attempt_manifest_v4(path)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="invalidated"):
        screen.reconcile_attempt_history_v4([saved], {(1, "E", B)}, attempt_manifest=[start, finish, invalid],
                                            protocol_version=VERSION)


@pytest.mark.parametrize("index,channel", [(0, "ego"), (1, "van")])
def test_r14_p0_06_late_probe_dispatch_revokes_original_finish_and_cache(tmp_path, index, channel):
    args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort=COHORT, out_jsonl=tmp_path / "b0.jsonl",
                           v4_protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)))
    inputs = (None, None, None, args, dict(root_id=0, town="Town12"), "N", "exogenous", {}, "digest", {"arm": B}, {})
    episodes = []

    def open_probe(api, client, world, options, root, run, **kwargs):
        probe = _fake_episode()
        probe.frame, probe.run = 1, run
        probe.scene_logs["van"] = matrix.fixtures.CollisionLog("van")
        probe.log.drain = probe.scene_logs["van"].drain = Mock()
        episodes.append(probe)
        return closing(probe)

    with (patch.object(matrix, "_episode", side_effect=open_probe), patch.object(matrix, "_setup"),
          patch.object(matrix, "_corridor_observation", return_value=(dict(x=0.), set()))):
        assert matrix._canonical_largemap_t0(*inputs) == matrix.encode_msg(dict(x=0.))
    probe = episodes[index]
    log = probe.log if channel == "ego" else probe.scene_logs[channel]
    log(_contact_event(1, 1, 4, 125.))
    records = list(matrix.iter_jsonl(matrix._calibration_path_v44(args.out_jsonl)))
    assert [r["phase"] for r in records] == ["START", "FINISH"] * 2 + ["INVALIDATE"]
    target, invalid = records[2 * index + 1], records[-1]
    assert invalid["calibration_uid"] == target["calibration_uid"] and invalid["invalidated_digest"] == target["sha256"]
    assert invalid["unobserved_final_rpc_effect"] is probe.run["unobserved_final_rpc_effect"] is True
    with pytest.raises(ValueError, match="calibration"):
        matrix._canonical_largemap_t0(*inputs)
    with pytest.raises(ValueError, match="calibration"):
        matrix._calibration_history_v44(args.out_jsonl, args.v4_protocol_pins)


def test_r17_p0_06_unmatched_end_binds_last_matched_observation():
    left, right = _row(M, [(4, 2)]), _row(V, [(4, 2)], ticks=158)
    _move_ego_v44(right, 157, x=55.9)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.coupling.reason == "unmatched_end" and edge.prefix_end_applied_frame == 157
    arms = _edge_arms_v44(edge, left, right)
    for row, arm in zip((left, right), arms):
        screen._physical_trace_v44(row).bind_non_gear_prefixes(arm, 157, 156)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    arms[1]["compact_observation_prefixes"]["156"] = "0" * 64
    with pytest.raises(ValueError, match="compact_observation_prefixes"):
        v4._replay_edge(edge.to_dict(), *arms, v44=True)


@pytest.mark.parametrize("tick", (None, 2, 3, 5))
def test_r17_p0_06_edge_observation_prefix_reaches_third_arm(tick):
    rows = {n: _row(n, [(4, 2)], changes=(tick,) if n == M and tick is not None else ())
            for n in (B, M, B5, V)}
    _r9_feedback(rows[M], obs=8, policy=None)
    cell = _cell(rows)
    arms, edge = cell["arms"], cell["edges"]["native_to_emergency"]
    assert edge.prefix_end_applied_frame == (8 if tick is None else tick)
    assert (arms[M]["observation_feedback_digest"] != arms[B]["observation_feedback_digest"]
            == arms[B5]["observation_feedback_digest"])
    # B retains no proof at this earlier key. Its edge to M and complete
    # observation commitment shared with B5 connect the two proofs.
    for name in (M, B5):
        screen._physical_trace_v44(rows[name]).bind_non_gear_prefixes(arms[name], 157, 1)
    assert "1" not in arms[B].get("compact_observation_prefixes", {})
    v4.evaluate_episode_joint_containment_v44(E, cell)
    arms[B5]["compact_observation_prefixes"]["1"] = "0" * 64
    with pytest.raises(ValueError, match="compact_observation_prefixes"):
        v4.evaluate_episode_joint_containment_v44(E, cell)


def test_r17_p0_07_equal_gear_prefix_constrains_unequal_horizon_comparator():
    rows = {n: _row(n, ticks=158 if n == B5 else 157, changes=(8,) if n == B else ())
            for n in (B, M, B5, V)}
    _move_ego_v44(rows[B5], 157, x=55.9)
    cell = _cell(rows)
    arms, edges = cell["arms"], cell["edges"]
    assert arms[M]["compact_applied_prefixes"]["157"] == arms[B5]["compact_applied_prefixes"]["157"]
    assert edges["native_to_emergency"].strict_receipt["first_gear_divergence_tick"] is None
    forged = edges["native_to_b5"].to_dict()
    forged["strict_receipt"]["first_gear_divergence_tick"] = 77
    edges["native_to_b5"] = historical._redigest(forged)
    with pytest.raises(ValueError, match="gear"):
        v4.evaluate_episode_joint_containment_v44(E, cell)


@pytest.mark.parametrize("gear_only", (True, False))
def test_r17_p0_08_unresolved_clocks_cannot_outlive_first_command(gear_only):
    left, right = _row(M), _row(V, changes=() if gear_only else (9,))
    if gear_only:
        right["run"]["decisions"][9]["receipt"]["u_applied"]["gear"] = 2
        _stamp_ego_commands_v44(right["run"])
    else:
        left["run"]["decisions"][2]["feedback_state"] = {"gear": 4}
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and edge.prefix_end_applied_frame == 9
    arms = _edge_arms_v44(edge, left, right)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    for end, first, failure in ((14, 14, 14), (14, 9, 9), (9, 14, 14), (9, 8, 9)):
        forged = dict(edge.to_dict(), prefix_end_applied_frame=end, first_mismatch_tick=first)
        forged["strict_receipt"]["coupling_failure_tick"] = failure
        with pytest.raises(ValueError, match="outside matched command prefix"):
            v4._replay_edge(historical._redigest(forged), *arms, v44=True)


def _r14_resign_compact_proofs(report, *names):
    inventory = report["attempt_inventory"]
    for name in names:
        arm = report["episodes"][E]["arms"][name]
        item = next(i for i in inventory if i["attempt_uid"] == arm["attempt_uid"])
        item["compact_non_gear_digest"] = screen._compact_non_gear_digest_v44(arm)
    report["attempt_inventory_digest"] = canonical_digest(inventory)
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)


@pytest.mark.parametrize("end", (116, 157))
def test_r14_p0_07_identity_cannot_be_relabelled_numerical(identity_certificate_v44, end):
    report = deepcopy(identity_certificate_v44[1])
    cell, rows = report["episodes"][E], _comparison_rows("identity")
    if end == 116:
        _r9_feedback(rows[V], obs=end, policy=None)
    else:
        # Physical drift alone can leave the observation and command tapes intact.
        rows[V]["run"]["snapshots"][116]["actors"][1]["vy"] += .002
    edge = screen.reconstruct_direct_edge_v44(rows[M], rows[V])
    assert edge.coupling.reason == "post_contact_numerical_divergence" and edge.prefix_end_applied_frame == end
    arms = _edge_arms_v44(edge, rows[M], rows[V])
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    cell["edges"]["emergency_to_candidate"] = edge.to_dict()
    for name, arm in zip((M, V), arms):
        cell["arms"][name]["compact_applied_prefixes"].update(arm["compact_applied_prefixes"])
    _r14_resign_compact_proofs(report, M, V)
    with pytest.raises(ValueError, match="numerical divergence"):
        _replay_certificate_v44(report)


def test_r14_p0_08_numerical_boundary_cannot_cross_earlier_gear_change():
    left, right = (_row(name, [(4, 2)]) for name in (M, V))
    _r9_feedback(right, gear=7)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    a, b = _edge_arms_v44(edge, left, right)
    assert a["compact_applied_prefixes"]["6"] == b["compact_applied_prefixes"]["6"]
    assert a["compact_applied_prefixes"]["8"] != b["compact_applied_prefixes"]["8"]
    assert v4._replay_edge(edge.to_dict(), a, b, v44=True) == edge
    moved = edge.to_dict()
    moved["prefix_end_applied_frame"] = 8
    moved["first_mismatch_tick"] = moved["strict_receipt"]["coupling_failure_tick"] = 8
    with pytest.raises(ValueError, match="gear"):
        v4._replay_edge(historical._redigest(moved), a, b, v44=True)


@pytest.mark.parametrize("ticks", (157, 158))
def test_r14_p0_09_unresolved_edge_cannot_hide_command_change(ticks):
    left = _row(M, [(4, 2)])
    left["run"]["decisions"][2]["feedback_state"] = {"gear": 4}
    right = _row(V, [(4, 2)], ticks=ticks, changes=(128,), departure=140)
    no_response = _row(V, [(4, 2)], ticks=ticks)
    if ticks == 158:
        for row in (right, no_response):
            _move_ego_v44(row, 157, x=55.9)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    replacement = screen.reconstruct_direct_edge_v44(left, no_response)
    assert edge.classification == replacement.classification == "UNRESOLVED"
    assert edge.strict_receipt["applied_decision_tick"] == 128
    assert v4._first_applied_diff_v44(replacement.strict_receipt) is None
    genuine = _edge_arms_v44(replacement, left, no_response)
    assert v4._replay_edge(replacement.to_dict(), *genuine, v44=True) == replacement
    if ticks != 157:
        assert genuine[0]["compact_non_gear_prefixes"]["157"] == genuine[1]["compact_non_gear_prefixes"]["157"]
    with pytest.raises(ValueError, match="command commitments"):
        v4._replay_edge(replacement.to_dict(), *_edge_arms_v44(edge, left, right), v44=True)


def test_r14_p0_10_resigned_tick_must_agree_across_equal_command_tapes(identity_certificate_v44):
    report = deepcopy(identity_certificate_v44[1])
    cell = report["episodes"][E]
    cell["arms"][M]["compact_non_gear_ticks"]["114"] = "0" * 64
    with pytest.raises(ValueError, match="shared compact_non_gear_ticks"):
        v4._replay_edge(cell["edges"]["emergency_to_candidate"], cell["arms"][M], cell["arms"][V], v44=True)
    _r14_resign_compact_proofs(report, M)
    with pytest.raises(ValueError, match="shared compact_non_gear_ticks"):
        _replay_certificate_v44(report)


def test_r14_p0_10_shared_prefix_proofs_match_before_first_difference(identity_certificate_v44):
    cell = deepcopy(identity_certificate_v44[0][E])
    for field in ("compact_non_gear_prefixes", "compact_observation_prefixes", "compact_applied_prefixes"):
        with patch.dict(cell["arms"][M][field], {"114": "0" * 64}), pytest.raises(ValueError, match=field):
            v4.evaluate_episode_joint_containment_v44(E, cell)
    cell = _cell(_comparison_rows("post"))
    assert cell["edges"]["emergency_to_candidate"].strict_receipt["applied_decision_tick"] == 128
    cell["arms"][M]["compact_non_gear_ticks"]["114"] = "0" * 64
    with pytest.raises(ValueError, match="shared compact_non_gear_ticks"):
        v4.evaluate_episode_joint_containment_v44(E, cell)


def test_r14_p0_11_callbacks_match_strictly_before_numerical_mismatch():
    left, right = _row(M, [(4, 2)]), _row(V, [(4, 2), (5, 4)])
    _r9_feedback(right)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.first_mismatch_tick == 5 and edge.prefix_end_applied_frame == 6
    arms = _edge_arms_v44(edge, left, right)
    assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == edge
    moved = edge.to_dict()
    moved["first_mismatch_tick"] = moved["strict_receipt"]["coupling_failure_tick"] = 6
    with pytest.raises(ValueError, match="physical callback"):
        v4._replay_edge(historical._redigest(moved), *arms, v44=True)


def test_r14_p0_12_unresolved_matched_edge_requires_explicit_fifo_delay():
    rows = _comparison_rows("identity")
    # B5 reuses B0's poses. Keep its lane measurement windows identical too.
    rows[B5] = _row(B5, [(115, 2), (151, 4)])
    rows[B5]["run"]["decisions"][1]["feedback_state"] = {"gear": 4}
    cell = _cell(rows)
    data = cell["edges"]["native_to_b5"].to_dict()
    assert data["classification"] == "UNRESOLVED" and data["strict_receipt"]["fifo_delay"] == 0
    data["strict_receipt"]["fifo_delay"] = None
    cell["edges"]["native_to_b5"] = historical._redigest(data)
    with pytest.raises(ValueError, match="FIFO delay"):
        v4.evaluate_episode_joint_containment_v44(E, cell)
    del rows[B5]["run"]["scene_sensor_roles"]
    missing = screen.reconstruct_direct_edge_v44(rows[B], rows[B5])
    assert missing.coupling.reason == "missing_physical_evidence" and missing.strict_receipt["fifo_delay"] == 0


def test_r14_p0_13_numerical_response_includes_fifo_delay():
    left, right = (_row(name, [(4, 2)], delay=1) for name in (M, V))
    _r9_feedback(right, obs=6, policy=6)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.prefix_end_applied_frame == 6 and edge.strict_receipt["post_drift_applied_decision_tick"] == 7
    data = edge.to_dict()
    data["strict_receipt"]["post_drift_applied_decision_tick"] = 6
    with pytest.raises(ValueError, match="post-drift"):
        DirectEdgeEvidenceV4.from_dict(historical._redigest(data))


def test_r14_p0_14_scene_groups_cover_distinct_clocks_and_roles():
    row = _row(B, ticks=4)
    row["run"]["scene_contacts"] = [
        dict(frame=1000 + tick, actor_id=actor, other_actor_id=other, raw_event_count=1,
             normal_impulse=[14., 0., 0.], raw_impulses=[[14., 0., 0.]])
        for tick, actor, other in ((1, 2, 98), (1, 2, 99), (2, 2, 98), (2, 4, 98))]
    cells = {(1, "E", B)}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        [row], cells, attempt_manifest=_attempts([row]), protocol_version=VERSION)
    item, = inventory
    assert item["scene_contacts"] == item["raw_scene_callbacks"] == 4
    item["scene_contacts"] = 3  # Two external IDs can collapse to the same role.
    screen.validate_attempt_inventory_v44(inventory, cells)
    item["scene_contacts"] = 2
    with pytest.raises(ValueError, match="grouped scene"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r16_p0_04_terminal_missing_lead_is_role_aligned_across_carla_spawns():
    rows = {n: _row(n, [(155, 2)], ticks=195) for n in (B, M, B5, V)}
    for name, row in rows.items():
        _latch_earlier_task(row, 157)
        run = row["run"]
        offset = 50 if name == V else 0
        run["actors"] = {role: actor + offset for role, actor in run["actors"].items()}
        for snapshot in run["snapshots"]:
            for state in snapshot["actors"]:
                state["actor_id"] += offset
        hit, = run["collisions"]
        hit.update(actor_id=1 + offset, other_actor_id=2 + offset)
        last = run["snapshots"][-1]
        last["actors"].pop(1)
        last["missing_actor_ids"] = run["missing_actor_ids"] = [2 + offset]
    assert screen.reconstruct_direct_edge_v44(rows[M], rows[V]).coupling.reason == "no_divergence"
    live, report = _compact_certificate("identity", emergency=rows)
    for cell in (live[E], _replay_certificate_v44(report)[E]):
        left, right = (cell["arms"][name] for name in (M, V))
        assert left["missing_actor_ids"] == [2] and right["missing_actor_ids"] == [52]
        assert left["missing_actor_roles"] == right["missing_actor_roles"] == ["lead"]
        assert left["physical_evidence_digest"] == right["physical_evidence_digest"]
        assert not cell["emergency_candidate_identity_witness"]["verified"]
        with patch.dict(right, missing_actor_roles=["van"]), pytest.raises(ValueError, match="missing actor"):
            v4.evaluate_episode_joint_containment_v44(E, cell)


@pytest.mark.parametrize("source", ["terminal", "recovery", "reference"])
def test_r16_p0_09_actor_prefix_implies_commands_across_different_terminal_tapes(source):
    left = _retry_row_v44(B, ticks=5)
    right = _retry_row_v44(B5, ticks=5, changes=(4,))
    first = (_retry_row_v44(M, ticks=2) if source == "reference"
             else _tierl_discard(left, None, kind="infra", uid="first"))
    rows = [first, left]
    if source == "terminal":
        rows.append(_retry_row_v44(M, ticks=2))
    else:
        ref = left if source == "reference" else None
        rows.append(_tierl_discard(right, ref, kind="physx" if ref else "infra", uid="second"))
    rows.append(right)
    cells = {(1, "E", r["arm"]) for r in rows}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=_attempts(rows), protocol_version=VERSION)
    items = {i["attempt_uid"]: i for i in inventory}
    a, b = items[left["attempt_uid"]], items[right["attempt_uid"]]
    assert a["checkpoint"]["applied_commands_digest"] != b["checkpoint"]["applied_commands_digest"]
    other = items[rows[2]["attempt_uid"]]
    cp = other["checkpoint"]
    states = items[first["attempt_uid"]]["checkpoint"]["actor_states_digest"]
    if source == "reference":
        # The reference and discard agree. A third tape retains the same
        # actor states as the discard at the mismatch frame.
        cp["actor_states_digest"] = states
        a["referenced_prefix_digests"]["2"]["applied_commands_prefix_digest"] = "f" * 64
    assert cp["actor_states_digest"] == states
    _reseal_attempt(cp, applied_commands_digest="f" * 64)
    _reseal_attempt(other["finish"], checkpoint_digest=cp["sha256"])
    if source == "recovery":
        _reseal_attempt(b["recovered_prefixes"]["second"], applied_commands_digest="f" * 64)
    with pytest.raises(ValueError, match="same frame"):
        screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("flag", [dict(diagnostic_only=True), dict(archived_scene_sensor_coverage=["rear"])])
def test_r16_p0_10_live_arm_cannot_select_archived_replay(identity_certificate_v44, flag):
    live, report = deepcopy(identity_certificate_v44)
    report["episodes"][E]["arms"][B5].update(flag)
    report.pop("signature")
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    with pytest.raises(ValueError, match="archived diagnostic"):
        _replay_certificate_v44(report)
    arms = live[E]["arms"]
    arms[B5].update(flag, actor_states_digest=arms[B]["actor_states_digest"])
    with pytest.raises(ValueError, match="archived diagnostic"):
        v4.evaluate_episode_joint_containment_v44(E, live[E])


def test_r16_p0_10_archived_comparison_requires_explicit_diagnostic_mode():
    panel = {}
    for name in (B, M, B5, V):
        row = _row(name)
        arm = _arm(row)
        coverage = dict(diagnostic_only=True, archived_scene_sensor_coverage=["rear"])
        row["run"].update(protocol_version=historical.V43, **coverage)
        trace = screen._physical_trace_v44(row, archived_diagnostic=True)
        arm.update(coverage, **trace.compact_evidence(arm["observation_start_frame"]))
        panel[name] = row, trace, arm
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    cell = v4._matched_cell_v4(panel, "family", "E", spec["downstream_roster"],
                               v4._pairs("certification", V), spec, archived=True)
    assert not v4.evaluate_episode_joint_containment_v44(E, cell, archived=True)["identity_verified"]
    with pytest.raises(ValueError, match="archived diagnostic"):
        v4.evaluate_episode_joint_containment_v44(E, cell)


def test_r14_p0_15_pass_recovery_and_referenced_prefix_share_commands_at_same_frame():
    ref, passed = (_retry_row_v44(n, ticks=5) for n in (B, B5))
    failure = _tierl_discard(ref, None, kind="infra", uid="failed")
    discard = _tierl_discard(passed, ref)
    rows, cells = [failure, ref, discard, passed], {(1, "E", B), (1, "E", B5)}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        rows, cells, attempt_manifest=_attempts(rows), protocol_version=VERSION)
    by_uid = {item["attempt_uid"]: item for item in inventory}
    success, interrupted = by_uid[ref["attempt_uid"]], by_uid["discard"]
    proof = success["referenced_prefix_digests"]["2"]
    assert proof["applied_commands_prefix_digest"] == success["recovered_prefixes"]["failed"]["applied_commands_digest"]
    # The discard and its reference agree with each other, but contradict the recovery.
    proof["applied_commands_prefix_digest"] = "f" * 64
    _reseal_attempt(interrupted["checkpoint"], applied_commands_digest="f" * 64)
    _reseal_attempt(interrupted["finish"], checkpoint_digest=interrupted["checkpoint"]["sha256"])
    with pytest.raises(ValueError, match="same frame"):
        screen.validate_attempt_inventory_v44(inventory, cells)


@pytest.mark.parametrize("tick", [0, 1])
def test_r17_p0_01_b0_feedback_prefix_is_independent_of_evaluator_link(tmp_path, tick):
    row = _sealed_worker_row_v44(B, ticks=2)
    run = row["run"]
    decision = run["decisions"][tick]
    assert decision["receipt"].pop("worker_prefix_digest") == decision["worker_prefix_digest"]
    for version in (VERSION, None):
        with pytest.raises(ValueError, match="controller memory prefix"):
            matrix._trace(run["decisions"], B, settings_digest=run["settings_digest"], protocol_version=version)
    for version in (historical.V43, promotion.OVERLAY_PROTOCOL_V4_2_VERSION):
        assert len(matrix._trace(run["decisions"], B, settings_digest=run["settings_digest"],
                                 protocol_version=version)) == 2
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="controller memory prefix"):
        screen.reconcile_attempt_history_v4([row], {(1, "E", B)}, attempt_manifest=_attempts([row]),
                                            protocol_version=VERSION)
    with pytest.raises(ValueError, match="controller memory prefix"):
        _r15_resume_one(tmp_path / "resume.jsonl", row)


def test_r17_p0_01_drive_rejects_b0_feedback_missing_worker_link():
    episode, row, _ = _r13_worker_episode(B)
    worker = episode.worker.request.side_effect

    def stripped(message):
        reply = worker(message)
        if message["cmd"] == "feedback":
            del reply["worker_prefix_digest"]
        return reply

    episode.worker.request.side_effect = stripped
    with pytest.raises(ValueError, match="controller memory prefix"):
        episode.drive(_wire_step_v44(0))
    assert not row["run"]["decisions"] and row["run"]["unobserved_final_rpc_effect"]


def test_r17_p0_02_startup_backend_alone_is_reset_evidence(tmp_path):
    passed = _sealed_worker_row_v44(B, ticks=2)
    first, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    run = first["run"]
    with patch.dict(first["seal"]), pytest.raises(ValueError, match="native_backend"):
        del first["seal"]["native_backend"]
        matrix._verify_attempt_worker_v44(first, B)
    del run["prior_sha256"], run["settings_digest"], run["tree_sha256"]
    with pytest.raises(ValueError, match="reset identity"):
        matrix._verify_attempt_worker_v44(first, B)
    run["native_backend"]["compiled_binary_sha256"] = "0" * 64
    rows = [first, passed]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="native_backend"):
        screen.reconcile_attempt_history_v4(rows, {(1, "E", B)}, attempt_manifest=_attempts(rows),
                                            protocol_version=VERSION)
    with pytest.raises(ValueError, match="native_backend"):
        _r15_resume_one(tmp_path / "resume.jsonl", first)


def test_r17_p0_03_panel_resolves_root_run_digest_and_unstamped_history():
    run, seal, _ = historical._v43_worker(M, ticks=2)
    run.update(seed=1, collisions=[], timeline=dict(observation_start_frame=run["decisions"][0]["frame"],
                                                   follower_cohort=COHORT))
    row = dict(root_id=1, root={}, arm=M, regime="E", timing="exogenous", mechanism="lead_hard_brake",
               status="PASS", safe=True, run=run, seal=seal)

    def load(**options):
        return matrix._load_panels([[row]], iter_rows=iter, require_fifo=True, **options)[0]

    assert len(load()[("1", "E", "exogenous")][M]["trace"]) == 2
    for version, digest in ((promotion.OVERLAY_PROTOCOL_V4_2_VERSION, promotion.OVERLAY_PROTOCOL_V4_2_DIGEST),
                            (historical.V43, promotion.OVERLAY_PROTOCOL_V4_3_DIGEST)):
        for source, stamp in ((row["root"], dict(protocol_version=version)), (run, dict(protocol_version=version)),
                              (row, dict(protocol_digest=digest))):
            with patch.dict(source, stamp):
                assert load()
                with pytest.raises(ValueError, match="protocol_version"):
                    load(protocol_version=VERSION)
    with patch.dict(row["root"], protocol_version=historical.V43), patch.dict(
            run, protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST):
        with pytest.raises(ValueError, match="protocol_digest"):
            load()
    with pytest.raises(ValueError, match="controller memory prefix"):
        load(protocol_version=VERSION)
    for source, stamp in ((row["root"], dict(protocol_version=VERSION)),
                          (run, dict(protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST)),
                          (run, dict(scene_sensor_roles=["cross", "rear"]))):
        with patch.dict(source, stamp), pytest.raises(ValueError, match="controller memory prefix"):
            load()


def _r15_resume_one(path, row, name=B, *, events=None, expected_roots=None):
    plan = _worker_plan_v44(name)
    row["seal"] = plan
    start, finish = events or _attempts([row])
    finish = dict(finish)
    chain = finish.pop("checkpoints")
    path.write_text(matrix.encode_msg(row))
    matrix._checkpoint_path_v44(path).write_text("".join(map(matrix.encode_msg, chain)))
    matrix._attempt_manifest_path_v4(path).write_text(matrix.encode_msg(start) + matrix.encode_msg(finish))
    return matrix._completed(path, True, {row["arm"]: plan}, cohort=COHORT, protocol_version=VERSION,
                             protocol_pins=v4._attempt_pins(dict(protocol_version=VERSION)),
                             attempt_ledger=matrix._AttemptLedgerV44(), expected_roots=expected_roots)


def _confirmed_braking_timeout_v44():
    episode, failed, _ = _r13_worker_episode(B, 1)
    run = failed["run"]
    failed.pop("metrics")
    failed["attempt_index"] = 1
    failed["attempt_uid"] = run["attempt_uid"] = "lost-brake-reply"
    # The frozen B0 planner targets 11.2 m/s at the red light from 13 m/s.
    obs = _wire_step_v44(0)
    ego = dict(obs["ego"], speed_limit_mps=13., red_light_stop_dist_m=2. + 11.2**2 / 6.)
    step = make_step(0, ego, [], [], [], obs["route_waypoints_local"], [])
    episode.observe = lambda: (step, {2})
    episode.position = lambda actor: (0., 0.)
    episode.log.drain = Mock()
    # Both confirmation reads and the pre-cleanup read see the same applied tick.
    snapshot = next(episode.world.get_snapshot.side_effect)
    episode.world.get_snapshot.side_effect = [snapshot] * 3
    episode.world.tick.side_effect = [TimeoutError("CARLA RPC timeout"), 1002]
    with (patch.object(matrix, "_setup", return_value=(episode.actors["van"], episode.actors["lead"])),
          patch.object(matrix, "_hazard", return_value=[]), pytest.raises(TimeoutError) as raised):
        matrix._rollout(episode, failed["root"], "E", "exogenous", protocol_version=VERSION)
    episode.close()
    assert run["server_confirmed_rpc_timeouts"] == [
        dict(prev_frame=1000, observed_frame=1001, effect="applied_and_observed")]
    assert run["decisions"][0]["receipt"]["u_applied"]["brake"] == pytest.approx(.285)
    assert run["timeline"]["ego_brake_frame"] == 1000
    assert matrix._failed_attempt_v44(failed, raised.value, episode, SimpleNamespace(failed=False))

    retry, passed, _ = _r13_worker_episode(B, 1)
    retry.drive(step)
    passed["run"]["timeline"]["ego_brake_frame"] = 1000
    return failed, passed


@pytest.mark.parametrize("status", ["FAIL", "DISCARDED"])
def test_r23_p0_c_interrupted_brake_frame_on_reconciliation_and_resume(tmp_path, status):
    if status == "FAIL":
        interrupted, passed = _confirmed_braking_timeout_v44()
        rows, forged = [interrupted, passed], None
    else:
        ref, passed = (_sealed_worker_row_v44(name, 3) for name in (B, M))
        interrupted = _tierl_discard(passed, ref)
        rows, forged = [ref, interrupted, passed], 1000
    assert interrupted["status"] == status and "metrics" not in interrupted
    path, arm = tmp_path / "resume.jsonl", interrupted["arm"]

    def reconcile():
        cells = {(1, "E", row["arm"]) for row in rows}
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=_attempts(rows), protocol_version=VERSION)

    reconcile()
    assert not _r15_resume_one(path, interrupted, arm)[0]
    interrupted["run"]["timeline"]["ego_brake_frame"] = forged
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="ego brake frame"):
        reconcile()
    with pytest.raises(ValueError, match="ego brake frame"):
        _r15_resume_one(path, interrupted, arm)


def test_r19_p0_01_resume_rejects_relabelled_rpc_timeout_even_with_fresh_records(tmp_path):
    path = tmp_path / "resume.jsonl"
    failed = _tierl_discard(_sealed_worker_row_v44(V, 4), None, kind="infra", tick=2)
    failed.update(status="PASS", attempt_class="PASS")
    with pytest.raises(ValueError, match="retained failure"):
        _r15_resume_one(path, failed, V)
    del failed["error"], failed["infra_failure_class"]
    with pytest.raises(ValueError, match="finalized row"):
        _r15_resume_one(path, failed, V)


def test_r19_p0_01_resume_binds_pass_outcomes_clocks_and_physical_horizon(tmp_path):
    path = tmp_path / "resume.jsonl"
    row = _sealed_worker_row_v44(B, 2)
    assert _r15_resume_one(path, row)[0] == {(1, "E", "exogenous", B)}
    metrics, run = row["metrics"], row["run"]
    for source, changes in (
            (row, dict(error=None)), (row, dict(infra_failure_class="CARLA_RPC_TIMEOUT")),
            (row, dict(startup_discard_reason="physx_t0_mismatch")),
            (row, dict(pre_divergence_ref_attempt_uid="failed")), (row, dict(pre_divergence_mismatch_tick=0)),
            (run, dict(server_confirmed_rpc_timeouts=[])), (row, dict(safe=0)), (run, dict(completed=True)),
            (metrics, dict(completed=True)), (metrics, dict(legal=1)), (metrics, dict(script_executed=False)),
            (metrics, dict(ticks=3)), (metrics, dict(horizon_seconds=.05)),
            (metrics, dict(task_terminal_tick=1)), (metrics, dict(task_burden_ticks=1)),
            (run["timeline"], dict(evidence_terminal_tick=1))):
        with patch.dict(source, changes), pytest.raises(ValueError):
            matrix._verify_resumed_pass_v44(row)
    with patch.dict(metrics, completed=True, geometric_completed=True):
        with pytest.raises(ValueError, match="minimum completion horizon"):
            _r15_resume_one(path, row)


def test_r20_p0_01_terminal_collision_during_sensor_stop_blocks_pass_and_resume(tmp_path):
    path = tmp_path / "late.jsonl"
    args = matrix._matrix_parser().parse_args([
        "--roots", "0", "--regimes", "E", "--retain-dev-retries", "--protocol-version", VERSION])
    entry = SimpleNamespace(**dict(vars(args), arm_batch_label=B, out_jsonl=path))
    sample, episode = _sealed_worker_row_v44(B, 157), _fake_episode()
    root = dict(sample["root"], root_id=0, town="Town01")
    seal = sample["seal"]

    def rollout(ep, *args, checkpoint_writer, **kwargs):
        run = ep.run
        run.update(sample["run"], attempt_uid=run["attempt_uid"])
        ep.scene_logs = {role: matrix.fixtures.CollisionLog(role) for role in run["scene_sensor_roles"]}
        for log in (ep.log, *ep.scene_logs.values()):
            log.drain = Mock()
        checkpoint_writer.attach(ep)
        for tick in range(1, 158):
            checkpoint_writer.confirm(tick)
        metrics = sample["metrics"]
        assert matrix._stamp_task_v44(run, metrics, None, 1157, 0) == 157
        ep.sensor = Mock()
        ep.sensor.stop.side_effect = lambda: ep.log(_contact_event(1157, 1, 2, 125.))
        return metrics

    def acquire(*args, **kwargs):
        episode.run = args[5]
        return closing(episode)

    with patch.multiple(
            matrix, _plan_seals=lambda *_: ({B: seal["settings"]}, {B: seal}), _connect=lambda _: (None, None, {}),
            _preflight_seals=lambda **kw: dict(v4._attempt_pins(dict(protocol_version=VERSION)), reset_digests=[B]),
            discover_firewalled_dev12_roots=Mock(return_value=[root]), _load_rollout_town=Mock(),
            _episode=acquire, _rollout=rollout), pytest.raises(ValueError, match="terminal collision callbacks"):
        matrix._collect_matrix(args, [(entry, [B])], batch=True)
    saved, = matrix.iter_jsonl(path)
    _, finish = matrix.iter_jsonl(matrix._attempt_manifest_path_v4(path))
    assert saved["status"] == finish["status"] == "FAIL"
    assert finish["row_digest"] == matrix.make_packet_digest(saved)
    assert saved["metrics"]["terminal_callback_reconciliation_ok"] is False
    assert saved["run"]["timeline"]["terminal_callback_reconciliation_ok"] is False
    assert saved["run"]["collisions"][0]["frame"] == 1157 and not episode.log.late_after_freeze

    # Re-seal the old PASS representation, then forge agreement on both flags.
    sample["run"]["collisions"] = saved["run"]["collisions"]
    sample["safe"] = False
    sample["metrics"].update(matrix._contact_aware_legality_v44(sample))
    resume = tmp_path / "resume.jsonl"
    with pytest.raises(ValueError, match="unreconciled"):
        _r15_resume_one(resume, sample)
    for source in (sample["metrics"], sample["run"]["timeline"]):
        with (patch.dict(source, terminal_callback_reconciliation_ok=True),
              pytest.raises(ValueError, match="unreconciled")):
            matrix._verify_resumed_pass_v44(sample)
    for source in (sample["metrics"], sample["run"]["timeline"]):
        source["terminal_callback_reconciliation_ok"] = True
    with pytest.raises(ValueError, match="dual-clock"):
        _r15_resume_one(resume, sample)


@pytest.mark.parametrize("name", [B, V])
def test_r15_p0_02_confirmed_zero_decision_timeout_requires_registered_reset(name):
    passed = _timeout_worker_row_v44(name)
    first, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    run = first["run"]
    run["server_confirmed_rpc_timeouts"] = [dict(prev_frame=1000, observed_frame=1000, effect="not_applied")]

    def reconcile():
        return screen.reconcile_attempt_history_v4(
            [(name, first), (name, passed)], {(1, "E", name)}, attempt_manifest=_attempts([first, passed]),
            protocol_version=VERSION)

    reconcile()
    keys = ["prior_sha256", "settings_digest"]
    if name == V:
        keys.extend(promotion.OVERLAY_PROTOCOL_V4_4_SPEC["frozen_workers"]["tree_artifacts"])
    for key in keys:
        with patch.dict(run), pytest.raises(screen.InvalidAttemptHistoryV4, match="reset identity|tree or support"):
            del run[key]
            reconcile()
    del run["prior_sha256"], run["settings_digest"]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="reset identity"):
        reconcile()
    del run["server_confirmed_rpc_timeouts"]
    for key in matrix._RESET_FIELDS_V44:
        run.pop(key, None)
    reconcile()  # No drive RPC or acknowledgement on a pre-reset startup failure.


def test_r15_p0_03_resume_rejects_alternate_reset_even_before_first_pass(tmp_path):
    path = tmp_path / "resume.jsonl"
    episode, row, reset = _r13_worker_episode(B)
    config = dict(reset["config"], ego_brake_mps2=5.)
    row["run"].update(episode.worker.request.side_effect(dict(reset, config=config)), config=config)
    for t in range(3):
        episode.drive(_wire_step_v44(t))
    assert not _r15_resume_one(path, _tierl_discard(_timeout_worker_row_v44(B), None, kind="infra"))[0]
    with pytest.raises(ValueError, match="registered attempt role"):
        _r15_resume_one(path, _tierl_discard(row, None, kind="infra"))
    tree = _tierl_discard(_timeout_worker_row_v44(V), None, kind="infra")
    assert not _r15_resume_one(path, tree, V)[0]
    with pytest.raises(ValueError, match="registered attempt role"):
        _r15_resume_one(path, tree, P)


@pytest.mark.parametrize("error", ["ConnectionResetError: CARLA RPC timeout", "RuntimeError: CARLA RPC time out"])
def test_r15_p0_04_confirmed_timeout_requires_live_exception_predicate(error):
    passed = _timeout_worker_row_v44(B)
    failed = _tierl_discard(passed, None, kind="infra")
    failed["run"]["server_confirmed_rpc_timeouts"] = [
        dict(prev_frame=1002, observed_frame=1002, effect="not_applied")]
    rows, cells = [failed, passed], {(1, "E", B)}
    records = _attempts(rows)
    _, inventory, _ = screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, protocol_version=VERSION)
    item = next(i for i in inventory if i["status"] == "FAIL")
    failed["error"] = item["error"] = error
    item["row_digest"] = matrix.make_packet_digest(failed)
    for finish in (records[1], item["finish"]):
        _reseal_attempt(finish, row_digest=item["row_digest"])
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="RPC timeout"):
        screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, protocol_version=VERSION)
    with pytest.raises(ValueError, match="RPC timeout"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r15_p0_05_failed_worker_feedback_requires_registered_fifo_and_launch():
    episode, passed, _ = _r13_worker_episode(B)
    run = passed["run"]
    launch = run["snapshots"][0]["actors"][0]["command"]
    episode.actuation_queue = matrix.deque([launch])
    for t in range(3):
        episode.drive(_wire_step_v44(t))
    failed = _tierl_discard(passed, None, kind="infra")
    tape = failed["run"]

    def reconcile():
        return screen.reconcile_attempt_history_v4(
            [failed, passed], {(1, "E", B)}, attempt_manifest=_attempts([failed, passed]), protocol_version=VERSION)

    # The worker authenticated feedback from the launch hold, although the
    # selection was never applied at tick zero.
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="FIFO tick"):
        reconcile()
    for row in (failed, passed):
        row["run"]["timeline"].update(actuation_delay_ticks=1, actuation_delay_s=.05)
        row["run"]["decisions"][0]["launch_control"] = dict(launch)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="FIFO"):
        reconcile()
    for row in (failed, passed):
        profile = dict(matrix.criticality.STRATA["S0"], actuation_delay_s=.05)
        row["root"].update(partition="certification", criticality_stratum="S0", criticality_profile=profile)
        row["run"].update(criticality_stratum="S0", criticality_profile=profile)
        row["registration_digest"] = row["run"]["registration_digest"] = canonical_digest(row["root"])
    reconcile()
    with patch.dict(tape["timeline"], actuation_limits=dict(brake=.5)), pytest.raises(
            screen.InvalidAttemptHistoryV4, match="FIFO"):
        reconcile()
    tape["decisions"][0]["launch_control"]["gear"] += 1
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="FIFO"):
        reconcile()


def test_r15_p0_05_interrupted_fifo_cannot_be_skipped_by_stripping_reset_fields():
    passed = _timeout_worker_row_v44(B)
    failed = _tierl_discard(passed, None, kind="infra")
    run = failed["run"]
    del run["settings_digest"], run["prior_sha256"]
    for tick in run["decisions"]:
        del tick["offered_trace"], tick["receipt"]["trace_digest"], tick["receipt"]["arm"]
    with pytest.raises(ValueError, match="reset identity"):
        matrix._verify_attempt_worker_v44(failed, B)
    run["decisions"][0]["receipt"]["u_selected"]["brake"] = 1.
    with pytest.raises(ValueError, match="FIFO tick"):
        matrix._verify_attempt_worker_v44(failed, B)


def test_r15_p0_06_zero_decision_failure_cannot_bypass_startup_budget(tmp_path):
    passed = _timeout_worker_row_v44(B)
    startup, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    startup.update(status="FAIL", attempt_class="INFRA_TIMEOUT_ZERO_CONTACT", infra_failure_class="CARLA_RPC_TIMEOUT")
    del startup["startup_discard_reason"]
    with pytest.raises(ValueError, match="zero-decision"):
        _r15_resume_one(tmp_path / "startup.jsonl", startup)
    rows = [startup, passed]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="zero-decision"):
        screen.reconcile_attempt_history_v4(rows, {(1, "E", B)}, attempt_manifest=_attempts(rows),
                                            protocol_version=VERSION)


def test_r15_p0_07_zero_frame_checkpoint_commits_empty_command_stream():
    passed = _row(B, ticks=3)
    startup, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    rows, cells = [startup, passed], {(1, "E", B)}
    records = _attempts(rows)
    _, inventory, _ = screen.reconcile_attempt_history_v4(rows, cells, attempt_manifest=records, protocol_version=VERSION)
    item = next(i for i in inventory if i["status"] == "DISCARDED")
    cp = item["checkpoint"]
    _reseal_attempt(cp, applied_commands_digest="f" * 64)
    _reseal_attempt(item["finish"], checkpoint_digest=cp["sha256"])
    assert not matrix._verified_checkpoint_v44(cp, allow_pending=True)
    with pytest.raises(ValueError, match="checkpoint"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r15_p0_14_same_frame_known_scene_actors_cannot_be_split():
    row = _row(B, ticks=3)
    row["run"]["scene_contacts"] = [dict(frame=1001, actor_id=2, other_actor_id=4, raw_event_count=2,
                                         normal_impulse=[14., 0., 0.], raw_impulses=[[14., 0., 0.], [1., 0., 0.]])]
    cells = {(1, "E", B)}
    _, inventory, _ = screen.reconcile_attempt_history_v4(
        [row], cells, attempt_manifest=_attempts([row]), protocol_version=VERSION)
    item, = inventory
    assert item["scene_contacts"] == 1 and item["raw_scene_callbacks"] == 2
    item["scene_contacts"] = 2
    with pytest.raises(ValueError, match="grouped scene"):
        screen.validate_attempt_inventory_v44(inventory, cells)


def test_r17_p0_04_pending_offer_at_shorter_fifo_horizon_has_no_effect():
    left = _row(B, [(115, 2)], delay=1, ticks=158)
    right = _row(M, [(115, 2)], delay=1)
    _move_ego_v44(left, 157, x=55.9)
    assert screen.reconstruct_direct_edge_v44(left, right).coupling.reason == "unmatched_end"
    right["run"]["decisions"][156]["receipt"]["u_selected"]["brake"] = .4
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert (edge.classification, edge.coupling.reason, edge.first_mismatch_tick) == (
        "UNRESOLVED", "unmatched_prefix", 156)
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


def test_r17_p0_05_signed_rescue_requires_producer_permission():
    _, report = _compact_certificate("rescue")
    arm = report["episodes"][E]["arms"][M]
    attempt = next(i for i in report["attempt_inventory"] if i["attempt_uid"] == arm["attempt_uid"])
    assert report["net_verified_E"] == 1 and arm["rescue_eligible"]
    attempt["rescue_eligible"] = False
    _r14_resign_compact_proofs(report)
    with pytest.raises(ValueError, match="rescue eligibility"):
        _replay_certificate_v44(report)
    arm["rescue_eligible"] = False
    _r14_resign_compact_proofs(report)
    ledger = _replay_certificate_v44(report)
    assert v4._score(ledger, "certification", protocol_version=VERSION)["net_verified_E"] == 0


@pytest.mark.parametrize("field", ["applied_without_gear_digest", "compact_non_gear_prefixes", "compact_non_gear_ticks"])
def test_r17_p0_09_identical_commands_bind_gear_free_evidence_across_regimes(identity_certificate_v44, field):
    report = deepcopy(identity_certificate_v44[1])
    attempts = {i["attempt_uid"]: i for i in report["attempt_inventory"]}
    for regime, value in (("N", "a"*64), ("R", "b"*64)):
        arms = report["episodes"][f"1/{regime}/exogenous"]["arms"]
        for arm in arms.values():
            attempt = attempts[arm["attempt_uid"]]
            if field == "applied_without_gear_digest":
                if regime == "R":
                    arm[field] = attempt[field] = value
            else:
                arm[field] = {"93": value}
                attempt["compact_non_gear_digest"] = screen._compact_non_gear_digest_v44(arm)
    _r14_resign_compact_proofs(report)
    with pytest.raises(ValueError, match=field):
        _replay_certificate_v44(report)


def test_r17_p0_10_live_snapshot_counts_only_contacts_through_task_stop():
    row = _row(M, [(155, 2), (188, 4)], ticks=195)
    _latch_earlier_task(row, 157)
    run, metrics = row["run"], row["metrics"]
    profile = extract_contact_profile(run)
    with pytest.raises(ValueError, match="dual-clock"):
        matrix._terminal_evidence_v44(row, profile)
    assert not matrix._reconcile_terminal_callback_v44(run, metrics)
    run["timeline"]["live_ego_snapshot_count"] = metrics["live_ego_snapshot_count"] = 1
    assert matrix._reconcile_terminal_callback_v44(run, metrics)
    arm = _arm(row)
    v4._verify_terminal_clock(arm, "E", COHORT, v44=True)
    with pytest.raises(ValueError, match="terminal clock"):
        v4._verify_terminal_clock(dict(arm, live_ego_snapshot_count=2), "E", COHORT, v44=True)
    # A second callback dated at the task stop may be delivered after the snapshot.
    run["collisions"][-1]["frame"] = 1157
    assert matrix._reconcile_terminal_callback_v44(run, metrics)
    assert _arm(row)["live_ego_snapshot_count"] == 1


@pytest.mark.parametrize("actor", [1, 2])
def test_r17_p0_11_signed_collision_partner_cannot_be_ego_or_another_role(identity_certificate_v44, actor):
    report = deepcopy(identity_certificate_v44[1])
    arm = report["episodes"][E]["arms"][M]
    profile = arm["contact_profile"]
    assert [event[1] for event in profile["raw_events"]] == ["lead", "van"]
    profile["raw_events"][1][2] = actor
    profile["raw_events_digest"] = matrix.make_packet_digest(profile["raw_events"])
    with pytest.raises(ValueError):
        screen._endpoint_callbacks_v44(arm)
    _r14_resign_compact_proofs(report)
    with pytest.raises(ValueError):
        _replay_certificate_v44(report)


def test_r17_p0_11_local_role_has_one_id_except_external():
    row = _row(M, [(115, 2), (130, 2), (148, 88), (149, 89)])
    arm = _arm(row)
    assert screen._endpoint_callbacks_v44(arm) == arm["physical_callbacks"]
    profile = arm["contact_profile"].to_dict()
    profile["raw_events"][1][2] = 4
    profile["raw_events_digest"] = matrix.make_packet_digest(profile["raw_events"])
    with pytest.raises(ValueError, match="contact profile"):
        v4.ContactProfile.from_dict(profile)
    row["run"]["collisions"][0]["other_actor_id"] = 1
    with pytest.raises(ValueError):
        extract_contact_profile(row["run"])


@pytest.mark.parametrize("empty", [True, False])
def test_r18_a1_resume_requires_positive_pass_and_pass_class(tmp_path, empty):
    row = _sealed_worker_row_v44(B, ticks=2)
    if empty:
        row, _ = _startup_attempt_v44(row, TimeoutError("CARLA RPC timeout"))
        row.update(status="PASS", attempt_class="PASS")
    else:
        row["attempt_class"] = "STARTUP_BEFORE_EXPOSURE"
    with pytest.raises(ValueError, match="invalid v4/4 PASS"):
        _r15_resume_one(tmp_path / "resume.jsonl", row)


def test_r18_a2_surviving_support_requires_complete_startup_reset(tmp_path):
    passed = _sealed_worker_row_v44(V, ticks=2)
    first, _ = _startup_attempt_v44(passed, TimeoutError("CARLA RPC timeout"))
    run = first["run"]
    for key in ("native_backend", "prior_sha256", "settings_digest", "tree_sha256"):
        del run[key]
    run["support_digest"] = "0" * 64
    with pytest.raises(ValueError, match="native_backend"):
        _r15_resume_one(tmp_path / "resume.jsonl", first, V)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="native_backend"):
        screen.reconcile_attempt_history_v4(
            [(V, first), (V, passed)], {(1, "E", V)}, attempt_manifest=_attempts([first, passed]),
            protocol_version=VERSION)


def test_r18_a2_each_reset_field_binds_run_and_row_before_first_tick():
    first, _ = _startup_attempt_v44(_sealed_worker_row_v44(V, ticks=1), TimeoutError("CARLA RPC timeout"))
    run = first["run"]
    run.update(wait_mode=run["config"]["wait_mode"], leaf_support_sha256=run["support_digest"])
    fields = ("native_backend", "prior_sha256", "settings_digest", "tree_sha256", "tree_file_sha256",
              "support_digest", "leaf_support_digest", "leaf_support_sha256", "compiled_bytecode_digest",
              "authority_mode", "wait_mode")
    matrix._verify_attempt_worker_v44(first, V)
    for key in fields:
        for source in (first, run):
            with patch.dict(source, {key: "0" * 64}), pytest.raises(ValueError):
                matrix._verify_attempt_worker_v44(first, V)
            with patch.dict(run), patch.dict(first), pytest.raises(ValueError):
                value = run[key]
                for field in fields:
                    del run[field]
                source[key] = value
                matrix._verify_attempt_worker_v44(first, V)


def test_r18_b1_verified_terminal_prefix_requires_same_missing_roles():
    left, right = (_row(n, [(155, 2)], ticks=195) for n in (M, V))
    for row in (left, right):
        _latch_earlier_task(row, 157)
    same = screen.reconstruct_direct_edge_v44(left, right)
    assert same.coupling.reason == "no_divergence"
    run = right["run"]
    run["snapshots"][160]["actors"][1]["command"]["steer"] = .01
    numerical = screen.reconstruct_direct_edge_v44(left, right)
    assert numerical.coupling.reason == "post_contact_numerical_divergence"
    assert numerical.prefix_end_applied_frame == 195
    last = run["snapshots"][-1]
    last["actors"].pop(1)
    last["missing_actor_ids"] = run["missing_actor_ids"] = [2]
    # The earlier command drift cannot hide a later structural mismatch.
    raw = screen.reconstruct_direct_edge_v44(left, right)
    assert raw.classification == "UNRESOLVED" and raw.first_mismatch_tick == 160
    assert raw.coupling.reason == "pre_divergence_physics_mismatch"
    arms = _edge_arms_v44(numerical, left, right)
    for edge in (same, numerical):
        with pytest.raises(ValueError, match="missing actor roles"):
            v4._replay_edge(edge.to_dict(), *arms, v44=True)


def test_r20_p0_03_terminal_actor_loss_after_common_contact_is_structural():
    left, right = (_sealed_worker_row_v44(n, 157) for n in (B, M))
    for row in (left, right):
        row["safe"] = False
        row["run"]["collisions"] = [dict(frame=1115, actor_id=1, other_actor_id=2,
                                         normal_impulse=[125., 0., 0.], impulse_norm=125.)]
        _finalize(row)
    _r20_lose_lead(right)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and not edge.strict_receipt["prefix_verified"]
    assert edge.coupling.reason == "pre_divergence_physics_mismatch"
    assert edge.first_mismatch_tick == edge.prefix_end_applied_frame == 157
    assert edge.strict_receipt["applied_decision_tick"] is None
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


def test_r20_p0_03_reactive_rear_command_after_contact_remains_numerical():
    left, right = (_row(n, [(115, 2)], regime="E_R") for n in (B, M))
    rear = right["run"]["snapshots"][130]["actors"][2]
    assert rear["actor_id"] == right["run"]["actors"]["rear"]
    rear["command"]["brake"] = .2
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.first_mismatch_tick == 130
    assert edge.coupling.reason == "post_contact_numerical_divergence"
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge


def test_r20_p0_03_cut_in_can_react_after_effective_frame():
    left, right = _row(B), _row(M, changes=(102,))
    for row in (left, right):
        row["mechanism"] = row["root"]["mechanism"] = "adj_cut_in"
        run = row["run"]
        run["actors"]["cut_in"] = run["actors"].pop("lead")
        _finalize(row)
    frames = right["run"]["snapshots"]
    frames[104]["actors"][1]["command"]["steer"] = .01
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "STRICT_CAUSAL" and edge.strict_receipt["effective_state_frame"] == 103
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge
    frames[103]["actors"][1]["command"]["steer"] = .01
    assert screen.reconstruct_direct_edge_v44(left, right).classification == "UNRESOLVED"


def _r20_horizon_row(name, regime):
    if name == B:
        return _row(name, [(115, 2)], regime=regime)
    row = _row(name, [(115, 2)], regime=regime, ticks=158, changes=(156,))
    _move_ego_v44(row, 157, x=55.9)
    return row


def test_r20_p0_04_shorter_arm_missing_lead_at_effect_invalidates_signed_prefix():
    left, right = (_r20_horizon_row(n, "E_R") for n in (B, M))
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.strict_receipt["effective_state_frame"] == 157
    assert v4._replay_edge(edge.to_dict(), *_edge_arms_v44(edge, left, right), v44=True) == edge
    _r20_lose_lead(left)
    raw = screen.reconstruct_direct_edge_v44(left, right)
    assert raw.classification == "UNRESOLVED" and raw.coupling.reason == "pre_divergence_physics_mismatch"
    assert v4._replay_edge(raw.to_dict(), *_edge_arms_v44(raw, left, right), v44=True) == raw
    arms = _edge_arms_v44(edge, left, right)
    with pytest.raises(ValueError, match="terminal prefix contradicts missing actor roles"):
        v4._replay_edge(edge.to_dict(), *arms, v44=True)

    panels, _, _ = _registration_panels_v44()
    receipt, _, _ = _dev_qualification_v44("discover", v4.ROSTER_V4_4, "horizon")
    assert v4.ready_for_stage_1b_registration(dict(panels, discover=receipt), selection_public_key=PUBLIC)
    episodes = dict(receipt["episodes"])
    key, = (k for k, cell in episodes.items() if cell["arms"][M]["ticks"] == 158)
    cell = episodes[key] = deepcopy(episodes[key])
    short = cell["arms"][B]
    for field in ("completed", "geometric_completed", "task_completed", "task_geometric_completed",
                  "terminal_reason", "task_terminal_reason", "terminal_actor_ids", "missing_actor_ids",
                  "missing_actor_roles"):
        short[field] = arms[0][field]
    # Losing the lead interrupts completion. Keep both noncompletion
    # disclosures consistent so only the false prefix invalidates readiness.
    diagnostics = dict(receipt["final_panel_compatibility_v4_4"],
                       observed_adverse_noncompletion=[[key, B]], original_all_arm_completion_would_reject=[[key, B]])
    changed = dict(receipt, episodes=episodes, final_panel_compatibility_v4_4=diagnostics)
    assert _resigned_discover_v44(panels, changed) == (False, ["discover.invalid_signature_or_receipt"])


def test_r18_b2_equal_actor_states_bind_departure_across_the_episode():
    rows = {n: _row(n, [(114, 2)], departure=140) for n in (B, B5, V)}
    rows[M] = _row(M, [(114, 2)], changes=(128,))
    cell = _cell(rows)
    assert cell["candidate_post_contact_departure_veto"]
    arms = cell["arms"]
    assert arms[B]["physical_evidence_digest"] == arms[V]["physical_evidence_digest"]
    arms[V]["first_illegal_applied_frame"] = 128
    assert not v4._departure_v44(cell, dict(incremental_atoms=()))["candidate_post_contact_departure_veto"]
    with pytest.raises(ValueError, match="legality chronology"):
        v4.evaluate_episode_joint_containment_v44(E, cell)
    # The live actor tape alone still binds the departure when observations differ.
    arms[V].update(physical_evidence_digest="0" * 64, observation_feedback_digest="1" * 64)
    with pytest.raises(ValueError, match="legality chronology"):
        v4._verify_shared_commitments_v44(arms, {})


@pytest.mark.parametrize("extended", [False, True])
def test_r18_b3_shared_braking_and_observations_have_zero_paired_cost(extended):
    options = dict(ticks=195, hits=[(155, 2)]) if extended else {}
    left = _row(B, regime="N", changes=(20,), **options)
    right = _row(V, regime="N", changes=(20, 157) if extended else (20,), **options)
    if extended:
        for row in (left, right):
            _latch_earlier_task(row, 157)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    base, trial = _edge_arms_v44(edge, left, right)
    burden = telemetry.paired_observed_horizon_burden_diagnostics(left, right, use_task_horizon=True)
    burden["full_horizon_scalar"] = burden["paired_observed_horizon_burden"]
    assert burden["legacy_profile_burden"] == burden["full_horizon_scalar"] == 0.
    v4._replay_burden(burden, base, trial, amended=True, v44=True)
    cost = 10 / 157
    for values, reason in ((dict(C_brake=cost, legacy_brake_sum=10., legacy_effort=cost), "effort"),
                           (dict(C_steer=cost, legacy_steer_sum=10., legacy_effort=cost), "effort"),
                           (dict(C_progress=cost, legacy_speed_deficit=cost), "speed deficit")):
        forged = dict(burden, full_horizon_scalar=cost, paired_observed_horizon_burden=cost,
                      legacy_profile_burden=cost, **values)
        with pytest.raises(ValueError, match=reason):
            v4._replay_burden(forged, base, trial, amended=True, v44=True)


@pytest.mark.parametrize("tick", [50, 194])
def test_r19_p0_03_missing_lead_matches_through_effective_frame_only(tick):
    left = _row(M, [(155, 2)], ticks=195)
    right = _row(V, [(155, 2)], ticks=195, changes=(tick,))
    for row in (left, right):
        _latch_earlier_task(row, 157)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.strict_receipt["prefix_verified"] and edge.prefix_end_applied_frame == tick
    assert edge.strict_receipt["effective_state_frame"] == tick + 1
    run = right["run"]
    last = run["snapshots"][-1]
    last["actors"].pop(1)
    last["missing_actor_ids"] = run["missing_actor_ids"] = [2]
    raw = screen.reconstruct_direct_edge_v44(left, right)
    arms = _edge_arms_v44(edge, left, right)
    if tick == 194:
        assert raw.classification == "UNRESOLVED" and not raw.strict_receipt["prefix_verified"]
        with pytest.raises(ValueError, match="missing actor roles"):
            v4._replay_edge(edge.to_dict(), *arms, v44=True)
    else:
        assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == raw == edge


def _r19_replay_burden(left, right):
    base, trial = _edge_arms_v44(screen.reconstruct_direct_edge_v44(left, right), left, right)
    burden = telemetry.paired_observed_horizon_burden_diagnostics(left, right, use_task_horizon=True)
    burden["full_horizon_scalar"] = burden["paired_observed_horizon_burden"]
    v4._replay_burden(burden, base, trial, amended=True, v44=True)
    return base, trial, burden


def test_r19_p0_04_identical_approach_cannot_be_charged_for_later_braking():
    base, trial, burden = _r19_replay_burden(_row(B, regime="N"), _row(V, regime="N", changes=range(90, 115)))
    assert burden["legacy_brake_sum"] == 0. and burden["post_prehistory_brake_sum"] == 10.
    shifted = dict(burden, legacy_brake_sum=10., post_prehistory_brake_sum=0.,
                   legacy_effort=10 / 157, legacy_profile_burden=10 / 157)
    for field in ("compact_non_gear_prefixes", "compact_applied_prefixes"):
        assert base[field]["90"] == trial[field]["90"]
        # Either proof suffices on its own.
        with patch.dict(base, {field: {}}), pytest.raises(ValueError, match="effort"):
            v4._replay_burden(shifted, base, trial, amended=True, v44=True)


@pytest.mark.parametrize("tick, window", [(69, "legacy"), (156, "post_prehistory")])
def test_r19_p0_04_only_one_differing_control_fits_in_window(tick, window):
    for control, limit in (("brake", 1.), ("steer", 2.)):
        left, right = _row(B, regime="N"), _row(V, regime="N", changes=(tick,) if control == "brake" else ())
        if control == "steer":
            # A steer-only difference must have no first-brake event.
            for key in ("u_applied", "u_selected"):
                left["run"]["decisions"][tick]["receipt"][key]["steer"] = -1.
                right["run"]["decisions"][tick]["receipt"][key]["steer"] = 1.
            for row in (left, right):
                _finalize(row)
        base, trial, burden = _r19_replay_burden(left, right)
        for amount in (limit, limit + .01):
            cost = amount / 157
            effort = cost if window == "legacy" else 0.
            changed = dict(burden, C_brake=0., full_horizon_scalar=cost, paired_observed_horizon_burden=cost,
                           legacy_brake_sum=0., post_prehistory_brake_sum=0.,
                           legacy_effort=effort, legacy_profile_burden=effort)
            changed["C_" + control] = cost
            changed[f"{window}_{control}_sum"] = amount
            with nullcontext() if amount == limit else pytest.raises(ValueError, match="effort"):
                v4._replay_burden(changed, base, trial, amended=True, v44=True)


def test_r19_p0_04_observation_at_156_finishes_only_the_legacy_speed_window():
    left = _row(B, regime="N", ticks=158)
    right = _row(V, regime="N", ticks=158, changes=(156,))
    for row, speed in ((left, 26.), (right, 0.)):
        run = row["run"]
        # Keep the task live until frame 158. Only observation 157 differs.
        for i in range(len(run["decisions"])):
            _move_ego_v44(row, i, x=55.75 * i / 157)
        run["snapshots"][157]["actors"][0]["vx"] = speed
        run["decisions"][157]["observation"]["ego"]["speed_mps"] = speed
        _finalize(row)
    base, trial, burden = _r19_replay_burden(left, right)
    assert base["compact_observation_prefixes"]["156"] == trial["compact_observation_prefixes"]["156"]
    assert burden["C_progress"] == 2 / 158 and burden["legacy_speed_deficit"] == 0.
    forged = dict(burden, legacy_speed_deficit=1 / 157, legacy_profile_burden=1 / 157)
    with pytest.raises(ValueError, match="speed deficit"):
        v4._replay_burden(forged, base, trial, amended=True, v44=True)


def _r20_brake_burden(burden, pre, post):
    cost = (pre + post) / burden["paired_ticks"]
    scalar = burden["C_progress"] + cost + burden["C_steer"]
    effort = (pre * telemetry.DT + burden["legacy_steer_sum"] * telemetry.DT) / (157 / telemetry.HZ)
    return dict(burden, C_brake=cost, legacy_brake_sum=pre, post_prehistory_brake_sum=post,
                legacy_effort=effort, legacy_profile_burden=burden["legacy_speed_deficit"] + effort,
                full_horizon_scalar=scalar, paired_observed_horizon_burden=scalar)


def test_r20_p0_05_six_arm_identical_trials_cannot_flip_discover_pass_55():
    roster = v4.ROSTER_V4_4 + ("V4.2",)
    receipt, _, _ = _dev_qualification_v44("discover", roster, "burden")
    families = receipt["root_families"]
    limits = v4._compact_limits_v43(dict(selection_manifest=_manifest(), protocol_version=VERSION),
                                    "discover", families)
    ledger = v4._replay_ledger(receipt, "discover", families, roster, limits)
    assert not receipt["Pass_55"] and receipt["status"] == v4._STOP
    for cell in ledger.values():
        if cell["regime"] == "N":
            arms = cell["arms"]
            assert arms[V]["physical_evidence_digest"] == arms["V4.2"]["physical_evidence_digest"]
            assert cell["burden"]["legacy_brake_sum"] == cell["v42_comparator_burden"]["legacy_brake_sum"] == 10.
            cell["burden"] = _r20_brake_burden(cell["burden"], 7., 0.)
    score = v4._score(ledger, "discover", expected_roots=families, protocol_version=VERSION)
    assert score["Pass_55"] and score["status"] == v4._QUALIFIED
    forged = dict(receipt, episodes=v4._serialize(ledger), **score)
    with pytest.raises(ValueError, match="shared burden"):
        v4._replay_ledger(forged, "discover", families, roster, limits)
    panels, _, _ = _registration_panels_v44(roster)
    assert _resigned_discover_v44(panels, forged) == (False, ["discover.invalid_signature_or_receipt"])


def test_r20_p0_05_full_comparator_digest_matches_longer_candidate_prefix():
    baseline = _row(B, regime="N")
    candidate = _row(V, regime="N", ticks=158, changes=(40, 111, 157))
    _move_ego_v44(candidate, 157, x=55.75)
    comparator = _row("V4.2", regime="N", changes=(40, 111))
    base, trial, burden = _r19_replay_burden(baseline, candidate)
    other = _arm(comparator)
    assert "compact_non_gear_prefixes" not in other
    assert trial["compact_non_gear_prefixes"]["157"] == other["applied_without_gear_digest"]
    _, _, comparison = _r19_replay_burden(baseline, comparator)
    cell = dict(regime="N", arms={B: base, V: trial, "V4.2": other},
                burden=burden, v42_comparator_burden=comparison)
    ledger = {"1/N/exogenous": cell}
    v4._verify_shared_burden_v44(ledger, V)
    cell["burden"] = _r20_brake_burden(burden, .4, .2)
    with pytest.raises(ValueError, match="shared burden"):
        v4._verify_shared_burden_v44(ledger, V)


def test_r20_p0_05_receipt_wide_equal_tapes_bind_effort_and_speed():
    template, _ = _dev_template_v44("N", "burden")
    arms = {n: template["arms"][n] for n in (B, V)}
    burden = template["burden"]
    first = dict(regime="N", arms=arms, burden=burden)
    second = dict(first, regime="R")
    ledger = {"1/N/exogenous": first, "2/R/exogenous": second}
    v4._verify_shared_burden_v44(ledger, V)
    second["burden"] = _r20_brake_burden(burden, 7., 0.)
    with pytest.raises(ValueError, match="shared burden"):
        v4._verify_shared_burden_v44(ledger, V)
    second["burden"] = dict(burden, C_progress=.01, legacy_speed_deficit=.01)
    with pytest.raises(ValueError, match="shared burden"):
        v4._verify_shared_burden_v44(ledger, V)
    second["arms"] = {B: arms[B], V: dict(arms[V], observation_feedback_digest="a" * 64)}
    v4._verify_shared_burden_v44(ledger, V)


def test_r20_p0_05_unequal_trial_horizons_still_share_both_legacy_windows():
    baseline = _row(B, regime="N", ticks=159)
    left = _row(V, regime="N", ticks=158, changes=(40,))
    right = _row("V4.2", regime="N", ticks=159, changes=(40, 156))
    for row in (baseline, left, right):
        for i, frame in enumerate(row["run"]["snapshots"][:-1]):
            _move_ego_v44(row, i, x=min(55., frame["actors"][0]["x"]))
    right["run"]["snapshots"][157]["actors"][0]["vx"] = 0.
    right["run"]["decisions"][157]["observation"]["ego"]["speed_mps"] = 0.
    trial, comparator = _edge_arms_v44(screen.reconstruct_direct_edge_v44(left, right), left, right)
    base, _, a = _r19_replay_burden(baseline, left)
    _, _, b = _r19_replay_burden(baseline, right)
    assert a["C_progress"] != b["C_progress"] and a["C_brake"] != b["C_brake"]
    cell = dict(regime="N", arms={B: base, V: trial, "V4.2": comparator}, burden=a, v42_comparator_burden=b)
    ledger = {"1/N/exogenous": cell}
    v4._verify_shared_burden_v44(ledger, V)
    cell["v42_comparator_burden"] = _r20_brake_burden(b, .2, .4)
    with pytest.raises(ValueError, match="legacy_brake_sum"):
        v4._verify_shared_burden_v44(ledger, V)
    cell["v42_comparator_burden"] = dict(b, legacy_speed_deficit=1 / 157)
    with pytest.raises(ValueError, match="legacy_speed_deficit"):
        v4._verify_shared_burden_v44(ledger, V)


@pytest.mark.parametrize("tick", [40, 70])
def test_r20_p0_06_earlier_trial_brake_requires_positive_effort(tick):
    base, trial, burden = _r19_replay_burden(_row(B, regime="N", start=2000),
                                            _row(V, regime="N", changes=(tick,)))
    assert base["ego_brake_frame"] is None and trial["ego_brake_frame"] == 1000 + tick
    with pytest.raises(ValueError, match="positive effort"):
        v4._replay_burden(_r20_brake_burden(burden, 0., 0.), base, trial, True, v44=True)
    with pytest.raises(ValueError, match="identical command prefix"):
        v4._replay_burden(burden, dict(base, ego_brake_frame=2000 + tick - 1), trial, True, v44=True)
    for bad in (999, 1157):
        with pytest.raises(ValueError, match="brake clock"):
            v4._replay_burden(burden, base, dict(trial, ego_brake_frame=bad), True, v44=True)


@pytest.mark.parametrize("extension", [False, True])
def test_r20_p0_06_pre_onset_brake_cap_uses_only_differing_paired_ticks(extension):
    options = dict(ticks=195, hits=[(155, 2)]) if extension else {}
    left = _row(B, regime="N", **options)
    right = _row(V, regime="N", changes=(170,) if extension else (), **options)
    for step in right["run"]["decisions"][40:157]:
        for key in ("u_applied", "u_selected"):
            step["receipt"][key]["brake"] = .01
    _finalize(right)
    if extension:
        for row in (left, right):
            _latch_earlier_task(row, 157)
    base, trial, burden = _r19_replay_burden(left, right)
    assert burden["legacy_brake_sum"] == pytest.approx(.30)
    assert burden["post_prehistory_brake_sum"] == pytest.approx(.87)
    for pre, post in ((.31, .87), (.30, .88)):
        with pytest.raises(ValueError, match="effort"):
            v4._replay_burden(_r20_brake_burden(burden, pre, post), base, trial, True, v44=True)


def test_r18_p2_unresolved_failure_clock_binds_without_first_mismatch():
    left, right = _row(M), _row(V, changes=(9,))
    left["run"]["decisions"][2]["feedback_state"] = {"gear": 4}
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.classification == "UNRESOLVED" and edge.prefix_end_applied_frame == 9
    forged = dict(edge.to_dict(), first_mismatch_tick=None)
    forged["strict_receipt"]["coupling_failure_tick"] = 10
    with pytest.raises(ValueError, match="outside matched command prefix"):
        DirectEdgeEvidenceV4.from_dict(historical._redigest(forged))


@pytest.mark.parametrize("policy", [None, 125, 156])
def test_r21_f1_feedback_drift_does_not_end_structural_scan(policy):
    left, right = (_row(n, [(115, 2)]) for n in (M, V))
    _r9_feedback(right, obs=116, policy=policy)
    edge = screen.reconstruct_direct_edge_v44(left, right)
    assert edge.coupling.reason == "post_contact_numerical_divergence" and edge.prefix_end_applied_frame == 116
    _r20_lose_lead(right)
    raw = screen.reconstruct_direct_edge_v44(left, right)
    arms = _edge_arms_v44(edge, left, right)
    if policy == 125:
        assert v4._replay_edge(edge.to_dict(), *arms, v44=True) == raw == edge
    else:
        assert raw.coupling.reason == "pre_divergence_physics_mismatch"
        with pytest.raises(ValueError, match="missing actor roles"):
            v4._replay_edge(edge.to_dict(), *arms, v44=True)


def test_r21_f2_no_divergence_binds_both_terminal_poses_and_clocks(identity_certificate_v44):
    cell = identity_certificate_v44[0][E]
    edge = cell["edges"]["emergency_to_candidate"]
    left, right = (cell["arms"][n] for n in (M, V))
    assert edge.coupling.reason == "no_divergence" and left["ego_brake_frame"] != right["ego_brake_frame"]
    pos = screen.PRE_DIVERGENCE_PHYSX_TOLERANCE_V44["ego"]["pos_m"]
    limit = hypot(pos, pos) + 1e-6
    for field in ("route_position_m", "task_route_position_m"):
        assert left[field] == 57.
        for delta in (limit - 1e-8, limit + 1e-8, .1, float("nan")):
            changed = dict(right, **{field: left[field] + delta})
            with nullcontext() if delta < limit else pytest.raises(ValueError, match="retained terminal positions"):
                v4._replay_edge(edge.to_dict(), left, changed, v44=True)
    for field in ("route_lateral_m", "task_route_lateral_m"):
        with pytest.raises(ValueError, match="retained terminal positions"):
            v4._replay_edge(edge.to_dict(), left, dict(right, **{field: float("nan")}), v44=True)
    for change in (dict(task_terminal_tick=156), dict(ego_brake_frame=None)):
        with pytest.raises(ValueError, match="no divergence contradicts"):
            v4._replay_edge(edge.to_dict(), left, dict(right, **change), v44=True)


def test_r22_p0_05_no_divergence_across_nearest_waypoint_transition():
    doc = _manifest()["exclusion_sources"]["dev_criticality_v1"]
    root = v4._roots(doc, "dev_criticality")["30"]
    geometry = matrix._route_geometry_v43(dict(root=root, run={}))
    points, path, reference = geometry
    speed = root["criticality_profile"]["ego_speed_mps"]
    yaw = 162.54742431640625
    heading = radians(yaw)
    rows = [_row(n, root_id=30) for n in (M, V)]
    for row, x, index in zip(rows, (483.09552001953125, 483.0954895019531), (35, 36)):
        row["root"] = root
        run = row["run"]
        run["reference_m"] = reference
        # Identical approach to the midpoint of waypoints 35 and 36.
        for i, step in enumerate(run["decisions"]):
            station = (35.5 - 9) * 5. - (len(run["decisions"]) - i) * speed * .05
            _, (px, py, pz) = matrix._ego_station(points, station)
            state = run["snapshots"][i]["actors"][0]
            state.update(x=px, y=py, z=pz+.5, yaw=yaw, vx=speed*cos(heading), vy=speed*sin(heading))
            route = _observed_route_v44(geometry, state)
            step["observation"]["ego"].update(_observed_lane_v44(geometry, state), speed_mps=speed,
                                              yaw_rad=heading, speed_limit_mps=speed,
                                              curvature_inv_m=_observed_curvature_v44(route))
            step["observation"]["route_waypoints_local"] = route
        terminal = run["snapshots"][-1]["actors"][0]
        terminal.update(x=x, y=5080.3837890625, z=370.2488708496094, yaw=yaw,
                        vx=speed*cos(heading), vy=speed*sin(heading))
        assert matrix._snapshot_route_v43(geometry, terminal)[3] is path[index]
        _finalize(row)

    edge = screen.reconstruct_direct_edge_v44(*rows)
    assert edge.coupling.reason == "no_divergence"
    left, right = _edge_arms_v44(edge, *rows)
    for field in ("route_lateral_m", "task_route_lateral_m"):
        assert abs(left[field] - right[field]) == pytest.approx(.00041492, abs=1e-8)
    assert v4._replay_edge(edge.to_dict(), left, right, v44=True) == edge


def test_r21_f3_f5_shared_costs_bind_independent_command_and_observation_tapes():
    doc = _manifest()
    roots = v4._roots(doc["exclusion_sources"]["dev_criticality_v1"], "dev_criticality")
    limits = v4._compact_limits_v43(dict(selection_manifest=doc, protocol_version=VERSION),
                                    "dev_criticality", v4._families(roots))
    assert all(limits[uid][3] == root["criticality_profile"]["ego_speed_mps"] for uid, root in roots.items())
    first, second = (next(uid for uid in roots if limits[uid][3] == speed) for speed in (13., 16.))
    template, _ = _dev_template_v44("N", "burden")
    base, trial = (template["arms"][n] for n in (B, V))
    a = dict(regime="N", arms={B: base, V: trial}, burden=template["burden"])
    b = dict(a, arms={B: base, V: dict(trial, applied_without_gear_digest="a" * 64)})
    ledger = {first + "/N/exogenous": a, second + "/N/exogenous": b}
    for field in ("C_progress", "legacy_speed_deficit"):
        b["burden"] = dict(a["burden"], **{field: 1e-14})
        v4._verify_shared_burden_v44(ledger, V, limits)
        with pytest.raises(ValueError, match=field):
            v4._verify_shared_burden_v44(ledger, V)
    changed = dict(a["burden"], legacy_brake_sum=a["burden"]["legacy_brake_sum"] - 1e-14)
    with pytest.raises(ValueError, match="legacy_brake_sum"):
        v4._verify_shared_burden_v44({first + "/N/exogenous": dict(template, v42_comparator_burden=changed)}, V)


def test_r21_f4_brake_onset_propagates_through_sparse_command_components():
    arms = {n: _arm(_row(n, changes=(tick,))) for n, tick in ((B, 40), (P, 50), (V, 60))}
    # Only the parent connects B0 to the trial. It has no retained brake clock.
    del arms[P]["ego_brake_frame"]
    for n in (P, V):
        arms[n]["compact_applied_prefixes"] = {"45": "a" * 64}
    v4._verify_shared_commitments_v44(arms, {(B, P): 40})
    with pytest.raises(ValueError, match="first brake"):
        v4._verify_shared_commitments_v44(arms, {(B, P): 41})
    with pytest.raises(ValueError, match="brake clock"):
        v4._verify_shared_commitments_v44({V: dict(arms[V], ego_brake_frame=1157)}, {})


def test_r21_f4_repeated_tapes_bind_brakes_across_signed_episodes(identity_certificate_v44):
    report = deepcopy(identity_certificate_v44[1])
    # Each comparison within N remains consistent. The other regimes still have no brake on this tape.
    for arm in report["episodes"]["1/N/exogenous"]["arms"].values():
        arm["ego_brake_frame"] = arm["observation_start_frame"] + 40
    _r14_resign_compact_proofs(report)
    with pytest.raises(ValueError, match="first brake across shared"):
        _replay_certificate_v44(report)


@pytest.mark.parametrize("field", ["compact_applied_prefixes", "compact_non_gear_prefixes"])
def test_r21_f4_repeated_prefix_excludes_the_command_at_its_end(field):
    a, b = (_arm(_row(n, changes=(tick,), start=start)) for n, tick, start in ((B, 40, 1000), (M, 50, 2000)))
    ledger = {E: dict(arms={B: a}), "2/R/exogenous": dict(arms={M: b})}
    a[field] = b[field] = {"40": "a" * 64}
    v4._verify_shared_brakes_v44(ledger)
    b["ego_brake_frame"] = 2039
    with pytest.raises(ValueError, match=field):
        v4._verify_shared_brakes_v44(ledger)


@pytest.mark.parametrize("ticks,steer", [(69, .1), (70, 0.), (157, 0.)])
def test_r21_f5_producer_effort_is_exact_across_approach_boundary(ticks, steer):
    left = _row(B, regime="N")
    right = _row(V, [(4, 2)] if ticks < 157 else (), regime="N", ticks=ticks, changes=range(9))
    for i, step in enumerate(right["run"]["decisions"][:9]):
        for field in ("u_applied", "u_selected"):
            step["receipt"][field].update(brake=1. if i < 8 else .63500000000045, steer=steer)
    if ticks < 157:
        _r20_lose_lead(right)
    else:
        _r9_feedback(right, obs=40, policy=None)
        _finalize(right)
    base, trial, burden = _r19_replay_burden(left, right)
    b0, s0 = burden["legacy_brake_sum"], burden["legacy_steer_sum"]
    assert b0 == 8.63500000000045
    assert burden["legacy_effort"] == (b0 * telemetry.DT + s0 * telemetry.DT) / (157 / telemetry.HZ)
    for field in ("C_brake", "C_steer"):
        changed = dict(burden, **{field: burden[field] + 1e-14})
        with pytest.raises(ValueError, match="effort"):
            v4._verify_effort_sums(changed, ticks, exact_legacy_effort=True)
    if ticks == 157:
        assert burden["legacy_profile_burden"] == .055000000000002866 > .055
        shaved = dict(burden, legacy_effort=.055, legacy_profile_burden=.055)
        v4._replay_burden(shaved, base, trial, True)  # Historical /3 tolerance.
        with pytest.raises(ValueError, match="effort"):
            v4._replay_burden(shaved, base, trial, True, v44=True)
        changed = dict(burden, legacy_speed_deficit=1e-14, legacy_profile_burden=burden["legacy_effort"] + 1e-14)
        with pytest.raises(ValueError, match="equal horizons"):
            v4._replay_burden(changed, base, trial, True, v44=True)


def test_r21_f6_missing_lead_does_not_hide_terminal_lane_departure():
    row = _row(V, [(115, 2)])
    row["run"]["snapshots"][-1]["actors"][0]["y"] = 3.
    row["metrics"]["legal"] = False
    _r20_lose_lead(row)
    arm = _arm(row)
    assert arm["missing_actor_roles"] == ["lead"] and arm["first_illegal_applied_frame"] == 157
    v4._verify_compact_lateral_bounds_v44(arm, arm["contact_profile"], 3.5)
    arm.update(first_illegal_applied_frame=None, max_lane_excess_post_contact_m=0.)
    with pytest.raises(ValueError, match="terminal lateral offset"):
        v4._verify_compact_lateral_bounds_v44(arm, arm["contact_profile"], 3.5)


@pytest.mark.parametrize("tick", [69, 156])
def test_r21_f7_baseline_onset_excludes_extra_braking_even_below_tolerance(tick):
    base, trial, burden = _r19_replay_burden(_row(B, regime="N", changes=(tick,)), _row(V, regime="N"))
    assert burden["C_brake"] == 0. and trial["ego_brake_frame"] is None
    for extra in (.01, 1e-14):
        pre, post = (extra, 0.) if tick < 70 else (0., extra)
        with pytest.raises(ValueError, match="effort"):
            v4._replay_burden(_r20_brake_burden(burden, pre, post), base, trial, True, v44=True)


def test_r21_f8_short_comparator_pays_missing_speed_penalty_beyond_paired_progress():
    right = _row("V4.2", [(115, 2)], regime="N", ticks=156, changes=(40,))
    _r20_lose_lead(right)
    base, trial, burden = _r19_replay_burden(_row(B, regime="N"), right)
    assert burden["legacy_speed_deficit"] == 1 / 157
    for progress in (0., .01):
        deficit = progress * (156 / 157.)
        scalar = progress + burden["C_brake"]
        changed = dict(burden, C_progress=progress, legacy_speed_deficit=deficit,
                       legacy_profile_burden=deficit + burden["legacy_effort"],
                       full_horizon_scalar=scalar, paired_observed_horizon_burden=scalar)
        with pytest.raises(ValueError, match="mandatory penalty"):
            v4._replay_burden(changed, base, trial, True, v44=True)
    floor = telemetry.DT / 16. / (157 / telemetry.HZ)
    stopped = dict(burden, legacy_speed_deficit=floor, legacy_profile_burden=floor + burden["legacy_effort"])
    v4._replay_burden(stopped, base, trial, True, v44=True, v_ref=16.)
    with pytest.raises(ValueError, match="mandatory penalty"):
        v4._replay_burden(stopped, base, trial, True, v44=True)


@pytest.mark.parametrize("kind,fault,error", [
    ("physx", "retained", "observed route waypoint disagrees with snapshot at frame 1001"),
    ("physx", "mismatch", "observed route waypoint disagrees with snapshot at frame 1002"),
    ("physx", "empty", "empty forward window"),
    ("physx", "ego_box_yaw_rad", "invalid observed lane or ego box geometry"),
    ("physx", "curvature_inv_m", "observed curvature disagrees with route at frame 1002"),
    ("physx", "speed_limit_mps", "observed speed limit disagrees with scenario at frame 1002"),
    ("infra", "retained", "observed route waypoint disagrees with snapshot at frame 1001"),
])
def test_r24_p0_01_interrupted_observations_bind_snapshots(tmp_path, kind, fault, error):
    ref, passed = (_sealed_worker_row_v44(name, 3) for name in (B, M))
    row, exc = _r8_interruption(passed, ref, kind)
    row["attempt_index"] = 1
    assert matrix._failed_attempt_v44(row, exc, None, SimpleNamespace(failed=False))
    with _synthetic_producer_clock():
        reference, records = _attempts([ref]), _attempts([row, passed])
    finish, run = records[1], row["run"]
    if fault in ("retained", "mismatch"):
        tick = 1 if fault == "retained" else 2
        run["snapshots"][tick]["actors"][0]["x"] += .2
    else:
        evidence = run["pre_divergence_ref"]
        obs = evidence["mismatch_observation"]
        ego = obs["ego"] if fault == "empty" else dict(obs["ego"], **{fault: .2})
        route = [] if fault == "empty" else obs["route_waypoints_local"]
        altered = make_step(obs["decision_ns"], ego, [], [], [], route, [])
        evidence["mismatch_observation"] = altered
        key = "pre_divergence_mismatch_obs_digest"
        row[key] = finish[key] = canonical_digest(altered)
    rejected = deepcopy(row)
    assert not matrix._failed_attempt_v44(rejected, exc, None, SimpleNamespace(failed=False))
    assert rejected["status"] == "FAIL" and ("FAIL", rejected["attempt_class"]) not in matrix._RETRY_BUDGETS_V44

    # Rebuild all commitments so replay has to check the observations independently.
    chain = matrix._tape_checkpoints_v44(run)
    row["checkpoint"] = chain[-1]
    with pytest.raises(ValueError, match=error):
        _attempts([row])
    _reseal_attempt(finish, checkpoints=chain, checkpoint_digest=chain[-1]["sha256"],
                    checkpoint_chain_digest=canonical_digest([cp["sha256"] for cp in chain]),
                    row_digest=matrix.make_packet_digest(row))
    with pytest.raises(ValueError, match=error):
        matrix._AttemptManifestV4(records).verify(row, finish["row_digest"], worker_role=M)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match=error):
        screen.reconcile_attempt_history_v4([ref, row, passed], {(1, "E", B), (1, "E", M)},
                                            attempt_manifest=[reference, records], protocol_version=VERSION)
    with pytest.raises(ValueError, match=error):
        _r15_resume_one(tmp_path / "resume.jsonl", row, M, events=records[:2])


@pytest.mark.parametrize("kind", ["physx", "infra", "startup"])
def test_r24_p0_01_nonpass_registered_root_on_resume_and_aggregation(tmp_path, kind):
    ref, passed = (_sealed_worker_row_v44(name, 3) for name in (B, M))
    row = _tierl_discard(passed, ref, kind=kind)
    root = passed["root"]
    path = tmp_path / "resume.jsonl"
    assert not _r15_resume_one(path, row, M, expected_roots={1: root})[0]
    if kind == "startup":
        row["root"].update(criticality_stratum="S1", criticality_profile=dict(matrix.criticality.STRATA["S1"]))
    else:
        # Keep every observed forward window identical while substituting the registered corridor.
        row["root"]["route"][-1][1] += .2
    with pytest.raises(ValueError, match="unregistered v4/4 attempt scenario"):
        _r15_resume_one(path, row, M, expected_roots={1: root})
    reg = dict(protocol_version=VERSION, follower_cohort=COHORT,
               active_seals={n: canonical_digest(n) for n in v4.ROSTER_V4_4})
    with _synthetic_producer_clock():
        manifests = [_attempts([ref]), _attempts([row, passed])]
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="unregistered v4/4 attempt scenario"):
        v4._collect(reg, "discover", {"1": root}, [row, ref, passed], attempt_manifest=manifests)
    with pytest.raises(screen.InvalidAttemptHistoryV4, match="inconsistent v4/4 attempt scenario"):
        screen.reconcile_attempt_history_v4([passed, row, ref], {(1, "E", B), (1, "E", M)},
                                            attempt_manifest=manifests, protocol_version=VERSION)


@pytest.mark.parametrize("window,change,error", [
    ("straight", dict(curvature_inv_m=.2), "observed curvature"),
    ("short", dict(curvature_inv_m=.2), "observed curvature"),
    ("straight", dict(speed_limit_mps=5.), "observed speed limit"),
    ("straight", dict(yaw_rad=.2), "observed yaw"),
    ("straight", dict(geometry_source="perception"), "observed map geometry"),
    ("straight", dict(geometry_valid=False), "observed map geometry"),
    ("short", {}, None),
    ("curved", dict(red_light_stop_dist_m=25.), None),
])
def test_r24_frozen_pass_binds_producer_fields(tmp_path, window, change, error):
    # The frozen worker authenticates the changed packet and its actual command.
    step = _wire_step_v44(0)
    route = step["route_waypoints_local"]
    if window == "short":
        route = route[:2]
    elif window == "curved":
        route[2][1] = .5
        step["ego"]["curvature_inv_m"] = atan2(.5, 5.) / 5.
    packet = make_step(0, dict(step["ego"], **change), [], [], [], route, [])
    row = _sealed_worker_row_v44(B, 1, step_at=lambda tick: packet)
    root = row["root"]
    if window == "short":
        for key in ("route", "rotations", "lane_widths"):
            root[key] = root[key][:12]  # End at x=10 m, leaving two points ahead of launch.
    elif window == "curved":
        root["route"][12][1] = .5
    reg = _register_b0_pass_v44(row)
    with pytest.raises(ValueError, match=error + ".*1000") if error else nullcontext():
        v4._arm_evidence(matrix, reg, B, row, root, "E")
    with pytest.raises(ValueError, match=error + ".*1000") if error else nullcontext():
        _r15_resume_one(tmp_path / "resume.jsonl", row, expected_roots={1: root})


def test_r24_raw_pass_cannot_add_an_unregistered_speed_profile(tmp_path):
    step = _wire_step_v44(0)
    packet = make_step(0, dict(step["ego"], speed_limit_mps=15.), [], [], [], step["route_waypoints_local"], [])
    row = _sealed_worker_row_v44(B, 1, step_at=lambda tick: packet)
    reg = _register_b0_pass_v44(row)
    registered = deepcopy(row["root"])
    row["root"].update(criticality_stratum="S1", criticality_profile=dict(matrix.criticality.STRATA["S1"]))
    assert matrix._root_physics(row["root"])["ego_speed_mps"] == packet["ego"]["speed_limit_mps"]
    with pytest.raises(ValueError, match="unregistered v4/4 attempt scenario"):
        v4._arm_evidence(matrix, reg, B, row, registered, "E")
    with pytest.raises(ValueError, match="unregistered v4/4 attempt scenario"):
        _r15_resume_one(tmp_path / "resume.jsonl", row, expected_roots={1: registered})


def test_r24_observation_numbers_are_typed_and_finite():
    row = _row(B)
    profile = extract_contact_profile(row["run"])
    ego = row["run"]["decisions"][0]["observation"]["ego"]
    for key in ("yaw_rad", "curvature_inv_m", "speed_limit_mps"):
        for value in (None, False, float("nan"), float("inf"), ego[key] + 2e-12):
            with patch.dict(ego, {key: value}), pytest.raises(ValueError, match="observed .*1000"):
                matrix._terminal_evidence_v44(row, profile)


def test_r24_receipt_only_and_confirmed_timeout_keep_pre_drive_brake_clock():
    van, lead = SimpleNamespace(id=4), SimpleNamespace(id=2)
    episode = SimpleNamespace(run=dict(origin_m=0.), frame=1000, ego=SimpleNamespace(), path=[],
                              observe=lambda: (_wire_step_v44(0), {2}), position=lambda actor: (78., 0.))

    def drive(step, target_velocities):
        episode.frame += 1
        return dict(u_applied=dict(brake=.2))

    episode.drive = drive
    with (patch.object(matrix, "_setup", return_value=(van, lead)),
          patch.object(matrix, "_hazard", return_value=[]),
          patch.object(matrix, "_lane_footprint", return_value=(0., True))):
        matrix._rollout(episode, dict(mechanism="lead_hard_brake"), "N", "exogenous")
    assert "decisions" not in episode.run
    assert episode.run["timeline"]["ego_brake_frame"] == 1000
    failed, _ = _confirmed_braking_timeout_v44()
    assert failed["run"]["timeline"]["ego_brake_frame"] == 1000
