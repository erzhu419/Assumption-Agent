"""Turn 17 adversarial cases for the prospective fourth overlay adjudicator.

The last case is the full signed integration ladder. The others use compact
fixtures, the committed receipts or an in-memory CARLA callback stream.
"""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hegel_contingency import certification as cert, overlay_screen as screen, overlay_v4 as v4
from hegel_contingency import tree_promotion as promotion, tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import contact_censoring_metadata, extract_contact_profile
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


def _manifest():
    return json.loads((DOCS / "turn16_receipts/t16_stage1b_manifest_v4_2.json").read_bytes())


def test_t17_01_historical_digests_and_v43_verdicts_reproduce():
    expected = {
        "V2": "a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c",
        "V3": "ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051",
        "V4": "8da8fc898eb26e4f7f40a6b1eeb87e9ce1124a0f6d389fb284977c8180d3e478",
        "V4_2": "4121526e0cd4d0a99e62d20bf7bd1a2f09a6dc889fb9f5ee6c962659f5a04e7e",
        "V4_3": "52db1e6aeb75e2d8fc0e23a65a455c863a00b1398abed2d9bac0cb8174322a3d",
        "V4_4": "6ad9824c5557317d3c426c0129382da6c6fdca5fa8b5299318c83bcbe74d92d7",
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


def _row(name, hits=(), *, regime="E", ticks=157, changes=(), delay=0, departure=None,
         start=1000, scene=False, family="family", root_id=1):
    """Straight corridor. The box is 1 m wide on either side of its centre."""
    row = historical._row(start, hits, ticks=ticks)
    run, metrics = row["run"], row["metrics"]
    root = dict(root_id=root_id, family_uid=family, mechanism="lead_hard_brake",
                route=[[x, 0., 0.] for x in range(-45, 155, 5)],
                rotations=[[0., 0., 0.]] * 40, lane_widths=[3.5] * 40)
    uid = f"{root_id}/{regime}/{name}"
    row.update(arm=name if name in screen.COMPARATORS else screen.TREE, status="PASS", attempt_uid=uid,
               root_id=root_id, root=root, regime=regime, mechanism=root["mechanism"], follower_cohort=COHORT)
    rear = regime in matrix.REAR_DELAYS
    roles = dict(ego=1, lead=2, van=4)
    if rear:
        roles["rear"] = 3
    snapshots = historical._snapshots_v43(start, ticks, 14. if rear else None)
    run.update(attempt_uid=uid, actors=roles, snapshots=snapshots, follower_cohort=COHORT,
               prehistory_s=3.5, origin_m=0., reference_m=0., seed=123 + root_id)
    for i, frame in enumerate(snapshots):
        y = 1. if departure is not None and i >= departure else 0.
        x = 57. * min(i, 157) / 157
        frame["actors"][0].update(x=x, y=y)
        if rear:
            frame["actors"][2]["x"] = x - 25.5
        if i < ticks:
            obs = run["decisions"][i]["observation"]
            obs.update(decision_ns=i * 50_000_000, route_waypoints_local=[[10., 0.]])
            obs["ego"].update(lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75,
                              lateral_offset_m=y, relative_heading_rad=0., yaw_rad=0., ego_box_yaw_rad=0.,
                              ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_half_width_m=1., ego_half_length_m=2.)
    for hit in run["collisions"]:
        hit.update(actor_id=1, impulse_norm=125.)
    if scene:
        run["scene_contacts"] = [dict(frame=start+37, actor_id=2, other_actor_id=4,
                                      impulse_norm=14., raw_event_count=1)]
    historical._delay(row, delay)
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


def _finalize(row):
    run, metrics = row["run"], row["metrics"]
    profile = extract_contact_profile(run)
    start = run["timeline"]["observation_start_frame"]
    matrix._stamp_task_v44(run, metrics, profile.first_tick, start + metrics["ticks"], len(run["collisions"]))
    matrix._reconcile_terminal_callback_v44(run, metrics)
    metrics.update(matrix._contact_aware_legality_v44(row, profile))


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
    return screen.build_physical_identity_witness_v44(
        left, right, screen._clocked_row_v4(left), screen._clocked_row_v4(right))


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
    arm = dict(metrics, observation_start_frame=start, last_applied_frame=start+ticks, max_ticks=310,
               safe=row["safe"], attempt_uid=row["attempt_uid"], contact_profile=profile, censoring=censor,
               rescue_eligible=bool(profile.event_count) and not censor["right_censored"],
               physical_evidence_digest=(trace.physical_evidence_digest if trace is not None
                                         else screen.compute_physical_evidence_digest_v44(row)))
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
    rows = {f"1/{r}/exogenous": {n: _row(n, regime=r) for n in emergency}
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


def _attempts(rows):
    """Create independent producer records, including seals over deliberately bad inputs."""
    producer = matrix._AttemptLedgerV44()
    manifest = []
    for row in rows:
        manifest.append(producer.start(row))
        manifest.append(producer.record(row))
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
    if mutation == "secondary":
        passed["run"]["collisions"][-1]["frame"] += 1
    if mutation == "scene":
        passed["run"]["scene_contacts"][0]["other_actor_id"] = 1
    if mutation == "applied":
        historical._brake(passed, 30)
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
    ego.drain = scene.drain = lambda: None
    writer = matrix._CheckpointWriterV44(None, run)
    with patch.object(matrix, "_append_durable_v44") as sink:
        writer.attach(SimpleNamespace(log=ego, scene_logs={"lead": scene}))
        writer.confirm(20)
        assert sink.call_args.args[1]["last_confirmed_frame"] == 20
        for tick, log, actor, other in ((21, ego, 1, 2), (22, scene, 2, 4)):
            writer.confirm(tick)
            count = sink.call_count
            log(SimpleNamespace(frame=1000+tick, timestamp=tick*.05, actor=SimpleNamespace(id=actor),
                                other_actor=SimpleNamespace(id=other), normal_impulse=SimpleNamespace(x=1., y=0., z=0.)))
            assert sink.call_count == count + 1
        assert sink.call_args.args[1]["observed_contacts"] == [[21, "ego", "ego", "lead"], [22, "scene", "lead", "van"]]


def test_t17_08_incomplete_worker_death_and_orphan_start_fail():
    for mutation in ("orphan", "missing_checkpoint", "unobserved"):
        with pytest.raises(ValueError):
            _retry(mutation=mutation)


def test_t17_09_followup_windows_39_40_41_and_terminal_frame_contact_boundaries():
    start, a = 831, 157
    for after in (0, 39, 40, 41):
        row = historical._row(start, [(a, 2)], ticks=a+after)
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
    run.update(decisions=[], snapshots=frames[:1], collisions=[], scene_contacts=[])
    if timeout:
        for i, frame in enumerate(frames):
            frame["actors"][0]["x"] = 35. * i / a if i <= a else 57.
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
            before = telemetry.paired_observed_horizon_burden_diagnostics(base, trial)
            for d in trial["run"]["decisions"][a:]:
                d["receipt"]["u_applied"].update(brake=1., steer=1.)
                d["observation"]["ego"].update(accel_mps2=-9., speed_mps=0.)
            after = telemetry.paired_observed_horizon_burden_diagnostics(base, trial)
            assert before == after and after["paired_ticks"] == a
            assert after["legacy_profile_burden"] == after["paired_observed_horizon_burden"] == 0.
            assert after["C_completion"] == float(timeout)


def test_t17_12_dev_qualification_with_failed_final_compatibility_cannot_authorize_registration():
    seals = {n: canonical_digest(n) for n in v4.ROSTER_V4_4}
    options = dict(protocol_version=VERSION, executable_commit="2"*40, runtime_dependency_digest="3"*64,
                   native_backend_seal={"backend_id": "c99_lattice_v1"}, selection_public_key=PUBLIC,
                   follower_cohort=COHORT)
    panels = {}
    for partition in ("dev_criticality", "discover", "dev_stress"):
        receipt = dict(options, **v4._policy_pins(seals, V), partition=partition,
                       protocol_digest=promotion.OVERLAY_PROTOCOL_V4_4_DIGEST, status=v4._QUALIFIED,
                       common_primary_cert_compatibility=dict(compatible=True),
                       final_panel_compatibility_v4_4=dict(compatible=True), attempt_history_valid=True,
                       unresolved_binding_edges=0, LostT1=0, incremental_harm_atoms=[], extra_native_harm_atoms=[],
                       c_n=.055, c_r=.05)
        v4._sign_receipt(receipt, receipt, KEY)
        panels[partition] = receipt
    assert v4.ready_for_stage_1b_registration(panels)
    assert v4.ready_for_stage_1b_registration(list(panels.values()))
    assert not v4.ready_for_stage_1b_registration(panels, geometry_commitment_sha256="f"*64)
    assert not v4.ready_for_stage_1b_registration([panels["discover"]]*3)
    for field in ("final_panel_compatibility_v4_4", "common_primary_cert_compatibility"):
        invalid = deepcopy(panels)
        receipt = invalid["discover"]
        receipt.pop("signature")
        receipt[field]["compatible"] = False
        v4._sign_receipt(receipt, receipt, KEY)
        ready, reasons = v4.ready_for_stage_1b_registration(invalid, return_reasons=True)
        assert not ready and "discover." + field in reasons
        with pytest.raises(ValueError, match="not ready for Stage 1B registration"):
            v4.build_overlay_registration_v4({}, stage="1B", active_seals=seals,
                                             dev_qualification_receipts=invalid, **options)
    panels["dev_stress"]["signature"] = "0"*128
    assert not v4.ready_for_stage_1b_registration(panels)


def _compact_certificate(case):
    """Build a single-root receipt through producer reconciliation, without invoking the worker backend."""
    spec = promotion.OVERLAY_PROTOCOL_V4_4_SPEC
    roster = spec["downstream_roster"]
    registration = dict(protocol_version=VERSION, schema=spec["registration"])
    pins = v4._attempt_pins(registration, "certification")
    rows = _panel(_comparison_rows(case))
    for panel in rows.values():
        for row in panel.values():
            row.update(pins)
            row["run"].update(pins)
    attempts = [_attempts(panel[n] for panel in rows.values()) for n in roster]
    _, inventory, digest = screen.reconcile_attempt_history_v4(
        v4._raw_rows(rows), v4._expected({"1": "family"}, "certification", roster),
        attempt_manifest=attempts, **pins)
    ledger = {key: _cell(panel) for key, panel in rows.items()}
    for entry in inventory:
        key = f"1/{entry['regime']}/exogenous"
        ledger[key]["arms"][entry["arm"]]["trajectory_digest"] = entry["row_digest"]
    score = v4._score(ledger, "certification", protocol_version=VERSION)
    report = dict(pins, **score, schema=v4._receipt_schema("certification", VERSION),
                  partition="certification", candidate=V, parent=P, follower_cohort=COHORT,
                  policy_seals={n: canonical_digest(n) for n in roster},
                  adjudicator_version=spec["adjudicator_version"], tree_artifacts=spec["frozen_workers"]["tree_artifacts"],
                  attempt_inventory=inventory, attempt_inventory_digest=digest, episodes=v4._serialize(deepcopy(ledger)))
    v4._sign_receipt(dict(selection_public_key=PUBLIC), report, KEY)
    return ledger, json.loads(json.dumps(report))


def test_t17_13_direct_certification_and_serialized_replay_reproduce_identical_containment():
    seal = PolicySeal("S", "a"*40, tuple((part, "9"*64) for part in PARTS))
    roster = promotion.OVERLAY_PROTOCOL_V4_4_SPEC["downstream_roster"]

    def replay(report):
        return v4._replay_ledger(report, "certification", {"1": "family"}, roster, {"1": [14., 3.5]})

    for case in ("identity", "post"):
        live, report = _compact_certificate(case)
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


def _acquire(workers, doc, partition, reg=None):
    """Reuse frozen worker offers and generate distinct prospective /4 episode records."""
    episodes = historical._worker_episodes(workers, doc, partition, registration=reg or dict(protocol_version=VERSION))
    for key, panel in episodes.items():
        for name, row in panel.items():
            run, metrics = row["run"], row["metrics"]
            if metrics["timeout"]:
                # The historical fixture includes a 310-tick timeout with a
                # different interpolation from launch. Use the same root's
                # measured 157-tick approach for all roles in this ladder.
                twin = episodes[f"{row['root_id']}/N/exogenous"][name]
                run.update(decisions=twin["run"]["decisions"], snapshots=twin["run"]["snapshots"])
                metrics.update(ticks=157, completed=True, geometric_completed=True,
                               timeout=False, horizon_seconds=157*.05)
            metrics.update(progress_m=57., min_rear_gap_m=21.5 if row["regime"] in matrix.REAR_DELAYS else None,
                           peak_decel_mps2=0., peak_jerk_mps3=0.)
            for hit in run["collisions"]:
                hit.update(actor_id=run["actors"]["ego"], impulse_norm=90.)
            _finalize(row)
    return episodes, [_attempts(panel[n] for panel in episodes.values()) for n in next(iter(episodes.values()))]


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
    assert v4.ready_for_stage_1b_registration(receipts)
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
