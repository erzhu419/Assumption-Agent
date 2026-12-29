"""Prospective v4 protocol, independent of the historical overlay contracts."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

import pytest

from hegel_contingency import _ed25519_v3 as ed, certification as cert
from hegel_contingency import overlay_screen as screen, overlay_v4 as v4
from hegel_contingency import tree_promotion as promotion, tree_telemetry as telemetry
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.contact_adjudication import contact_censoring_metadata
from hegel_contingency.contact_adjudication import HarmAtom, extract_contact_profile
from hegel_contingency.receipts import DirectEdgeEvidenceV4, EpisodeCouplingOutcome, build_direct_edge_evidence_v4
from hegel_contingency.seal import PARTS, PolicySeal
from test_selection_v3_geometry import reseal
from test_selection_v4_geometry import build as build_manifest, sources
import test_turn8_overlay_wiring as historical

matrix = historical.matrix
B, M, B5, P, V = v4.ROSTER_V4
KEY = bytes(range(32))
PUBLIC_KEY = ed.ed25519_public_key_from_seed(KEY).hex()


@pytest.fixture
def certification_panel():
    seal = PolicySeal("S", "d" * 40, tuple((p, "a" * 64) for p in PARTS))
    edges = {name: {} for name in ("native_to_candidate", "emergency_to_candidate",
                                    "native_to_b5", "native_to_emergency")}
    rows = {}
    for i in range(10):
        for regime in cert.REGIMES:
            episode = f"{i}/{regime}"
            failure = regime == "E"
            tick = 4 if failure else None

            def pair(name):
                safe = name != "native_to_emergency" or not failure
                edge = build_direct_edge_evidence_v4(
                    strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
                    ref_first_contact_tick=tick, scenario_identity_match=True, observations_match=True,
                    earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1,
                    first_mismatch_tick=1, cand_safe=safe)
                edges[name][episode] = edge.to_dict() if i == 1 else edge
                return cert.PairedEpisodeOutcome(
                    episode, str(i), regime, not failure, safe, name == "native_to_b5" and failure,
                    edge.coupling, rescue_eligible=failure, ref_first_contact_tick=tick)

            rows[episode] = cert.DualReferenceEpisodeOutcome(
                pair("native_to_candidate"), pair("emergency_to_candidate"), pair("native_to_b5"),
                failure, frozenset(), frozenset(), frozenset(), str(i), seal.digest(),
                emergency_native_pair=pair("native_to_emergency"))

    def certify():
        return cert.certify_incremental_overlay_policy_v4(
            seal, rows.values(), direct_edges=edges, expected_episode_ids=rows.keys(),
            delta_by_regime=dict.fromkeys(cert.REGIMES, 1.))

    return certify, rows, edges


def test_certification_v4_strict_and_unresolved_credits(certification_panel):
    certify, rows, edges = certification_panel
    result = certify()
    assert result.approved and result.b5_retention == 1.
    assert result.exposure_bound.n_coupled_exposed == 10
    assert "0/E" in result.regime_reports["E"].newly_protected
    # An unresolved edge can retain a perfectly valid legacy receipt.
    unresolved = build_direct_edge_evidence_v4(
        strict_receipt=rows["0/E"].emergency_pair.coupling, ref_first_contact_tick=4,
        scenario_identity_match=False, observations_match=True, earlier_scene_contact_mismatch=False,
        prefix_end_applied_frame=1, first_mismatch_tick=1)
    for name, group in edges.items():
        original = group["0/E"]
        group["0/E"] = unresolved
        result = certify()
        assert not result.approved and result.status == "UNRESOLVED"
        assert (name, "0/E") in result.unresolved_edges
        if name == "native_to_candidate":
            assert result.b5_retention == .9
        if name == "emergency_to_candidate":
            assert result.exposure_bound.n_coupling_failures == 1
            assert "0/E" not in result.regime_reports["E"].newly_protected
        del group["0/E"]
        assert not certify().approved
        group["0/E"] = original


def test_certification_v4_common_primary_cannot_establish_exposure_or_inheritance(certification_panel):
    certify, rows, edges = certification_panel
    profile = extract_contact_profile(dict(
        timeline=dict(observation_start_frame=0), actors={"ego": 1, "lead": 2},
        decisions=[{}] * 9, collisions=[dict(frame=4, other_actor_id=2)]))
    raw = EpisodeCouplingOutcome(False, False, None, 5, "observation_mismatch")
    common = build_direct_edge_evidence_v4(
        strict_receipt=raw, ref_contact=profile, cand_contact=profile, scenario_identity_match=True,
        observations_match=True, earlier_scene_contact_mismatch=False, prefix_end_applied_frame=4,
        first_mismatch_tick=5)
    row = rows["0/E"]
    edges["native_to_emergency"]["0/E"] = common
    rows["0/E"] = replace(row, emergency_native_pair=replace(row.emergency_native_pair, coupling=raw))
    # Neither arm was safe, and no inheritance is needed here.
    assert certify().approved
    for name in ("native_to_candidate", "emergency_to_candidate"):
        edges[name]["0/E"] = common
    atoms = frozenset({HarmAtom("0/E", "0", "E", "rear", "secondary_role", 7)})
    pair = replace(row.native_pair, candidate_safe=False, coupling=raw, protected_harm=True)
    rows["0/E"] = replace(rows["0/E"], candidate_native_rescue=False, native_pair=pair,
                          emergency_pair=pair, native_harm_atoms=atoms, m_native_harm_atoms=atoms,
                          incremental_harm_atoms=atoms)
    result = certify()
    assert not result.approved and result.status == "UNRESOLVED"
    assert len(result.common_primary_only_edges) == 3
    assert result.exposure_bound.n_coupling_failures == 1
    assert result.regime_reports["E"].protected_harm_count == 1
    assert result.b5_retention == .9
    assert result.extra_native_harm_atoms == atoms
    assert result.to_dict()["incremental_harm_atoms"][0]["actor_role"] == "rear"


def _row(start=100, contacts=(), ticks=10):
    def decision(i):
        u = dict(brake=0., throttle=.2, steer=0., gear=1)
        return dict(frame=start+i, applied_frame=start+i+1,
                    receipt=dict(u_applied=u, u_selected=dict(u)),
                    observation=dict(ego=dict(speed_mps=13., accel_mps2=0.)))

    run = dict(decisions=[decision(i) for i in range(ticks)], timeline=dict(observation_start_frame=start),
               seed=123, actors=dict(ego=1, lead=2, rear=3, walker=4), scene_contacts=[],
               collisions=[dict(frame=start+t, other_actor_id=a) for t, a in contacts])
    metrics = dict(geometric_completed=True, completed=True, follower_tracking_ok=True,
                   legal=True, script_executed=True, timeout=False)
    return dict(root_id=1, regime="E", timing="exogenous", safe=not contacts, run=run, metrics=metrics)


def _contact(row):
    return extract_contact_profile(row["run"])


def _steps(row):
    return row["run"]["decisions"]


def _brake(row, tick, *, selected=True):
    receipt = _steps(row)[tick]["receipt"]
    receipt["u_applied"]["brake"] = .4
    if selected:
        receipt["u_selected"]["brake"] = .4


def _common_pair():
    ref = _row(100, [(4, 4), (4, 2)])
    cand = _row(300, [(4, 2), (4, 4), (6, 3)])
    _steps(cand)[4]["observation"]["ego"]["speed_mps"] += .001
    return ref, cand


def test_protocol_parity_and_gear_channels():
    assert promotion.OVERLAY_PROTOCOL_V2_DIGEST == "a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c"
    assert promotion.OVERLAY_PROTOCOL_V3_DIGEST == "ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051"
    assert promotion.OVERLAY_PROTOCOL_V4_SPEC["version"] == "overlay-protocol-v4/1"
    assert promotion.OVERLAY_PROTOCOL_V4_DIGEST == canonical_digest(promotion.OVERLAY_PROTOCOL_V4_SPEC)
    u = dict(throttle=0., brake=0., steer=0.)
    assert not telemetry.control_diverged(dict(u, gear=1), dict(u, gear=2))
    for other in (u, dict(u, gear=2)):
        assert telemetry.control_diverged_v4(dict(u, gear=1), other) == dict(
            policy_command_diverged=False, physical_applied_diverged=False, transmission_gear_diverged=True)


@pytest.mark.parametrize("kind", [
    "none", "policy_command_divergence", "physical_applied_command_divergence",
    "autonomous_transmission_state_divergence", "observation_divergence", "post_contact_numerical_divergence"])
def test_divergence_classification(kind):
    a, b = _row(), _row(200)
    change = _steps(b)[3]
    if kind.startswith("policy"):
        change["receipt"]["u_selected"]["brake"] = .3
    elif kind.startswith("physical"):
        _brake(b, 3, selected=False)
    elif kind.startswith("autonomous"):
        change["receipt"]["u_applied"]["gear"] = 2
        _brake(b, 4)
        assert matrix._couple_v4(a, b).classification == "UNRESOLVED"
    elif kind.startswith(("observation", "post_contact")):
        change["feedback_state"] = {"gear": 4}
    c = 3 if kind.startswith("post_contact") else 4
    info = telemetry.classify_trace_divergence_v4(_steps(a), _steps(b), common_primary_tick=c)
    assert info["classification"] == kind
    assert info["first_mismatch_tick"] == (None if kind == "none" else 3)
    if kind == "none":
        edge = matrix._couple_v4(a, b)
        assert edge.classification == "STRICT_CAUSAL" and edge.exposure_verified
        assert not edge.rescue_credit_allowed and edge.coupling.reason == "no_divergence"


@pytest.mark.parametrize("d,a,allowed", [(2, 4, True), (3, 4, True), (3, 5, False), (4, 4, False), (4, 5, False)])
def test_strict_clock_boundary(d, a, allowed):
    ref, cand = _row(100, [(4, 2)]), _row(200)
    outcome = EpisodeCouplingOutcome(True, True, d, None, "applied_divergence", a)
    edge = build_direct_edge_evidence_v4(
        strict_receipt=outcome, ref_contact=_contact(ref), cand_contact=_contact(cand),
        scenario_identity_match=True, observations_match=True, earlier_scene_contact_mismatch=False,
        prefix_end_applied_frame=a-1, first_mismatch_tick=d)
    assert edge.rescue_credit_allowed is allowed
    assert edge.retention_credit_allowed is allowed
    assert edge.coupling.precedes_contact(4) is allowed
    assert (edge.classification == "STRICT_CAUSAL") is allowed
    if a > d:
        _steps(cand)[d]["receipt"]["u_selected"]["brake"] = .4
        _brake(cand, a-1, selected=False)
        reconstructed = matrix._couple_v4(ref, cand)
        assert reconstructed.rescue_credit_allowed is allowed


def _redigest(data):
    return dict(data, evidence_digest=canonical_digest({k: v for k, v in data.items() if k != "evidence_digest"}))


def test_common_primary_serialization_and_prohibitions():
    ref, cand = _common_pair()
    before = deepcopy(cand)
    edge = matrix._couple_v4(ref, cand)
    assert cand == before
    assert edge.classification == "COMMON_PRIMARY_ONLY" and edge.primary_verified
    assert edge.common_primary_roles == ("lead", "walker")
    assert edge.common_primary_tick == edge.first_mismatch_tick == 4
    assert edge.strict_receipt["divergence_kind"] == "post_contact_numerical_divergence"
    assert edge.strict_receipt["reason"] != "no_divergence"
    assert _contact(cand).all_roles - _contact(ref).all_roles == {"rear"}
    wire = json.loads(json.dumps(edge.to_dict()))
    assert DirectEdgeEvidenceV4.from_dict(wire) == edge
    assert edge.evidence_digest == _redigest(wire)["evidence_digest"]
    for flag in ("suffix_verified", "rescue_credit_allowed", "retention_credit_allowed", "exposure_verified"):
        assert not getattr(edge, flag)
        with pytest.raises(ValueError):
            DirectEdgeEvidenceV4.from_dict(_redigest(dict(wire, **{flag: True})))
    with pytest.raises(ValueError):
        DirectEdgeEvidenceV4.from_dict(_redigest(dict(wire, strict_receipt=asdict(
            EpisodeCouplingOutcome(True, False, None, None, "no_divergence")))))
    with pytest.raises(ValueError, match="digest"):
        DirectEdgeEvidenceV4.from_dict(dict(wire, first_mismatch_tick=6))
    clone = DirectEdgeEvidenceV4.from_dict(wire)
    wire["strict_receipt"]["reason"] = "no_divergence"
    clone.strict_receipt["reason"] = "no_divergence"
    assert clone == edge
    assert screen.count_evidence_classes_v4([edge, clone.to_dict()]) == dict(
        STRICT_CAUSAL=0, COMMON_PRIMARY_ONLY=2, UNRESOLVED=0)


@pytest.mark.parametrize("mutation", ["missing_collision", "different_frame", "different_roles", "seed",
                                      "feedback", "observation", "gear", "missing_gear", "scene", "c_minus_1"])
def test_common_primary_fails_closed_on_prefix_or_contact_mismatch(mutation):
    ref, cand = _common_pair()
    run, before = cand["run"], _steps(cand)[3]
    if mutation == "missing_collision":
        run["collisions"].clear()
        cand["safe"] = True
    elif mutation == "different_frame":
        run["collisions"][0]["frame"] -= 1
    elif mutation == "different_roles":
        run["collisions"].pop(0)
    elif mutation == "seed":
        run["seed"] += 1
    elif mutation == "feedback":
        before["receipt"]["controller_memory_digest"] = "a"*64
    elif mutation == "observation":
        before["observation"]["ego"]["speed_mps"] = 12.
    elif mutation == "gear":
        before["receipt"]["u_applied"]["gear"] += 1
    elif mutation == "missing_gear":
        del before["receipt"]["u_applied"]["gear"]
    elif mutation == "scene":
        run["scene_contacts"].append(dict(frame=303, actor_id=3, other_actor_id=4))
    else:
        _brake(cand, 3)
    edge = matrix._couple_v4(ref, cand)
    assert edge.classification == "UNRESOLVED"
    assert not any((edge.primary_verified, edge.suffix_verified, edge.rescue_credit_allowed,
                    edge.retention_credit_allowed, edge.exposure_verified))
    with pytest.raises(ValueError):
        DirectEdgeEvidenceV4.from_dict(_redigest(dict(edge.to_dict(), primary_verified=True)))


def test_missing_contact_log_and_unknown_prefix():
    a, b = map(_contact, _common_pair())
    args = dict(strict_receipt=EpisodeCouplingOutcome(False, False, None, 4, "observation_mismatch"),
                ref_contact=a, cand_contact=b, scenario_identity_match=True, observations_match=True,
                earlier_scene_contact_mismatch=False, first_mismatch_tick=4, prefix_end_applied_frame=4)
    for change in (dict(ref_contact=replace(a, raw_events=None)), dict(cand_contact=replace(b, raw_events=None)),
                   dict(first_mismatch_tick=None), dict(prefix_end_applied_frame=3),
                   dict(earlier_scene_contact_mismatch=None), dict(scenario_identity_match=1)):
        assert build_direct_edge_evidence_v4(**dict(args, **change)).classification == "UNRESOLVED"


@pytest.mark.parametrize("after,censored", [(0, True), (39, True), (40, False), (41, False)])
def test_censoring_does_not_change_profile_contract(after, censored):
    profile = _contact(_row(500, [(5, 2)], ticks=5+after))
    original = profile.to_dict()
    info = contact_censoring_metadata(profile, observation_start_frame=500, last_applied_frame=505+after)
    assert info == dict(observed_post_contact_frames=after, right_censored=censored, terminal_frame_contact=not after)
    assert profile.to_dict() == original and not set(original).intersection(info)
    assert not contact_censoring_metadata(_contact(_row()), last_applied_frame=10)["right_censored"]


def test_final_row_requires_exact_completion_and_reports_unmatched_ticks():
    base, trial = _row(ticks=7), _row(ticks=5)
    metrics = trial["metrics"]
    info = telemetry.paired_observed_horizon_burden_diagnostics(base, trial, horizon_ticks=7)
    assert (info["base_ticks"], info["candidate_ticks"], info["paired_ticks"]) == (7, 5, 5)
    assert (info["unmatched_base_ticks"], info["unmatched_candidate_ticks"]) == (2, 0)
    assert info["C_completion"] == info["paired_observed_horizon_burden"] == 0.
    assert info["legacy_profile_burden"] == pytest.approx(2 / 7)
    assert telemetry.reference_motion(trial["run"]).completed is None
    assert matrix._motion_for_burden(trial).completed is True
    for field in ("completed", "timeout", "follower_tracking_ok", "geometric_completed"):
        for value in (None, int(metrics[field])):
            with pytest.raises(ValueError):
                telemetry.reference_motion_from_final_row(dict(trial, metrics=dict(metrics, **{field: value})))
    for field in ("completed", "timeout"):
        for source in (trial, trial["run"]):
            source[field] = not metrics[field]
            with pytest.raises(ValueError):
                telemetry.reference_motion_from_final_row(trial)
            del source[field]
    for change in (dict(completed=False), dict(geometric_completed=False),
                   dict(follower_tracking_ok=False), dict(timeout=True)):
        with pytest.raises(ValueError):
            matrix._couple_v4(base, dict(trial, metrics=dict(metrics, **change)))
    metrics.update(completed=False, follower_tracking_ok=False)
    trial["safe"] = False
    assert telemetry.paired_observed_horizon_burden_diagnostics(base, trial)["C_completion"] == 1.


def test_matrix_cli_and_registration_protocol_detection(tmp_path):
    args = matrix._matrix_parser().parse_args(["--protocol-version", "v4", "--partition", "selection_v4"])
    assert args.protocol_version == "v4"
    path = tmp_path / "registration.json"
    for reg in (dict(schema="overlay-registration-v4/1"), dict(protocol_version="v4"),
                dict(protocol_version=promotion.OVERLAY_PROTOCOL_V4_VERSION)):
        path.write_text(json.dumps(reg))
        assert matrix._overlay_protocol(path) == "v4"
        assert matrix._overlay_protocol(reg, args.protocol_version) == "v4"
        with pytest.raises(ValueError, match="conflicts"):
            matrix._overlay_protocol(reg, "v2")
    assert matrix._overlay_protocol(dict(schema="turn10-overlay-registration-v3/1")) == "v3"
    assert matrix._overlay_protocol(dict(schema="turn8-overlay-registration/1")) == "v2"


def test_registration_rejects_stage_1b_drafts_and_incomplete_geometry(sources):
    manifest = build_manifest(sources, stage_mode="stage_1b_15")
    options = dict(stage="1B", selection_public_key=PUBLIC_KEY,
                   active_seals={n: canonical_digest(n) for n in v4.ROSTER_V4})
    reg = v4.build_overlay_registration_v4(manifest, **options)
    unsigned = {k: v for k, v in manifest.items() if k != "sha256"}
    draft = dict(unsigned, dry_run=True)
    # Recompute the outer digest so missing geometry must fail design verification.
    invalid = [draft, unsigned, reseal(dict(draft)), reseal(dict(stage="1B", scenarios=manifest["scenarios"]))]
    for field in ("corridors", "exclusion_proof"):
        invalid.append(reseal({k: v for k, v in unsigned.items() if k != field}))
    for doc in invalid:
        with pytest.raises(ValueError, match="Selection-v4"):
            v4.build_overlay_registration_v4(doc, **options)
        with pytest.raises(ValueError, match="Selection-v4"):
            v4.validate_overlay_registration_v4(reg, doc)


@pytest.mark.parametrize("stage,families", [("1A", 24), ("1B", 15)])
def test_prospective_registration_and_matched_roster(sources, stage, families):
    manifest = build_manifest(sources, stage_mode=f"stage_{stage.lower()}_{families}")
    names = (*v4.ROSTER_V4, "V4.2", "V5_full")
    reg = v4.build_overlay_registration_v4(manifest, stage=stage, selection_public_key=PUBLIC_KEY,
                                            active_seals={n: canonical_digest(n) for n in names})
    assert reg["roster"] == list(names)
    assert v4.validate_overlay_registration_v4(reg, manifest) == reg
    projection = v4.project_selection_manifest_v4(manifest, stage=stage)
    assert projection["family_count"] == families
    assert projection["root_count"] == 4*families
    assert projection["cells_per_arm"] == 16*families
    for change in (dict(protocol_digest=promotion.OVERLAY_PROTOCOL_V3_DIGEST), dict(roster=reg["roster"][:-1]),
                   dict(active_seals=dict(reg["active_seals"], B0=reg["active_seals"]["B5"])),
                   dict(selection_public_key="00"*32)):
        with pytest.raises(ValueError):
            v4.validate_overlay_registration_v4(dict(reg, **change))
    for change in (dict(eligible_for_reselection=False), dict(scenarios=manifest["scenarios"][:-1]),
                   dict(corridors=[]), dict(schema="fresh-selection-v3/1"), dict(sha256="f"*64)):
        with pytest.raises(ValueError):
            v4.project_selection_manifest_v4(dict(manifest, **change), stage=stage)
    missing = v4.adjudicate_stage1_v4(reg, manifest, {})
    assert missing["status"] == "STOP_INVALID_PANEL"
    for key in ("parent_improvement_families", "restored_emergency_safe_families",
                "verified_dual_reference_rescue_families"):
        assert missing[key] == []
    manifest["scenarios"][1]["mechanism"] = manifest["scenarios"][0]["mechanism"]
    with pytest.raises(ValueError):
        v4.project_selection_manifest_v4(manifest, stage=stage)


def _registered_worker_panel(tmp_path, monkeypatch, sources):
    """Reuse five genuine worker traces across 240 independent assignment cells."""
    workers = {name: historical._synthetic_policy(tmp_path, name) for name in (B, M, B5, P)}
    workers[V] = historical._synthetic_policy(tmp_path, "video_v3_cand0", added_brake=.1)
    seals = {name: matrix._recorded_seal(run["arm"], run, seal).digest()
             for name, (run, seal, _) in workers.items()}
    manifest = build_manifest(sources, stage_mode="stage_1b_15")
    reg = v4.build_overlay_registration_v4(manifest, stage="1B", active_seals=seals,
                                           selection_public_key=PUBLIC_KEY)
    # Replay each shared immutable decision list once. Rebuild all contacts,
    # clocks, arm seals, direct comparisons and burdens on every cell.
    replay, checked = matrix._trace, {}

    def cached(decisions, *args, **kwargs):
        key = id(decisions), args, tuple(kwargs.items())
        if key not in checked:
            checked[key] = replay(decisions, *args, **kwargs)
        return checked[key]

    monkeypatch.setattr(matrix, "_trace", cached)
    episodes = {}
    for root in matrix._partition_roots(manifest, "selection_v4"):
        uid = root["root_id"]
        for regime in ("E", "E_R", "N", "R"):
            key = f"{uid}/{regime}/exogenous"
            panel = episodes[key] = {}
            for name, (template, seal, _) in workers.items():
                start = template["decisions"][0]["frame"]
                cohort = template["follower_cohort"]
                timeline = dict(observation_start_frame=start, follower_cohort=cohort,
                                rear_response_delay_s=matrix._response_delay(regime, cohort),
                                ego_brake_frame=None, rear_brake_frame=None,
                                rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
                hit = regime == "E" and (name in (B, P) or name == M and uid >= 4)
                run = dict(template, timeline=timeline, seed=matrix.fixtures.SEED + uid,
                           criticality_profile=root["criticality_profile"], criticality_stratum=root["criticality_stratum"],
                           source_manifest_digest=reg["manifest_sha256"], snapshots=[dict(frame=start+157)],
                           collisions=[dict(frame=start+75, other_actor_id=2)] if hit else [], scene_contacts=[])
                panel[name] = dict(root_id=uid, root=root, mechanism=root["mechanism"], status="PASS",
                                   attempt_uid=f"{key}/{name}", regime=regime, timing="exogenous",
                                   safe=not hit, run=run, arm=template["arm"], seal=seal, metrics=_row()["metrics"])
    return reg, manifest, episodes


def test_matched_worker_panel_signed_selection_and_replay(tmp_path, monkeypatch, sources):
    reg, manifest, episodes = _registered_worker_panel(tmp_path, monkeypatch, sources)
    first = episodes["0/E/exogenous"]
    first[B]["metrics"]["completed"] = 1
    assert v4.adjudicate_stage1_v4(reg, manifest, episodes)["status"] == "STOP_INVALID_PANEL"
    first[B]["metrics"]["completed"] = True
    registration, design = tmp_path / "registration.json", tmp_path / "design.json"
    key, summary = tmp_path / "seed.bin", tmp_path / "summary.json"
    registration.write_text(json.dumps(reg))
    design.write_text(json.dumps(manifest))
    key.write_bytes(KEY)
    flags = ["--incremental-overlay", "--partition", "selection_v4", "--registration-json", str(registration),
             "--manifest-v4", str(design)]
    # The synthetic policy seals were built in this interpreter.
    monkeypatch.setattr(matrix, "_same_worker_runtime", lambda _: True)
    assert matrix.main([*flags, "--protocol-version", "v4", "--preflight-only",
                        "--arms", "B0", "--library-version", "v3"]) == 0
    # Dispatch all five matched shards with automatic protocol detection.
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: (panel[path.stem] for panel in episodes.values()))
    assert matrix.main([*flags, "--aggregate-only", "--signing-key-file", str(key), "--summary-json", str(summary),
                        "--in-jsonl", *(str(tmp_path / f"{name}.jsonl") for name in reg["roster"])]) == 0
    report = json.loads(summary.read_text())
    assert report["status"] == "PASSED_SELECTION_V4", report["invalid_evidence"]
    assert report["winner_name"] == V and report["LostT1"] == 0
    assert report["git_shas"] == {n: r["seal"]["code_commit"] for n, r in first.items()}
    assert len(report["parent_improvement_families"]) == 15
    assert report["restored_emergency_safe_families"] == [manifest["scenarios"][0]["family_uid"]]
    assert len(report["verified_dual_reference_rescue_families"]) == 14
    assert all(counts["STRICT_CAUSAL"] == 240 for counts in report["direct_pair_couplings"].values())
    options = dict(selection_manifest=manifest, episodes=episodes, expected_lock_digest=report["selection_lock_digest"])
    assert v4.validate_selection_lock_v4(json.loads(json.dumps(report)), reg, **options)["winner_name"] == V
    with pytest.raises(ValueError, match="digest"):
        v4.validate_selection_lock_v4(dict(report, LostT1=1), reg, **options)
    bad = dict(report, signature="0"*128)
    bad.pop("selection_lock_digest")
    bad["selection_lock_digest"] = canonical_digest(bad)
    with pytest.raises(ValueError, match="signature"):
        v4.validate_selection_report_v4(bad, reg, selection_manifest=manifest, episodes=episodes)
    first[P]["run"]["seed"] += 1
    with pytest.raises(ValueError, match="replay"):
        v4.validate_selection_lock_v4(report, reg, **options)


def _cell(family, *, hits=(B, M, P), regime="E", burden=0., timeout=None):
    rows, arms = {}, {}
    for index, name in enumerate(v4.ROSTER_V4):
        row = rows[name] = _row(100*index, [(4, 2)] if name in hits else [])
        if timeout == name:
            row["safe"] = False
            row["metrics"].update(timeout=True, completed=False, geometric_completed=False)
        for u in _steps(row)[0]["receipt"].values():
            u["brake"] = index / 10
        profile = _contact(row)
        arms[name] = dict(safe=row["safe"], legal=True, timeout=timeout == name, contact_profile=profile,
                          rescue_eligible=bool(profile.event_count),
                          censoring=contact_censoring_metadata(profile, last_applied_frame=10))
    edges = {k: matrix._couple_v4(rows[a], rows[b]) for k, (a, b) in v4._PAIRS.items()}
    return dict(family_uid=family, regime=regime, arms=arms, edges=edges,
                burden=dict(legacy_profile_burden=burden))


def test_stress_64_restoration_and_all_excluded_siblings_are_auditable():
    episodes = {"64/E": _cell("stress", hits=(B, P)), "1/E": _cell("win"), "2/E": _cell("win"),
                "3/E": _cell("timeout", hits=(B, M), timeout=P), "4/E": _cell("late"),
                "5/E": _cell("uncoupled"), "6/E": _cell("m-timeout", hits=(B, P), timeout=M)}
    episodes["2/E"]["edges"].pop("parent_to_candidate")
    base = _row(100, [(4, 2)])
    episodes["4/E"]["edges"]["emergency_to_candidate"] = matrix._couple_v4(base, _row())
    trial = _row()
    _steps(trial)[1]["receipt"]["u_applied"]["gear"] = 2
    episodes["5/E"]["edges"]["parent_to_candidate"] = matrix._couple_v4(base, trial).to_dict()
    report = promotion.classify_family_rescue_decomposition_v4(episodes, parent_arm=P, candidate_arm=V)
    assert report["parent_improvement_families"] == ["late", "m-timeout", "stress", "timeout", "uncoupled", "win"]
    assert report["restored_emergency_safe_families"] == ["stress"]
    assert report["verified_dual_reference_rescue_families"] == ["win"]
    details = report["episode_details"]
    assert details["1/E"]["verified_dual_reference_rescue"] and not details["2/E"]["verified_dual_reference_rescue"]
    assert details["64/E"]["Y_M"] and not details["64/E"]["Y_P"] and details["64/E"]["Y_V"]
    excluded = report["set_difference_exclusions"]
    assert set(excluded) == set(episodes) - {"1/E"}
    assert excluded["64/E"] == ["m_already_safe_restoration_only"]
    assert excluded["2/E"] == ["missing_direct_edge"]
    assert "parent_zero_contact_timeout" in excluded["3/E"] and "m_zero_contact_timeout" in excluded["6/E"]
    assert excluded["4/E"] == ["post_contact_divergence"]
    assert excluded["5/E"] == ["non_strict_coupling"]


def test_conservative_inheritance_uses_only_the_lower_bound():
    lead, rear = (HarmAtom("1/E", "f", "E", role, "secondary_role", 7) for role in ("lead", "rear"))

    def evaluate(*upper, verified=True, flip=False):
        return promotion.evaluate_inherited_harm_containment_v4(
            h_upper_candidate=frozenset(upper), h_lower_reference=frozenset({lead}),
            incremental_harm_verified=verified, secondary_uncertainty_can_flip=flip)

    assert evaluate(lead)["status"] == "CONTAINED"
    assert evaluate(lead, rear) == dict(status="VIOLATED", extra_atoms=frozenset({rear}))
    assert evaluate(lead, rear, flip=True)["status"] == "UNRESOLVED"
    assert evaluate(lead, verified=False)["status"] == "UNRESOLVED"


def test_stage1_protection_before_headroom_and_dual_rescue_floor():
    panel = {"1/E": _cell("a"), "1/N": _cell("a", hits=(), regime="N", burden=.05),
             "1/R": _cell("a", hits=(), regime="R", burden=.05)}
    assert v4._score(panel)["status"] == "INCONCLUSIVE_PARENT_HEADROOM"
    panel["1/N"]["burden"]["legacy_profile_burden"] = .050000000000001
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and "c_n" in result["failed_gates"]
    panel["1/N"]["burden"]["legacy_profile_burden"] = .05
    panel["1/R"]["arms"][V]["legal"] = False
    assert v4._score(panel)["status"] == "STOP_NO_WINNER"
    panel["1/R"]["arms"][V]["legal"] = True
    panel["2/E"] = _cell("b", hits=(B, M, V))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["LostT1"] == 1
    panel["2/E"] = _cell("b", hits=(B, P))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["failed_gates"] == ["parent_family_gain"]
    panel["2/E"] = _cell("b")
    assert v4._score(panel)["status"] == "PASSED_SELECTION_V4"
    panel["2/E"] = _cell("b", hits=(B, P, V))
    result = v4._score(panel)
    assert result["status"] == "STOP_NO_WINNER" and result["incremental_harm_atoms"]
    ref, cand = _row(), _row()
    _steps(cand)[0]["receipt"]["u_applied"]["gear"] = 2
    panel["2/E"]["edges"]["emergency_to_candidate"] = matrix._couple_v4(ref, cand)
    result = v4._score(panel)
    assert result["status"] == "STOP_INVALID_PANEL"
    assert result["inherited_harm_containment"] == "UNRESOLVED"
    assert result["direct_pair_couplings"]["emergency_to_candidate"]["UNRESOLVED"] == 1


def test_secondary_harm_survives_common_primary():
    a, b = _common_pair()
    cell = _cell("f", hits=(B, M, P, V))
    for name, row in ((M, a), (V, b)):
        arm = cell["arms"][name]
        arm.update(contact_profile=_contact(row), censoring=contact_censoring_metadata(
            _contact(row), last_applied_frame=10))
    cell["edges"]["emergency_to_candidate"] = matrix._couple_v4(a, b)
    result = v4._score({"1/E": cell, "1/N": _cell("f", hits=(), regime="N"),
                        "1/R": _cell("f", hits=(), regime="R")})
    assert result["status"] != "PASSED_SELECTION_V4"
    assert "incremental_harm" in result["failed_gates"]
    assert [atom["actor_role"] for atom in result["incremental_harm_atoms"]] == ["rear"]


def test_rollout_summary_uses_actual_arm_commits(monkeypatch):
    rows = []
    for name in (B, B5):
        config = dict(matrix.fixtures.F08_CONFIG, arm=name, follower_tail=True)
        seal = matrix.policy_seal(name, config)
        tick = historical.v4.logged_tick(name)
        run = dict(seed=419, actors=dict(ego=1), config=config, prior_sha256=None, timeline={},
                   native_backend=seal["native_backend"], collisions=[], decisions=[tick])
        if name == B5:
            run["settings_digest"] = tick["receipt"]["settings_digest"]
        rows.append(dict(root_id=1, root=dict(root_id=1, family_uid="family-1"), regime="E", arm=name,
                         mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=True, run=run,
                         metrics=dict(completed=True, follower_tracking_ok=True), seal=seal))
    monkeypatch.setattr(matrix, "iter_jsonl", lambda path: iter(rows))
    summary = matrix.aggregate_jsonl("synthetic.jsonl")
    assert summary["git_shas"] == {row["arm"]: row["seal"]["code_commit"] for row in rows}


@pytest.mark.parametrize("kind", ["observation_divergence", "post_contact_numerical_divergence", "none",
                                  "autonomous_transmission_state_divergence"])
def test_no_intervention_from_noncommand_divergence_metadata(kind):
    edge = build_direct_edge_evidence_v4(
        strict_receipt=EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence", 2),
        ref_first_contact_tick=4, scenario_identity_match=True, observations_match=True,
        earlier_scene_contact_mismatch=False, prefix_end_applied_frame=1, first_mismatch_tick=1,
        divergence_kind=kind)
    assert edge.classification == "UNRESOLVED" and not edge.rescue_credit_allowed
