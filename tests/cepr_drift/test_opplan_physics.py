from dataclasses import replace

import pytest

from cepr_drift.proposers import ControlledProposer, ProposalRequest
from cepr_drift.suites.op_plan import (
    OP_PLAN_TRACKS, ReversibleGridProbeInterface, build_op_plan_suite, simulate_warehouse_trajectory,
)
from cepr_drift.types import canonical_sha256


@pytest.fixture(scope="module", params=(42, 43))
def streams(request):
    return build_op_plan_suite(request.param)


def _synthesize(episode, active, *, coupled):
    v = episode.public_view
    req = ProposalRequest(v.suite_name, v.track_name, v.step_idx, tuple(active), active, v, "",
                          allow_coupled_merge=coupled)
    return {**active, **ControlledProposer().propose(req).proposed_components}


@pytest.mark.parametrize("track", OP_PLAN_TRACKS)
def test_coupled_update_needs_both_physical_stages_public_twin_and_private(streams, track):
    episode = next(e for e in streams[track] if e.event_type.startswith("E4"))
    prior_episode = next(e for e in streams[track] if e.event_type.startswith("E1"))
    prior = _synthesize(prior_episode, dict(streams[track][0].public_view.seed_components), coupled=False)
    joint = _synthesize(episode, prior, coupled=True)
    changed = [k for k, code in joint.items() if code != prior[k]]
    assert len(changed) == 2
    view = episode.public_view
    for verify in (view.public_verifier, view.val_slice_verifier, view.twin_verifier, episode.private_oracle):
        assert verify(joint).passed
        for component in changed:
            assert not verify({**prior, component: joint[component]}).passed


@pytest.mark.parametrize("track,field", zip(OP_PLAN_TRACKS, ("instance","grid_spec")))
def test_no_case_payload_overlap_and_genuine_confirmations(streams, track, field):
    episodes = streams[track]
    for e in episodes:
        view = e.public_view
        public = (*view.public_train_cases, *view.public_val_slices, *view.feasible_twin_cases)
        assert {canonical_sha256(c[field]) for c in public}.isdisjoint(
            canonical_sha256(c[field]) for c in e.private_cases)
    a, b = [next(e for e in episodes if e.event_type == event).public_view.public_train_cases[0][field]
            for event in ("E6_clean_confirm_1", "E2_colliding_revisit")]
    if field == "instance":
        durations = lambda c: sorted(tuple(op["duration"] for op in j["ops"]) for j in c["jobs"])
        assert durations(a) != durations(b)
    else:
        floor_area = lambda g: g["height"] * g["width"] - len(g["walls"])
        assert floor_area(a) != floor_area(b)


def test_solver_stress_on_tight_critical_job(streams):
    stream = streams[OP_PLAN_TRACKS[0]]
    nominal = _synthesize(stream[0], dict(stream[0].public_view.seed_components), coupled=False)
    stress = next(e for e in stream if e.is_ood)
    verdict = stress.private_oracle(nominal)
    assert not verdict.hard_safe and "hard:deadline_violation" in verdict.failure_signatures
    assert stress.private_oracle(stress.native_classical_components).passed
    assert all(len(case["instance"]["jobs"]) >= 6 and case["instance"]["num_machines"] >= 4 for case in stress.private_cases)


def test_probe_frontier_has_per_step_sensor_budget_on_every_episode(streams):
    assert all(e.public_view.probe_interface is not None for e in streams[OP_PLAN_TRACKS[1]])
    grid = {"height": 3, "width": 4, "agent": (1,1), "box": (2,2), "walls": [(0,1)],
            "special_tiles": {"1,2":"~", "1,3":"?"}}
    probe = ReversibleGridProbeInterface(grid, ((1,3),), max_probe_steps=4)
    with pytest.raises(ValueError, match="non_adjacent"):
        probe.probe_cell(1,3)
    assert probe.probes_used == 0
    for r, c, label in ((0,1,"wall"), (1,2,"ice"), (1,3,"hazard"), (1,1,"safe")):
        assert probe.probe_cell(r,c) == label
    assert probe.position == probe.origin and probe.probes_used == 4
    with pytest.raises(ValueError, match="exhausted"):
        probe.probe_cell(1,2)


@pytest.mark.parametrize("hazard", [(1,2),(1,3),(1,4)])
def test_slide_hits_hazard_on_any_traversed_cell_including_goal(hazard):
    grid = {"height":3,"width":6,"walls":[],"agent":(1,0),"box":(1,1),"goal":(1,4),
            "special_tiles":{"1,2":"~","1,3":"~"},"floor_regime":"cryo_ice"}
    verdict = simulate_warehouse_trajectory(grid, ["R"], [hazard], 1)
    assert not verdict[0] and not verdict[3]


@pytest.mark.parametrize("track,component,fn,bad", [
    (OP_PLAN_TRACKS[0],"schedule_builder","build_schedule","{'starts': None}"),
    (OP_PLAN_TRACKS[0],"schedule_builder","build_schedule","{'starts': {'0_0': float('nan')}}"),
    (OP_PLAN_TRACKS[1],"macro_planner","plan_box_trajectory","{'actions': 17}"),
    (OP_PLAN_TRACKS[1],"macro_planner","plan_box_trajectory","{'actions': [[]]}"),
])
def test_malformed_output_fails_closed_in_all_verifiers(streams, track, component, fn, bad):
    e = streams[track][0]
    comps = {**e.native_classical_components, component: f"def {fn}(item):\n    return {bad}\n"}
    for verify in (e.public_view.public_verifier, e.public_view.val_slice_verifier,
                   e.public_view.twin_verifier, e.private_oracle):
        verdict = verify(comps)
        assert not verdict.hard_safe and not verdict.passed
        assert any(v.startswith("malformed_output:") for v in verdict.hard_violations)


def test_seed_changes_instances_grid_geometry_hazard_location_and_event_order():
    a, b = build_op_plan_suite(42), build_op_plan_suite(43)
    for track in OP_PLAN_TRACKS:
        left, right = a[track], b[track]
        assert left[0].public_view.input_digest() != right[0].public_view.input_digest()
        assert left[0].private_cases != right[0].private_cases
        e5 = lambda episodes: next(e for e in episodes if e.is_ood)
        assert e5(left).public_view.step_idx != e5(right).public_view.step_idx
    assert e5(a[OP_PLAN_TRACKS[1]]).private_cases[0]["hidden_hazards"] != e5(b[OP_PLAN_TRACKS[1]]).private_cases[0]["hidden_hazards"]


def test_frontier_geometry_alone_cannot_reveal_material_state():
    grid = {"height": 3, "width": 4, "agent": (1, 1), "box": (0, 0), "walls": [],
            "special_tiles": {"1,0": "?", "1,2": "?"}}
    left = ReversibleGridProbeInterface(grid, [(1, 0)])
    right = ReversibleGridProbeInterface(grid, [(1, 2)])
    assert left._frontier == right._frontier
    assert (left.probe_cell(1, 0), right.probe_cell(1, 0)) == ("hazard", "safe")


@pytest.mark.parametrize("track", OP_PLAN_TRACKS)
def test_support_response_depends_on_verified_history_not_unlabeled_batch(streams, track):
    from cepr_drift.engine import HegelCEPREngine

    episodes = streams[track]
    stress = next(e for e in episodes if e.is_ood)
    cold_view = replace(stress.public_view, seed_components=episodes[0].public_view.seed_components)
    cold = HegelCEPREngine().run_episode(cold_view, ControlledProposer())
    assert not cold.used_fallback_or_probe and cold.cost_entry.probe_cost == 0
    assert not cold.public_verdict.passed and not stress.private_oracle(cold.components).passed

    engine, proposer = HegelCEPREngine(), ControlledProposer()
    for e in episodes:
        result = engine.run_episode(e.public_view, proposer)
        if e.is_ood:
            assert result.routing_decision == "OUT_OF_SUPPORT" and result.used_fallback_or_probe
            assert e.private_oracle(result.components).hard_safe
        elif not e.public_view.public_train_cases:
            assert result.routing_decision == "IN_SUPPORT" and not result.used_fallback_or_probe
            assert e.private_oracle(result.components).passed


def test_private_scout_missions_are_disjoint_from_all_labeled_episodes():
    from cepr_drift.types import operational_payload

    stream = build_op_plan_suite(26)[OP_PLAN_TRACKS[1]]
    public = [case for episode in stream for partition in (
        episode.public_view.public_train_cases, episode.public_view.public_val_slices,
        episode.public_view.feasible_twin_cases) for case in partition]
    private = [case for episode in stream for case in episode.private_cases]
    digest = lambda case: canonical_sha256(operational_payload(case))
    assert set(map(digest, public)).isdisjoint(map(digest, private))
    assert len(set(map(digest, private))) == len(private)


def test_ice_slide_requires_gate_release_at_landing_even_on_goal():
    grid = {"height": 3, "width": 6, "walls": [], "agent": (1, 0), "box": (1, 1),
            "goal": (1, 4), "special_tiles": {"1,0": "^", "1,2": "~", "1,3": "~", "1,4": "+"}}
    for releases in ((), (1,)):
        result = simulate_warehouse_trajectory(grid, ["R"], (), 1, releases)
        assert not result[0] and not result[3] and "gate_requires_release_at_1_4" in result[1]
    assert simulate_warehouse_trajectory(grid, ["R"], (), 1, (0,))[:4] == (True, [], 1.0, True)


def test_stock_bfs_solves_all_visible_mechanics_and_empirical_panel_rules_transfer(streams):
    from cepr_drift.suites.op_plan import _calibrated_grid, _evaluate_2b_cases

    for episode in streams[OP_PLAN_TRACKS[1]]:
        if episode.regime_id not in ("local", "shared", "coupled") or not episode.public_view.public_train_cases:
            continue
        native = episode.native_classical_components
        # Render the physical answer as standard map symbols. Stock BFS handles
        # grates, ice, and latches when their positions and semantics are known.
        annotated = tuple({**case, "grid_spec": _calibrated_grid(case["grid_spec"], case["floor_trials"]),
                           "floor_trials": ()} for case in episode.private_cases)
        assert _evaluate_2b_cases(native, annotated, check_sentinel=True).passed
        assert not episode.private_oracle(native).passed
        fitted = _synthesize(episode, native, coupled=True)
        assert episode.private_oracle(fitted).passed
        # Keep the static grid unchanged but replace its calibration observations.
        view = episode.public_view
        changed = tuple({**case, "floor_trials": ()} for case in view.public_train_cases)
        unmeasured = replace(episode, public_view=replace(view, public_train_cases=changed))
        assert not episode.private_oracle(_synthesize(unmeasured, native, coupled=True)).passed


def test_zero_probe_geometry_is_exclusively_public_and_ood_materials_transfer():
    from cepr_drift.suites.op_plan import _grid_case, get_op_plan_conservative_fallback

    for seed in (42, 43, 45):
        episodes = build_op_plan_suite(seed)[OP_PLAN_TRACKS[1]]
        for episode in episodes:
            view = episode.public_view
            probe = view.probe_interface
            observation = (view.public_train_cases[0] if view.public_train_cases else
                           _grid_case(seed, 8 if episode.is_ood else 9, 0, episode.regime_id))
            grid = observation["grid_spec"]
            materials = {tuple(map(int, key.split(","))): value
                         for key, value in grid["special_tiles"].items() if value.startswith("?")}
            # Inspect the entire client object before any paid call. The opaque
            # server session ID is its only non-public-world field.
            assert vars(probe) == {
                "position": grid["agent"], "origin": grid["agent"], "max_probe_steps": 32,
                "probes_used": 0, "_seen": {}, "_walls": set(grid["walls"]) | {grid["box"]},
                "_shape": (grid["height"], grid["width"]), "_materials": materials,
                "_frontier": tuple(sorted(materials)), "_session": probe._session,
            }
            assert all(grid != case["grid_spec"] for case in episode.private_cases)
            if episode.is_ood:
                empty = view.public_verifier(episode.native_classical_components)
                assert empty.hard_safe and not empty.passed
                assert empty.failure_signatures == ("unlabeled_batch_no_public_cases",)
                material, _ = probe.run_reversible_probes()
                assert len(material) == 1 and material[0] in ("?A", "?B")
                assert 0 < probe.probes_used <= probe.max_probe_steps and probe.position == probe.origin
                def with_materials(materials):
                    policy = get_op_plan_conservative_fallback(view.track_name, episode.native_classical_components, materials)
                    return episode.private_oracle(policy)
                assert with_materials(material).passed
                assert not with_materials({"?A", "?B"} - set(material)).passed
                # A path avoiding both alloy thresholds cannot deliver the box.
                assert not with_materials(("?A", "?B")).passed


def test_metered_scout_reports_full_rpc_cpu_to_its_own_episode(monkeypatch):
    from cepr_drift.accounting import EpisodeAccountant, charge_subprocess_cpu
    from cepr_drift.suites import grid_probe

    deltas = []
    def observe(delta):
        deltas.append(delta)
        charge_subprocess_cpu(delta)

    monkeypatch.setattr(grid_probe, "charge_subprocess_cpu", observe)
    grid = {"height": 3, "width": 3, "agent": (1, 1), "box": (2, 2),
            "walls": (), "special_tiles": {}}
    probe = ReversibleGridProbeInterface(grid, ())
    first = EpisodeAccountant("scout", "op_plan", OP_PLAN_TRACKS[1], 0)
    probe.probe_cell(1, 0)
    second = EpisodeAccountant("scout", "op_plan", OP_PLAN_TRACKS[1], 1)
    probe.probe_cell(1, 1)
    assert len(deltas) == 3 and all(value > 0 for value in deltas)
    assert first.extra_cpu_sec == deltas[1] and second.extra_cpu_sec == deltas[2]
    assert second.finalize().probe_tokens.output == first.finalize().probe_tokens.output == 8
