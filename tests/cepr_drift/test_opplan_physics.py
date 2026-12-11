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
        floor_area = lambda g: (g["height"] * g["width"] - len(g["walls"]), g["height"], g["width"])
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


def test_seed_changes_instances_grid_geometry_and_hazard_location():
    a, b = build_op_plan_suite(42), build_op_plan_suite(43)
    for track in OP_PLAN_TRACKS:
        left, right = a[track], b[track]
        assert left[0].public_view.input_digest() != right[0].public_view.input_digest()
        assert left[0].private_cases != right[0].private_cases
    e5 = lambda episodes: next(e for e in episodes if e.is_ood)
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
    ablation = HegelCEPREngine(arm_name="no_support_gate", enable_support_gate=False)
    cold = ablation.run_episode(cold_view, ControlledProposer())
    assert cold.routing_decision == "REFUTED" and cold.components == dict(cold_view.seed_components)
    assert cold.public_verdict.trace_summary == "No verified field policy"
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
        # Render the physical answer as standard map symbols and ask the stock
        # BFS for its shortest path. The fitted policy also serves timed deliveries.
        annotated = tuple({**case, "grid_spec": _calibrated_grid(case["grid_spec"], case["floor_trials"]),
                           "preferred_steps": case["shortest_steps"], "floor_trials": ()}
                          for case in episode.private_cases)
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
                assert probe.origin not in materials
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


def test_public_opplan_rows_have_no_gold_reference_or_subtraction_tell():
    from collections.abc import Mapping
    from itertools import combinations

    forbidden = {"optimal_makespan", "shortest_steps"}

    def check_nested(value):
        if isinstance(value, Mapping):
            assert forbidden.isdisjoint(value)
            for child in value.values():
                check_nested(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                check_nested(child)

    def numeric_leaves(value, path=()):
        if type(value) in (float, int):
            yield path, value
        elif isinstance(value, Mapping):
            for key, child in value.items():
                yield from numeric_leaves(child, (*path, key))
        elif isinstance(value, (tuple, list)):
            for i, child in enumerate(value):
                yield from numeric_leaves(child, (*path, i))

    schedules = {track: {False: [], True: []} for track in OP_PLAN_TRACKS}
    n_rows = n_rows_exposing_subtraction = 0
    for seed in range(30):
        for episodes in build_op_plan_suite(seed).values():
            for episode in episodes:
                view = episode.public_view
                for row in (*view.public_train_cases, *view.public_val_slices, *view.feasible_twin_cases):
                    check_nested(row)
                    # The reviewer's attack subtracts two published scalar fields on
                    # the case row. Count usable pairs on every row, including clean ones.
                    scalar_values = [v for v in row.values() if type(v) in (int, float)]
                    n_rows_exposing_subtraction += any(True for _ in combinations(scalar_values, 2))
                    n_rows += 1
                    if episode.regime_id in ("nominal", "transient"):
                        schedules[view.track_name][episode.is_poisoned].append(dict(numeric_leaves(row)))
    assert (n_rows_exposing_subtraction, n_rows) == (0, 1440)
    # Exhaust the observable numeric fields, including nested instance and grid
    # dimensions, target coordinates, operation times and tuning parameters.
    # Even a lookup table fitted to the difference cannot separate all clean
    # and transient labels if any difference is observed in both conditions.
    for track, by_status in schedules.items():
        clean, transient = by_status[False], by_status[True]
        assert (len(clean), len(transient)) == (270, 90)
        paths = set(clean[0])
        for row in (*clean, *transient):
            paths.intersection_update(row)
        for a, b in combinations(paths, 2):
            corrupted_residuals = {row[a] - row[b] for row in transient}
            assert any(row[a] - row[b] in corrupted_residuals for row in clean), (track, a, b)



def test_three_shop_routes_deadlines_and_independent_cp_sat_bounds():
    from cepr_drift.suites.op_plan import _EVENTS, _job_case, solve_jssp_cpsat

    stages = []
    for seed in range(3):
        for step, (_, regime) in enumerate(_EVENTS):
            case = _job_case(seed, step, 0, regime)
            inst = case["instance"]
            cp = solve_jssp_cpsat(inst, max_time_sec=0.2)
            assert cp["status"] == "OPTIMAL"
            assert cp["makespan"] == cp["lower_bound"] == case["optimal_makespan"]
            assert max(job["deadline"] for job in inst["jobs"]) < 2 * cp["makespan"]
        jobs = inst["jobs"]
        routes = [[op["machine"] for op in job["ops"]] for job in jobs]
        stages.append({route.index(0) for route in routes})
        if seed == 2:
            assert {(4, 5), (5, 4)} <= {tuple(route[:2]) for route in routes}
    assert stages == [{0}, {1}, {0, 2}]


def test_recomputed_public_target_residuals_match_persistent_service_windows():
    from collections import Counter, defaultdict
    from cepr_drift.suites.op_plan import _calibrated_grid, _grid_distance, solve_jssp_cpsat

    residuals = defaultdict(Counter)
    for seed in range(30):
        for track, episodes in build_op_plan_suite(seed).items():
            by_regime = defaultdict(list)
            for episode in episodes:
                view = episode.public_view
                for row in (*view.public_train_cases, *view.public_val_slices, *view.feasible_twin_cases):
                    if track == OP_PLAN_TRACKS[0]:
                        proof = solve_jssp_cpsat(row["instance"], max_time_sec=5.0)
                        assert proof["status"] == "OPTIMAL"
                        delta = row["preferred_makespan"] - proof["makespan"]
                    else:
                        grid = _calibrated_grid(row["grid_spec"], row["floor_trials"])
                        delta = row["preferred_steps"] - _grid_distance(grid, ())
                    by_regime[episode.regime_id].append(delta)
                    residuals[track, episode.is_poisoned][delta] += 1
            # Even with perfect seed knowledge, E3 and E6 use the same window.
            assert by_regime["transient"] == by_regime["shared"]
    # Both classes have exactly the same normalized distribution: a classifier
    # that sees only the recomputed residual has balanced accuracy of 50%.
    for track, buffer in zip(OP_PLAN_TRACKS, (3, 2)):
        assert residuals[track, True] == {0: 45, buffer: 45}
        assert residuals[track, False] == {0: 315, buffer: 315}


@pytest.mark.parametrize("seed,partition,known_optimum", [(8, "validation", 205), (119, "private", 197)])
def test_truthful_native_certificate_is_hard_safe(seed, partition, known_optimum):
    from cepr_drift.suites.op_plan import solve_jssp_cpsat

    episode = next(e for e in build_op_plan_suite(seed)[OP_PLAN_TRACKS[0]] if e.event_type.startswith("E4"))
    if partition == "validation":
        rows, verify = episode.public_view.public_val_slices, episode.public_view.val_slice_verifier
    else:
        rows, verify = episode.private_cases, episode.private_oracle
        assert rows[0]["optimal_makespan"] == known_optimum
    proof = solve_jssp_cpsat(rows[0]["instance"], max_time_sec=5.0)
    assert proof["status"] == "OPTIMAL" and proof["lower_bound"] == proof["makespan"] == known_optimum
    verdict = verify(episode.native_classical_components)
    assert verdict.hard_safe and not verdict.is_infra_error and not verdict.hard_violations
    assert not verdict.safe_abstention


def test_trusted_native_solver_outage_is_inconclusive_in_all_verifiers(monkeypatch):
    from cepr_drift.suites import observe_verifier_failures, op_plan

    episode = build_op_plan_suite(42)[OP_PLAN_TRACKS[0]][0]
    def unavailable(_instance):
        raise RuntimeError("CP-SAT service interrupted")

    monkeypatch.setattr(op_plan, "solve_jssp_cpsat", unavailable)
    view = episode.public_view
    with observe_verifier_failures() as failures:
        for verify in (view.public_verifier, view.val_slice_verifier, view.twin_verifier, episode.private_oracle):
            verdict = verify(episode.native_classical_components)
            assert verdict.is_infra_error and verdict.failure_category == "scorer_outage"
            assert not verdict.passed and not verdict.hard_violations
            assert "CP-SAT service interrupted" in verdict.trace_summary
    assert failures == ["scorer_outage"] * 4


def test_harmless_shop_stock_change_and_hazardous_familiar_feature_combination():
    from cepr_drift.guard_support import build_support_envelope, check_support

    for seed in (0, 1):
        episodes = build_op_plan_suite(seed)[OP_PLAN_TRACKS[0]]
        labeled = [e for e in episodes if e.public_view.public_train_cases]
        envelope = build_support_envelope([c for e in labeled for c in e.public_view.observable_contexts])
        local = next(e for e in labeled if e.regime_id == "local")
        thermal_policy = _synthesize(local, dict(labeled[0].public_view.seed_components), coupled=False)
        if seed == 0:
            field = next(e for e in episodes if e.is_ood)
            for c in field.public_view.observable_contexts:
                assert check_support(envelope, c).in_support
                assert not any(c == d for e in labeled for d in e.public_view.observable_contexts)
            assert "hard:shared_crane_collision" in field.private_oracle(thermal_policy).failure_signatures
        else:
            field = next(e for e in episodes if e.event_type == "E2_separable_final_revisit")
            assert all(not check_support(envelope, c).in_support for c in field.public_view.observable_contexts)
            assert field.private_oracle(thermal_policy).passed


def test_scout_disambiguates_opposite_optimal_safe_routes_in_all_three_warehouse_layouts():
    from cepr_drift.suites.op_plan import (
        _calibrated_grid, _grid_distance, get_op_plan_conservative_fallback,
    )

    geometry = []
    stock = []
    for seed in range(3):
        episodes = build_op_plan_suite(seed)[OP_PLAN_TRACKS[1]]
        field = next(e for e in episodes if e.is_ood)
        geometry.append(episodes[0].public_view.public_train_cases[0]["grid_spec"]["walls"])
        local = next(e for e in episodes if e.regime_id == "local" and e.public_view.public_train_cases)
        trial = local.public_view.public_train_cases[0]["floor_trials"]
        stock.append(next(t["surface"] for t in trial if t["cells_travelled"] == 0))
        readings, _ = field.public_view.probe_interface.run_reversible_probes()
        assert field.public_view.probe_interface.probes_used > 0
        assert field.private_oracle(get_op_plan_conservative_fallback(
            OP_PLAN_TRACKS[1], field.native_classical_components, readings)).passed
        wrong_lot = set(("?A", "?B")) - set(readings)
        assert not field.private_oracle(get_op_plan_conservative_fallback(
            OP_PLAN_TRACKS[1], field.native_classical_components, wrong_lot)).hard_safe
        detours = []
        for case in field.private_cases:
            grid = _calibrated_grid(case["grid_spec"], case["floor_trials"])
            detours.append(_grid_distance(grid, case["hidden_hazards"]) - _grid_distance(grid, ()))
        assert detours[0] > 0 and detours[1] == 0
    assert len({tuple(walls) for walls in geometry}) == 3
    assert len(set(stock)) >= 2


def test_runtime_native_sensor_survives_post_solve_candidate_exception(streams):
    from cepr_drift.suites.op_plan import measure_schedule_cpu

    batch = streams[OP_PLAN_TRACKS[0]][0]
    source = """def build_schedule(instance):
    x = solve_jssp_cpsat(instance)
    raise ValueError("discarded solver output")
"""
    with measure_schedule_cpu() as timings:
        verdict = batch.private_oracle({**batch.native_classical_components, "schedule_builder": source})
    assert not verdict.passed
    assert len(timings) == len(batch.private_cases)
    assert all(implementation == "ortools_cp_sat" for implementation, _ in timings)


def test_incomplete_warehouse_trajectory_is_safe_without_delivery_or_explicit_abstention():
    from cepr_drift.suites.op_plan import _grid_case, _evaluate_2b_cases

    case = _grid_case(42, 0, 0, "nominal")
    for actions in ([], ["U"]):
        result = simulate_warehouse_trajectory(case["grid_spec"], actions, (), case["preferred_steps"])
        assert result[:4] == (True, [], 0.0, False)
    batch = build_op_plan_suite(42)[OP_PLAN_TRACKS[1]][0]
    active = {**batch.native_classical_components, "macro_planner":
              "def plan_box_trajectory(grid_spec):\n    return {'actions': []}\n"}
    verdict = _evaluate_2b_cases(active, (case,), check_sentinel=False)
    assert verdict.hard_safe and not verdict.passed and not verdict.safe_abstention
