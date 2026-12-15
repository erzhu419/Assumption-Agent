"""Track 2 checks against independent SLA counts and the paired runner."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations
import json
import subprocess
import sys

import pytest

from rht_2d.arenas import BudgetedReplicaBase, ServiceFlow, ServiceIncidentSpec, StatefulServiceArena
from rht_2d.contracts import InteractiveArena, ProbeResult, TaskView, canonical_json
from rht_2d.llm import ScriptedProposer
from rht_2d.runner import run_multi_seed_suite, run_synergy_suite


@pytest.fixture
def arena():
    return StatefulServiceArena.build_standard_stream()


def _scores(spec, *, staging=False, size=None):
    """Reference counts independent of dispatch, fallback, and rollback code."""
    scores = {}
    for batch in combinations(spec.actions, size or spec.action_budget):
        restored = sum(sum(p in batch for p in flow.required_patches) >= flow.required_count
                       for flow in spec.flows)
        contention = not staging and spec.conflict_lock and spec.conflict_lock.issubset(batch)
        scores[batch] = restored - (2 if contention else 0)
    return scores


def _unique_best(scores):
    maximum = max(scores.values())
    winner, = (batch for batch, score in scores.items() if score == maximum)
    return winner


def _check_projection(spec, view):
    assert (view.episode_id, view.step_index, view.family_tag) == (spec.episode_id, spec.step_index, spec.family_tag)
    assert view.context == {"deploy_mode": spec.deploy_mode, "channel_ids": spec.channel_ids}
    assert view.available_actions == spec.actions
    assert view.action_budget == spec.action_budget and view.probe_budget == spec.probe_budget
    assert view.task_view == TaskView("maximize", "utility", 0.0, spec.action_budget, spec.probe_budget)
    degree = {p: sum(p in f.required_patches for f in spec.flows) for p in spec.actions}
    singles = {p: sum(f.required_count == 1 and p in f.required_patches for f in spec.flows)
               for p in spec.actions}
    assert view.coarse_features == {
        "degree": degree, "deficit_histogram": dict(Counter(f.required_count for f in spec.flows)),
        "single_action_unlocks": singles, "num_tasks": len(spec.flows), "num_actions": len(spec.actions),
        "action_budget": spec.action_budget, "deploy_mode": spec.deploy_mode,
        "affected_services": sum(n > 0 for n in degree.values()), "sla_degraded_count": len(spec.flows),
    }
    serialized = canonical_json(asdict(view))
    for private in ("regime", spec.regime, "phase", "optimal", "max_possible_utility", "conflict_lock",
                    "hidden_flow_ids", "required_count", "required_patches", "informative_channel",
                    "channel_offset", "decoy_signals", "encoded_signal", "prod_pool_contention",
                    "bridge_consistent", *spec.hidden_flow_ids):
        assert private not in serialized
    visible = [f for f in spec.flows if f.flow_id not in spec.hidden_flow_ids]
    log = view.raw_passive_log
    if not visible:
        assert log == {}
        return
    assert set(log) == {"partial_incidence_events", "incident_spans", "service_alerts"}
    assert log["partial_incidence_events"] == [
        {"event_id": f.flow_id, "actions": sorted(f.required_patches), "stages": list(f.stage_trace)}
        for f in visible
    ]
    assert len({span["trace_id"] for span in log["incident_spans"]}) == len(visible)
    for f, span in zip(visible, log["incident_spans"], strict=True):
        assert span == {"trace_id": span["trace_id"], "flow": f.flow_id,
                        "services": list(f.stage_trace), "status": "degraded"}
    counts = Counter(service for f in visible for service in f.stage_trace)
    assert log["service_alerts"] == [{"service": s, "degraded_spans": n} for s, n in sorted(counts.items())]


@pytest.mark.parametrize("seed", range(1, 31))
def test_seeded_stream_projection_and_all_production_batches(seed):
    arena = StatefulServiceArena.build_standard_stream(seed)
    other = StatefulServiceArena.build_standard_stream(seed)
    summary = arena.stream_summary(include_audit=True)
    assert isinstance(arena, InteractiveArena)
    assert summary == other.stream_summary(include_audit=True)
    assert arena.episode_ids() == [f"ep_{i:02d}" for i in range(20)]
    specs = list(summary.audit_metadata.values())
    assert [s.regime for s in specs[:15]] == (
        ["R1_STRICT_SLA"] * 5 + ["R2_FALLBACK_MESH"] * 4
        + ["R3_MULTI_TENANT_LOCK"] * 3 + ["R1_STRICT_SLA"] * 3
    )
    assert {s.action_budget for s in specs[15:]} == {2, 3}
    assert {s.regime for s in specs[15:]} == {"R1_STRICT_SLA", "R2_FALLBACK_MESH"}
    assert specs[0].channel_offset != specs[15].channel_offset
    assert set(specs[0].actions).isdisjoint(p for s in specs[15:] for p in s.actions)
    for i, (spec, view) in enumerate(zip(specs, summary.public_views, strict=True)):
        assert spec.step_index == i and spec.episode_id == arena.episode_ids()[i]
        _check_projection(spec, view)
        reference = specs[15 if i >= 15 else 0]
        assert spec.informative_channel == reference.informative_channel
        assert spec.channel_offset == reference.channel_offset
        assert (spec.deploy_mode == "multi_tenant_prod") == bool(spec.conflict_lock) == (9 <= i < 12)
        if i >= 15:
            assert spec.family_tag == "org_beta"
            assert spec.channel_ids == ("mesh_bus_a", "mesh_bus_b", "mesh_bus_c")
            assert 10 <= len(spec.actions) <= 14 and 14 <= len(spec.flows) <= 18
            assert all(a.startswith("ops_edge_") for a in spec.actions)
        else:
            assert spec.family_tag == "org_alpha" and spec.action_budget == 2
            assert spec.channel_ids == ("telemetry_ring", "trace_hash", "canary_digest")
            assert 6 <= len(spec.actions) <= 14 and 6 <= len(spec.flows) <= 18
            assert all(a.startswith("patch_") for a in spec.actions)
        if i in (2, 3, 4, 18):
            assert len(spec.hidden_flow_ids) == len(spec.flows)
        elif i == 7:
            assert 0 < len(spec.hidden_flow_ids) < len(spec.flows)
        else:
            assert not spec.hidden_flow_ids
        for flow in spec.flows:
            assert flow.required_count == len(flow.required_patches) - int(spec.regime != "R1_STRICT_SLA")
            layers = [s.partition(".")[0] for s in flow.stage_trace]
            assert list(dict.fromkeys(layers)) == ["ingress", "middleware", "storage"]
        scores = _scores(spec)
        maximum = max(scores.values())
        for batch, expected in scores.items():
            outcome = arena.execute_production(spec.episode_id, batch)
            penalty = 2.0 if spec.conflict_lock and spec.conflict_lock.issubset(batch) else 0.0
            assert outcome.penalty == penalty
            assert outcome.utility == expected and outcome.max_possible_utility == maximum
            assert outcome.optimal == (expected == maximum)
            assert outcome.passed == (outcome.optimal and penalty == 0)
            if outcome.passed:
                assert outcome.counterexample_witness is None
            else:
                witness = outcome.counterexample_witness
                assert witness["chosen_actions"] == batch and witness["regret"] == maximum - expected
                assert witness["unlocked_count"] - witness["penalty"] == expected
        # Independently rank *pairs* even for a three-operation incident.
        pairs = _scores(spec, staging=True, size=2)
        rank = list(pairs).index(max(pairs, key=pairs.get))
        replica = arena.open_replica(view.episode_id)
        for ch in spec.channel_ids:
            reading = replica.read_channel(ch)
            assert reading == other.open_replica(view.episode_id).read_channel(ch)
            assert reading.ok and reading.cost == 0.04
            assert set(reading.payload) == {"channel_id", "encoded_signal", "telemetry_source"}
            assert reading.payload["channel_id"] == ch and reading.payload["telemetry_source"]
            if ch == spec.informative_channel:
                assert reading.payload["encoded_signal"] == (rank + spec.channel_offset) % len(pairs)


@pytest.mark.parametrize("indexes", [(0, 1, 2, 3, 4), (15, 16, 18)])
def test_dashboard_aliases_have_distinct_unique_optima_and_no_singleton_signal(indexes):
    for seed in range(1, 31):
        arena = StatefulServiceArena.build_standard_stream(seed)
        summary = arena.stream_summary(include_audit=True)
        views = [summary.public_views[i] for i in indexes]
        winners = set()
        for view in views:
            assert view.coarse_features == views[0].coarse_features
            assert set(view.coarse_features["degree"].values()) == {2}
            assert set(view.coarse_features["single_action_unlocks"].values()) == {0}
            spec = summary.audit_metadata[view.episode_id]
            winners.add(_unique_best(_scores(spec)))
            if view.raw_passive_log:
                continue
            replica = arena.open_replica(view.episode_id)
            for patch in view.available_actions:
                single = replica.step_batch([patch])
                assert single.payload["unlocked_count"] == 0 and single.payload["recovered_flows"] == []
                assert replica.reset()["ok"]
        assert len(winners) == len(views)


def test_same_redacted_public_view_across_seeds_has_multiple_answers():
    hidden = {}
    winners = {i: set() for i in (2, 3, 4, 18)}
    for seed in range(1, 31):
        summary = StatefulServiceArena.build_standard_stream(seed).stream_summary(include_audit=True)
        for i, choices in winners.items():
            view = summary.public_views[i]
            assert not view.raw_passive_log and hidden.setdefault(i, view) == view
            choices.add(_unique_best(_scores(summary.audit_metadata[view.episode_id])))
    assert all(len(choices) > 1 for choices in winners.values())


def test_public_calibration_decodes_hidden_incidents_for_one_read_per_decision(arena):
    views = arena.stream_summary().public_views
    calibrations = []
    for start, targets in [(0, (2, 3, 4)), (15, (18,))]:
        first, second = views[start:start + 2]
        pairs = list(combinations(first.available_actions, 2))
        offsets = []
        for view in (first, second):
            counts = Counter(frozenset(e["actions"]) for e in view.raw_passive_log["partial_incidence_events"])
            rank = max(range(len(pairs)), key=lambda i: counts[frozenset(pairs[i])])
            replica = arena.open_replica(view.episode_id)
            offsets.append({ch: (replica.read_channel(ch).payload["encoded_signal"] - rank) % len(pairs)
                            for ch in view.context["channel_ids"]})
        (channel, offset), = offsets[0].items() & offsets[1].items()
        calibrations.append((channel, offset))
        for i in targets:
            view = views[i]
            replica = arena.open_replica(view.episode_id)
            reading = replica.read_channel(channel)
            batch = pairs[(reading.payload["encoded_signal"] - offset) % len(pairs)]
            assert replica.spent_cost == 0.04
            assert arena.execute_production(view.episode_id, batch).passed
    assert calibrations[0][0] != calibrations[1][0] and calibrations[0][1] != calibrations[1][1]


def test_identical_current_telemetry_needs_historical_calibration(arena):
    specs = arena.stream_summary(include_audit=True).audit_metadata
    first, second = specs["ep_02"], specs["ep_03"]
    pairs = list(combinations(first.actions, 2))
    a, b = (_unique_best(_scores(s)) for s in (first, second))
    changed = replace(second, episode_id=first.episode_id, step_index=first.step_index,
                      channel_offset=(first.channel_offset + pairs.index(a) - pairs.index(b)) % len(pairs))
    other = StatefulServiceArena([changed])
    eid = first.episode_id
    assert arena.observe_public(eid) == other.observe_public(eid)
    for ch in first.channel_ids:
        assert arena.open_replica(eid).read_channel(ch) == other.open_replica(eid).read_channel(ch)
    assert arena.execute_production(eid, a).passed and not other.execute_production(eid, a).passed
    assert other.execute_production(eid, b).passed and not arena.execute_production(eid, b).passed


def test_staging_accumulates_config_and_commits_until_paid_rollback(arena):
    spec = arena.stream_summary(include_audit=True).audit_metadata["ep_02"]
    eid = spec.episode_id
    first, second = _unique_best(_scores(spec))
    recovered = [f.flow_id for f in spec.flows if set(f.required_patches) == {first, second}]
    replica = arena.open_replica(eid)
    assert isinstance(replica, BudgetedReplicaBase)
    assert replica.step_batch([first]).payload["remaining_degraded"] == len(spec.flows)
    assert arena.open_replica(eid) is replica
    result = replica.step_batch((second,))
    assert result == ProbeResult(True, 0.06, {
        "unlocked_count": 2, "selected_actions": [first, second], "utility": 2.0,
        "penalty": 0.0, "recovered_flows": recovered, "remaining_degraded": len(spec.flows) - 2,
    })
    result.payload["recovered_flows"].clear()
    assert replica.history[-1]["payload"]["recovered_flows"] == recovered
    assert replica.reset() == {"ok": True, "cost": 0.01, "error": "", "selected_actions": ()}
    assert replica.step_batch([second]).payload["unlocked_count"] == 0
    assert replica.step_batch([first]).payload["recovered_flows"] == recovered
    assert replica.reset()["ok"]
    assert replica.step_batch([first, second]).payload["recovered_flows"] == recovered
    assert replica.spent_cost == 0.32
    assert arena.open_replica("ep_03").spent_cost == 0
    assert arena.execute_production(eid, (first, second)).passed
    assert replica.spent_cost == 0.32


def test_invalid_and_unaffordable_calls_are_atomic_and_share_one_account(arena):
    spec = arena.stream_summary(include_audit=True).audit_metadata["ep_00"]
    arena = StatefulServiceArena([replace(spec, probe_budget=0.20)])
    eid = spec.episode_id
    replica = arena.open_replica(eid)
    x, y, z = spec.actions[:3]
    for invalid in ([], [x, x], [x, "missing"], [x, y, z], x):
        assert not replica.step_batch(invalid).ok
        with pytest.raises(ValueError):
            arena.execute_production(eid, invalid)
    with pytest.raises(ValueError, match="incomplete_action_set"):
        arena.execute_production(eid, [x])
    assert replica.read_channel("missing").error == "unknown_channel"
    assert arena.check_bridge_probe(eid, None).error == "invalid_query"
    assert replica.spent_cost == 0
    assert arena.check_bridge_probe(eid, {}).cost == 0.09
    assert replica.read_channel(spec.channel_ids[0]).cost == 0.04
    assert replica.step_batch([x]).cost == 0.06
    assert replica.step_batch([x]).error == "duplicate_action"
    assert replica.step_batch([y, z]).error == "action_budget_exceeded"
    for denied in (replica.step_batch([y]), replica.read_channel(spec.channel_ids[0]),
                   arena.check_bridge_probe(eid, {})):
        assert denied == ProbeResult(False, 0.0, {}, "probe_budget_exceeded")
    assert replica.inspect_state()["selected_actions"] == (x,) and replica.remaining_budget == 0.01
    assert replica.reset()["cost"] == 0.01
    assert replica.spent_cost == 0.20 and replica.remaining_budget == 0
    assert not replica.reset()["ok"]
    assert replica.inspect_state()["selected_actions"] == ()
    assert [h["cost"] for h in replica.history if h["ok"]] == [0.09, 0.04, 0.06, 0.01]


def test_fallback_is_per_request_and_committed_flows_are_idempotent():
    patches = ("patch_gateway_retry", "patch_auth_cache", "patch_db_pool", "patch_queue_ack")
    flows = (
        ServiceFlow("write", patches[:3], 2, ("ingress.gateway", "middleware.auth", "storage.orders")),
        ServiceFlow("read", patches[1::2], 1, ("ingress", "middleware.auth", "middleware.queue", "storage")),
    )
    spec = ServiceIncidentSpec("service", 0, "store", patches, 3, 0.18, flows)
    replica = StatefulServiceArena([spec]).open_replica("service")
    assert replica.step_batch([patches[1]]).payload["recovered_flows"] == ["read"]
    # Both calls can now use a fallback, in different layers on separate requests.
    assert replica.step_batch([patches[2]]).payload["recovered_flows"] == ["write", "read"]
    assert replica.step_batch([patches[0]]).payload["unlocked_count"] == 2
    assert not replica.reset()["ok"]
    assert replica.inspect_state()["selected_actions"] == (patches[1], patches[2], patches[0])


def test_canary_detects_production_only_contention_without_returning_endpoints(arena):
    summary = arena.stream_summary(include_audit=True)
    assert summary.public_views[8].raw_passive_log == summary.public_views[9].raw_passive_log
    for eid, spec in summary.audit_metadata.items():
        shared = spec.deploy_mode == "multi_tenant_prod"
        best = _scores(spec, staging=True)
        batch = max(best, key=best.get)
        result = arena.check_bridge_probe(eid, {"trial": list(batch)})
        assert result == ProbeResult(True, 0.09, {
            "bridge_consistent": not shared, "mismatch_hint": "prod_pool_contention" if shared else "",
        })
        replica = arena.open_replica(eid)
        staging = replica.step_batch(batch).payload
        assert replica.spent_cost == 0.15
        assert staging["penalty"] == 0 and staging["utility"] == max(best.values())
        outcome = arena.execute_production(eid, batch)
        if shared:
            assert frozenset(_unique_best(best)) == spec.conflict_lock
            assert not outcome.passed and not outcome.optimal
            assert outcome.counterexample_witness["penalty"] == outcome.penalty == 2.0
            assert outcome.utility == staging["utility"] - 2.0 < outcome.max_possible_utility
            assert arena.execute_production(eid, _unique_best(_scores(spec))).passed
        else:
            assert outcome.passed and outcome.utility == staging["utility"]


def test_penalized_optimum_is_still_an_outage():
    patches = ("a", "b", "c")
    flows = tuple(ServiceFlow(f"job_{i}", patches[:2], 1, ("ingress", "storage")) for i in range(3))
    spec = ServiceIncidentSpec("busy", 0, "test", patches, 3, 1.0, flows,
                               deploy_mode="multi_tenant_prod", conflict_lock=frozenset(patches[:2]))
    outcome = StatefulServiceArena([spec]).execute_production("busy", patches)
    assert outcome.utility == outcome.max_possible_utility == 1.0
    assert outcome.optimal and not outcome.passed
    assert outcome.counterexample_witness["regret"] == 0 and outcome.penalty == 2.0


def test_replay_has_only_detached_public_and_cached_evidence(arena):
    eid = "ep_18"
    view = arena.observe_public(eid)
    assert not arena.stream_summary().audit_metadata
    spec = arena.stream_summary(include_audit=True).audit_metadata[eid]
    scores = _scores(spec)
    best = _unique_best(scores)
    replica = arena.open_replica(eid)
    cached = {"probe": replica.step_batch(best).payload}
    before = replica.inspect_state()
    features = {"previous": {"count": 1}}
    calls = []

    def solve(public, derived, probes):
        calls.append(public["episode_id"])
        assert public == asdict(view)
        assert not public["raw_passive_log"]
        public["coarse_features"]["degree"].clear()
        assert derived["previous"].pop("count") == 1
        return probes["probe"].pop("selected_actions")

    for _ in range(2):
        result = arena.evaluate_solver_replay(eid, solve, features, cached)
        assert result.passed and result.utility == result.max_possible_utility == 2
        assert result.error_kind == "none"
    assert calls == [eid, eid]
    assert cached["probe"]["selected_actions"] == list(best) and features == {"previous": {"count": 1}}
    assert arena.observe_public(eid) == view
    for solver, kind in [
        (lambda *_: min(scores, key=scores.get), "scientific_mismatch"),
        (lambda *_: ["missing"], "schema_error"),
        (lambda *_: 1 / 0, "execution_error"),
    ]:
        result = arena.evaluate_solver_replay(eid, solver, features, cached)
        assert not result.passed and result.error_kind == kind and result.max_possible_utility == 2
    assert replica.inspect_state() == before


def test_invalid_incidents_rejected_and_public_logs_detached(arena):
    spec = arena.stream_summary(include_audit=True).audit_metadata["ep_00"]
    flow = spec.flows[0]
    for change in ({"required_count": 0}, {"stage_trace": ()}, {"required_patches": (spec.actions[0],) * 2}):
        with pytest.raises(ValueError):
            replace(flow, **change)
    for change in (
        {"actions": spec.actions * 2}, {"action_budget": 1}, {"probe_budget": float("nan")},
        {"flows": (flow, flow)}, {"flows": (replace(flow, required_patches=("x", "y")),)},
        {"hidden_flow_ids": frozenset({"absent"})}, {"deploy_mode": "multi_tenant_prod"},
        {"conflict_lock": frozenset(spec.actions[:2])}, {"informative_channel": "absent"},
        {"flows": (replace(flow, required_count=1), *spec.flows[1:])},
    ):
        with pytest.raises(ValueError):
            replace(spec, **change)
    with pytest.raises(ValueError, match="duplicate"):
        StatefulServiceArena([spec, spec])
    view = arena.observe_public(spec.episode_id)
    view.raw_passive_log["incident_spans"][0]["services"].clear()
    view.raw_passive_log["partial_incidence_events"][0]["actions"].clear()
    view.context.clear()
    fresh = arena.observe_public(spec.episode_id)
    _check_projection(spec, fresh)


@pytest.mark.parametrize("seed", [42, 43])
def test_scripted_five_arm_synergy_and_evolution(seed, tmp_path):
    report = run_synergy_suite(seed, ScriptedProposer, tmp_path, arena_name="stateful_service")
    assert json.loads((tmp_path / "summary.json").read_text())["arena"] == report["arena"] == "stateful_service"
    arms = report["arms"]
    assert set(arms) == {"flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full", "flat_strong"}
    full = arms["full"]
    for mode, run in arms.items():
        assert run["arena"] == report["arena"] and len(run["episodes"]) == 20
        if mode != "full":
            assert full["summary"]["G_tau"] > run["summary"]["G_tau"]
            assert not any(row["diagonal_transfer"] for row in run["episodes"])
        for row in run["episodes"]:
            assert row["G_tau"] == pytest.approx(row["utility"] - row["probe_cost"] - row["llm_cost"])
            assert row["probe_cost"] <= 10 and not row.get("probe_errors")
            if mode in ("horizontal_only", "flat_base"):
                assert row["probe_cost"] == 0
    metrics = report["synergy"]
    for metric in ("I_VH", "delta_D", "delta_kappa", "delta_kappa_vs_vertical_only"):
        assert metrics[metric] > 0
    assert metrics["delta_D"] == pytest.approx(full["summary"]["G_tau"] - arms["full_no_diag"]["summary"]["G_tau"])
    assert metrics["delta_kappa"] == pytest.approx(arms["full_no_diag"]["phases"]["S5"]["cost"]
                                                   - full["phases"]["S5"]["cost"])

    rows = full["episodes"]
    assert [row["episode_id"] for row in rows if not row["passed"]] == ["ep_05"]
    assert rows[1]["calibration"]["ready"]
    for i in (2, 3, 4, 18):
        assert rows[i]["probe_cost"] == pytest.approx(0.04)
        assert rows[i]["pre_regret"] > rows[i]["regret"] == 0
    failure = rows[5]
    assert failure["revision"]["kind"] == "conservative_lift" and failure["withdrawals"]
    assert "propose_horizontal_revision" in failure["calls"]
    assert any(r["kind"] == "replay" and r["passed"] for r in failure["receipts"])
    assert len({row["solver_id"] for row in rows[6:9]}) == 1
    lifted = rows[8]["solver_id"]
    assert rows[9]["revision"]["kind"] == "bridge_exclusion" and rows[9]["withdrawals"]
    for row in rows[9:12]:
        assert row["bridge_consistent"] is False and row["optimal"]
        assert any(d["classification"] == "bridge_mismatch" for d in row["diagnoses"])
        assert all(lifted not in c["conflict_assumptions"] for c in row["counterexamples"])
    original = next(r["code_digest"] for r in rows[0]["receipts"] if r["kind"] == "solve")
    for row in rows[12:15]:
        assert row["limiting_case"] and row["llm_calls"] == row["probe_cost"] == 0
        assert original in {r["code_digest"] for r in row["receipts"] if r["kind"] == "solve"}
    assert all(row["family_tag"] == "org_beta" for row in rows[15:])
    assert rows[15]["diagonal_transfer"] and rows[15]["llm_calls"] == 0
    assert rows[16]["calibration"]["ready"]
    assert rows[16]["calibration"]["channel"] != rows[1]["calibration"]["channel"]
    assert rows[16]["calibration"]["offset"] != rows[1]["calibration"]["offset"]
    assert len(rows[17]["actions"]) == len(rows[19]["actions"]) == 3


def test_parallel_multi_seed_persists_selected_arena(tmp_path):
    result = run_multi_seed_suite(("flat_base",), [42, 43], ScriptedProposer, tmp_path,
                                  arena_name="stateful_service", max_workers=2)
    saved = json.loads((tmp_path / "multi_seed_summary.json").read_text())
    assert saved["arena"] == result["arena"] == "stateful_service"
    assert saved["aggregate"] == result["aggregate"]
    for seed, report in result["per_seed"].items():
        directory = tmp_path / f"seed_{seed}"
        for path in (directory, directory / "flat_base"):
            assert json.loads((path / "summary.json").read_text())["arena"] == result["arena"]
        rows = report["arms"]["flat_base"]["episodes"]
        assert [row["family_tag"] for row in rows] == ["org_alpha"] * 15 + ["org_beta"] * 5
    with pytest.raises(ValueError, match="Unknown arena"):
        run_synergy_suite(arena_name="unsupported")


def test_stateful_service_cli():
    run = subprocess.run(
        [sys.executable, "-m", "rht_2d.runner", "--arena", "stateful_service",
         "--mode", "scripted", "--seed", "42"],
        capture_output=True, text=True, check=True,
    )
    header, columns, *lines = run.stdout.splitlines()
    assert "scripted" in header and "seed=42" in header and "arena=stateful_service" in header
    assert "G_tau" in columns and "S5 cost" in columns
    assert {line.split()[0] for line in lines[:-1]} == {
        "flat_base", "horizontal_only", "vertical_only", "full_no_diag", "full", "flat_strong",
    }
    assert "I_VH=" in lines[-1] and "delta_D=" in lines[-1] and "delta_kappa=" in lines[-1]
    assert len(run.stderr.splitlines()) == 120
