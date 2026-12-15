"""Behavioral checks for the Track 1 observation boundary and exact evaluator."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import combinations

import pytest

from rht_2d.arenas import BudgetedReplicaBase, HyperEpisodeSpec, HyperProtoArena, HyperTask
from rht_2d.contracts import InteractiveArena, ReplicaSandbox, canonical_json


@pytest.fixture
def arena():
    return HyperProtoArena.build_standard_stream()


def _scores(spec, *, with_locks=True):
    """Independent exhaustive oracle, including ties."""
    scores = {}
    for batch in combinations(spec.actions, spec.action_budget):
        unlocked = sum(sum(a in task.deps for a in batch) >= task.threshold for task in spec.tasks)
        penalty = 2 * sum(all(a in batch for a in lock) for lock in spec.conflict_locks) if with_locks else 0
        scores[batch] = unlocked - penalty
    return scores


def _best(scores):
    maximum = max(scores.values())
    return {batch for batch, value in scores.items() if value == maximum}


def _weights(view):
    return Counter(pair for event in view.raw_passive_log["partial_incidence_events"]
                   for pair in combinations(event["actions"], 2))


def _readings(arena, view):
    replica = arena.open_replica(view.episode_id)
    return {ch: replica.read_channel(ch).payload["encoded_signal"] for ch in view.context["channel_ids"]}


def test_seed_reproduces_full_stream_including_private_worlds(arena):
    assert isinstance(arena, InteractiveArena)
    summary = arena.stream_summary(include_audit=True)
    assert summary == HyperProtoArena.build_standard_stream(seed=42).stream_summary(include_audit=True)
    other = HyperProtoArena.build_standard_stream(seed=43).stream_summary(include_audit=True)
    assert summary.public_views != other.public_views
    assert summary.audit_metadata != other.audit_metadata
    assert arena.episode_ids() == [view.episode_id for view in summary.public_views]


@pytest.mark.parametrize("seed", [0, 42, 913])
def test_five_phases_and_family_invariants(seed):
    arena = HyperProtoArena.build_standard_stream(seed)
    specs = list(arena.stream_summary(include_audit=True).audit_metadata.values())
    assert [s.step_index for s in specs] == list(range(20))
    assert [s.regime for s in specs[:15]] == (
        ["R1_CONJUNCTIVE"] * 5 + ["R2_THRESHOLD"] * 4 + ["R3_CONFLICT_LOCK"] * 3 + ["R1_CONJUNCTIVE"] * 3
    )
    assert {s.regime for s in specs[15:]} == {"R1_CONJUNCTIVE", "R2_THRESHOLD"}
    assert {s.action_budget for s in specs[15:]} == {2, 3}
    for i, spec in enumerate(specs):
        n, m = len(spec.tasks), len(spec.actions)
        if i < 5:
            assert 6 <= n <= 8 and 6 <= m <= 8 and spec.action_budget == 2
        elif i < 9:
            assert 8 <= n <= 10 and 7 <= m <= 9 and spec.action_budget == 2
        elif i >= 15:
            assert 12 <= n <= 18 and 10 <= m <= 14
            assert all(a.startswith("sig_") for a in spec.actions)
        assert spec.family_tag == ("fam_alpha" if i < 15 else "fam_beta")
        assert bool(spec.conflict_locks) == (spec.deploy_mode == "shared_bus") == (9 <= i < 12)
        for t in spec.tasks:
            assert 2 <= len(t.deps) <= 4 and t.deps.issubset(spec.actions)
            assert t.threshold == len(t.deps) - int(spec.regime != "R1_CONJUNCTIVE")
        family = specs[0 if i < 15 else 15]
        assert spec.channel_map == family.channel_map
        assert spec.channel_offsets == family.channel_offsets
    assert specs[0].channel_map != specs[15].channel_map
    assert specs[0].channel_offsets != specs[15].channel_offsets
    alpha = {a for s in specs[:15] for a in s.actions}
    assert alpha.isdisjoint(a for s in specs[15:] for a in s.actions)


def test_public_projection_and_audit_isolation(arena):
    public = arena.stream_summary()
    assert not public.audit_metadata
    audit = arena.stream_summary(include_audit=True).audit_metadata
    for view in public.public_views:
        spec = audit[view.episode_id]
        serialized = canonical_json(asdict(view))
        for hidden in ("regime", "conflict_locks", "hidden_tasks", "optimal_actions", "threshold",
                       "hidden_edge_mask", "channel_map", "channel_offsets", "task_id", spec.regime):
            assert hidden not in serialized
        assert view.context == {"deploy_mode": spec.deploy_mode, "channel_ids": ("ch_0", "ch_1", "ch_2")}
        assert view.task_view.action_budget == view.action_budget == spec.action_budget
        assert view.task_view.probe_budget == view.probe_budget == spec.probe_budget
        assert view.coarse_features["deficit_histogram"] == Counter(t.threshold for t in spec.tasks)
        for action in spec.actions:
            incident = [t for t in spec.tasks if action in t.deps]
            assert view.coarse_features["degree"][action] == len(incident)
            assert view.coarse_features["single_action_unlocks"][action] == sum(
                t.threshold == 1 for t in incident
            )
        events = view.raw_passive_log.get("partial_incidence_events", [])
        assert Counter(frozenset(e["actions"]) for e in events) == Counter(
            t.deps for t in spec.tasks if t.task_id not in spec.hidden_edge_mask
        )
    first = public.public_views[0]
    first.raw_passive_log.clear()
    first.coarse_features["degree"].clear()
    audit[first.episode_id].tasks.clear()
    fresh = arena.observe_public(first.episode_id)
    assert fresh.raw_passive_log and fresh.coarse_features["degree"]


@pytest.mark.parametrize("left,right", [(0, 1), (3, 4), (15, 16)])
def test_regular_aliases_with_disjoint_optima(arena, left, right):
    summary = arena.stream_summary(include_audit=True)
    a, b = (summary.public_views[i] for i in (left, right))
    assert a.coarse_features == b.coarse_features
    assert len(set(a.coarse_features["degree"].values())) == 1
    assert set(a.coarse_features["single_action_unlocks"].values()) == {0}
    optima = []
    for view in (a, b):
        spec = summary.audit_metadata[view.episode_id]
        optima.append(_best(_scores(spec)))
        replica = arena.open_replica(view.episode_id)
        for symbol in view.available_actions:
            assert replica.step_batch([symbol]).payload["unlocked_count"] == 0
            assert replica.reset()["ok"]
        if view.raw_passive_log:
            assert _best(_weights(view)) == optima[-1]
    assert optima[0].isdisjoint(optima[1])


def test_hidden_twins_need_combination_even_after_reading_every_channel(arena):
    a, b = arena.stream_summary().public_views[3:5]
    assert a.raw_passive_log == b.raw_passive_log == {}
    assert _readings(arena, a) == _readings(arena, b)
    spec = arena.stream_summary(include_audit=True).audit_metadata[a.episode_id]
    x, y = min(_best(_scores(spec)))
    for view, expected in ((a, 2), (b, 0)):
        replica = arena.open_replica(view.episode_id)
        assert replica.step_batch([x]).payload["unlocked_count"] == 0
        assert replica.step_batch([y]).payload["unlocked_count"] == expected
        assert replica.inspect_state()["selected_actions"] == (x, y)
        assert replica.reset()["ok"]
        assert replica.step_batch([x, y]).payload["unlocked_count"] == expected


@pytest.mark.parametrize("start,target", [(0, 2), (15, 18)])
@pytest.mark.parametrize("seed", [13, 42])
def test_historical_calibration_decodes_one_fresh_read_without_audit(seed, start, target):
    arena = HyperProtoArena.build_standard_stream(seed)
    views = arena.stream_summary().public_views
    a, b = views[start:start + 2]
    pairs = list(combinations(a.available_actions, 2))
    readings = [_readings(arena, v) for v in (a, b)]
    # Only the co-occurrence changes between the calibration snapshots.
    (channel,) = [ch for ch in readings[0] if readings[0][ch] != readings[1][ch]]
    (offset,) = {
        (values[channel] - pairs.index(min(_best(_weights(view))))) % len(pairs)
        for values, view in zip(readings, (a, b))
    }
    hidden = views[target]
    assert hidden.coarse_features == a.coarse_features and not hidden.raw_passive_log
    replica = arena.open_replica(hidden.episode_id)
    reading = replica.read_channel(channel)
    assert set(reading.payload) == {"channel_id", "encoded_signal"}
    pair = pairs[(reading.payload["encoded_signal"] - offset) % len(pairs)]
    assert arena.execute_production(hidden.episode_id, pair).optimal
    assert replica.spent_cost == 0.04


def test_identical_encoded_readings_can_mean_different_pairs():
    def world(edges, mapping, offsets):
        tasks = [HyperTask(str(i), frozenset(edge), 2) for i, edge in enumerate(edges * 2)]
        spec = HyperEpisodeSpec(
            "trial", 0, "surface", tuple("abcd"), 2, 1.0, tasks,
            hidden_edge_mask=frozenset(t.task_id for t in tasks),
            channel_map=mapping, channel_offsets=offsets,
        )
        return HyperProtoArena([spec])

    pair, mode, flag = "top_pair_signature", "threshold_mode_parity", "lock_activity_flag"
    mapping = {"ch_0": pair, "ch_1": mode, "ch_2": flag}
    offsets = {"ch_0": 1, "ch_1": 2, "ch_2": 3}
    a = world(["ab", "cd"], mapping, offsets)
    same_encoding = world(["ac", "bd"], mapping, offsets)
    b = world(["ac", "bd"], {"ch_0": mode, "ch_1": pair, "ch_2": flag}, {"ch_0": 1, "ch_1": 1, "ch_2": 3})
    view = a.observe_public("trial")
    assert view == b.observe_public("trial") == same_encoding.observe_public("trial")
    assert _readings(a, view) == _readings(b, view) != _readings(same_encoding, view)
    assert a.execute_production("trial", ["a", "b"]).optimal
    assert not b.execute_production("trial", ["a", "b"]).optimal
    assert not same_encoding.execute_production("trial", ["a", "b"]).optimal


@pytest.mark.parametrize("before,after,signal", [
    (0, 5, "threshold_mode_parity"),
    (8, 9, "lock_activity_flag"),
])
def test_controlled_rule_changes_move_only_the_corresponding_channel(arena, before, after, signal):
    summary = arena.stream_summary(include_audit=True)
    initial, changed = (summary.public_views[i] for i in (before, after))
    assert _weights(initial) == _weights(changed)
    original = _readings(arena, initial)
    current = _readings(arena, changed)
    (channel,) = [ch for ch in current if current[ch] != original[ch]]
    assert summary.audit_metadata[initial.episode_id].channel_map[channel] == signal


def test_episode_account_is_shared_exact_and_reset_does_not_refund(arena):
    spec = next(iter(arena.stream_summary(include_audit=True).audit_metadata.values()))
    arena = HyperProtoArena([replace(spec, probe_budget=0.20)])
    eid = spec.episode_id
    assert arena.check_bridge_probe(eid, {}).cost == 0.09
    replica = arena.open_replica(eid)
    assert isinstance(replica, ReplicaSandbox) and isinstance(replica, BudgetedReplicaBase)
    assert replica.remaining_budget == 0.11
    assert replica.read_channel("ch_0").cost == 0.04
    result = replica.step_batch(["a0"])
    assert result.cost == 0.06
    assert arena.open_replica(eid).inspect_state()["selected_actions"] == ("a0",)
    assert replica.remaining_budget == 0.01
    for failed in (replica.step_batch(["a1"]), replica.read_channel("ch_1"), arena.check_bridge_probe(eid, {})):
        assert not failed.ok and failed.cost == 0 and not failed.payload
        assert failed.error == "probe_budget_exceeded"
    assert replica.inspect_state()["selected_actions"] == ("a0",)
    assert replica.reset()["cost"] == 0.01
    assert replica.inspect_state()["selected_actions"] == ()
    assert replica.spent_cost == 0.20 and replica.remaining_budget == 0
    assert not replica.reset()["ok"]
    result.payload.clear()
    history = replica.history
    assert history[2]["payload"]["selected_actions"] == ("a0",)
    assert [h["cost"] for h in history] == [0.09, 0.04, 0.06, 0, 0, 0, 0.01, 0]
    history.clear()
    assert len(replica.history) == 8


def test_rejected_calls_are_atomic(arena):
    spec = next(iter(arena.stream_summary(include_audit=True).audit_metadata.values()))
    arena = HyperProtoArena([replace(spec, probe_budget=0.06)])
    replica = arena.open_replica(spec.episode_id)
    assert not replica.read_channel("top_pair_signature").ok
    for invalid in ([], "a0", ["a0", "a0"], ["a0", "missing"], ["a0", "a1", "a2"]):
        assert not replica.step_batch(invalid).ok
        with pytest.raises(ValueError):
            arena.execute_production(spec.episode_id, invalid)
    assert replica.spent_cost == 0
    assert replica.step_batch(["a0"]).ok
    assert replica.step_batch(["a0"]).error == "duplicate_action"
    assert replica.step_batch(["a1", "a2"]).error == "action_budget_exceeded"
    assert not replica.reset()["ok"]
    assert replica.inspect_state()["selected_actions"] == ("a0",)


def test_exact_production_for_every_standard_decision(arena):
    for eid, spec in arena.stream_summary(include_audit=True).audit_metadata.items():
        scores = _scores(spec)
        maximum = max(scores.values())
        for batch, expected in scores.items():
            outcome = arena.execute_production(eid, batch)
            assert outcome.utility == expected
            assert outcome.max_possible_utility == maximum
            assert outcome.optimal == (expected == maximum)
            assert outcome.passed == (expected >= 0.999 * maximum)
            if outcome.passed:
                assert outcome.counterexample_witness is None
            else:
                witness = outcome.counterexample_witness
                assert witness["chosen_actions"] == batch
                assert witness["regret"] == maximum - expected
                assert witness["unlocked_count"] - witness["penalty"] == expected


def test_bridge_canary_predicts_the_production_failure_without_disclosing_a_batch(arena):
    for eid, spec in arena.stream_summary(include_audit=True).audit_metadata.items():
        isolated = spec.deploy_mode == "isolated"
        check = arena.check_bridge_probe(eid, {"invariant": "lock_bus_hash"})
        assert check.ok and check.cost == 0.09
        assert check.payload == {"bridge_consistent": isolated, "mismatch_hint": "" if isolated else "lock_bus_hash"}
        winners = _best(_scores(spec, with_locks=False))
        chosen = min(winners)
        measured = arena.open_replica(eid).step_batch(chosen).payload
        outcome = arena.execute_production(eid, chosen)
        if isolated:
            assert measured["utility"] == outcome.utility and outcome.optimal
        else:
            assert len(winners) == 1
            assert outcome.penalty == 2.0
            assert measured["utility"] - 2.0 == outcome.utility < outcome.max_possible_utility
            assert not outcome.passed
            assert outcome.counterexample_witness["penalty"] == 2.0


def test_threshold_drift_and_zero_probe_revival(arena):
    views = arena.stream_summary().public_views
    assert _weights(views[0]) == _weights(views[5]) == _weights(views[12])
    old_pair = min(_best(_weights(views[0])))
    assert arena.execute_production(views[0].episode_id, old_pair).optimal
    assert not arena.execute_production(views[5].episode_id, old_pair).passed
    for view in views[12:15]:
        # A learned strict-conjunction predicate suffices on the return.
        visible_pairs = Counter(e["actions"] for e in view.raw_passive_log["partial_incidence_events"]
                                if len(e["actions"]) == 2)
        assert arena.execute_production(view.episode_id, min(_best(visible_pairs))).optimal
        assert arena.open_replica(view.episode_id).spent_cost == 0


def test_custom_scale_exact_tolerance_and_stacked_locks():
    actions = tuple(f"x{i}" for i in range(20))
    tasks = [HyperTask(str(i), frozenset(actions[:2] if i < 1000 else actions[2:4]), 2)
             for i in range(1999)]
    spec = HyperEpisodeSpec("large", 0, "surface", actions, 2, 1.0, tasks)
    outcome = HyperProtoArena([spec]).execute_production("large", actions[2:4])
    assert outcome.utility == 999 and outcome.max_possible_utility == 1000
    assert outcome.passed and not outcome.optimal

    locks = [frozenset(pair) for pair in combinations(actions[:3], 2)]
    locked = replace(spec, action_budget=3, tasks=tasks[:1], conflict_locks=locks)
    arena = HyperProtoArena([locked])
    outcome = arena.execute_production("large", actions[:3])
    assert outcome.penalty == 6 and outcome.utility == -5
    assert outcome.max_possible_utility == max(_scores(locked).values())
    assert arena.open_replica("large").step_batch(actions[:3]).payload["utility"] == -5


def test_beta_replay_uses_only_public_and_cached_inputs_and_preserves_them(arena):
    view = arena.stream_summary().public_views[19]
    eid = view.episode_id
    spec = arena.stream_summary(include_audit=True).audit_metadata[eid]
    scores = _scores(spec)
    best = min(_best(scores))
    replica = arena.open_replica(eid)
    cached = {"batch": replica.step_batch(best).payload}
    before = replica.inspect_state()
    features = {"budget": view.action_budget}

    def solve(public, derived, probes):
        assert public == asdict(view)
        assert derived.pop("budget") == len(best) == 3
        public["context"].clear()
        return list(probes["batch"].pop("selected_actions"))

    results = [arena.evaluate_solver_replay(eid, solve, features, cached) for _ in range(2)]
    assert results[0] == results[1]
    assert results[0].passed and results[0].error_kind == "none"
    assert results[0].utility == results[0].max_possible_utility == max(scores.values())
    assert cached["batch"]["selected_actions"] == best and features == {"budget": 3}
    assert arena.observe_public(eid) == view
    for solver, kind in (
        (lambda *_: list(min(scores, key=scores.get)), "scientific_mismatch"),
        (lambda *_: ["out_of_domain"], "schema_error"),
        (lambda *_: 1 / 0, "execution_error"),
    ):
        result = arena.evaluate_solver_replay(eid, solver, features, cached)
        assert not result.passed and result.error_kind == kind
        assert result.max_possible_utility == max(scores.values())
    assert replica.inspect_state() == before
