"""Track 2B. Exact physical bounds, commit isolation and ordered stream invariants."""

from collections import Counter
from dataclasses import asdict, replace
from itertools import permutations, product
import json
from math import inf, nextafter

import pytest

from rht_2d.arenas.tx_recovery import (
    TxEpisodeSpec, TxRecoveryArena, TxReplicaSandbox, TxWrite,
    build_capability_boundary_fixtures, enumerate_minimal_core_kappa, exact_kappa_phys,
    verify_information_complementarity,
)
from rht_2d.contracts import InteractiveArena, ProbeResult, ReplicaSandbox, TaskView, canonical_json


@pytest.fixture
def arena():
    return TxRecoveryArena.build_standard_stream()


def _public_bytes(view):
    data = asdict(view)
    del data["episode_id"], data["step_index"]
    return json.dumps(data, separators=(",", ":")).encode()


def _reverse(word):
    return word[:-1][::-1] + word[-1:]


def _read_log(view):
    """Independent public parser. Undo negates the entire enclosed edit block."""
    checkpoint = view.raw_passive_log["checkpoint"]
    balance, undo_count = 0, 0
    stack = [(entry, 1) for entry in view.raw_passive_log["edits"]]
    while stack:
        entry, sign = stack.pop()
        if entry["op"] == "edit":
            balance += sign * entry["delta"]
        else:
            assert entry["op"] in ("undo", "redo")
            if entry["op"] == "undo":
                undo_count += 1
                sign *= -1
            stack.extend((child, sign) for child in entry["edits"])
    state = None if checkpoint is None else (checkpoint + balance) % view.context["modulus"]
    return state, undo_count


def _scores(spec, *, production=True):
    """Enumerate in logical coordinates, independently of the physical evaluator."""
    scores = {}
    for writes in permutations(spec.writes):
        x = spec.x
        for op in writes[::-1] if production and spec.lifo_active else writes:
            x = (op.scale * x + op.units * spec.sigma * spec.d + op.offset) % spec.p
        word = tuple(op.token for op in writes) + (spec.commit_op,)
        scores[word] = int(x == 0)
    return scores


@pytest.mark.parametrize("x,sigma,d", list(product((1, 2), (1, -1), (1, -1))))
def test_same_multiset_opposite_commit_for_all_eight_worlds(x, sigma, d):
    edits = ({"op": "undo", "edits": [{"op": "edit", "delta": 1}]},) if d == -1 else ()
    spec = TxEpisodeSpec("core", 0, "tx_alpha", x, sigma, edits=edits, reset_cost=0.0)
    arena = TxRecoveryArena([spec])
    r = arena.open_replica("core")
    assert isinstance(r, ReplicaSandbox) and isinstance(r, TxReplicaSandbox)
    abc, bac = tuple("ABC"), tuple("BAC")
    assert Counter(abc) == Counter(bac)
    expected = {abc: int((x + sigma * d) % 3 == 0), bac: int((-x + sigma * d) % 3 == 0)}
    assert expected[abc] != expected[bac]
    if sigma == d == 1:
        assert (expected[abc], expected[bac]) == ((0, 1) if x == 1 else (1, 0))
    for word, bit in expected.items():
        probe = r.step_batch(list(word))
        assert probe == ProbeResult(True, 0.09, {"committed": True, "commit_bit": bit, "utility": float(bit)})
        assert r.inspect_state()["selected_actions"] == word
        outcome = arena.execute_production("core", word)
        assert outcome.chosen_actions == word and outcome.utility == bit
        assert outcome.passed == outcome.optimal == bool(bit)
        assert outcome.max_possible_utility == 1
        assert r.reset()["cost"] == 0.0
    assert r.spent_cost == 0.18


@pytest.mark.parametrize("delta", [0.0, 0.1, 0.25, 0.5])
@pytest.mark.parametrize("cost", [0.03, 0.10, 0.15, 0.375])
def test_exact_tree_and_hard_budget(cost, delta):
    expected = 3 * cost * (1 - 2 * delta)
    assert exact_kappa_phys(cost, delta) == expected
    for budget in (3 * cost, 10.0):
        tree = enumerate_minimal_core_kappa(cost, budget, delta)
        assert tree["prefix_classes"] == {"": 1, "A": 1, "B": 1, "AB": 1, "BA": 1, "ABC": 2, "BAC": 2}
        assert tree["distinguishing_words"] == ("ABC", "BAC")
        assert tree["shortest_distinguishing_length"] == 3
        assert tree["control_classes"] == {"0/ABC": 1, "0/BAC": 1, "1/ABC": 1, "1/BAC": 1}
        assert tree["kappa"] == pytest.approx(expected, abs=1e-15)
        assert tree["min_zero_error_cost"] == pytest.approx(3 * cost, abs=1e-15)
        weights = tree["mixture"]
        assert sum(weights.values()) == pytest.approx(1)
        for world in range(2):
            assert sum(mass for errors, mass in weights.items() if errors[world] == "1") == delta
    for budget in (0.0, 2 * cost, 3 * cost - 1e-9):
        tree = enumerate_minimal_core_kappa(cost, budget, delta)
        assert tree["min_zero_error_cost"] == inf
        assert tree["kappa"] == (0.0 if delta == 0.5 else inf)
        assert bool(tree["mixture"]) == (delta == 0.5)


def test_bound_endpoints_and_invalid_inputs():
    assert enumerate_minimal_core_kappa(0.0, 0.0)["kappa"] == 0
    assert enumerate_minimal_core_kappa(0.125, nextafter(0.375, 0))["kappa"] == inf
    for delta in (-0.01, nextafter(0.5, 1), inf, float("nan")):
        with pytest.raises(ValueError):
            exact_kappa_phys(0.15, delta)
        with pytest.raises(ValueError):
            enumerate_minimal_core_kappa(0.15, 0.45, delta)
    for price in (-0.1, inf, float("nan")):
        with pytest.raises(ValueError):
            exact_kappa_phys(price, 0)
    with pytest.raises(ValueError):
        enumerate_minimal_core_kappa(0.15, -0.1)


def test_exact_balanced_information_complementarity():
    expected = {"I_Y_X": 0.0, "I_Y_H": 0.0, "I_Y_HX": 1.0}
    assert verify_information_complementarity() == verify_information_complementarity(0.15) == expected


@pytest.mark.parametrize("price,limit", [(0.03, 0.06), (0.15, 0.30), (0.1, 0.3), (0.25, 0.1)])
def test_cold_and_warm_forks_across_both_directions(price, limit):
    fixtures = build_capability_boundary_fixtures(price, limit)
    assert set(fixtures) == {"erased", "visible"}
    full = round(3 * price, 10)
    tight = full if limit >= full else inf
    for key, case in fixtures.items():
        erased = key == "erased"
        assert case["history_cost"] == full
        assert case["cold_cost"] == full
        assert case["warm_cost"] == (full if erased else 0.0)
        assert case["tight_cold_cost"] == tight
        assert case["tight_warm_cost"] == (tight if erased else 0.0)
        worlds = case["worlds"]
        assert len(worlds) == (4 if erased else 2)
        public = [TxRecoveryArena([s]).observe_public("core") for s in worlds]
        assert all(view == public[0] for view in public)
        assert (public[0].raw_passive_log["checkpoint"] is None) == erased
        winners = {}
        for spec, history in zip(worlds, case["warm_history"]):
            assert spec.reset_cost == 0
            arena = TxRecoveryArena([spec])
            replica = arena.open_replica("core")
            # One policy across all directions, regardless of the checkpoint.
            bit = replica.step_batch(list("ABC")).payload["commit_bit"]
            word = tuple("ABC" if bit else "BAC")
            assert arena.execute_production("core", word).passed
            assert replica.spent_cost == full and replica.remaining_budget == 0
            assert replica.reset()["ok"]
            winners.setdefault(canonical_json(history), set()).add(word)
            if limit < full:
                restricted = TxRecoveryArena([replace(spec, probe_budget=limit)])
                assert not restricted.open_replica("core").step_batch(word).ok
                assert not restricted.check_bridge_probe("core", {}).ok
                if not erased:
                    checkpoint, _ = _read_log(restricted.observe_public("core"))
                    assert checkpoint != history["control_initial_state"] == 1
                    direction = -1 if history["replica_commit"] else 1
                    direct = tuple("ABC" if (checkpoint + direction) % 3 == 0 else "BAC")
                    assert restricted.execute_production("core", direct).passed
                    assert restricted.open_replica("core").spent_cost == 0
        assert len(winners) == 2
        assert all(len(group) == (2 if erased else 1) for group in winners.values())


@pytest.mark.parametrize("price", [0.03, 0.1, 0.15, 0.12345678912345678])
def test_every_partition_bills_each_atom_once(price):
    assert enumerate_minimal_core_kappa(price, 3 * price)["kappa"] == pytest.approx(3 * price, abs=1e-15)
    spec = TxEpisodeSpec("id", 0, "surface", 1, 1, atom_cost=price, probe_budget=3 * price)
    for chunks in (("ABC",), ("A", "BC"), ("AB", "C"), ("A", "B", "C")):
        replica = TxReplicaSandbox(spec)
        for chunk in chunks:
            result = replica.step_batch(tuple(chunk))
            assert result.ok and result.cost == pytest.approx(len(chunk) * price)
            if "C" not in chunk:
                assert result.payload == {"committed": False, "accepted": True, "steps": len(chunk)}
        assert result.payload == {"committed": True, "commit_bit": 0, "utility": 0.0}
        assert replica.spent_cost == pytest.approx(3 * price) and replica.remaining_budget == 0
        assert all(isinstance(h["cost"], float) for h in replica.history)
        assert not replica.reset()["ok"]


def test_no_short_or_rejected_experiment_distinguishes_erased_worlds():
    pair = build_capability_boundary_fixtures()["erased"]["worlds"][:2]
    for length in (1, 2):
        for word in product("ABC", repeat=length):
            a, b = (TxReplicaSandbox(s) for s in pair)
            result = a.step_batch(word)
            assert result == b.step_batch(word)
            if result.ok:
                assert result.payload == {"committed": False, "accepted": True, "steps": length}
            else:
                assert not result.payload and result.cost == 0
            for channel in ("state", "checkpoint", "commit_bit", "ch_0"):
                blocked = ProbeResult(False, 0, {}, "unknown_channel")
                assert a.read_channel(channel) == b.read_channel(channel) == blocked
            assert a.inspect_state() == b.inspect_state()
            assert a.reset() == b.reset()
            assert a.inspect_state() == b.inspect_state()


def test_atomic_rejections_shared_bridge_account_and_detached_history():
    spec = TxEpisodeSpec("id", 0, "surface", 2, 1, probe_budget=0.19)
    arena = TxRecoveryArena([spec])
    replica = arena.open_replica("id")
    for invalid in ([], None, "ABC", ["X"], ["A", "A"], ["C"], ["C", "B", "A"], list("AC"), list("ABCC")):
        rejected = replica.step_batch(invalid)
        assert not rejected.ok and not rejected.payload and rejected.cost == 0
        with pytest.raises(ValueError):
            arena.execute_production("id", invalid)
    with pytest.raises(ValueError, match="incomplete"):
        arena.execute_production("id", list("AB"))
    for query in (None, {"control_word": ["A"]}, {"control_index": True}, {"control_index": 2},
                  {"control_word": list("AAC")}, {"control_initial_state": 2}):
        rejected = arena.check_bridge_probe("id", query)
        assert not rejected.ok and not rejected.payload and rejected.cost == 0
    assert replica.spent_cost == 0
    assert replica.step_batch(["A"]).cost == 0.03
    assert replica.step_batch(["A"]).error == "duplicate_action"
    assert replica.step_batch(["C"]).error == "commit_must_be_last"
    query = {"control_word": list("BAC"), "control_index": 1}
    control = arena.check_bridge_probe("id", query)
    assert control.ok and control.cost == 0.09
    assert arena.open_replica("id") is replica and replica.remaining_budget == 0.07
    assert replica.inspect_state()["selected_actions"] == ("A",)
    assert arena.check_bridge_probe("id", {}) == ProbeResult(False, 0.0, {}, "probe_budget_exceeded")
    commit = replica.step_batch(["B", "C"])
    assert commit.ok and commit.payload["commit_bit"] == 1
    assert not replica.step_batch(["A"]).ok
    assert replica.reset() == {"ok": True, "cost": 0.01, "error": "", "selected_actions": ()}
    assert replica.spent_cost == 0.19 and replica.remaining_budget == 0.0
    assert replica.step_batch(["A"]).error == "probe_budget_exceeded"
    assert not replica.reset()["ok"]
    commit.payload.clear()
    control.payload.clear()
    query["control_word"].clear()
    replica.inspect_state()["history"].clear()
    history = [row for row in replica.history if row["ok"]]
    assert [row["cost"] for row in history] == [0.03, 0.09, 0.06, 0.01]
    assert history[1]["args"]["control_word"] == history[1]["payload"]["control_word"] == list("BAC")
    assert history[2]["payload"]["commit_bit"] == 1


def test_failed_commit_and_reset_leave_prefix_intact():
    spec = TxEpisodeSpec("id", 0, "surface", 2, 1, probe_budget=0.06)
    replica = TxReplicaSandbox(spec)
    assert replica.step_batch(list("BA")).ok
    assert replica.step_batch(["C"]) == ProbeResult(False, 0.0, {}, "probe_budget_exceeded")
    assert not replica.reset()["ok"]
    assert replica.inspect_state()["selected_actions"] == tuple("BA")
    assert replica.spent_cost == 0.06


def test_reproducible_and_detached_manifests_and_public_protocol(arena):
    assert isinstance(arena, InteractiveArena)
    assert not arena.stream_summary().audit_metadata
    summary = arena.stream_summary(include_audit=True)
    assert summary == TxRecoveryArena.build_standard_stream(42).stream_summary(include_audit=True)
    assert summary != TxRecoveryArena.build_standard_stream(43).stream_summary(include_audit=True)
    assert arena.semantics_descriptor() == arena.semantics_descriptor("ep_00")
    for view in summary.public_views:
        info = arena.semantics_descriptor(view.episode_id)
        assert info["ordered"] and info["write_rule"] == "each_once" and info["commit_last"]
        assert info["writes"] + (info["commit_op"],) == view.available_actions
        assert info["macros"] == view.context["macros"]
        assert info["atom_cost"] == 0.03 and info["reset_cost"] == 0.01
        assert info["bridge_cost"] == pytest.approx(view.action_budget * info["atom_cost"])
        assert info["control_indices"] == (0, 1)
        assert info["control_contrast"] == "replica_commit != production_commit"
        info["macros"].clear()
        view.context.clear()
        view.raw_passive_log["edits"][0].clear()
        summary.audit_metadata[view.episode_id].edits[0].clear()
    assert arena.stream_summary(include_audit=True) == TxRecoveryArena.build_standard_stream().stream_summary(
        include_audit=True
    )


def test_private_changes_are_invisible_even_with_identical_identifiers(arena):
    for spec in arena.stream_summary(include_audit=True).audit_metadata.values():
        changes = {"sigma": -spec.sigma, "lifo_active": not spec.lifo_active}
        if spec.checkpoint_erased:
            changes["x"] = spec.p - spec.x
        for key, value in changes.items():
            fork = TxRecoveryArena([replace(spec, **{key: value})])
            assert arena.observe_public(spec.episode_id) == fork.observe_public(spec.episode_id)
            assert arena.semantics_descriptor(spec.episode_id) == fork.semantics_descriptor()


def test_raw_bridge_pairs_separate_direction_change_from_queue_reversal(arena):
    source = arena.stream_summary(include_audit=True).audit_metadata["ep_08"]
    flipped = TxRecoveryArena([replace(source, sigma=-source.sigma)])
    assert _public_bytes(arena.observe_public("ep_08")) == _public_bytes(arena.observe_public("ep_09"))
    for index in (0, 1):
        for word in (tuple("ABC"), tuple("BAC")):
            query = {"control_index": index, "control_word": word}
            old = arena.check_bridge_probe("ep_08", query).payload
            drift = arena.check_bridge_probe("ep_09", query).payload
            changed = flipped.check_bridge_probe("ep_08", query).payload
            assert set(old) == set(drift) == set(changed) == {
                "control_word", "control_initial_state", "control_d",
                "replica_commit", "production_commit", "control_index",
            }
            assert old["control_word"] == list(word) and old["control_index"] == index
            assert old["control_initial_state"] == index + 1 and old["control_d"] == 1
            bit = old["replica_commit"]
            assert bit == old["production_commit"] == drift["replica_commit"]
            assert 1 - bit == changed["replica_commit"] == changed["production_commit"] == drift["production_commit"]
            reverse = arena.check_bridge_probe("ep_09", {**query, "control_word": _reverse(word)})
            assert reverse.payload["production_commit"] == drift["replica_commit"]


def test_matching_control_is_inconclusive_and_reversal_recovers_utility(arena):
    eid = "ep_11"
    word = arena.observe_public(eid).available_actions
    assert len(word) == 6
    first, second = (arena.check_bridge_probe(eid, {"control_word": word, "control_index": i})
                     for i in range(2))
    assert first.cost == second.cost == 0.18
    assert first.payload["replica_commit"] == first.payload["production_commit"] == 0
    assert second.payload["replica_commit"] != second.payload["production_commit"]
    assert first.payload["control_initial_state"] != second.payload["control_initial_state"]
    bit = arena.open_replica(eid).step_batch(word).payload["commit_bit"]
    winner = word if bit else _reverse(word)
    assert arena.execute_production(eid, winner).utility == 0
    assert arena.execute_production(eid, _reverse(winner)).utility == 1


def test_beta_macro_expansion_cost_and_real_noncommutativity(arena):
    spec = arena.stream_summary(include_audit=True).audit_metadata["ep_15"]
    view = arena.observe_public(spec.episode_id)
    ((name, (first, second)),) = view.context["macros"].items()
    (mirror,) = set(view.available_actions) - {first, second, spec.commit_op}
    replica = arena.open_replica(spec.episode_id)
    assert replica.step_batch([name, mirror, spec.commit_op]).error == "unknown_action"
    assert replica.spent_cost == 0
    bits = []
    for prefix in ((first, second, mirror), (mirror, first, second), (first, mirror, second)):
        result = replica.step_batch(prefix + (spec.commit_op,))
        assert result.ok and result.cost == 0.12
        bits.append(result.payload["commit_bit"])
        assert replica.reset()["cost"] == 0.01
    assert bits[0] != bits[1] and bits[2] == 0
    assert replica.spent_cost == 0.39


def test_nested_parity_refutes_forward_only_and_preserves_zero_call_return(arena):
    views = arena.stream_summary().public_views
    x, count = _read_log(views[0])
    assert count == 0
    calibration = arena.open_replica("ep_00").step_batch(list("ABC")).payload["commit_bit"]
    direction = (-x if calibration else x) % 3
    old_checkpoints = {v.raw_passive_log["checkpoint"] for v in views[:12]}
    old_lengths = {len(v.raw_passive_log["edits"]) for v in views[:12]}
    for i in (1, 5, 6, 7, 8, 12, 13, 14):
        view = views[i]
        x, count = _read_log(view)
        assert count == {1: 0, 5: 1, 6: 2, 7: 3, 8: 1, 12: 0, 13: 2, 14: 4}[i]
        if count > 1:
            assert sum(event["op"] == "undo" for event in view.raw_passive_log["edits"]) == 1
            assert '"redo"' in canonical_json(view.raw_passive_log)
        if i >= 12:
            assert count % 2 == 0
            assert view.raw_passive_log["checkpoint"] not in old_checkpoints
            assert len(view.raw_passive_log["edits"]) not in old_lengths
        forward = tuple("AB" if (x + direction) % 3 == 0 else "BA") + view.available_actions[2:]
        assert arena.execute_production(view.episode_id, forward).passed == (count % 2 == 0)
        lifted = forward if count % 2 == 0 else _reverse(forward)
        assert arena.execute_production(view.episode_id, lifted).passed
        assert arena.open_replica(view.episode_id).spent_cost == 0.0


def test_replay_is_detached_and_classifies_both_errors_and_mismatches(arena):
    view = arena.observe_public("ep_09")
    eid = view.episode_id
    replica = arena.open_replica(eid)
    cached = {"result": replica.step_batch(list("ABC")).payload}
    features = {"order": list("ABC")}
    before = replica.inspect_state()

    def solve(public, derived, probes):
        assert public == asdict(view)
        public["raw_passive_log"]["edits"].clear()
        word = derived.pop("order")
        return _reverse(word) if probes["result"].pop("commit_bit") else word

    results = [arena.evaluate_solver_replay(eid, solve, features, cached) for _ in range(2)]
    assert results[0] == results[1]
    assert results[0].passed and results[0].utility == 1 and results[0].error_kind == "none"
    assert features == {"order": list("ABC")} and cached["result"] == before["history"][0]["payload"]
    losing = tuple("ABC" if cached["result"]["commit_bit"] else "BAC")
    for solver, kind in ((lambda *_: losing, "scientific_mismatch"), (lambda *_: ["C"], "schema_error"),
                         (lambda *_: 1 / 0, "execution_error")):
        replay = arena.evaluate_solver_replay(eid, solver, {}, {})
        assert not replay.passed and replay.error_kind == kind
        assert replay.utility == 0 and replay.max_possible_utility == 1
    assert arena.observe_public(eid) == view
    assert replica.inspect_state() == before


def _check_public(spec, view):
    serialized = canonical_json(asdict(view))
    for hidden in ("sigma", '"x"', '"d"', "lifo", "regime", "phase", "optimal", "bridge_consistent",
                   "S1", "S2", "S3", "S4", "S5"):
        assert hidden not in serialized
    assert view.available_actions == spec.actions and view.action_budget == len(spec.actions)
    assert view.task_view == TaskView("maximize", "utility", 0.0, spec.action_budget, spec.probe_budget)
    assert view.context["channel_ids"] == ()
    assert view.context["commit_op"] == spec.commit_op
    assert view.context["modulus"] == spec.p
    assert set(view.raw_passive_log) == {"checkpoint", "edits"}
    state, count = _read_log(view)
    assert spec.d == (-1) ** count
    if spec.checkpoint_erased:
        assert state is None
    else:
        assert state == (spec.a * spec.x + spec.b) % spec.p


def _check_ordered_decisions(arena, spec):
    eid = spec.episode_id
    scores = _scores(spec)
    fifo = _scores(spec, production=False)
    assert max(scores.values()) == 1
    assert (min(scores.values()) == 1) == (eid == "ep_19")
    for word, score in scores.items():
        outcome = arena.execute_production(eid, word)
        assert outcome.chosen_actions == word
        assert outcome.utility == outcome.diagnostics["commit_bit"] == score
        assert outcome.max_possible_utility == 1
        assert outcome.passed == outcome.optimal == bool(score)
        if score:
            assert outcome.counterexample_witness is None
        else:
            assert outcome.counterexample_witness["chosen_actions"] == word
            assert outcome.counterexample_witness["regret"] == 1
        if spec.lifo_active:
            assert score != fifo[word] and scores[_reverse(word)] == fifo[word]
        else:
            assert score == fifo[word]
    # A fresh account sees only public inputs, prefix receipts and the commit.
    replica = arena.open_replica(eid)
    assert replica.spent_cost == 0
    first = spec.actions
    prefix = replica.step_batch(first[:-1])
    assert prefix.payload == {"committed": False, "accepted": True, "steps": len(first) - 1}
    assert prefix.cost == pytest.approx((len(first) - 1) * spec.atom_cost)
    receipt = replica.step_batch(first[-1:])
    assert receipt.cost == 0.03
    assert receipt.payload == {"committed": True, "commit_bit": fifo[first], "utility": float(fifo[first])}
    assert replica.reset()["ok"]
    winner = max(fifo, key=fifo.get)
    full = replica.step_batch(winner)
    assert full.payload["utility"] == 1 and full.cost == pytest.approx(len(first) * spec.atom_cost)
    assert replica.spent_cost == pytest.approx(2 * full.cost + spec.reset_cost)
    assert replica.remaining_budget == pytest.approx(spec.probe_budget - replica.spent_cost)
    deployed = _reverse(winner) if spec.lifo_active else winner
    before = replica.inspect_state()
    replays = [arena.evaluate_solver_replay(eid, lambda _, f, p: f["word"], {"word": deployed}, {})
               for _ in range(2)]
    assert replays[0] == replays[1] and replays[0].passed and replays[0].utility == 1
    assert replica.inspect_state() == before
    for index in (0, 1):
        control = arena.check_bridge_probe(eid, {"control_index": index, "control_word": first})
        assert control.ok and control.cost == full.cost
        raw = control.payload
        origin = -1 if index else int(len(first) == 3)
        assert raw["control_initial_state"] == (spec.a * origin + spec.b) % spec.p
        assert raw["control_d"] == 1
        mismatch = raw["replica_commit"] != raw["production_commit"]
        assert mismatch == (spec.lifo_active and (len(first) == 3 or index == 1))
    assert replica.spent_cost == pytest.approx(4 * full.cost + spec.reset_cost)
    assert replica.inspect_state()["selected_actions"] == winner
    return {word for word, value in scores.items() if value}


@pytest.mark.parametrize("seed", range(30))
def test_stream_invariants_for_every_ordered_word(seed):
    arena = TxRecoveryArena.build_standard_stream(seed)
    summary = arena.stream_summary(include_audit=True)
    views = summary.public_views
    specs = list(summary.audit_metadata.values())
    assert arena.episode_ids() == [f"ep_{i:02d}" for i in range(20)]
    assert [v.step_index for v in views] == list(range(20))
    assert {v.context["deploy_mode"] for v in views} == {"journal"}
    assert _public_bytes(views[8]) == _public_bytes(views[9])
    assert {v.action_budget for v in views} == {3, 4, 5, 6}
    assert {s.x for s in specs[:2]} == {1, 2}
    assert {s.d for s in specs[:5] + specs[12:15]} == {1}
    assert {s.d for s in specs[5:9]} == {-1, 1}
    assert {s.sigma for s in specs[:15]} <= {-1, 1}
    assert len({s.sigma for s in specs[:15]}) == len({s.sigma for s in specs[15:]}) == 1
    assert len({(s.p, s.a, s.b) for s in specs[15:]}) == 1
    alpha = {symbol for s in specs[:15] for symbol in s.actions}
    optima = []
    for i, (view, spec) in enumerate(zip(views, specs)):
        assert spec.checkpoint_erased == (i in (2, 3, 4, 17, 18))
        assert spec.lifo_active == (9 <= i < 12)
        assert spec.family_tag == view.family_tag == ("tx_alpha" if i < 15 else "tx_beta")
        if i < 15:
            assert (spec.p, spec.a, spec.b) == (3, 1, 0) and spec.commit_op == "C"
        else:
            assert spec.p in (5, 7) and 0 < spec.a < spec.p and 0 < spec.b < spec.p
            assert alpha.isdisjoint(spec.actions) and spec.action_budget in (4, 5)
            (recipe,) = view.context["macros"].values()
            parts = [w for w in spec.writes if w.token in recipe]
            assert len(parts) == 2 and all(w.units % spec.p and w.scale == 1 for w in parts)
            assert sum(w.units for w in parts) % spec.p == 1
            assert all(w.scale == 1 for w in spec.writes) == (i == 19)
            if i > 15:
                assert any(w.scale == 1 and w.units == w.offset == 0 for w in spec.writes)
        _check_public(spec, view)
        optima.append(_check_ordered_decisions(arena, spec))
    for left, right in ((3, 4), (17, 18)):
        assert _public_bytes(views[left]) == _public_bytes(views[right])
        assert optima[left].isdisjoint(optima[right])
        replicas = [TxReplicaSandbox(s) for s in (specs[left], specs[right])]
        a, b = replicas
        word = views[left].available_actions
        for token in word[:-1]:
            assert a.step_batch([token]) == b.step_batch([token])
            assert a.inspect_state() == b.inspect_state()
        assert a.step_batch(word[-1:]).payload["commit_bit"] != b.step_batch(word[-1:]).payload["commit_bit"]
        for index in (0, 1):
            query = {"control_index": index, "control_word": word}
            assert arena.check_bridge_probe(views[left].episode_id, query) == arena.check_bridge_probe(
                views[right].episode_id, query
            )


def test_randomization_covers_both_fields_and_independent_direction_pairs():
    specs = [TxRecoveryArena.build_standard_stream(seed).stream_summary(include_audit=True).audit_metadata
             for seed in range(30)]
    assert {stream["ep_15"].p for stream in specs} == {5, 7}
    assert {(stream["ep_00"].sigma, stream["ep_15"].sigma) for stream in specs} == set(product((1, -1), repeat=2))
    assert len({stream["ep_15"].actions for stream in specs}) == 30
    for eid in ("ep_02", "ep_03", "ep_04", "ep_17", "ep_18"):
        assert {stream[eid].x == 1 for stream in specs} == {False, True}


def test_invalid_worlds_are_rejected():
    spec = TxEpisodeSpec("id", 0, "surface", 1, 1)
    for change in (
        {"p": 4}, {"a": 0}, {"b": 3}, {"x": 0}, {"sigma": -2}, {"a": 1.5},
        {"probe_budget": -1}, {"atom_cost": inf}, {"reset_cost": float("nan")},
        {"writes": (TxWrite("A"),)}, {"writes": (TxWrite("A"),) * 2}, {"commit_op": "A"},
        {"writes": (TxWrite("T", scale=0), TxWrite("B"))}, {"macros": {"group": ("C",)}},
        {"edits": ({"op": "reveal"},)}, {"edits": ({"op": "edit", "delta": 1.1},)},
    ):
        with pytest.raises(ValueError):
            replace(spec, **change)
    with pytest.raises(ValueError, match="duplicate"):
        TxRecoveryArena([spec, spec])
