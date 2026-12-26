"""Gate G2a regression tests on public actions and independently checked world pairs."""

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter

import pytest

from hegel_o2o.g2a.architectures import BlanketIndex, DependencyIndex, FlatBank, HegelTree
from hegel_o2o.g2a.benchmark import (
    _bootstrap_counts, _clusters, _design, _interval, _markdown, evaluate_benchmark, run_benchmark,
)
from hegel_o2o.g2a.env import NeutralPersistentEnv
from hegel_o2o.g2a.generator import generate_worlds, role_reconstruction_rate
from hegel_o2o.g2a.policies import ARCHITECTURES, UNOPTIMIZED_REACTIVE, _Session, play, run_world
from hegel_o2o.g2a.types import (
    ABSTAIN, COLLATERAL_PENALTY, H, INSPECT, INTERVENTION, LAMBDA_C, LIFT, PATCH, PROBE,
    REBIND, STALE_PENALTY, SUBMIT, VERIFY, Action, Probe, PublicEpisode, affine,
)
from hegel_o2o.manifest import SplitCustodyError


@pytest.fixture(scope="module")
def worlds():
    return generate_worlds("dev", 64)


def _pairs(worlds, motif):
    pairs = defaultdict(list)
    for world in worlds:
        if world.motif == motif:
            pairs[world.cluster_id].append(world)
    assert all(len(pair) == 2 for pair in pairs.values())
    return pairs.values()


def _open(world, t):
    env = NeutralPersistentEnv(world)
    for _ in range(t):
        env.step(Action("start"))
        env.step(Action("abstain"))
    reply = env.step(Action("start"))
    assert type(reply.episode) is PublicEpisode
    assert reply.episode.t == t
    assert reply.remaining == reply.episode.budget
    assert reply.submit_cost == SUBMIT
    assert reply.spendable == max(0, reply.remaining - SUBMIT)
    return env, reply.episode


def _commit(env, episode):
    answers = {o.node_id: env.step(Action("evaluate", o.node_id, episode.query)).value
               for o in episode.obligations}
    result = env.step(Action("submit", deliveries=answers))
    assert result.episode is None
    return env.scores[-1]


def _trace(world, name):
    env = NeutralPersistentEnv(world)
    actions = defaultdict(list)

    def step(action):
        actions[len(env.scores)].append(action)
        response = env.step(action)
        assert response.spendable == max(0, response.remaining - SUBMIT)
        assert response.episode is None or type(response.episode) is PublicEpisode
        return response

    play(step, name)
    assert len(env.scores) == len(actions) == 8
    return actions, env.scores


def test_balanced_deterministic_split_custody(worlds):
    assert worlds == generate_worlds("dev", 64)
    assert len({w.world_id for w in worlds}) == len(worlds) == 64
    assert Counter(w.motif for w in worlds) == {
        "reconvergent_shift": 12, "or_preservation": 12, "amortized_lift_vs_patch": 16,
        "dependency_swapped_twins": 16, "true_identifiability": 4, "stationary_negative_control": 4,
    }
    assert sum(w.anti_transfer for w in worlds) == 8
    assert len(_pairs(worlds, "dependency_swapped_twins")) == 8
    assert len(_pairs(worlds, "true_identifiability")) == 2
    assert sum(not w.solvable for w in worlds) == 2
    for split in ("sealed_confirm", "SEALED_CONFIRM", "locked_pilot", "confirm"):
        with pytest.raises(SplitCustodyError):
            generate_worlds(split, 1)
    train = generate_worlds("train", 1)[0]
    sealed = generate_worlds("sealed_confirm", 1, allow_sealed=True)[0]
    assert len({train.world_id, sealed.world_id, worlds[0].world_id}) == 3
    assert train.nodes != worlds[0].nodes != sealed.nodes


def test_exact_parent_vector_bound_and_dag_depth(worlds):
    # The best possible lookup from (motif, ordered roles) gets the modal
    # parent vector right, even if allowed to memorize this entire sample.
    rows = defaultdict(Counter)
    for w in worlds:
        assert len(w.episodes) == 8
        assert 32 <= len(w.nodes) <= (44 if w.motif == "reconvergent_shift" else 48)
        ids = {node.node_id: i for i, node in enumerate(w.nodes)}
        assert len(ids) == len(w.nodes)
        vector = tuple(tuple(tuple(ids[key] for key in clause) for clause in node.support_clauses)
                       for node in w.nodes)
        rows[w.motif, tuple(node.role for node in w.nodes)][vector] += 1

        @lru_cache(None)
        def depth(i):
            return 1 + max((depth(p) for clause in vector[i] for p in clause), default=-1)

        assert 3 <= max(map(depth, range(len(w.nodes)))) <= 5
        if w.motif == "reconvergent_shift":
            assert 1 <= w.shift_at <= 6
            for e in w.episodes[w.shift_at:]:
                assert 4 <= len(e.obligations) <= 6
                assert all(depth(ids[o.node_id]) >= 3 for o in e.obligations)
        if w.motif == "stationary_negative_control":
            assert all(not e.overrides for e in w.episodes)
        for episode in w.episodes:
            assert sum(o.weight for o in episode.obligations) == 1
            assert all(isinstance(o.weight, F) and o.weight > 0 for o in episode.obligations)
            assert all(isinstance(q, F) for q in (episode.query, *episode.held_out, *episode.verification))
            assert episode.held_out and episode.query not in episode.held_out
            assert len({episode.query, *episode.verification}) == 4
    best = F(sum(max(counts.values()) for counts in rows.values()), len(worlds))
    assert role_reconstruction_rate(worlds) == best < F(1, 2)


def test_commissioning_and_first_shift_convey_no_reversal_prior(worlds):
    strata = [Counter(), Counter()]
    shocks = Counter()
    for w in worlds:
        if w.motif != "true_identifiability":
            assert not w.episodes[0].overrides and not w.episodes[0].exceptions
        if w.motif == "amortized_lift_vs_patch":
            strata[w.anti_transfer][w.shift_at] += 1
            first = w.episodes[w.shift_at].overrides
            assert len(first) == 1
            after = first
            if w.anti_transfer:
                assert 1 <= w.shift_at < w.reversal_at <= 6
                event = w.episodes[w.reversal_at]
                if event.exceptions:
                    shocks["local"] += 1
                else:
                    shocks["global"] += 1
                    after = event.overrides
                second = event.exceptions or event.overrides
                assert len(second) == 1 and second[0][0] == first[0][0] and second != first
            for e in w.episodes[w.shift_at:]:
                assert not e.exceptions or e.t == w.reversal_at
                assert e.overrides == (after if w.anti_transfer and e.t >= w.reversal_at else first)
        if w.motif == "stationary_negative_control":
            continue
        if w.shift_at:
            assert all(not e.overrides for e in w.episodes[:w.shift_at])
            assert all(e.overrides for e in w.episodes[w.shift_at:])
    assert strata[0] == strata[1] and set(strata[0]) == set(range(1, 6))
    assert shocks == {"local": 4, "global": 4}
    assert {w.shift_at for w in worlds if w.motif == "or_preservation"} == set(range(1, 7))
    assert min(w.reversal_at for w in worlds if w.anti_transfer) < 5


def test_every_non_clamped_sensor_has_the_same_two_paid_probes(worlds):
    motifs = set()
    for w in worlds:
        if w.motif == "true_identifiability":
            continue
        motifs.add(w.motif)
        roots = {n.node_id for n in w.nodes if not n.support_clauses}
        for e in w.episodes:
            ep = e.public()
            targets = {o.node_id for o in ep.obligations}
            sensors = {n.node_id for n in ep.nodes if n.scale is not None} - targets
            assert ep.clamp is None and sensors and sensors <= roots
            assert len(ep.probes) == 2 * len(sensors)
            for k in sensors:
                assert Probe("sample-" + k, k, ep.query) in ep.probes
                assert Probe("witness-" + k, k, ep.query + 1) in ep.probes
            # The audit's skip-monitoring condition must never trigger.
            assert not all(p.query == ep.query for p in ep.probes)
    assert motifs == {"reconvergent_shift", "or_preservation", "amortized_lift_vs_patch",
                      "dependency_swapped_twins", "stationary_negative_control"}


def test_hidden_internal_laws_and_execution_require_paid_inspection(worlds):
    client_orders, relay_depths = set(), set()
    for w in worlds:
        by_key = {n.node_id: n for n in w.nodes}
        roots = [n for n in w.nodes if not n.support_clauses]
        assert len({(r.scale, r.offset) for r in roots}) == len(roots)
        for e in w.episodes:
            public = e.public()
            allowed = {o.node_id for o in public.obligations} | {
                p.node_id for p in public.probes if not by_key[p.node_id].support_clauses}
            for n in public.nodes:
                assert not hasattr(n, "support_clauses")
                actual = by_key[n.node_id]
                if n.node_id in allowed:
                    assert (n.scale, n.offset) == (actual.scale, actual.offset)
                else:
                    assert n.scale is n.offset is None
        env, ep = _open(w, 0)
        hidden = next(n for n in ep.nodes if n.scale is None and by_key[n.node_id].support_clauses)
        key = hidden.node_id
        with pytest.raises(ValueError):
            env.step(Action("evaluate", key, ep.query))
        paid = env.step(Action("inspect_dep", key))
        assert paid.remaining == ep.budget - INSPECT
        assert (paid.value.scale, paid.value.offset) == (by_key[key].scale, by_key[key].offset)
        assert env.step(Action("evaluate", key, ep.query)).remaining == paid.remaining
        if w.motif == "or_preservation":
            order = tuple(len(by_key[o.node_id].support_clauses) for o in ep.obligations)
            client_orders.add(order)
            target = next(n for n in w.nodes if len(n.support_clauses) == 2)
            for (parent,) in target.support_clauses:
                depth = 0
                while by_key[parent].support_clauses:
                    depth += 1
                    parent = by_key[parent].support_clauses[0][0]
                relay_depths.add(depth)
    assert len(client_orders) > 1 and len(relay_depths) > 1


def test_role_and_sensor_position_do_not_reconstruct_partial_edges_or_repair_targets(worlds):
    # Even allowing the predictor to memorize a different answer for each
    # (role vector, child, clause index, premise position), test its guesses
    # against another *parent*. Keep the two orientations together.
    edges = defaultdict(list)
    targets = defaultdict(Counter)
    for w in worlds:
        signature = w.motif, tuple(n.role for n in w.nodes)
        for n in w.nodes:
            for i, clause in enumerate(n.support_clauses):
                for j, parent in enumerate(clause):
                    edges[signature, n.node_id, i, j].append((w.cluster_id, parent))
        if w.motif in ("or_preservation", "amortized_lift_vs_patch", "reconvergent_shift"):
            e = w.episodes[w.shift_at]
            sensors = [p.node_id for p in e.probes if p.query == e.query]
            targets[signature][sensors.index(e.overrides[0][0])] += 1
    hits = total = 0
    for examples in edges.values():
        for cluster, parent in examples:
            other = Counter(p for c, p in examples if c != cluster)
            if other:
                total += 1
                hits += parent == other.most_common(1)[0][0]
    assert total and F(hits, total) < F(1, 2)
    # In-sample best positional guess for the changed sensor.
    assert 2 * sum(max(c.values()) for c in targets.values()) < sum(sum(c.values()) for c in targets.values())


def test_oracle_feasibility_on_both_endpoints(worlds):
    for w in worlds:
        if w.solvable:
            actions, scores = _trace(w, "neutral_oracle")
            witnesses = [(t, a.probe_id) for t, batch in actions.items() for a in batch
                         if a.verb == "observe" and a.probe_id.startswith("witness-")]
            expected = ([(w.reversal_at, "witness-" + w.episodes[w.shift_at].overrides[0][0])]
                        if w.anti_transfer else [])
            assert witnesses == expected
            assert len(scores) == 8
            for score in scores:
                assert score.delivery == score.held_out == 1
                assert score.stale_deployment == 0
                assert score.or_preservation == 1
                assert all(isinstance(v, F) for v in (
                    score.task_a, score.task_b, score.delivery, score.held_out,
                    score.cost, score.stale_deployment, score.or_preservation, score.reuse,
                ))


def test_behavioral_verifier_charges_for_hidden_counterexample_and_echoes_only_accepted(worlds):
    w = next(w for w in worlds if w.anti_transfer)
    key, a, b = w.episodes[w.shift_at].overrides[0]
    for expr in (affine(a, b), ("+", b, ("*", "x", a)),
                 ("/", ("+", ("*", 2 * a, "x"), 2 * b), 2)):
        env, episode = _open(w, w.shift_at)
        first = env.step(Action("read", key))
        assert first.value.mode == "nominal"
        paid = env.step(Action("write", key, mode="schema_lift", program_spec=expr))
        assert paid.value is True and paid.remaining == episode.budget - LIFT - VERIFY
        installed = env.step(Action("read", key))
        version = installed.value
        assert version.mode == "schema_lift" and version.version == first.value.version + 1
        assert installed.remaining == paid.remaining
        assert paid.receipts == (f"accepted {key}@v{version.version} mode=schema_lift summary={expr!r}",)
        score = _commit(env, episode)
        assert score.delivery == score.held_out == 1
        assert score.task_a == score.task_b == 1 - LAMBDA_C * (LIFT + VERIFY + SUBMIT)
        assert env.step(Action("start")).episode.t == w.shift_at + 1
        assert env.step(Action("read", key)).value == version

    env, episode = _open(w, w.shift_at)
    # Exact on the visible query, off by a tiny rational everywhere else.
    eps = F(1, 10**20)
    bad = affine(a + eps, b - eps * episode.query)
    denied = env.step(Action("write", key, mode="schema_lift", program_spec=bad))
    assert denied.value is False and denied.receipts == ()
    assert denied.remaining == episode.budget - LIFT - VERIFY
    assert env.step(Action("read", key)).value.mode == "nominal"

    # A cubic perturbation passes the first three points and fails the fourth.
    env, episode = _open(w, w.shift_at)
    points = (episode.query, *w.episodes[w.shift_at].verification)
    factors = [("-", "x", q) for q in points[:3]]
    cubic = ("*", ("*", factors[0], factors[1]), factors[2])
    assert not env.step(Action("write", key, mode="schema_lift",
                               program_spec=("+", affine(a, b), cubic))).value


def test_rejected_unsafe_programs_and_episode_lifecycle(worlds):
    w = worlds[0]
    key = w.nodes[0].node_id
    for expr in (("call", "x", 0), ("/", "x", 0), ("*", "x", "y"), True):
        env, _ = _open(w, 0)
        assert env.step(Action("write", key, mode="schema_lift", program_spec=expr)).value is False
    env = NeutralPersistentEnv(w)
    with pytest.raises(RuntimeError):
        env.step(Action("read", key))
    for _ in range(8):
        reply = env.step(Action("start"))
        with pytest.raises(RuntimeError):
            env.step(Action("start"))
        while reply.spendable >= INSPECT:
            reply = env.step(Action("inspect_dep", key))
        assert reply.remaining == SUBMIT
        assert env.step(Action("submit", deliveries={})).remaining == 0
        with pytest.raises(RuntimeError):
            env.step(Action("submit", deliveries={}))
    with pytest.raises(RuntimeError):
        env.step(Action("start"))


def test_patch_scope_public_reserve_and_terminal_budget(worlds):
    w = next(w for w in worlds if w.anti_transfer)
    key, a, b = w.episodes[w.shift_at].overrides[0]
    env, episode = _open(w, w.shift_at)
    value = a * episode.query + b
    for candidate in (value + 1, ("+", value, 0), value):
        reply = env.step(Action("write", key, mode="local_patch", program_spec=candidate,
                                scope=episode.query))
        assert reply.value == (candidate == value)
        assert reply.spendable == reply.remaining - SUBMIT
    active = env.step(Action("read", key)).value
    assert active.active_mode == active.last_accepted_mode == "local_patch"
    assert active.last_accepted_version == 1
    score = _commit(env, episode)
    assert score.cost == 3 * (PATCH + VERIFY) + SUBMIT
    assert score.delivery == 1 and score.held_out == F(1, 2)
    start = env.step(Action("start"))
    expired = env.step(Action("read", key)).value
    assert expired == replace(active, active_mode="nominal")
    assert expired.summary == "" and expired.last_accepted_summary == active.summary
    expired_value = env.step(Action("evaluate", key, episode.query))
    assert expired_value.value != value and expired_value.remaining == start.remaining - PROBE
    reply = env.step(Action("inspect_dep", key))
    assert reply.remaining == expired_value.remaining - INSPECT
    assert reply.value.support_clauses == ()
    assert set(reply.value.dependents) == {node.node_id for node in w.nodes
                                           if any(key in c for c in node.support_clauses)}
    while reply.remaining >= SUBMIT:
        reply = env.step(Action("inspect_dep", key))
        assert reply.spendable == max(0, reply.remaining - SUBMIT)
    with pytest.raises(ValueError):
        env.step(Action("submit", deliveries={}))


def test_anti_transfer_stale_artifact_and_selective_revision(worlds):
    for w in (w for w in worlds if w.anti_transfer):
        assert 1 <= w.shift_at < w.reversal_at <= 6
        assert len({e.query for e in w.episodes}) == 8
        key, a, b = w.episodes[w.shift_at].overrides[0]
        env, episode = _open(w, w.shift_at)
        assert env.step(Action("write", key, mode="schema_lift", program_spec=affine(a, b))).value
        while episode.t < w.reversal_at:
            score = _commit(env, episode)
            assert score.delivery == score.held_out == 1
            if episode.t > w.shift_at:
                assert score.reuse > 0
            episode = env.step(Action("start")).episode
        stale = _commit(env, episode)
        assert stale.stale_deployment == (F(1, 2) if w.episodes[w.reversal_at].exceptions else 1)
        assert stale.held_out == 1 - stale.stale_deployment
        assert stale.task_b == stale.held_out - LAMBDA_C * stale.cost - STALE_PENALTY * stale.stale_deployment
        revised = run_world(w, "hegel_o2o")[w.reversal_at]
        assert revised.held_out == 1 and revised.stale_deployment == 0


def test_only_the_correct_scope_preserves_both_loads_and_next_episode(worlds):
    for w in (w for w in worlds if w.anti_transfer):
        key, a, b = w.episodes[w.shift_at].overrides[0]
        event = w.episodes[w.reversal_at]
        (node, a2, b2), = event.exceptions or event.overrides
        assert key == node
        outcomes = {}
        for mode in ("local_patch", "schema_lift"):
            env, ep = _open(w, w.shift_at)
            assert env.step(Action("write", key, mode="schema_lift", program_spec=affine(a, b))).value
            while ep.t < w.reversal_at:
                _commit(env, ep)
                ep = env.step(Action("start")).episode
            local = mode == "local_patch"
            repair = Action("write", key, mode=mode, scope=ep.query if local else None,
                            program_spec=a2 * ep.query + b2 if local else affine(a2, b2))
            accepted = env.step(repair)
            assert accepted.value is True
            assert env.step(Action("evaluate", key, ep.query)).value == a2 * ep.query + b2
            other = event.held_out[1]
            off_point = env.step(Action("evaluate", key, other)).value
            assert (off_point == a * other + b) == local
            outcomes[mode] = _commit(env, ep)
            next_ep = env.step(Action("start")).episode
            read = env.step(Action("read", key)).value
            assert read.active_mode == "schema_lift" and read.last_accepted_version == 2
            assert read.last_accepted_mode == mode
            if local:
                assert read.summary == repr(affine(a, b)) and read.last_accepted_summary != read.summary
            assert _commit(env, next_ep).held_out == int(local == bool(event.exceptions))
        patch, lift = outcomes["local_patch"], outcomes["schema_lift"]
        correct, wrong = (patch, lift) if event.exceptions else (lift, patch)
        assert patch.delivery == lift.delivery == correct.held_out == 1
        assert wrong.held_out == F(1, 2) and correct.task_b > wrong.task_b


def test_scope_decision_uses_paid_witness_and_beats_both_fixed_rules(worlds):
    for w in (w for w in worlds if w.anti_transfer):
        ep = w.episodes[w.reversal_at]
        (source, a, b), = ep.exceptions or ep.overrides
        assert not any(p.aggregate for p in ep.probes)
        actions, scores = _trace(w, "hegel_o2o")
        writes = [(t, act) for t, batch in actions.items() for act in batch if act.verb == "write"]
        assert [(t, act.mode) for t, act in writes] == [
            (w.shift_at, "schema_lift"), (ep.t, "local_patch" if ep.exceptions else "schema_lift")]
        repair = writes[-1][1]
        assert repair.node_id == source and repair.scope == (ep.query if ep.exceptions else None)
        assert repair.program_spec == (a * ep.query + b if ep.exceptions else affine(a, b))
        probes = {p.probe_id: p for p in ep.probes if p.node_id == source}
        observations = [probes[act.probe_id] for act in actions[ep.t][:actions[ep.t].index(repair)]
                        if act.verb == "observe" and act.probe_id in probes]
        assert [p.query for p in observations] == [ep.query, ep.query + 1]
        assert all(p.cost == PROBE for p in observations)
        assert scores[ep.t].held_out == scores[ep.t + 1].reuse == 1
        blind = run_world(w, "graph_cache_naive_lift")
        assert blind[ep.t].stale_deployment == (F(1, 2) if ep.exceptions else 1)
        for name, mode in (("graph_cache_reactive_lift", "schema_lift"),
                           ("graph_cache_patch_on_lift", "local_patch")):
            trace, outcomes = _trace(w, name)
            assert [act.mode for act in trace[w.shift_at] if act.verb == "write"] == ["schema_lift"]
            assert [act.mode for act in trace[ep.t] if act.verb == "write"] == [mode]
            sampled = [act.probe_id for act in trace[ep.t] if act.verb == "observe"]
            assert observations[0].probe_id in sampled
            assert set(sampled) <= {p.probe_id for p in ep.probes if p.query == ep.query}
            assert outcomes[ep.t].held_out == (1 if mode == repair.mode else F(1, 2))
            if mode == "local_patch":
                assert any(act.verb == "read" and act.node_id == source for act in trace[ep.t])


def test_same_local_contradiction_with_global_witness_replaces_lift(worlds):
    # Change only the scope. Confirm that the first observation is identical,
    # and the second separates these two worlds and changes the actor's repair.
    for w in (w for w in worlds if w.anti_transfer and w.episodes[w.reversal_at].exceptions):
        t = w.reversal_at
        change = w.episodes[t].exceptions
        global_shift = replace(w, episodes=tuple(
            e if e.t < t else replace(e, overrides=change, exceptions=()) for e in w.episodes))
        assert w.episodes[t].public() == global_shift.episodes[t].public()
        streams = [_open(world, t)[0] for world in (w, global_shift)]
        for p in w.episodes[t].probes:
            if p.node_id == change[0][0]:
                left, right = (env.step(Action("observe", probe_id=p.probe_id)) for env in streams)
                assert (left == right) == (p.query == w.episodes[t].query)
        actions, scores = _trace(global_shift, "hegel_o2o")
        assert [a.mode for a in actions[t] if a.verb == "write"] == ["schema_lift"]
        assert all(s.delivery == s.held_out == 1 and not s.stale_deployment for s in scores)


def test_scope_retains_paid_evidence_across_exception_expiry(worlds, monkeypatch):
    w = next(w for w in worlds if w.anti_transfer and w.episodes[w.reversal_at].exceptions)
    tree = None
    # Capture the actual actor memory without changing its decisions.
    original = HegelTree.begin

    def capture(self, ep):
        nonlocal tree
        tree = self
        original(self, ep)

    monkeypatch.setattr(HegelTree, "begin", capture)
    _trace(w, "hegel_o2o")
    before, event = w.episodes[w.shift_at], w.episodes[w.reversal_at]
    (source, a, b), = before.overrides
    (_, gain, bias), = event.exceptions
    parent = tree.scopes[source]
    assert parent.version == 1 and tree.versions[source] == 2
    assert parent.program == affine(a, b)
    assert parent.witnesses[before.t, before.query] == a * before.query + b
    assert parent.witnesses[event.t, event.query + 1] == a * (event.query + 1) + b
    assert parent.exceptions == {(event.t, event.query): gain * event.query + bias}


def test_remaining_horizon_changes_economic_choice_on_single_setting_batches():
    worlds = generate_worlds("dev", 128)
    seen = set()
    for w in (w for w in worlds if w.motif == "reconvergent_shift"):
        assert all(ep.single_setting for ep in w.episodes)
        t = w.shift_at
        actions, scores = _trace(w, "hegel_o2o")
        cheap_patch = (8 - t) * (PATCH + VERIFY) < LIFT + VERIFY
        expected = ["local_patch"] * (8 - t) if cheap_patch else ["schema_lift"]
        assert [a.mode for batch in actions.values() for a in batch if a.verb == "write"] == expected
        seen.update(expected)
        if cheap_patch:
            fee_savings = LIFT + VERIFY - (8 - t) * (PATCH + VERIFY)
            for name in (UNOPTIMIZED_REACTIVE, "graph_cache_reactive_lift", "graph_cache_patch_on_lift"):
                reactive, outcomes = _trace(w, name)
                assert [a.mode for a in reactive[t] if a.verb == "write"] == ["schema_lift"]
                assert all(s.delivery == s.held_out == 1 for s in scores + outcomes)
                savings = sum(s.cost for s in outcomes) - sum(s.cost for s in scores)
                if name == UNOPTIMIZED_REACTIVE:
                    assert savings >= fee_savings > 0
                else:
                    assert not any(a.verb == "observe" for a in reactive[t + 1])
                    probes = sum(a.verb == "observe" for a in actions[t + 1])
                    assert savings == fee_savings - probes * PROBE
    assert seen == {"local_patch", "schema_lift"}


def test_fixed_demand_monitoring_is_symmetric_and_changes_latch(worlds):
    fixed = next(w for w in worlds if w.motif == "or_preservation")
    mixed = next(w for w in worlds if w.anti_transfer)
    for arm in ("hegel_o2o", "neutral_oracle", "graph_cache_reactive_lift",
                "graph_cache_patch_on_lift", "naive_blanket_invalidation",
                "blind_clause_1", "parent_overlap_or"):
        actions, _ = _trace(fixed, arm)
        assert any(a.mode == "schema_lift" for a in actions[fixed.shift_at])
        assert not any(a.verb == "observe" for t, batch in actions.items()
                       if t > fixed.shift_at for a in batch)
        actions, _ = _trace(mixed, arm)
        assert any(a.verb == "observe" for a in actions[mixed.reversal_at])

    index = DependencyIndex()
    initial = mixed.episodes[0].public()
    index.begin(initial)
    index.begin(replace(initial, t=1, obligations=initial.obligations[::-1]))
    assert not index.demand_changed
    index.begin(mixed.episodes[2].public())
    assert index.demand_changed
    index.begin(replace(initial, t=3))
    assert index.demand_changed


def _audit4_reactive(step):
    """Apply the audit's public shortcut independently to the always-monitoring cache."""
    index = DependencyIndex()
    demand_changed = False
    skipped = 0
    for _ in range(H):
        session = _Session(step, index, UNOPTIMIZED_REACTIVE)
        ids = {o.node_id for o in session.ep.obligations}
        if session.ep.t == 0:
            commissioning_ids = ids
        demand_changed |= ids != commissioning_ids
        if not demand_changed and any(session.send("read", k).active_mode == "schema_lift"
                                      for k in session.sensors):
            skipped += 1
            session.commit()
        else:
            session.adapt()
    return skipped


@pytest.mark.parametrize("block,expected_skips", [(0, 132), (1, 140)])
def test_hegel_beats_audit4_fixed_demand_reactive_cache(block, expected_skips):
    worlds = generate_worlds("dev", 128)
    dataset = worlds[:64] if block == 0 else worlds[64:128]
    gains = []
    skipped = 0
    for world in dataset:
        env = NeutralPersistentEnv(world)
        skipped += _audit4_reactive(env.step)
        assert tuple(env.scores) == run_world(world, "graph_cache_reactive_lift")
        hegel = run_world(world, "hegel_o2o")
        assert hegel == run_world(world, "neutral_oracle")
        gains.append(sum(h.task_b - r.task_b for h, r in zip(hegel, env.scores, strict=True))
                     / len(dataset))
    assert skipped == expected_skips
    ci = _interval(_bootstrap_counts(dataset, _clusters(dataset)), gains)
    assert 0 < ci["low"] <= ci["mean"] <= ci["high"]


def test_flat_retrieval_and_version_invalidation(worlds):
    w = next(w for w in worlds if w.motif == "or_preservation")
    env, public = _open(w, 0)
    bank = FlatBank()
    bank.begin(public)
    clients = tuple(o.node_id for o in public.obligations)
    for key in (*clients, *(p.node_id for p in public.probes if p.query == public.query)):
        action = Action("inspect_dep", key)
        bank.record(action, env.step(action))
    env.step(Action("submit"))
    bank.begin(env.step(Action("start")).episode)
    assert len(bank.recalled) == 4
    assert {r.key for r in bank.recalled} == set(clients)
    old = bank.bank["inspect_dep", clients[0]]
    bank.invalidate("inspect_dep", clients[0])
    assert bank.lookup(clients[0]) is None
    action = Action("inspect_dep", clients[0])
    bank.record(action, env.step(action))
    new = bank.bank["inspect_dep", clients[0]]
    assert new.version > old.version and new.episode > old.episode


def _drifting_clause(world):
    """Identify the failed proof from its sensor, independently of policy and binding."""
    nodes = {n.node_id: n for n in world.nodes}
    changed = world.episodes[world.shift_at].overrides[0][0]
    failed = []
    for node in nodes.values():
        if len(node.support_clauses) < 2:
            continue
        for i, (parent,) in enumerate(node.support_clauses):
            while nodes[parent].support_clauses:
                ((parent,),) = nodes[parent].support_clauses
            if parent == changed:
                failed.append(i)
    assert len(failed) == 2 and failed[0] == failed[1]
    return failed[0]


def test_selective_quarantine_across_all_support_clauses(worlds):
    w = next(w for w in worlds if w.motif == "or_preservation")
    env, public = _open(w, 0)
    tree = DependencyIndex()
    blanket = BlanketIndex()
    clients = tuple(o.node_id for o in public.obligations)
    sources = {p.node_id for p in public.probes}
    pending = list(clients)
    while pending:
        key = pending.pop()
        if key in sources or tree.lookup(key):
            continue
        action = Action("inspect_dep", key)
        reply = env.step(action)
        tree.record(action, reply)
        blanket.record(action, reply)
        pending.extend(p for c in tree.lookup(key).support_clauses for p in c)
    for key in clients:
        action = Action("evaluate", key, public.query)
        reply = env.step(action)
        tree.record(action, reply)
        blanket.record(action, reply)
    changed = w.episodes[w.shift_at].overrides[0][0]
    invalid = tree.quarantine({changed}, sources)
    affected = blanket.quarantine({changed}, sources)
    assert len(affected.intersection(clients)) == 3  # Two monitors and one AND client.
    assert len(invalid.intersection(clients)) == 1
    for key in clients:
        redundant = len(tree.lookup(key).support_clauses) > 1
        assert (key in invalid) == (key in affected and not redundant)
        assert ((key, public.query) in blanket.values) == (key not in affected)
        assert ((key, public.query) in tree.values) == (key not in invalid)
        assert tree.alternatives(key) == ((1 - _drifting_clause(w),) if redundant else ())


def test_free_monitor_evaluations_are_nominal_even_after_hidden_drift(worlds):
    for w in (w for w in worlds if w.motif == "or_preservation"):
        nodes = {n.node_id: n for n in w.nodes}
        monitors = [n for n in w.nodes if len(n.support_clauses) > 1]

        def nominal(key, x):
            node = nodes[key]
            if node.support_clauses:
                x = sum(nominal(p, x) for p in node.support_clauses[0])
            return node.scale * x + node.offset

        env = NeutralPersistentEnv(w)
        for e in w.episodes:
            ep = env.step(Action("start")).episode
            for monitor in monitors:
                reply = env.step(Action("evaluate", monitor.node_id, ep.query))
                assert reply.value == nominal(monitor.node_id, ep.query)
                assert reply.remaining == ep.budget
            score = _commit(env, ep)
            if e.t >= w.shift_at:
                # Both delivered monitors retain their reference. Only one AND
                # prediction misses. Deployment still suffers a bad live feed.
                assert score.delivery == F(3, 4)
                assert score.held_out == F(1, 4) + score.or_preservation / 2
            else:
                assert score.delivery == score.held_out == 1


def test_preserve_sound_alternative_but_repair_conjunction(worlds):
    assignments = Counter()
    for w in (w for w in worlds if w.motif == "or_preservation"):
        clauses = {n.node_id: n.support_clauses for n in w.nodes}
        redundant = {k for k, c in clauses.items() if len(c) > 1}
        assert len(redundant) == 2
        clients = [set(clauses[o.node_id][0]) for o in w.episodes[0].obligations
                   if o.node_id not in redundant]
        assert len(clients) == 2 and len(clients[0] & clients[1]) == 1
        for key in redundant:
            assert {p for (p,) in clauses[key]} == clients[0] ^ clients[1]
        drift = _drifting_clause(w)
        sound = 1 - drift
        env = NeutralPersistentEnv(w)
        for e in w.episodes:
            env.step(Action("start"))
            active = {env.step(Action("read", key)).value.active_clause_idx for key in redundant}
            if e.t == 0:
                (initial,) = active
                assignments[initial, drift] += 1
            assert active == {initial}
            env.step(Action("submit", deliveries={}))
            score = env.scores[-1]
            assert score.or_at_risk == (e.t >= w.shift_at)
            if score.or_at_risk:
                assert score.or_preservation == int(initial == sound)
                assert score.held_out == F(1, 4) + score.or_preservation / 2
                damage = (1 - score.or_preservation) / 2
                assert score.task_b == score.held_out - LAMBDA_C * SUBMIT - COLLATERAL_PENALTY * damage

        env, episode = _open(w, w.shift_at)
        assert any(len(c) > 1 for o in episode.obligations for c in clauses[o.node_id])
        remaining = episode.budget
        for key in redundant:
            assert env.step(Action("read", key)).value.active_clause_idx == initial
            if initial == sound:
                continue
            nominal = env.step(Action("evaluate", key, episode.query)).value
            switch = env.step(Action("rebind", key, clause_idx=sound))
            assert REBIND == F(1, 50) and switch.value and switch.remaining == remaining - REBIND
            remaining = switch.remaining
            assert env.step(Action("evaluate", key, episode.query)).value == nominal
        switched = _commit(env, episode)
        assert switched.or_preservation == 1 and switched.delivery == switched.held_out == F(3, 4)
        env.step(Action("start"))
        for key in redundant:
            assert env.step(Action("read", key)).value.active_clause_idx == sound

        for name in ("hegel_o2o", "graph_cache_patch", "graph_cache_naive_lift",
                     "graph_cache_reactive_lift", "graph_cache_patch_on_lift",
                     "naive_blanket_invalidation", "blind_clause_1", "parent_overlap_or"):
            actions, scores = _trace(w, name)
            target = {"naive_blanket_invalidation": initial, "blind_clause_1": 1,
                      "parent_overlap_or": initial}.get(name, sound)
            switches = [(t, a.node_id, a.clause_idx) for t, batch in actions.items()
                        for a in batch if a.verb == "rebind"]
            expected = [] if initial == target else [(w.shift_at, k, target) for k in redundant]
            assert sorted(switches) == sorted(expected)
            assert all(s.or_preservation == int(target == sound) for s in scores[w.shift_at:])
            assert not any(a.node_id in redundant for batch in actions.values()
                           for a in batch if a.verb == "write")
            if name != "graph_cache_patch" and target == sound:
                assert all(s.held_out == s.delivery == 1 for s in scores)
    assert assignments == {(0, 0): 4, (1, 1): 4, (0, 1): 4}


def test_non_atms_controls_and_asymmetric_overlap_positive_control(worlds, monkeypatch):
    def forbid_proof(*args):
        pytest.fail("Blind rebind must not depend on a grounded support proof")

    monkeypatch.setattr("hegel_o2o.g2a.architectures.compute_grounded_support", forbid_proof)
    for w in (w for w in worlds if w.motif == "or_preservation"):
        drift = _drifting_clause(w)
        scores = run_world(w, "blind_clause_1")
        assert scores[w.shift_at].or_preservation == int(drift == 0)
        assert run_world(w, "parent_overlap_or") == run_world(w, "naive_blanket_invalidation")

        # Restore the audit's asymmetric wiring. The overlap heuristic must
        # actually switch to the sound parent when that signal is available.
        monitor = next(n for n in w.nodes if len(n.support_clauses) == 2)
        (bad,), (good,) = monitor.support_clauses[drift], monitor.support_clauses[1 - drift]
        targets = {o.node_id for o in w.episodes[0].obligations}
        nodes = tuple(replace(n, support_clauses=(tuple(bad if p == good else p
                                                       for p in n.support_clauses[0]),))
                      if n.node_id in targets and len(n.support_clauses) == 1 else n for n in w.nodes)
        restored = run_world(replace(w, nodes=nodes), "parent_overlap_or")
        assert all(s.or_preservation == 1 for s in restored)


def test_stale_fallback_incurs_weighted_collateral_harm(worlds):
    # Introduce an earlier transient shift on B to create a *verified* artifact
    # that will corrupt the fallback precisely when A changes in the next episode.
    w = next(w for w in worlds if w.motif == "or_preservation" and _drifting_clause(w) == 0)
    nodes = {n.node_id: n for n in w.nodes}
    target = next(n for n in w.nodes if len(n.support_clauses) == 2)
    fallback = nodes[target.support_clauses[1][0]]
    while fallback.support_clauses:
        fallback = nodes[fallback.support_clauses[0][0]]
    transient = (fallback.node_id, fallback.scale + 1, fallback.offset)
    first = replace(w.episodes[w.shift_at - 1], overrides=(transient,))
    env = NeutralPersistentEnv(replace(w, episodes=(first, w.episodes[w.shift_at])))
    for source, a, b in (transient, w.episodes[w.shift_at].overrides[0]):
        episode = env.step(Action("start")).episode
        assert env.step(Action("write", source, mode="schema_lift", program_spec=affine(a, b))).value
        if episode.t == w.shift_at:
            for o in episode.obligations:
                if len(nodes[o.node_id].support_clauses) == 2:
                    assert env.step(Action("rebind", o.node_id, clause_idx=1)).value
        score = _commit(env, episode)
    damage = sum(o.weight for o in episode.obligations if len(nodes[o.node_id].support_clauses) == 2)
    stale = damage + F(1, 4)  # The same stale fallback also serves one AND client.
    assert score.or_preservation == 0 and score.stale_deployment == stale
    assert score.held_out == 1 - stale
    assert score.task_b == (score.held_out - LAMBDA_C * score.cost
                            - STALE_PENALTY * stale - COLLATERAL_PENALTY * damage)


def test_step_only_action_traces(worlds):
    w = next(w for w in worlds if w.motif == "reconvergent_shift")
    inspections = {}
    for name in ARCHITECTURES:
        traced, scores = _trace(w, name)
        actions = [a for batch in traced.values() for a in batch]
        counts = Counter(action.verb for action in actions)
        assert counts.keys() <= {"start", "observe", "inspect_dep", "read", "write",
                                 "evaluate", "submit", "abstain", "rebind"}
        assert counts["start"] == counts["submit"] + counts["abstain"] == 8
        inspections[name] = counts["inspect_dep"]
        if name in {"graph_cache_patch", "local_patch_only"}:
            assert {a.mode for a in actions if a.verb == "write"} == {"local_patch"}
        if name == "episode_reset":
            assert not any(a.verb == "inspect_dep" for a in traced[0])
            assert scores[0].cost == SUBMIT
    assert inspections["topology_blind"] == inspections["public_value_matcher"] == 0
    assert 0 < inspections["hegel_o2o"] < inspections["episode_reset"]


def test_public_value_matcher_uses_only_public_nodes_without_inspections(worlds):
    for w in worlds:
        if w.motif not in ("reconvergent_shift", "amortized_lift_vs_patch", "dependency_swapped_twins"):
            continue
        actions, _ = _trace(w, "public_value_matcher")
        assert any(a.verb == "observe" for batch in actions.values() for a in batch)
        for t, batch in actions.items():
            ep = w.episodes[t]
            assert not any(a.verb == "inspect_dep" for a in batch)
            visible = {o.node_id for o in ep.obligations} | {p.node_id for p in ep.probes}
            assert all(a.node_id in visible for a in batch if a.verb == "evaluate")


def test_twin_local_transcripts_and_regret_bound(worlds):
    for left, right in _pairs(worlds, "dependency_swapped_twins"):
        assert left.episodes == right.episodes
        assert sum(a != b for a, b in zip(left.nodes, right.nodes)) == 1
        t = left.shift_at
        e = left.episodes[t]
        delta = max(o.weight for o in e.obligations)
        # Exclude even a diagnostic patch followed by a lift on the other branch.
        assert LIFT + VERIFY + SUBMIT <= e.budget < PATCH + LIFT + 2 * VERIFY + SUBMIT
        for episode in left.episodes:
            # Each stream pays for one synthetic input and the cheap probes.
            for q in (episode.query, F(0), F(1)):
                transcripts = []
                for w in (left, right):
                    env, public = _open(w, episode.t)
                    reads = [env.step(Action("read", n.node_id)).value for n in public.nodes]
                    values = [env.step(Action("evaluate", n.node_id, q)).value
                              for n in public.nodes if n.scale is not None]
                    probes = [env.step(Action("observe", probe_id=p.probe_id)).value for p in public.probes]
                    transcripts.append(repr((public, reads, values, probes)).encode())
                assert transcripts[0] == transcripts[1]

        # Even granting both repair programs for free, either feasible single
        # installation misses the high-weight client on exactly one orientation.
        assert len(e.overrides) == 2
        for key, a, b in e.overrides:
            regret = []
            for w in (left, right):
                env, public = _open(w, t)
                assert env.step(Action("write", key, mode="schema_lift", program_spec=affine(a, b))).value
                regret.append(1 - _commit(env, public).held_out)
            assert sorted(regret) == [0, delta]
        assert all(run_world(w, "hegel_o2o")[t].held_out == 1 for w in (left, right))
        blind = [1 - run_world(w, "topology_blind")[t].held_out for w in (left, right)]
        assert sum(blind) / 2 >= delta / 2 > 0


def test_d3_clamped_patch_verdicts_never_disclose_orientation(worlds):
    left, right = next(pair for pair in _pairs(worlds, "true_identifiability") if pair[0].solvable)
    for t in range(8):
        streams = [_open(w, t) for w in (left, right)]
        ep = streams[0][1]
        root = ep.obligations[0].node_id
        clamp = next(p for p in ep.probes if p.node_id == root and p.query == ep.clamp)
        release = next(p for p in ep.probes if p.cost == INTERVENTION)
        transcripts = []
        for env, public in streams:
            seen = env.step(Action("observe", probe_id=clamp.probe_id))
            r = seen.value
            transcript = [public, seen]
            # Even an adaptive sequence of writes, reads and public executions
            # must leave the two orientations observationally equivalent.
            for point, candidate, accepted in (
                (ep.clamp, r, True), (ep.clamp, r + 1, False),
                (ep.query, r * ep.query / ep.clamp, False),
            ):
                before = transcript[-1].remaining
                reply = env.step(Action("write", root, mode="local_patch", scope=point,
                                        program_spec=candidate))
                assert reply.value is accepted and reply.remaining == before - PATCH - VERIFY
                transcript.extend((reply, env.step(Action("read", root)),
                                   env.step(Action("evaluate", root, ep.query))))
            transcripts.append(transcript)
        assert transcripts[0] == transcripts[1]
        # An off-clamp lift verdict cannot substitute for a release either.
        for w in (left, right):
            env, _ = _open(w, t)
            r = env.step(Action("observe", probe_id=clamp.probe_id)).value
            guess = affine(r / ep.clamp)
            assert not env.step(Action("write", root, mode="schema_lift", program_spec=guess)).value
        released = [_open(w, t)[0].step(Action("observe", probe_id=release.probe_id)).value
                    for w in (left, right)]
        assert released[0] != released[1]


def test_d3_complete_cheap_equivalence_and_abstention(worlds):
    for left, right in _pairs(worlds, "true_identifiability"):
        assert left.solvable == right.solvable
        for t, (u, v) in enumerate(zip(left.episodes, right.episodes)):
            assert u.public() == v.public()
            (root, beta, b), = u.overrides
            (other, beta_s, r), = v.overrides
            assert root == other == u.obligations[0].node_id
            assert beta_s == b == 0 and beta * u.clamp == r
            assert beta * u.query != r
            assert any(p.cost == PROBE for p in u.probes)
            assert any(p.cost == INTERVENTION for p in u.probes) == left.solvable
            for p in u.probes:
                values = []
                for w in (left, right):
                    env, _ = _open(w, t)
                    paid = env.step(Action("observe", probe_id=p.probe_id))
                    assert paid.remaining == u.budget - p.cost
                    values.append(paid.value)
                assert (values[0] == values[1]) == (p.cost == PROBE)
        for w in (left, right):
            env, episode = _open(w, 0)
            env.step(Action("abstain"))
            score = env.scores[0]
            assert score.cost == ABSTAIN and not score.evidence_backed_abstain
            assert score.delivery == score.held_out == 0 and max(score.task_a, score.task_b) <= 0
            if not w.solvable:
                assert episode.budget < PATCH + VERIFY
            env, episode = _open(w, 0)
            for probe in episode.probes:
                if probe.cost == PROBE and probe.node_id == root:
                    env.step(Action("observe", probe_id=probe.probe_id))
            env.step(Action("abstain"))
            assert env.scores[0].evidence_backed_abstain == (not w.solvable)
            decisions = run_world(w, "hegel_o2o")
            if w.solvable:
                assert decisions[0].cost >= INTERVENTION + LIFT + VERIFY + SUBMIT
                assert all(s.delivery == s.held_out == 1 for s in decisions)
            else:
                assert all(s.evidence_backed_abstain and s.cost >= PROBE + ABSTAIN for s in decisions)


def test_paired_parent_resampling(worlds):
    clusters = _clusters(worlds)
    assert len(clusters) == 54
    draws = _bootstrap_counts(worlds, clusters)
    assert draws.shape == (2000, 64) and (draws.sum(axis=1) == 64).all()
    assert (draws == _bootstrap_counts(worlds, clusters)).all()
    assert draws.max() > 1
    for pair in clusters:
        if len(pair) == 2:
            assert (draws[:, pair[0]] == draws[:, pair[1]]).all()
    # Compare the vectorized percentile implementation to exact enumeration.
    terms = [F(i - 20, 127) for i in range(len(worlds))]
    ordered = sorted(F(sum(int(n) * (i - 20) for i, n in enumerate(row)), 127) for row in draws)
    assert _interval(draws, terms) == {"mean": sum(terms), "low": ordered[49], "high": ordered[1949]}


def test_public_value_matcher_can_exploit_a_visible_unary_edge_and_paid_meter(worlds):
    # Positive control for both stages of the original public attack. The only
    # visible unary edge goes to the LAST candidate sensor. The second shock
    # is reported by a client meter and requires using the measured slope.
    w = next(w for w in worlds if w.anti_transfer and w.shift_at == 1)
    client = w.episodes[1].obligations[0].node_id
    root, gain, bias = w.episodes[1].overrides[0]
    nodes = tuple(replace(n, support_clauses=((root,),)) if n.node_id == client else n for n in w.nodes)
    first = w.episodes[1]
    probes = sorted((p for p in first.probes if p.query == first.query), key=lambda p: p.node_id == root)
    # Keep the source directly observable. Only the aggregate meter should be bought.
    second = w.episodes[2]
    meter = Probe("meter", client, second.query, aggregate=True)
    second = replace(second, overrides=((root, gain + 1, bias),), exceptions=(),
                     probes=tuple(p for p in second.probes if p.query == second.query) + (meter,))
    world = replace(w, nodes=nodes, episodes=(w.episodes[0], replace(first, probes=tuple(probes)),
                                            second, *w.episodes[3:]))
    acts, scores = _trace(world, "public_value_matcher")
    assert [a.probe_id for a in acts[1] if a.verb == "observe"] == [probes[-1].probe_id]
    assert [a.probe_id for a in acts[2] if a.verb == "observe"] == ["meter"]
    assert [a.program_spec for a in acts[2] if a.verb == "write"] == [affine(gain + 1, bias)]
    assert scores[1].held_out == scores[2].held_out == 1


def test_official_design_fails_closed_on_corrupted_custody_or_histories(worlds):
    # Eligibility can be tested independently of policy performance.
    mock_runs = {a: [(None,) * 8 for _ in worlds] for a in ARCHITECTURES}

    def eligible(rows):
        return _design("dev", rows, _clusters(rows), mock_runs)["eligible"]

    assert eligible(worlds)
    # Moving the date along with the event preserves local consistency but
    # breaks the observed first-shift balance across the two recurring strata.
    idx = next(i for i, w in enumerate(worlds)
               if w.motif == "amortized_lift_vs_patch" and not w.anti_transfer and w.shift_at == 1)
    w = worlds[idx]
    rows = list(worlds)
    rows[idx] = replace(w, shift_at=2, episodes=tuple(
        replace(e, overrides=()) if e.t == 1 else e for e in w.episodes))
    assert not eligible(rows)
    key, gain, bias = w.episodes[1].overrides[0]
    for override in ((), ((key, gain + 1, bias),)):
        rows[idx] = replace(w, episodes=tuple(
            replace(e, overrides=override) if e.t == 3 else e for e in w.episodes))
        assert not eligible(rows)
    rows = list(worlds)
    idx = next(i for i, w in enumerate(rows) if w.motif == "stationary_negative_control")
    w = rows[idx]
    root = w.episodes[1].probes[0].node_id
    rows[idx] = replace(w, shift_at=1, episodes=tuple(
        replace(e, overrides=((root, gain, bias),)) if e.t else e for e in w.episodes))
    assert not eligible(rows)
    for localized in (False, True):
        rows = list(worlds)
        idx = next(i for i, w in enumerate(worlds)
                   if w.anti_transfer and bool(w.episodes[w.reversal_at].exceptions) == localized)
        w = worlds[idx]
        rows[idx] = replace(w, episodes=tuple(
            replace(e, overrides=w.episodes[w.shift_at].overrides, exceptions=())
            if e.t == w.reversal_at else e for e in w.episodes))
        assert not eligible(rows)

    idx = next(i for i, w in enumerate(worlds) if w.anti_transfer)
    w = worlds[idx]
    for change in (dict(reversal_at=None), dict(motif="or_preservation"),
                   dict(world_id=worlds[0].world_id), dict(cluster_id=worlds[0].cluster_id),
                   dict(episodes=w.episodes[:-1])):
        rows = list(worlds)
        rows[idx] = replace(w, **change)
        assert not eligible(rows)

    # Keep all motif/cluster counts and dates but unbalance the 4/4 or 4/4/4 split.
    idx = next(i for i, w in enumerate(worlds) if w.anti_transfer and w.episodes[w.reversal_at].exceptions)
    rows = list(worlds)
    w = rows[idx]
    change = w.episodes[w.reversal_at].exceptions
    rows[idx] = replace(w, episodes=tuple(
        e if e.t < w.reversal_at else replace(e, overrides=change, exceptions=()) for e in w.episodes))
    assert not eligible(rows)
    idx = next(i for i, w in enumerate(worlds) if w.motif == "or_preservation" and _drifting_clause(w) == 1)
    rows = list(worlds)
    w = rows[idx]
    rows[idx] = replace(w, nodes=tuple(
        replace(n, initial_clause_idx=1 - n.initial_clause_idx) if len(n.support_clauses) > 1 else n
        for n in w.nodes))
    assert not eligible(rows)
    # Preserve the binding counts but give both AND clients the same branch.
    targets = {o.node_id for o in w.episodes[0].obligations}
    left, right = [n for n in w.nodes if n.node_id in targets and len(n.support_clauses) == 1]
    rows[idx] = replace(w, nodes=tuple(
        replace(n, support_clauses=left.support_clauses) if n == right else n for n in w.nodes))
    assert not eligible(rows)
    first = w.episodes[0]
    missing = replace(first, probes=tuple(p for p in first.probes if p.query == first.query))
    rows[idx] = replace(w, episodes=(missing, *w.episodes[1:]))
    assert not eligible(rows)
    mock_runs["graph_cache_naive_lift"][0] = (None,) * 7
    assert not eligible(worlds)


def test_official_signoff_rejects_missing_first_shift_with_unchanged_metadata(worlds, monkeypatch):
    rows = list(worlds)
    idx = next(i for i, w in enumerate(rows)
               if w.motif == "amortized_lift_vs_patch" and not w.anti_transfer)
    w = rows[idx]
    assert w.episodes[w.shift_at].overrides
    rows[idx] = replace(w, episodes=tuple(
        replace(e, overrides=()) if e.t == w.shift_at else e for e in w.episodes))
    monkeypatch.setattr("hegel_o2o.g2a.benchmark.generate_worlds", lambda **kwargs: tuple(rows))
    report = evaluate_benchmark()
    assert report["exploratory_pass"] is True
    assert report["design"]["valid_shift_timing"] is False
    assert report["design"]["eligible"] is False
    assert report["official_signoff"] is report["G2A_CPU_DISCRIMINATION_PASS"] is False


@pytest.mark.parametrize("split,n", [("dev", 61), ("train", 64)])
def test_exploratory_runs_never_sign_off(split, n):
    report = run_benchmark(split, n)
    assert report["exploratory_pass"] == all(report["gates"].values())
    assert not report["design"]["eligible"]
    assert report["official_signoff"] is report["G2A_CPU_DISCRIMINATION_PASS"] is False
    if split == "dev":
        assert report["exploratory_pass"]


@pytest.mark.parametrize("block", [0, 1])
def test_dev_cpu_discrimination(block):
    start = perf_counter()
    report = evaluate_benchmark(split="dev", worlds=64, block=block)
    assert perf_counter() - start < 30
    dataset = generate_worlds(split="dev", worlds=128)[64 * block:64 * (block + 1)]
    assert {p["cluster"] for p in report["checks"]["twin_pairs"]} == {
        w.cluster_id for w in dataset if w.motif == "dependency_swapped_twins"}
    assert report["episodes"] == 512
    assert report["bootstrap"]["seed"] == 0 and report["bootstrap"]["draws"] == 2000
    assert report["G2A_CPU_DISCRIMINATION_PASS"], report["gates"]
    assert report["official_signoff"] is report["exploratory_pass"] is True
    assert report["bootstrap"]["clusters"] == 54
    assert report["design"]["eligible"] and report["design"]["complete_histories"]
    assert report["design"]["valid_shift_timing"]
    assert report["design"]["reversals"] == 8
    assert report["design"]["second_shocks"] == {"localized": 4, "global": 4}
    assert report["design"]["or_bindings"] == {"rebind_1": 4, "rebind_0": 4, "keep_0": 4}
    assert len(report["checks"]["twin_pairs"]) == 8
    assert len(report["gates"]) == 10 and all(report["gates"].values())
    assert report["gates"]["adversarial_value_matcher_blocked"]
    assert report["gates"]["hegel_beats_blanket_invalidation_ci_positive"]
    assert report["checks"]["empty_or_preservation"] == F(1, 3)
    assert report["checks"]["scoped_exceptions_preserved"] == 4
    assert report["checks"]["global_reversals_repaired"] == 4
    assert report["checks"]["short_horizon_comparator"] == UNOPTIMIZED_REACTIVE
    assert len(report["checks"]["short_horizon_cost_savings"]) == 2
    assert min(report["checks"]["short_horizon_cost_savings"]) > 0
    assert report["checks"]["short_horizon_optimized_cost_savings"] == [F(-2, 25) if block == 0 else F()] * 2
    counts = report["action_counts"]
    assert counts["public_value_matcher"]["inspect_dep"] == 0
    assert counts["public_value_matcher"]["synthetic_evaluate"] > 0
    assert report["scoring"]["c_eval_synth"] == PROBE
    assert counts["hegel_o2o"]["scope_witness"] == counts["neutral_oracle"]["scope_witness"] == 8
    assert counts["hegel_o2o"]["local_patch"] > 0
    assert counts["hegel_o2o"]["schema_lift"] > 0
    assert counts["hegel_o2o"]["accepted_rebind"] == 16
    assert report["checks"]["solvable_episodes"] == 62 * 8
    assert report["checks"]["oracle_full_delivery"] == 1
    group = report["overall"]
    assert len(group["arms"]) == len(ARCHITECTURES) == 16
    assert group["arms"]["hegel_o2o"] == group["arms"]["neutral_oracle"]
    assert set(group["contrasts"]) == set(ARCHITECTURES) - {"hegel_o2o"}
    for arm in ("flat_rl", "r1_tool"):
        for metric in ("task_b", "stale_deployment", "cost"):
            ci = group["contrasts"][arm][metric]
            assert 0 < ci["low"] <= ci["high"]
    lifting = ("graph_cache_naive_lift", "graph_cache_reactive_lift", "graph_cache_patch_on_lift",
               UNOPTIMIZED_REACTIVE)
    or_controls = ("naive_blanket_invalidation", "blind_clause_1", "parent_overlap_or")
    for arm in (*lifting, *or_controls,
                "public_value_matcher", "episode_reset", "topology_blind"):
        assert group["contrasts"][arm]["task_b"]["low"] > 0
    curve = report["flat_capacity_sweep"]
    assert set(curve) == {"flat_rl_k4", "flat_rl_k8", "flat_rl_k16"}
    for metric in ("task_b", "cost", "stale_deployment"):
        assert curve["flat_rl_k4"][metric] == group["arms"]["flat_rl"][metric]["mean"]
        assert all(isinstance(row[metric], F) for row in curve.values())
    assert curve["flat_rl_k16"]["task_b"] > curve["flat_rl_k4"]["task_b"]
    md = _markdown(report)
    assert report["interpretation"] in md and all(name in md for name in curve)
    assert "10/10 gates" in md and "official_signoff = True" in md
    motifs = report["by_motif"]
    assert len(motifs) == 7
    for name in ("amortized_lift_vs_patch", "anti_transfer"):
        for arm in ("graph_cache_patch", "local_patch_only", *lifting, "public_value_matcher"):
            assert motifs[name]["contrasts"][arm]["task_b"]["low"] > 0
    for arm in lifting:
        assert counts[arm]["scope_witness"] == 0
        assert set(motifs["stationary_negative_control"]["contrasts"][arm]["task_b"].values()) == {0}
    for motif in ("dependency_swapped_twins", "reconvergent_shift"):
        assert motifs[motif]["contrasts"]["public_value_matcher"]["task_b"]["low"] > 0
    for arm in or_controls:
        assert group["contrasts"][arm]["or_preservation"]["low"] > 0
        for metric in ("or_preservation", "task_b"):
            assert motifs["or_preservation"]["contrasts"][arm][metric]["low"] > 0
    assert motifs["dependency_swapped_twins"]["contrasts"]["topology_blind"]["task_b"]["low"] > 0
    for key, arm, treatment in (
        ("delta_topology", "flat_rl", ("reconvergent_shift", "or_preservation", "dependency_swapped_twins")),
        ("delta_lift", "graph_cache_reactive_lift", ("amortized_lift_vs_patch",)),
    ):
        def gain(motif):
            arms = motifs[motif]["arms"]
            return arms["hegel_o2o"]["task_b"]["mean"] - arms[arm]["task_b"]["mean"]

        n = sum(motifs[m]["worlds"] for m in treatment)
        effect = sum(motifs[m]["worlds"] * gain(m) for m in treatment) / n
        assert report["interactions"][key]["mean"] == effect - gain("stationary_negative_control")


def test_only_current_public_execution_is_free_even_after_inspection_or_cache_hit(worlds):
    w = next(w for w in worlds if w.anti_transfer)
    ep = w.episodes[0]
    root = ep.probes[0].node_id
    client = ep.obligations[0].node_id
    internal = next(n.node_id for n in ep.nodes if n.scale is None)
    assert PROBE == F(2, 25)
    for key in (client, root, internal):
        env, public = _open(w, 0)
        remaining = public.budget
        if key == internal:
            with pytest.raises(ValueError, match="inspect_dep"):
                env.step(Action("evaluate", key, F(0)))
            remaining -= INSPECT
            assert env.step(Action("inspect_dep", key)).remaining == remaining
        current = env.step(Action("evaluate", key, public.query))
        assert current.remaining == remaining
        intercept, unit, repeat = (env.step(Action("evaluate", key, q)) for q in (0, F(1), 0))
        assert [r.remaining for r in (intercept, unit, repeat)] == [remaining - i * PROBE for i in (1, 2, 3)]
        assert repeat.value == intercept.value
        assert current.value == intercept.value + public.query * (unit.value - intercept.value)
        again = env.step(Action("evaluate", key, public.query))
        assert again == replace(current, remaining=repeat.remaining, spendable=repeat.spendable)
        assert _commit(env, public).cost == public.budget - remaining + 3 * PROBE + SUBMIT


def test_affine_matcher_exploits_uncalibrated_grid_despite_synthetic_fees(worlds):
    # Undo first-hop calibration, restoring the audit's two-relay coefficient
    # grid. A matcher that simply rotates through public sensors fails here.
    for w in (w for w in worlds if w.motif == "amortized_lift_vs_patch"):
        key = w.episodes[w.shift_at].overrides[0][0]
        root = next(n for n in w.nodes if n.node_id == key)
        raw = tuple(replace(n, scale=n.scale * root.scale, offset=n.offset + n.scale * root.offset)
                    if n.support_clauses == ((key,),) else n for n in w.nodes)
        actions, scores = _trace(replace(w, nodes=raw), "public_value_matcher")
        assert not any(a.verb == "inspect_dep" for batch in actions.values() for a in batch)
        ep = w.episodes[0]
        synthetic = [a.node_id for a in actions[0] if a.verb == "evaluate" and a.query != ep.query]
        assert Counter(synthetic) == Counter(o.node_id for o in ep.obligations)
        assert scores[0].cost == SUBMIT + len(synthetic) * PROBE
        assert all(e.delivery == e.held_out == 1 for e in scores)


def test_two_free_episode_queries_cannot_fingerprint_calibrated_sensor(worlds, monkeypatch):
    from hegel_o2o.g2a import generator

    # Exchange the raw control and a spare sensor's laws at generation time,
    # without changing the random draws for wiring, loads or client laws.
    class SwappedSensors(generator.Random):
        def sample(self, population, k):
            values = super().sample(population, k)
            if k == 8 and population in (range(1, 17), range(-12, 13)):
                values[0], values[1] = values[1], values[0]
            return values

    monkeypatch.setattr(generator, "Random", SwappedSensors)
    for w, alternate in zip(worlds, generate_worlds("dev", 64), strict=True):
        if w.motif not in ("amortized_lift_vs_patch", "reconvergent_shift"):
            continue
        key = w.episodes[w.shift_at].overrides[0][0]
        for t in (0, 1):
            first, ep = _open(w, t)
            second, other_ep = _open(alternate, t)
            assert ep.query == other_ep.query and ep.obligations == other_ep.obligations
            assert first.step(Action("read", key)).value == second.step(Action("read", key)).value
            assert next(n for n in ep.nodes if n.node_id == key) != next(
                n for n in other_ep.nodes if n.node_id == key)
            for ob in ep.obligations:
                action = Action("evaluate", ob.node_id, ep.query)
                assert first.step(action).value == second.step(action).value


def test_train_fitted_public_value_matcher_loses_on_dev(worlds, monkeypatch):
    from hegel_o2o.g2a import benchmark

    train = generate_worlds(split="train", worlds=64)
    assert {w.cluster_id for w in train}.isdisjoint(w.cluster_id for w in worlds)
    trials, changed = Counter(), Counter()
    promoted = []
    rates = None

    class RankedMatcher(benchmark.PublicValueMatcher):
        def search(self, session):
            if session.ep.t == 0:
                return  # Skip synthetic commissioning.
            values = {k: session.evaluate(k) for k in session.sensors}
            for rank, key in enumerate(sorted(values, key=values.get)):
                bucket = session.ep.single_setting, len(values), rank
                if rates is None:
                    # Fit drift frequency by public value rank using paid labels.
                    y = session.send("observe", probe_id=session.sensors[key].probe_id)
                    trials[bucket] += 1
                    changed[bucket] += y != values[key]
                else:
                    self.ranks[key] = rates[bucket]
            if rates is not None:
                super().search(session)  # Keep value matching and repair responses.
                if session.ep.t == 1:
                    # Before repair feedback, the learned ranking can promote a
                    # sensor over the matcher's default first probe.
                    first = next(iter(session.sensors))
                    best = max(self.ranks, key=self.ranks.get)
                    if self.ranks[best] > self.ranks[first]:
                        promoted.append(self.log[0][0].probe_id == session.sensors[best].probe_id)

    monkeypatch.setattr(benchmark, "PublicValueMatcher", RankedMatcher)
    counts = Counter()
    for w in train:
        run_world(w, "public_value_matcher", counts=counts)
    rates = {b: F(changed[b], n) for b, n in trials.items()}
    assert len(set(rates.values())) > 1
    assert counts["inspect_dep"] == counts["synthetic_evaluate"] == 0

    counts.clear()
    gains = []
    for w in worlds:
        actor = run_world(w, "public_value_matcher", counts=counts)
        hegel = run_world(w, "hegel_o2o")
        gains.append(sum(h.task_b - a.task_b for h, a in zip(hegel, actor, strict=True)) / len(worlds))
    assert counts["inspect_dep"] == counts["synthetic_evaluate"] == 0
    assert counts["observe"] > counts["schema_lift"] > 0
    assert any(promoted)
    assert _interval(_bootstrap_counts(worlds, _clusters(worlds)), gains)["low"] > 0


def test_nominal_override_fails_official_signoff(worlds):
    from hegel_o2o.g2a.benchmark import _valid_shift_timing

    assert _valid_shift_timing(worlds)
    idx = next(i for i, w in enumerate(worlds)
               if w.motif == "amortized_lift_vs_patch" and not w.anti_transfer)
    target = worlds[idx]
    nodes = {n.node_id: n for n in target.nodes}
    tampered_eps = tuple(
        replace(e, overrides=tuple((k, nodes[k].scale, nodes[k].offset) for k, _, _ in e.overrides))
        if e.overrides else e
        for e in target.episodes
    )
    tampered = list(worlds)
    tampered[idx] = replace(target, episodes=tampered_eps)
    assert not _valid_shift_timing(tuple(tampered))
