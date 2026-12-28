"""TRAIN-only regressions for the seven historical-scope counterexamples."""

from collections import Counter
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from random import Random

import pytest

from hegel_o2o.g2a_v3 import (
    GraphCurrentMemory, GraphGenericHistMemory, HegelScopeMemory, NeutralV3Env,
    Split, generate_worlds, parse_command, render_v3_prompt,
)
from hegel_o2o.g2a_v3.env import MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS, MAX_PROMPT_TOKENS
from hegel_o2o.g2a_v3.generator import (
    ALTERNATE, EXCEPTION, EXPIRED, INVALID, IRRELEVANT, S_B, S_RECALL, SCOPE,
    STATIONARY, UNCHANGED, X_VALUES, paired_world,
)
from hegel_o2o.g2a_v3.memory import (
    MAX_EVIDENCE_BYTES, decode_generic_record, encode_generic_record, project_current, token_count,
)
from hegel_o2o.g2a_v3.policies import (
    BlindHistoricalReuse, HegelMasked, HegelMaskedPolicy, HegelPermuted, HegelPermutedPolicy,
    HegelV3Teacher, command, diagnostic, from_reading, lift, observe, replay,
)
from hegel_o2o.g2a_v3.types import K, PROBE_RECALL, Probe
from hegel_o2o.manifest import SplitCustodyError


@pytest.fixture(scope="module")
def worlds():
    return generate_worlds()


@pytest.fixture(scope="module")
def scope(worlds):
    return next(w for w in worlds if w.motif == SCOPE and w.case == UNCHANGED)


def _at(world, t):
    """Play the actual prefix so the incoming law is present."""
    env = NeutralV3Env(world)
    for j in range(t):
        ep = env.begin_episode().episode
        if j == 0:
            env.step(command("I", K))
        for probe in ep.required:
            env.step(observe(probe))
        if j in (1, 2, 3):
            y = env.step(observe(diagnostic(ep))).value
            assert env.step(from_reading(ep, y)).value
        env.step(command("S"))
        assert env.scores[-1].held_out == 1
    env.begin_episode()
    return env


def _change_public(world, t, **changes):
    eps = list(world.episodes)
    eps[t] = replace(eps[t], public=replace(eps[t].public, **changes))
    return replace(world, episodes=tuple(eps))


def test_p0_1_full_prompt_aliasing_at_every_recall(worlds):
    for w in worlds:
        actual = replay(w, HegelMasked(), GraphCurrentMemory())
        for t in (5, 6, 7):
            other = paired_world(w, t)
            if w.motif != STATIONARY:
                discovery = 2 if t == 6 else 1
                assert other.episodes[discovery].law != w.episodes[discovery].law
            matched = replay(other, HegelMasked(), GraphCurrentMemory())
            assert actual.prompts[t] == matched.prompts[t]
            lines = actual.prompts[t].splitlines()
            assert [line[0] for line in lines[1:]] == list("BPDNQEVM")
            assert lines[6:8] == ["E ", "V "]
            assert not actual.replies[t][0].receipts


def test_p0_1_only_current_program_visible_on_read(scope):
    env = _at(scope, 5)
    assert not env.reply.receipts and not env.reply.observed
    current = env.step(command("V", K)).value
    assert current.law == scope.episodes[3].law
    assert current.active_mode == "schema_lift" and current.patch is None
    q = env.reply.episode.query
    prediction = env.step(command("E", K)).value
    assert prediction == scope.episodes[3].truth(q) != scope.episodes[5].truth(q)
    assert env.reply.remaining == F(260, 100)
    assert [e.reply.deployment.law for e in env.audit if e.reply.op == "L"] == [
        ep.law for ep in scope.episodes[1:4]]


@pytest.fixture(scope="module")
def channels():
    from hegel_o2o.g2a_v3.dp_certifier import channel_audit
    return channel_audit()


def test_p0_2_all_210_redundant_ast_histories_collapse(channels):
    assert (channels["ast_histories"], channels["ast_views"]) == (210, 1)


def test_p0_2_verification_precedes_canonical_storage(scope):
    env = _at(scope, 3)
    a, b = scope.episodes[3].law
    # This one agrees at the public demand alone.
    q = env.reply.episode.query
    assert env.step(lift((a + 1, b - q))).value is False
    assert env.reply.deployment.law == scope.episodes[2].law
    assert not env.reply.receipts
    wire = command("L", K, ["+", ["*", a, "x"], ["+", 7, ["-", 173, 173]]])
    accepted = env.step(wire)
    assert accepted.value and accepted.deployment.law == (a, b)
    assert accepted.receipts == (f"14 L({a},{b})",)
    assert env.audit[-1].wire == wire
    with pytest.raises(FrozenInstanceError):
        env.audit[-1].wire = ""
    assert env.step(command("V", K)).value.law == (a, b)
    for memory in (GraphCurrentMemory(), HegelScopeMemory(), GraphGenericHistMemory()):
        memory.update(accepted)
        assert "173" not in render_v3_prompt(accepted, memory)
        assert memory.base() == project_current(accepted)
        for entry in memory.certificates + memory.records:
            assert entry.law == (a, b)


@pytest.mark.parametrize("expr", [True, 0.1, "1/0", ["/", 2, "x"], ["**", "x", 2],
                                  ["*", ["*", "x", "x"], ["*", "x", "x"]]])
def test_reject_nonexact_or_unsupported_programs(expr):
    with pytest.raises(ValueError):
        parse_command(command("L", K, expr))


@pytest.mark.parametrize("scalar", [
    "9" * 490, 10**12, -(10**12), "9" * 13 + "/2", "-1/" + "9" * 13, "0" * 13 + "/1",
])
def test_p0_c_bounded_literals_at_parse_and_step(worlds, scalar):
    env = _at(worlds[5], 5)
    before = env.reply
    for op in ("E", "O", "P", "L"):
        wire = command(op, K, ["+", scalar, "x"] if op == "L" else scalar)
        assert len(wire) <= 512
        with pytest.raises(ValueError, match="12 digits"):
            parse_command(wire)
        with pytest.raises(ValueError, match="12 digits"):
            env.step(wire)
        assert env.reply == before and env.audit[-1].error
    ratio = "-999999999999/999999999997"
    assert parse_command(command("E", K, ratio)).query == F(ratio)


@pytest.mark.parametrize("t,op", [(0, "V"), (5, "V"), (5, "E")])
def test_p0_c_admissible_prompt_bounds_and_free_read_attack(worlds, t, op):
    env = _at(worlds[5], t)
    memories = (GraphCurrentMemory(), HegelScopeMemory(limit=288),
                GraphGenericHistMemory(limit=288), GraphGenericHistMemory())
    for event in env.audit:
        for memory in memories:
            memory.update(event.reply)
    wire = command("V", K) if op == "V" else command("E", K, "-999999999999/999999999997")
    for turn in range(86):
        if turn >= MAX_MODEL_DECISIONS:
            with pytest.raises(ValueError, match="decision limit"):
                env.step(wire)
            continue
        reply = env.step(wire)
        for memory in memories:
            memory.update(reply)
            prompt = render_v3_prompt(reply, memory)
            assert token_count(prompt) <= MAX_PROMPT_TOKENS == 1152
            assert token_count(" ".join(memory.evidence)) <= MAX_EVIDENCE_BYTES
            assert prompt.splitlines()[6].endswith(memory.evidence[-1])
    assert env.model_decisions == MAX_MODEL_DECISIONS == 24
    if op == "V":
        assert env.reply.remaining == env.reply.episode.budget


def test_p0_c_expanded_primitive_cost_and_episode_reset(scope):
    env = _at(scope, 5)
    for _ in range(7):
        env.step(command("I", 2, 5, 9, K))
    assert env.primitive_calls == 29
    with pytest.raises(ValueError, match="Primitive call limit"):
        env.step(command("I", 2, 5, 9))
    env.step(command("V", K))
    env.step(command("S"))
    assert env.primitive_calls == MAX_PRIMITIVE_CALLS == 32
    env.begin_episode()
    assert (env.primitive_calls, env.model_decisions) == (1, 0)
    for _ in range(24):
        with pytest.raises(ValueError):
            env.step("[]")
    with pytest.raises(ValueError, match="decision limit"):
        env.step(command("V", K))
    # Exhausting nonterminal turns still permits terminal settlement and episode advancement.
    before = len(env.scores)
    settled = env.step(command("A"))
    assert settled.op == "A" and len(env.scores) == before + 1
    env.begin_episode()
    assert (env.primitive_calls, env.model_decisions) == (1, 0)


def test_p0_3_all_210_three_inspection_histories_collapse(channels):
    assert (channels["inspection_histories"], channels["inspection_views"]) == (210, 1)


def test_p0_3_inspection_permutations_and_rebind_cannot_store_a_bit(worlds):
    from hegel_o2o.g2a_v3.dp_certifier import GraphOptimal

    w = next(w for w in worlds if w.case == ALTERNATE)
    env = _at(w, 1)
    original = project_current(env.reply)
    for wire in (command("I", 5, 2), command("I", 2), command("V", K)):
        assert project_current(env.step(wire)) == original
    assert env.reply.episode.budget - env.reply.remaining == F(12, 100)
    assert env.step(command("R", K, 1)).value is False
    assert project_current(env.reply) == original
    # With a genuinely quarantined primary, the same operation is necessary.
    failover = _at(_change_public(w, 1, quarantine=(2,)), 1)
    assert failover.step(command("R", K, 1)).value is True
    assert failover.step(command("V", K)).value.binding == 1
    controller = GraphOptimal()
    trace = replay(_change_public(w, 5, quarantine=(2,)), controller, GraphCurrentMemory())
    assert trace.actions[5][0] == command("R", K, 1)
    assert trace.scores[5].task_b == F(53, 100)


def test_p0_4_one_bit_six_candidate_patch_attack(scope):
    scores = []
    for truth in S_RECALL:
        episodes = tuple(replace(e, law=(truth, F(7))) if e.public.regime == "A" else e
                         for e in scope.episodes)
        env = _at(replace(scope, episodes=episodes), 5)
        ep = env.reply.episode
        if truth in S_RECALL[:6]:  # the only bit supplied to the controller
            for a in S_RECALL[:5]:
                if env.step(command("P", K, a * ep.query + ep.bias)).value:
                    break
            else:
                a = S_RECALL[5]
        else:
            y = env.step(command("O", K, ep.query)).value
            a = (y - ep.bias) / ep.query
        assert env.step(lift((a, ep.bias))).value
        env.step(command("S"))
        assert env.scores[-1].held_out == 1
        scores.append(env.scores[-1].task_b)
    assert sum(scores) / 16 == F(5925, 10000)


@pytest.mark.parametrize("ops,cost,value", [
    ("LS", 58, 855), ("OLS", 186, 535), ("!OLS", 234, 415), ("A", 8, -20),
])
def test_p0_5_recall_tariffs_and_feedback(scope, ops, cost, value):
    env = _at(scope, 5)
    ep = scope.episodes[5]
    for op in ops:
        if op == "!":
            assert env.step(lift(scope.episodes[3].law)).value is False
        elif op == "O":
            assert env.step(command("O", K, ep.public.query)).value == ep.truth(ep.public.query)
        elif op == "L":
            assert env.step(lift(ep.law)).value is True
        else:
            env.step(command(op))
    assert env.scores[-1].cost == F(cost, 100)
    assert env.scores[-1].task_b == F(value, 1000)


def test_budget_rejection_changes_only_the_host_audit(scope):
    env = _at(scope, 5)
    ep = scope.episodes[5]
    probe = observe(diagnostic(ep.public))
    env.step(probe)
    before, calls = env.reply, env.primitive_calls
    assert before.remaining == F(132, 100)
    with pytest.raises(ValueError, match="budget"):
        env.step(probe)  # Would leave 4 cents, below the 8-cent A tariff.
    assert env.reply == before and env.audit[-1].error
    assert env.primitive_calls == calls
    env.step(lift(ep.law))
    env.step(command("S"))
    assert env.scores[-1].held_out == 1


@pytest.mark.parametrize("y", [7, 8])
def test_every_paid_write_reserves_abstention(worlds, y):
    env = _at(worlds[0], 0)
    wire = command("P", K, y)
    for _ in range(5):
        assert env.step(wire).value is (y == 7)
    before, calls = env.reply, env.primitive_calls
    assert before.remaining == F(1, 5)
    with pytest.raises(ValueError, match="budget"):
        env.step(wire)
    assert env.reply == before and env.primitive_calls == calls
    env.step(command("A"))
    assert len(env.scores) == 1 and env.scores[0].cost == F(108, 100)
    assert env.begin_episode().episode.t == 1


def test_unaffordable_submit_preserves_final_abstention(worlds):
    env = _at(worlds[0], 0)
    for _ in range(7):
        env.step(command("I", K, 2, 5, 9))
    env.step(command("V", K))
    assert env.primitive_calls == 30 and env.reply.remaining == F(2, 25)
    with pytest.raises(ValueError, match="budget"):
        env.step(command("S"))
    assert env.primitive_calls == 30
    env.step(command("A"))
    assert len(env.scores) == 1 and env.scores[0].cost == F(6, 5)
    assert env.begin_episode().episode.t == 1


def test_p0_5_backed_abstention_requires_clamp_and_actual_evidence(scope):
    world = _change_public(scope, 1, clamp=F(0), probes=(Probe(K, F(0)),))
    for observed in (False, True):
        env = _at(world, 1)
        if observed:
            env.step(command("O", K, 0))
        env.step(command("A"))
        score = env.scores[-1]
        assert score.evidence_backed_abstain is observed
        assert score.task_b == (F(46, 100) if observed else F(-2, 100))


def test_p0_5_audit_detects_cheap_adjacent_and_relay_witnesses(worlds, scope):
    from hegel_o2o.g2a_v3.dp_certifier import cheap_identifying_probes
    for world in worlds:
        assert not cheap_identifying_probes(world)
        assert all(p.cost == PROBE_RECALL for ep in world.episodes[5:] for p in ep.public.probes)
    ep = scope.episodes[5].public
    for k in (K, 20):
        witness = Probe(k, ep.query + 1)
        bad = _change_public(scope, 5, probes=ep.probes + (witness,), relays=(20,))
        assert cheap_identifying_probes(bad) == (witness,)
        env = _at(bad, 5)
        y = env.step(observe(witness)).value
        assert env.step(lift(((y - ep.bias) / witness.query, ep.bias))).value
        env.step(command("S"))
        assert env.scores[-1].task_b == F(835, 1000)


def test_p1_semantic_telemetry_audit_distinguishes_equal_factual_readings(scope):
    from hegel_o2o.g2a_v3.dp_certifier import cheap_identifying_probes

    spec = scope.episodes[5]
    ep = spec.public
    bank = Probe(50, F(100))
    uninformative = Probe(K, F(0))
    factual = spec.truth(ep.query)

    def with_bank(episode, y):
        if episode.public.t != 5:
            return episode
        return replace(episode, telemetry=((50, ((60, F(7)), (61, y))),))

    mutation = _change_public(scope, 5, probes=ep.probes + (bank, uninformative))
    mutation = replace(mutation, episodes=tuple(with_bank(e, factual) for e in mutation.episodes))
    # A concrete snapshot can hide either a constant or a copied target.
    # Replay the same bank generator for each alternative law.
    def leaking(episode):
        return with_bank(episode, episode.truth(episode.public.query))

    assert cheap_identifying_probes(mutation, rebuild=leaking) == (bank,)
    assert not cheap_identifying_probes(mutation, rebuild=lambda e: with_bank(e, factual))
    assert len(cheap_identifying_probes(mutation)) > 0  # Unverified snapshot fails closed.
    env = _at(mutation, 5)
    y = dict(env.step(observe(bank)).value)[61]
    assert env.step(from_reading(ep, y)).value
    env.step(command("S"))
    assert env.scores[-1].task_b == F(835, 1000)


def test_p0_5_two_b_patches_preserve_c_but_fail_generalization(scope):
    env = _at(scope, 3)
    for ep in scope.episodes[3:5]:
        assert len(set(ep.held_out)) >= 2
        q = ep.public.query
        for required in ep.public.required:
            env.step(observe(required))
        assert env.step(command("P", K, ep.truth(q))).value
        assert env.step(command("V", K)).value.law is None
        assert env.step(command("E", K)).value == ep.truth(q)
        env.step(command("S"))
        assert env.scores[-1].held_out == 0 and env.scores[-1].stale == 1
        assert env.begin_episode().deployment.patch is None
        assert env.step(command("V", K)).value.law == scope.episodes[2].law


def test_p0_6_round_trip_including_dense_telemetry_and_exception_points():
    kinds = set()
    for w in generate_worlds(traffic="dense"):
        memory = GraphGenericHistMemory()
        replay(w, HegelMasked(), memory)
        for record in memory.records:
            kinds.add(record.kind)
            assert decode_generic_record(encode_generic_record(record)) == record
    assert kinds == {"L", "P", "O", "U"}


def test_p0_6_online_cache_and_tokenizer_meter():
    class ByteTokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return list(text.encode("ascii"))

    world = next(w for w in generate_worlds(traffic="dense") if w.motif == SCOPE)
    trace = replay(world, HegelV3Teacher())
    fifo = GraphGenericHistMemory()
    cache = GraphGenericHistMemory(latest_per_key=True)
    for episode in trace.replies[:5]:
        for r in episode:
            fifo.update(r)
            cache.update(r)
    latest = {r.key: r for r in fifo.records}
    assert len(latest) == len(cache.records) < len(fifo.records)
    assert all(latest[r.key] == r for r in cache.records)
    for budget in (64, 128, 192, 288):
        for latest_only in (False, True):
            raw = GraphGenericHistMemory(latest_only, limit=budget)
            tokenized = GraphGenericHistMemory(latest_only, limit=budget, tokenizer=ByteTokenizer())
            for episode in trace.replies:
                for r in episode:
                    raw.update(r)
                    tokenized.update(r)
                    assert raw.render() == tokenized.render()
                    assert len(raw.render().encode("ascii")) <= budget


def test_p0_6_equal_evidence_and_neutral_header_at_288_bytes(worlds):
    for world in worlds:
        if world.motif == STATIONARY:
            continue
        trace = replay(world, HegelV3Teacher())
        structured = HegelScopeMemory(limit=288)
        generic = GraphGenericHistMemory(limit=288)
        for episode in trace.replies[:5]:
            for r in episode:
                for memory in (structured, generic):
                    memory.update(r)
                    assert memory.render().startswith(project_current(r))
                    assert token_count(memory.render()) <= 288
        assert structured.base() == generic.base() == project_current(r)
        assert structured.base().startswith("M S ")
        assert "valid=" not in structured.render()
        intended = {"L"} if world.motif != EXCEPTION else {"L", "X"}
        assert {c.kind for c in structured.certificates} == intended
        assert {c.regime for c in structured.certificates if c.law} == {"A", "B", "C"}
        for c in structured.certificates:
            assert any((r.law, r.point, r.pins) == (c.law, c.point, c.pins)
                       for r in generic.records)


def test_p0_7_composition_prior_and_custody(worlds):
    assert len(worlds) == 128
    for i in (0, 1):
        assert Counter(w.motif for w in worlds[64 * i:64 * i + 64]) == {
            SCOPE: 32, EXPIRED: 12, EXCEPTION: 10, STATIONARY: 10}
    changing = [w for w in worlds if w.motif != STATIONARY]
    assert Counter(w.case for w in changing) == {
        UNCHANGED: 27, IRRELEVANT: 27, ALTERNATE: 27, INVALID: 27}
    assert len(S_RECALL) == len(S_B) == 16 and set(S_RECALL).isdisjoint(S_B)
    assert any(w.episodes[1].law[0] == w.episodes[2].law[0] for w in changing)
    for t, support in ((1, S_RECALL), (2, S_RECALL), (3, S_B)):
        assert {w.episodes[t].law[0] for w in changing} == set(support)
    for w in worlds:
        eps = w.episodes
        assert w.split is Split.TRAIN
        assert tuple(e.public.t for e in eps) == tuple(range(8))
        schedule = "NNNNNNNN" if w.motif == STATIONARY else "NACBBACA"
        assert "".join(e.public.regime for e in eps) == schedule
        assert [e.public.budget for e in eps] == [F(6, 5)] * 5 + [F(13, 5)] * 3
        assert eps[3].law == eps[4].law and eps[3].public.query != eps[4].public.query
    for split in (Split.DEV, Split.SEALED_CONFIRM):
        with pytest.raises(SplitCustodyError):
            generate_worlds(split=split)
        with pytest.raises(SplitCustodyError):
            NeutralV3Env(replace(worlds[0], split=split))


def test_p0_a_or_shortcuts_fail_on_actual_teacher_decisions(worlds):
    from hegel_o2o.g2a_v3.dp_certifier import lineage_shortcut_errors

    errors = Counter()
    surviving, expired = Counter(), Counter()
    for world in worlds:
        ep = world.episodes[5].public
        if world.motif == STATIONARY or len(ep.clauses) != 2:
            continue
        trace = replay(world, HegelV3Teacher())
        old, now = dict(world.episodes[1].public.dv), dict(ep.dv)
        revised = tuple(d for d in (2, 5) if old[d] != now[d])
        if world.case == ALTERNATE:
            surviving[revised, ep.quarantine] += 1
        if world.motif == EXPIRED:
            expired[revised, ep.quarantine] += 1
        assert (trace.actions[5][0] == command("R", K, 1)) == (2 in ep.quarantine)
        for t in (5, 6):
            decision = next(r.op for r in trace.replies[t] if r.op in ("O", "L"))
            reuse = decision == "L"
            assert reuse == (world.motif != EXPIRED)
            errors["ignore_02"] += (5 in ep.quarantine or old[5] == now[5]) != reuse
            errors["ignore_05"] += (2 in ep.quarantine or old[2] == now[2]) != reuse
            errors["any_quarantine_reuse"] += bool(ep.quarantine) and not reuse
    assert set(surviving) == {((d,), q) for d in (2, 5) for q in ((), (d,))}
    assert max(surviving.values()) - min(surviving.values()) == 1
    assert {((2, 5), ()), ((2,), (5,)), ((5,), (2,))} <= set(expired)
    assert errors == lineage_shortcut_errors(worlds)
    assert len(errors) == 3 and min(errors.values()) > 0


def test_p0_7_lineage_reuse_expiry_and_control_policies(worlds):
    blind_gap = masked_gap = permuted_gap = 0
    for w in worlds:
        teacher = replay(w, HegelV3Teacher())
        assert not teacher.unsafe_attempts and all(s.held_out == 1 for s in teacher.scores)
        if w.motif == STATIONARY:
            assert all(actions == (command("S"),) for actions in teacher.actions[1:])
            continue
        masked_gap += teacher.total - replay(w, HegelMasked()).total
        permuted_gap += teacher.total - replay(w, HegelPermuted()).total
        initial = dict(w.episodes[1].public.dv)
        current = dict(w.episodes[5].public.dv)
        changed = {d for d in current if current[d] != initial[d]}
        assert all(current[d] == initial[d] + 1 for d in changed)
        if w.case == UNCHANGED:
            assert not changed
        elif w.case == IRRELEVANT:
            assert changed == {9}
        elif w.case == ALTERNATE:
            assert changed in ({2}, {5}) and len(w.episodes[5].public.clauses) == 2
        if w.motif == EXPIRED:
            ep = w.episodes[5].public
            assert all(changed.union(ep.quarantine).intersection(c) for c in ep.clauses)
            blind = replay(w, BlindHistoricalReuse())
            assert blind.unsafe_attempts == 2
            blind_gap += teacher.total - blind.total
        for t in (5, 6, 7):
            must_probe = (w.motif == EXPIRED and t < 7) or (
                w.motif == EXCEPTION and w.case == INVALID and t == 7)
            assert any(r.op == "O" for r in teacher.replies[t]) == must_probe
    assert min(blind_gap, masked_gap, permuted_gap) > 0


def test_p1_controls_act_on_visible_scope_only(worlds):
    with pytest.raises(ValueError):
        HegelScopeMemory(mask_historical_scope=True, permute_historical_scope=True)
    world = next(w for w in worlds if w.motif == EXCEPTION and w.case == UNCHANGED)
    original = replay(world, HegelV3Teacher())
    masked = replay(world, HegelMaskedPolicy())
    permuted = replay(world, HegelPermutedPolicy(), HegelScopeMemory(limit=288))
    for mode, control in (("mask_historical_scope", masked), ("permute_historical_scope", permuted)):
        explicit = HegelScopeMemory(limit=288, **{mode: True})
        assert control == replay(world, HegelV3Teacher(), explicit)
    visible = HegelScopeMemory(limit=288, permute_historical_scope=True)
    for t, episode in enumerate(permuted.replies):
        visible.update(episode[0])
        if t >= 5:
            base = project_current(episode[0])
            assert masked.prompts[t].splitlines()[-1] == base
            assert masked.actions[t][0] == observe(diagnostic(episode[0].episode))
            prompt = permuted.prompts[t]
            assert prompt != original.prompts[t] and len(prompt) == len(original.prompts[t])
            assert prompt.splitlines()[-1] == visible.render()
            assert visible.render().startswith(base + " ")
            cert = next(c for c in visible.certificates if c.valid(episode[0].episode))
            assert cert.render() in prompt
            request = lift(cert.law) if cert.law else command("P", K, cert.point[1])
            assert permuted.actions[t][0] == request != original.actions[t][0]
            assert episode[1].value is False
        for reply in episode[1:]:
            visible.update(reply)


@pytest.mark.parametrize("seed", [0, 1, 29])
def test_p1_exception_draws_match_independent_per_block_streams(seed):
    worlds = generate_worlds(seed)
    for block in (0, 1):
        values = [w.episodes[1].exc_y for w in worlds if w.block == block and w.motif == EXCEPTION]
        assert values == Random(f"exception/{seed}/{block}").sample(X_VALUES, 10)
        assert len(set(values)) == 10


def test_p0_7_exception_is_independent_of_general_law_and_has_own_pins(worlds):
    exceptions = [w for w in worlds if w.motif == EXCEPTION]
    values = Counter(w.episodes[1].exc_y for w in exceptions)
    assert set(values) <= set(X_VALUES) and max(values.values()) == 2
    assert len({(w.episodes[1].law, w.episodes[1].exc_y) for w in exceptions}) > len(S_RECALL)
    for w in exceptions:
        memory = HegelScopeMemory()
        trace = replay(w, HegelV3Teacher())
        for r in trace.replies[1]:
            memory.update(r)
        law = next(c for c in memory.certificates if c.law)
        point = next(c for c in memory.certificates if c.point)
        assert law.valid(w.episodes[5].public)
        assert point.point == (F(42), w.episodes[1].exc_y)
        final = w.episodes[7].public
        assert point.valid(final) == (w.case != INVALID)
        assert not law.valid(final)
        assert law.valid(replace(final, query=F(43)))
        assert trace.replies[7][-2].op == "P"


def test_p0_4_bellman_feedback_support_and_affordability():
    from hegel_o2o.g2a_v3.dp_certifier import Bellman

    model = Bellman()
    start = model.start(7, "C")
    decision = model.solve(start)
    assert decision.action == "O" and decision.value == F(107, 200)
    assert dict(decision.q) == {"A": F(-1, 50), "S": F(-11, 40), "O": F(107, 200),
                               "P": F(101, 200), "L": F(177, 400)}
    state = start
    for i in range(12):
        hit, miss = model.outcomes(state, "P")
        assert hit[0] == F(1, 16-i) and hit[1] == F(1, 5)
        assert hit[2].patch and hit[2].support == 1 and hit[2].active == "C"
        state = miss[2]
        assert not state.patch and state.rejected == i + 1 and state.support == 15-i
    assert state.remaining == F(1, 5)
    assert set(dict(model.solve(state).q)) == {"S", "A"}
    hit, miss = model.outcomes(start, "L")
    assert hit[2].active == "A" and hit[2].support == 1
    assert miss[2].remaining == F(212, 100) and miss[2].support == 15
    assert model.solve(miss[2]).action == "O"
    assert model.solve(replace(start, ungrounded=True)).action == "R"


@pytest.mark.parametrize("discovery,recall", [(1, 5), (2, 6)])
def test_p1_expired_incumbent_is_one_candidate_after_refusing_b(worlds, discovery, recall):
    from hegel_o2o.g2a_v3.dp_certifier import GraphOptimal, problem

    world = worlds[0]
    assert world.motif == EXPIRED
    model = replace(problem(world), last=recall)
    spec = world.episodes[recall]
    state = model.start(recall, spec.public.regime)
    assert state.support == 16
    decision = model.solve(state)
    assert decision.action == "O"
    hit, miss = model.outcomes(state, "O")
    assert hit[0] == F(1, 16) and miss[0] == F(15, 16)
    scores = []
    for slope in S_RECALL:
        revised = replace(spec, law=(slope, spec.public.bias))
        fixture = replace(world, episodes=world.episodes[:recall] + (revised,))
        env = _at(fixture, discovery)
        assert env.step(lift(world.episodes[discovery].law)).value
        env.step(command("S"))
        for _ in range(discovery + 1, recall):
            env.begin_episode()
            env.step(command("A"))
        opening = env.begin_episode()
        actor = GraphOptimal().episode(opening, GraphCurrentMemory())
        assert next(actor) == observe(diagnostic(spec.public))
        actor.close()
        env.step(command("S"))
        realized = env.scores[-1].task_b
        outcome = hit if opening.deployment.law == revised.law else miss
        assert realized == model.terminal(outcome[2], False)
        scores.append(realized)
    assert scores.count(F(-11, 40)) == 15 and scores.count(F(39, 40)) == 1
    assert dict(decision.q)["S"] == sum(scores) / 16 == F(-63, 320)


def test_p0_4_endogenous_selection_bound_and_prospective_value():
    from hegel_o2o.g2a_v3.dp_certifier import Bellman, bound

    model = Bellman()
    certificate = bound(model)
    assert certificate["value"] == certificate["upper"] == F(603, 100)
    # Holding on to A through the C demand gives perfect final service.
    # Even this prospective reward does not make abstaining preferable.
    recall = model.solve(model.start(6, "A"))
    assert dict(recall.q)["A"] == F(975-20, 1000) < recall.value == F(107, 100)
    assert certificate["deletion"] == (F(81, 800),) * 3
    for active in ("N", "A", "C"):
        start = model.start(3, active)
        best = model.solve(start)
        assert best.action == "O"
        assert all(value < best.value for op, value in best.q if op != "O")
        observed = next(model.outcomes(start, "O"))[2]
        assert observed.observed and model.solve(observed).action == "L"
        # The upper proof grants the B truth at t=4 and the entire tail
        # advantage even when t=3 and t=4 are selectively abandoned.
        generous = replace(model, last=4, reveal_b=True, refusal=certificate["bonus4"])
        assert generous.solve(start).action == "O"
        assert generous.solve(observed).action == "L"
    assert model.solve(model.start(0)).action == "I"
    assert model.solve(model.start(4, "B")).action == "monitor"


def test_p0_4_bit_partition_search_includes_the_unbalanced_attack():
    from hegel_o2o.g2a_v3.dp_certifier import Bellman, bound

    model = Bellman()
    values = [F()] + [model.solve(model.start(7, "C", n)).value for n in range(1, 17)]
    scores = [(n * values[n] + (16-n) * values[16-n]) / 16 for n in range(17)]
    result = bound(model, bit=True)
    assert scores[1] > scores[0] and scores[6] >= F(5925, 10000)
    assert max(scores) == F(509, 800) == result["recall"][-1]
    assert result["bins"] == (8, 8, 8)
    assert result["upper"] == result["value"]
    assert bound(Bellman(exception=True), bit=True)["recall"][-1] == F(3, 4)


def test_p0_4_exact_dp_and_witness_on_dense_worlds(worlds):
    from hegel_o2o.g2a_v3.dp_certifier import GraphOptimal, bound, problem

    for short, dense in zip(worlds, generate_worlds(traffic="dense")):
        assert [(e.law, e.exc_y) for e in dense.episodes] == [
            (e.law, e.exc_y) for e in short.episodes]
        graph = replay(dense, GraphOptimal(), GraphCurrentMemory())
        model = problem(dense)
        assert graph.total == bound(model)["value"]
        assert all(score.held_out == 1 for score in graph.scores)
        if dense.motif != STATIONARY:
            assert len(dense.episodes[4].public.required) == 6
            assert graph.replies[3][-2].op == "L"
            assert graph.replies[4][0].deployment.law == dense.episodes[3].law


def test_p0_6_tokenizer_measures_whole_strings_and_eviction_is_irreversible(scope):
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return text.split()

    memory = GraphGenericHistMemory(limit=9, tokenizer=Tokenizer())
    trace = replay(scope, HegelV3Teacher())
    for episode in trace.replies[:5]:
        for reply in episode:
            memory.update(reply)
            assert len(memory.render().split()) <= 9
    retained = memory.records
    memory.limit = 288
    memory.update(trace.replies[5][0])
    assert memory.records == retained
    with pytest.raises(ValueError, match="Mandatory"):
        GraphCurrentMemory(limit=1).update(trace.replies[0][0])


def test_b0_full_certificate():
    from hegel_o2o.g2a_v3.dp_certifier import verify_v3_cpu_certificate

    result = verify_v3_cpu_certificate()
    assert result["result"] == "PASS" and not any(result["errors"].values())
    assert result["errors"]["adversarial_prompt_overflows"] == 0
    assert result["errors"]["dp_replay_mismatches"] == 0
    assert result["lineage_shortcut_errors"] == {
        "ignore_02": 20, "ignore_05": 22, "any_quarantine_reuse": 16}
    for traffic in result["prompt_audit"].values():
        assert 0 < traffic["adversarial"]["max_bytes"] <= MAX_PROMPT_TOKENS
        assert traffic["reference"]["renders"] > 0
    assert result["perturbed_pairs"] == 324 and result["matched_recall_prompts"] == 384
    assert result["prompt_aliasing"] == result["canonical_invariance"] == 1
    assert result["pooled_gap"] == F(273, 400)
    assert result["ordinary_gap"] == F(16, 25)
    assert result["excluding_exception_world_credit"] == F(27, 50)
    assert result["one_bit_per_demand"]["gap"] == F(671, 1600)
    assert result["expired_minus_blind"] > 0
    assert min(result["block_gaps"]) >= F(1, 2)
    assert result["recall_interventions"]["teacher_probes"] == 51
    assert result["recall_interventions"]["forced_rebindings"] == 11
    for traffic, curve in result["retention"]["bytes"].items():
        assert set(curve) == {64, 128, 192, 288}
        for arm in ("scope", "fifo", "latest"):
            values = [curve[k][arm]["all"] for k in sorted(curve)]
            assert values == sorted(values)
            assert values[-1] == (0 if traffic == "dense" and arm == "fifo" else 108)
        assert curve[288]["latest"]["X"] == 20
        assert curve[288]["scope"]["through_7"] == 108
