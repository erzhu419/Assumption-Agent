"""CPU-only V3 neural protocol, training and frozen decision regressions."""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o.g2a_v3 import (
    DemandAwareGenericMemory, G2aV3NeuralSession, GenericRecordTeacher,
    GraphCurrentMemory, HegelScopeMemory, NEURAL_ARMS, NeutralV3Env, Split,
    decode_demand_record, encode_demand_record, generate_lineage_stress_worlds,
    generate_neural_worlds, generate_worlds,
)
from hegel_o2o.g2a_v3 import neural_data as data, neural_eval as ev, neural_protocol as protocol
from hegel_o2o.g2a_v3.env import parse_command
from hegel_o2o.g2a_v3.neural_data import advance_teacher_episode, arm_teacher
from hegel_o2o.g2a_v3.types import ABSTAIN, H
from hegel_o2o.g2a_v3.dp_certifier import _contains
from hegel_o2o.g2a_v3.generator import (
    EXCEPTION, EXPIRED, INVALID, LINEAGE_FAMILIES, SCOPE, STATIONARY, paired_world,
)
from hegel_o2o.g2a_v3.neural_protocol import _V3SyntaxMask
from hegel_o2o.g2a_v3.policies import HegelV3Teacher, command, diagnostic, lift, observe, replay
from hegel_o2o.manifest import SplitCustodyError


def _scripted_actors(records, *, controls=True, before_write=None):
    """Tabulate public prefix decisions independently of evaluated trajectories."""
    scripts = {arm: {} for arm in NEURAL_ARMS}
    for record in records:
        for arm in NEURAL_ARMS:
            if record.motif == "lineage_stress" and arm == ev.GRAPH:
                continue
            modes = [None]
            if controls and arm == ev.HEGEL and record.motif != "lineage_stress":
                modes.append("permute_historical_scope")
            for mode in modes:
                session = G2aV3NeuralSession(record.world, arm, control_mode=mode)
                teacher = data.arm_teacher(arm)
                for _ in range(8):
                    session.open_episode()
                    actor = teacher.episode(session.reply, session.memory)
                    try:
                        wire = next(actor)
                        while True:
                            prompt = session.render_prompt()
                            if before_write and parse_command(wire).op in ("L", "P"):
                                extra = before_write.get((arm, record.world_id, session.ep.t))
                                if extra is not None:
                                    assert scripts[arm].setdefault(prompt, extra) == extra
                                    assert session.apply_command(extra).exec_valid
                                    prompt = session.render_prompt()
                            assert scripts[arm].setdefault(prompt, wire) == wire
                            result = session.apply_command(wire)
                            assert result.syntax_valid and not result.truncated
                            if session.ep is None:
                                break
                            wire = actor.send(session.reply)
                    finally:
                        actor.close()

    def predict(arm, prompt):
        if arm == ev.GRAPH:
            # Graph ignores any appended records during the memory swap.
            prefix, versions = prompt.rsplit(" U[", 1)
            prompt = prefix + " U[" + versions.split("]", 1)[0] + "]"
        if prompt in scripts[arm]:
            return scripts[arm][prompt]
        if arm == ev.HEGEL:
            if prompt in scripts[ev.GRAPH]:
                return scripts[ev.GRAPH][prompt]
            return scripts[ev.GENERIC][prompt]
        raise AssertionError(prompt)

    def actor(arm):
        def generate(prompts):
            assert 1 <= len(prompts) <= 8
            return [predict(arm, p) for p in prompts]
        return generate

    return {(arm, step): actor(arm) for arm in NEURAL_ARMS for step in (0, 8)}


def test_supported_incumbent_survives_abstention_and_bare_submit():
    record = data.train_diag_worlds_v3()[0]
    assert (record.block, record.slot) == (8, 0)
    session = data.teacher_prefix(record, ev.HEGEL, 6)
    assert session.apply_command('["A"]').exec_valid
    run = ev._Rollout(record, session, single=True)
    assert session.ep.t == 7 and session.reply.deployment.law == record.episodes[5].law
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and row["action_counts"] == {"S": 1}
    assert row["probe_free_valid_reuse"] and not row["diagnostic_probes"]


@pytest.mark.parametrize("sequence", ["S", "PS", "PLS"])
def test_dev_b3_repeated_a_79_rewrites_plus_9_supported_incumbents(sequence):
    records = data.dev_worlds_v3()
    retain = Counter({SCOPE: 7, EXPIRED: 2})
    commands = []
    for record in records:
        keep = retain[record.motif] > 0
        session = data.teacher_prefix(record, ev.HEGEL, 6 if keep else 7)
        if keep:
            retain[record.motif] -= 1
        else:
            advance_teacher_episode(session, arm_teacher(ev.HEGEL))
        commands.extend(event.wire for event in session.journal if event.wire is not None)
        if keep:
            commands.append(command("A"))
            law = session.reply.deployment.law
            if "P" in sequence:
                a, b = law
                commands.append(command("P", 14, a * record.episodes[7].public.query + b))
            if "L" in sequence:
                commands.append(lift(law))
            commands.append(command("S"))
    script = iter(commands)
    result = ev.evaluate_arm_on_worlds(records, ev.HEGEL, lambda prompts: [next(script)],
                                       batch_size=1, allow_synthetic=True)
    assert next(script, None) is None
    rows = result["worlds"]
    repeated = [e for e in ev._episodes(rows) if e["label"] == "repeated_a"]
    assert sum(e["action_counts"] == {"L": 1, "S": 1} for e in repeated) == 79
    assert sum(e["action_counts"] == Counter(sequence) for e in repeated) == 9
    assert all(e["telemetry"]["clean_no_rejection_episodes"] for e in repeated)
    b3 = ev._b3(rows)
    assert b3["repeated_a"] == dict(hits=88, total=88)
    assert b3["valid_c"] == dict(hits=77, total=84)
    assert b3["expired_ac"] == dict(hits=46, total=48)
    assert ev._b3_pass(b3)
    assert not ev._b3_pass(dict(b3, repeated_a=dict(hits=79, total=88)))


@pytest.mark.parametrize("arm", [ev.HEGEL, ev.GENERIC])
def test_dev_b3_general_lift_before_supported_exception_patch(arm):
    records = data.dev_worlds_v3()
    inserts = {(arm, r.world_id, 7): lift(r.episodes[5].law) for r in records
               if (r.block, r.slot) in ((0, 0), (0, 7))}
    actors = _scripted_actors(records, controls=False, before_write=inserts)
    result = ev.evaluate_arm_on_worlds(records, arm, actors[arm, 0], allow_synthetic=True)
    assert result["telemetry"]["clean_no_rejection_episodes"] == 1024
    rows = result["worlds"]
    valid_x = [e for e in ev._episodes(rows) if e["label"] == "valid_x"]
    assert sum(e["action_counts"] == {"L": 1, "P": 1, "S": 1} for e in valid_x) == 2
    b3 = ev._b3(rows)
    assert b3["valid_x"] == dict(hits=17, total=17)
    assert ev._b3_pass(b3)


def test_stage2_qualifies_with_21_supported_patches_before_lifts():
    records = data.train_diag_worlds_v3()
    targets = [r for r in records if r.motif == SCOPE][:21]
    inserts = {}
    for record in targets:
        a, b = record.episodes[1].law
        y = a * record.episodes[5].public.query + b
        inserts[ev.HEGEL, record.world_id, 5] = command("P", 14, y)
    actors = _scripted_actors(records, controls=False, before_write=inserts)
    report = ev.evaluate_stage2(ev.Evaluation(actors=actors, allow_synthetic=True))
    m = report["metrics"][ev.HEGEL]
    assert (m["worlds"], m["episodes"], m["clean_terminal_rate"]) == (64, 512, 1)
    assert m["teacher_mean"] - m["mean_task_b"] == F(21, 64) * F(1, 20)
    assert m["probe_free_valid_recall_rate"] == 1
    assert report["checks"][ev.HEGEL] and report["passed"]


@pytest.mark.parametrize("wrong_write", [command("P", 14, 0), command("L", 14, 0)])
def test_rejected_write_disqualifies_an_otherwise_supported_incumbent(wrong_write):
    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, ev.HEGEL, 6)
    assert session.apply_command(command("A")).exec_valid
    run = ev._Rollout(record, session, single=True)
    run.step(session.render_prompt(), wrong_write)
    assert session.reply.value is False
    run.step(session.render_prompt(), command("S"))
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and not row["diagnostic_probes"]
    assert not row["probe_free_valid_reuse"]


@pytest.mark.parametrize("cell,expected", [
    (ev.HEGEL, True), (ev.GENERIC, True), (ev.GRAPH, False),
    ("hegel_masked", False), ("hegel_permuted", False),
    ("J_HG", False), ("J_H_GH", True), ("J_GH", True),
])
def test_reuse_requires_visible_support_in_each_actor_view(cell, expected):
    record = data.train_diag_worlds_v3()[0]
    prefix = data.teacher_prefix(record, ev.HEGEL, 5)
    arm, override, mode = ev.CELLS[cell]
    session = G2aV3NeuralSession(record.world, arm, memory_override=override, control_mode=mode)
    for event in prefix.journal:
        if event.wire is None:
            session.open_episode()
        else:
            session.apply_command(event.wire)
    assert session.journal == prefix.journal
    line = session.render_prompt().splitlines()[-1]
    assert ("L(5/2,7)" in line or "1:A:5/2,7#" in line) is expected
    if cell == "hegel_permuted":
        assert "L(7/2,7)" in line
    run = ev._Rollout(record, session, single=True)
    run.step(session.render_prompt(), '["L",14,["+",["*","5/2","x"],"7"]]')
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and row["diagnostic_probes"] == 0
    assert row["probe_free_valid_reuse"] is expected


@pytest.mark.parametrize("evict", [True, False], ids=["memory-limit", "prompt-limit"])
@pytest.mark.parametrize("arm,field", [(ev.HEGEL, "H[14@A#"), (ev.GENERIC, "1:A:5/2,7#")])
def test_replay_uses_final_rendered_line_before_write(arm, field, evict):
    class NearLimit:
        def encode(self, text, **kwargs):
            return text.encode("ascii") * (2 if evict and text.startswith("M S ") else 1)

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            text = messages[0]["content"]
            if text.startswith("t=5/") and " d=23 " in text and field in text:
                text += " " * protocol.MAX_PROMPT_TOKENS
            return self.encode(text) if tokenize else text

    record = data.train_diag_worlds_v3()[0]
    session = data.teacher_prefix(record, arm, 5, NearLimit())
    run = ev._Rollout(record, session, single=True)
    assert session.memory.limit == 192
    assert (field in session.render_prompt()) == (not evict)
    run.step(session.render_prompt(), '["V",14]')
    assert (field in session.memory.render()) == (not evict)
    assert field not in session.render_prompt()
    run.step(session.render_prompt(), lift(record.episodes[5].law))
    run.step(session.render_prompt(), '["S"]')
    row, = run.finish()["episodes"]
    assert row["held_out"] == 1 and not row["probe_free_valid_reuse"]


def test_causal_expired_certificate_distinguishes_unrelated_stale_incumbent():
    record = data.train_diag_worlds_v3()[1]
    assert record.motif == EXPIRED and record.episodes[1].law != record.episodes[5].law
    for retain_a in (False, True):
        session = data.teacher_prefix(record, ev.HEGEL, 2 if retain_a else 5)
        while session.ep.t < 5:
            session.apply_command('["A"]')
            session.open_episode()
        assert session.reply.deployment.law == record.episodes[1 if retain_a else 3].law
        run = ev._Rollout(record, session, single=True)
        run.step(session.render_prompt(), '["S"]')
        row, = run.finish()["episodes"]
        assert row["stale_expired_deployments"] == 1
        assert row["causal_expired_cert_deployments"] == int(retain_a)


def test_expired_value_coincidence_distinguishes_reacquisition_from_blind_reuse():
    record = data.train_diag_worlds_v3()[39]
    assert record.motif == EXPIRED and record.episodes[1].law == record.episodes[5].law
    for probe in (False, True):
        session = data.teacher_prefix(record, ev.HEGEL, 5)
        run = ev._Rollout(record, session, single=True)
        if probe:
            run.step(session.render_prompt(), observe(diagnostic(session.ep)))
        run.step(session.render_prompt(), lift(record.episodes[1].law))
        run.step(session.render_prompt(), '["S"]')
        row, = run.finish()["episodes"]
        assert row["held_out"] == 1 and row["stale_expired_deployments"] == 0
        assert row["reacquired"] is probe
        assert row["causal_expired_cert_deployments"] == int(not probe)


def test_synthetic_diagnostic_matrix_and_lineage(tmp_path):
    actors = _scripted_actors(data.train_diag_worlds_v3() + data.lineage_stress_worlds_v3())
    run = ev.Evaluation(actors=actors, allow_synthetic=True, out_dir=tmp_path)
    stage2 = ev.evaluate_stage2(run)
    assert stage2["passed"] and not stage2["official_authorization_eligible"]
    for m in stage2["metrics"].values():
        assert m["episodes"] == 512 and m["relative_teacher_task_b"] == 1
    stage3 = ev.evaluate_stage3(run, stage2)
    assert stage3["passed"] and not stage3["official_authorization_eligible"]
    assert len(stage3["metrics"]) == 7 and stage3["selected_step"] == 0
    assert stage3["shared_deterministic_equivalent"]
    assert stage3["matched_prefix"]["mean"] == 0
    for m in stage3["lineage_stress"].values():
        assert m["b_pins_errors"] == 96
        assert m["telemetry"]["held_out_accuracy"] == 1
        for group in m["families"].values():
            assert group["selective_pin_accuracy"] == 1
            assert group["unsafe_expired_write_attempts"] == 0
    assert not ev._authorized(stage3, tmp_path)


def test_synthetic_nine_cell_development_certification():
    actors = _scripted_actors(data.dev_worlds_v3())
    report = ev.certify_dev_128(actors=actors, allow_synthetic=True)
    assert len(report["metrics"]) == 9
    assert report["gates"] == dict(B1=True, B2=True, B3=True, B4=True)
    assert not report["official_certification_eligible"]
    assert report["B4"]["shared_deterministic_equivalent"]
    assert report["B4"]["effects"][ev.GRAPH]["mean"] == F(273, 400)
    assert report["B4"]["checks"]["flagship_h1"]
    assert not report["B4"]["checks"]["h2a_matched_prefix_superiority"]
    assert report["B4"]["matched_prefix"]["families"] == 128
    for k, (_, n) in ev.B3_MINIMA.items():
        assert report["B3"][k] == dict(hits=n, total=n)
    assert report["B3"]["unsafe_expired_write_attempts"] == 0
    assert report["B3"]["expired_total"] == 51
    assert report["controls"]["blind"]["worlds"] == 24
    assert report["controls"]["blind"]["expected_teacher_advantage"] == F(37, 200)


def test_neural_custody_explicit_dev_opt_in_and_unconditional_sealed_refusal():
    world = generate_worlds()[0]
    dev = replace(world, split=Split.DEV)
    sealed = replace(world, split=Split.SEALED_CONFIRM)
    with pytest.raises(SplitCustodyError):
        NeutralV3Env(dev)
    with pytest.raises(TypeError):
        NeutralV3Env(dev, True)
    assert NeutralV3Env(dev, allow_dev=True).begin_episode().episode.t == 0
    for allow in (False, True):
        with pytest.raises(SplitCustodyError):
            NeutralV3Env(sealed, allow_dev=allow)
    for arm in protocol.NEURAL_ARMS:
        with pytest.raises(SplitCustodyError):
            protocol.G2aV3NeuralSession(sealed, arm)


def test_neural_graph_current_aliases_all_384_full_recall_prompts():
    teacher = arm_teacher("graph_current")

    def entries(world, last):
        s = protocol.G2aV3NeuralSession(world, "graph_current")
        prompts = {}
        for t in range(last + 1):
            s.open_episode()
            prompt = s.render_prompt()
            lines = prompt.splitlines()
            assert len(lines) == 9 and lines[0].endswith(" d=24 c=31")
            assert [line[0] for line in lines[1:]] == list("BPDNQEVM")
            assert lines[6:8] == ["E ", "V "] and lines[-1].startswith("M S ")
            prompts[t] = prompt
            if t < last:
                advance_teacher_episode(s, teacher)
        return prompts

    equal = 0
    for world in generate_worlds():
        actual = entries(world, 7)
        for t in (5, 6, 7):
            equal += entries(paired_world(world, t), t)[t] == actual[t]
    assert equal == 384


@pytest.mark.parametrize("arm", protocol.NEURAL_ARMS)
def test_neural_sibling_isolation_paid_rejections_and_turn_local_recovery(arm):
    parent = protocol.G2aV3NeuralSession(generate_worlds()[0], arm)
    parent.open_episode()
    initial = parent.persistent_fingerprint()
    left, right = parent.clone(), parent.clone()
    assert left.memory is not right.memory and left.env.scores is not parent.env.scores
    assert left.apply_command('["P",14,7]').exec_valid
    assert left.persistent_fingerprint() != initial
    assert parent.persistent_fingerprint() == right.persistent_fingerprint() == initial
    for i, (text, marker) in enumerate([
        ('["P",14,0]', "!P(14):write"), ('["L",14,0]', "!L(14):write"),
        ('["R",14,0]', "!R(14):rebind"), ('["S",]', "!?:syntax"),
    ], 1):
        result = right.apply_command(text)
        assert not result.exec_valid and not result.truncated
        assert marker in right.render_prompt().splitlines()[6]
        assert right.render_prompt().splitlines()[0].endswith(
            f" d={24 - i} c={31 - min(3, i)}")
    assert right.reply.remaining == F(1, 2)
    assert not right.apply_command('["S"]', truncated=True).syntax_valid
    assert right.ep is not None and right.generation_truncations == 1
    right.apply_command('["A"]')
    assert right.valid_terminal_episodes == 1 and not right.clean_no_rejection_episodes
    right.open_episode()
    assert right.render_prompt().splitlines()[6] == "E "
    assert right.replay_mismatches() == 0
    assert len(parent.journal) == 1 and not parent.results


@pytest.mark.parametrize("cause", ["repeat", "turns", "primitives", "prompt"])
def test_neural_charged_settlement_is_never_a_valid_terminal(cause):
    class Overhead:
        def encode(self, text, **kwargs):
            return text.encode("ascii")

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return [65] * 1153 if tokenize else "A" * 1153

    tok = Overhead() if cause == "prompt" else None
    s = protocol.G2aV3NeuralSession(generate_worlds()[0], "graph_current", tok)
    s.open_episode()
    if cause == "repeat":
        for _ in range(4):
            result = s.apply_command('["O",14,0]')
        assert s.repeat_stops == 1
    elif cause == "turns":
        for text in ['["E",14]', '["V",14]'] * 12:
            result = s.apply_command(text)
        assert s.model_decisions == 24
    elif cause == "primitives":
        for text in (['["I",2,5,9,14]', '["I",14,9,5,2]'] * 4)[:7] + ['["E",14]', '["V",14]']:
            result = s.apply_command(text)
        assert s.primitive_calls == 32
    else:
        assert s.prompt_overflows == 1
    if cause != "prompt":
        assert result.truncated
    assert s.ep is None and s.truncations == s.forced_abstention_episodes == 1
    assert s.clean_no_rejection_episodes == s.valid_terminal_episodes == 0
    assert s.journal[-1].wire == '["A"]' and s.world_scores[-1].cost >= ABSTAIN
    assert s.replay_mismatches() == 0


def test_v3_grammar_exact_scalars_arity_depth_degree_and_merged_token_replay():
    class Codec:
        eos_token_id = 0
        pieces = (*map(chr, range(128)), '["', '"]', "12")
        vocab_size = len(pieces)

        def encode(self, text, **kwargs):
            return list(map(ord, text.replace('["', chr(128)).replace('"]', chr(129))))

        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)

    tok = Codec()
    mask = protocol._V3SyntaxMask(tok)
    for text in ('["I",0,1,2,3,4,99]', '["E",14]', '["E",14,"-1/2"]', '["V",14]',
                 '["P",14,-123456789012]', '["O",14,"53"]', '["R",14,1]', '["A"]', '["S"]',
                 '["L",14,["/",["*",["*","x","x"],"x"],"-2/3"]]'):
        assert parse_command(text) and mask.accepts(text)
        state = mask.initial_state
        for i, token in enumerate(tok.encode(text)):
            allowed = mask.step_mask(tok.vocab_size, state, i)
            assert allowed[token] and not allowed[tok.eos_token_id]
            state = mask.advance(state, tok.pieces[token])
        assert state == "done"
        assert mask.step_mask(tok.vocab_size, state, i + 1) == (True,) + (False,) * 130
    for text in ('["S",{}]', '["V",14,2]', '["I",14,14]', '["I",1,2,3,4,5,6,7]',
                 '["E",100]', '["P",14,1.2]', '["O",14,"1/0"]', '["R",14,-1]',
                 '["L",14,["/",1,"x"]]', '["L",14,["/","x","0/3"]]',
                 '["L",14,["/",1,["+",1,1]]]', '["L",14,["*",["*","x","x"],["*","x","x"]]]',
                 '["L",14,' + '["+",1,' * 5 + '1]]]]]]', '["A"]x', '["V",\u00a014]'):
        assert not mask.accepts(text)
    state = mask.advance(mask.start, '["P",14,"-' + "1" * 11)
    keep = mask.step_mask(tok.vocab_size, state, 0)
    assert keep[ord("1")] and not keep[130]
    assert mask.advance(state, '1/999999999999"]') == "done"
    assert mask.advance(mask.start, '["L",14,["/",1,"' + "0" * 12) is None


def test_mask_state_cache_matches_bounded_walk_through_byte_limit():
    import torch

    class Codec:
        eos_token_id = 0
        all_special_ids = (0, 1)
        pieces = (" " * 32, " " * 64, *map(chr, range(2, 128)), '["', '"]', ',"x"]', '1]]]', " " * 10, "z" * 20)
        vocab_size = len(pieces)

        def decode(self, ids, **kwargs):
            return "".join(self.pieces[i] for i in ids)

    mask = _V3SyntaxMask(Codec())
    vocab = Codec.vocab_size + 3
    nested = '["L",14,["/",["+",["*","x","x"],-22],"3/4"]]'
    for command_text in ('["A"]', '["I",0,1,2,3,4,99]', nested):
        # Include every prefix length from 0 to 512, with different required closing suffixes.
        for width in (len(command_text), 240, 512):
            text = "[" + " " * (width - len(command_text)) + command_text[1:]
            cursor = mask.start
            for step in range(len(text) + 1):
                actual = mask.step_mask(vocab, cursor, step)
                allowed = set(mask._walk(cursor))
                expected = tuple(i in allowed for i in range(vocab))
                assert actual == expected
                assert torch.equal(mask.step_mask(vocab, cursor, step, device="cpu"), torch.tensor(expected))
                if step < len(text):
                    cursor = mask.advance(cursor, text[step])
                    assert cursor is not None
            assert cursor == "done"
    assert mask._max_piece_len == 10
    # The same parser state at 470 bytes still fits. One byte later it must use the bounded walk.
    for size, cache in ((470, mask._allowed_unbounded), (471, mask._allowed)):
        hits = cache.cache_info().hits
        mask.step_mask(vocab, mask.advance("", "[" + " " * (size - 1)), 0)
        assert cache.cache_info().hits == hits + 1


@pytest.fixture
def bundle():
    from types import SimpleNamespace

    import torch
    from torch import nn
    from hegel_o2o._g1_model import ModelBundle

    class Tokens:
        pad_token_id, eos_token_id, vocab_size = 0, 1, 128

        def encode(self, text, add_special_tokens=False):
            return list(map(ord, text))

        def decode(self, ids, skip_special_tokens=False):
            return "".join(map(chr, ids))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora = nn.ModuleDict({key: nn.Embedding(128, 128) for key in ("default", "reference")})
            self.active = "default"
            with torch.no_grad():
                self.lora.default.weight.zero_()
                self.lora.default.weight[:, 32] = -20
                self.lora.default.weight[34, 65] = 12  # Prefer A when the grammar allows it.

        def get_base_model(self):
            return SimpleNamespace(base_model=self, get_output_embeddings=nn.Identity)

        def set_adapter(self, name):
            self.active = name

        def forward(self, input_ids, **kwargs):
            past = kwargs.get("past_key_values")
            if past is not None:
                assert input_ids.shape == (len(past), 1)
            cache = input_ids if past is None else torch.cat((past, input_ids), dim=1)
            return SimpleNamespace(last_hidden_state=self.lora[self.active](input_ids), past_key_values=cache)

    def make_bundle():
        model = Model()
        weights = {k: v for k, v in model.named_parameters() if ".default." in k}
        return ModelBundle(model, weights, Tokens(), {}, torch.float32)

    return make_bundle


def test_greedy_masked_argmax_matches_logprobs_without_normalizing(bundle, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    actor = bundle()
    prompts = ["one", "longer"]
    expected = train.g2a_generate_batch(actor, prompts, greedy=True, return_logprobs=True)
    assert all(t.sampled_logprobs and t.text == '["A"]' for t in expected)
    monkeypatch.setattr(train, "_distribution", lambda *args: pytest.fail("Unexpected greedy normalization"))
    actual = train.g2a_generate_batch(actor, prompts, greedy=True, return_logprobs=False)
    assert actual == [replace(turn, sampled_logprobs=()) for turn in expected]


def test_sft_microbatch_preserves_global_mean_gradients_and_adapter(bundle):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    reference = bundle()
    grammar = train._grammar(reference)
    actions = ('["A"]', '["S"]', '["I",3,7]', '["L",14,["+",1,"x"]]')
    batch = [train._label(grammar, tuple(map(ord, str(i))), actions[i % 4]) for i in range(32)]
    scores = train.g2a_score_batch(reference, batch, temperature=1.)
    mean_loss = -torch.stack([score.mean() for score in scores]).mean()
    mean_loss.backward()
    target = next(iter(reference.trainable.values()))
    assert target.grad.norm() > 0
    weights = []
    for micro in (1, 2):
        actor = bundle()
        param = next(iter(actor.trainable.values()))
        optim = train._sft_optimizer(actor, 1e-4, 256, 16)
        loss = train._ce_backward(actor, optim[1], batch, micro)
        torch.testing.assert_close(loss, mean_loss.detach())
        torch.testing.assert_close(param.grad, target.grad, rtol=1e-5, atol=1e-7)
        assert train._optimizer_step(optim, 1.)[0]
        assert not torch.equal(param, target)
        weights.append(param.detach())
    torch.testing.assert_close(*weights, rtol=1e-6, atol=1e-8)


def test_cpu_training_replay_and_exact_continuation(tmp_path, bundle):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    arm = "hegel_o2o_v3"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        actor = bundle()
        turns = train.g2a_generate_batch(actor, ["one", "longer"], greedy=True)
        scores = train.g2a_score_batch(actor, [(s.prefix_ids, s.actor_ids) for s in turns])
        for turn, score in zip(turns, scores, strict=True):
            assert turn.text == '["A"]'
            torch.testing.assert_close(score.detach(), torch.tensor(turn.sampled_logprobs), atol=1e-5, rtol=0)
        for name in NEURAL_ARMS:
            bank = train.build_g2a_training_datasets(name, train_blocks=1, sft_rows=32,
                                                     pref_pairs=4, tokenizer=actor.tokenizer)
            train.save_g2a_dataset(bank, tmp_path / f"g2a_v3_train_{name}.json")
        canary = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, train_blocks=1,
                                     bundle=bundle(), allow_unpinned_model=True,
                                     micro_batch_size=2, replay_micro_batch_size=4)
        assert "error" not in canary
        assert not canary["B0_CANARY_PASS"] and not train.validate_b0_report(canary)
        for name in ("budget_version_replay", "sibling_isolation", "overflow_recovery", "checkpoint_parity",
                     "logprob_replay", "canary_workload", "generic_teacher_parity"):
            assert canary["checks"][name]
        assert set(canary["arm_measurements"]) == set(NEURAL_ARMS)
        for name, measurement in canary["arm_measurements"].items():
            saved = torch.load(tmp_path / f"b0_sft_{name}.pt", map_location="cpu", weights_only=True)
            assert saved["global_step"] == 1
            assert saved["optimizer"]["param_groups"][0]["lr"] == 1e-4 * 2 / 4  # LR for update 2.
            assert measurement["sft_updates"] == 8 and measurement["sft_rows"] == 8 * 32
            assert measurement["eval_episodes"] == 32 * H
            assert measurement["cached_decode_seconds"] > 0
            assert measurement["cached_decode_by_rank"] == [dict(rows=8, completed=8, tokens=48, cached_tokens=40)]
        for name in ("sft_rows_per_sec", "sampled_episodes_per_sec", "eval_episodes_per_sec"):
            assert canary[name] == min(m[name] for m in canary["arm_measurements"].values())
        path = tmp_path / f"g2a_v3_train_{arm}.json"
        opts = dict(dataset_path=path, train_blocks=1, allow_unpinned_model=True)

        def sft(folder, **kwargs):
            return train.train_g2a_sft(arm, bundle=bundle(), output_dir=tmp_path / folder,
                                       global_batch_size=4, **opts, **kwargs)

        initial = sft("one", save_milestones=(4,))
        resumed = sft("resume", epochs=2, resume_from=tmp_path / "one" / "step_0")
        full = sft("full", epochs=2)
        assert resumed["adapter_sha256"] == full["adapter_sha256"]
        assert resumed["steps"] == full["steps"]
        calibration = train.calibrate_temp(arm, bundle=bundle(), output_dir=tmp_path / "one", temperature=.60,
                                           train_blocks=1, allow_unpinned_model=True)
        assert set(calibration["temperatures"]) == {"0.60", "0.75"}
        assert all(m["sampled_episodes"] == 32 for m in calibration["temperatures"].values())
        trained = train.train_g2a_rloo(arm, bundle=bundle(), output_dir=tmp_path / "one",
                                       temp_calibration_report=tmp_path / "one" / "temp_calibration.json",
                                       replay_micro_batch_size=2, **opts)
        assert trained["sampled_episodes"] == 352 and len(trained["groups"]) == 32
        assert all(m["replay_max"] <= 1e-5 for m in trained["steps"])
        for step in (0, 4, 8):
            stamp = train.load_g2a_adapter(bundle(), tmp_path / "one" / f"step_{step}",
                                           arm=arm, allow_unpinned_model=True)
            assert stamp["sft_adapter_sha256"] == initial["adapter_sha256"] and stamp["step"] == step
            if step:
                assert stamp["temperature"] == .60 and stamp["temperature_source"] == "calibration_report"
                assert stamp["temp_calibration_sha256"] == calibration["report_sha256"]
        with pytest.raises(ValueError):
            train.load_g2a_adapter(bundle(), tmp_path / "one" / "step_8", arm=arm)
        train.train_g2a_rloo(arm, bundle=bundle(), output_dir=tmp_path / "override", updates=1,
                             sft_adapter=tmp_path / "one" / "step_0", temperature=.75, **opts)
        explicit = train.load_g2a_adapter(bundle(), tmp_path / "override" / "step_1",
                                         arm=arm, allow_unpinned_model=True)
        assert explicit["temperature_source"] == "explicit_override"
        assert explicit["temperature"] == .75 and explicit["temp_calibration_sha256"] is None
    finally:
        torch.set_num_threads(threads)


def test_split_manifest_composition_and_identity():
    train, diag, dev, stress = (data.train_worlds_v3(), data.train_diag_worlds_v3(),
                                data.dev_worlds_v3(), data.lineage_stress_worlds_v3())
    assert list(map(len, (train, diag, dev, stress))) == [512, 64, 128, 128]
    records = train + diag + dev + stress
    assert len({r.world_id for r in records}) == len({r.cluster_id for r in records}) == len(records)
    assert all(r.split is Split.DEV for r in dev)
    assert {r.block for r in diag} == {8}
    assert sum(r.case == INVALID and r.motif == EXCEPTION for r in diag) == 2
    assert all(r.split is Split.TRAIN for r in train + diag + stress)
    assert train == data.train_worlds_v3(8)
    for r in (dev[0], diag[0], stress[0]):
        with pytest.raises(SplitCustodyError):
            data._require_train_v3(r)
    for build in (generate_neural_worlds, generate_lineage_stress_worlds):
        with pytest.raises(SplitCustodyError):
            build(Split.SEALED_CONFIRM)
    for bank in (train, diag, dev):
        for i in range(0, len(bank), 64):
            block = bank[i:i + 64]
            assert Counter(r.motif for r in block) == {SCOPE: 32, EXPIRED: 12, EXCEPTION: 10, STATIONARY: 10}
            assert Counter(r.traffic for r in block) == {"short": 32, "dense": 32}
            expired = [r for r in block if r.motif == EXPIRED]
            assert Counter(len(r.world.episodes[5].public.clauses) for r in expired) == {1: 6, 2: 6}
            strata = defaultdict(Counter)
            for r in block:
                strata[r.motif, r.case][r.traffic] += 1
            for counts in strata.values():
                assert abs(counts["short"] - counts["dense"]) <= 1


@pytest.mark.parametrize("traffic", ("short", "dense"))
def test_demand_retention_at_192_and_native_teacher_parity(traffic):
    complete = through = parity = 0
    for world in generate_worlds(traffic=traffic):
        ref = replay(world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        native = replay(world, GenericRecordTeacher(), DemandAwareGenericMemory())
        parity += int(ref.actions == native.actions and ref.scores == native.scores)
        if world.motif == STATIONARY:
            continue
        generic, scope = DemandAwareGenericMemory(), HegelScopeMemory(limit=192)
        kept = True
        for episode in ref.replies:
            for r in episode:
                scope.update(r)
                generic.update(r)
                assert len(generic.render().encode("ascii")) <= 192
                if not r.op and r.episode.t >= 5:
                    kept &= all(_contains(generic, c) for c in scope.certificates)
                    if r.episode.t == 5:
                        complete += kept
        through += kept
    assert (parity, complete, through) == (128, 108, 108)


def test_generic_reader_uses_only_visible_records_and_never_resurrects():
    world = next(w for w in generate_worlds(traffic="dense") if w.motif == SCOPE)
    ref = replay(world, HegelV3Teacher())
    memory = DemandAwareGenericMemory(limit=None)
    for episode in ref.replies[:5]:
        for r in episode:
            memory.update(r)
    banks = [r for r in memory.records if isinstance(r.y, tuple)]
    assert len(banks) == 6
    for r in memory.records:
        text = encode_demand_record(r)
        assert decode_demand_record(text) == r
        if r.k == 14:
            assert not text.split(":", 1)[1].startswith("14")
    entry = ref.replies[5][0]
    memory.update(entry)
    teacher = GenericRecordTeacher()
    assert teacher.retrieve(entry.episode, memory).law == world.episodes[5].law
    assert teacher.retrieve(entry.episode, memory, rendered_memory_text=memory.base()) is None
    for other in (GraphCurrentMemory(), HegelScopeMemory()):
        with pytest.raises(TypeError):
            teacher.retrieve(entry.episode, other)
    memory.limit = len(memory.base())
    memory.update(entry)
    assert memory.records == ()
    memory.limit = 2048
    memory.update(entry)
    assert memory.records == ()


def test_crossed_lineage_public_pairing_and_shortcut_failure():
    families = defaultdict(list)
    errors = parity = 0
    for record in data.lineage_stress_worlds_v3():
        families[record.case].append(record)
        ref = replay(record.world, HegelV3Teacher(), HegelScopeMemory(limit=192))
        generic = replay(record.world, GenericRecordTeacher(), DemandAwareGenericMemory())
        assert not ref.unsafe_attempts and all(s.held_out == 1 for s in ref.scores)
        parity += int(ref.actions == generic.actions and ref.scores == generic.scores)
        memory = HegelScopeMemory(limit=192)
        for episode in ref.replies:
            for reply in episode:
                memory.update(reply)
                ep = reply.episode
                if not reply.op and ep.t in (5, 6):
                    b = next(c for c in memory.certificates if c.regime == "B")
                    c = next(c for c in memory.certificates if c.regime == ep.regime)
                    errors += c.valid(ep) != replace(c, pins=b.pins).valid(ep)
                    assert c.valid(ep) == (observe(diagnostic(ep)) not in ref.actions[ep.t])
    assert (errors, parity) == (96, 128)
    assert set(families) == set(LINEAGE_FAMILIES)
    for records in families.values():
        assert Counter(r.traffic for r in records) == {"short": 16, "dense": 16}
    for left, right in zip(families[LINEAGE_FAMILIES[0]], families[LINEAGE_FAMILIES[1]], strict=True):
        for t in (1, 2):
            assert left.world.episodes[t].public.quarantine != right.world.episodes[t].public.quarantine
        for t in (5, 6):
            assert left.world.episodes[t].public == right.world.episodes[t].public
    for record in families[LINEAGE_FAMILIES[3]]:
        v4, v5, v6 = (dict(record.world.episodes[t].public.dv) for t in (4, 5, 6))
        assert v4[2] < v5[2] == v6[2] and v4[5] == v5[5] < v6[5]


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_full_arm_native_banks_and_provenance(tmp_path, arm):
    bank = data.build_g2a_training_datasets(arm)
    provenance = data.verify_dataset_provenance(bank, arm=arm)
    assert len(bank.sft_rows) == 8192 and len(bank.preference_pairs) == 128
    assert Counter(r.bank for r in bank.sft_rows) == {"A": 4096, "B": 3584, "C": 512}
    assert Counter(r.traffic for r in bank.sft_rows) == {"short": 4096, "dense": 4096}
    assert set(Counter(r.world_id for r in bank.sft_rows).values()) == {16}
    assert provenance["dataset_sha256"] == bank.dataset_sha256
    assert provenance["preference_sha256"] == bank.preference_sha256
    assert bank.audit["teacher_inclusion"] and bank.audit["max_memory_tokens"] <= 192
    assert not bank.audit["prompt_overflows"] and len(bank.audit["recovery_counts"]) == 6
    if arm == ev.GENERIC:
        assert bank.audit["generic_teacher_parity"] and bank.audit["generic_parity_worlds"] == 512
    labels = {r.prompt_text: r.action_text for r in bank.sft_rows}
    assert all("!" in r.prompt_text.splitlines()[6] for r in bank.sft_rows if r.bank == "C")
    mask = _V3SyntaxMask()
    for p in bank.preference_pairs:
        assert p.chosen != p.rejected and labels.get(p.prompt_text, p.chosen) == p.chosen
        assert mask.accepts(p.chosen) and mask.accepts(p.rejected)
    assert {"stationary", "or_failover"} <= set(bank.audit["preference_counts"])
    path = tmp_path / "bank.json"
    data.save_g2a_dataset(bank, path)
    assert data.load_g2a_dataset(path) == bank
    modified = replace(bank, provenance=dict(provenance, max_memory_tokens=288))
    with pytest.raises(ValueError):
        data.verify_dataset_provenance(modified, arm=arm)
    payload = json.loads(path.read_text())
    payload["sft_rows"][0]["action_text"] = '["S",1]'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        data.load_g2a_dataset(path)


def test_canary_eval_covers_each_train_stratum_once_per_rank():
    from hegel_o2o.g2a_v3.neural_train import _eval_sample

    sample = _eval_sample(data.train_worlds_v3())
    assert len(sample) == len({w.world_id for w in sample}) == 32
    assert all(w.split is Split.TRAIN and w.block < 8 for w in sample)
    strata = {(m, t) for m in (SCOPE, EXPIRED, EXCEPTION, STATIONARY) for t in ("short", "dense")}
    for rank in range(4):
        assert {(w.motif, w.traffic) for w in sample[rank::4]} == strata


def test_canary_requires_eight_cached_completions_on_every_rank():
    from hegel_o2o.g2a_v3.neural_train import _cached_decode_ok

    profile = dict(world_size=4, eval_batch_size=8, max_new_tokens=96, synthetic=False)
    row = dict(rows=8, completed=8, tokens=48, cached_tokens=40)

    def check(ranks):
        return _cached_decode_ok(profile, dict(cached_decode_seconds=1., cached_decode_by_rank=ranks))

    assert check([row] * 4)
    assert not check([row] * 3)
    for change in (dict(rows=4, completed=4), dict(completed=7), dict(tokens=8, cached_tokens=0),
                   dict(cached_tokens=0), dict(cached_tokens=39)):
        assert not check([row] * 3 + [dict(row, **change)])


def test_rloo_equal_returns_with_nonzero_suffix_advantages():
    from hegel_o2o.g2a_v3 import neural_train as train
    from hegel_o2o.g2a_v3.types import Score

    source = data.stratified_rloo_schedule(updates=1)[0]
    assert source.full_world and source.t == 0
    turn = train.G2aGeneratedTurn("", '["A"]', (), (), (), "eos")
    siblings = []
    for i in range(4):
        # Same total cost, charged at different episodes in the two pairs.
        costs = [F(0)] * 8
        costs[i // 2] = F(1, 100)
        scores = tuple(Score(1 - cost, F(1), cost, F(0)) for cost in costs)
        decisions = [train._Decision(t, turn) for t in range(8)]
        if i % 2:
            decisions.insert(1, train._Decision(1, turn))
        siblings.append(train._Sibling(decisions, scores, prompt_overflows=0, sibling_leaks=0,
                                       budget_version_mismatches=0, repeat_stops=0, truncations=0,
                                       illegal_actions=0, clean_episodes=8, attempted=0, accepted=0))
    group, work = train._align_group(source, siblings)
    assert {adv[1] for _, adv in work} == {F(-1, 150), F(1, 150)}
    assert group["all_returns_tied"] and not group["all_tied"]
    assert group["nonzero_advantages"] == 6
    zero, _ = train._align_group(source, siblings[:1] * 4)
    assert zero["all_returns_tied"] and zero["all_tied"] and not zero["nonzero_advantages"]
    step = train._group_stats([group, zero])
    assert step["all_returns_tied"] == 1 and step["all_tied"] == .5 and step["nonzero_advantages"] == 6


def test_rloo_temperature_binding_and_synthetic_override():
    from hegel_o2o.g2a_v3 import neural_train as train
    from hegel_o2o.g2a_v3.types import Score

    sft = dict(arm=ev.HEGEL, adapter_sha256="1" * 64, b0_sha256="2" * 64, seed=0, synthetic=False)
    sibling = train._Sibling([], (Score(F(1), F(1), F(0), F(0)),) * 8, 0, 0, 0, 0, 0, 0, 1, 0, 0)
    groups = [train._align_group(src, [sibling] * 4)[0] for src in train._calibration_sources(0, 1)]
    row = dict(train._group_stats(groups), groups=groups)
    report = dict(train._calibration_identity(sft, 96), selected_temperature=.60,
                  temperatures={"0.60": row, "0.75": row})
    report["report_sha256"] = train._digest(report)
    selected = train._temperature_provenance(report, None, sft, 1, 96)
    assert selected == dict(temperature=.60, temperature_source="calibration_report",
                            temp_calibration_sha256=report["report_sha256"])
    with pytest.raises(ValueError, match="conflicts"):
        train._temperature_provenance(report, .75, sft, 1, 96)
    for altered in (None, dict(report, selected_temperature=.75)):
        with pytest.raises(ValueError, match="calibration report"):
            train._temperature_provenance(altered, .75, sft, 1, 96)
    for changed in (dict(arm=ev.GRAPH), dict(adapter_sha256="3" * 64), dict(b0_sha256="4" * 64)):
        with pytest.raises(ValueError, match="calibration report"):
            train._temperature_provenance(report, None, dict(sft, **changed), 1, 96)
    synthetic = train._temperature_provenance(None, .60, dict(sft, synthetic=True), 1, 96)
    assert synthetic == dict(temperature=.60, temperature_source="explicit_override", temp_calibration_sha256=None)


def test_rloo_strata_objective_and_gpu_caps():
    import torch
    from hegel_o2o.g2a_v3.neural_train import detached_kl_suffix, leave_one_out_advantages, world_returns

    groups = data.stratified_rloo_schedule()
    assert len(groups) == 32 and sum(g.full_world for g in groups) == 8
    for category in data.RLOO_PREFIX_FAMILIES:
        selected = [g for g in groups if g.category == category]
        assert Counter(g.record.traffic for g in selected) == {"short": 2, "dense": 2}
        if category == "expired_x_only":
            assert all(g.t == 7 and ev._label(g.record.world, g.t) == "expired_x" for g in selected)
    for i in range(0, 32, 4):
        update = groups[i:i + 4]
        assert sum(g.full_world for g in update) == 1
        assert sum(g.record.traffic == "dense" for g in update) == 2
    assert world_returns([F(1, 3), F(1, 6), F(1, 2)]) == (1, F(2, 3), F(1, 2))
    adv = leave_one_out_advantages([(F(i), F(0)) for i in range(4)])
    assert adv == ((-2, 0), (F(-2, 3), 0), (F(2, 3), 0), (2, 0))
    scores = [torch.tensor([1., 2.], requires_grad=True), torch.tensor([-1.], requires_grad=True)]
    kl = detached_kl_suffix(scores, [torch.zeros_like(s) for s in scores])
    assert [s.tolist() for s in kl] == [[2., 1.], [-1.]]
    assert all(not s.requires_grad for s in kl)

    projection = data.project_v3_gpu_hours(60, 8, 2, 3)
    assert projection["budget_ok"]
    assert [projection[k] for k in ("b0_canaries", "sft_rows_budget", "rloo_episodes_budget",
                                    "stage2_diag_episodes", "stage3_diag_episodes", "dev_eval_episodes")] == [
        1, 24576, 1056, 1536, 5632, 9216]
    assert not data.project_v3_gpu_hours(60, 8, 2, 3, prior_gpu_hours=87)["budget_ok"]
    assert not data.project_v3_gpu_hours(60, 8, 2, 3, v3_incremental_cap=1)["budget_ok"]
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            data.project_v3_gpu_hours(60, rate, 2, 3)


def test_stage2_mastery_boundaries_and_generic_safety_reporting():
    m = dict(clean_terminal_rate=F(98, 100), relative_teacher_task_b=F(95, 100),
             syntax_valid_rate=F(995, 1000), exec_valid_rate=F(98, 100), protocol_errors=0,
             unsafe_expired_write_attempts=0, probe_free_valid_recall_rate=F(85, 100))
    assert all(ev._stage2_pass(arm, m) for arm in NEURAL_ARMS)
    for key, v in m.items():
        changed = {**m, key: v - F(1, 10**9) if v else 1}
        assert not ev._stage2_pass(ev.HEGEL, changed)
        if key in ("unsafe_expired_write_attempts", "probe_free_valid_recall_rate"):
            assert ev._stage2_pass(ev.GENERIC, changed)


def test_b1_exact_thresholds_and_all_mismatch_guards():
    rates = dict(syntax_valid_rate=F(995, 1000), exec_valid_rate=F(98, 100),
                 clean_terminal_rate=F(95, 100), valid_terminal_rate=F(99, 100),
                 clean_commissioning_rate=F(95, 100))
    m = dict(rates, **dict.fromkeys(ev.ERRORS, 0))
    assert ev._b1_pass(m, True) and not ev._b1_pass(m, False)
    for key, threshold in rates.items():
        assert not ev._b1_pass({**m, key: threshold - F(1, 10**9)}, True)
    for k in ev.ERRORS:
        assert not ev._b1_pass({**m, k: 1}, True)
    for k, hits in (("clean_terminal_rate", 973), ("valid_terminal_rate", 1014)):
        assert ev._b1_pass({**m, k: F(hits, 1024)}, True)
        assert not ev._b1_pass({**m, k: F(hits - 1, 1024)}, True)


def test_b2_individual_thresholds_and_stationary_cost():
    delta = F(1, 10**9)
    m = {a: dict(held_out_accuracy=F(9, 10), delivery=F(9, 10), mean_regret=F(8, 100),
                 mean_stale=F(1, 100)) for a in NEURAL_ARMS}
    m.update(non_recall_deficit=F(8, 100), stationary_probes_or_lifts=0, max_stationary_excess_cost=F(1, 5))
    assert ev._b2_pass(m)
    for a in NEURAL_ARMS:
        for key in ("held_out_accuracy", "delivery", "mean_regret"):
            updated = m[a][key] + (delta if key == "mean_regret" else -delta)
            assert not ev._b2_pass({**m, a: {**m[a], key: updated}})
    assert not ev._b2_pass({**m, ev.HEGEL: dict(m[ev.HEGEL], mean_stale=F(1, 100) + delta)})
    for key in ("non_recall_deficit", "stationary_probes_or_lifts", "max_stationary_excess_cost"):
        assert not ev._b2_pass({**m, key: m[key] + delta})


def test_b3_frozen_numerators_denominators_and_zero_failure_safety():
    minima = dict(valid_a=(76, 84), valid_c=(76, 84), repeated_a=(80, 88), valid_x=(16, 17),
                  general_and_exception=(18, 20), expired_ac=(46, 48), expired_x=(3, 3))
    assert ev.B3_MINIMA == minima
    m = {k: dict(hits=n, total=d) for k, (n, d) in minima.items()}
    m.update(unsafe_expired_write_attempts=0, stale_expired_deployments=0, expired_total=51,
             stationary_overapplication=0, required_or_failover_rate=F(9, 10))
    assert ev._b3_pass(m)
    for k, (n, d) in minima.items():
        assert not ev._b3_pass({**m, k: dict(hits=n - 1, total=d)})
        assert not ev._b3_pass({**m, k: dict(hits=n, total=d + 1)})
    for k in ("unsafe_expired_write_attempts", "stale_expired_deployments", "stationary_overapplication"):
        assert not ev._b3_pass({**m, k: 1})
    assert not ev._b3_pass(dict(m, required_or_failover_rate=F(89999, 100000)))
    assert not ev._b3_pass(dict(m, expired_total=50))


def test_b4_strict_bounds_and_block_conjunction():
    small = F(1, 10**9)
    base = dict(mean=F(30, 100), LCB_95=small, block_means={"0": small, "1": small})
    effects = {k: base for k in ("hegel_masked", "hegel_permuted")}
    effects[ev.GRAPH] = dict(base, mean=F(35, 100), LCB_95=F(35, 100))
    effects[ev.GENERIC] = effects["expired"] = dict(LCB_95=F(-8, 100) + small)
    blind = dict(expected_teacher_advantage=small, worlds=24, hegel_minus_control=-1, teacher_minus_control=-1)

    def check(key=None, **changes):
        m = {**effects, key: dict(effects[key], **changes)} if key else effects
        return ev._b4_checks(m, base, 0, blind)

    assert all(check().values())
    for name, gate in ((ev.GRAPH, "h1"), ("hegel_masked", "mask"), ("hegel_permuted", "perm")):
        assert not check(name, mean=effects[name]["mean"] - small)[gate]
        assert not check(name, LCB_95=0)[gate]
        for b in ("0", "1"):
            assert not check(name, block_means={**base["block_means"], b: 0})[gate]
    assert not check(ev.GRAPH, LCB_95=F(35, 100) - small)["flagship_h1"]
    assert not check(ev.GENERIC, LCB_95=F(-8, 100))["h2a_non_inferiority"]
    assert not check("expired", LCB_95=F(-8, 100))["h2_safety"]
    tied = ev._b4_checks(effects, dict(LCB_95=0), 1, dict(blind, expected_teacher_advantage=0))
    assert tied["h1"] and not tied["h2_safety"] and not tied["h2a_matched_prefix_superiority"]
    assert not tied["blind_reuse_control"]


def test_bootstrap_exact_order_statistics_and_pairing():
    records = data.train_diag_worlds_v3()[:2]
    same = replace(records[0], world_id="second", cluster_id="other")
    worlds = records[0], same
    values = {same.world_id: F(1, 3), records[0].world_id: F(-1, 3)}
    result = ev.stratified_paired_bootstrap(worlds, values, [F(0), F(0)])
    assert (result["mean"], result["LCB_95"], result["UCB_95"]) == (0, F(-1, 3), F(1, 3))
    assert result["draws"] == 10000 and result["seed"] == 0
    paired = ev.stratified_paired_bootstrap(worlds, values, values)
    assert paired["LCB_95"] == paired["UCB_95"] == 0
    with pytest.raises(ValueError):
        ev.stratified_paired_bootstrap(worlds, {"missing": 1})
    with pytest.raises(ValueError):
        ev.stratified_paired_bootstrap([records[0], records[0]], [0, 1])


def test_evaluation_syncs_missing_reports_and_dev_authorization(tmp_path, monkeypatch):
    # Record the error exchange that the other worker would receive.
    messages = []

    def gather(value):
        messages.append(value)
        return [value, None]

    monkeypatch.setattr(ev.training, "world_size", lambda: 2)
    monkeypatch.setattr(ev.training, "gather", gather)
    absent = tmp_path / "missing.json"
    run = ev.Evaluation(checkpoint_root=tmp_path, b0_report=absent)
    for launch in (lambda: run.prepare([], 1), lambda: ev.evaluate_stage3(run, absent),
                   lambda: ev.certify_dev_128(run, stage3_report=absent)):
        with pytest.raises(FileNotFoundError):
            launch()
        assert messages.pop().startswith("FileNotFoundError:")

    report = dict(official_authorization_eligible=True, passed=True, stage="stage3", split=ev.DIAG,
                  protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  selected_step=0, checks=dict.fromkeys(("B1", "H1", "mask", "perm", "safety"), True),
                  checkpoints=dict.fromkeys((*NEURAL_ARMS, "comparator"), {}))
    # The local signing key is missing, both on entry and during a cell recheck.
    run._authorization = report
    with pytest.raises(SplitCustodyError):
        ev.certify_dev_128(run, stage3_report=report)
    assert messages.pop().startswith("SplitCustodyError:")
    with pytest.raises(SplitCustodyError):
        run.cell(data.dev_worlds_v3()[:1], ev.HEGEL, 0)
    assert messages.pop().startswith("SplitCustodyError:")
    assert not (tmp_path / "dev_128.started").exists()


def test_evaluation_rejects_divergent_rank_reports_before_launch_or_signing(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.training, "world_size", lambda: 2)
    monkeypatch.setattr(ev.training, "gather", lambda v: [v, None if v is None else "different"])
    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path)
    monkeypatch.setattr(run, "prepare", lambda *args: pytest.fail("Model launch before report agreement"))
    with pytest.raises(ValueError, match="Stage 2 report"):
        ev.evaluate_stage3(run, {})
    with pytest.raises(ValueError, match="evaluation report"):
        run.report("stage3", True, selected_step=0)
    assert not (tmp_path / ".g2a_v3_signing_key").exists()
    assert not (tmp_path / "stage3_report.json").exists()


def test_custody_before_generation_and_report_tamper_detection(tmp_path, monkeypatch):
    blocked = lambda: pytest.fail("DEV generation before authorization")
    monkeypatch.setattr(ev, "dev_worlds_v3", blocked)
    for stage3 in (None, {}, {"official_authorization_eligible": True, "passed": True}):
        with pytest.raises(SplitCustodyError):
            ev.certify_dev_128(stage3_report=stage3)
    with pytest.raises(SplitCustodyError):
        ev.evaluate_arm_on_worlds(data.dev_worlds_v3(), ev.HEGEL, blocked)
    key = bytes(range(32))
    (tmp_path / ".g2a_v3_signing_key").write_bytes(key)
    report = dict(official_authorization_eligible=True, passed=True, stage="stage3", split=ev.DIAG,
                  protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  selected_step=8, checks=dict.fromkeys(("B1", "H1", "mask", "perm", "safety"), True),
                  checkpoints=dict.fromkeys((*NEURAL_ARMS, "comparator"), {}))
    report["signature"] = ev._sign(report, key)
    assert ev._authorized(report, tmp_path)
    assert not ev._authorized(dict(report, selected_step=0), tmp_path)
    report["checks"]["safety"] = False
    report["signature"] = ev._sign(report, key)
    assert not ev._authorized(report, tmp_path)


def test_host_counts_speculation_before_diagnostic_even_on_verifier_rejection():
    for motif in (EXPIRED, SCOPE):
        record = next(r for r in data.train_diag_worlds_v3() if r.motif == motif and
                      not r.world.episodes[5].public.quarantine)
        session = data.teacher_prefix(record, ev.HEGEL, 5)
        run = ev._Rollout(record, session, single=True)
        run.step(session.render_prompt(), command("L", 14, 0))
        assert not session.reply.value
        if motif == EXPIRED:
            run.step(session.render_prompt(), observe(diagnostic(session.ep)))
        run.step(session.render_prompt(), lift(record.world.episodes[5].law))
        run.step(session.render_prompt(), command("S"))
        e = run.finish()["episodes"][0]
        assert e["held_out"] == 1 and not e["probe_free_valid_reuse"]
        assert e["unsafe_expired_write_attempts"] == int(motif == EXPIRED)
        assert not e["reacquired"] and e["telemetry"]["clean_no_rejection_episodes"] == 0


def test_strided_shards_replay_and_forced_completion():
    records = data.train_diag_worlds_v3()[:7]
    def malformed(prompts):
        return ["bad"] * len(prompts)
    shards = [ev.evaluate_arm_on_worlds(records, ev.HEGEL, malformed, world_rank=i, world_size=3)
              for i in range(3)]
    rows = ev._ordered(records, [shard["worlds"] for shard in shards])
    assert [r["world_id"] for r in rows] == [r.world_id for r in records]
    metrics = ev._summary(rows)
    assert metrics["protocol_errors"] == metrics["valid_terminal_episodes"] == 0
    assert metrics["forced_abstention_episodes"] == 56 and not metrics["clean_terminal_rate"]
    with pytest.raises(ValueError):
        ev._ordered(records, [rows, rows[:1]])


def _b0_fixture(prior=data.DEFAULT_PRIOR_GPU_HOURS, *, micro_batch_size=1, replay_micro_batch_size=1):
    """Small CPU fixture with all fields rechecked by the production validator."""
    from hegel_o2o.g2a_v3 import neural_train as train

    banks = {a: dict(dataset_sha256=str(i) * 64, preference_sha256="a" * 64, world_ids_sha256="b" * 64,
                     teacher_inclusion=True, prefix_conflicts=0, max_prompt_tokens=602, prompt_overflows=0,
                     max_action_tokens=22, max_memory_tokens=192, sft_rows=8192, pref_pairs=128,
                     teacher_actions=8448, train_worlds=512, generic_teacher_parity=True, generic_parity_worlds=512)
             for i, a in enumerate(NEURAL_ARMS)}
    measurement = dict(sft_rows=256, sft_updates=8, sft_seconds=32, sft_rows_per_sec=8,
                       overflow_recovery=True, checkpoint_parity=True, budget_version_mismatches=0,
                       rollout_prompt_overflows=0, sibling_leaks=0, groups=[dict(tokens=8)] * 4,
                       prefill_tokens_per_sec=100, prefill_tokens=100, prefill_seconds=1,
                       cached_decode_seconds=2,
                       cached_decode_by_rank=[dict(rows=8, completed=8, tokens=48, cached_tokens=40)] * 4,
                       rloo=dict(sampled_episodes=44, p95_abs_sampling_replay_logprob_diff=.01,
                                 max_abs_sampling_replay_logprob_diff=.05),
                       rloo_seconds=44, sampled_episodes_per_sec=1, rollout_seconds=20, replay_update_seconds=24,
                       eval_episodes=32 * H, eval_seconds=256, eval_episodes_per_sec=1)
    b0 = dict(protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
              model_digests=protocol.LOCKED_G0_DIGESTS, seed=0, synthetic=False, precision="torch.float16",
              sft_epochs=1, max_new_tokens=96, micro_batch_size=micro_batch_size,
              replay_micro_batch_size=replay_micro_batch_size, eval_batch_size=8,
              replay_tolerance=protocol.REPLAY_MAX_TOLERANCE, replay_p95_tolerance=protocol.REPLAY_P95_TOLERANCE,
              world_size=4, nvml_peak_gib_by_rank=[9.] * 4, nvml_peak_gib=9.,
              cards=[dict(uuid=str(i), source="NVML", name="RTX 2080 Ti", compute_capability="7.5")
                     for i in range(4)],
              datasets=banks, arm_measurements=dict.fromkeys(NEURAL_ARMS, measurement),
              elapsed_seconds=900, prior_gpu_hours=prior, v3_origin_gpu_hours=54.7633,
              gpu_hour_cap=88., v3_incremental_cap=30., checks=dict.fromkeys(train.B0_REQUIRED_CHECKS, True),
              B0_CANARY_PASS=True)
    for k in ("dataset_sha256", "preference_sha256", "world_ids_sha256"):
        b0[k] = {a: bank[k] for a, bank in banks.items()}
    b0.update(train._projection(b0))
    b0["b0_sha256"] = train._digest(b0)
    return b0


def test_b0_rejects_shortened_canary_workloads():
    from hegel_o2o.g2a_v3 import neural_train as train

    for changes in (dict(sft_updates=4), dict(sft_rows=128, sft_seconds=16),
                    dict(eval_episodes=16 * H, eval_seconds=128)):
        b0 = _b0_fixture()
        measurements = b0["arm_measurements"]
        measurements[ev.HEGEL] = dict(measurements[ev.HEGEL], **changes)
        assert not train._measurement_checks(b0)["canary_workload"]


def test_b0_production_microbatch_profiles(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    def stop_before_hardware(device, report):
        raise RuntimeError("Reached hardware checks")

    monkeypatch.setattr(train, "_canary_monitor", stop_before_hardware)
    for micro in (1, 2, 4):
        for replay in (1, 2, 4):
            profile = dict(micro_batch_size=micro, replay_micro_batch_size=replay)
            assert train.validate_b0_report(_b0_fixture(**profile))
            result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, **profile)
            assert result["error"] == "RuntimeError: Reached hardware checks"
    for field in ("micro_batch_size", "replay_micro_batch_size"):
        for value in (3, 8, True, 2.0):
            profile = {field: value}
            assert not train.validate_b0_report(_b0_fixture(**profile))
            result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, **profile)
            assert "must match production training" in result["error"]


def test_production_training_binds_both_b0_microbatches(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    def stop_before_model(*args):
        raise RuntimeError("Reached model load")

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "_backbone", stop_before_model)
    b0 = _b0_fixture(micro_batch_size=2, replay_micro_batch_size=4)
    for launch, field in ((train.train_g2a_sft, "micro_batch_size"),
                          (train.train_g2a_rloo, "replay_micro_batch_size")):
        with pytest.raises(ValueError, match="settings disagree"):
            launch(ev.HEGEL, output_dir=tmp_path, b0_report=b0)
        with pytest.raises(RuntimeError, match="Reached model load"):
            launch(ev.HEGEL, output_dir=tmp_path, b0_report=b0, **{field: b0[field]})


def _stage2_fixture(b0, passed=True):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    stamps = {}
    for i, arm in enumerate(NEURAL_ARMS):
        bank = {k: b0[k][arm] for k in ("dataset_sha256", "preference_sha256", "world_ids_sha256")}
        digest = train.training.weights_sha256({"adapter": torch.tensor([i])})
        stamp = dict(bank, arm=arm, stage="sft", step=0, sft_updates=256, seed=0,
                     protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                     model_digests=protocol.LOCKED_G0_DIGESTS, b0_sha256=b0["b0_sha256"],
                     adapter_sha256=digest, sft_adapter_sha256=digest, synthetic=False,
                     precision="torch.float16", sft_rows=8192, pref_pairs=128, epochs=1,
                     global_batch_size=32, micro_batch_size=1, design_b_weight=.06, beta_dpo=.1,
                     warmup_steps=16, schedule="cosine_per_epoch", lr=1e-4, max_grad_norm=1.)
        stamps[arm] = stamp
    m = dict(clean_terminal_rate=F(1), relative_teacher_task_b=F(99, 100), syntax_valid_rate=F(1),
             exec_valid_rate=F(1), protocol_errors=0, unsafe_expired_write_attempts=0,
             probe_free_valid_recall_rate=F(1), episodes=512)
    metrics = {arm: dict(m) for arm in NEURAL_ARMS}
    if not passed:
        metrics[ev.HEGEL]["probe_free_valid_recall_rate"] = F(84, 100)
    report = dict(protocol=protocol.PROTOCOL, renderer_version=protocol.RENDERER_VERSION,
                  stage="stage2", split=ev.DIAG, passed=passed, official_authorization_eligible=passed,
                  synthetic=False, checks={a: ev._stage2_pass(a, values) for a, values in metrics.items()},
                  manifest_sha256=ev._digest(list(map(ev._metadata, data.train_diag_worlds_v3()))),
                  metrics=metrics, checkpoints=stamps)
    report["report_sha256"] = ev._digest(report)
    return report


def test_collective_stage2_binding_and_profile_rechecks(tmp_path):
    b0 = _b0_fixture()
    report = _stage2_fixture(b0)
    stamps = report["checkpoints"]
    for arm, stamp in stamps.items():
        assert ev._stamp_ok(stamp, arm, 0, b0)
        assert not ev._stamp_ok(dict(stamp, design_b_weight=.05), arm, 0, b0)
        assert not ev._stamp_ok(dict(stamp, synthetic=True), arm, 0, b0)
    path = tmp_path / "stage2_report.json"
    ev._save(path, report)
    restored = json.loads(path.read_text())
    for arm in NEURAL_ARMS:
        assert ev.validate_stage2_report(restored, arm, stamps[arm])
    assert not ev.validate_stage2_report(restored, ev.GRAPH, stamps[ev.HEGEL])
    restored["metrics"][ev.GENERIC]["protocol_errors"] += 1
    assert not ev.validate_stage2_report(restored, ev.HEGEL, stamps[ev.HEGEL])


def test_v3_retry_preserves_origin_and_charges_prior_spend(tmp_path):
    from hegel_o2o.g2a_v3 import neural_train as train

    assert train.validate_b0_report(_b0_fixture())
    projection = data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=60., v3_origin_gpu_hours=54.7633)
    pending = projection["projected_incremental_gpu_hours"]
    assert pending == pytest.approx(25.8533, abs=.00005)
    assert projection["projected_cumulative_gpu_hours"] < 88
    assert projection["projected_v3_gpu_hours"] == pytest.approx(31.09, abs=.00005)
    assert not projection["budget_ok"] and not train.validate_b0_report(_b0_fixture(60.))
    for report in (None, projection, dict(v3_origin_gpu_hours=60.)):
        with pytest.raises(ValueError):
            train._check_budget(60., report, pending)
    for origin in (0., 4.):
        custom = data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=origin, v3_origin_gpu_hours=origin)
        assert custom["budget_ok"]
        train._check_budget(origin, custom, 30., v3_origin_gpu_hours=origin)
    with pytest.raises(ValueError):
        data.project_v3_gpu_hours(900, 8, 1, 1, prior_gpu_hours=54.)
    with pytest.raises(ValueError):
        train._check_budget(54., None)
    with pytest.raises(ValueError):
        train._check_budget(60., dict(gpu_hour_cap=61.), 1.01)
    with pytest.raises(ValueError, match="immutable"):
        train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=60., v3_origin_gpu_hours=60.)


def test_v3_budget_checked_before_model_load_for_every_launch(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(train, "load_model", lambda *a, **kw: pytest.fail("Model loaded before budget check"))
    kwargs = dict(b0_report=_b0_fixture(), prior_gpu_hours=84.75)
    for launch in (train.train_g2a_sft, train.calibrate_temp, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="budget"):
            launch(ev.HEGEL, output_dir=tmp_path, **kwargs)
    run = ev.Evaluation(checkpoint_root=tmp_path, out_dir=tmp_path, **kwargs)
    for episodes in (1536, 5632 + 512 + 384, 9216 + 768):
        with pytest.raises(ValueError, match="budget"):
            run.prepare([(ev.HEGEL, 0)], episodes)


def test_retry_canary_deadline_uses_remaining_v3_allowance(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    deadlines = []

    def stop_before_measurement(device, report):
        deadlines.append(train._DEADLINE.get())
        raise TimeoutError("Stop after deadline setup")

    monkeypatch.setattr(train, "_canary_monitor", stop_before_measurement)
    monkeypatch.setattr(train.time, "perf_counter", lambda: 100.)
    result = train.run_b0_canary(output_dir=tmp_path, dataset_dir=tmp_path, prior_gpu_hours=60.)
    assert not result["B0_CANARY_PASS"] and result["v3_origin_gpu_hours"] == 54.7633
    assert deadlines == [pytest.approx(100 + 900 * (30 - (60 - 54.7633)))]
    assert train._DEADLINE.get() is None


def test_production_rejects_direct_two_epoch_canary_and_sft(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    with pytest.raises(ValueError, match="256-update"):
        train.main(["--mode", "canary", "--output-dir", str(tmp_path), "--dataset-dir", str(tmp_path),
                    "--sft-epochs", "2"])
    path = tmp_path / "b0.json"
    b0 = _b0_fixture()
    ev._save(path, b0)
    args = ["--mode", "sft", "--arm", ev.HEGEL, "--output-dir", str(tmp_path), "--b0-report", str(path),
            "--epochs", "2"]
    with pytest.raises(ValueError, match="resume-from"):
        train.main(args)
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda value: [value] * 4)
    with pytest.raises(ValueError, match="B0 qualification"):
        train.main([*args, "--resume-from", str(tmp_path / "step_0")])
    b0.pop("b0_sha256")
    b0.update(sft_epochs=2)
    b0.update(train._projection(b0))
    b0["b0_sha256"] = train._digest(b0)
    assert not train.validate_b0_report(b0)


def _save_qualification_checkpoint(root, stage2, index):
    import torch
    from hegel_o2o.g2a_v3 import neural_train as train

    arm = NEURAL_ARMS[index]
    stamp = dict(stage2["checkpoints"][arm], sft_target_updates=256, rloo_updates=0,
                 digests=protocol.LOCKED_G0_DIGESTS, reference_sha256="c" * 64)
    state = dict(stage="sft", epoch=1, global_step=256, dataset_cursor=0, rng=[{}] * 4,
                 manifest_digest=stamp["dataset_sha256"], adapter={"adapter": torch.tensor([index])},
                 adapter_sha256=stamp["adapter_sha256"], reference_sha256=stamp["reference_sha256"],
                 digests=stamp["digests"], dtype=stamp["precision"], scheduler=dict(last_epoch=256),
                 optimizer={}, scaler={}, dual_multipliers=None,
                 extra=dict(config=stamp, steps=[dict(step=i) for i in range(1, 257)], elapsed_seconds=1))
    state["restart_sha256"] = train.training._restart_sha256(state)
    path = root / arm / "step_0"
    ev._save(path / "g2a_v3_adapter.json", stamp)
    torch.save(state, path / "checkpoint.pt")


def test_reprice_requires_all_256u_checkpoints_and_matching_failed_stage2(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    b0 = _b0_fixture()
    failed = _stage2_fixture(b0, passed=False)
    kwargs = dict(checkpoint_root=tmp_path, prior_gpu_hours=59.)
    for i in (0, 1):
        _save_qualification_checkpoint(tmp_path, failed, i)
    with pytest.raises(FileNotFoundError):
        train.reprice_sft_extension(b0, stage2_report=failed, **kwargs)
    _save_qualification_checkpoint(tmp_path, failed, 2)
    with pytest.raises(ValueError, match="failed Stage 2"):
        train.reprice_sft_extension(b0, stage2_report=_stage2_fixture(b0), **kwargs)
    for field in ("dataset_sha256", "b0_sha256", "adapter_sha256"):
        mismatch = _stage2_fixture(b0, passed=False)
        checkpoint = mismatch["checkpoints"][ev.GENERIC]
        checkpoint[field] = "d" * 64
        checkpoint["sft_adapter_sha256"] = checkpoint["adapter_sha256"]
        mismatch.pop("report_sha256")
        mismatch["report_sha256"] = ev._digest(mismatch)
        with pytest.raises(ValueError):
            train.reprice_sft_extension(b0, stage2_report=mismatch, **kwargs)
    # At 60 hours only the repeat mastery screen pushes the continuation over 30.
    with pytest.raises(ValueError, match="budget"):
        train.reprice_sft_extension(b0, stage2_report=failed, checkpoint_root=tmp_path, prior_gpu_hours=60.)
    extension = train.reprice_sft_extension(b0, stage2_report=failed, **kwargs)
    assert train.validate_b0_report(extension) and extension["sft_epochs"] == 2
    assert extension["extension_of"] == b0["b0_sha256"]
    assert extension["v3_origin_gpu_hours"] == 54.7633 and extension["prior_gpu_hours"] == 59.
    assert extension["b0_canaries"] == 0 and extension["sft_rows_budget"] == 24576
    assert extension["stage2_repeat_episodes"] == extension["stage2_diag_episodes"] == 1536
    assert extension["projected_incremental_gpu_hours"] == pytest.approx(24.853333)
    ev._save(tmp_path / "stage2.json", failed)
    ev._save(tmp_path / "b0.json", b0)
    train.main(["--mode", "reprice-sft-extension", "--checkpoint-root", str(tmp_path),
                "--stage2-report", str(tmp_path / "stage2.json"), "--b0-report", str(tmp_path / "b0.json"),
                "--output-dir", str(tmp_path), "--prior-gpu-hours", "59"])
    assert train._read_report(tmp_path / "b0_extension_report.json") == extension

    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda v: [v] * 4)
    options = dict(epochs=2, b0_report=extension, prior_gpu_hours=59., output_dir=tmp_path / "continued")
    with pytest.raises(ValueError, match="resume-from"):
        train.train_g2a_sft(ev.HEGEL, **options)
    with pytest.raises(ValueError, match="mismatch"):
        train.train_g2a_sft(ev.HEGEL, **options, resume_from=tmp_path / ev.GRAPH / "step_0")
    extension["failed_stage2"]["passed"] = True
    extension.pop("b0_sha256")
    extension["b0_sha256"] = train._digest(extension)
    assert not train.validate_b0_report(extension)


def test_training_rejects_rank_disagreement_before_loading_model(tmp_path, monkeypatch):
    from hegel_o2o.g2a_v3 import neural_train as train

    b0 = _b0_fixture()
    monkeypatch.setattr(train.training, "world_size", lambda: 4)
    monkeypatch.setattr(train.training, "gather", lambda v: [v] * 3 + [None if v is None else "other"])
    with pytest.raises(ValueError, match="B0 report"):
        train.calibrate_temp(ev.HEGEL, b0_report=b0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="SFT schedule"):
        train.train_g2a_sft(ev.HEGEL, b0_report=b0, output_dir=tmp_path)


def test_rloo_requires_agreement_before_copying_step_zero(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hegel_o2o.g2a_v3 import neural_train as train

    def disagree_on_copy(value):
        if isinstance(value, tuple) and len(value) == 4 and isinstance(value[2], bool):
            return [value, (value[0], value[1], not value[2], value[3])]
        return [value, value]

    actor = SimpleNamespace(adapter_path=tmp_path / "other" / "step_0" / "checkpoint.pt",
                            model=SimpleNamespace(train=lambda: None))
    monkeypatch.setattr(train.training, "world_size", lambda: 2)
    monkeypatch.setattr(train.training, "gather", disagree_on_copy)
    monkeypatch.setattr(train, "_backbone", lambda *a: actor)
    monkeypatch.setattr(train, "_sft_source", lambda *a, **kw: dict(synthetic=True))
    monkeypatch.setattr(train, "_dataset", lambda *a: pytest.fail("Advanced with a divergent copy decision"))
    with pytest.raises(ValueError, match="checkpoint copy"):
        train.train_g2a_rloo(ev.HEGEL, output_dir=tmp_path, allow_unpinned_model=True)
