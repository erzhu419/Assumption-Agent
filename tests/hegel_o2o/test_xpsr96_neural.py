"""CPU-only XPSR-96 Route A regression and integration tests."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import fcntl
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegel_o2o import _g1_training as training, schema_lift
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    domain_views, memory, neural_cli as cli, neural_data as data, neural_eval as ev,
    neural_protocol as protocol, neural_train as train, teachers,
)
from hegel_o2o.cross_domain_revision.certify import PINNED_QWEN3_4B_ASSET_SHA256
from hegel_o2o.cross_domain_revision.families import generate_train_worlds, generate_xpsr96_worlds
from hegel_o2o.cross_domain_revision.neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, MAX_TEMPLATED_PROMPT_TOKENS, NEURAL_ARMS,
    PromptOverflowError, XpsrNeuralSession, encode_xpsr_action, encode_xpsr_prompt,
    parse_neural_action, permute_hegel_prompt, validate_xpsr_turn_tokens, verify_xpsr_tokenizer,
)
from hegel_o2o.cross_domain_revision.neutral_env import common_prefix
from hegel_o2o.cross_domain_revision.types import DOMAINS, H, SHOCKS
from hegel_o2o.g2a_v3.neural_protocol import LOCKED_G0_DIGESTS

DEV = generate_xpsr96_worlds()


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class _Tokenizer:
    """ASCII with a few punctuation pieces for compact JSON actions."""

    pad_token_id, eos_token_id, eot_token_id = 0, 1, 2
    pieces = ('["', '"]', '{"B":', '{"C":', '{"F":', '{"S":', ']}', '":', ',"', '},')

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        for i, piece in enumerate(self.pieces, 14):
            text = text.replace(piece, chr(i))
        return list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        text = "".join(map(chr, ids))
        for i, piece in reversed(list(enumerate(self.pieces, 14))):
            text = text.replace(chr(i), piece)
        return text

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt and len(messages) == 1 and messages[0]["role"] == "user"
        text = "<u>" + messages[0]["content"] + "<a>"
        return self.encode(text) if tokenize else text


def test_exact_template_utf8_fallback_and_limits(tmp_path):
    assert (MAX_MODEL_WINDOW, MAX_TEMPLATED_PROMPT_TOKENS, MAX_NEW_TOKENS) == (1792, 1664, 128)
    assert encode_xpsr_prompt(None, "Δ") == ("Δ", tuple("Δ".encode()))
    assert encode_xpsr_action(None, '["S"]') == (*b'["S"]', 256)
    tok = _Tokenizer()
    text, ids = encode_xpsr_prompt(tok, "p" * 1658)
    assert text == "<u>" + "p" * 1658 + "<a>" and len(ids) == 1664
    actor = encode_xpsr_action(tok, "a" * 127, stop_id=0)
    assert actor == (97,) * 127 + (0,)
    validate_xpsr_turn_tokens(ids, actor)
    for prefix, action in (((), actor), (ids, ()), (ids + (0,), actor), (ids, actor + (0,))):
        with pytest.raises(ValueError):
            validate_xpsr_turn_tokens(prefix, action)
    with pytest.raises(PromptOverflowError):
        encode_xpsr_prompt(tok, "p" * 1659)
    with pytest.raises(ValueError):
        encode_xpsr_action(tok, "a" * 128)

    class Legacy(_Tokenizer):
        eos_token_id = None

        def apply_chat_template(self, *args, **kwargs):
            raise ImportError("Old local Jinja")

        def encode(self, text, *, add_special_tokens=False):
            return super().encode(text.replace("<|im_end|>", "\x02"),
                                  add_special_tokens=add_special_tokens)

    legacy = Legacy()
    rendered = "<|im_start|>user\nprobe<|im_end|>\n<|im_start|>assistant\n"
    assert encode_xpsr_prompt(legacy, "probe") == (rendered, tuple(legacy.encode(rendered)))
    assert encode_xpsr_action(legacy, '["A"]')[-1] == 2
    assert not verify_xpsr_tokenizer(tok, tmp_path)["pinned"]
    with pytest.raises(ValueError):
        verify_xpsr_tokenizer(tok, tmp_path, require_pinned=True)


def test_local_pinned_template_entire_population_and_6o_6a(tmp_path, monkeypatch):
    directory = Path(os.environ.get("XPSR96_TOKENIZER_DIR") or
                     Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    if not directory.is_dir():
        pytest.skip("Local pinned tokenizer unavailable")
    tokenizer = protocol.load_xpsr_tokenizer(directory)
    result = verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True)
    assert result["pinned"] and result["asset_sha256"] == PINNED_QWEN3_4B_ASSET_SHA256
    assert len(result["asset_sha256"]) == 6
    assert all(result[k] == v for k, v in LOCKED_G0_DIGESTS.items())
    for marker in ("<|im_start|>", "<|im_end|>"):
        token, = tokenizer.encode(marker, add_special_tokens=False)
        assert tokenizer.added_tokens_decoder[token].special
        assert tokenizer.convert_ids_to_tokens(token) == marker
        assert tokenizer.decode([token], skip_special_tokens=True) == ""
    with pytest.raises(ValueError):
        verify_xpsr_tokenizer(tokenizer, tmp_path, require_pinned=True)
    text, prefix = encode_xpsr_prompt(tokenizer, "M S")
    assert text == "<|im_start|>user\nM S<|im_end|>\n<|im_start|>assistant\n"
    assert tuple(tokenizer.encode(text, add_special_tokens=False)) == prefix
    audit = data.preflight_xpsr_tokenizer(tokenizer)
    assert audit["passed"] and audit["prompt_overflows"] == 0
    assert audit["train_worlds"] == 384 and audit["dev_worlds"] == 96
    assert audit["bounded_max_worlds"] == 480 and audit["bounded_max_tokens"] > 0
    assert audit["max_action_tokens"] <= 128 and audit["max_total_tokens"] < 1792
    shards = [data.preflight_xpsr_tokenizer(tokenizer, shard=(rank, 4)) for rank in range(4)]
    assert all((p["train_worlds"], p["dev_worlds"], p["bounded_max_worlds"]) == (96, 24, 120)
               for p in shards)
    assert data.merge_preflight_shards(shards) == audit
    long_prompts = data.generic_stress_prompts(tokenizer, 16)
    assert min(len(encode_xpsr_prompt(tokenizer, p)[1]) for p in long_prompts) >= 750
    budget = data.route_a_teacher_budget(tokenizer)
    assert train._teacher_budget_ok(budget)
    assert budget == data.pinned_teacher_budget(16)
    assert (budget["episodes"], budget["turns"], budget["actor_tokens"]) == (4416, 9984, 231664)
    fields = ("episodes", "turns", "actor_tokens", "slowest_rank_prefill_batches",
              "slowest_rank_forward_steps")
    assert {k: tuple(cell[f] for f in fields) for k, cell in budget["by_battery"].items()} == {
        "ordinary": (2304, 4752, 97488, 100, 2234),
        "restored_t6": (288, 720, 18360, 18, 447),
        "pin_orbit": (1536, 3840, 97856, 62, 3416),
        "permuted": (288, 672, 17960, 16, 429),
    }
    assert budget["slowest_rank_forward_steps"] == 6526
    narrower = data.route_a_teacher_budget(tokenizer, eval_batch_size=7)
    assert narrower == data.pinned_teacher_budget(7)
    assert narrower["slowest_rank_prefill_batches"] == 408
    assert narrower["slowest_rank_forward_steps"] == 14035
    assert audit["max_reserved_tokens"] == max(audit["max_prompt_tokens"],
                                               audit["max_reachable_tokens"]) + 128 < 1792
    # The production loader must select the same pinned backend even if a
    # Transformers version rebuilds a different backend from the vocabulary.
    bundle = _bundle()
    bundle.digests = dict(LOCKED_G0_DIGESTS, tokenizer_sha256="0" * 64)
    monkeypatch.setattr(train, "load_model", lambda *args, **kwargs: bundle)
    loaded = train.load_xpsr_model(directory)
    assert loaded.digests == LOCKED_G0_DIGESTS and loaded.loader_digests != loaded.digests
    assert encode_xpsr_prompt(loaded.tokenizer, "M S") == (text, prefix)
    bundle.digests = dict(LOCKED_G0_DIGESTS, snapshot_sha256="0" * 64)
    with pytest.raises(ValueError, match="snapshot"):
        train.load_xpsr_model(directory)


def test_four_rank_preflight_preserves_failures_and_coverage(monkeypatch):
    train_worlds = generate_train_worlds(seed=42)[:8]
    monkeypatch.setattr(data, "_train_worlds", lambda n, seed: train_worlds)
    monkeypatch.setattr(data, "generate_xpsr96_worlds", lambda: DEV[-4:])
    tok = data._BytePairs()
    serial = data.preflight_xpsr_tokenizer(tok, seed=42)
    parts = [data.preflight_xpsr_tokenizer(tok, seed=42, shard=(i, 4)) for i in range(4)]
    assert data.merge_preflight_shards(parts) == serial
    with pytest.raises(ValueError, match="duplicate"):
        data.merge_preflight_shards([*parts[:3], parts[0]])
    parts[2]["passed"] = False
    assert not data.merge_preflight_shards(parts)["passed"]


@pytest.fixture(scope="module")
def teacher_shards():
    return [data.teacher_length_shard(data._BytePairs(), shard=(rank, 4)) for rank in range(4)]


def test_four_rank_teacher_budget_matches_serial(teacher_shards):
    for part in teacher_shards:
        assert len(part["rollouts"]) == 9
        assert all(len(paths) == (192 if name == "pin_orbit" else 24)
                   for name, paths in part["rollouts"])
    for width in (7, 8, 16):
        serial = data.route_a_teacher_budget(data._BytePairs(), width, 4)
        assert data.merge_teacher_budget_shards(teacher_shards, width, 4) == serial


@pytest.fixture(scope="module")
def banks():
    return {arm: data.build_xpsr_sft_dataset(arm) for arm in NEURAL_ARMS}


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_stratified_train_only_roundtrip(arm, banks, tmp_path):
    bank = banks[arm]
    assert len(bank["rows"]) == bank["sft_rows"] == 4096
    assert bank["arm"] == arm and bank["conflicts"] == 0 and bank["split"] == "xpsr_train"
    assert bank["seed"] == 1001 and bank["n_parents_per_domain"] == 32
    assert len({b["world_ids_sha256"] for b in banks.values()}) == 1
    assert len({b["dataset_sha256"] for b in banks.values()}) == 3
    assert set(bank["world_ids"]) == {w.world_id for w in generate_train_worlds()}
    assert set(bank["world_ids"]).isdisjoint(w.world_id for w in DEV)
    assert {r["parent_id"] for r in bank["rows"]}.isdisjoint(w.parent_id for w in DEV)
    assert sorted(bank["domain_counts"].values()) == [1365, 1365, 1366]
    assert bank["shock_counts"] == dict.fromkeys(SHOCKS, 1024)
    assert bank["max_prompt_tokens"] <= 1664 and bank["max_action_tokens"] <= 128
    assert bank["max_total_tokens"] <= 1792
    assert set(bank["verb_counts"]) == set("OWLS" if arm == "current" else "OWRLS")
    labels, legacy, active = {}, Counter(), Counter()
    for row in bank["rows"]:
        assert labels.setdefault(row["prompt_text"], row["action_text"]) == row["action_text"]
        assert json.loads(row["action_text"])[0] == row["verb"]
        pair = row["domain"], row["shock"]
        if row["scope"] == "-":
            assert row["t"] in (0, 3, 4)
            legacy[pair] += 1
        else:
            assert row["scope"] in ("T", "Q") and row["t"] in (1, 2, 5, 6, 7)
            active[pair, row["t"] < 5] += 1
    assert len(legacy) == 12 and sum(legacy.values()) == 409
    assert len(active) == 24 and set(active.values()) == {153, 154}
    path = data.dataset_path(tmp_path, arm)
    data.save_xpsr_dataset(bank, path)
    assert data.load_xpsr_dataset(path) == bank
    if arm == "hegel":
        assert data.build_xpsr_sft_dataset(arm) == bank
    damaged = json.loads(path.read_text())
    damaged["rows"][0]["action_text"] = '["A"]'
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError):
        data.load_xpsr_dataset(path)


def test_strict_wire_parsing_syntax_truncation_and_custody():
    assert parse_neural_action(' \n ["O", "T", 0] ') == ["O", "T", 0]
    for raw in ('[', '[]', '["O","T",true]', '["I","Z"]', '["A"]junk', '["W","T",[]]',
                '["L","Q",{}]', '["S"] ["S"]', '["X"]', "null"):
        assert parse_neural_action(raw) is None
    with pytest.raises(ValueError):
        XpsrNeuralSession(replace(DEV[0], split="other"), "current")
    with pytest.raises(ValueError):
        XpsrNeuralSession(DEV[0], "generic", control_mode="permute_hegel_payloads")
    session = XpsrNeuralSession(DEV[0], "hegel")
    assert session.step('["S"]', stop_reason="max_new_tokens") is None
    assert session.generation_truncations == 1
    assert session.step('["I","T"]') is None and session.consecutive_syntax_errors == 0
    for _ in range(2):
        assert session.step("bad") is None
    assert session.step("bad").abstained
    assert session.forced_abstentions == 1 and session.clean_terminals == 0
    assert session.syntax_errors == 4 and session.nonterminal_attempts == 0
    assert session.episode_counts[-1]["nonterminal_attempts"] == 5
    assert session.emitted_commands[-1]["forced"] and session.emitted_commands[-1]["wire"] is None
    assert session.force_overflow().abstained and session.prompt_overflows == 1
    assert session.valid_terminals == session.rejection_free_clean_terminals == 0
    assert session.step("bad") is None and session.step('["A"]').abstained
    assert session.valid_terminals == 1 and session.rejection_free_clean_terminals == 0


@pytest.mark.parametrize("terminal", ("S", "A"))
def test_attempt_cap_and_observation_quotas(terminal):
    session = XpsrNeuralSession(DEV[0], "generic")
    assert session.step('["S"]').delivery
    for i in range(12):
        assert not session.needs_terminal_constraint()
        session.step('["O","Q",1]' if i == 4 else '["O","T",1]')
    assert session.needs_terminal_constraint()
    assert session.exec_rejections == 10 and session.quota_denied_probes == 9
    with pytest.raises(ValueError):
        session.step('["I","T"]')
    outcome = session.step([terminal], constrained=True)
    assert outcome.abstained == (terminal == "A") and not session.needs_terminal_constraint()
    assert session.valid_terminals == session.rejection_free_clean_terminals == 1
    assert session.clean_terminals == 1 and session.attempt_cap_terminal_constraints == 1
    assert session.emitted_commands[-1]["constrained"]
    assert session.episode_counts[-1]["total_turns"] == 13
    for t in (2, 3, 4, 5):
        if t in (2, 5):
            for _ in range(2):
                session.step(json.dumps(["O", session.env.scope, 0]))
        session.step('["A"]')
    session.step('["O","Q",1]')
    assert session.quota_denied_probes == 10 and not session.emitted_commands[-1]["accepted"]


@pytest.fixture(scope="module")
def tasks():
    return data.build_pin_orbit_tasks()


def test_balanced_anchors_and_peer_shortcut(tasks, monkeypatch):
    anchors = data.select_pin_orbit_anchors(DEV)
    assert len({w.parent_id for w in anchors}) == len(anchors) == 24
    assert Counter(w.shock for w in anchors) == dict.fromkeys(SHOCKS, 6)
    assert Counter(w.domain for w in anchors) == dict.fromkeys(DOMAINS, 8)
    assert Counter((w.domain, w.shock) for w in anchors) == dict.fromkeys(product(DOMAINS, SHOCKS), 2)
    assert len(tasks) * 2 == 1536
    assert len({(t.anchor_world_id, t.t, t.flips) for t in tasks}) == 768

    class PeerShortcut(teachers.HegelPublicTeacher):
        def _plan(self, view):
            target = teachers._record(view, "T")["pins"]
            if target[view["bound"]["T"]] == view["live"][0]:
                return "keep"
            peer = teachers._record(view, "Q")["pins"]
            return "rebind" if peer[1] != view["live"][3] else "refresh"

    shortcut = PeerShortcut()
    for w in DEV:
        prompt = common_prefix(w).prompt("hegel")
        assert shortcut.act(prompt)[0] == teachers.HegelPublicTeacher().act(prompt)[0]
    routes = defaultdict(set)
    for task in tasks:
        assert task.prepared_env.t == task.t
        if task.t == 5:
            key = task.anchor_world_id, task.active_flipped, task.alternate_flipped
            routes[key].add(shortcut.act(task.prepared_env.prompt("hegel"))[0])
    assert len(routes) == 96
    assert sum(len(v) == 1 for v in routes.values()) == 48
    monkeypatch.setattr(ev, "xpsr_generate_batch", _teacher_batch)
    rows = ev.evaluate_focal_episodes_batched(shortcut, "hegel", tasks[:16])
    stats = ev.summarize_pin_orbit(rows)
    assert stats["irrelevant_pin_invariance"] == .5
    assert stats["alternate_pin_sensitivity"] == 0


def test_permutation_public_consistency_and_deranged_writes():
    actor = teachers.HegelPublicTeacher()
    for w in DEV:
        for t in (0, 1, 2, 3, 4):
            prompt = common_prefix(w, t).prompt("hegel")
            assert permute_hegel_prompt(prompt, w.spec) == (prompt, {})
        for t in (5, 6, 7):
            env = common_prefix(w, t)
            original = env.prompt("hegel")
            altered, changed = permute_hegel_prompt(original, w.spec)
            assert altered.partition("\n")[2] == original.partition("\n")[2]
            assert set(changed) == {"T", "Q"}
            records = memory.decode_prompt(altered)["certificates"]
            for old, new in zip(env.certificates, records, strict=True):
                p = changed[old.scope]
                assert p != w.spec.parameter(old.scope)
                if w.domain != "D2":
                    assert p not in w.spec.parameters
                assert (new["pins"], new["t"], new["q"]) == (list(old.pins), old.t, old.q)
                assert new["ast"] == domain_views.make_program(w.domain, p, w.spec.units)
                assert new["observation"] == domain_views.observe(w.domain, p, w.spec.units, old.q)
            first = actor.act(altered)
            assert first[0] == actor.act(original)[0]
            if first[0] == "R":
                env.step(first)
                first = actor.act(permute_hegel_prompt(env.prompt("hegel"), w.spec)[0])
            if first[0] == "W":
                ast = domain_views.wire_to_ast(first[2])
                assert domain_views.program_parameter(w.domain, ast, w.spec.units) == changed[env.scope]
                assert not env.step(first).accepted


def test_payload_copy_requires_program_identity():
    spec = DEV[0].spec
    changed = {"T": 3}
    constant = schema_lift.SchemaAST(schema_lift.Const(21), ("amount",))
    assert domain_views.program_parameter("D1", constant, spec.units) == changed["T"]
    assert not ev._copied(["W", "T", domain_views.ast_to_wire(constant)], spec, "T", changed)


def _teacher_batch(teacher, prompts, **kwargs):
    return [SimpleNamespace(text=json.dumps(teacher.act(p), separators=(",", ":")),
                            stop_reason="eos") for p in prompts]


def test_rejected_then_valid_terminals_fail_clean_competence(monkeypatch):
    class RejectOnce(teachers.HegelPublicTeacher):
        def act(self, prompt):
            view = memory.decode_prompt(prompt)
            if view["t"] == 1 and not view["events"]:
                return ["O", "Q", 1]  # Wrong scope, then resume the teacher.
            return super().act(prompt)

    monkeypatch.setattr(ev, "xpsr_generate_batch", _teacher_batch)
    rows = ev.evaluate_worlds_batched(RejectOnce(), "hegel", DEV[:24])
    rows += ev.evaluate_worlds_batched(data.arm_teacher("hegel"), "hegel", DEV[24:])
    metrics = ev.summarize_episodes(rows)
    assert metrics["exec_rejections"] == sum(r["exec_rejections"] == 1 for r in rows) == 24
    assert metrics["valid_terminals"] == metrics["episodes"] == 768
    assert metrics["valid_terminal_rate"] == 1
    assert metrics["rejection_free_clean_terminals"] == 744
    assert metrics["clean_terminal_rate"] == .96875 and metrics["exec_valid_rate"] == .984375
    controls = {arm: ev.evaluate_worlds_batched(data.arm_teacher(arm), arm, DEV)
                for arm in ("generic", "current")}
    gate = ev.evaluate_competence_gate(dict(controls, hegel=metrics))
    assert not gate["passed"]
    assert [(arm, key) for arm, checks in gate["checks"].items()
            for key, passed in checks.items() if not passed] == [("hegel", "clean_terminals")]


def test_equal_pre_recall_rewards_do_not_hide_divergent_probes(monkeypatch):
    class ProbeTwo(teachers.HegelPublicTeacher):
        def act(self, prompt):
            wire = super().act(prompt)
            if wire[0] == "O" and memory.decode_prompt(prompt)["t"] == 1:
                wire[2] = 2
            return wire

    monkeypatch.setattr(ev, "xpsr_generate_batch", _teacher_batch)
    snapshots = {}
    worlds = DEV[:4]
    ordinary = ev.evaluate_worlds_batched(ProbeTwo(), "hegel", worlds, snapshots=snapshots)
    teacher = data.arm_teacher("hegel")
    independent = ev.evaluate_worlds_batched(teacher, "hegel", worlds,
                                             control_mode="permute_hegel_payloads")
    assert ordinary[1]["transitions"][0] == ["O", "T", 2]
    assert independent[1]["transitions"][0] == ["O", "T", 1]
    mismatch = ev.compare_hegel_permutation(ordinary, independent)
    assert mismatch["pre_recall_utility_delta"] == "0"
    assert mismatch["pre_recall_histories_identical"] is mismatch["pre_recall_matched"] is False

    # The fork must retain the realized O2 certificates even when the actor now prefers O1.
    assert all(s.env_at_t5.certificates[0].q == 2 for s in snapshots.values())
    fork = ev.evaluate_permuted_batched(teacher, worlds, snapshots, ordinary, eval_batch_size=2)
    match = ev.compare_hegel_permutation(ordinary, fork)
    assert match["pre_recall_histories_identical"] is match["pre_recall_matched"] is True
    assert match["pre_recall_utility_delta"] == "0"
    tampered = deepcopy(fork)
    tampered[1]["emitted_commands"][0]["accepted"] = False
    assert ev.compare_hegel_permutation(ordinary, tampered)["pre_recall_matched"] is False
    # Equality alone cannot validate a reward that the host never issued.
    ordinary[1]["reward"] = fork[1]["reward"] = "0"
    assert ev.compare_hegel_permutation(ordinary, fork)["pre_recall_matched"] is False


def test_full_public_teacher_batteries_and_report(tasks, monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "xpsr_generate_batch", _teacher_batch)
    ordinary, restored, orbit, snapshots = {}, {}, {}, {}
    for arm in NEURAL_ARMS:
        teacher = data.arm_teacher(arm)
        ordinary[arm] = ev.evaluate_worlds_batched(teacher, arm, DEV,
                                                   snapshots=snapshots if arm == "hegel" else None)
        restored[arm] = ev.evaluate_focal_episodes_batched(teacher, arm, DEV)
        if arm != "current":
            orbit[arm] = ev.evaluate_focal_episodes_batched(teacher, arm, tasks)
    class RecallOnly(teachers.HegelPublicTeacher):
        def act(self, prompt):
            assert 5 <= memory.decode_prompt(prompt)["t"] <= 7
            return super().act(prompt)

    assert set(snapshots) == {w.world_id for w in DEV}
    permuted = ev.evaluate_permuted_batched(RecallOnly(), DEV, snapshots, ordinary["hegel"],
                                           eval_batch_size=16)
    for snapshot in snapshots.values():
        env = snapshot.env_at_t5
        assert env.t == len(env.outcomes) == 5 and len(env.certificates) == 2
        assert snapshot.pre_recall_utility == sum(o.reward for o in env.outcomes)
        assert len(snapshot.emitted_commands) == 9
        assert all(cmd["t"] < 5 and cmd["accepted"] for cmd in snapshot.emitted_commands)
    report = ev.aggregate_route_a_eval(ordinary, restored, orbit, permuted)
    assert report["evaluated_episodes"] == 4416
    assert report["competence_gate"]["passed"] and not any(report["integrity"].values())
    for arm in NEURAL_ARMS:
        summary = report["ordinary"][arm]
        assert summary["episodes"] == 768
        assert summary["utility"] == ("7" if arm == "current" else "5799/800")
        assert summary["discovery_lift_rate"] == summary["delivery_rate"] == 1
        assert summary["syntax_valid_rate"] == summary["exec_valid_rate"] == 1
        assert report["restored_t6"][arm]["episodes"] == 96
        assert all(v["deliveries"] == 32 for v in report["restored_t6"][arm]["by_domain"].values())
        if arm == "current":
            assert {"CurrentSafe", "CurrentBlind"} <= summary["reference_percentages"].keys()
            continue
        assert summary["valid_probe_free_reuse_rate"] == summary["failover_rebind_rate"] == 1
        assert summary["expired_reacquisition_rate"] == 1
        pins = report["pin_orbit"][arm]
        assert pins["episodes"] == 768 and pins["exact_route_accuracy"] == 1
        assert pins["exact_by_route"] == dict(keep=1, rebind=1, refresh=1)
        assert pins["active_pin_sensitivity"] == pins["alternate_pin_sensitivity"] == 1
        assert pins["irrelevant_q_pin_invariance"] == pins["exact_path_invariance"] == 1
        assert set(pins["by_domain"]) == set(DOMAINS)
        ci = report["paired_bootstrap"][arm + " - current"]
        assert ci["parents"] == ci["W"] == 24 and ci["draws"] == 10000
        assert F(ci["CI95_lo"]) <= F(ci["LCB_95"]) <= F(ci["mean"]) <= F(ci["CI95_hi"])
    assert report["paired_bootstrap"]["hegel - generic"]["T"] == 24
    control = report["permutation"]
    assert control["pre_recall_matched"] and control["pre_recall_utility_delta"] == "0"
    assert control["pre_recall_histories_identical"] is True and control["evaluated_episodes"] == 288
    assert F(control["recall_utility_drop"]) > F(5, 2)
    assert control["routing_verb_preservation"] == {"5": 1, "6": 1}
    assert control["deranged_payload_copy_rate"] == 240 / 288
    ev.write_route_a_report(report, tmp_path)
    assert json.loads((tmp_path / "xpsr96_route_a_eval_report.json").read_text()) == report
    assert "PASS" in (tmp_path / "xpsr96_route_a_eval_report.md").read_text()
    traces = [json.loads(line) for line in (tmp_path / "raw_traces_sample.jsonl").read_text().splitlines()]
    assert len(traces) >= 12 and all(t["prompt_text"] and t["raw_text"] for t in traces)
    assert {t["arm"] for t in traces} == set(NEURAL_ARMS)
    assert {t["domain"] for t in traces} == set(DOMAINS)
    assert {"ordinary", "pin_orbit", "permuted"} <= {t["battery"] for t in traces}
    for field in ("generation_truncations", "replay_errors", "stale_deployments", "custody_errors"):
        metrics = dict(report["ordinary"])
        metrics["hegel"] = dict(metrics["hegel"], **{field: 1})
        assert not ev.evaluate_competence_gate(metrics)["passed"]
    with pytest.raises(ValueError):
        ev.aggregate_route_a_eval(ordinary, restored, orbit, permuted[1:])


class _TinyLM(nn.Module):
    """Deterministic CPU bigram model. Verify cache alignment on each cached call."""

    def __init__(self):
        super().__init__()
        self.adapters = nn.ModuleDict({name: nn.Embedding(128, 128) for name in ("default", "reference")})
        nn.init.zeros_(self.adapters.default.weight)
        logits = torch.zeros(128, 128)
        for src, dst in ((ord(">"), 14), (14, ord("S")), (ord("S"), 15),
                         (ord("A"), 15), (15, 1)):
            logits[src, dst] = 7.
        self.register_buffer("logits", logits)
        self.widths = []
        self.cached_rows = []

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=nn.Identity)

    def forward(self, input_ids, *, use_cache, return_dict, attention_mask, position_ids,
                past_key_values=None):
        history = input_ids
        if past_key_values is not None:
            self.cached_rows.append(input_ids.size(0))
            assert input_ids.size(1) == 1
            history = torch.cat([past_key_values, input_ids], 1)
        expected = history.ne(0)
        assert torch.equal(attention_mask.bool(), expected)
        positions = (expected.cumsum(1) - 1).masked_fill(~expected, 0)
        assert torch.equal(position_ids, positions[:, -input_ids.size(1):])
        if self.training:
            assert not use_cache
            self.widths.append(input_ids.size(1))
        states = self.logits[input_ids] + self.adapters.default(input_ids)
        # Force immediate EOT on one prompt. Other rows continue through EOS.
        states[:, :, 2] += 20 * history.eq(ord("!")).cumsum(1)[:, -input_ids.size(1):].gt(0)
        return SimpleNamespace(last_hidden_state=states, past_key_values=history if use_cache else None)


def _bundle():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(128)
        model = _TinyLM()
    trainable = {name: p for name, p in model.named_parameters() if ".default." in name}
    return ModelBundle(model, trainable, _Tokenizer(), {"synthetic": True}, torch.float32)


@pytest.mark.parametrize("a_logit, winner", [(0, "S"), (7, "S"), (8, "A")])
def test_split_terminal_scores_match_combined_forward(monkeypatch, a_logit, winner):
    bundle = _bundle()
    bundle.model.logits[14, ord("A")] = a_logit  # S has logit 7, including the tie case.
    prompts = ["short", "!", "a much longer request"]
    prefixes = [encode_xpsr_prompt(bundle.tokenizer, p)[1] for p in prompts]
    choices = [encode_xpsr_action(bundle.tokenizer, w) for w in ('["S"]', '["A"]')]
    pairs = [(p, a) for p in prefixes for a in choices]
    score = train._actor_scores
    with train._inference(bundle):
        combined = score(bundle, pairs)
        totals = torch.stack([s.sum() for s in combined]).view(-1, 2)
        expected = [["S"] if s >= a else ["A"] for s, a in totals]
    assert expected == [[winner]] * len(prompts)
    calls = []

    def bounded_score(model, batch):
        assert len(batch) <= len(prompts)
        index = len(calls)
        assert batch == pairs[index::2]
        calls.append(len(batch))
        scores = score(model, batch)
        assert all(torch.equal(x, y) for x, y in zip(scores, combined[index::2], strict=True))
        return scores

    monkeypatch.setattr(train, "_actor_scores", bounded_score)
    assert train.xpsr_choose_terminal_sa_batch(bundle, prompts) == expected
    assert calls == [len(prompts), len(prompts)]


def test_cpu_sft_scoring_checkpoint_greedy_and_rollouts(banks, tmp_path):
    bundle = _bundle()
    prompts = ["abc", "!", "a much longer request"]
    turns = train.xpsr_generate_batch(bundle, prompts)
    assert bundle.model.cached_rows == [2, 2, 2]
    assert [t.text for t in turns] == ['["S"]', "", '["S"]']
    assert [t.actor_ids[-1] for t in turns] == [1, 2, 1]
    assert all(t.stop_reason == "eos" for t in turns)
    assert train.xpsr_generate_batch(bundle, ["x"], max_new_tokens=2)[0].stop_reason == "max_new_tokens"
    assert train.xpsr_choose_terminal_sa_batch(bundle, prompts[:1]) == [["S"]]
    with torch.no_grad():
        bundle.model.logits[14, ord("A")] = 8
        assert train.xpsr_choose_terminal_sa_batch(bundle, ["x", "long"]) == [["A"], ["A"]]
        bundle.model.logits[14, ord("A")] = 0
    # Check the causal target alignment and exact exclusion of prompt and pad logits.
    pairs = [(t.prefix_ids, t.actor_ids) for t in turns[::2]]
    for (prefix, actor), scores in zip(pairs, train._actor_scores(bundle, pairs), strict=True):
        sources = torch.tensor([prefix[-1], *actor[:-1]])
        expected = bundle.model.logits[sources].log_softmax(-1)[range(len(actor)), list(actor)]
        torch.testing.assert_close(scores, expected)
    bundle.model.widths.clear()
    initial = training.weights_sha256(bundle.trainable)
    bank = banks["hegel"]
    stamp = train.train_xpsr_sft("hegel", out_dir=tmp_path, dataset=bank, bundle=bundle, synthetic=True,
                                 sft_updates=2, batch_size=4, micro_batch_size=2, warmup_steps=1)
    assert stamp["adapter_sha256"] != initial and stamp["overflow_skips"] == 0
    assert len(stamp["loss_curve"]) == stamp["sft_updates"] == 2 and stamp["rows_seen"] == 8
    assert stamp["rows_per_sec"] > 0 and stamp["nvml_peak_gb"] is None
    assert stamp["dataset_sha256"] == bank["dataset_sha256"]
    sizes = [len(encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])[1])
             + len(encode_xpsr_action(bundle.tokenizer, row["action_text"])) for row in bank["rows"][:8]]
    assert bundle.model.widths == [max(sizes[i:i + 2]) for i in range(0, 8, 2)]
    path = train.adapter_path(tmp_path, "hegel")
    fresh = _bundle()
    with pytest.raises(ValueError):
        train.load_xpsr_adapter(fresh, path, arm="current")
    with pytest.raises(ValueError, match="schedule"):
        train.load_xpsr_adapter(fresh, path, arm="hegel")
    assert train.load_xpsr_adapter(fresh, path, arm="hegel", synthetic=True) == stamp
    assert json.loads(path.with_name("xpsr96_adapter.json").read_text()) == stamp
    assert training.weights_sha256(fresh.trainable) == stamp["adapter_sha256"]
    assert train.xpsr_generate_batch(fresh, prompts) == train.xpsr_generate_batch(bundle, prompts)
    assert fresh.model.training
    rows = {arm: ev.evaluate_worlds_batched(fresh, arm, DEV[:2], eval_batch_size=2) for arm in NEURAL_ARMS}
    assert all(len(batch) == 16 for batch in rows.values())
    assert all(row["clean_terminals"] == 1 and row["replay_errors"] == 0 for row in rows["hegel"])
    assert not ev.evaluate_competence_gate(rows)["passed"]
    focal = ev.evaluate_focal_episodes_batched(fresh, "generic", [common_prefix(DEV[0], 6)])
    assert len(focal) == 1 and focal[0]["t"] == 6 and focal[0]["schema_lift_hits"] == 0
    payload = torch.load(path, map_location="cpu", weights_only=True)
    next(iter(payload["weights"].values())).zero_()
    torch.save(payload, path)
    with pytest.raises(ValueError):
        train.load_xpsr_adapter(fresh, path, arm="hegel", synthetic=True)


def test_rollout_batches_terminal_constraints_and_gathers_once(monkeypatch):
    calls, gathered = [], []

    def inspect(bundle, prompts, **kwargs):
        calls.append(len(prompts))
        return [SimpleNamespace(text='["I","T"]', stop_reason="eos") for _ in prompts]

    def gather(local):
        gathered.append(len(local))
        return [local]

    monkeypatch.setattr(ev, "xpsr_generate_batch", inspect)
    monkeypatch.setattr(training, "gather", gather)
    bundle = _bundle()
    plain = ev.evaluate_focal_episodes_batched(bundle, "hegel", DEV[:4], eval_batch_size=4,
                                              use_cache=False)
    assert calls == [4] * 12 and gathered == [4]
    calls.clear()
    rows = ev.evaluate_focal_episodes_batched(bundle, "hegel", DEV[:4], eval_batch_size=4)
    assert len(calls) == 1 and gathered == [4, 4]
    assert json.dumps(rows) == json.dumps(plain)
    assert all(r["attempt_cap_terminal_constraints"] == 1 and r["valid_terminals"] == r["clean_terminals"] == 0
               and r["transitions"][-1] == ["S"] and r["total_turns"] == 13 for r in rows)


def test_world_prompt_cache_preserves_syntax_retries_and_forced_terminals(monkeypatch):
    calls = []

    def malformed(bundle, prompts, **kwargs):
        calls.extend(prompts)
        return [train.XpsrGeneratedTurn(p, "bad", (1,), (2,), "eos") for p in prompts]

    monkeypatch.setattr(ev, "xpsr_generate_batch", malformed)
    plain = ev.evaluate_worlds_batched(None, "hegel", DEV[:4], use_cache=False)
    assert len(calls) == 4 * H * 3
    calls.clear()
    cached = ev.evaluate_worlds_batched(None, "hegel", DEV[:4])
    assert len(calls) == len(set(calls)) <= 4 * H
    assert json.dumps(cached) == json.dumps(plain)
    assert all(r["syntax_errors"] == 3 and r["forced_abstentions"] == 1 for r in cached)


def test_synchronized_scaler_retries_same_actor_batch_on_cpu(monkeypatch):
    bundle = _bundle()
    batch = [((ord(">"),), (14, ord("S"), 15, 1))]
    original = training.sync_gradients
    attempts = []

    def overflow_once(model):
        original(model)
        grad = next(iter(model.trainable.values())).grad
        attempts.append(grad.detach().clone())
        if len(attempts) == 1:
            grad.fill_(float("inf"))

    monkeypatch.setattr(training, "sync_gradients", overflow_once)
    optimizer, _, schedule = training.make_optimizer(bundle, 1e-4, 2)
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1024.)
    loss, skips = train._step(bundle, (optimizer, scaler, schedule), batch, 1, 1.)
    assert loss > 0 and skips == 1 and schedule.last_epoch == 1
    assert len(attempts) == 2 and scaler.get_scale() == 512
    torch.testing.assert_close(attempts[0], 2 * attempts[1])


def _recompute_canary(report):
    report.update(train._throughputs(report))
    report.update(train._projection(report))
    report["checks"] = train._canary_checks(report)
    return report


@pytest.fixture
def canary(banks):
    # Fabricated timings exercise only the arithmetic and rejection paths.
    identities = {arm: {k: bank[k] for k in ("world_ids_sha256", "dataset_sha256")}
                  for arm, bank in banks.items()}
    report = dict(protocol=protocol.PROTOCOL, passed=True, datasets=identities, synthetic=False,
                  checkpoint_role="canary", **identities["hegel"],
                  prior_gpu_hours=0., setup_seconds=12., canary_gpu_h=.5, canary_wall_seconds=450.,
                  sft_wall_seconds=32., wall_seconds=32., eval_seconds=7.8, eval_wall_seconds=7.8,
                  prefill_wall_seconds=.75, min_new_tokens=48, canary_timed_turns=192,
                  canary_decode_tokens=192 * 48, long_prompt_batch_size=16,
                  terminal_scoring_batch_size=32, long_prompt_tokens=795,
                  teacher_budget=deepcopy(data.pinned_teacher_budget(16)),
                  gpu_count=4, gpu_uuids=[f"GPU-00000000-0000-0000-0000-{i:012d}" for i in range(4)],
                  four_gpu_profile=True,
                  nvml_peak_bytes=9_500_000_000, nvml_peak_gb=9.5, pinned_tokenizer_verified=True,
                  completed_updates=8, rows_seen=256, canary_rows=256, **protocol.PROD_SCHEDULE,
                  micro_batch_size=4, eval_batch_size=16, overflow_skips=0,
                  adapter_sha256="a"*64, reload_sha256="a"*64, greedy_parity=True, digests=LOCKED_G0_DIGESTS,
                  tokenizer=dict(LOCKED_G0_DIGESTS, pinned=True, assets_verified=True,
                                 asset_sha256=PINNED_QWEN3_4B_ASSET_SHA256),
                  preflight=dict(passed=True, train_worlds=384, dev_worlds=96, bounded_max_worlds=480,
                                 prompt_overflows=0, max_action_tokens=100, bounded_max_tokens=700,
                                 max_prompt_tokens=720, max_reachable_tokens=1477, max_reserved_tokens=1605,
                                 max_total_tokens=780, template_overhead_tokens=8))
    return _recompute_canary(report)


def test_recheck_canary_measurements_and_projections(canary):
    report = train.require_canary(canary, expected_datasets=canary["datasets"])
    assert report["rows_per_sec"] == 8 and report["mature_decode_tokens_per_sec"] == 9216 / 7.8
    extra_prefills = (9984 - 231664 / 48) * .75 / 192
    eval_seconds = 231664 / (9216 / 7.8) + extra_prefills
    assert report["mature_eval_eps_per_sec"] == pytest.approx(4416 / eval_seconds)
    sft = 1.15 * (.15 + 4 * 3 * (12 + 4096 / 8) / 3600)
    token_eval = 1.15 * (.15 + 4 * (12 + eval_seconds) / 3600)
    prefills = report["teacher_budget"]["slowest_rank_prefill_batches"]
    ragged_eval = .15 + 1.15 * (.25 * prefills + 7.8 / 144 * (6526 - prefills)) / 900
    evaluation = max(ragged_eval, token_eval)
    assert report["sft_proj_gpu_h"] == pytest.approx(sft)
    assert report["token_eval_gpu_h"] == pytest.approx(token_eval)
    assert report["ragged_eval_gpu_h"] == pytest.approx(ragged_eval)
    assert report["eval_proj_gpu_h"] == pytest.approx(evaluation)
    assert report["total_proj_gpu_h"] == pytest.approx(.5 + sft + evaluation)
    for key, value in (("overflow_skips", 1), ("greedy_parity", False), ("nvml_peak_gb", 9.4),
                       ("rows_per_sec", 8.09), ("mature_decode_tokens_per_sec", 97),
                       ("total_proj_gpu_h", .01), ("pinned_tokenizer_verified", False),
                       ("gpu_uuids", report["gpu_uuids"][:1] * 4), ("gpu_count", 3), ("lr", .0002),
                       ("wall_seconds", 123456), ("sft_wall_seconds", 123456),
                       ("eval_wall_seconds", 123456), ("eval_seconds", 123456),
                       ("canary_wall_seconds", float("inf")), ("sft_wall_seconds", float("nan")),
                       ("canary_gpu_h", .01), ("canary_decode_tokens", 768), ("canary_timed_turns", 191),
                       ("long_prompt_tokens", 381), ("terminal_scoring_batch_size", 16)):
        with pytest.raises(ValueError):
            train.require_canary(dict(report, **{key: value}))
    for digest in (None, "", "a" * 63, "A" * 64, "z" * 64, "a" * 64 + "\n"):
        with pytest.raises(ValueError):
            train.require_canary(dict(report, adapter_sha256=digest, reload_sha256=digest))
    with pytest.raises(ValueError):
        train.require_canary({k: v for k, v in report.items() if k != "gpu_uuids"})
    with pytest.raises(ValueError):
        train.require_canary(report, expected_datasets={})
    with pytest.raises(ValueError):
        train.require_canary(report, "eval", 11.5)


def test_ragged_teacher_projection_rejects_slow_forwards(canary):
    # Three 16-wide batches on each of four ranks. The mock costs are per forward.
    assert canary["prefill_wall_seconds"] == 3 * .25
    assert canary["eval_wall_seconds"] == pytest.approx(3 * (.25 + 47 * .05))
    assert train._projection(canary)["eval_proj_gpu_h"] < 2.
    assert all(train._canary_checks(canary).values())
    slow = _recompute_canary(dict(canary, prefill_wall_seconds=2.5, eval_wall_seconds=120.,
                                  eval_seconds=120.))
    assert slow["ragged_eval_gpu_h"] == pytest.approx(.15 + 1.15 * 6526 * (5 / 6) / 900)
    assert slow["token_eval_gpu_h"] < 5. < slow["eval_proj_gpu_h"] == slow["ragged_eval_gpu_h"]
    assert not slow["checks"]["eval_cap"]
    with pytest.raises(ValueError):
        train.require_canary(slow)


def test_recomputed_canary_requires_exact_workload_and_evidence(canary):
    forged = deepcopy(canary["teacher_budget"])
    for cell in [forged, *forged["by_battery"].values()]:
        cell["actor_tokens"] = cell["episodes"]
    for change in (dict(canary_timed_turns=768, canary_decode_tokens=36864),
                   dict(gpu_uuids=list("abcd")), dict(dataset_sha256="f" * 64),
                   dict(world_ids_sha256="f" * 64), dict(teacher_budget=forged)):
        altered = _recompute_canary(dict(canary, **change))
        with pytest.raises(ValueError):
            train.require_canary(altered)

    # A width that does not divide the minimum turn count requires seven full batches.
    narrow = _recompute_canary(dict(canary, eval_batch_size=7, long_prompt_batch_size=7,
                                    terminal_scoring_batch_size=14, canary_timed_turns=196,
                                    canary_decode_tokens=196 * 48, teacher_budget=data.pinned_teacher_budget(7),
                                    prefill_wall_seconds=1.75, eval_wall_seconds=18.2, eval_seconds=18.2))
    assert train.require_canary(narrow) == narrow
    for report in (canary, narrow):
        # Keep aggregate sums and forward = prefill + decode internally consistent.
        for fields in (("turns",), ("actor_tokens",), ("slowest_rank_decode_steps", "slowest_rank_forward_steps"),
                       ("slowest_rank_prefill_batches", "slowest_rank_forward_steps")):
            budget = deepcopy(report["teacher_budget"])
            for key in fields:
                budget[key] -= 1
                budget["by_battery"]["ordinary"][key] -= 1
            altered = _recompute_canary(dict(report, teacher_budget=budget))
            with pytest.raises(ValueError):
                train.require_canary(altered)


def test_decimal_nvml_byte_limit_and_real_card_profile(canary, monkeypatch):
    assert train.G0_VRAM_LIMIT == 9_500_000_000
    over = 10_000_000_000
    assert over / 2**30 < 9.5
    with pytest.raises(ValueError):
        train.require_canary(dict(canary, nvml_peak_bytes=over, nvml_peak_gb=10.))
    cards = [dict(uuid=u, source="NVML", name="RTX 2080 Ti", compute_capability="7.5")
             for u in canary["gpu_uuids"]]

    @contextmanager
    def monitor(device, report):
        report.update(card=cards[0], nvml_peak_bytes=9_500_000_000)
        yield
        report["nvml_peak_bytes"] = over

    monkeypatch.setattr(training, "monitor", monitor)
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", lambda x: cards if isinstance(x, dict) else [x] * 4)
    evidence = {}
    with pytest.raises(ValueError, match="byte ceiling"):
        with train.production_monitor(torch.device("cuda"), evidence):
            assert evidence["nvml_peak_bytes"] == 9_500_000_000
    assert evidence["nvml_peak_bytes"] == over and evidence["nvml_peak_gb"] == 10.
    cards[-1] = cards[0]
    with pytest.raises(ValueError, match="NVML"):
        with train.production_monitor(torch.device("cuda"), {}):
            pytest.fail("Duplicate physical card admitted")


def test_canary_long_generic_double_scoring_and_mature_decode(monkeypatch, teacher_shards):
    bundle = _bundle()
    # At the normal EOS the toy model must keep decoding, with every row active.
    bundle.model.logits[15, 20] = bundle.model.logits[20, 20] = 1.
    turns = train.xpsr_generate_batch(bundle, ["p", "q"], min_new_tokens=48, max_new_tokens=48)
    assert all(len(t.actor_ids) == 48 and 1 not in t.actor_ids for t in turns)
    assert bundle.model.cached_rows == [2] * 47

    bundle.tokenizer = data._BytePairs()
    generated, scored = [], []

    def generate(model, prompts, *, min_new_tokens, max_new_tokens=128):
        assert min_new_tokens == max_new_tokens and len(prompts) == 16
        generated.append((min_new_tokens, prompts))
        return [SimpleNamespace(actor_ids=range(min_new_tokens)) for _ in prompts]

    def score(model, pairs):
        scored.append(pairs)
        return [torch.zeros(1) for _ in pairs]

    def gather(value):
        if isinstance(value, dict):
            assert value == teacher_shards[0]
            return [value, *teacher_shards[1:]]
        return [value] * 4

    monkeypatch.setattr(train, "xpsr_generate_batch", generate)
    monkeypatch.setattr(train, "_actor_scores", score)
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", gather)
    monkeypatch.setattr(training, "barrier", lambda: None)
    result = train._benchmark(bundle, 16)
    assert [n for n, _ in generated] == [128, 1, 1, 1, 48, 48, 48]
    assert list(map(len, scored)) == [16, 16]
    assert sum(map(len, scored)) == result["terminal_scoring_batch_size"] == 32
    for i, prompt in enumerate(generated[0][1]):
        view = memory.decode_prompt(prompt)
        assert view["t"] == 7 and len(view["events"]) == 12
        assert Counter(f["kind"] for f in view["fact_events"]) == {"OBS": 6, "ADM": 6}
        assert scored[0][i][0] == scored[1][i][0] == encode_xpsr_prompt(bundle.tokenizer, prompt)[1]
        assert scored[0][i][1] != scored[1][i][1]
    assert all(memory.decode_prompt(p)["fact_events"] for _, prompts in generated[4:] for p in prompts)
    assert result["canary_timed_turns"] == 192 and result["canary_decode_tokens"] == 192 * 48
    assert result["eval_wall_seconds"] > 0 and result["prefill_wall_seconds"] > 0
    budget = result["teacher_budget"]
    assert budget["episodes"] == 4416 and train._teacher_budget_ok(budget)
    assert {k: v["episodes"] for k, v in budget["by_battery"].items()} == {
        "ordinary": 2304, "restored_t6": 288, "pin_orbit": 1536, "permuted": 288}


def test_production_rejects_schedule_drift_before_load(tmp_path):
    bundle = _bundle()
    path = train.adapter_path(tmp_path, "hegel")
    for key, value in (("lr", 1e-3), ("warmup_steps", 8), ("sft_updates", 8),
                       ("sft_rows", 256), ("batch_size", 16), ("precision", "bf16")):
        bad = {key: value}
        with pytest.raises(ValueError, match="schedule"):
            train.train_xpsr_sft("hegel", out_dir=tmp_path, synthetic=False, **bad)
        train.save_xpsr_adapter(bundle, path, dict(protocol.PROD_SCHEDULE, arm="hegel", **bad))
        with pytest.raises(ValueError, match="schedule"):
            train.load_xpsr_adapter(bundle, path, synthetic=False)
        with pytest.raises(SystemExit):
            cli.main(["train-sft", "--model", "m", "--out-dir", "o", "--datasets-dir", "d",
                      "--canary-report", "report", "--arm", "hegel", "--" + key.replace("_", "-"), str(value)])


def test_ledger_charges_retries_failures_and_interrupts(tmp_path, monkeypatch, canary):
    path = tmp_path / "campaign.json"
    now = [0.]
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    ledger = protocol.XpsrBudgetLedger(path)
    with ledger.stage("canary", prior_gpu_hours=3., world_size=4):
        now[0] += 450
    with pytest.raises(RuntimeError, match="interrupted"):
        with protocol.XpsrBudgetLedger(path).stage("sft", pending=2., world_size=4, prior_gpu_hours=.01):
            now[0] += 1800
            raise RuntimeError("interrupted")
    with pytest.raises(KeyboardInterrupt):
        with ledger.stage("sft", pending=2., world_size=4):
            now[0] += 1800
            raise KeyboardInterrupt
    with ledger.stage("sft", pending=2., world_size=4):
        now[0] += 1800
    saved = protocol.XpsrBudgetLedger(path).read()
    assert saved["stage_spent"] == dict(canary=.5, sft=6., eval=0.)
    assert saved["total_spent"] == 9.5 and saved["caps"] == protocol.ROUTE_A_CAPS
    assert [e["status"] for e in saved["events"]] == ["completed", "failed", "failed", "completed"]
    for stage, pending in (("sft", .01), ("eval", 2.51), ("canary", .51)):
        with pytest.raises(ValueError, match="budget"):
            with ledger.stage(stage, prior_gpu_hours=.01, pending=pending, world_size=4):
                pytest.fail("Admitted an over-budget retry")
    with pytest.raises(ValueError, match="budget"):
        report = dict(canary, ledger_id=saved["ledger_id"], eval_proj_gpu_h=2.51)
        with train.route_budget("eval", .01, ledger=ledger, report=report):
            pytest.fail("Ignored actual prior spend")
    assert ledger.read() == saved
    with pytest.raises(ValueError, match="campaign ledger"):
        with protocol.XpsrBudgetLedger(tmp_path / "empty.json").stage(
                "eval", world_size=4, ledger_id=saved["ledger_id"]):
            pytest.fail("Reset the campaign by changing output directories")


@pytest.fixture
def campaign(tmp_path, monkeypatch, banks, canary):
    """Simulate rank zero and three peers, including real adapter files and admission checks."""
    bundle = _bundle()
    bundle.tokenizer, bundle.digests, bundle.dtype = data._BytePairs(), LOCKED_G0_DIGESTS, torch.float16
    seconds = [1000.]
    clock = SimpleNamespace(perf_counter=lambda: seconds[0])
    monkeypatch.setattr(protocol, "time", clock)
    monkeypatch.setattr(train, "time", clock)
    events = []

    def gather(value):
        if isinstance(value, dict) and value.get("source") == "NVML":
            return [dict(value, uuid=u) for u in canary["gpu_uuids"]]
        if isinstance(value, dict) and "shard" in value:
            assert value["shard"] == (0, 4)
            return [dict(value, shard=(rank, 4)) for rank in range(4)]
        return [value] * 4

    @contextmanager
    def monitor(device, memory):
        memory.update(card=dict(source="NVML", name="RTX 2080 Ti", compute_capability="7.5"),
                      nvml_peak_bytes=7_000_000_000)
        yield
        memory.update(nvml_peak_bytes=9_500_000_000)

    def load(*args, **kwargs):
        seconds[0] += 12
        return bundle

    def step(*args):
        seconds[0] += 4
        return 1., 0

    def preflight(tok, *, seed, shard):
        assert tok is bundle.tokenizer and seed == banks["hegel"]["seed"]
        return dict(canary["preflight"], shard=shard, train_worlds=96, dev_worlds=24,
                    bounded_max_worlds=120)

    def generate(model, probes):
        events.append("greedy")
        return list(probes)

    def benchmark(model, width):
        assert model is bundle and width == 16
        events.append("benchmark")
        seconds[0] += 98
        return {k: canary[k] for k in (
            "teacher_budget", "canary_timed_turns", "canary_decode_tokens", "min_new_tokens",
            "eval_wall_seconds", "eval_seconds", "prefill_wall_seconds", "long_prompt_tokens",
            "long_prompt_batch_size", "terminal_scoring_batch_size")}

    monkeypatch.setattr(training, "device", lambda: torch.device("cuda"))
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", gather)
    monkeypatch.setattr(training, "monitor", monitor)
    monkeypatch.setattr(training, "barrier", lambda: None)
    monkeypatch.setattr(train, "load_xpsr_model", load)
    monkeypatch.setattr(ev, "load_xpsr_model", load)
    monkeypatch.setattr(train, "verify_xpsr_tokenizer", lambda *a, **kw: canary["tokenizer"])
    monkeypatch.setattr(train, "tokenizer_provenance", lambda tok: banks["hegel"]["tokenizer"])
    monkeypatch.setattr(train, "preflight_xpsr_tokenizer", preflight)
    monkeypatch.setattr(train, "load_xpsr_dataset", lambda path: banks[path.stem.split("_")[1]])
    monkeypatch.setattr(train, "build_xpsr_sft_dataset", lambda arm, **kw: banks[arm])
    monkeypatch.setattr(train, "_step", step)
    monkeypatch.setattr(train, "xpsr_generate_batch", generate)
    monkeypatch.setattr(train, "gc", SimpleNamespace(collect=lambda: events.append("gc")))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(train, "_benchmark", benchmark)
    monkeypatch.setattr(ev, "build_pin_orbit_tasks", lambda worlds: ())
    monkeypatch.setattr(ev, "evaluate_worlds_batched",
                        lambda *a, **kw: pytest.fail("Evaluation began before all adapters qualified"))
    report = train.run_xpsr_canary(model="m", datasets_dir=tmp_path, out_dir=tmp_path)
    path = tmp_path / "xpsr96_canary_report.json"
    assert report["passed"], report
    assert report["preflight"] == canary["preflight"]
    assert events == ["greedy", "greedy", "gc", "empty_cache", "benchmark"]
    assert train.require_canary(path) == report
    assert report["completed_updates"] == 8 and report["canary_wall_seconds"] == 142
    assert report["nvml_peak_bytes"] == 9_500_000_000 and report["nvml_peak_gb"] == 9.5
    assert report["checkpoint_role"] == "canary"
    return SimpleNamespace(bundle=bundle, path=path, report=report, seconds=seconds,
                           output=tmp_path / "checkpoints", ledger=protocol.XpsrBudgetLedger.for_run(tmp_path))


def test_campaign_canary_sft_and_failed_eval_share_actual_charges(tmp_path, campaign, canary):
    bundle, path, output = campaign.bundle, campaign.path, campaign.output
    with pytest.raises(ValueError, match="profile"):
        train.load_xpsr_adapter(bundle, tmp_path / "canary_adapter.pt", arm="hegel")
    stamp = train.train_xpsr_sft("hegel", out_dir=output, model="m", datasets_dir=tmp_path,
                                 canary_report=path, prior_gpu_hours=.01)
    assert stamp["checkpoint_role"] == "production_sft"
    campaign.ledger.verify_completed_sft("hegel", stamp)
    assert stamp["completed_updates"] == 128 and stamp["rows_seen"] == 4096
    sidecar = output / "hegel" / "xpsr96_adapter.json"
    assert json.loads(sidecar.read_text()) == stamp
    assert all(stamp[k] == v for k, v in protocol.PROD_SCHEDULE.items())
    assert stamp["gpu_uuids"] == canary["gpu_uuids"] and stamp["nvml_peak_bytes"] == 9_500_000_000
    sidecar.write_text(json.dumps(dict(stamp, lr=.001)))
    with pytest.raises(ValueError, match="sidecar"):
        ev.run_route_a_eval(model="m", checkpoints_dir=output, canary_report=path,
                            out_dir=tmp_path / "eval", prior_gpu_hours=.01)
    saved = protocol.XpsrBudgetLedger(tmp_path / "xpsr96_gpu_hours.json").read()
    assert saved["stage_spent"] == dict(canary=142/900, sft=524/900, eval=12/900)
    assert saved["total_spent"] == pytest.approx((142 + 524 + 12) / 900)
    assert saved["events"][-1]["status"] == "failed"


def test_canary_requires_matching_completed_ledger_event(campaign):
    path, ledger, report = campaign.path, campaign.ledger, campaign.report
    event, = ledger.read()["events"]
    assert event["metadata"]["canary_report_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert event["metadata"]["passed"] and event["metadata"]["datasets"] == report["datasets"]
    assert train.require_canary(report, ledger=ledger) == report
    altered = dict(report, long_prompt_tokens=report["long_prompt_tokens"] + 1)
    assert train.require_canary(altered) == altered
    training.write_json(path, altered)
    with pytest.raises(ValueError, match="completed canary"):
        train.require_canary(path)
    with pytest.raises(ValueError, match="campaign ledger"):
        train.require_canary(report, ledger=path.with_name("empty.json"))


def test_broadcast_snapshot_must_still_match_locked_campaign(campaign):
    ledger = campaign.ledger
    snapshot = train.canary_snapshot(campaign.path, "eval", .01, ledger)
    state = ledger.read()
    for status, reason in (("failed", "completed canary"), ("over_budget", "budget")):
        state["events"][0]["status"] = status
        training.write_json(ledger.path, state)
        with pytest.raises(ValueError, match=reason):
            ev.run_route_a_eval(model="m", checkpoints_dir=campaign.output, canary_report=snapshot,
                                out_dir=campaign.output, ledger=ledger, prior_gpu_hours=.01)
        assert ledger.read() == state


def _evaluate_campaign(campaign):
    return ev.run_route_a_eval(model="m", checkpoints_dir=campaign.output, canary_report=campaign.path,
                               out_dir=campaign.path.parent / "eval", prior_gpu_hours=.01)


def test_all_three_sft_events_required_before_first_rollout(campaign, monkeypatch):
    for arm in NEURAL_ARMS:
        train.train_xpsr_sft(arm, out_dir=campaign.output, model="m", datasets_dir=campaign.path.parent,
                             canary_report=campaign.path)
    # Identical toy tensors in each arm make an adapter-only digest check insufficient.
    ledger = campaign.ledger
    state = ledger.read()
    assert state["events"][-1]["metadata"]["arm"] == "current"
    state["events"][-1]["metadata"]["arm"] = "hegel"
    training.write_json(ledger.path, state)
    with pytest.raises(ValueError, match="completed sft"):
        _evaluate_campaign(campaign)

    state = ledger.read()
    state["events"][-2]["metadata"]["arm"] = "current"
    training.write_json(ledger.path, state)
    arms = []
    monkeypatch.setattr(ev, "evaluate_worlds_batched", lambda _, arm, *a, **kw: arms.append(arm))
    monkeypatch.setattr(ev, "evaluate_permuted_batched", lambda *a, **kw: [])
    monkeypatch.setattr(ev, "evaluate_focal_episodes_batched", lambda *a, **kw: [])
    monkeypatch.setattr(ev, "aggregate_route_a_eval", lambda *args: {})
    monkeypatch.setattr(ev, "write_route_a_report", lambda *args: None)
    result = _evaluate_campaign(campaign)
    assert tuple(arms) == NEURAL_ARMS
    assert set(result["adapter_sha256"]) == set(NEURAL_ARMS)
    assert ledger.read()["events"][-1]["status"] == "completed"


def test_third_arm_overrun_during_save_never_publishes(campaign, monkeypatch):
    ledger, output = campaign.ledger, campaign.output
    save = train.save_xpsr_adapter

    def slow_save(bundle, path, metadata):
        stamp = save(bundle, path, metadata)
        assert Path(path).is_file() and not train.adapter_path(output, stamp["arm"]).exists()
        assert ledger.read()["events"][-1]["status"] == "reserved"
        # Setup and training took 524 s. Cross the remaining 1800 s by one second on arm 3.
        campaign.seconds[0] += 1800 - 524 + (stamp["arm"] == "current")
        return stamp

    monkeypatch.setattr(train, "save_xpsr_adapter", slow_save)
    args = dict(out_dir=output, model="m", datasets_dir=campaign.path.parent, canary_report=campaign.path)
    for arm in ("hegel", "generic"):
        stamp = train.train_xpsr_sft(arm, **args)
        assert train.adapter_path(output, arm).is_file()
        ledger.verify_completed_sft(arm, stamp)
        for key in ("adapter_sha256", "dataset_sha256", "world_ids_sha256"):
            with pytest.raises(ValueError, match="completed sft"):
                ledger.verify_completed_sft(arm, dict(stamp, **{key: "f" * 64}))
    with pytest.raises(TimeoutError):
        train.train_xpsr_sft("current", **args)
    assert not train.adapter_path(output, "current").exists()
    assert not (output / "current" / "xpsr96_adapter.json").exists()
    assert not list(output.rglob(".*"))
    state = ledger.read()
    assert state["stage_spent"]["sft"] == pytest.approx(6. + 1 / 900)
    assert [e["status"] for e in state["events"]] == ["completed"] * 3 + ["over_budget"]
    assert "metadata" not in state["events"][-1]
    with pytest.raises(ValueError, match="budget"):
        ledger.verify_no_overruns()
    with pytest.raises(ValueError, match="budget"):
        _evaluate_campaign(campaign)
    # Merely relabelling the overrun cannot erase the cumulative charge.
    state["events"][-1]["status"] = "failed"
    training.write_json(ledger.path, state)
    with pytest.raises(ValueError, match="budget"):
        ledger.verify_no_overruns()


def test_relabelled_canary_weights_fail_profile_and_ledger(campaign, tmp_path):
    payload = torch.load(tmp_path / "canary_adapter.pt", map_location="cpu", weights_only=True)
    original = payload["metadata"]
    assert original["checkpoint_role"] == "canary" and len(original["loss_curve"]) == 8
    assert training.weights_sha256(payload["weights"]) == campaign.report["adapter_sha256"]
    relabelled = dict(original, completed_updates=128, rows_seen=4096, ledger_id=campaign.report["ledger_id"])
    forged = dict(relabelled, checkpoint_role="production_sft", loss_curve=original["loss_curve"] * 16,
                  rows_per_sec=4096 / original["wall_seconds"])
    path = train.adapter_path(campaign.output, "hegel")
    for change in (relabelled, dict(relabelled, checkpoint_role="production_sft"),
                   dict(checkpoint_role="canary"), dict(loss_curve=original["loss_curve"]),
                   dict(loss_curve=[1.] * 127 + [float("inf")]), dict(rows_per_sec=original["rows_per_sec"]),
                   dict(gpu_uuids=list("abcd"))):
        bad = dict(forged, **change)
        # Alter both copies, keeping the original eight-update tensors intact.
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(payload, metadata=bad), path)
        path.with_name("xpsr96_adapter.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="profile"):
            train._load_adapter(campaign.bundle, path, "hegel")
        with pytest.raises(ValueError, match="profile"):
            _evaluate_campaign(campaign)

    # Even internally consistent copies of the evidence cannot synthesize SFT spend.
    for arm, identity in campaign.report["datasets"].items():
        stamp = dict(forged, arm=arm, **identity)
        path = train.adapter_path(campaign.output, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(payload, metadata=stamp), path)
        training.write_json(path.with_name("xpsr96_adapter.json"), stamp)
    assert campaign.ledger.read()["stage_spent"]["sft"] == 0.
    with pytest.raises(ValueError, match="completed sft"):
        _evaluate_campaign(campaign)
    # The simulated clock stays still, so even a completed event has no charge.
    with campaign.ledger.stage("sft", world_size=4) as ticket:
        ticket["metadata"] = protocol.sft_metadata(stamp)
    assert ticket["gpu_hours"] == ticket["wall_seconds"] == 0.
    with pytest.raises(ValueError, match="completed sft"):
        campaign.ledger.verify_completed_sft(arm, stamp)


def test_contended_canary_preserves_qualification(campaign, tmp_path):
    canonical = campaign.path.read_bytes()
    with campaign.ledger.path.with_suffix(".json.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failed = train.run_xpsr_canary(model="m", datasets_dir=tmp_path, out_dir=tmp_path)
        assert not failed["passed"] and failed["error"] == "BlockingIOError"
    diagnostic = tmp_path / f"xpsr96_canary_contended_{os.getpid()}.json"
    assert json.loads(diagnostic.read_text()) == failed
    assert campaign.path.read_bytes() == canonical
    assert train.require_canary(campaign.path) == campaign.report
    assert len(campaign.ledger.read()["events"]) == 1
    # A subsequent run can acquire the lock and still fail before qualification.
    failed = train.run_xpsr_canary(model="m", datasets_dir=tmp_path, out_dir=tmp_path, eval_batch_size=0)
    assert not failed["passed"] and failed["error"] == "ValueError"
    assert json.loads((tmp_path / f"xpsr96_canary_failed_{os.getpid()}.json").read_text()) == failed
    assert campaign.path.read_bytes() == canonical
    assert train.require_canary(campaign.path) == campaign.report


def test_rank_zero_broadcasts_one_immutable_canary(campaign, monkeypatch):
    # Replay the same collectives on all four ranks, allowing only rank zero to read.
    sent, snapshots = [], []
    read_text = Path.read_text

    def guarded_read(path, *args, **kwargs):
        assert training.rank() == 0
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    for rank in range(4):
        monkeypatch.setattr(training, "rank", lambda: rank)
        messages = iter(sent)

        def gather(value):
            if rank == 0:
                sent.append(value)
            else:
                assert value is None
            return [next(messages), None, None, None]

        monkeypatch.setattr(training, "gather", gather)
        snapshot = train.canary_snapshot(campaign.path, "eval", .01, campaign.ledger)
        snapshots.append(snapshot)
        assert not list(messages)
    assert all(s.report == campaign.report for s in snapshots)
    snapshots[0].report["datasets"].clear()
    assert all(s.report == campaign.report for s in snapshots)


def test_cli_xpsr_distributed_preserves_cuda_defaults(tmp_path, monkeypatch):
    device = torch.device("cuda", 0)
    selected = []
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(training, "device", lambda: device)
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)

    def canary(**kwargs):
        assert selected == [device]
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None
        assert not torch.are_deterministic_algorithms_enabled()
        return {"passed": True}

    monkeypatch.setattr(cli, "run_xpsr_canary", canary)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.set_deterministic_debug_mode("default")
        assert cli.main(["canary", "--out-dir", str(tmp_path), "--model", "m",
                         "--datasets-dir", "data"]) == 0
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None
        assert not torch.are_deterministic_algorithms_enabled()
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_cli_shared_ledger_and_fail_on_gate(tmp_path, monkeypatch):
    seen = []
    startup = []

    @contextmanager
    def distributed():
        startup.append("distributed")
        yield

    def snapshot(*args, **kwargs):
        assert startup[-2:] == ["distributed", "check_launch"]
        startup.append("snapshot")
        return "validated"

    def evaluate(**kwargs):
        assert kwargs["canary_report"] == "validated"
        seen.append(kwargs["ledger"])
        return {"competence_gate": {"passed": False}}

    monkeypatch.setattr(cli, "canary_snapshot", snapshot)
    monkeypatch.setattr(cli, "run_route_a_eval", evaluate)
    monkeypatch.setattr(cli, "xpsr_distributed", distributed)
    monkeypatch.setattr(training, "check_launch", lambda args: startup.append("check_launch"))
    args = ["eval-route-a", "--out-dir", str(tmp_path / "reports"), "--model", "m",
            "--canary-report", str(tmp_path / "report.json"), "--checkpoints-dir", "ckpts"]
    assert cli.main(args) == 0
    assert cli.main([*args, "--ledger", str(tmp_path / "custom.json"), "--fail-on-gate"]) == 2
    assert seen == [tmp_path / "xpsr96_gpu_hours.json", tmp_path / "custom.json"]


def test_budget_launch_bounds_and_closed_cli(tmp_path):
    assert train._EVAL_EPISODES == 4416
    assert train._schedule(15, 128, 16) == 1
    assert train._schedule(127, 128, 16) == pytest.approx(.1)
    for value in (float("nan"), float("inf"), -1, 12.0001):
        with pytest.raises(ValueError):
            train.check_budget("sft", value)
    with pytest.raises(ValueError):
        train.check_budget("eval", 8, 5)
    with pytest.raises(ValueError):
        train.require_canary({"passed": True}, "sft", 0)
    for label in ("DEV-128", "SEALED_CONFIRM", "LOCKED_PILOT", "CONFIRMATION_PROTOCOL_SPEC", "D4"):
        with pytest.raises(SystemExit):
            cli.main(["build-datasets", "--out-dir", label])
    # One CPU rank can fail the hardware guard without loading any model.
    report = train.run_xpsr_canary(model=None, datasets_dir=tmp_path, out_dir=tmp_path)
    assert report["passed"] is False and not all(report["checks"].values())
    state = protocol.XpsrBudgetLedger(tmp_path / "xpsr96_gpu_hours.json").read()
    assert state["stage_spent"]["canary"] == state["total_spent"] == report["canary_gpu_h"] > 0
    assert state["events"][0]["status"] == "failed"
    assert json.loads((tmp_path / "xpsr96_canary_report.json").read_text()) == report
