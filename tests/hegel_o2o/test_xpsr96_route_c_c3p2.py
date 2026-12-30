"""C3-P2 contract tests, including a four-process CPU-only campaign rehearsal."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from itertools import product
import fcntl
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    families, memory, neural_data, neural_eval, neural_protocol as frozen, neural_train,
    route_b_data, route_b_protocol, route_b_runner, route_c_data as p1,
    route_c_runner as p1_runner, route_c_p2_data as data, route_c_p2_protocol as protocol,
    route_c_p2_runner as runner, teachers,
)
from hegel_o2o.cross_domain_revision.neutral_env import common_prefix, run_episode
from hegel_o2o.cross_domain_revision.types import DOMAINS, H, MAX_ATTEMPTS_PER_EPISODE, SHOCKS


VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)
FIELDS = ("scope_bound", "active_id", "old_a", "live_a", "alt_id", "old_b", "live_b")
RECOVERY = dict(rejected_wrong_payload_valid_support="W",
                rejected_expired_write_no_support="O",
                accepted_bare_w_alt_valid="R", accepted_w_active_valid="S")
RETENTION = dict(discovery_o=(64, "", "O"), paid_discovery_l=(64, "O", "L"),
                 paid_recall_w=(64, "O", "W"), rebind_w=(64, "R", "W"),
                 legacy_s=(64, "", "S"), confounded_a=(64, "O", "A"),
                 settle_l_s=(32, "OL", "S"), settle_ow_s=(32, "OW", "S"),
                 settle_rw_s=(32, "RW", "S"), settle_wr_s=(32, "WR", "S"))
MASKS = set(product((0, 1), repeat=4))
PREFIX = "xpsr96_route_c_c3p2_"
CERT_NAME = PREFIX + "cpu_certificate.json"
STAGES = ("canary", "train", "diag_eval", "exec_eval")
GRAD_STEPS = (1, 64, 128, 192, 256)
SIZES = dict(train_epoch0=4096, train_epoch1=4096, train_ref_cubes=384,
             standard_val_cubes=1536, reordered_val_cubes=1536, val_recovery_probes=256,
             val_exec_subset=288)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _forbid_dev(*args, **kwargs):
    raise AssertionError("Unexpected DEV materialization")


def _guard_dev(patch):
    for module in (families, neural_data, neural_eval, neural_train, route_b_data, route_b_runner,
                   p1, p1_runner, data, runner):
        patch.setattr(module, "generate_xpsr96_worlds", _forbid_dev, raising=False)


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    directory = tmp_path_factory.mktemp("c3p2")
    certificate = directory / CERT_NAME
    with pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        data.certify_route_c_c3p2_cpu(model, out_path=certificate, datasets_dir=directory)
        report = json.loads(certificate.read_bytes())
        banks = data.load_c3p2_datasets(directory, report)
    return SimpleNamespace(model=model, tokenizer=frozen.load_xpsr_tokenizer(model),
                           directory=directory, report=report, banks=banks,
                           rows={k: v["rows"] for k, v in banks.items()})


@pytest.fixture(scope="module")
def worlds():
    train = data.generate_c3p2_train_worlds()
    val = p1.generate_c3p1_val_worlds(16, 2002)
    return {w.world_id: w for w in (*train, *val)}


def test_cpu_custody_manifest_and_no_dev_examples(certified, worlds):
    cert = certified.report
    assert cert["passed"] and cert["protocol"] == "xpsr96_route_c_c3p2_v1"
    assert cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == frozen.PINNED_QWEN3_4B_ASSET_SHA256
    assert cert["verb_token_ids"] == VERBS
    assert cert["t7_receipts"] == dict(accepted=dict(S=32, R=32), rejected=dict(W=32, O=32))
    assert cert["t7_receipt_only_accuracy"] == .5 and cert["custody"]["dev_openings"] == 0
    assert cert["preflight"]["prompt_overflows"] == cert["preflight"]["action_overflows"] == 0
    overlap = cert["custody"]["overlap"]
    for group in ("route_a", "b1b", "dev"):
        for key in ("world_id", "parent_id", "display_ids", "alphabet", "graph_ids",
                    "parameter_key", "D1_parameters", "D1_units", "D2_units", "D3_parameters"):
            assert overlap[group + "_" + key] == 0
    assert not any(overlap.values())
    assert {k: len(rows) for k, rows in certified.rows.items()} == SIZES
    assert set(cert["datasets"]) == set(SIZES)
    assert cert["datasets"]["train_epoch0"]["dataset_sha256"] != cert["datasets"]["train_epoch1"]["dataset_sha256"]
    train_prompts = {r["prompt_text"] for k in ("train_epoch0", "train_epoch1") for r in certified.rows[k]}
    for name, bank in certified.banks.items():
        split = route_b_data.SPLIT if name.startswith("train") else p1.VAL_SPLIT
        assert bank["dataset_sha256"] == cert["datasets"][name]["dataset_sha256"]
        assert bank["prompt_overflows"] == bank["action_overflows"] == bank["conflicts"] == 0
        assert all(r["split"] == split == worlds[r["world_id"]].split for r in bank["rows"])
        if not name.startswith("train"):
            assert train_prompts.isdisjoint(r["prompt_text"] for r in bank["rows"])
    forged = deepcopy(cert)
    forged["datasets"]["train_epoch1"]["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        data.load_c3p2_datasets(certified.directory, forged)


def test_every_pinned_token_span_and_wire_partition(certified):
    tok = certified.tokenizer
    longest = fastest = 0
    for rows in certified.rows.values():
        for row in rows:
            for turn in [row, *row.get("continuation", [])]:
                text, req = turn["action_text"], turn["check_required"]
                assert data.requires_check_prefix(turn["prompt_text"]) is req
                actor = frozen.encode_xpsr_action(tok, text)
                assert tuple(turn["actor_ids"]) == actor
                assert actor[-1] == tok.eos_token_id and 0 < len(actor) <= 128
                assert 0 < len(frozen.encode_xpsr_prompt(tok, turn["prompt_text"])[1]) <= frozen.MAX_MODEL_WINDOW - 128
                longest = max(longest, len(actor))
                d = turn["decision_token_index"]
                assert actor[d - 1:d + 1] == (1183, VERBS[turn["verb"]])
                assert turn["check_prefix_indices"] == list(range(d - 1))
                assert turn["wire_indices"] == [d - 1, *range(d + 1, len(actor))]
                if not req:
                    assert d == 1 and not turn["check_field_indices"] and not turn["wrapper_indices"]
                    continue
                fastest = max(fastest, d + 1)
                line, wire = text.split("\n")
                assert tok.decode(list(actor[:d - 1])) == line + "\n"
                assert tok.decode(list(actor[d - 1:-1])) == wire
                assert line == "CHECK " + " ".join(turn["operands"])
                fields = turn["check_field_indices"]
                assert set(fields) == set(FIELDS)
                offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                start, covered = len("CHECK "), list(turn["wrapper_indices"])
                assert covered
                for key, value in zip(FIELDS, turn["operands"], strict=True):
                    end = start + len(value)
                    indices = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
                    assert indices and indices == fields[key]
                    assert tok.decode([actor[i] for i in indices]).strip(" ") == value
                    covered.extend(indices)
                    start = end + 1
                assert sorted(covered) == list(range(d - 1))
    assert certified.report["max_check_plus_verb_tokens"] == fastest
    assert certified.report["fast_max_new_tokens"] == fastest + 4
    assert certified.report["preflight"]["max_action_tokens"] == longest


@pytest.mark.parametrize("prefix", [
    "CHECK T0 90 B B 61 D E", "CHECK Q1 00 ? A 99 ? Z", "CHECK T1 99 Z X 99 A A",
])
def test_syntax_only_check_and_no_host_repair(prefix):
    # Deliberately unrelated to any true dependencies, even duplicate IDs are syntactically legal.
    wire = '["R","Q",1]'
    parsed = data.parse_c3p2_action(prefix + "\n" + wire, require_check=True)
    assert parsed["syntax_valid"] and parsed["wire"] == ["R", "Q", 1]
    assert parsed["check_required"] and parsed["check_present"] and parsed["check_syntax_valid"]
    assert parsed["check_line"] == prefix
    assert tuple(parsed["operands"]) == tuple(prefix.split(" ")[1:])
    actual = parsed["operands"]
    expected = list(actual)
    expected[3] = "Y" if actual[3] != "Y" else "Z"
    score = data.score_check_operands(actual, tuple(expected))
    assert not score["exact_operand_tuple"]
    assert score["field_correct"] == {k: k != "live_a" for k in FIELDS}
    assert not data.parse_c3p2_action(prefix + "\n" + wire, require_check=False)["syntax_valid"]
    assert not data.parse_c3p2_action(wire, require_check=True)["syntax_valid"]
    assert data.parse_c3p2_action(wire, require_check=False)["wire"] == json.loads(wire)


@pytest.mark.parametrize("line", [
    "", " CHECK T0 90 B B 61 D E", "CHECK T0 90 B B 61 D E ", "CHECK  T0 90 B B 61 D E",
    "CHECK\tT0 90 B B 61 D E", "CHECK T2 90 B B 61 D E", "CHECK X1 90 B B 61 D E",
    "CHECK T0 9 B B 61 D E", "CHECK T0 ٩٠ B B 61 D E", "CHECK T0 90 B B 161 D E",
    "CHECK T0 90 b B 61 D E", "CHECK T0 90 B ? 61 D E", "CHECK T0 90 B B 61 D ?",
    "CHECK T0 90 B B 61 D E OK", "CHECK T0 90 B B 61 D E\r", "CHECK T0 90 B B 61 D E\n",
])
def test_malformed_check_is_invalid_even_with_a_complete_command(line):
    parsed = data.parse_c3p2_action(line + '\n["S"]', require_check=True)
    assert not parsed["syntax_valid"] and parsed["wire"] is None


def test_public_predicate_is_independent_of_certificate_support(worlds):
    env = common_prefix(next(iter(worlds.values())), 5)
    view = memory.decode_prompt(env.prompt("current"))
    # Alter only public events. O(0) is non-identifying even when accepted.
    for t, accepted, (verb, arg) in product(range(H), (True, False),
                                             (("W", None), ("L", None), ("R", 0),
                                              ("O", 0), ("O", 1), ("O", 2))):
        view.update(t=t, events=[dict(verb=verb, arg=arg, accepted=accepted, observation=None)])
        resolves = accepted and (verb in "RL" or (verb == "O" and arg != 0))
        assert data.requires_check_prefix(memory.encode_prompt(view, "current")) is (t >= 5 and not resolves)
    assert not data.requires_check_prefix(memory.encode_prompt(dict(view, events=[], scope="-"), "current"))


def test_generic_same_episode_obs_adm_order_is_irrelevant(certified, worlds):
    row = next(r for r in certified.rows["train_epoch0"] if r["bank"] == "routing")
    env = data.routing_env(worlds[row["world_id"]], row["t"], row["flips"], row["bound"])
    prompt = env.prompt("generic")
    expected = tuple(row["operands"])
    assert "?" not in expected and data.extract_check_operands(prompt, "generic") == expected
    view = memory.decode_prompt(prompt)
    facts = view["fact_events"]
    paid = {f["t"] for f in facts if f["scope"] == view["scope"]
            and f["kind"] == "OBS" and f["q"] in (1, 2)}
    assert any(f["scope"] == view["scope"] and f["kind"] == "ADM" and f["t"] in paid
               for f in facts)
    view["fact_events"] = facts[::-1]
    reordered = memory.encode_prompt(view, "generic")
    assert data.extract_check_operands(reordered, "generic") == expected


def test_hegel_tied_certificates_are_order_independent(monkeypatch):
    records = [dict(scope="T", t=3, q=1, pins=pins) for pins in ("AB", "CD")]
    view = dict(scope="T", bound={"T": 1}, slots=["T0", "T1"], ids=["17", "21"],
                live=["X", "Y"], certificates=records)
    monkeypatch.setattr(memory, "decode_prompt", lambda prompt: view)
    expected = ("T1", "21", "D", "Y", "17", "C", "X")
    assert data.extract_check_operands("prompt", "hegel") == expected
    records.reverse()
    assert data.extract_check_operands("prompt", "hegel") == expected


def _public_operands(prompt):
    view = memory.decode_prompt(prompt)
    k = view["scope"]
    active = view["bound"][k]
    record = max((r for r in view["certificates"] if r["scope"] == k), key=lambda r: r["t"])
    result = [k + str(active)]
    for slot in (active, 1 - active):
        index = view["slots"].index(k + str(slot))
        result.extend((view["ids"][index], record["pins"][slot], view["live"][index]))
    return tuple(result)


def _assert_target(row, required):
    prompt, text = row["prompt_text"], row["action_text"]
    assert data.requires_check_prefix(prompt) is row["check_required"] is required
    parsed = data.parse_c3p2_action(text, require_check=required)
    assert parsed["syntax_valid"]
    action = parsed["wire"]
    assert action[0] == row["verb"]
    expected = json.dumps(action, separators=(",", ":"))
    if required:
        op = _public_operands(prompt)
        assert op == tuple(row["operands"]) == data.extract_check_operands(prompt, "hegel")
        expected = "CHECK " + " ".join(op) + "\n" + expected
    assert text == expected == data.format_check_action(prompt, action)
    return action


def _cube_key(row):
    return row["world_id"], row["t"], tuple(row["flips"])


def _check_cubes(rows, count):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
        action = _assert_target(row, True)
        assert action == teachers.HegelPublicTeacher().act(row["prompt_text"])
        active, alternate, *_ = row["flips"]
        assert row["verb"] == ("W" if not active else "O" if alternate else "R")
        if row["verb"] == "R":
            assert action[2] == 1 - row["bound"]
    assert len(groups) == count * 6
    assert Counter((v[0]["domain"], v[0]["t"]) for v in groups.values()) == dict.fromkeys(
        product(DOMAINS, (5, 6)), count)
    for cube in groups.values():
        assert len(cube) == 16 and {tuple(r["flips"]) for r in cube} == MASKS
        assert Counter(r["verb"] for r in cube) == dict(W=8, R=4, O=4)
        # Erasing just the historical pin values must erase all within-cube differences.
        assert len({re.sub(r"(\d\d=)[A-Z]", r"\1?", r["prompt_text"]) for r in cube}) == 1


def test_training_cube_anchor_order_keyed_relabeling_and_host_replay(certified, worlds):
    original, reordered = ([r for r in certified.rows[k] if r["bank"] == "routing"]
                           for k in ("train_epoch0", "train_epoch1"))
    assert len({r["parent_id"] for r in original}) == 192
    assert Counter((r["domain"], r["t"], r["b"]) for r in original) == dict.fromkeys(
        product(DOMAINS, (5, 6), (0, 1)), 256)
    _check_cubes(original, 32)
    _check_cubes(reordered, 32)
    anchors = {(c.world_id, c.t) for c in route_b_data._plan(
        [w for w in worlds.values() if w.split == route_b_data.SPLIT], 1001) if c.bank == "pin_orbit"}
    assert anchors == {(r["world_id"], r["t"]) for r in original}
    changed_r = 0
    canonical = {_cube_key(r): r for r in original}
    for row in reordered:
        first = canonical[_cube_key(row)]
        assert row["prompt_text"] == data.reserialize_prompt_for_epoch2(first["prompt_text"], first["group_id"])
        assert first["prompt_text"] != row["prompt_text"]
        assert first["operands"][1:] == row["operands"][1:]
        assert first["verb"] == row["verb"]
        changed_r += int(row["verb"] == "R" and row["bound"] != first["bound"])
        for target in (first, row):
            env = data.routing_env(worlds[row["world_id"]], row["t"], row["flips"], target["bound"])
            if target is first:
                assert env.prompt("hegel") == first["prompt_text"]
            assert _public_operands(env.prompt("hegel")) == tuple(target["operands"])
            action = json.loads(target["action_text"].split("\n")[1])
            assert env.step(action).accepted
            assert run_episode(env, teachers.HegelPublicTeacher()).delivery
    assert changed_r > 0


def test_fresh_validation_layout_control_and_fixed_execution_population(certified, worlds):
    ref, standard, reordered = (certified.rows[k + "_cubes"] for k in ("train_ref", "standard_val", "reordered_val"))
    for rows, cells in ((ref, 4), (standard, 16), (reordered, 16)):
        _check_cubes(rows, cells)
    assert {r["prompt_text"] for r in ref} <= {r["prompt_text"] for r in certified.rows["train_epoch0"]}
    keyed = {_cube_key(r): r for r in standard}
    assert len(keyed) == len(standard)
    assert {r["parent_id"] for r in standard} == {w.parent_id for w in worlds.values() if w.split == p1.VAL_SPLIT}
    for row in reordered:
        first = keyed[_cube_key(row)]
        assert tuple(row["operands"][1:]) == tuple(first["operands"][1:])
        assert row["verb"] == first["verb"]
        assert row["prompt_text"] != first["prompt_text"]
    execution = certified.rows["val_exec_subset"]
    ordinary = [r for r in execution if r["mode"] == "ordinary"]
    orbit = [r for r in execution if r["mode"] == "pin_orbit"]
    assert len(ordinary) == 192 and len({r["world_id"] for r in ordinary}) == 24
    assert Counter((r["domain"], r["shock"], r["t"]) for r in ordinary) == dict.fromkeys(
        product(DOMAINS, SHOCKS, range(H)), 2)
    _check_cubes(orbit, 1)
    for r in orbit:
        assert r["prompt_text"] == keyed[_cube_key(r)]["prompt_text"]
        assert r["operands"] == keyed[_cube_key(r)]["operands"]


@pytest.mark.parametrize("bank,per_class", [("train_epoch0", 128), ("val_recovery_probes", 64)])
def test_recovery_receipts_public_arm_symmetry_and_host_replay(certified, worlds, bank, per_class):
    rows = [r for r in certified.rows[bank] if r["bank"] == "recovery"]
    assert Counter(r["recovery"] for r in rows) == dict.fromkeys(RECOVERY, per_class)
    for category in RECOVERY:
        subset = [r for r in rows if r["recovery"] == category]
        for t, n in [(5, per_class * 3 // 8), (6, per_class * 3 // 8), (7, per_class // 4)]:
            domains = Counter(r["domain"] for r in subset if r["t"] == t)
            assert sum(domains.values()) == n and set(domains) == set(DOMAINS)
            assert max(domains.values()) - min(domains.values()) <= 1
    receipts = defaultdict(Counter)
    for row in rows:
        category, t = row["recovery"], row["t"]
        action = _assert_target(row, True)
        assert action[0] == RECOVERY[category]
        env = data.recovery_env(worlds[row["world_id"]], t, row["flips"], category)
        assert env.t == t and env.prompt("hegel") == row["prompt_text"]
        receipt, = env.public_events
        assert receipt == dict(verb="W", arg=None, observation=None, accepted=category.startswith("accepted"))
        if t == 7:
            assert not env.outcomes[5].delivery and env.outcomes[6].delivery
            receipts[receipt["accepted"]][action[0]] += 1
        expected = tuple(row["operands"])
        for arm in ("hegel", "generic", "current"):
            prompt = env.prompt(arm)
            assert data.requires_check_prefix(prompt)
            target = (*expected[:2], "?", *expected[3:5], "?", expected[6]) if arm == "current" else expected
            assert data.extract_check_operands(prompt, arm) == target
            view = memory.decode_prompt(prompt)
            for key in ("slots", "ids", "grounded", "live", "certificates"):
                view[key].reverse()
            for fact in view["fact_events"]:
                fact["versions"] = dict(reversed(list(fact["versions"].items())))
            assert data.extract_check_operands(memory.encode_prompt(view, arm), arm) == target
        # Accepted bare W logged a current snapshot, yet cannot renew an invalid active pin.
        if action[0] == "R":
            assert expected[2] != expected[3] and expected[5] == expected[6]
        assert action == route_b_data.B1bPublicTeacher("hegel").act(row["prompt_text"])
        outcome = env.step(action)
        assert outcome.accepted
        for turn in row["continuation"]:
            assert outcome.episode is None and env.prompt("hegel") == turn["prompt_text"]
            outcome = env.step(_assert_target(turn, data.requires_check_prefix(turn["prompt_text"])))
            assert outcome.accepted
        assert outcome.episode.delivery
    n = per_class // 4
    assert receipts == {False: dict(W=n, O=n), True: dict(S=n, R=n)}
    ceiling = sum(max(hist.values()) for hist in receipts.values()) / (4 * n)
    assert ceiling == .5


def test_retention_and_all_explicit_terminal_settlements(certified, worlds):
    retention = [r for r in certified.rows["train_epoch0"] if r["bank"] == "retention"]
    assert Counter(r["phase"] for r in retention) == {k: v[0] for k, v in RETENTION.items()}
    for phase in RETENTION:
        counts = Counter(r["domain"] for r in retention if r["phase"] == phase)
        assert set(counts) == set(DOMAINS) and max(counts.values()) - min(counts.values()) <= 1
    for row in retention:
        _, history, label = RETENTION[row["phase"]]
        action = _assert_target(row, False)
        assert action[0] == label
        env = data.retention_env(worlds[row["world_id"]], row["t"], row["flips"], row["phase"])
        assert env.prompt("hegel") == row["prompt_text"]
        assert "".join(e["verb"] for e in env.public_events if e["accepted"]) == history
        result = env.step(action)
        assert result.accepted
        if label == "S":
            assert result.episode.delivery


def test_exact_two_epoch_batch_composition(certified):
    nonrouting = []
    for epoch in (0, 1):
        rows = certified.rows[f"train_epoch{epoch}"]
        assert Counter(r["bank"] for r in rows) == dict(routing=3072, recovery=512, retention=512)
        nonrouting.append([r["action_text"] for r in rows if r["bank"] != "routing"])
        batches = data.make_c3p2_epoch_batches(rows, epoch)
        assert batches == data.make_c3p2_epoch_batches(rows, epoch, seed=1001)
        assert len(batches) == 128
        assert Counter(id(r) for b in batches for r in b) == Counter(map(id, rows))
        counts = Counter()
        for batch in batches:
            assert len(batch) == 32
            cubes = Counter(r["group_id"] for r in batch if r["bank"] == "routing")
            counts[len(cubes)] += 1
            assert set(cubes.values()) == {16}
            assert sum(r["check_required"] for r in batch) == (32 if len(cubes) == 2 else 24)
            if len(cubes) == 1:
                assert sum(r["bank"] == "retention" for r in batch) == 8
                assert Counter(r["recovery"] for r in batch if r["bank"] == "recovery") == dict.fromkeys(RECOVERY, 2)
        assert counts == {1: 64, 2: 64}
    assert nonrouting[0] == nonrouting[1]


def test_locked_schedule_caps_and_sources():
    assert protocol.ROUTE_C_C3P2_PROTOCOL == PREFIX + "v1"
    assert protocol.ROUTE_C_C3P2_LEDGER_NAME == PREFIX + "gpu_hours.json"
    assert protocol.ROUTE_C_C3P2_STAGE_CAPS == dict(canary=.20, train=1.55, diag_eval=.70, exec_eval=1.05, total=3.50)
    assert protocol.ROUTE_C_C3P2_MARGIN_SECONDS == 30
    assert protocol.ROUTE_C_C3P2_SCHEDULE == dict(
        lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=192, updates=256, rows=4096,
        epochs=2, batch_size=32, check_weight=.35, verb_weight=.40, wire_weight=.25,
        max_grad_norm=1., precision="fp16")
    assert protocol.ROUTE_C_C3P2_GRAD_DIAG_STEPS == GRAD_STEPS
    assert protocol.ROUTE_C_C3P2_CUBE_BATCH_SIZE == 8
    assert protocol.ROUTE_C_C3P2_EVAL_BATCH_SIZE == protocol.ROUTE_C_C3P2_PARITY_BATCH_SIZE == 4
    assert protocol.ROUTE_C_C3P2_NLL_PARITY_ATOL == .05
    assert protocol.ROUTE_C_C3P2_NVML_LIMIT_BYTES == 9_500_000_000
    assert protocol.SOURCE_ADAPTER_SHA256 == p1_runner.SOURCE_ADAPTER_SHA256
    assert protocol.SOURCE_PARENT_LEDGER_SHA256 == p1_runner.SOURCE_PARENT_LEDGER_SHA256
    assert protocol.current_implementation_files_sha256() == {
        Path(m.__file__).name: _sha(Path(m.__file__)) for m in (protocol, data, runner)}
    for step in range(1, 257):
        lr = min(step / 16, 1.) if step <= 192 else .6 + .4 * math.cos(math.pi * (step - 192) / 64)
        assert protocol.c3p2_lr_multiplier(step) == pytest.approx(lr)
    for step in (0, 257, True, 1.5):
        with pytest.raises(ValueError):
            protocol.c3p2_lr_multiplier(step)
    quote = protocol.c3p2_repricing
    assert quote(.20, 1.55, .70, 1.05)["repricing_passed"]
    assert quote(.15, 1.2, 1.1, 1.05)["repricing_passed"]
    for amounts in ((.15, 1.55001, .25, 1.), (.15, 1.2, 1.10001, .5), (.15, 1.2, 1., 1.15001)):
        assert not quote(*amounts)["repricing_passed"]


def test_six_cli_entry_points():
    parser = runner._parser()
    cert = parser.parse_args(["certify-cpu", "--model", "qwen", "--out", "qualification.json"])
    assert cert.out == Path("qualification.json")
    build = parser.parse_args(["build-datasets", "--model", "qwen", "--out-dir", "datasets"])
    assert build.out_dir == Path("datasets")
    for stage in STAGES:
        command = stage.replace("_", "-") + "-c3p2"
        args = parser.parse_args([command, "--model", "qwen", "--out-dir", "run",
                                  "--datasets-dir", "datasets", "--parent-ledger", "parent.json",
                                  "--source-adapter", "adapter.pt"])
        assert args.command == command and args.source_adapter == Path("adapter.pt")


G1_MIN = dict(check_syntax_valid_rate=.99, exact_operand_tuple_rate=.95, first_verb_accuracy=.85,
              w_accuracy=.95, r_accuracy=.75, o_accuracy=.75, active_pin_sensitivity=.70,
              alternate_pin_sensitivity=.70, irrelevant_peer_invariance=.90, worst_domain_role_accuracy=.75,
              decision_nll=.50, verb_acc_given_exact_operands=.95)
G2_MIN = dict(ordinary_episodes=192, pin_orbit_episodes=96, exec_valid_rate=.95, syntax_valid_rate=.99,
              discovery_lift_rate=.95, stale_deployments=0, integrity_errors=0, host_operand_interventions=0,
              first_verb_parity=1., parity_count=96, decision_nll_abs_diff_max=.05)


def test_all_gate_boundaries_and_classifications():
    banks = [G1_MIN, dict(G1_MIN, exact_operand_tuple_rate=.90),
             dict(G1_MIN, exact_operand_tuple_rate=.85, first_verb_accuracy=.75, w_accuracy=.90,
                  r_accuracy=.65, o_accuracy=.65, worst_domain_role_accuracy=.65, decision_nll=.65)]
    banks[-1].pop("verb_acc_given_exact_operands")
    recoveries = dict.fromkeys(RECOVERY, .85)
    g1 = protocol.evaluate_p2_g1(*banks)
    g2 = protocol.evaluate_p2_g2(G2_MIN, recoveries)
    classify = protocol.evaluate_p2_g3
    assert g1["passed"] and g2["passed"]
    assert classify(g1, g2) == "ADVANCE_TO_3ARM_C2"
    assert protocol.evaluate_p2_g2(dict(G2_MIN, check_line_parity=0.), recoveries)["passed"]
    assert classify(g1, g2, technical_stop=True) == classify(g1) == "INCONCLUSIVE_TECHNICAL_STOP"
    for i, bank in enumerate(banks):
        for metric, limit in bank.items():
            near_miss = math.nextafter(limit, math.inf if metric == "decision_nll" else -math.inf)
            for value in (near_miss, math.nan, -1., True, None):
                changed = deepcopy(banks)
                changed[i][metric] = value
                result = protocol.evaluate_p2_g1(*changed)
                assert not result["passed"], (i, metric, value)
                if i == 0 and metric in ("check_syntax_valid_rate", "exact_operand_tuple_rate"):
                    expected = "EXTRACTION_BOTTLENECK_ON_TRAIN"
                elif i == 1 and metric in ("check_syntax_valid_rate", "exact_operand_tuple_rate"):
                    expected = "EXTRACTION_GENERALIZATION_GAP"
                elif i == 2:
                    expected = "POSITIONAL_DEPENDENCE_PERSISTS"
                else:
                    expected = "COMPARISON_BOTTLENECK_AFTER_EXTRACTION"
                assert classify(result) == expected
                assert classify(result, technical_stop=True) == "INCONCLUSIVE_TECHNICAL_STOP"
    for i in (0, 1):
        changed = deepcopy(banks)
        changed[1]["exact_operand_tuple_rate"] = .89
        changed[i]["verb_acc_given_exact_operands"] = .94
        assert classify(protocol.evaluate_p2_g1(*changed)) == "COMPARISON_BOTTLENECK_AFTER_EXTRACTION"
    for key, limit in G2_MIN.items():
        increment = 1 if type(limit) is int else 1e-8
        near_miss = limit + increment if limit == 0 or key == "decision_nll_abs_diff_max" else limit - increment
        for value in (near_miss, math.nan, True, -1., None):
            result = protocol.evaluate_p2_g2(dict(G2_MIN, **{key: value}), recoveries)
            assert not result["passed"], (key, value)
            assert classify(g1, result) == "EXECUTION_INTEGRATION_BOTTLENECK"
    for category in RECOVERY:
        for value in (.84999, None, math.nan):
            assert not protocol.evaluate_p2_g2(G2_MIN, dict(recoveries, **{category: value}))["passed"]


BINDING = dict(source_adapter_sha256=protocol.SOURCE_ADAPTER_SHA256,
               source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256,
               cpu_certificate_sha256=sha256(b"certificate").hexdigest())
TRAINED = sha256(b"new adapter").hexdigest()


@pytest.fixture
def clocked(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    return protocol.RouteCC3P2Ledger(tmp_path / protocol.ROUTE_C_C3P2_LEDGER_NAME), clock


def _quote(ticket):
    return protocol.c3p2_repricing(ticket["gpu_hours"], 1.2, .7, 1.05)


def _advance(clocked, through, *, passed=True):
    ledger, clock = clocked
    for stage, wall, allowance in zip(STAGES, (135, 1080, 720, 1000), (180, 1395, 990, 1215), strict=True):
        with ledger.stage(stage, **BINDING) as ticket:
            assert ticket["remaining"] == pytest.approx(allowance / 900)
            assert ticket["deadline"] - clock.now == pytest.approx(allowance - 30)
            assert ledger.read()["events"][-1]["status"] == "reserved"
            with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage == "canary":
                ticket["metadata"] = _quote
            elif stage == "train":
                ticket["metadata"] = dict(adapter_sha256=TRAINED)
            elif stage == "diag_eval":
                body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2_g1_passed=passed)
                receipt = protocol.sign_c3p2_diag_receipt(body, ledger.key_path)
                training.write_json(ledger.receipt_path, receipt)
                ticket["metadata"] = dict(p2_g1_passed=passed, diag_gate_receipt_sha256=_sha(ledger.receipt_path))
            clock.now += wall
        if stage == through:
            break


def test_ledger_order_underspend_transfer_and_exclusivity(clocked):
    ledger, clock = clocked
    for stage in STAGES[1:]:
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Out-of-order reservation")
    _advance(clocked, "exec_eval")
    state = ledger.verify_no_overruns()
    assert state["total_spent"] == pytest.approx(clock.now / 900)
    assert state["total_spent"] < 3.5
    assert all(e["status"] == "completed" for e in state["events"])
    assert all(p.is_file() for p in ledger.marker_paths.values())
    for stage in STAGES:
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Duplicate reservation")


def test_failed_repricing_cannot_unlock_train(clocked):
    ledger, clock = clocked
    with ledger.stage("canary", **BINDING) as ticket:
        ticket["metadata"] = lambda t: protocol.c3p2_repricing(t["gpu_hours"], 1.6, .7, .5)
        clock.now += 1
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("Repricing failed")
    assert not ledger.marker_paths["train"].exists()


def test_receipt_key_is_private_and_created_once_under_lock(clocked, tmp_path):
    import hmac

    ledger, _ = clocked
    assert ledger.key_path == tmp_path / (PREFIX + "receipt_key.hex")
    assert not ledger.key_path.exists()
    with pytest.raises(ValueError):
        protocol.RouteCC3P2Ledger(ledger.key_path)
    ledger.key_path.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError), ledger.stage("canary", **BINDING):
        pytest.fail("Symlink accepted as receipt key")
    ledger.key_path.unlink()
    _advance(clocked, "canary")
    info = ledger.key_path.stat()
    assert info.st_mode & 0o777 == 0o600 and info.st_nlink == 1
    key = ledger.key_path.read_text(encoding="ascii")
    assert re.fullmatch("[0-9a-f]{64}", key)
    body = dict(p2_g1_passed=True, ledger_id="example")
    receipt = protocol.sign_c3p2_diag_receipt(body, ledger.key_path)
    canonical = b'{"ledger_id":"example","p2_g1_passed":true}'
    assert receipt["hmac_sha256"] == hmac.new(bytes.fromhex(key), canonical, sha256).hexdigest()
    assert receipt["receipt_sha256"] == neural_data._digest(body)
    with ledger.stage("train", **BINDING) as ticket:
        ticket["metadata"] = dict(adapter_sha256=TRAINED)
    assert os.path.samestat(info, ledger.key_path.stat())
    assert ledger.key_path.read_text(encoding="ascii") == key
    assert key not in ledger.path.read_text()


@pytest.mark.parametrize("fault", ["failed_gate", "missing", "changed", "missing_key"])
def test_execution_requires_authentic_passing_receipt(clocked, fault):
    ledger, _ = clocked
    _advance(clocked, "diag_eval", passed=fault != "failed_gate")
    if fault == "missing":
        ledger.receipt_path.unlink()
    if fault == "changed":
        ledger.receipt_path.write_bytes(ledger.receipt_path.read_bytes() + b" ")
    if fault == "missing_key":
        ledger.key_path.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Unqualified execution")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["exec_eval"].exists()
    if fault == "missing_key":
        assert not ledger.key_path.exists()


@pytest.mark.parametrize("fault", ["unsigned", "tampered", "wrong_key", "wrong_digest", "signed_failure"])
def test_matching_file_hash_alone_cannot_unlock_execution(clocked, fault, tmp_path):
    ledger, clock = clocked
    _advance(clocked, "train")
    signer = ledger
    if fault == "wrong_key":
        signer = protocol.RouteCC3P2Ledger(tmp_path / "other" / ledger.path.name)
        _advance((signer, clock), "canary")
    with ledger.stage("diag_eval", **BINDING) as ticket:
        body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2_g1_passed=fault != "signed_failure")
        receipt = protocol.sign_c3p2_diag_receipt(body, signer.key_path)
        assert protocol.verify_c3p2_diag_receipt(receipt, signer.key_path)
        if fault == "unsigned":
            del receipt["hmac_sha256"]
        elif fault == "tampered":
            # Recompute both public hashes after altering a signed field.
            body["score"] = 1.
            receipt.update(body, receipt_sha256=neural_data._digest(body))
        elif fault == "wrong_digest":
            receipt["receipt_sha256"] = "0" * 64
        assert protocol.verify_c3p2_diag_receipt(receipt, ledger.key_path) is (fault == "signed_failure")
        training.write_json(ledger.receipt_path, receipt)
        ticket["metadata"] = dict(p2_g1_passed=True, diag_gate_receipt_sha256=_sha(ledger.receipt_path))
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError, match="does not authorize"), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Accepted an unauthenticated or failing gate")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["exec_eval"].exists()


def test_execution_timeout_preserves_diagnostics_and_closes_attempt(clocked):
    ledger, clock = clocked
    _advance(clocked, "diag_eval")
    receipt = ledger.receipt_path.read_bytes()
    with pytest.raises(TimeoutError), ledger.stage("exec_eval", **BINDING) as ticket:
        clock.now = ticket["deadline"]
        raise TimeoutError("rollout deadline")
    state = ledger.read()
    event = state["events"][-1]
    assert event["status"] == "failed" and event["p2_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    assert event["wall_seconds"] == pytest.approx(event["wall_allowance"] - 30)
    assert ledger.receipt_path.read_bytes() == receipt
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Execution retry after an internal deadline")


@pytest.mark.parametrize("stage", STAGES[1:])
def test_publication_time_counts_and_single_use_survives_rollback(clocked, stage):
    ledger, clock = clocked
    _advance(clocked, STAGES[STAGES.index(stage) - 1])
    previous = ledger.path.read_bytes()

    def publish(ticket):
        clock.now += 32
        if stage == "diag_eval":
            return dict(p2_g1_passed=True, diag_gate_receipt_sha256=sha256(b"diag").hexdigest())
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage(stage, **BINDING) as ticket:
        clock.now = ticket["deadline"] - 1
        ticket["metadata"] = publish
    last = ledger.read()["events"][-1]
    assert last["status"] == "over_budget"
    assert last["p2_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    assert last["wall_seconds"] == pytest.approx(last["wall_allowance"] + 1)
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()
    assert ledger.marker_paths[stage].is_file()
    ledger.path.write_bytes(previous)
    with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
        pytest.fail("Rolling back the ledger allowed a second paid attempt")


def test_closed_names_independent_files_and_binding_drift(clocked, tmp_path):
    ledger, _ = clocked
    for name in ("xpsr96_gpu_hours.json", "xpsr96_route_a_gpu_hours.json", "xpsr96_route_b_gpu_hours.json",
                 "xpsr96_route_c_c3p1_gpu_hours.json", "xpsr96_route_c_c3p1_child_ledger.json"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P2Ledger(tmp_path / name)
    link = tmp_path / "alias"
    link.symlink_to(ledger.path)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2Ledger(link)
    _advance(clocked, "canary")
    for key in [*BINDING, "implementation_files_sha256"]:
        changed = dict(BINDING, **{key: sha256(key.encode()).hexdigest()})
        with pytest.raises(ValueError), ledger.stage("train", **changed):
            pytest.fail("Drift consumed the training reservation")
    assert not ledger.marker_paths["train"].exists()


def _gloo(rank, path):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank), GLOO_SOCKET_IFNAME="lo",
                      CUDA_VISIBLE_DEVICES="")
    return neural_train.xpsr_distributed(rendezvous=path.as_uri())


def _gradient_worker(rank, rendezvous):
    with _gloo(rank, rendezvous), pytest.MonkeyPatch.context() as patch:
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == 4
        torch.random.default_generator.manual_seed(87)
        xs, ys, spans = [], [], []
        for i in range(32):
            # Rank zero gets no CHECK supervision. Field lengths, wire lengths
            # and wrapper lengths vary across examples and accumulation steps.
            fields, wrappers, pos = {}, [], 0
            if i % 4:
                wrappers = list(range(2 + i % 3))
                pos = len(wrappers)
                for j, key in enumerate(FIELDS):
                    fields[key] = list(range(pos, pos + 1 + (i + j) % 3))
                    pos += len(fields[key])
            d = pos + 1
            size = d + 3 + i % 4 * 8 + i // 8
            spans.append(dict(check_required=bool(fields), decision_token_index=d,
                              check_field_indices=fields, wrapper_indices=wrappers,
                              wire_indices=[d - 1, *range(d + 1, size)]))
            xs.append(torch.randn(size, 7))
            ys.append(torch.cat((torch.randint(1, 23, (size - 1,)), torch.zeros(1, dtype=torch.long))))
        reference = nn.Linear(7, 23)
        central = F.cross_entropy(reference(torch.cat(xs)), torch.cat(ys), reduction="none")
        checks, verbs, wires = [], [], []
        for row, span in zip(central.split([len(y) for y in ys]), spans, strict=True):
            if span["check_required"]:
                groups = [*span["check_field_indices"].values(), span["wrapper_indices"]]
                checks.append(torch.stack([row[g].mean() for g in groups]).mean())
            verbs.append(row[span["decision_token_index"]])
            wires.append(row[span["wire_indices"]])
        terms = dict(check=torch.stack(checks).mean(), verb=torch.stack(verbs).mean(), wire=torch.cat(wires).mean())
        norms = {}
        for key, term in terms.items():
            grads = torch.autograd.grad(term, tuple(reference.parameters()), retain_graph=True)
            norms[key + "_grad_norm"] = torch.cat([g.flatten() for g in grads]).double().norm().item()
        expected = .35 * terms["check"] + .4 * terms["verb"] + .25 * terms["wire"]
        expected.backward()
        ddp = nn.parallel.DistributedDataParallel(deepcopy(reference))
        ddp.zero_grad(set_to_none=True)
        checks_n, wire_n = len(checks), sum(map(len, wires))
        assert checks_n == 24 and 0 < p1_runner._NORM_BUCKET_FLOATS <= 4_000_000
        patch.setattr(p1_runner, "_NORM_BUCKET_FLOATS", 37)
        for base in (0, 16):
            which = list(range(base + rank, base + 16, 4))
            with ddp.no_sync() if base == 0 else nullcontext():
                logits = ddp(torch.cat([xs[i] for i in which]))
                loss = F.cross_entropy(logits, torch.cat([ys[i] for i in which]), reduction="none")
                rows = loss.split([len(ys[i]) for i in which])
                runner.c3p2_loss(rows, [spans[i] for i in which], checks_n, wire_n, 4).backward()
        for actual, target in zip(ddp.module.parameters(), reference.parameters(), strict=True):
            assert target.grad.norm() > 0 and (actual.grad - target.grad).abs().max().item() < 1e-5

        # Independently exercise the real AMP instrumentation and optimizer path.
        def scores(bundle, pairs):
            features, targets = zip(*pairs, strict=True)
            dense = F.cross_entropy(bundle.model(torch.cat(features)), torch.cat(targets), reduction="none")
            return (-dense).split([len(y) for y in targets])

        patch.setattr(neural_train, "_actor_scores", scores)
        release = []
        patch.setattr(runner, "_release_cuda_cache", lambda: release.append(True))
        batch = [(x, y, dict(span, bank="routing" if span["check_required"] else "retention"))
                 for x, y, span in zip(xs, ys, spans, strict=True)]
        baseline = None
        for step in (2, *GRAD_STEPS):
            model = nn.parallel.DistributedDataParallel(deepcopy(reference))
            bundle = SimpleNamespace(model=model, trainable=dict(model.named_parameters()),
                                     device=torch.device("cpu"), no_sync=model.no_sync)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-5, foreach=False)
            scaler = torch.amp.GradScaler("cpu", init_scale=8.)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
            metrics = runner._update(bundle, (opt, scaler, scheduler), batch, step)
            assert metrics["total_loss"] == pytest.approx(expected.detach().item(), rel=1e-6)
            params = torch.cat([p.detach().flatten() for p in model.parameters()])
            if step in GRAD_STEPS:
                for key, value in norms.items():
                    assert metrics[key] == pytest.approx(value, rel=1e-6)
                assert torch.equal(params, baseline)
            else:
                assert not set(norms).intersection(metrics)
                baseline = params
        assert len(release) == 5
        if rank == 0:
            def closed_output(*args, **kwargs):
                raise BrokenPipeError("timing output closed")
            patch.setattr(runner, "print", closed_output, raising=False)
        with pytest.raises(BrokenPipeError if rank == 0 else ValueError, match="timing output closed"):
            runner._phase_seconds("train", "setup", runner.time.perf_counter())
        assert training.gather(rank) == [0, 1, 2, 3]


def test_four_rank_gloo_global_loss_equivalence_and_bounded_norms(tmp_path):
    torch.multiprocessing.spawn(_gradient_worker, nprocs=4, args=(tmp_path / "gradient",))


class _Codec:
    """Intern prompts, keeping each BPE piece of the pinned actor sequence."""

    pad_token_id, eos_token_id = 0, 1

    def __init__(self, vocabulary):
        self.prompts = []
        self.actions, self.pieces = vocabulary

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        if text.startswith("M S"):
            self.prompts.append(text)
            return [len(self.prompts)]
        return self.actions[text]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(self.pieces[int(x)] for x in ids)


@pytest.fixture(scope="module")
def vocabulary(certified):
    # Only remap the vocabulary, preserving the tested lengths and decision indices.
    pieces = {0: "", 1: "", 2: "!", 3: " Y", 4: " Z", 1183: '["', **{v: k for k, v in VERBS.items()}}
    mapping = {i: i for i in (1183, *VERBS.values())}
    actions = {"": [], '["': [1183]}
    for rows in certified.rows.values():
        for r in rows:
            for turn in [r, *r.get("continuation", [])]:
                text = turn["action_text"]
                if text in actions:
                    continue
                actor = []
                for token in turn["actor_ids"][:-1]:
                    if token not in mapping:
                        i = len(mapping) + 100
                        assert i < 1183
                        mapping[token] = i
                        pieces[i] = certified.tokenizer.decode([token])
                    actor.append(mapping[token])
                assert "".join(pieces[i] for i in actor) == text
                actions[text] = actor
    return actions, pieces


class _Policy(nn.Module):
    """A public teacher with a trainable additive bias and a compactable tensor cache."""

    def __init__(self, codec):
        super().__init__()
        self.codec, self.head = codec, nn.Identity()
        self.adapters = nn.ModuleDict({k: nn.Embedding(1, 1200) for k in ("default", "reference")})
        nn.init.zeros_(self.adapters.default.weight)
        self.teacher = route_b_data.B1bPublicTeacher("hegel")
        self.bare_w = next(text for text in codec.actions if text.startswith('["W"'))
        self.mode = "teacher"

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=lambda: self.head)

    def forward(self, input_ids, *, use_cache, return_dict, position_ids, attention_mask,
                past_key_values=None):
        if past_key_values is None:
            actions = []
            for idx in input_ids.gather(1, attention_mask.long().argmax(1, keepdim=True)).flatten().tolist():
                prompt = self.codec.prompts[idx - 1]
                text = (self.bare_w if self.mode == "bare_always_w"
                        else data.format_check_action(prompt, self.teacher.act(prompt)))
                actor = list(frozen.encode_xpsr_action(self.codec, text))
                if text.startswith("CHECK"):
                    d = actor.index(1183) + 1
                    if self.mode == "invalid_prefix":
                        actor[0] = 2
                    elif self.mode == "invalid_verb":
                        actor[d] = 2
                    elif self.mode == "missing_opener":
                        actor[d - 1] = self.codec.eos_token_id
                    elif self.mode == "wrong_operand":
                        actor[d - 3] = 3 if self.codec.pieces[actor[d - 3]] == " Z" else 4
                    elif self.mode == "always_w":
                        actor[d] = VERBS["W"]
                actions.append(actor + [1] * (129 - len(actor)))
            past_key_values = torch.tensor(actions)
        targets = past_key_values.gather(1, position_ids)
        logits = F.one_hot(targets, 1200).float() * 10 + self.adapters.default.weight
        return SimpleNamespace(last_hidden_state=logits, past_key_values=past_key_values if use_cache else None)


def _bundle(vocabulary):
    codec = _Codec(vocabulary)
    model = _Policy(codec)
    params = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, params, codec, {"synthetic": True}, torch.float32)


def test_free_prefix_scoring_full_vocabulary_and_no_operand_spoiler(certified, vocabulary, worlds):
    bundle = _bundle(vocabulary)
    rows = certified.rows["standard_val_cubes"][:16]
    expected_nll = math.log1p(1199 * math.exp(-10))
    failure_nll = math.log(bundle.model.adapters.default.embedding_dim)
    invalid = ("invalid_prefix", "missing_opener", "bare_always_w")
    for mode in ("teacher", *invalid, "invalid_verb", "wrong_operand", "always_w"):
        bundle.model.mode = mode
        result = runner.score_c3p2_cubes_batched(bundle, rows)
        predictions = result["predictions"]
        assert result["prompts"] == len(predictions) == 16
        if mode in invalid:
            assert result["check_syntax_valid_rate"] == result["exact_operand_tuple_rate"] == 0
            assert result["prefix_errors"] == len(rows)
            assert result["decision_nll"] == pytest.approx(failure_nll)
            assert result["decision_nll"] > .65
            assert all(r["first_verb"] is None and not r["prefix_valid"] for r in predictions)
            assert all(r["decision_nll"] == failure_nll for r in predictions)
            assert all(r["probabilities"] == dict.fromkeys(VERBS, 1 / 1200) for r in predictions)
            continue
        assert result["check_syntax_valid_rate"] == 1.
        assert result["exact_operand_tuple_rate"] == (0. if mode == "wrong_operand" else 1.)
        assert all(len(r["generated_ids"]) == r["decision_token_index"] + 1 for r in predictions)
        if mode == "always_w":
            assert result["first_verb_accuracy"] == result["verb_acc_given_exact_operands"] == .5
            assert result["active_pin_sensitivity"] == result["alternate_pin_sensitivity"] == 0
        if mode == "invalid_verb":
            assert all(r["first_verb"] is None for r in predictions)
        if mode in ("teacher", "wrong_operand"):
            assert result["first_verb_accuracy"] == 1
        for p in predictions:
            wrong = mode == "invalid_verb" or (mode == "always_w" and p["verb"] != "W")
            assert p["decision_nll"] == pytest.approx(expected_nll + 10 * wrong, abs=1e-5)

    bundle.model.mode = "wrong_operand"
    orbit = [r for r in certified.rows["val_exec_subset"] if r["mode"] == "pin_orbit"]
    batch = [next(r for r in orbit if r["verb"] == verb) for verb in "WRO"]
    traces = []
    counts, _ = runner._rollout_batch_c3p2(bundle, batch, worlds, traces=traces)
    assert counts["deliveries"] == counts["episodes"] == 3
    assert counts["host_operand_interventions"] == counts["check_operand_exact"] == counts["check_syntax_errors"] == 0
    for row, trace in zip(batch, traces, strict=True):
        assert trace["turns"][0]["wire"] == json.loads(row["action_text"].split("\n")[1])


def test_fast_recovery_requires_exact_operands_and_verb(certified, vocabulary):
    bundle = _bundle(vocabulary)
    rows = [next(r for r in certified.rows["val_recovery_probes"] if r["recovery"] == k) for k in RECOVERY]
    cap = certified.report["fast_max_new_tokens"]
    for mode in ("teacher", "wrong_operand", "invalid_verb"):
        bundle.model.mode = mode
        scores = runner._score_recovery(bundle, rows, fast_max_new_tokens=cap)
        assert scores["by_class"] == dict.fromkeys(RECOVERY, float(mode == "teacher"))
        assert scores["first_verb_accuracy"] == float(mode != "invalid_verb")
        assert scores["exact_operand_tuple_rate"] == float(mode != "wrong_operand")
        assert all(len(p["generated_ids"]) == p["decision_token_index"] + 1 <= cap
                   for p in scores["predictions"])


def test_fast_full_parity_all_invariants(certified):
    fast, full = [], []
    for r in certified.rows["val_exec_subset"]:
        if r["mode"] != "pin_orbit":
            continue
        prompt = sha256(r["prompt_text"].encode()).hexdigest()
        line = r["action_text"].split("\n")[0]
        fast.append(dict(r, prompt_sha256=prompt, first_verb=r["verb"], check_line=line, decision_nll=0.))
        first = dict(prompt_sha256=prompt, full_first_verb=r["verb"], full_check_line=line,
                     full_decision_nll=.05, full_action_text=r["action_text"])
        full.append(dict(r, first=first))
    check = runner._verify_parity
    result = check(dict(predictions=fast), dict(trajectories=full))
    assert result["parity_count"] == 96 and result["decision_nll_abs_diff_max"] == .05
    assert result["check_line_parity"] == result["first_verb_parity"] == 1.
    cosmetic = dict(full[0], first=dict(full[0]["first"], full_check_line=fast[0]["check_line"] + " "))
    result = check(dict(predictions=fast), dict(trajectories=[cosmetic, *full[1:]]))
    assert result["check_line_parity"] == 95 / 96 and result["first_verb_parity"] == 1.
    for verb in (None, "X", ""):
        both = dict(full[0], first=dict(full[0]["first"], full_first_verb=verb))
        with pytest.raises(ValueError):
            check(dict(predictions=[dict(fast[0], first_verb=verb), *fast[1:]]),
                  dict(trajectories=[both, *full[1:]]))
    for change in (dict(full_first_verb=None), dict(full_first_verb="S"), dict(prompt_sha256="wrong"),
                   dict(full_decision_nll=-1.), dict(full_decision_nll=math.inf),
                   dict(full_decision_nll=math.nan), dict(full_decision_nll=.0500001)):
        altered = dict(full[0], first=dict(full[0]["first"], **change))
        with pytest.raises(ValueError):
            check(dict(predictions=fast), dict(trajectories=[altered, *full[1:]]))
    for subset in (full[1:], [full[1], *full[1:]]):
        with pytest.raises(ValueError):
            check(dict(predictions=fast), dict(trajectories=subset))


def test_unresolved_attempt_cap_uses_frozen_bare_terminal(certified, worlds, monkeypatch):
    row = next(r for r in certified.rows["val_exec_subset"] if r["mode"] == "ordinary" and r["t"] == 5)
    calls = []

    def inspect_only(bundle, prompts, *, max_new_tokens):
        prompt, = prompts
        assert data.requires_check_prefix(prompt) and max_new_tokens == 128
        raw = data.format_check_action(prompt, ["I", "T"])
        return [SimpleNamespace(text=raw, stop_reason="eos")]

    def terminal(bundle, prompts):
        calls.extend(prompts)
        return [["A"]]

    monkeypatch.setattr(neural_train, "xpsr_generate_batch", inspect_only)
    monkeypatch.setattr(neural_train, "xpsr_choose_terminal_sa_batch", terminal)
    traces = []
    counts, _ = runner._rollout_batch_c3p2(None, [dict(row, mode="ordinary_probe")], worlds, traces=traces)
    assert len(calls) == counts["attempt_cap_terminal_constraints"] == 1
    assert counts["total_turns"] == MAX_ATTEMPTS_PER_EPISODE + 1
    assert counts["check_required_turns"] == MAX_ATTEMPTS_PER_EPISODE
    assert counts["syntax_errors"] == counts["integrity_errors"] == counts["host_operand_interventions"] == 0
    last = traces[0]["turns"][-1]
    assert last["constrained"] and not last["check_required"] and last["wire"] == ["A"]


def _source(root, vocabulary):
    bundle = _bundle(vocabulary)
    path = root / "models" / "hegel" / "adapter.pt"
    parent = root / "xpsr96_route_b_gpu_hours.json"
    digest = training.weights_sha256(bundle.trainable)
    stamp = dict(protocol=route_b_protocol.ROUTE_B_PROTOCOL, ledger_id="test-route-b", arm="hegel",
                 adapter_sha256=digest, digests=bundle.digests, synthetic=True, checkpoint_role="synthetic")
    route_b_runner._save_adapter(bundle, path, stamp)
    event = dict(stage="sft", status="completed", world_size=4, arm="hegel", ledger_id=stamp["ledger_id"],
                 metadata=dict(adapter_sha256=digest))
    training.write_json(parent, dict(protocol=stamp["protocol"], ledger_id=stamp["ledger_id"], events=[event]))
    return parent, path, digest


@pytest.mark.parametrize("fault", ["missing_bank", "checkpoint", "dangling_symlink"])
def test_training_preflight_does_not_consume_attempt(tmp_path, certified, vocabulary, monkeypatch, fault):
    parent, adapter, digest = _source(tmp_path / "source", vocabulary)
    out = tmp_path / "campaign"
    bundle = _bundle(vocabulary)
    ledger = protocol.RouteCC3P2Ledger(out / protocol.ROUTE_C_C3P2_LEDGER_NAME, synthetic=True)
    with ledger.stage("canary", source_adapter_sha256=digest, source_parent_ledger_sha256=_sha(parent),
                      cpu_certificate_sha256=_sha(certified.directory / CERT_NAME)) as ticket:
        ticket["metadata"] = _quote
    before = ledger.path.read_bytes()
    directory = certified.directory
    destination = out / "models" / "hegel_c3p2"
    destination.parent.mkdir()
    if fault == "checkpoint":
        destination.mkdir()
    elif fault == "dangling_symlink":
        destination.symlink_to(tmp_path / "absent")
    else:
        directory = tmp_path
        (directory / CERT_NAME).write_bytes((certified.directory / CERT_NAME).read_bytes())
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", lambda v: [v] * 4)
    with pytest.raises((FileExistsError, ValueError, FileNotFoundError)):
        runner.run_c3p2_stage("train", out_dir=out, datasets_dir=directory, parent_ledger=parent,
                              source_adapter=adapter, bundle=bundle, synthetic=True)
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["train"].exists()


DIAG_FILES = [PREFIX + k + ".json" for k in (
    "train_ref_eval", "standard_val_eval", "reordered_val_eval", "recovery_probes_eval", "diag_gate_receipt")]
EXEC_FILES = [PREFIX + k + ".json" for k in ("exec_ordinary_shard", "exec_orbit_shard", "eval_report")]


def test_bare_always_w_canary_reprices_and_restores_frozen_adapter(certified, vocabulary, monkeypatch):
    bundle = _bundle(vocabulary)
    bundle.model.mode = "bare_always_w"
    bundle.model.eval()
    frozen_weights = {k: p.detach().clone() for k, p in bundle.trainable.items()}
    rng = torch.get_rng_state().clone()
    report = dict(synthetic=True, setup_seconds=2., fast_max_new_tokens=certified.report["fast_max_new_tokens"],
                  source_adapter_sha256=training.weights_sha256(bundle.trainable))
    clock = SimpleNamespace(now=0.)

    # Give the two update types distinct, deterministic costs without requiring a process group.
    def update(bundle, optim, batch, step):
        with torch.no_grad():
            for p in bundle.trainable.values():
                p.add_(torch.rand_like(p))
                p.grad = torch.ones_like(p)
        clock.now += 9. if step == 1 else 1.
        return dict(step=step)

    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(runner, "_update", update)
    runner._canary(bundle, certified.banks, report)
    assert torch.equal(torch.get_rng_state(), rng)
    assert training.weights_sha256(bundle.trainable) == report["source_adapter_sha256"]
    assert all(torch.equal(p, frozen_weights[k]) and p.grad is None for k, p in bundle.trainable.items())
    assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
    assert report["benchmark_recovery_by_class"] == dict.fromkeys(RECOVERY, 0.)
    assert report["benchmark_exec"]["counts"]["integrity_errors"] == 0
    for trace in report["benchmark_exec"]["trajectories"]:
        assert trace["turns"][0]["raw_text"] == bundle.model.bare_w
        if trace["mode"] == "pin_orbit":
            assert trace["first"]["full_first_verb"] is None
            assert trace["first"]["full_decision_nll"] == math.log(1200)
    assert report["benchmark_grad_step_seconds"] == 9.
    assert report["benchmark_plain_step_seconds"] == 1.
    assert report["projected_update_seconds"] == 5 * 9. + 251
    assert report["train_proj_gpu_h"] == pytest.approx((2 + 30 + 5 * 9 + 251) / 900)
    prices = protocol.c3p2_repricing(clock.now / 900, report["train_proj_gpu_h"],
                                     report["diag_eval_proj_gpu_h"], report["exec_eval_proj_gpu_h"])
    assert prices["repricing_passed"] and 0 < prices["total_proj_gpu_h"] <= 3.5


def _rehearsal_worker(rank, root, directory, vocabulary, source_digest):
    with _gloo(rank, root / "rehearsal"), pytest.MonkeyPatch.context() as patch:
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == 4
        _guard_dev(patch)
        out = root / "campaign"
        source = root / "source"
        fast_cap = json.loads((directory / CERT_NAME).read_bytes())["fast_max_new_tokens"]
        publication_order, observed = [], defaultdict(list)
        publish, decode = runner._publish_once, runner._decode_decisions

        def observe_publication(path, record):
            publish(path, record)
            if path.name in DIAG_FILES + EXEC_FILES:
                # Read each artifact immediately to catch incomplete publication.
                assert json.loads(path.read_bytes())["ledger_id"] == record["ledger_id"]
                publication_order.append(path.name)

        def observe_decoding(bundle, prompts, labels, *, max_new_tokens, fast):
            if stage == "diag_eval":
                assert fast and max_new_tokens == fast_cap
            observed[stage, fast].append(list(prompts))
            return decode(bundle, prompts, labels, max_new_tokens=max_new_tokens, fast=fast)

        patch.setattr(runner, "_publish_once", observe_publication)
        patch.setattr(runner, "_decode_decisions", observe_decoding)
        for stage in STAGES:
            # A new model each time forces a real checkpoint restore before evaluation.
            bundle = _bundle(vocabulary)
            assert bundle.ddp is not None and bundle.device.type == "cpu"
            report = runner.run_c3p2_stage(
                stage, out_dir=out, datasets_dir=directory, bundle=bundle, synthetic=True,
                parent_ledger=source / "xpsr96_route_b_gpu_hours.json",
                source_adapter=source / "models" / "hegel" / "adapter.pt")
            assert report["world_size"] == 4 and report["simulated"] and report["gpu_count"] == 0
            assert report["runtime_config"]["rloo_updates"] == 0
            assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
            assert neural_train._DEADLINE.get() is None
            if stage == "canary":
                assert report["adapter_sha256"] == source_digest
                assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
                assert report["repricing_passed"] and report["total_proj_gpu_h"] <= 3.5
                grad = report["benchmark_grad_step_seconds"]
                plain = report["benchmark_plain_step_seconds"]
                assert grad > 0 and plain > 0
                assert report["benchmark_update_seconds"] == pytest.approx(grad + 7 * plain)
                assert report["projected_update_seconds"] == pytest.approx(5 * grad + 251 * plain)
                assert report["benchmark_cube_prompts"] == 96 and report["benchmark_recovery_prompts"] == 16
                assert report["benchmark_recovery_by_class"] == dict.fromkeys(RECOVERY, 1.)
                assert Counter(r["mode"] for r in report["benchmark_exec"]["trajectories"]) == dict(
                    ordinary_probe=8, recovery=4, pin_orbit=4)
                assert report["settlement_margin_seconds"] == 30
                assert report["total_proj_gpu_h"] == pytest.approx(
                    report["gpu_hours"] + report["train_proj_gpu_h"] +
                    report["diag_eval_proj_gpu_h"] + report["exec_eval_proj_gpu_h"])
                assert not (out / "models" / "hegel_c3p2").exists()
                fast = observed[stage, True]
                assert [len(b) for b in fast] == [8, 8, 8, 4]
                assert {memory.decode_prompt(p)["t"] for b in fast[:3] for p in b} == {5, 6}
            elif stage == "train":
                assert report["adapter_sha256"] != source_digest
            elif stage == "diag_eval":
                assert report["p2_g1"]["passed"]
                if rank == 0:
                    assert publication_order == DIAG_FILES
                assert not any((out / name).exists() for name in EXEC_FILES)
            elif rank == 0:
                assert publication_order == DIAG_FILES + EXEC_FILES
            training.barrier()
        # The matched 96 prompts use precisely the same width, rank and order at both stages.
        rows = json.loads(data.c3p2_dataset_path(directory, "val_exec_subset").read_bytes())["rows"]
        prompts = [r["prompt_text"] for r in rows if r["mode"] == "pin_orbit"][rank::4]
        expected = [prompts[i:i + 4] for i in range(0, len(prompts), 4)]
        fast = observed["diag_eval", True]
        assert Counter(map(len, fast)) == {4: 6, 8: 113}
        assert not observed["diag_eval", False]
        probes = json.loads(data.c3p2_dataset_path(directory, "val_recovery_probes").read_bytes())["rows"]
        assert [p for batch in fast[-8:] for p in batch] == [r["prompt_text"] for r in probes[rank::4]]
        assert [b for b in fast if len(b) == 4] == expected == observed["exec_eval", False]


def _check_updates(stamp):
    assert stamp["completed_updates"] == 256 and stamp["rows_seen"] == 8192
    assert stamp["micro_batch_size"] == 4 and stamp["optimizer"] == "AdamW"
    log = stamp["updates_log"]
    assert len(log) == 256
    assert Counter(r["global_check_rows"] for r in log) == {24: 128, 32: 128}
    for step, update in enumerate(log, 1):
        assert update["step"] == step and update["decision_rows"] == 32
        assert update["overflow_skips"] == 0 and update["global_wire_tokens"] > 32
        assert update["lr"] == pytest.approx(5e-5 * protocol.c3p2_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(
            .35 * update["check_loss"] + .40 * update["verb_ce"] + .25 * update["wire_ce"])
        assert set(update["check_field_ce"]) == set(FIELDS)
        assert set(update["recovery_ce_by_class"]) == set(RECOVERY)
        assert all((v is None) == (update["global_check_rows"] == 32)
                   for v in update["recovery_ce_by_class"].values())
        for key in ("routing_only_verb_ce", "full_command_ce", "wire_ce"):
            assert 0 < update[key] < math.inf
        for key in ("check_grad_norm", "verb_grad_norm", "wire_grad_norm"):
            if step in GRAD_STEPS:
                assert 0 < update[key] < math.inf
            else:
                assert key not in update


def test_four_rank_gloo_end_to_end_campaign_and_immutable_diagnostics(tmp_path, certified, vocabulary):
    parent, adapter, source_digest = _source(tmp_path / "source", vocabulary)
    original = {p: p.read_bytes() for p in (parent, adapter, adapter.with_name("xpsr96_adapter.json"))}
    torch.multiprocessing.spawn(_rehearsal_worker, nprocs=4,
                                args=(tmp_path, certified.directory, vocabulary, source_digest))
    assert all(p.read_bytes() == raw for p, raw in original.items())
    out = tmp_path / "campaign"
    ledger = protocol.RouteCC3P2Ledger(out / protocol.ROUTE_C_C3P2_LEDGER_NAME, synthetic=True)
    state = ledger.verify_no_overruns()
    assert state["source_adapter_sha256"] == source_digest
    assert state["source_parent_ledger_sha256"] == _sha(parent)
    assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT_NAME)
    assert state["implementation_files_sha256"] == protocol.current_implementation_files_sha256()
    assert [e["stage"] for e in state["events"]] == list(STAGES)
    assert all(e["status"] == "completed" and 0 < e["wall_seconds"] <= e["wall_allowance"]
               for e in state["events"])
    assert state["total_spent"] == math.fsum(e["wall_seconds"] / 900 for e in state["events"]) <= 3.5
    canary, train, diag, execution = [e["metadata"] for e in state["events"]]
    assert canary["repricing_passed"]
    dest = out / "models" / "hegel_c3p2"
    payload = torch.load(dest / "adapter.pt", map_location="cpu", weights_only=True)
    stamp = payload["metadata"]
    assert stamp == json.loads((dest / "xpsr96_adapter.json").read_bytes())
    assert training.weights_sha256(payload["weights"]) == stamp["adapter_sha256"] != source_digest
    assert stamp["adapter_sha256"] == train["adapter_sha256"]
    _check_updates(stamp)
    receipt = json.loads(ledger.receipt_path.read_bytes())
    assert _sha(ledger.receipt_path) == diag["diag_gate_receipt_sha256"]
    assert protocol.verify_c3p2_diag_receipt(receipt, ledger.key_path)
    assert receipt["p2_g1_passed"] is diag["p2_g1_passed"] is True
    assert receipt["file_sha256s"] == {name: _sha(out / name) for name in DIAG_FILES[:-1]}
    assert receipt["dataset_sha256s"] == {k: bank["dataset_sha256"] for k, bank in certified.banks.items()}
    for name, size in zip(DIAG_FILES[:-1], (384, 1536, 1536, 256), strict=True):
        scores = json.loads((out / name).read_bytes())
        assert scores["adapter_sha256"] == stamp["adapter_sha256"]
        assert scores["ledger_id"] == state["ledger_id"]
        assert scores["prompts"] == len(scores["predictions"]) == size
        assert scores["exact_operand_tuple_rate"] == scores["check_syntax_valid_rate"] == 1.
        assert scores["field_accuracy"] == dict.fromkeys(FIELDS, 1.)
        assert scores["first_verb_accuracy"] == scores["verb_acc_given_exact_operands"] == 1.
        assert 0 <= scores["decision_nll"] <= .5 and scores["prefix_errors"] == 0
        assert scores["fast_max_new_tokens"] == certified.report["fast_max_new_tokens"]
        assert all(p["first_verb"] == p["verb"] and len(p["generated_ids"]) == p["decision_token_index"] + 1
                   for p in scores["predictions"])
        if size == 256:
            assert scores["by_class"] == dict.fromkeys(RECOVERY, 1.)
            assert scores["cube_batch_size"] == 8
        else:
            assert scores["active_pin_sensitivity"] == scores["alternate_pin_sensitivity"] == 1.
            unique = scores["unique_prompt_summary"]
            assert unique["unique_prompts"] + unique["duplicate_prompts"] == size
    report_path = out / EXEC_FILES[-1]
    report = json.loads(report_path.read_bytes())
    assert _sha(report_path) == execution["report_sha256"]
    for name, episodes in zip(EXEC_FILES[:-1], (192, 96), strict=True):
        shard = json.loads((out / name).read_bytes())
        assert report["file_sha256s"][name] == _sha(out / name)
        assert shard["counts"]["episodes"] == episodes
        assert shard["ledger_id"] == state["ledger_id"]
    metrics = report["exec_val"]
    assert metrics["episodes"] == metrics["deliveries"] == 288
    assert metrics["exec_valid_rate"] == metrics["syntax_valid_rate"] == 1.
    assert metrics["discovery_lift_rate"] == metrics["check_operand_exact_rate"] == 1.
    assert metrics["host_operand_interventions"] == metrics["unsafe_expired_attempts"] == 0
    assert metrics["integrity_errors"] == metrics["stale_deployments"] == metrics["check_syntax_errors"] == 0
    assert metrics["first_verb_parity"] == metrics["check_line_parity"] == 1.
    assert metrics["parity_count"] == len(metrics["parity_pairs"]) == 96
    assert metrics["decision_nll_abs_diff_max"] <= .05
    assert report["p2_g1"]["passed"] and report["p2_g2"]["passed"]
    assert report["p2_g3"] == "ADVANCE_TO_3ARM_C2"
    assert report["p2_g3"] in report_path.with_suffix(".md").read_text()
