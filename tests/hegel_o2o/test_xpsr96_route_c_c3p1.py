"""CPU custody, exact supervision, accounting and four-rank rehearsal for C3-P1."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import fcntl
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    domain_views, families, memory, neural_data, neural_eval, neural_protocol as frozen,
    neural_train, route_b_data, route_b_protocol, route_b_runner, route_c_data as data,
    route_c_protocol as protocol, route_c_runner as runner, teachers,
)
from hegel_o2o.cross_domain_revision.neutral_env import common_prefix, run_episode
from hegel_o2o.cross_domain_revision.types import DOMAINS, H, SHOCKS


VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)
RECOVERY = dict(rejected_wrong_payload_valid_support="W",
                rejected_expired_write_no_support="O",
                accepted_bare_w_alt_valid="R",
                accepted_w_active_valid="S")
BINDING = dict(source_adapter_sha256="a" * 64, source_parent_ledger_sha256="b" * 64,
               cpu_certificate_sha256="c" * 64)
CERT_NAME = "xpsr96_route_c_c3p1_cpu_certificate.json"
MASKS = set(product((0, 1), repeat=4))
VAL = "xpsr_train_c3p1_val"


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or
                 Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    directory = tmp_path_factory.mktemp("c3p1")
    certificate = directory / CERT_NAME
    data.certify_route_c_c3p1_cpu(model, out_path=certificate, datasets_dir=directory)
    report = json.loads(certificate.read_bytes())
    banks = data.load_c3p1_datasets(directory, report)
    return SimpleNamespace(report=report, banks=banks, directory=directory,
                           tokenizer=frozen.load_xpsr_tokenizer(model))


@pytest.fixture(scope="module")
def train_worlds():
    # B1b performs its own CPU custody check when rebuilding the optimization population.
    return {w.world_id: w for w in route_b_data.generate_b1b_train_worlds(64, 1001)}


def test_pinned_layout_certificate_and_manifest_integrity(certified):
    tok, cert = certified.tokenizer, certified.report
    released = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / CERT_NAME
    assert released.read_bytes() == (certified.directory / CERT_NAME).read_bytes()
    assert sha256(released.read_bytes()).hexdigest() == runner.CPU_CERTIFICATE_SHA256
    assert cert["passed"] and cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == frozen.PINNED_QWEN3_4B_ASSET_SHA256
    assert len(cert["tokenizer"]["asset_sha256"]) == 6
    layout = data.verify_decision_token_layout(tok)
    assert layout["decision_token_index"] == 1 and layout["verb_token_ids"] == VERBS
    assert tuple(layout["shared_prefix"]) == (1183,)
    assert tok.decode([1183]) == '["'
    for verb, token in VERBS.items():
        assert tok.decode([token]) == verb
    assert cert["decision_token_index"] == 1 and cert["verb_token_ids"] == VERBS
    assert set(certified.banks) == {
        "train", "train_ref_cubes", "standard_val_cubes", "reordered_val_cubes", "val_exec_subset"}
    for name, bank in certified.banks.items():
        assert bank["dataset_sha256"] == cert["datasets"][name]["dataset_sha256"]
        assert bank["decision_token_index"] == 1 and bank["verb_token_ids"] == VERBS
        assert tuple(bank["shared_prefix"]) == (1183,)
        for row in bank["rows"]:
            if "prompt_text" in row:
                prefix = frozen.encode_xpsr_prompt(tok, row["prompt_text"])[1]
                assert 0 < len(prefix) <= frozen.MAX_MODEL_WINDOW - frozen.MAX_NEW_TOKENS
                actor = frozen.encode_xpsr_action(tok, row["action_text"])
                assert actor[:2] == (1183, VERBS[row["verb"]])
                assert len(actor) <= frozen.MAX_NEW_TOKENS
    forged = deepcopy(cert)
    forged["datasets"]["reordered_val_cubes"]["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        data.load_c3p1_datasets(certified.directory, forged)


def test_fresh_custody_and_train_only_evaluation(certified, train_worlds):
    val = data.generate_c3p1_val_worlds(16, 2002)
    world_ids = {w.world_id for w in val}
    assert len(world_ids) == len(val) == 192
    assert Counter((w.domain, w.shock) for w in val) == dict.fromkeys(product(DOMAINS, SHOCKS), 16)
    assert len({w.parent_id for w in val}) == 48
    for w in val:
        assert w.split == VAL and w.parent_id.startswith("train-c3p1-val-2002-")
        assert w.world_id.startswith(w.parent_id)
        assert len(set(w.spec.alphabet)) == 4
        assert set(w.spec.alphabet) <= set("ABCDEFGHJKLMNPQRSTUVWXYZ")
        assert len(set(w.spec.display_ids)) == 4
        assert all(len(s) == 2 and s.isdigit() for s in w.spec.display_ids)

    # No evaluation uses these records. Compare immutable identity fields only.
    dev = families.generate_xpsr96_worlds()
    overlap = certified.report["custody"]["overlap"]
    for name, prior in (("route_a", families.generate_train_worlds(32, 1001)),
                        ("b1b", train_worlds.values()), ("dev", dev)):
        assert world_ids.isdisjoint(w.world_id for w in prior)
        assert {w.parent_id for w in val}.isdisjoint(w.parent_id for w in prior)
        for key in (lambda w: w.spec.alphabet, lambda w: w.spec.display_ids, lambda w: w.spec.graph.ids):
            assert {key(w) for w in val}.isdisjoint(key(w) for w in prior)
        assert {w.spec.parameter_key for w in val}.isdisjoint(w.spec.parameter_key for w in prior)
        assert overlap[f"{name}_parameter_key"] == 0
        for domain, key in (("D1", "units"), ("D2", "units"), ("D1", "parameters"),
                            ("D3", "parameters")):
            fresh = {x for w in val if w.domain == domain for x in getattr(w.spec, key)}
            assert fresh.isdisjoint(x for w in prior if w.domain == domain for x in getattr(w.spec, key))
            assert overlap[f"{name}_{domain}_{key}"] == 0
    for name, bank in certified.banks.items():
        training_set = name in ("train", "train_ref_cubes")
        assert {r["split"] for r in bank["rows"]} == {"xpsr_train_b1b" if training_set else VAL}
        assert all(r["world_id"] in (train_worlds if training_set else world_ids) for r in bank["rows"])
    train_prompts = {r["prompt_text"] for r in certified.banks["train"]["rows"]}
    for name in ("standard_val_cubes", "reordered_val_cubes"):
        assert train_prompts.isdisjoint(r["prompt_text"] for r in certified.banks[name]["rows"])


def test_fresh_d2_bags_on_frozen_host_and_tokenizer(certified):
    worlds = [w for w in data.generate_c3p1_val_worlds() if w.domain == "D2"]
    assert len(worlds) == 64
    teacher = route_b_data.B1bPublicTeacher("hegel")
    audit = neural_data._TokenAudit(certified.tokenizer)
    for world in worlds:
        env = data.NeutralRevisionEnv(world)
        for _ in range(H):
            # The frozen episode helper fails on any host rejection or delivery failure.
            for turn in route_b_data._episode(env, teacher):
                view = memory.decode_prompt(turn["prompt_text"])
                assert tuple(view["units"]) == world.spec.units
                if view["scope"] != "-":
                    assert all(name.startswith(world.spec.units) for _, name in view["query"][0])
                audit.add(turn)
        assert len(env.outcomes) == H
    assert certified.report["preflight"]["prompt_overflows"] == 0
    assert certified.report["preflight"]["action_overflows"] == 0


def _assert_cubes(rows, anchors_per_cell):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
        active, alternate, *_ = r["flips"]
        assert r["verb"] == ("W" if not active else "O" if alternate else "R")
        if r["verb"] == "R":
            assert json.loads(r["action_text"])[2] == 1 - r["bound"]
    cells = Counter()
    for cube in groups.values():
        assert len(cube) == 16 and {tuple(r["flips"]) for r in cube} == MASKS
        assert len({(r["world_id"], r["t"]) for r in cube}) == 1
        assert Counter(r["verb"] for r in cube) == dict(W=8, R=4, O=4)
        cells[cube[0]["domain"], cube[0]["t"]] += 1
    assert cells == dict.fromkeys(product(DOMAINS, (5, 6)), anchors_per_cell)


def _historical_w(env, *, wrong=False):
    scope = env.scope
    record = next(rec for rec in reversed(env.certificates) if (rec.scope == scope) != wrong)
    return env.step(["W", scope, domain_views.ast_to_wire(record.ast)])


def test_all_training_labels_and_clean_recoveries_on_the_frozen_host(certified, train_worlds):
    rows = certified.banks["train"]["rows"]
    assert len(rows) == 4096
    assert Counter(r["bank"] for r in rows) == dict(routing=3072, recovery=512, retention=512)
    routing = [r for r in rows if r["bank"] == "routing"]
    _assert_cubes(routing, 32)
    assert len({train_worlds[r["world_id"]].parent_id for r in routing}) == 192
    assert Counter((r["domain"], r["t"], train_worlds[r["world_id"]].spec.b) for r in routing
                   ) == dict.fromkeys(product(DOMAINS, (5, 6), (0, 1)), 256)
    recovery = [r for r in rows if r["bank"] == "recovery"]
    assert Counter(r["recovery"] for r in recovery) == dict.fromkeys(RECOVERY, 128)
    for category in RECOVERY:
        subset = [r for r in recovery if r["recovery"] == category]
        assert sorted(Counter(r["domain"] for r in subset).values()) == [42, 43, 43]
        if RECOVERY[category] in ("O", "R"):
            assert {r["t"] for r in subset} == {5, 6, 7}
    retention = [r for r in rows if r["bank"] == "retention"]
    assert sorted(Counter(r["domain"] for r in retention).values()) == [170, 171, 171]
    assert {(r["phase"], r["verb"]) for r in retention} == {
        ("probe", "O"), ("lift", "L"), ("post_probe", "W"), ("post_r", "W"),
        ("legacy", "S"), ("confounded", "A")}

    @lru_cache(None)
    def clean(world_id, t):
        return common_prefix(train_worlds[world_id], t)

    labels = {}
    for r in rows:
        assert r["is_decision_row"] is True and r["decision_token_index"] == 1
        action = json.loads(r["action_text"])
        assert action[0] == r["verb"]
        assert labels.setdefault(r["prompt_text"], action) == action
        unresolved = r["bank"] == "recovery" and r["t"] == 7
        env = clean(r["world_id"], 5 if unresolved else r["t"])
        env = neural_data._flip_history(env, r["flips"]) if r.get("flips") else deepcopy(env)
        if r["bank"] == "recovery":
            assert r["failed_t5"] is unresolved
            category = r["recovery"]
            assert r["verb"] == RECOVERY[category]
            if unresolved:
                assert _historical_w(env).accepted == (r["verb"] == "R")
                assert not env.step(["S"]).episode.delivery
                assert run_episode(env, teachers.HegelPublicTeacher()).delivery
                assert env.t == 7
            assert _historical_w(env, wrong=category == "rejected_wrong_payload_valid_support"
                                 ).accepted == category.startswith("accepted")
        elif r["bank"] == "retention":
            if r["phase"] == "confounded":
                env.confounded = True
                assert env.step(["O", env.scope, 0]).accepted
            elif r["phase"] in ("lift", "post_probe", "post_r"):
                before = ["R", env.scope, 1 - env.bound[env.scope]] if r["phase"] == "post_r" else [
                    "O", env.scope, 1]
                assert env.step(before).accepted
        assert env.prompt("hegel") == r["prompt_text"]
        result = env.step(action)
        assert result.accepted
        if r["bank"] == "recovery":
            for turn in r["continuation"]:
                assert result.episode is None and env.prompt("hegel") == turn["prompt_text"]
                result = env.step(json.loads(turn["action_text"]))
                assert result.accepted
            assert result.episode.delivery and result.episode.commands[-1].verb == "S"


def test_two_exact_epochs_of_intact_counterfactual_updates(certified):
    rows = certified.banks["train"]["rows"]
    epochs = []
    for epoch in (0, 1):
        batches = data.make_c3p1_epoch_batches(rows, epoch, 1001)
        assert batches == data.make_c3p1_epoch_batches(rows, epoch, 1001)
        assert len(batches) == 128
        assert Counter(id(r) for batch in batches for r in batch) == Counter(map(id, rows))
        counts = Counter()
        for batch in batches:
            assert len(batch) == sum(r["is_decision_row"] for r in batch) == 32
            cubes = Counter(r["group_id"] for r in batch if r["bank"] == "routing")
            counts[len(cubes)] += 1
            assert set(cubes.values()) == {16}
            if len(cubes) == 1:
                assert sum(r["bank"] == "retention" for r in batch) == 8
                assert Counter(r["recovery"] for r in batch if r["bank"] == "recovery") == dict.fromkeys(
                    RECOVERY, 2)
        assert counts == {1: 64, 2: 64}
        epochs.append(batches)
    assert epochs[0] != epochs[1]


def test_unrestricted_public_semantics_and_layout_shortcut(certified):
    ref, original, reordered = (certified.banks[name]["rows"] for name in (
        "train_ref_cubes", "standard_val_cubes", "reordered_val_cubes"))
    _assert_cubes(ref, 4)
    _assert_cubes(original, 16)
    _assert_cubes(reordered, 16)
    assert len(ref) == 384 and len(original) == len(reordered) == 1536
    assert {r["prompt_text"] for r in ref} <= {
        r["prompt_text"] for r in certified.banks["train"]["rows"] if r["bank"] == "routing"}
    assert Counter((r["domain"], r["t"], r["bound"]) for r in reordered) == dict.fromkeys(
        product(DOMAINS, (5, 6), (0, 1)), 128)

    def key(row):
        return row["world_id"], row["t"], tuple(row["flips"])

    teacher = teachers.HegelPublicTeacher()
    expected = {key(r): r["verb"] for r in original}
    assert len(expected) == len(original)
    assert {key(r): r["verb"] for r in reordered} == expected
    assert len({r["parent_id"] for r in original}) == 48
    for rows in (original, reordered):
        hits = 0
        for r in rows:
            prompt = r["prompt_text"]
            view = memory.decode_prompt(prompt)
            assert view["bound"][view["scope"]] == r["bound"]
            assert teacher.act(prompt) == json.loads(r["action_text"])
            hits += data.position_only(prompt) == r["verb"]
        if rows is original:
            assert hits == len(rows)
        else:
            assert hits / len(rows) <= .55
            assert len({tuple(memory.decode_prompt(r["prompt_text"])["slots"]) for r in rows}) > 2


def test_slot_name_control_is_id_blind_and_matches_the_audit(certified):
    for name, correct, sensitivity in (("standard_val_cubes", 1536, 1.),
                                       ("reordered_val_cubes", 1184, 52 / 96)):
        hits = 0
        for row in certified.banks[name]["rows"]:
            prompt = row["prompt_text"]
            prediction = data.slot_name_id_blind(prompt)
            hits += prediction == row["verb"]
            header, body = prompt.split("\n")
            view = json.loads(body)
            for dep_id in view.pop("ids"):
                header = header.replace(dep_id + "=", "?=")
            assert data.slot_name_id_blind(header + "\n" + json.dumps(view)) == prediction
        assert hits == correct
        assert certified.report["datasets"][name]["slot_name_id_blind"] == dict(
            accuracy=correct / 1536, active_sensitivity=sensitivity, alternate_sensitivity=sensitivity)


def test_fixed_execution_subset_and_exact_parity_population(certified):
    ordinary, orbit = ([r for r in certified.banks["val_exec_subset"]["rows"] if r["mode"] == mode]
                       for mode in ("ordinary", "pin_orbit"))
    assert len(ordinary) == 192 and len(orbit) == 96
    assert len({r["world_id"] for r in ordinary}) == 24
    assert Counter((r["domain"], r["shock"], r["t"]) for r in ordinary) == dict.fromkeys(
        product(DOMAINS, SHOCKS, range(H)), 2)
    for domain in DOMAINS:
        assert len({r["parent_id"] for r in ordinary if r["domain"] == domain}) == 2
    _assert_cubes(orbit, 1)
    standard = {r["prompt_text"]: r["verb"] for r in certified.banks["standard_val_cubes"]["rows"]}
    assert all(standard[r["prompt_text"]] == r["verb"] for r in orbit)


def test_balanced_paired_diagnostic_cubes(certified):
    subset = data.diagnostic_cubes(certified.banks)
    assert subset == data.diagnostic_cubes(certified.banks)
    assert subset["train_ref"] == certified.banks["train_ref_cubes"]["rows"]
    assert len(subset["train_ref"]) == 384
    standard, reordered = subset["standard_val"], subset["reordered_val"]
    for rows, field in ((standard, "b"), (reordered, "bound")):
        assert len(rows) == 576
        _assert_cubes(rows, 6)
        assert Counter(r["shock"] for r in rows) == dict.fromkeys(SHOCKS, 144)
        assert Counter((r["domain"], r["t"], r[field]) for r in rows) == dict.fromkeys(
            product(DOMAINS, (5, 6), (0, 1)), 48)
        for domain in DOMAINS:
            parents = {r["parent_id"] for r in rows if r["domain"] == domain}
            assert len(parents) == 6
            assert all({r["t"] for r in rows if r["parent_id"] == p} == {5, 6} for p in parents)
    assert list(map(runner._orbit_key, standard)) == list(map(runner._orbit_key, reordered))
    assert {r["prompt_text"] for r in certified.banks["val_exec_subset"]["rows"]
            if r["mode"] == "pin_orbit"} <= {r["prompt_text"] for r in standard}


def test_execution_rejects_changed_specs_even_with_same_ids(certified, monkeypatch):
    bank = certified.banks["val_exec_subset"]
    world, *others = data.generate_c3p1_val_worlds()
    altered = replace(world, spec=replace(world.spec, salt=world.spec.salt + 1))
    monkeypatch.setattr(data, "generate_c3p1_val_worlds", lambda: (altered, *others))
    with pytest.raises(ValueError, match="certified validation population"):
        runner._execution_worlds(bank)


def test_frozen_schedule_every_update():
    assert protocol.ROUTE_C_C3P1_PROTOCOL == "xpsr96_route_c_c3p1_v1"
    assert protocol.ROUTE_C_C3P1_SCHEDULE == dict(
        lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=192, updates=256, rows=4096,
        epochs=2, batch_size=32, decision_weight=.5, full_weight=.5, max_grad_norm=1., precision="fp16")
    for step in range(1, 257):
        expected = step / 16 if step <= 16 else 1. if step <= 192 else (
            .2 + .4 * (1 + math.cos(math.pi * (step - 192) / 64)))
        assert protocol.c3p1_lr_multiplier(step) == pytest.approx(expected, abs=1e-14)
    for invalid in (True, 0, 257, 1.5):
        with pytest.raises(ValueError):
            protocol.c3p1_lr_multiplier(invalid)


def test_budget_boundaries_and_read_only_legacy_paths(tmp_path):
    assert protocol.ROUTE_C_C3P1_CAPS == dict(diag=.50, train=1.5, eval=.75, total=2.5)
    assert protocol.ROUTE_C_C3P1_MARGIN_SECONDS == 30.
    assert protocol.RouteCC3P1Ledger().path.name == "xpsr96_route_c_c3p1_gpu_hours.json"
    for name in ("xpsr96_gpu_hours.json", "xpsr96_route_b_gpu_hours.json"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P1Ledger(tmp_path / name)
    assert not list(tmp_path.iterdir())
    check = protocol.check_c3p1_budget
    for stage, cap in (("diag", .50), ("train", 1.5), ("eval", .75)):
        assert check(stage, 2.5 - cap, cap) == pytest.approx(cap, abs=1e-15)
        assert check(stage, cap, stage_spent=cap) == 0
        with pytest.raises(ValueError):
            check(stage, 0, cap + 1e-8)
        with pytest.raises(ValueError):
            check(stage, .125, cap - .125 + 1e-8, carry_in=.125)
        with pytest.raises(ValueError):
            check(stage, 2.5, 1e-8)
    for invalid in (True, -1., float("nan"), float("inf"), "0"):
        with pytest.raises(ValueError):
            check("diag", invalid)
    assert protocol.c3p1_repricing(.25, 1.5, .75)["repricing_passed"]
    for costs in ((.25, 1.50001, .5), (.25, 1., .75001), (.251, 1.5, .75)):
        assert not protocol.c3p1_repricing(*costs)["repricing_passed"]


@pytest.fixture
def ledger_clock(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    return protocol.RouteCC3P1Ledger(tmp_path / protocol.ROUTE_C_C3P1_LEDGER_NAME), clock


def _quote(ticket):
    return protocol.c3p1_repricing(ticket["prior_gpu_hours"] + ticket["gpu_hours"], 1., .5)


@pytest.mark.parametrize("eval_proj, passed", [(.65, True), (.75, False)])
def test_fresh_diag_ledger_counts_failed_attempt_once(ledger_clock, monkeypatch, eval_proj, passed):
    ledger, clock = ledger_clock
    monkeypatch.setattr(neural_train, "time", protocol.time)
    prior = 0.21677067063438396
    args = runner._parser().parse_args([
        "diag-frozen", "--model", "model", "--out-dir", "child", "--datasets-dir", "banks",
        "--parent-ledger", "parent", "--source-adapter", "adapter.pt", "--prior-gpu-hours", str(prior)])
    report = dict(stage="diag", adapter_sha256=BINDING["source_adapter_sha256"],
                  train_proj_gpu_h=1.50, eval_proj_gpu_h=eval_proj)
    with runner._budget(ledger, "diag", args.prior_gpu_hours, BINDING) as ticket:
        assert ticket["remaining"] == .50 - prior
        assert neural_train._DEADLINE.get() == ticket["deadline"] == (.50 - prior) * 900 - 30
        ticket["metadata"] = lambda settled: runner._publish_report(ledger.path.parent, report, settled)
        clock.now += 117.
    state = ledger.read()
    event, = state["events"]
    assert event["status"] == "completed" and event["gpu_hours"] == .13
    assert event["carry_in_gpu_hours"] == report["prior_gpu_hours"] == prior
    assert state["stage_spent"]["diag"] == state["total_spent"] == report["diag_gpu_h"] == prior + .13 <= .50
    assert report["total_proj_gpu_h"] == prior + .13 + 1.50 + eval_proj
    assert (report["total_proj_gpu_h"] <= 2.50) is passed
    assert event["metadata"]["repricing_passed"] is report["repricing_passed"] is passed
    if not passed:
        with pytest.raises(ValueError, match="repricing failed"), ledger.stage("train", **BINDING):
            pytest.fail("Training allowed above the total cap")


def test_ledger_order_exclusive_lock_bindings_and_carry_in(ledger_clock, monkeypatch):
    ledger, clock = ledger_clock
    with monkeypatch.context() as patch:
        patch.setattr(training, "rank", lambda: 1)
        with pytest.raises(ValueError), ledger.stage("diag", **BINDING):
            pytest.fail("Nonzero rank acquired the writer lock")
    for stage, opts in (("train", {}), ("eval", {}), ("diag", {"world_size": 3}),
                        ("diag", {"prior_gpu_hours": .125, "pending": .376}),
                        ("diag", {"prior_gpu_hours": .49})):
        with pytest.raises(ValueError), ledger.stage(stage, **opts, **BINDING):
            pytest.fail("Invalid reservation")
    assert not ledger.path.exists()
    with ledger.stage("diag", prior_gpu_hours=.125, **BINDING) as ticket:
        assert ticket["remaining"] == .375
        assert ticket["deadline"] == .375 * 900 - 30
        assert ledger.read()["events"][-1]["status"] == "reserved"
        with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket["metadata"] = _quote
        clock.now += 45
    assert ledger.read()["stage_spent"]["diag"] == .175
    for key in BINDING:
        with pytest.raises(ValueError), ledger.stage("train", **dict(BINDING, **{key: "e" * 64})):
            pytest.fail("Binding changed")
    for stage in ("diag", "eval"):
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Repeated or skipped stage")
    with ledger.stage("train", prior_gpu_hours=.25, **BINDING) as ticket:
        ticket["metadata"] = dict(adapter_sha256="d" * 64)
        clock.now += 900
    with ledger.stage("eval", **BINDING) as ticket:
        assert ticket["train_metadata"]["adapter_sha256"] == "d" * 64
        clock.now += 450
    state = ledger.read()
    assert all(state[key] == value for key, value in BINDING.items())
    assert [e["carry_in_gpu_hours"] for e in state["events"]] == pytest.approx([.125, .075, 0])
    assert [e["gpu_hours"] for e in state["events"]] == [.05, 1., .5]
    assert state["total_spent"] == sum(state["stage_spent"].values()) == 1.75
    for stage in ("diag", "train", "eval"):
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Duplicate completed stage")
    state["events"][1]["wall_seconds"] -= 1.
    training.write_json(ledger.path, state)
    with pytest.raises(ValueError):
        ledger.read()


def test_failed_repricing_and_unsettled_reservations_are_closed(ledger_clock):
    ledger, clock = ledger_clock
    with ledger.stage("diag", **BINDING) as ticket:
        ticket["metadata"] = lambda t: protocol.c3p1_repricing(t["gpu_hours"], 1.51, .5)
        clock.now += 20.
    event, = ledger.read()["events"]
    assert event["status"] == "completed" and not event["metadata"]["repricing_passed"]
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("Failed repricing unlocked training")
    other = protocol.RouteCC3P1Ledger(ledger.path.with_name("overrun.json"))
    with pytest.raises(TimeoutError), other.stage("diag", prior_gpu_hours=.125, **BINDING):
        snapshot = other.path.read_bytes()
        clock.now += 338.
        raise RuntimeError("Interruption after deadline")
    state = other.read()
    assert state["events"][-1]["status"] == "over_budget"
    assert state["total_spent"] == .125 + 338 / 900
    for condition in ("over_budget", "reserved"):
        if condition == "reserved":
            other.path.write_bytes(snapshot)
        with pytest.raises(ValueError, match=condition), other.stage("diag", **BINDING):
            pytest.fail("Unsettled or over-budget stage resumed")


CARRY_IN = 0.4328583760044744
IMPLEMENTATION_SHA = "0123456789abcdef" * 2 + "01234567"
CHILD_TRAIN = dict(adapter_sha256="d" * 64, stamp_sha256="e" * 64)


def _failed_diag(out, directory, monkeypatch, binding, digests, *, carry=CARRY_IN, passed=False,
                 synthetic=True, prior=.21677067063438396):
    """Simulate the settled second attempt, normally carrying the first timeout in full."""
    parent = protocol.RouteCC3P1Ledger(out / protocol.ROUTE_C_C3P1_LEDGER_NAME)
    assert binding["cpu_certificate_sha256"] == sha256((directory / CERT_NAME).read_bytes()).hexdigest()
    with monkeypatch.context() as patch:
        clock = SimpleNamespace(now=0.)
        patch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
        with parent.stage("diag", prior_gpu_hours=prior, **binding) as ticket:
            report = dict(protocol=protocol.ROUTE_C_C3P1_PROTOCOL, stage="diag", arm="hegel",
                          ledger_id=ticket["ledger_id"], synthetic=synthetic, world_size=4, digests=digests,
                          adapter_sha256=binding["source_adapter_sha256"], **binding,
                          train_proj_gpu_h=1. if passed else 1.5522, eval_proj_gpu_h=.5 if passed else 4.2025)
            ticket["metadata"] = lambda t: runner._publish_report(out, report, t)
            clock.now = (carry - prior) * 900
    assert report["repricing_passed"] is passed and report["diag_gpu_h"] == carry
    return parent.path, out / "xpsr96_route_c_c3p1_diag_report.json"


@pytest.fixture
def child_campaign(tmp_path, ledger_clock, monkeypatch):
    parent, clock = ledger_clock
    cert = tmp_path / CERT_NAME
    cert.write_bytes((Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / CERT_NAME).read_bytes())
    binding = dict(BINDING, cpu_certificate_sha256=runner.CPU_CERTIFICATE_SHA256)
    paths = _failed_diag(tmp_path, tmp_path, monkeypatch, binding, {"synthetic": True})
    auth_path = tmp_path / protocol.ROUTE_C_C3P1_CHILD_AUTH_NAME
    build = dict(datasets_dir=tmp_path, synthetic=True, implementation_sha=IMPLEMENTATION_SHA)
    auth = protocol.build_c3p1_child_authorization(*paths, **build, out_path=auth_path)
    options = dict(parent_diag_ledger_path=parent.path, parent_diag_report_path=paths[1],
                   authorization_path=auth_path, datasets_dir=tmp_path, synthetic=True)
    child = protocol.RouteCC3P1ChildLedger(tmp_path / protocol.ROUTE_C_C3P1_CHILD_LEDGER_NAME, **options)
    return SimpleNamespace(parent=parent, paths=paths, clock=clock, cert=cert, binding=binding,
                           auth=auth, auth_path=auth_path, build=build, options=options, child=child)


def test_child_authorization_binds_frozen_inputs_and_limits(tmp_path, child_campaign):
    c = child_campaign
    auth = c.auth
    assert auth == json.loads(c.auth_path.read_bytes()) == protocol.validate_c3p1_child_authorization(
        auth, *c.paths, datasets_dir=tmp_path, synthetic=True)
    assert auth["protocol"] == "xpsr96_route_c_c3p1_child_continuation_v1"
    assert len(auth["authorization_id"]) == 32 and auth["implementation_sha"] == IMPLEMENTATION_SHA
    assert auth["authorization_sha256"] == neural_data._digest(
        {k: v for k, v in auth.items() if k != "authorization_sha256"})
    assert auth["original_repricing_passed"] is False
    assert all(auth[k] is True for k in (
        "original_diag_completed", "child_continuation_authorized", "single_use_train",
        "single_use_eval", "no_third_diagnostic", "no_cap_increase", "synthetic"))
    assert auth["parent_diag_ledger_id"] == c.parent.read()["ledger_id"]
    assert auth["parent_diag_ledger_sha256"] == sha256(c.paths[0].read_bytes()).hexdigest()
    assert auth["parent_diag_report_sha256"] == sha256(c.paths[1].read_bytes()).hexdigest()
    assert all(auth[k] == v for k, v in c.binding.items())
    assert auth["dataset_sha256s"] == {k: v["dataset_sha256"]
                                       for k, v in json.loads(c.cert.read_bytes())["datasets"].items()}
    assert auth["tokenizer_digests"] == {"synthetic": True}
    assert auth["schedule"] == protocol.ROUTE_C_C3P1_SCHEDULE
    assert auth["runtime_config"] == dict(
        cube_batch_size=8, parity_batch_size=4, eval_batch_size=4, micro_batch_size=4,
        effective_batch_size=32, grad_diag_steps=[1, 32, 64, 96, 128, 160, 192, 224, 256],
        nll_parity_atol=.05, nvml_limit_bytes=9_500_000_000)
    assert auth["carry_in_gpu_h"] == CARRY_IN and auth["cumulative_cap_gpu_h"] == 2.5
    assert auth["remaining_wall_seconds"] == 1860 and auth["settlement_margin_seconds"] == 30.
    assert auth["train_hard_wall_seconds"] == 1230
    assert auth["eval_reserved_wall_seconds"] == 630 and auth["eval_max_wall_seconds"] == 675
    for invalid in (None, "F0" * 20, "x0" * 20, "0" * 40, "a" * 40, "a" * 38 + "b", "a" * 40 + "b"):
        assert not protocol.valid_git_sha(invalid)
        with pytest.raises(ValueError):
            protocol.build_c3p1_child_authorization(*c.paths, **dict(c.build, implementation_sha=invalid))
    for invalid in (True, 0., -1., float("nan"), float("inf"), 1829.01):
        with pytest.raises(ValueError):
            protocol.child_eval_wall_allowance(auth, invalid)


def test_child_rejects_ineligible_diagnostics(tmp_path, child_campaign, monkeypatch):
    c = child_campaign
    for passed, carry in ((True, CARRY_IN), (False, .45)):
        paths = _failed_diag(tmp_path / str(carry), tmp_path, monkeypatch, c.binding,
                             {"synthetic": True}, passed=passed, carry=carry)
        with pytest.raises(ValueError):
            protocol.build_c3p1_child_authorization(*paths, **c.build)
    with pytest.raises(ValueError):
        protocol.build_c3p1_child_authorization(*c.paths, **dict(c.build, synthetic=False))
    # Recompute both digests to exercise the report consistency checks.
    report = json.loads(c.paths[1].read_bytes())
    for change in (dict(diag_gpu_h=.4), dict(ledger_id="other"), dict(adapter_sha256="f" * 64),
                   dict(repricing_passed=0), dict(stage="train")):
        training.write_json(c.paths[1], dict(report, **change))
        state = c.parent.read()
        state["events"][-1]["metadata"]["report_sha256"] = sha256(c.paths[1].read_bytes()).hexdigest()
        del state["ledger_sha256"]
        training.write_json(c.parent.path, dict(state, ledger_sha256=neural_data._digest(state)))
        with pytest.raises(ValueError):
            protocol.build_c3p1_child_authorization(*c.paths, **c.build)


def test_child_rechecks_parent_and_authorization_before_reservation(child_campaign):
    c = child_campaign
    for path in (*c.paths, c.cert):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError), c.child.stage("train"):
            pytest.fail("Changed bytes accepted")
        path.write_bytes(original)
    for change in (dict(implementation_sha="ab" * 20), dict(single_use_eval=1),
                   dict(train_hard_wall_seconds=1231), dict(dataset_sha256s={}),
                   dict(runtime_config=dict(c.auth["runtime_config"], nll_parity_atol=.1))):
        altered = dict(c.auth, **change)
        if "implementation_sha" not in change:
            del altered["authorization_sha256"]
            altered["authorization_sha256"] = neural_data._digest(altered)
        training.write_json(c.auth_path, altered)
        with pytest.raises(ValueError), c.child.stage("train"):
            pytest.fail("Altered authorization accepted")
    assert not c.child.path.exists()


@pytest.mark.parametrize("train_wall, eval_wall", [(1230, 630), (1100, 675), (1209.2, 650)])
def test_child_deadlines_single_use_and_parent_immutability(child_campaign, train_wall, eval_wall):
    c = child_campaign
    original = [p.read_bytes() for p in c.paths]
    with pytest.raises(ValueError, match="repricing failed"), c.parent.stage("train", **c.binding):
        pytest.fail("Parent train unlocked")
    for stage, opts in (("diag", {}), ("eval", {}), ("train", {"world_size": 3}),
                        ("train", dict(c.binding, source_adapter_sha256="d" * 64))):
        with pytest.raises(ValueError), c.child.stage(stage, **opts):
            pytest.fail("Invalid reservation")
    with c.child.stage("train") as train:
        assert train["wall_allowance"] == 1230 and train["remaining"] == 1230 / 900
        assert train["deadline"] == train["start"] + 1200 and train["child_auth"] == c.auth
        assert train["prior_gpu_hours"] == CARRY_IN
        assert c.child.read()["events"][-1]["status"] == "reserved"
        with c.parent.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train["metadata"] = dict(CHILD_TRAIN)
        c.clock.now += train_wall
    assert protocol.child_eval_wall_allowance(c.auth, train_wall) == eval_wall
    with c.child.stage("eval") as ticket:
        assert ticket["train_metadata"] == CHILD_TRAIN and ticket["child_auth"] == c.auth
        assert ticket["wall_allowance"] == eval_wall and ticket["remaining"] == eval_wall / 900
        assert ticket["deadline"] == ticket["start"] + eval_wall - 30
        ticket["train_metadata"].clear()
        assert c.child.read()["events"][0]["metadata"] == CHILD_TRAIN
        c.clock.now += eval_wall
    state = c.child.verify_no_overruns()
    assert [e["status"] for e in state["events"]] == ["completed", "completed"]
    assert state["stage_spent"] == dict(diag=CARRY_IN, train=train_wall / 900, eval=eval_wall / 900)
    assert state["child_spent"] == train_wall / 900 + eval_wall / 900
    assert state["cumulative_total_spent"] == ticket["cumulative_total_spent"] == (
        CARRY_IN + state["child_spent"]) <= 2.5
    for stage in ("train", "eval"):
        with pytest.raises(ValueError), c.child.stage(stage):
            pytest.fail("Completed stage repeated")
    assert [p.read_bytes() for p in c.paths] == original
    assert c.parent.read()["events"][-1]["metadata"]["repricing_passed"] is False
    state["events"][0]["wall_seconds"] -= 1
    del state["ledger_sha256"]
    training.write_json(c.child.path, dict(state, ledger_sha256=neural_data._digest(state)))
    with pytest.raises(ValueError):
        c.child.read()


@pytest.mark.parametrize("stage, work, allowance", [("train", 1199, 1230), ("eval", 630, 661)])
@pytest.mark.parametrize("publication", [31, 40])
def test_child_charges_publication_through_hard_wall(child_campaign, stage, work, allowance, publication):
    c = child_campaign
    if stage == "eval":
        with c.child.stage("train") as train:
            train["metadata"] = dict(CHILD_TRAIN)
            c.clock.now += 1199

    def publish(ticket):
        assert ticket["wall_seconds"] == work and ticket["gpu_hours"] == work / 900
        c.clock.now += publication
        return dict(CHILD_TRAIN) if stage == "train" else dict(report_sha256="c" * 64)

    elapsed = work + publication
    overrun = elapsed > allowance
    result = pytest.raises(TimeoutError, match="C3-P1 child GPU-hour limit reached") if overrun else nullcontext()
    with result, c.child.stage(stage) as ticket:
        assert ticket["wall_allowance"] == allowance
        ticket["metadata"] = publish
        c.clock.now += work
    state = c.child.read()
    event = state["events"][-1]
    assert event["wall_seconds"] == ticket["wall_seconds"] == elapsed
    assert event["gpu_hours"] == ticket["gpu_hours"] == elapsed / 900
    assert event["status"] == ("over_budget" if overrun else "completed")
    assert ("metadata" in event) is not overrun
    assert state["cumulative_total_spent"] == ticket["cumulative_total_spent"]
    assert (state["cumulative_total_spent"] > 2.5) is (stage == "eval" and overrun)


def test_child_consumption_survives_ledger_rollback(child_campaign, tmp_path):
    c = child_campaign
    train_marker = tmp_path / protocol.ROUTE_C_C3P1_CHILD_TRAIN_MARKER_NAME
    eval_marker = tmp_path / protocol.ROUTE_C_C3P1_CHILD_EVAL_MARKER_NAME
    with c.child.stage("train") as train:
        identity = dict(ledger_id=train["ledger_id"], authorization_sha256=c.auth["authorization_sha256"])
        assert json.loads(train_marker.read_bytes()) == dict(identity, stage="train")
        assert not eval_marker.exists()
        train["metadata"] = dict(CHILD_TRAIN)
        c.clock.now += 1199
    snapshot = c.child.path.read_bytes()
    marker = train_marker.read_bytes()
    train_marker.unlink()
    for altered in (None, dict(ledger_id="wrong"), dict(authorization_sha256="a" * 64)):
        if altered is not None:
            training.write_json(train_marker, dict(identity, stage="train", **altered))
        with pytest.raises(ValueError), c.child.stage("eval"):
            pytest.fail("Missing or unrelated training marker accepted")
        assert not eval_marker.exists()
    train_marker.write_bytes(marker)

    def fail_publication(ticket):
        c.clock.now += 7
        raise OSError("report write failed")

    with pytest.raises(OSError, match="report write failed"), c.child.stage("eval") as ticket:
        assert json.loads(eval_marker.read_bytes()) == dict(identity, stage="eval")
        ticket["metadata"] = fail_publication
        c.clock.now += 10
    failed = c.child.read()["events"][-1]
    assert failed["status"] == "failed" and failed["wall_seconds"] == 17 and "metadata" not in failed
    c.child.path.write_bytes(snapshot)
    with pytest.raises(ValueError, match="eval already consumed"), c.child.stage("eval"):
        pytest.fail("Rolled-back child ledger allowed a second evaluation")
    assert c.child.path.read_bytes() == snapshot
    assert json.loads(eval_marker.read_bytes()) == dict(identity, stage="eval")


@pytest.mark.parametrize("stage", ["train", "eval"])
@pytest.mark.parametrize("overrun", [False, True])
def test_child_failed_and_over_budget_attempts_are_terminal(child_campaign, stage, overrun):
    c = child_campaign
    if stage == "eval":
        with c.child.stage("train") as ticket:
            ticket["metadata"] = dict(CHILD_TRAIN)
            c.clock.now += 1209.2
    with pytest.raises(TimeoutError if overrun else RuntimeError), c.child.stage(stage) as ticket:
        c.clock.now += ticket["wall_allowance"] + .1 if overrun else 1.
        if not overrun:
            raise RuntimeError("interrupted")
    state = c.child.read()
    event = state["events"][-1]
    assert event["status"] == ("over_budget" if overrun else "failed")
    assert event["gpu_hours"] == event["wall_seconds"] / 900
    assert state["cumulative_total_spent"] == CARRY_IN + state["child_spent"] <= 2.5
    if overrun:
        with pytest.raises(ValueError):
            c.child.verify_no_overruns()
    for attempt in ("train", "eval"):
        with pytest.raises(ValueError), c.child.stage(attempt):
            pytest.fail("Interrupted stage resumed")


def test_child_exclusive_publication_and_campaign_binding(child_campaign, tmp_path):
    c = child_campaign
    binding = tmp_path / protocol.ROUTE_C_C3P1_CHILD_BINDING_NAME
    alias = tmp_path / "alias.json"
    alias.symlink_to(c.parent.path)
    for index, source in enumerate(c.paths):
        link = tmp_path / f"link-{index}"
        link.symlink_to(source)
        with pytest.raises(ValueError):
            protocol.build_c3p1_child_authorization(
                *(link if p == source else p for p in c.paths), **c.build)
    protected = (*c.paths, c.auth_path, c.parent.lock_path, binding, *c.child.marker_paths.values(), alias)
    for path in protected:
        with pytest.raises(ValueError):
            protocol.build_c3p1_child_authorization(*c.paths, **c.build, out_path=path)
    for path in (*protected, tmp_path / "xpsr96_gpu_hours.json",
                 tmp_path / "xpsr96_route_b_gpu_hours.json", tmp_path / "other" / c.parent.path.name):
        with pytest.raises(ValueError):
            protocol.RouteCC3P1ChildLedger(path, **c.options)
    second = tmp_path / "second.json"
    protocol.build_c3p1_child_authorization(*c.paths, **c.build, out_path=second)
    assert not binding.exists()
    with c.child.stage("train") as ticket:
        ticket["metadata"] = dict(CHILD_TRAIN)
        c.clock.now += 1100
    record = json.loads(binding.read_bytes())
    assert record["child_ledger_id"] == ticket["ledger_id"]
    assert record["authorization_sha256"] == c.auth["authorization_sha256"]
    copy = tmp_path / "other.json"
    copy.write_bytes(c.child.path.read_bytes())
    for path, auth in ((copy, c.auth_path), (c.child.path, second)):
        with pytest.raises(ValueError):
            other = protocol.RouteCC3P1ChildLedger(path, **dict(c.options, authorization_path=auth))
            with other.stage("eval"):
                pytest.fail("Parent bound to another ledger or authorization")
    altered = dict(c.auth, implementation_sha="ab" * 20)
    del altered["authorization_sha256"]
    training.write_json(c.auth_path, dict(altered, authorization_sha256=neural_data._digest(altered)))
    with pytest.raises(ValueError):
        c.child.read()
    training.write_json(c.auth_path, c.auth)
    training.write_json(binding, dict(record, child_ledger_id="0" * 32))
    with pytest.raises(ValueError):
        c.child.read()


def test_production_child_rejects_parent_omitting_attempt_one(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
    binding = dict(cpu_certificate_sha256=runner.CPU_CERTIFICATE_SHA256,
                   source_parent_ledger_sha256=runner.SOURCE_PARENT_LEDGER_SHA256,
                   source_adapter_sha256=runner.SOURCE_ADAPTER_SHA256)
    paths = _failed_diag(tmp_path, directory, monkeypatch, binding, runner.LOCKED_G0_DIGESTS,
                         synthetic=False, prior=0., carry=.21608770537009048)
    assert protocol.RouteCC3P1Ledger(paths[0]).verify_no_overruns()["total_spent"] == .21608770537009048
    with pytest.raises(ValueError, match="approved C3-P1 Attempt 2"):
        protocol.inspect_parent_diag_for_child_continuation(*paths, datasets_dir=directory, synthetic=False)
    with pytest.raises(ValueError, match="approved C3-P1 Attempt 2"):
        protocol.build_c3p1_child_authorization(*paths, datasets_dir=directory, implementation_sha=IMPLEMENTATION_SHA)


@pytest.fixture
def approved_diag(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    directory = root / "docs" / "hegel_o2o"
    archive = root / "workflow" / "15_xpsr96_route_c_c3p1" / "diag_attempt2_artifacts"
    ledger = archive / protocol.ROUTE_C_C3P1_LEDGER_NAME
    report = archive / "xpsr96_route_c_c3p1_diag_report.json"
    assert protocol.APPROVED_PARENT_DIAG_LEDGER_ID == "3f6b15962c0a4d3ba0b38d355ac4ec7f"
    assert protocol.APPROVED_PARENT_DIAG_LEDGER_FILE_SHA256 == (
        "17c154aa4df547cf2b76e5e33b816838897ec87a84f4e7b08bd33f6c04ce9c99")
    assert protocol.APPROVED_PARENT_DIAG_LEDGER_CANONICAL_SHA256 == (
        "7f668840e5748e5f5ffe4e7d7cf0f29fddea0058e10acea56d5c05402c2e2a3e")
    assert protocol.APPROVED_PARENT_DIAG_REPORT_SHA256 == (
        "2279897589117cdee6d3780ed85694deeaf22661f74cf650948f0fa6e3eeb60c")
    assert protocol.APPROVED_PARENT_DIAG_CARRY_IN_GPU_H == CARRY_IN
    if not ledger.exists() and not report.exists():
        # The workflow archive is untracked. Exercise the same checks on a local pair in clean checkouts.
        binding = dict(cpu_certificate_sha256=runner.CPU_CERTIFICATE_SHA256,
                       source_parent_ledger_sha256=runner.SOURCE_PARENT_LEDGER_SHA256,
                       source_adapter_sha256=runner.SOURCE_ADAPTER_SHA256)
        ledger, report = _failed_diag(tmp_path, directory, monkeypatch, binding, runner.LOCKED_G0_DIGESTS,
                                      synthetic=False)
        state = protocol.RouteCC3P1Ledger(ledger).read()
        monkeypatch.setattr(protocol, "APPROVED_PARENT_DIAG_LEDGER_ID", state["ledger_id"])
        monkeypatch.setattr(protocol, "APPROVED_PARENT_DIAG_LEDGER_FILE_SHA256", sha256(ledger.read_bytes()).hexdigest())
        monkeypatch.setattr(protocol, "APPROVED_PARENT_DIAG_LEDGER_CANONICAL_SHA256", state["ledger_sha256"])
        monkeypatch.setattr(protocol, "APPROVED_PARENT_DIAG_REPORT_SHA256", sha256(report.read_bytes()).hexdigest())
    return ledger, report, directory


def test_production_child_authorization_checks_implementation(approved_diag):
    ledger, report, directory = approved_diag
    options = dict(datasets_dir=directory, synthetic=False)
    parent = protocol.inspect_parent_diag_for_child_continuation(ledger, report, **options)
    assert parent["carry_in_gpu_h"] == CARRY_IN and parent["remaining_wall_seconds"] == 1860
    build = protocol.build_c3p1_child_authorization
    with pytest.raises(ValueError, match="implementation SHA"):
        build(ledger, report, **options, implementation_sha="0" * 40)
    auth = build(ledger, report, **options, implementation_sha=IMPLEMENTATION_SHA)
    assert auth["implementation_files_sha256"] == {
        Path(m.__file__).name: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (data, protocol, runner)}
    validate = protocol.validate_c3p1_child_authorization
    assert validate(auth, ledger, report, **options) == auth
    for field in ("implementation_sha", "implementation_files_sha256"):
        altered = deepcopy(auth)
        if field == "implementation_sha":
            altered[field] = "0" * 40
        else:
            altered[field]["route_c_runner.py"] = "0" * 64
        del altered["authorization_sha256"]
        altered["authorization_sha256"] = neural_data._digest(altered)
        with pytest.raises(ValueError):
            validate(altered, ledger, report, **options)


def test_child_cli_authorization_and_launch_arguments(tmp_path, monkeypatch, capsys, approved_diag):
    ledger, report, directory = approved_diag
    auth = tmp_path / protocol.ROUTE_C_C3P1_CHILD_AUTH_NAME
    common = ["--parent-diag-ledger", str(ledger), "--parent-diag-report", str(report),
              "--datasets-dir", str(directory)]
    assert runner.main(["create-child-auth", *common, "--implementation-sha", IMPLEMENTATION_SHA,
                        "--out", str(auth)]) == 0
    assert json.loads(capsys.readouterr().out) == protocol.validate_c3p1_child_authorization(
        auth, ledger, report, datasets_dir=directory)
    calls = []

    def record(stage, **options):
        calls.append((stage, options))
        return dict(stage=stage)

    monkeypatch.setattr(runner, "run_c3p1_child_stage", record)
    monkeypatch.setattr(neural_train, "xpsr_distributed", nullcontext)
    args = [*common, "--child-auth", str(auth), "--source-adapter", "adapter.pt", "--model", "model",
            "--parent-ledger", "parent.json", "--out-dir", "output"]
    assert runner.main(["train-c3p1-child", *args]) == 0
    assert runner.main(["eval-c3p1-child", *args, "--child-ledger", "child.json"]) == 0
    assert [stage for stage, _ in calls] == ["train", "eval"]
    assert calls[0][1]["child_ledger"] is None and calls[1][1]["child_ledger"] == Path("child.json")
    for _, options in calls:
        assert (options["parent_diag_ledger"], options["parent_diag_report"], options["child_auth"]) == (
            ledger, report, auth)
        assert "prior_gpu_hours" not in options
    with pytest.raises(SystemExit):
        runner._parser().parse_args(["train-c3p1-child", *args, "--prior-gpu-hours", "0"])


def test_child_preflight_rejects_drift_and_output_collision(child_campaign, tmp_path, monkeypatch):
    c = child_campaign
    options = dict(out_dir=tmp_path, datasets_dir=tmp_path, parent_ledger="parent.json",
                   source_adapter="adapter.pt", parent_diag_ledger=c.paths[0], parent_diag_report=c.paths[1],
                   child_auth=c.auth_path, synthetic=True)
    with pytest.raises(ValueError, match="only train and eval"):
        runner.run_c3p1_child_stage("diag", **options)
    for module, field, value in ((runner, "_WIDTH", 8), (runner, "_CUBE_WIDTH", 9), (runner, "_PARITY_WIDTH", 8),
                                 (runner, "_GRAD_DIAG_STEPS", {1}), (runner, "_NLL_PARITY_ATOL", .051),
                                 (neural_train, "G0_VRAM_LIMIT", 9_500_000_001)):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="Runtime"):
            patch.setattr(module, field, value)
            runner.run_c3p1_child_stage("train", **options)
    with pytest.raises(ValueError, match="report paths"):
        runner.run_c3p1_child_stage("train", child_ledger=tmp_path / "xpsr96_route_c_c3p1_eval_report.md", **options)
    assert not c.child.path.exists()


@pytest.mark.parametrize("problem", ["checkpoint", "dangling_symlink", "missing_bank"])
def test_child_preflight_preserves_reservation(child_campaign, certified, tmp_path, monkeypatch, problem):
    c = child_campaign
    adapter = tmp_path / "adapter.pt"
    adapter.touch()
    bundle = _bundle()
    monkeypatch.setattr(training, "world_size", lambda: 4)
    monkeypatch.setattr(training, "gather", lambda value: [value] * 4)
    monkeypatch.setattr(runner, "_source_event", lambda *args: (None, dict(c.binding)))
    directory = certified.directory
    destination = tmp_path / "models" / "hegel_c3p1"
    destination.parent.mkdir()
    error, message = FileExistsError, "C3-P1 checkpoint already exists"
    if problem == "checkpoint":
        destination.mkdir()
    elif problem == "dangling_symlink":
        destination.symlink_to(tmp_path / "absent")
    else:
        directory = tmp_path  # Only the pinned certificate is staged.
        error, message = FileNotFoundError, data.c3p1_dataset_path(directory, "train").name
    with pytest.raises(error, match=message):
        runner.run_c3p1_child_stage(
            "train", out_dir=tmp_path, datasets_dir=directory, parent_ledger="parent.json",
            source_adapter=adapter, parent_diag_ledger=c.paths[0], parent_diag_report=c.paths[1],
            child_auth=c.auth_path, bundle=bundle, synthetic=True)
    assert not any(path.exists() for path in (
        c.child.path, c.child.binding_path, tmp_path / protocol.ROUTE_C_C3P1_CHILD_TRAIN_MARKER_NAME,
        tmp_path / protocol.ROUTE_C_C3P1_CHILD_EVAL_MARKER_NAME))


def test_release_cuda_cache_orders_collection_and_synchronization(monkeypatch):
    calls = []
    monkeypatch.setattr(runner.gc, "collect", lambda: calls.append("collect"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("clear"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runner._release_cuda_cache()
    assert calls == ["collect"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    runner._release_cuda_cache()
    assert calls == ["collect", "collect", "sync", "clear"]


def test_every_gate_threshold_and_all_four_outcomes():
    gate = protocol.evaluate_c3p1_probe_gate
    train = dict(first_verb_accuracy=.85, w_accuracy=.95, r_accuracy=.75, o_accuracy=.75,
                 active_pin_sensitivity=.70, alternate_pin_sensitivity=.70, decision_nll=.50)
    standard = dict(train, worst_domain_role_accuracy=.75, irrelevant_peer_invariance=.90,
                    by_domain_role={f"{d}_t{t}": .75 for d in DOMAINS for t in (5, 6)})
    reordered = dict(train, first_verb_accuracy=.75)
    execution = dict(exec_valid_rate=.95, syntax_valid_rate=.99, integrity_errors=0, stale_deployments=0)
    outcome = gate(train, standard, reordered, execution)
    assert outcome["outcome"] == "ADVANCE_TO_3ARM_C1"
    assert outcome["standard_passed"] and outcome["reordered_passed"] and outcome["train_ref_passed"]
    assert outcome["reordered_active_sensitivity"] == outcome["reordered_alternate_sensitivity"] == .70
    assert outcome["reordered_decision_nll"] == .50
    pivot = gate(dict(train, first_verb_accuracy=.849999), standard, reordered, execution)
    assert not pivot["train_ref_passed"] and pivot["standard_passed"] and pivot["reordered_passed"]
    assert pivot["outcome"] == "PIVOT_TO_C2"
    for policy in (dict(reordered, first_verb_accuracy=.749999),
                   dict(reordered, active_pin_sensitivity=.699999),
                   dict(reordered, alternate_pin_sensitivity=.699999),
                   dict(reordered, first_verb_accuracy=.77, active_pin_sensitivity=.54,
                        alternate_pin_sensitivity=.54)):
        shortcut = gate(train, standard, policy, execution)
        assert not shortcut["reordered_passed"]
        assert shortcut["outcome"] == "POSITIONAL_SHORTCUT_DETECTED"
    for scores in (standard, execution):
        for key, value in scores.items():
            if key == "by_domain_role":
                bad = dict(value, D3_t6=.749999)
            elif key in ("stale_deployments", "integrity_errors"):
                bad = 1
            else:
                bad = value + (1e-6 if key == "decision_nll" else -1e-6)
            altered = dict(scores, **{key: bad})
            v, e = (altered, execution) if scores is standard else (standard, altered)
            assert gate(train, v, reordered, e)["outcome"] == "LAYOUT_GENERALIZATION_GAP"
            if key in train:
                assert gate(altered, v, reordered, e)["outcome"] == "PIVOT_TO_C2"


def _gloo(rank, rendezvous):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank), GLOO_SOCKET_IFNAME="lo",
                      CUDA_VISIBLE_DEVICES="")
    return neural_train.xpsr_distributed(rendezvous=rendezvous.as_uri())


def _phase_print_failure_worker(rank, rendezvous):
    def broken_pipe(*args, **kwargs):
        raise BrokenPipeError("timing pipe closed")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(neural_train, "timedelta", lambda **kwargs: timedelta(seconds=30))
        if rank == 0:
            patch.setattr(runner, "print", broken_pipe, raising=False)
        with _gloo(rank, rendezvous):
            error = BrokenPipeError if rank == 0 else ValueError
            message = "timing pipe closed" if rank == 0 else "Rank 0 failed: BrokenPipeError: timing pipe closed"
            with pytest.raises(error, match=message):
                runner._phase_seconds("eval", "setup", runner.time.perf_counter())
            assert training.gather(rank) == [0, 1, 2, 3]


def test_four_rank_gloo_synchronizes_phase_print_failure(tmp_path):
    torch.multiprocessing.spawn(_phase_print_failure_worker, args=(tmp_path / "phase",), nprocs=4)


def _check_component_telemetry(rank, reference, inputs, targets, dense):
    lengths = [len(x) for x in targets]
    decision = torch.zeros_like(dense, dtype=torch.bool)
    for row in decision.split(lengths):
        row[1] = True
    expected = {}
    for key, mask in (("decision", decision), ("payload", ~decision)):
        grads = torch.autograd.grad(dense[mask].mean(), tuple(reference.parameters()), retain_graph=True)
        expected[key + "_grad_norm"] = torch.cat([g.flatten() for g in grads]).double().norm().item()

    def score(bundle, pairs):
        xs, ys = zip(*pairs, strict=True)
        losses = F.cross_entropy(bundle.model(torch.cat(xs)), torch.cat(ys), reduction="none")
        return (-losses).split([len(y) for y in ys])

    def update(step):
        model = nn.parallel.DistributedDataParallel(deepcopy(reference))
        bundle = SimpleNamespace(model=model, trainable=dict(model.named_parameters()),
                                 device=torch.device("cpu"), no_sync=model.no_sync)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, foreach=False)
        scaler = torch.amp.GradScaler("cpu", init_scale=8.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
        batch = [(x, y, 1, "W") for x, y in zip(inputs, targets, strict=True)]
        seen = []

        def record_gradients(*args):
            seen.extend(p.grad.clone() for p in model.parameters())

        with opt.register_step_pre_hook(record_gradients):
            metrics = runner._update(bundle, (opt, scaler, scheduler), batch, step)
        assert len(seen) == len(bundle.trainable) and all(p.grad is None for p in model.parameters())
        return metrics, seen + [p.detach() for p in model.parameters()]

    assert 0 < runner._NORM_BUCKET_FLOATS <= 4_000_000
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(neural_train, "_actor_scores", score)
        patch.setattr(runner, "_NORM_BUCKET_FLOATS", 47)  # split a parameter and keep a ragged tail
        measured, actual = update(1)
        plain, baseline = update(2)
        for key, value in expected.items():
            assert key not in plain and measured[key] == pytest.approx(value, rel=1e-6)
        for a, b in zip(actual, baseline, strict=True):
            assert torch.equal(a, b)

        # Exactly representable centralized means distinguish averaging before
        # squaring from RMS over the four local gradients.
        per_rank = torch.tensor([[0., 1., 4.], [4., -1., 0.], [2., 6., -4.], [6., 2., -8.]])
        central = per_rank.mean(0)
        decision, payload = per_rank[rank].split([2, 1])
        assert runner._component_norms({"decision": [decision], "payload": [payload]}, 1.) == {
            "decision_grad_norm": math.sqrt(float(central[:2].square().sum())),
            "payload_grad_norm": abs(float(central[2]))}

        # Opposing rank gradients cancel exactly. Both the full and tail reductions
        # must reuse the same buffer, including when a single tensor spans buckets.
        reduced = []
        all_reduce = torch.distributed.all_reduce

        def observe(bucket):
            reduced.append((bucket.numel(), bucket.data_ptr()))
            all_reduce(bucket)

        patch.setattr(torch.distributed, "all_reduce", observe)
        opposite = {"decision": [torch.full((50,), rank - 1.5)]}
        assert runner._component_norms(opposite, 1.) == {"decision_grad_norm": 0.}
        assert [n for n, _ in reduced] == [47, 3] and len({ptr for _, ptr in reduced}) == 1

        # A rank-local allocation failure must reach every peer before any gradient reduction.
        empty = torch.empty

        def fail_on_zero(size, *args, **kwargs):
            if rank == 0 and size == 47 and kwargs.get("dtype") == torch.float32:
                raise RuntimeError("injected telemetry allocation failure")
            return empty(size, *args, **kwargs)

        def forbid_reduce(*args, **kwargs):
            raise AssertionError("Unexpected gradient collective")

        patch.setattr(torch.distributed, "all_reduce", forbid_reduce)
        with pytest.raises(ValueError, match="buckets differ"):
            runner._component_norms({"decision": [torch.ones(1 + rank)]}, 1.)
        patch.setattr(torch, "empty", fail_on_zero)
        message = ("" if rank == 0 else "Rank 0 failed: RuntimeError: ") + "injected telemetry"
        with pytest.raises(RuntimeError if rank == 0 else ValueError, match=message):
            runner._component_norms({"decision": [torch.ones(50)]}, 1.)
        assert training.gather(rank) == list(range(4))


def _gradient_worker(rank, rendezvous):
    with _gloo(rank, rendezvous):
        assert training.world_size() == 4 and torch.distributed.get_backend() == "gloo"
        torch.random.default_generator.manual_seed(17)
        # Strongly unequal lengths across both ranks and microbatches make local
        # normalization errors observable. Each row includes a final EOS target.
        lengths = [3 + i % 4 * 7 + i // 16 * 11 + i // 4 for i in range(32)]
        inputs = [torch.randn(n, 9) for n in lengths]
        targets = [torch.cat((torch.randint(1, 23, (n - 1,)), torch.zeros(1, dtype=torch.long)))
                   for n in lengths]
        reference = nn.Linear(9, 23)
        ddp = nn.parallel.DistributedDataParallel(deepcopy(reference))
        dense = F.cross_entropy(reference(torch.cat(inputs)), torch.cat(targets), reduction="none")
        _check_component_telemetry(rank, reference, inputs, targets, dense)
        expected = .5 * dense.mean() + .5 * torch.stack([x[1] for x in dense.split(lengths)]).mean()
        expected.backward()
        for offset in (0, 16):
            which = list(range(offset + rank, offset + 16, 4))
            with (ddp.no_sync() if not offset else nullcontext()):
                logits = ddp(torch.cat([inputs[i] for i in which]))
                labels = torch.cat([targets[i] for i in which])
                losses = F.cross_entropy(logits, labels, reduction="none")
                rows = losses.split([lengths[i] for i in which])
                runner.dual_loss(rows, [1] * 4, sum(lengths), 32, 4).backward()
        for actual, central in zip(ddp.module.parameters(), reference.parameters(), strict=True):
            assert 0 < central.grad.norm()
            assert (actual.grad - central.grad).abs().max().item() < 1e-5


def test_true_four_rank_gloo_dual_loss_gradient_and_bounded_component_norms(tmp_path):
    torch.multiprocessing.spawn(_gradient_worker, args=(tmp_path / "grad",), nprocs=4)


class _TinyCodec:
    """Intern public prompts and JSON suffixes while keeping the pinned decision IDs."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, suffixes=()):
        self.prompts = []
        self.suffixes = {text: i for i, text in enumerate(suffixes, 100)}
        self.pieces = {1183: '["', 2: "?", 1: "", **{v: k for k, v in VERBS.items()}}
        self.pieces.update({v: k for k, v in self.suffixes.items()})

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        if text.startswith("M S"):
            self.prompts.append(text)
            return [len(self.prompts) - 1]
        assert text.startswith('["')
        suffix = self.suffixes.setdefault(text[3:], 100 + len(self.suffixes))
        assert suffix < 1183
        self.pieces[suffix] = text[3:]
        return [1183, VERBS[text[2]], suffix]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)


class _TinyPolicy(nn.Module):
    """Public teacher logits plus a trainable bias, exercised by the real cached decoder."""

    def __init__(self, tok):
        super().__init__()
        self.tok, self.head = tok, nn.Identity()
        self.adapters = nn.ModuleDict({k: nn.Embedding(1, 1200) for k in ("default", "reference")})
        nn.init.zeros_(self.adapters.default.weight)
        self.teacher = route_b_data.B1bPublicTeacher("hegel")
        self.mode = "teacher"

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=lambda: self.head)

    def forward(self, input_ids, *, use_cache, return_dict, position_ids, attention_mask,
                past_key_values=None):
        if past_key_values is None:
            actions = []
            for index in input_ids[:, 0].tolist():
                action = self.teacher.act(self.tok.prompts[index])
                actor = list(frozen.encode_xpsr_action(self.tok, neural_data._json(action)))
                if self.mode == "invalid_prefix":
                    actor[0] = 2
                elif self.mode == "invalid_verb":
                    actor[1] = 2
                elif self.mode == "always_w":
                    actor[1] = VERBS["W"]
                actions.append(actor)
            past_key_values = torch.tensor(actions)
        targets = past_key_values.gather(1, position_ids.clamp_max(3))
        logits = F.one_hot(targets, 1200).float() * 10 + self.adapters.default.weight
        return SimpleNamespace(last_hidden_state=logits, past_key_values=past_key_values if use_cache else None)


def _bundle(suffixes=()):
    tok = _TinyCodec(suffixes)
    model = _TinyPolicy(tok)
    params = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, params, tok, {"synthetic": True}, torch.float32)


def test_cube_batch_width_preserves_each_greedy_verb_and_nll(certified, monkeypatch):
    rows = certified.banks["standard_val_cubes"]["rows"][:16]
    bundle = _bundle()
    with torch.no_grad():
        # Vary the loss across prompts so a row permutation cannot hide in the mean.
        bundle.model.adapters.default.weight[0, VERBS["R"]] = 1.
    widths = []
    generate = neural_train.xpsr_generate_batch

    def observe(model, prompts, *, max_new_tokens):
        assert max_new_tokens == 2
        widths.append(len(prompts))
        return generate(model, prompts, max_new_tokens=max_new_tokens)

    monkeypatch.setattr(neural_train, "xpsr_generate_batch", observe)
    narrow = runner.score_decision_cubes_batched(bundle, rows, cube_batch_size=4)["predictions"]
    assert widths == [4, 4, 4, 4]
    assert len({p["decision_nll"] for p in narrow}) > 1
    for options, expected in (({"cube_batch_size": 7}, [7, 7, 2]), ({}, [8, 8])):
        widths.clear()
        wide = runner.score_decision_cubes_batched(bundle, rows, **options)["predictions"]
        assert widths == expected
        for a, b in zip(narrow, wide, strict=True):
            assert a["prompt_sha256"] == b["prompt_sha256"]
            assert a["first_verb"] == b["first_verb"]
            assert a["decision_nll"] == pytest.approx(b["decision_nll"], abs=1e-5, rel=0)


def test_matched_cube_rejects_missing_duplicate_or_changed_orbits(certified):
    rows = certified.banks["standard_val_cubes"]["rows"]
    orbit = [r for r in certified.banks["val_exec_subset"]["rows"] if r["mode"] == "pin_orbit"]
    bundle = _bundle()
    with pytest.raises(ValueError, match="Duplicate"):
        runner.score_decision_cubes_batched(bundle, rows + rows[:1], parity_orbit_rows=orbit)
    for change in ({}, dict(t=99), dict(prompt_text="changed"), dict(verb="S")):
        invalid = [*orbit, dict(orbit[0], **change)] if not change else [dict(orbit[0], **change)]
        with pytest.raises(ValueError, match="execution orbit"):
            runner.score_decision_cubes_batched(bundle, rows, parity_orbit_rows=invalid)


def test_unique_prompt_sensitivity_retains_full_denominator(certified):
    rows = certified.banks["standard_val_cubes"]["rows"][:16]
    scores = runner.score_decision_cubes_batched(_bundle(), rows)["predictions"]
    for r in scores:
        r["decision_nll"] = 0.
    first = scores[0]
    duplicate = next(r for r in scores[1:] if r["verb"] == first["verb"])
    duplicate.update(prompt_sha256=first["prompt_sha256"], first_verb=None, decision_nll=16.)
    metrics = runner._cube_metrics(scores)
    assert metrics["prompts"] == 16 and metrics["first_verb_accuracy"] == 15 / 16
    assert metrics["decision_nll"] == 1.
    assert metrics["unique_prompt_summary"] == dict(
        unique_prompts=15, duplicate_prompts=1, first_verb_accuracy=1., decision_nll=0.)
    conflict = next(r for r in scores if r["verb"] != first["verb"])
    conflict["prompt_sha256"] = first["prompt_sha256"]
    with pytest.raises(ValueError, match="Conflicting labels"):
        runner._cube_metrics(scores)


def test_execution_nll_parity_boundaries_and_invalid_pairs(certified, monkeypatch):
    bank = certified.banks["val_exec_subset"]
    orbit = [r for r in bank["rows"] if r["mode"] == "pin_orbit"]
    fast, full = [], {}
    for i, r in enumerate(orbit):
        prompt = sha256(r["prompt_text"].encode()).hexdigest()
        fast.append(dict(r, prompt_sha256=prompt, first_verb=r["verb"], decision_nll=i / 2000))
        full[runner._orbit_key(r)] = dict(prompt_sha256=prompt, full_first_verb=r["verb"], full_decision_nll=0.)
    fast[-1]["decision_nll"] = .05

    def rollout(bundle, batch, worlds, layout):
        focal = batch[0]["mode"] == "pin_orbit"
        episodes = len(batch) * (1 if focal else H)
        keys = [runner._orbit_key(r) for r in batch] if focal else []
        return Counter(episodes=episodes, total_turns=episodes), {k: full[k] for k in keys if k in full}

    monkeypatch.setattr(runner, "_rollout_batch", rollout)
    monkeypatch.setattr(runner, "_execution_worlds", lambda bank: {})
    bundle = _bundle()

    def execute():
        return runner._execute(bundle, bank, dict(predictions=fast))

    result = execute()
    assert result["parity_count"] == 96 and result["first_verb_parity"] == 1.
    assert result["decision_nll_parity"] == 1. and result["decision_nll_exact_parity"] == 1 / 96
    assert result["decision_nll_abs_diff_median"] == (47 / 2000 + 48 / 2000) / 2
    assert result["decision_nll_abs_diff_p95"] == 91 / 2000
    assert result["decision_nll_abs_diff_max"] == result["decision_nll_parity_atol"] == .05
    key = runner._orbit_key(orbit[0])
    for verb in (None, "", "WR", "X"):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setitem(full[key], "full_first_verb", verb)
            patch.setitem(fast[0], "first_verb", verb)
            execute()
    for field, value in (("first_verb", "A"), ("prompt_sha256", "0" * 64)):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setitem(fast[0], field, value)
            execute()
    for value in (math.nextafter(.05, math.inf), -.001, math.nan, math.inf, None):
        for record, field in ((full[key], "full_decision_nll"), (fast[0], "decision_nll")):
            with monkeypatch.context() as patch, pytest.raises(ValueError):
                patch.setitem(record, field, value)
                execute()
    del full[key]
    with pytest.raises(ValueError):
        execute()


def test_full_vocabulary_scores_invalid_prefix_and_always_w_baseline(certified):
    bundle = _bundle()
    rows = certified.banks["standard_val_cubes"]["rows"][:16]
    assert len({r["group_id"] for r in rows}) == 1
    perfect = runner.score_decision_cubes_batched(bundle, rows)
    normalizer = math.exp(10) + 1199
    assert perfect["decision_nll"] == pytest.approx(math.log(normalizer) - 10, abs=2e-6)
    for row, score in zip(rows, perfect["predictions"], strict=True):
        assert score["first_verb"] == row["verb"]
        assert score["raw_prefix"] == '["' + row["verb"]
        assert score["generated_ids"] == [1183, VERBS[row["verb"]]]
        expected = {k: (math.exp(10) if k == row["verb"] else 1.) / normalizer for k in VERBS}
        assert score["probabilities"] == pytest.approx(expected, abs=2e-6)
    for key in ("delta_p_R_rebind_vs_keep", "delta_p_O_refresh_vs_keep"):
        assert perfect[key] == pytest.approx((math.exp(10) - 1) / normalizer, abs=2e-6)
    for mode in ("invalid_prefix", "invalid_verb"):
        bundle.model.mode = mode
        invalid = runner.score_decision_cubes_batched(bundle, rows)
        assert invalid["invalid_verbs"] == 16 and invalid["first_verb_accuracy"] == 0.
        assert all(p["first_verb"] is None for p in invalid["predictions"])
        assert invalid["prefix_errors"] == (16 if mode == "invalid_prefix" else 0)
        assert invalid["decision_nll"] == pytest.approx(perfect["decision_nll"] + (
            10 if mode == "invalid_verb" else 0), abs=2e-6)
    bundle.model.mode = "always_w"
    blind = runner.score_decision_cubes_batched(bundle, rows)
    assert blind["first_verb_accuracy"] == .5
    assert blind["w_accuracy"] == blind["irrelevant_peer_invariance"] == 1.
    assert blind["r_accuracy"] == blind["o_accuracy"] == 0.
    assert blind["active_pin_sensitivity"] == blind["alternate_pin_sensitivity"] == 0.
    assert blind["delta_p_R_rebind_vs_keep"] == blind["delta_p_O_refresh_vs_keep"] == 0.
    for changes in ({"split": "xpsr96_dev"}, {"world_id": "unregistered"}):
        with pytest.raises(ValueError):
            runner.score_decision_cubes_batched(bundle, [*rows[:-1], dict(rows[-1], **changes)])


def _source(root):
    bundle = _bundle()
    path = root / "models" / "hegel" / "adapter.pt"
    ledger = root / "xpsr96_route_b_gpu_hours.json"
    digest = training.weights_sha256(bundle.trainable)
    stamp = dict(protocol=route_b_protocol.ROUTE_B_PROTOCOL, ledger_id="synthetic-parent", arm="hegel",
                 adapter_sha256=digest, digests=bundle.digests, synthetic=True, checkpoint_role="synthetic")
    route_b_runner._save_adapter(bundle, path, stamp)
    event = dict(stage="sft", status="completed", world_size=4, arm="hegel", ledger_id=stamp["ledger_id"],
                 metadata=dict(adapter_sha256=digest))
    training.write_json(ledger, dict(protocol=stamp["protocol"], ledger_id=stamp["ledger_id"], events=[event]))
    return ledger, path, digest


def test_frozen_source_identity_and_corruption_fail_closed(tmp_path):
    assert runner.SOURCE_ADAPTER_SHA256 == "4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8"
    assert runner.SOURCE_PARENT_LEDGER_SHA256 == "904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a"
    ledger, path, digest = _source(tmp_path)
    bundle = _bundle()
    with torch.no_grad():
        next(iter(bundle.trainable.values())).add_(1.)
    verified = runner._verify_route_b_source_adapter(bundle, path, ledger, synthetic=True)
    assert verified["source_adapter_sha256"] == training.weights_sha256(bundle.trainable) == digest
    assert verified["source_parent_ledger_sha256"] == sha256(ledger.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        runner._verify_route_b_source_adapter(bundle, path, ledger)
    original = json.loads(ledger.read_bytes())
    for changes in (dict(status="failed"), dict(arm="generic"), dict(world_size=1),
                    dict(metadata=dict(adapter_sha256="0" * 64))):
        changed = dict(original, events=[dict(original["events"][0], **changes)])
        training.write_json(ledger, changed)
        with pytest.raises(ValueError):
            runner._verify_route_b_source_adapter(bundle, path, ledger, synthetic=True)
    training.write_json(ledger, original)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    sidecar = path.with_name("xpsr96_adapter.json")
    training.write_json(sidecar, dict(payload["metadata"], arm="generic"))
    with pytest.raises(ValueError):
        runner._verify_route_b_source_adapter(bundle, path, ledger, synthetic=True)
    training.write_json(sidecar, payload["metadata"])
    next(iter(payload["weights"].values())).add_(1.)
    torch.save(payload, path)
    with pytest.raises(ValueError):
        runner._verify_route_b_source_adapter(bundle, path, ledger, synthetic=True)
    assert training.weights_sha256(bundle.trainable) == digest


def _check_updates(log):
    assert len(log) == 256
    for step, update in enumerate(log, 1):
        assert update["step"] == step and update["decision_rows"] == 32
        assert update["actor_tokens"] > 32 and update["overflow_skips"] == 0
        assert update["lr"] == pytest.approx(5e-5 * protocol.c3p1_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(.5 * (update["full_command_ce"] + update["decision_ce"]))
        assert 0 < update["payload_ce"] < math.inf
        assert set(update["decision_ce_by_verb"]) == set(VERBS)
        for key in ("decision_grad_norm", "payload_grad_norm"):
            if step in {1, 32, 64, 96, 128, 160, 192, 224, 256}:
                assert 0 < update[key] < math.inf
            else:
                assert key not in update


def _check_matched_batches(rank, banks, decoded):
    orbit = [r for r in banks["val_exec_subset"]["rows"] if r["mode"] == "pin_orbit"]
    keys = {runner._orbit_key(r) for r in orbit}
    remaining = [r for r in banks["standard_val_cubes"]["rows"] if runner._orbit_key(r) not in keys]
    assert len(orbit) == len(keys) == 96 and len(remaining) == 1440

    def batches(rows, width):
        prompts = [r["prompt_text"] for r in rows[rank::4]]
        return [prompts[i:i + width] for i in range(0, len(prompts), width)]

    matched = batches(orbit, 4)
    assert decoded[128] == matched
    assert decoded[2] == (batches(banks["train_ref_cubes"]["rows"], 8) + matched
                          + batches(remaining, 8) + batches(banks["reordered_val_cubes"]["rows"], 8))
    assert Counter(map(len, decoded[2])) == {4: 6, 8: 12 + 45 + 48}


def _rehearsal_worker(rank, root, directory, suffixes, frozen_digest, child=None):
    def forbid_dev(*args, **kwargs):
        raise AssertionError("A C3-P1 stage tried to materialize DEV")

    with _gloo(rank, root / "rehearsal"), pytest.MonkeyPatch.context() as patch:
        assert training.world_size() == 4 and torch.distributed.get_backend() == "gloo"
        for module in (families, neural_data, neural_eval, neural_train, route_b_runner, data, runner):
            patch.setattr(module, "generate_xpsr96_worlds", forbid_dev, raising=False)
        patch.setattr(route_b_data, "generate_b1b_train_worlds", forbid_dev)
        source = root / "parent"
        options = dict(out_dir=root / "child", datasets_dir=directory, synthetic=True,
                       parent_ledger=source / "xpsr96_route_b_gpu_hours.json",
                       source_adapter=source / "models" / "hegel" / "adapter.pt")
        run = runner.run_c3p1_stage
        if child:
            run = runner.run_c3p1_child_stage
            options.update(child)
            banks, decoded = {}, defaultdict(list)
            load_banks, decode = runner._checked_banks, runner._decode_decisions

            def observe_banks(path):
                loaded, digest = load_banks(path)
                banks.update(loaded)
                return loaded, digest

            def observe_batch(bundle, prompts, labels, layout, *, max_new_tokens):
                decoded[max_new_tokens].append(list(prompts))
                return decode(bundle, prompts, labels, layout, max_new_tokens=max_new_tokens)

            patch.setattr(runner, "_checked_banks", observe_banks)
            patch.setattr(runner, "_decode_decisions", observe_batch)
        for stage in (("train", "eval") if child else ("diag", "train", "eval")):
            # Start a fresh bundle every time, so execution must reload the settled adapter.
            bundle = _bundle(suffixes)
            assert bundle.ddp is not None and bundle.device.type == "cpu"
            report = run(stage, bundle=bundle, **options)
            assert report["world_size"] == 4 and report["synthetic"]
            assert report["simulated"] and report["gpu_count"] == 0
            assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
            assert neural_train._DEADLINE.get() is None
            if stage == "diag":
                assert report["adapter_sha256"] == frozen_digest
                assert report["benchmark_updates"] == report["benchmark_episodes"] == 8
                assert report["contingency"] == 1.15 and report["repricing_passed"]
                assert not (root / "child" / "models").exists()
            else:
                assert report["adapter_sha256"] != frozen_digest
            if child and stage == "eval":
                _check_matched_batches(rank, banks, decoded)
                assert report["child_continuation"] is True and report["cumulative_total_spent"] <= 2.5
            training.barrier()


def test_four_rank_gloo_frozen_diag_continuation_and_execution(tmp_path, certified, capfd):
    parent, adapter, digest = _source(tmp_path / "parent")
    original = {p: p.read_bytes() for p in (parent, adapter, adapter.with_name("xpsr96_adapter.json"))}
    suffixes = sorted({r["action_text"][3:] for r in certified.banks["train"]["rows"]})
    torch.multiprocessing.spawn(
        _rehearsal_worker, args=(tmp_path, certified.directory, suffixes, digest), nprocs=4)
    timings = [line.split(" seconds=") for line in capfd.readouterr().out.splitlines()
               if line.startswith("[C3-P1 ")]
    assert [phase for phase, _ in timings] == [
        "[C3-P1 diag] setup", "[C3-P1 diag] cube_scoring", "[C3-P1 diag] benchmark_fit",
        "[C3-P1 diag] benchmark_exec", "[C3-P1 train] setup", "[C3-P1 train] updates=1-64",
        "[C3-P1 train] updates=65-128", "[C3-P1 train] updates=129-192", "[C3-P1 train] updates=193-256",
        "[C3-P1 eval] setup", "[C3-P1 eval] cube_scoring", "[C3-P1 eval] execution"]
    for _, timing in timings:
        seconds, hours = map(float, timing.split(" gpu_hours="))
        assert hours == seconds * 4 / 3600 > 0
    assert all(p.read_bytes() == raw for p, raw in original.items())
    out = tmp_path / "child"
    state = protocol.RouteCC3P1Ledger(out / protocol.ROUTE_C_C3P1_LEDGER_NAME).verify_no_overruns()
    diag, train, evaluation = state["events"]
    assert [ev["stage"] for ev in state["events"]] == ["diag", "train", "eval"]
    for event in state["events"]:
        assert event["status"] == "completed"
        assert event["gpu_hours"] == event["wall_seconds"] * 4 / 3600 > 0
        assert event["gpu_hours"] <= protocol.ROUTE_C_C3P1_CAPS[event["stage"]]
    assert state["source_adapter_sha256"] == digest
    assert state["source_parent_ledger_sha256"] == sha256(original[parent]).hexdigest()
    assert state["cpu_certificate_sha256"] == sha256((certified.directory / CERT_NAME).read_bytes()).hexdigest()
    assert state["total_spent"] == sum(ev["gpu_hours"] for ev in state["events"]) <= 2.5

    dest = out / "models" / "hegel_c3p1"
    payload = torch.load(dest / "adapter.pt", map_location="cpu", weights_only=True)
    stamp = payload["metadata"]
    assert stamp == json.loads((dest / "xpsr96_adapter.json").read_bytes())
    assert training.weights_sha256(payload["weights"]) == stamp["adapter_sha256"] != digest
    assert stamp["adapter_sha256"] == train["metadata"]["adapter_sha256"]
    assert stamp["completed_updates"] == 256 and stamp["rows_seen"] == 8192
    assert stamp["micro_batch_size"] == 4 and stamp["optimizer"] == "AdamW"
    _check_updates(stamp["updates_log"])
    for event in (diag, evaluation):
        path = out / f"xpsr96_route_c_c3p1_{event['stage']}_report.json"
        assert sha256(path.read_bytes()).hexdigest() == event["metadata"]["report_sha256"]
        report = json.loads(path.read_bytes())
        assert report["ledger_id"] == state["ledger_id"]
        assert report["gpu_hours"] == event["gpu_hours"]
        assert report["max_new_tokens"] == report["decision_token_index"] + 1 == 2
        assert report["cube_batch_size"] == 8
        assert report["eval_batch_size"] == 4
        val_size = 576 if event is diag else 1536
        for key, n in (("train_ref", 384), ("standard_val", val_size), ("reordered_val", val_size)):
            metrics = report[key]
            assert metrics["prompts"] == len(metrics["predictions"]) == n
            assert all(len(p["generated_ids"]) == 2 for p in metrics["predictions"])
            assert len(metrics["by_domain_role"]) == 6 and metrics["worst_domain_role_accuracy"] == 1.
            assert metrics["active_pin_sensitivity"] == metrics["alternate_pin_sensitivity"] == 1.
            assert metrics["irrelevant_peer_invariance"] == metrics["first_verb_accuracy"] == 1.
        if event is diag:
            assert report["adapter_sha256"] == digest and event["metadata"]["repricing_passed"]
            assert report["benchmark_cube_prompts"] == 1536 and report["eval_cube_prompts"] == 3456
            benchmark = report["benchmark_exec"]
            assert benchmark["episodes"] == benchmark["parity_count"] == 8
            assert benchmark["max_new_tokens"] == 128
            assert Counter(p["full_first_verb"] for p in benchmark["parity_pairs"]) == dict(W=4, R=2, O=2)
            fixed = report["setup_seconds"] + 30
            fit_setup = report["benchmark_fit_seconds"] - report["benchmark_update_seconds"]
            train_seconds = fixed + fit_setup + 256 / 8 * report["benchmark_update_seconds"]
            eval_seconds = (fixed + 3456 / 1536 * report["cube_seconds"]
                            + 288 / 8 * report["benchmark_decode_seconds"])
            assert report["train_proj_gpu_h"] == pytest.approx(1.15 * train_seconds * 4 / 3600)
            assert report["eval_proj_gpu_h"] == pytest.approx(1.15 * eval_seconds * 4 / 3600)
            assert report["total_proj_gpu_h"] == pytest.approx(
                event["gpu_hours"] + report["train_proj_gpu_h"] + report["eval_proj_gpu_h"])
        else:
            assert report["adapter_sha256"] == stamp["adapter_sha256"]
            execution = report["exec_val"]
            assert report["parity_batch_size"] == 4
            assert execution["ordinary_episodes"] == 192
            assert execution["pin_orbit_episodes"] == execution["parity_count"] == 96
            assert execution["episodes"] == execution["deliveries"] == 288
            assert execution["max_new_tokens"] == 128 and execution["first_verb_parity"] == 1.
            pairs = execution["parity_pairs"]
            assert len({(p["group_id"], tuple(p["flips"])) for p in pairs}) == len(pairs) == 96
            assert all(p["fast_first_verb"] == p["full_first_verb"] for p in pairs)
            assert execution["decision_nll_parity"] == 1.
            assert execution["decision_nll_parity_atol"] == .05
            assert execution["decision_nll_abs_diff_max"] == max(
                abs(p["fast_decision_nll"] - p["full_decision_nll"]) for p in pairs) <= .05
            prompts = {sha256(r["prompt_text"].encode()).hexdigest()
                       for r in certified.banks["val_exec_subset"]["rows"] if r["mode"] == "pin_orbit"}
            assert {p["prompt_sha256"] for p in pairs} == prompts
            assert execution["exec_valid_rate"] == execution["syntax_valid_rate"] == 1.
            assert execution["integrity_errors"] == execution["stale_deployments"] == 0
            assert report["gate"]["outcome"] == "ADVANCE_TO_3ARM_C1"
            assert report["gate"]["outcome"] in path.with_suffix(".md").read_text()

    # Changed child weights must fail authentication before the first forward.
    binding = {k: state[k] for k in BINDING}
    ticket = dict(ledger_id=state["ledger_id"], train_metadata=train["metadata"])
    next(iter(payload["weights"].values())).add_(1.)
    torch.save(payload, dest / "adapter.pt")
    with pytest.raises(ValueError):
        runner._restore_continuation(_bundle(), dest, ticket, binding, synthetic=True)


def test_four_rank_gloo_child_continuation(tmp_path, certified, monkeypatch):
    source, adapter, digest = _source(tmp_path / "parent")
    binding = dict(source_adapter_sha256=digest, source_parent_ledger_sha256=sha256(source.read_bytes()).hexdigest(),
                   cpu_certificate_sha256=runner.CPU_CERTIFICATE_SHA256)
    parent, diag = _failed_diag(tmp_path / "frozen", certified.directory, monkeypatch, binding, _bundle().digests)
    with pytest.raises(ValueError, match="repricing failed"), protocol.RouteCC3P1Ledger(parent).stage(
            "train", **binding):
        pytest.fail("Parent must remain closed")
    out = tmp_path / "child"
    auth_path = out / protocol.ROUTE_C_C3P1_CHILD_AUTH_NAME
    auth = protocol.build_c3p1_child_authorization(
        parent, diag, datasets_dir=certified.directory, implementation_sha=IMPLEMENTATION_SHA,
        out_path=auth_path, synthetic=True)
    original = {p: p.read_bytes() for p in (source, adapter, adapter.with_name("xpsr96_adapter.json"),
                                             parent, diag, auth_path)}
    suffixes = sorted({r["action_text"][3:] for r in certified.banks["train"]["rows"]})
    options = dict(parent_diag_ledger=parent, parent_diag_report=diag, child_auth=auth_path)
    torch.multiprocessing.spawn(
        _rehearsal_worker, args=(tmp_path, certified.directory, suffixes, digest, options), nprocs=4)
    assert all(p.read_bytes() == raw for p, raw in original.items())
    assert json.loads(diag.read_bytes())["repricing_passed"] is False
    ledger = protocol.RouteCC3P1ChildLedger(
        out / protocol.ROUTE_C_C3P1_CHILD_LEDGER_NAME, parent_diag_ledger_path=parent,
        parent_diag_report_path=diag, authorization_path=auth_path, datasets_dir=certified.directory, synthetic=True)
    state = ledger.verify_no_overruns()
    train, evaluation = state["events"]
    assert [(e["stage"], e["status"]) for e in state["events"]] == [("train", "completed"), ("eval", "completed")]
    assert state["stage_spent"]["diag"] == CARRY_IN
    assert state["child_spent"] == train["gpu_hours"] + evaluation["gpu_hours"]
    assert state["cumulative_total_spent"] == CARRY_IN + state["child_spent"] <= 2.5
    stamp = json.loads((out / "models" / "hegel_c3p1" / "xpsr96_adapter.json").read_bytes())
    assert neural_data._digest(stamp) == train["metadata"]["stamp_sha256"]
    _check_updates(stamp["updates_log"])
    path = out / "xpsr96_route_c_c3p1_eval_report.json"
    assert sha256(path.read_bytes()).hexdigest() == evaluation["metadata"]["report_sha256"]
    report = json.loads(path.read_bytes())
    for record in (stamp, report):
        assert record["ledger_id"] == state["ledger_id"] != auth["parent_diag_ledger_id"]
        assert record["child_continuation"] is True and record["carry_in_gpu_hours"] == CARRY_IN
        assert record["cumulative_cap_gpu_h"] == 2.5
        assert record["adapter_sha256"] == train["metadata"]["adapter_sha256"] != digest
        for key in ("parent_diag_ledger_sha256", "parent_diag_report_sha256", "authorization_sha256",
                    "implementation_sha", "implementation_files_sha256", "runtime_config", "dataset_sha256s", *binding):
            assert record[key] == auth[key]
    assert 0 < report["wall_seconds"] <= evaluation["wall_seconds"]
    assert 0 < report["gpu_hours"] == report["wall_seconds"] / 900 <= evaluation["gpu_hours"]
    assert report["child_spent"] == train["gpu_hours"] + report["gpu_hours"]
    assert report["cumulative_total_spent"] == CARRY_IN + report["child_spent"] <= state["cumulative_total_spent"]
    assert report["cube_batch_size"] == 8 and report["eval_batch_size"] == report["parity_batch_size"] == 4
    for key in ("train_ref", "standard_val", "reordered_val"):
        rows = certified.banks[key + "_cubes"]["rows"]
        scores = report[key]["predictions"]
        assert list(map(runner._orbit_key, scores)) == list(map(runner._orbit_key, rows))
        assert [p["prompt_sha256"] for p in scores] == [sha256(r["prompt_text"].encode()).hexdigest() for r in rows]
        unique = report[key]["unique_prompt_summary"]
        assert unique["unique_prompts"] + unique["duplicate_prompts"] == report[key]["prompts"] == len(rows)
        assert unique["first_verb_accuracy"] == 1. and 0 <= unique["decision_nll"] <= .5
    assert report["standard_val"]["unique_prompt_summary"]["duplicate_prompts"] == 32
    execution = report["exec_val"]
    assert execution["parity_count"] == 96
    assert execution["first_verb_parity"] == execution["decision_nll_parity"] == 1.
    assert 0 <= execution["decision_nll_abs_diff_max"] <= .05
    assert report["gate"] == protocol.evaluate_c3p1_probe_gate(
        report["train_ref"], report["standard_val"], report["reordered_val"], execution)
    assert report["gate"]["outcome"] == "ADVANCE_TO_3ARM_C1"
    markdown = path.with_suffix(".md").read_text()
    assert all(term in markdown for term in ("1504 unique prompts", "median", "p95", "maximum", "0.05"))


def test_gradient_diagnostics_preserve_accumulation_and_full_update():
    param = nn.Parameter(torch.tensor([1., 2., 3., 4., 5.]))
    bundle = SimpleNamespace(trainable={"adapter": param})
    scaler = torch.amp.GradScaler("cpu", init_scale=8.)
    param.grad = previous = torch.full_like(param, 3.)
    saved = previous.clone()
    rows = param.square().split((2, 3))
    buffers = {}
    for row in rows:
        runner._component_grads(bundle, [row], [1], 5, 2, buffers, scaler)
    norms = runner._component_norms(buffers, scaler.get_scale())
    assert param.grad is previous and torch.equal(param.grad, saved)
    assert norms["decision_grad_norm"] == pytest.approx(math.hypot(2, 4))
    assert norms["payload_grad_norm"] == pytest.approx(2 * math.hypot(1, 3, 5) / 3)
    runner.dual_loss(rows, [1, 1], 5, 2, 1).backward()
    expected = saved + param.detach() / 5
    expected[[1, 3]] += param.detach()[[1, 3]] / 2
    torch.testing.assert_close(param.grad, expected)


def test_attempt_cap_matches_frozen_evaluator_in_mixed_batch(monkeypatch):
    # Stagger the two caps so the same rollout step has both kinds of turn.
    population = data.generate_c3p1_val_worlds()
    worlds = [next(w for w in population if w.domain == d) for d in ("D1", "D2")]
    batch = [dict(world_id=w.world_id, parent_id=w.parent_id, domain=w.domain,
                  split=w.split, mode="ordinary", shock=w.shock, t=0) for w in worlds]
    bundle = _bundle()
    monkeypatch.setitem(VERBS, "I", 40)
    bundle.tokenizer.pieces[40] = "I"

    def inspect(prompt):
        view = memory.decode_prompt(prompt)
        if (view["domain"], view["t"]) in (("D1", 0), ("D2", 1)):
            return ["I", "T"]
        return ["A"]

    bundle.model.teacher = SimpleNamespace(act=inspect)
    with torch.no_grad():
        # Greedy I wins by a wide margin, but S beats A under full-command scoring.
        bundle.model.adapters.default.weight[0, VERBS["S"]] = 1.
    reference = neural_eval.evaluate_worlds_batched(
        bundle, "hegel", [replace(w, split="xpsr_train") for w in worlds],
        eval_batch_size=2, use_cache=False)
    sessions = {}
    create = runner._session

    def record(row, index):
        session = create(row, index)
        sessions[row["world_id"]] = session
        return session

    monkeypatch.setattr(runner, "_session", record)
    counts, _ = runner._rollout_batch(bundle, batch, {w.world_id: w for w in worlds}, None)
    assert counts["attempt_cap_terminal_constraints"] == 2
    assert counts["integrity_errors"] == counts["replay_errors"] == counts["forced_abstentions"] == 0
    assert counts["deliveries"] == sum(r["delivery"] for r in reference) == 1
    for r in reference:
        session = sessions[r["world_id"]]
        events = [e for e in session.emitted_commands if e["t"] == r["t"]]
        assert [e["wire"] for e in events] == r["transitions"]
        assert session.env.outcomes[r["t"]].delivery == r["delivery"]
        assert r["replay_errors"] == r["protocol_errors"] == 0
        if r["attempt_cap_terminal_constraints"]:
            assert events == r["emitted_commands"]
            assert len(events) == 13 and all(e["accepted"] for e in events)
            assert r["transitions"] == [["I", "T"]] * 12 + [["S"]]
            assert events[-1]["constrained"] and events[-1]["stop_reason"] == "eos"
            if r["t"] == 0:
                assert r["delivery"] == 1
