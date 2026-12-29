"""CPU custody, exact supervision, accounting and four-rank rehearsal for C3-P1."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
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
    for options in ({"cube_batch_size": 12}, {}):
        widths.clear()
        wide = runner.score_decision_cubes_batched(bundle, rows, **options)["predictions"]
        assert widths == [12, 4]
        for a, b in zip(narrow, wide, strict=True):
            assert a["prompt_sha256"] == b["prompt_sha256"]
            assert a["first_verb"] == b["first_verb"]
            assert a["decision_nll"] == pytest.approx(b["decision_nll"], abs=1e-5, rel=0)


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


def _rehearsal_worker(rank, root, directory, suffixes, frozen_digest):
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
        for stage in ("diag", "train", "eval"):
            # Start a fresh bundle every time, so execution must reload the settled adapter.
            bundle = _bundle(suffixes)
            assert bundle.ddp is not None and bundle.device.type == "cpu"
            report = runner.run_c3p1_stage(stage, bundle=bundle, **options)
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
    assert len(stamp["updates_log"]) == 256
    for step, update in enumerate(stamp["updates_log"], 1):
        assert update["step"] == step and update["decision_rows"] == 32
        assert update["lr"] == pytest.approx(5e-5 * protocol.c3p1_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(.5 * (update["full_command_ce"] + update["decision_ce"]))
        assert set(update["decision_ce_by_verb"]) == set(VERBS)
        if step == 1 or step % 16 == 0:
            assert 0 < update["decision_grad_norm"] < math.inf
            assert 0 < update["payload_grad_norm"] < math.inf
    for event in (diag, evaluation):
        path = out / f"xpsr96_route_c_c3p1_{event['stage']}_report.json"
        assert sha256(path.read_bytes()).hexdigest() == event["metadata"]["report_sha256"]
        report = json.loads(path.read_bytes())
        assert report["ledger_id"] == state["ledger_id"]
        assert report["gpu_hours"] == event["gpu_hours"]
        assert report["max_new_tokens"] == report["decision_token_index"] + 1 == 2
        assert report["cube_batch_size"] == 12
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
            assert execution["ordinary_episodes"] == 192
            assert execution["pin_orbit_episodes"] == execution["parity_count"] == 96
            assert execution["episodes"] == execution["deliveries"] == 288
            assert execution["max_new_tokens"] == 128 and execution["first_verb_parity"] == 1.
            pairs = execution["parity_pairs"]
            assert len({(p["group_id"], tuple(p["flips"])) for p in pairs}) == len(pairs) == 96
            assert all(p["fast_first_verb"] == p["full_first_verb"] for p in pairs)
            assert execution["decision_nll_parity"] == 1.
            assert all(p["fast_decision_nll"] == p["full_decision_nll"] for p in pairs)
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
