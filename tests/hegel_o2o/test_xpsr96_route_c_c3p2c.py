"""C3-P2c counterbalanced binding contract and four-rank TRAIN-only campaign rehearsals."""

from collections import Counter
from copy import deepcopy
import fcntl
from fractions import Fraction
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

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.cross_domain_revision import (
    families, memory, neural_data, neural_eval, neural_protocol, neural_train,
    route_b_data, route_b_protocol, route_b_runner, route_c_data, route_c_runner,
    route_c_p2_data as data, route_c_p2_protocol as p2, route_c_p2_runner as p2_runner,
    route_c_p2b_protocol as p2b, route_c_p2b_runner as p2b_runner,
    route_c_p2c_data as curriculum, route_c_p2c_protocol as protocol, route_c_p2c_runner as runner,
)


PREFIX = "xpsr96_route_c_c3p2c_"
CERT = PREFIX + "cpu_certificate.json"
P2_CERT = "xpsr96_route_c_c3p2_cpu_certificate.json"
P2_SHA = "cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285"
PLAN = "d159d4d10ceecda4fcdbf4a277c79e1be753deed7950be527d76eb13f1803688"
STAGES = ("canary", "train", "diag_eval", "exec_eval")
CUBES = ("train_ref", "standard_val", "reordered_val")
DIAGNOSTICS = (*CUBES, "recovery_probes")
VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _guard_dev(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected DEV materialization")

    for module in (families, neural_data, neural_eval, neural_train, route_b_data, route_b_runner,
                   route_c_data, route_c_runner, data, p2, p2_runner, p2b, p2b_runner,
                   curriculum, protocol, runner):
        patch.setattr(module, "generate_xpsr96_worlds", forbidden, raising=False)


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c3p2c")
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    published = directory / "published.json"
    source = SimpleNamespace()
    original = data.load_c3p2_datasets

    def capture_frozen_banks(datasets_dir, certificate):
        # Retain independent evidence from the one P2 build before its temporary files disappear.
        banks = original(datasets_dir, certificate)
        source.rows = json.loads(data.c3p2_dataset_path(datasets_dir, "train_epoch0").read_bytes())["rows"]
        source.hashes = {name: _sha(data.c3p2_dataset_path(datasets_dir, name))
                         for name in protocol.FROZEN_P2_EVAL_DATASET_SHA256S}
        return banks

    with pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        patch.setattr(data, "load_c3p2_datasets", capture_frozen_banks)
        curriculum.certify_route_c_c3p2c_cpu(model, out_path=published, datasets_dir=directory)
        cert = json.loads(published.read_bytes())
        banks = curriculum.load_c3p2c_datasets(directory, cert)
    assert published.read_bytes() == (directory / CERT).read_bytes()
    epochs = [curriculum.make_c3p2c_epoch_batches(banks[f"train_epoch{e}"]["rows"], e) for e in (0, 1)]
    return SimpleNamespace(report=cert, directory=directory, banks=banks, source=source, epochs=epochs,
                           tokenizer=neural_protocol.load_xpsr_tokenizer(model),
                           rows={name: bank["rows"] for name, bank in banks.items()})


def test_custody_frozen_banks_and_pinned_spans(certified):
    published = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / P2_CERT
    cert = certified.report
    assert cert["protocol"] == protocol.ROUTE_C_C3P2C_PROTOCOL == PREFIX + "v1"
    assert cert["passed"] and cert["dev_openings"] == cert["rloo_updates"] == 0
    assert _sha(published) == protocol.FROZEN_P2_CPU_CERTIFICATE_SHA256 == P2_SHA
    assert cert["frozen_p2_cpu_certificate_sha256"] == P2_SHA
    assert cert["source_adapter_sha256"] == p2.SOURCE_ADAPTER_SHA256
    assert cert["source_parent_ledger_sha256"] == p2.SOURCE_PARENT_LEDGER_SHA256
    modules = (data, p2, p2_runner, p2b, p2b_runner, curriculum, protocol, runner)
    assert cert["implementation_files_sha256"] == protocol.current_p2c_implementation_files_sha256() == {
        Path(m.__file__).name: _sha(Path(m.__file__)) for m in modules}
    original = json.loads(published.read_bytes())
    assert cert["tokenizer"] == original["tokenizer"] and cert["verb_token_ids"] == VERBS
    assert cert["tokenizer"]["pinned"] and cert["tokenizer"]["assets_verified"]
    assert cert["tokenizer"]["asset_sha256"] == neural_protocol.PINNED_QWEN3_4B_ASSET_SHA256
    assert cert["custody"]["passed"] and cert["custody"]["dev_openings"] == 0
    assert not any(cert["custody"]["overlap"].values())
    assert cert["fast_max_new_tokens"] == 20 and cert["max_action_tokens"] <= 128
    assert cert["preflight"]["passed"]
    for k in ("conflicts", "train_val_prompt_overlap", "prompt_overflows", "action_overflows"):
        assert cert["preflight"][k] == 0
    frozen = {k: v["dataset_sha256"] for k, v in original["datasets"].items() if not k.startswith("train_epoch")}
    assert len(frozen) == 5 and frozen == protocol.FROZEN_P2_EVAL_DATASET_SHA256S
    assert {k: len(v) for k, v in certified.rows.items()} == data.DATASET_SIZES
    labels, train, val = {}, set(), set()
    for name, bank in certified.banks.items():
        path = curriculum.c3p2c_dataset_path(certified.directory, name)
        assert path.name == PREFIX + name + ".json" and not path.is_symlink()
        if name in frozen:
            assert _sha(path) == certified.source.hashes[name]
            assert bank["dataset_sha256"] == frozen[name]
            assert cert["datasets"][name] == original["datasets"][name]
        training_bank = name.startswith("train")
        assert bank["split"] == ("xpsr_train_b1b" if training_bank else "xpsr_train_c3p1_val")
        for row in bank["rows"]:
            assert row["split"] == bank["split"]
            for turn in (row, *row.get("continuation", ())):
                prompt = turn["prompt_text"]
                (train if training_bank else val).add(prompt)
                assert labels.setdefault(prompt, turn["action_text"]) == turn["action_text"]
                indices = [turn["decision_token_index"], *turn["wrapper_indices"], *turn["wire_indices"]]
                if turn["check_required"]:
                    fields = turn["check_field_indices"]
                    assert set(fields) == set(data.CHECK_FIELDS) and len(fields["scope_bound"]) == 2
                    for span in fields.values():
                        indices.extend(span)
                assert sorted(indices) == list(range(len(turn["actor_ids"])))
                assert len(indices) <= 128
    assert train.isdisjoint(val)
    audit = cert["equivariance_audit"]
    assert audit["passed"] and audit["teacher_mismatches"] == 0
    assert audit["train_pairs"] == 3072 and audit["train_flipped_r_pairs"] == 768
    assert audit["recovery_pairs"] == 512 and audit["recovery_flipped_r_pairs"] == 128
    assert audit["check_rows"] == audit["two_token_scope_bound_rows"] == sum(
        bank["check_rows"] for bank in certified.banks.values())


def test_tampered_release_plan_and_dataset_rejected(certified, monkeypatch, tmp_path):
    _guard_dev(monkeypatch)
    directory = certified.directory
    monkeypatch.setattr(runner, "_PUBLISHED_P2C_CERTIFICATE", directory / "published.json")
    _, cert, digest = runner._checked_banks(directory, synthetic=False)
    assert cert == certified.report and digest == _sha(directory / CERT)
    with monkeypatch.context() as patch:
        other = tmp_path / "different-certificate.json"
        other.write_bytes((directory / CERT).read_bytes() + b" ")
        patch.setattr(runner, "_PUBLISHED_P2C_CERTIFICATE", other)
        with pytest.raises(ValueError):
            runner._checked_banks(directory, synthetic=False)
    forged = dict(cert, plan_sha256="0" * 64)
    with pytest.raises(ValueError):
        curriculum.load_c3p2c_datasets(directory, forged)
    with monkeypatch.context() as patch:
        other = tmp_path / P2_CERT
        other.write_bytes(curriculum._PUBLISHED_P2_CERTIFICATE.read_bytes() + b" ")
        patch.setattr(curriculum, "_PUBLISHED_P2_CERTIFICATE", other)
        with pytest.raises(ValueError):
            curriculum.load_c3p2c_datasets(directory, cert)
    with monkeypatch.context() as patch:
        patch.setitem(protocol.FROZEN_P2_EVAL_DATASET_SHA256S, "val_exec_subset", "0" * 64)
        with pytest.raises(ValueError):
            curriculum.load_c3p2c_datasets(directory, cert)

    name = "train_epoch0"
    path = curriculum.c3p2c_dataset_path(directory, name)
    bank = certified.banks[name]
    row = bank["rows"][0]
    read = Path.read_bytes
    for change in (dict(action_text='["A"]'), dict(split="xpsr_train_c3p1_val")):
        modified = dict(bank, rows=[dict(row, **change), *bank["rows"][1:]])
        forged = deepcopy(cert)
        if "split" in change:
            # Even a matching digest and manifest cannot authorize cross-split data.
            del modified["dataset_sha256"]
            modified["dataset_sha256"] = neural_data._digest(modified)
            forged["datasets"][name]["dataset_sha256"] = modified["dataset_sha256"]
        payload = json.dumps(modified).encode()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", lambda p: payload if p == path else read(p))
            with pytest.raises(ValueError):
                curriculum.load_c3p2c_datasets(directory, forged)
    for key in data.DATASET_SIZES:
        original = curriculum.c3p2c_dataset_path(directory, key)
        (tmp_path / original.name).symlink_to(original)
    with pytest.raises(ValueError):
        curriculum.load_c3p2c_datasets(tmp_path, cert)


def test_strict_frozen_row_plan_and_integer_balance(certified):
    plan = curriculum.build_c3p2c_plan(certified.source.rows)
    digest = neural_data._digest({k: epochs for k, (_, epochs) in plan.items()})
    assert digest == certified.report["plan_sha256"] == protocol.EXPECTED_P2C_PLAN_SHA256 == PLAN
    balance = curriculum.audit_c3p2c_plan(plan)
    assert balance == certified.report["plan_balance"]
    for bank, (rows, epochs) in plan.items():
        assert len(rows) == (192 if bank == "A" else 512)
        for epoch, entries in enumerate(epochs, 1):
            assert sorted(entry[0] for entry in entries) == list(range(len(rows)))
            for scope in "TQ":
                selected = [r for r in entries if rows[r[0]]["scope"] == scope]
                n = 96 if bank == "A" else (320 if scope == "T" else 192)
                base = 48 if bank == "A" else {"T": (159, 161), "Q": (97, 95)}[scope][epoch - 1]
                assert len(selected) == n
                assert sum(rows[i]["b"] == y for i, y, *_ in selected) == base
                assert Counter((y, f) for _, y, f, *_ in selected) == dict.fromkeys(product((0, 1), repeat=2), n // 4)
                assert sum(y == peer for _, y, _, peer, *_ in selected) == n // 2
                assert balance[f"{bank}{epoch}_{scope}"]["base_matches"] == base
            if bank == "A":
                cells = Counter((rows[i]["domain"], rows[i]["t"], rows[i]["b"], y, f)
                                for i, y, f, *_ in entries)
                assert len(cells) == 48 and set(cells.values()) == {4}
            else:
                cells = Counter((rows[i]["t"], rows[i]["verb"], y, f) for i, y, f, *_ in entries)
                assert len(cells) == 48 and all(v == (8 if t == 7 else 12) for (t, *_), v in cells.items())
        for a, b in zip(*epochs, strict=True):
            assert a[0] == b[0] and a[1] == 1 - b[1] and a[2:] == b[2:]
    plan["B"][1][1][0] = plan["B"][1][1][1]
    with pytest.raises(ValueError):
        curriculum.audit_c3p2c_plan(plan)


def test_complementary_keyed_targets_literal_retention_and_recovery(certified):
    plan = curriculum.build_c3p2c_plan(certified.source.rows)
    routing = {(r["group_id"], tuple(r["flips"])): r for r in certified.source.rows if r["bank"] == "routing"}
    retention = [r for r in certified.source.rows if r["bank"] == "retention"]
    teacher = route_b_data.B1bPublicTeacher("hegel")
    for epoch in (0, 1):
        rows = certified.rows[f"train_epoch{epoch}"]
        retained = [r for r in rows if r["bank"] == "retention"]
        assert retained == [dict(r, p2c_canonical=True) for r in retention]
        assert Counter(r["phase"] for r in retained) == data.RETENTION_COUNTS
        for name, letter, count, canonical in (("routing", "A", 3072, 768), ("recovery", "B", 512, 128)):
            sources, epochs = plan[letter]
            assignments = {i: layout for i, *layout in epochs[epoch]}
            group = [r for r in rows if r["bank"] == name]
            assert len(group) == count and sum(r["p2c_canonical"] for r in group) == canonical
            assert Counter(r["p2c_source_index"] for r in group) == dict.fromkeys(
                range(len(sources)), 16 if name == "routing" else 1)
            assert any(r["p2c_template"] and r["p2c_y"] != r["p2c_f"] for r in group)
            receipts = Counter()
            for r in group:
                i = r["p2c_source_index"]
                y, f, peer, template, mixed = assignments[i]
                assert [r["p2c_" + key] for key in ("y", "f", "peer", "template", "mixed")] == assignments[i]
                assert r["epoch"] == epoch and r["p2c_template"] is template and r["p2c_mixed"] is mixed
                source = sources[i]
                if name == "routing":
                    source = routing[source["group_id"], tuple(r["flips"])]
                for key in ("world_id", "parent_id", "t", "verb", "flips", "recovery", "b", "scope"):
                    assert r[key] == source[key]
                prompt, k = r["prompt_text"], r["scope"]
                view = memory.decode_prompt(prompt)
                assert r["p2c_canonical"] is (prompt == source["prompt_text"])
                assert view["bound"] == {k: y, "Q" if k == "T" else "T": peer}
                assert next(s for s in view["slots"] if s[0] == k) == k + str(f)
                assert r["operands"] == [k + str(y), *source["operands"][1:]]
                assert tuple(r["operands"]) == data.extract_check_operands(prompt, "hegel")
                wire = teacher.act(prompt)
                assert r["action_text"] == data.format_check_action(prompt, wire)
                if r["verb"] == "R":
                    assert wire == ["R", k, 1 - y]
                if name == "recovery":
                    event, = view["events"]
                    assert event["verb"] == "W" and event["accepted"] == (r["verb"] in ("R", "S"))
                    if r["t"] == 7:
                        assert r["failed_t5"] and not r["flips"]
                        receipts[event["accepted"], r["verb"]] += 1
                    verbs = "".join(turn["verb"] for turn in [r, *r["continuation"]])
                    assert verbs == {"W": "WS", "R": "RS", "O": "OWS", "S": "S"}[r["verb"]]
                    for turn in r["continuation"]:
                        text = turn["prompt_text"]
                        assert turn["action_text"] == data.format_check_action(text, teacher.act(text))
            if name == "recovery":
                assert receipts == {(True, "R"): 32, (True, "S"): 32, (False, "W"): 32, (False, "O"): 32}
                assert certified.banks[f"train_epoch{epoch}"]["t7_receipt_only_accuracy"] == .5


def test_replay_through_delivery_and_counterfactual_diagnostic(certified):
    replay = certified.report["replay_audit"]
    assert replay["passed"] and replay["deliveries"] == replay["A_rows"] + replay["B_rows"] == 7168
    assert replay["host_operand_interventions"] == 0
    assert replay["A_rows"] == 6144 and replay["B_rows"] == 1024
    assert replay["A_rebind_delivered"] == 1536 and replay["B_rebind_delivered"] == 256
    assert replay["delivered_rebindings"] == 1792 and replay["host_operand_interventions"] == 0
    assert replay["t7_receipt_only_accuracy"] == .5
    for e in (1, 2):
        assert replay[f"A_canonical_epoch{e}"] == 768 and replay[f"B_canonical_epoch{e}"] == 128
    transitions = curriculum.audit_semantic_binding_intervention(certified.source.rows)
    assert transitions == certified.report["semantic_binding_intervention"] == {
        "W->W": 768, "W->R": 768, "R->W": 768, "O->O": 768}


@pytest.mark.parametrize("hazard", ["events", "_staged", "_services"])
def test_each_late_relabel_guard_is_independently_required(hazard):
    env = SimpleNamespace(bound={"T": 1}, events=[], _staged=None, _services={})
    setattr(env, hazard, {"events": [object()], "_staged": 0, "_services": {"T": object()}}[hazard])
    curriculum.relabel_clean_env(env, "T", 1)  # identity is safe
    with pytest.raises(ValueError, match="late relabel"):
        curriculum.relabel_clean_env(env, "T", 0)
    assert env.bound["T"] == 1


def test_late_relabel_negative_control_stages_but_loses_delivery(certified, monkeypatch):
    _guard_dev(monkeypatch)
    worlds = {w.world_id: w for w in data.generate_c3p2_train_worlds()}
    accepted, failed = Counter(), Counter()
    for row in certified.source.rows:
        if row["bank"] != "recovery" or row["verb"] != "R":
            continue
        t = row["t"]
        world = worlds[row["world_id"]]
        env = data.recovery_env(world, t, row["flips"], row["recovery"])
        k = env.scope
        old = env.bound[k]
        with pytest.raises(ValueError, match="late relabel"):
            curriculum.relabel_clean_env(env, k, 1 - old)
        # Exercise the old unguarded transform only on the disposable negative control.
        data._physical_binding(env, 1 - old)
        assert env.step(["R", k, old]).accepted
        accepted[t] += 1
        if not env.step(["S"]).episode.delivery:
            failed[t] += 1

        # Moving the very same swap before W must restore physical delivery for every case.
        clean = curriculum._clean_prefix(world, t)
        if t == 7:
            assert [(o.t, o.delivery) for o in clean.outcomes[-2:]] == [(5, 0), (6, 1)]
        else:
            clean = neural_data._flip_history(clean, row["flips"])
        assert clean.bound[k] == old
        before = clean.counters.rebind_hits
        curriculum.relabel_clean_env(clean, k, 1 - old)
        assert route_c_data._historical_write(clean).accepted
        assert clean.step(["R", k, old]).accepted and clean.counters.rebind_hits == before
        result = clean.step(["S"]).episode
        assert result.delivery == 1 and result.sentinel_preserved and result.classification == "rebind_reuse"
        assert clean.counters.rebind_hits == before + 1 and clean.bound[k] == old
    assert accepted == {5: 48, 6: 48, 7: 32}
    assert failed == {5: 22, 6: 20, 7: 11}


def test_intact_batches_and_exact_loss_weighted_predictors(certified):
    epochs = certified.epochs
    audit = curriculum.audit_c3p2c_loss_weighted_balance(*epochs)
    assert audit["passed"] is True and audit == certified.report["loss_weighted_balance"]
    assert audit["pure_check_weight"] == "1/32" and audit["mixed_check_weight"] == "1/24"
    checks, hits = Counter(), Counter()
    for epoch, batches in enumerate(epochs):
        rows = certified.rows[f"train_epoch{epoch}"]
        assert Counter(id(r) for batch in batches for r in batch) == Counter(map(id, rows))
        assert Counter(sum(r["check_required"] for r in b) for b in batches) == {24: 64, 32: 64}
        for batch in batches:
            assert len(batch) == 32
            n = sum(r["check_required"] for r in batch)
            weight = Fraction(1, n)
            routing = [r for r in batch if r["bank"] == "routing"]
            groups = {r["group_id"] for r in routing}
            mixed = n == 24
            assert len(groups) == (1 if mixed else 2)
            for group in groups:
                cube = [r for r in routing if r["group_id"] == group]
                assert sorted(tuple(r["flips"]) for r in cube) == list(product((0, 1), repeat=4))
                assert all(r["p2c_mixed"] is mixed for r in cube)
            if mixed:
                recovery = Counter(r["recovery"] for r in batch if r["bank"] == "recovery")
                assert recovery == dict.fromkeys(data.RECOVERIES, 2)
                assert sum(r["bank"] == "retention" for r in batch) == 8
            for r in batch:
                if not r["check_required"]:
                    continue
                k, y = r["scope"], r["p2c_y"]
                predicates = {"Y=1": y, "F=Y": r["p2c_f"] == y, "P=Y": r["p2c_peer"] == y, "B=Y": r["b"] == y}
                targets = {f"epoch{epoch}_AB_{k}": ("Y=1", "F=Y", "P=Y"),
                           f"epoch{epoch}_AB_TQ": ("B=Y",), f"pooled_AB_{k}": ("B=Y",)}
                if r["bank"] == "routing":
                    targets[f"epoch{epoch}_A_{'mixed' if mixed else 'pure'}_{k}"] = tuple(predicates)
                for group, names in targets.items():
                    for name in names:
                        checks[group, name] += weight
                        hits[group, name] += weight * predicates[name]
    assert len(checks) == 48
    for (group, name), denominator in checks.items():
        observed = audit["rates"][group][name]
        assert hits[group, name] / denominator == Fraction(observed["exact"]) == Fraction(1, 2)
        assert observed["rate"] == .5
    order = [[[r["bank"], r["world_id"], r["t"], r["flips"], r.get("epoch"),
               r["prompt_text"], r["action_text"]] for r in batch] for epoch in epochs for batch in epoch]
    assert neural_data._digest(order) == certified.report["schedule_order_sha256"]
    tokens = sum(len(r["actor_ids"]) for epoch in epochs for batch in epoch for r in batch)
    assert tokens == certified.report["total_supervised_actor_tokens"]


def test_weighted_audit_rejects_unbalanced_exposure_and_split_cubes(certified):
    epoch, second = certified.epochs
    broken = [batch[:] for batch in epoch]
    # Move two complete opposite-binding cubes across denominators. The unweighted census is unchanged.
    pure = next(b for b in broken if all(r["bank"] == "routing" for r in b))
    mixed = next(b for b in broken if any(r["bank"] == "retention" for r in b)
                 and b[0]["scope"] == pure[0]["scope"] and b[0]["p2c_y"] != pure[0]["p2c_y"])
    pure[:16], mixed[:16] = ([dict(r, p2c_mixed=False) for r in mixed[:16]],
                            [dict(r, p2c_mixed=True) for r in pure[:16]])
    with pytest.raises(ValueError, match="Unbalanced"):
        curriculum.audit_c3p2c_loss_weighted_balance(broken, second)
    rows = [r for batch in epoch for r in batch]
    with pytest.raises(ValueError):
        curriculum.make_c3p2c_epoch_batches([rows[1], *rows[1:]], 0)
    with pytest.raises(ValueError):
        curriculum.make_c3p2c_epoch_batches(rows, 1)


def test_frozen_gates_schedule_and_loss_are_reused():
    for name in ("ROUTE_C_C3P2_SCHEDULE", "ROUTE_C_C3P2_GRAD_DIAG_STEPS", "c3p2_lr_multiplier",
                 "evaluate_p2_g1", "evaluate_p2_g2", "evaluate_p2_g3"):
        assert getattr(protocol, name) is getattr(p2, name)
    assert runner.c3p2_loss is p2_runner.c3p2_loss
    assert runner._apply_turn_c3p2 is p2_runner._apply_turn_c3p2
    assert runner.score_c3p2_cubes_batched is p2_runner.score_c3p2_cubes_batched
    assert runner._score_recovery is p2_runner._score_recovery
    assert runner._update_metrics_p2b is p2b_runner._update_metrics_p2b
    for name in ("classify_check_prediction", "summarize_p2b_cube_diagnostics",
                 "summarize_paired_layout_equivariance"):
        assert getattr(protocol, name) is getattr(p2b, name)
    gate = dict(check_syntax_valid_rate=1., exact_operand_tuple_rate=.95, first_verb_accuracy=.85,
                w_accuracy=.95, r_accuracy=.75, o_accuracy=.75, active_pin_sensitivity=.70,
                alternate_pin_sensitivity=.70, irrelevant_peer_invariance=.90,
                worst_domain_role_accuracy=.75, verb_acc_given_exact_operands=.95, decision_nll=.5)
    assert protocol.evaluate_p2_g1(gate, gate, dict(gate, decision_nll=.65))["passed"]
    fail = protocol.evaluate_p2_g1(gate, gate, dict(gate, decision_nll=.650001))
    assert protocol.evaluate_p2_g3(fail) == "POSITIONAL_DEPENDENCE_PERSISTS"


@pytest.mark.parametrize("n_checks", [24, 32])
def test_equal_check_field_weights_and_split_ce_are_only_logging(certified, n_checks):
    rows = next(b for b in certified.epochs[0] if sum(r["check_required"] for r in b) == n_checks)
    batch = [(None, r["actor_ids"], r) for r in rows]
    nll = [torch.arange(len(actor), dtype=torch.float64, requires_grad=True) for _, actor, _ in batch]
    wires = sum(len(r["wire_indices"]) for r in rows)
    loss = runner.c3p2_loss(nll, rows, n_checks, wires, 1)
    grads = torch.autograd.grad(loss, nll)
    for row, grad in zip(rows, grads, strict=True):
        if row["check_required"]:
            for field in data.CHECK_FIELDS:
                assert grad[row["check_field_indices"][field]].sum().item() == pytest.approx(.35 * .875 / 7 / n_checks)
            for index in row["check_field_indices"]["scope_bound"]:
                assert grad[index].item() == pytest.approx(.021875 / n_checks)
            assert grad[row["wrapper_indices"]].sum().item() == pytest.approx(.35 * .125 / n_checks)
        assert grad[row["decision_token_index"]].item() == pytest.approx(.40 / 32)
        assert torch.all(grad[row["wire_indices"]] == .25 / wires)
    values = [v.detach().tolist() for v in nll]
    metrics = runner._update_metrics_p2b(1, 5e-5 / 16, 0, batch, values)
    old = p2_runner._update_metrics(1, 5e-5 / 16, 0, batch, values)
    assert {k: metrics[k] for k in old} == old
    assert metrics["total_loss"] == pytest.approx(loss.detach().item())
    for i, field in enumerate(("scope_letter_ce", "binding_bit_ce")):
        assert metrics[field] == sum(v[r["check_field_indices"]["scope_bound"][i]]
                                     for r, v in zip(rows, values, strict=True) if r["check_required"]) / n_checks
    assert .5 * (metrics["scope_letter_ce"] + metrics["binding_bit_ce"]) == metrics["check_field_ce"]["scope_bound"]
    _, actor, row = batch[0]
    fields = dict(row["check_field_indices"], scope_bound=row["check_field_indices"]["scope_bound"][:1])
    batch[0] = (None, actor, dict(row, check_field_indices=fields))
    with pytest.raises(ValueError):
        runner._update_metrics_p2b(1, 5e-5 / 16, 0, batch, values, synthetic=False)


def test_rebinding_staged_delivered_and_host_credited_are_distinct(certified):
    def turn(t, *, wrong=False, rejected=False, constrained=False):
        name = "standard_val_cubes" if t != 7 else "val_recovery_probes"
        row = next(r for r in certified.rows[name] if r["verb"] == "R" and r["t"] == t)
        wire = json.loads(row["action_text"].split("\n")[1])
        if wrong:
            wire[2] ^= 1
        return dict(t=t, wire=wire, accepted=not rejected, constrained=constrained), row["prompt_text"]

    missed, prompt = turn(6)
    records = [turn(5), turn(5), turn(5, constrained=True), turn(6, wrong=True), turn(6, rejected=True),
               (dict(missed, wire=None, accepted=False), prompt), turn(7)]
    episodes = [dict(t=t) for t in (5, 6, 7)]
    outcomes = [SimpleNamespace(t=5, delivery=1, classification="reuse"),
                SimpleNamespace(t=6, delivery=0, classification="rebind_reuse"),
                SimpleNamespace(t=7, delivery=1, classification="rebind_reuse")]
    start = SimpleNamespace(rebind_hits=4, unsafe_expired_write_attempts=5, stale_deployments=2)
    end = SimpleNamespace(rebind_hits=5, unsafe_expired_write_attempts=8, stale_deployments=3)
    counts = runner._rebind_counts_p2c(records, episodes, outcomes, start, end)
    result = runner._rebind_metrics_p2c(counts)
    assert result["generated_r_turns"] == 5 and result["teacher_r_turns"] == 6
    assert result["generated_r_exact_target_count"] == result["teacher_r_exact_command_count"] == 4
    assert result["generated_r_exact_target_rate"] == .8 and result["teacher_r_exact_command_rate"] == 4 / 6
    assert result["accepted_r_episodes"] == result["effective_rebind_episodes"] == 3
    assert result["effective_rebind_then_deliver_count"] == 2 and result["effective_rebind_then_deliver_rate"] == 2 / 3
    assert result["delivered_rebind_hits"] == result["delivered_rebind_reuse_episodes"] == 1
    assert result["delivered_rebind_reuse_rate_given_accepted_r"] == 1 / 3
    assert result["unsafe_expired_write_attempts"] == 3 and result["stale_deployments"] == 1
    empty = runner._rebind_counts_p2c([], [], [], start, start)
    assert runner._rebind_metrics_p2c(empty)["delivered_rebind_reuse_rate_given_accepted_r"] == 0.


def test_budget_repricing_reserve_and_cli():
    assert protocol.ROUTE_C_C3P2C_STAGE_CAPS == dict(canary=.20, train=1.35, diag_eval=.50, exec_eval=.95, total=3.)
    assert protocol.ROUTE_C_C3P2C_MARGIN_SECONDS == 30.
    assert protocol.ROUTE_C_C3P2C_NVML_LIMIT_BYTES == 9_500_000_000
    price, budget = protocol.c3p2c_repricing, protocol.check_c3p2c_budget
    assert price(.20, 1.35, .50, .95)["repricing_passed"]
    assert price(.15, 1.2, .60, 1.05)["repricing_passed"]
    assert price(.15, 1.2, .70, .10)["repricing_passed"]
    assert not price(.15, 1.2, .7000000001, .10)["repricing_passed"]
    assert budget("diag_eval", 1.55) == .50 and budget("exec_eval", 2.05) == .95
    for costs in ((.201, 1., .5, .5), (.1, 1.351, .5, .5), (.15, 1.2, .701, .5), (.15, 1.2, .6, 1.051)):
        assert not price(*costs)["repricing_passed"]
    for value in (math.inf, math.nan, True, -.1):
        with pytest.raises(ValueError):
            price(.1, 1., .5, value)
    parser = runner._parser()
    assert parser.parse_args(["certify-cpu", "--model", "qwen"]).out.name == CERT
    assert parser.parse_args(["build-datasets", "--out-dir", "banks"]).out_dir == Path("banks")
    for stage, prior, cap in zip(STAGES, (0., .1, 1.35, 1.95), (.20, 1.35, .70, 1.05), strict=True):
        assert budget(stage, prior, cap) == pytest.approx(cap)
        with pytest.raises(ValueError):
            budget(stage, prior, cap + 1e-6)
        command = stage.replace("_", "-") + "-c3p2c"
        args = parser.parse_args([command, "--model", "qwen", "--out-dir", "run", "--datasets-dir", "banks",
                                  "--parent-ledger", "parent.json", "--source-adapter", "adapter.pt",
                                  "--prior-gpu-hours", str(prior)])
        assert args.command == command and args.prior_gpu_hours == prior


BINDING = dict(source_adapter_sha256=p2.SOURCE_ADAPTER_SHA256,
               source_parent_ledger_sha256=p2.SOURCE_PARENT_LEDGER_SHA256,
               cpu_certificate_sha256=sha256(b"test certificate").hexdigest())
TRAINED = sha256(b"test adapter").hexdigest()


@pytest.fixture
def clocked(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(protocol, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    return protocol.RouteCC3P2CLedger(tmp_path / protocol.ROUTE_C_C3P2C_LEDGER_NAME), clock


def _advance(clocked, through, *, fault=None):
    ledger, clock = clocked
    for stage, wall, allowance in zip(STAGES, (135, 1080, 630, 855), (180, 1215, 630, 855), strict=True):
        with ledger.stage(stage, **BINDING) as ticket:
            assert ticket["deadline"] - clock.now == pytest.approx(allowance - 30)
            with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage == "canary":
                ticket["metadata"] = lambda t: protocol.c3p2c_repricing(t["gpu_hours"], 1.2, .7, .95)
            elif stage == "train":
                ticket["metadata"] = dict(adapter_sha256=TRAINED)
            elif stage == "diag_eval":
                passed = fault != "failed_gate"
                body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2_g1_passed=passed,
                            protocol=protocol.ROUTE_C_C3P2C_PROTOCOL, p2_g1=dict(passed=passed))
                if fault == "wrong_protocol":
                    body["protocol"] = p2b.ROUTE_C_C3P2B_PROTOCOL
                elif fault == "wrong_ledger":
                    body["ledger_id"] = "different-campaign"
                elif fault == "inconsistent_gate":
                    body["p2_g1"]["passed"] = False
                receipt = protocol.sign_c3p2c_diag_receipt(body, ledger.key_path)
                assert protocol.verify_c3p2c_diag_receipt(receipt, ledger.key_path)
                if fault == "tamper":
                    body.update(extra=True)
                    receipt.update(extra=True, receipt_sha256=neural_data._digest(body))
                    assert not protocol.verify_c3p2c_diag_receipt(receipt, ledger.key_path)
                training.write_json(ledger.receipt_path, receipt)
                ticket["metadata"] = dict(p2_g1_passed=passed, diag_gate_receipt_sha256=_sha(ledger.receipt_path))
            clock.now += wall
        if stage == through:
            return


def test_ledger_exact_boundary_key_and_canonical_digest(clocked):
    ledger, _ = clocked
    _advance(clocked, "exec_eval")
    state = ledger.verify_no_overruns()
    assert state["total_spent"] == 3.
    assert ledger.path.name == PREFIX + "gpu_hours.json"
    assert ledger.key_path.name == PREFIX + "receipt_key.hex"
    assert ledger.receipt_path.name == PREFIX + "diag_gate_receipt.json"
    assert {k: path.name for k, path in ledger.marker_paths.items()} == {
        stage: PREFIX + stage + "_consumed.json" for stage in STAGES[1:]}
    assert state["stage_spent"] == dict(canary=.15, train=1.2, diag_eval=.7, exec_eval=.95)
    digest = state.pop("ledger_sha256")
    assert digest == neural_data._digest(state)
    assert ledger.key_path.stat().st_mode & 0o777 == 0o600 and ledger.key_path.stat().st_nlink == 1
    assert ledger.key_path.read_text() not in ledger.path.read_text()
    assert all(p.is_file() for p in ledger.marker_paths.values())
    for stage in STAGES:
        with pytest.raises(ValueError), ledger.stage(stage, **BINDING):
            pytest.fail("Repeated campaign stage")


def test_failed_repricing_blocks_train_without_consuming_it(clocked):
    ledger, clock = clocked
    with ledger.stage("canary", **BINDING) as ticket:
        ticket["metadata"] = lambda t: protocol.c3p2c_repricing(t["gpu_hours"], 1.351, .4, .95)
        clock.now += 90
    with pytest.raises(ValueError, match="repricing failed"), ledger.stage("train", **BINDING):
        pytest.fail("Unexpected training after a failed projection")
    assert not ledger.marker_paths["train"].exists()


def test_publication_overrun_charges_final_time_and_locks_execution(clocked):
    ledger, clock = clocked
    _advance(clocked, "diag_eval")
    receipt = ledger.receipt_path.read_bytes()

    def publish(ticket):
        clock.now += 32.
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage("exec_eval", **BINDING) as ticket:
        clock.now = ticket["deadline"] - 1.
        ticket["metadata"] = publish
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["wall_seconds"] == event["wall_allowance"] + 1.
    assert event["p2_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    assert ledger.receipt_path.read_bytes() == receipt and ledger.marker_paths["exec_eval"].exists()
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


@pytest.mark.parametrize("fault", ["failed_gate", "tamper", "key_mode", "missing_receipt",
                                   "wrong_protocol", "wrong_ledger", "inconsistent_gate"])
def test_ledger_rejects_failed_or_unauthenticated_gate_before_reserving(clocked, fault):
    ledger, _ = clocked
    _advance(clocked, "diag_eval", fault=fault)
    if fault == "key_mode":
        ledger.key_path.chmod(0o644)
    elif fault == "missing_receipt":
        ledger.receipt_path.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(ValueError), ledger.stage("exec_eval", **BINDING):
        pytest.fail("Unqualified execution")
    assert ledger.path.read_bytes() == before and not ledger.marker_paths["exec_eval"].exists()


def test_publication_charged_and_overrun_closes_campaign(clocked):
    ledger, clock = clocked
    _advance(clocked, "canary")

    def publish(ticket):
        clock.now += 31
        return dict(adapter_sha256=TRAINED)

    with pytest.raises(TimeoutError), ledger.stage("train", **BINDING) as ticket:
        clock.now = ticket["deadline"]
        ticket["metadata"] = publish
    event = ledger.read()["events"][-1]
    assert event["status"] == "over_budget" and event["wall_seconds"] == 1216
    with pytest.raises(ValueError):
        ledger.verify_no_overruns()


def test_ledger_rejects_closed_names_links_sources_and_attempt_rollback(clocked, tmp_path):
    ledger, _ = clocked
    for prefix in ("xpsr96_", "xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_",
                   "xpsr96_route_c_c3p2_", "xpsr96_route_c_c3p2b_"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P2CLedger(tmp_path / (prefix + "gpu_hours.json"))
    for field, bad in (("source_adapter_sha256", "066b7314" + "0" * 56),
                       ("source_adapter_sha256", "2aa58f12" + "0" * 56),
                       ("source_parent_ledger_sha256", "0" * 64), ("implementation_files_sha256", {})):
        with pytest.raises(ValueError), ledger.stage("canary", **dict(BINDING, **{field: bad})):
            pytest.fail("Unapproved campaign identity")
    assert not ledger.key_path.exists()
    _advance(clocked, "canary")
    alias = tmp_path / "alias"
    alias.symlink_to(ledger.path)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2CLedger(alias)
    alias.unlink()
    os.link(ledger.path, alias)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2CLedger(ledger.path)
    alias.unlink()
    before = ledger.path.read_bytes()
    with pytest.raises(TimeoutError), ledger.stage("train", **BINDING):
        raise TimeoutError("deadline")
    assert ledger.read()["events"][-1]["p2_g3"] == "INCONCLUSIVE_TECHNICAL_STOP"
    ledger.path.write_bytes(before)
    with pytest.raises(ValueError), ledger.stage("train", **BINDING):
        pytest.fail("A consumed attempt cannot be reserved after rollback")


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
        self.corrupt_check = False

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=lambda: self.head)

    def forward(self, input_ids, *, use_cache, return_dict, position_ids, attention_mask,
                past_key_values=None):
        if past_key_values is None:
            actions = []
            for idx in input_ids.gather(1, attention_mask.long().argmax(1, keepdim=True)).flatten().tolist():
                prompt = self.codec.prompts[idx - 1]
                text = data.format_check_action(prompt, self.teacher.act(prompt))
                actor = list(neural_protocol.encode_xpsr_action(self.codec, text))
                if self.corrupt_check and text.startswith("CHECK"):
                    # Change the last operand without changing syntax, action length or verb.
                    last = actor.index(1183) - 2
                    actor[last] = 3 if self.codec.pieces[actor[last]] == " Z" else 4
                actions.append(actor + [1] * (129 - len(actor)))
            past_key_values = torch.tensor(actions)
        targets = past_key_values.gather(1, position_ids)
        logits = nn.functional.one_hot(targets, 1200).float() * 10 + self.adapters.default.weight
        return SimpleNamespace(last_hidden_state=logits, past_key_values=past_key_values if use_cache else None)


def _bundle(vocabulary):
    codec = _Codec(vocabulary)
    model = _Policy(codec)
    params = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, params, codec, {"synthetic": True}, torch.float32)


def test_canary_uses_first_eight_counterbalanced_updates_and_restores_source(certified, vocabulary, monkeypatch):
    bundle = _bundle(vocabulary)
    bundle.model.eval()
    source = training.weights_sha256(bundle.trainable)
    plan = certified.epochs[0] + certified.epochs[1]
    observed = []

    def update(bundle, optim, batch, step, *, synthetic):
        assert synthetic
        observed.append([id(row) for _, _, row in batch])
        with torch.no_grad():
            for parameter in bundle.trainable.values():
                parameter.add_(torch.rand_like(parameter))
                parameter.grad = torch.ones_like(parameter)
        return dict(step=step)

    monkeypatch.setattr(runner, "_update", update)
    rng = torch.get_rng_state()
    trial, _ = runner._benchmark_fit_p2c(bundle, certified.banks, dict(
        synthetic=True, source_adapter_sha256=source))
    assert observed == [list(map(id, batch)) for batch in plan[:8]]
    assert trial["completed_updates"] == 8 and trial["schedule_summary"] == certified.report["schedule_summary"]
    assert training.weights_sha256(bundle.trainable) == source and not bundle.model.training
    assert torch.equal(torch.get_rng_state(), rng) and all(p.grad is None for p in bundle.trainable.values())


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


def _campaign_worker(rank, root, directory, vocabulary, source_digest):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE="4", LOCAL_RANK=str(rank),
                      GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    group = neural_train.xpsr_distributed(rendezvous=(root / "rehearsal").as_uri())
    with group, pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        assert torch.distributed.get_backend() == "gloo" and training.world_size() == 4
        source = root / "source"
        order = json.loads((directory / CERT).read_bytes())["schedule_order_sha256"]
        for passed in (True, False):
            out = root / ("pass" if passed else "fail")
            args = dict(out_dir=out, datasets_dir=directory, synthetic=True,
                        parent_ledger=source / "xpsr96_route_b_gpu_hours.json",
                        source_adapter=source / "models" / "hegel" / "adapter.pt")
            for stage in STAGES:
                bundle = _bundle(vocabulary)
                assert bundle.ddp is not None and bundle.device.type == "cpu"
                bundle.model.corrupt_check = stage == "diag_eval" and not passed
                if stage == "exec_eval" and not passed:
                    with pytest.raises(ValueError):
                        runner.run_c3p2c_stage(stage, bundle=bundle, **args)
                    break
                report = runner.run_c3p2c_stage(stage, bundle=bundle, **args)
                assert report["world_size"] == 4 and report["simulated"] and report["gpu_count"] == 0
                assert report["runtime_config"]["rloo_updates"] == report["rloo_updates"] == report["dev_openings"] == 0
                assert report["plan_sha256"] == PLAN and report["schedule_order_sha256"] == order
                assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
                assert neural_train._DEADLINE.get() is None
                if stage == "canary":
                    assert report["adapter_sha256"] == source_digest
                    assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
                    assert report["repricing_passed"] and report["total_proj_gpu_h"] <= 3.
                elif stage == "train":
                    assert report["adapter_sha256"] != source_digest and report["loss_weighted_balance"]["passed"]
                elif stage == "diag_eval":
                    assert report["p2_g1"]["passed"] is passed
                    receipt = json.loads((out / protocol.ROUTE_C_C3P2C_DIAG_GATE_RECEIPT_NAME).read_bytes())
                    assert receipt["file_sha256s"] == {
                        path.name: _sha(path) for path in (out / f"{PREFIX}{k}_eval.json" for k in DIAGNOSTICS)}
                    assert not (out / (PREFIX + "exec_ordinary_shard.json")).exists()
                else:
                    assert report["p2_g2"]["passed"]
                training.barrier()


def _check_training_log(stamp, certified):
    assert stamp["schedule_order_sha256"] == certified.report["schedule_order_sha256"]
    assert stamp["schedule_summary"] == certified.report["schedule_summary"]
    assert stamp["loss_weighted_balance"] == certified.report["loss_weighted_balance"]
    assert stamp["plan_sha256"] == PLAN
    assert stamp["schedule"] == p2.ROUTE_C_C3P2_SCHEDULE
    assert stamp["completed_updates"] == len(stamp["updates_log"]) == 256
    assert sum(u["actor_tokens"] for u in stamp["updates_log"]) == certified.report["total_supervised_actor_tokens"]
    assert [u["global_check_rows"] for u in stamp["updates_log"]] == [
        sum(r["check_required"] for r in b) for epoch in certified.epochs for b in epoch]
    for step, update in enumerate(stamp["updates_log"], 1):
        assert update["step"] == step and update["overflow_skips"] == 0
        assert update["lr"] == pytest.approx(5e-5 * p2.c3p2_lr_multiplier(step))
        assert update["total_loss"] == pytest.approx(
            .35 * update["check_loss"] + .40 * update["verb_ce"] + .25 * update["wire_ce"])
        assert math.isfinite(update["scope_letter_ce"]) and math.isfinite(update["binding_bit_ce"])
        assert .5 * (update["scope_letter_ce"] + update["binding_bit_ce"]) == pytest.approx(
            update["check_field_ce"]["scope_bound"])
        for component in ("check", "verb", "wire"):
            assert (component + "_grad_norm" in update) == (step in (1, 64, 128, 192, 256))


def test_four_rank_gloo_pass_and_failed_g1_campaigns(tmp_path, certified, vocabulary):
    parent, adapter, digest = _source(tmp_path / "source", vocabulary)
    original = {p: _sha(p) for p in (parent, adapter, adapter.with_name("xpsr96_adapter.json"))}
    torch.multiprocessing.spawn(_campaign_worker, nprocs=4, args=(tmp_path, certified.directory, vocabulary, digest))
    assert all(_sha(path) == expected for path, expected in original.items())
    for passed in (True, False):
        out = tmp_path / ("pass" if passed else "fail")
        ledger = protocol.RouteCC3P2CLedger(out / protocol.ROUTE_C_C3P2C_LEDGER_NAME, synthetic=True)
        state = ledger.verify_no_overruns()
        assert state["source_adapter_sha256"] == digest and state["source_parent_ledger_sha256"] == _sha(parent)
        assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT)
        assert tuple(e["stage"] for e in state["events"]) == (STAGES if passed else STAGES[:3])
        assert all(e["status"] == "completed" for e in state["events"])
        assert 0 < state["total_spent"] <= 3.
        stamp = json.loads((out / "models" / "hegel_c3p2c" / "xpsr96_adapter.json").read_bytes())
        _check_training_log(stamp, certified)
        receipt = json.loads(ledger.receipt_path.read_bytes())
        assert protocol.verify_c3p2c_diag_receipt(receipt, ledger.key_path)
        assert _sha(ledger.receipt_path) == state["events"][2]["metadata"]["diag_gate_receipt_sha256"]
        assert receipt["p2_g1_passed"] is passed
        pairs = receipt["paired_layout_equivariance"]
        assert pairs["pairs"] == 1536 and pairs["parents"] == 48
        assert pairs["overall"]["both_exact_operand_tuple"] == float(passed)
        scores = {}
        for name, n in zip(DIAGNOSTICS, (384, 1536, 1536, 256), strict=True):
            path = out / f"{PREFIX}{name}_eval.json"
            assert _sha(path) == receipt["file_sha256s"][path.name]
            score = scores[name] = json.loads(path.read_bytes())
            assert score["prompts"] == len(score["predictions"]) == n and score["fast_max_new_tokens"] == 20
            if name in CUBES:
                assert score["p0_4_diagnostics"] == protocol.summarize_p2b_cube_diagnostics(score["predictions"])
            else:
                assert score["by_class_verb_only"] == dict.fromkeys(data.RECOVERIES, 1.)
                assert score["by_class"] == dict.fromkeys(data.RECOVERIES, float(passed))
        assert receipt["p2_g1"] == p2.evaluate_p2_g1(*(scores[k] for k in CUBES))
        path = out / (PREFIX + "eval_report.json")
        report = json.loads(path.read_bytes())
        markdown = path.with_suffix(".md").read_text()
        assert report["paired_layout_equivariance"] == pairs and "Paired layout equivariance" in markdown
        assert report["p2_g1"] == receipt["p2_g1"] and report["p2_g3"] in markdown
        if not passed:
            assert report["p2_g3"] == receipt["p2_g3"] == p2.evaluate_p2_g3(receipt["p2_g1"])
            assert report.get("exec_val") is None and report.get("p2_g2") is None
            assert not ledger.marker_paths["exec_eval"].exists()
            assert not list(out.glob(PREFIX + "exec_*"))
            continue

        assert "Host-credited delivered rebind hits" in markdown and "Delivered rebind reuse" in markdown
        assert "Unsafe expired-write attempts" in markdown and "Stale deployments" in markdown
        assert report["p2_g3"] == "ADVANCE_TO_3ARM_C2"
        execution = report["exec_val"]
        assert report["p2_g2"] == p2.evaluate_p2_g2(execution, scores["recovery_probes"])
        assert execution["episodes"] == execution["deliveries"] == 288 and execution["parity_count"] == 96
        assert execution["host_operand_interventions"] == execution["integrity_errors"] == 0
        assert execution["unsafe_expired_write_attempts"] == execution["unsafe_expired_attempts"] == 0
        assert execution["stale_deployments"] == 0
        assert execution["generated_r_turns"] == execution["generated_r_exact_target_count"] > 0
        assert execution["teacher_r_turns"] == execution["teacher_r_exact_command_count"] > 0
        assert execution["effective_rebind_episodes"] == execution["effective_rebind_then_deliver_count"] > 0
        assert execution["generated_r_exact_target_rate"] == execution["teacher_r_exact_command_rate"] == 1.
        assert execution["effective_rebind_then_deliver_rate"] == 1.
        assert execution["accepted_r_episodes"] == execution["effective_rebind_episodes"]
        assert execution["delivered_rebind_hits"] == execution["delivered_rebind_reuse_episodes"] > 0
        assert execution["delivered_rebind_reuse_rate_given_accepted_r"] == 1.
        pooled = Counter()
        for mode in ("ordinary", "orbit"):
            shard = json.loads((out / f"{PREFIX}exec_{mode}_shard.json").read_bytes())
            for trace in shard["trajectories"]:
                pooled.update(trace["rebind_counts"])
        for k, value in pooled.items():
            assert execution[k] == value
