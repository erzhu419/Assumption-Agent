"""C3-P2b order-only contract and four-rank TRAIN-only campaign rehearsals."""

from collections import Counter
from copy import deepcopy
import fcntl
from hashlib import sha256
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
    route_c_p2b_protocol as protocol, route_c_p2b_runner as runner, teachers,
)


PREFIX = "xpsr96_route_c_c3p2b_"
CERT = PREFIX + "cpu_certificate.json"
P2_CERT = "xpsr96_route_c_c3p2_cpu_certificate.json"
P2_SHA = "cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285"
ORDER = "5f1787e4ae9c85f16d7bc4b73ec1fda93999d2b1604e53d4d499f4aaf398050f"
STAGES = ("canary", "train", "diag_eval", "exec_eval")
CUBES = ("train_ref", "standard_val", "reordered_val")
DIAGNOSTICS = (*CUBES, "recovery_probes")
VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _key(row):
    return row["world_id"], row["t"], tuple(row["flips"])


def _guard_dev(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected DEV materialization")

    for module in (families, neural_data, neural_eval, neural_train, route_b_data, route_b_runner,
                   route_c_data, route_c_runner, data, p2, p2_runner, protocol, runner):
        patch.setattr(module, "generate_xpsr96_worlds", forbidden, raising=False)


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c3p2b")
    model = Path(os.getenv("XPSR96_TOKENIZER_DIR") or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    output = directory / "published.json"
    with pytest.MonkeyPatch.context() as patch:
        _guard_dev(patch)
        protocol.certify_route_c_c3p2b_cpu(model, out_path=output, datasets_dir=directory)
        baseline = json.loads((directory / P2_CERT).read_bytes())
        banks = data.load_c3p2_datasets(directory, baseline)
    assert output.read_bytes() == (directory / CERT).read_bytes()
    return SimpleNamespace(report=json.loads(output.read_bytes()), directory=directory, banks=banks,
                           tokenizer=neural_protocol.load_xpsr_tokenizer(model),
                           rows={name: bank["rows"] for name, bank in banks.items()})


def test_frozen_certificate_all_seven_banks_and_train_only_custody(certified):
    published = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / P2_CERT
    assert _sha(published) == _sha(certified.directory / P2_CERT) == protocol.FROZEN_P2_CPU_CERTIFICATE_SHA256 == P2_SHA
    original = json.loads(published.read_bytes())
    cert = certified.report
    assert cert["protocol"] == protocol.ROUTE_C_C3P2B_PROTOCOL == PREFIX + "v1"
    assert cert["passed"] and cert["frozen_p2_cpu_certificate_sha256"] == P2_SHA
    assert cert["implementation_files_sha256"] == protocol.current_p2b_implementation_files_sha256() == {
        Path(m.__file__).name: _sha(Path(m.__file__)) for m in (data, p2, p2_runner, protocol, runner)}
    for field in ("tokenizer", "custody", "preflight", "datasets", "verb_token_ids"):
        assert cert[field] == original[field]
    assert cert["custody"]["dev_openings"] == 0 and not any(cert["custody"]["overlap"].values())
    assert cert["fast_max_new_tokens"] == 20 and cert["verb_token_ids"] == VERBS
    digests = {name: bank["dataset_sha256"] for name, bank in original["datasets"].items()}
    assert len(digests) == 7 and digests == protocol.FROZEN_P2_DATASET_SHA256S
    for name, bank in certified.banks.items():
        assert bank["dataset_sha256"] == digests[name]
        assert bank["split"] == ("xpsr_train_b1b" if name.startswith("train") else "xpsr_train_c3p1_val")
        assert all(r["split"] == bank["split"] for r in bank["rows"])


def test_reject_tampered_publication_bank_and_p2b_certificate(certified, tmp_path, monkeypatch):
    _guard_dev(monkeypatch)
    directory = certified.directory
    monkeypatch.setattr(runner, "_PUBLISHED_P2B_CERTIFICATE", directory / "published.json")
    _, cert, digest = runner._checked_banks(directory, synthetic=False)
    assert cert == certified.report and digest == _sha(directory / CERT)
    corrupt = tmp_path / P2_CERT
    corrupt.write_bytes((directory / P2_CERT).read_bytes() + b" ")
    with monkeypatch.context() as patch:
        patch.setattr(protocol, "_PUBLISHED_P2_CERTIFICATE", corrupt)
        with pytest.raises(ValueError):
            runner._checked_banks(directory, synthetic=False)

    # Substitute corrupted bytes only at read time to leave the module fixture intact.
    read = Path.read_bytes
    forged = deepcopy(cert)
    forged["schedule_summary"]["order_sha256"] = "0" * 64
    bank_path = data.c3p2_dataset_path(directory, "train_epoch0")
    bank = dict(certified.banks["train_epoch0"])
    bank["rows"] = [dict(bank["rows"][0], verb="A"), *bank["rows"][1:]]
    for path, obj in ((directory / CERT, forged), (bank_path, bank)):
        payload = json.dumps(obj).encode()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", lambda p: payload if p == path else read(p))
            with pytest.raises(ValueError):
                runner._checked_banks(directory, synthetic=True)
    with monkeypatch.context() as patch:
        patch.setitem(protocol.FROZEN_P2_DATASET_SHA256S, "val_exec_subset", "0" * 64)
        with pytest.raises(ValueError):
            runner._checked_banks(directory, synthetic=False)


def _original_batches(certified):
    return [batch for e in (0, 1)
            for batch in data.make_c3p2_epoch_batches(certified.rows[f"train_epoch{e}"], e)]


def test_every_position_and_every_stratum_of_the_portable_order(certified):
    original = _original_batches(certified)
    plan, summary = protocol.interleave_c3p2b_batches(original)
    assert summary == certified.report["schedule_summary"]
    assert len(plan) == 256 and all(len(b) == 32 for b in plan)
    assert summary["total_presentations"] == 8192 and summary["check_presentations"] == 7168
    assert summary["early_anchors_count"] == len(protocol.C3P2B_EARLY_ANCHORS) == 96
    assert summary["check_counts"]["first_focal_correct"] == 5504
    assert summary["order_sha256"] == protocol.EXPECTED_P2B_ORDER_SHA256 == ORDER
    order = [[[r["bank"], r["world_id"], r["t"], r["flips"], r.get("epoch"),
               r["prompt_text"], r["action_text"]] for r in batch] for batch in plan]
    assert sha256(json.dumps(order, separators=(",", ":"), sort_keys=True).encode()).hexdigest() == ORDER
    assert Counter(id(r) for b in plan for r in b) == Counter(id(r) for b in original for r in b)
    tokens = sum(len(r["actor_ids"]) for b in plan for r in b)
    assert tokens == certified.report["total_supervised_actor_tokens"] == 351950
    anchors = sorted({(r["world_id"], r["t"]) for b in original for r in b if r["bank"] == "routing"})
    assert len(anchors) == 192
    early = {anchors[i] for i in protocol.C3P2B_EARLY_ANCHORS}
    for epoch in (0, 1):
        sizes, strata, labels, conflicts, warm = (Counter() for _ in range(5))
        for j in range(128):
            step = 128 * epoch + j
            groups = Counter()
            layouts = set()
            for a, b in zip(original[step], plan[step], strict=True):
                if a["bank"] != "routing":
                    assert a is b
                    continue
                assert _key(a) == _key(b) and a["parent_id"] == b["parent_id"] and a["verb"] == b["verb"]
                assert a["epoch"] == epoch and b["epoch"] == (epoch ^ int(_key(a)[:2] in early))
                groups[b["group_id"]] += 1
                layouts.add(b["epoch"])
                if any(b["flips"]):
                    continue
                strata[b["domain"], b["t"], b["b"], b["epoch"]] += 1
                label = b["operands"][0]
                labels[label] += 1
                view = memory.decode_prompt(b["prompt_text"])
                if label != next(s for s in view["slots"] if s[0] == label[0]):
                    conflicts[label[0]] += 1
                    if j < 16:
                        warm[label] += 1
            assert set(groups.values()) == {16}
            sizes[len(groups)] += 1
            if len(groups) == 2:
                assert layouts == {0, 1}
        observed = summary["epochs"][epoch]
        assert sizes == {1: 64, 2: 64} and observed["pure_batches"] == observed["mixed_batches"] == 64
        assert len(strata) == 24 and set(strata.values()) == {8}
        assert observed["labels"] == labels == dict(T0=49, T1=47, Q0=76 + epoch, Q1=20 - epoch)
        assert observed["conflicts"] == conflicts == dict(T=24, Q=28)
        assert observed["warm_conflicts"] == warm and warm["Q1"] >= 1


def test_order_rejects_missing_and_duplicate_rows_and_nonrouting_drift(certified):
    original = _original_batches(certified)
    with pytest.raises(ValueError):
        protocol.interleave_c3p2b_batches(original[:-1])
    batch = next(b for b in original if b[-1]["bank"] == "retention")
    original_last = batch[-1]
    batch[-1] = dict(original_last, prompt_text=original_last["prompt_text"] + " ")
    with pytest.raises(ValueError):
        protocol.interleave_c3p2b_batches(original)
    batch[-1] = original_last
    batch[0] = batch[1]
    with pytest.raises(ValueError):
        protocol.interleave_c3p2b_batches(original)


def test_physical_teacher_and_rebind_targets_over_both_populations(certified):
    audit = protocol.verify_p2b_physical_binding_equivariance(certified.banks)
    assert audit == certified.report["equivariance_audit"]
    assert audit["passed"] and audit["teacher_mismatches"] == 0
    checks = [r for rows in certified.rows.values() for r in rows if r["check_required"]]
    assert audit["check_rows"] == audit["two_token_scope_bound_rows"] == len(checks)
    assert all(len(r["check_field_indices"]["scope_bound"]) == 2 for r in checks)
    teacher = teachers.HegelPublicTeacher()
    for population, left, right, size in (
            ("train", "train_epoch0", "train_epoch1", 3072),
            ("val", "standard_val_cubes", "reordered_val_cubes", 1536)):
        canonical = {_key(r): r for r in certified.rows[left] if r["bank"] == "routing"}
        reordered = {_key(r): r for r in certified.rows[right] if r["bank"] == "routing"}
        assert canonical.keys() == reordered.keys()
        assert len(canonical) == audit[population + "_pairs"] == size
        flipped = 0
        for key, a in canonical.items():
            b = reordered[key]
            assert a["operands"][1:] == b["operands"][1:] and a["verb"] == b["verb"]
            wires = []
            for row in (a, b):
                view = memory.decode_prompt(row["prompt_text"])
                scope = view["scope"]
                assert row["operands"][0] == scope + str(view["bound"][scope])
                wire = json.loads(row["action_text"].split("\n")[1])
                assert wire == teacher.act(row["prompt_text"])
                if row["verb"] == "R":
                    assert wire == ["R", scope, 1 - view["bound"][scope]]
                wires.append(wire)
            if a["verb"] == "R" and a["operands"][0] != b["operands"][0]:
                assert wires[0][2] == 1 - wires[1][2]
                flipped += 1
        assert flipped == audit[population + "_flipped_r_pairs"] > 0


def test_physical_audit_rejects_wrong_target_operands_and_scope_span(certified, monkeypatch):
    for name in ("train_epoch1", "reordered_val_cubes"):
        row = next(r for r in certified.rows[name] if r["verb"] == "R")
        label = row["operands"][0]
        invalid = json.dumps(["R", label[0], int(label[1])], separators=(",", ":"))
        for field, value in (("action_text", row["action_text"].split("\n")[0] + "\n" + invalid),
                             ("bound", 1 - row["bound"]),
                             ("operands", [label, "invalid", *row["operands"][2:]])):
            with monkeypatch.context() as patch:
                patch.setitem(row, field, value)
                with pytest.raises(ValueError):
                    protocol.verify_p2b_physical_binding_equivariance(certified.banks)
    with monkeypatch.context() as patch:
        patch.setattr(teachers.HegelPublicTeacher, "act", lambda self, prompt: ["A"])
        with pytest.raises(ValueError, match="teacher mismatch"):
            protocol.verify_p2b_physical_binding_equivariance(certified.banks)
    fields = certified.rows["val_recovery_probes"][0]["check_field_indices"]
    monkeypatch.setitem(fields, "scope_bound", fields["scope_bound"][:1])
    with pytest.raises(ValueError):
        protocol.verify_p2b_physical_binding_equivariance(certified.banks)


def test_frozen_gates_schedule_and_loss_are_reused():
    for name in ("ROUTE_C_C3P2_SCHEDULE", "ROUTE_C_C3P2_GRAD_DIAG_STEPS", "c3p2_lr_multiplier",
                 "evaluate_p2_g1", "evaluate_p2_g2", "evaluate_p2_g3"):
        assert getattr(protocol, name) is getattr(p2, name)
    assert runner.c3p2_loss is p2_runner.c3p2_loss
    gate = dict(check_syntax_valid_rate=1., exact_operand_tuple_rate=.95, first_verb_accuracy=.85,
                w_accuracy=.95, r_accuracy=.75, o_accuracy=.75, active_pin_sensitivity=.70,
                alternate_pin_sensitivity=.70, irrelevant_peer_invariance=.90,
                worst_domain_role_accuracy=.75, verb_acc_given_exact_operands=.95, decision_nll=.5)
    assert protocol.evaluate_p2_g1(gate, gate, dict(gate, decision_nll=.65))["passed"]
    fail = protocol.evaluate_p2_g1(gate, gate, dict(gate, decision_nll=.650001))
    assert protocol.evaluate_p2_g3(fail) == "POSITIONAL_DEPENDENCE_PERSISTS"


def test_equal_check_field_weights_and_split_ce_are_only_logging(certified):
    rows = next(b for b in _original_batches(certified) if b[-1]["bank"] == "retention")
    batch = [(None, r["actor_ids"], r) for r in rows]
    nll = [torch.arange(len(actor), dtype=torch.float64, requires_grad=True) for _, actor, _ in batch]
    wires = sum(len(r["wire_indices"]) for r in rows)
    loss = runner.c3p2_loss(nll, rows, 24, wires, 1)
    grads = torch.autograd.grad(loss, nll)
    for row, grad in zip(rows, grads, strict=True):
        if row["check_required"]:
            for field in data.CHECK_FIELDS:
                assert grad[row["check_field_indices"][field]].sum().item() == pytest.approx(.35 * .875 / 7 / 24)
            assert grad[row["wrapper_indices"]].sum().item() == pytest.approx(.35 * .125 / 24)
        assert grad[row["decision_token_index"]].item() == pytest.approx(.40 / 32)
        assert torch.all(grad[row["wire_indices"]] == .25 / wires)
    values = [v.detach().tolist() for v in nll]
    metrics = runner._update_metrics_p2b(1, 5e-5 / 16, 0, batch, values)
    old = p2_runner._update_metrics(1, 5e-5 / 16, 0, batch, values)
    assert {k: metrics[k] for k in old} == old
    assert metrics["total_loss"] == pytest.approx(loss.detach().item())
    for i, field in enumerate(("scope_letter_ce", "binding_bit_ce")):
        assert metrics[field] == sum(v[r["check_field_indices"]["scope_bound"][i]]
                                     for r, v in zip(rows, values, strict=True) if r["check_required"]) / 24
    assert .5 * (metrics["scope_letter_ce"] + metrics["binding_bit_ce"]) == metrics["check_field_ce"]["scope_bound"]
    _, actor, row = batch[0]
    fields = dict(row["check_field_indices"], scope_bound=row["check_field_indices"]["scope_bound"][:1])
    batch[0] = (None, actor, dict(row, check_field_indices=fields))
    with pytest.raises(ValueError):
        runner._update_metrics_p2b(1, 5e-5 / 16, 0, batch, values, synthetic=False)


def _exchange(ref):
    return [ref[0][0] + str(1 - int(ref[0][1])), *ref[4:], *ref[1:4]]


def test_error_partition_reorientation_and_conditional_denominators():
    ref = ["T0", "23", "A", "A", "64", "B", "C"]
    examples = dict(syntax_error=None, exact=tuple(ref), exact_reorientation=_exchange(ref),
                    binding_correct_other_error=["T0", "99", *ref[2:]],
                    binding_flipped_other_error=["T1", *ref[1:]], wrong_scope=["Q0", *ref[1:]])
    rows = [dict(expected_operands=ref, operands=pred, check_syntax_valid=pred is not None,
                 first_verb="W" if pred else None, verb="W") for pred in examples.values()]
    assert [protocol.classify_check_prediction(row) for row in rows] == list(examples)
    report = protocol.summarize_p2b_cube_diagnostics(rows)
    errors = report["error_decomposition"]
    assert errors["counts"] == dict.fromkeys(examples, 1)
    assert errors["correct_verbs_by_type"] == dict(dict.fromkeys(examples, 1), syntax_error=0)
    assert errors["non_exact_count"] == 5
    assert errors["pure_binding_flip_share"] == 1 / 5 and errors["any_wrong_binding_error_share"] == 3 / 5
    assert errors["id_keyed_up_to_exchange_rate"] == 2 / 6
    assert report["by_scope_bound"] == dict(T0=dict(
        count=6, scope_letter_accuracy=4 / 6, binding_bit_accuracy=3 / 6, scope_bound_accuracy=2 / 6,
        exact_operand_tuple_rate=1 / 6, exact_reorientation_rate=1 / 6, first_verb_accuracy=5 / 6))
    clean = protocol.summarize_p2b_cube_diagnostics([rows[1]])["error_decomposition"]
    assert clean["pure_binding_flip_share"] == clean["any_wrong_binding_error_share"] == 0.


def _prediction(row):
    return dict(world_id=row["world_id"], t=row["t"], flips=row["flips"], verb=row["verb"],
                first_verb=row["verb"], check_syntax_valid=True,
                expected_operands=row["operands"], operands=row["operands"])


def test_paired_layout_bootstraps_parents_and_rejects_broken_pairs(certified):
    standard = certified.rows["standard_val_cubes"]
    parents = {_key(r): r["parent_id"] for r in standard}
    fail = set(sorted(set(parents.values()))[:24])
    a = [_prediction(r) for r in standard]
    b = [_prediction(r) for r in certified.rows["reordered_val_cubes"]]
    for row in b:
        if parents[_key(row)] in fail:
            row["operands"] = _exchange(row["expected_operands"])
    paired = protocol.summarize_paired_layout_equivariance
    result = paired(a, b, parents)
    assert result == paired(a, b[::-1], parents, seed=20261230, bootstrap_resamples=2000)
    assert result["pairs"] == 1536 and result["parents"] == 48
    assert result["overall"] == dict(both_exact_operand_tuple=.5, both_correct_binding_bit=.5,
                                     verb_agreement=1., both_correct_verb=1., both_id_keyed_up_to_exchange=1.)
    cluster = result["parent_clustered"]["both_exact_operand_tuple"]
    assert cluster["mean"] == .5 and cluster["min"] == 0. and cluster["max"] == 1.
    low, high = cluster["ci95"]
    # Within each parent all 32 outcomes agree. IID resampling rows would give a much narrower CI.
    assert .25 < low < .45 and .55 < high < .75
    assert result["parent_clustered"]["verb_agreement"]["ci95"] == [1., 1.]
    for invalid in (b[1:], [b[1], *b[1:]]):
        with pytest.raises(ValueError):
            paired(a, invalid, parents)
    with pytest.raises(ValueError):
        paired(a, b, dict.fromkeys(parents, "one"))
    only = {_key(a[0]): "one"}
    small = paired([dict(a[0], first_verb=None)], [dict(b[0], first_verb=None)], only, expected_parents=None)
    assert small["parents"] == small["pairs"] == 1
    assert small["overall"]["verb_agreement"] == small["overall"]["both_correct_verb"] == 0.


def test_rebinding_retrospective_counts_turns_and_distinct_episodes(certified):
    def turn(t, *, wrong=False, rejected=False, constrained=False):
        row = next(r for r in certified.rows["standard_val_cubes"] if r["verb"] == "R" and r["t"] == t)
        wire = json.loads(row["action_text"].split("\n")[1])
        if wrong:
            wire[2] ^= 1
        return dict(t=t, wire=wire, accepted=not rejected, constrained=constrained), row["prompt_text"]

    missed, prompt = turn(6)
    records = [turn(5), turn(5), turn(5, constrained=True), turn(6, wrong=True), turn(6, rejected=True),
               (dict(missed, wire=None, accepted=False), prompt)]
    episodes = [dict(t=5), dict(t=6)]
    outcomes = [SimpleNamespace(t=5, delivery=1), SimpleNamespace(t=6, delivery=0)]
    counts = runner._rebind_counts(records, episodes, outcomes)
    counts.update(unsafe_expired_attempts=3, stale_deployments=1)
    result = runner._rebind_metrics(counts)
    assert result["generated_r_turns"] == 4 and result["teacher_r_turns"] == 5
    assert result["generated_r_exact_target_count"] == result["teacher_r_exact_command_count"] == 3
    assert result["generated_r_exact_target_rate"] == .75 and result["teacher_r_exact_command_rate"] == .6
    assert result["effective_rebind_episodes"] == 2 and result["effective_rebind_then_deliver_count"] == 1
    assert result["effective_rebind_then_deliver_rate"] == .5
    assert result["unsafe_expired_write_attempts"] == 3 and result["stale_deployments"] == 1


def test_budget_repricing_reserve_and_cli():
    assert protocol.ROUTE_C_C3P2B_STAGE_CAPS == dict(canary=.20, train=1.35, diag_eval=.50, exec_eval=.95, total=3.)
    assert protocol.ROUTE_C_C3P2B_NVML_LIMIT_BYTES == 9_500_000_000
    price, budget = protocol.c3p2b_repricing, protocol.check_c3p2b_budget
    assert price(.20, 1.35, .50, .95)["repricing_passed"]
    assert price(.15, 1.2, .60, 1.05)["repricing_passed"]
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
        command = stage.replace("_", "-") + "-c3p2b"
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
    return protocol.RouteCC3P2BLedger(tmp_path / protocol.ROUTE_C_C3P2B_LEDGER_NAME), clock


def _advance(clocked, through, *, fault=None):
    ledger, clock = clocked
    for stage, wall, allowance in zip(STAGES, (135, 1080, 630, 855), (180, 1215, 630, 855), strict=True):
        with ledger.stage(stage, **BINDING) as ticket:
            assert ticket["deadline"] - clock.now == pytest.approx(allowance - 30)
            with ledger.lock_path.open("a") as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage == "canary":
                ticket["metadata"] = lambda t: protocol.c3p2b_repricing(t["gpu_hours"], 1.2, .7, .95)
            elif stage == "train":
                ticket["metadata"] = dict(adapter_sha256=TRAINED)
            elif stage == "diag_eval":
                passed = fault != "failed_gate"
                body = dict(ledger_id=ticket["ledger_id"], adapter_sha256=TRAINED, p2_g1_passed=passed,
                            protocol=protocol.ROUTE_C_C3P2B_PROTOCOL, p2_g1=dict(passed=passed))
                receipt = protocol.sign_c3p2b_diag_receipt(body, ledger.key_path)
                assert protocol.verify_c3p2b_diag_receipt(receipt, ledger.key_path)
                if fault == "tamper":
                    body.update(extra=True)
                    receipt.update(extra=True, receipt_sha256=neural_data._digest(body))
                    assert not protocol.verify_c3p2b_diag_receipt(receipt, ledger.key_path)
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
        ticket["metadata"] = lambda t: protocol.c3p2b_repricing(t["gpu_hours"], 1.351, .4, .95)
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


@pytest.mark.parametrize("fault", ["failed_gate", "tamper", "key_mode", "missing_receipt"])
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
    for prefix in ("xpsr96_", "xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_", "xpsr96_route_c_c3p2_"):
        with pytest.raises(ValueError):
            protocol.RouteCC3P2BLedger(tmp_path / (prefix + "gpu_hours.json"))
    for field, bad in (("source_adapter_sha256", "2aa58f12" + "0" * 56),
                       ("source_parent_ledger_sha256", "0" * 64), ("implementation_files_sha256", {})):
        with pytest.raises(ValueError), ledger.stage("canary", **dict(BINDING, **{field: bad})):
            pytest.fail("Unapproved campaign identity")
    assert not ledger.key_path.exists()
    _advance(clocked, "canary")
    alias = tmp_path / "alias"
    alias.symlink_to(ledger.path)
    with pytest.raises(ValueError):
        protocol.RouteCC3P2BLedger(alias)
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


def test_canary_uses_first_eight_interleaved_updates_and_restores_source(certified, vocabulary, monkeypatch):
    bundle = _bundle(vocabulary)
    bundle.model.eval()
    source = training.weights_sha256(bundle.trainable)
    plan, summary = protocol.interleave_c3p2b_batches(_original_batches(certified))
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
    trial, _ = runner._benchmark_fit_p2b(bundle, certified.banks, dict(
        synthetic=True, source_adapter_sha256=source))
    assert observed == [list(map(id, batch)) for batch in plan[:8]]
    assert trial["completed_updates"] == 8 and trial["schedule_summary"] == summary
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
                        runner.run_c3p2b_stage(stage, bundle=bundle, **args)
                    break
                report = runner.run_c3p2b_stage(stage, bundle=bundle, **args)
                assert report["world_size"] == 4 and report["simulated"] and report["gpu_count"] == 0
                assert report["runtime_config"]["rloo_updates"] == 0
                assert training.weights_sha256(bundle.trainable) == report["adapter_sha256"]
                assert neural_train._DEADLINE.get() is None
                if stage == "canary":
                    assert report["adapter_sha256"] == source_digest
                    assert report["benchmark_updates"] == 8 and report["benchmark_episodes"] == 16
                    assert report["repricing_passed"] and report["total_proj_gpu_h"] <= 3.
                elif stage == "train":
                    assert report["adapter_sha256"] != source_digest and report["order_sha256"] == ORDER
                elif stage == "diag_eval":
                    assert report["p2_g1"]["passed"] is passed
                    receipt = json.loads((out / protocol.ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME).read_bytes())
                    assert receipt["file_sha256s"] == {
                        path.name: _sha(path) for path in (out / f"{PREFIX}{k}_eval.json" for k in DIAGNOSTICS)}
                    assert not (out / (PREFIX + "exec_ordinary_shard.json")).exists()
                else:
                    assert report["p2_g2"]["passed"]
                training.barrier()


def _check_training_log(stamp, certified):
    assert stamp["order_sha256"] == ORDER and stamp["schedule_summary"] == certified.report["schedule_summary"]
    assert stamp["schedule"] == p2.ROUTE_C_C3P2_SCHEDULE
    assert stamp["completed_updates"] == len(stamp["updates_log"]) == 256
    assert sum(u["actor_tokens"] for u in stamp["updates_log"]) == 351950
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
        ledger = protocol.RouteCC3P2BLedger(out / protocol.ROUTE_C_C3P2B_LEDGER_NAME, synthetic=True)
        state = ledger.verify_no_overruns()
        assert state["source_adapter_sha256"] == digest and state["source_parent_ledger_sha256"] == _sha(parent)
        assert state["cpu_certificate_sha256"] == _sha(certified.directory / CERT)
        assert tuple(e["stage"] for e in state["events"]) == (STAGES if passed else STAGES[:3])
        assert all(e["status"] == "completed" for e in state["events"])
        assert 0 < state["total_spent"] <= 3.
        stamp = json.loads((out / "models" / "hegel_c3p2b" / "xpsr96_adapter.json").read_bytes())
        _check_training_log(stamp, certified)
        receipt = json.loads(ledger.receipt_path.read_bytes())
        assert protocol.verify_c3p2b_diag_receipt(receipt, ledger.key_path)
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
