"""Authenticated post-checkpoint recovery, including a two-rank CPU interruption and replay."""

from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copytree
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_training as training
from hegel_o2o.cross_domain_revision import (
    route_c_c2_protocol as c2_protocol, route_c_c2_runner as c2,
    route_c_c2b_protocol as protocol, route_c_c2b_recovery as recovery, route_c_c2b_runner as c2b,
)
from hegel_o2o.cross_domain_revision.neural_data import _digest

# Reuse the matched certificate, TRAIN-only guard, tokenizer and public CPU policy.
from test_xpsr96_route_c_c2 import _bundle, _gloo_group, _guard_population, _source
from test_xpsr96_route_c_c2b import (
    _check_hardware, _replace_signed_report, _restore_files, certified, tokenizer, train_only, vocabulary,
)


CELLS = ("H", "G")
PARTIAL = {"train_ref": 384, "standard_val": 1536}
DIAGNOSTICS = dict(PARTIAL, reordered_val=1536, recovery_probes=256, id_renaming_pairs=192)
STAGES = {"H": ("diag_eval", "exec_eval"), "G": ("train", "diag_eval", "exec_eval"),
          "post_a0": ("post_c2b_H", "post_c2b_G")}
VALIDATION = "pre_reservation_validation_seconds"
DEBIT = Decimal("3.036329450")


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _snapshot(root):
    return {p.relative_to(root): (_sha(p), p.stat().st_mtime_ns) if p.is_file() else None
            for p in root.rglob("*")}


def _ledger_path(out, group):
    return out / f"xpsr96_route_c_c2b_recovery_{group}_gpu_hours.json"


def _repin_settlement(path, **changes):
    record = _read(path)
    record.pop("settlement_sha256")
    record.update(changes)
    training.write_json(path, dict(record, settlement_sha256=_digest(record)))


def test_release_privacy_and_exact_ruling():
    certificate = c2b._PUBLISHED_C2B_CERTIFICATE
    assert _sha(certificate) == recovery.PARENT_CPU_CERTIFICATE_SHA256 == (
        "5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3")
    original = _read(certificate)["implementation_files_sha256"]
    assert len(original) == 21 and original == protocol.current_c2b_implementation_files_sha256()
    module = Path(recovery.__file__)
    assert recovery.current_c2b_recovery_implementation_files_sha256() == {**original, module.name: _sha(module)}
    assert recovery.ROUTE_C_C2B_RECOVERY_PROTOCOL == "xpsr96_route_c_c2b_recovery_v1"
    for path in (module, Path(__file__)):
        assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|/(?:home|Users|root|tmp)/|"
                             r"\b[a-z]+\d+gpu\d+\b|[\w.+-]+@[\w.-]+\.\w+", path.read_text())
    assert recovery.RUN1_ARCHIVED_DEBIT_GPU_H == Decimal("390.434715") / 1800
    assert recovery.RUN2_CONTINUOUS_WALL_SECONDS == Decimal("5074.958295")
    assert recovery.RUN2_CONTINUOUS_DEBIT_GPU_H == recovery.RUN2_CONTINUOUS_WALL_SECONDS / 1800
    assert recovery.IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H == DEBIT == (
        recovery.RUN1_ARCHIVED_DEBIT_GPU_H + recovery.RUN2_CONTINUOUS_DEBIT_GPU_H)
    assert recovery.RECOVERY_STAGE_CAPS == dict(
        H=dict(diag_eval=Decimal("0.72"), exec_eval=Decimal("0.75"), total=Decimal("1.45")),
        G=dict(train=Decimal("1.92"), diag_eval=Decimal("0.69"), exec_eval=Decimal("1.25"),
               total=Decimal("3.44")),
        post_a0=dict(per_pass=Decimal("0.09"), total=Decimal("0.17")),
        recovery_total=Decimal("5.06"), combined_max_c2b=Decimal("8.096329450"),
        combined_max_cumulative=Decimal("47.232396450"), max_continuous_outer_wall_seconds=9108)


@pytest.mark.parametrize("group,stage,prior,expected", [
    ("H", "diag_eval", 0, 1296), ("H", "exec_eval", 1, 1350), ("H", "exec_eval", 1296, 1314),
    ("G", "train", 0, 3456), ("G", "diag_eval", 3456, 1242),
    ("G", "exec_eval", 3900, 2250), ("G", "exec_eval", 4698, 1494),
    ("post_a0", "post_c2b_H", 0, 162), ("post_a0", "post_c2b_G", 162, 144),
])
def test_non_additive_wall_allowance(group, stage, prior, expected):
    assert recovery.recovery_wall_allowance(group, stage, prior, world_size=2) == Decimal(expected)
    with pytest.raises(ValueError):
        recovery.recovery_wall_allowance(group, stage, recovery.RECOVERY_STAGE_CAPS[group]["total"] * 1800 - 30)


def test_nvml_peak_in_bytes_and_gigabytes():
    def peak(value):
        return dict(nvml_peak_bytes=value, nvml_peak_gb=value / 1e9)

    recovery._hardware(peak(0), synthetic=True)
    for value in (1, 9_500_000_000):
        recovery._hardware(peak(value), synthetic=False)
        with pytest.raises(ValueError):
            recovery._hardware(peak(value), synthetic=True)
    for invalid in (peak(0), peak(9_500_000_001), dict(peak(1), nvml_peak_gb=0.)):
        with pytest.raises(ValueError):
            recovery._hardware(invalid, synthetic=False)


def test_production_device_assignment_and_foreign_compute_process():
    parent = dict(synthetic=False, parent_gpu_uuids=["first", "second"])
    report = dict(nvml_peak_bytes=1, nvml_peak_gb=1e-9, gpu_uuids=["first", "second"], exclusive_compute_checked=True)
    recovery._check_hardware(report, parent)
    with pytest.raises(ValueError):
        recovery._check_hardware(dict(report, gpu_uuids=["second", "first"]), parent)

    class Sample:
        library = SimpleNamespace(nvmlDeviceGetComputeRunningProcesses_v3=True)
        pids = [os.getpid()]

        def call(self, name, handle, count, rows):
            count._obj.value = len(self.pids)
            for i, pid in enumerate(self.pids):
                rows[i].pid = pid

    sample = Sample()
    recovery._check_compute_processes(sample, None)
    sample.pids.append(os.getpid() + 1)
    with pytest.raises(ValueError, match="Competing"):
        recovery._check_compute_processes(sample, None)


def _budget_inputs():
    def state(group, *walls):
        return dict(events=[dict(stage=stage, world_size=2, wall_seconds=s, pre_reservation_validation_seconds=0.1)
                            for stage, s in zip(STAGES[group], walls, strict=True)])

    return dict(parent_binding=dict(h_parent_settled_gpu_h="2.582965", h_parent_failed_diag_gpu_h="0.703491",
                                    world_size=2), world_size=2,
                h_state=state("H", 1270.195, 1339.805), g_state=state("G", 3456, 1242, 1494),
                post_a0_state=state("post_a0", 162, 143.3))


def test_exact_dual_gpu_boundaries_and_charged_incident():
    args = _budget_inputs()
    verify = recovery.verify_c2b_recovery_budget
    # 9,107.3 stage seconds plus seven 0.1-second validations exactly fill the allocation.
    budget = verify(**args)
    assert budget == verify(**args, continuous_allocation_seconds=9108, prior_debit_gpu_h=DEBIT)
    for key, expected in dict(prior_debit_gpu_h=DEBIT, recovery_spent=Decimal("9107.3") / 1800,
                              recovery_allocation_seconds=Decimal(9108), recovery_allocation_gpu_h=Decimal("5.06"),
                              total_c2b_spent=Decimal("8.096329450"),
                              cumulative_with_residual_and_val=Decimal("47.232396450"),
                              pre_reservation_validation_seconds=Decimal("0.7")).items():
        assert Decimal(budget[key + "_exact"]) == expected and budget[key] == float(expected)
    lifetime = budget["h_lifetime_accounting"]
    for key, expected in dict(h_parent_settled_gpu_h="2.582965", h_parent_failed_diag_gpu_h="0.703491",
                              h_recovery_spent_gpu_h="1.45", h_lifetime_settled_gpu_h="4.032965",
                              h_productive_settled_gpu_h="3.329474").items():
        assert Decimal(str(lifetime[key])) == Decimal(expected)
    assert lifetime["post_checkpoint_incident_classification"] == "POST_CHECKPOINT_DIAG_CONTENTION_INCIDENT_CHARGED"
    with pytest.raises(ValueError, match="9108"):
        verify(**args, pending_validation_seconds=Decimal("0.000000001"))
    # The tighter recovery cap already forbids spending the last gap up to 8.10.
    gap = (Decimal("8.10") - Decimal(budget["total_c2b_spent_exact"])) * 1800
    for excess in (Decimal("0.000001"), gap, gap + Decimal("0.000001")):
        with pytest.raises(ValueError):
            verify(**args, pending_allowance_seconds=excess)
    args["post_a0_state"]["events"].pop()
    reserved = verify(**args, pending_allowance_seconds=Decimal("143.3"), pending_validation_seconds=0.1)
    assert reserved == budget
    with pytest.raises(ValueError, match="9108"):
        verify(**args, pending_allowance_seconds=Decimal("143.300000001"), pending_validation_seconds=0.1)


def test_budget_counts_settled_validation_and_independent_continuous_time():
    args = _budget_inputs()
    verify = recovery.verify_c2b_recovery_budget
    final = args["post_a0_state"]["events"][-1]
    final["wall_seconds"] = 144
    # The full stage caps already consume 9,108 seconds, before any validation.
    with pytest.raises(ValueError, match="9108"):
        verify(**args, continuous_allocation_seconds=9108)
    with pytest.raises(ValueError, match="9108"):
        verify(**args, pending_validation_seconds=Decimal("120.986390"))
    final["wall_seconds"] = 1
    budget = verify(**args, continuous_allocation_seconds="9108")
    assert Decimal(budget["total_c2b_spent_exact"]) == Decimal("8.096329450")
    for interval in (Decimal("9108.000000001"), -1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            verify(**args, continuous_allocation_seconds=interval)


def test_four_rank_budget_scales_validation_with_world_size():
    args = _budget_inputs()
    args["world_size"] = args["parent_binding"]["world_size"] = 4
    for group in ("h_state", "g_state", "post_a0_state"):
        args[group]["events"].clear()
    verify = recovery.verify_c2b_recovery_budget
    budget = verify(**args, pending_allowance_seconds=4553, pending_validation_seconds=1)
    assert Decimal(budget["recovery_allocation_gpu_h_exact"]) == Decimal("5.06")
    with pytest.raises(ValueError, match="Recovery cap exceeded"):
        verify(**args, pending_allowance_seconds=4553, pending_validation_seconds=Decimal("1.000000001"))


@pytest.mark.parametrize("group", ["h_state", "g_state", "post_a0_state"])
def test_budget_requires_each_stage_in_order(group):
    args = _budget_inputs()
    event = args[group]["events"][-1]
    del event["stage"]
    with pytest.raises(ValueError, match="stage order"):
        recovery.verify_c2b_recovery_budget(**args)
    event["stage"] = args[group]["events"][0]["stage"]
    with pytest.raises(ValueError, match="stage order"):
        recovery.verify_c2b_recovery_budget(**args)


def test_production_verdict_checks_elapsed_time_across_settlements(tmp_path, monkeypatch):
    # Exercise production accounting with a controlled clock and no model replay.
    paths = dict(parent_dir=tmp_path / "parent", out_dir=tmp_path / "child")
    parent = dict.fromkeys(recovery._IDENTITY, "0" * 64)
    parent.update(_budget_inputs()["parent_binding"], synthetic=False,
                  parent_directory_sha256=_digest(str(paths["parent_dir"].resolve())))
    registry = recovery.RouteCC2bRecoveryRegistry(**paths, datasets_dir=tmp_path / "banks", parent_binding=parent)
    launch = 1_800_000_000_000_000_000
    now = launch
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time_ns=lambda: now))
    ledgers = {}
    with registry.locked(launch_ns=launch):
        for group, stages in STAGES.items():
            state = dict(ledger_id=registry.state["child_ledger_ids"][group], events=[])
            ledger = SimpleNamespace(group=group, verify_no_overruns=lambda state=state: state)
            ledgers[group] = ledger
            for stage in stages:
                registry.reserve(group, stage, state)
                state["events"].append(dict(stage=stage, wall_seconds=1, pre_reservation_validation_seconds=0))
                now += 2_000_000_000
                if stage == "post_c2b_G":
                    now = launch + 9108 * 1_000_000_000
                registry.settle(ledger, stage)
                assert registry.read()["last_settled_ns"] == now

    monkeypatch.setattr(recovery, "authenticate_parent_run", lambda *args, **kwargs: parent)
    monkeypatch.setattr(recovery, "_ledgers", lambda *args: ledgers)
    monkeypatch.setattr(c2b, "_replay_population", lambda: None)
    monkeypatch.setattr(recovery, "_replay_cell", lambda *args: ({}, Decimal(0), None))
    monkeypatch.setattr(recovery, "evaluate_c2b_exit_gates", lambda *args, **kwargs: {})
    result = recovery.evaluate_recovery_gates(cell="H", **paths)
    assert result["budget"]["recovery_allocation_seconds"] == 9108
    terminal = registry._claim_path("post_a0", "post_c2b_G").with_suffix(".settled")
    training.write_json(terminal, dict(_read(terminal), last_settled_ns=now - 1))
    with pytest.raises(ValueError, match="settlement timestamp or digest"):
        recovery.evaluate_recovery_gates(cell="H", **paths)
    _repin_settlement(terminal, last_settled_ns=now + 1)
    with pytest.raises(ValueError, match="9108"):
        recovery.evaluate_recovery_gates(cell="H", **paths)
    _repin_settlement(terminal, last_settled_ns=launch - 1)
    with pytest.raises(ValueError, match="clock moved backwards"):
        recovery.evaluate_recovery_gates(cell="H", **paths)


def test_h_lifetime_preserves_raw_run2_precision():
    args = _budget_inputs()
    args["parent_binding"].update(h_parent_settled_gpu_h=2.582965072531115,
                                  h_parent_failed_diag_gpu_h=.7034914407133369)
    lifetime = recovery.verify_c2b_recovery_budget(**args)["h_lifetime_accounting"]
    assert Decimal(lifetime["h_lifetime_settled_gpu_h_exact"]) == Decimal("4.032965072531115")
    assert Decimal(lifetime["h_productive_settled_gpu_h_exact"]) == Decimal("3.3294736318177781")


@pytest.mark.parametrize("prior", [None, 0, Decimal("3.036329286"), DEBIT + Decimal("0.000000001")])
def test_prior_debit_cannot_be_waived_or_repriced(prior):
    with pytest.raises(ValueError):
        recovery.verify_c2b_recovery_budget(**_budget_inputs(), prior_debit_gpu_h=prior)


@pytest.mark.parametrize("bad", [None, -1, True, float("nan"), float("inf")])
def test_missing_or_invalid_event_validation_time(bad):
    args = _budget_inputs()
    event = args["g_state"]["events"][1]
    if bad is None:
        del event[VALIDATION]
    else:
        event[VALIDATION] = bad
    with pytest.raises(ValueError):
        recovery.verify_c2b_recovery_budget(**args)


@pytest.mark.parametrize("group", ["h_state", "g_state", "post_a0_state"])
def test_unused_peer_budget_cannot_raise_a_group_cap(group):
    args = _budget_inputs()
    args["post_a0_state"]["events"][-1]["wall_seconds"] = 144
    args["h_state" if group != "h_state" else "post_a0_state"]["events"].clear()
    args[group]["events"][-1]["wall_seconds"] += .000001
    with pytest.raises(ValueError):
        recovery.verify_c2b_recovery_budget(**args)


def test_recovery_cli_has_no_restart_or_baseline_commands():
    parser = recovery._parser()
    common = ["--parent-dir", "parent", "--out-dir", "child", "--model", "model", "--datasets-dir", "banks"]
    source = ["--parent-ledger", "prior", "--source-adapter", "source"]
    assert parser.parse_args(["train-recovery", "--cell", "G", *common, *source]).cell == "G"
    for command in ("diag-eval-recovery", "exec-eval-recovery"):
        args = parser.parse_args([command, "--cell", "H", *common, "--parent-ledger", "prior"])
        assert not getattr(args, "require_g1_pass", False)
    post = ["eval-post-a0-recovery", "--cell", "H", *common]
    assert parser.parse_args(post).cell == "H"
    for args in (["train-recovery", "--cell", "H", *common, *source],
                 ["canary-recovery", "--cell", "G", *common, *source],
                 ["exec-eval-recovery", "--cell", "G", *common, "--parent-ledger", "prior", "--require-g1-pass"],
                 [*post, "--phase", "pre_c2b"], [*post, "--recovery-registry-dir", "other"],
                 ["evaluate-gates-recovery", "--cell", "H", *common[:4], "--allow-syn"]):
        with pytest.raises(SystemExit):
            parser.parse_args(args)


def test_production_forbids_g1_dependent_execution_before_reservation(tmp_path):
    message = "Production recovery enforces unconditional comparative execution; --require-g1-pass is forbidden"
    with pytest.raises(ValueError, match=message):
        recovery.run_recovery_stage("exec_eval", cell="G", parent_dir=tmp_path / "parent", out_dir=tmp_path / "out",
                                    datasets_dir=tmp_path / "banks", parent_ledger=tmp_path / "prior",
                                    require_g1_pass=True)
    with pytest.raises(ValueError, match=message):
        recovery.RouteCC2bRecoveryCellLedger(cell="G", parent_binding={}, require_g1_pass=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cell,stage", [("H", "train"), ("H", "canary"), ("G", "canary"), ("G", "pre_c2b")])
def test_closed_stages_fail_before_reservation(tmp_path, cell, stage):
    with pytest.raises(ValueError):
        recovery.recovery_wall_allowance(cell, stage, 0)
    with pytest.raises(ValueError):
        recovery.run_recovery_stage(stage, cell=cell, parent_dir=tmp_path / "parent", out_dir=tmp_path / "out",
                                    datasets_dir=tmp_path / "banks", parent_ledger=tmp_path / "prior")
    assert not list(tmp_path.iterdir())


def _build_interrupted_run(root, directory, vocab, sources):
    """Run the frozen harness through the second H bank, then fault the next timed phase on both ranks."""
    parent = root / "parent"
    common = dict(out_dir=parent, datasets_dir=directory, synthetic=True, campaign_registry_dir=root / "original")
    for cell in CELLS:
        _, adapter, digest = sources[cell]
        report = c2b.run_a0_c2b(cell=cell, phase="pre_c2b", adapter=adapter, expected_adapter_sha256=digest,
                                 bundle=_bundle(vocab, cell), **common)
        assert report["integrity_errors"] == 0 and report["adapter_sha256"] == digest

    def run(cell, stage):
        ledger, adapter, _ = sources[cell]
        return c2b.run_c2b_stage(stage, cell=cell, parent_ledger=ledger, source_adapter=adapter,
                                 bundle=_bundle(vocab, cell), **common)

    for cell in CELLS:
        assert run(cell, "canary")["repricing_passed"]
    trained = run("H", "train")
    assert trained["completed_updates"] == 384 and trained["overflow_skips"] == 0
    timed = c2._timed

    def interrupt(stage, bank, operation):
        if (stage, bank) == ("diag_eval", "reordered_val"):
            raise TimeoutError("Synthetic contention")
        return timed(stage, bank, operation)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(c2, "_timed", interrupt)
        with pytest.raises(TimeoutError, match="Synthetic contention"):
            run("H", "diag_eval")
    training.barrier()
    assert _read(c2b._artifact(parent, "H", "gpu_hours"))["events"][-1]["status"] == "failed"
    assert all(c2b._artifact(parent, "H", name + "_eval").exists() == (name in PARTIAL) for name in DIAGNOSTICS)
    return trained["adapter_sha256"]


def _recovery_worker(rank, root, directory, vocab, sources, missed_prompts):
    with _gloo_group(rank, root, 2), pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        assert torch.distributed.get_backend() == "gloo"
        parent, out = root / "parent", root / "child"
        adapters = {"H": _build_interrupted_run(root, directory, vocab, sources)}
        before = _snapshot(parent)
        common = dict(parent_dir=parent, datasets_dir=directory, out_dir=out, synthetic=True,
                      recovery_registry_dir=root / "registry")
        diagnostics = c2b._diagnostics_c2b

        def observe_reservation(bundle, banks, destination, report):
            with training.sync_errors():
                event = _read(_ledger_path(out, report["cell"]))["events"][-1]
                assert event["status"] == "reserved" and event["stage"] == "diag_eval"
                assert event[VALIDATION] == report[VALIDATION] > 0
            return diagnostics(bundle, banks, destination, report)

        patch.setattr(c2b, "_diagnostics_c2b", observe_reservation)
        for cell in CELLS:
            ledger, source, original = sources[cell]
            for stage in STAGES[cell]:
                bundle = _bundle(vocab, cell)
                # A scientific G1 failure must still allow comparative G execution.
                if cell == "G" and stage == "diag_eval":
                    bundle.model.stop.update(missed_prompts)
                report = recovery.run_recovery_stage(stage, cell=cell, bundle=bundle, parent_ledger=ledger,
                                                     source_adapter=source if stage == "train" else None, **common)
                _check_hardware(report, 2)
                if stage == "train":
                    assert cell == "G" and report["completed_updates"] == 384 and report["rows_seen"] == 12288
                    assert report["overflow_skips"] == 0 and report["adapter_sha256"] != original
                    adapters[cell] = report["adapter_sha256"]
                else:
                    assert report["c2_g1"]["passed"] is (cell == "H")
                    assert {k: report[k]["prompts"] for k in DIAGNOSTICS} == DIAGNOSTICS
                    if stage == "exec_eval":
                        assert report["c2_g2"]["passed"] and report["integrity_errors"] == 0
                        assert report["paid_d2_stress"]["first_attempt_canonical_ast_exact_count"] == 128
                        for layout in ("standard_exec", "reordered_exec"):
                            assert report[layout]["ordinary_deliveries"] == 192
                assert report["adapter_sha256"] == training.weights_sha256(bundle.trainable) == adapters[cell]
                training.barrier()
        for cell in CELLS:
            post = recovery.run_recovery_post_a0(cell=cell, bundle=_bundle(vocab, cell), **common)
            _check_hardware(post, 2)
            assert post["phase"] == "post_c2b" and post["adapter_sha256"] == adapters[cell]
            assert post["discovery"]["prompts"] == 288 and post["settlement"]["prompts"] == 192
            assert post["a0_screen"]["passed"] and post["integrity_errors"] == 0
            training.barrier()
        assert not (out / "models" / "H_c2b").exists()
        assert _snapshot(parent) == before


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory, certified, vocabulary):
    root = tmp_path_factory.mktemp("recovery")
    sources = {cell: _source(root / "prior" / cell, vocabulary, cell) for cell in CELLS}
    prior = root / "prior" / "xpsr96_route_b_gpu_hours.json"
    combined = _read(sources["H"][0])
    combined["events"].extend(_read(sources["G"][0])["events"])
    training.write_json(prior, combined)
    sources = {cell: (prior, path, digest) for cell, (_, path, digest) in sources.items()}
    missed = [r["prompt_text"] for r in certified.rows["G"]["train_ref_cubes"][:96]]
    before = _snapshot(prior.parent)
    torch.multiprocessing.spawn(_recovery_worker, nprocs=2,
                                args=(root, certified.directory, vocabulary, sources, missed))
    assert _snapshot(prior.parent) == before
    parent, out = root / "parent", root / "child"
    before = _snapshot(parent)
    binding = recovery.authenticate_parent_run(parent, synthetic=True)
    args = dict(parent_binding=binding, synthetic=True)
    ledgers = {cell: recovery.RouteCC2bRecoveryCellLedger(_ledger_path(out, cell), cell=cell, **args)
               for cell in CELLS}
    ledgers["post_a0"] = recovery.RouteCC2bRecoveryPostA0Ledger(_ledger_path(out, "post_a0"), **args)
    yield SimpleNamespace(parent=parent, out=out, registry=root / "registry", binding=binding,
                          directory=certified.directory, ledgers=ledgers)
    assert _snapshot(parent) == before


def _evaluate(run, cell="H"):
    return recovery.evaluate_recovery_gates(cell=cell, parent_dir=run.parent, out_dir=run.out,
                                            allow_synthetic=True)


def test_two_rank_recovery_and_authenticated_verdicts(rehearsal):
    r = rehearsal
    states = {group: ledger.read() for group, ledger in r.ledgers.items()}
    assert len({state["ledger_id"] for state in states.values()}) == 3
    manifest = _read(r.out / "xpsr96_route_c_c2b_recovery_manifest.json")
    assert manifest["parent_binding"] == r.binding
    assert manifest["implementation_files_sha256"] == recovery.current_c2b_recovery_implementation_files_sha256()
    assert Decimal(manifest["prior_debit_gpu_h"]) == DEBIT
    ids = {group: state["ledger_id"] for group, state in states.items()}
    assert manifest["registry"]["child_ledger_ids"] == ids
    assert len(list(r.registry.glob("*.consumed"))) == 7
    assert len(list(r.registry.glob("*.settled"))) == 7
    events = []
    for group, state in states.items():
        assert tuple(e["stage"] for e in state["events"]) == STAGES[group]
        events.extend(state["events"])
        if group in CELLS:
            ledger = r.ledgers[group]
            assert ledger.key_path.name == f"xpsr96_route_c_c2b_recovery_{group}_receipt_key.hex"
            assert ledger.receipt_path.name == f"xpsr96_route_c_c2b_recovery_{group}_diag_gate_receipt.json"
            assert protocol.verify_c2b_diag_receipt(_read(ledger.receipt_path), ledger.key_path)
            for name in ("eval_report", "a0_post_c2b_report"):
                assert protocol.verify_c2b_diag_receipt(_read(c2b._artifact(r.out, group, name)), ledger.key_path)
    assert len(events) == 7 and states["G"]["events"][1]["metadata"]["c2_g1_passed"] is False
    for event in events:
        assert event["status"] == "completed" and event["world_size"] == 2
        assert event["gpu_hours"] == pytest.approx(event["wall_seconds"] / 1800)
        assert event[VALIDATION] == event["metadata"][VALIDATION] > 0
        assert event["metadata"]["nvml_peak_bytes"] == event["metadata"]["nvml_peak_gb"] == 0
    for cell in CELLS:
        with pytest.raises(ValueError):
            recovery.main(["evaluate-gates-recovery", "--cell", cell, "--parent-dir", str(r.parent),
                           "--out-dir", str(r.out)])
        result = _evaluate(r, cell)
        assert result["synthetic"] is True and result["production_authorized"] is False
        assert result["parent_binding"] == r.binding
        assert result["passed"] is (cell == "H")
        assert result["checks"]["c2_g1_passed"] is (cell == "H")
        if cell == "H":
            assert result["checks"]["comparator_integrity"] is True
        budget = result["budget"]
        assert Decimal(budget["prior_debit_gpu_h_exact"]) == DEBIT
        assert Decimal(budget["recovery_spent_exact"]) == sum(Decimal(str(e["wall_seconds"])) for e in events) / 1800
        assert Decimal(budget[VALIDATION + "_exact"]) == sum(Decimal(str(e[VALIDATION])) for e in events)
        lifetime = result["h_lifetime_accounting"]
        assert lifetime == budget["h_lifetime_accounting"]
        parent_events = _read(c2b._artifact(r.parent, "H", "gpu_hours"))["events"]
        assert float(lifetime["h_parent_failed_diag_gpu_h"]) == pytest.approx(parent_events[-1]["gpu_hours"])
        h_total = sum(e["gpu_hours"] for e in parent_events + states["H"]["events"])
        assert float(lifetime["h_lifetime_settled_gpu_h"]) == pytest.approx(h_total)
        assert float(lifetime["h_productive_settled_gpu_h"]) == pytest.approx(h_total - parent_events[-1]["gpu_hours"])
        check = result["partial_reproducibility_check"]
        assert check == _read(r.ledgers["H"].receipt_path)["partial_reproducibility_check"]
        assert check["passed"] and check["total_prompts_checked"] == 1920 and check["mismatches"] == 0
        assert set(check["per_bank"]) == set(PARTIAL)
        assert check["parent_file_sha256s"] == {k: _sha(c2b._artifact(r.parent, "H", k + "_eval")) for k in PARTIAL}
        for bank, count in PARTIAL.items():
            assert check["per_bank"][bank]["prompts_checked"] == count
            assert set(check["per_bank"][bank]["max_float_diffs"].values()) == {0.}


def test_failed_attempt_records_validation_and_cannot_restart(rehearsal, tmp_path):
    ledger = recovery.RouteCC2bRecoveryCellLedger(_ledger_path(tmp_path, "H"), cell="H",
                                                  parent_binding=rehearsal.binding, synthetic=True)
    for stage in ("canary", "train", "exec_eval"):
        with pytest.raises(ValueError):
            with ledger.stage(stage):
                pytest.fail("Closed or out-of-order H operation")
    with pytest.raises(TimeoutError):
        with ledger.stage("diag_eval", pre_reservation_validation_seconds=2.5,
                          preflight=lambda ticket: 3.5) as ticket:
            event, = ledger.read()["events"]
            assert event["status"] == "reserved" and event[VALIDATION] == ticket[VALIDATION] == 3.5
            assert ticket["deadline"] - ticket["start"] == pytest.approx(1296 - 30)
            raise TimeoutError("Interrupted diagnostic")
    event, = ledger.read()["events"]
    assert event["status"] == "failed" and event[VALIDATION] == 3.5
    assert ledger.marker_paths["diag_eval"].is_file() and not ledger.receipt_path.exists()
    with pytest.raises(ValueError):
        with ledger.stage("diag_eval"):
            pytest.fail("Failed H recovery became retryable")
    ledger.path.unlink()
    with pytest.raises(ValueError):
        ledger.read()


def test_post_a0_reservation_and_overrun_are_single_use(rehearsal, tmp_path, monkeypatch):
    ledger = recovery.RouteCC2bRecoveryPostA0Ledger(_ledger_path(tmp_path, "post_a0"),
                                                    parent_binding=rehearsal.binding, synthetic=True)
    clock = [0.]
    monkeypatch.setattr(recovery, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    with pytest.raises(ValueError):
        with ledger.stage("pre_c2b", adapter_sha256="0" * 64):
            pytest.fail("Repeated pre-screen")

    def publish(cell, adapter, seconds):
        with ledger.stage("post_c2b_" + cell, adapter_sha256=adapter) as ticket:
            ticket["metadata"] = dict(adapter_sha256=adapter, report_sha256="0" * 64,
                                      report_path=protocol.c2b_filename(cell, "a0_post_c2b_report.json"),
                                      pre_reservation_validation_seconds=0., nvml_peak_bytes=0, nvml_peak_gb=0.)
            clock[0] += seconds

    h_adapter = rehearsal.binding["parent_h_adapter_sha256"]
    publish("H", h_adapter, 162)
    with pytest.raises(ValueError):
        publish("H", h_adapter, 1)
    g_adapter = rehearsal.ledgers["G"].read()["events"][0]["metadata"]["adapter_sha256"]
    with pytest.raises(TimeoutError):
        publish("G", g_adapter, 145)
    first, last = ledger.read()["events"]
    assert first["wall_allowance"] == 162 and last["wall_allowance"] == 144
    assert last["status"] == "over_budget" and last["wall_seconds"] == 145
    with pytest.raises(ValueError):
        publish("G", g_adapter, 1)


def test_registry_refuses_overrides_aliases_and_restarts(rehearsal, tmp_path):
    r = rehearsal
    args = dict(parent_dir=r.parent, datasets_dir=r.directory, recovery_registry_dir=r.registry,
                parent_binding=r.binding)
    production = dict(args, parent_binding=dict(r.binding, synthetic=False))
    with pytest.raises(ValueError, match="overrid"):
        recovery.RouteCC2bRecoveryRegistry(**production, synthetic=False, out_dir=tmp_path)
    for path in (r.parent, r.parent / "nested", tmp_path / "fresh"):
        with pytest.raises(ValueError):
            with recovery.RouteCC2bRecoveryRegistry(**args, synthetic=True, out_dir=path).locked():
                pytest.fail("Reused parent or restarted recovery")
    assert not (r.parent / "nested").exists()
    assert not _ledger_path(tmp_path / "fresh", "H").exists()
    direct = recovery.RouteCC2bRecoveryCellLedger(_ledger_path(r.parent, "H"), cell="H", synthetic=True,
                                                  parent_binding=r.binding)
    with pytest.raises(ValueError, match="read-only parent"):
        with direct.stage("diag_eval"):
            pytest.fail("Direct ledger wrote into the parent")
    assert not direct.lock_path.exists()
    marker, = r.registry.glob("*.bound")
    record = marker.with_suffix(".json")
    with _restore_files(record):
        for missing in (False, True):
            if missing:
                record.unlink()
            else:
                training.write_json(record, dict(registry_sha256="0" * 64))
            with pytest.raises(ValueError):
                with recovery.RouteCC2bRecoveryRegistry(**args, synthetic=True, out_dir=r.out).locked():
                    pytest.fail("Lost single-use registry binding")


def test_terminal_settlement_is_independently_pinned(rehearsal):
    r = rehearsal
    registry = recovery.RouteCC2bRecoveryRegistry(
        datasets_dir=r.directory, parent_dir=r.parent, out_dir=r.out, recovery_registry_dir=r.registry,
        parent_binding=r.binding, synthetic=True)
    states = {group: ledger.read() for group, ledger in r.ledgers.items()}
    with registry.locked():
        registry.verify_settlements(states)
        event = states["post_a0"]["events"][-1]
        event["wall_seconds"] /= 2
        event["gpu_hours"] = float(Decimal(str(event["wall_seconds"])) / 1800)
        states["post_a0"], _ = r.ledgers["post_a0"]._snapshot(
            states["post_a0"]["ledger_id"], states["post_a0"]["events"])
        with pytest.raises(ValueError, match="settlement changed"):
            registry.verify_settlements(states)


@pytest.fixture
def damaged_copy(rehearsal, tmp_path):
    # Only isolated copies of the CPU fixture are ever modified.
    return copytree(rehearsal.parent, tmp_path / "copy")


def _rehash_ledger(path, state):
    state.pop("ledger_sha256")
    training.write_json(path, dict(state, ledger_sha256=_digest(state)))


@pytest.mark.parametrize("case", [
    "H_completed", "H_missing_train", "H_overflow", "G_missing_canary", "G_failed_canary", "G_trained",
])
def test_wrong_parent_stage_history(damaged_copy, case):
    cell = case[0]
    path = c2b._artifact(damaged_copy, cell, "gpu_hours")
    ledger = protocol.RouteCC2bLedger(path, cell=cell, synthetic=True)
    state = ledger.read()
    events = state["events"]
    binding = {k: state[k] for k in c2_protocol._BINDINGS}
    if case == "H_overflow":
        events[1]["metadata"]["overflow_skips"] = 1
        _rehash_ledger(path, state)
    elif case == "G_missing_canary":
        path.unlink()
    else:
        # Make these internally valid frozen ledgers, so the recovery contract
        # must independently check the exact history of the interrupted run.
        if case == "H_completed":
            events[2].update(status="completed", metadata=dict(
                adapter_sha256=events[1]["metadata"]["adapter_sha256"],
                pre_reservation_validation_seconds=events[2][VALIDATION], nvml_peak_bytes=0, nvml_peak_gb=0.,
                diag_completed=True, c2_g1_passed=True, diag_gate_receipt_sha256="0" * 64))
        elif case == "H_missing_train":
            del events[1:]
            for key in ("train", "diag_eval"):
                ledger.marker_paths[key].unlink()
        elif case == "G_failed_canary":
            event = events[0]
            event["metadata"].update(protocol.c2b_repricing(event["gpu_hours"], 2., .5, .5, cell="G"))
            assert event["metadata"]["repricing_passed"] is False
        else:
            meta = _read(c2b._artifact(damaged_copy, "H", "gpu_hours"))["events"][1]["metadata"]
            event = ledger._reservation(state["ledger_id"], "train", events, 2)
            event.update(status="completed", metadata=meta, pre_reservation_validation_seconds=meta[VALIDATION],
                         gpu_hours=1 / 1800, wall_seconds=1)
            events.append(event)
            training.write_json(ledger.marker_paths["train"], ledger._marker("train", state["ledger_id"],
                                                                            binding, events))
        training.write_json(path, ledger._snapshot(state["ledger_id"], binding, events))
        assert ledger.read()["events"] == events
    with pytest.raises(ValueError):
        recovery.authenticate_parent_run(damaged_copy, synthetic=True)


@pytest.mark.parametrize("case", [
    "weights", "stamp", "symlink", "hardlink", "G_checkpoint", "diag_gate_receipt", "eval_report",
    "pre_a0", "pre_a0_replay", "partial_binding", "partial_count", "partial_integrity",
])
def test_parent_artifact_custody(damaged_copy, case):
    root = damaged_copy
    ckpt = root / "models" / "H_c2b"
    if case == "weights":
        tensor = ckpt / "adapter.pt"
        tensor.write_bytes(tensor.read_bytes() + b"!")
    elif case == "stamp":
        stamp = ckpt / "xpsr96_adapter.json"
        training.write_json(stamp, dict(_read(stamp), completed_updates=383))
    elif case in ("symlink", "hardlink"):
        path = c2b._artifact(root, "H", "standard_val_eval")
        moved = path.rename(root / "duplicate")
        if case == "symlink":
            path.symlink_to(moved)
        else:
            path.hardlink_to(moved)
    elif case == "G_checkpoint":
        (root / "models" / "G_c2b").mkdir()
    elif case in ("diag_gate_receipt", "eval_report"):
        training.write_json(c2b._artifact(root, "H", case), {})
    elif case.startswith("pre_a0"):
        path = c2b._artifact(root, "G", "a0_pre_c2b_report")
        report = _read(path)
        report["discovery"]["deliveries"] -= 1
        training.write_json(path, report)
        if case == "pre_a0_replay":
            ledger = root / protocol.RouteCC2bA0Ledger.filename
            state = _read(ledger)
            state["events"][-1]["metadata"]["report_sha256"] = _sha(path)
            _rehash_ledger(ledger, state)
            protocol.RouteCC2bA0Ledger(ledger, synthetic=True).read()
    else:
        path = c2b._artifact(root, "H", "train_ref_eval")
        record = _read(path)
        if case == "partial_binding":
            record["ledger_id"] = "0" * 32
        elif case == "partial_count":
            record["predictions"].pop()
        else:
            record["integrity_errors"] = 1
        training.write_json(path, record)
    before = _snapshot(root)
    with pytest.raises(ValueError):
        recovery.authenticate_parent_run(root, synthetic=True)
    assert _snapshot(root) == before


def _scores(run):
    return {name: _read(c2b._artifact(run.out, "H", name + "_eval")) for name in PARTIAL}


def test_partial_replay_checks_the_last_prediction_and_every_exact_field(rehearsal):
    r = rehearsal
    scores = _scores(r)
    verify = recovery.verify_h_partial_diag_reproducibility
    assert verify(scores, r.parent, synthetic=True)["total_prompts_checked"] == 1920
    predictions = scores["standard_val"]["predictions"]
    last = predictions[-1]
    numeric = {"decision_nll", "probabilities", "copy_t_margin", "copy_q_margin", "selected_bit_margin"}
    for key in last.keys() - numeric:
        predictions[-1] = dict(last, **{key: None if last[key] is not None else "changed"})
        with pytest.raises(ValueError, match="H prediction mismatch in standard_val at 1535"):
            verify(scores, r.parent, synthetic=True)
    predictions.pop()
    with pytest.raises(ValueError):
        verify(scores, r.parent, synthetic=True)


def test_last_standard_val_discrete_values_types_and_keys(rehearsal):
    scores = _scores(rehearsal)
    predictions = scores["standard_val"]["predictions"]
    last = predictions[-1]
    index, correct = last["decision_token_index"], last["copy_t_correct"]
    for changed in (dict(last, decision_token_index=index + 1), dict(last, copy_t_correct=not correct),
                    dict(last, decision_token_index=float(index)), dict(last, copy_t_correct=int(correct)),
                    dict(last, extra_field=True), {k: v for k, v in last.items() if k != "domain"}):
        predictions[-1] = changed
        with pytest.raises(ValueError, match="H prediction mismatch in standard_val at 1535"):
            recovery.verify_h_partial_diag_reproducibility(scores, rehearsal.parent, synthetic=True)


def test_partial_numerical_tolerances_and_order(rehearsal):
    r = rehearsal
    scores = _scores(r)
    rows = scores["train_ref"]["predictions"]
    first = rows[0]
    verify = recovery.verify_h_partial_diag_reproducibility
    for key in ("decision_nll", "probabilities", "copy_t_margin", "copy_q_margin", "selected_bit_margin"):
        def vary(delta):
            if key == "probabilities":
                value = dict(first[key])
                verb = min(value, key=value.get)
                value[verb] += delta
                return dict(first, probabilities=value)
            return dict(first, **{key: first[key] + delta})

        tolerance = 1e-2 if key.endswith("margin") else 1e-4
        rows[0] = vary(tolerance * .999)
        check = verify(scores, r.parent, synthetic=True)
        assert check["per_bank"]["train_ref"]["max_float_diffs"][key] == pytest.approx(tolerance * .999)
        for delta in (tolerance * 1.001, float("nan")):
            rows[0] = vary(delta)
            with pytest.raises(ValueError):
                verify(scores, r.parent, synthetic=True)
    for replacement in (dict(first, probabilities={}), dict(first, copy_t_margin=None), rows[1]):
        rows[0] = replacement
        with pytest.raises(ValueError):
            verify(scores, r.parent, synthetic=True)


def test_h_requires_complete_authenticated_g_and_consumption_markers(rehearsal):
    r = rehearsal
    ledger = r.ledgers["G"]
    with _restore_files(ledger.path):
        state = ledger.read()
        state["events"].pop()
        _rehash_ledger(ledger.path, state)
        with pytest.raises(ValueError):
            _evaluate(r)
    for path in (ledger.receipt_path, ledger.key_path, *ledger.marker_paths.values(),
                 r.out / "models" / "G_c2b" / "adapter.pt", c2b._artifact(r.out, "G", "eval_report"),
                 c2b._artifact(r.out, "G", "exec_paid_d2_stress_shard"),
                 c2b._artifact(r.out, "G", "recovery_probes_eval"), r.ledgers["H"].receipt_path):
        with _restore_files(path):
            path.write_bytes(b"{}")
            with pytest.raises(ValueError):
                _evaluate(r)


@pytest.mark.parametrize("key", [VALIDATION, "nvml_peak_bytes", "hmac_sha256"])
def test_h_verdict_rechecks_signed_g_hardware_timing_and_signature(rehearsal, key):
    r = rehearsal
    ledger = r.ledgers["G"]
    execution = c2b._artifact(r.out, "G", "eval_report")
    marker = ledger.marker_paths["exec_eval"]
    with _restore_files(execution, ledger.path, marker):
        state = ledger.read()
        event = state["events"][-1]
        if key == VALIDATION:
            event[key] += 1
            event["metadata"][key] = event[key]
            _, markers = ledger._snapshot(state["ledger_id"], state["events"])
            training.write_json(marker, markers["exec_eval"])
        elif key == "nvml_peak_bytes":
            event["metadata"].update(nvml_peak_bytes=1, nvml_peak_gb=1e-9)
        else:
            training.write_json(execution, dict(_read(execution), hmac_sha256="0" * 64))
            event["metadata"]["report_sha256"] = _sha(execution)
        _rehash_ledger(ledger.path, state)
        if key == VALIDATION:
            # Isolate signed report reconciliation from reservation-marker validation.
            assert ledger.read()["events"][-1] == event
        with pytest.raises(ValueError):
            _evaluate(r)


def test_h_verdict_replays_resigned_g_trajectory_and_post_a0(rehearsal):
    r = rehearsal
    ledger = r.ledgers["G"]
    a0 = r.ledgers["post_a0"]
    registry = recovery.RouteCC2bRecoveryRegistry(
        datasets_dir=r.directory, parent_dir=r.parent, out_dir=r.out, recovery_registry_dir=r.registry,
        parent_binding=r.binding, synthetic=True)

    def check_replay(path, report, target, settlement, error):
        _replace_signed_report(path, report, target, ledger.key_path)
        assert protocol.verify_c2b_diag_receipt(_read(path), ledger.key_path)
        states = {group: child.read() for group, child in r.ledgers.items()}
        _repin_settlement(settlement, event_sha256=_digest(states[target.group]["events"][-1]))
        registry.state = registry.read()
        registry.verify_settlements(states)
        with pytest.raises(ValueError, match=error):
            _evaluate(r)

    post = c2b._artifact(r.out, "G", "a0_post_c2b_report")
    settlement = registry._claim_path("post_a0", "post_c2b_G").with_suffix(".settled")
    with _restore_files(post, a0.path, settlement):
        changed = _read(post)
        prediction = changed["settlement"]["predictions"][-1]
        prediction["delivery"] = 1 - prediction["delivery"]
        check_replay(post, changed, a0, settlement, "Saved A0 summary does not reproduce its predictions")
    shard = c2b._artifact(r.out, "G", "exec_std_ordinary_shard")
    execution = c2b._artifact(r.out, "G", "eval_report")
    settlement = registry._claim_path("G", "exec_eval").with_suffix(".settled")
    with _restore_files(shard, execution, ledger.path, settlement):
        changed = _read(shard)
        changed["trajectories"][-1]["episodes"][-1]["raw_cost_exact"] = "999"
        training.write_json(shard, changed)
        report = _read(execution)
        report["file_sha256s"][shard.name] = _sha(shard)
        check_replay(execution, report, ledger, settlement, "Saved C2b ordinary tariffs differ from replay")


def test_signed_h_reproducibility_check_must_be_recomputed(rehearsal):
    """A plausible, in-tolerance maximum still has to match all the observations."""
    r = rehearsal
    ledger = r.ledgers["H"]
    state = ledger.read()
    execution = c2b._artifact(r.out, "H", "eval_report")
    report = _read(execution)
    receipt = _read(ledger.receipt_path)
    check = receipt["partial_reproducibility_check"]
    check["per_bank"]["standard_val"]["max_float_diffs"]["decision_nll"] = .00004
    shards = [r.out / name for name in report["file_sha256s"] if name not in receipt["file_sha256s"]]
    assert len(shards) == 5
    marker = ledger.marker_paths["exec_eval"]
    with _restore_files(ledger.path, marker, ledger.receipt_path, ledger.reader_receipt, execution, *shards):
        body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "hmac_sha256")}
        signed = protocol.sign_c2b_diag_receipt(body, ledger.key_path)
        for path in (ledger.receipt_path, ledger.reader_receipt):
            training.write_json(path, signed)
        digest = _sha(ledger.receipt_path)
        state["events"][0]["metadata"]["diag_gate_receipt_sha256"] = digest
        rebuilt, markers = ledger._snapshot(state["ledger_id"], state["events"])
        training.write_json(ledger.path, rebuilt)
        training.write_json(marker, markers["exec_eval"])
        report["diag_gate_receipt_sha256"] = digest
        if "partial_reproducibility_check" in report:
            report["partial_reproducibility_check"] = check
        for path in shards:
            training.write_json(path, dict(_read(path), diag_gate_receipt_sha256=digest))
            report["file_sha256s"][path.name] = _sha(path)
        _replace_signed_report(execution, report, ledger, ledger.key_path)
        with pytest.raises(ValueError, match="reproducibility"):
            _evaluate(r)
