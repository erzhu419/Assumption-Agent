"""CPU contract tests for the evaluation-only matched C2b completion."""

from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, ROUND_UP
import json
import os
from pathlib import Path
import re
from shutil import copyfile, copytree
from stat import S_IMODE
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_training as training, canary
from hegel_o2o.cross_domain_revision import (
    route_c_c2_runner as c2, route_c_c2b_final_eval as final, route_c_c2b_protocol as protocol,
    route_c_c2b_recovery as recovery, route_c_c2b_runner as c2b,
)
from hegel_o2o.cross_domain_revision.neural_data import _digest

from test_xpsr96_route_c_c2 import _bundle, _gloo_group, _guard_population, _source
from test_xpsr96_route_c_c2b import (
    _check_hardware, _replace_signed_report, _restore_files, certified, tokenizer, train_only, vocabulary,
)
from test_xpsr96_route_c_c2b_recovery import (
    _build_interrupted_run, _ledger_path as _run3_ledger, _read, _rehash_ledger,
    _repin_settlement, _sha, _snapshot,
)


CELLS = ("H", "G")
STAGES = dict(G=("diag_eval", "exec_eval"), post_a0=("post_c2b_H", "post_c2b_G"))
PARTIAL = dict(train_ref=384, standard_val=1536, reordered_val=1536, recovery_probes=256)
DEBIT = Decimal("6.872481547")
VALIDATION = "pre_reservation_validation_seconds"


def test_release_privacy_and_ruling():
    certificate = c2b._PUBLISHED_C2B_CERTIFICATE
    assert _sha(certificate) == "5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3"
    original = _read(certificate)["implementation_files_sha256"]
    assert len(original) == 21 and original == protocol.current_c2b_implementation_files_sha256()
    previous, module = Path(recovery.__file__), Path(final.__file__)
    assert final.RUN3_RECOVERY_MODULE_SHA256 == _sha(previous) == (
        "f6293e8ae0420bbcb24f006388b8b91f22f9612d0f2b111c7275ae5a1270214c")
    files = final.current_c2b_final_eval_implementation_files_sha256()
    assert len(files) == 23 and files == {**original, previous.name: _sha(previous), module.name: _sha(module)}
    for path in (module, Path(__file__)):
        assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|/(?:home|Users|root|tmp)/|"
                             r"\b[a-z]+\d+gpu\d+\b|[\w.+-]+@[\w.-]+\.\w+", path.read_text())
    assert final.ROUTE_C_C2B_FINAL_EVAL_PROTOCOL == "xpsr96_route_c_c2b_final_eval_v1"
    assert final.POST_CHECKPOINT_G_DIAG_INCIDENT_CLASSIFICATION == "POST_CHECKPOINT_G_DIAG_CAP_TIMEOUT_CHARGED"
    assert final._STAGES == STAGES and final._G_PARTIAL == PARTIAL
    assert final._COMMANDS == ("diag-eval-final", "exec-eval-final", "eval-post-a0-final", "evaluate-gates-final")
    assert final._MANIFEST == "xpsr96_route_c_c2b_final_eval_manifest.json"
    for group in STAGES:
        assert final.final_eval_filename(group, "suffix") == f"xpsr96_route_c_c2b_final_{group}_suffix"
    with pytest.raises(ValueError):
        final.final_eval_filename("H", "suffix")
    assert final.RUN1_ARCHIVED_DEBIT_GPU_H == Decimal("0.216908175")
    assert final.RUN2_CONTINUOUS_WALL_SECONDS == Decimal("5074.958295")
    assert final.RUN2_CONTINUOUS_DEBIT_GPU_H == Decimal("2.819421275")
    assert final.RUN3_CONTINUOUS_WALL_SECONDS == Decimal("6905.073773")
    assert final.RUN3_CONTINUOUS_DEBIT_GPU_H_UPPER == Decimal("3.836152097")
    assert final.IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H == DEBIT == (
        Decimal("12370.466783") / 1800).quantize(Decimal("0.000000001"), rounding=ROUND_UP)
    assert final.EVALUATION_ONLY_AMENDMENT_GPU_H == Decimal("1.3000")
    assert final.AMENDED_C2B_HARD_CAP_GPU_H == Decimal("9.4000")
    assert final.AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H == Decimal("48.6000")
    assert final.FINAL_EVAL_STAGE_CAPS == dict(
        G=dict(diag_eval=Decimal("0.95"), exec_eval=Decimal("1.45"), total=Decimal("2.32")),
        post_a0=dict(per_pass=Decimal("0.10"), total=Decimal("0.18")),
        final_eval_total=Decimal("2.50"), max_continuous_outer_wall_seconds=4500,
        combined_max_c2b=Decimal("9.372481547"), combined_max_cumulative=Decimal("48.508548547"))


@pytest.mark.parametrize("group,stage,prior,expected", [
    ("G", "diag_eval", 0, 1710), ("G", "exec_eval", 0, 2610), ("G", "exec_eval", 1566, 2610),
    ("G", "exec_eval", 1710, 2466), ("post_a0", "post_c2b_H", 0, 180),
    ("post_a0", "post_c2b_G", 140, 180), ("post_a0", "post_c2b_G", 180, 144),
])
def test_non_additive_wall_allowance(group, stage, prior, expected):
    assert final.final_eval_wall_allowance(group, stage, prior, world_size=2) == Decimal(expected)
    with pytest.raises(ValueError):
        final.final_eval_wall_allowance(group, stage, final.FINAL_EVAL_STAGE_CAPS[group]["total"] * 1800 - 30)


def _budget_inputs():
    def state(group, *walls):
        return dict(events=[dict(stage=stage, world_size=2, wall_seconds=wall, **{VALIDATION: .1})
                            for stage, wall in zip(STAGES[group], walls, strict=True)])

    # Use exact decimal inputs giving both of the prospective G limits at 4,176 seconds.
    parent = dict(world_size=2, h_parent_settled_gpu_h="2.582965072", h_parent_failed_diag_gpu_h="0.703491441")
    chain = dict(parent=parent, world_size=2, h_recovery_settled_gpu_h="1.232479603",
                 g_parent_canary_gpu_h="0.1158083253", g_recovery_train_gpu_h="1.8866824927",
                 g_recovery_failed_diag_gpu_h="0.673474800", g_prior_settled_gpu_h="2.675965618",
                 g_prior_productive_gpu_h="2.002490818")
    return dict(chain_binding=chain, g_state=state("G", 1710, 2466), post_a0_state=state("post_a0", 180, 143.6))


def test_dual_gpu_boundary_and_lifetime_accounting():
    verify, args = final.verify_c2b_final_eval_budget, _budget_inputs()
    budget = verify(**args)
    assert budget == verify(**args, prior_debit_gpu_h=DEBIT, continuous_allocation_seconds=4500,
                            pre_reservation_validation_seconds=Decimal("0.4"))
    for key, expected in dict(prior_debit_gpu_h=DEBIT, final_eval_spent=Decimal("4499.6") / 1800,
                              final_eval_allocation_seconds=Decimal(4500), final_eval_allocation_gpu_h=Decimal("2.50"),
                              total_c2b_spent=Decimal("9.372481547"), pre_reservation_validation_seconds=Decimal("0.4"),
                              cumulative_with_residual_and_val=Decimal("48.508548547")).items():
        assert Decimal(budget[key + "_exact"]) == expected and budget[key] == float(expected)
    assert budget["evaluation_only_amendment_gpu_h"] == 1.3
    assert budget["amended_c2b_hard_cap_gpu_h"] == 9.4
    assert budget["amended_cumulative_ceiling_gpu_h"] == 48.6
    h, g = budget["h_lifetime_accounting"], budget["g_lifetime_accounting"]
    assert h["post_checkpoint_incident_classification"] == recovery.POST_CHECKPOINT_INCIDENT_CLASSIFICATION
    assert g["post_checkpoint_g_diag_incident_classification"] == final.POST_CHECKPOINT_G_DIAG_INCIDENT_CLASSIFICATION
    assert g["original_g_individual_cap_gpu_h"] == 3.95 and g["g_individual_subcap_amended"] is True
    for key, expected in dict(h_parent_settled_gpu_h="2.582965072", h_parent_failed_diag_gpu_h="0.703491441",
                              h_recovery_spent_gpu_h="1.232479603", h_lifetime_settled_gpu_h="3.815444675",
                              h_productive_settled_gpu_h="3.111953234", g_parent_canary_gpu_h="0.1158083253",
                              g_recovery_train_gpu_h="1.8866824927", g_recovery_failed_diag_gpu_h="0.6734748",
                              g_final_eval_spent_gpu_h="2.32", g_productive_settled_gpu_h="4.322490818",
                              g_lifetime_settled_gpu_h="4.995965618").items():
        arm = h if key.startswith("h_") else g
        assert Decimal(arm[key + "_exact"]) == Decimal(expected)
    # A pending slot and its own preflight use the same allocation as the settled events.
    args["post_a0_state"]["events"].pop()
    reserved = dict(args, pending_validation_seconds=.1, pending_allowance_seconds=143.6)
    assert verify(**reserved) == budget
    with pytest.raises(ValueError):
        verify(**dict(reserved, pending_validation_seconds=Decimal(".100000001")))


@pytest.mark.parametrize("interval", [
    Decimal("4500.001"), Decimal("2.500001") * 1800, (Decimal("9.4000") - DEBIT) * 1800,
    (Decimal("48.6000") - Decimal("39.136067") - DEBIT) * 1800, -1, True, float("nan"), float("inf"),
])
def test_continuous_allocation_cannot_spend_campaign_headroom(interval):
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**_budget_inputs(), continuous_allocation_seconds=interval)


def test_gpu_hours_are_checked_independently_of_outer_seconds():
    args = _budget_inputs()
    args["chain_binding"]["world_size"] = args["chain_binding"]["parent"]["world_size"] = 4
    args["g_state"]["events"].clear()
    args["post_a0_state"]["events"].clear()
    verify = final.verify_c2b_final_eval_budget
    assert verify(**args, world_size=4, continuous_allocation_seconds=2250)["final_eval_allocation_gpu_h"] == 2.5
    with pytest.raises(ValueError):
        verify(**args, world_size=4, continuous_allocation_seconds=Decimal("2.500001") * 900)


@pytest.mark.parametrize("name,boundary", [
    ("AMENDED_C2B_HARD_CAP_GPU_H", "9.372481547"),
    ("AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H", "48.508548547"),
])
def test_independent_amended_ceiling_checks(monkeypatch, name, boundary):
    # The 4,500-second limit normally binds first. Tighten only the ceiling under test.
    monkeypatch.setattr(final, name, Decimal(boundary))
    final.verify_c2b_final_eval_budget(**_budget_inputs())
    monkeypatch.setattr(final, name, Decimal(boundary) - Decimal("0.000000001"))
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**_budget_inputs())


def test_ledger_and_outer_clock_are_independent_lower_bounds():
    args = _budget_inputs()
    last = args["post_a0_state"]["events"][-1]
    last["wall_seconds"] = 144
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**args, continuous_allocation_seconds=4499)
    last["wall_seconds"] = 1
    budget = final.verify_c2b_final_eval_budget(**args, continuous_allocation_seconds=4500)
    assert Decimal(budget["total_c2b_spent_exact"]) == Decimal("9.372481547")
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**args, pre_reservation_validation_seconds=0)
    for prior in (None, 0, DEBIT - Decimal(".000000001"), DEBIT + Decimal(".000000001")):
        with pytest.raises(ValueError):
            final.verify_c2b_final_eval_budget(**args, prior_debit_gpu_h=prior)


@pytest.mark.parametrize("component", ["productive", "incident"])
def test_subcap_exception_has_exact_limits(component):
    args = _budget_inputs()
    chain = args["chain_binding"]
    if component == "productive":
        chain.update(g_parent_canary_gpu_h="0.1158083254", g_prior_productive_gpu_h="2.0024908181",
                     g_recovery_failed_diag_gpu_h="0.6734747999")
    else:
        chain.update(g_recovery_failed_diag_gpu_h="0.6734748001", g_prior_settled_gpu_h="2.6759656181")
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**args)


def _outer_rows(seconds=4500, *, stage_seconds=1):
    stages = (("G", "diag-eval-final"), ("G", "exec-eval-final"),
              ("H", "eval-post-a0-final"), ("G", "eval-post-a0-final"))
    return [dict(cell=cell, command=command, exit_code=0, immutable_prior_debit_gpu_h=float(DEBIT),
                 outer_wall_seconds=stage_seconds, continuous_wall_since_launch_seconds=elapsed)
            for (cell, command), elapsed in zip(stages, (1, 2, 3, seconds), strict=True)]


def _write_outer_log(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_outer_allocation_log_exact_bytes_and_decimal_seconds(tmp_path):
    path = tmp_path / "outer_allocation_log.jsonl"
    rows = _outer_rows(stage_seconds=.5)
    del rows[0]["immutable_prior_debit_gpu_h"]
    rows[1]["continuous_wall_since_launch_seconds"] = 1
    _write_outer_log(path, rows)
    path.write_bytes(b"\n" + path.read_bytes().replace(b"4500", b"4500.0000000000001") + b"  \n")
    assert final._read_final_outer_allocation_log(path) == (Decimal("4500.0000000000001"), _sha(path), Decimal(2))
    link = tmp_path / "linked"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="independent"):
        final._read_final_outer_allocation_log(link)
    os.link(path, tmp_path / "duplicate")
    with pytest.raises(ValueError, match="independent"):
        final._read_final_outer_allocation_log(path)


@pytest.mark.parametrize("damage", ["malformed", "duplicate_key", "missing", "extra", "order", "stage_sum"])
def test_outer_allocation_log_requires_four_ordered_completions(tmp_path, damage):
    path = tmp_path / "outer_allocation_log.jsonl"
    rows = _outer_rows()
    if damage == "missing":
        rows.pop()
    elif damage == "extra":
        rows.append(rows[-1])
    elif damage == "order":
        rows[0]["command"], rows[1]["command"] = rows[1]["command"], rows[0]["command"]
    elif damage == "stage_sum":
        rows[-1]["outer_wall_seconds"] = 4499
    _write_outer_log(path, rows)
    if damage == "malformed":
        path.write_bytes(path.read_bytes() + b"{")
    elif damage == "duplicate_key":
        path.write_bytes(path.read_bytes().replace(b"{", b'{"exit_code": 1, ', 1))
    with pytest.raises(ValueError):
        final._read_final_outer_allocation_log(path)


@pytest.mark.parametrize("edit", [
    dict(cell="G"), dict(exit_code=1), dict(exit_code=False), dict(exit_code=None),
    dict(continuous_wall_since_launch_seconds=1.9), dict(continuous_wall_since_launch_seconds=float("inf")),
    dict(outer_wall_seconds=-1), dict(outer_wall_seconds=float("nan")), dict(outer_wall_seconds=True),
    dict(immutable_prior_debit_gpu_h=6.872481546),
])
def test_outer_allocation_log_rejects_invalid_stage(tmp_path, edit):
    path = tmp_path / "outer_allocation_log.jsonl"
    rows = _outer_rows()
    rows[2].update(edit)
    _write_outer_log(path, rows)
    with pytest.raises(ValueError):
        final._read_final_outer_allocation_log(path)


def _registry_chain(paths, datasets, synthetic=False):
    chain = _budget_inputs()["chain_binding"]
    chain["parent"].update(dict.fromkeys(recovery._IDENTITY, "0" * 64))
    chain["parent"].update(world_size=2, synthetic=synthetic, parent_directory_sha256=_digest(str(paths["parent_dir"])))
    chain.update(synthetic=synthetic, recovery_directory_sha256=_digest(str(paths["recovery_dir"])),
                 recovery_registry_dir=str(datasets / ".c2b_recovery_registry"), recovery_datasets_dir=str(datasets),
                 recovery_manifest_sha256="1" * 64, recovery_h_ledger_sha256="2" * 64,
                 recovery_g_ledger_sha256="3" * 64, recovery_g_adapter_sha256="4" * 64)
    return chain


def test_registry_rejects_restaged_certified_datasets(tmp_path, certified):
    original = certified.directory.resolve()
    restaged = tmp_path / "restaged"
    restaged.mkdir()
    certificate = c2b.ROUTE_C_C2B_CPU_CERTIFICATE_NAME
    copyfile(original / certificate, restaged / certificate)
    for cell in CELLS:
        (restaged / cell).mkdir()
        for bank in c2b.data.DATASET_SIZES_C2B:
            source = c2b.data.c2b_dataset_path(original, cell, bank)
            copyfile(source, restaged / cell / source.name)
    paths = dict(parent_dir=tmp_path / "parent", recovery_dir=tmp_path / "run3", out_dir=tmp_path / "run4")
    for synthetic in (False, True):
        chain = _registry_chain(paths, original, synthetic)
        chain["parent"]["parent_cpu_certificate_sha256"] = _sha(restaged / certificate)
        args = dict(paths, synthetic=synthetic, chain_binding=chain, final_eval_registry_dir=None)
        registry = final.RouteCC2bFinalEvalRegistry(**args, datasets_dir=original)
        assert registry.path.parent == original / ".c2b_final_eval_registry"
        with pytest.raises(ValueError, match="authenticated Run-3 datasets directory"):
            final.RouteCC2bFinalEvalRegistry(**args, datasets_dir=restaged)
    assert not (restaged / ".c2b_final_eval_registry").exists()
    assert not paths["out_dir"].exists()


@pytest.fixture
def production_gates(tmp_path, monkeypatch):
    """Drive the registry clock without models, device calls or archived run data."""
    paths = dict(parent_dir=tmp_path / "parent", recovery_dir=tmp_path / "run3", out_dir=tmp_path / "run4")
    datasets = tmp_path / "banks"
    datasets.mkdir()
    chain = _registry_chain(paths, datasets)
    registry = final.RouteCC2bFinalEvalRegistry(**paths, datasets_dir=datasets, chain_binding=chain)
    launch = now = 1_800_000_000_000_000_000
    clock = SimpleNamespace(time_ns=lambda: now)
    monkeypatch.setattr(recovery, "time", clock)
    monkeypatch.setattr(final, "time", clock)
    ledgers = {}
    with registry.locked(launch_ns=launch):
        for group, stages in STAGES.items():
            state = dict(ledger_id=registry.state["child_ledger_ids"][group], events=[])
            ledger = SimpleNamespace(group=group, verify_no_overruns=lambda state=state: state, _keys=lambda: None)
            ledgers[group] = ledger
            for stage in stages:
                registry.reserve(group, stage, state)
                state["events"].append(dict(stage=stage, wall_seconds=1, pre_reservation_validation_seconds=0))
                now += 2_000_000_000
                if stage == "post_c2b_G":
                    now = launch + 4499 * 1_000_000_000
                registry.settle(ledger, stage)
    monkeypatch.setattr(final, "authenticate_recovery_chain", lambda *args, **kwargs: chain)
    monkeypatch.setattr(final, "_ledgers", lambda *args: ledgers)
    monkeypatch.setattr(c2b, "_replay_population", lambda: None)
    monkeypatch.setattr(final, "_replay_cell", lambda *args: ({}, Decimal(0), None))
    monkeypatch.setattr(final, "evaluate_c2b_exit_gates", lambda *args, **kwargs: {})
    return paths, registry


def test_production_verdict_requires_outer_allocation_log(production_gates):
    paths, _ = production_gates
    with pytest.raises(ValueError, match="Production final evaluation verdict requires outer_allocation_log"):
        final.evaluate_final_gates(cell="H", **paths)


def test_production_verdict_charges_launcher_overhead(production_gates):
    paths, _ = production_gates
    log = paths["out_dir"] / "outer_allocation_log.jsonl"
    _write_outer_log(log, _outer_rows(4501))
    with pytest.raises(ValueError, match="4500"):
        final.evaluate_final_gates(cell="H", **paths)
    _write_outer_log(log, _outer_rows(4500))
    result = final.evaluate_final_gates(cell="H", **paths)
    assert result["outer_allocation_log_sha256"] == _sha(log)
    assert result["outer_allocation_seconds"] == 4500. and result["outer_allocation_seconds_exact"] == "4500"
    assert result["budget"]["final_eval_allocation_seconds"] == 4500
    assert result["budget"]["final_eval_allocation_seconds_exact"] == "4500"


def test_production_verdict_includes_gaps_until_last_settlement(production_gates, tmp_path):
    paths, registry = production_gates
    log = tmp_path / "launcher.jsonl"
    _write_outer_log(paths["out_dir"] / "outer_allocation_log.jsonl", _outer_rows(4501))
    _write_outer_log(log, _outer_rows(3, stage_seconds=.5))
    with pytest.raises(ValueError, match="settled wall time"):
        final.evaluate_final_gates(cell="G", **paths, outer_allocation_log=log)
    _write_outer_log(log, _outer_rows(4498))
    result = final.evaluate_final_gates(cell="G", **paths, outer_allocation_log=log)
    assert result["outer_allocation_log_sha256"] == _sha(log)
    assert result["outer_allocation_seconds_exact"] == "4498"
    assert result["budget"]["final_eval_allocation_seconds_exact"] == "4499"
    terminal = registry._claim_path("post_a0", "post_c2b_G").with_suffix(".settled")
    _repin_settlement(terminal, last_settled_ns=registry.state["launch_ns"] + 4500 * 1_000_000_000 + 1)
    with pytest.raises(ValueError, match="4500"):
        final.evaluate_final_gates(cell="G", **paths, outer_allocation_log=log)


@pytest.mark.parametrize("group", ["g_state", "post_a0_state"])
@pytest.mark.parametrize("damage", ["stage", "validation", "rank", "per_stage", "group_total"])
def test_event_replay_requires_order_and_independent_caps(group, damage):
    args = _budget_inputs()
    args["g_state" if group == "post_a0_state" else "post_a0_state"]["events"].clear()
    first, last = args[group]["events"]
    if damage == "stage":
        last["stage"] = first["stage"]
    elif damage == "validation":
        del first[VALIDATION]
    elif damage == "rank":
        last["world_size"] = 4
    elif damage == "per_stage":
        first["wall_seconds"] += .001
        last["wall_seconds"] = 1
    else:
        last["wall_seconds"] = 2466.001 if group == "g_state" else 144.001
    with pytest.raises(ValueError):
        final.verify_c2b_final_eval_budget(**args)


@pytest.fixture
def nvml(monkeypatch):
    parent = dict(synthetic=False, parent_gpu_uuids=["first", "second"])
    readings = dict(nvmlDeviceGetTemperature=67, nvmlDeviceGetClockInfo=1515,
                    nvmlDeviceGetPowerUsage=211250, nvmlDeviceGetCurrentClocksThrottleReasons=8)
    sample = SimpleNamespace(parent=parent, readings=readings, peak=9_500_000_000,
                             pid=os.getpid(), uuids=parent["parent_gpu_uuids"])

    class Driver:
        library = SimpleNamespace(nvmlDeviceGetComputeRunningProcesses_v3=True, **readings)

        def inventory(self):
            return [dict(index=i, uuid=uid) for i, uid in enumerate(parent["parent_gpu_uuids"])]

        def handle(self, index):
            return index

        def call(self, name, handle, *args):
            assert handle == 1
            if name == "nvmlDeviceGetComputeRunningProcesses_v3":
                count, rows = args
                count._obj.value = 1
                rows[0].pid = sample.pid
            else:
                getattr(self.library, name)
                args[-1]._obj.value = readings[name]

    @contextmanager
    def monitor(synthetic, hardware):
        assert not synthetic
        hardware.update(gpu_uuids=sample.uuids, nvml_peak_bytes=sample.peak, nvml_peak_gb=sample.peak / 1e9)
        yield

    @contextmanager
    def _driver():
        yield Driver()

    sample.library = Driver.library
    monkeypatch.setattr(canary, "_NVML", _driver)
    monkeypatch.setattr(training, "rank", lambda: 1)
    monkeypatch.setattr(training, "world_size", lambda: 2)
    monkeypatch.setattr(training, "gather", lambda value: [value, value])
    monkeypatch.setattr(c2b, "_monitor", monitor)
    return sample


def _local_telemetry(capsys):
    line, = capsys.readouterr().err.splitlines()
    prefix = "[final_eval nvml_telemetry] "
    assert line.startswith(prefix)
    return json.loads(line[len(prefix):])


@pytest.mark.parametrize("missing", [False, True])
def test_rank_local_telemetry_and_unavailable_symbols(nvml, missing, capsys):
    if missing:
        del nvml.library.nvmlDeviceGetPowerUsage
        del nvml.library.nvmlDeviceGetCurrentClocksThrottleReasons
    report = {}
    with final._monitor_with_telemetry(nvml.parent, report):
        assert report["exclusive_compute_checked"] is True
    assert report["nvml_peak_gb"] == 9.5
    summary = report["nvml_telemetry"]
    assert _local_telemetry(capsys) == dict(rank=1, succeeded=True, **summary["by_rank"][1])
    assert summary["samples"] >= 1
    for suffix in ("min", "mean", "max"):
        assert summary["temp_c_" + suffix] == 67
        assert summary["sm_clock_mhz_" + suffix] == 1515
        assert summary["power_w_" + suffix] == (None if missing else 211.25)
    assert summary["throttle_reasons_seen"] == (None if missing else [8])


def test_interrupted_stage_logs_local_telemetry_without_gather(nvml, monkeypatch, capsys):
    report = {}
    with pytest.raises(TimeoutError, match="Interrupted stage"):
        with final._monitor_with_telemetry(nvml.parent, report):
            # Admission checks have finished. No collective is safe during interruption.
            monkeypatch.setattr(training, "gather", lambda rows: pytest.fail("Gather on interrupted rank"))
            raise TimeoutError("Interrupted stage")
    assert "nvml_telemetry" not in report
    local = _local_telemetry(capsys)
    assert local["rank"] == 1 and local["succeeded"] is False and local["samples"] >= 1
    assert local["temp_c_max"] == 67 and local["sm_clock_mhz_mean"] == 1515
    assert local["power_w_mean"] == 211.25 and local["throttle_reasons_seen"] == [8]


@pytest.mark.parametrize("damage", ["competing_pid", "peak", "mapping"])
def test_telemetry_preserves_mandatory_stops(nvml, damage):
    if damage == "competing_pid":
        nvml.pid += 1
    elif damage == "peak":
        nvml.peak += 1
    else:
        nvml.uuids = list(reversed(nvml.uuids))
    with pytest.raises(ValueError), final._monitor_with_telemetry(nvml.parent, {}):
        pytest.fail("Invalid device allocation admitted")


def test_cli_is_evaluation_only():
    parser = final._parser()
    paths = ["--parent-dir", "parent", "--recovery-dir", "recovery", "--out-dir", "final"]
    common = [*paths, "--model", "model", "--datasets-dir", "banks"]
    evaluation = [*common, "--parent-ledger", "source"]
    for command in ("diag-eval-final", "exec-eval-final"):
        assert parser.parse_args([command, "--cell", "G", *evaluation]).cell == "G"
        for args in (["--cell", "H"], ["--cell", "G", "--require-g1-pass"],
                     ["--cell", "G", "--outer-allocation-log", "log.jsonl"],
                     ["--cell", "G", "--final-eval-registry-dir", "fresh"]):
            with pytest.raises(SystemExit):
                parser.parse_args([command, *evaluation, *args])
    for cell in CELLS:
        assert parser.parse_args(["eval-post-a0-final", "--cell", cell, *common]).cell == cell
        gates = ["evaluate-gates-final", "--cell", cell, *paths]
        assert parser.parse_args([*gates, "--allow-synthetic"]).allow_synthetic
        assert parser.parse_args(gates).outer_allocation_log is None
        parsed = parser.parse_args([*gates, "--outer-allocation-log", "log.jsonl"])
        assert parsed.outer_allocation_log == Path("log.jsonl")
    for command in ("canary-final", "train-final", "train-recovery"):
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--cell", "G", *evaluation])


@pytest.mark.parametrize("cell,stage", [
    ("H", "diag_eval"), ("H", "exec_eval"), ("H", "train"), ("G", "train"), ("G", "canary"), ("H", "canary"),
])
def test_frozen_operations_rejected_before_reservation(tmp_path, cell, stage):
    with pytest.raises(ValueError):
        final.final_eval_wall_allowance(cell, stage, 0)
    with pytest.raises(ValueError):
        final.run_final_eval_stage(stage, cell=cell, parent_dir=tmp_path / "parent", recovery_dir=tmp_path / "run3",
                                   out_dir=tmp_path / "out", datasets_dir=tmp_path / "banks", parent_ledger="prior")
    assert not list(tmp_path.iterdir())


def test_production_forbids_conditional_comparison(tmp_path):
    with pytest.raises(ValueError, match="require-g1-pass"):
        final.run_final_eval_stage("exec_eval", cell="G", parent_dir=tmp_path / "parent",
                                   recovery_dir=tmp_path / "run3", out_dir=tmp_path / "out",
                                   datasets_dir=tmp_path / "banks", parent_ledger="prior", require_g1_pass=True)
    with pytest.raises(ValueError, match="require-g1-pass"):
        final.RouteCC2bFinalEvalCellLedger(cell="G", chain_binding={}, require_g1_pass=True)
    assert not list(tmp_path.iterdir())


def _partial_path(root, bank):
    return c2b._artifact(root, "G", bank + "_eval")


@pytest.fixture(scope="module")
def partial(tmp_path_factory):
    """Small per-row records allow checking every numerical boundary without a model."""
    root = tmp_path_factory.mktemp("partial")
    for bank, count in PARTIAL.items():
        rows = []
        for i in range(count):
            valid = bank != "reordered_val" or i not in (5, 515)
            rows.append(dict(prompt_sha256=_digest([bank, i]), generated_ids=[42, i] if valid else [1],
                             prefix_valid=valid, check_syntax_valid=valid, first_verb="W" if valid else None,
                             check_line="CHECK" if valid else None, operands=["T0", "17"] if valid else None,
                             copy_bits=[0, 1] if valid else None, decision_nll=.51, probabilities={"O": .2, "W": .6},
                             copy_t_margin=.15 if valid else None, copy_q_margin=-.4 if valid else None,
                             selected_bit_margin=.2 if valid else None))
        record = dict(bank=bank, prompts=count, predictions=rows, prefix_errors=2 if bank == "reordered_val" else 0)
        if bank != "recovery_probes":
            record["invalid_verbs"] = record["prefix_errors"]
        training.write_json(_partial_path(root, bank), record)
    return root


def _scores(root):
    return {bank: _read(_partial_path(root, bank)) for bank in PARTIAL}


def test_all_four_partial_banks_and_inclusive_tolerance(partial):
    scores = _scores(partial)
    verify = final.verify_g_partial_diag_reproducibility
    check = verify(scores, partial, synthetic=True)
    assert check["passed"] and check["total_prompts_checked"] == 3712 and check["mismatches"] == 0
    assert check["recovery_file_sha256s"] == {name: _sha(_partial_path(partial, name)) for name in PARTIAL}
    for bank, count in PARTIAL.items():
        assert check["per_bank"][bank]["prompts_checked"] == count
        assert set(check["per_bank"][bank]["max_float_diffs"].values()) == {0.}
    row = scores["reordered_val"]["predictions"][-1]
    row.update(decision_nll=.5101, probabilities={"O": .1999, "W": .6001},
               copy_t_margin=.14, copy_q_margin=-.39, selected_bit_margin=.21)
    maxima = verify(scores, partial, synthetic=True)["per_bank"]["reordered_val"]["max_float_diffs"]
    assert maxima == dict(decision_nll=.0001, probabilities=.0001,
                          copy_t_margin=.01, copy_q_margin=.01, selected_bit_margin=.01)
    with pytest.raises(ValueError):
        verify(scores, partial)


@pytest.mark.parametrize("bank", tuple(PARTIAL))
def test_replay_reaches_last_prompt_in_each_bank(partial, bank):
    scores = _scores(partial)
    rows = scores[bank]["predictions"]
    rows[-2], rows[-1] = rows[-1], rows[-2]
    with pytest.raises(ValueError):
        final.verify_g_partial_diag_reproducibility(scores, partial, synthetic=True)


@pytest.mark.parametrize("edit", [
    dict(first_verb="R"), dict(check_line=None), dict(check_syntax_valid=1), dict(prefix_valid=False),
    dict(generated_ids=[42, 383.]), dict(copy_bits=[False, 1]), dict(operands=["T0", "18"]), dict(extra=True),
    dict(decision_nll=.5101001), dict(probabilities={"O": .2, "W": .6001001}), dict(probabilities={"W": .6}),
    dict(copy_t_margin=.13999), dict(copy_q_margin=-.38999), dict(selected_bit_margin=.21001),
    dict(copy_t_margin=None), dict(decision_nll=float("nan")),
])
def test_single_changed_value_stops_replay(partial, edit):
    scores = _scores(partial)
    scores["train_ref"]["predictions"][-1].update(edit)
    with pytest.raises(ValueError):
        final.verify_g_partial_diag_reproducibility(scores, partial, synthetic=True)


@pytest.mark.parametrize("damage", [
    "missing", "truncated", dict(prompts=255), dict(integrity_errors=1), dict(integrity_errors=False),
    dict(invalid_verbs=-1), dict(prefix_errors=257), dict(prefix_errors=True), dict(predictions=[]),
])
def test_preserved_bank_structure_and_integrity(partial, damage):
    path = _partial_path(partial, "recovery_probes")
    scores = _scores(partial)
    with _restore_files(path):
        if damage == "missing":
            path.unlink()
        elif damage == "truncated":
            path.write_bytes(b"{")
        else:
            training.write_json(path, dict(scores["recovery_probes"], **damage))
        with pytest.raises(ValueError):
            final.verify_g_partial_diag_reproducibility(scores, partial, synthetic=True)


def _diagnostic_bundle(vocab, stops):
    bundle = _bundle(vocab, "G")
    bundle.model.stop.update(stops)
    return bundle


def _interrupt_recovery(root, directory, vocab, sources, stops):
    common = dict(parent_dir=root / "parent", datasets_dir=directory, out_dir=root / "run3", synthetic=True,
                  recovery_registry_dir=root / "recovery_registry")
    for stage in STAGES["G"]:
        report = recovery.run_recovery_stage(stage, cell="H", bundle=_bundle(vocab, "H"),
                                             parent_ledger=sources["H"][0], **common)
        assert report["c2_g1"]["passed"]
        if stage == "diag_eval":
            assert report["partial_reproducibility_check"]["total_prompts_checked"] == 1920
        else:
            assert report["c2_g2"]["passed"]
        training.barrier()
    ledger, adapter, original = sources["G"]
    trained = recovery.run_recovery_stage("train", cell="G", bundle=_bundle(vocab, "G"), parent_ledger=ledger,
                                          source_adapter=adapter, **common)
    assert trained["completed_updates"] == 384 and trained["overflow_skips"] == 0
    assert trained["adapter_sha256"] != original
    training.barrier()
    timed = c2._timed

    def fail_fifth_bank(stage, bank, operation):
        if (stage, bank) == ("diag_eval", "id_renaming_pairs"):
            raise TimeoutError("Synthetic Run-3 timeout")
        return timed(stage, bank, operation)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(c2, "_timed", fail_fifth_bank)
        with pytest.raises(TimeoutError, match="Synthetic Run-3 timeout"):
            recovery.run_recovery_stage("diag_eval", cell="G", bundle=_diagnostic_bundle(vocab, stops),
                                        parent_ledger=ledger, **common)
    training.barrier()
    events = _read(_run3_ledger(root / "run3", "G"))["events"]
    assert [(e["stage"], e["status"]) for e in events] == [("train", "completed"), ("diag_eval", "failed")]
    assert not _partial_path(root / "run3", "id_renaming_pairs").exists()
    return trained["adapter_sha256"]


def _final_worker(rank, root, directory, vocab, sources, stops):
    with _gloo_group(rank, root, 2), pytest.MonkeyPatch.context() as patch:
        _guard_population(patch)
        assert torch.distributed.get_backend() == "gloo"
        parent, run3, out = root / "parent", root / "run3", root / "run4"
        adapters = dict(H=_build_interrupted_run(root, directory, vocab, sources))
        before = _snapshot(parent)
        adapters["G"] = _interrupt_recovery(root, directory, vocab, sources, stops)
        frozen = _snapshot(run3)
        common = dict(parent_dir=parent, recovery_dir=run3, out_dir=out, datasets_dir=directory,
                      synthetic=True, final_eval_registry_dir=root / "final_registry")

        def forbidden(*args, **kwargs):
            pytest.fail("Finalization attempted training, a canary or checkpoint publication")

        patch.setattr(c2, "_fit_c2", forbidden)
        patch.setattr(c2b, "_save_continuation", forbidden)
        patch.setattr(c2b, "_canary_c2b", forbidden)
        for stage in STAGES["G"]:
            bundle = _diagnostic_bundle(vocab, stops) if stage == "diag_eval" else _bundle(vocab, "G")
            report = final.run_final_eval_stage(stage, cell="G", bundle=bundle, parent_ledger=sources["G"][0],
                                                **common)
            _check_hardware(report, 2)
            assert report["adapter_sha256"] == training.weights_sha256(bundle.trainable) == adapters["G"]
            assert report["c2_g1"]["passed"] is False and report["integrity_errors"] == 0
            assert {k: report[k]["prompts"] for k in c2._DIAGNOSTICS} == dict(PARTIAL, id_renaming_pairs=192)
            training.barrier()
            if stage == "diag_eval":
                check = report["partial_reproducibility_check"]
                assert check["passed"] and check["total_prompts_checked"] == 3712 and check["mismatches"] == 0
                with pytest.raises(ValueError):
                    final.run_final_eval_post_a0(cell="H", bundle=_bundle(vocab, "H"), **common)
                assert not (out / final.final_eval_filename("post_a0", "receipt_key.hex")).exists()
            else:
                assert report["stage"] == "exec_eval" and report["c2_g2"]["passed"] is False
                assert report["c2_g2"]["standard_exec_passed"] and not report["c2_g2"]["reordered_exec_passed"]
                reordered = report["reordered_exec"]
                assert reordered["parity_count"] == 96 and reordered["integrity_errors"] == 0
                assert reordered["first_verb_parity"] < 1 and reordered["check_line_parity"] < 1
                miss = _read(_partial_path(run3, "reordered_val"))["predictions"][5]
                pair, = [p for p in reordered["parity_pairs"] if p["prompt_sha256"] == miss["prompt_sha256"]]
                assert pair["fast_first_verb"] is None and pair["full_first_verb"] is not None
                assert report["standard_exec"]["ordinary_deliveries"] == 192
                assert reordered["ordinary_deliveries"] == 192
        for cell in CELLS:
            bundle = _bundle(vocab, cell)
            report = final.run_final_eval_post_a0(cell=cell, bundle=bundle, **common)
            _check_hardware(report, 2)
            assert report["phase"] == "post_c2b" and report["a0_screen"]["passed"]
            assert report["adapter_sha256"] == training.weights_sha256(bundle.trainable) == adapters[cell]
            training.barrier()
        assert not any((out / "models" / f"{cell}_c2b").exists() for cell in CELLS)
        assert _snapshot(parent) == before and _snapshot(run3) == frozen


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory, certified, vocabulary):
    root = tmp_path_factory.mktemp("final_eval")
    sources = {cell: _source(root / "prior" / cell, vocabulary, cell) for cell in CELLS}
    prior = root / "prior" / "xpsr96_route_b_gpu_hours.json"
    combined = _read(sources["H"][0])
    combined["events"].extend(_read(sources["G"][0])["events"])
    training.write_json(prior, combined)
    sources = {cell: (prior, path, digest) for cell, (_, path, digest) in sources.items()}
    # Reproduce both Run-3 syntax misses, including the parity prompt at index 5.
    # The fifth bank independently fails G1. Execution still uses the full decoder.
    rows = certified.rows["G"]
    reordered = [r["prompt_text"] for r in rows["reordered_val_cubes"]]
    counts = Counter(reordered)
    orbit = {r["prompt_text"] for r in rows["val_reordered_exec_subset"] if r["mode"] == "pin_orbit"}
    other = {r["prompt_text"] for bank in ("train_ref_cubes", "standard_val_cubes", "val_recovery_probes")
             for r in rows[bank]}
    stops = [reordered[5], reordered[515]]
    assert reordered[5] in orbit and all(counts[p] == 1 and p not in other for p in stops)
    renamed = [r["prompt_text"] for r in rows["val_id_renaming_pairs"]]
    stops.extend([p for p in renamed if p not in counts and p not in other][:96])
    assert len(stops) == 98
    before = _snapshot(prior.parent)
    torch.multiprocessing.spawn(_final_worker, nprocs=2,
                                args=(root, certified.directory, vocabulary, sources, stops))
    assert _snapshot(prior.parent) == before
    parent, run3, out = root / "parent", root / "run3", root / "run4"
    frozen = _snapshot(parent), _snapshot(run3)
    paths = dict(parent_dir=parent, recovery_dir=run3, out_dir=out)
    chain = final.authenticate_recovery_chain(parent, run3, synthetic=True)
    common = dict(chain_binding=chain, synthetic=True)
    ledger = final.RouteCC2bFinalEvalCellLedger(out / final.final_eval_filename("G", "gpu_hours.json"),
                                               cell="G", **common)
    post = final.RouteCC2bFinalEvalPostA0Ledger(out / final.final_eval_filename("post_a0", "gpu_hours.json"), **common)
    registry = dict(**paths, **common, datasets_dir=certified.directory,
                    final_eval_registry_dir=root / "final_registry")
    yield SimpleNamespace(parent=parent, recovery=run3, out=out, paths=paths, chain=chain, registry=registry,
                          ledger=ledger, post=post)
    assert (_snapshot(parent), _snapshot(run3)) == frozen


def _evaluate(run, cell="H"):
    return final.evaluate_final_gates(cell=cell, allow_synthetic=True, **run.paths)


def test_run3_preserved_schema_and_charges(rehearsal):
    r = rehearsal
    chain = r.chain
    assert chain["parent"] == recovery.authenticate_parent_run(r.parent, synthetic=True)
    assert chain["recovery_manifest_sha256"] == _sha(r.recovery / recovery._MANIFEST)
    registry = _read(r.recovery / recovery._MANIFEST)["registry"]
    assert chain["recovery_registry_dir"] == registry["registry_dir"]
    assert chain["recovery_datasets_dir"] == str(Path(registry["registry_dir"]).parent)
    for cell in CELLS:
        path = _run3_ledger(r.recovery, cell)
        assert chain[f"recovery_{cell.lower()}_ledger_id"] == _read(path)["ledger_id"]
        assert chain[f"recovery_{cell.lower()}_ledger_sha256"] == _sha(path)
    banks = _scores(r.recovery)
    assert all("integrity_errors" not in record for record in banks.values())
    assert banks["recovery_probes"]["prefix_errors"] == 0 and "invalid_verbs" not in banks["recovery_probes"]
    reordered = banks["reordered_val"]
    assert reordered["prefix_errors"] == reordered["invalid_verbs"] == 2
    assert [i for i, p in enumerate(reordered["predictions"])
            if p["check_syntax_valid"] is False and p["first_verb"] is None] == [5, 515]
    assert chain["recovery_g_partial_diag_sha256s"] == {k: _sha(_partial_path(r.recovery, k)) for k in PARTIAL}
    canary_event, = _read(c2b._artifact(r.parent, "G", "gpu_hours"))["events"]
    train, failed = _read(_run3_ledger(r.recovery, "G"))["events"]
    h_events = _read(_run3_ledger(r.recovery, "H"))["events"]
    canary_cost, train_cost, failed_cost = (Decimal(str(e["wall_seconds"])) / 1800
                                           for e in (canary_event, train, failed))
    assert Decimal(chain["g_parent_canary_gpu_h_exact"]) == canary_cost
    assert Decimal(chain["g_recovery_train_gpu_h_exact"]) == train_cost
    assert Decimal(chain["g_recovery_failed_diag_gpu_h_exact"]) == failed_cost
    assert Decimal(chain["g_prior_productive_gpu_h_exact"]) == canary_cost + train_cost
    assert Decimal(chain["g_prior_settled_gpu_h_exact"]) == canary_cost + train_cost + failed_cost
    assert Decimal(chain["h_recovery_settled_gpu_h_exact"]) == sum(
        Decimal(str(e["wall_seconds"])) for e in h_events) / 1800


def test_four_final_slots_and_receipt_custody(rehearsal):
    r = rehearsal
    manifest = _read(r.out / final._MANIFEST)
    assert manifest["chain_binding"] == r.chain
    assert manifest["implementation_files_sha256"] == final.current_c2b_final_eval_implementation_files_sha256()
    assert Decimal(manifest["prior_debit_gpu_h"]) == DEBIT
    ids = manifest["registry"]["child_ledger_ids"]
    assert set(ids) == set(STAGES) and len(set(ids.values())) == 2
    registry = r.registry["final_eval_registry_dir"]
    assert len(list(registry.glob("*.consumed"))) == len(list(registry.glob("*.settled"))) == 4
    for ledger in (r.ledger, r.post):
        state = ledger.read()
        assert state["ledger_id"] == ids[ledger.group]
        assert tuple(e["stage"] for e in state["events"]) == STAGES[ledger.group]
        for event in state["events"]:
            assert event["status"] == "completed" and event["world_size"] == 2
            assert event[VALIDATION] == event["metadata"][VALIDATION] > 0
            assert event["gpu_hours"] == pytest.approx(event["wall_seconds"] / 1800)
            assert event["metadata"]["nvml_peak_bytes"] == event["metadata"]["nvml_peak_gb"] == 0
        assert ledger.key_path.name == final.final_eval_filename(ledger.group, "receipt_key.hex")
        assert S_IMODE(ledger.key_path.stat().st_mode) == 0o600 and ledger.key_path.stat().st_nlink == 1
    assert r.ledger.key_path.read_bytes() == r.ledger.reader_key.read_bytes() != r.post.key_path.read_bytes()
    assert r.ledger.receipt_path.read_bytes() == r.ledger.reader_receipt.read_bytes()
    diag, execution = r.ledger.read()["events"]
    assert diag["metadata"]["c2_g1_passed"] is False
    assert execution["status"] == "completed" and execution["metadata"]["c2_g2_passed"] is False
    for path in (r.ledger.receipt_path, c2b._artifact(r.out, "G", "eval_report")):
        assert protocol.verify_c2b_diag_receipt(_read(path), r.ledger.key_path)
    for cell in CELLS:
        report = _read(c2b._artifact(r.out, cell, "a0_post_c2b_report"))
        assert protocol.verify_c2b_diag_receipt(report, r.post.key_path)
        assert not protocol.verify_c2b_diag_receipt(report, r.ledger.key_path)
        if cell == "H":
            assert report["training_ledger_id"] == r.chain["parent"]["parent_h_ledger_id"]
            assert report["adapter_sha256"] == r.chain["parent"]["parent_h_adapter_sha256"]
        else:
            assert report["training_ledger_id"] == r.chain["recovery_g_ledger_id"]
            assert report["adapter_sha256"] == r.chain["recovery_g_adapter_sha256"]


@pytest.mark.parametrize("cell", CELLS)
def test_two_rank_unified_verdict(rehearsal, cell):
    r = rehearsal
    with pytest.raises(ValueError):
        final.evaluate_final_gates(cell=cell, **r.paths)
    result = _evaluate(r, cell)
    assert result["synthetic"] is True and result["production_authorized"] is False
    assert result["chain_binding"] == r.chain
    assert result["outer_allocation_log_sha256"] is None
    assert result["outer_allocation_seconds"] is result["outer_allocation_seconds_exact"] is None
    assert result["passed"] is (cell == "H")
    assert result["checks"]["c2_g1_passed"] is (cell == "H")
    assert result["checks"]["c2_g2_reordered_passed"] is (cell == "H")
    if cell == "H":
        assert result["checks"]["comparator_integrity"] is True
    budget = result["budget"]
    g_events = r.ledger.read()["events"]
    events = g_events + r.post.read()["events"]
    assert Decimal(budget["prior_debit_gpu_h_exact"]) == DEBIT
    assert Decimal(budget["final_eval_spent_exact"]) == sum(Decimal(str(e["wall_seconds"])) for e in events) / 1800
    assert Decimal(budget[VALIDATION + "_exact"]) == sum(Decimal(str(e[VALIDATION])) for e in events)
    for name in ("h_lifetime_accounting", "g_lifetime_accounting"):
        assert result[name] == budget[name]
    g = result["g_lifetime_accounting"]
    cost = sum(Decimal(str(e["wall_seconds"])) for e in g_events) / 1800
    assert Decimal(g["g_lifetime_settled_gpu_h_exact"]) == Decimal(r.chain["g_prior_settled_gpu_h_exact"]) + cost
    assert Decimal(g["g_productive_settled_gpu_h_exact"]) == Decimal(r.chain["g_prior_productive_gpu_h_exact"]) + cost
    for arm, count, path in (("H", 1920, r.recovery / recovery.recovery_filename("H", "diag_gate_receipt.json")),
                             ("G", 3712, r.ledger.receipt_path)):
        check = result["partial_reproducibility_checks"][arm]
        assert check == _read(path)["partial_reproducibility_check"]
        assert check["passed"] and check["total_prompts_checked"] == count and check["mismatches"] == 0
        assert all(set(bank["max_float_diffs"].values()) == {0.} for bank in check["per_bank"].values())


def test_registry_separation_freshness_and_no_restart(rehearsal, tmp_path):
    r = rehearsal
    registry = final.RouteCC2bFinalEvalRegistry
    with pytest.raises(ValueError, match="overrid"):
        registry(**dict(r.registry, synthetic=False))
    with pytest.raises(ValueError):
        final.authenticate_recovery_chain(r.parent, r.parent / "nested", synthetic=True)
    for directory in (r.parent, r.recovery, r.out, *(r.registry["datasets_dir"] / name for name in
                                                    (".c2b_campaign_registry", ".c2b_recovery_registry"))):
        with pytest.raises(ValueError):
            registry(**dict(r.registry, final_eval_registry_dir=directory))
    for out in (r.parent, r.recovery, r.parent / "nested", r.recovery / "nested", tmp_path / "restart"):
        with pytest.raises(ValueError), registry(**dict(r.registry, out_dir=out)).locked():
            pytest.fail("Consumed campaign or immutable directory reopened")
    assert not (tmp_path / "restart").exists()
    out = tmp_path / "nonempty"
    out.mkdir()
    (out / "existing").touch()
    args = dict(r.registry, out_dir=out, final_eval_registry_dir=tmp_path / "fresh_registry")
    with pytest.raises(ValueError), registry(**args).locked():
        pytest.fail("Pre-populated finalization directory accepted")
    assert list(out.iterdir()) == [out / "existing"]


def test_direct_ledger_cannot_lock_either_immutable_run(rehearsal):
    r = rehearsal
    for root in (r.parent, r.recovery):
        path = root / final.final_eval_filename("G", "gpu_hours.json")
        with pytest.raises(ValueError):
            ledger = final.RouteCC2bFinalEvalCellLedger(path, cell="G", chain_binding=r.chain, synthetic=True)
            with ledger.stage("diag_eval"):
                pytest.fail("Opened a writer inside a frozen run")
        assert not path.exists() and not path.with_name(path.name + ".lock").exists()
        with pytest.raises(ValueError):
            ledger._keys(create=True)
        assert not ledger.key_path.exists()


def test_post_a0_binds_each_training_adapter_and_requires_completed_execution(rehearsal, tmp_path):
    ledger = final.RouteCC2bFinalEvalPostA0Ledger(tmp_path / rehearsal.post.filename,
                                                 chain_binding=rehearsal.chain, synthetic=True)
    h = rehearsal.chain["parent"]["parent_h_adapter_sha256"]
    with pytest.raises(ValueError, match="Finish G"), ledger.stage("post_c2b_H", adapter_sha256=h):
        pytest.fail("Reserved post-A0 without G execution")
    assert not ledger.path.exists() and not ledger.key_path.exists()
    state = rehearsal.post.read()
    for index, event in enumerate(state["events"]):
        with pytest.raises(ValueError, match="adapter"):
            ledger._reservation(state["ledger_id"], event["stage"], state["events"][:index], 0., "0" * 64)


def test_raw_prior_can_tighten_combined_g_allowance_by_a_fraction_of_a_second(rehearsal, tmp_path):
    chain = dict(rehearsal.chain)
    chain.update(recovery._amounts(g_prior_settled_gpu_h=Decimal("2.675965618141102183333333333"),
                                   g_prior_productive_gpu_h=Decimal("2.002490817851107183333333333")))
    ledger = final.RouteCC2bFinalEvalCellLedger(tmp_path / rehearsal.ledger.path.name,
                                               chain_binding=chain, synthetic=True)
    first = dict(status="completed", wall_seconds=1710)
    ticket = ledger._reservation("1" * 32, "exec_eval", [first], 0., None)
    allowed = Decimal(ticket["wall_allowance_exact"])
    assert Decimal("2465.999999") < allowed < 2466
    assert allowed + 1710 == (Decimal("4.995965618") - Decimal(chain["g_prior_settled_gpu_h_exact"])) * 1800


def test_final_stage_failure_is_charged_and_cannot_be_retried(rehearsal, tmp_path):
    ledger = final.RouteCC2bFinalEvalCellLedger(tmp_path / final.final_eval_filename("G", "gpu_hours.json"),
                                               chain_binding=rehearsal.chain, synthetic=True)
    with pytest.raises(TimeoutError):
        with ledger.stage("diag_eval", pre_reservation_validation_seconds=1., preflight=lambda ticket: 2.) as ticket:
            assert ticket["deadline"] - ticket["start"] == pytest.approx(1680)
            assert ticket["train_metadata"] == rehearsal.chain["recovery_g_train_metadata"]
            raise TimeoutError("Interrupted final evaluation")
    event, = ledger.read()["events"]
    assert event["status"] == "failed" and event[VALIDATION] == 2.
    assert event["gpu_hours"] == pytest.approx(event["wall_seconds"] / 1800)
    assert not ledger.receipt_path.exists()
    for stage in STAGES["G"]:
        with pytest.raises(ValueError), ledger.stage(stage):
            pytest.fail("A failed final evaluation admitted another stage")


def test_registry_claim_survives_child_removal(rehearsal):
    r = rehearsal
    ledger = r.ledger
    paths = [ledger.path, *ledger.marker_paths.values()]
    with _restore_files(*paths):
        for path in paths:
            path.unlink()
        registry = final.RouteCC2bFinalEvalRegistry(**r.registry)
        with registry.locked():
            uid = registry.state["child_ledger_ids"]["G"]
            empty = final.RouteCC2bFinalEvalCellLedger(ledger.path, cell="G", chain_binding=r.chain,
                                                      synthetic=True, ledger_id=uid).read()
            assert not empty["events"]
            with pytest.raises(ValueError):
                registry.reconcile(dict(G=empty, post_a0=r.post.read()))
        with pytest.raises(ValueError):
            _evaluate(r)


def test_registry_integrity_and_monotonic_clock(rehearsal):
    registry = final.RouteCC2bFinalEvalRegistry(**rehearsal.registry)
    terminal = registry._claim_path("post_a0", "post_c2b_G").with_suffix(".settled")
    state = registry.read()
    assert state["last_settled_ns"] == _read(terminal)["last_settled_ns"] > state["launch_ns"]
    with _restore_files(terminal):
        training.write_json(terminal, dict(_read(terminal), last_settled_ns=state["last_settled_ns"] + 1))
        with pytest.raises(ValueError):
            registry.read()
        _repin_settlement(terminal, last_settled_ns=state["launch_ns"] - 1)
        with pytest.raises(ValueError):
            registry.read()
    for path in (registry.path, registry.manifest_path):
        with _restore_files(path):
            path.unlink()
            with pytest.raises(ValueError):
                registry.read()


@pytest.fixture(scope="module")
def run3_copy(rehearsal, tmp_path_factory):
    # Rebind only the copy's location and prove its validity before damaging it.
    root = copytree(rehearsal.recovery, tmp_path_factory.mktemp("isolated") / "copy")
    path = root / recovery._MANIFEST
    manifest = _read(path)
    registry = manifest["registry"]
    registry["out_dir"] = str(root.resolve())
    registry.pop("registry_sha256")
    registry["registry_sha256"] = _digest(registry)
    training.write_json(path, manifest)
    final.authenticate_recovery_chain(rehearsal.parent, root, synthetic=True)
    return root


@pytest.mark.parametrize("damage", [
    "weights", "stamp", "receipt", "reader", "key", "execution", "h_bank", "partial", "binding", "manifest",
    "empty_registry", "invalid_registry",
])
def test_run3_custody_is_read_only_even_on_failure(rehearsal, run3_copy, damage):
    root = run3_copy
    paths = dict(weights=root / "models" / "G_c2b" / "adapter.pt",
                 stamp=root / "models" / "G_c2b" / "xpsr96_adapter.json",
                 receipt=root / recovery.recovery_filename("H", "diag_gate_receipt.json"),
                 reader=c2b._artifact(root, "H", "diag_gate_receipt"),
                 key=root / recovery.recovery_filename("H", "receipt_key.hex"),
                 h_bank=c2b._artifact(root, "H", "train_ref_eval"),
                 execution=c2b._artifact(root, "H", "eval_report"), manifest=root / recovery._MANIFEST,
                 partial=_partial_path(root, "recovery_probes"), binding=_partial_path(root, "reordered_val"))
    path = paths["manifest"] if damage in ("empty_registry", "invalid_registry") else paths[damage]
    with _restore_files(path):
        if damage == "partial":
            training.write_json(path, dict(_read(path), integrity_errors=1))
        elif damage == "binding":
            training.write_json(path, dict(_read(path), ledger_id="0" * 32))
        elif path == paths["manifest"]:
            manifest = _read(path)
            registry = manifest["registry"]
            if damage == "manifest":
                registry["child_ledger_ids"]["G"] = "0" * 32
            else:
                registry["registry_dir"] = "" if damage == "empty_registry" else 1
            registry.pop("registry_sha256")
            registry["registry_sha256"] = _digest(registry)
            training.write_json(path, manifest)
        else:
            path.write_bytes(path.read_bytes() + b"!")
        before = _snapshot(root)
        with pytest.raises(ValueError):
            final.authenticate_recovery_chain(rehearsal.parent, root, synthetic=True)
        assert _snapshot(root) == before


def test_run3_ledger_rechecked_after_partial_banks(rehearsal, run3_copy, monkeypatch):
    path = _run3_ledger(run3_copy, "G")
    read = final._partial_g_bank

    def change_during_read(root, name, synthetic):
        result = read(root, name, synthetic)
        if name == "recovery_probes":
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(final, "_partial_g_bank", change_during_read)
    with _restore_files(path), pytest.raises(ValueError, match="digest mismatch"):
        final.authenticate_recovery_chain(rehearsal.parent, run3_copy, synthetic=True)


def test_h_requires_comparator_receipt_and_execution(rehearsal):
    r = rehearsal
    for path in (r.ledger.reader_key, r.ledger.receipt_path, r.ledger.reader_receipt,
                 c2b._artifact(r.out, "G", "exec_paid_d2_stress_shard"), _partial_path(r.out, "recovery_probes")):
        with _restore_files(path):
            path.write_bytes(b"{}")
            with pytest.raises(ValueError):
                _evaluate(r)


def test_exec_preflight_recomputes_the_signed_reproducibility_check(rehearsal):
    r = rehearsal
    ticket = final._diag_ticket(r.ledger.read(), r.chain["recovery_g_train_metadata"])
    receipt = _read(r.ledger.receipt_path)
    check = receipt["partial_reproducibility_check"]
    check["per_bank"]["recovery_probes"]["max_float_diffs"]["decision_nll"] = .00004
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "hmac_sha256")}
    signed = protocol.sign_c2b_diag_receipt(body, r.ledger.key_path)
    paths = (r.ledger.receipt_path, r.ledger.reader_receipt)
    with _restore_files(*paths):
        for path in paths:
            training.write_json(path, signed)
        ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"] = _sha(r.ledger.receipt_path)
        with pytest.raises(ValueError, match="reproducibility"):
            final._g_diagnostic_evidence(r.recovery, r.out, r.ledger, ticket)


def test_h_gate_replays_resigned_g_trajectory(rehearsal):
    r = rehearsal
    shard = c2b._artifact(r.out, "G", "exec_std_ordinary_shard")
    path = c2b._artifact(r.out, "G", "eval_report")
    registry = final.RouteCC2bFinalEvalRegistry(**r.registry)
    settlement = registry._claim_path("G", "exec_eval").with_suffix(".settled")
    with _restore_files(shard, path, r.ledger.path, settlement):
        changed = _read(shard)
        changed["trajectories"][-1]["episodes"][-1]["raw_cost_exact"] = "999"
        training.write_json(shard, changed)
        report = _read(path)
        report["file_sha256s"][shard.name] = _sha(shard)
        _replace_signed_report(path, report, r.ledger, r.ledger.key_path)
        event = r.ledger.read()["events"][-1]
        _repin_settlement(settlement, event_sha256=_digest(event))
        with pytest.raises(ValueError, match="Saved C2b ordinary tariffs differ from replay"):
            _evaluate(r)


@pytest.mark.parametrize("damage", ["signature", "predictions"])
def test_post_a0_replay_checks_signature_and_predictions_after_repinning(rehearsal, damage):
    r = rehearsal
    path = c2b._artifact(r.out, "G", "a0_post_c2b_report")
    registry = final.RouteCC2bFinalEvalRegistry(**r.registry)
    settlement = registry._claim_path("post_a0", "post_c2b_G").with_suffix(".settled")
    with _restore_files(path, r.post.path, settlement):
        report = _read(path)
        if damage == "signature":
            training.write_json(path, dict(report, hmac_sha256="0" * 64))
            state = r.post.read()
            state["events"][-1]["metadata"]["report_sha256"] = _sha(path)
            _rehash_ledger(r.post.path, state)
            error = "signature"
        else:
            row = report["settlement"]["predictions"][-1]
            row["delivery"] = 1 - row["delivery"]
            _replace_signed_report(path, report, r.post, r.post.key_path)
            assert protocol.verify_c2b_diag_receipt(_read(path), r.post.key_path)
            error = "Saved A0 summary does not reproduce"
        state = r.post.read()
        _repin_settlement(settlement, event_sha256=_digest(state["events"][-1]))
        registry.state = registry.read()
        registry.verify_settlements(dict(G=r.ledger.read(), post_a0=state))
        with pytest.raises(ValueError, match=error):
            _evaluate(r)
