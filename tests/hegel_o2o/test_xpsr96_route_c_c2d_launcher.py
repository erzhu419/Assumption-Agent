"""CPU contracts for C2d archive custody, the allocation owner and its controller."""

from contextlib import nullcontext
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hegel_o2o.cross_domain_revision import (
    route_c_c2c_launcher as c2c, route_c_c2c_protocol as c2c_proto,
    route_c_c2d_launcher as launcher, route_c_c2d_protocol as proto, route_c_c2d_runner as runner,
)


_frozen = runpy.run_path(str(Path(__file__).with_name("test_xpsr96_route_c_c2c_launcher.py")))
_load, _write, _pin = (_frozen[name] for name in ("_load", "_write", "_pin"))


def _r5_integrity_stop(campaign):
    """Settle five simulated stages with the original ledger, receipt and quarantine writers."""
    m, out, outer = campaign.manifest, campaign.out, campaign.body
    owner = c2c_proto.JobLifetimeReservationSupervisor(m["lease_path"]).acquire(m["job_id"], os.getpid(), [49, 50])
    pair = dict(H=launcher.ARCHIVED_RUN5_H_ADAPTER_SHA256, G=launcher.ARCHIVED_RUN5_G_ADAPTER_SHA256)
    outer.update(status="integrity_failed", trigger="integrity_failed", lease_id=owner["lease_id"],
                 terminal_pair=pair, worker_pids=owner["worker_pids"], no_successful_publication_for_aborted_stage=True)
    clock = 0
    events = {"H": [], "G": []}
    for (cell, stage), wall in zip(c2c.AUTHORIZED_STAGE_SEQUENCE[:5], (270, 252, 3600, 3780, 3798), strict=True):
        ledger = c2c._ledger(out, cell, m, True)
        binding = dict(synthetic=True, world_size=2, hardware_profile=c2c_proto._hardware_profile(None, 2, True),
                       source_parent_ledger_sha256=c2c_proto.SOURCE_PARENT_LEDGER_SHA256,
                       source_adapter_sha256=c2c_proto.C2C_CELL_CONFIG[cell]["source_adapter_sha256"],
                       cpu_certificate_sha256=m["cpu_certificate_sha256"], inference_config=m["inference_config"],
                       implementation_files_sha256=m["implementation_files_sha256"])
        report = dict(binding, protocol=m["protocol"], stage=stage, cell=cell, ledger_id="r5-" + cell,
                      lease_id=owner["lease_id"], launch_manifest_sha256=outer["manifest_sha256"],
                      schedule=c2c_proto.ROUTE_C_C2C_SCHEDULE, stage_caps=ledger.caps,
                      c2c_schedule_order_sha256="c" * 64, no_asymmetric_checkpoint_selection=True,
                      pre_reservation_validation_seconds=0., nvml_peak_bytes=0, nvml_peak_gb=0.,
                      adapter_sha256=pair[cell], completed_updates=528, overflow_skips=0, **c2c_proto.C2C_PROVENANCE)
        _, extra = c2c._stage_outputs(out, cell, stage)
        if stage == "canary":
            c2c_proto._create_receipt_key(ledger.key_path)
            report.update(completed_updates=8, rows_seen=256, audit_rows=96, repricing_passed=True,
                          **_frozen["_admission_fields"](cell, 1.5, 2.2, wall / 1800))
        elif stage == "train":
            report.update(rows_seen=16896, total_supervised_actor_tokens=16896)
            extra.mkdir(parents=True)
            report.update(stamp_sha256=c2c_proto._digest(report),
                          sidecar_file_sha256=_write(extra / "xpsr96_adapter.json", report),
                          checkpoint_file_sha256=_write(extra / "adapter.pt", {"synthetic": cell}))
        else:
            scores = dict(_frozen["_contract_fixtures"]()["_scores"](), unsafe_expired_write_attempts=3)
            report.update(rows_seen=4160, audit_rows=4160, terminal_pair=pair, scores=scores,
                          screen=c2c_proto.evaluate_c2c_hidden_train_audit(scores),
                          predictions_sha256=_write(extra, {"predictions": []}))
        event = dict(stage=stage, status="completed", world_size=2, pre_reservation_validation_seconds=0.,
                     wall_seconds=wall, gpu_hours=wall / 1800, gpu_hours_exact=str(Decimal(wall) / 1800))
        c2c.runner._publish(out, report, ledger, event)
        if stage == "canary":
            _write(extra, dict(report, wall_seconds=wall, gpu_hours=event["gpu_hours"],
                               gpu_hours_exact=event["gpu_hours_exact"], actual_gpu_hours=0))
        uid = report["ledger_id"]
        _write(ledger.marker_paths[stage], ledger._marker(uid, events[cell], stage))
        events[cell].append(event)
        _write(ledger.path, ledger._snapshot(uid, binding, events[cell]))
        failed = stage == "train_audit"
        campaign.active = dict(cell=cell, stage=stage, status="failed" if failed else "completed",
                               start_mono=str(clock), end_mono=str(clock + wall), published_success=not failed,
                               lease_id=owner["lease_id"], worker_pids=owner["worker_pids"])
        outer["stages"].append(campaign.active)
        clock += wall
    campaign.active.update(no_successful_publication_for_aborted_stage=True, trigger="integrity_failed",
                           receipt_exists_after=False)
    assert not campaign.quarantine()


def _make_archives(root):
    with pytest.MonkeyPatch.context() as patch:
        m, path, _ = _frozen["_r5_inputs"](root, patch, external_release_allowance_seconds=120.)
        m["job_id"] = "t246129"
        pin = _pin(path, m)
        patch.setattr(c2c._Campaign, "execute", _r5_integrity_stop)
        assert _frozen["_r5_launch"](path, pin, m, allocation_start_epoch=c2c._epoch() - 1) == 1
        outer = _frozen["_outer"](m)
        assert outer["status"] == "integrity_failed" and "ledger_errors" not in outer
        final = _frozen["_controller_settlement"](m, outer, patch, wall="11707.8247063", exclusive="11738.414318138")
        assert final["start_clock_gap_seconds"] == "0"
        assert final["final_reconciled_gpu_h"] == "6.521341288"
    attempts = m["archived_prior_attempts"]
    return ([Path(r["prior_out_dir"]) for r in attempts] + [Path(m["out_dir"])],
            [Path(r["prior_lease_path"]) for r in attempts] + [Path(m["lease_path"])])


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    return _make_archives(tmp_path_factory.mktemp("c2c"))


def test_authenticated_r1_to_r5_archives(archives, capsys):
    summary = launcher.authenticate_c2c_r1_to_r5_archives(*archives, synthetic=True)
    assert summary["r1_to_r5_verified"] is True and summary["hmac_checks_passed"] == 9
    assert [r["task_id"] for r in summary["archived_prior_attempts"]] == [
        "t246043", "t246081", "t246088", "t246107", "t246129"]
    text = json.dumps(summary)
    assert all(value in text for value in ("9.229129511", "9.232004837", "63.451708705", "63.454584031"))
    assert ".hex" not in text
    dirs, leases = archives
    assert launcher.main(["audit-r1-r5-archives", "--synthetic", "--prior-dirs", *map(str, dirs),
                          "--prior-leases", *map(str, leases)]) == 0
    assert json.loads(capsys.readouterr().out) == summary


@pytest.mark.parametrize("fault", ["outer", "post", "gap", "missing", "predictions", "audit_mac", "adapter",
                                  "active_h", "active_g", "quarantined_g"])
def test_r5_archive_tampering_rejected(archives, fault):
    out = archives[0][-1]
    quarantine = out / c2c._QUARANTINE
    audit, predictions = c2c._stage_outputs(quarantine / "H_train_audit", "H", "train_audit")
    path = {"outer": out / c2c.OUTER_RECEIPT, "post": out / c2c.POST_RELEASE_RECEIPT,
            "gap": out / c2c.POST_RELEASE_RECEIPT, "missing": audit, "predictions": predictions, "audit_mac": audit,
            "adapter": c2c.runner._checkpoint(out, "G") / "adapter.pt",
            "active_h": c2c._stage_outputs(out, "H", "train_audit")[0],
            "active_g": c2c._stage_outputs(out, "G", "train_audit")[1],
            "quarantined_g": c2c._stage_outputs(quarantine / "G_train_audit", "G", "train_audit")[0]}[fault]
    original = path.read_bytes() if path.exists() else None
    try:
        if fault == "missing":
            path.unlink()
        elif fault == "gap":
            body = _load(path)
            del body["hmac_sha256"], body["receipt_sha256"]
            body["start_clock_gap_seconds"] = "1"
            _write(path, c2c_proto.sign_c2c_receipt(body, out / c2c.OUTER_KEY))
        elif fault in ("outer", "post", "audit_mac"):
            _write(path, dict(_load(path), hmac_sha256="0" * 64))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _write(path, {"unexpected": True})
        with pytest.raises(ValueError):
            launcher.authenticate_c2c_r1_to_r5_archives(*archives, synthetic=True)
    finally:
        if original is None:
            path.unlink()
            if fault == "quarantined_g":
                path.parent.rmdir()
        else:
            path.write_bytes(original)


_qualification = runpy.run_path(str(Path(__file__).with_name("test_xpsr96_route_c_c2d.py")))
_PAIR = "pair_complete_for_prospective_dev_request"
_CAPS = {cell: dict(canary="0.5", train="2", train_audit="2", total="4.5") for cell in proto.C2D_CELLS}


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c2d_banks")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        _qualification["_guard_train"](patch)
        cert = runner.data.build_and_certify_c2d_datasets(directory, synthetic=True)
    assert cert["max_memory_tokens"] <= 352 and cert["max_prompt_tokens"] + 128 <= 1792
    assert cert["max_action_tokens"] <= 128 and cert["max_check_plus_verb_tokens"] <= 26
    assert cert["source_c2c_cpu_certificate_sha256"] == proto.FROZEN_C2C_CERTIFICATE_SHA256
    for cell in proto.C2D_CELLS:
        info = cert["cells"][cell]
        proto.validate_c2d_source(cell, info["source_adapter_sha256"], info["source_parent_ledger_sha256"])
    return directory


def _inputs(root, datasets, archives, **changes):
    dirs, leases = archives
    options = dict(out_dir=root / "output", datasets_dir=datasets, lease_path=root / "lease.json",
                   job_id="t900001", synthetic=True, prior_dirs=dirs, prior_leases=leases)
    return launcher.build_c2d_launch_manifest(**(options | changes))


def _launch_files(root, datasets):
    m = _inputs(root, datasets, _make_archives(root / "closed"), caps=_CAPS, gross_exclusive_cap_gpu_h_exact="10.50")
    path = root / "manifest.json"
    return m, path, _pin(path, m)


_RATIFIED_CAPS = {
    "H": {"canary": "0.250000000", "train": "3.950000000", "train_audit": "3.200000000", "total": "7.400000000"},
    "G": {"canary": "0.250000000", "train": "4.130000000", "train_audit": "3.100000000", "total": "7.480000000"},
}


def test_frozen_closure_and_production_hold(tmp_path, monkeypatch):
    frozen = c2c_proto.current_c2c_implementation_files_sha256()
    assert len(frozen) == 29 and frozen == proto.frozen_c2c_certificate()["implementation_files_sha256"]
    assert sha256(Path(c2c.__file__).read_bytes()).hexdigest() == proto.FROZEN_C2C_LAUNCHER_SHA256
    assert len(proto.current_c2d_decoder_helper_files_sha256()) == 3
    assert len(proto.current_c2d_implementation_files_sha256()) == 32
    assert not runner._C2D_LAUNCH_PIN.exists() and not c2c.runner._LAUNCH_PIN.exists()
    published_cert = runner._DOCS / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME
    assert published_cert.is_file()
    assert sha256(published_cert.read_bytes()).hexdigest() == launcher.PUBLISHED_C2D_CPU_CERTIFICATE_SHA256 == (
        "d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb")
    assert launcher.C2D_BUDGET_AMENDMENT_RATIFIED is True
    assert launcher.AUTHORIZED_C2D_GROSS_CAP_GPU_H == "15.000000000"
    assert launcher.AUTHORIZED_C2D_COMBINED_CEILING_GPU_H == "24.232004837"
    assert launcher.AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H == "78.454584031"
    assert launcher.AUTHORIZED_C2D_STAGE_CAPS_EXACT == _RATIFIED_CAPS
    assert launcher._timing(launcher.AUTHORIZED_C2D_GROSS_CAP_GPU_H)["stop_after_seconds"] == 26870
    with pytest.raises(ValueError, match="held"):
        launcher._execution_authorization(False)
    with pytest.raises(ValueError, match="held"):
        launcher._check_c2d_manifest({})
    assert launcher.run_c2d_campaign(tmp_path / "absent") == 1
    assert not list(tmp_path.iterdir())

    with monkeypatch.context() as patch:
        patch.setattr(launcher, "C2D_BUDGET_AMENDMENT_RATIFIED", False)
        with pytest.raises(ValueError, match="held"):
            launcher.build_c2d_launch_manifest(out_dir=tmp_path, datasets_dir=tmp_path, lease_path=tmp_path, job_id="t1")
        with pytest.raises(ValueError, match="held"):
            launcher.run_c2d_campaign(tmp_path / "absent")
        with pytest.raises(ValueError, match="held"):
            launcher._check_c2d_manifest({})
    assert not list(tmp_path.iterdir())


def test_run5_production_pins():
    pins = {k: v for k, v in vars(launcher).items() if k.startswith("ARCHIVED_RUN5_") and k.endswith("_SHA256")}
    assert len(pins) == 24 and all(map(proto.valid_sha256, pins.values()))
    assert launcher.ARCHIVED_RUN5_DEBIT_GPU_H == proto._ceil9(Decimal("11738.414318138") / 1800)
    assert launcher.ARCHIVED_RUN5_H_TRAIN_RECEIPT_FILE_SHA256 == (
        "31721c79c0d5bf1f692981836a80bcde303c940d05edd0965c976478200a5d7e")
    for cell in proto.C2D_CELLS:
        assert {pins[f"ARCHIVED_RUN5_{cell}_ADAPTER_SHA256"], pins[f"ARCHIVED_RUN5_{cell}_ADAPTER_FILE_SHA256"]} <= (
            proto.FORBIDDEN_WARM_START_ADAPTER_SHA256S)


def test_manifest_preview_and_authorization(tmp_path, datasets, archives, monkeypatch):
    m = _inputs(tmp_path, datasets, archives)
    preview = _load(datasets / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME)["prospective_repricing_preview"]
    assert m["caps"] == preview["caps"] and m["stop_after_seconds"] == preview["stop_after_seconds"]
    assert m["carry_in_gpu_h"] == runner._CARRY == "63.454584031"
    assert m["posted_carry_in_gpu_h"] == "63.451708705"
    assert m["gpu_execution_authorized"] is m["budget_amendment_ratified"] is False
    assert len(m["archived_prior_attempts"]) == 5 and m["inference_config"] == proto.C2D_INFERENCE_CONFIG
    for change in (dict(gpu_execution_authorized=True), dict(budget_amendment_ratified=True),
                   dict(launcher_sha256="0" * 64), dict(authorized_stage_sequence=[]), dict(gpu_indices=[1, 0]),
                   dict(carry_in_gpu_h="63.451708705"), dict(stop_after_seconds=m["stop_after_seconds"] - 130)):
        with pytest.raises(ValueError):
            launcher._check_c2d_manifest(m | change, True)

    # Exercise the independent production budget gate using only temporary test evidence.
    pin = tmp_path / "test_authority"
    pin.write_text("f" * 64)
    settings = dict(PUBLISHED_C2D_CPU_CERTIFICATE_SHA256=m["cpu_certificate_sha256"],
                    C2D_BUDGET_AMENDMENT_RATIFIED=True, AUTHORIZED_C2D_STAGE_CAPS_EXACT=m["caps"],
                    AUTHORIZED_C2D_GROSS_CAP_GPU_H=m["gross_exclusive_cap_gpu_h_exact"],
                    AUTHORIZED_C2D_COMBINED_CEILING_GPU_H=m["amended_combined_ceiling_gpu_h"],
                    AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H=m["amended_cumulative_ceiling_gpu_h"], _C2D_LAUNCH_PIN=pin)
    for name, value in settings.items():
        monkeypatch.setattr(launcher, name, value)
    production = dict(m, gpu_execution_authorized=True, budget_amendment_ratified=True,
                      model="model", parent_ledger="parent", source_adapters=dict(H="h", G="g"))
    with pytest.raises(ValueError, match="CPU evidence"):
        launcher._check_c2d_manifest(production)
    cert = _load(datasets / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME)
    cert.update(synthetic=False, tokenizer=proto.frozen_c2c_certificate()["tokenizer"])
    monkeypatch.setattr(runner, "_certificate", lambda directory, synthetic: (cert, m["cpu_certificate_sha256"]))
    launcher._check_c2d_manifest(production)
    for name in settings:
        with monkeypatch.context() as patch:
            patch.setattr(launcher, name, tmp_path / "missing" if name == "_C2D_LAUNCH_PIN" else None)
            with pytest.raises(ValueError, match="held"):
                launcher._check_c2d_manifest(production)
    for change in (dict(gpu_execution_authorized=False), dict(budget_amendment_ratified=False),
                   dict(amended_combined_ceiling_gpu_h="14.90"), dict(amended_cumulative_ceiling_gpu_h="69.15"),
                   dict(amended_combined_ceiling_gpu_h="999"), dict(amended_cumulative_ceiling_gpu_h="999"),
                   dict(caps=_CAPS), dict(gross_exclusive_cap_gpu_h_exact="1"), dict(cpu_certificate_sha256="b" * 64),
                   dict(expected_gpu_uuid_sha256s=["0" * 64, "1" * 64])):
        with pytest.raises(ValueError):
            launcher._check_c2d_manifest(production | change)


def _production_build_args(root, patch):
    cert = _load(runner._DOCS / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME)
    patch.setattr(runner, "_certificate", Mock(return_value=(cert, launcher.PUBLISHED_C2D_CPU_CERTIFICATE_SHA256)))
    patch.setattr(launcher.socket, "gethostname", lambda: "test-host")
    for name in c2c._SCHEDULER_JOB_VARS:
        patch.delenv(name, raising=False)

    attempt = root / "attempt"
    dirs = [attempt / f"r{i}" for i in range(1, 6)]
    leases = [attempt / f"lease{i}" for i in range(1, 6)]
    history = dict(archived_campaign_ids=[p.name for p in dirs],
                   archived_prior_attempts=[dict(prior_out_dir=str(d), prior_lease_path=str(lease),
                                                 task_id=f"t{i}", lease_id=lease.name)
                                            for i, (d, lease) in enumerate(zip(dirs, leases), 1)])
    patch.setattr(launcher, "authenticate_c2c_r1_to_r5_archives", Mock(return_value=history))
    parent = root / "parent.json"
    parent.touch()
    sources = {}
    for cell in proto.C2D_CELLS:
        adapter = root / cell
        adapter.mkdir()
        (adapter / "adapter.pt").touch()
        digest = cert["cells"][cell]["source_adapter_sha256"]
        _write(adapter / "xpsr96_adapter.json", dict(adapter_sha256=digest))
        sources[cell] = dict(source_adapter_sha256=digest,
                             source_parent_ledger_sha256=cert["source_parent_ledger_sha256"])
    patch.setattr(runner.c2, "_source_event", lambda cell, ledger, synthetic: (None, sources[cell]))
    return ["build-manifest", "--manifest", str(root / "manifest.json"), "--job-id", "t900001",
            "--out-dir", str(attempt / "out"), "--datasets-dir", str(root / "datasets"),
            "--lease-path", str(root / "lease.json"), "--common-exclusive-start-epoch", str(c2c._epoch()),
            "--prior-dirs", *map(str, dirs), "--prior-leases", *map(str, leases),
            "--model", str(root / "model"), "--parent-ledger", str(parent),
            "--source-h", str(root / "H"), "--source-g", str(root / "G")]


def test_manifest_publication_isolation(tmp_path, monkeypatch):
    pin = tmp_path / "independent.sha256"
    monkeypatch.setattr(launcher, "_C2D_LAUNCH_PIN", pin)
    monkeypatch.setattr(runner, "_C2D_LAUNCH_PIN", pin)
    args = _production_build_args(tmp_path, monkeypatch)
    registry, evidence = tmp_path / "registry", tmp_path / "release.json"
    args.extend(["--registry-dir", str(registry), "--release-evidence-path", str(evidence)])
    attempt = tmp_path / "attempt"
    out, marker = attempt / "out", attempt / launcher.C2D_CONSUMPTION_MARKER_NAME
    before = set(tmp_path.rglob("*"))
    for target in (tmp_path / "lease.json", marker, out, out / "nested" / "manifest.json",
                   tmp_path / "datasets" / "manifest.json", attempt / "r1" / "manifest.json", attempt / "lease1",
                   attempt, registry / "manifest.json", evidence, tmp_path / "model" / "manifest.json",
                   tmp_path / "parent.json", tmp_path / "H" / "manifest.json", tmp_path / "G" / "manifest.json", pin):
        args[args.index("--manifest") + 1] = str(target)
        reason = "Reserved publication path" if target == pin else "Overlapping C2d manifest publication path"
        with pytest.raises(ValueError, match=reason):
            launcher.main(args)
        assert set(tmp_path.rglob("*")) == before


def _check_production_worker_pin(patch, path, manifest, digest, pin):
    # Drive rank 1 through the real pin checks without redirecting pytest's stdout or starting a GPU group.
    lease = dict(status="active", lease_id="test-lease", worker_failed=False, owner_pid=os.getppid(),
                 worker_pids=[0, os.getpid()], **{k: manifest[k] for k in ("job_id", "host", "gpu_indices")})
    commands = [dict(command="LEASE_READY", manifest_path=str(path), manifest_sha256=digest, synthetic=False,
                     lease_id=lease["lease_id"]),
                dict(command="RUN_STAGE", cell="H", stage="canary", heartbeat_dir=str(path.parent)),
                dict(command="STORE_READY", port=12345), dict(command="STOP")]
    replies = StringIO()
    stdin = StringIO("\n".join(map(json.dumps, commands)))
    patch.setattr(launcher, "sys", SimpleNamespace(platform="test", stdin=stdin))
    patch.setattr(launcher, "os", SimpleNamespace(getpid=os.getpid, getppid=os.getppid, environ={}, devnull=os.devnull,
                                                 dup=lambda fd: fd, dup2=lambda *a: None,
                                                 fdopen=lambda *a, **kw: nullcontext(replies)))
    patch.setattr(proto.JobLifetimeReservationSupervisor, "recover_after_restart", lambda self: lease)
    patch.setattr(runner, "_heartbeat", lambda: None)
    patch.setattr(runner.c2c, "_heartbeat", runner._heartbeat)
    patch.setattr(runner.nt, "xpsr_distributed", nullcontext)
    patch.setattr(runner, "_run", Mock())
    patch.setattr(runner, "_release_cuda_cache", lambda: None)
    patch.setattr(runner, "_manifest", Mock(wraps=runner._manifest))
    pin.write_text("0" * 64)
    with pytest.raises(ValueError, match="Changed C2d launch pin"):
        launcher._worker(1, os.getppid())
    runner._run.assert_not_called()
    pin.write_text(digest + "\n")
    stdin.seek(0)
    assert launcher._worker(1, os.getppid()) == 0
    assert json.loads(replies.getvalue())["returncode"] == 0
    runner._manifest.assert_called_once_with(path, "H", "canary")
    runner._run.assert_called_once()


def test_two_phase_production_build_then_independent_pin(tmp_path, monkeypatch, capsys):
    path, pin = tmp_path / "manifest.json", tmp_path / "independent.sha256"
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "_C2D_LAUNCH_PIN", pin)
        patch.setattr(runner, "_C2D_LAUNCH_PIN", pin)
        popen = Mock(side_effect=AssertionError("Unexpected worker dispatch"))
        acquire = Mock(side_effect=AssertionError("Unexpected acquisition"))
        patch.setattr(subprocess, "Popen", popen)
        patch.setattr(launcher._Campaign, "acquire", acquire)
        args = _production_build_args(tmp_path, patch)
        assert not pin.exists()
        assert launcher.main(args) == 0
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        assert json.loads(capsys.readouterr().out) == dict(manifest_path=str(path), manifest_sha256=digest)
        manifest = json.loads(raw)
        assert manifest["gross_exclusive_cap_gpu_h_exact"] == "15.000000000"
        assert manifest["amended_combined_ceiling_gpu_h"] == "24.232004837"
        assert manifest["amended_cumulative_ceiling_gpu_h"] == "78.454584031"
        assert manifest["stop_after_seconds"] == 26870
        assert manifest["caps"] == _RATIFIED_CAPS
        out, lease, marker = (Path(manifest[k]) for k in ("out_dir", "lease_path", "consumption_marker_path"))
        assert not any(p.exists() for p in (out, lease, marker, pin))
        popen.assert_not_called()
        acquire.assert_not_called()
        launcher._check_c2d_manifest(manifest, synthetic=False, require_pin=False)
        with pytest.raises(ValueError, match="held"):
            launcher._check_c2d_manifest(manifest, synthetic=False, require_pin=True)

        def rejected(case, reason):
            assert launcher.run_c2d_campaign(path, synthetic=False) == 1
            outer = launcher.verify_c2d_outer_receipt(out)
            assert outer["status"] == "preflight_failed" and reason in outer["error"]
            assert not outer["worker_pids"] and outer["lease_id"] is None and not lease.exists()
            popen.assert_not_called()
            acquire.assert_not_called()
            with pytest.raises(ValueError, match=reason):
                runner._manifest(path, "H", "canary")
            # Each declaration consumes its marker. Keep its receipt and marker together for this case.
            (tmp_path / "attempt").rename(tmp_path / case)

        rejected("missing", "held")
        pin.write_text("not-a-sha256")
        rejected("malformed", "launch pin")
        pin.write_text("0" * 64)
        rejected("stale", "digest mismatch")
        pin.write_text(digest + "\n")
        path.write_bytes(raw[:-1] + b" ")
        assert _load(path) == manifest
        rejected("changed-byte", "digest mismatch")

        path.write_bytes(raw)
        assert launcher._execution_authorization(False) == digest
        other = tmp_path / "other.sha256"
        other.write_text(digest)
        with pytest.raises(ValueError, match="held"):
            launcher._execution_authorization(False, other)
        launcher._check_c2d_manifest(manifest, False, require_pin=True)
        owner = launcher._Campaign(launcher.time.perf_counter(), c2c_proto._utc_now(), False, None)
        owner.declare(path, manifest, None, None, None, None)
        owner.preflight(pin, None, .25, None, 5., None)
        assert owner.manifest == manifest and owner.body["manifest_sha256"] == digest
        assert runner._manifest(path, "H", "canary") == (manifest, digest)
        _check_production_worker_pin(patch, path, manifest, digest, pin)
        popen.assert_not_called()
        acquire.assert_not_called()
        assert not lease.exists()

    assert launcher.C2D_BUDGET_AMENDMENT_RATIFIED is True
    assert launcher.AUTHORIZED_C2D_GROSS_CAP_GPU_H == "15.000000000"
    assert launcher.AUTHORIZED_C2D_COMBINED_CEILING_GPU_H == "24.232004837"
    assert launcher.AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H == "78.454584031"
    assert launcher.AUTHORIZED_C2D_STAGE_CAPS_EXACT == _RATIFIED_CAPS
    assert launcher._C2D_LAUNCH_PIN == runner._C2D_LAUNCH_PIN
    assert not runner._C2D_LAUNCH_PIN.exists() and not c2c.runner._LAUNCH_PIN.exists()


def test_archive_isolation(tmp_path, datasets, archives):
    dirs, leases = archives
    for change in (dict(out_dir=dirs[0] / "new"), dict(registry_dir=dirs[3]), dict(lease_path=leases[4]),
                   dict(consumption_marker_path=dirs[-1] / launcher.C2D_CONSUMPTION_MARKER_NAME),
                   dict(consumption_marker_path=c2c.runner._LAUNCH_PIN), dict(release_evidence_path=runner._C2D_LAUNCH_PIN),
                   dict(job_id="t246129")):
        with pytest.raises(ValueError):
            _inputs(tmp_path, datasets, archives, **change)
    with pytest.raises(ValueError, match="Overlapping"):
        launcher.authenticate_c2c_r1_to_r5_archives(dirs, leases[:-1] + leases[:1], synthetic=True)


@pytest.mark.parametrize("cli", [False, True])
def test_declaration_consumed_on_failure(tmp_path, datasets, cli):
    m, path, pin = _launch_files(tmp_path, datasets)
    if cli:
        assert launcher.main(["launch", "--synthetic", "--manifest", str(path), "--pin-path", str(pin),
                              "--job-id", m["job_id"], "--common-exclusive-start-epoch", m["common_exclusive_start_epoch"],
                              "--poll-interval-seconds", "bad"]) == 1
    else:
        assert launcher.run_c2d_campaign(path, pin, synthetic=True, poll_interval_seconds=0) == 1
    outer = launcher.verify_c2d_outer_receipt(m["out_dir"])
    assert outer["status"] == "preflight_failed" and Decimal(outer["continuous_allocation_seconds"]) > 0
    marker = Path(m["consumption_marker_path"])
    assert _load(marker)["job_id"] == m["job_id"] and not outer["worker_pids"]
    replacement = dict(m, out_dir=str(tmp_path / "retry"), job_id="t900002")
    assert launcher.run_c2d_campaign(path, _pin(path, replacement), synthetic=True) == 1
    assert not (tmp_path / "retry").exists() and _load(marker)["job_id"] == m["job_id"]


@pytest.mark.parametrize("done", [1, 2])
def test_suffix_residual_and_usable_wall(done, monkeypatch):
    states = {c: dict(total_spent_exact="0.5", caps_exact={"total": "3"},
                      events=[dict(stage=s) for s in ("canary", "train")[:done]]) for c in proto.C2D_CELLS}
    costs = {c: dict(train_admit_gpu_h_exact="1", train_audit_admit_gpu_h_exact="1") for c in states}
    pending = 2 * (3 - done) * 1800
    m = dict(world_size=2, stop_after_seconds=pending + 1800)
    monkeypatch.setattr(runner, "_remaining_wall_seconds", lambda _: pending)
    runner._admit_suffix(states, costs, m)
    states["G"]["caps_exact"]["total"] = "1"
    with pytest.raises(ValueError, match="arm allowance"):
        runner._admit_suffix(states, costs, m)
    states["G"]["caps_exact"]["total"] = "3"
    monkeypatch.setattr(runner, "_remaining_wall_seconds", lambda _: pending - 1)
    with pytest.raises(ValueError, match="usable"):
        runner._admit_suffix(states, costs, m)


def test_g_canary_requires_certified_train_floor(monkeypatch):
    cert = _load(runner._DOCS / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME)
    stats, m = cert["per_cell_stats"]["G"], cert["prospective_repricing_preview"]
    h = m["caps"]["H"]
    states = {"H": dict(total_spent_exact="0.15", caps_exact=h, events=[dict(stage="canary")])}
    canaries = {"H": dict(synthetic=False, train_admit_gpu_h_exact=h["train"],
                          train_audit_admit_gpu_h_exact=h["train_audit"])}
    floor = proto.compute_c2d_train_floor_gpu_h("G", c2d_actor_tokens=stats["train_actor_tokens"],
                                               c2c_actor_tokens=stats["c2c_actor_tokens"])
    required = (Decimal(h["train"]) + Decimal(h["train_audit"]) + Decimal(m["caps"]["G"]["canary"]) + floor) * 1800
    monkeypatch.setattr(runner, "_remaining_wall_seconds", lambda _: required)
    runner._admit_suffix(states, canaries, m, g_stats=stats)
    monkeypatch.setattr(runner, "_remaining_wall_seconds", lambda _: required - 1)
    with pytest.raises(ValueError, match="usable"):
        runner._admit_suffix(states, canaries, m, g_stats=stats)


@pytest.mark.parametrize("cap,mode", [("10.50", "normal"), ("12.75", "cancel"), ("14.00", "retry"),
                                      ("10.50", "outage")])
def test_controller_120_10_70(tmp_path, cap, mode):
    start = Decimal(100)
    gross = Decimal(cap) * 1800
    trigger = gross - 130
    timing = launcher._timing(cap)
    assert Decimal(timing["external_stop_trigger_seconds"]) == timing["stop_after_seconds"] == trigger
    clock = [start + trigger - 2]
    shows, cancels, releases = [], [], []

    def show(job):
        shows.append(job)
        if mode == "outage" or (mode == "retry" and len(shows) == 1):
            raise OSError("show temporarily unavailable")
        terminal = mode == "normal" or len(cancels) >= (2 if mode == "retry" else 1)
        return dict(id=job, status="done" if terminal else "running")

    def cancel(job):
        cancels.append(clock[0])
        if mode == "retry" and len(cancels) == 1:
            raise RuntimeError("cancel temporarily unavailable")

    def advance(seconds):
        clock[0] += Decimal(str(seconds))

    path = tmp_path / "evidence.json"
    kwargs = dict(job_id="t980000", evidence_path=path, common_exclusive_start_epoch=start, gross_cap_seconds=gross,
                  clock_fn=lambda: clock[0], sleep_fn=advance, show_task_fn=show, cancel_task_fn=cancel,
                  is_pid_alive=lambda _: False, gpu_process_probe=lambda: [], release_node_fn=releases.append,
                  is_allocation_active=lambda _: not releases, _synthetic_interval=(start, clock[0]))
    for change in (dict(external_stop_trigger_seconds=trigger + 1), dict(cancel_timeout_seconds=69),
                   dict(cancel_timeout_seconds=71)):
        with pytest.raises(ValueError, match="120/10/70"):
            launcher.supervise_c2d_scheduler_allocation(**kwargs, **change)
    if mode == "outage":
        with pytest.raises(TimeoutError):
            launcher.supervise_c2d_scheduler_allocation(**kwargs)
        assert cancels and not path.exists() and not releases
        return
    result = launcher.supervise_c2d_scheduler_allocation(**kwargs)
    assert Decimal(result["external_stop_trigger_seconds"]) == trigger
    assert result["external_stop_triggered"] is (mode != "normal") and releases == [kwargs["job_id"]]
    assert len(cancels) == {"normal": 0, "cancel": 1, "retry": 2}[mode]
    if cancels:
        assert cancels[0] == start + trigger
    assert _load(path)["gpu_idle_verified"] and result["evidence"]["idle_gpu_indices"] == [0, 1]


def _settle(m, outer):
    start = Decimal(m["common_exclusive_start_epoch"])
    end = Decimal(outer["alloc_end_epoch"])
    releases = []
    result = launcher.finalize_c2d_scheduler_allocation(
        m["out_dir"], job_id=m["job_id"], lease_path=m["lease_path"], lease_id=outer["lease_id"],
        is_pid_alive=lambda _: False, is_allocation_active=lambda _: not releases,
        gpu_process_probe=lambda: [], release_node_fn=releases.append,
        allocation_wall_seconds=end-start, _clock_fn=lambda: end + 17)
    assert releases == [m["job_id"]]
    assert result["exclusive_reservation_gpu_h_exact"] == str(proto._ceil9((end + 17 - start) / 1800))
    assert result["start_clock_gap_seconds"] == "0" and result["gpu_idle_verified"] is True
    assert result["idle_gpu_indices"] == [0, 1] and _load(Path(m["lease_path"]))["status"] == "released"
    return result


def test_foreign_process_quarantine_and_interrupted_release(tmp_path, datasets):
    m, path, pin = _launch_files(tmp_path, datasets)
    out = Path(m["out_dir"])
    partial = runner._artifact(out, "H", "canary_receipt")

    def foreign(indices, allowed):
        assert indices == [0, 1] and len(allowed) >= 2
        _write(partial, {"partial": True})
        return [12345]

    assert launcher.run_c2d_campaign(path, pin, synthetic=True, foreign_process_probe=foreign) == 1
    outer = launcher.verify_c2d_outer_receipt(out)
    assert outer["trigger"] == "foreign_process" and not outer["unreaped_pids"]
    assert outer["quarantined_artifacts"] and not partial.exists()
    lease = Path(m["lease_path"])
    assert _load(lease)["status"] == "active" and _load(lease)["worker_failed"]
    with pytest.raises(ValueError):
        launcher.finalize_c2d_post_release_reconciliation(out, is_pid_alive=lambda _: False)
    final = _settle(m, outer)
    assert not final[_PAIR] and launcher.verify_c2d_outer_receipt(out, require_post_release=True) == outer


def test_signal_escalates_and_reaps_both_workers(tmp_path, datasets, monkeypatch):
    m, path, pin = _launch_files(tmp_path, datasets)

    def ignoring_worker(argv, **kwargs):
        code = ("import signal, sys\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "print('ready', flush=True)\n"
                "sys.stdin.read()\n")
        worker = subprocess.Popen([argv[0], "-c", code], **kwargs)
        assert worker.stdout.readline() == b"ready\n"
        return worker

    def interrupt(self, beats):
        self.on_signal(signal.SIGTERM, None)
        self.check_time()

    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(Popen=ignoring_worker, PIPE=subprocess.PIPE))
    monkeypatch.setattr(launcher._Campaign, "watch", interrupt)
    assert launcher.run_c2d_campaign(path, pin, synthetic=True) == 1
    outer = launcher.verify_c2d_outer_receipt(m["out_dir"])
    assert outer["status"] == "interrupted" and outer["trigger"] == "SIGTERM"
    assert outer["forced_sigkill_pids"] == outer["worker_pids"] and not outer["unreaped_pids"]
    assert outer["worker_returncodes"] == [-signal.SIGKILL] * 2


def test_interrupted_lease_needs_terminated_pids_idle_and_job_proof(tmp_path):
    lease = tmp_path / "interrupted.json"
    owner = proto.JobLifetimeReservationSupervisor(lease)
    uid = owner.acquire("t910000", 81, [82, 83])["lease_id"]
    owner.on_client_disconnect(uid)
    owner.record_worker_failure(uid, 83, "interrupted")
    path = tmp_path / "controller.json"
    proof = dict(scheduler_kind="scheduleurm", job_id="t910000", released=True, gpu_idle_verified=True,
                 idle_gpu_indices=[0, 1], reservation_start_epoch="10", task_start_epoch="11", task_end_epoch="15",
                 task_wall_seconds="4", authoritative_released_at_epoch="17", exclusive_reservation_seconds="7")
    opts = dict(release_evidence_path=path, common_exclusive_start_epoch="10", is_pid_alive=lambda _: False)
    for change in (dict(job_id="t2"), dict(scheduler_kind="other"), dict(released=False), dict(gpu_idle_verified=False),
                   dict(idle_gpu_indices=[0]), dict(reservation_start_epoch="9", exclusive_reservation_seconds="8")):
        evidence = proof | change
        _write(path, dict(evidence, evidence_sha256=proto._digest(evidence)))
        with pytest.raises(ValueError):
            launcher.release_c2d_lease(lease, uid, **opts)
    _write(path, dict(proof, evidence_sha256=proto._digest(proof)))
    for change in (dict(is_pid_alive=lambda pid: pid == 81), dict(is_pid_alive=lambda pid: pid == 83),
                   dict(is_allocation_active=lambda _: None)):
        with pytest.raises(ValueError):
            launcher.release_c2d_lease(lease, uid, **(opts | change))
    assert owner.recover_after_restart()["status"] == "active"
    assert launcher.release_c2d_lease(lease, uid, **opts)["status"] == "released"


def _canary_fields(cell):
    return dict(_frozen["_admission_fields"](cell, .1, .1), inference_config=proto.C2D_INFERENCE_CONFIG,
                canary_replay_policy_version=proto.C2D_INFERENCE_POLICY_VERSION, repricing_passed=True,
                train_floor_gpu_h="0", unsafe_expired_write_attempts=0)


@pytest.mark.parametrize("fault", [dict(repricing_passed=False), dict(canary_replay_mismatch_count=1),
                                   dict(unsafe_expired_write_attempts=1)], ids=["repricing", "replay", "safety"])
def test_independent_canary_veto(fault):
    # The live runner folds replay and safety into repricing_passed. Isolate each input at the launcher gate.
    receipt = dict(_canary_fields("G"), cell="G", synthetic=True)
    launcher._canary_costs(receipt, _CAPS["G"])
    with pytest.raises(ValueError, match="repricing, replay or safety veto"):
        launcher._canary_costs(receipt | fault, _CAPS["G"])


def _simulate_stage(campaign, fault):
    """Use the real stage writer and ledger, replacing optimizer and decode work only."""
    m, out = campaign.manifest, campaign.out
    cell, stage = campaign.active["cell"], campaign.active["stage"]
    ledger = campaign.ledger(cell)
    binding = dict(source_adapter_sha256=proto.C2D_CELL_CONFIG[cell]["source_adapter_sha256"],
                   source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                   hardware_profile=c2c_proto._hardware_profile(None, 2, True), world_size=2,
                   cpu_certificate_sha256=m["cpu_certificate_sha256"], implementation_files_sha256=m["implementation_files_sha256"],
                   inference_config=m["inference_config"])
    with ledger.stage(stage, registry=campaign.registry, **binding) as ticket:
        updates, rows = runner._COUNTS[stage]
        report = dict(binding, protocol=m["protocol"], cell=cell, stage=stage, synthetic=True, ledger_id=ticket["ledger_id"],
                      launch_manifest_sha256=campaign.body["manifest_sha256"], lease_id=campaign.lease["lease_id"],
                      completed_updates=updates, rows_seen=rows, adapter_sha256=("a" if cell == "H" else "c") * 64,
                      schedule=proto.ROUTE_C_C2D_SCHEDULE, c2d_schedule_order_sha256="b" * 64, overflow_skips=0,
                      nvml_peak_bytes=0, nvml_peak_gb=0., no_asymmetric_checkpoint_selection=True,
                      pre_reservation_validation_seconds=0., **proto.C2D_PROVENANCE)
        if stage == "canary":
            report.update(_canary_fields(cell))
            if cell == "G" and fault in ("repricing", "replay", "safety"):
                report.update(repricing_passed=False)
                if fault == "replay":
                    report.update(canary_replay_mismatch_count=1, canary_replay_passed=False)
                if fault == "safety":
                    report.update(unsafe_expired_write_attempts=1, canary_replay_passed=False)
        elif stage == "train":
            destination = runner._checkpoint(out, cell)
            destination.mkdir(parents=True)
            report.update(total_supervised_actor_tokens=19200)
            report.update(stamp_sha256=proto._digest(report),
                          sidecar_file_sha256=_write(destination / "xpsr96_adapter.json", report),
                          checkpoint_file_sha256=_write(destination / "adapter.pt", {"cell": cell}))
        else:
            scores = _qualification["_boundary"]()
            if fault == "integrity" and cell == "H":
                scores["unsafe_expired_write_attempts"] = 1
            if fault == "screen_" + cell:
                scores["regression_controls"]["R"]["hits"] = 91
            screen = proto.evaluate_c2d_hidden_train_audit(scores)
            report.update(terminal_pair=campaign.body["terminal_pair"], scores=scores, screen=screen,
                          reporting=scores["reporting"], quarantined=not screen["integrity_passed"])
            preds = runner._artifact(out, cell, runner._stage_name(report) + "_predictions")
            report["predictions_sha256"] = _write(preds, {"predictions": []})
        runner._publish(out, report, ledger, ticket)


@pytest.mark.parametrize("fault,count", [("delayed_reservation", 1), ("repricing", 2), ("replay", 2),
                                         ("safety", 2), ("terminal", 4),
                                         ("wall_train", 2), ("wall_train_audit", 4), ("integrity", 5),
                                         ("screen_H", 6), ("screen_G", 6)])
def test_joint_veto_terminal_barrier_and_pair_release(tmp_path, datasets, monkeypatch, fault, count):
    m, path, pin = _launch_files(tmp_path, datasets)
    if fault == "delayed_reservation":
        # 1,300 s covers G canary (900 s) or H's stressed suffix (536.4 s), but not both.
        m["common_exclusive_start_epoch"] = str(c2c._epoch() - m["stop_after_seconds"] + 1300)
        pin = _pin(path, m)
    calls, pair_calls = [], []
    broadcast = launcher._Campaign.broadcast
    admit = launcher._Campaign.admit

    def dispatch(self, **command):
        if command["command"] != "RUN_STAGE":
            return broadcast(self, **command)
        calls.append((command["cell"], command["stage"]))

    def check(self, cell, stage):
        if fault == "terminal" and stage == "train_audit":
            (runner._checkpoint(self.out, "G") / "adapter.pt").write_bytes(b"changed")
        if fault == "wall_" + stage:
            monkeypatch.setattr(runner, "_remaining_wall_seconds", lambda _: Decimal(1))
        return admit(self, cell, stage)

    monkeypatch.setattr(launcher._Campaign, "broadcast", dispatch)
    monkeypatch.setattr(launcher._Campaign, "watch", lambda self, beats: _simulate_stage(self, fault))
    monkeypatch.setattr(launcher._Campaign, "admit", check)
    if count < 6:
        monkeypatch.setattr(runner, "evaluate_c2d_pair", lambda *a: pair_calls.append(a))
    rc = launcher.run_c2d_campaign(path, pin, synthetic=True)
    outer = launcher.verify_c2d_outer_receipt(m["out_dir"])
    assert calls == list(launcher.C2D_STAGE_SEQUENCE[:count]), outer.get("error")
    assert not outer[_PAIR] and not outer["unreaped_pids"]
    if count == 6:
        assert rc == 0 and outer["pair_evaluation"]["pair_integrity_passed"]
        assert not _settle(m, outer)[_PAIR]
    else:
        assert rc == 1 and not pair_calls
        if fault == "delayed_reservation":
            assert outer["status"] == "admission_failed" and len(outer["stages"]) == 1
            assert outer["stages"][0]["published_success"] and calls == [("H", "canary")]
        elif fault == "terminal" or fault.startswith("wall_"):
            assert outer["status"] == "admission_failed"
        else:
            assert outer["no_successful_publication_for_aborted_stage"] and outer["quarantined_artifacts"]
        if fault == "integrity":
            assert outer["status"] == "integrity_failed"
            assert len(outer["quarantined_artifacts"]) == 2
            assert not any(p.exists() for p in launcher._outputs(Path(m["out_dir"]), "H", "train_audit"))


def test_two_rank_gloo_full_campaign(tmp_path, datasets, archives, monkeypatch):
    m = _inputs(tmp_path, datasets, archives, caps=_CAPS, gross_exclusive_cap_gpu_h_exact="10.50")
    path = tmp_path / "launch.json"
    out = Path(m["out_dir"])
    forbidden = tmp_path / "legacy.hb"
    monkeypatch.setenv("C2C_HEARTBEAT_PATH", str(forbidden))
    rc = launcher.run_c2d_campaign(path, _pin(path, m), synthetic=True, heartbeat_timeout_seconds=300)
    outer = launcher.verify_c2d_outer_receipt(out)
    assert rc == 0 and outer["status"] == "completed", outer
    assert not forbidden.exists() and outer["worker_returncodes"] == [0, 0]
    assert [(s["cell"], s["stage"]) for s in outer["stages"]] == list(launcher.C2D_STAGE_SEQUENCE)
    assert len({s["master_port"] for s in outer["stages"]}) == 6
    for s in outer["stages"]:
        assert s["published_success"] and s["worker_pids"] == outer["worker_pids"]
        assert {r["returncode"] for r in s["rank_results"].values()} == {0}
        directory = out / "heartbeats" / f"{s['cell']}_{s['stage']}"
        assert {p.name for p in directory.iterdir()} == {"rank_0.hb", "rank_1.hb"}
    for cell in proto.C2D_CELLS:
        ledger = proto.C2dGpuHourLedger(runner._artifact(out, cell, "gpu_hours"), cell=cell,
                                        synthetic=True, stage_caps=m["caps"][cell])
        state = ledger.verify_no_overruns(require_canary=True)
        assert state["total_gpu_h_actual"] == 0 and proto.verify_c2d_receipt(state, ledger.key_path)
        for event in state["events"]:
            receipt = runner._receipt(out, ledger, state, event)
            assert receipt["launch_manifest_sha256"] == outer["manifest_sha256"]
            assert receipt["lease_id"] == outer["lease_id"] and proto.verify_c2d_receipt(receipt, ledger.key_path)
            if event["stage"] == "canary":
                assert receipt["canary_replay_rows_compared"] == 96 and proto._passed_canary_checks(receipt)
            else:
                assert receipt["completed_updates"] == 600
    final = _settle(m, outer)
    assert launcher.verify_c2d_outer_receipt(out, require_post_release=True) == outer
    assert proto.verify_c2d_receipt(final, out / launcher.C2D_OUTER_KEY)
    assert outer[_PAIR] and final[_PAIR] and runner.evaluate_c2d_pair(out, synthetic=True)[_PAIR]
    assert not any(r["gpu_execution_authorized"] for r in (m, outer, final))
    _write(out / launcher.C2D_POST_RELEASE_RECEIPT, dict(final, start_clock_gap_seconds="1"))
    with pytest.raises(ValueError, match="reconciliation"):
        launcher.verify_c2d_outer_receipt(out)

