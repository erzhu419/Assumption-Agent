"""CPU contracts for the external C2c allocation owner and rank watchdog."""

import ast
from contextlib import nullcontext
from copy import deepcopy
from decimal import Decimal, ROUND_DOWN
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
from threading import Event, current_thread
import time
from types import SimpleNamespace

import pytest

from hegel_o2o.cross_domain_revision import (
    route_c_c2c_launcher as launch, route_c_c2c_protocol as proto, route_c_c2c_runner as runner,
)

DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
CERT = proto.ROUTE_C_C2C_CPU_CERTIFICATE_NAME
R3_CERT = "xpsr96_route_c_c2c_r3_cpu_certificate.json"
R4_CERT = "xpsr96_route_c_c2c_r4_cpu_certificate.json"
R5 = "option_r5_opt_b12_symm"
NANO = Decimal("0.000000001")
CELLS = ("H", "G")
STAGES = ("canary", "train", "train_audit")
TIMING = dict(poll_interval_seconds=.02, shutdown_margin_seconds=.2, kill_timeout_seconds=.4,
              peer_completion_skew_seconds=.3, peer_exit_grace_seconds=.1)


def _write(path, data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _pin(path, manifest):
    pin = path.with_suffix(".sha256")
    pin.write_text(_write(path, manifest) + "\n")
    return pin


def _inputs(root, *, synthetic=True, job_id="job-37", **kwargs):
    datasets = root / "datasets"
    datasets.mkdir(parents=True)
    if synthetic:
        # Only the runner's input header and deterministic timing denominators
        # are needed by the tiny in-memory TRAIN fixture below.
        stats = {prefix + name: count for prefix, count in (("canary_", 256), ("", 16896))
                 for name in ("train_prompt_tokens", "train_actor_tokens", "audit_actor_tokens",
                              "audit_prompt_tokens", "audit_turns")}
        _write(datasets / CERT, dict(protocol=proto.ROUTE_C_C2C_PROTOCOL, passed=True, synthetic=True,
                                     schedule=proto.ROUTE_C_C2C_SCHEDULE, c2c_schedule_order_sha256="c" * 64,
                                     cells={c: {} for c in CELLS}, per_cell_stats={c: stats for c in CELLS},
                                     implementation_files_sha256=proto.current_c2c_implementation_files_sha256(),
                                     **proto.C2C_PROVENANCE))
    else:
        source_cert = DOCS / {"option_r4_opt": R4_CERT, R5: CERT}.get(kwargs.get("amendment"), R3_CERT)
        (datasets / CERT).write_bytes(source_cert.read_bytes())
        (root / "model").mkdir()
        (root / "parent.json").write_text("{}")
        kwargs.update(model=root / "model", parent_ledger=root / "parent.json",
                      source_adapters={c: root / c for c in CELLS})
    manifest = launch.build_c2c_launch_manifest(out_dir=root / "out", datasets_dir=datasets,
                                                job_id=job_id, lease_path=root / "allocation.json",
                                                synthetic=synthetic, **kwargs)
    path = root / "launch.json"
    return manifest, path, _pin(path, manifest)


def _outer(manifest):
    out = Path(manifest["out_dir"])
    receipt = launch.verify_outer_receipt(out)
    assert receipt["sealed"] is True and Decimal(receipt["continuous_allocation_seconds"]) > 0
    assert (out / launch.OUTER_KEY).stat().st_mode & 0o777 == 0o600
    assert proto.verify_c2c_receipt(receipt, out / launch.OUTER_KEY)
    assert not proto.verify_c2c_receipt(dict(receipt, sealed=False), out / launch.OUTER_KEY)
    assert receipt["carry_in_gpu_h"] == "54.222579194"
    assert Decimal(receipt["reconciled_gpu_h"]) == max(
        Decimal(receipt[field]) for field in ("continuous_allocation_gpu_h",
                                              "non_overlapping_stage_plus_validation_gpu_h", "inner_ledger_sum_gpu_h"))
    prior = Decimal(manifest.get("archived_prior_debit_gpu_h", "0"))
    assert Decimal(receipt["archived_prior_debit_gpu_h"]) == prior
    assert Decimal(receipt["effective_carry_in_gpu_h"]) == Decimal("54.222579194") + prior
    assert Decimal(receipt["combined_c2c_gross_gpu_h"]) == prior + Decimal(receipt["reconciled_gpu_h"])
    assert Decimal(receipt["reconciled_cumulative_gpu_h"]) == (
        Decimal("54.222579194") + prior + Decimal(receipt["reconciled_gpu_h"]))
    return receipt


def test_launcher_imports_datetime_once():
    module = ast.parse(Path(launch.__file__).read_text())
    assert sum(item.name == "datetime" for node in module.body
               if isinstance(node, ast.ImportFrom) and node.module == "datetime" for item in node.names) == 1


def test_certified_29_file_closure_and_r3_certificate_unchanged():
    assert not os.path.lexists(runner._LAUNCH_PIN)
    r3_raw = (DOCS / R3_CERT).read_bytes()
    assert sha256(r3_raw).hexdigest() == launch.PUBLISHED_C2C_R3_CERTIFICATE_SHA256 == (
        "a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29")
    r4_raw = (DOCS / R4_CERT).read_bytes()
    assert sha256(r4_raw).hexdigest() == launch.PUBLISHED_C2C_R4_CERTIFICATE_SHA256 == (
        "eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8")
    r5_raw = (DOCS / CERT).read_bytes()
    assert sha256(r5_raw).hexdigest() == launch.PUBLISHED_C2C_R5_CERTIFICATE_SHA256 == (
        "4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244")
    assert len({launch.PUBLISHED_C2C_R3_CERTIFICATE_SHA256, launch.PUBLISHED_C2C_R4_CERTIFICATE_SHA256,
                launch.PUBLISHED_C2C_R5_CERTIFICATE_SHA256}) == 3
    r3_cert, r4_cert, r5_cert = json.loads(r3_raw), json.loads(r4_raw), json.loads(r5_raw)
    files = proto.current_c2c_implementation_files_sha256()
    previous = r3_cert["implementation_files_sha256"]
    assert len(files) == 29 and files.keys() == previous.keys()
    assert {name for name in files if files[name] != previous[name]} == {
        "route_c_c2c_protocol.py", "route_c_c2c_runner.py"}
    assert r4_cert["passed"] is True and r4_cert["synthetic"] is False
    assert r4_cert["gpu_execution_authorized"] is False
    assert {k for k in files if r4_cert["implementation_files_sha256"][k] != files[k]} == {
        "route_c_c2c_protocol.py", "route_c_c2c_runner.py"}
    assert r5_cert["passed"] is True and r5_cert["synthetic"] is False and r5_cert["gpu_execution_authorized"] is False
    assert r5_cert["implementation_files_sha256"] == files
    assert r4_cert["cells"] == r5_cert["cells"] == r3_cert["cells"]
    assert r4_cert["per_cell_stats"] == r5_cert["per_cell_stats"] == r3_cert["per_cell_stats"]
    assert r4_cert["budget_repricing"] == r5_cert["budget_repricing"] == r3_cert["budget_repricing"]
    assert sha256((DOCS / "XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md").read_bytes()).hexdigest() == (
        "03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388")
    assert sha256((DOCS / "XPSR96_ROUTE_C_C2C_R4_OPT_CPU_CERTIFICATION_REPORT.md").read_bytes()).hexdigest() == (
        "eaf4259b6f960e363a62dd0a7d605e2f520373ad3e0dfbfabeb4793c57fc6a6f")
    caps = launch.AUTHORIZED_STAGE_CAPS_EXACT
    assert caps == {c: {k: str(v) for k, v in row.items()}
                    for c, row in r3_cert["budget_repricing"]["caps"].items()}
    total = sum(Decimal(caps[c][s]) for c in CELLS for s in STAGES)
    assert total == Decimal("12.377616015")
    assert (launch.AUTHORIZED_GROSS_HARD_CAP_GPU_H - total) * 1800 == Decimal("40.291173")
    assert launch.AUTHORIZED_CUMULATIVE_CEILING_GPU_H == Decimal("66.6500")
    assert launch.RATIFIED_CARRY_IN_GPU_H == Decimal("54.222579194")


def _use_historical_closure(monkeypatch, certificate=R3_CERT):
    """Exercise historical production validation with the corresponding implementation."""
    files = _load(DOCS / certificate)["implementation_files_sha256"]
    for module in (proto, runner):
        monkeypatch.setattr(module, "current_c2c_implementation_files_sha256", lambda: files.copy())
    monkeypatch.setattr(runner, "_PUBLISHED_C2C_CERTIFICATE", DOCS / certificate)


def _archived_run1(root, monkeypatch):
    """Exercise real outer signing and lease release without starting workers."""
    m, path, pin = _inputs(root, job_id="t246043")
    out, lease = Path(m["out_dir"]), Path(m["lease_path"])

    def stop(campaign):
        reservation = proto.JobLifetimeReservationSupervisor(lease).acquire(m["job_id"], os.getpid(), [41, 42])
        campaign.body.update(status="stage_failed", lease_id=reservation["lease_id"], worker_pids=[41, 42])

    with monkeypatch.context() as patch:
        patch.setattr(launch._Campaign, "execute", stop)
        assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    final = launch.finalize_post_release_reconciliation(
        out, lease_path=lease, lease_id=_outer(m)["lease_id"], is_pid_alive=lambda _: False,
        is_allocation_active=lambda _: False, allocation_wall_seconds="227.7376271")
    assert final["final_reconciled_gpu_h"] == "0.126520904" and final["scheduler_kind"] == "scheduleurm"
    assert _load(lease)["status"] == "released"
    return dict(amendment="option_a", prior_out_dir=out, prior_lease_path=lease)


def _archived_run1_and_run2(root, monkeypatch):
    options = _archived_run1(root / "run1", monkeypatch)
    out1, lease1 = options["prior_out_dir"], options["prior_lease_path"]
    m, path, pin = _inputs(root / "run2", job_id="t246081", **options)
    out2, lease2 = Path(m["out_dir"]), Path(m["lease_path"])
    receipt, report = launch._stage_outputs(out2, "H", "canary")
    key = out2 / proto.c2c_filename("H", "receipt_key.hex")

    def veto(campaign):
        lease = proto.JobLifetimeReservationSupervisor(lease2).acquire(m["job_id"], os.getpid(), [43, 44])
        campaign.body.update(status="canary_preflight_failed", lease_id=lease["lease_id"], worker_pids=[43, 44])
        campaign.active = dict(cell="H", stage="canary", status="failed", published_success=False,
                               start_mono="0", end_mono="222.063400858")
        campaign.body["stages"].append(campaign.active)
        proto._create_receipt_key(key)
        body = dict(protocol=m["protocol"], synthetic=True, cell="H", stage="canary", repricing_passed=False,
                    lease_id=lease["lease_id"], launch_manifest_sha256=campaign.body["manifest_sha256"],
                    overflow_skips=0, canary_audit_integrity_errors=0, **proto.C2C_PROVENANCE)
        digest = _write(receipt, proto.sign_c2c_receipt(body, key))
        _write(report, dict(body, receipt_file_sha256=digest, wall_seconds=222.063400858))
        campaign.quarantine()

    with monkeypatch.context() as patch:
        patch.setattr(launch._Campaign, "execute", veto)
        assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    outer = _outer(m)
    assert not receipt.exists() and not report.exists() and len(outer["quarantined_artifacts"]) == 2
    assert (out1 / launch.AMENDMENT_MARKER).is_file()
    final = launch.finalize_post_release_reconciliation(
        out2, lease_path=lease2, lease_id=outer["lease_id"], is_pid_alive=lambda _: False,
        is_allocation_active=lambda _: False, allocation_wall_seconds=Decimal("0.127348746") * 1800)
    assert final["final_reconciled_gpu_h"] == "0.127348746" and final["final_cumulative_gpu_h"] == "54.476448844"
    return out1, lease1, out2, lease2


def _b2_inputs(root, monkeypatch, **kwargs):
    # The synthetic jobs have their own IDs, independent of the scheduler running pytest.
    for name in ("SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID"):
        monkeypatch.delenv(name, raising=False)
    out1, lease1, out2, lease2 = _archived_run1_and_run2(root, monkeypatch)
    options = dict(amendment="option_b2", prior_out_dir=out1, prior_lease_path=lease1,
                   prior_run2_out_dir=out2, prior_run2_lease_path=lease2,
                   shutdown_margin_seconds=TIMING["shutdown_margin_seconds"],
                   kill_timeout_seconds=TIMING["kill_timeout_seconds"])
    return _inputs(root, **(options | kwargs))


def _b2_launch(path, pin, m, **kwargs):
    options = dict(TIMING, synthetic=True, out_dir=m["out_dir"], expected_job_id=m["job_id"],
                   amendment="option_b2", consumption_marker_path=m["consumption_marker_path"])
    return launch.run_c2c_campaign(path, pin, **(options | kwargs))


@pytest.mark.parametrize("fault", ["malformed", "pin", "epoch", "expired", "missing_archive", "after_preflight"])
def test_option_b2_consumes_before_header_and_blocks_fresh_retry(tmp_path, monkeypatch, fault):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    marker = tmp_path / "run2" / launch.OPTION_B2_CONSUMPTION_MARKER_NAME
    out = Path(m["out_dir"])
    kwargs = {}
    if fault == "malformed":
        path.write_bytes(b"{")
    elif fault == "pin":
        pin.write_text("0" * 64)
    elif fault == "epoch":
        kwargs["allocation_start_epoch"] = "-1"
    elif fault == "expired":
        kwargs["allocation_start_epoch"] = str(launch._epoch() - Decimal("23664"))
    elif fault == "missing_archive":
        (Path(m["archived_prior_attempts"][1]["prior_out_dir"]) / launch.POST_RELEASE_RECEIPT).unlink()

    headers, calls = [], []
    read_header = launch._Campaign.read_header

    def observe(campaign, *args):
        headers.append(_load(campaign.out / launch._RUNNING))
        return read_header(campaign, *args)

    def stop(campaign):
        calls.append(campaign.out)
        raise RuntimeError("after preflight")

    monkeypatch.setattr(launch._Campaign, "read_header", observe)
    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert _b2_launch(path, pin, m, **kwargs) == 1
    outer = _outer(m)
    assert outer["status"] == ("gross_cap_exceeded" if fault == "expired" else "preflight_failed")
    assert outer["lease_id"] is None and not outer["worker_pids"] and not outer["stages"]
    assert calls == ([out] if fault == "after_preflight" else [])
    consumed = marker.read_bytes()
    running, = headers
    assert proto.verify_c2c_receipt(running, out / launch.OUTER_KEY)
    for record in (running, outer):
        assert record["consumption_marker_path"] == str(marker)
        assert record["consumption_marker_sha256"] == sha256(consumed).hexdigest()
        assert all(record[k] == m[k] for k in (
            "amendment_id", "job_id", "archived_prior_debit_gpu_h", "effective_carry_in_gpu_h",
            "gross_hard_cap_gpu_h", "combined_gross_hard_cap_gpu_h", "cumulative_ceiling_gpu_h"))
    assert json.loads(consumed) == dict(
        protocol=m["protocol"], amendment_id=m["amendment_id"], out_dir=str(out), manifest_path=str(path),
        pin_path=str(pin), job_id=m["job_id"], owner_pid=os.getpid(), alloc_start_utc=outer["alloc_start_utc"],
        alloc_start_epoch=outer["alloc_start_epoch"], archived_prior_debit_gpu_h="0.253869650",
        gross_hard_cap_gpu_h="13.146130350", combined_gross_hard_cap_gpu_h="13.400000000",
        cumulative_ceiling_gpu_h="67.650000000")

    retry = dict(m, out_dir=str(tmp_path / "other"), registry_dir=str(tmp_path / "other_registry"),
                 lease_path=str(tmp_path / "other.json"), job_id="other", campaign_id="fresh")
    assert _b2_launch(path, _pin(path, retry), retry) == 1
    rejected = _outer(retry)
    assert rejected["status"] == "preflight_failed" and marker.name in rejected["error"]
    assert marker.read_bytes() == consumed and len(headers) == 1 and not Path(retry["registry_dir"]).exists()
    assert not rejected["worker_pids"] and rejected["lease_id"] is None


@pytest.mark.parametrize("fault", ["malformed_without_out", "unusable_out", "unusable_out_no_flags"])
def test_option_b2_consumes_before_fallible_entry(tmp_path, monkeypatch, fault):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    marker = Path(m["consumption_marker_path"])
    if fault == "malformed_without_out":
        path.write_bytes(b"{")
        out = None
    else:
        out = tmp_path / "unusable"
        out.touch()
    options = dict(amendment=None, consumption_marker_path=None) if fault == "unusable_out_no_flags" else {}
    assert _b2_launch(path, pin, m, out_dir=out, **options) == 1
    consumed = marker.read_bytes()
    assert json.loads(consumed)["job_id"] == m["job_id"]
    assert not Path(m["out_dir"]).exists()
    assert _b2_launch(path, _pin(path, m), m) == 1
    assert marker.name in _outer(m)["error"] and marker.read_bytes() == consumed


@pytest.mark.parametrize("fault", ["no_flags", "no_flags_bad_pin", "marker_only", "amendment_only", "other_marker",
                                    "inside", "old_archive", "job", "gross", "prior", "timing", "original"])
def test_option_b2_requires_matching_launch_declarations(tmp_path, monkeypatch, fault):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    marker = Path(m["consumption_marker_path"])
    out1 = Path(m["archived_prior_attempts"][0]["prior_out_dir"])
    options = {
        "no_flags": dict(amendment=None, consumption_marker_path=None),
        "no_flags_bad_pin": dict(amendment=None, consumption_marker_path=None),
        "marker_only": dict(amendment=None),
        "amendment_only": dict(consumption_marker_path=None),
        "other_marker": dict(consumption_marker_path=tmp_path / "other"),
        "inside": dict(consumption_marker_path=Path(m["out_dir"]) / marker.name),
        "old_archive": dict(consumption_marker_path=out1 / marker.name),
        "job": dict(expected_job_id="trusted-job"),
        "gross": dict(gross_hard_cap_gpu_h="13.146130351"),
        "prior": dict(archived_prior_debit_gpu_h="0.253869649"),
        "timing": dict(kill_timeout_seconds=5.),
        "original": {},
    }[fault]
    if fault == "original":
        m, path, pin = _inputs(tmp_path / "original")
        m["consumption_marker_path"] = str(marker)  # Only the caller declares B2.
    elif fault == "no_flags_bad_pin":
        pin.write_text("0" * 64)
    omitted = fault in ("no_flags", "no_flags_bad_pin", "marker_only")
    if omitted:
        options["allocation_start_epoch"] = launch._epoch() - 10
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    assert _b2_launch(path, pin, m, **options) == 1
    receipt = launch.verify_outer_receipt(m["out_dir"])
    assert receipt["status"] == "preflight_failed" and not calls and not receipt["worker_pids"]
    assert marker.is_file()
    if omitted:
        consumed = marker.read_bytes()
        assert "Option B2 requires" in receipt["error"]
        assert Decimal(receipt["continuous_allocation_seconds"]) >= 10
        assert receipt["consumption_marker_sha256"] == sha256(consumed).hexdigest()
        assert all(receipt[k] == m[k] for k in ("amendment_id", "archived_prior_debit_gpu_h", "effective_carry_in_gpu_h",
                                               "gross_hard_cap_gpu_h", "combined_gross_hard_cap_gpu_h",
                                               "cumulative_ceiling_gpu_h"))
        retry = dict(m, out_dir=str(tmp_path / "retry"), registry_dir=str(tmp_path / "retry_registry"))
        assert _b2_launch(path, _pin(path, retry), retry) == 1
        assert marker.name in _outer(retry)["error"] and marker.read_bytes() == consumed and not calls
    if fault == "job":
        assert receipt["job_id"] == "trusted-job"
    if fault in ("inside", "old_archive"):
        assert not options["consumption_marker_path"].exists()


@pytest.mark.parametrize("fault", ["mistyped", "omitted"])
def test_option_b2_bad_marker_blocks_corrected_same_pin_retry(tmp_path, monkeypatch, fault):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    marker = Path(m["consumption_marker_path"])
    supplied = tmp_path / "other" if fault == "mistyped" else None
    mistaken = tmp_path / "mistaken"
    start = launch._epoch() - 10
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    assert _b2_launch(path, pin, m, out_dir=mistaken, consumption_marker_path=supplied,
                      allocation_start_epoch=start) == 1
    outer = _outer(dict(m, out_dir=str(mistaken)))
    assert outer["status"] == "preflight_failed" and not outer["worker_pids"] and outer["lease_id"] is None
    expected = ("Missing or mismatched preflight Option B2 consumption marker" if fault == "mistyped"
                else "Option B2 requires an independent consumption marker and amendment")
    assert expected in outer["error"] and Decimal(outer["continuous_allocation_seconds"]) >= 10
    consumed = marker.read_bytes()
    assert json.loads(consumed)["out_dir"] == str(mistaken)
    assert outer["consumption_marker_sha256"] == sha256(consumed).hexdigest()
    assert all(outer[k] == m[k] for k in ("consumption_marker_path", "amendment_id", "job_id",
                                         "gross_hard_cap_gpu_h", "combined_gross_hard_cap_gpu_h",
                                         "cumulative_ceiling_gpu_h"))

    assert not Path(m["out_dir"]).exists()
    assert _b2_launch(path, pin, m, allocation_start_epoch=start) == 1
    rejected = _outer(m)
    assert rejected["status"] == "preflight_failed" and marker.name in rejected["error"]
    assert marker.read_bytes() == consumed and not calls


def test_option_b2_marker_bound_to_run2_across_independent_builds(tmp_path, monkeypatch):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    r1, r2 = m["archived_prior_attempts"]
    marker = Path(r2["prior_out_dir"]).parent / launch.OPTION_B2_CONSUMPTION_MARKER_NAME
    assert Path(m["consumption_marker_path"]) == marker
    pin.write_text("0" * 64)
    assert _b2_launch(path, pin, m) == 1
    consumed = marker.read_bytes()
    fresh = dict(synthetic=True, amendment="option_b2", job_id="fresh", datasets_dir=m["datasets_dir"],
                 out_dir=tmp_path / "fresh", registry_dir=tmp_path / "registry", lease_path=tmp_path / "fresh.json",
                 prior_out_dir=r1["prior_out_dir"], prior_lease_path=r1["prior_lease_path"],
                 prior_run2_out_dir=r2["prior_out_dir"], prior_run2_lease_path=r2["prior_lease_path"],
                 **m["timing_reserves"])
    other = tmp_path / marker.name
    with pytest.raises(ValueError, match="Non-canonical"):
        launch.build_c2c_launch_manifest(**fresh, consumption_marker=other)
    retry = launch.build_c2c_launch_manifest(**fresh)
    with pytest.raises(ValueError, match="Non-canonical"):
        launch.validate_c2c_launch_manifest(path, _pin(path, dict(retry, consumption_marker_path=str(other))),
                                            synthetic=True)
    assert _b2_launch(path, pin, retry, amendment=None, consumption_marker_path=None) == 1
    assert "Non-canonical" in _outer(retry)["error"] and not other.exists()
    retry["out_dir"] = str(tmp_path / "another")
    assert _b2_launch(path, _pin(path, retry), retry) == 1
    assert marker.name in _outer(retry)["error"] and marker.read_bytes() == consumed
    assert not other.exists() and not fresh["registry_dir"].exists()


def test_option_b2_unpinned_job_cannot_supply_synthetic_identity(tmp_path, monkeypatch):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch)
    _write(path, dict(m, job_id="t246081"))
    assert _b2_launch(path, pin, m, expected_job_id=None) == 1
    assert _outer(m)["job_id"] is None and _load(Path(m["consumption_marker_path"]))["job_id"] is None
    final = launch.finalize_post_release_reconciliation(
        m["out_dir"], job_id=m["job_id"], is_pid_alive=lambda _: False,
        is_allocation_active=lambda _: False, allocation_wall_seconds=1800)
    assert final["job_id"] == m["job_id"]


@pytest.mark.parametrize("fault", ["malformed", "bad_pin", "missing_epoch", "missing_job", "conflict", "no_flags_no_job"])
def test_option_b2_production_requires_scheduler_identity_and_start(tmp_path, monkeypatch, fault):
    m, path, pin = _inputs(tmp_path, synthetic=False, amendment="option_b2", job_id="t300003",
                           prior_out_dir=tmp_path / "r1", prior_lease_path=tmp_path / "r1.json",
                           prior_run2_out_dir=tmp_path / "r2", prior_run2_lease_path=tmp_path / "r2.json")
    marker = Path(m["consumption_marker_path"])
    for name in ("SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID"):
        monkeypatch.delenv(name, raising=False)
    args = ["launch", "--manifest", str(path), "--pin-path", str(pin), "--out-dir", m["out_dir"]]
    if fault != "no_flags_no_job":
        args += ["--amendment", "option_b2", "--consumption-marker", str(marker)]
    if fault != "missing_epoch":
        args += ["--allocation-start-epoch", str(launch._epoch() - 10)]
    if fault == "missing_epoch":
        args += ["--job-id", m["job_id"]]
    elif fault not in ("missing_job", "no_flags_no_job"):
        monkeypatch.setenv("SCHEDULEURM_TASK_ID", m["job_id"])
    if fault == "malformed":
        path.write_bytes(b"{")
    elif fault == "bad_pin":
        _write(path, dict(m, job_id="t246081"))
    elif fault == "conflict":
        args += ["--job-id", "t246081"]
    assert launch.main(args) == 1
    if fault in ("missing_job", "conflict", "no_flags_no_job"):
        assert not marker.exists() and not Path(m["out_dir"]).exists()
        return
    outer = _outer(m)
    assert outer["status"] == "preflight_failed" and not outer["worker_pids"]
    assert outer["job_id"] == _load(marker)["job_id"] == m["job_id"]
    if fault == "missing_epoch":
        assert "--allocation-start-epoch" in outer["error"]
    else:
        assert Decimal(outer["continuous_allocation_seconds"]) >= 10
        monkeypatch.setattr(launch, "_SCHEDULEURM", tmp_path / "absent-scheduler.py")
        with pytest.raises(ValueError, match="shorter than the observed allocation"):
            launch.finalize_post_release_reconciliation(
                m["out_dir"], is_pid_alive=lambda _: False,
                is_allocation_active=lambda _: False, allocation_wall_seconds=1)
        final = launch.finalize_post_release_reconciliation(
            m["out_dir"], job_id=m["job_id"], is_pid_alive=lambda _: False,
            is_allocation_active=lambda _: False, allocation_wall_seconds=1800)
        assert final["job_id"] == m["job_id"]


def test_option_b2_cli_build_and_charged_launch(tmp_path, monkeypatch):
    m, _, _ = _b2_inputs(tmp_path, monkeypatch)
    r1, r2 = m["archived_prior_attempts"]
    path = tmp_path / "cli.json"
    common = ["--manifest", str(path), "--out-dir", m["out_dir"], "--job-id", m["job_id"], "--synthetic",
              "--amendment", "option_b2", "--consumption-marker", m["consumption_marker_path"],
              "--shutdown-margin-seconds", ".2", "--kill-timeout-seconds", ".4"]
    build = ["build-manifest", *common, "--datasets-dir", m["datasets_dir"], "--lease-path", m["lease_path"],
             "--campaign-id", m["campaign_id"], "--gpu-indices", "0", "1", "--prior-out-dir", r1["prior_out_dir"],
             "--prior-lease-path", r1["prior_lease_path"], "--prior-run2-out-dir", r2["prior_out_dir"],
             "--prior-run2-lease-path", r2["prior_lease_path"]]
    with pytest.raises(ValueError):
        launch.main(build[:-2])
    assert launch.main(build) == 0 and _load(path) == m and not Path(m["consumption_marker_path"]).exists()

    def stop(campaign):
        raise RuntimeError("after CLI preflight")

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert launch.main(["launch", *common, "--pin-path", str(_pin(path, m)),
                        "--archived-prior-debit-gpu-h", "0.253869650", "--gross-hard-cap-gpu-h", "13.146130350"]) == 1
    outer = _outer(m)
    assert "after CLI preflight" in outer["error"] and Path(m["consumption_marker_path"]).is_file()
    assert outer["archived_prior_attempts"] == [r1, r2]


def test_option_b2_accounting_requires_explicit_amendment():
    args = dict(continuous_allocation_seconds=0, stages=[], world_size=2, inner_ledger_sum_gpu_h=0)
    a = launch.AMENDED_OPTION_A_AMENDMENT_ID
    for amendment, prior in ((None, "0"), (None, "0.126520904"), (a, "0.126520904"),
                             (None, "0.253869650"), (a, "0.253869650")):
        for gross, ceiling in (("13.146130350", "66.6500"), ("12", "67.650000000"),
                               ("13.146130350", "67.650000000")):
            with pytest.raises(ValueError):
                launch.reconcile_c2c_allocation(**args, amendment_id=amendment, archived_prior_debit_gpu_h=prior,
                                                gross_hard_cap_gpu_h=gross, cumulative_ceiling_gpu_h=ceiling)
    # A tighter active limit can be exceeded independently of the combined limit.
    balance = launch._balance(Decimal("13.1"), "0.253869650", "13", "67.650000000",
                              amendment_id=launch.AMENDED_OPTION_B2_AMENDMENT_ID)
    assert not balance["within_gross_cap"]
    assert balance["within_combined_gross_cap"] and balance["within_cumulative_ceiling"]


@pytest.mark.parametrize("active,cumulative,gross_ok,ceiling_ok", [
    ("13.146130350", "67.622579194", True, True),
    ("13.146130351", "67.622579195", False, True),
    ("13.173551156", "67.650000000", False, True),
    ("13.173551157", "67.650000001", False, False),
])
def test_option_b2_exact_boundaries_and_unleased_scheduler_overruns(tmp_path, monkeypatch, active, cumulative,
                                                                   gross_ok, ceiling_ok):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch, job_id="t300001")
    limits = {k: m[k] for k in ("amendment_id", "archived_prior_debit_gpu_h", "gross_hard_cap_gpu_h",
                                "cumulative_ceiling_gpu_h")}
    charge = launch.reconcile_c2c_allocation(continuous_allocation_seconds=0, stages=[], world_size=2,
                                              inner_ledger_sum_gpu_h=active, **limits)
    assert charge["reconciled_cumulative_gpu_h"] == Decimal(cumulative)
    path.write_bytes(b"{")
    assert _b2_launch(path, pin, m) == 1
    final = launch.finalize_post_release_reconciliation(
        m["out_dir"], is_pid_alive=lambda _: False, is_allocation_active=lambda _: False,
        allocation_wall_seconds=Decimal(active) * 1800)
    assert final["sealed"] and final["scheduler_kind"] == "scheduleurm" and final["lease_id"] is None
    assert final["final_reconciled_gpu_h"] == active and final["final_cumulative_gpu_h"] == cumulative
    assert all(final[k] == value for k, value in limits.items())
    for record in (charge, final):
        assert Decimal(record["combined_gross_hard_cap_gpu_h"]) == Decimal("13.400000000")
        assert Decimal(record["combined_c2c_gross_gpu_h"]) == Decimal(active) + Decimal("0.253869650")
        assert record["within_gross_cap"] is record["within_combined_gross_cap"] is gross_ok
        assert record["within_cumulative_ceiling"] is ceiling_ok


def test_option_b2_matched_two_rank_gloo_campaign(tmp_path, monkeypatch):
    m, path, pin = _b2_inputs(tmp_path, monkeypatch, job_id="t300002",
                              shutdown_margin_seconds=30., kill_timeout_seconds=5.)
    _inject_worker_fixture(monkeypatch, "paired")
    result = launch.run_c2c_campaign(
        path, pin, synthetic=True, out_dir=m["out_dir"], amendment="option_b2", poll_interval_seconds=.02,
        consumption_marker_path=m["consumption_marker_path"])
    outer = _outer(m)
    assert result == outer["returncode"] == 0 and outer["status"] == "completed"
    assert Decimal(outer["gross_deadline_seconds"]) == Decimal("23628.034630")
    assert outer["archived_prior_attempts"] == m["archived_prior_attempts"]
    assert outer["worker_returncodes"] == [0, 0] and len(set(outer["worker_pids"])) == 2
    assert [(s["cell"], s["stage"]) for s in outer["stages"]] == list(launch.AUTHORIZED_STAGE_SEQUENCE)
    assert all(s["status"] == "completed" and set(s["rank_results"]) == {"0", "1"} for s in outer["stages"])
    marker, out = Path(m["consumption_marker_path"]), Path(m["out_dir"])
    assert outer["consumption_marker_sha256"] == sha256(marker.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Missing post-release"):
        launch.verify_completed_c2c_campaign(out, synthetic=True)
    final = launch.finalize_post_release_reconciliation(
        out, lease_path=m["lease_path"], lease_id=outer["lease_id"], scheduler_kind="scheduleurm",
        is_pid_alive=lambda _: False, is_allocation_active=lambda _: False, allocation_wall_seconds=1800)
    assert final["sealed"] and final["scheduler_kind"] == "scheduleurm"
    assert proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)
    assert final["final_cumulative_gpu_h"] == "55.476448844" and final["combined_c2c_gross_gpu_h"] == "1.253869650"
    assert launch.verify_completed_c2c_campaign(out, synthetic=True) == outer["pair_evaluation"]
    del final["receipt_sha256"], final["hmac_sha256"]
    _write(out / launch.POST_RELEASE_RECEIPT,
           proto.sign_c2c_receipt(dict(final, released_at_utc="wrong"), out / launch.OUTER_KEY))
    with pytest.raises(ValueError, match="released C2c lease"):
        launch.verify_completed_c2c_campaign(out, synthetic=True)
    for change in (dict(amendment_id=launch.AMENDED_OPTION_A_AMENDMENT_ID), dict(combined_gross_hard_cap_gpu_h="13.4"),
                   dict(final_cumulative_gpu_h="55.602969748"), dict(within_combined_gross_cap=False)):
        _write(out / launch.POST_RELEASE_RECEIPT, proto.sign_c2c_receipt(dict(final, **change), out / launch.OUTER_KEY))
        with pytest.raises(ValueError, match="Invalid or over-budget"):
            launch.verify_completed_c2c_campaign(out, synthetic=True, require_post_release=True)


@pytest.mark.parametrize("fault", [
    "twice1", "twice2", "missing", "reordered", "key2", "outer1", "outer2", "final1", "final2",
    "active1", "active2", "stale_lease", "missing_marker", "changed_marker", "marker_job", "missing_receipt",
    "missing_report", "changed_receipt", "changed_report", "live_receipt", "live_report", "hmac_h",
])
def test_option_b2_rejects_broken_archive_evidence(tmp_path, monkeypatch, fault):
    m, path, _ = _b2_inputs(tmp_path, monkeypatch)
    r1, r2 = m["archived_prior_attempts"]
    out1, out2 = Path(r1["prior_out_dir"]), Path(r2["prior_out_dir"])
    marker = out1 / launch.AMENDMENT_MARKER
    receipt, report = launch._stage_outputs(out2, "H", "canary")
    quarantine = out2 / launch._QUARANTINE / "H_canary"
    paths = dict(outer1=out1 / launch.OUTER_RECEIPT, outer2=out2 / launch.OUTER_RECEIPT,
                 final1=out1 / launch.POST_RELEASE_RECEIPT, final2=out2 / launch.POST_RELEASE_RECEIPT,
                 marker=marker, receipt=quarantine / receipt.name, report=quarantine / report.name)
    attempts = dict(twice1=[r1, r1], twice2=[r2, r2], missing=[r1], reordered=[r2, r1])
    if fault in attempts:
        m["archived_prior_attempts"] = attempts[fault]
    elif fault in ("key2", "hmac_h"):
        key = launch.OUTER_KEY if fault == "key2" else proto.c2c_filename("H", "receipt_key.hex")
        (out2 / key).write_text("0" * 64)
    elif fault in ("active1", "active2"):
        lease = Path((r1 if fault == "active1" else r2)["prior_lease_path"])
        _write(lease, dict(_load(lease), status="active"))
    elif fault == "stale_lease":
        lease = Path(r2["prior_lease_path"])
        _write(lease, dict(_load(lease), worker_pids=[45, 46]))
    elif fault == "marker_job":
        r2["option_a_consumed_file_sha256"] = _write(marker, dict(_load(marker), job_id=m["job_id"]))
    elif fault.startswith("live_"):
        live = receipt if fault == "live_receipt" else report
        live.write_bytes((quarantine / live.name).read_bytes())
    elif fault.startswith("missing_"):
        paths[fault.removeprefix("missing_")].unlink()
    else:
        target = paths[fault.removeprefix("changed_")]
        target.write_bytes(target.read_bytes() + b" ")
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    assert _b2_launch(path, _pin(path, m), m) == 1
    outer = _outer(m)
    assert outer["status"] == "preflight_failed" and not calls
    if fault == "stale_lease":
        assert "Malformed persisted reservation" in outer["error"]


@pytest.mark.parametrize("fault", ["link", "debit", "sum", "cumulative", "amendment", "quarantine",
                                    "repricing", "h_lease", "h_manifest"])
def test_option_b2_rejects_resigned_run2_inconsistencies(tmp_path, monkeypatch, fault):
    """Refresh the file pins and signatures to isolate the cross-record checks."""
    m, path, _ = _b2_inputs(tmp_path, monkeypatch)
    r2 = m["archived_prior_attempts"][1]
    out = Path(r2["prior_out_dir"])
    outer, final = _load(out / launch.OUTER_RECEIPT), _load(out / launch.POST_RELEASE_RECEIPT)
    key = out / launch.OUTER_KEY

    def resign(record, signing_key):
        del record["receipt_sha256"], record["hmac_sha256"]
        return proto.sign_c2c_receipt(record, signing_key)

    if fault == "link":
        outer["archived_prior_attempt"]["lease_id"] = r2["lease_id"]
        marker = Path(r2["option_a_consumed_marker_path"])
        r2["option_a_consumed_file_sha256"] = _write(
            marker, dict(_load(marker), archived_prior_attempt=outer["archived_prior_attempt"]))
    elif fault == "quarantine":
        outer["quarantined_artifacts"].pop()
    elif fault in ("repricing", "h_lease", "h_manifest"):
        receipt = Path(r2["quarantined_h_canary_receipt_path"])
        body = _load(receipt)
        body.update(dict(repricing=dict(repricing_passed=True), h_lease=dict(lease_id="another"),
                         h_manifest=dict(launch_manifest_sha256="0" * 64))[fault])
        digest = _write(receipt, resign(body, out / proto.c2c_filename("H", "receipt_key.hex")))
        r2["quarantined_h_canary_receipt_file_sha256"] = digest
        outer["quarantined_artifacts"][0]["sha256"] = digest
    else:
        final.update(dict(debit=dict(final_reconciled_gpu_h="0.127348747"),
                          sum=dict(combined_c2c_gross_gpu_h="0.253869651"),
                          cumulative=dict(final_cumulative_gpu_h="54.602969748"),
                          amendment=dict(amendment_id=launch.AMENDED_OPTION_B2_AMENDMENT_ID))[fault])
    outer = resign(outer, key)
    r2["outer_receipt_file_sha256"] = _write(out / launch.OUTER_RECEIPT, outer)
    r2["outer_receipt_sha256"] = final["outer_receipt_sha256"] = outer["receipt_sha256"]
    final = resign(final, key)
    r2["post_release_file_sha256"] = _write(out / launch.POST_RELEASE_RECEIPT, final)
    r2["post_release_receipt_sha256"] = final["receipt_sha256"]
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    assert _b2_launch(path, _pin(path, m), m) == 1
    assert _outer(m)["status"] == "preflight_failed" and not calls


def test_declared_option_a_malformed_json_preserves_limits_without_budget_flags(tmp_path):
    path, out = tmp_path / "launch.json", tmp_path / "out"
    path.write_bytes(b"{")
    assert launch.main(["launch", "--synthetic", "--manifest", str(path), "--out-dir", str(out),
                        "--amendment", "option_a"]) == 1
    outer = launch.verify_outer_receipt(out)
    assert outer["status"] == "preflight_failed" and not outer["worker_pids"]
    assert outer["amendment_id"] == launch.AMENDED_OPTION_A_AMENDMENT_ID
    assert outer["archived_prior_debit_gpu_h"] == "0.126520904"
    assert outer["effective_carry_in_gpu_h"] == "54.349100098"
    assert outer["gross_hard_cap_gpu_h"] == "12.273479096"
    assert outer["combined_gross_hard_cap_gpu_h"] == "12.4000"
    assert outer["cumulative_ceiling_gpu_h"] == "66.6500"


def test_option_a_production_pins_limits_and_runner_compatibility(tmp_path, monkeypatch):
    _use_historical_closure(monkeypatch)
    m, path, pin = _inputs(tmp_path, synthetic=False, amendment="option_a",
                           prior_out_dir=tmp_path / "r1", prior_lease_path=tmp_path / "r1.json")
    for folder in m["source_adapters"].values():
        Path(folder).mkdir()
        (Path(folder) / "adapter.pt").touch()
        (Path(folder) / "xpsr96_adapter.json").touch()
    monkeypatch.setattr(runner, "_LAUNCH_PIN", pin)
    assert launch.validate_c2c_launch_manifest(path, pin) == runner._manifest(path, "H", "canary")[0] == m
    assert m["amendment_id"] == "c2c_v1_r2_option_a_caps_only" and m["carry_in_gpu_h"] == "54.222579194"
    assert m["archived_prior_debit_gpu_h"] == "0.126520904" and m["effective_carry_in_gpu_h"] == "54.349100098"
    assert m["gross_hard_cap_gpu_h"] == "12.273479096"
    assert m["archived_prior_attempt"] == dict(
        prior_out_dir=str(tmp_path / "r1"), prior_lease_path=str(tmp_path / "r1.json"),
        task_id="t246043", lease_id="04aff4e69aba45ad963bfe98bd48ce33", final_reconciled_gpu_h="0.126520904",
        outer_receipt_file_sha256="a58ff079f6862675769bed640ed9a238f3a128be1d8a91ec688052bb0f08a952",
        outer_receipt_sha256="b0868fd4b0bb6ce40df72c7eebf9cb04af024ed24ce26b3aa8f0659f289b74c8",
        post_release_file_sha256="4addd3740e07c27476d7a1261129aa24162f362bc4c95ecd9d1b0d9d2c877666",
        post_release_receipt_sha256="ab8076e6fd837168781cc852cf0fa3df7557077ad1c054a09c1e5ebd6b6132c8")
    assert m["caps"] == {
        "H": dict(canary="0.220000000", train="2.834224184", train_audit="2.714399547", total="5.640000000"),
        "G": dict(canary="0.240000000", train="3.030300527", train_audit="3.512632431", total="6.600000000"),
    }
    assert sum(Decimal(row["total"]) for row in m["caps"].values()) == Decimal("12.240000000")
    for change in (dict(archived_prior_debit_gpu_h="0"), dict(effective_carry_in_gpu_h="54.222579194"),
                   dict(gross_hard_cap_gpu_h="12.2735"), dict(gross_hard_cap_gpu_h="12.273479095"),
                   dict(cumulative_ceiling_gpu_h="66.650000001"), dict(job_id="t246043"),
                   dict(lease_path=str(tmp_path / "r1.json")), dict(out_dir=str(tmp_path / "r1")),
                   dict(archived_prior_attempt=dict(m["archived_prior_attempt"], outer_receipt_sha256="0" * 64)),
                   dict(caps=dict(m["caps"], H=dict(m["caps"]["H"], canary="0.220000001")))):
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, dict(m, **change)))
    for total in ("2.834224183", "5.768623732", "5.673479097"):
        with pytest.raises(ValueError):
            launch._check_budget(dict(m, caps=dict(m["caps"], H=dict(m["caps"]["H"], total=total))), True)


def test_option_b2_production_pins_limits_and_runner_compatibility(tmp_path, monkeypatch):
    _use_historical_closure(monkeypatch)
    out1, out2 = tmp_path / "r1", tmp_path / "r2"
    marker = tmp_path / "c2c_option_b2_amendment_consumed.json"
    m, path, pin = _inputs(tmp_path, synthetic=False, amendment="option_b2", consumption_marker=marker,
                           prior_out_dir=out1, prior_lease_path=tmp_path / "r1.json",
                           prior_run2_out_dir=out2, prior_run2_lease_path=tmp_path / "r2.json")
    for folder in m["source_adapters"].values():
        Path(folder).mkdir()
        (Path(folder) / "adapter.pt").touch()
        (Path(folder) / "xpsr96_adapter.json").touch()
    monkeypatch.setattr(runner, "_LAUNCH_PIN", pin)
    assert launch.validate_c2c_launch_manifest(path, pin) == runner._manifest(path, "H", "canary")[0] == m
    assert not any(p.exists() for p in (out1, out2, marker))
    assert m["amendment_id"] == "c2c_v1_r3_option_b2_rebalanced" and m["world_size"] == 2
    assert m["expected_gpu_model"] == "RTX 3080 Ti"
    assert m["launcher_sha256"] == sha256(Path(launch.__file__).read_bytes()).hexdigest()
    assert m["authorized_stage_sequence"] == [[cell, stage] for stage in STAGES for cell in CELLS]
    assert m["consumption_marker_path"] == str(marker) and marker.name == launch.OPTION_B2_CONSUMPTION_MARKER_NAME
    assert m["timing_reserves"] == dict(shutdown_margin_seconds=30., kill_timeout_seconds=5.)
    r1, r2 = m["archived_prior_attempts"]
    assert r1 == launch._prior_attempt(out1, tmp_path / "r1.json", False)
    quarantine = out2 / "quarantined_aborted_artifacts" / "H_canary"
    assert r2 == dict(
        prior_out_dir=str(out2), prior_lease_path=str(tmp_path / "r2.json"),
        task_id="t246081", lease_id="33add74334ab4259af3f40c46cb94f0d", final_reconciled_gpu_h="0.127348746",
        manifest_sha256="63b655a70dd337077d6c941ea7ef1e0e485c7d3368059149a7f4d89bfad1bba5",
        outer_receipt_file_sha256="8bdef093c3cc6e2c019a3853787e649646f16b2fd797704ae13fca72a4107623",
        outer_receipt_sha256="4ed460c50c38c6ee6cf628c568316151ef4d815026edb40abce1c212de7fdfb8",
        post_release_file_sha256="be7038ed263f7ccd5cb5d958a474b67c8ced19d1e9f70cbb9a3b5178085ff4f7",
        post_release_receipt_sha256="84141cb3f8234ff0c483b4957bb72535628896d5575b817296221b27a54e196c",
        option_a_consumed_marker_path=str(out1 / launch.AMENDMENT_MARKER),
        option_a_consumed_file_sha256="9daa188080cbd3837e3eb8499fd94181e34a4b6b41e906901b22f03d41d5d191",
        quarantined_h_canary_receipt_path=str(runner._artifact(quarantine, "H", "canary_receipt")),
        quarantined_h_canary_receipt_file_sha256="3fff2c75c2889e7a0235152de50f3cde8c3221b11bf35493c733ae5a61b161e6",
        quarantined_h_canary_report_path=str(runner._artifact(quarantine, "H", "canary_report")),
        quarantined_h_canary_report_file_sha256="af586546da7446e362dea433a503c72d398eef505074c745eef4dc70544e4abb")
    balances = dict(carry_in_gpu_h="54.222579194", archived_prior_debit_gpu_h="0.253869650",
                    effective_carry_in_gpu_h="54.476448844", gross_hard_cap_gpu_h="13.146130350",
                    combined_gross_hard_cap_gpu_h="13.400000000", cumulative_ceiling_gpu_h="67.650000000")
    assert {k: m[k] for k in balances} == balances
    assert m["caps"] == {
        "H": dict(canary="0.220000000", train="1.800000000", train_audit="4.300000000", total="5.950000000"),
        "G": dict(canary="0.280000000", train="1.900000000", train_audit="5.350000000", total="7.150000000"),
    }
    arms = sum(Decimal(row["total"]) for row in m["caps"].values())
    gross = Decimal(m["gross_hard_cap_gpu_h"]) * 1800
    cutoff = gross - sum(Decimal(v) for v in m["timing_reserves"].values())
    assert arms == Decimal("13.100000000") and gross == Decimal("23663.034630")
    assert cutoff == Decimal("23628.034630") and cutoff - arms * 1800 == Decimal("48.034630")

    def reject(**changes):
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, dict(m, **changes)))

    nano = Decimal("0.000000001")
    for field, amount in balances.items():
        for delta in (-nano, nano):
            reject(**{field: str(Decimal(amount) + delta)})
    for cell, row in m["caps"].items():
        for stage, amount in row.items():
            changed = dict(row, **{stage: str(Decimal(amount) + nano)})
            reject(caps=dict(m["caps"], **{cell: changed}))
    reject(launcher_sha256="0" * 64)
    reject(expected_gpu_model="RTX 2080 Ti")
    reject(world_size=4, gpu_indices=list(range(4)))
    reject(authorized_stage_sequence=m["authorized_stage_sequence"][::-1])
    for field in m["timing_reserves"]:
        reject(timing_reserves=dict(m["timing_reserves"], **{field: 1.}))
    for folder in (out1, out2, Path(m["out_dir"])):
        reject(consumption_marker_path=str(folder / marker.name))
    for prior in (r1, r2):
        reject(job_id=prior["task_id"])
        reject(campaign_id=prior["lease_id"])
        reject(lease_path=prior["prior_lease_path"])
        reject(out_dir=prior["prior_out_dir"])
        for field in ("out_dir", "registry_dir", "lease_path"):
            reject(**{field: str(Path(prior["prior_out_dir"]) / "new")})
            reject(**{field: str(Path(prior["prior_out_dir"]).parent)})
    reject(archived_prior_attempts=[dict(r1, prior_out_dir=str(out2 / "nested")), r2])
    for field in r2:
        if field.endswith("_sha256"):
            reject(archived_prior_attempts=[r1, dict(r2, **{field: "0" * 64})])
    for total in ("4.299999999", "6.320000001", "6.000000000"):
        with pytest.raises(ValueError):
            launch._check_budget(dict(m, caps=dict(m["caps"], H=dict(m["caps"]["H"], total=total))), True)


def test_option_b2_production_requires_two_matching_nvml_models(monkeypatch):
    m = dict(gpu_indices=[0, 1], amendment_id=launch.AMENDED_OPTION_B2_AMENDMENT_ID,
             expected_gpu_model=launch.AMENDED_OPTION_B2_EXPECTED_GPU_MODEL)
    cards = [dict(index=i, uuid=f"GPU-{i}", name="NVIDIA GeForce RTX 3080 Ti") for i in m["gpu_indices"]]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(launch.canary, "_NVML", lambda: nullcontext(SimpleNamespace(inventory=lambda: cards)))
    assert launch._worker_environment(m, False)["CUDA_VISIBLE_DEVICES"] == "GPU-0,GPU-1"
    del cards[1]["name"]
    with pytest.raises(ValueError, match="RTX 3080 Ti"):
        launch._worker_environment(m, False)
    for card in cards:
        card["name"] = "NVIDIA GeForce RTX 2080 Ti"
    with pytest.raises(ValueError, match="RTX 3080 Ti"):
        launch._worker_environment(m, False)


def test_option_b2_limits_unavailable_to_historical_manifests(tmp_path):
    original, _, _ = _inputs(tmp_path / "original", synthetic=False)
    amended, _, _ = _inputs(tmp_path / "amended", synthetic=False, amendment="option_a",
                             prior_out_dir=tmp_path / "r1", prior_lease_path=tmp_path / "r1.json")
    for m in (original, amended):
        for synthetic in (False, True):
            for change in (dict(gross_hard_cap_gpu_h=str(Decimal(m["gross_hard_cap_gpu_h"]) + Decimal("1e-9"))),
                           dict(cumulative_ceiling_gpu_h="66.650000001"),
                           dict(gross_hard_cap_gpu_h="13.146130350", cumulative_ceiling_gpu_h="67.650000000")):
                with pytest.raises(ValueError):
                    launch._check_budget(dict(m, **change), synthetic)


def test_option_a_cli_consumes_prior_archive_once_across_fresh_registries(tmp_path, monkeypatch):
    options = _archived_run1(tmp_path / "prior", monkeypatch)
    prior = options["prior_out_dir"]
    marker = prior / "c2c_option_a_amendment_consumed.json"
    m, _, _ = _inputs(tmp_path / "first")
    path = tmp_path / "r2.json"
    assert launch.main(["build-manifest", "--manifest", str(path), "--synthetic", "--job-id", "t246044",
                        "--out-dir", m["out_dir"], "--datasets-dir", m["datasets_dir"], "--gpu-indices", "0", "1",
                        "--lease-path", m["lease_path"], "--amendment", "option_a", "--prior-out-dir", str(prior),
                        "--prior-lease-path", str(options["prior_lease_path"])]) == 0
    m = _load(path)
    assert not marker.exists()
    pin = _pin(path, m)
    calls = []

    def stop(campaign):
        calls.append(campaign.manifest["job_id"])
        raise RuntimeError("after preflight")

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    assert calls == ["t246044"]
    consumed = _load(marker)
    assert consumed["manifest_sha256"] == pin.read_text().strip()
    assert all(consumed[k] == m[k] for k in ("job_id", "campaign_id", "registry_dir", "out_dir",
                                             "lease_path", "amendment_id", "archived_prior_attempt"))
    outer = _outer(m)
    assert Decimal(outer["gross_cap_seconds"]) == Decimal("22092.2623728")
    assert Decimal(outer["gross_deadline_seconds"]) == Decimal("22057.2623728")
    assert Decimal(outer["gross_deadline_seconds"]) / 1800 - Decimal("10.763144") > Decimal("1.49")
    second, path, pin = _inputs(tmp_path / "second", job_id="t246045", **options)
    assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    assert marker.name in _outer(second)["error"] and _load(marker) == consumed and calls == ["t246044"]


@pytest.mark.parametrize("fault", ["key", "outer", "post_release", "link", "debit", "lease", "active"])
def test_option_a_rejects_invalid_prior_evidence_before_consuming(tmp_path, monkeypatch, fault):
    options = _archived_run1(tmp_path / "prior", monkeypatch)
    prior, lease = options["prior_out_dir"], options["prior_lease_path"]
    key, final = prior / launch.OUTER_KEY, prior / launch.POST_RELEASE_RECEIPT
    if fault in ("link", "debit"):
        record = _load(final)
        del record["receipt_sha256"], record["hmac_sha256"]
        record["outer_receipt_sha256" if fault == "link" else "final_reconciled_gpu_h"] = "0"
        _write(final, proto.sign_c2c_receipt(record, key))
    m, path, pin = _inputs(tmp_path / "second", **options)
    if fault == "key":
        key.write_text("0" * 64)
    elif fault in ("outer", "post_release"):
        target = prior / launch.OUTER_RECEIPT if fault == "outer" else final
        target.write_bytes(target.read_bytes() + b" ")
    elif fault in ("lease", "active"):
        _write(lease, dict(_load(lease), **({"lease_id": "other"} if fault == "lease" else {"status": "active"})))
    monkeypatch.setattr(launch._Campaign, "execute", lambda _: pytest.fail("unexpected dispatch"))
    assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    assert _outer(m)["status"] == "preflight_failed" and not (prior / launch.AMENDMENT_MARKER).exists()


@pytest.mark.parametrize("fault", ["pin", "malformed", "epoch", "expired"])
def test_option_a_unleased_stops_retain_debit_and_scheduler_overruns(tmp_path, monkeypatch, fault):
    options = _archived_run1(tmp_path / "prior", monkeypatch)
    m, path, pin = _inputs(tmp_path / "active", **options)
    out = Path(m["out_dir"])
    args = ["launch", "--synthetic", "--manifest", str(path), "--pin-path", str(pin), "--out-dir", str(out)]
    if fault == "malformed":
        path.write_bytes(b"{")
        args += ["--archived-prior-debit-gpu-h", "0.126520904", "--gross-hard-cap-gpu-h", "12.273479096"]
    elif fault == "pin":
        pin.write_text("0" * 64)
    elif fault == "epoch":
        args += ["--allocation-start-epoch", "-1"]
    else:
        args += ["--allocation-start-epoch", str(launch._epoch() - Decimal("22058"))]
    assert launch.main(args) == 1
    outer = _outer(m)
    assert outer["status"] == ("gross_cap_exceeded" if fault == "expired" else "preflight_failed")
    assert (options["prior_out_dir"] / launch.AMENDMENT_MARKER).exists() == (fault in ("epoch", "expired"))
    assert not outer["worker_pids"] and not outer["stages"]
    assert outer["archived_prior_debit_gpu_h"] == "0.126520904" and outer["effective_carry_in_gpu_h"] == "54.349100098"
    assert outer["gross_hard_cap_gpu_h"] == "12.273479096"
    over = fault in ("malformed", "expired")
    debit = Decimal("12.273479097" if over else "12.273479096")
    final = launch.finalize_post_release_reconciliation(
        out, job_id=m["job_id"], scheduler_kind="scheduleurm", is_allocation_active=lambda _: False,
        is_pid_alive=lambda _: False, allocation_wall_seconds=debit * 1800)
    assert final["scheduler_kind"] == "scheduleurm" and final["wall_source"] == "explicit"
    assert final["final_reconciled_gpu_h"] == str(debit)
    assert final["combined_c2c_gross_gpu_h"] == ("12.400000001" if over else "12.400000000")
    assert final["within_combined_gross_cap"] is final["within_gross_cap"] is (not over)
    assert final["within_cumulative_ceiling"] and Decimal(final["final_cumulative_gpu_h"]) == (
        Decimal("54.349100098") + debit)
    for field in ("carry_in_gpu_h", "archived_prior_debit_gpu_h", "effective_carry_in_gpu_h", "gross_hard_cap_gpu_h"):
        assert final[field] == outer[field]


@pytest.mark.parametrize("fault, error", [
    ("epoch", "Invalid C2c amount"),
    ("timeout", "Invalid C2c timeout"),
    ("budget", "C2c allocation differs from declared limits"),
    ("registry", "Single-use C2c destination already consumed"),
])
def test_option_a_charged_preflight_blocks_fresh_retry(tmp_path, monkeypatch, fault, error):
    options = _archived_run1(tmp_path / "prior", monkeypatch)
    marker = options["prior_out_dir"] / launch.AMENDMENT_MARKER
    first, path, pin = _inputs(tmp_path / "first", job_id="t246044", **options)
    args = {}
    if fault == "epoch":
        args["allocation_start_epoch"] = "-1"
    elif fault == "timeout":
        args["kill_timeout_seconds"] = -1
    elif fault == "budget":
        args["gross_hard_cap_gpu_h"] = "12.4"
    else:
        Path(first["registry_dir"]).mkdir(parents=True)
        launch._campaign_marker(first).touch()
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign.manifest["job_id"]))
    assert launch.run_c2c_campaign(path, pin, synthetic=True, **args) == 1
    outer = _outer(first)
    assert outer["status"] == "preflight_failed" and error in outer["error"]
    assert Decimal(outer["reconciled_gpu_h"]) > 0 and marker.is_file()
    consumed = _load(marker)
    assert consumed["manifest_sha256"] == pin.read_text().strip()

    retry, path, pin = _inputs(tmp_path / "retry", job_id="t246045", **options)
    assert all(retry[k] != first[k] and not Path(retry[k]).exists() for k in ("out_dir", "registry_dir"))
    assert launch.run_c2c_campaign(path, pin, synthetic=True) == 1
    rejected = _outer(retry)
    assert rejected["status"] == "preflight_failed" and marker.name in rejected["error"]
    assert _load(marker) == consumed and not calls


@pytest.mark.parametrize("excess", [Decimal(0), Decimal("0.000000001")])
def test_option_a_reconcile_exact_gross_and_cumulative_boundaries(excess):
    def charge(active):
        return launch.reconcile_c2c_allocation(
            continuous_allocation_seconds=0, stages=[], world_size=2, inner_ledger_sum_gpu_h=active,
            archived_prior_debit_gpu_h="0.126520904", gross_hard_cap_gpu_h="12.273479096")

    gross = charge(Decimal("12.273479096") + excess)
    assert gross["combined_c2c_gross_gpu_h"] == Decimal("12.400000000") + excess
    assert gross["reconciled_cumulative_gpu_h"] == Decimal("66.622579194") + excess
    assert gross["within_combined_gross_cap"] is gross["within_gross_cap"] is (not excess)
    ceiling = charge(Decimal("12.300899902") + excess)
    assert ceiling["reconciled_cumulative_gpu_h"] == Decimal("66.650000000") + excess
    assert ceiling["within_cumulative_ceiling"] is (not excess)
    assert not ceiling["within_combined_gross_cap"] and not ceiling["within_gross_cap"]


@pytest.mark.parametrize("spent,limit", [("2.0", "2.714399547"), ("3.0", "2.640000000"),
                                          ("5.64", None), ("5.639", None)])
def test_option_a_audit_watchdog_reserves_cancellation_from_lesser_cap(tmp_path, monkeypatch, spent, limit):
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), True, None)
    campaign.manifest = dict(caps=launch.AMENDED_OPTION_A_STAGE_CAPS_EXACT)
    campaign.out, campaign.lease = tmp_path, dict(lease_id="test")
    campaign.gross_deadline = Decimal("22057.2623728")
    campaign.seconds_per_hour = Decimal(1800)
    campaign.totals["H"] = Decimal(spent)
    monkeypatch.setattr(campaign, "persist", lambda: None)
    monkeypatch.setattr(campaign, "elapsed", lambda: Decimal("5400"))
    monkeypatch.setattr(campaign, "allocation_elapsed", lambda: Decimal("5400"))

    def dispatched(**command):
        assert command["command"] == "RUN_STAGE"
        raise launch._Stop("dispatched")

    monkeypatch.setattr(campaign, "broadcast", dispatched)
    if limit is None:
        with pytest.raises(ValueError, match="exhausted|cancellation"):
            campaign.stage("H", "train_audit")
        assert not campaign.body["stages"]
        return
    with pytest.raises(launch._Stop):
        campaign.stage("H", "train_audit")
    stage, = campaign.body["stages"]
    assert Decimal(stage["arm_residual_before_gpu_h"]) == Decimal("5.64") - Decimal(spent)
    assert Decimal(stage["effective_stage_cap_gpu_h"]) == Decimal(limit)
    assert Decimal(stage["stage_cap_seconds"]) == Decimal(limit) * 1800
    assert campaign.stage_deadline == 5400 + Decimal(limit) * 1800 - 5


@pytest.mark.parametrize("fault", ["bad_pin", "gross", "ceiling", "missing_source", "implementation",
                                   "wrong_flag", "wrong_host", "stage", "gpu", "linked_lease", "carry"])
def test_preflight_failure_metered_sealed_and_blocks_retry(tmp_path, monkeypatch, fault):
    synthetic = fault not in ("missing_source", "wrong_host")
    m, path, pin = _inputs(tmp_path, synthetic=synthetic, world_size=4)
    if fault == "gross":
        m["gross_hard_cap_gpu_h"] = "12.4001"
    elif fault == "ceiling":
        m["cumulative_ceiling_gpu_h"] = "66.6501"
    elif fault == "implementation":
        m["implementation_files_sha256"].pop("route_c_c2c_runner.py")
    elif fault == "wrong_flag":
        m["gpu_execution_authorized"] = True
    elif fault == "wrong_host":
        m["host"] = socket.gethostname() + "-other"
    elif fault == "stage":
        m["authorized_stages"]["G"].append("xpsr96_dev")
    elif fault == "gpu":
        m["gpu_indices"] = [0, 1, 2, True]
    elif fault == "linked_lease":
        Path(m["lease_path"]).symlink_to(tmp_path / "nonexistent")
    elif fault == "carry":
        m["carry_in_gpu_h"] = "0"
    _pin(path, m)
    if fault == "bad_pin":
        pin.write_text("0" * 64)
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        launch.validate_c2c_launch_manifest(path, pin, synthetic=synthetic)
    out = Path(m["out_dir"])
    assert launch.run_c2c_campaign(path, pin, synthetic=synthetic, out_dir=out) != 0
    receipt = _outer(m)
    assert receipt["status"] == "preflight_failed" and receipt["world_size"] == 4
    assert not receipt["worker_pids"] and not receipt["stages"]
    assert launch.run_c2c_campaign(path, _pin(path, m), synthetic=synthetic) != 0
    assert _outer(m) == receipt and not calls
    (out / launch.OUTER_RECEIPT).unlink()
    assert launch.run_c2c_campaign(path, pin, synthetic=synthetic) != 0 and not calls


def test_independent_pin_paths_budget_and_production_binding(tmp_path, monkeypatch):
    _use_historical_closure(monkeypatch)
    m, path, pin = _inputs(tmp_path / "prod", synthetic=False)
    for folder in m["source_adapters"].values():
        Path(folder).mkdir()
        (Path(folder) / "adapter.pt").touch()
        (Path(folder) / "xpsr96_adapter.json").touch()
    monkeypatch.setattr(runner, "_LAUNCH_PIN", pin)
    assert launch.validate_c2c_launch_manifest(path, pin) == m
    for c, stage in launch.AUTHORIZED_STAGE_SEQUENCE:
        assert runner._manifest(path, c, stage)[0] == m
        args = launch._stage_argv(m, path, c, stage, False)
        assert runner._parser().parse_args(args).launch_manifest == path
    for target in (path, pin):
        alias = target.with_suffix(".link")
        alias.symlink_to(target)
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(alias if target == path else path, alias if target == pin else pin)
        alias.unlink()
        os.link(target, alias)
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, pin)
        alias.unlink()
    for key, value in (("cumulative_ceiling_gpu_h", "66.62"), ("campaign_id", "  "), ("job_id", ""),
                       ("world_size", 2.0), ("dev_openings", False), ("gpu_indices", [2, 1])):
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, dict(m, **{key: value})))
    m["caps"]["H"]["train"] = "2.8"
    with pytest.raises(ValueError):
        launch.validate_c2c_launch_manifest(path, _pin(path, m))


def test_cli_build_separate_pin_and_verify_failed_launch(tmp_path, capsys):
    m, _, _ = _inputs(tmp_path)
    path = tmp_path / "cli.json"
    pin = tmp_path / "cli.sha256"
    assert launch.main(["build-manifest", "--manifest", str(path), "--synthetic", "--job-id", m["job_id"],
                        "--out-dir", m["out_dir"], "--datasets-dir", m["datasets_dir"],
                        "--lease-path", m["lease_path"], "--gpu-indices", "0", "1"]) == 0
    assert capsys.readouterr().out.strip() == sha256(path.read_bytes()).hexdigest()
    assert not pin.exists()
    args = ["launch", "--manifest", str(path), "--pin-path", str(pin), "--synthetic"]
    assert launch.main(args) == 1
    assert "--out-dir" in launch.verify_outer_receipt(m["out_dir"])["error"]
    assert launch.main([*args, "--out-dir", m["out_dir"]]) != 0
    assert launch.main(["verify-outer-receipt", "--out-dir", m["out_dir"]]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "preflight_failed"


@pytest.mark.parametrize("payload", [None, b"{", b"[]", b"\xff"])
def test_cli_bad_manifest_meters_pre_entry_and_seals_before_retry(tmp_path, payload):
    path, out = tmp_path / "manifest.json", tmp_path / "out"
    if payload is not None:
        path.write_bytes(payload)
    start = launch._epoch() - Decimal("2.000000001")
    args = ["launch", "--manifest", str(path), "--out-dir", str(out), "--allocation-start-epoch", str(start)]
    assert launch.main(args) == 1
    receipt = _outer(dict(out_dir=out))
    assert receipt["status"] == "preflight_failed" and receipt["worker_pids"] == []
    assert Decimal(receipt["allocation_start_epoch"]) == start
    assert Decimal(receipt["continuous_allocation_seconds"]) == max(
        Decimal(str(receipt["alloc_end_mono"])) - Decimal(str(receipt["alloc_start_mono"])),
        Decimal(receipt["alloc_end_epoch"]) - start) > 2
    assert launch.main(args) == 1 and launch.verify_outer_receipt(out) == receipt


@pytest.mark.parametrize("epoch", ["-1", "NaN", "Infinity", "99999999999"])
def test_invalid_allocation_start_is_sealed_without_spawning(tmp_path, epoch):
    m, path, pin = _inputs(tmp_path)
    assert launch.run_c2c_campaign(path, pin, synthetic=True, out_dir=m["out_dir"], allocation_start_epoch=epoch) == 1
    receipt = _outer(m)
    assert receipt["status"] == "preflight_failed" and not receipt["worker_pids"]


@cache
def _contract_fixtures():
    return runpy.run_path(str(Path(__file__).with_name("test_xpsr96_route_c_c2c.py")))


def _admission_fields(cell, train, audit, canary=.1, *, historical=False):
    stressed = proto.compute_stressed_c2c_repricing(
        cell, raw_canary_gpu_h=canary, raw_train_gpu_h=train, raw_train_audit_gpu_h=audit, synthetic=True)
    if historical:
        replay = dict(reference_audit_integrity_errors=0, canary_equivalence_passed=True,
                      canary_equivalence_rows_compared=96, canary_equivalence_mismatch_count=0,
                      audit_seconds=1., reference_audit_seconds=2.)
    else:
        replay = _contract_fixtures()["_replay_metadata"]()
        replay["adapter_sha256"] = ("b" if cell == "H" else "d") * 64
        for position in ("before", "between", "after"):
            replay["canary_replay_adapter_sha256_" + position] = replay["adapter_sha256"]
    return dict(train_proj_gpu_h=train, train_audit_proj_gpu_h=audit,
                live_projected_gpu_h=dict(canary=canary, train=train, train_audit=audit,
                                          total=canary + train + audit),
                **replay,
                **{key: value for key, value in stressed.items() if key.endswith("_admit_gpu_h_exact")})


def _dispatch_fields(cell, train, audit, canary):
    # Keep the original dispatch thresholds exact after the new upward rounding.
    raw_train = (Decimal(str(train)) / Decimal("1.73")).quantize(Decimal("1e-10"), rounding=ROUND_DOWN)
    raw_audit = Decimal(str(audit)) / Decimal("1.25")
    fields = _admission_fields(cell, float(raw_train), float(raw_audit), canary)
    assert Decimal(fields["train_admit_gpu_h_exact"]) == Decimal(str(train))
    assert Decimal(fields["train_audit_admit_gpu_h_exact"]) == Decimal(str(audit))
    return fields


def _canaries(m, *, change=None, projections=None, stressed=False, allocation=None):
    out = Path(m["out_dir"])
    out.mkdir(exist_ok=True)
    for cell in CELLS:
        ledger = proto.RouteCC2cLedger(out / proto.c2c_filename(cell, "gpu_hours.json"), cell=cell, synthetic=True)
        if not ledger.key_path.exists():
            proto._create_receipt_key(ledger.key_path)
        binding = dict(protocol=m["protocol"], synthetic=True, cell=cell, ledger_id=cell, world_size=2,
                       cpu_certificate_sha256=m["cpu_certificate_sha256"],
                       implementation_files_sha256=m["implementation_files_sha256"],
                       hardware_profile=dict(host="synthetic", world_size=2, synthetic=True), **proto.C2C_PROVENANCE)
        meta = dict(repricing_passed=True, canary_audit_integrity_errors=0, overflow_skips=0,
                    train_proj_gpu_h=2., train_audit_proj_gpu_h=2.)
        if projections:
            meta["train_proj_gpu_h"], meta["train_audit_proj_gpu_h"] = projections[cell]
        r5 = m.get("amendment_id") == launch.AMENDED_OPTION_R5_OPT_B12_SYMM_AMENDMENT_ID
        if stressed or r5:
            meta.update(_admission_fields(cell, meta["train_proj_gpu_h"], meta["train_audit_proj_gpu_h"],
                                          historical=not r5))
        caps = ledger.stage_caps if allocation else proto._stage_caps(m["caps"][cell], True)
        receipt = dict(binding, stage="canary", stage_caps={k: float(v) for k, v in caps.items()}, **deepcopy(meta))
        if allocation:
            receipt.update(lease_id=allocation["lease_id"], launch_manifest_sha256=allocation["manifest_sha256"])
        if cell == "G" and change:
            change(receipt, meta)
        signed = proto.sign_c2c_receipt(receipt, ledger.key_path)
        meta["receipt_sha256"] = _write(runner._artifact(out, cell, "canary_receipt"), signed)
        state = dict(binding, caps_exact={k: str(v) for k, v in caps.items()},
                     events=[dict(stage="canary", status="completed", gpu_hours_exact="0.1", metadata=meta)],
                     total_spent_exact="0.1")
        if r5:
            state["inference_config"] = proto.C2C_INFERENCE_CONFIG
        _write(ledger.path, proto.sign_c2c_receipt(state, ledger.key_path))


def test_dual_canary_explicit_zero_integrity_preflight_rejects_omitted_and_bad_counters(tmp_path):
    m, _, _ = _inputs(tmp_path)
    out = Path(m["out_dir"])

    def gate(seconds=10):
        return launch.verify_dual_canary_receipts_for_training(
            out, manifest=m, gross_elapsed_seconds=seconds, synthetic=True)

    _canaries(m)
    assert Decimal(gate()["projected_gpu_h"]) == 8
    with pytest.raises(ValueError, match="Combined"):
        gate(4.41 * 1800)
    for key in ("overflow_skips", "canary_audit_integrity_errors", "repricing_passed"):
        for side in (0, 1):
            for value in ("omit", False, None, 1, 0.):
                def change(*records):
                    if value == "omit":
                        records[side].pop(key)
                    else:
                        records[side][key] = value
                _canaries(m, change=change)
                with pytest.raises(ValueError):
                    gate()
    def over_cap(receipt, meta):
        receipt["train_proj_gpu_h"] = meta["train_proj_gpu_h"] = 3.1

    _canaries(m, change=over_cap)
    with pytest.raises(ValueError, match="stage cap"):
        gate()
    for kind in ("canary_receipt", "gpu_hours"):
        _canaries(m)
        path = runner._artifact(out, "H", kind)
        _write(path, dict(_load(path), hmac_sha256="0" * 64))
        with pytest.raises(ValueError):
            gate()
        path.unlink()
        with pytest.raises(ValueError):
            gate()


def _production_inputs(tmp_path, monkeypatch, fault=None):
    _use_historical_closure(monkeypatch)
    m, path, pin = _inputs(tmp_path, synthetic=False)
    for name in ("SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID"):
        monkeypatch.setenv(name, "other" if name == fault else m["job_id"])
    hashes = {c: proto.C2C_CELL_CONFIG[c]["source_adapter_sha256"] for c in CELLS}
    for cell, folder in m["source_adapters"].items():
        Path(folder).mkdir()
        (Path(folder) / "adapter.pt").touch()
        other = "G" if cell == "H" else "H"
        _write(Path(folder) / "xpsr96_adapter.json", dict(adapter_sha256=hashes[other if fault == cell else cell]))
    m["source_adapters"]["G"] = str(Path(m["source_adapters"]["G"]) / "adapter.pt")
    _pin(path, m)
    monkeypatch.setattr(runner, "_manifest", lambda *_: (m, pin.read_text().strip()))
    monkeypatch.setattr(runner.c2, "_source_event", lambda c, *_: (
        None, dict(source_adapter_sha256=hashes[c], source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256)))
    return m, path, pin


@pytest.mark.parametrize("fault", ["SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID", "H", "G"])
def test_production_preflight_binds_live_job_and_adapter_sidecars(tmp_path, monkeypatch, fault):
    m, path, pin = _production_inputs(tmp_path, monkeypatch, fault)
    assert launch.run_c2c_campaign(path, pin, out_dir=m["out_dir"]) != 0
    receipt = _outer(m)
    assert receipt["status"] == "preflight_failed" and not receipt["worker_pids"]
    expected = f"{fault} adapter differs from parent ledger" if fault in CELLS else f"{fault} differs from manifest"
    assert expected in receipt["error"]


@pytest.mark.parametrize("limit", ["probe", "gross"])
def test_blocked_initial_nvml_inventory_seals_before_spawning(tmp_path, monkeypatch, limit):
    m, path, pin = _production_inputs(tmp_path, monkeypatch)
    unblock, started = Event(), []

    def inventory():
        assert current_thread().daemon
        started.append(time.perf_counter())
        unblock.wait(5)
        return []

    monkeypatch.setattr(launch.canary, "_NVML", lambda: nullcontext(SimpleNamespace(inventory=inventory)))
    timing = dict(TIMING, probe_timeout_seconds=.15)
    if limit == "gross":
        # Enter the allocation with one second left before the shutdown allowance.
        gross = Decimal(m["gross_hard_cap_gpu_h"]) * 1800
        timing.update(probe_timeout_seconds=5, allocation_start_epoch=launch._epoch() - gross + Decimal("1.6"))
    try:
        assert launch.run_c2c_campaign(path, pin, out_dir=m["out_dir"], **timing) == 1
        receipt = _outer(m)
        assert receipt["status"] == "aborted_by_watchdog" and receipt["trigger"] == "nvml_inventory_timeout"
        assert len(started) == 1 and time.perf_counter() - started[0] < 2
        assert not receipt["worker_pids"] and not receipt["stages"] and not Path(m["lease_path"]).exists()
    finally:
        unblock.set()


def test_worker_environment_reorders_permitted_cards_and_discards_torchelastic(monkeypatch):
    class NVML:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def inventory(self):
            return [dict(index=i, uuid=f"GPU-{i}") for i in range(4)]

    monkeypatch.setattr(launch.canary, "_NVML", NVML)
    inherited = ("TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT",
                 "TORCHELASTIC_MAX_RESTARTS", "ROLE_RANK", "GROUP_RANK", "LOCAL_WORLD_SIZE",
                 "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    for name in inherited:
        monkeypatch.setenv(name, "True")
    m = dict(gpu_indices=[1, 3])
    for mask in ("3,1", "GPU-3,GPU-1", "2, 3, GPU-1"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        env = launch._worker_environment(m, False)
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-1,GPU-3"
        assert not set(inherited).intersection(env)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == mask
    assert not set(inherited).intersection(launch._worker_environment(m, True))
    for mask in ("0,1", "GPU-1,GPU-2", "1,3,-1", "1,3,4", "1,3,", ""):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        with pytest.raises(ValueError):
            launch._worker_environment(m, False)
    monkeypatch.setenv("SCHEDULEURM_TASK_ID", "job-37")
    m = dict(gpu_indices=[0, 1])
    for mask in ("0,1", "GPU-1,GPU-0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert launch._worker_environment(m, False)["CUDA_VISIBLE_DEVICES"] == "GPU-0,GPU-1"
    for mask in ("", "0", "GPU-0", "0,1,GPU-0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        with pytest.raises(ValueError):
            launch._worker_environment(m, False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(ValueError, match="Missing scheduleurm GPU mask"):
        launch._worker_environment(m, False)


def test_hot_h_training_reprices_remaining_stages_before_g_dispatch(tmp_path):
    m, _, _ = _inputs(tmp_path)
    out = Path(m["out_dir"])
    _canaries(m, projections={"H": ("2", "2.71"), "G": ("3.03", "3.51")})
    dispatched = []

    def stage(cell, name):
        dispatched.append((cell, name))
        if (cell, name) == ("H", "train"):
            ledger = launch._ledger(out, cell, m, True)
            state = _load(ledger.path)
            del state["receipt_sha256"], state["hmac_sha256"]
            state["events"].append(dict(stage="train", status="completed", gpu_hours_exact="2.83"))
            state["total_spent_exact"] = "2.93"
            _write(ledger.path, proto.sign_c2c_receipt(state, ledger.key_path))

    elapsed = iter([Decimal("0.33") * 1800, Decimal("3.16") * 1800])
    campaign = SimpleNamespace(manifest=m, out=out, synthetic=True, body={}, acquire=lambda: None,
                               check_time=lambda: None, allocation_elapsed=lambda: next(elapsed), stage=stage)
    with pytest.raises(ValueError, match="Combined"):
        launch._Campaign.execute(campaign)
    assert dispatched == list(launch.AUTHORIZED_STAGE_SEQUENCE[:3])
    # With a smaller elapsed charge, the refreshed H ledger sets the spending floor.
    gate = launch.verify_dual_canary_receipts_for_training(
        out, manifest=m, synthetic=True, gross_elapsed_seconds=0, remaining_stages=launch.AUTHORIZED_STAGE_SEQUENCE[3:])
    assert Decimal(gate["projected_gpu_h"]) == Decimal("9.25")
    assert Decimal(gate["gross_spent_so_far_gpu_h"]) == Decimal("3.03")


def _option_a_dispatch(tmp_path, monkeypatch, h_audit=2.70, g_audit=2.70):
    """Settle real signed ledgers against Option A caps on a controlled two-card clock."""
    m, _, _ = _inputs(tmp_path)
    m.update(amendment_id=launch.AMENDED_OPTION_A_AMENDMENT_ID, archived_prior_debit_gpu_h="0.126520904",
             effective_carry_in_gpu_h="54.349100098", gross_hard_cap_gpu_h="12.273479096",
             caps={c: dict(row) for c, row in launch.AMENDED_OPTION_A_STAGE_CAPS_EXACT.items()})
    out, cert = Path(m["out_dir"]), m["cpu_certificate_sha256"]
    registry = proto.RouteCC2cCampaignRegistry(m["registry_dir"], cpu_certificate_sha256=cert)
    now, dispatched = 0, []
    monkeypatch.setattr(proto.training, "rank", lambda: 0)
    monkeypatch.setattr(proto, "time", SimpleNamespace(perf_counter=lambda: now))

    def stage(cell, name):
        nonlocal now
        dispatched.append((cell, name))
        ledger = proto.RouteCC2cLedger(runner._artifact(out, cell, "gpu_hours"), cell=cell,
                                       synthetic=True, stage_caps=m["caps"][cell])
        with ledger.stage(name, registry=registry, cpu_certificate_sha256=cert, world_size=2,
                          source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                          source_adapter_sha256=proto.C2C_CELL_CONFIG[cell]["source_adapter_sha256"]) as ticket:
            now += {"canary": 360, "train": 5040 if cell == "H" else 5400, "train_audit": 4752}[name]
            meta = dict(nvml_peak_bytes=0, overflow_skips=0, adapter_sha256=("b" if cell == "H" else "d") * 64,
                        inference_config=proto.C2C_INFERENCE_CONFIG,
                        **proto.C2C_PROVENANCE)
            if name == "canary":
                meta.update(repricing_passed=True,
                            **_dispatch_fields(cell, 2.70, h_audit if cell == "H" else g_audit, .2))
            else:
                meta["completed_updates"] = 528
            receipt = dict(protocol=m["protocol"], job_id=m["job_id"], cell=cell, stage=name, synthetic=True,
                           stage_caps=ledger.caps, schedule=proto.ROUTE_C_C2C_SCHEDULE, world_size=2,
                           hardware_profile=ticket["hardware_profile"], ledger_id=ticket["ledger_id"],
                           implementation_files_sha256=m["implementation_files_sha256"],
                           cpu_certificate_sha256=cert, lease_id=None, launch_manifest_sha256=None, **meta)
            digest = _write(runner._artifact(out, cell, name + "_receipt"),
                            proto.sign_c2c_receipt(receipt, ledger.key_path))
            ticket["metadata"] = dict(meta, receipt_sha256=digest)

    return SimpleNamespace(manifest=m, out=out, synthetic=True, registry=registry, dispatched=dispatched,
                           body=dict(shutdown_margin_seconds=30, kill_timeout_seconds=5),
                           acquire=lambda: None, check_time=lambda: None, stage=stage, allocation_elapsed=lambda: now)


@pytest.mark.parametrize("h_audit,g_audit,stop", [
    (2.70, 2.70, 3),         # Tier-W: 3.20 + 8.10 fits, but H needs 3.00 + 2.70.
    (2.640000001, 2.70, 3), # H misses its binding total by one nanohour.
    (2.64, 3.41, 4),        # H fits exactly, G needs 3.20 + 3.41, aggregate 12.25.
    (2.64, 3.40, 5),        # Both fit exactly. Overhead consumes the pre-watchdog slack.
])
def test_option_a_rechecks_both_arms_and_watchdog_before_each_dispatch(tmp_path, monkeypatch, h_audit, g_audit, stop):
    campaign = _option_a_dispatch(tmp_path, monkeypatch, h_audit, g_audit)
    terminals_checked = []

    def terminals(*args, **kwargs):
        terminals_checked.append(len(campaign.dispatched))
        return {c: dict(adapter_sha256=("b" if c == "H" else "d") * 64, completed_updates=528) for c in CELLS}, []

    monkeypatch.setattr(runner, "_terminals", terminals)
    elapsed = campaign.allocation_elapsed
    # At 12.24 GPU-h, 30 seconds of overhead fits the gross cap but leaves less than 35 s for shutdown.
    campaign.allocation_elapsed = lambda: elapsed() + (30 if len(campaign.dispatched) == 5 else 0)
    with pytest.raises(ValueError, match="Combined" if stop == 5 else "(?i)arm"):
        launch._Campaign.execute(campaign)
    assert campaign.dispatched == list(launch.AUTHORIZED_STAGE_SEQUENCE[:stop])
    if stop == 5:
        assert terminals_checked == [4, 5]


def test_option_a_signed_dispatch_prefix_binding_and_exact_usable_limit(tmp_path, monkeypatch):
    campaign = _option_a_dispatch(tmp_path, monkeypatch)
    for cell in CELLS:
        campaign.stage(cell, "canary")
    m = campaign.manifest

    def gate(seconds, **options):
        return launch.verify_dual_canary_receipts_for_training(
            campaign.out, manifest=m, gross_elapsed_seconds=seconds, synthetic=True, **options)

    # A 36 s reserve is exactly 0.02 GPU-h. The four projections already include settlement.
    for margin, kill in ((0, 0), (31, 5)):
        options = dict(shutdown_margin_seconds=margin, kill_timeout_seconds=kill)
        seconds = (Decimal("12.273479096") - Decimal("10.8")) * 1800 - margin - kill
        assert Decimal(gate(seconds, **options)["projected_gpu_h"]) == Decimal("10.8")
        with pytest.raises(ValueError, match="Combined"):
            gate(seconds + Decimal("0.000000001") * 1800, **options)
    for index in (3, 4, 5):
        with pytest.raises(ValueError):
            gate(720, remaining_stages=launch.AUTHORIZED_STAGE_SEQUENCE[index:])
    with monkeypatch.context() as changed:
        changed.setitem(m, "job_id", "another-job")
        with pytest.raises(ValueError):
            gate(720)
    m["caps"]["G"]["canary"] = "0.239999999"
    with pytest.raises(ValueError):
        gate(720)


def test_lease_ownership_persistence_disconnect_restart_and_authoritative_release(tmp_path, monkeypatch):
    m, path, pin = _inputs(tmp_path)
    assert launch.run_c2c_campaign(path, pin, synthetic=True, foreign_process_probe=lambda *_: [991],
                                   **TIMING) != 0
    receipt = _outer(m)
    lease_path, uid = Path(receipt["lease_path"]), receipt["lease_id"]
    first = proto.JobLifetimeReservationSupervisor(lease_path)
    first.on_client_disconnect(uid)
    restarted = proto.JobLifetimeReservationSupervisor(lease_path)
    lease = restarted.recover_after_restart()
    assert lease["lease_id"] == uid and lease["owner_pid"] == os.getpid()
    assert lease["worker_pids"] == receipt["worker_pids"] and len(lease["worker_pids"]) == 2
    assert lease["status"] == "active" and lease["worker_failed"] and not lease["client_connected"]
    with pytest.raises(ValueError):
        restarted.acquire("duplicate", os.getpid(), [100, 101])
    for live_pid in (os.getpid(), *lease["worker_pids"]):
        with pytest.raises(ValueError):
            launch.release_c2c_lease(lease_path, uid, is_pid_alive=lambda pid: pid == live_pid,
                                     is_allocation_active=lambda _: False)
    for active in (True, None, 0):
        with pytest.raises(ValueError):
            launch.release_c2c_lease(lease_path, uid, is_pid_alive=lambda _: False,
                                     is_allocation_active=lambda _: active)

    calls = []
    response = SimpleNamespace(returncode=0, stdout="running", stderr="")
    script = tmp_path / "scheduler.py"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SCHEDULER_STATE_FILE", raising=False)
    status_rows = []

    def query(args, **kwargs):
        calls.append(args)
        if response.stdout is None:
            raise subprocess.TimeoutExpired(args, 1)
        if "claims" in args:
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"n1": snapshot}))
        if "status" in args:
            assert args[2:] == ["status", "--json", "--readonly"]
            status = dict(tasks=status_rows, node_reservations=[])
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(status))
        return response

    monkeypatch.setattr(subprocess, "run", query)
    monkeypatch.setattr(launch.shutil, "which", lambda _: None)
    for kind in ("slurm", "scheduleurm"):
        with pytest.raises(ValueError):
            launch.release_c2c_lease(lease_path, uid, scheduler_kind=kind, is_pid_alive=lambda _: False)
    assert calls[0] == ["squeue", "-h", "-j", m["job_id"], "--all", "--states=all"]
    assert calls[1][0] == "python3" and calls[1][-2:] == ["show", m["job_id"]]
    job = m["job_id"]
    slurm = launch.make_allocation_active_checker("slurm")
    scheduleurm = launch.make_allocation_active_checker("scheduleurm", scheduler_path=script)
    response.stdout = None
    assert slurm(job) and scheduleurm(job)
    response.stdout = ""
    assert not slurm(job) and scheduleurm(job)
    response.returncode = 1
    assert slurm(job)
    task = dict(id=job, status="done")
    response.stdout = json.dumps(task)
    assert scheduleurm(job)
    response.returncode = 0
    for update in (dict(id="other"), dict(status="running"), dict(status="unknown"),
                   dict(active_claim=True), dict(ok=False), dict(running=True)):
        response.stdout = json.dumps(dict(task, **update))
        assert scheduleurm(job)
    for status in ("done", "failed", "cancelled", "canceled", "expired", "timeout"):
        response.stdout = json.dumps(dict(task, status=status)) + "\n# source: archive\n"
        assert not scheduleurm(job)
    marker = tmp_path / "complete"
    response.stdout = json.dumps(dict(task, node="n1", reserve_until_file=str(marker)))
    snapshot = dict(ok=True, claims=[])
    assert scheduleurm(job)
    marker.write_text("released")
    snapshot["claims"] = [dict(task_id=job)]
    assert scheduleurm(job)
    snapshot = dict(ok=False, claims=[])
    assert scheduleurm(job)
    snapshot = dict(ok=True, claims=[])
    assert not scheduleurm(job)
    snapshot["enabled"] = False
    assert scheduleurm(job)
    status_rows.append(dict(task, status="running"))
    assert scheduleurm(job)
    status_rows[0] = task
    assert not scheduleurm(job)
    released = launch.release_c2c_lease(lease_path, uid, scheduler_kind="scheduleurm",
                                        scheduler_path=script, is_pid_alive=lambda _: False)
    assert released["status"] == "released" and restarted.recover_after_restart() == released


def test_scheduleurm_requires_release_of_matching_node_reservations(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SCHEDULER_STATE_FILE", raising=False)
    lease_path = tmp_path / "allocation.json"
    lease = proto.JobLifetimeReservationSupervisor(lease_path).acquire("job-37", 101, [102, 103])
    job, uid = lease["job_id"], lease["lease_id"]
    task = dict(id=job, status="done", node="n1", started_at=100.125, finished_at=132.5)
    status = dict(tasks=[task])
    replies = dict(show=task, status=status, claims={"n1": dict(ok=True, enabled=False, claims=[])})
    script = tmp_path / "scheduler.py"

    def query(args, **kwargs):
        assert args[:2] == ["python3", str(script)]
        return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(replies[args[2]]))

    monkeypatch.setattr(subprocess, "run", query)
    marker, queue = tmp_path / "finished", tmp_path / "queue.json"
    options = dict(scheduler_kind="scheduleurm", scheduler_path=script)
    checker = launch.make_allocation_active_checker(**options)
    entry = dict(nodes=["n1"], owner_task_id="other", until_file=str(marker))
    _write(queue, dict(node_reservations=[entry]))
    with pytest.raises(ValueError, match="scheduler allocation"):
        launch.release_c2c_lease(lease_path, uid, is_pid_alive=lambda _: False, **options)
    assert _load(lease_path)["status"] == "active"
    marker.write_text("complete")
    assert checker(job)
    _write(queue, dict(node_reservations=[]))
    status["node_reservations"] = [dict(entry, nodes=["n2"], owner_task_id=job)]
    assert checker(job)
    status["node_reservations"][0]["released"] = True
    marker.write_text("")
    assert checker(job)
    marker.write_text("complete")
    assert not checker(job)
    alternate = tmp_path / "state.json"
    configured = launch.make_allocation_active_checker(**options, state_path=alternate, reserve_until_file=marker)
    assert configured(job)
    _write(alternate, dict(node_reservations=[dict(entry, nodes=["n2"])]))
    assert configured(job)
    _write(alternate, dict(node_reservations=[]))
    assert not configured(job)
    assert launch._scheduler_wall_seconds("scheduleurm", job, script) == Decimal("32.375")
    task["finished_at"] = 100
    with pytest.raises(ValueError):
        launch._scheduler_wall_seconds("scheduleurm", job, script)


def test_scheduleurm_resolved_script_checks_all_queues_and_requires_state(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SCHEDULER_STATE_FILE", raising=False)
    script = tmp_path / "install" / "scheduler.py"
    script.parent.mkdir()
    script.touch()
    alias = tmp_path / ".claude" / "skills" / "scheduler" / "scheduler.py"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(script)
    monkeypatch.setattr(launch, "_SCHEDULEURM", alias)
    marker = tmp_path / "finished"
    marker.write_text("complete")
    job = "job-37"
    task = dict(id=job, status="done", last_node="n1", reserve_until_file=str(marker))
    replies = dict(show=task, status=dict(tasks=[]), claims={"n1": dict(ok=True, claims=[])})
    monkeypatch.setattr(launch, "_scheduleurm", lambda path, command, *a, **kw: replies[command])
    active = launch.make_allocation_active_checker("scheduleurm", scheduler_path=alias.resolve())
    assert active(job) is True
    home = tmp_path / ".claude" / "scheduler" / "queue.json"
    home.parent.mkdir()
    _write(home, {})
    assert active(job) is True
    _write(home, dict(tasks=[]))
    assert active(job) is False
    _write(script.parent / "queue.json", dict(node_reservations=[]))
    for entry in (dict(owner_task_id=job), dict(nodes=["n1"]), dict(reserve_until_file=str(marker)),
                  dict(until_file=str(tmp_path / "other"), reserve_until_file=str(marker))):
        _write(home, dict(node_reservations=[entry]))
        assert active(job) is True
    _write(home, dict(node_reservations=[]))
    assert active(job) is False
    configured = tmp_path / "override.json"
    monkeypatch.setenv("SCHEDULER_STATE_FILE", str(configured))
    _write(configured, dict(node_reservations=[dict(job_id=job)]))
    assert active(job) is True
    _write(configured, dict(tasks={}))
    assert active(job) is False
    _write(script.parent / "queue.json", dict(node_reservations=[dict(node="n1")]))
    assert active(job) is True


def test_slurm_clears_inherited_filters_and_checks_sacct(monkeypatch):
    monkeypatch.setenv("SQUEUE_STATES", "COMPLETED")
    monkeypatch.setenv("SQUEUE_USERS", "other-user")
    monkeypatch.setattr(launch.shutil, "which", lambda name: "/bin/" + name)
    replies = {"State": "COMPLETED\nCANCELLED by 42\n", "ElapsedRaw": "310\n"}

    def query(args, **kwargs):
        assert not any(k.startswith("SQUEUE_") for k in kwargs["env"])
        if args[0] == "squeue":
            assert args == ["squeue", "-h", "-j", "37", "--all", "--states=all"]
            return SimpleNamespace(returncode=0, stderr="", stdout="")
        assert args[:-1] == ["sacct", "-n", "-X", "-P", "-j", "37", "-o"]
        return SimpleNamespace(returncode=0, stderr="", stdout=replies[args[-1]])

    monkeypatch.setattr(subprocess, "run", query)
    checker = launch.make_allocation_active_checker("slurm")
    assert not checker("37")
    for state in ("PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "UNKNOWN"):
        replies["State"] = "COMPLETED\n" + state + "\n"
        assert checker("37")
    assert launch._scheduler_wall_seconds("slurm", "37", None) == Decimal(310)
    for invalid in ("", "NaN", "0", "1\n10", "-1"):
        replies["ElapsedRaw"] = invalid
        with pytest.raises(ValueError):
            launch._scheduler_wall_seconds("slurm", "37", None)


@pytest.mark.parametrize("explicit_wall", [None, 10])
def test_failed_preflight_without_lease_requires_inactive_job_before_signing(tmp_path, monkeypatch, explicit_wall):
    path, out = tmp_path / "manifest.json", tmp_path / "out"
    path.write_bytes(b"{")
    assert launch.run_c2c_campaign(path, out_dir=out) == 1
    outer = _outer(dict(out_dir=out))
    assert outer["status"] == "preflight_failed" and outer["lease_id"] is None and outer.get("job_id") is None
    target = out / launch.POST_RELEASE_RECEIPT
    with pytest.raises(ValueError, match="job ID"):
        launch.finalize_post_release_reconciliation(out, is_allocation_active=lambda _: False)
    for active in (True, None, 0):
        with pytest.raises(ValueError, match="scheduler allocation"):
            launch.finalize_post_release_reconciliation(out, job_id="job-37", is_allocation_active=lambda _: active,
                                                        allocation_wall_seconds=1800)
        assert not target.exists()
    checked = []

    def inactive(job_id):
        checked.append(job_id)
        return False

    def wall(kind, job_id, script):
        assert checked == ["job-37"] and job_id == checked[0]
        return Decimal(1800)

    monkeypatch.setattr(launch.shutil, "which", lambda name: "/usr/bin/sacct" if name == "sacct" else None)
    monkeypatch.setattr(launch, "_scheduler_wall_seconds", wall)
    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    final = launch.finalize_post_release_reconciliation(out, job_id="job-37", is_allocation_active=inactive,
                                                       allocation_wall_seconds=explicit_wall)
    assert final == _load(target) and proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)
    assert final["outer_receipt_sha256"] == outer["receipt_sha256"]
    assert final["lease_id"] is None and final["job_id"] == "job-37"
    assert Decimal(final["final_reconciled_gpu_h"]) == 1
    assert Decimal(final["final_cumulative_gpu_h"]) == launch.RATIFIED_CARRY_IN_GPU_H + 1
    checked.clear()
    with pytest.raises(FileExistsError):
        launch.finalize_post_release_reconciliation(out, job_id="job-37", is_allocation_active=inactive,
                                                    allocation_wall_seconds=3600)
    assert _load(target) == final


@pytest.mark.parametrize("corrupt", [False, True])
def test_cli_reconciles_unleased_preflight_with_recorded_or_fallback_job(tmp_path, monkeypatch, capsys, corrupt):
    path, out = tmp_path / "manifest.json", tmp_path / "out"
    path.write_bytes(b"{" if corrupt else b'{"job_id":"job-37","world_size":4}')
    assert launch.run_c2c_campaign(path, tmp_path / "absent.sha256", out_dir=out) == 1
    outer = _outer(dict(out_dir=out))
    args = ["release-lease", "--out-dir", str(out), "--allocation-wall-seconds", "0.000000001"]
    monkeypatch.setattr(launch, "make_allocation_active_checker", lambda *a, **kw: lambda job: job != "job-37")
    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    monkeypatch.setattr(launch, "_scheduler_wall_seconds", lambda *_: Decimal("0.000000001"))
    if corrupt:
        args.extend(["--job-id", "job-37"])
    else:
        with pytest.raises(ValueError, match="differs"):
            launch.main([*args, "--job-id", "other"])
    assert launch.main(args) == 0
    final = json.loads(capsys.readouterr().out)
    assert final["job_id"] == "job-37" and final["lease_id"] is None
    assert final["final_reconciled_gpu_h"] == outer["reconciled_gpu_h"]
    with pytest.raises(SystemExit):
        launch.main(["release-lease"])


@pytest.mark.parametrize("wall", ["23400", "0.000000001", None])
def test_scheduler_wall_reconciles_only_after_release_and_is_signed_once(tmp_path, monkeypatch, wall):
    m, path, pin = _inputs(tmp_path)
    out = Path(m["out_dir"])
    assert launch.run_c2c_campaign(path, pin, synthetic=True, foreign_process_probe=lambda *_: [991],
                                   allocation_start_epoch=launch._epoch() - 1, **TIMING) == 1
    outer = _outer(m)
    args = dict(lease_path=m["lease_path"], lease_id=outer["lease_id"], allocation_wall_seconds=wall)
    target = out / launch.POST_RELEASE_RECEIPT
    with pytest.raises(ValueError, match="lease path and ID"):
        launch.finalize_post_release_reconciliation(out, job_id=m["job_id"], is_allocation_active=lambda _: False)
    assert _load(Path(m["lease_path"]))["status"] == "active"

    def query(command):
        assert _load(Path(m["lease_path"]))["status"] == "released"
        assert wall is None and command[0] == "sacct" and command[-1] == "ElapsedRaw"
        return "1800\n"

    monkeypatch.setattr(launch, "_scheduler_output", query)
    with pytest.raises(ValueError, match="still alive"):
        launch.finalize_post_release_reconciliation(out, **args, is_allocation_active=lambda _: False)
    with pytest.raises(ValueError, match="scheduler allocation"):
        launch.finalize_post_release_reconciliation(out, **args, is_pid_alive=lambda _: False,
                                                     is_allocation_active=lambda _: True)
    assert not target.exists()
    args.update(is_pid_alive=lambda _: False, is_allocation_active=lambda _: False)
    final = launch.finalize_post_release_reconciliation(out, **args)
    assert _load(Path(m["lease_path"]))["status"] == "released"
    assert final == _load(target) and proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)
    expected = max(Decimal(outer["reconciled_gpu_h"]), launch._hours(Decimal(wall or "1800"), 2))
    assert Decimal(final["final_reconciled_gpu_h"]) == expected
    assert Decimal(final["final_cumulative_gpu_h"]) == launch.RATIFIED_CARRY_IN_GPU_H + expected
    assert final["within_gross_cap"] is (wall != "23400")
    with pytest.raises(FileExistsError):
        launch.finalize_post_release_reconciliation(out, **args)
    assert _load(target) == final and _outer(m) == outer


def test_scheduler_wall_rejects_invalid_value_and_rechecks_termination_on_retry(tmp_path, monkeypatch, capsys):
    m, path, pin = _inputs(tmp_path)
    assert launch.run_c2c_campaign(path, pin, synthetic=True, foreign_process_probe=lambda *_: [991], **TIMING) == 1
    with pytest.raises(ValueError, match="amount"):
        launch.finalize_post_release_reconciliation(
            m["out_dir"], lease_path=m["lease_path"], lease_id=_outer(m)["lease_id"],
            is_pid_alive=lambda _: False, is_allocation_active=lambda _: False, allocation_wall_seconds="-1")
    assert _load(Path(m["lease_path"]))["status"] == "released"
    assert not (Path(m["out_dir"]) / launch.POST_RELEASE_RECEIPT).exists()
    uid = _outer(m)["lease_id"]
    with pytest.raises(ValueError, match="reconfirm"):
        launch.finalize_post_release_reconciliation(
            m["out_dir"], lease_path=m["lease_path"], lease_id=uid, is_pid_alive=lambda _: False,
            is_allocation_active=lambda _: True, allocation_wall_seconds=3600)
    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    monkeypatch.setattr(launch, "make_allocation_active_checker", lambda *a, **kw: lambda _: False)
    assert launch.main(["release-lease", "--lease-path", m["lease_path"], "--lease-id", uid, "--out-dir",
                        m["out_dir"], "--allocation-wall-seconds", "3600"]) == 0
    assert Decimal(json.loads(capsys.readouterr().out)["scheduler_wall_gpu_h"]) == 2


def _inject_worker_fixture(monkeypatch, scenario):
    """Bootstrap only the synthetic runner double inside each real persistent process."""
    popen = subprocess.Popen
    source = str(Path(__file__).resolve())
    bootstrap = (f"import runpy, os; assert os.getppid() == {os.getpid()}; ns = runpy.run_path({source!r}); "
                 f"ns['_configure_worker']({scenario!r}); raise SystemExit(ns['launch'].main())")

    def spawn(args, **kwargs):
        assert args[:4] == [sys.executable, "-m", launch._MODULE, "_worker"]
        assert args[args.index("--parent-pid") + 1] == str(os.getpid()) and kwargs["stderr"] == subprocess.PIPE
        assert kwargs["start_new_session"] and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        if scenario == "signal":
            assert isinstance(signal.getsignal(signal.SIGTERM).__self__, launch._Campaign)
        return popen([args[0], "-c", bootstrap, *args[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)


def _configure_worker(scenario):
    if scenario in ("paired", "scientific", "integrity", "token_diff"):
        _tiny_gloo(scenario)
        return

    # Fault cases exercise the pipe handshake without initializing a distributed group.
    launch._open_master_store = lambda _: SimpleNamespace(port=31337)
    owner = os.getppid()

    def decode(argv):
        assert "--synthetic" in argv and "--launch-manifest" not in argv
        assert os.getpgrp() == os.getpid() and os.environ["MASTER_ADDR"] == "127.0.0.1"
        assert os.environ["MASTER_PORT"] == "31337"
        rank = int(os.environ["RANK"])
        beat = Path(os.environ["C2C_HEARTBEAT_PATH"])
        if rank == 1:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if scenario in ("persisted", "nonzero") and rank == 1:
            while not (beat.parent / "decoding_0").exists():
                time.sleep(.005)
            if scenario == "nonzero":
                return 19
            out = Path(argv[argv.index("--out-dir") + 1])
            for name in ("canary_receipt", "canary_report"):
                _write(runner._artifact(out, "H", name), dict(stage="canary", published=True))
            supervisor = proto.JobLifetimeReservationSupervisor(out.parent / "allocation.json")
            lease = supervisor.recover_after_restart()
            supervisor.record_worker_failure(lease["lease_id"], os.getpid(), "RuntimeError")
        if scenario in ("skew", "exit") and rank == 0:
            while not (beat.parent / "decoding_1").exists():
                time.sleep(.005)
            (beat.parent / "peer_done").write_text(str(time.perf_counter()))
            if scenario == "exit":
                os._exit(17)
            return 0
        while True:
            for token in range(128):
                if token == 3:
                    (beat.parent / f"decoding_{rank}").touch()
                    if scenario == "signal" and rank == 0 and (beat.parent / "decoding_1").exists():
                        assert os.getppid() == owner
                        os.kill(owner, signal.SIGTERM)
                if scenario == "stderr" and rank == 0 and token % 10 == 0:
                    os.write(2, b"rank zero making progress\n")
                if scenario not in ("heartbeat", "skew", "exit", "stderr", "persisted"):
                    beat.touch()
                time.sleep(.005)

    runner.main = decode


def _fault_run(root, monkeypatch, scenario, *, probe=None, **timing):
    _inject_worker_fixture(monkeypatch, scenario)
    options = {}
    if scenario in ("gross", "stage"):
        # The same kill allowance applies to both deadlines. Include pre-entry
        # time to make the gross deadline unambiguously earlier than H's.
        if scenario == "gross":
            timing["allocation_start_epoch"] = launch._epoch() - Decimal(".25")
        caps = {c: dict.fromkeys(STAGES, "0.000002") for c in CELLS}
        caps["H"]["canary"] = "0.001990"
        options.update(caps=caps, gross_hard_cap_gpu_h="0.002" if scenario == "gross" else "1")
    m, path, pin = _inputs(root, **options)
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    assert launch.run_c2c_campaign(path, pin, synthetic=True, foreign_process_probe=probe,
                                   **dict(TIMING, **timing)) != 0
    assert before == {sig: signal.getsignal(sig) for sig in before}
    receipt = _outer(m)
    stage, = receipt["stages"]
    assert stage["cell"] == "H" and stage["stage"] == "canary"
    expected = "failed" if scenario in ("persisted", "nonzero") else "aborted_by_watchdog"
    assert stage["status"] == expected and stage["trigger"] == receipt["trigger"]
    assert stage["published_success"] is False and stage["no_successful_publication_for_aborted_stage"] is True
    assert not stage["receipt_existed_before"] and not stage["receipt_exists_after"]
    assert not runner._artifact(Path(m["out_dir"]), "H", "canary_receipt").exists()
    assert stage["kill_elapsed_seconds"] < TIMING["kill_timeout_seconds"] + 1.
    assert Decimal(stage["end_mono"]) <= Decimal(receipt["continuous_allocation_seconds"])
    lease = _load(Path(m["lease_path"]))
    assert lease["worker_failed"] and lease["status"] == "active"
    assert lease["failure_reason"] == ("RuntimeError" if scenario == "persisted" else stage["trigger"])
    assert lease["lease_id"] == receipt["lease_id"] and lease["worker_failures"] == receipt["worker_failures"]
    assert set(stage["failed_pids"]) == set(receipt["failed_pids"]) == {e["pid"] for e in lease["worker_failures"]}
    assert not receipt["unreaped_pids"]
    assert len(receipt["worker_pids"]) == 2 and all(rc != 0 for rc in receipt["worker_returncodes"])
    for pid in receipt["worker_pids"]:
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
    return receipt, stage


def test_l2_foreign_process_during_active_decoding_cancels_both_ranks_bounded(tmp_path, monkeypatch):
    directory = tmp_path / "out" / "heartbeats" / "H_canary"
    observed = []

    def probe(indices, allowed):
        if all((directory / f"decoding_{r}").exists() for r in range(2)):
            observed.append((indices, allowed))
            return [887766]
        return []

    receipt, stage = _fault_run(tmp_path, monkeypatch, "foreign", probe=probe)
    assert observed == [([0, 1], set(receipt["worker_pids"]))]
    assert stage["trigger"] == "foreign_process" and stage["foreign_pids"] == [887766]
    assert stage["forced_sigkill_pids"] == [receipt["worker_pids"][1]]
    assert receipt["worker_returncodes"] == [-signal.SIGTERM, -signal.SIGKILL]
    assert set(receipt["failed_pids"]) == set(receipt["worker_pids"])


def test_persisted_failure_cancels_both_and_quarantines_before_sealing(tmp_path, monkeypatch):
    out = tmp_path / "out"
    publish = launch._publish_once

    def inspect(path, record):
        if path.name == launch.OUTER_RECEIPT:
            assert len(record["quarantined_artifacts"]) == 2
            for item in record["quarantined_artifacts"]:
                assert not Path(item["original_path"]).exists()
                moved = Path(item["path"])
                assert moved.parent == out / "quarantined_aborted_artifacts" / "H_canary"
                assert sha256(moved.read_bytes()).hexdigest() == item["sha256"]
        return publish(path, record)

    monkeypatch.setattr(launch, "_publish_once", inspect)
    receipt, stage = _fault_run(tmp_path, monkeypatch, "persisted", heartbeat_timeout_seconds=5)
    assert receipt["status"] == "stage_failed" and receipt["trigger"] == "worker_failed"
    assert receipt["failed_pids"] == [receipt["worker_pids"][1]]
    assert len(receipt["worker_failures"]) == 1 and receipt["worker_failures"][0]["reason"] == "RuntimeError"
    assert stage["rank_results"] == {} and receipt["worker_returncodes"] == [-signal.SIGTERM, -signal.SIGKILL]
    with pytest.raises(ValueError, match="did not complete"):
        launch.verify_completed_c2c_campaign(out, synthetic=True)
    (out / launch.OUTER_RECEIPT).unlink()
    with pytest.raises(ValueError):
        launch.verify_completed_c2c_campaign(out, synthetic=True)


def test_rank_one_nonzero_reply_preserves_only_its_pid(tmp_path, monkeypatch):
    receipt, stage = _fault_run(tmp_path, monkeypatch, "nonzero", peer_completion_skew_seconds=1)
    assert receipt["trigger"] == "rank_failure" and stage["rank_results"]["1"]["returncode"] == 19
    assert receipt["failed_pids"] == [receipt["worker_pids"][1]]


def test_aborted_train_moves_checkpoint_as_a_unit_and_preserves_canary(tmp_path):
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), True, None)
    campaign.out, campaign.active = tmp_path, dict(cell="G", stage="train")
    canary = runner._artifact(tmp_path, "G", "canary_report")
    train = runner._artifact(tmp_path, "G", "train_receipt")
    checkpoint = runner._checkpoint(tmp_path, "G")
    checkpoint.mkdir(parents=True)
    _write(canary, dict(stage="canary"))
    _write(train, dict(stage="train"))
    (checkpoint / "adapter.pt").write_bytes(b"raced")
    assert campaign.quarantine() is False
    assert canary.exists() and not train.exists() and not checkpoint.exists()
    receipt, model = campaign.body["quarantined_artifacts"]
    assert Path(receipt["path"]).is_file() and Path(model["path"]).is_dir()
    assert model["files"] == {"adapter.pt": sha256(b"raced").hexdigest()}


def test_stderr_progress_keeps_only_the_emitting_rank_live(tmp_path, monkeypatch, capfd):
    receipt, _ = _fault_run(tmp_path, monkeypatch, "stderr", heartbeat_timeout_seconds=1.5)
    assert "rank zero making progress" in capfd.readouterr().err
    assert receipt["trigger"] == "heartbeat_timeout"
    assert receipt["failed_pids"] == [receipt["worker_pids"][1]]


def test_hung_probe_does_not_block_watchdog_or_sealing(tmp_path, monkeypatch):
    unblock = Event()
    started = []

    def probe(*_):
        started.append(time.perf_counter())
        unblock.wait(5)
        return []

    try:
        receipt, _ = _fault_run(tmp_path, monkeypatch, "probe", probe=probe, probe_timeout_seconds=.15)
        assert receipt["trigger"] == "foreign_process_probe_timeout"
        assert len(started) == 1 and time.perf_counter() - started[0] < 2
    finally:
        unblock.set()


def test_bounded_reap_records_unreaped_worker_and_retains_lease(tmp_path, monkeypatch):
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), True, None)
    campaign.enter(None, tmp_path / "out")
    campaign.kill_timeout = campaign.reap_timeout = .01
    signals = []
    monkeypatch.setattr(launch, "_signal_group", lambda worker, sig: signals.append(sig))

    def wait(timeout):
        assert 0 <= timeout <= campaign.reap_timeout
        raise subprocess.TimeoutExpired("unreapable", timeout)

    stream = SimpleNamespace(close=lambda: None)
    campaign.workers = [SimpleNamespace(pid=101, poll=lambda: None, wait=wait, stdin=stream, stdout=stream, stderr=stream)]
    campaign.supervisor = proto.JobLifetimeReservationSupervisor(tmp_path / "allocation.json")
    campaign.lease = campaign.supervisor.acquire("job-37", os.getpid(), [101])
    campaign.body.update(worker_pids=[101], status="interrupted")
    assert campaign.seal() == 1
    receipt = launch.verify_outer_receipt(campaign.out)
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert receipt["unreaped_pids"] == [101] and receipt["worker_returncodes"] == [None]
    assert campaign.supervisor.recover_after_restart()["status"] == "active"


@pytest.mark.parametrize("scenario, trigger", [("skew", "stalled_peer"), ("exit", "peer_exit"),
                                               ("heartbeat", "heartbeat_timeout")])
def test_l2_stalled_peer_cancels_both_ranks_bounded(tmp_path, monkeypatch, scenario, trigger):
    kwargs = {"heartbeat_timeout_seconds": 1.5} if scenario == "heartbeat" else {}
    receipt, stage = _fault_run(tmp_path, monkeypatch, scenario, **kwargs)
    assert receipt["trigger"] == trigger
    if scenario != "heartbeat":
        done = float((tmp_path / "out" / "heartbeats" / "H_canary" / "peer_done").read_text())
        delay = TIMING["peer_exit_grace_seconds" if scenario == "exit" else "peer_completion_skew_seconds"]
        assert delay <= time.perf_counter() - done < delay + TIMING["kill_timeout_seconds"] + 1.5
    if scenario == "skew":
        assert receipt["failed_pids"] == [receipt["worker_pids"][1]]
        assert list(stage["rank_results"]) == ["0"] and stage["rank_results"]["0"]["returncode"] == 0
        assert stage["forced_sigkill_pids"] == [receipt["worker_pids"][1]]
    if scenario == "exit":
        assert receipt["failed_pids"] == [receipt["worker_pids"][0]]
        assert receipt["worker_returncodes"][0] == 17


@pytest.mark.parametrize("scenario, trigger", [("signal", "SIGTERM"), ("gross", "gross_cap_exceeded"),
                                               ("stage", "stage_cap_exceeded")])
def test_stalled_teardown_and_sigterm_interruption_sealing_and_gross_cap_overrun(
        tmp_path, monkeypatch, scenario, trigger):
    options = dict(kill_timeout_seconds=5., signal_kill_timeout_seconds=.2) if scenario == "signal" else {}
    receipt, stage = _fault_run(tmp_path, monkeypatch, scenario, shutdown_margin_seconds=0., **options)
    assert stage["trigger"] == trigger
    assert stage["forced_sigkill_pids"] == [receipt["worker_pids"][1]]
    if scenario != "signal":
        assert stage["kill_elapsed_seconds"] >= TIMING["kill_timeout_seconds"]
    assert (Decimal(stage["stage_cap_seconds"]) - Decimal(stage["stage_deadline_seconds"])
            == Decimal(str(receipt["kill_timeout_seconds"])))
    assert float(receipt["continuous_allocation_seconds"]) > stage["kill_elapsed_seconds"]
    if scenario == "signal":
        assert receipt["status"] == "interrupted" and stage["kill_elapsed_seconds"] < .75
    elif scenario == "gross":
        assert receipt["status"] == "gross_cap_exceeded"
        assert Decimal(receipt["continuous_allocation_seconds"]) >= Decimal("3.6")
        assert receipt["within_gross_cap"] is False


def test_watchdog_telemetry_error_and_insufficient_shutdown_allowance(tmp_path, monkeypatch):
    def failed(*args):
        raise OSError("NVML unavailable")

    with monkeypatch.context() as patch:
        receipt, _ = _fault_run(tmp_path / "telemetry", patch, "probe", probe=failed)
        assert receipt["trigger"] == "foreign_process_probe_error"
    m, path, pin = _inputs(tmp_path / "margin")
    assert launch.run_c2c_campaign(path, pin, synthetic=True, shutdown_margin_seconds=22315) != 0
    receipt = _outer(m)
    assert receipt["status"] == "gross_cap_exceeded" and not receipt["stages"]


def test_nvml_enumerates_every_leased_card_and_rejects_missing_query(monkeypatch):
    calls = []

    class NVML:
        library = SimpleNamespace(nvmlDeviceGetComputeRunningProcesses_v3=True)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def handle(self, index):
            return index

        def call(self, name, index, count, rows):
            assert name == "nvmlDeviceGetComputeRunningProcesses_v3"
            calls.append(index)
            count._obj.value = 2
            rows[0].pid, rows[1].pid = 10 + index, 100 + index

    monkeypatch.setattr(launch.canary, "_NVML", NVML)
    assert launch._foreign_processes([2, 5], {12, 15, 102}) == [105]
    assert calls == [2, 5]
    NVML.library = SimpleNamespace()
    with pytest.raises(RuntimeError):
        launch._foreign_processes([2, 5], {12, 15})


def test_reconciliation_union_and_max_accounting():
    def interval(lo, hi, wall, validation=0):
        return dict(start_mono=lo, end_mono=hi, wall_seconds=wall,
                    pre_reservation_validation_seconds=validation)

    def account(stages, seconds="1", inner="0", size=2):
        return launch.reconcile_c2c_allocation(continuous_allocation_seconds=seconds, stages=stages,
                                               world_size=size, inner_ledger_sum_gpu_h=inner)

    a, b, c = interval(0, 5, 4, 1), interval(2, 9, 6, 1), interval(10, 14, 5, 2)
    assert account([a, a, b])["non_overlapping_stage_plus_validation_seconds"] == 9
    union = account([c, b, a])
    assert union["non_overlapping_stage_plus_validation_seconds"] == 16
    assert union["reconciled_gpu_h"] == Decimal("0.008888889")
    assert union["reconciled_cumulative_gpu_h"] == Decimal("54.231468083")
    assert account([c, a])["non_overlapping_stage_plus_validation_seconds"] == 12
    gaps = account([a, b, c], seconds="18.000000001")
    assert gaps["reconciled_gpu_h"] == gaps["continuous_allocation_gpu_h"] == Decimal("0.010000001")
    assert account([a, b], inner="0.10000000001")["reconciled_gpu_h"] == Decimal("0.100000001")
    exact = account([], seconds=22320)
    assert exact["within_gross_cap"] and exact["within_cumulative_ceiling"]
    excess = account([], seconds=11161, size=4)
    assert not excess["within_gross_cap"] and excess["within_cumulative_ceiling"]
    assert not account([], inner=13)["within_cumulative_ceiling"]
    with pytest.raises(ValueError):
        account([interval(1, 0, 1)])


def _tiny_gloo(scenario):
    """Keep runner.main, DDP, reservations, publication, reload and scoring live.

    Use a 32-token CPU exercise in place of private TRAIN banks and supply
    boundary counts from the certified CPU suite for the hidden census.
    """
    import torch

    torch.set_num_threads(1)
    scores = _contract_fixtures()["_scores"]

    def banks(directory, cell, cert, *, banks_required):
        assert cert["synthetic"] is True and torch.distributed.get_backend() == "gloo"
        assert torch.distributed.get_world_size() == 2
        assert tuple(banks_required) in (runner.data._BLOCKS, runner.data._AUDIT,
                                         (runner.data._BLOCKS[0], runner.data._CANARY))
        if tuple(banks_required) == runner.data._AUDIT:
            hidden = {bank: [dict(cell=cell, kind=bank.removeprefix("train_audit_"), prompt_text=f"{bank}-{i}")
                             for i in range(16)] for bank in runner.data._AUDIT[:-1]}
            hidden[runner.data._AUDIT[-1]] = [
                dict(cell=cell, kind=kind, prompt_text=f"hidden-{kind}-{i}") for i in range(24)
                for kind in ("routing", "discovery", "settlement")]
            return hidden
        return {"cell": cell}

    def fit(bundle, banks, *, canary, tiny, stats, directory, cell):
        assert tiny and bundle.device.type == "cpu"
        assert banks["cell"] == cell
        n = 8 if canary else 528
        tokens = torch.arange(16) + 16 * runner.ranks.rank()
        opt = torch.optim.SGD(bundle.trainable.values(), lr=.05)
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(bundle.model(tokens), (tokens + 1) % 32)
            loss.backward()
            opt.step()
        result = dict(completed_updates=n, rows_seen=32 * n, total_supervised_actor_tokens=32 * n,
                      overflow_skips=0, adapter_sha256=runner.ranks.weights_sha256(bundle.trainable))
        if canary:
            result.update(gradient_step_seconds=.001, plain_steps_seconds=.007, gradient_step_tokens=64)
        return result

    def sample(_banks):
        return {kind: [dict(kind=kind, prompt_text=f"{kind}-{i}") for i in range(count)]
                for kind, count in runner.data._CANARY_COUNTS.items()}

    seen = set()

    def audit_batch(actor, rows, worlds, arm, *, active_batch_sizes):
        assert len({row["kind"] for row in rows}) == 1
        active_batch_sizes.append(len(rows))
        records = []
        for row in rows:
            prompt = row["prompt_text"]
            changed = scenario == "token_diff" and prompt == "discovery-5" and prompt in seen
            seen.add(prompt)
            stop = "max_new_tokens" if row["kind"] == "width_surrogate" else "eos"
            records.append(dict(prompt_sha256=runner._prompt_hash(prompt), integrity_errors=0,
                                turns=[dict(actor_ids=[2 if changed else 1], stop_reason=stop)],
                                delivery=0 if changed else 1))
        return records

    def summarize(banks, results):
        census = scores()
        if banks[runner.data._AUDIT[0]][0]["cell"] == "H":
            if scenario == "scientific":
                census["width_surrogate"]["check_3"] = 425
            if scenario == "integrity":
                census["integrity_errors"] = 1
        return census

    runner.data.load_c2c_cell_datasets = banks
    runner.data.canary_audit = sample
    runner.data.train_worlds = lambda: ()
    runner._fit = fit
    runner._audit_batch = audit_batch
    runner._summarize = summarize


def test_sigterm_during_pair_evaluation_preserves_six_settled_stages(tmp_path, monkeypatch):
    _inject_worker_fixture(monkeypatch, "paired")
    m, path, pin = _inputs(tmp_path)
    evaluate = runner.evaluate_c2c_pair

    def interrupted_pair(**kwargs):
        pair = evaluate(**kwargs)
        signal.raise_signal(signal.SIGTERM)
        return pair

    with monkeypatch.context() as patch:
        patch.setattr(runner, "evaluate_c2c_pair", interrupted_pair)
        assert launch.run_c2c_campaign(path, pin, synthetic=True, poll_interval_seconds=.02) == 1
    receipt = _outer(m)
    assert receipt["status"] == "interrupted" and receipt["trigger"] == "SIGTERM"
    assert receipt["pair_evaluation_interrupted"] is True and "quarantined_artifacts" not in receipt
    assert len(receipt["stages"]) == 6 and all(s["published_success"] for s in receipt["stages"])
    assert evaluate(out_dir=m["out_dir"], synthetic=True)["pair_integrity_passed"] is True
    with pytest.raises(ValueError, match="did not complete"):
        launch.verify_completed_c2c_campaign(m["out_dir"], synthetic=True)


@pytest.mark.parametrize("scenario", ["paired", "scientific", "integrity", "option_a"])
def test_full_synthetic_two_rank_gloo_campaign_and_scientific_failure_continuation(
        tmp_path, monkeypatch, scenario):
    amended = scenario == "option_a"
    options = _archived_run1(tmp_path / "prior", monkeypatch) if amended else {}
    if amended:
        scenario = "paired"
    _inject_worker_fixture(monkeypatch, scenario)
    m, path, pin = _inputs(tmp_path, **options)
    result = launch.run_c2c_campaign(path, pin, synthetic=True, poll_interval_seconds=.02)
    receipt = _outer(m)
    stages = receipt["stages"]
    expected = [(cell, stage) for stage in STAGES for cell in CELLS]
    assert [(s["cell"], s["stage"]) for s in stages] == (expected[:-1] if scenario == "integrity" else expected)
    assert len({s["master_port"] for s in stages}) == len(stages)
    lease = _load(Path(m["lease_path"]))
    assert lease["status"] == "active" and lease["lease_id"] == receipt["lease_id"]
    assert lease["worker_pids"] == receipt["worker_pids"] and len(set(lease["worker_pids"])) == 2
    assert all(s["lease_id"] == lease["lease_id"] and s["worker_pids"] == lease["worker_pids"] for s in stages)
    assert all(set(s["rank_results"]) == {"0", "1"} for s in stages)
    assert Decimal(receipt["dual_canary"]["projected_gpu_h"]) > 0
    assert set(receipt["terminal_pair"]) == set(CELLS)
    assert receipt["within_gross_cap"] and receipt["within_cumulative_ceiling"]
    assert all(receipt[k] == v for k, v in proto.C2C_PROVENANCE.items())
    if scenario == "integrity":
        assert result != 0 and receipt["status"] == "integrity_failed" and lease["worker_failed"]
        assert "pair_evaluation" not in receipt and not stages[-1]["published_success"]
        assert not runner._artifact(tmp_path / "out", "H", "train_audit_receipt").exists()
        assert not runner._artifact(tmp_path / "out", "H", "train_audit_predictions").exists()
        assert len(receipt["quarantined_artifacts"]) == 2
        assert not runner._artifact(tmp_path / "out", "G", "train_audit_receipt").exists()
        return

    assert result == receipt["returncode"] == 0 and receipt["status"] == "completed"
    assert receipt["worker_returncodes"] == [0, 0] and not lease["worker_failed"]
    for stage in stages:
        assert stage["status"] == "completed" and stage["published_success"]
        assert stage["wall_seconds"] > 0 and stage["pre_reservation_validation_seconds"] > 0
        assert Decimal(stage["gpu_hours_exact"]) > 0
    pair = receipt["pair_evaluation"]
    assert pair == launch.verify_completed_c2c_campaign(tmp_path / "out", synthetic=True)
    assert pair == runner.evaluate_c2c_pair(out_dir=tmp_path / "out", synthetic=True)
    assert pair["pair_integrity_passed"] and pair["g_screen_passed"]
    assert pair["h_screen_passed"] is (scenario == "paired")
    assert pair["pair_complete_for_prospective_dev_request"] is (scenario == "paired")
    assert stages[-2]["screen_passed"] is (scenario == "paired")
    assert stages[-1]["screen_passed"] is True
    total = Decimal(0)
    for cell in CELLS:
        ledger = proto.RouteCC2cLedger(runner._artifact(tmp_path / "out", cell, "gpu_hours"),
                                       cell=cell, synthetic=True)
        state = ledger.verify_no_overruns(require_canary=True)
        assert state["total_gpu_h_actual"] == 0
        assert [e["stage"] for e in state["events"]] == list(STAGES)
        assert state["events"][1]["metadata"]["completed_updates"] == 528
        total += Decimal(state["total_spent_exact"])
    assert launch._round(total) == Decimal(receipt["inner_ledger_sum_gpu_h"])

    out = Path(m["out_dir"])
    with pytest.raises(ValueError, match="Missing post-release"):
        launch.verify_completed_c2c_campaign(out, synthetic=True, require_post_release=True)
    final = launch.finalize_post_release_reconciliation(
        out, lease_path=m["lease_path"], lease_id=lease["lease_id"], is_pid_alive=lambda _: False,
        is_allocation_active=lambda _: False, allocation_wall_seconds=1800 if scenario == "paired" else 23400)
    if scenario == "paired":
        assert launch.verify_completed_c2c_campaign(out, synthetic=True, require_post_release=True) == pair
        if amended:
            assert final["final_cumulative_gpu_h"] == "55.349100098"
            assert final["combined_c2c_gross_gpu_h"] == "1.126520904"
            del final["receipt_sha256"], final["hmac_sha256"]
            final["final_cumulative_gpu_h"] = "55.475621002"
            _write(out / launch.POST_RELEASE_RECEIPT, proto.sign_c2c_receipt(final, out / launch.OUTER_KEY))
        else:
            _write(out / launch.POST_RELEASE_RECEIPT, dict(final, hmac_sha256="0" * 64))
    with pytest.raises(ValueError, match="Invalid or over-budget"):
        launch.verify_completed_c2c_campaign(out, synthetic=True, require_post_release=True)


_RUN2_H_TIMINGS = dict(cell="H", world_size=2,
                       pre_reservation_validation_seconds=2.7785242650134023,
                       setup_seconds=11.341541233006865, fit_seconds=48.78600167200784,
                       gradient_step_seconds=15.19958389000385, plain_steps_seconds=33.42345789200044,
                       gradient_step_tokens=13652, audit_seconds=161.7648043819936)
_RUN2_H_ELAPSED = 222.0634008580000


def _price_historical_timing(report, stats, caps, elapsed):
    # Exercise the current price rule with a clean replay at the historical measured rate.
    timing = dict(_contract_fixtures()["_replay_metadata"](), **report)
    timing.update(canary_replay_pass1_seconds=report["audit_seconds"],
                  canary_replay_pass2_seconds=report["audit_seconds"],
                  canary_replay_slower_seconds=report["audit_seconds"])
    return runner._reprice(timing, stats, caps, elapsed)


def test_option_b2_replays_run2_h_against_certified_work():
    stats = _load(DOCS / R3_CERT)["per_cell_stats"]["H"]
    for row, passed in ((launch.AMENDED_OPTION_A_STAGE_CAPS_EXACT["H"], False),
                        (launch.AMENDED_OPTION_B2_STAGE_CAPS_EXACT["H"], True)):
        caps = proto._stage_caps(row, True)
        replay = _price_historical_timing(_RUN2_H_TIMINGS, stats, caps, _RUN2_H_ELAPSED)
        # R2/R3 used raw projections. These same timings fail stressed admission.
        assert all(Decimal(str(v)) <= caps[k] for k, v in replay["live_projected_gpu_h"].items()) is passed
        assert replay["repricing_passed"] is False
        assert replay["live_projected_gpu_h"]["total"] == pytest.approx(5.4154, abs=.0002)
        assert 2.714399547 < replay["train_audit_proj_gpu_h"] < 4.30


@pytest.mark.parametrize("speed,audit,total,passes_b2,passes_a2", [
    pytest.param(1.0000, 3.8854, 5.5336, True, True, id="parity"),
    pytest.param(.7825, 4.9585, 6.6321, True, False, id="pooled"),
    pytest.param(.6662, 5.8196, 7.5135, False, False, id="execution_only"),
])
def test_option_b2_g_decode_sensitivity_and_dual_gate(tmp_path, monkeypatch, speed, audit, total,
                                                      passes_b2, passes_a2):
    m, _, _ = _b2_inputs(tmp_path, monkeypatch)
    stats = _load(DOCS / R3_CERT)["per_cell_stats"]
    h = _RUN2_H_TIMINGS
    # Preserve H's fit throughput and vary only G's decode throughput per certified work unit.
    def tokens(cell):
        return stats[cell]["canary_train_prompt_tokens"] + stats[cell]["canary_train_actor_tokens"]

    def work(cell):
        row = stats[cell]
        return row["canary_audit_actor_tokens"] + row["canary_audit_turns"] + row["canary_audit_prompt_tokens"] / 32

    scale = tokens("G") / tokens("H")
    g = dict(h, cell="G", gradient_step_tokens=round(h["gradient_step_tokens"] * scale),
             gradient_step_seconds=h["gradient_step_seconds"] * scale,
             plain_steps_seconds=h["plain_steps_seconds"] * scale, fit_seconds=h["fit_seconds"] * scale,
             audit_seconds=h["audit_seconds"] * work("G") / work("H") / speed)
    elapsed = _RUN2_H_ELAPSED + g["fit_seconds"] - h["fit_seconds"] + g["audit_seconds"] - h["audit_seconds"]
    a2 = {"H": dict(train_audit="4.15", total="5.75"),
          "G": dict(canary="0.240000000", train="1.850000000", train_audit="4.550000000", total="6.350000000")}
    costs = {}
    for cell, report, duration in (("H", h, _RUN2_H_ELAPSED), ("G", g, elapsed)):
        for row, passed in ((dict(m["caps"][cell], **a2[cell]), passes_a2), (m["caps"][cell], passes_b2)):
            caps = proto._stage_caps(row, True)
            replay = _price_historical_timing(report, stats[cell], caps, duration)
            expected = cell == "H" or passed
            assert replay["repricing_passed"] is False
            costs[cell] = replay["live_projected_gpu_h"]
            assert {k for k, v in costs[cell].items() if Decimal(str(v)) > caps[k]} == (
                set() if expected else {"train_audit", "total"})
    # The published speed ratios are rounded to four decimals.
    assert costs["G"]["train_audit"] == pytest.approx(audit, abs=.001)
    assert costs["G"]["total"] == pytest.approx(total, abs=.001)
    combined = sum(row["total"] for row in costs.values())
    assert combined < float(m["gross_hard_cap_gpu_h"])
    _canaries(m, projections={c: (row["train"], row["train_audit"]) for c, row in costs.items()})
    if not passes_b2:
        assert combined == pytest.approx(12.9289, abs=.001)
    # Even a signed affirmative G verdict cannot override the nominal audit cap.
    with nullcontext() if passes_b2 else pytest.raises(ValueError, match="stage cap"):
        launch.verify_dual_canary_receipts_for_training(
            m["out_dir"], manifest=m, synthetic=True, gross_elapsed_seconds=600,
            shutdown_margin_seconds=30, kill_timeout_seconds=5)


def _b2_dispatch(tmp_path, monkeypatch, *, veto=None, missing=None, g_audit=4.97):
    """Settle signed ledgers with explicit B2 caps and a two-card clock through both fits."""
    m, _, _ = _b2_inputs(tmp_path, monkeypatch)
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), True, None)
    campaign.manifest, campaign.out = m, Path(m["out_dir"])
    cert = m["cpu_certificate_sha256"]
    campaign.registry = proto.RouteCC2cCampaignRegistry(m["registry_dir"], cpu_certificate_sha256=cert)
    campaign.body.update(shutdown_margin_seconds=30, kill_timeout_seconds=5)
    campaign.acquire = campaign.check_time = lambda: None
    now, campaign.dispatched = 0, []
    campaign.allocation_elapsed = lambda: now
    monkeypatch.setattr(proto.training, "rank", lambda: 0)
    monkeypatch.setattr(proto, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(runner, "_terminals", lambda *a, **kw: (
        {c: dict(adapter_sha256=("b" if c == "H" else "d") * 64) for c in CELLS}, []))

    def ledger_for(out, cell, manifest, synthetic):
        return proto.RouteCC2cLedger(runner._artifact(out, cell, "gpu_hours"), cell=cell,
                                     synthetic=synthetic, stage_caps=manifest["caps"][cell])

    # The direct fixture uses explicit caps, unlike the frozen synthetic worker CLI.
    monkeypatch.setattr(launch, "_ledger", ledger_for)

    def stage(cell, name):
        nonlocal now
        campaign.dispatched.append((cell, name))
        if name == "train_audit":
            raise launch._Stop("audit dispatched")
        campaign.active = dict(cell=cell, stage=name)
        ledger = ledger_for(campaign.out, cell, m, True)
        with ledger.stage(name, registry=campaign.registry, cpu_certificate_sha256=cert, world_size=2,
                          source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                          source_adapter_sha256=proto.C2C_CELL_CONFIG[cell]["source_adapter_sha256"]) as ticket:
            now += {"H": dict(canary=360, train=2700), "G": dict(canary=504, train=3420)}[cell][name]
            meta = dict(nvml_peak_bytes=0, overflow_skips=0, adapter_sha256=("b" if cell == "H" else "d") * 64,
                        inference_config=proto.C2C_INFERENCE_CONFIG,
                        **proto.C2C_PROVENANCE)
            if name == "canary":
                meta.update(repricing_passed=cell != veto or bool(missing),
                            **_dispatch_fields(cell, 1.5 if cell == "H" else 1.8,
                                               3.8 if cell == "H" else g_audit, .20 if cell == "H" else .28))
                if cell == veto and missing:
                    del meta[missing]
            else:
                meta["completed_updates"] = 528
            receipt = dict(protocol=m["protocol"], job_id=m["job_id"], cell=cell, stage=name, synthetic=True,
                           stage_caps=ledger.caps, schedule=proto.ROUTE_C_C2C_SCHEDULE, world_size=2,
                           hardware_profile=ticket["hardware_profile"], ledger_id=ticket["ledger_id"],
                           implementation_files_sha256=m["implementation_files_sha256"],
                           cpu_certificate_sha256=cert, **meta)
            digest = _write(runner._artifact(campaign.out, cell, name + "_receipt"),
                            proto.sign_c2c_receipt(receipt, ledger.key_path))
            if name == "canary":
                _write(runner._artifact(campaign.out, cell, "canary_report"), receipt)
            ticket["metadata"] = dict(meta, receipt_sha256=digest)
        campaign.authenticate(cell, name)
        campaign.active = None

    campaign.stage = stage
    return campaign


@pytest.mark.parametrize("cell,missing", [("H", None), ("G", None), ("H", "overflow_skips"),
                                          ("G", "canary_audit_integrity_errors")])
def test_option_b2_canary_veto_stops_and_quarantines(tmp_path, monkeypatch, cell, missing):
    campaign = _b2_dispatch(tmp_path, monkeypatch, veto=cell, missing=missing)
    with pytest.raises(ValueError, match=f"{missing}|Invalid C2c canary repricing" if missing else "repricing failed"):
        campaign.execute()
    assert campaign.dispatched == list(launch.AUTHORIZED_STAGE_SEQUENCE[:1 if cell == "H" else 2])
    assert not campaign.quarantine()
    paths = launch._stage_outputs(campaign.out, cell, "canary")
    assert {Path(a["path"]) for a in campaign.body["quarantined_artifacts"]} == {
        campaign.out / launch._QUARANTINE / f"{cell}_canary" / p.name for p in paths}
    assert all(not p.exists() for p in paths)
    if cell == "G":
        assert all(p.exists() for p in launch._stage_outputs(campaign.out, "H", "canary"))


@pytest.mark.parametrize("audit", [4.97, 4.970000001, 4.98])
def test_option_b2_g_residual_after_training_before_audit_dispatch(tmp_path, monkeypatch, audit):
    campaign = _b2_dispatch(tmp_path, monkeypatch, g_audit=audit)
    fits = audit == 4.97
    with pytest.raises(launch._Stop) if fits else pytest.raises(ValueError, match="G arm"):
        campaign.execute()
    assert campaign.totals["G"] == Decimal("2.18")
    assert campaign.dispatched == list(launch.AUTHORIZED_STAGE_SEQUENCE[:5 if fits else 4])


@pytest.mark.parametrize("spent,limit", [("1.5", "5.35"), ("2.18", "4.97")])
def test_option_b2_g_watchdog_reserves_cancellation(tmp_path, monkeypatch, spent, limit):
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), True, None)
    campaign.out, campaign.lease = tmp_path, dict(lease_id="test")
    campaign.manifest = dict(caps=launch.AMENDED_OPTION_B2_STAGE_CAPS_EXACT)
    campaign.seconds_per_hour = Decimal(1800)
    campaign.totals["G"] = Decimal(spent)
    monkeypatch.setattr(campaign, "check_time", lambda: Decimal("9000"))
    monkeypatch.setattr(campaign, "persist", lambda: None)

    def dispatched(**command):
        assert command["command"] == "RUN_STAGE"
        raise launch._Stop("dispatched")

    monkeypatch.setattr(campaign, "broadcast", dispatched)
    with pytest.raises(launch._Stop):
        campaign.stage("G", "train_audit")
    assert Decimal(campaign.active["effective_stage_cap_gpu_h"]) == Decimal(limit)
    assert campaign.stage_deadline == 9000 + Decimal(limit) * 1800 - 5


def test_option_b2_combined_gate_reserves_shutdown_once(tmp_path, monkeypatch):
    campaign = _b2_dispatch(tmp_path, monkeypatch)
    for cell in CELLS:
        campaign.stage(cell, "canary")
    projected = Decimal("1.5") + Decimal("3.8") + Decimal("1.8") + Decimal("4.97")
    remaining = Decimal("23628.034630") - projected * 1800

    def gate(seconds):
        return launch.verify_dual_canary_receipts_for_training(
            campaign.out, manifest=campaign.manifest, synthetic=True, gross_elapsed_seconds=seconds,
            shutdown_margin_seconds=30, kill_timeout_seconds=5)

    assert Decimal(gate(remaining - Decimal(".00001"))["projected_gpu_h"]) == projected
    with pytest.raises(ValueError, match="watchdog"):
        gate(remaining + Decimal(".00001"))
    with pytest.raises(ValueError, match="gross"):
        gate(remaining + 36)


def _r3_timeout(campaign):
    """Create B2's historical signed evidence without running a worker or using R4 repricing."""
    m, out = campaign.manifest, campaign.out
    lease = proto.JobLifetimeReservationSupervisor(m["lease_path"]).acquire(m["job_id"], os.getpid(), [45, 46])
    campaign.body.update(status="stage_failed", lease_id=lease["lease_id"], worker_pids=lease["worker_pids"])
    for cell, stage, start, stop in (("H", "canary", 0, 180), ("G", "canary", 180, 360),
                                     ("H", "train", 360, 3600)):
        ok = stage == "canary"
        campaign.body["stages"].append(dict(cell=cell, stage=stage, status="completed" if ok else "failed",
                                            start_mono=str(start), end_mono=str(stop), published_success=ok))
    for cell in CELLS:
        ledger = launch._ledger(out, cell, m, True)
        proto._create_receipt_key(ledger.key_path)
        uid = f"r3-{cell}"
        binding = dict(synthetic=True, world_size=2, inference_config=proto.C2C_INFERENCE_CONFIG,
                       hardware_profile=dict(host="synthetic", world_size=2, synthetic=True),
                       source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                       source_adapter_sha256=proto.C2C_CELL_CONFIG[cell]["source_adapter_sha256"],
                       implementation_files_sha256=m["implementation_files_sha256"],
                       cpu_certificate_sha256=m["cpu_certificate_sha256"])
        meta = dict(repricing_passed=True, canary_audit_integrity_errors=0, overflow_skips=0,
                    train_proj_gpu_h=1.5, train_audit_proj_gpu_h=3.856 if cell == "H" else 3.819,
                    adapter_sha256=("b" if cell == "H" else "d") * 64, **proto.C2C_PROVENANCE)
        body = dict(protocol=m["protocol"], stage="canary", cell=cell, lease_id=lease["lease_id"],
                    ledger_id=uid, schedule=proto.ROUTE_C_C2C_SCHEDULE, stage_caps=ledger.caps,
                    launch_manifest_sha256=campaign.body["manifest_sha256"], **binding, **meta)
        receipt, report = launch._stage_outputs(out, cell, "canary")
        digest = _write(receipt, proto.sign_c2c_receipt(body, ledger.key_path))
        _write(report, dict(body, receipt_file_sha256=digest, wall_seconds=180, gpu_hours=.1, gpu_hours_exact="0.1"))
        events = [dict(stage="canary", status="completed", pre_reservation_validation_seconds=0, wall_seconds=180,
                       gpu_hours=.1, gpu_hours_exact="0.1", metadata=dict(meta, receipt_sha256=digest))]
        if cell == "H":
            events.append(dict(stage="train", status="failed", pre_reservation_validation_seconds=0,
                               wall_seconds=3240, gpu_hours=1.8, gpu_hours_exact="1.8"))
        for i, event in enumerate(events):
            stage = event["stage"]
            _write(ledger.marker_paths[stage], ledger._marker(uid, events[:i], stage))
        _write(ledger.path, ledger._snapshot(uid, binding, events))


def _r4_inputs(root, monkeypatch, *, job_id="t300004", **kwargs):
    for name in launch._SCHEDULER_JOB_VARS:
        monkeypatch.delenv(name, raising=False)
    with monkeypatch.context() as previous:
        _use_historical_closure(previous)
        m, path, pin = _b2_inputs(root / "run3", previous, job_id="t246088")
        previous.setattr(launch._Campaign, "execute", _r3_timeout)
        assert _b2_launch(path, pin, m) == 1
    outer = _outer(m)
    assert outer["status"] == "stage_failed" and "ledger_errors" not in outer
    final = launch.finalize_post_release_reconciliation(
        m["out_dir"], lease_path=m["lease_path"], lease_id=outer["lease_id"], is_pid_alive=lambda _: False,
        is_allocation_active=lambda _: False, allocation_wall_seconds=Decimal("2.034887919") * 1800)
    assert final["combined_c2c_gross_gpu_h"] == "2.288757569"
    r1, r2 = m["archived_prior_attempts"]
    return _inputs(root, amendment="option_r4_opt", job_id=job_id,
                   prior_out_dir=r1["prior_out_dir"], prior_lease_path=r1["prior_lease_path"],
                   prior_run2_out_dir=r2["prior_out_dir"], prior_run2_lease_path=r2["prior_lease_path"],
                   prior_run3_out_dir=m["out_dir"], prior_run3_lease_path=m["lease_path"], **kwargs)


def _r4_launch(path, pin, m, **kwargs):
    args = dict(synthetic=True, out_dir=m["out_dir"], amendment="option_r4_opt", expected_job_id=m["job_id"],
                consumption_marker_path=m["consumption_marker_path"], **m["timing_reserves"])
    return launch.run_c2c_campaign(path, pin, **(args | kwargs))


def test_r4_opt_archive_chain_reserve_and_inference_pins(tmp_path, monkeypatch):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    assert launch.validate_c2c_launch_manifest(path, pin, synthetic=True) == m
    launch._authenticate_r4_opt_archives(m, True)
    assert m["amendment_id"] == "c2c_v1_r4_opt_audit_batch12"
    assert [r["task_id"] for r in m["archived_prior_attempts"]] == ["t246043", "t246081", "t246088"]
    assert m["idle_reservation_adjustment"] == dict(
        archived_task_debit_gpu_h="2.288757569", idle_reservation_adjustment_gpu_h="0.206694000",
        archived_idle_holds_gpu_h={"t246043": "0.045609082", "t246081": "0.052000162", "t246088": "0.109083774"},
        archived_prior_debit_gpu_h="2.495451569")
    limits = dict(carry_in_gpu_h="54.222579194", archived_prior_debit_gpu_h="2.495451569",
                  effective_carry_in_gpu_h="56.718030763", gross_hard_cap_gpu_h="10.904548431",
                  combined_gross_hard_cap_gpu_h="13.400000000", cumulative_ceiling_gpu_h="67.650000000")
    assert {key: m[key] for key in limits} == limits
    assert m["caps"] == {
        "H": dict(canary="0.250000000", train="2.750000000", train_audit="2.400000000", total="5.350000000"),
        "G": dict(canary="0.250000000", train="2.850000000", train_audit="2.400000000", total="5.450000000")}
    slack = Decimal(m["gross_hard_cap_gpu_h"]) - sum(Decimal(row["total"]) for row in m["caps"].values())
    assert slack * 1800 - sum(Decimal(v) for v in m["timing_reserves"].values()) == Decimal("153.1871758")
    assert m["expected_gpu_model"] == "RTX 3080 Ti"
    assert m["inference_config"] == proto.C2C_INFERENCE_CONFIG
    assert m["decoder_helper_files_sha256"] == {
        rel: sha256((DOCS.parents[1] / rel).read_bytes()).hexdigest() for rel in proto.C2C_DECODER_HELPER_PATHS}
    assert not Path(m["consumption_marker_path"]).exists()
    idle = m["idle_reservation_adjustment"]
    changes = [dict(inference_config=dict(m["inference_config"], audit_batch_size=4)),
               dict(decoder_helper_files_sha256={}), dict(launcher_sha256="0" * 64),
               dict(archived_prior_attempts=m["archived_prior_attempts"][::-1]),
               dict(archived_prior_debit_gpu_h="2.288757569"), dict(gross_hard_cap_gpu_h="10.904548432")]
    for key in idle:
        changes.append(dict(idle_reservation_adjustment=dict(idle, **{key: "0"})))
    for change in changes:
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, dict(m, **change)), synthetic=True)


def test_r4_opt_cli_build_and_invalid_amendment_still_consume(tmp_path, monkeypatch):
    hashes = ["a" * 64, "b" * 64]
    m, _, _ = _r4_inputs(tmp_path, monkeypatch, expected_gpu_uuid_sha256s=hashes)
    r1, r2, r3 = m["archived_prior_attempts"]
    path = tmp_path / "from-cli.json"
    common = ["--synthetic", "--manifest", str(path), "--job-id", m["job_id"], "--out-dir", m["out_dir"],
              "--consumption-marker", m["consumption_marker_path"]]
    assert launch.main([
        "build-manifest", *common, "--amendment", "option_r4_opt", "--datasets-dir", m["datasets_dir"],
        "--lease-path", m["lease_path"], "--campaign-id", m["campaign_id"], "--gpu-indices", "0", "1",
        "--prior-out-dir", r1["prior_out_dir"], "--prior-lease-path", r1["prior_lease_path"],
        "--prior-run2-out-dir", r2["prior_out_dir"], "--prior-run2-lease-path", r2["prior_lease_path"],
        "--prior-run3-out-dir", r3["prior_out_dir"], "--prior-run3-lease-path", r3["prior_lease_path"],
        "--expected-gpu-uuid-sha256s", *reversed(hashes)]) == 0
    assert _load(path) == m and not Path(m["consumption_marker_path"]).exists()
    assert launch.main(["launch", *common, "--amendment", "option_r4", "--pin-path", str(_pin(path, m))]) == 1
    assert _outer(m)["status"] == "preflight_failed" and Path(m["consumption_marker_path"]).is_file()


@pytest.mark.parametrize("amendment", ["option_r4_opt", "option_b2"])
@pytest.mark.parametrize("fault", ["omitted_out_dir", "bare_marker", "invalid_timeout"])
def test_single_use_cli_parse_failure_consumes_before_retry(tmp_path, monkeypatch, amendment, fault):
    inputs = _r4_inputs if amendment == "option_r4_opt" else _b2_inputs
    m, path, pin = inputs(tmp_path, monkeypatch)
    marker = Path(m["consumption_marker_path"])
    start = launch._epoch() - 10
    args = ["launch", "--amendment", amendment, "--consumption-marker"]
    if fault != "bare_marker":
        args.append(str(marker))
    if fault == "invalid_timeout":
        args.extend(["--kill-timeout-seconds", "5s"])
    if fault != "omitted_out_dir":
        args.extend(["--out-dir", m["out_dir"]])
    # Even flags following the parse error must survive for metering.
    args.extend(["--manifest-path", str(path), "--pin-path", str(pin), "--synthetic",
                 "--job-id=" + m["job_id"], "--allocation-start-epoch", str(start)])
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    assert launch.main(args) == 1
    outer = _outer(m)
    consumed = _load(marker)
    assert outer["status"] == "preflight_failed" and outer["synthetic"] is True
    assert {"bare_marker": "--consumption-marker", "omitted_out_dir": "--out-dir",
            "invalid_timeout": "--kill-timeout-seconds"}[fault] in outer["error"]
    assert outer["consumption_marker_path"] == str(marker) and Decimal(outer["allocation_start_epoch"]) == start
    assert consumed["job_id"] == m["job_id"] and consumed["amendment_id"] == m["amendment_id"]
    assert consumed["out_dir"] == m["out_dir"] and consumed["pin_path"] == str(pin)
    retry = dict(m, out_dir=str(tmp_path / "retry"))
    run = _r4_launch if amendment == "option_r4_opt" else _b2_launch
    assert run(path, _pin(path, retry), retry) == 1
    assert marker.name in _outer(retry)["error"] and _load(marker) == consumed and not calls


@pytest.mark.parametrize("amendment", ["option_r4_opt", "option_b2"])
def test_single_use_wrong_marker_directory_consumes_canonical_before_retry(tmp_path, monkeypatch, amendment):
    inputs = _r4_inputs if amendment == "option_r4_opt" else _b2_inputs
    m, path, pin = inputs(tmp_path, monkeypatch)
    marker = Path(m["consumption_marker_path"])
    wrong = tmp_path / "wrong_dir" / marker.name
    calls = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: calls.append(campaign))
    args = ["launch", "--synthetic", "--amendment", amendment, "--manifest", str(path),
            "--pin-path", str(pin), "--job-id", m["job_id"], "--out-dir", m["out_dir"]]
    assert launch.main([*args, "--consumption-marker", str(wrong)]) == 1
    outer = _outer(m)
    assert outer["status"] == "preflight_failed" and "mismatched preflight" in outer["error"]
    assert outer["consumption_marker_path"] == str(marker) and not wrong.exists()
    consumed = marker.read_bytes()
    assert json.loads(consumed)["out_dir"] == m["out_dir"]

    retry = dict(m, out_dir=str(tmp_path / "retry"))
    run = _r4_launch if amendment == "option_r4_opt" else _b2_launch
    assert run(path, _pin(path, retry), retry) == 1
    assert marker.name in _outer(retry)["error"] and marker.read_bytes() == consumed and not calls


@pytest.mark.parametrize("declaration", ["cli", "marker_only", "amendment_only", "stale_marker"])
def test_r4_opt_stale_b2_manifest_cannot_redirect_consumption(tmp_path, monkeypatch, declaration):
    m, path, _ = _r4_inputs(tmp_path, monkeypatch)
    stale = tmp_path / "run3" / "launch.json"
    b2 = _load(stale)
    assert b2["amendment_id"] == launch.AMENDED_OPTION_B2_AMENDMENT_ID
    prior_marker = Path(b2["consumption_marker_path"])
    prior = prior_marker.read_bytes()
    marker = Path(m["consumption_marker_path"])
    if declaration == "cli":
        assert launch.main(["launch", "--amendment", "option_r4_opt", "--consumption-marker", str(marker),
                            "--manifest", str(stale), "--pin-path", str(stale.with_suffix(".sha256")),
                            "--synthetic", "--job-id", m["job_id"], "--out-dir", m["out_dir"]]) == 1
    else:
        options = {"marker_only": dict(amendment=None), "amendment_only": dict(consumption_marker_path=None),
                   "stale_marker": dict(consumption_marker_path=prior_marker)}[declaration]
        assert _r4_launch(stale, stale.with_suffix(".sha256"), m, **options) == 1
    outer = _outer(m)
    assert outer["status"] == "preflight_failed" and "amendment differs" in outer["error"]
    consumed = _load(marker)
    assert consumed["amendment_id"] == outer["amendment_id"] == m["amendment_id"]
    assert consumed["manifest_path"] == str(stale) and prior_marker.read_bytes() == prior
    retry = dict(m, out_dir=str(tmp_path / "retry"))
    assert _r4_launch(path, _pin(path, retry), retry) == 1
    assert marker.name in _outer(retry)["error"] and _load(marker) == consumed


@pytest.mark.parametrize("fault", [
    "r1", "r2", "outer", "post", "marker", "h_receipt", "g_receipt", "h_report", "g_report", "h_ledger", "g_ledger",
    "active", "train_receipt", "checkpoint", "h_key", "outer_key", "g_key", "h_status", "g_status", "g_binding",
])
def test_r4_opt_rejects_damaged_archive_before_dispatch(tmp_path, monkeypatch, fault):
    m, path, _ = _r4_inputs(tmp_path, monkeypatch)
    r1, r2, r3 = m["archived_prior_attempts"]
    out, lease = Path(r3["prior_out_dir"]), Path(r3["prior_lease_path"])
    train, checkpoint = launch._stage_outputs(out, "H", "train")
    targets = dict(r1=Path(r1["prior_out_dir"]) / launch.AMENDMENT_MARKER,
                   r2=Path(r2["quarantined_h_canary_report_path"]), outer=out / launch.OUTER_RECEIPT,
                   post=out / launch.POST_RELEASE_RECEIPT, marker=Path(r3["option_b2_consumed_marker_path"]),
                   outer_key=out / launch.OUTER_KEY)
    for cell in CELLS:
        prefix = cell.lower()
        targets[f"{prefix}_receipt"], targets[f"{prefix}_report"] = launch._stage_outputs(out, cell, "canary")
        targets[f"{prefix}_ledger"] = runner._artifact(out, cell, "gpu_hours")
        targets[f"{prefix}_key"] = out / proto.c2c_filename(cell, "receipt_key.hex")
    if fault == "active":
        _write(lease, dict(_load(lease), status="active"))
    elif fault == "train_receipt":
        train.touch()
    elif fault == "checkpoint":
        checkpoint.mkdir(parents=True)
    elif fault in ("h_status", "g_status", "g_binding"):
        # Update the signature and byte pin to isolate event history and linkage.
        prefix = fault[0]
        ledger = targets[f"{prefix}_ledger"]
        state = _load(ledger)
        del state["receipt_sha256"], state["hmac_sha256"]
        if fault == "g_binding":
            state["events"][0]["metadata"]["receipt_sha256"] = "d" * 64
        else:
            state["events"][-1]["status"] = "completed" if prefix == "h" else "failed"
        r3[f"{prefix}_ledger_file_sha256"] = _write(
            ledger, proto.sign_c2c_receipt(state, targets[f"{prefix}_key"]))
    elif fault.endswith("_key"):
        targets[fault].write_text("0" * 64)
    else:
        targets[fault].write_bytes(targets[fault].read_bytes() + b" ")
    attempts = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: attempts.append(campaign))
    assert _r4_launch(path, _pin(path, m), m) == 1
    assert _outer(m)["status"] == "preflight_failed" and not attempts


@pytest.mark.parametrize("fault", ["unreadable_pin", "malformed", "malformed_id", "malformed_archive", "omitted",
                                   "mistyped_marker", "mistyped_amendment", "misspelled_flag", "pre_entry", "early_stop"])
def test_r4_opt_consumes_once_before_entry_and_across_destinations(tmp_path, monkeypatch, fault):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    marker = launch.canonical_option_r4_opt_consumption_marker(m["archived_prior_attempts"][2]["prior_out_dir"])
    assert str(marker) == m["consumption_marker_path"] and marker.name == "c2c_option_r4_opt_amendment_consumed.json"
    options = {}
    if fault == "unreadable_pin":
        pin.unlink()
    elif fault == "malformed":
        path.write_text("{")
    elif fault == "malformed_id":
        _pin(path, dict(m, amendment_id=[]))
    elif fault == "malformed_archive":
        r1, r2, r3 = m["archived_prior_attempts"]
        wrong = dict(r3, prior_out_dir=str(tmp_path / "wrong" / "out"))
        _pin(path, dict(m, archived_prior_attempts=[r1, r2, wrong]))
    elif fault == "omitted":
        options.update(amendment=None, consumption_marker_path=None)
    elif fault == "mistyped_marker":
        options.update(consumption_marker_path=tmp_path / "typo.json")
    elif fault == "mistyped_amendment":
        options.update(amendment="option_b2")
    elif fault == "pre_entry":
        Path(m["out_dir"]).touch()
    entered, calls = [], []
    enter = launch._Campaign.enter

    def observe(campaign, *args):
        entered.append(marker.exists())
        return enter(campaign, *args)

    def stop(campaign):
        calls.append(campaign.out)
        raise RuntimeError("early stop")

    monkeypatch.setattr(launch._Campaign, "enter", observe)
    monkeypatch.setattr(launch._Campaign, "execute", stop)
    if fault == "misspelled_flag":
        assert launch.main(["launch", "--manifest", str(path), "--pin-path", str(pin), "--out-dir", m["out_dir"],
                            "--job-id", m["job_id"], "--synthetic", "--amendment", "option_r4_opt",
                            "--consumption-markr", str(marker)]) == 1
    else:
        assert _r4_launch(path, pin, m, **options) == 1
    assert entered == [True]
    consumed = marker.read_bytes()
    assert json.loads(consumed)["job_id"] == m["job_id"]
    if fault != "pre_entry":
        outer = _outer(m)
        assert outer["status"] == "preflight_failed" and not outer["worker_pids"]
        assert outer["consumption_marker_sha256"] == sha256(consumed).hexdigest()
    retry = dict(m, out_dir=str(tmp_path / "retry"), registry_dir=str(tmp_path / "retry_registry"),
                 lease_path=str(tmp_path / "retry.json"), job_id="t300005", campaign_id="retry")
    assert _r4_launch(path, _pin(path, retry), retry) == 1
    assert _outer(retry)["status"] == "preflight_failed" and marker.read_bytes() == consumed
    assert not Path(retry["registry_dir"]).exists()
    assert calls == ([Path(m["out_dir"])] if fault == "early_stop" else [])


def test_r4_opt_production_certificate_and_device_identity(tmp_path, monkeypatch):
    _use_historical_closure(monkeypatch, R4_CERT)
    inventory = {i: (f"fixture-card-{i}", "NVIDIA GeForce RTX 3080 Ti") for i in (0, 1)}
    hashes = sorted(sha256(card.encode("ascii")).hexdigest() for card, _ in inventory.values())
    m, path, pin = _inputs(tmp_path, synthetic=False, amendment="option_r4_opt",
                           prior_out_dir=tmp_path / "r1", prior_lease_path=tmp_path / "r1.json",
                           prior_run2_out_dir=tmp_path / "r2", prior_run2_lease_path=tmp_path / "r2.json",
                           prior_run3_out_dir=tmp_path / "r3", prior_run3_lease_path=tmp_path / "r3.json",
                           expected_gpu_uuid_sha256s=hashes)
    for folder in m["source_adapters"].values():
        Path(folder).mkdir()
        (Path(folder) / "adapter.pt").touch()
        (Path(folder) / "xpsr96_adapter.json").touch()
    assert m["expected_gpu_uuid_sha256s"] == hashes
    assert all(card not in path.read_text() for card, _ in inventory.values())
    run3 = m["archived_prior_attempts"][-1]
    assert run3["task_id"] == "t246088" and run3["lease_id"] == "7d81cb20804841d2a125d925a053054f"
    # The preserved R4 closure still validates against its original certificate.
    assert m["cpu_certificate_sha256"] == launch.PUBLISHED_C2C_R4_CERTIFICATE_SHA256
    assert launch.validate_c2c_launch_manifest(path, pin) == m
    with monkeypatch.context() as unpinned:
        unpinned.setattr(launch, "PUBLISHED_C2C_R4_CERTIFICATE_SHA256", None)
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, pin)
    with monkeypatch.context() as old:
        _use_historical_closure(old)
        old.setattr(launch, "PUBLISHED_C2C_R4_CERTIFICATE_SHA256", launch.PUBLISHED_C2C_R3_CERTIFICATE_SHA256)
        (Path(m["datasets_dir"]) / CERT).write_bytes((DOCS / R3_CERT).read_bytes())
        stale = dict(m, cpu_certificate_sha256=launch.PUBLISHED_C2C_R3_CERTIFICATE_SHA256,
                     implementation_files_sha256=proto.current_c2c_implementation_files_sha256())
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, stale))
    (Path(m["datasets_dir"]) / CERT).write_bytes((DOCS / R4_CERT).read_bytes())
    _pin(path, m)
    for changes in (dict(expected_gpu_uuid_sha256s=[]), dict(expected_gpu_uuid_sha256s=[hashes[0]] * 2),
                    dict(caps=dict(m["caps"], H=dict(m["caps"]["H"], train="2.750000001"))),
                    dict(archived_prior_attempts=[*m["archived_prior_attempts"][:2],
                                                  dict(run3, g_ledger_file_sha256="0" * 64)])):
        with pytest.raises(ValueError):
            launch.validate_c2c_launch_manifest(path, _pin(path, dict(m, **changes)))
    published = tmp_path / "published.json"
    published.write_bytes((DOCS / R3_CERT).read_bytes())
    monkeypatch.setattr(runner, "_PUBLISHED_C2C_CERTIFICATE", published)
    with pytest.raises(ValueError):
        launch.validate_c2c_launch_manifest(path, _pin(path, m))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr(launch, "_nvml_inventory", lambda timeout: inventory)
    assert launch._worker_environment(m, False)["CUDA_VISIBLE_DEVICES"] == "fixture-card-0,fixture-card-1"
    for card in (("substitute", inventory[1][1]), (inventory[1][0], "RTX 2080 Ti")):
        inventory[1] = card
        with pytest.raises(ValueError):
            launch._worker_environment(m, False)


@pytest.mark.parametrize("debit,gross_ok,ceiling_ok", [
    ("10.904548431", True, True), ("10.904548432", False, True),
    ("10.931969237", False, True), ("10.931969238", False, False),
])
def test_r4_opt_exact_allocation_and_cumulative_boundaries(debit, gross_ok, ceiling_ok):
    record = launch.reconcile_c2c_allocation(
        continuous_allocation_seconds=Decimal(debit) * 1800, stages=[], world_size=2, inner_ledger_sum_gpu_h=0,
        amendment_id=launch.AMENDED_OPTION_R4_OPT_AMENDMENT_ID, archived_prior_debit_gpu_h="2.495451569",
        gross_hard_cap_gpu_h="10.904548431", cumulative_ceiling_gpu_h="67.650000000")
    assert record["reconciled_gpu_h"] == Decimal(debit)
    assert record["combined_c2c_gross_gpu_h"] == Decimal(debit) + Decimal("2.495451569")
    assert record["reconciled_cumulative_gpu_h"] == Decimal(debit) + Decimal("56.718030763")
    assert record["within_gross_cap"] is record["within_combined_gross_cap"] is gross_ok
    assert record["within_cumulative_ceiling"] is ceiling_ok


def test_r4_opt_dual_gate_recomputes_both_stressed_charges_and_all_counters(tmp_path, monkeypatch):
    m, _, _ = _r4_inputs(tmp_path, monkeypatch)
    projections = dict.fromkeys(CELLS, (1.50, 1.92))

    def gate(elapsed=0, margin=0):
        return launch.verify_dual_canary_receipts_for_training(
            m["out_dir"], manifest=m, synthetic=True, gross_elapsed_seconds=elapsed, shutdown_margin_seconds=margin)

    _canaries(m, projections=projections, stressed=True)
    projected = (Decimal("2.595") + Decimal("2.4")) * 2
    assert Decimal(gate()["projected_gpu_h"]) == projected
    remaining = (Decimal("10.904548431") - projected) * 1800
    for reserve in (0, 36):
        assert Decimal(gate(remaining - reserve, reserve)["projected_gpu_h"]) == projected
        with pytest.raises(ValueError, match="watchdog" if reserve else "gross"):
            gate(remaining - reserve + Decimal("0.000000001") * 1800, reserve)
    for raw in ((1.50, 1.920000001), (1.65, 1.8)):
        _canaries(m, projections=dict(projections, G=raw), stressed=True)
        with pytest.raises(ValueError):
            gate()
    _canaries(m, projections=projections)
    with pytest.raises(ValueError):
        gate()
    for field in ("canary_equivalence_passed", "canary_equivalence_mismatch_count", "canary_audit_integrity_errors",
                  "reference_audit_integrity_errors", "overflow_skips", "train_admit_gpu_h_exact",
                  "train_audit_admit_gpu_h_exact"):
        for side in (0, 1):
            for value in (None, False, 1, "0.000000000"):
                def change(*records):
                    if value is None:
                        del records[side][field]
                    else:
                        records[side][field] = value
                _canaries(m, projections=projections, stressed=True, change=change)
                with pytest.raises(ValueError):
                    gate()
    # An internally consistent but understated pair of signed admissions is still invalid.
    def understated(receipt, meta):
        for record in (receipt, meta):
            record.update(train_admit_gpu_h_exact="1.500000000", train_audit_admit_gpu_h_exact="1.920000000")

    _canaries(m, projections=projections, stressed=True, change=understated)
    with pytest.raises(ValueError):
        gate()


def test_r4_opt_rechecks_stressed_residual_after_h_training(tmp_path, monkeypatch):
    m, _, _ = _r4_inputs(tmp_path, monkeypatch)
    out = Path(m["out_dir"])
    _canaries(m, projections=dict.fromkeys(CELLS, (1.5, 1.92)), stressed=True)
    ledger = launch._ledger(out, "H", m, True)
    state = _load(ledger.path)
    del state["receipt_sha256"], state["hmac_sha256"]
    state["events"][0]["gpu_hours_exact"] = "0.25"
    for cost, fits in (("2.700000000", True), ("2.700000001", False)):
        train = dict(stage="train", status="completed", gpu_hours_exact=cost)
        settled = dict(state, events=[*state["events"], train], total_spent_exact=str(Decimal(".25") + Decimal(cost)))
        _write(ledger.path, proto.sign_c2c_receipt(settled, ledger.key_path))
        with nullcontext() if fits else pytest.raises(ValueError, match="H arm"):
            gate = launch.verify_dual_canary_receipts_for_training(
                out, manifest=m, synthetic=True, gross_elapsed_seconds=0,
                remaining_stages=launch.AUTHORIZED_STAGE_SEQUENCE[3:])
            assert Decimal(gate["projected_gpu_h"]) == Decimal("7.395")


@pytest.mark.parametrize("scenario", ["paired", "token_diff"])
def test_r4_opt_matched_gloo_requires_replay_and_released_lease(tmp_path, monkeypatch, scenario):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    _inject_worker_fixture(monkeypatch, scenario)
    result = _r4_launch(path, pin, m, poll_interval_seconds=.02)
    outer, out = _outer(m), Path(m["out_dir"])
    assert outer["idle_reservation_adjustment"] == m["idle_reservation_adjustment"]
    assert outer["archived_prior_attempts"] == m["archived_prior_attempts"]
    if scenario == "token_diff":
        assert result == 1 and outer["status"] == "stage_failed" and outer["trigger"] == "rank_failure"
        assert [(stage["cell"], stage["stage"]) for stage in outer["stages"]] == [("H", "canary")]
        folder = out / launch._QUARANTINE / "H_canary"
        report = _load(runner._artifact(folder, "H", "canary_report"))
        assert report["canary_replay_mismatch_count"] == 1 and not report["repricing_passed"]
        assert not any(path.exists() for cell in CELLS for path in launch._stage_outputs(out, cell, "train"))
        return
    assert result == 0 and outer["status"] == "completed"
    assert [(stage["cell"], stage["stage"]) for stage in outer["stages"]] == list(launch.AUTHORIZED_STAGE_SEQUENCE)
    assert len(set(outer["worker_pids"])) == 2 and outer["worker_returncodes"] == [0, 0]
    for cell in CELLS:
        report = _load(runner._artifact(out, cell, "canary_report"))
        assert report["canary_replay_rows_compared"] == report["canary_replay_pass1_rows"] == report["audit_rows"] == 96
        assert report["canary_replay_passed"] and report["repricing_passed"]
        meta = _load(runner._artifact(out, cell, "gpu_hours"))["events"][0]["metadata"]
        for key in ("canary_replay_passed", "canary_replay_mismatch_count", "canary_audit_integrity_errors",
                    "canary_replay_slower_seconds", "audit_seconds", "canary_admit_gpu_h_exact",
                    "train_admit_gpu_h_exact", "train_audit_admit_gpu_h_exact", "total_admit_gpu_h_exact"):
            assert meta[key] == report[key]
    with pytest.raises(ValueError, match="Missing post-release"):
        launch.verify_completed_c2c_campaign(out, synthetic=True)
    lease = Path(m["lease_path"])
    active = lease.read_bytes()
    released = []
    final = launch.finalize_c2c_scheduler_allocation(
        out, job_id=m["job_id"], lease_path=lease, lease_id=outer["lease_id"],
        is_pid_alive=lambda _: False, is_allocation_active=lambda _: not released, gpu_process_probe=lambda: [],
        release_node_fn=released.append, allocation_wall_seconds="900", exclusive_reservation_seconds="1800")
    assert released == [m["job_id"]]
    assert final["final_cumulative_gpu_h"] == "57.718030763"
    assert launch.verify_completed_c2c_campaign(out, synthetic=True) == outer["pair_evaluation"]
    lease.write_bytes(active)
    with pytest.raises(ValueError, match="released C2c lease"):
        launch.verify_completed_c2c_campaign(out, synthetic=True)


@pytest.mark.parametrize("scenario, trigger", [("skew", "stalled_peer"), ("foreign", "foreign_process"),
                                               ("stage", "stage_cap_exceeded")])
def test_r4_opt_watchdog_before_train(tmp_path, monkeypatch, scenario, trigger):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch, shutdown_margin_seconds=TIMING["shutdown_margin_seconds"],
                              kill_timeout_seconds=TIMING["kill_timeout_seconds"])
    if scenario == "stage":
        m["caps"]["H"].update(canary="0.001990", total="5.150000000")
        _pin(path, m)
    _inject_worker_fixture(monkeypatch, scenario)
    directory = Path(m["out_dir"]) / "heartbeats" / "H_canary"

    def probe(indices, allowed):
        if scenario == "foreign" and all((directory / f"decoding_{r}").exists() for r in range(2)):
            return [887766]
        return []

    assert _r4_launch(path, pin, m, foreign_process_probe=probe, **TIMING) == 1
    outer = _outer(m)
    stage, = outer["stages"]
    assert stage["trigger"] == outer["trigger"] == trigger and not stage["published_success"]
    assert not outer["unreaped_pids"] and _load(Path(m["lease_path"]))["status"] == "active"
    assert Path(m["consumption_marker_path"]).exists()


def _pending_release(tmp_path, monkeypatch):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    out, lease = Path(m["out_dir"]), Path(m["lease_path"])

    def stop(campaign):
        owner = proto.JobLifetimeReservationSupervisor(lease).acquire(m["job_id"], os.getpid(), [47, 48])
        campaign.body.update(status="stage_failed", lease_id=owner["lease_id"], worker_pids=owner["worker_pids"])

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert _r4_launch(path, pin, m) == 1
    outer = _outer(m)
    assert outer["status"] == "stage_failed" and outer["lease_id"]
    released = []
    options = dict(job_id=m["job_id"], lease_path=lease, lease_id=outer["lease_id"],
                   reserve_until_file=tmp_path / "complete.marker", marker_payload="task done\n",
                   allocation_wall_seconds="1800", exclusive_reservation_seconds="2160",
                   is_pid_alive=lambda _: False, gpu_process_probe=lambda: [], release_node_fn=released.append,
                   is_allocation_active=lambda _: not released)
    return out, options, released


@pytest.mark.parametrize("workers,status,finalize", [
    ([41], "preflight_failed", launch.finalize_post_release_reconciliation),
    ([41, 42], "failed", launch.finalize_c2c_scheduler_allocation),
])
def test_unleased_partial_worker_startup(tmp_path, monkeypatch, workers, status, finalize):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    out, lease = Path(m["out_dir"]), Path(m["lease_path"])

    def stop(campaign):
        proto.JobLifetimeReservationSupervisor(lease).acquire("other-job", 50, [51, 52])
        campaign.body.update(status=status, worker_pids=workers)

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert _r4_launch(path, pin, m) == 1
    outer = _outer(m)
    assert outer["status"] == status and outer["lease_id"] is None and not outer["stages"]
    assert outer["worker_pids"] == workers
    unrelated = lease.read_bytes()
    released = []
    options = dict(job_id=m["job_id"], lease_path=lease, lease_id=None, allocation_wall_seconds="1800",
                   exclusive_reservation_seconds="2160", is_pid_alive=lambda _: False, gpu_process_probe=lambda: [],
                   is_allocation_active=lambda _: False)
    if finalize is launch.finalize_c2c_scheduler_allocation:
        options.update(release_node_fn=released.append, is_allocation_active=lambda _: not released,
                       reserve_until_file=tmp_path / "complete.marker")
    for pid in [outer["owner_pid"], *workers]:
        with pytest.raises(ValueError):
            finalize(out, **dict(options, is_pid_alive=lambda p: p == pid))
    with pytest.raises(ValueError):
        finalize(out, **dict(options, gpu_process_probe=lambda: [88]))
    assert not released and not (out / launch.POST_RELEASE_RECEIPT).exists()
    final = finalize(out, **options)
    assert released == ([m["job_id"]] if "release_node_fn" in options else [])
    assert final == _load(out / launch.POST_RELEASE_RECEIPT) and final["lease_id"] is None
    assert Decimal(final["allocation_wall_seconds"]) == 1800
    assert Decimal(final["exclusive_reservation_seconds"]) == 2160
    assert final["final_reconciled_gpu_h"] == "1.200000000"
    assert lease.read_bytes() == unrelated


@pytest.mark.parametrize("controller_verified", [False, True])
def test_release_lease_cli_production_partial_worker_checks_gpu_idle(tmp_path, monkeypatch, controller_verified):
    m, path, pin = _production_inputs(tmp_path, monkeypatch)
    out = Path(m["out_dir"])

    def stop(campaign):
        campaign.body.update(status="preflight_failed", worker_pids=[41])

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert launch.run_c2c_campaign(path, pin, out_dir=out) == 1
    outer = _outer(m)
    assert not outer["synthetic"] and outer["lease_id"] is None and outer["worker_pids"] == [41]
    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    monkeypatch.setattr(launch, "make_allocation_active_checker", lambda *a, **kw: lambda _: False)
    monkeypatch.setattr(launch, "_scheduler_wall_seconds", lambda *_: Decimal(1800))
    calls, busy = [], {m["gpu_indices"][-1]}

    def query(name, index, count, rows):
        assert name == "nvmlDeviceGetComputeRunningProcesses_v3"
        calls.append(index)
        count._obj.value = int(index in busy)
        if index in busy:
            rows[0].pid = 88

    nvml = SimpleNamespace(library=SimpleNamespace(), handle=lambda i: i, call=query)
    monkeypatch.setattr(launch.canary, "_NVML", lambda: nullcontext(nvml))
    args = ["release-lease", "--out-dir", str(out)]
    if controller_verified:
        evidence = tmp_path / "release.json"
        record = dict(job_id=m["job_id"], scheduler_kind="scheduleurm", released=True, gpu_idle_verified=True,
                      idle_gpu_indices=m["gpu_indices"], authoritative_released_at_utc=proto._utc_now(), task_wall_seconds=1800,
                      exclusive_reservation_seconds=2160)
        _write(evidence, dict(record, evidence_sha256=proto._digest(record)))
        args.extend(["--release-evidence", str(evidence)])
        with pytest.raises(ValueError, match="Active compute processes"):
            launch.finalize_post_release_reconciliation(out, release_evidence_path=evidence,
                                                        gpu_process_probe=lambda: [88])
    else:
        with pytest.raises(RuntimeError, match="Missing NVML process query"):
            launch.main(args)
        nvml.library.nvmlDeviceGetComputeRunningProcesses_v3 = True
        with pytest.raises(ValueError, match="Active compute processes"):
            launch.main(args)
        assert calls == m["gpu_indices"]
        busy.clear()
        calls.clear()
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()
    assert launch.main(args) == 0
    assert calls == ([] if controller_verified else m["gpu_indices"])
    assert _load(out / launch.POST_RELEASE_RECEIPT)["lease_id"] is None


@pytest.mark.parametrize("mode,wall,exclusive,expected", [
    ("cli", 1, 2, (1800, 2160)), ("cli", 2400, 2700, (2400, 2700)),
    ("injected", 10, 20, (1800, 2160)), ("default", 10, 20, (1800, 2160)),
    ("combined", 1, 2, (1900, 2160)), ("default", 2400, 2, (2400, 2400)),
])
def test_unleased_production_scheduler_floors(tmp_path, monkeypatch, mode, wall, exclusive, expected):
    for name in launch._SCHEDULER_JOB_VARS:
        monkeypatch.delenv(name, raising=False)
    out, path, job = tmp_path / "out", tmp_path / "launch.json", "t300004"
    path.write_text("{")
    assert launch.run_c2c_campaign(
        path, tmp_path / "absent.sha256", out_dir=out, expected_job_id=job, amendment="option_r4_opt",
        consumption_marker_path=tmp_path / launch.OPTION_R4_OPT_CONSUMPTION_MARKER_NAME,
        allocation_start_epoch=launch._epoch() - 1) == 1
    outer = launch.verify_outer_receipt(out)
    assert not outer["synthetic"] and outer["status"] == "preflight_failed" and outer["lease_id"] is None
    marker, state, node = tmp_path / "complete.marker", tmp_path / "queue.json", "cpu-test"
    start = int(Decimal(outer["allocation_start_epoch"]))
    task = dict(id=job, status="failed", node=node, submitted_at=start - 180, started_at=start,
                finished_at=start + 1800, reserve_until_file=str(marker))
    marker.write_text(job + "\n")
    os.utime(marker, (start + 1980, start + 1980))
    _write(state, dict(tasks=[dict(id=job, status="failed", node=node)], node_reservations=[]))

    def query(script, *args, **kwargs):
        if args == ("show", job):
            return task
        if args == ("status", "--json", "--readonly"):
            return _load(state)
        assert args == ("claims", "--node", node, "--json")
        return {node: dict(ok=True, enabled=True, claims=[])}

    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    monkeypatch.setattr(launch, "_scheduleurm", query)
    script = tmp_path / "scheduler.py"
    script.touch()
    monkeypatch.setattr(launch, "_SCHEDULEURM", script)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SCHEDULER_STATE_FILE", raising=False)
    if mode != "cli":
        options = {} if mode == "default" else dict(scheduler_path=script, state_path=state, reserve_until_file=marker)
        if mode == "combined":
            record = dict(job_id=job, scheduler_kind="scheduleurm", released=True,
                          task_wall_seconds="1900", exclusive_reservation_seconds="2000",
                          authoritative_released_at_utc=proto._utc_now())
            options["release_evidence_path"] = tmp_path / "release.json"
            _write(options["release_evidence_path"], dict(record, evidence_sha256=proto._digest(record)))
        final = launch.finalize_post_release_reconciliation(
            out, is_allocation_active=lambda _: False, allocation_wall_seconds=wall,
            exclusive_reservation_seconds=exclusive, **options)
        assert (Decimal(final["allocation_wall_seconds"]), Decimal(final["exclusive_reservation_seconds"])) == expected
        assert Decimal(final["final_reconciled_gpu_h"]) == launch._hours(Decimal(expected[1]), 2)
        return
    args = ["release-lease", "--out-dir", str(out), "--state-path", str(state), "--reserve-until-file", str(marker),
            "--allocation-wall-seconds", str(wall), "--exclusive-reservation-seconds", str(exclusive)]
    # Termination alone is verifiable, but the controller cannot supply task wall time.
    with monkeypatch.context() as patch:
        patch.delitem(task, "finished_at")
        with pytest.raises(ValueError):
            launch.main(args)
    stale = tmp_path / "previous.marker"
    stale.write_text("earlier task")
    os.utime(stale, (start + 1800, start + 1800))
    with pytest.raises(ValueError, match="Mismatched reservation marker"):
        launch.main([*args, "--reserve-until-file", str(stale)])
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()
    assert launch.main(args) == 0
    final = _load(out / launch.POST_RELEASE_RECEIPT)
    assert (Decimal(final["allocation_wall_seconds"]), Decimal(final["exclusive_reservation_seconds"])) == expected
    assert Decimal(final["final_reconciled_gpu_h"]) == launch._hours(Decimal(expected[1]), 2)


def test_unleased_r4_opt_preflight_requires_termination_and_full_reservation_debit(tmp_path, monkeypatch):
    m, path, pin = _r4_inputs(tmp_path, monkeypatch)
    path.write_text("{")
    assert _r4_launch(path, pin, m) == 1
    outer, out = _outer(m), Path(m["out_dir"])
    assert outer["status"] == "preflight_failed" and outer["lease_id"] is None and not outer["worker_pids"]
    options = dict(job_id=m["job_id"], allocation_wall_seconds="1800", is_pid_alive=lambda _: False,
                   is_allocation_active=lambda _: False)
    with pytest.raises(ValueError):
        launch.finalize_post_release_reconciliation(out, **options)
    options["exclusive_reservation_seconds"] = "2160"
    with pytest.raises(ValueError):
        launch.finalize_post_release_reconciliation(out, **dict(options, is_allocation_active=lambda _: True))
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()
    final = launch.finalize_post_release_reconciliation(out, **options)
    assert final["lease_id"] is None and final["final_reconciled_gpu_h"] == "1.200000000"
    assert final["final_cumulative_gpu_h"] == "57.918030763" and final["combined_c2c_gross_gpu_h"] == "3.695451569"


@pytest.mark.parametrize("fault", ["job", "lease", "owner", "worker", "gpu", "running", "pids", "signature"])
def test_scheduler_finalizer_refuses_live_or_mismatched_evidence(tmp_path, monkeypatch, fault):
    out, options, released = _pending_release(tmp_path, monkeypatch)
    lease, marker = options["lease_path"], options["reserve_until_file"]
    if fault == "job":
        options["job_id"] = "t300005"
    elif fault == "lease":
        options["lease_id"] = "wrong"
    elif fault in ("owner", "worker"):
        live = os.getpid() if fault == "owner" else 48
        options["is_pid_alive"] = lambda pid: pid == live
    elif fault == "gpu":
        options["gpu_process_probe"] = lambda: [888]
    elif fault == "running":
        del options["allocation_wall_seconds"]
        monkeypatch.setattr(launch, "_scheduleurm", lambda *a, **kw: dict(id=options["job_id"], status="running"))
    else:
        outer = launch.verify_outer_receipt(out)
        if fault == "pids":
            del outer["receipt_sha256"], outer["hmac_sha256"]
            outer = proto.sign_c2c_receipt(dict(outer, worker_pids=[47, 49]), out / launch.OUTER_KEY)
        else:
            outer["hmac_sha256"] = "0" * 64
        _write(out / launch.OUTER_RECEIPT, outer)
    with pytest.raises(ValueError):
        launch.finalize_c2c_scheduler_allocation(out, **options)
    assert not released and not marker.exists() and _load(lease)["status"] == "active"
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()


def test_scheduler_finalizer_charges_union_once_and_authenticates_retries(tmp_path, monkeypatch):
    out, options, released = _pending_release(tmp_path, monkeypatch)
    lease, marker, target = options["lease_path"], options["reserve_until_file"], out / launch.POST_RELEASE_RECEIPT
    start = Decimal(launch.verify_outer_receipt(out)["allocation_start_epoch"])
    del options["exclusive_reservation_seconds"]
    options.update(reservation_start_epoch=start - 180, release_end_epoch=start + 1980)

    def release(job):
        assert marker.read_text() == options["marker_payload"]
        assert _load(lease)["status"] == "active" and not target.exists()
        released.append(job)

    options["release_node_fn"] = release
    final = launch.finalize_c2c_scheduler_allocation(out, **options)
    assert final == _load(target) and final["sealed"] and proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)
    assert Decimal(final["allocation_wall_seconds"]) == 1800
    assert Decimal(final["exclusive_reservation_seconds"]) == 2160
    assert Decimal(final["scheduler_wall_gpu_h"]) == 1
    assert Decimal(final["exclusive_reservation_gpu_h"]) == Decimal("1.2")
    assert final["final_reconciled_gpu_h"] == "1.200000000" and final["final_cumulative_gpu_h"] == "57.918030763"
    assert _load(lease)["status"] == "released"
    before = {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in (lease, marker, target)}
    assert launch.finalize_c2c_scheduler_allocation(out, **options) == final
    assert released == [options["job_id"]]
    assert before == {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in before}
    _write(target, dict(final, final_reconciled_gpu_h="1.000000000"))
    with pytest.raises(ValueError):
        launch.finalize_c2c_scheduler_allocation(out, **options)
    assert released == [options["job_id"]]


@pytest.mark.parametrize("crash", ["release", "seal"])
def test_scheduler_finalizer_retains_full_overrun_after_controller_loss(tmp_path, monkeypatch, crash):
    out, options, released = _pending_release(tmp_path, monkeypatch)
    lease, target = options["lease_path"], out / launch.POST_RELEASE_RECEIPT
    options["exclusive_reservation_seconds"] = "19800"

    def interrupted(*args):
        if crash == "release":
            released.append(args[0])
        raise RuntimeError("controller lost")

    with monkeypatch.context() as patch:
        if crash == "release":
            patch.setitem(options, "release_node_fn", interrupted)
        else:
            patch.setattr(launch, "_seal_post_release", interrupted)
        with pytest.raises(RuntimeError, match="controller lost"):
            launch.finalize_c2c_scheduler_allocation(out, **options)
    assert released == [options["job_id"]] and not target.exists()
    assert _load(lease)["status"] == ("active" if crash == "release" else "released")
    final = launch.finalize_c2c_scheduler_allocation(out, **options)
    assert released == [options["job_id"]] and _load(lease)["status"] == "released"
    assert final["final_reconciled_gpu_h"] == "11.000000000" and final["final_cumulative_gpu_h"] == "67.718030763"
    assert not final["within_gross_cap"] and not final["within_combined_gross_cap"]
    assert not final["within_cumulative_ceiling"] and final == _load(target)


def test_scheduler_finalizer_rechecks_exclusive_reservation_after_release(tmp_path, monkeypatch):
    out, options, released = _pending_release(tmp_path, monkeypatch)
    options["is_allocation_active"] = lambda _: True
    with pytest.raises(ValueError):
        launch.finalize_c2c_scheduler_allocation(out, **options)
    assert released == [options["job_id"]] and _load(options["lease_path"])["status"] == "active"
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()


@pytest.mark.parametrize("fault", [None, "another_owner", "running", "released_before_retry"])
def test_finalize_allocation_cli_checks_queue_ownership_and_terminal_status(tmp_path, monkeypatch, capsys, fault):
    out, options, _ = _pending_release(tmp_path, monkeypatch)
    lease, marker = options["lease_path"], options["reserve_until_file"]
    job, node = options["job_id"], socket.gethostname()
    script, state_path = tmp_path / "scheduler.py", tmp_path / "queue.json"
    script.touch()
    start = int(Decimal(launch.verify_outer_receipt(out)["allocation_start_epoch"]))
    task = dict(id=job, node=node, status="failed", submitted_at=start - 180,
                started_at=start, finished_at=start + 1800, reserve_until_file=str(marker))
    reservation = dict(owner_task_id="t300005" if fault == "another_owner" else job, nodes=[node],
                       signature_prefix="c2c/", until_file=str(marker), created_at=task["submitted_at"])
    queued = dict(task, status="running") if fault == "running" else task
    retry = fault == "released_before_retry"
    if retry:
        marker.write_text("complete")
        os.utime(marker, (start + 1980, start + 1980))
    _write(state_path, dict(tasks=[queued], node_reservations=[] if retry else [reservation]))
    calls, probes = [], []

    def output(args, timeout_seconds=10):
        assert args[:2] == ["python3", str(script)]
        command = args[2:]
        calls.append(command)
        if command == ["show", job]:
            return json.dumps(task)
        if command == ["status", "--json", "--readonly"]:
            return json.dumps(dict(tasks=[queued]))
        if command == ["claims", "--node", node, "--json"]:
            return json.dumps({node: dict(ok=True, enabled=True, claims=[])})
        assert command == ["release-node", "--owner-task", job] and fault is None
        assert marker.read_text().strip() == "complete" and _load(lease)["status"] == "active"
        _write(state_path, dict(tasks=[task], node_reservations=[]))
        return f"released {node} from {job}\n"

    def probe(indices, allowed):
        probes.append((indices, allowed))
        return []

    monkeypatch.setattr(proto, "_posix_alive", lambda pid: False)
    monkeypatch.setattr(launch, "_epoch", lambda: Decimal(start + (10800 if retry else 1980)))
    monkeypatch.setattr(launch, "_foreign_processes", probe)
    monkeypatch.setattr(launch, "_scheduler_output", output)
    args = ["finalize-allocation", "--out-dir", str(out), "--lease-path", str(lease), "--lease-id", options["lease_id"],
            "--job-id", job, "--scheduler-path", str(script), "--state-path", str(state_path),
            "--reserve-until-file", str(marker), "--marker-payload", "complete"]
    if fault and not retry:
        with pytest.raises(ValueError):
            launch.main(args)
        assert not marker.exists() and _load(lease)["status"] == "active"
        assert not (out / launch.POST_RELEASE_RECEIPT).exists()
        assert all(command[0] != "release-node" for command in calls)
        return
    assert launch.main(args) == 0
    final = json.loads(capsys.readouterr().out)
    assert final == _load(out / launch.POST_RELEASE_RECEIPT) and final["scheduler_kind"] == "scheduleurm"
    assert Decimal(final["allocation_wall_seconds"]) == 1800 and Decimal(final["exclusive_reservation_seconds"]) == 2160
    assert final["final_reconciled_gpu_h"] == "1.200000000"
    release = ["release-node", "--owner-task", job]
    assert calls.count(release) == int(not retry)
    if retry:
        assert ["status", "--json", "--readonly"] in calls
    else:
        assert calls[-1] == release  # The owner table confirms release without a later node-wide query.
    assert probes and all(indices == [0, 1] and not allowed for indices, allowed in probes)
    assert _load(lease)["status"] == "released" and not _load(state_path)["node_reservations"]


@pytest.mark.parametrize("leased,wall,exclusive,supplied_start,expected", [
    (True, "10", "20", None, (1800, 2160)),
    (False, "10", "20", "1000", (1800, 2160)),
    (False, "10", "20", "760", (1800, 2220)),
    (False, "2400", "2700", None, (2400, 2700)),
])
def test_controller_release_and_worker_evidence_floors(tmp_path, monkeypatch, capsys, leased, wall, exclusive,
                                                      supplied_start, expected):
    controller, worker = tmp_path / "controller", tmp_path / "worker"
    controller.mkdir()
    if leased:
        out, options, _ = _pending_release(worker, monkeypatch)
        job = options["job_id"]
    else:
        # Production preflight failure. No model, workers or lease are needed.
        for name in launch._SCHEDULER_JOB_VARS:
            monkeypatch.delenv(name, raising=False)
        out, job = worker / "out", "t300004"
        assert launch.run_c2c_campaign(
            worker / "missing.json", out_dir=out, expected_job_id=job, amendment="option_r4_opt",
            consumption_marker_path=worker / launch.OPTION_R4_OPT_CONSUMPTION_MARKER_NAME,
            allocation_start_epoch=launch._epoch() - 1) == 1
        assert not launch.verify_outer_receipt(out)["synthetic"]
    key = out / launch.OUTER_KEY
    assert key.is_file()
    script, state = controller / "scheduler.py", controller / "queue.json"
    marker, gate = controller / "done", controller / "ready"
    evidence = controller / f"c2c_release_evidence_{job}.json"
    gate.touch()
    os.utime(gate, (820, 820))
    node = "test-worker"
    task = dict(id=job, node=node, status="failed", started_at=1000, finished_at=2800)
    reservation = dict(owner_task_id=job, nodes=[node], until_file=str(marker))
    _write(state, dict(tasks=[task], node_reservations=[reservation]))
    clock, released = [Decimal(2980)], []

    def output(args, timeout_seconds=10):
        assert args[:2] == ["python3", str(script)]
        if args[2:] == ["show", job]:
            return json.dumps(task)
        if args[2:] == ["release-node", "--owner-task", job]:
            assert _load(marker) == dict(job_id=job, idle_gpu_indices=[0, 1])
            released.append(job)
            _write(state, dict(tasks=[task], node_reservations=[]))
            return "released"
        if args[2:] == ["status", "--json", "--readonly"]:
            clock[0] += 60  # A slow confirmation cannot extend the observed hold.
            return state.read_text()
        assert args[2:] == ["claims", "--node", node, "--json"]
        return json.dumps({node: dict(ok=True, claims=[])})

    with monkeypatch.context() as patch:
        patch.setattr(launch, "_scheduler_output", output)
        patch.setattr(launch, "_epoch", lambda: clock[0])
        patch.setattr(launch, "verify_outer_receipt", lambda *_: pytest.fail("controller read the worker receipt"))
        patch.setattr(launch, "_node_probes", lambda *a: (lambda _: False, lambda: []))
        args = ["release-scheduler-reservation", "--gpu-indices", "0", "1",
                "--job-id", job, "--evidence-path", str(evidence),
                "--scheduler-path", str(script), "--state-path", str(state),
                "--reserve-until-file", str(marker), "--ready-gate-path", str(gate)]
        if supplied_start:
            args.extend(["--reservation-start-epoch", supplied_start])
        assert launch.main(args) == 0
        record = json.loads(capsys.readouterr().out)
        assert record == _load(evidence) and released == [job]
        assert record["released"] is True and record["authoritative_released_at_epoch"] == "2980"
        assert Decimal(record["task_wall_seconds"]) == 1800
        assert Decimal(record["reservation_start_epoch"]) == (760 if supplied_start == "760" else 820)
        assert Decimal(record["exclusive_reservation_seconds"]) == (2220 if supplied_start == "760" else 2160)
        assert not list(controller.rglob("*.hex"))
    if leased:
        assert _load(options["lease_path"])["status"] == "active"
    local = out / evidence.name
    local.write_bytes(evidence.read_bytes())
    monkeypatch.setattr(launch, "_scheduler_output", lambda *_: pytest.fail("worker queried the scheduler"))
    monkeypatch.setattr(proto, "_posix_alive", lambda _: False)
    assert launch.main(["release-lease", "--out-dir", str(out), "--release-evidence", str(local),
                        "--allocation-wall-seconds", wall, "--exclusive-reservation-seconds", exclusive]) == 0
    final = json.loads(capsys.readouterr().out)
    assert final == _load(out / launch.POST_RELEASE_RECEIPT) and proto.verify_c2c_receipt(final, key)
    assert final["release_evidence_sha256"] == record["evidence_sha256"]
    assert final["authoritative_released_at_utc"] == record["authoritative_released_at_utc"]
    assert (Decimal(final["allocation_wall_seconds"]), Decimal(final["exclusive_reservation_seconds"])) == expected
    assert Decimal(final["final_reconciled_gpu_h"]) == launch._hours(Decimal(expected[1]), 2)
    if leased:
        assert _load(options["lease_path"])["status"] == "released"


@pytest.mark.parametrize("created,submitted", [(820, 860), (860, 820)])
def test_reservation_start_includes_creation_and_submission_before_ready_gate(tmp_path, monkeypatch, created, submitted):
    job, node = "t300005", socket.gethostname()
    gate, marker, state = tmp_path / "ready", tmp_path / "done", tmp_path / "queue.json"
    gate.touch()
    os.utime(gate, (900, 900))
    task = dict(id=job, status="done", node=node, submitted_at=submitted, started_at=1000, finished_at=2800,
                reserve_until_file=str(marker))
    owned = dict(owner_task_id=job, nodes=[node], until_file=str(marker), created_at=created)
    _write(state, dict(tasks=[task], node_reservations=[owned]))
    for supplied in (None, "900"):
        assert launch._reservation_start(task, 1000, marker, owned, supplied, gate) == 820

    def release(owner):
        assert owner == job and marker.exists()
        _write(state, dict(tasks=[task], node_reservations=[]))

    monkeypatch.setattr(launch, "_scheduleurm", lambda *args: task)
    monkeypatch.setattr(launch, "_epoch", lambda: Decimal(2980))
    evidence = launch.release_scheduler_reservation(
        job_id=job, evidence_path=tmp_path / "release.json", state_path=state, ready_gate_path=gate,
        reservation_start_epoch="900", gpu_indices=[0, 1], gpu_process_probe=lambda: [], release_node_fn=release)
    assert Decimal(evidence["reservation_start_epoch"]) == 820
    assert Decimal(evidence["exclusive_reservation_seconds"]) == 2160


@pytest.mark.parametrize("marker_time,expected,plain", [(2980, 2980, False), (2980, 2980, True), (2790, 2800, True)])
def test_controller_recovers_before_evidence_publication_with_successor(
        tmp_path, monkeypatch, marker_time, expected, plain):
    job, node = "t300004", "worker"
    marker, state = tmp_path / "done", tmp_path / "queue.json"
    path = tmp_path / f"c2c_release_evidence_{job}.json"
    task = dict(id=job, status="failed", node=node, submitted_at=820, started_at=1000, finished_at=2800,
                reserve_until_file=str(marker))
    original = dict(owner_task_id=job, nodes=[node], until_file=str(marker), created_at=820)
    successor = dict(owner_task_id="t300005", nodes=[node], until_file=str(tmp_path / "other"))
    _write(state, dict(tasks=[task], node_reservations=[original]))
    released, probes, checked = [], [], []

    def query(script, *args, **kwargs):
        assert args == ("show", job)
        return task

    def probe():
        probes.append(node)
        return [99] if released else []

    def dead(pid):
        checked.append(pid)
        return False

    def release(owner):
        assert owner == job
        if plain:
            assert marker.read_text().strip() == job
        else:
            assert _load(marker) == dict(job_id=job, idle_gpu_indices=[0, 1])
        assert checked == [41, 42, 43] and probes == [node]
        released.append(owner)
        os.utime(marker, (marker_time, marker_time))
        _write(state, dict(tasks=[task], node_reservations=[successor]))

    def crash(target, record):
        assert target == path and released == [job] and record["gpu_idle_verified"] is True
        assert Decimal(record["authoritative_released_at_epoch"]) == 2980
        raise RuntimeError("lost controller before publication")

    options = dict(job_id=job, evidence_path=path, state_path=state, owner_pid=41, worker_pids=[42, 43],
                   is_pid_alive=dead, marker_payload=job + "\n" if plain else None,
                   gpu_indices=[0, 1], gpu_process_probe=probe, release_node_fn=release)
    monkeypatch.setattr(launch, "_scheduleurm", query)
    with monkeypatch.context() as patch:
        patch.setattr(launch, "_epoch", lambda: Decimal(2980))
        patch.setattr(launch, "_publish_once", crash)
        with pytest.raises(RuntimeError, match="before publication"):
            launch.release_scheduler_reservation(**options)
    assert not path.exists() and marker.exists()
    # A plain job ID proves release timing but does not attest to a GPU query.
    del options["marker_payload"]
    monkeypatch.setattr(launch, "_epoch", lambda: Decimal(12000))
    for live in (41, 43):
        with pytest.raises(ValueError, match="alive"):
            launch.release_scheduler_reservation(**dict(options, is_pid_alive=lambda pid: pid == live))
    with monkeypatch.context() as patch:
        patch.setitem(task, "status", "running")
        with pytest.raises(ValueError, match="terminal"):
            launch.release_scheduler_reservation(**options)
    _write(state, dict(tasks=[task], node_reservations=[original]))
    with pytest.raises(ValueError, match="reservation still active"):
        launch.release_scheduler_reservation(**dict(options, gpu_process_probe=lambda: [], release_node_fn=lambda _: None,
                                                   is_allocation_active=lambda _: False))
    assert not path.exists()
    _write(state, dict(tasks=[task], node_reservations=[successor]))
    checked.clear()
    record = launch.release_scheduler_reservation(**options)
    assert record == _load(path) == launch.release_scheduler_reservation(**options)
    assert record["gpu_idle_verified"] is (not plain)
    assert record["idle_gpu_indices"] == ([] if plain else [0, 1])
    assert Decimal(record["authoritative_released_at_epoch"]) == expected
    assert Decimal(record["exclusive_reservation_seconds"]) == expected - 820
    assert checked == [41, 42, 43] and released == [job] and probes == [node]
    assert _load(state)["node_reservations"] == [successor]


def test_release_evidence_survives_crash_and_successor(tmp_path, monkeypatch):
    out, options, released = _pending_release(tmp_path, monkeypatch)
    job = options["job_id"]
    path = out / f"c2c_release_evidence_{job}.json"
    start = Decimal(launch.verify_outer_receipt(out)["allocation_start_epoch"])
    options.update(reservation_start_epoch=start - 180, release_end_epoch=start + 10,
                   reserve_until_file=None, exclusive_reservation_seconds="10")
    monkeypatch.setattr(launch, "_epoch", lambda: start + 1980)

    def crash(*args, **kwargs):
        assert path.exists() and _load(options["lease_path"])["status"] == "active"
        raise RuntimeError("lost worker before retirement")

    with monkeypatch.context() as patch:
        patch.setattr(launch, "finalize_post_release_reconciliation", crash)
        with pytest.raises(RuntimeError, match="lost worker"):
            launch.finalize_c2c_scheduler_allocation(out, **options)
    original = _load(path)
    assert released == [job] and Decimal(original["authoritative_released_at_epoch"]) == start + 1980
    assert Decimal(original["exclusive_reservation_seconds"]) == 2160
    assert not (out / launch.POST_RELEASE_RECEIPT).exists()

    def unexpected(*args, **kwargs):
        pytest.fail("recovery re-queried or released a successor workload")

    monkeypatch.setattr(launch, "_scheduleurm", unexpected)
    monkeypatch.setattr(launch, "_epoch", lambda: start + 9000)
    options.update(gpu_process_probe=lambda: [99], release_node_fn=unexpected, is_allocation_active=lambda _: True)
    assert launch.release_scheduler_reservation(job_id=job, evidence_path=path, is_pid_alive=unexpected,
                                                owner_pid=99, gpu_process_probe=unexpected) == original
    final = launch.finalize_c2c_scheduler_allocation(out, **options)
    assert _load(path) == original and final["release_evidence_sha256"] == original["evidence_sha256"]
    assert final["authoritative_released_at_utc"] == original["authoritative_released_at_utc"]
    assert Decimal(final["exclusive_reservation_seconds"]) == 2160
    assert launch.finalize_c2c_scheduler_allocation(out, **options) == final


def test_release_evidence_invalid_before_retiring_lease(tmp_path, monkeypatch):
    out, options, _ = _pending_release(tmp_path, monkeypatch)
    path, job = out / "release.json", options["job_id"]
    valid = dict(job_id=job, released=True, scheduler_kind="scheduleurm", task_wall_seconds="1800",
                 exclusive_reservation_seconds="2160", authoritative_released_at_utc=proto._utc_now())
    for fields in (dict(job_id="t300005"), dict(released=False), dict(scheduler_kind="slurm"), {}):
        record = dict(valid, **fields)
        record["evidence_sha256"] = proto._digest(record)
        if not fields:
            record["exclusive_reservation_seconds"] = "1"
        _write(path, record)
        with pytest.raises(ValueError, match="evidence"):
            launch.release_scheduler_reservation(job_id=job, evidence_path=path)
        with pytest.raises(ValueError, match="evidence"):
            launch.finalize_post_release_reconciliation(out, release_evidence_path=path, is_pid_alive=lambda _: False)
        assert _load(options["lease_path"])["status"] == "active"
        assert not (out / launch.POST_RELEASE_RECEIPT).exists()


@pytest.mark.parametrize("leased", [False, True])
def test_release_coverage_before_local_mutation(tmp_path, monkeypatch, leased):
    m, path, pin = _production_inputs(tmp_path, monkeypatch)
    out, lease = Path(m["out_dir"]), Path(m["lease_path"])

    def stop(campaign):
        if leased:
            owner = proto.JobLifetimeReservationSupervisor(lease).acquire(m["job_id"], os.getpid(), [47, 48])
            campaign.body.update(status="stage_failed", lease_id=owner["lease_id"], worker_pids=[47, 48])
        else:
            campaign.body.update(status="preflight_failed", worker_pids=[47])

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert launch.run_c2c_campaign(path, pin, out_dir=out) == 1
    outer = _outer(m)
    assert not outer["synthetic"] and bool(outer["lease_id"]) == leased and outer["worker_pids"]
    evidence = tmp_path / "controller.json"
    args = dict(release_evidence_path=evidence, is_pid_alive=lambda _: False)
    probes = []

    def busy(indices):
        probes.append(list(indices))
        return [88] if 1 in indices else []

    monkeypatch.setattr(launch, "_default_gpu_process_probe", busy)
    for verified, coverage in [(False, [0, 1]), (1, [0, 1]), (True, None), (True, [0]), (True, [0, 0]),
                               (True, [0, 2]), (True, [False, True]), (True, [0, 1, 2]), (True, [0, 1])]:
        record = dict(job_id=m["job_id"], scheduler_kind="scheduleurm", released=True, gpu_idle_verified=verified,
                      authoritative_released_at_utc=proto._utc_now(), task_wall_seconds=1800,
                      exclusive_reservation_seconds=2160)
        if coverage is not None:
            record["idle_gpu_indices"] = coverage
        _write(evidence, dict(record, evidence_sha256=proto._digest(record)))
        if verified is True and coverage == [0, 1] and type(coverage[0]) is int:
            with pytest.raises(ValueError, match="Active compute"):
                launch.finalize_post_release_reconciliation(out, gpu_process_probe=lambda: [88], **args)
            break
        with pytest.raises(ValueError, match="Active compute"):
            launch.finalize_post_release_reconciliation(out, **args)
        assert probes == [[0, 1]]
        probes.clear()
        assert not (out / launch.POST_RELEASE_RECEIPT).exists()
        assert not leased or _load(lease)["status"] == "active"
    assert launch.finalize_post_release_reconciliation(out, **args)["sealed"] and not probes
    assert not leased or _load(lease)["status"] == "released"


def test_release_controller_requires_both_devices(tmp_path, monkeypatch):
    path = tmp_path / "release.json"
    monkeypatch.setattr(launch, "_scheduleurm", lambda *a: pytest.fail("scheduler called on incomplete coverage"))
    with pytest.raises(ValueError, match="both GPUs"):
        launch.release_scheduler_reservation(job_id="t300004", evidence_path=path, worker_pids=[], gpu_indices=[0])
    for indices in ([], ["0"], ["0", "0"], ["0", "2"], ["0", "1", "2"]):
        with pytest.raises(ValueError, match="both GPUs"):
            launch.main(["release-scheduler-reservation", "--job-id", "t300004", "--evidence-path", str(path),
                         "--owner-pid", "41", "--worker-pids", "42", *(["--gpu-indices", *indices] if indices else [])])
    assert not path.exists()


def test_r5_failed_production_preflight_verifies_both_gpus_before_release(tmp_path, monkeypatch):
    for name in launch._SCHEDULER_JOB_VARS:
        monkeypatch.delenv(name, raising=False)
    out, job, node = tmp_path / "out", "t300005", socket.gethostname()
    start = int(launch._epoch()) - 1
    assert launch.run_c2c_campaign(
        tmp_path / "missing.json", out_dir=out, expected_job_id=job, amendment=R5, allocation_start_epoch=start,
        consumption_marker_path=tmp_path / launch.OPTION_R5_OPT_B12_SYMM_CONSUMPTION_MARKER_NAME) == 1
    outer = launch.verify_outer_receipt(out)
    assert not outer["synthetic"] and outer["status"] == "preflight_failed" and outer["amendment_id"] == launch._R5
    assert outer["lease_id"] is None and outer["worker_pids"] == [] and "gpu_indices" not in outer
    with pytest.raises(ValueError, match="scheduler release evidence"):
        launch.finalize_post_release_reconciliation(out, is_allocation_active=lambda _: False, is_pid_alive=lambda _: False)

    state, marker = tmp_path / "queue.json", tmp_path / "done"
    evidence, receipt = out / f"c2c_release_evidence_{job}.json", out / launch.POST_RELEASE_RECEIPT
    task = dict(id=job, node=node, status="failed", started_at=start, finished_at=start + 15,
                reserve_until_file=str(marker))
    owner = dict(owner_task_id=job, nodes=[node], until_file=str(marker))
    _write(state, dict(tasks=[task], node_reservations=[owner]))
    probes, released = [], []

    def probe(indices):
        assert not marker.exists() and not released
        probes.append(list(indices))
        return [88] if busy_gpu in indices else []

    def release(owner_id):
        assert _load(marker) == dict(job_id=job, idle_gpu_indices=[0, 1])
        released.append(owner_id)
        _write(state, dict(tasks=[task], node_reservations=[]))

    monkeypatch.setattr(launch, "_scheduleurm", lambda *args: task)
    monkeypatch.setattr(launch, "_epoch", lambda: Decimal(start + 30))
    monkeypatch.setattr(launch, "_default_gpu_process_probe", probe)
    args = dict(job_id=job, state_path=state, is_pid_alive=lambda _: False, release_node_fn=release)
    for busy_gpu in (0, 1):
        with pytest.raises(ValueError, match="Active compute processes"):
            launch.finalize_c2c_scheduler_allocation(out, **args)
        assert not marker.exists() and not released and _load(state)["node_reservations"] == [owner]
        assert not evidence.exists() and not receipt.exists()
    busy_gpu = None
    final = launch.finalize_c2c_scheduler_allocation(out, **args)
    record = _load(evidence)
    assert probes == [[0, 1]] * 3 and released == [job]
    assert record["released"] is True and record["gpu_idle_verified"] is True and record["idle_gpu_indices"] == [0, 1]
    assert final == _load(receipt) and final["sealed"] and final["release_evidence_sha256"] == record["evidence_sha256"]
    assert proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)


def test_release_owner_only_marker_crash_retry(tmp_path, monkeypatch):
    job, node = "t300004", "worker"
    path, marker, state = tmp_path / "release.json", tmp_path / "done", tmp_path / "queue.json"
    task = dict(id=job, status="failed", node=node, started_at=1000, finished_at=2800)
    owner = dict(owner_task_id=job, nodes=[node], until_file=str(marker), created_at=820)
    successor = dict(owner_task_id="t300005", nodes=[node], until_file=str(tmp_path / "other"))
    _write(state, dict(tasks=[task], node_reservations=[owner]))
    monkeypatch.setattr(launch, "_scheduleurm", lambda *a: task)
    releases = []

    def release(j):
        releases.append(j)
        _write(state, dict(tasks=[task], node_reservations=[successor]))
        if marker.exists():
            os.utime(marker, (2980, 2980))
        raise RuntimeError("controller lost")

    opts = dict(job_id=job, evidence_path=path, state_path=state, is_pid_alive=lambda _: False, owner_pid=41,
                worker_pids=[42, 43], gpu_indices=[0, 1], gpu_process_probe=lambda: [88] if releases else [],
                release_node_fn=release)
    with pytest.raises(ValueError, match="Active compute"):
        launch.release_scheduler_reservation(**dict(opts, gpu_process_probe=lambda: [88]))
    assert not marker.exists() and not releases
    with pytest.raises(RuntimeError, match="controller lost"):
        launch.release_scheduler_reservation(**opts)
    assert not path.exists() and marker.exists()
    locator = _load(path.with_name(path.name + ".owner.json"))
    assert locator == dict(job_id=job, reserve_until_file=str(marker), reservation_start_epoch="820")
    with pytest.raises(ValueError, match="Mismatched reservation"):
        launch.release_scheduler_reservation(**opts, reserve_until_file=tmp_path / "wrong")
    record = launch.release_scheduler_reservation(**opts)
    assert record == launch.release_scheduler_reservation(**opts) and releases == [job]
    assert record["gpu_idle_verified"] is True and record["idle_gpu_indices"] == [0, 1]
    assert Decimal(record["exclusive_reservation_seconds"]) == 2160
    assert _load(state)["node_reservations"] == [successor]


def _r4_veto(campaign):
    """The Run-4 H canary settled internally, then failed at the outer admission gate."""
    m, out = campaign.manifest, campaign.out
    owner = proto.JobLifetimeReservationSupervisor(m["lease_path"]).acquire(m["job_id"], os.getpid(), [47, 48])
    campaign.body.update(status="stage_failed", trigger="rank_failure", lease_id=owner["lease_id"],
                         worker_pids=owner["worker_pids"], no_successful_publication_for_aborted_stage=True)
    campaign.active = dict(cell="H", stage="canary", status="failed", trigger="rank_failure", published_success=False,
                           start_mono="0", end_mono="319.260499756", no_successful_publication_for_aborted_stage=True)
    campaign.body["stages"].append(campaign.active)
    ledger = launch._ledger(out, "H", m, True)
    proto._create_receipt_key(ledger.key_path)
    binding = dict(synthetic=True, world_size=2, hardware_profile=dict(host="synthetic", world_size=2, synthetic=True),
                   source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                   source_adapter_sha256=proto.C2C_CELL_CONFIG["H"]["source_adapter_sha256"],
                   cpu_certificate_sha256=m["cpu_certificate_sha256"],
                   implementation_files_sha256=m["implementation_files_sha256"], inference_config=m["inference_config"])
    meta = dict(adapter_sha256="b" * 64, completed_updates=8, overflow_skips=0, canary_audit_integrity_errors=0,
                reference_audit_integrity_errors=0, repricing_passed=False, canary_equivalence_passed=False,
                canary_equivalence_rows_compared=96, canary_equivalence_mismatch_count=1,
                audit_seconds=91.86190668700146, reference_audit_seconds=162.33995042400784, **proto.C2C_PROVENANCE)
    body = dict(protocol=m["protocol"], stage="canary", cell="H", ledger_id="r4-H", lease_id=owner["lease_id"],
                launch_manifest_sha256=campaign.body["manifest_sha256"], schedule=proto.ROUTE_C_C2C_SCHEDULE,
                stage_caps=ledger.caps, canary_equivalence_first_mismatches=[
                    dict(bank="discovery", index=5, turn=1, fields=["delivery"], turn_fields=["actor_ids"])],
                **binding, **meta)
    receipt, report = launch._stage_outputs(out, "H", "canary")
    digest = _write(receipt, proto.sign_c2c_receipt(body, ledger.key_path))
    _write(report, dict(body, receipt_file_sha256=digest, wall_seconds=313.8720167680003))
    event = dict(stage="canary", status="completed", pre_reservation_validation_seconds=2.693792379985098,
                 wall_seconds=313.8720167680003, gpu_hours=.175869893971103, gpu_hours_exact="0.175869893971103",
                 metadata=dict(meta, receipt_sha256=digest))
    _write(ledger.marker_paths["canary"], ledger._marker(body["ledger_id"], [], "canary"))
    _write(ledger.path, ledger._snapshot(body["ledger_id"], binding, [event]))
    assert not campaign.quarantine()


def _controller_settlement(m, outer, monkeypatch, *, wall="900", exclusive="1800"):
    start = Decimal(outer["allocation_start_epoch"])
    releases = []
    with monkeypatch.context() as controller:
        controller.setattr(launch, "_epoch", lambda: start + Decimal(exclusive))
        final = launch.finalize_c2c_scheduler_allocation(
            m["out_dir"], job_id=m["job_id"], lease_path=m["lease_path"], lease_id=outer["lease_id"],
            reservation_start_epoch=start, allocation_wall_seconds=wall, release_node_fn=releases.append,
            is_pid_alive=lambda _: False, is_allocation_active=lambda _: not releases, gpu_process_probe=lambda: [])
    assert releases == [m["job_id"]] and _load(Path(m["lease_path"]))["status"] == "released"
    assert final["wall_source"] == "release_evidence"
    return final


def _r5_inputs(root, monkeypatch, **kwargs):
    devices = list(launch.ARCHIVED_RUN4_GPU_UUID_SHA256S)
    for name in launch._SCHEDULER_JOB_VARS:
        monkeypatch.delenv(name, raising=False)
    with monkeypatch.context() as previous:
        _use_historical_closure(previous, R4_CERT)
        r4_config = {k: v for k, v in proto.C2C_INFERENCE_CONFIG.items() if k in (
            "audit_batch_size", "width_batch_size", "train_micro_batch_size", "train_stress_multiplier",
            "audit_stress_multiplier", "r3_cpu_train_anchor_gpu_h", "train_progress_interval")}
        previous.setattr(proto, "C2C_INFERENCE_CONFIG", dict(r4_config, reference_audit_batch_size=4))
        m, path, pin = _r4_inputs(root / "run4", previous, job_id="t246107", expected_gpu_uuid_sha256s=devices)
        previous.setattr(launch._Campaign, "execute", _r4_veto)
        assert _r4_launch(path, pin, m) == 1
    outer = _outer(m)
    assert outer["stages"][0]["inner_status"] == "completed" and outer["status"] == "stage_failed"
    assert "ledger_errors" not in outer
    final = _controller_settlement(m, outer, monkeypatch, wall="319.8819904", exclusive="382.205976274")
    assert final["final_reconciled_gpu_h"] == final["exclusive_reservation_gpu_h"] == "0.212336654"
    prior = dict(prior_run4_out_dir=m["out_dir"], prior_run4_lease_path=m["lease_path"])
    for prefix, attempt in zip(("prior", "prior_run2", "prior_run3"), m["archived_prior_attempts"], strict=True):
        prior[prefix + "_out_dir"] = attempt["prior_out_dir"]
        prior[prefix + "_lease_path"] = attempt["prior_lease_path"]
    return _inputs(root, amendment=R5, job_id="t300005", expected_gpu_uuid_sha256s=devices, **prior, **kwargs)


def _r5_launch(path, pin, m, **kwargs):
    options = dict(synthetic=True, out_dir=m["out_dir"], amendment=R5, expected_job_id=m["job_id"],
                   consumption_marker_path=m["consumption_marker_path"], **m["timing_reserves"])
    return launch.run_c2c_campaign(path, pin, **(options | kwargs))


def test_r5_preserved_run4_production_pins_and_certificate_hold(tmp_path, monkeypatch):
    devices = ["2d63193c5035e354fa3037ae9f1eb94806fed34bc522b5bf6f3e0adb6e411037",
               "762106553d155013fa6a5a1db0eeb881d969cf9052f705748c5baed1d522b2bc"]
    assert tuple(devices) == launch.ARCHIVED_RUN4_GPU_UUID_SHA256S
    prior = {}
    for n, prefix in enumerate(("prior", "prior_run2", "prior_run3", "prior_run4"), 1):
        prior[prefix + "_out_dir"] = tmp_path / f"r{n}"
        prior[prefix + "_lease_path"] = tmp_path / f"r{n}.json"
    m, _, _ = _inputs(tmp_path, synthetic=False, amendment=R5, expected_gpu_uuid_sha256s=devices, **prior)
    assert m["cpu_certificate_sha256"] == launch.PUBLISHED_C2C_R5_CERTIFICATE_SHA256
    launch._check_manifest(m, False, socket.gethostname())
    with monkeypatch.context() as unpinned:
        unpinned.setattr(launch, "PUBLISHED_C2C_R5_CERTIFICATE_SHA256", None)
        with pytest.raises(ValueError, match="R5 CPU certificate"):
            launch._check_manifest(m, False, socket.gethostname())
    r4 = m["archived_prior_attempts"][-1]
    pins = dict(
        task_id="t246107", lease_id="c5114d1471af493497c7b4761ea4b76d", final_reconciled_gpu_h="0.212336654",
        manifest_sha256="d9554a29f73fa6353e346e62d08e29974ac03302d22af79dafd5863296d43fe4",
        outer_receipt_file_sha256="2e8986b211f08d7d5fdcb08c31a24493c6aa6ea4ff7212774ba5e5d1eee169ea",
        outer_receipt_sha256="87cc265d8ca0b5625f570f669c55714f7281f577f59ae99678e893c1542c690e",
        post_release_file_sha256="38510a7f066bb72208a1c4ef0d95c728699b8e535627eac053e75caa638c40c5",
        post_release_receipt_sha256="50518f5ae93da54063c7b88af665d2abc06ec0d20603edd1f860f5c90c16779f",
        release_evidence_file_sha256="930ab7a19b3bb854979dae5c89e3a13d8f2888eabdd632d72525b8645de2d2f1",
        option_r4_opt_consumed_file_sha256="dd10719620ed2b2290c4947cbf5f14ede35a674819e5f06f203ed30c38c5e75e",
        h_ledger_file_sha256="0d452851079bb3ba36656cbe355c8cb96fe64611a3a051cc7f22fcbe8e8c8253",
        quarantined_h_canary_receipt_file_sha256="305f730363252aa44ec56da5eb4805cff0b6caa06ac9c2c4c0f43e4db675eb82",
        quarantined_h_canary_report_file_sha256="a8afc9215f31f1d240d96087c43e1c420796fe793176c4674c55609335c1fffe")
    assert {k: r4[k] for k in pins} == pins
    assert launch.ARCHIVED_RUN4_RELEASE_EVIDENCE_SHA256 == (
        "fd88a0984c2ed22af7453fa2180949e1ff21f22a161f49ae793b3d1e8dd97644")
    # Neither historical certificate can authorize this policy, even if mistakenly pinned.
    for certificate in (R3_CERT, R4_CERT):
        _use_historical_closure(monkeypatch, certificate)
        data = (DOCS / certificate).read_bytes()
        (Path(m["datasets_dir"]) / CERT).write_bytes(data)
        m.update(cpu_certificate_sha256=sha256(data).hexdigest(),
                 implementation_files_sha256=proto.current_c2c_implementation_files_sha256())
        for pin in (None, m["cpu_certificate_sha256"]):
            monkeypatch.setattr(launch, "PUBLISHED_C2C_R5_CERTIFICATE_SHA256", pin)
            with pytest.raises(ValueError):
                launch._check_manifest(m, False, socket.gethostname())


def test_r5_archive_chain_and_separate_planning_reserves(tmp_path, monkeypatch):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch)
    assert launch.validate_c2c_launch_manifest(path, pin, synthetic=True) == m
    launch._authenticate_r5_opt_b12_symm_archives(m, True)
    assert m["amendment_id"] == "c2c_v1_r5_opt_b12_symm"
    assert m["inference_config"] == proto.C2C_INFERENCE_CONFIG
    assert [r["task_id"] for r in m["archived_prior_attempts"]] == ["t246043", "t246081", "t246088", "t246107"]
    r4 = m["archived_prior_attempts"][3]
    marker = Path(m["consumption_marker_path"])
    assert marker == Path(r4["prior_out_dir"]).parent / "c2c_option_r5_opt_b12_symm_amendment_consumed.json"
    assert not marker.exists() and Path(r4["option_r4_opt_consumed_marker_path"]).exists()
    assert m["idle_reservation_adjustment"] == launch._idle_adjustment()
    assert m["archived_prior_debit_gpu_h"] == "2.707788223" and m["effective_carry_in_gpu_h"] == "56.930367417"
    assert m["external_planning_reserves"] == dict(
        r1_r3_pre_gate_reserve_gpu_h="0.002808000", run4_start_clock_reserve_gpu_h="0.000067326",
        total_external_reserves_gpu_h="0.002875326", posted_archived_prior_debit_gpu_h="2.707788223",
        planning_archived_prior_debit_gpu_h="2.710663549", planning_effective_carry_in_gpu_h="56.933242743")
    assert m["gross_hard_cap_gpu_h"] == "12.180000000" and m["combined_gross_hard_cap_gpu_h"] == "14.900000000"
    assert m["cumulative_ceiling_gpu_h"] == "69.150000000"
    assert m["caps"] == {
        "H": dict(canary="0.250000000", train="2.750000000", train_audit="3.200000000", total="5.950000000"),
        "G": dict(canary="0.250000000", train="2.850000000", train_audit="3.200000000", total="6.100000000")}
    for section in ("idle_reservation_adjustment", "external_planning_reserves"):
        for field in m[section]:
            changed = dict(m, **{section: dict(m[section], **{field: "0"})})
            with pytest.raises(ValueError):
                launch.validate_c2c_launch_manifest(path, _pin(path, changed), synthetic=True)
    for field in ("archived_prior_debit_gpu_h", "effective_carry_in_gpu_h", "combined_gross_hard_cap_gpu_h"):
        for delta in (-NANO, NANO):
            with pytest.raises(ValueError):
                launch._check_budget(dict(m, **{field: str(Decimal(m[field]) + delta)}), True)


@pytest.mark.parametrize("fault", [
    "outer_receipt_file_sha256", "post_release_file_sha256", "manifest_sha256", "h_ledger_file_sha256",
    "quarantined_h_canary_receipt_file_sha256", "quarantined_h_canary_report_file_sha256",
    "option_r4_opt_consumed_file_sha256", "release_evidence_file_sha256", "manifest_bytes", "active_lease",
    "h_terminal", "g_terminal", "g_ledger", "published_receipt", "published_report", "debit", "devices", "campaign",
    "ledger_key", "outer_key", "inner_failed",
])
def test_r5_rejects_changed_run4_before_dispatch(tmp_path, monkeypatch, fault):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch)
    r4 = m["archived_prior_attempts"][-1]
    out = Path(r4["prior_out_dir"])
    if fault.endswith("_sha256"):
        r4[fault] = "0" * 64
    elif fault == "manifest_bytes":
        historical = Path(_load(Path(r4["option_r4_opt_consumed_marker_path"]))["manifest_path"])
        historical.write_bytes(historical.read_bytes() + b" ")
    elif fault == "active_lease":
        lease = Path(r4["prior_lease_path"])
        owner = _load(lease)
        del owner["lease_sha256"]
        owner.update(status="active", released_at_utc=None)
        _write(lease, dict(owner, lease_sha256=proto._digest(owner)))
    elif fault.endswith("_terminal"):
        runner._checkpoint(out, fault[0].upper()).mkdir(parents=True)
    elif fault == "g_ledger":
        runner._artifact(out, "G", "gpu_hours").touch()
    elif fault.startswith("published_"):
        runner._artifact(out, "H", fault.replace("published_", "canary_")).touch()
    elif fault == "devices":
        m["expected_gpu_uuid_sha256s"] = ["a" * 64, "b" * 64]
    elif fault == "campaign":
        m["campaign_id"] = launch.verify_outer_receipt(out)["campaign_id"]
    elif fault in ("ledger_key", "outer_key"):
        key = out / (launch.OUTER_KEY if fault == "outer_key" else proto.c2c_filename("H", "receipt_key.hex"))
        key.unlink()
        proto._create_receipt_key(key)
    elif fault == "inner_failed":
        ledger = Path(r4["h_ledger_path"])
        state = _load(ledger)
        del state["receipt_sha256"], state["hmac_sha256"], state["ledger_sha256"]
        state["events"][0]["status"] = "failed"
        signed = proto.sign_c2c_receipt(dict(state, ledger_sha256=proto._digest(state)),
                                        out / proto.c2c_filename("H", "receipt_key.hex"))
        r4["h_ledger_file_sha256"] = _write(ledger, signed)
    else:
        assert fault == "debit"
        final = out / launch.POST_RELEASE_RECEIPT
        record = _load(final)
        del record["receipt_sha256"], record["hmac_sha256"]
        record["final_reconciled_gpu_h"] = "0.212336655"
        signed = proto.sign_c2c_receipt(record, out / launch.OUTER_KEY)
        r4.update(post_release_file_sha256=_write(final, signed), post_release_receipt_sha256=signed["receipt_sha256"])
    _pin(path, m)
    dispatched = []
    monkeypatch.setattr(launch._Campaign, "execute", lambda campaign: dispatched.append(campaign))
    assert _r5_launch(path, pin, m) == 1
    outer = _outer(m)
    assert not dispatched and outer["status"] == "preflight_failed" and not outer["stages"] and not outer["worker_pids"]
    assert Path(m["consumption_marker_path"]).exists()


def test_r5_posted_and_planning_boundaries_to_one_nanohour():
    prior, carry = Decimal("2.707788223"), Decimal("56.930367417")
    planning, planned_carry = Decimal("2.710663549"), Decimal("56.933242743")
    gross, combined, ceiling = Decimal("12.180000000"), Decimal("14.900000000"), Decimal("69.150000000")
    bounds = dict(within_gross_cap=gross, within_combined_gross_cap=combined - prior,
                  within_cumulative_ceiling=ceiling - carry, within_planning_combined_gross_cap=combined - planning,
                  within_planning_cumulative_ceiling=ceiling - planned_carry)
    for limit in bounds.values():
        for delta in (-NANO, 0, NANO):
            debit = limit + delta
            record = launch.reconcile_c2c_allocation(
                continuous_allocation_seconds=debit * 1800, stages=[], world_size=2, inner_ledger_sum_gpu_h=0,
                archived_prior_debit_gpu_h=prior, amendment_id=launch.AMENDED_OPTION_R5_OPT_B12_SYMM_AMENDMENT_ID,
                gross_hard_cap_gpu_h=gross, cumulative_ceiling_gpu_h=ceiling)
            assert record["reconciled_gpu_h"] == debit
            assert record["combined_c2c_gross_gpu_h"] == prior + debit
            assert record["reconciled_cumulative_gpu_h"] == carry + debit
            assert record["planning_archived_prior_debit_gpu_h"] == planning
            assert record["planning_combined_c2c_gross_gpu_h"] == planning + debit
            assert record["planning_cumulative_gpu_h"] == planned_carry + debit
            for field, threshold in bounds.items():
                assert record[field] is (debit <= threshold)
            assert launch._within_limits(record) is (debit <= gross)
            if debit == gross:
                assert record["planning_combined_c2c_gross_gpu_h"] == Decimal("14.890663549")
                assert record["planning_cumulative_gpu_h"] == Decimal("69.113242743")
                for field in bounds:
                    assert not launch._within_limits(dict(record, **{field: False}))


def test_r5_admission_requires_current_evidence(tmp_path, monkeypatch):
    m, _, pin = _r5_inputs(tmp_path, monkeypatch)
    allocation = dict(lease_id="r5-test", manifest_sha256=pin.read_text().strip())
    projections = dict.fromkeys(CELLS, (.2, .3))

    def gate(change=None):
        _canaries(m, change=change, projections=projections, allocation=allocation)
        return launch.verify_dual_canary_receipts_for_training(
            m["out_dir"], manifest=m, synthetic=True, gross_elapsed_seconds=1, **allocation)

    assert Decimal(gate()["projected_gpu_h"]) == Decimal("1.442")
    for key, value in (("lease_id", "another-lease"), ("launch_manifest_sha256", "0" * 64),
                       ("cpu_certificate_sha256", "0" * 64), ("inference_config", {})):
        with pytest.raises(ValueError):
            gate(lambda receipt, meta: receipt.update({key: value}))
    # Re-sign both records to exercise semantic rejection independently of the HMAC and file digest.
    for side in (0, 1):
        fields = dict(canary_replay_adapter_sha256_between="b" * 64, canary_replay_pass2_trace_sha256="e" * 64,
                      canary_replay_mismatch_count=False, canary_replay_pass1_integrity_errors=-1,
                      canary_replay_pass2_rows=True, canary_replay_pass1_full_command_truncations=None,
                      canary_replay_version=None, inference_config={}, canary_equivalence_passed=True,
                      canary_equivalence_mismatch_count=0, reference_audit_seconds=1.)
        for key, value in fields.items():
            def change(*records):
                if value is None:
                    del records[side][key]
                else:
                    records[side][key] = value
            with pytest.raises(ValueError):
                gate(change)
    for stage in (*STAGES, "total"):
        for delta in (-NANO, NANO):
            def change(*records):
                key = stage + "_admit_gpu_h_exact"
                for record in records:
                    record[key] = str(Decimal(record[key]) + delta)
            with pytest.raises(ValueError):
                gate(change)


def _r5_h_canary(tmp_path, monkeypatch, *, synthetic):
    m, _, pin = _r5_inputs(tmp_path, monkeypatch, synthetic=synthetic)
    campaign = launch._Campaign(time.perf_counter(), proto._utc_now(), synthetic, None)
    campaign.manifest, campaign.out = m, Path(m["out_dir"])
    campaign.out.mkdir()
    campaign.acquire = campaign.check_time = lambda: None
    campaign.body.update(manifest_sha256=pin.read_text().strip(), lease_id="lease-r5")
    campaign.lease = dict(lease_id=campaign.body["lease_id"])
    ledger = launch._ledger(campaign.out, "H", m, synthetic)
    proto._create_receipt_key(ledger.key_path)
    _write(ledger.marker_paths["canary"], ledger._marker("r5-H", [], "canary"))
    profile = None if synthetic else dict(host=m["host"], world_size=2, gpu_indices=m["gpu_indices"],
                                          gpu_uuid_sha256s=m["expected_gpu_uuid_sha256s"])
    binding = dict(synthetic=synthetic, world_size=2, hardware_profile=proto._hardware_profile(profile, 2, synthetic),
                   source_parent_ledger_sha256=proto.SOURCE_PARENT_LEDGER_SHA256,
                   source_adapter_sha256=proto.C2C_CELL_CONFIG["H"]["source_adapter_sha256"],
                   cpu_certificate_sha256=m["cpu_certificate_sha256"],
                   implementation_files_sha256=m["implementation_files_sha256"])

    def settle(meta):
        body = dict(protocol=m["protocol"], stage="canary", cell="H", ledger_id="r5-H", lease_id="lease-r5",
                    launch_manifest_sha256=campaign.body["manifest_sha256"], schedule=proto.ROUTE_C_C2C_SCHEDULE,
                    stage_caps=ledger.caps, **binding, **meta)
        signed = proto.sign_c2c_receipt(body, ledger.key_path)
        digest = _write(runner._artifact(campaign.out, "H", "canary_receipt"), signed)
        event = dict(stage="canary", status="completed", pre_reservation_validation_seconds=0.,
                     wall_seconds=180., gpu_hours=.1, gpu_hours_exact="0.1", metadata=dict(meta, receipt_sha256=digest))
        _write(ledger.path, ledger._snapshot("r5-H", binding, [event]))

    return campaign, settle


def test_r5_h_to_g_admission_reserves_training_floor_and_rechecks_time(tmp_path, monkeypatch):
    campaign, settle = _r5_h_canary(tmp_path, monkeypatch, synthetic=False)
    settle(dict(_admission_fields("H", 1.5, 2.4), repricing_passed=True, **proto.C2C_PROVENANCE))
    # Stressed H costs are 2.595 for training and 3.0 for audit.
    h_outstanding, g_floor = Decimal("5.595"), Decimal("2.635043936")
    usable = (Decimal("21824") / 1800).quantize(NANO, rounding=ROUND_DOWN)
    cutoff = usable - h_outstanding - g_floor

    def dispatch(cell, stage):
        nonlocal elapsed
        assert stage == "canary"
        events.append(cell)
        if cell == "G":
            raise launch._Stop("G canary dispatched")
        campaign.active = dict(cell=cell, stage=stage)
        campaign.authenticate(cell, stage)
        campaign.active = None
        events.append("H authenticated")
        elapsed += delay * 1800

    campaign.stage = dispatch
    campaign.allocation_elapsed = lambda: elapsed
    for delta, delay in ((-NANO, 0), (0, 0), (NANO, 0), (0, NANO)):
        events = []
        elapsed = (cutoff + delta) * 1800
        assert cutoff + delta + delay + h_outstanding <= usable
        if delta + delay <= 0:
            with pytest.raises(launch._Stop, match="G canary dispatched"):
                campaign.execute()
            assert events == ["H", "H authenticated", "G"]
        else:
            with pytest.raises(ValueError, match="watchdog allowance before G canary"):
                campaign.execute()
            assert events == (["H", "H authenticated"] if delay else ["H"])


def test_r5_inconsistent_signed_h_replay_blocks_g_canary(tmp_path, monkeypatch):
    campaign, settle = _r5_h_canary(tmp_path, monkeypatch, synthetic=True)
    baseline = dict(_admission_fields("H", .2, .3), repricing_passed=True, **proto.C2C_PROVENANCE)
    dispatched = []

    def authenticate(cell, stage):
        dispatched.append((cell, stage))
        campaign.active = dict(cell=cell, stage=stage)
        campaign.authenticate(cell, stage)

    campaign.stage = authenticate
    settle(baseline)
    authenticate("H", "canary")
    dispatched.clear()
    with monkeypatch.context() as clock:
        clock.setattr(campaign, "allocation_elapsed", lambda: Decimal("21820"))
        with pytest.raises(ValueError, match="watchdog allowance before G canary"):
            campaign.execute()
    assert dispatched == [("H", "canary")]
    changed_shapes = dict(baseline["canary_replay_pass2_shape_histogram"], discovery={"3": 2})
    for change in (dict(canary_replay_pass2_shape_histogram=changed_shapes),
                   dict(canary_replay_adapter_sha256_after="e" * 64),
                   dict(canary_replay_pass1_full_command_truncations=1, canary_replay_full_command_truncations=1),
                   dict(canary_replay_pass2_integrity_errors=1, canary_audit_integrity_errors=1),
                   dict(canary_replay_mismatch_count=False), dict(canary_equivalence_passed=True)):
        dispatched.clear()
        settle(dict(baseline, **change))
        with pytest.raises(ValueError):
            campaign.execute()
        assert dispatched == [("H", "canary")]


def test_r5_settled_arm_and_audit_boundaries(tmp_path, monkeypatch):
    m, _, _ = _r5_inputs(tmp_path, monkeypatch)
    out = Path(m["out_dir"])

    def gate():
        return launch.verify_dual_canary_receipts_for_training(out, manifest=m, synthetic=True,
                                                               gross_elapsed_seconds=0)

    for cell, residual in (("H", "0.155"), ("G", "0.132")):
        for delta in (-NANO, 0, NANO):
            projections = {"H": (1.5, 2.56), "G": (1.6, 2.56)}
            # Stressed train charges are 2.595 and 2.768. Settle the canary at the remaining arm limit.
            _canaries(m, projections=projections)
            ledger = launch._ledger(out, cell, m, True)
            state = _load(ledger.path)
            del state["receipt_sha256"], state["hmac_sha256"]
            state["total_spent_exact"] = state["events"][0]["gpu_hours_exact"] = str(Decimal(residual) + delta)
            _write(ledger.path, proto.sign_c2c_receipt(state, ledger.key_path))
            with nullcontext() if delta <= 0 else pytest.raises(ValueError):
                gate()
            # A signed balance must equal the actual settled events on both sides of the boundary.
            if delta:
                state["total_spent_exact"] = str(Decimal(residual) - delta)
                _write(ledger.path, proto.sign_c2c_receipt(state, ledger.key_path))
                with pytest.raises(ValueError):
                    gate()
            raw_audit = float((Decimal("3.2") + delta) / Decimal("1.25"))
            projections[cell] = (1.5, raw_audit)
            _canaries(m, projections=projections)
            with nullcontext() if delta <= 0 else pytest.raises(ValueError):
                gate()


@pytest.mark.parametrize("release,trigger",
    [(90., "21824.000000000"), (100., "21814.000000000"), (120., "21794.000000000")])
def test_r5_cli_and_watchdog_use_external_stop_trigger(tmp_path, monkeypatch, release, trigger):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch, external_release_allowance_seconds=release)
    assert m["timing_reserves"] == dict(shutdown_margin_seconds=30., kill_timeout_seconds=5.,
                                         external_release_allowance_seconds=release, clock_poll_uncertainty_seconds=10.)
    assert m["gross_cap_seconds"] == "21924.000000000"
    assert Decimal(m["effective_external_reserve_seconds"]) == release + 10
    assert m["external_stop_trigger_seconds"] == trigger
    for key in ("external_release_allowance_seconds", "clock_poll_uncertainty_seconds"):
        for delta in (-NANO, NANO):
            value = float(Decimal(str(launch._R5_RESERVES[key])) + delta)
            candidate = dict(m, timing_reserves=dict(m["timing_reserves"], **{key: value}))
            if delta < 0:
                with pytest.raises(ValueError):
                    launch._r5_timing(candidate)
            else:
                candidate.update(launch._r5_timing(candidate))
                launch._check_manifest(candidate, True, None)
    # Use the last representable charge under the trigger, then exceed it by one nanohour.
    _canaries(m, projections=dict.fromkeys(CELLS, (1.5, 2.56)))
    projected = Decimal("11.59")
    cutoff = (Decimal(trigger) / 1800).quantize(NANO, rounding=ROUND_DOWN)
    for delta in (0, NANO):
        with nullcontext() if delta == 0 else pytest.raises(ValueError, match="watchdog"):
            gate = launch.verify_dual_canary_receipts_for_training(
                m["out_dir"], manifest=m, synthetic=True, gross_elapsed_seconds=(cutoff - projected + delta) * 1800)
            assert Decimal(gate["projected_gpu_h"]) == projected
    # The watchdog consumes a separate fresh destination under the same one-use amendment.
    cli_path = tmp_path / "from-cli.json"
    out = tmp_path / "watchdog"
    common = ["--synthetic", "--manifest", str(cli_path), "--job-id", m["job_id"], "--out-dir", str(out),
              "--amendment", R5, "--consumption-marker", m["consumption_marker_path"],
              "--external-release-allowance-seconds", str(release), "--clock-poll-uncertainty-seconds", "10"]
    archive = []
    for prefix, prior in zip(("prior", "prior-run2", "prior-run3", "prior-run4"), m["archived_prior_attempts"],
                             strict=True):
        archive.extend([f"--{prefix}-out-dir", prior["prior_out_dir"],
                        f"--{prefix}-lease-path", prior["prior_lease_path"]])
    assert launch.main(["build-manifest", *common, "--datasets-dir", m["datasets_dir"], "--gpu-indices", "0", "1",
                        "--lease-path", m["lease_path"], "--campaign-id", m["campaign_id"], *archive,
                        "--expected-gpu-uuid-sha256s", *m["expected_gpu_uuid_sha256s"]]) == 0
    cli = _load(cli_path)
    deadlines, survived_before_trigger = [], []

    def at_deadline(campaign):
        deadlines.append(campaign.gross_deadline)
        campaign.allocation_elapsed = lambda: Decimal(trigger) - NANO
        campaign.check_time()
        survived_before_trigger.append(True)
        campaign.allocation_elapsed = lambda: Decimal(trigger)
        campaign.check_time()

    monkeypatch.setattr(launch._Campaign, "execute", at_deadline)
    assert launch.main(["launch", *common, "--pin-path", str(_pin(cli_path, cli))]) == 1
    outer = _outer(cli)
    assert deadlines == [Decimal(trigger)]
    assert survived_before_trigger == [True]
    assert outer["status"] == "gross_cap_exceeded" and not outer["worker_pids"]
    assert outer["external_stop_trigger_seconds"] == outer["gross_deadline_seconds"] == trigger
    marker = Path(cli["consumption_marker_path"])
    consumed = marker.read_bytes()
    retry = dict(cli, campaign_id="another-campaign", out_dir=str(tmp_path / "retry"),
                 registry_dir=str(tmp_path / "new-registry"), lease_path=str(tmp_path / "new-lease.json"))
    assert _r5_launch(path, _pin(path, retry), retry) == 1
    assert deadlines == [Decimal(trigger)] and marker.read_bytes() == consumed


def test_r5_supervisor_cancels_stalled_worker_and_verifies_release(tmp_path, monkeypatch):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch)
    job, node = m["job_id"], socket.gethostname()
    start = int(launch._epoch()) - 180
    now = Decimal(start + 21821)
    marker, state, evidence = tmp_path / "done", tmp_path / "queue.json", tmp_path / "release.json"
    task = dict(id=job, node=node, status="running", submitted_at=start, started_at=start + 180,
                reserve_until_file=str(marker))
    owner = dict(owner_task_id=job, nodes=[node], until_file=str(marker), created_at=start)
    _write(state, dict(tasks=[task], node_reservations=[owner]))
    probes, releases = [], []

    def advance(seconds):
        nonlocal now
        now += Decimal(str(seconds))

    def cancel(job_id):
        assert job_id == job and now == start + 21824 and proto._posix_alive(child.pid)
        child.terminate()
        assert child.wait(timeout=5) == 1 and not proto._posix_alive(child.pid)
        advance(12)
        task.update(status="cancelled", finished_at=int(now))
        _write(state, dict(tasks=[task], node_reservations=[owner]))

    def probe(indices):
        assert not proto._posix_alive(child.pid) and not marker.exists()
        probes.append(indices)
        return []

    def release(job_id):
        assert _load(marker) == dict(job_id=job, idle_gpu_indices=[0, 1]) and probes == [[0, 1]]
        releases.append(job_id)
        advance(78)
        _write(state, dict(tasks=[task], node_reservations=[]))

    # Stall inside the actual launcher, leaving only its SIGTERM handler and receipt sealing live.
    bootstrap = """
import time
from hegel_o2o.cross_domain_revision import route_c_c2c_launcher as launch

def stall(campaign):
    print(campaign.body["allocation_start_epoch"], flush=True)
    while not campaign.interrupt:
        time.sleep(.01)

launch._Campaign.execute = stall
raise SystemExit(launch.main())
"""
    args = [sys.executable, "-c", bootstrap, "launch", "--synthetic", "--manifest", str(path), "--pin-path", str(pin),
            "--amendment", R5, "--job-id", job, "--consumption-marker", m["consumption_marker_path"],
            "--out-dir", m["out_dir"], "--allocation-start-epoch", str(start)]
    monkeypatch.setattr(launch, "_default_gpu_process_probe", probe)
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == str(start)
            result = launch.supervise_c2c_scheduler_allocation(
                job_id=job, evidence_path=evidence, common_exclusive_start_epoch=start, state_path=state,
                owner_pid=child.pid, show_task_fn=lambda _: task, cancel_task_fn=cancel, clock_fn=lambda: now,
                sleep_fn=advance, release_node_fn=release)
        finally:
            if child.poll() is None:
                child.kill()
    assert result["external_stop_triggered"] is True and Decimal(result["external_stop_elapsed_seconds"]) == 21824
    assert Decimal(result["external_stop_triggered_at_epoch"]) == start + 21824
    assert result["within_gross_cap_seconds"] is True and Decimal(result["exit_to_release_seconds"]) == 78
    record = result["evidence"]
    assert releases == [job] and record == _load(evidence) and record["released"] is True
    assert record["gpu_idle_verified"] is True and record["idle_gpu_indices"] == [0, 1]
    assert Decimal(record["exclusive_reservation_seconds"]) == 21914 <= 21924
    outer = _outer(m)
    assert outer["status"] == "interrupted" and outer["trigger"] == "SIGTERM" and outer["owner_pid"] == child.pid
    final = launch.finalize_post_release_reconciliation(m["out_dir"], release_evidence_path=evidence)
    assert result["common_exclusive_start_epoch"] == outer["allocation_start_epoch"] == final["common_exclusive_start_epoch"]
    assert final["start_clock_gap_seconds"] == "0" and final["release_evidence_sha256"] == record["evidence_sha256"]


@pytest.mark.parametrize("overrun", [False, True])
def test_r5_supervisor_cli_normal_completion_and_release_overrun(tmp_path, monkeypatch, capsys, overrun):
    job, node = "t300005", socket.gethostname()
    state, gate, marker = tmp_path / "queue.json", tmp_path / "ready", tmp_path / "done"
    evidence, script = tmp_path / "release.json", tmp_path / "scheduler.py"
    gate.touch()
    os.utime(gate, (820, 820))
    task = dict(id=job, node=node, status="running" if overrun else "done", submitted_at=850, started_at=1000)
    if not overrun:
        task["finished_at"] = 2800
    owner = dict(owner_task_id=job, nodes=[node], until_file=str(marker))
    _write(state, dict(tasks=[task], node_reservations=[owner]))
    now = Decimal(820 + 21824 if overrun else 2980)
    cancelled = []

    def output(args, timeout_seconds=10):
        nonlocal now
        assert args[:2] == ["python3", str(script)]
        if args[2:] == ["show", job]:
            return json.dumps(task)
        if args[2:] == ["cancel", job, "--force", "--force-lock-wait"]:
            cancelled.append(job)
            task.update(status="cancelled", finished_at=int(now))
            _write(state, dict(tasks=[task], node_reservations=[owner]))
            return "cancelled"
        assert args[2:] == ["release-node", "--owner-task", job]
        _write(state, dict(tasks=[task], node_reservations=[]))
        if overrun:
            now += 100 + NANO
        return "released"

    monkeypatch.setattr(launch, "_scheduler_output", output)
    monkeypatch.setattr(launch, "_epoch", lambda: now)
    monkeypatch.setattr(launch, "_default_gpu_process_probe", lambda indices: [])
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("Unexpected sleep"))
    args = ["supervise-allocation", "--job-id", job, "--release-evidence", str(evidence),
            "--reservation-start-epoch", "900", "--ready-gate-path", str(gate), "--state-path", str(state),
            "--scheduler-path", str(script), "--reserve-until-file", str(marker)]
    assert launch.main(args) == int(overrun)
    result = json.loads(capsys.readouterr().out)
    assert result["evidence"] == _load(evidence) and result["evidence"]["gpu_idle_verified"] is True
    assert result["external_stop_triggered"] is overrun and cancelled == ([job] if overrun else [])
    assert result["within_gross_cap_seconds"] is (not overrun)
    assert Decimal(result["common_exclusive_start_epoch"]) == 820
    assert Decimal(result["exclusive_reservation_seconds"]) == (21924 + NANO if overrun else 2160)


def test_r5_supervisor_enforces_reserve_and_cancel_timeout(tmp_path):
    job, now = "t300005", Decimal(21824)
    evidence = tmp_path / "release.json"
    cancelled = []

    def advance(seconds):
        nonlocal now
        now += Decimal(str(seconds))

    args = dict(job_id=job, evidence_path=evidence, common_exclusive_start_epoch=900,
                show_task_fn=lambda j: dict(id=j, status="running", submitted_at=0, started_at=100),
                cancel_task_fn=cancelled.append, clock_fn=lambda: now, sleep_fn=advance)
    with pytest.raises(ValueError, match="100 seconds"):
        launch.supervise_c2c_scheduler_allocation(**args, external_stop_trigger_seconds=21824 + NANO)
    assert not cancelled
    with pytest.raises(TimeoutError, match="Controller cancel did not terminate task within timeout"):
        launch.supervise_c2c_scheduler_allocation(**args, cancel_timeout_seconds=1.25)
    assert now == Decimal("21825.25") and cancelled == [job] and not evidence.exists()


@pytest.mark.parametrize("mode", ["wake_at_trigger", "slow_show_timeout"])
def test_r5_supervisor_cancels_at_trigger_without_waiting_on_blocking_show(tmp_path, monkeypatch, mode):
    job, node = "t300005", socket.gethostname()
    state, marker = tmp_path / "queue.json", tmp_path / "done"
    evidence, script = tmp_path / "release.json", tmp_path / "scheduler.py"
    start = Decimal(1000)
    now = start + Decimal(21822)
    task = dict(id=job, node=node, status="running", submitted_at=int(start), started_at=int(start))
    owner = dict(owner_task_id=job, nodes=[node], until_file=str(marker))
    _write(state, dict(tasks=[task], node_reservations=[owner]))
    events, releases = [], []

    def advance(seconds):
        nonlocal now
        events.append(("sleep", float(seconds), now - start))
        now += Decimal(str(seconds))

    def show(j):
        nonlocal now
        assert j == job
        events.append(("show", now - start))
        if mode == "slow_show_timeout" and not any(e[0] == "cancel" for e in events):
            now = start + Decimal(21824)
            raise subprocess.TimeoutExpired(["python3", str(script), "show", job], timeout=2.0)
        return dict(task)

    def cancel(j):
        nonlocal now
        assert j == job
        events.append(("cancel", now - start))
        task.update(status="cancelled", finished_at=int(now))
        _write(state, dict(tasks=[task], node_reservations=[owner]))

    def release(j):
        nonlocal now
        releases.append(j)
        now += Decimal(50)
        _write(state, dict(tasks=[task], node_reservations=[]))

    result = launch.supervise_c2c_scheduler_allocation(
        job_id=job, evidence_path=evidence, common_exclusive_start_epoch=start,
        state_path=state, scheduler_path=script, reserve_until_file=marker,
        poll_interval_seconds=2.0, cancel_poll_interval_seconds=0.5, cancel_timeout_seconds=10.0,
        show_task_fn=show, cancel_task_fn=cancel, clock_fn=lambda: now, sleep_fn=advance,
        is_pid_alive=lambda _: False, gpu_process_probe=lambda: [], release_node_fn=release)
    assert result["external_stop_triggered"] is True
    assert Decimal(result["external_stop_elapsed_seconds"]) == Decimal(21824)
    assert result["within_gross_cap_seconds"] is True
    assert Decimal(result["exclusive_reservation_seconds"]) == Decimal(21874)
    assert releases == [job] and result["evidence"]["gpu_idle_verified"] is True
    assert result["evidence"]["idle_gpu_indices"] == [0, 1]
    if mode == "wake_at_trigger":
        # After waking at 21,824 s, cancel MUST fire BEFORE the next blocking show.
        cancel_idx = next(i for i, e in enumerate(events) if e[0] == "cancel")
        assert events[cancel_idx - 1][0] == "sleep" and events[cancel_idx] == ("cancel", Decimal(21824))
    else:
        assert ("cancel", Decimal(21824)) in events


def test_r5_release_requires_common_earliest_start_and_authoritative_end(tmp_path, monkeypatch):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch)
    out, lease = Path(m["out_dir"]), Path(m["lease_path"])

    def stop(campaign):
        owner = proto.JobLifetimeReservationSupervisor(lease).acquire(m["job_id"], os.getpid(), [51, 52])
        campaign.body.update(status="stage_failed", lease_id=owner["lease_id"], worker_pids=owner["worker_pids"])

    monkeypatch.setattr(launch._Campaign, "execute", stop)
    assert _r5_launch(path, pin, m) == 1
    outer = _outer(m)
    # Model the production controller's release checks with an isolated signed worker fixture.
    del outer["receipt_sha256"], outer["hmac_sha256"]
    outer = proto.sign_c2c_receipt(dict(outer, synthetic=False), out / launch.OUTER_KEY)
    _write(out / launch.OUTER_RECEIPT, outer)
    args = dict(lease_path=lease, lease_id=outer["lease_id"], is_pid_alive=lambda _: False,
                gpu_process_probe=lambda: [])
    with pytest.raises(ValueError):
        launch.finalize_post_release_reconciliation(out, **args)
    start, end = map(Decimal, (outer["allocation_start_epoch"], outer["alloc_end_epoch"]))
    evidence = out / "controller.json"
    record = dict(job_id=m["job_id"], scheduler_kind="scheduleurm", released=True, gpu_idle_verified=True,
                  idle_gpu_indices=[0, 1], reservation_start_epoch=str(start), task_wall_seconds="900",
                  authoritative_released_at_epoch=str(start + 1800), authoritative_released_at_utc=proto._utc_now(),
                  exclusive_reservation_seconds="1800")
    for change in (dict(reservation_start_epoch=str(start + NANO)),
                   dict(authoritative_released_at_epoch=str(end - NANO)),
                   dict(exclusive_reservation_seconds=str(Decimal(1800) - NANO)),
                   dict(gpu_idle_verified=False), dict(idle_gpu_indices=[0]), dict(idle_gpu_indices=[0, 0])):
        changed = dict(record, **change)
        _write(evidence, dict(changed, evidence_sha256=proto._digest(changed)))
        with pytest.raises(ValueError):
            launch.finalize_post_release_reconciliation(out, release_evidence_path=evidence, **args)
        assert _load(lease)["status"] == "active" and not (out / launch.POST_RELEASE_RECEIPT).exists()
    record.update(reservation_start_epoch=str(start - Decimal(".25")), exclusive_reservation_seconds="1800.25")
    _write(evidence, dict(record, evidence_sha256=proto._digest(record)))
    final = launch.finalize_post_release_reconciliation(out, release_evidence_path=evidence, **args)
    assert final["common_exclusive_start_epoch"] == record["reservation_start_epoch"]
    assert final["start_clock_gap_seconds"] == "0" and _load(lease)["status"] == "released"
    assert Decimal(final["exclusive_reservation_seconds"]) == Decimal("1800.25")
    assert final == launch.finalize_post_release_reconciliation(out, release_evidence_path=evidence, **args)


@pytest.mark.parametrize("scenario", ["paired", "token_diff"])
def test_r5_two_rank_gloo_replay_quarantine_and_release(tmp_path, monkeypatch, scenario):
    m, path, pin = _r5_inputs(tmp_path, monkeypatch)
    _inject_worker_fixture(monkeypatch, scenario)
    start = launch._epoch() - 1
    result = _r5_launch(path, pin, m, poll_interval_seconds=.02, allocation_start_epoch=start)
    outer, out = _outer(m), Path(m["out_dir"])
    assert len(set(outer["worker_pids"])) == 2
    assert outer["archived_prior_attempts"] == m["archived_prior_attempts"]
    assert outer["inference_config"] == m["inference_config"] == proto.C2C_INFERENCE_CONFIG
    assert outer["gross_deadline_seconds"] == outer["external_stop_trigger_seconds"] == "21824.000000000"
    assert _load(Path(m["lease_path"]))["status"] == "active"
    final = _controller_settlement(m, outer, monkeypatch)
    evidence = _load(out / f"c2c_release_evidence_{m['job_id']}.json")
    assert evidence["gpu_idle_verified"] is True and evidence["idle_gpu_indices"] == [0, 1]
    assert final["release_evidence_sha256"] == evidence["evidence_sha256"]
    assert final["authoritative_released_at_utc"] == evidence["authoritative_released_at_utc"]
    assert outer["allocation_start_epoch"] == final["common_exclusive_start_epoch"] == str(start)
    assert final["start_clock_gap_seconds"] == "0"
    for key in ("external_planning_reserves", "idle_reservation_adjustment"):
        assert final[key] == outer[key] == m[key]
    assert final["final_reconciled_gpu_h"] == "1.000000000" and final["final_cumulative_gpu_h"] == "57.930367417"
    assert final["planning_combined_c2c_gross_gpu_h"] == "3.710663549"
    assert final["planning_cumulative_gpu_h"] == "57.933242743"
    stages = [(item["cell"], item["stage"]) for item in outer["stages"]]
    if scenario == "token_diff":
        assert result == 1 and outer["status"] == "stage_failed" and outer["trigger"] == "rank_failure"
        assert stages == [("H", "canary")] and outer["stages"][0]["inner_status"] == "completed"
        assert not outer["forced_sigkill_pids"] and not outer["unreaped_pids"]
        assert len(outer["quarantined_artifacts"]) == 2 and outer["no_successful_publication_for_aborted_stage"]
        assert not any(path.exists() for path in launch._stage_outputs(out, "H", "canary"))
        assert not runner._artifact(out, "G", "gpu_hours").exists()
        assert not any(path.exists() for cell in CELLS for path in launch._stage_outputs(out, cell, "train"))
        quarantine = out / launch._QUARANTINE / "H_canary"
        receipt, report = map(_load, launch._stage_outputs(quarantine, "H", "canary"))
        assert proto.verify_c2c_receipt(receipt, out / proto.c2c_filename("H", "receipt_key.hex"))
        assert receipt["canary_replay_passed"] is report["repricing_passed"] is False
        assert report["canary_replay_mismatch_count"] == 1 and report["canary_replay_rows_compared"] == 96
        mismatch, = report["canary_replay_first_mismatches"]
        assert (mismatch["bank"], mismatch["index"]) == ("discovery", 5)
        assert "delivery" in mismatch["fields"] and "actor_ids" in mismatch["turn_fields"]
        with pytest.raises(ValueError):
            launch.verify_completed_c2c_campaign(out, synthetic=True)
        return
    assert result == 0 and outer["status"] == "completed" and stages == list(launch.AUTHORIZED_STAGE_SEQUENCE)
    assert outer["worker_returncodes"] == [0, 0] and all(s["published_success"] for s in outer["stages"])
    pair = runner.evaluate_c2c_pair(out_dir=out, synthetic=True)
    assert pair["pair_complete_for_prospective_dev_request"] and pair == outer["pair_evaluation"]
    assert launch.verify_completed_c2c_campaign(out, synthetic=True) == pair
    for cell in CELLS:
        state = _load(runner._artifact(out, cell, "gpu_hours"))
        assert state["total_gpu_h_actual"] == 0 and state["inference_config"] == m["inference_config"]
        for stage, event in zip(STAGES, state["events"], strict=True):
            receipt = _load(runner._artifact(out, cell, stage + "_receipt"))
            assert receipt["lease_id"] == outer["lease_id"]
            assert receipt["launch_manifest_sha256"] == outer["manifest_sha256"]
            assert receipt["inference_config"] == event["metadata"]["inference_config"] == m["inference_config"]
        report = _load(runner._artifact(out, cell, "canary_report"))
        assert proto._passed_canary_checks(report) and proto._passed_canary_checks(state["events"][0]["metadata"])
        assert report["repricing_passed"] and report["canary_replay_rows_compared"] == 96
        assert report["audit_seconds"] == max(report[f"canary_replay_pass{n}_seconds"] for n in (1, 2))
        audit = _load(runner._artifact(out, cell, "train_audit_receipt"))
        for kind in ("discovery", "settlement", "routing"):
            for n in (1, 2):
                timing = report[f"canary_replay_pass{n}_timing_breakdown"]
                assert timing[kind]["local_initial_sizes"] == [[4], [4]]
            group = "regression_controls:" + kind
            assert audit["audit_timing_breakdown"][group]["local_initial_sizes"] == [[12], [12]]
            assert audit["audit_shape_histogram"][group] == {"12": 2}
    del final["receipt_sha256"], final["hmac_sha256"]
    for key in ("combined_c2c_gross_gpu_h", "planning_combined_c2c_gross_gpu_h", "planning_cumulative_gpu_h"):
        for delta in (-NANO, NANO):
            changed = dict(final, **{key: str(Decimal(final[key]) + delta)})
            _write(out / launch.POST_RELEASE_RECEIPT, proto.sign_c2c_receipt(changed, out / launch.OUTER_KEY))
            with pytest.raises(ValueError):
                launch.verify_completed_c2c_campaign(out, synthetic=True)


@pytest.mark.parametrize("mode", [
    "early_show", "show_twice", "show_floor", "cancel_unknown", "lost_ack", "slow_chain", "no_status",
    "fresh_clock",
])
def test_r5_controller_rpc_deadlines_and_recovery(tmp_path, mode):
    """Mock only RPCs, queue and time. Exercise default scheduler and remote probe paths."""
    from unittest.mock import patch

    job, node, host = "t300005", "fixture-node", "fixture-host"
    state, evidence, marker = (tmp_path / f for f in ("queue.json", "evidence.json", "done"))
    slow = mode in ("slow_chain", "lost_ack")
    trigger = Decimal(21794 if mode == "slow_chain" else 21824)
    now = Decimal({"early_show": "21000", "show_twice": "21000", "show_floor": "21823.95"}.get(mode, str(trigger)))
    task = dict(id=job, node=node, status="running", submitted_at=0, started_at=1)
    owner = dict(nodes=[node], owner_task_id=job, until_file=str(marker), created_at=0)
    calls, cancels = [], []

    def save(active=True):
        _write(state, dict(tasks=[task], node_reservations=[owner] if active else []))

    def advance(seconds):
        nonlocal now
        now += Decimal(str(seconds))

    def output(args, timeout_seconds=10):
        kind = args[4] if args[0] == "ssh" else args[2]
        budget = Decimal(str(timeout_seconds))
        assert budget > 0
        calls.append(kind)
        if kind == "cancel":
            cancels.append(now)
            if mode == "cancel_unknown" and len(cancels) == 1:
                advance(budget)
                raise subprocess.TimeoutExpired(args, timeout_seconds)
            if slow:
                advance(min(budget, Decimal("59.9")))
            task.update(status="cancelled", finished_at=float(now))
            save()
            if slow and budget < Decimal("59.9"):
                raise subprocess.TimeoutExpired(args, timeout_seconds)
            return ""
        if kind == "show":
            if mode == "fresh_clock":
                assert budget == Decimal("0.4")
            if (mode == "no_status" or (mode in ("early_show", "show_floor") and len(calls) == 1)
                    or (mode == "show_twice" and len(calls) <= 2)):
                advance(budget)
                raise subprocess.TimeoutExpired(args, timeout_seconds)
        if slow:
            assert budget >= Decimal("9.9")
            advance("9.9")
        if kind == "show":
            return json.dumps(task)
        if kind == "hostname":
            return host
        if kind == "ps":
            return "28000"
        if kind == "nvidia-smi":
            assert args[6] == "0,1" and not marker.exists()
            return ""
        assert kind == "release-node" and marker.exists()
        save(False)
        return ""

    def delayed_cancel(job_id):
        assert job_id == job
        cancels.append(now)
        advance("39.6")
        task.update(status="cancelled", finished_at=float(now))
        save()

    save()
    with patch.object(launch, "_scheduler_output", output):
        try:
            result = launch.supervise_c2c_scheduler_allocation(
                job_id=job, evidence_path=evidence, state_path=state, scheduler_path=tmp_path / "scheduler.py",
                reserve_until_file=marker, common_exclusive_start_epoch=0, host=host, owner_pid=501,
                worker_pids=[502, 503], clock_fn=lambda: now, sleep_fn=advance,
                cancel_task_fn=delayed_cancel if mode == "fresh_clock" else None,
                external_stop_trigger_seconds=trigger, cancel_timeout_seconds=70 if mode == "slow_chain" else 60)
        except TimeoutError:
            assert mode == "no_status" and now <= 21864 and cancels == [trigger]
            assert "release-node" not in calls and not marker.exists() and not evidence.exists()
            return
    assert mode != "no_status" and result["within_gross_cap_seconds"] is True
    assert result["evidence"]["idle_gpu_indices"] == [0, 1] and calls.count("release-node") == 1
    assert Decimal(result["exclusive_reservation_seconds"]) == now <= 21914
    assert cancels[0] < trigger if mode == "show_twice" else cancels[0] == trigger
    if mode == "cancel_unknown":
        assert calls[:4] == ["cancel", "show", "cancel", "show"]
    else:
        assert len(cancels) == 1
    if mode == "slow_chain":
        assert now == Decimal("21903.4")
