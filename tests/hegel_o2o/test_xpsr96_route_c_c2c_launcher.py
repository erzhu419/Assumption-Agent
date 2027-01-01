"""CPU contracts for the external C2c allocation owner and rank watchdog."""

from contextlib import nullcontext
from decimal import Decimal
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
        (datasets / CERT).write_bytes((DOCS / CERT).read_bytes())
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


def test_certified_29_file_closure_and_r3_certificate_unchanged():
    assert not os.path.lexists(runner._LAUNCH_PIN)
    raw = (DOCS / CERT).read_bytes()
    assert sha256(raw).hexdigest() == launch.PUBLISHED_C2C_R3_CERTIFICATE_SHA256 == (
        "a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29")
    files = proto.current_c2c_implementation_files_sha256()
    assert len(files) == 29 and files == json.loads(raw)["implementation_files_sha256"]
    assert sha256(Path(__file__).with_name("test_xpsr96_route_c_c2c.py").read_bytes()).hexdigest() == (
        "155cc3e692b961cb3664191074eb91ff4019718680001e4f786132dbd069dcc0")
    assert sha256((DOCS / "XPSR96_ROUTE_C_C2C_CPU_CERTIFICATION_REPORT.md").read_bytes()).hexdigest() == (
        "03e764356ff7ffb07f89c14630554e93a710302a5c8b8dd8e130fd8eb2298388")
    caps = launch.AUTHORIZED_STAGE_CAPS_EXACT
    assert caps == {c: {k: str(v) for k, v in row.items()}
                    for c, row in json.loads(raw)["budget_repricing"]["caps"].items()}
    total = sum(Decimal(caps[c][s]) for c in CELLS for s in STAGES)
    assert total == Decimal("12.377616015")
    assert (launch.AUTHORIZED_GROSS_HARD_CAP_GPU_H - total) * 1800 == Decimal("40.291173")
    assert launch.AUTHORIZED_CUMULATIVE_CEILING_GPU_H == Decimal("66.6500")
    assert launch.RATIFIED_CARRY_IN_GPU_H == Decimal("54.222579194")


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


def test_option_a_production_pins_limits_and_runner_compatibility(tmp_path, monkeypatch):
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
        allocation_wall_seconds=debit * 1800)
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
    with pytest.raises(SystemExit) as error:
        launch.main(args)
    assert error.value.code == 2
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


def _canaries(m, *, change=None, projections=None):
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
        caps = proto._stage_caps(m["caps"][cell], True)
        receipt = dict(binding, stage="canary", stage_caps={k: float(v) for k, v in caps.items()}, **meta)
        if cell == "G" and change:
            change(receipt, meta)
        signed = proto.sign_c2c_receipt(receipt, ledger.key_path)
        meta["receipt_sha256"] = _write(runner._artifact(out, cell, "canary_receipt"), signed)
        state = dict(binding, caps_exact=m["caps"][cell], events=[dict(stage="canary", status="completed", metadata=meta)],
                     total_spent_exact="0.1")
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
                        **proto.C2C_PROVENANCE)
            if name == "canary":
                meta.update(canary_audit_integrity_errors=0, repricing_passed=True, train_proj_gpu_h=2.70,
                            train_audit_proj_gpu_h=h_audit if cell == "H" else g_audit)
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


def test_failed_preflight_without_lease_requires_inactive_job_before_signing(tmp_path, monkeypatch):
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

    monkeypatch.setattr(launch, "_scheduler_wall_seconds", wall)
    final = launch.finalize_post_release_reconciliation(out, job_id="job-37", is_allocation_active=inactive)
    assert final == _load(target) and proto.verify_c2c_receipt(final, out / launch.OUTER_KEY)
    assert final["outer_receipt_sha256"] == outer["receipt_sha256"]
    assert final["lease_id"] is None and final["job_id"] == "job-37"
    assert Decimal(final["final_reconciled_gpu_h"]) == 1
    assert Decimal(final["final_cumulative_gpu_h"]) == launch.RATIFIED_CARRY_IN_GPU_H + 1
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
    if scenario in ("paired", "scientific", "integrity"):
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
    scores = runpy.run_path(str(Path(__file__).with_name("test_xpsr96_route_c_c2c.py")))["_scores"]

    def banks(directory, cell, cert, *, banks_required):
        assert cert["synthetic"] is True and torch.distributed.get_backend() == "gloo"
        assert torch.distributed.get_world_size() == 2
        assert tuple(banks_required) in (runner.data._BLOCKS, runner.data._AUDIT,
                                         (runner.data._BLOCKS[0], runner.data._CANARY))
        return {"cell": cell}

    def fit(bundle, banks, *, canary, tiny, stats):
        assert tiny and bundle.device.type == "cpu"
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

    def audit(bundle, banks, arm, *, tiny):
        assert tiny
        return {banks["cell"]: [dict(integrity_errors=0)]}

    def summarize(banks, results):
        census = scores()
        if banks["cell"] == "H":
            if scenario == "scientific":
                census["width_surrogate"]["check_3"] = 425
            if scenario == "integrity":
                census["integrity_errors"] = 1
        return census

    runner.data.load_c2c_cell_datasets = banks
    runner.data.canary_audit = lambda batch: batch
    runner._fit = fit
    runner._audit = audit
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
