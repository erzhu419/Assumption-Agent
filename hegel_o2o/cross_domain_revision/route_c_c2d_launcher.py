"""External owner for the matched C2d TRAIN campaign and its closed C2c history."""

import argparse
from copy import deepcopy
import ctypes
from decimal import Decimal
import gc
from itertools import combinations
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from . import route_c_c2c_launcher as c2c, route_c_c2c_protocol as c2c_proto
from . import route_c_c2d_protocol as proto, route_c_c2d_runner as runner
from .neural_data import _digest, _json
from .neural_protocol import valid_sha256
from .route_c_c2c_launcher import _amount, _file, _path, _require, _resolved, _unused
from .route_c_p2_protocol import _publish_once, _read_record
from .route_c_p2_runner import _file_digest


C2D_CAMPAIGN_ID_PREFIX = "xpsr96_c2d_v1"
C2D_AMENDMENT_ID = "c2d_v1_opt_b12_symm"
C2D_CONSUMPTION_MARKER_NAME = "c2d_v1_opt_b12_symm_amendment_consumed.json"
C2D_OUTER_RECEIPT = "c2d_outer_allocation_receipt.json"
C2D_OUTER_KEY = "c2d_outer_receipt_key.hex"
C2D_POST_RELEASE_RECEIPT = "c2d_post_release_reconciliation.json"
C2D_RUNNING = "c2d_outer_allocation_state.json"
C2D_QUARANTINE = "quarantined_aborted_artifacts"
C2D_EXPECTED_GPU_MODEL = "RTX 3080 Ti"
C2D_EXPECTED_GPU_UUID_SHA256S = c2c.ARCHIVED_RUN4_GPU_UUID_SHA256S
C2D_STAGE_SEQUENCE = c2c.AUTHORIZED_STAGE_SEQUENCE
_C2D_LAUNCH_PIN = runner._C2D_LAUNCH_PIN
_CELLS = proto.C2D_CELLS
_STAGES = tuple(runner._COUNTS)
_MODULE = "hegel_o2o.cross_domain_revision.route_c_c2d_launcher"
_PAIR = "pair_complete_for_prospective_dev_request"

PUBLISHED_C2D_CPU_CERTIFICATE_SHA256 = "d6c67ad66a17a8a06a4ace961054e3a74256b761f6fba884d4a71cf9a64d9afb"
C2D_BUDGET_AMENDMENT_RATIFIED = True
AUTHORIZED_C2D_GROSS_CAP_GPU_H = "15.000000000"
AUTHORIZED_C2D_COMBINED_CEILING_GPU_H = "24.232004837"
AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H = "78.454584031"
AUTHORIZED_C2D_STAGE_CAPS_EXACT = {
    "H": {"canary": "0.250000000", "train": "3.950000000", "train_audit": "3.200000000", "total": "7.400000000"},
    "G": {"canary": "0.250000000", "train": "4.130000000", "train_audit": "3.100000000", "total": "7.480000000"},
}

ARCHIVED_RUN5_TASK_ID = "t246129"
ARCHIVED_RUN5_LEASE_ID = "d6d34bf57ef248a49713e83d1e759aef"
ARCHIVED_RUN5_MANIFEST_SHA256 = "e95ca9f45269b55d34c3a5f26ca2ae550d405d1f12e89815ac0977089f40f58b"
ARCHIVED_RUN5_OUTER_RECEIPT_FILE_SHA256 = "25dddbc823dfe3ce63da959deb6dbea7eb723789cea897fbc9acaaaac2172b9b"
ARCHIVED_RUN5_OUTER_RECEIPT_SHA256 = "3cacbcde70956f463426dfaeaf368c3b340e865db5ebece1f8c28e85c5168565"
ARCHIVED_RUN5_POST_RELEASE_FILE_SHA256 = "da693562430d37c63eccb5dff61b10e2eac74d40434a74cbdca641494dc28bef"
ARCHIVED_RUN5_POST_RELEASE_SHA256 = "87c5963afddc23b239d159f1d13ffb588a0f4397287d45b6be08000d3d6c672a"
ARCHIVED_RUN5_RELEASE_EVIDENCE_FILE_SHA256 = "92f7c98109a447b405cee89ffb384a6c2edd0734d12bead1ebecce241dcde33e"
ARCHIVED_RUN5_RELEASE_EVIDENCE_SHA256 = "db7e702ca736c135e14c0a58ce587821fee128a49312ea08479fd3c49c825ff7"
ARCHIVED_RUN5_OPTION_R5_CONSUMED_FILE_SHA256 = "1da471727eeabea4f5ae645638a15fe493aa3dcbe1eee0eb39f4482ece535ce0"
ARCHIVED_RUN5_H_CANARY_RECEIPT_FILE_SHA256 = "5fd7d9a63b7ebaf10f56ec3a7b191e00b7429944f01f16ceae7c25f712fafd13"
ARCHIVED_RUN5_H_CANARY_REPORT_FILE_SHA256 = "72fc33d7c4d6decffefa7ff8239bed277c2c07e860046d0d38ce54b0c9645d43"
ARCHIVED_RUN5_H_TRAIN_RECEIPT_FILE_SHA256 = "31721c79c0d5bf1f692981836a80bcde303c940d05edd0965c976478200a5d7e"
ARCHIVED_RUN5_H_LEDGER_FILE_SHA256 = "454af9a0d39272126927b3868cb914d1ba966bc21f4e0b4327365a595e472e64"
ARCHIVED_RUN5_H_ADAPTER_FILE_SHA256 = "58fc324c85a933fe2e1dcb5ffca6cc39168f57c87218b9507a407999fec4fda5"
ARCHIVED_RUN5_H_SIDECAR_FILE_SHA256 = "c4efd9b27370004502c9c2ba7ee450103b97dc851f18d49dabd2142c83f4ce9d"
ARCHIVED_RUN5_H_ADAPTER_SHA256 = "fe242b4d45c766c478c5fd5dec2ef89f7fa8cc95b01896ab654bbf41770e2292"
ARCHIVED_RUN5_G_CANARY_RECEIPT_FILE_SHA256 = "cd600614e2247fcbd0c5bf659500811a0d863c5ec617efb979a4ab58249a5a96"
ARCHIVED_RUN5_G_CANARY_REPORT_FILE_SHA256 = "e2c13d44e7b531da7dc08419a732b9769cc499b668a656a153960ddc8229a118"
ARCHIVED_RUN5_G_TRAIN_RECEIPT_FILE_SHA256 = "544786d3e6ac6570879ddf3e6522010490aa57a9941d111c9df36debfdc109cf"
ARCHIVED_RUN5_G_LEDGER_FILE_SHA256 = "8672a034f9a368b335feb1626c55392402e60f8b3b805f6940b60169a0e8a336"
ARCHIVED_RUN5_G_ADAPTER_FILE_SHA256 = "38151e49aa20e6d8ad616d6e1c79d8dd417886e2ba332eadda2812589abb626d"
ARCHIVED_RUN5_G_SIDECAR_FILE_SHA256 = "9f3b22da3a8acb792d15c66b047c2d73cc1b0d14e1ee51284fec2fda057b61a6"
ARCHIVED_RUN5_G_ADAPTER_SHA256 = "82eb4a8af3a4631a4aa1674f29666519d363fc0af20e1f69df9787c3244bb51a"
ARCHIVED_RUN5_QUARANTINED_H_AUDIT_RECEIPT_FILE_SHA256 = "d997ab32a4a8b25d7be7969c283a3f2c9ed943005a68bd7da285f0623ca08f4e"
ARCHIVED_RUN5_QUARANTINED_H_AUDIT_PREDS_FILE_SHA256 = "a6f98a7df9fd55d0a8f98259bde2200c2d5f233b1eb83385880b799f514db165"
ARCHIVED_RUN5_DEBIT_GPU_H = proto.ARCHIVED_RUN5_DEBIT_GPU_H

_CARRY = dict(carry_in_gpu_h=str(proto.ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H),
              posted_carry_in_gpu_h=str(proto.ARCHIVED_R1_TO_R5_POSTED_CUMULATIVE_GPU_H),
              archived_r1_to_r5_posted_debit_gpu_h=str(proto.ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H),
              archived_r1_to_r5_planning_debit_gpu_h=str(proto.ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H))


def canonical_c2d_consumption_marker(prior_run5_out_dir):
    return _path(prior_run5_out_dir).parent / C2D_CONSUMPTION_MARKER_NAME


def _independent_destinations(paths):
    _require(not any(c2c._paths_overlap(a, b) for a, b in combinations(paths, 2)),
             "Overlapping archives or C2d destinations")


def _destination(value):
    path = _path(value)
    _require(path not in (_C2D_LAUNCH_PIN, c2c.runner._LAUNCH_PIN,
                          runner._DOCS / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME), "Reserved publication path")
    return path


def _release_interval(evidence, start):
    task, end, released = map(_amount, (evidence["task_start_epoch"], evidence["task_end_epoch"],
                                      evidence["authoritative_released_at_epoch"]))
    _require(evidence["gpu_idle_verified"] is True and c2c._covers_gpus(evidence["idle_gpu_indices"], (0, 1))
             and evidence.get("start_clock_gap_seconds", "0") == "0"
             and _amount(evidence["reservation_start_epoch"]) == start <= task < end <= released
             and _amount(evidence["exclusive_reservation_seconds"]) == released - start
             and _amount(evidence["task_wall_seconds"]) == end - task,
             "Invalid release interval, common start or idle GPUs")
    return released


def _run5_attempt(dirs, lease, synthetic):
    out = dirs[-1]
    prior = dict(prior_out_dir=str(out), prior_lease_path=str(lease), task_id=ARCHIVED_RUN5_TASK_ID,
                 lease_id=ARCHIVED_RUN5_LEASE_ID, manifest_sha256=ARCHIVED_RUN5_MANIFEST_SHA256,
                 outer_receipt_file_sha256=ARCHIVED_RUN5_OUTER_RECEIPT_FILE_SHA256,
                 outer_receipt_sha256=ARCHIVED_RUN5_OUTER_RECEIPT_SHA256,
                 post_release_file_sha256=ARCHIVED_RUN5_POST_RELEASE_FILE_SHA256,
                 post_release_receipt_sha256=ARCHIVED_RUN5_POST_RELEASE_SHA256,
                 final_reconciled_gpu_h=str(ARCHIVED_RUN5_DEBIT_GPU_H),
                 release_evidence_sha256=ARCHIVED_RUN5_RELEASE_EVIDENCE_SHA256,
                 option_r5_consumed_marker_path=str(c2c.canonical_option_r5_opt_b12_symm_consumption_marker(dirs[3])),
                 option_r5_consumed_file_sha256=ARCHIVED_RUN5_OPTION_R5_CONSUMED_FILE_SHA256)
    if synthetic:
        prior.update(c2c._synthetic_attempt(out), manifest_sha256=_read_record(out / c2c.OUTER_RECEIPT)["manifest_sha256"],
                     release_evidence_sha256=_read_record(out / c2c.POST_RELEASE_RECEIPT)["release_evidence_sha256"],
                     option_r5_consumed_file_sha256=_file_digest(_file(prior["option_r5_consumed_marker_path"])))
    prior["release_evidence_path"] = str(out / f"c2c_release_evidence_{prior['task_id']}.json")
    prior["release_evidence_file_sha256"] = (_file_digest(_file(prior["release_evidence_path"])) if synthetic
                                             else ARCHIVED_RUN5_RELEASE_EVIDENCE_FILE_SHA256)
    return prior


def _verify_run5_stages(out, prior, outer, synthetic):
    stages = outer["stages"]
    _require(outer["status"] == "integrity_failed" and outer["no_successful_publication_for_aborted_stage"] is True
             and [(s["cell"], s["stage"]) for s in stages] == list(C2D_STAGE_SEQUENCE[:5])
             and all(s["status"] == "completed" and s["published_success"] is True for s in stages[:4])
             and stages[4]["status"] == "failed" and stages[4]["published_success"] is False
             and stages[4]["no_successful_publication_for_aborted_stage"] is True,
             "Wrong Run-5 stop or publication")
    root = out / c2c._QUARANTINE
    _unused(root / "G_train_audit")
    for cell in _CELLS:
        for path in c2c._stage_outputs(out, cell, "train_audit"):
            _unused(path)

    def pin(name, path):
        digest = _file_digest(_file(path)) if synthetic else globals()[f"ARCHIVED_RUN5_{name}_FILE_SHA256"]
        prior[name.lower() + "_file_sha256"] = digest
        return digest

    artifacts = []
    for suffix, original in zip(("RECEIPT", "PREDS"), c2c._stage_outputs(out, "H", "train_audit")):
        path = root / "H_train_audit" / original.name
        digest = pin("QUARANTINED_H_AUDIT_" + suffix, path)
        artifacts.append(dict(original_path=str(original), path=str(path), sha256=digest))
    _require(artifacts == stages[4]["quarantined_artifacts"] == outer["quarantined_artifacts"]
             and (synthetic or _file_digest(Path(artifacts[1]["path"])) == artifacts[1]["sha256"]),
             "Changed Run-5 H quarantine")

    checks = 0
    for cell in _CELLS:
        key = _file(out / c2c_proto.c2c_filename(cell, "receipt_key.hex"))
        folder = c2c.runner._checkpoint(out, cell)
        ledger_path = c2c.runner._artifact(out, cell, "gpu_hours")
        ledger = _read_record(ledger_path, pin(cell + "_LEDGER", ledger_path))
        c2c._binding(ledger, outer, cell)
        expected = _STAGES if cell == "H" else _STAGES[:2]
        _require(c2c_proto.verify_c2c_receipt(ledger, key) and ledger["synthetic"] is synthetic
                 and [e["stage"] for e in ledger["events"]] == list(expected), "Invalid Run-5 ledger")
        checks += 1
        for event in ledger["events"]:
            stage = event["stage"]
            if stage == "train_audit":
                path, digest = Path(artifacts[0]["path"]), artifacts[0]["sha256"]
            else:
                path = c2c.runner._artifact(out, cell, stage + "_receipt")
                digest = pin(f"{cell}_{stage.upper()}_RECEIPT", path)
            receipt = _read_record(path, digest)
            c2c._binding(receipt, outer, cell)
            _require(c2c_proto.verify_c2c_receipt(receipt, key) and receipt["synthetic"] is synthetic
                     and event["status"] == "completed" and event["metadata"]["receipt_sha256"] == digest
                     and receipt["stage"] == stage and receipt["ledger_id"] == ledger["ledger_id"]
                     and receipt["lease_id"] == outer["lease_id"] and receipt["launch_manifest_sha256"] == prior["manifest_sha256"]
                     and receipt["hardware_profile"] == ledger["hardware_profile"], "Invalid Run-5 signed stage")
            checks += 1
            if stage == "canary":
                c2c._check_zeros(receipt, replay=True)
                report_path = c2c.runner._artifact(out, cell, "canary_report")
                report = _read_record(report_path, pin(cell + "_CANARY_REPORT", report_path))
                _require(report["receipt_file_sha256"] == digest and all(
                    report.get(k) == v for k, v in receipt.items() if k not in ("hmac_sha256", "receipt_sha256")),
                    "Changed Run-5 canary report")
            elif stage == "train":
                tensor, sidecar = folder / "adapter.pt", folder / "xpsr96_adapter.json"
                stamp = _read_record(sidecar, pin(cell + "_SIDECAR", sidecar))
                adapter = stamp["adapter_sha256"]
                _require(receipt["completed_updates"] == stamp["completed_updates"] == 528
                         and stamp["rows_seen"] == 16896 and _digest(stamp) == receipt["stamp_sha256"]
                         and all(receipt.get(k) == v for k, v in stamp.items())
                         and receipt["sidecar_file_sha256"] == prior[cell.lower() + "_sidecar_file_sha256"]
                         and receipt["checkpoint_file_sha256"] == pin(cell + "_ADAPTER", tensor)
                         and (synthetic or _file_digest(tensor) == receipt["checkpoint_file_sha256"]
                              in proto.FORBIDDEN_WARM_START_ADAPTER_SHA256S)
                         and adapter == receipt["adapter_sha256"] == outer["terminal_pair"][cell]
                         and adapter in proto.FORBIDDEN_WARM_START_ADAPTER_SHA256S
                         and (synthetic or adapter == globals()[f"ARCHIVED_RUN5_{cell}_ADAPTER_SHA256"]),
                         "Changed or reusable Run-5 terminal")
                prior[cell.lower() + "_adapter_sha256"] = adapter
            else:
                _require(receipt["terminal_pair"] == outer["terminal_pair"] and receipt["screen"]["integrity_passed"] is False
                         and receipt["predictions_sha256"] == artifacts[1]["sha256"], "Invalid Run-5 H audit")
    return checks


def authenticate_c2c_r1_to_r5_archives(prior_dirs, prior_leases, *, synthetic=False, expected_gpu_uuid_sha256s=None):
    """Read private evidence in place. The R5 manifest itself supplies the four earlier bindings."""
    dirs, leases = list(map(_path, prior_dirs)), list(map(_path, prior_leases))
    _require(type(synthetic) is bool and len(dirs) == len(leases) == 5, "Expected five C2c attempts")
    _independent_destinations(dirs + leases)
    prior = _run5_attempt(dirs, leases[-1], synthetic)
    outer, final = c2c._archived_receipts(prior, synthetic)
    _require(outer["amendment_id"] == final["amendment_id"] == c2c._R5
             and outer["manifest_sha256"] == prior["manifest_sha256"], "Wrong Run-5 authority")
    marker = c2c._archived_consumption_marker(prior, outer, "option_r5")
    manifest = _read_record(_file(marker["manifest_path"]), prior["manifest_sha256"])
    hashes = sorted(C2D_EXPECTED_GPU_UUID_SHA256S if expected_gpu_uuid_sha256s is None else expected_gpu_uuid_sha256s)
    attempts = manifest["archived_prior_attempts"]
    _require(manifest["out_dir"] == str(dirs[-1]) and manifest["lease_path"] == str(leases[-1])
             and all(manifest[k] == outer[k] for k in (
                 "campaign_id", "job_id", "amendment_id", "archived_prior_attempts", "consumption_marker_path",
                 "cpu_certificate_sha256", "implementation_files_sha256", "inference_config", "world_size",
                 "gpu_indices", "expected_gpu_uuid_sha256s", "timing_reserves"))
             and outer["world_size"] == 2 and outer["gpu_indices"] == [0, 1]
             and outer["expected_gpu_uuid_sha256s"] == hashes
             and _amount(manifest["timing_reserves"]["external_release_allowance_seconds"]) == 120
             and _amount(manifest["timing_reserves"]["clock_poll_uncertainty_seconds"]) == 10
             and [r["prior_out_dir"] for r in attempts] == list(map(str, dirs[:4]))
             and [r["prior_lease_path"] for r in attempts] == list(map(str, leases[:4])),
             "Mismatched Run-5 manifest or archive paths")
    c2c._authenticate_r5_opt_b12_symm_archives(manifest, synthetic)
    attempts = [*attempts, prior]
    _require(len({a[k] for a in attempts for k in ("task_id", "lease_id")}) == 10, "Repeated archived identity")
    evidence = c2c._read_release_evidence(prior["release_evidence_path"], outer["job_id"], "scheduleurm",
                                         prior["release_evidence_file_sha256"])
    release = _release_interval(evidence, _amount(outer["allocation_start_epoch"]))
    _require(release >= _amount(outer["alloc_end_epoch"]) and final["start_clock_gap_seconds"] == "0"
             and release == _amount(final["authoritative_released_at_epoch"])
             and final["common_exclusive_start_epoch"] == evidence["reservation_start_epoch"]
             and final["wall_source"] == "release_evidence" and final["scheduler_kind"] == "scheduleurm"
             and final["release_evidence_sha256"] == evidence["evidence_sha256"] == prior["release_evidence_sha256"]
             and final["exclusive_reservation_seconds"] == evidence["exclusive_reservation_seconds"] == "11738.414318138"
             and final["final_reconciled_gpu_h"] == final["exclusive_reservation_gpu_h"] == str(ARCHIVED_RUN5_DEBIT_GPU_H)
             and final["archived_prior_debit_gpu_h"] == str(proto.ARCHIVED_R1_TO_R4_DEBIT_GPU_H)
             and final["combined_c2c_gross_gpu_h"] == _CARRY["archived_r1_to_r5_posted_debit_gpu_h"]
             and final["planning_combined_c2c_gross_gpu_h"] == _CARRY["archived_r1_to_r5_planning_debit_gpu_h"]
             and final["final_cumulative_gpu_h"] == _CARRY["posted_carry_in_gpu_h"]
             and final["planning_cumulative_gpu_h"] == _CARRY["carry_in_gpu_h"], "Invalid Run-5 settlement")
    checks = 2 + _verify_run5_stages(dirs[-1], prior, outer, synthetic)
    return dict(r1_to_r5_verified=True, hmac_checks_passed=checks, archived_prior_attempts=attempts,
                archived_campaign_ids=[_read_record(d / c2c.OUTER_RECEIPT)["campaign_id"] for d in dirs], **_CARRY)


def _build_authorization(synthetic):
    _require(type(synthetic) is bool, "Invalid C2d mode")
    if not synthetic:
        _require(valid_sha256(PUBLISHED_C2D_CPU_CERTIFICATE_SHA256) and C2D_BUDGET_AMENDMENT_RATIFIED is True
                 and all(x is not None for x in (AUTHORIZED_C2D_GROSS_CAP_GPU_H,
                         AUTHORIZED_C2D_COMBINED_CEILING_GPU_H, AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H,
                         AUTHORIZED_C2D_STAGE_CAPS_EXACT)),
                 "C2d launch held pending CPU certification and budget ratification")


def _execution_authorization(synthetic, pin_path=None):
    """Return the independent digest for production or a supplied rehearsal pin."""
    _build_authorization(synthetic)
    if not synthetic:
        _require(_C2D_LAUNCH_PIN.is_file() and (pin_path is None or _path(pin_path) == _C2D_LAUNCH_PIN),
                 "C2d GPU execution held pending independent launch pin")
        pin_path = _C2D_LAUNCH_PIN
    if pin_path is not None:
        digest = _file(pin_path).read_text("ascii").strip()
        _require(valid_sha256(digest), "Invalid independent C2d launch pin")
        return digest


def _timing(gross):
    seconds = _amount(gross, positive=True) * 1800
    trigger = seconds - 130
    _require(trigger >= 1, "No usable C2d wall")
    return dict(release_allowance_seconds="120", clock_uncertainty_seconds="10", controller_cancel_timeout_seconds=70,
                gross_cap_seconds=str(seconds), external_stop_trigger_seconds=str(trigger), stop_after_seconds=int(trigger),
                timing_reserves=dict(shutdown_margin_seconds=30., kill_timeout_seconds=5.,
                                     external_release_allowance_seconds=120., clock_poll_uncertainty_seconds=10.))


def _check_budget(m, synthetic):
    gross, combined, cumulative = (_amount(m[k], positive=True) for k in (
        "gross_exclusive_cap_gpu_h_exact", "amended_combined_ceiling_gpu_h", "amended_cumulative_ceiling_gpu_h"))
    _require(all(m.get(k) == v for k, v in {**_CARRY, **_timing(m["gross_exclusive_cap_gpu_h_exact"])}.items())
             and proto.ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H + gross <= combined
             and proto.ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H + gross <= cumulative,
             "Insufficient C2d ceilings or changed timing and carry")
    caps = m["caps"]
    _require(set(caps) == set(_CELLS), "Missing C2d arm caps")
    total = Decimal(0)
    for row in caps.values():
        limits = [_amount(row[k], positive=True) for k in _STAGES]
        arm = c2c._arm_limit(row)
        _require(set(row) == {*_STAGES, "total"} and max(limits) <= arm <= sum(limits), "Invalid C2d arm total")
        total += arm
    _require(total * 1800 <= gross * 1800 - 130, "C2d stage caps leave insufficient release reserve")
    if not synthetic:
        _require(gross == _amount(AUTHORIZED_C2D_GROSS_CAP_GPU_H)
                 and combined == _amount(AUTHORIZED_C2D_COMBINED_CEILING_GPU_H)
                 and cumulative == _amount(AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H)
                 and caps == AUTHORIZED_C2D_STAGE_CAPS_EXACT
                 and m["cpu_certificate_sha256"] == PUBLISHED_C2D_CPU_CERTIFICATE_SHA256,
                 "Unratified C2d certificate or allocation")


def _archive_paths(attempts):
    _require(len(attempts) == 5, "Expected R1 through R5")
    return tuple([_resolved(a[k]) for a in attempts] for k in ("prior_out_dir", "prior_lease_path"))


def _check_paths(m):
    dirs, leases = _archive_paths(m["archived_prior_attempts"])
    out, registry, lease, marker, evidence = map(_resolved, (m["out_dir"], m["registry_dir"], m["lease_path"],
                                                             m["consumption_marker_path"], m["release_evidence_path"]))
    _require(marker == canonical_c2d_consumption_marker(dirs[-1]), "Noncanonical C2d marker")
    for path in (out, registry, lease, marker, evidence):
        _destination(path)
    _independent_destinations([*dirs, *leases, out, marker, lease, _resolved(m["datasets_dir"])])
    _independent_destinations([*dirs, *leases, marker, registry, evidence, lease, _resolved(m["datasets_dir"])])
    _require(not out.is_relative_to(registry) and not out.is_relative_to(evidence)
             and evidence not in (out / name for name in (C2D_OUTER_KEY, C2D_RUNNING, C2D_OUTER_RECEIPT,
                                                          C2D_POST_RELEASE_RECEIPT)), "Overlapping C2d outputs")


def _check_manifest_publish_path(path, m):
    target = _resolved(str(_destination(path)))
    dirs, leases = _archive_paths(m["archived_prior_attempts"])
    protected = (*dirs, *leases, m["out_dir"], m["consumption_marker_path"], m["lease_path"],
                 m["registry_dir"], m["release_evidence_path"], m["datasets_dir"],
                 _C2D_LAUNCH_PIN, c2c.runner._LAUNCH_PIN, runner._DOCS / proto.ROUTE_C_C2D_CPU_CERTIFICATE_NAME,
                 m.get("model"), m.get("parent_ledger"), *m.get("source_adapters", {}).values())
    _require(not any(c2c._paths_overlap(target, _resolved(str(other))) for other in protected if other is not None),
             "Overlapping C2d manifest publication path")
    return target


def _check_c2d_manifest(m, synthetic=False, expected_host=None, *, require_pin=True):
    """Check the signed launch contract. The owner opens the private archives once at preflight."""
    if require_pin:
        _execution_authorization(synthetic)
    else:
        _build_authorization(synthetic)
    _require(m["protocol"] == proto.ROUTE_C_C2D_PROTOCOL and m["amendment_id"] == C2D_AMENDMENT_ID
             and m["campaign_id"].startswith(C2D_CAMPAIGN_ID_PREFIX) and m["job_id"].strip()
             and m["host"].strip() and (expected_host is None or m["host"] == expected_host)
             and m["gpu_execution_authorized"] is (not synthetic) and m["budget_amendment_ratified"] is (not synthetic)
             and all(type(m[k]) is type(v) and m[k] == v for k, v in proto.C2D_PROVENANCE.items()
                     if k != "gpu_execution_authorized")
             and m["authorized_stage_sequence"] == list(map(list, C2D_STAGE_SEQUENCE))
             and m["authorized_stages"] == {cell: list(_STAGES) for cell in _CELLS}, "Invalid C2d launch authority")
    _require(type(m["world_size"]) is int and m["world_size"] == 2 and c2c._covers_gpus(m["gpu_indices"], (0, 1))
             and m["expected_gpu_model"] == C2D_EXPECTED_GPU_MODEL
             and m["expected_gpu_uuid_sha256s"] == list(C2D_EXPECTED_GPU_UUID_SHA256S)
             and _amount(m["common_exclusive_start_epoch"], positive=True), "Invalid C2d hardware or start")
    _check_budget(m, synthetic)
    _check_paths(m)
    ids = [a[k] for a in m["archived_prior_attempts"] for k in ("task_id", "lease_id")]
    identities = [*ids, *m["archived_campaign_ids"], m["campaign_id"], m["job_id"]]
    _require(len(m["archived_campaign_ids"]) == 5 and len(set(identities)) == len(identities),
             "Reused C2d campaign or task")
    cert, digest = runner._certificate(Path(m["datasets_dir"]), synthetic)
    _require(m["implementation_files_sha256"] == cert["implementation_files_sha256"]
             and m["decoder_helper_files_sha256"] == proto.current_c2d_decoder_helper_files_sha256()
             and m["frozen_c2c_launcher_sha256"] == proto.FROZEN_C2C_LAUNCHER_SHA256
             and m["launcher_sha256"] == _file_digest(Path(__file__))
             and m["inference_config"] == proto.C2D_INFERENCE_CONFIG
             and m["cpu_certificate_sha256"] == digest,
             "Changed C2d implementation, certificate or inference policy")
    if not synthetic:
        _require(cert["tokenizer"] == proto.frozen_c2c_certificate()["tokenizer"]
                 and cert["source_c2c_cpu_certificate_sha256"] == proto.FROZEN_C2C_CERTIFICATE_SHA256
                 and cert["frozen_c2c_launcher_sha256"] == proto.FROZEN_C2C_LAUNCHER_SHA256
                 and cert["decoder_helper_files_sha256"] == m["decoder_helper_files_sha256"]
                 and cert["source_parent_ledger_sha256"] == proto.SOURCE_PARENT_LEDGER_SHA256
                 and cert["inference_config"] == m["inference_config"]
                 and cert["max_memory_tokens"] <= 352 and cert["max_prompt_tokens"] + 128 <= 1792
                 and cert["max_action_tokens"] <= 128 and cert["max_check_plus_verb_tokens"] <= 26,
                 "Changed C2d CPU lineage, tokenizer or token bounds")
        _require(set(m["source_adapters"]) == set(_CELLS) and m["parent_ledger"] and m["model"],
                 "Both C2d B1b sources required")
    return cert


def build_c2d_launch_manifest(*, out_dir, datasets_dir, lease_path, job_id, prior_dirs=None, prior_leases=None,
                              registry_dir=None, campaign_id=None, host=None, world_size=2, gpu_indices=(0, 1),
                              expected_gpu_uuid_sha256s=C2D_EXPECTED_GPU_UUID_SHA256S, synthetic=False,
                              consumption_marker_path=None, release_evidence_path=None, common_exclusive_start_epoch=None,
                              model=None, parent_ledger=None, source_adapters=None, caps=None,
                              gross_exclusive_cap_gpu_h_exact=None, amended_combined_ceiling_gpu_h=None,
                              amended_cumulative_ceiling_gpu_h=None):
    _build_authorization(synthetic)
    out, datasets = _destination(out_dir), _path(datasets_dir)
    cert, digest = runner._certificate(datasets, synthetic)
    preview = cert["prospective_repricing_preview"]
    if caps is None:
        caps = preview["caps"] if synthetic else AUTHORIZED_C2D_STAGE_CAPS_EXACT
    if gross_exclusive_cap_gpu_h_exact is None:
        gross_exclusive_cap_gpu_h_exact = (preview["gross_exclusive_cap_gpu_h_exact"] if synthetic
                                           else AUTHORIZED_C2D_GROSS_CAP_GPU_H)
    gross = _amount(gross_exclusive_cap_gpu_h_exact, positive=True)
    if amended_combined_ceiling_gpu_h is None:
        amended_combined_ceiling_gpu_h = (proto.ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H + gross if synthetic
                                          else AUTHORIZED_C2D_COMBINED_CEILING_GPU_H)
    if amended_cumulative_ceiling_gpu_h is None:
        amended_cumulative_ceiling_gpu_h = (proto.ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H + gross if synthetic
                                            else AUTHORIZED_C2D_CUMULATIVE_CEILING_GPU_H)
    if common_exclusive_start_epoch is None:
        _require(synthetic, "Production requires a common reservation epoch")
        common_exclusive_start_epoch = c2c._epoch()
    history = authenticate_c2c_r1_to_r5_archives(prior_dirs, prior_leases, synthetic=synthetic,
                                                expected_gpu_uuid_sha256s=expected_gpu_uuid_sha256s)
    marker = canonical_c2d_consumption_marker(prior_dirs[-1])
    manifest = dict(proto.C2D_PROVENANCE, protocol=proto.ROUTE_C_C2D_PROTOCOL, amendment_id=C2D_AMENDMENT_ID,
                    campaign_id=campaign_id or f"{C2D_CAMPAIGN_ID_PREFIX}_{uuid4().hex}", job_id=job_id,
                    host=host or socket.gethostname(), world_size=world_size, gpu_indices=list(gpu_indices),
                    expected_gpu_model=C2D_EXPECTED_GPU_MODEL, expected_gpu_uuid_sha256s=sorted(expected_gpu_uuid_sha256s),
                    gpu_execution_authorized=not synthetic, budget_amendment_ratified=not synthetic,
                    authorized_stages={c: list(_STAGES) for c in _CELLS},
                    authorized_stage_sequence=list(map(list, C2D_STAGE_SEQUENCE)),
                    implementation_files_sha256=cert["implementation_files_sha256"],
                    decoder_helper_files_sha256=proto.current_c2d_decoder_helper_files_sha256(),
                    frozen_c2c_launcher_sha256=proto.FROZEN_C2C_LAUNCHER_SHA256, launcher_sha256=_file_digest(Path(__file__)),
                    cpu_certificate_sha256=digest, inference_config=deepcopy(proto.C2D_INFERENCE_CONFIG),
                    gross_exclusive_cap_gpu_h_exact=str(gross), amended_combined_ceiling_gpu_h=str(amended_combined_ceiling_gpu_h),
                    amended_cumulative_ceiling_gpu_h=str(amended_cumulative_ceiling_gpu_h),
                    caps={c: {k: str(v) for k, v in row.items()} for c, row in caps.items()},
                    out_dir=str(out), datasets_dir=str(datasets), lease_path=str(_destination(lease_path)),
                    registry_dir=str(_destination(registry_dir or out / "registry")),
                    release_evidence_path=str(_destination(release_evidence_path or out / f"c2d_release_evidence_{job_id}.json")),
                    consumption_marker_path=str(_destination(consumption_marker_path or marker)),
                    common_exclusive_start_epoch=str(common_exclusive_start_epoch),
                    archived_prior_attempts=history["archived_prior_attempts"], archived_campaign_ids=history["archived_campaign_ids"],
                    **_CARRY, **_timing(gross))
    if not synthetic:
        _require(model and parent_ledger and source_adapters, "Missing C2d production sources")
        manifest.update(model=str(_path(model)), parent_ledger=str(_path(parent_ledger)),
                        source_adapters={cell: str(_path(path)) for cell, path in source_adapters.items()})
    _check_c2d_manifest(manifest, synthetic, require_pin=False)
    return manifest


def _worker(rank, parent_pid):
    """Keep one process per rank, with a fresh distributed group for each stage."""
    if sys.platform.startswith("linux"):
        _require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == parent_pid,
                 "Lost C2d allocation owner")
    # Native collectives may print to stdout. Keep the control channel separate.
    with os.fdopen(os.dup(1), "w", buffering=1) as replies:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
        ready = json.loads(sys.stdin.readline())
        _require(ready["command"] == "LEASE_READY", "Missing C2d lease")
        path, digest, synthetic = _file(ready["manifest_path"]), ready["manifest_sha256"], ready["synthetic"]
        pin = _execution_authorization(synthetic)
        _require(synthetic or pin == digest, "Changed C2d launch pin")
        m = _read_record(path, digest)
        supervisor = proto.JobLifetimeReservationSupervisor(m["lease_path"])
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(m["world_size"]), MASTER_ADDR="127.0.0.1")
        # The shared decoder calls this progress callback after each homogeneous batch.
        runner.c2c._heartbeat = runner._heartbeat
        for line in sys.stdin:
            command = json.loads(line)
            if command["command"] == "STOP":
                return 0
            start = time.perf_counter()
            store = error = None
            try:
                _require(command["command"] == "RUN_STAGE", "Unknown C2d command")
                cell, stage = command["cell"], command["stage"]
                lease = supervisor.recover_after_restart()
                _require(lease and lease["status"] == "active" and lease["lease_id"] == ready["lease_id"]
                         and not lease["worker_failed"] and lease["worker_pids"][rank] == os.getpid()
                         and lease["owner_pid"] == parent_pid == os.getppid()
                         and all(lease[k] == m[k] for k in ("job_id", "host", "gpu_indices")), "Lost C2d lease")
                beat = _path(command["heartbeat_dir"]) / f"rank_{rank}.hb"
                beat.touch(exist_ok=False)
                os.environ["C2D_HEARTBEAT_PATH"] = str(beat)
                _read_record(path, digest)
                if synthetic:
                    options = dict(synthetic_allocation=(lease["lease_id"], digest, m), stage_caps=m["caps"][cell])
                else:
                    _require(runner._manifest(path, cell, stage)[1] == digest, "Changed C2d launch pin")
                    options = dict(launch_manifest=path, model=m["model"], parent_ledger=m["parent_ledger"],
                                   source_adapter=m["source_adapters"][cell])
                if rank == 0:
                    store = c2c._open_master_store(command["used_ports"])
                    print(json.dumps(dict(command="STORE_BOUND", port=store.port)), file=replies)
                endpoint = json.loads(sys.stdin.readline())
                _require(endpoint["command"] == "STORE_READY" and (rank or store.port == endpoint["port"]),
                         "Invalid C2d rendezvous")
                os.environ["MASTER_PORT"] = str(endpoint["port"])
                with runner.c2c.k352._rehearsal_group() if synthetic else runner.nt.xpsr_distributed():
                    runner._run(stage, cell=cell, out_dir=m["out_dir"], datasets_dir=m["datasets_dir"],
                                campaign_registry_dir=m["registry_dir"], synthetic=synthetic, _launch_start=start, **options)
                store = None
                gc.collect()
                if not synthetic:
                    runner._release_cuda_cache()
                runner._heartbeat()
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"[:1024]
            print(json.dumps(dict(command="STAGE_RESULT", rank=rank, returncode=int(error is not None),
                                  error=error, elapsed_seconds=time.perf_counter() - start)), file=replies)
    return 1


def _outputs(out, cell, stage):
    yield runner._artifact(out, cell, stage + "_receipt")
    if stage == "train":
        yield runner._checkpoint(out, cell)
    if stage == "train_audit":
        for suffix in ("predictions", "quarantine_receipt", "quarantine_predictions"):
            yield runner._artifact(out, cell, stage + "_" + suffix)


def _canary_costs(receipt, caps):
    _require(receipt["repricing_passed"] is True and proto._passed_canary_checks(receipt),
             "C2d canary repricing, replay or safety veto")
    costs = proto.compute_stressed_c2d_repricing(
        receipt["cell"], raw_canary_gpu_h=receipt["live_projected_gpu_h"]["canary"],
        raw_train_gpu_h=receipt["train_proj_gpu_h"], raw_train_audit_gpu_h=receipt["train_audit_proj_gpu_h"],
        train_floor_gpu_h=receipt["train_floor_gpu_h"], synthetic=receipt["synthetic"])
    for stage in (*_STAGES, "total"):
        key = stage + "_admit_gpu_h_exact"
        _require(costs[key] == receipt[key] and costs[stage] <= _amount(caps[stage]), "C2d projection exceeds subcap")
    return costs


class _Campaign(c2c._Campaign):
    """Use the frozen rank protocol, deadlines, process monitor and group teardown."""

    def declare(self, path, header, out_dir, supplied, expected_job_id, start):
        self.path = path
        attempts = header.get("archived_prior_attempts") or []
        marker = supplied or header.get("consumption_marker_path")
        if isinstance(attempts, list) and len(attempts) == 5 and isinstance(attempts[-1], dict):
            if prior := attempts[-1].get("prior_out_dir"):
                marker = canonical_c2d_consumption_marker(prior)
        _require(marker and Path(marker).name == C2D_CONSUMPTION_MARKER_NAME, "Missing C2d consumption marker")
        self.marker_path = _destination(marker)
        self.out = _destination(out_dir or header["out_dir"])
        _require(not any((p / c2c.OUTER_RECEIPT).exists() for p in (self.out, *self.out.parents, *self.marker_path.parents))
                 and not c2c._paths_overlap(self.out, self.marker_path), "Overlapping C2d declaration")
        job = expected_job_id or header.get("job_id")
        self.body = dict(protocol=proto.ROUTE_C_C2D_PROTOCOL, amendment_id=C2D_AMENDMENT_ID,
                         synthetic=self.synthetic, owner_pid=os.getpid(), alloc_start_mono=self.start,
                         alloc_start_epoch=str(self.entry_epoch), alloc_start_utc=self.body["alloc_start_utc"],
                         job_id=job, campaign_id=header.get("campaign_id"),
                         out_dir=str(self.out), manifest_path=str(path) if path else None,
                         common_exclusive_start_epoch=str(start if start is not None else
                                                          header.get("common_exclusive_start_epoch", self.entry_epoch)),
                         gross_exclusive_cap_gpu_h_exact=header.get("gross_exclusive_cap_gpu_h_exact", "0"),
                         release_evidence_path=header.get("release_evidence_path", str(
                             self.out / f"c2d_release_evidence_{job}.json")), world_size=2, gpu_indices=[0, 1],
                         consumption_marker_path=str(self.marker_path), **proto.C2D_PROVENANCE, **_CARRY)
        self.marker_path.parent.mkdir(parents=True, exist_ok=True)
        _publish_once(self.marker_path, self.body)
        self.out.mkdir(parents=True, exist_ok=True)
        self.key = self.out / C2D_OUTER_KEY
        for name in (C2D_RUNNING, C2D_OUTER_RECEIPT, C2D_POST_RELEASE_RECEIPT):
            _unused(self.out / name)
        with os.fdopen(os.open(self.key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
            stream.write(secrets.token_bytes(32))
        self.body.update(status="running", sealed=False, stages=[], worker_pids=[], lease_id=None,
                         pair_complete_for_prospective_dev_request=False, unreaped_pids=[], forced_sigkill_pids=[])
        self.record_marker()

    def persist(self):
        proto.training.write_json(self.out / C2D_RUNNING, proto.sign_c2d_receipt(self.body, self.key))

    def preflight(self, pin_path, supplied, poll, heartbeat, probe_timeout, cli_error):
        self.set_allocation_start(self.body["common_exclusive_start_epoch"])
        if cli_error:
            raise cli_error
        if pin_path is None:
            pin_path = _C2D_LAUNCH_PIN
        digest = _execution_authorization(self.synthetic, pin_path)
        m = self.manifest = _read_record(_file(self.path), digest)
        # The pin already authenticated these exact bytes.
        cert = _check_c2d_manifest(m, self.synthetic, socket.gethostname(), require_pin=False)
        self.g_stats = cert["per_cell_stats"]["G"]
        _require((supplied is None or _path(supplied) == self.marker_path)
                 and all(m[k] == self.body[k] for k in ("out_dir", "consumption_marker_path", "job_id",
                                                        "campaign_id", "release_evidence_path"))
                 and _amount(m["common_exclusive_start_epoch"]) == self.allocation_start,
                 "C2d launch differs from declaration")
        if not self.synthetic:
            c2c._trusted_scheduler_job_id(m["job_id"])
        self.body.update({k: v for k, v in m.items() if k not in ("gpu_execution_authorized", "source_adapters", "model")})
        self.body.update(manifest_sha256=digest, launch_authorized=m["gpu_execution_authorized"], **m["timing_reserves"])
        self.gross_deadline = Decimal(m["stop_after_seconds"])
        self.seconds_per_hour = Decimal(3600) / m["world_size"]
        _require(0 < poll <= 10 and probe_timeout > 0 and (heartbeat is None or heartbeat > 0), "Invalid C2d watchdog")
        self.poll, self.heartbeat_timeout, self.probe_timeout = poll, heartbeat, probe_timeout
        self.grace, self.skew = .25, 60.
        self.check_time()
        history = authenticate_c2c_r1_to_r5_archives(*_archive_paths(m["archived_prior_attempts"]),
                                                    synthetic=self.synthetic,
                                                    expected_gpu_uuid_sha256s=m["expected_gpu_uuid_sha256s"])
        _require(all(history[k] == m[k] for k in ("archived_prior_attempts", "archived_campaign_ids")),
                 "Changed C2d archive chain")
        for path in (m["lease_path"], m["release_evidence_path"], self.out / C2D_QUARANTINE):
            _unused(path)
        self.registry = proto.C2dCampaignRegistry(m["registry_dir"], cpu_certificate_sha256=m["cpu_certificate_sha256"])
        _require(not self.registry.read()["events"], "Existing C2d registry")
        for cell in _CELLS:
            _require(not self.ledger(cell).read()["events"], "Existing C2d ledger")
            if not self.synthetic:
                _, source = runner.c2._source_event(cell, _file(m["parent_ledger"]), False)
                proto.validate_c2d_source(cell, **source)
                adapter = _resolved(m["source_adapters"][cell])
                tensor = _file(adapter / "adapter.pt" if adapter.is_dir() else adapter)
                stamp = _read_record(_file(tensor.with_name("xpsr96_adapter.json")))
                _require(stamp["adapter_sha256"] == source["source_adapter_sha256"], "Wrong B1b adapter")
        self.persist()

    def acquire(self):
        m = self.manifest
        self.check_time()
        # Select the frozen two-card model and visibility checks without changing the signed manifest.
        env = c2c._worker_environment(dict(m, amendment_id=c2c._R5), self.synthetic,
                                      probe_timeout_seconds=self.probe_timeout)
        env.pop("C2C_HEARTBEAT_PATH", None)
        env.pop("C2D_HEARTBEAT_PATH", None)
        self.supervisor = proto.JobLifetimeReservationSupervisor(m["lease_path"])
        for rank in range(m["world_size"]):
            self.check_time()
            worker = subprocess.Popen([sys.executable, "-m", _MODULE, "_worker", "--rank", str(rank),
                                       "--parent-pid", str(os.getpid())], env=env, start_new_session=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.workers.append(worker)
            self.body["worker_pids"].append(worker.pid)
        self.lease = self.supervisor.acquire(m["job_id"], os.getpid(), self.body["worker_pids"], m["host"], m["gpu_indices"])
        self.body["lease_id"] = self.lease["lease_id"]
        self.persist()
        self.broadcast(command="LEASE_READY", lease_id=self.lease["lease_id"], synthetic=self.synthetic,
                       manifest_path=str(self.path), manifest_sha256=self.body["manifest_sha256"])

    def ledger(self, cell):
        return proto.C2dGpuHourLedger(runner._artifact(self.out, cell, "gpu_hours"), cell=cell,
                                       synthetic=self.synthetic, stage_caps=self.manifest["caps"][cell])

    def authenticate(self, cell, stage):
        ledger = self.ledger(cell)
        state = ledger.verify_no_overruns()
        event = state["events"][-1]
        c2c._capture_event(self.active, event)
        receipt = runner._receipt(self.out, ledger, state, event)
        m, caps = self.manifest, self.manifest["caps"][cell]
        c2c._binding(receipt, m, cell)
        self.totals[cell] = _amount(state["total_spent_exact"])
        _require(receipt["lease_id"] == self.lease["lease_id"] and receipt["launch_manifest_sha256"] == self.body["manifest_sha256"]
                 and receipt["inference_config"] == m["inference_config"] and receipt["synthetic"] is self.synthetic
                 and (self.synthetic or receipt["hardware_profile"]["gpu_uuid_sha256s"] == m["expected_gpu_uuid_sha256s"])
                 and _amount(event["gpu_hours_exact"]) <= _amount(caps[stage]) and self.totals[cell] <= _amount(caps["total"])
                 and proto._clean_counters(receipt) and not receipt.get("quarantined"), "C2d stage integrity or charge")
        if stage == "canary":
            costs = _canary_costs(receipt, caps)
            _require(self.totals[cell] + costs["train"] + costs["train_audit"] <= _amount(caps["total"]),
                     "Insufficient C2d residual")
        elif stage == "train":
            runner._terminal(self.out, receipt)
        else:
            screen = proto.evaluate_c2d_hidden_train_audit(receipt["scores"])
            preds = runner._artifact(self.out, cell, "train_audit_predictions")
            _require(screen == receipt["screen"] and screen["integrity_passed"] is True
                     and receipt["terminal_pair"] == self.body["terminal_pair"]
                     and _file_digest(_file(preds)) == receipt["predictions_sha256"], "C2d audit integrity failure")
            self.active["screen_passed"] = screen["passed"]

    def admit(self, cell, stage):
        m = self.manifest
        states, canaries, stamps, _ = runner._history(self.out, self.registry, m["cpu_certificate_sha256"],
                                                      self.synthetic, stage=stage, cell=cell)
        for arm, receipt in canaries.items():
            _require(receipt["lease_id"] == self.lease["lease_id"]
                     and receipt["launch_manifest_sha256"] == self.body["manifest_sha256"], "Unmatched C2d canaries")
            _canary_costs(receipt, m["caps"][arm])
        runner._admit_suffix(states, canaries, m, g_stats=self.g_stats,
                             owner_wall_seconds=self.gross_deadline - self.elapsed())
        if stage == "train_audit":
            pair = {arm: stamps[arm]["adapter_sha256"] for arm in _CELLS}
            _require(len(set(pair.values())) == 2 and pair == self.body.setdefault("terminal_pair", pair),
                     "Changed C2d terminal pair")

    def execute(self):
        self.acquire()
        for cell, stage in C2D_STAGE_SEQUENCE:
            self.check_time()
            if (cell, stage) != ("H", "canary"):
                self.failure_status = "admission_failed"
                self.admit(cell, stage)
            for path in _outputs(self.out, cell, stage):
                _unused(path)
            self.stage(cell, stage)
        self.failure_status = "integrity_failed"
        if self.synthetic:
            verdict = runner.evaluate_c2d_pair(self.out, True, self.registry.path.parent)
            _require(verdict["pair_integrity_passed"], "C2d pair integrity failed")
            self.body["pair_evaluation"] = verdict
            self.body[_PAIR] = verdict[_PAIR]
        self.check_time()
        self.body["status"] = "completed"

    def quarantine(self):
        cell, stage = self.active["cell"], self.active["stage"]
        root = self.out / C2D_QUARANTINE / f"{cell}_{stage}"
        moved = self.active["quarantined_artifacts"] = self.body["quarantined_artifacts"] = []
        paths = list(_outputs(self.out, cell, stage))
        for path in paths:
            if not path.exists():
                continue
            try:
                target = root / path.relative_to(self.out)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)
                files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
                for item in files:
                    moved.append(dict(original_path=str(path / item.relative_to(target)), path=str(item),
                                      sha256=_file_digest(item)))
            except OSError as exc:
                self.body.setdefault("quarantine_errors", {})[str(path)] = str(exc)
        return any(p.exists() for p in paths)

    def seal(self):
        self.shutdown()
        body = self.body
        # Interrupted reservations retain the full inner debit until explicitly settled.
        for cell in {s["cell"] for s in body["stages"]}:
            try:
                state = self.ledger(cell).read()
                self.totals[cell] = max(self.totals.get(cell, 0), _amount(state["total_spent_exact"]))
            except (ValueError, OSError) as exc:
                body.setdefault("ledger_errors", {})[cell] = str(exc)
                body["status"] = "integrity_failed"
        inner = sum(self.totals.values(), Decimal(0))
        end = c2c._epoch()
        elapsed = max(self.elapsed(), end - self.allocation_start)
        union = c2c._stage_union(body["stages"])
        debit = c2c._round(max(inner, elapsed / 1800, union / 1800))
        body.update(alloc_end_epoch=str(end), alloc_end_utc=c2c_proto._utc_now(), sealed=True,
                    inner_ledger_sum_gpu_h_exact=str(inner), continuous_allocation_seconds=str(elapsed),
                    non_overlapping_stage_plus_validation_seconds=str(union), reconciled_gpu_h=str(debit))
        if body["status"] == "completed" and debit > _amount(body["gross_exclusive_cap_gpu_h_exact"]):
            body["status"] = "gross_cap_exceeded"
        body.update(returncode=int(body["status"] != "completed"))
        if body["returncode"]:
            body[_PAIR] = False
        _publish_once(self.out / C2D_OUTER_RECEIPT, proto.sign_c2d_receipt(body, self.key))
        (self.out / C2D_RUNNING).unlink()
        return body["returncode"]


def run_c2d_campaign(manifest_path, pin_path=None, *, synthetic=False, out_dir=None, consumption_marker_path=None,
                     expected_job_id=None, common_exclusive_start_epoch=None, foreign_process_probe=None,
                     poll_interval_seconds=.25, heartbeat_timeout_seconds=None, probe_timeout_seconds=5., _cli_error=None):
    _build_authorization(synthetic)
    campaign = _Campaign(time.perf_counter(), c2c_proto._utc_now(), synthetic, foreign_process_probe)
    handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, campaign.on_signal)
        header = {}
        if manifest_path:
            try:
                header = _read_record(_file(manifest_path))
            except (OSError, ValueError):
                pass
        try:
            campaign.declare(manifest_path, header, out_dir, consumption_marker_path, expected_job_id,
                             common_exclusive_start_epoch)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Cannot declare C2d allocation: {exc}", file=sys.stderr)
            return 1
        try:
            campaign.preflight(pin_path, consumption_marker_path, poll_interval_seconds,
                               heartbeat_timeout_seconds, probe_timeout_seconds, _cli_error)
            campaign.execute()
        except c2c._Stop as exc:
            campaign.body.update(status=exc.status, trigger=exc.trigger)
        except BaseException as exc:
            campaign.body.update(status=campaign.failure_status, error=f"{type(exc).__name__}: {exc}")
        return campaign.seal()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def _controller_paths(evidence_path, options):
    _destination(evidence_path)
    if options.get("reserve_until_file") is not None:
        _destination(options["reserve_until_file"])


def supervise_c2d_scheduler_allocation(*, job_id, evidence_path, common_exclusive_start_epoch,
                                       gross_cap_seconds, external_stop_trigger_seconds=None,
                                       cancel_timeout_seconds=70.0, **options):
    """One 130 s reserve covers polling, cancellation and controller release."""
    cap = _amount(gross_cap_seconds, positive=True)
    trigger = cap - 130
    _require(trigger > 0 and _amount(cancel_timeout_seconds) == 70
             and (external_stop_trigger_seconds is None or _amount(external_stop_trigger_seconds) == trigger)
             and _amount(options.get("poll_interval_seconds", 2)) <= 10, "Expected C2d 120/10/70 controller profile")
    _controller_paths(evidence_path, options)
    result = c2c.supervise_c2c_scheduler_allocation(
        job_id=job_id, evidence_path=evidence_path, common_exclusive_start_epoch=common_exclusive_start_epoch,
        gross_cap_seconds=cap, external_stop_trigger_seconds=trigger, cancel_timeout_seconds=cancel_timeout_seconds,
        **options)
    _release_interval(result["evidence"], _amount(common_exclusive_start_epoch))
    return result


def _release_reservation(*, job_id, evidence_path, reservation_start_epoch, **options):
    _controller_paths(evidence_path, options)
    evidence = c2c.release_scheduler_reservation(job_id=job_id, evidence_path=evidence_path,
                                                reservation_start_epoch=reservation_start_epoch,
                                                gpu_indices=[0, 1], **options)
    _release_interval(evidence, _amount(reservation_start_epoch))
    return evidence


def verify_c2d_outer_receipt(out_dir, *, require_post_release=False):
    out = _path(out_dir)
    key = _file(out / C2D_OUTER_KEY)
    outer = _read_record(_file(out / C2D_OUTER_RECEIPT))
    _require(proto.verify_c2d_receipt(outer, key) and outer["sealed"] is True
             and outer["status"] != "running" and outer["out_dir"] == str(out)
             and outer["amendment_id"] == C2D_AMENDMENT_ID and all(outer[k] == v for k, v in _CARRY.items()),
             "Invalid C2d outer receipt")
    marker = _read_record(_file(outer["consumption_marker_path"]), outer["consumption_marker_sha256"])
    _require(all(outer[k] == marker[k] for k in ("job_id", "owner_pid", "out_dir", "campaign_id", "alloc_start_epoch")),
             "Mismatched C2d declaration")
    if require_post_release or (out / C2D_POST_RELEASE_RECEIPT).exists():
        final = _read_record(_file(out / C2D_POST_RELEASE_RECEIPT))
        _require(proto.verify_c2d_receipt(final, key) and final["sealed"] is True
                 and final["outer_receipt_sha256"] == outer["receipt_sha256"]
                 and final["job_id"] == outer["job_id"] and final["lease_id"] == outer["lease_id"]
                 and final["start_clock_gap_seconds"] == "0", "Invalid C2d reconciliation")
        evidence = _evidence(outer)
        lease = _lease_record(outer)
        _require(final["release_evidence_sha256"] == evidence["evidence_sha256"]
                 and (lease is None or (lease["status"] == "released" and lease["released_at_utc"] == final["released_at_utc"])),
                 "Changed C2d release")
    return outer


def _lease_record(outer):
    if outer["lease_id"] is None:
        _require(not outer["stages"] and outer["status"] != "completed", "Missing C2d lease")
        return None
    lease = proto.JobLifetimeReservationSupervisor(_file(outer["lease_path"])).recover_after_restart()
    _require(lease and len(lease["worker_pids"]) == 2 and all(lease[k] == outer[k] for k in
             ("job_id", "lease_id", "host", "owner_pid", "worker_pids", "gpu_indices")), "Changed C2d lease")
    return lease


def _evidence(outer):
    evidence = c2c._read_release_evidence(outer["release_evidence_path"], outer["job_id"], "scheduleurm")
    end = _release_interval(evidence, _amount(outer["common_exclusive_start_epoch"]))
    _require(end >= _amount(outer["alloc_end_epoch"]), "Release predates C2d allocation end")
    return evidence


def _target(out, job_id, lease_id, lease_path, release_evidence_path):
    outer = verify_c2d_outer_receipt(out)
    _require((job_id is None or outer["job_id"] == job_id) and (lease_id is None or lease_id == outer["lease_id"])
             and (lease_path is None or str(_path(lease_path)) == outer.get("lease_path"))
             and (release_evidence_path is None or str(_path(release_evidence_path)) == outer["release_evidence_path"]),
             "Mismatched C2d job, lease or evidence path")
    _lease_record(outer)
    return outer


def release_c2d_lease(lease_path, lease_id, *, release_evidence_path, common_exclusive_start_epoch, job_id=None,
                      is_pid_alive=None, is_allocation_active=None, scheduler_path=None, state_path=None,
                      reserve_until_file=None):
    supervisor = proto.JobLifetimeReservationSupervisor(_file(lease_path), is_pid_alive=is_pid_alive)
    lease = supervisor.recover_after_restart()
    _require(lease and lease["lease_id"] == lease_id and (job_id is None or lease["job_id"] == job_id)
             and lease["gpu_indices"] == [0, 1], "Invalid C2d lease")
    evidence = c2c._read_release_evidence(release_evidence_path, lease["job_id"], "scheduleurm")
    _release_interval(evidence, _amount(common_exclusive_start_epoch))
    if is_allocation_active is None and (scheduler_path or state_path or reserve_until_file):
        is_allocation_active = c2c.make_allocation_active_checker(
            "scheduleurm", scheduler_path=scheduler_path, state_path=state_path, reserve_until_file=reserve_until_file)
    # The controller can reside on a different machine. Its completed job proof is sufficient offline.
    supervisor.is_allocation_active = is_allocation_active or (lambda job: job != evidence["job_id"])
    return supervisor.release_if_terminated(lease_id)


def finalize_c2d_post_release_reconciliation(out_dir, *, job_id=None, lease_path=None, lease_id=None,
                                             release_evidence_path=None, is_pid_alive=None, is_allocation_active=None):
    out = _path(out_dir)
    outer = _target(out, job_id, lease_id, lease_path, release_evidence_path)
    if (out / C2D_POST_RELEASE_RECEIPT).exists():
        return _read_record(out / C2D_POST_RELEASE_RECEIPT)
    evidence = _evidence(outer)
    start = outer["common_exclusive_start_epoch"]
    lease = _lease_record(outer)
    if lease and lease["status"] == "active":
        lease = release_c2d_lease(outer["lease_path"], outer["lease_id"], job_id=outer["job_id"],
                                  release_evidence_path=outer["release_evidence_path"], common_exclusive_start_epoch=start,
                                  is_pid_alive=is_pid_alive, is_allocation_active=is_allocation_active)
    else:
        c2c._require_idle(outer["owner_pid"], outer["worker_pids"], is_pid_alive, None)
        _require(is_allocation_active is None or is_allocation_active(outer["job_id"]) is False, "Still active")
    # A failed declaration can predate worker acquisition. Settle the controller's
    # reservation in that case, leaving lease_id and local release time absent.
    reservation = lease or dict(protocol=outer["protocol"], job_id=outer["job_id"], gpu_indices=outer["gpu_indices"],
                                status="released")
    settlement = proto.settle_c2d_exclusive_reservation(
        reservation, evidence, common_exclusive_start_epoch=start, settled_gpu_h=outer["reconciled_gpu_h"],
        gross_cap_gpu_h=outer["gross_exclusive_cap_gpu_h_exact"])
    debit = _amount(settlement["reconciled_gpu_h_exact"])
    body = dict(sealed=True, synthetic=outer["synthetic"], job_id=outer["job_id"], lease_id=outer["lease_id"],
                scheduler_kind="scheduleurm", wall_source="release_evidence", outer_receipt_sha256=outer["receipt_sha256"],
                released_at_utc=lease and lease["released_at_utc"], release_evidence_sha256=evidence["evidence_sha256"],
                common_exclusive_start_epoch=start, start_clock_gap_seconds="0",
                authoritative_released_at_epoch=evidence["authoritative_released_at_epoch"],
                exclusive_reservation_seconds=evidence["exclusive_reservation_seconds"],
                allocation_wall_seconds=evidence["task_wall_seconds"], gpu_idle_verified=True, idle_gpu_indices=[0, 1],
                final_reconciled_gpu_h=str(debit), posted_combined_gpu_h=str(proto.ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H + debit),
                planning_combined_gpu_h=str(proto.ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H + debit),
                pair_complete_for_prospective_dev_request=False, **settlement, **proto.C2D_PROVENANCE)
    if outer["status"] == "completed" and not lease["worker_failed"] and settlement["within_gross_cap"]:
        verdict = runner.evaluate_c2d_pair(out, outer["synthetic"], outer["registry_dir"])
        body[_PAIR] = verdict[_PAIR]
    final = proto.sign_c2d_receipt(body, _file(out / C2D_OUTER_KEY))
    _publish_once(out / C2D_POST_RELEASE_RECEIPT, final)
    return final


def finalize_c2d_scheduler_allocation(out_dir, *, job_id, lease_path=None, lease_id=None, release_evidence_path=None,
                                      is_pid_alive=None, is_allocation_active=None, gpu_process_probe=None,
                                      release_node_fn=None, allocation_wall_seconds=None, task_start_epoch=None,
                                      reservation_start_epoch=None, **options):
    """Run the controller epilogue or consume evidence already left by the independent supervisor."""
    outer = _target(out_dir, job_id, lease_id, lease_path, release_evidence_path)
    start = _amount(outer["common_exclusive_start_epoch"])
    _require(reservation_start_epoch is None or _amount(reservation_start_epoch) == start, "Changed reservation start")
    path = outer["release_evidence_path"]
    if not Path(path).exists():
        if outer["synthetic"]:
            _require(allocation_wall_seconds is not None and is_pid_alive and gpu_process_probe and release_node_fn
                     and is_allocation_active, "Expected simulated controller and idle proof")
            task = start if task_start_epoch is None else _amount(task_start_epoch)
            options["_synthetic_interval"] = task, task + _amount(allocation_wall_seconds, positive=True)
        _release_reservation(job_id=job_id, evidence_path=path, reservation_start_epoch=start, host=outer.get("host"),
                             owner_pid=outer["owner_pid"], worker_pids=outer["worker_pids"], is_pid_alive=is_pid_alive,
                             gpu_process_probe=gpu_process_probe, is_allocation_active=is_allocation_active,
                             release_node_fn=release_node_fn, **options)
    return finalize_c2d_post_release_reconciliation(out_dir, job_id=job_id, is_pid_alive=is_pid_alive,
                                                    is_allocation_active=is_allocation_active)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = c2c._LaunchParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, *fields):
        sub = commands.add_parser(name, allow_abbrev=False)
        for field in fields:
            sub.add_argument("--" + field, required=True)
        return sub

    audit = command("audit-r1-r5-archives")
    build = command("build-manifest", "job-id", "out-dir", "datasets-dir", "lease-path")
    launch = command("launch")
    for sub in (audit, build):
        sub.add_argument("--prior-dirs", nargs=5, required=True)
        sub.add_argument("--prior-leases", nargs=5, required=True)
        sub.add_argument("--expected-gpu-uuid-sha256s", nargs=2, default=C2D_EXPECTED_GPU_UUID_SHA256S)
    for sub in (audit, build, launch):
        sub.add_argument("--synthetic", action="store_true")
    for sub in (build, launch):
        sub.add_argument("--manifest", "--manifest-path", dest="manifest_path", required=True)
        sub.add_argument("--consumption-marker", dest="consumption_marker_path")
        sub.add_argument("--common-exclusive-start-epoch", "--allocation-start-epoch", dest="common_exclusive_start_epoch")
    for flag in ("registry-dir", "release-evidence-path", "host", "campaign-id", "model", "parent-ledger",
                 "source-h", "source-g", "gross-exclusive-cap-gpu-h-exact", "amended-combined-ceiling-gpu-h",
                 "amended-cumulative-ceiling-gpu-h"):
        build.add_argument("--" + flag)
    build.add_argument("--caps", type=json.loads)
    launch.add_argument("--job-id", dest="expected_job_id")
    launch.add_argument("--out-dir")
    launch.add_argument("--pin-path")
    for flag in ("heartbeat-timeout-seconds", "probe-timeout-seconds", "poll-interval-seconds"):
        launch.add_argument("--" + flag, type=float, default=argparse.SUPPRESS)
    supervise = command("supervise-allocation", "job-id", "evidence-path", "common-exclusive-start-epoch", "gross-cap-seconds")
    supervise.add_argument("--external-stop-trigger-seconds")
    supervise.add_argument("--cancel-timeout-seconds", type=float, default=70.)
    release = command("release-scheduler-reservation", "job-id", "evidence-path", "reservation-start-epoch")
    retire = command("release-lease", "job-id", "lease-path", "lease-id", "release-evidence-path",
                     "common-exclusive-start-epoch")
    finalize = command("finalize-allocation", "out-dir", "job-id")
    for flag in ("lease-id", "lease-path", "release-evidence-path"):
        finalize.add_argument("--" + flag)
    for sub in (supervise, release, retire, finalize):
        for flag in ("scheduler-path", "state-path", "reserve-until-file"):
            sub.add_argument("--" + flag)
        if sub != retire:
            sub.add_argument("--ready-gate-path")
    for sub in (supervise, release):
        sub.add_argument("--host")
        sub.add_argument("--owner-pid", type=int)
        sub.add_argument("--worker-pids", type=int, nargs="+", default=())
    verify = command("verify-outer-receipt", "out-dir")
    verify.add_argument("--require-post-release", action="store_true")
    worker = command("_worker")
    worker.add_argument("--rank", type=int, required=True)
    worker.add_argument("--parent-pid", type=int, required=True)
    try:
        args = vars(parser.parse_args(argv))
    except c2c._ArgParseError as exc:
        if argv[:1] != ["launch"]:
            raise
        declaration = c2c._launch_declaration([s.replace("--common-exclusive-start-epoch", "--allocation-start-epoch")
                                              for s in argv])
        declaration.pop("amendment", None)
        start = declaration.pop("allocation_start_epoch", None)
        return run_c2d_campaign(**declaration, common_exclusive_start_epoch=start, _cli_error=exc)
    name = args.pop("command")
    if name == "_worker":
        return _worker(**args)
    if name == "launch":
        return run_c2d_campaign(**args)
    if name == "build-manifest":
        path = args.pop("manifest_path")
        sources = {c: args.pop("source_" + c.lower()) for c in _CELLS}
        manifest = build_c2d_launch_manifest(**args, source_adapters=sources)
        path = _check_manifest_publish_path(path, manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        _publish_once(path, manifest)
        result = dict(manifest_path=str(path), manifest_sha256=_file_digest(path))
    else:
        result = {"audit-r1-r5-archives": authenticate_c2c_r1_to_r5_archives,
                  "supervise-allocation": supervise_c2d_scheduler_allocation,
                  "release-scheduler-reservation": _release_reservation, "release-lease": release_c2d_lease,
                  "finalize-allocation": finalize_c2d_scheduler_allocation,
                  "verify-outer-receipt": verify_c2d_outer_receipt}[name](**args)
    print(_json(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
