"""Single-allocation supervisor for matched C2c TRAIN and hidden TRAIN audits.

Build a manifest before allocation. Publish its SHA-256 independently at the
frozen runner's launch pin. Only the post-allocation operator may release the
persistent lease. The outer receipt conveys evidence, never new GPU authority.
"""

import argparse
import ctypes
from decimal import Decimal, InvalidOperation, ROUND_UP
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import selectors
import shutil
import signal
import socket
import subprocess
import sys
from threading import Thread
import time
from typing import NamedTuple
from uuid import uuid4

from .. import canary
from . import route_c_c2c_protocol as proto, route_c_c2c_runner as runner
from .neural_protocol import _unique_object
from .route_c_p2_protocol import _create_receipt_key, _publish_once, _read_record


AUTHORIZED_GROSS_HARD_CAP_GPU_H = Decimal("12.4000")
AUTHORIZED_CUMULATIVE_CEILING_GPU_H = Decimal("66.6500")
RATIFIED_CARRY_IN_GPU_H = proto.PRIOR_CUMULATIVE_CARRY_IN_GPU_H
PUBLISHED_C2C_R3_CERTIFICATE_SHA256 = "a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29"
AUTHORIZED_STAGE_CAPS_EXACT = {
    "H": dict(canary="0.141448331", train="2.834224184", train_audit="2.714399547", total="5.690072062"),
    "G": dict(canary="0.144610995", train="3.030300527", train_audit="3.512632431", total="6.687543953"),
}
AMENDED_OPTION_A_AMENDMENT_ID = "c2c_v1_r2_option_a_caps_only"
ARCHIVED_RUN1_TASK_ID = "t246043"
ARCHIVED_RUN1_LEASE_ID = "04aff4e69aba45ad963bfe98bd48ce33"
ARCHIVED_RUN1_OUTER_RECEIPT_FILE_SHA256 = "a58ff079f6862675769bed640ed9a238f3a128be1d8a91ec688052bb0f08a952"
ARCHIVED_RUN1_OUTER_RECEIPT_SHA256 = "b0868fd4b0bb6ce40df72c7eebf9cb04af024ed24ce26b3aa8f0659f289b74c8"
ARCHIVED_RUN1_POST_RELEASE_FILE_SHA256 = "4addd3740e07c27476d7a1261129aa24162f362bc4c95ecd9d1b0d9d2c877666"
ARCHIVED_RUN1_POST_RELEASE_SHA256 = "ab8076e6fd837168781cc852cf0fa3df7557077ad1c054a09c1e5ebd6b6132c8"
ARCHIVED_RUN1_DEBIT_GPU_H = Decimal("0.126520904")
AMENDED_OPTION_A_EFFECTIVE_CARRY_IN_GPU_H = RATIFIED_CARRY_IN_GPU_H + ARCHIVED_RUN1_DEBIT_GPU_H
AMENDED_OPTION_A_GROSS_HARD_CAP_GPU_H = AUTHORIZED_GROSS_HARD_CAP_GPU_H - ARCHIVED_RUN1_DEBIT_GPU_H
AMENDED_OPTION_A_STAGE_CAPS_EXACT = {
    "H": dict(canary="0.220000000", train="2.834224184", train_audit="2.714399547", total="5.640000000"),
    "G": dict(canary="0.240000000", train="3.030300527", train_audit="3.512632431", total="6.600000000"),
}
AMENDMENT_MARKER = "c2c_option_a_amendment_consumed.json"
AMENDED_OPTION_B2_AMENDMENT_ID = "c2c_v1_r3_option_b2_rebalanced"
AMENDED_OPTION_B2_EXPECTED_GPU_MODEL = "RTX 3080 Ti"
AMENDED_OPTION_B2_COMBINED_GROSS_CAP_GPU_H = Decimal("13.400000000")
AMENDED_OPTION_B2_CUMULATIVE_CEILING_GPU_H = Decimal("67.650000000")
ARCHIVED_RUN2_TASK_ID = "t246081"
ARCHIVED_RUN2_LEASE_ID = "33add74334ab4259af3f40c46cb94f0d"
ARCHIVED_RUN2_MANIFEST_SHA256 = "63b655a70dd337077d6c941ea7ef1e0e485c7d3368059149a7f4d89bfad1bba5"
ARCHIVED_RUN2_OUTER_RECEIPT_FILE_SHA256 = "8bdef093c3cc6e2c019a3853787e649646f16b2fd797704ae13fca72a4107623"
ARCHIVED_RUN2_OUTER_RECEIPT_SHA256 = "4ed460c50c38c6ee6cf628c568316151ef4d815026edb40abce1c212de7fdfb8"
ARCHIVED_RUN2_POST_RELEASE_FILE_SHA256 = "be7038ed263f7ccd5cb5d958a474b67c8ced19d1e9f70cbb9a3b5178085ff4f7"
ARCHIVED_RUN2_POST_RELEASE_SHA256 = "84141cb3f8234ff0c483b4957bb72535628896d5575b817296221b27a54e196c"
ARCHIVED_RUN2_OPTION_A_CONSUMED_FILE_SHA256 = "9daa188080cbd3837e3eb8499fd94181e34a4b6b41e906901b22f03d41d5d191"
ARCHIVED_RUN2_QUARANTINED_H_CANARY_RECEIPT_SHA256 = "3fff2c75c2889e7a0235152de50f3cde8c3221b11bf35493c733ae5a61b161e6"
ARCHIVED_RUN2_QUARANTINED_H_CANARY_REPORT_SHA256 = "af586546da7446e362dea433a503c72d398eef505074c745eef4dc70544e4abb"
ARCHIVED_RUN2_DEBIT_GPU_H = Decimal("0.127348746")
AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H = ARCHIVED_RUN1_DEBIT_GPU_H + ARCHIVED_RUN2_DEBIT_GPU_H
AMENDED_OPTION_B2_EFFECTIVE_CARRY_IN_GPU_H = RATIFIED_CARRY_IN_GPU_H + AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H
AMENDED_OPTION_B2_GROSS_HARD_CAP_GPU_H = (
    AMENDED_OPTION_B2_COMBINED_GROSS_CAP_GPU_H - AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H)
AMENDED_OPTION_B2_STAGE_CAPS_EXACT = {
    "H": dict(canary="0.220000000", train="1.800000000", train_audit="4.300000000", total="5.950000000"),
    "G": dict(canary="0.280000000", train="1.900000000", train_audit="5.350000000", total="7.150000000"),
}
OPTION_B2_CONSUMPTION_MARKER_NAME = "c2c_option_b2_amendment_consumed.json"
_B2_RESERVES = dict(shutdown_margin_seconds=30., kill_timeout_seconds=5.)
_SCHEDULER_JOB_VARS = ("SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID")
_AMENDMENTS = {None: None, "option_a": AMENDED_OPTION_A_AMENDMENT_ID, "option_b2": AMENDED_OPTION_B2_AMENDMENT_ID}
AUTHORIZED_STAGE_SEQUENCE = (
    ("H", "canary"), ("G", "canary"), ("H", "train"), ("G", "train"),
    ("H", "train_audit"), ("G", "train_audit"),
)
_CELLS = proto.C2C_CELLS
_STAGES = ("canary", "train", "train_audit")
_FLAGS = {k: v for k, v in proto.C2C_PROVENANCE.items() if k != "gpu_execution_authorized"}
_NANO = Decimal("0.000000001")
_MODULE = "hegel_o2o.cross_domain_revision.route_c_c2c_launcher"
OUTER_RECEIPT = "c2c_outer_allocation_receipt.json"
OUTER_KEY = "c2c_outer_receipt_key.hex"
POST_RELEASE_RECEIPT = "c2c_post_release_reconciliation.json"
_QUARANTINE = "quarantined_aborted_artifacts"
_RUNNING = "c2c_outer_allocation_state.json"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _trusted_scheduler_job_id(expected_job_id):
    values = [expected_job_id, *(os.environ.get(name) for name in _SCHEDULER_JOB_VARS)]
    job_ids = {value.strip() for value in values if isinstance(value, str) and value.strip()}
    _require(len(job_ids) <= 1, "Conflicting scheduler job IDs")
    return next(iter(job_ids), None)


class _Budget(NamedTuple):
    archived: Decimal
    gross: Decimal
    combined: Decimal
    ceiling: Decimal
    caps: dict


def _budget(amendment_id):
    if amendment_id is None:
        return _Budget(Decimal(0), AUTHORIZED_GROSS_HARD_CAP_GPU_H, AUTHORIZED_GROSS_HARD_CAP_GPU_H,
                       AUTHORIZED_CUMULATIVE_CEILING_GPU_H, AUTHORIZED_STAGE_CAPS_EXACT)
    if amendment_id == AMENDED_OPTION_A_AMENDMENT_ID:
        return _Budget(ARCHIVED_RUN1_DEBIT_GPU_H, AMENDED_OPTION_A_GROSS_HARD_CAP_GPU_H,
                       AUTHORIZED_GROSS_HARD_CAP_GPU_H, AUTHORIZED_CUMULATIVE_CEILING_GPU_H,
                       AMENDED_OPTION_A_STAGE_CAPS_EXACT)
    _require(amendment_id == AMENDED_OPTION_B2_AMENDMENT_ID, "Unknown C2c amendment")
    return _Budget(AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H, AMENDED_OPTION_B2_GROSS_HARD_CAP_GPU_H,
                   AMENDED_OPTION_B2_COMBINED_GROSS_CAP_GPU_H, AMENDED_OPTION_B2_CUMULATIVE_CEILING_GPU_H,
                   AMENDED_OPTION_B2_STAGE_CAPS_EXACT)


def _amount(value, *, positive=False):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid C2c amount") from exc
    _require(number.is_finite() and number >= 0 and (not positive or number > 0),
             "Invalid C2c amount")
    return number


def _path(value):
    path = Path(value).expanduser().absolute()
    _require(path == path.resolve() and not any(p.is_symlink() for p in (path, *path.parents)),
             f"Linked or ambiguous C2c path {path}")
    _require(not any(name in str(path).lower() for name in ("xpsr96_dev", "xpsr_confirm")),
             "Only C2c TRAIN is in scope")
    return path


def _file(value):
    path = _path(value)
    _require(path.is_file() and path.stat().st_nlink == 1, f"Expected independent regular file {path}")
    return path


def _resolved(value):
    path = _path(value)
    _require(str(path) == value, "Manifest paths must be absolute and canonical")
    return path


def _unused(path):
    _require(not os.path.lexists(path), f"Single-use C2c destination already consumed {path}")


def canonical_option_b2_consumption_marker(prior_run2_out_dir):
    return _path(prior_run2_out_dir).parent / OPTION_B2_CONSUMPTION_MARKER_NAME


def _option_b2_header_marker(header):
    if header.get("amendment_id") != AMENDED_OPTION_B2_AMENDMENT_ID:
        return None
    marker = _resolved(header["consumption_marker_path"])
    out1, out2 = (_resolved(r["prior_out_dir"]) for r in header["archived_prior_attempts"])
    _require(marker == canonical_option_b2_consumption_marker(out2)
             and not any(marker.is_relative_to(folder) for folder in (out1, out2, _resolved(header["out_dir"]))),
             "Non-canonical Option B2 consumption marker")
    return marker


def _campaign_marker(manifest):
    identity = sha256(manifest["campaign_id"].encode()).hexdigest()
    return Path(manifest["registry_dir"]) / f"c2c_campaign_{identity}.json"


def _synthetic_attempt(out):
    # Synthetic archives have independent keys and identities. Pin them at build time.
    outer, final = _file(out / OUTER_RECEIPT), _file(out / POST_RELEASE_RECEIPT)
    record = _read_record(outer)
    return dict(task_id=record["job_id"], lease_id=record["lease_id"],
                outer_receipt_file_sha256=sha256(outer.read_bytes()).hexdigest(),
                outer_receipt_sha256=record["receipt_sha256"],
                post_release_file_sha256=sha256(final.read_bytes()).hexdigest(),
                post_release_receipt_sha256=_read_record(final)["receipt_sha256"])


def _prior_attempt(out, lease, synthetic):
    prior = dict(task_id=ARCHIVED_RUN1_TASK_ID, lease_id=ARCHIVED_RUN1_LEASE_ID,
                 prior_out_dir=str(out), prior_lease_path=str(lease),
                 outer_receipt_file_sha256=ARCHIVED_RUN1_OUTER_RECEIPT_FILE_SHA256,
                 outer_receipt_sha256=ARCHIVED_RUN1_OUTER_RECEIPT_SHA256,
                 post_release_file_sha256=ARCHIVED_RUN1_POST_RELEASE_FILE_SHA256,
                 post_release_receipt_sha256=ARCHIVED_RUN1_POST_RELEASE_SHA256,
                 final_reconciled_gpu_h=str(ARCHIVED_RUN1_DEBIT_GPU_H))
    if synthetic:
        prior.update(_synthetic_attempt(out))
    return prior


def _run2_attempt(out1, out, lease, synthetic):
    marker = out1 / AMENDMENT_MARKER
    receipt, report = _stage_outputs(out / _QUARANTINE / "H_canary", "H", "canary")
    prior = dict(task_id=ARCHIVED_RUN2_TASK_ID, lease_id=ARCHIVED_RUN2_LEASE_ID,
                 prior_out_dir=str(out), prior_lease_path=str(lease),
                 manifest_sha256=ARCHIVED_RUN2_MANIFEST_SHA256,
                 outer_receipt_file_sha256=ARCHIVED_RUN2_OUTER_RECEIPT_FILE_SHA256,
                 outer_receipt_sha256=ARCHIVED_RUN2_OUTER_RECEIPT_SHA256,
                 post_release_file_sha256=ARCHIVED_RUN2_POST_RELEASE_FILE_SHA256,
                 post_release_receipt_sha256=ARCHIVED_RUN2_POST_RELEASE_SHA256,
                 final_reconciled_gpu_h=str(ARCHIVED_RUN2_DEBIT_GPU_H),
                 option_a_consumed_marker_path=str(marker),
                 option_a_consumed_file_sha256=ARCHIVED_RUN2_OPTION_A_CONSUMED_FILE_SHA256,
                 quarantined_h_canary_receipt_path=str(receipt),
                 quarantined_h_canary_receipt_file_sha256=ARCHIVED_RUN2_QUARANTINED_H_CANARY_RECEIPT_SHA256,
                 quarantined_h_canary_report_path=str(report),
                 quarantined_h_canary_report_file_sha256=ARCHIVED_RUN2_QUARANTINED_H_CANARY_REPORT_SHA256)
    if synthetic:
        prior.update(_synthetic_attempt(out), manifest_sha256=_read_record(out / OUTER_RECEIPT)["manifest_sha256"],
                     option_a_consumed_file_sha256=runner._file_digest(_file(marker)),
                     quarantined_h_canary_receipt_file_sha256=runner._file_digest(_file(receipt)),
                     quarantined_h_canary_report_file_sha256=runner._file_digest(_file(report)))
    return prior


def _verify_released_lease(outer, final):
    lease = proto.JobLifetimeReservationSupervisor(_file(outer["lease_path"])).recover_after_restart()
    _require(lease is not None and lease["status"] == "released" and lease["lease_id"] == outer["lease_id"]
             and lease["job_id"] == outer["job_id"] and lease["released_at_utc"] == final["released_at_utc"],
             "Expected matching released C2c lease")


def _archived_receipts(prior, synthetic):
    out, lease_path = _resolved(prior["prior_out_dir"]), _resolved(prior["prior_lease_path"])
    key = _file(out / OUTER_KEY)
    outer = _read_record(_file(out / OUTER_RECEIPT), prior["outer_receipt_file_sha256"])
    final = _read_record(_file(out / POST_RELEASE_RECEIPT), prior["post_release_file_sha256"])
    for record, pin in ((outer, "outer_receipt_sha256"), (final, "post_release_receipt_sha256")):
        _require(proto.verify_c2c_receipt(record, key) and record["sealed"] is True
                 and record["receipt_sha256"] == prior[pin] and record["synthetic"] is synthetic
                 and record["job_id"] == prior["task_id"] and record["lease_id"] == prior["lease_id"]
                 and record["carry_in_gpu_h"] == str(RATIFIED_CARRY_IN_GPU_H),
                 "Unauthenticated or mismatched archived C2c receipt")
    _require(final["outer_receipt_sha256"] == outer["receipt_sha256"]
             and outer["lease_path"] == str(lease_path), "Invalid archived C2c receipt linkage")
    _verify_released_lease(outer, final)
    return outer, final


def _authenticate_run1(m, prior, synthetic):
    outer, final = _archived_receipts(prior, synthetic)
    _require(final["final_reconciled_gpu_h"] == str(ARCHIVED_RUN1_DEBIT_GPU_H)
             and final["final_cumulative_gpu_h"] == str(AMENDED_OPTION_A_EFFECTIVE_CARRY_IN_GPU_H)
             and outer.get("amendment_id") is None and m["campaign_id"] != outer["campaign_id"],
             "Invalid C2c Run-1 linkage or debit")
    return outer, final


def _consume_amendment(m, digest, synthetic):
    prior = m["archived_prior_attempt"]
    _authenticate_run1(m, prior, synthetic)
    out = Path(prior["prior_out_dir"])
    marker = {k: m[k] for k in ("amendment_id", "archived_prior_attempt", "job_id", "campaign_id",
                                "out_dir", "registry_dir", "lease_path")}
    _publish_once(out / AMENDMENT_MARKER, dict(marker, manifest_sha256=digest))


def _paths_overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def _check_b2_bindings(m, synthetic):
    """Validate launcher settings and ordered pins without opening the historical archives."""
    reserves = m["timing_reserves"]
    _require(m["amendment_id"] == AMENDED_OPTION_B2_AMENDMENT_ID and (synthetic or m["world_size"] == 2)
             and m.get("expected_gpu_model") == AMENDED_OPTION_B2_EXPECTED_GPU_MODEL
             and m["launcher_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
             and m["authorized_stage_sequence"] == [list(pair) for pair in AUTHORIZED_STAGE_SEQUENCE]
             and isinstance(reserves, dict) and reserves.keys() == _B2_RESERVES.keys()
             and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in reserves.values())
             and reserves["kill_timeout_seconds"] > 0 and (synthetic or reserves == _B2_RESERVES),
             "Invalid C2c Option B2 launcher, GPU model, ranks, order or reserves")
    attempts = m["archived_prior_attempts"]
    _require(isinstance(attempts, list) and len(attempts) == 2 and "archived_prior_attempt" not in m,
             "Expected Run-1 and Run-2 archives")
    r1, r2 = attempts
    out1, out2 = (_resolved(r["prior_out_dir"]) for r in attempts)
    lease1, lease2 = (_resolved(r["prior_lease_path"]) for r in attempts)
    out, lease, marker = map(_resolved, (m["out_dir"], m["lease_path"], m["consumption_marker_path"]))
    registry = _resolved(m["registry_dir"])
    _require(marker == canonical_option_b2_consumption_marker(out2), "Non-canonical Option B2 consumption marker")
    prior_ids = {r1["task_id"], r2["task_id"], r1["lease_id"], r2["lease_id"]}
    _require(len({out1, out2, out, lease1, lease2, lease, marker}) == 7 and marker != runner._LAUNCH_PIN
             and not _paths_overlap(out1, out2)
             and not any(_paths_overlap(path, archive) for path in (out, registry, lease) for archive in (out1, out2))
             and not any(marker.is_relative_to(folder) for folder in (out1, out2, out))
             and len(prior_ids) == 4 and prior_ids.isdisjoint((m["job_id"], m["campaign_id"])),
             "Overlapping C2c Option B2 archives, allocation or marker")
    expected = (_prior_attempt(out1, lease1, False), _run2_attempt(out1, out2, lease2, False))
    for prior, pins in zip(attempts, expected):
        if synthetic:
            for name in pins:
                if name.endswith("_sha256"):
                    _require(proto.valid_sha256(prior[name]), "Missing synthetic C2c archive digest")
                    pins[name] = prior[name]
            pins.update(task_id=prior["task_id"], lease_id=prior["lease_id"])
        _require(prior == pins, "Invalid C2c archived attempt binding")
    return r1, r2


def _authenticate_b2_archives(m, synthetic):
    r1, r2 = _check_b2_bindings(m, synthetic)
    outer1, final1 = _authenticate_run1(m, r1, synthetic)
    outer2, final2 = _archived_receipts(r2, synthetic)
    _require(outer2.get("amendment_id") == final2.get("amendment_id") == AMENDED_OPTION_A_AMENDMENT_ID
             and outer2["manifest_sha256"] == r2["manifest_sha256"]
             and outer2["archived_prior_attempt"] == r1
             and len({outer1["campaign_id"], outer2["campaign_id"], m["campaign_id"]}) == 3
             and final2["final_reconciled_gpu_h"] == str(ARCHIVED_RUN2_DEBIT_GPU_H)
             and final2["archived_prior_debit_gpu_h"] == str(ARCHIVED_RUN1_DEBIT_GPU_H),
             "Invalid C2c Run-2 linkage or debit")
    combined = _amount(final1["final_reconciled_gpu_h"]) + _amount(final2["final_reconciled_gpu_h"])
    _require(combined == AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H
             and final2["combined_c2c_gross_gpu_h"] == str(combined)
             and RATIFIED_CARRY_IN_GPU_H + combined == AMENDED_OPTION_B2_EFFECTIVE_CARRY_IN_GPU_H
             and final2["final_cumulative_gpu_h"] == str(AMENDED_OPTION_B2_EFFECTIVE_CARRY_IN_GPU_H),
             "Inconsistent C2c Run-2 reconciliation")

    # The historical outer receipt identifies its destination through the Option A marker.
    marker = _read_record(_file(r2["option_a_consumed_marker_path"]), r2["option_a_consumed_file_sha256"])
    _require(marker["out_dir"] == r2["prior_out_dir"] == outer2.get("out_dir", r2["prior_out_dir"])
             and all(marker[k] == outer2[k] for k in ("amendment_id", "job_id", "campaign_id", "registry_dir",
                                                        "lease_path", "manifest_sha256", "archived_prior_attempt")),
             "Mismatched C2c Option A consumption marker")
    out2 = Path(r2["prior_out_dir"])
    artifacts = []
    for name, original in zip(("receipt", "report"), _stage_outputs(out2, "H", "canary")):
        _unused(original)
        path = _file(r2[f"quarantined_h_canary_{name}_path"])
        digest = r2[f"quarantined_h_canary_{name}_file_sha256"]
        _require(runner._file_digest(path) == digest, "Changed Run-2 H canary quarantine")
        artifacts.append(dict(original_path=str(original), path=str(path), sha256=digest))
    _require(outer2["quarantined_artifacts"] == artifacts, "Invalid Run-2 H canary quarantine")
    receipt = _read_record(Path(artifacts[0]["path"]))
    key = _file(out2 / proto.c2c_filename("H", "receipt_key.hex"))
    _require(proto.verify_c2c_receipt(receipt, key) and receipt["cell"] == "H" and receipt["stage"] == "canary"
             and receipt["repricing_passed"] is False and receipt["lease_id"] == outer2["lease_id"]
             and receipt["launch_manifest_sha256"] == r2["manifest_sha256"], "Invalid Run-2 H canary veto")


def build_c2c_launch_manifest(*, out_dir, datasets_dir, lease_path, job_id, registry_dir=None,
                              campaign_id=None, host=None, world_size=2, gpu_indices=None,
                              model=None, parent_ledger=None, source_adapters=None, synthetic=False,
                              amendment=None, prior_out_dir=None, prior_lease_path=None,
                              prior_run2_out_dir=None, prior_run2_lease_path=None, consumption_marker=None,
                              shutdown_margin_seconds=30., kill_timeout_seconds=5.,
                              caps=None, gross_hard_cap_gpu_h=None, cumulative_ceiling_gpu_h=None):
    """Return JSON-ready fields. Building the manifest never installs the launch pin."""
    out, datasets = _path(out_dir), _path(datasets_dir)
    certificate = _file(datasets / proto.ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
    b2 = amendment == "option_b2"
    _require(amendment in _AMENDMENTS
             and all((p is not None) == bool(amendment) for p in (prior_out_dir, prior_lease_path))
             and all((p is not None) == b2 for p in (prior_run2_out_dir, prior_run2_lease_path))
             and (b2 or consumption_marker is None),
             "Expected matching C2c amendment, prior paths and consumption marker")
    budget = _budget(_AMENDMENTS[amendment])
    archived = budget.archived
    if gross_hard_cap_gpu_h is None:
        gross_hard_cap_gpu_h = budget.gross
    if cumulative_ceiling_gpu_h is None:
        cumulative_ceiling_gpu_h = budget.ceiling
    if caps is None:
        caps = budget.caps
    manifest = dict(
        protocol=proto.ROUTE_C_C2C_PROTOCOL, campaign_id=uuid4().hex if campaign_id is None else campaign_id,
        job_id=job_id, host=socket.gethostname() if host is None else host, world_size=world_size,
        gpu_indices=list(range(world_size) if gpu_indices is None else gpu_indices),
        gpu_execution_authorized=not synthetic, authorized_stages={cell: list(_STAGES) for cell in _CELLS},
        implementation_files_sha256=proto.current_c2c_implementation_files_sha256(),
        cpu_certificate_sha256=sha256(certificate.read_bytes()).hexdigest(),
        carry_in_gpu_h=str(RATIFIED_CARRY_IN_GPU_H), gross_hard_cap_gpu_h=str(gross_hard_cap_gpu_h),
        archived_prior_debit_gpu_h=str(archived), effective_carry_in_gpu_h=str(RATIFIED_CARRY_IN_GPU_H + archived),
        cumulative_ceiling_gpu_h=str(cumulative_ceiling_gpu_h),
        caps={cell: {k: str(v) for k, v in row.items()} for cell, row in caps.items()},
        out_dir=str(out), datasets_dir=str(datasets), lease_path=str(_path(lease_path)),
        registry_dir=str(_path(registry_dir) if registry_dir is not None else out / "registry"), **_FLAGS)
    if amendment:
        manifest["amendment_id"] = _AMENDMENTS[amendment]
        out1 = _path(prior_out_dir)
        run1 = _prior_attempt(out1, _path(prior_lease_path), synthetic)
        if b2:
            if consumption_marker is None:
                consumption_marker = canonical_option_b2_consumption_marker(prior_run2_out_dir)
            run2 = _run2_attempt(out1, _path(prior_run2_out_dir), _path(prior_run2_lease_path), synthetic)
            manifest.update(archived_prior_attempts=[run1, run2], combined_gross_hard_cap_gpu_h=str(budget.combined),
                            expected_gpu_model=AMENDED_OPTION_B2_EXPECTED_GPU_MODEL,
                            authorized_stage_sequence=[list(pair) for pair in AUTHORIZED_STAGE_SEQUENCE],
                            timing_reserves=dict(shutdown_margin_seconds=shutdown_margin_seconds,
                                                 kill_timeout_seconds=kill_timeout_seconds),
                            launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                            consumption_marker_path=str(_path(consumption_marker)))
            _check_b2_bindings(manifest, synthetic)
        else:
            manifest["archived_prior_attempt"] = run1
    if not synthetic:
        _require(model and parent_ledger and source_adapters and all(source_adapters.values()),
                 "Missing production C2c sources")
        manifest.update(model=str(_path(model)), parent_ledger=str(_path(parent_ledger)),
                        source_adapters={k: str(_path(v)) for k, v in source_adapters.items()})
    return manifest


def _arm_limit(row):
    if "total" in row:
        return _amount(row["total"], positive=True)
    return sum(_amount(row[k], positive=True) for k in _STAGES)


def _check_budget(manifest, synthetic):
    amendment = manifest.get("amendment_id")
    budget = _budget(amendment)
    prior = budget.archived
    effective = RATIFIED_CARRY_IN_GPU_H + prior
    gross = _amount(manifest["gross_hard_cap_gpu_h"], positive=True)
    ceiling = _amount(manifest["cumulative_ceiling_gpu_h"], positive=True)
    b2 = amendment == AMENDED_OPTION_B2_AMENDMENT_ID
    if b2 or "combined_gross_hard_cap_gpu_h" in manifest:
        _require(manifest.get("combined_gross_hard_cap_gpu_h") == str(budget.combined),
                 "Unapproved C2c combined allocation")
    _require(manifest["carry_in_gpu_h"] == str(RATIFIED_CARRY_IN_GPU_H)
             and manifest.get("archived_prior_debit_gpu_h", "0") == str(prior)
             and manifest.get("effective_carry_in_gpu_h", str(RATIFIED_CARRY_IN_GPU_H)) == str(effective)
             and gross <= budget.gross and prior + gross <= budget.combined
             and (synthetic or not amendment or gross == budget.gross)
             and effective + gross <= ceiling <= budget.ceiling
             and (synthetic or not b2 or (manifest["gross_hard_cap_gpu_h"] == str(budget.gross)
                                          and manifest["cumulative_ceiling_gpu_h"] == str(budget.ceiling))),
             "Unapproved C2c allocation budget")
    caps = manifest["caps"]
    _require(set(caps) == set(_CELLS) and (synthetic or caps == budget.caps),
             "Unapproved C2c stage caps")
    total = Decimal(0)
    for row in caps.values():
        _require(set(_STAGES) <= row.keys() <= {*_STAGES, "total"}, "Invalid C2c stages")
        limits = [_amount(row[k], positive=True) for k in _STAGES]
        arm = _arm_limit(row)
        if amendment:
            _require("total" in row and max(limits) <= arm <= sum(limits), "Wrong amended C2c cell total")
        else:
            _require(arm == sum(limits), "Wrong C2c cell total")
        total += arm
    _require(total <= gross, "Stage caps exceed gross allocation")


def _check_manifest(m, synthetic, expected_host):
    _require(type(synthetic) is bool and m["protocol"] == proto.ROUTE_C_C2C_PROTOCOL
             and m["gpu_execution_authorized"] is (not synthetic)
             and m["authorized_stages"] == {cell: list(_STAGES) for cell in _CELLS}
             and all(type(m[k]) is type(v) and m[k] == v for k, v in _FLAGS.items()),
             "Unapproved C2c protocol, stages or custody")
    _require(all(isinstance(m[k], str) and m[k].strip() for k in ("campaign_id", "job_id", "host", "registry_dir"))
             and (synthetic or m["host"] == socket.gethostname())
             and (expected_host is None or m["host"] == expected_host), "Invalid campaign, job, host or registry")
    size, devices = m["world_size"], m["gpu_indices"]
    _require(type(size) is int and size in proto.C2C_WORLD_SIZES
             and isinstance(devices, list) and len(devices) == size
             and all(type(i) is int and i >= 0 for i in devices) and devices == sorted(set(devices)),
             "Invalid C2c rank or GPU assignment")
    _check_budget(m, synthetic)
    out, datasets, lease = map(_resolved, (m["out_dir"], m["datasets_dir"], m["lease_path"]))
    if m.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID:
        _check_b2_bindings(m, synthetic)
    elif m.get("amendment_id") == AMENDED_OPTION_A_AMENDMENT_ID:
        prior = m["archived_prior_attempt"]
        old_out, old_lease = _resolved(prior["prior_out_dir"]), _resolved(prior["prior_lease_path"])
        _require(old_out != out and old_lease != lease and prior["task_id"] != m["job_id"]
                 and prior["final_reconciled_gpu_h"] == str(ARCHIVED_RUN1_DEBIT_GPU_H)
                 and (synthetic or prior == _prior_attempt(old_out, old_lease, False)),
                 "Invalid C2c Run-1 binding or reused allocation")
    else:
        _require("archived_prior_attempt" not in m, "Unexpected C2c Run-1 binding")
    if m.get("amendment_id") != AMENDED_OPTION_B2_AMENDMENT_ID:
        _require("archived_prior_attempts" not in m and "consumption_marker_path" not in m,
                 "Unexpected C2c Option B2 binding")
    _require(lease not in (out / OUTER_KEY, out / _RUNNING, out / OUTER_RECEIPT, out / POST_RELEASE_RECEIPT)
             and not lease.is_relative_to(out / _QUARANTINE), "Overlapping lease")
    cert = _file(datasets / proto.ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
    digest = sha256(cert.read_bytes()).hexdigest()
    files = proto.current_c2c_implementation_files_sha256()
    _require(m["implementation_files_sha256"] == files and len(files) == 29
             and m["cpu_certificate_sha256"] == digest
             and (synthetic or digest == PUBLISHED_C2C_R3_CERTIFICATE_SHA256),
             "C2c certificate or implementation changed")
    if not synthetic:
        _require(_read_record(cert, digest)["implementation_files_sha256"] == files,
                 "Implementation differs from published C2c closure")


def _check_launch_paths(m, synthetic):
    out, registry, lease = Path(m["out_dir"]), _resolved(m["registry_dir"]), Path(m["lease_path"])
    _unused(out / OUTER_RECEIPT)
    _unused(out / POST_RELEASE_RECEIPT)
    _unused(out / _QUARANTINE)
    _unused(_campaign_marker(m))
    for directory in (out, registry, lease.parent):
        _require(not directory.exists() or directory.is_dir(), "Expected a C2c directory")
    if lease.exists():
        _file(lease)
    if not synthetic:
        _require(_resolved(m["model"]).is_dir(), "Missing model directory")
        _file(_resolved(m["parent_ledger"]))
        _require(set(m["source_adapters"]) == set(_CELLS), "Missing B1b source")
        for value in m["source_adapters"].values():
            source = _resolved(value)
            if source.is_dir():
                source /= "adapter.pt"
            _require(_file(source).name == "adapter.pt", "Expected B1b adapter.pt")
            _file(source.with_name("xpsr96_adapter.json"))


def _pinned_manifest(manifest_path, pin_path, synthetic, expected_host=None):
    path, pin = _file(manifest_path), _file(pin_path)
    digest = pin.read_text("ascii").strip()
    _require(not path.samefile(pin) and proto.valid_sha256(digest), "Invalid independent C2c pin")
    manifest = _read_record(path, digest)
    _check_manifest(manifest, synthetic, expected_host)
    return manifest, digest


def validate_c2c_launch_manifest(manifest_path, pin_path, *, synthetic=False, expected_host=None):
    try:
        manifest, _ = _pinned_manifest(manifest_path, pin_path, synthetic, expected_host)
        _check_launch_paths(manifest, synthetic)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed C2c launch manifest") from exc
    return manifest


def _round(value):
    return value.quantize(_NANO, rounding=ROUND_UP)


def _hours(seconds, world_size):
    return _round(seconds * world_size / 3600)


def _epoch():
    return Decimal(time.time_ns()) * _NANO


def _stage_union(stages):
    """Compare each union component with the largest disjoint set of inner charges.

    Adjacent stages settle separately. For overlapping windows, weighted interval
    scheduling keeps every compatible charge without summing concurrent ranks.
    """
    windows = []
    for stage in stages:
        lo, hi = _amount(stage["start_mono"]), _amount(stage["end_mono"])
        _require(hi >= lo, "Negative stage interval")
        inside = _amount(stage.get("wall_seconds", 0)) + _amount(stage.get("pre_reservation_validation_seconds", 0))
        windows.append((lo, hi, max(hi - lo, inside)))
    total = Decimal(0)
    end = None
    for lo, hi, charge in sorted(windows):
        if end is None or lo >= end:
            if end is not None:
                total += max(end - start, best)
            start, end, best, choices = lo, hi, Decimal(0), []
        end = max(end, hi)
        cost = charge + max((v for t, v in choices if t <= lo), default=Decimal(0))
        choices.append((hi, cost))
        best = max(best, cost)
    return total if end is None else total + max(end - start, best)


def _balance(debit, archived, gross, ceiling, *, amendment_id=None):
    """Debit is the active allocation only, including any scheduler overrun."""
    budget = _budget(amendment_id)
    archived, gross, ceiling = map(_amount, (archived, gross, ceiling))
    _require(archived == budget.archived and 0 < gross <= budget.gross and archived + gross <= budget.combined
             and 0 < ceiling <= budget.ceiling, "Unapproved C2c allocation limits")
    effective = RATIFIED_CARRY_IN_GPU_H + archived
    combined = archived + debit
    cumulative = _round(effective + debit)
    fields = dict(archived_prior_debit_gpu_h=archived, effective_carry_in_gpu_h=effective,
                  combined_c2c_gross_gpu_h=combined, reconciled_cumulative_gpu_h=cumulative,
                  within_gross_cap=debit <= gross, within_combined_gross_cap=combined <= budget.combined,
                  within_cumulative_ceiling=cumulative <= ceiling)
    if amendment_id == AMENDED_OPTION_B2_AMENDMENT_ID:
        fields["combined_gross_hard_cap_gpu_h"] = budget.combined
    return fields


def _json_amounts(values):
    return {k: str(v) if isinstance(v, Decimal) else v for k, v in values.items()}


def _within_limits(record):
    return (record["within_gross_cap"] is True and record["within_cumulative_ceiling"] is True
            and record.get("within_combined_gross_cap", True) is True)


def reconcile_c2c_allocation(*, continuous_allocation_seconds, stages, world_size, inner_ledger_sum_gpu_h,
                             archived_prior_debit_gpu_h=0, amendment_id=None,
                             gross_hard_cap_gpu_h=AUTHORIZED_GROSS_HARD_CAP_GPU_H,
                             cumulative_ceiling_gpu_h=AUTHORIZED_CUMULATIVE_CEILING_GPU_H):
    """Return Decimal amounts, rounding only after aggregation."""
    _require(type(world_size) is int and world_size in proto.C2C_WORLD_SIZES, "Invalid allocation size")
    seconds = _amount(continuous_allocation_seconds)
    union = _stage_union(stages)
    continuous, nonoverlap = _hours(seconds, world_size), _hours(union, world_size)
    inner = _round(_amount(inner_ledger_sum_gpu_h))
    debit = max(continuous, nonoverlap, inner)
    # Legacy Option A callers supplied only the archived Run-1 debit.
    if amendment_id is None and _amount(archived_prior_debit_gpu_h) == ARCHIVED_RUN1_DEBIT_GPU_H:
        amendment_id = AMENDED_OPTION_A_AMENDMENT_ID
    return dict(continuous_allocation_seconds=seconds, continuous_allocation_gpu_h=continuous,
                non_overlapping_stage_plus_validation_seconds=union,
                non_overlapping_stage_plus_validation_gpu_h=nonoverlap, inner_ledger_sum_gpu_h=inner,
                reconciled_gpu_h=debit, **_balance(debit, archived_prior_debit_gpu_h,
                                                  gross_hard_cap_gpu_h, cumulative_ceiling_gpu_h,
                                                  amendment_id=amendment_id))


def _ledger(out, cell, manifest, synthetic):
    # The frozen CLI deliberately takes no --stage-caps in Gloo mode.
    return proto.RouteCC2cLedger(runner._artifact(out, cell, "gpu_hours"), cell=cell, synthetic=synthetic,
                                 stage_caps=None if synthetic else manifest["caps"][cell])


def _binding(record, manifest, cell):
    _require(record["cell"] == cell and type(record["world_size"]) is int
             and all(record[k] == manifest[k] for k in
                     ("world_size", "implementation_files_sha256", "cpu_certificate_sha256")),
             "C2c evidence differs from manifest")


def _capture_event(entry, event):
    _require(entry["stage"] == event["stage"], "Unexpected inner stage")
    _amount(event["pre_reservation_validation_seconds"])
    if event["status"] != "reserved":
        _amount(event["wall_seconds"])
    entry.update(inner_status=event["status"], gpu_hours_exact=str(_amount(event["gpu_hours_exact"])),
                 pre_reservation_validation_seconds=event["pre_reservation_validation_seconds"])
    if "wall_seconds" in event:
        entry["wall_seconds"] = event["wall_seconds"]


def _check_zeros(record):
    for key in ("canary_audit_integrity_errors", "overflow_skips"):
        _require(type(record.get(key)) is int and record[key] == 0, f"Expected explicit integer zero for {key}")
    _require(record.get("repricing_passed") is True, "C2c repricing failed")


def _nvml_inventory(timeout):
    """Bound driver initialization, enumeration and shutdown before any worker starts."""
    result = SimpleQueue()

    def probe():
        try:
            with canary._NVML() as nvml:
                cards = {card["index"]: (card["uuid"], card.get("name", "")) for card in nvml.inventory()}
            result.put(cards)
        except BaseException as exc:
            result.put(exc)

    thread = Thread(target=probe, name="c2c-nvml-inventory", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise _Stop("nvml_inventory_timeout")
    cards = result.get_nowait()
    if isinstance(cards, BaseException):
        raise cards
    return cards


def _worker_environment(manifest, synthetic, *, probe_timeout_seconds=5.0):
    """Restrict workers to leased UUIDs in manifest order.

    Two-GPU scheduleurm launches must pass --reserve-node alongside
    --env CUDA_VISIBLE_DEVICES=0,1 (physical NVML indices) or both full GPU
    UUIDs. Versions that reserve this environment key must supply the same
    mask themselves. Never widen an empty or single-card scheduler mask.
    """
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for name in ("TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT",
                 "TORCHELASTIC_MAX_RESTARTS", "ROLE_RANK", "GROUP_RANK", "LOCAL_WORLD_SIZE",
                 "RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    if synthetic:
        env.update(CUDA_VISIBLE_DEVICES="", GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        return env

    cards = _nvml_inventory(probe_timeout_seconds)
    ids = {i: uuid for i, (uuid, _) in cards.items()}
    leased = manifest["gpu_indices"]
    _require(all(i in ids for i in leased) and len(set(ids.values())) == len(ids), "Invalid NVML inventory")
    if manifest.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID:
        model = manifest["expected_gpu_model"]
        _require(all(model in (cards[i][1] or "") for i in leased), f"Option B2 requires {model} on every leased GPU")
    assigned = [ids[i] for i in leased]
    if "SCHEDULEURM_TASK_ID" in env or "SCHEDULER_TASK_ID" in env:
        _require("CUDA_VISIBLE_DEVICES" in env, "Missing scheduleurm GPU mask")
    if "CUDA_VISIBLE_DEVICES" in env:
        permitted = set()
        for token in env["CUDA_VISIBLE_DEVICES"].split(","):
            token = token.strip()
            uuid = ids.get(int(token)) if token.isascii() and token.isdecimal() else token
            _require(uuid and uuid in ids.values() and uuid not in permitted, "Invalid scheduler GPU mask")
            permitted.add(uuid)
        _require(permitted.issuperset(assigned), "Leased cards outside scheduler visibility")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(assigned)
    return env


def verify_dual_canary_receipts_for_training(out_dir, *, manifest, gross_elapsed_seconds, synthetic=False,
                                             remaining_stages=None, shutdown_margin_seconds=0,
                                             kill_timeout_seconds=0, manifest_sha256=None, lease_id=None):
    """Reprice the unsettled suffix against both arms and the live allocation."""
    out = _path(out_dir)
    remaining = AUTHORIZED_STAGE_SEQUENCE[2:] if remaining_stages is None else tuple(remaining_stages)
    index = len(AUTHORIZED_STAGE_SEQUENCE) - len(remaining)
    _require(index >= 2 and remaining and remaining == AUTHORIZED_STAGE_SEQUENCE[index:],
             "Invalid remaining training and audit stages")
    profiles, projected, inner = [], Decimal(0), Decimal(0)
    try:
        for cell in _CELLS:
            ledger = _ledger(out, cell, manifest, synthetic)
            state = _read_record(_file(ledger.path))
            _require(proto.verify_c2c_receipt(state, ledger.key_path), "Invalid C2c ledger HMAC")
            _binding(state, manifest, cell)
            expected = [s for c, s in AUTHORIZED_STAGE_SEQUENCE[:index] if c == cell]
            _require([e["stage"] for e in state["events"]] == expected
                     and all(e["status"] == "completed" for e in state["events"]),
                     "Unsettled or out-of-order ledger before dispatch")
            event = state["events"][0]
            meta = event["metadata"]
            path = _file(runner._artifact(out, cell, "canary_receipt"))
            receipt = _read_record(path, meta["receipt_sha256"])
            _require(proto.verify_c2c_receipt(receipt, ledger.key_path), "Invalid C2c canary HMAC")
            _binding(receipt, manifest, cell)
            # The production receipt binds the job through the independently pinned
            # manifest and live lease. Gloo workers use the frozen CLI's default caps.
            if not synthetic:
                _require(lease_id and receipt["lease_id"] == lease_id and manifest_sha256
                         and receipt["launch_manifest_sha256"] == manifest_sha256,
                         "Canary belongs to another allocation")
            row = manifest["caps"][cell]
            caps = ledger.stage_caps if synthetic and manifest_sha256 else proto._stage_caps(row, synthetic)
            _require({k: _amount(v) for k, v in state["caps_exact"].items()} == caps
                     and (synthetic and "stage_caps" not in receipt or
                          receipt["stage_caps"] == {k: float(v) for k, v in caps.items()})
                     and all("job_id" not in r or r["job_id"] == manifest["job_id"] for r in (state, receipt)),
                     "Canary job or caps differ from launch")
            _require(event["stage"] == receipt["stage"] == "canary" and event["status"] == "completed"
                     and state["synthetic"] is receipt["synthetic"] is synthetic
                     and state["ledger_id"] == receipt["ledger_id"]
                     and isinstance(receipt["hardware_profile"], dict)
                     and state["hardware_profile"] == receipt["hardware_profile"],
                     "Unsettled or mismatched canary")
            profiles.append(proto._hardware_profile(receipt["hardware_profile"], manifest["world_size"], synthetic))
            _check_zeros(meta)
            _check_zeros(receipt)
            settled = _amount(state["total_spent_exact"])
            inner += settled
            outstanding = Decimal(0)
            for stage in ("train", "train_audit"):
                key = stage + "_proj_gpu_h"
                cost = _amount(receipt[key], positive=not synthetic)
                _require(cost == _amount(meta[key]) and cost <= _amount(manifest["caps"][cell][stage]),
                         "Canary projection exceeds stage cap or differs from ledger")
                if (cell, stage) in remaining:
                    outstanding += cost
            _require(settled + outstanding <= _arm_limit(row), f"{cell} arm exceeds remaining allocation")
            projected += outstanding
        _require(profiles[0] == profiles[1] and (synthetic or all(
            profiles[0][k] == manifest[k] for k in ("gpu_indices", "host"))), "Unmatched canary hardware")
        spent = max(_hours(_amount(gross_elapsed_seconds), manifest["world_size"]), _round(inner))
        gross = _amount(manifest["gross_hard_cap_gpu_h"])
        _require(spent + projected <= gross,
                 "Combined canary projection exceeds remaining gross allocation")
        # Each projection already includes its settlement margin. Reserve shutdown once.
        seconds_per_hour = Decimal(3600) / manifest["world_size"]
        usable = gross * seconds_per_hour - _amount(shutdown_margin_seconds) - _amount(kill_timeout_seconds)
        _require((spent + projected) * seconds_per_hour <= usable,
                 "Combined canary projection exceeds usable watchdog allowance")
    except (IndexError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete C2c canary evidence") from exc
    return dict(projected_gpu_h=str(projected), gross_spent_so_far_gpu_h=str(spent))


_SCHEDULEURM = Path("~/.claude/skills/scheduler/scheduler.py").expanduser()
_SLURM_TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
                   "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def _scheduler_output(args, timeout_seconds=10):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SQUEUE_", "SACCT_"))}
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout_seconds, env=env)
    _require(result.returncode == 0 and result.stderr == "", "Scheduler error")
    return result.stdout


def _scheduleurm(script, *args, timeout_seconds=10):
    # 'show' may append archive hints after the JSON object.
    text = _scheduler_output(["python3", str(script), *args], timeout_seconds).lstrip()
    record, end = json.JSONDecoder(object_pairs_hook=_unique_object, parse_float=Decimal).raw_decode(text)
    _require(isinstance(record, dict) and record.get("ok", True) is True and not record.get("error")
             and all(not line.strip() or line.startswith("#") for line in text[end:].splitlines()),
             "Ambiguous scheduler response")
    return record


def _terminal_task(task, job_id):
    terminal = {"done", "failed", "cancelled", "canceled", "timeout", "expired"}
    return (task.get("id") == job_id and task.get("status") in terminal
            and task.get("running", False) is False and not task.get("active_claim")
            and not task.get("active_claims") and not task.get("error") and task.get("ok", True) is True)


def _scheduler_wall_seconds(scheduler_kind, job_id, scheduler_path):
    """Require one unambiguous, positive allocation duration after release."""
    if scheduler_kind == "slurm":
        output = _scheduler_output(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "ElapsedRaw"])
        return _amount(output.strip(), positive=True)
    _require(scheduler_kind == "scheduleurm", "Unknown scheduler")
    task = _scheduleurm(Path(scheduler_path or _SCHEDULEURM).expanduser(), "show", job_id)
    _require(_terminal_task(task, job_id), "Expected terminal scheduler task")
    return _amount(_amount(task.get("finished_at")) - _amount(task.get("started_at")), positive=True)


def _slurm_active(job_id, timeout_seconds):
    if _scheduler_output(["squeue", "-h", "-j", job_id, "--all", "--states=all"], timeout_seconds) != "":
        return True
    if shutil.which("sacct") is None:
        return False
    output = _scheduler_output(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "State"], timeout_seconds)
    return any(line.split()[0] not in _SLURM_TERMINAL for line in output.splitlines() if line.strip())


def _has_reservation(state, job_id, nodes, markers):
    reservations = state.get("node_reservations", [])
    _require(isinstance(reservations, list), "Invalid node reservations")
    for entry in reservations:
        reserved = entry.get("nodes", [])
        _require(isinstance(reserved, list), "Invalid reserved nodes")
        files = {entry.get("until_file"), entry.get("reserve_until_file")} - {None, ""}
        if (nodes.intersection(reserved) or entry.get("node") in nodes or files.intersection(markers)
                or job_id in (entry.get("owner_task_id"), entry.get("task_id"), entry.get("job_id"), entry.get("id"))):
            # A marker alone does not retire a reservation still listed as active.
            released = entry.get("released", entry.get("status") == "released")
            if (released is not True or entry.get("status", "released") != "released"
                    or entry.get("active", False) is not False or not files
                    or any(not Path(p).is_absolute() or _file(p).stat().st_size == 0 for p in files)):
                return True
    return False


def make_allocation_active_checker(scheduler_kind="slurm", *, scheduler_path=None, state_path=None,
                                   reserve_until_file=None, timeout_seconds=10):
    """Retain ownership on conflicting, incomplete or unavailable scheduler evidence."""
    _require(scheduler_kind in ("slurm", "scheduleurm"), "Unknown scheduler")
    script = Path(scheduler_path or _SCHEDULEURM).expanduser()

    def query(*args):
        return _scheduleurm(script, *args, timeout_seconds=timeout_seconds)

    def active(job_id):
        try:
            if scheduler_kind == "slurm":
                return _slurm_active(job_id, timeout_seconds)
            task = query("show", job_id)
            if not _terminal_task(task, job_id):
                return True
            status = query("status", "--json", "--readonly")
            _require(isinstance(status["tasks"], list), "Invalid scheduler status")
            live = [row for row in status["tasks"] if row["id"] == job_id]
            if live and (len(live) != 1 or not _terminal_task(live[0], job_id)):
                return True
            rows = [task, *live]
            nodes = {row.get(k) for row in rows for k in ("node", "last_node")} - {None, ""}
            markers = {row["reserve_until_file"] for row in rows if row.get("reserve_until_file") is not None}
            if reserve_until_file is not None:
                markers.add(str(reserve_until_file))
            for marker in markers:
                if not Path(marker).is_absolute() or _file(marker).stat().st_size == 0:
                    return True
            if _has_reservation(status, job_id, nodes, markers):
                return True
            # Installed Scheduleurm keeps queue.json outside the script directory
            # and its readonly status can omit the reservation table entirely.
            inspected = "node_reservations" in status
            if state_path is not None:
                queues = [Path(state_path).expanduser()]
            else:
                queues = []
                configured = os.environ.get("SCHEDULER_STATE_FILE")
                if configured:
                    queues.append(Path(configured).expanduser())
                if script.name == "scheduler.py" or script.resolve() == _SCHEDULEURM.resolve():
                    queues.append(Path.home() / ".claude" / "scheduler" / "queue.json")
                queues.append(script.parent / "queue.json")
            for queue in dict.fromkeys(queues):
                if state_path is None:
                    try:
                        queue.lstat()
                    except FileNotFoundError:
                        continue
                state = _read_record(queue)
                _require("node_reservations" in state or isinstance(state.get("tasks"), (list, dict)),
                         "Invalid scheduler queue")
                if _has_reservation(state, job_id, nodes, markers):
                    return True
                inspected = True
            if not inspected:
                return True
            for node in nodes:
                snapshot = query("claims", "--node", node, "--json")[node]
                if snapshot["ok"] is not True or not isinstance(snapshot["claims"], list):
                    return True
                if (snapshot.get("enabled") is False or snapshot.get("disabled") is True) and not live:
                    return True
                if any(not isinstance(claim["task_id"], str) or not claim["task_id"]
                       or claim["task_id"] == job_id for claim in snapshot["claims"]):
                    return True
            return False
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            return True

    return active


def release_c2c_lease(lease_path, lease_id, *, scheduler_kind="slurm", is_pid_alive=None,
                      is_allocation_active=None, scheduler_path=None, state_path=None, reserve_until_file=None,
                      resume_reconciliation=False):
    """Post-allocation only. Retain the frozen supervisor's host and strict False checks."""
    if is_allocation_active is None:
        is_allocation_active = make_allocation_active_checker(
            scheduler_kind, scheduler_path=scheduler_path, state_path=state_path, reserve_until_file=reserve_until_file)
    supervisor = proto.JobLifetimeReservationSupervisor(
        lease_path, is_pid_alive=is_pid_alive, is_allocation_active=is_allocation_active)
    if resume_reconciliation:
        # sacct may lag release. Reconfirm termination before retrying the debit,
        # without reactivating or modifying a previously retired allocation.
        lease = supervisor.recover_after_restart()
        if lease and lease["lease_id"] == lease_id and lease["status"] == "released":
            _require(supervisor.is_pid_alive is not proto._posix_alive or lease["host"] == socket.gethostname(),
                     "Cannot verify worker termination from a different host")
            _require(all(supervisor.is_pid_alive(pid) is False for pid in (lease["owner_pid"], *lease["worker_pids"]))
                     and is_allocation_active(lease["job_id"]) is False, "Cannot reconfirm allocation termination")
            return lease
    return supervisor.release_if_terminated(lease_id)


def _foreign_processes(gpu_indices, allowed_pids):
    foreign = set()
    with canary._NVML() as nvml:
        for suffix, row in (("_v3", canary._ProcessInfoV2), ("_v2", canary._ProcessInfoV2),
                            ("", canary._ProcessInfoV1)):
            query = "nvmlDeviceGetComputeRunningProcesses" + suffix
            if hasattr(nvml.library, query):
                break
        else:
            raise RuntimeError("Missing NVML process query")
        for index in gpu_indices:
            processes = (row * 64)()
            count = ctypes.c_uint(len(processes))
            # NVML errors including insufficient buffer space abort the stage.
            nvml.call(query, nvml.handle(index), ctypes.byref(count), processes)
            _require(count.value <= len(processes), "Truncated NVML process list")
            foreign.update(p.pid for p in processes[:count.value] if p.pid not in allowed_pids)
    return sorted(foreign)


def _allowed_pids(workers):
    pids = {worker.pid for worker in workers}
    for worker in workers:
        for children in Path(f"/proc/{worker.pid}/task").glob("*/children"):
            try:
                for pid in children.read_text().split():
                    # A reaped or reparented child has already lost its allowance.
                    state, parent = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[:2]
                    if state not in ("Z", "X") and int(parent) == worker.pid:
                        pids.add(int(pid))
            except (ProcessLookupError, FileNotFoundError):
                continue
    return pids


def _stage_argv(manifest, path, cell, stage, synthetic):
    args = [stage.replace("_", "-"), "--cell", cell, "--out-dir", manifest["out_dir"],
            "--datasets-dir", manifest["datasets_dir"], "--registry-dir", manifest["registry_dir"]]
    if synthetic:
        return args + ["--synthetic"]
    return args + ["--launch-manifest", str(path), "--model", manifest["model"],
                   "--parent-ledger", manifest["parent_ledger"], "--source-adapter", manifest["source_adapters"][cell]]


def _open_master_store(used_ports):
    """Rank zero owns the listener continuously. env:// reuses this process's TCPStore."""
    from torch.distributed import TCPStore

    while True:
        store = TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, multi_tenant=True,
                         use_libuv=os.environ.get("USE_LIBUV", "1") == "1")
        if store.port not in used_ports:
            return store


def _worker(rank, parent_pid):
    if sys.platform.startswith("linux"):
        # PR_SET_PDEATHSIG is not retroactive if the launcher died during exec.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot arm worker parent-death signal")
        _require(os.getppid() == parent_pid, "C2c launcher exited during worker startup")
    # Reserve a private protocol pipe even when native Gloo/CUDA writes directly to fd 1.
    with os.fdopen(os.dup(1), "w", buffering=1) as replies:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
        ready = json.loads(sys.stdin.readline())
        _require(ready["command"] == "LEASE_READY", "Missing lease")
        path = _file(ready["manifest_path"])
        digest, synthetic = ready["manifest_sha256"], ready["synthetic"]
        manifest = _read_record(path, digest)
        supervisor = proto.JobLifetimeReservationSupervisor(manifest["lease_path"])
        size = manifest["world_size"]
        os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(size), MASTER_ADDR="127.0.0.1")
        for line in sys.stdin:
            command = json.loads(line)
            if command["command"] == "STOP":
                return 0
            start = time.perf_counter()
            rc, error, store = 1, None, None
            try:
                _require(command["command"] == "RUN_STAGE", "Unknown worker command")
                cell, stage = command["cell"], command["stage"]
                heartbeat = _path(command["heartbeat_dir"]) / f"rank_{rank}.hb"
                os.environ["C2C_HEARTBEAT_PATH"] = str(heartbeat)
                # Only the execution thread (or explicit progress callbacks) may advance this file.
                heartbeat.touch(exist_ok=False)
                lease = supervisor.recover_after_restart()
                _require(lease and lease["lease_id"] == ready["lease_id"] and lease["status"] == "active"
                         and not lease["worker_failed"] and lease["worker_pids"][rank] == os.getpid()
                         and lease["owner_pid"] == os.getppid() and len(lease["worker_pids"]) == size
                         and all(lease[k] == manifest[k] for k in ("host", "job_id", "gpu_indices")),
                         "Worker lost its allocation")
                _read_record(_file(path), digest)
                if not synthetic:
                    _require(runner._manifest(path, cell, stage)[1] == digest, "Launch pin changed")
                if rank == 0:
                    store = _open_master_store(command["used_ports"])
                    print(json.dumps(dict(command="STORE_BOUND", port=store.port)), file=replies)
                endpoint = json.loads(sys.stdin.readline())
                _require(endpoint["command"] == "STORE_READY" and (rank != 0 or endpoint["port"] == store.port),
                         "Invalid C2c rendezvous endpoint")
                os.environ["MASTER_PORT"] = str(endpoint["port"])
                try:
                    rc = runner.main(_stage_argv(manifest, path, cell, stage, synthetic))
                finally:
                    store = None
                    gc.collect()
                    torch = sys.modules.get("torch")
                    if torch is not None and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                heartbeat.touch()
            except BaseException as exc:
                rc, error = 1, f"{type(exc).__name__}: {exc}"[:1024]
            print(json.dumps(dict(command="STAGE_RESULT", rank=rank, returncode=rc, error=error,
                                  elapsed_seconds=time.perf_counter() - start)), file=replies)
    return 1


def _send(worker, **command):
    worker.stdin.write((json.dumps(command) + "\n").encode())
    worker.stdin.flush()


def _signal_group(worker, sig):
    try:
        os.killpg(worker.pid, sig)
    except OSError:
        if worker.poll() is None:
            try:
                if sig == signal.SIGTERM:
                    worker.terminate()
                else:
                    worker.kill()
            except ProcessLookupError:
                pass


def _group_alive(worker):
    if worker.poll() is None:
        return True
    try:
        os.killpg(worker.pid, 0)
        return True
    except ProcessLookupError:
        return False


def cancel_all_workers(workers, *, kill_timeout_seconds=5.0, reap_timeout_seconds=5.0, signal_deadline=None):
    """Signal every isolated rank group before waiting on any one rank."""
    start = time.perf_counter()
    for worker in workers:
        _signal_group(worker, signal.SIGTERM)
    deadline = start + kill_timeout_seconds
    while any(_group_alive(w) for w in workers):
        if signal_deadline is not None:
            deadline = min(deadline, signal_deadline())
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        time.sleep(min(.01, remaining))
    forced = []
    for worker in workers:
        if _group_alive(worker):
            forced.append(worker.pid)
            _signal_group(worker, signal.SIGKILL)
    unreaped = []
    deadline = time.perf_counter() + reap_timeout_seconds
    for worker in workers:
        while worker.poll() is None:
            if signal_deadline is not None:
                deadline = min(deadline, signal_deadline() + .1)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                unreaped.append(worker.pid)
                break
            try:
                worker.wait(timeout=min(.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    return dict(kill_elapsed_seconds=time.perf_counter() - start, forced_sigkill_pids=forced,
                unreaped_pids=unreaped)


class _Stop(Exception):
    def __init__(self, trigger, status="aborted_by_watchdog"):
        super().__init__(trigger)
        self.trigger, self.status = trigger, status


class _ProbeMonitor:
    """Serialize NVML calls on one daemon per stage. Never join a stuck driver."""

    def __init__(self, campaign):
        self.campaign = campaign
        self.requests, self.samples = SimpleQueue(), SimpleQueue()
        self.deadline = None
        self.next_probe = 0.

    def __enter__(self):
        if self.campaign.probe is not None:
            Thread(target=self.run, name="c2c-nvml", daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.requests.put(False)

    def run(self):
        campaign = self.campaign
        while self.requests.get():
            try:
                foreign = list(campaign.probe(campaign.manifest["gpu_indices"], _allowed_pids(campaign.workers)))
                self.samples.put((time.perf_counter(), foreign, None))
            except Exception as exc:
                self.samples.put((time.perf_counter(), [], str(exc)))

    def check(self, now, finished):
        if self.campaign.probe is None:
            return
        if self.deadline is not None:
            try:
                end, foreign, error = self.samples.get_nowait()
            except Empty:
                if now >= self.deadline:
                    raise _Stop("foreign_process_probe_timeout")
                return
            if end > self.deadline:
                raise _Stop("foreign_process_probe_timeout")
            if error is not None:
                self.campaign.active["probe_error"] = error
                raise _Stop("foreign_process_probe_error")
            if foreign:
                self.campaign.active["foreign_pids"] = foreign
                raise _Stop("foreign_process")
            self.deadline = None
        if not finished and now >= self.next_probe:
            self.deadline = now + self.campaign.probe_timeout
            self.next_probe = now + self.campaign.poll
            self.requests.put(True)


def _stage_outputs(out, cell, stage):
    receipt = runner._artifact(out, cell, stage + "_receipt")
    if stage == "train":
        return receipt, runner._checkpoint(out, cell)
    extra = "canary_report" if stage == "canary" else "train_audit_predictions"
    return receipt, runner._artifact(out, cell, extra)


class _Campaign:
    """Own the single-use outer state and the same process groups through settlement."""

    def __init__(self, start, utc, synthetic, probe):
        self.start = start
        self.entry_epoch = self.allocation_start = _epoch()
        self.synthetic = synthetic
        self.probe = probe if probe is not None or synthetic else _foreign_processes
        self.workers, self.ports = [], set()
        self.totals = {}
        self.b2_marker_path = self.expected_job_id = self.amendment = None
        self.interrupt = self.lease = self.active = None
        self.signal_deadline = math.inf
        self.failure_status = "preflight_failed"
        self.failed_pids = set()
        self.kill_timeout, self.signal_kill_timeout, self.reap_timeout = 5., .75, 5.
        self.body = dict(protocol=proto.ROUTE_C_C2C_PROTOCOL, synthetic=synthetic, owner_pid=os.getpid(),
                         alloc_start_mono=start, alloc_start_utc=utc, alloc_start_epoch=str(self.entry_epoch),
                         allocation_start_epoch=str(self.allocation_start), status="running", sealed=False,
                         stages=[], worker_pids=[], lease_id=None,
                         world_size=2, carry_in_gpu_h=str(RATIFIED_CARRY_IN_GPU_H),
                         archived_prior_debit_gpu_h="0", effective_carry_in_gpu_h=str(RATIFIED_CARRY_IN_GPU_H),
                         gross_hard_cap_gpu_h=str(AUTHORIZED_GROSS_HARD_CAP_GPU_H),
                         cumulative_ceiling_gpu_h=str(AUTHORIZED_CUMULATIVE_CEILING_GPU_H),
                         **proto.C2C_PROVENANCE)

    def elapsed(self):
        return _amount(time.perf_counter()) - _amount(self.start)

    def allocation_elapsed(self):
        return max(self.elapsed(), _epoch() - self.allocation_start)

    def on_signal(self, sig, frame):
        # Do not raise during fork/registration, reaping, or atomic publication.
        self.interrupt = signal.Signals(sig).name
        if sig == signal.SIGTERM:
            self.signal_deadline = min(self.signal_deadline, time.perf_counter() + self.signal_kill_timeout)

    def check_time(self):
        if self.interrupt:
            raise _Stop(self.interrupt, "interrupted")
        now = self.elapsed()
        if self.allocation_elapsed() >= self.gross_deadline:
            raise _Stop("gross_cap_exceeded", "gross_cap_exceeded")
        if self.active and now >= self.stage_deadline:
            raise _Stop("stage_cap_exceeded")
        return now

    def enter(self, manifest_path, out_dir):
        # Only legacy Python callers without an independent destination need a header here.
        if out_dir is None:
            out_dir = _resolved(_read_record(Path(manifest_path).expanduser())["out_dir"])
        self.out = _path(out_dir)
        if self.body.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID:
            _require(not any((p / OUTER_RECEIPT).is_file() for p in self.out.parents),
                     "Option B2 destination inside a historical archive")
        self.out.mkdir(parents=True, exist_ok=True)
        self.key = self.out / OUTER_KEY
        _unused(self.out / OUTER_RECEIPT)
        _unused(self.out / _RUNNING)
        _unused(self.key)
        _create_receipt_key(self.key)
        _publish_once(self.out / _RUNNING, proto.sign_c2c_receipt(self.body, self.key))

    def set_allocation_start(self, allocation_start_epoch):
        if allocation_start_epoch is not None:
            start = _amount(allocation_start_epoch)
            _require(start <= self.entry_epoch, "Allocation start is in the future")
            self.allocation_start = start
            self.body["allocation_start_epoch"] = str(start)

    def read_header(self, manifest_path, pin_path, allocation_start_epoch, prior, gross, header=None):
        self.path = Path(manifest_path).expanduser().absolute()
        # Retain metering fields even if the independent pin check later fails.
        try:
            if header is None:
                header = _read_record(_file(self.path))
            if self.amendment == "option_b2":
                canonical = _option_b2_header_marker(header)
                if canonical is not None and canonical != self.b2_marker_path:
                    # Spend the canonical attempt even if the caller also mistyped the destination.
                    if not canonical.exists():
                        self.consume_option_b2_early(self.path, pin_path, canonical, self.out)
                        self.record_option_b2_marker()
                    raise ValueError("Missing or mismatched preflight Option B2 consumption marker")
            if self.b2_marker_path is None and (
                    header.get("amendment_id") == AMENDED_OPTION_A_AMENDMENT_ID
                    or header.get("archived_prior_debit_gpu_h") == str(ARCHIVED_RUN1_DEBIT_GPU_H)):
                self.set_option_a_limits()
            self.read_identity(header)
            if self.amendment == "option_b2" and not self.synthetic:
                _require(allocation_start_epoch is not None, "Option B2 requires --allocation-start-epoch")
            self.bind_manifest(pin_path)
            _require(self.manifest == header, "C2c manifest changed during preflight")
            _require(self.manifest["out_dir"] == str(self.out), "Allocation destination changed")
        finally:
            # Preserve pre-entry metering and independent limits even for an unreadable manifest.
            if not self.body.get("amendment_id") and (
                    prior is not None and _amount(prior) == ARCHIVED_RUN1_DEBIT_GPU_H
                    or gross is not None and _amount(gross) == AMENDED_OPTION_A_GROSS_HARD_CAP_GPU_H):
                self.set_option_a_limits()
            self.set_allocation_start(allocation_start_epoch)
        _require((prior is None or _amount(prior) == _amount(header.get("archived_prior_debit_gpu_h", 0)))
                 and (gross is None or _amount(gross) == _amount(header["gross_hard_cap_gpu_h"]))
                 and self.body["archived_prior_debit_gpu_h"] == header.get("archived_prior_debit_gpu_h", "0"),
                 "C2c allocation differs from declared limits")

    def read_identity(self, header):
        if self.amendment == "option_b2" or self.b2_marker_path is not None:
            # Only the pinned B2 manifest may supply a job ID or override allocation limits.
            return
        job_id, size = header.get("job_id"), header.get("world_size")
        if self.expected_job_id is None and isinstance(job_id, str) and job_id.strip():
            self.body["job_id"] = job_id
        if type(size) is int and size in proto.C2C_WORLD_SIZES:
            self.body["world_size"] = size
        for field in ("gross_hard_cap_gpu_h", "cumulative_ceiling_gpu_h"):
            if field in header:
                self.body[field] = str(min(_amount(self.body[field]), _amount(header[field], positive=True)))

    def set_option_a_limits(self):
        self.body.update(amendment_id=AMENDED_OPTION_A_AMENDMENT_ID,
                         archived_prior_debit_gpu_h=str(ARCHIVED_RUN1_DEBIT_GPU_H),
                         effective_carry_in_gpu_h=str(AMENDED_OPTION_A_EFFECTIVE_CARRY_IN_GPU_H),
                         gross_hard_cap_gpu_h=str(AMENDED_OPTION_A_GROSS_HARD_CAP_GPU_H),
                         combined_gross_hard_cap_gpu_h=str(AUTHORIZED_GROSS_HARD_CAP_GPU_H))

    def set_option_b2_limits(self, *, expected_job_id=None):
        self.expected_job_id = _trusted_scheduler_job_id(expected_job_id)
        _require(self.synthetic or self.expected_job_id is not None, "Option B2 requires a trusted scheduler job ID")
        self.body.update(amendment_id=AMENDED_OPTION_B2_AMENDMENT_ID, job_id=self.expected_job_id,
                         archived_prior_debit_gpu_h=str(AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H),
                         effective_carry_in_gpu_h=str(AMENDED_OPTION_B2_EFFECTIVE_CARRY_IN_GPU_H),
                         gross_hard_cap_gpu_h=str(AMENDED_OPTION_B2_GROSS_HARD_CAP_GPU_H),
                         combined_gross_hard_cap_gpu_h=str(AMENDED_OPTION_B2_COMBINED_GROSS_CAP_GPU_H),
                         cumulative_ceiling_gpu_h=str(AMENDED_OPTION_B2_CUMULATIVE_CEILING_GPU_H))

    def consume_option_b2_early(self, manifest_path, pin_path, consumption_marker_path, out_dir):
        marker = _path(consumption_marker_path)
        manifest = Path(manifest_path).expanduser().absolute()
        pin = Path(pin_path).expanduser().absolute()
        # Do not open or require a usable destination until the attempt is spent.
        out = None if out_dir is None else os.path.abspath(os.path.expanduser(out_dir))
        # Before reading the manifest, a sealed outer receipt identifies an archive.
        _require(marker not in (manifest, pin, runner._LAUNCH_PIN)
                 and (out is None or not marker.is_relative_to(out))
                 and not any((parent / OUTER_RECEIPT).is_file() for parent in marker.parents),
                 "Expected an independent Option B2 marker outside campaign outputs")
        marker.parent.mkdir(parents=True, exist_ok=True)
        fields = {k: self.body[k] for k in ("protocol", "amendment_id", "job_id", "owner_pid", "alloc_start_utc",
                                             "alloc_start_epoch", "archived_prior_debit_gpu_h", "gross_hard_cap_gpu_h",
                                             "combined_gross_hard_cap_gpu_h", "cumulative_ceiling_gpu_h")}
        _publish_once(marker, dict(fields, out_dir=out, manifest_path=str(manifest), pin_path=str(pin)))
        self.b2_marker_path = marker

    def record_option_b2_marker(self):
        marker = self.b2_marker_path
        self.body.update(consumption_marker_path=str(marker),
                         consumption_marker_sha256=sha256(marker.read_bytes()).hexdigest())
        self.persist()

    def persist(self):
        proto.training.write_json(self.out / _RUNNING, proto.sign_c2c_receipt(self.body, self.key))

    def bind_manifest(self, pin_path):
        m, digest = _pinned_manifest(self.path, pin_path, self.synthetic)
        amendment = m.get("amendment_id")
        _require(self.amendment is None or _AMENDMENTS[self.amendment] == amendment,
                 "C2c amendment differs from launch declaration")
        _require(self.expected_job_id is None or self.expected_job_id == m["job_id"],
                 "C2c job differs from scheduler job ID")
        if amendment == AMENDED_OPTION_B2_AMENDMENT_ID:
            _require(self.b2_marker_path == Path(m["consumption_marker_path"]),
                     "Missing or mismatched preflight Option B2 consumption marker")
            _authenticate_b2_archives(m, self.synthetic)
            self.body["archived_prior_attempts"] = m["archived_prior_attempts"]
        self.manifest = m
        self.body.update({k: m[k] for k in ("campaign_id", "job_id", "host", "gpu_indices", "world_size",
                                            "caps", "lease_path", "registry_dir", "cpu_certificate_sha256",
                                            "implementation_files_sha256", "gross_hard_cap_gpu_h",
                                            "cumulative_ceiling_gpu_h")})
        self.body.update(manifest_sha256=digest, launch_authorized=m["gpu_execution_authorized"])
        if amendment == AMENDED_OPTION_A_AMENDMENT_ID:
            # Any authenticated attempt spends Option A, including a failed allocation preflight.
            self.body["archived_prior_attempt"] = m["archived_prior_attempt"]
            _consume_amendment(m, digest, self.synthetic)

    def preflight(self, poll_interval, kill_timeout, margin, grace, skew, heartbeat, stall,
                  probe_timeout, signal_kill_timeout, reap_timeout):
        m, digest = self.manifest, self.body["manifest_sha256"]
        if m.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID:
            _require(m["timing_reserves"] == dict(shutdown_margin_seconds=margin, kill_timeout_seconds=kill_timeout),
                     "C2c Option B2 timing reserves differ from manifest")
        _check_launch_paths(m, self.synthetic)
        if not self.synthetic:
            for name in _SCHEDULER_JOB_VARS:
                if name in os.environ:
                    _require(os.environ[name] == m["job_id"], f"{name} differs from manifest job_id")
            _require(runner._manifest(self.path, "H", "canary")[1] == digest, "Missing independent runner pin")
        timeouts = [value for value in (heartbeat, stall) if value is not None]
        for value in (poll_interval, kill_timeout, margin, grace, skew, probe_timeout,
                      signal_kill_timeout, reap_timeout, *timeouts):
            _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid C2c timeout")
        _require(min(poll_interval, kill_timeout, probe_timeout) > 0, "Positive polling, kill and probe timeouts required")
        self.poll, self.kill_timeout, self.grace, self.skew = poll_interval, kill_timeout, grace, skew
        self.probe_timeout, self.signal_kill_timeout, self.reap_timeout = probe_timeout, signal_kill_timeout, reap_timeout
        self.heartbeat_timeout = min(timeouts, default=None)
        self.seconds_per_hour = Decimal(3600) / m["world_size"]
        gross = _amount(m["gross_hard_cap_gpu_h"]) * self.seconds_per_hour
        self.gross_deadline = gross - _amount(margin) - _amount(kill_timeout)
        self.body.update(gross_cap_seconds=str(gross), shutdown_margin_seconds=margin, kill_timeout_seconds=kill_timeout,
                         gross_deadline_seconds=str(self.gross_deadline))
        self.check_time()
        if not self.synthetic:
            for cell in _CELLS:
                _, source = runner.c2._source_event(cell, Path(m["parent_ledger"]), False)
                proto.validate_c2c_source(cell, **source)
                adapter = Path(m["source_adapters"][cell])
                directory = adapter if adapter.is_dir() else adapter.parent
                sidecar = _read_record(_file(directory / "xpsr96_adapter.json"))
                _require(sidecar.get("adapter_sha256") == source["source_adapter_sha256"],
                         f"{cell} adapter differs from parent ledger")
        _, certificate = runner._certificate(Path(m["datasets_dir"]), self.synthetic)
        _require(certificate == m["cpu_certificate_sha256"], "C2c CPU certificate changed")
        self.registry = proto.RouteCC2cCampaignRegistry(m["registry_dir"], cpu_certificate_sha256=certificate)
        _require(self.registry.read() is None, "Existing C2c campaign registry")
        for cell in _CELLS:
            _unused(_ledger(self.out, cell, m, self.synthetic).path)
            for stage in _STAGES:
                for path in _stage_outputs(self.out, cell, stage):
                    _unused(_path(path))
        marker = _campaign_marker(m)
        marker.parent.mkdir(parents=True, exist_ok=True)
        _publish_once(marker, dict(manifest_sha256=digest, campaign_id=m["campaign_id"], out_dir=str(self.out)))
        self.persist()

    def acquire(self):
        m = self.manifest
        self.supervisor = proto.JobLifetimeReservationSupervisor(m["lease_path"])
        self.check_time()
        # Include any allocation time already spent before launcher entry.
        remaining = float(self.gross_deadline - self.allocation_elapsed())
        env = _worker_environment(m, self.synthetic, probe_timeout_seconds=min(self.probe_timeout, max(.01, remaining)))
        for rank in range(m["world_size"]):
            self.check_time()
            worker = subprocess.Popen([sys.executable, "-m", _MODULE, "_worker", "--rank", str(rank),
                                       "--parent-pid", str(os.getpid())], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=True)
            self.workers.append(worker)
            self.body["worker_pids"].append(worker.pid)
        self.lease = self.supervisor.acquire(job_id=m["job_id"], owner_pid=os.getpid(),
                                             worker_pids=self.body["worker_pids"], host=m["host"],
                                             gpu_indices=m["gpu_indices"])
        self.body["lease_id"] = self.lease["lease_id"]
        self.persist()
        self.broadcast(command="LEASE_READY", lease_id=self.lease["lease_id"], synthetic=self.synthetic,
                       manifest_path=str(self.path), manifest_sha256=self.body["manifest_sha256"])

    def broadcast(self, **command):
        for worker in self.workers:
            try:
                _send(worker, **command)
            except BrokenPipeError as exc:
                self.failed_pids.add(worker.pid)
                raise _Stop("peer_exit") from exc

    def check_lease(self, previous):
        info = self.supervisor.path.stat()
        stamp = (info.st_ino, info.st_mtime_ns)
        if previous != stamp:
            lease = self.supervisor.recover_after_restart()
            _require(lease["lease_id"] == self.lease["lease_id"] and lease["status"] == "active"
                     and lease["job_id"] == self.manifest["job_id"],
                     "Worker allocation changed")
            if lease["worker_failed"]:
                self.failed_pids.update(f["pid"] for f in lease["worker_failures"])
                raise _Stop("worker_failed", "stage_failed")
        return stamp

    def watch(self, beats):
        """Drain progress and RPC pipes while enforcing independent rank and allocation deadlines."""
        results = self.active["rank_results"]
        buffers = [bytearray() for _ in self.workers]
        progress = [time.perf_counter()] * len(self.workers)
        stamps = [None] * len(self.workers)
        lease_stamp = exited = completed = None
        with selectors.DefaultSelector() as selector, _ProbeMonitor(self) as probe:
            for rank, worker in enumerate(self.workers):
                for stream in (worker.stdout, worker.stderr):
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ, rank)
            while True:
                self.check_time()
                lease_stamp = self.check_lease(lease_stamp)
                now = time.perf_counter()
                pending = [i for i in range(len(self.workers)) if str(i) not in results]
                probe.check(now, not pending)
                for worker in self.workers:
                    if worker.poll() is not None:
                        self.failed_pids.add(worker.pid)
                        exited = exited or now
                # A restarted select after SIGTERM must still leave time to kill and seal.
                timeout = min(.05, self.poll, float(self.stage_deadline - self.elapsed()),
                              float(self.gross_deadline - self.allocation_elapsed()))
                if probe.deadline is not None:
                    timeout = min(timeout, probe.deadline - now)
                if exited is not None:
                    if now - exited >= self.grace:
                        raise _Stop("peer_exit")
                    timeout = min(timeout, self.grace - (now - exited))
                elif not pending and probe.deadline is None:
                    self.check_time()
                    return
                if completed is not None and pending:
                    if now - completed >= self.skew:
                        self.failed_pids.update(self.workers[i].pid for i in pending)
                        raise _Stop("stalled_peer")
                    timeout = min(timeout, self.skew - (now - completed))
                if self.heartbeat_timeout is not None:
                    stalled = []
                    for rank in pending:
                        try:
                            stamp = beats[rank].stat().st_mtime_ns
                        except FileNotFoundError:
                            stamp = None
                        if stamp is not None and stamp != stamps[rank]:
                            progress[rank], stamps[rank] = now, stamp
                        remaining = self.heartbeat_timeout - (now - progress[rank])
                        if remaining <= 0:
                            stalled.append(self.workers[rank].pid)
                        timeout = min(timeout, remaining)
                    if stalled:
                        self.failed_pids.update(stalled)
                        raise _Stop("heartbeat_timeout")
                for key, _ in selector.select(max(0., timeout)):
                    rank = key.data
                    worker = self.workers[rank]
                    try:
                        chunk = os.read(key.fd, 8192)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(key.fd)
                        if key.fileobj is worker.stdout:
                            self.failed_pids.add(worker.pid)
                            exited = exited or time.perf_counter()
                        continue
                    if key.fileobj is worker.stderr:
                        progress[rank] = time.perf_counter()
                        sys.stderr.buffer.write(chunk)
                        sys.stderr.buffer.flush()
                        continue
                    buffers[rank].extend(chunk)
                    try:
                        _require(len(buffers[rank]) <= 16384, "Oversized worker reply")
                        if b"\n" not in buffers[rank]:
                            continue
                        result = json.loads(buffers[rank])
                        if result["command"] == "STORE_BOUND":
                            port = result["port"]
                            _require(rank == 0 and self.active["master_port"] is None and type(port) is int
                                     and 0 < port <= 65535 and port not in self.ports, "Invalid master port")
                            buffers[rank].clear()
                            self.ports.add(port)
                            self.active["master_port"] = port
                            self.broadcast(command="STORE_READY", port=port)
                            continue
                        _require(result["command"] == "STAGE_RESULT" and result["rank"] == rank
                                 and type(result["returncode"]) is int
                                 and (result["returncode"] != 0 or self.active["master_port"] is not None),
                                 "Invalid rank reply")
                    except (ValueError, KeyError, TypeError):
                        self.failed_pids.add(worker.pid)
                        raise
                    selector.unregister(key.fd)
                    results[str(rank)] = result
                    if result["returncode"] != 0:
                        self.failed_pids.add(worker.pid)
                        self.check_lease(lease_stamp)
                        raise _Stop("rank_failure", "stage_failed")
                    completed = completed or time.perf_counter()

    def authenticate(self, cell, stage):
        m = self.manifest
        ledger = _ledger(self.out, cell, m, self.synthetic)
        state = ledger.verify_no_overruns()
        _binding(state, m, cell)
        self.totals[cell] = _amount(state["total_spent_exact"])
        event = state["events"][-1]
        _capture_event(self.active, event)
        receipt = runner._read_receipt(self.out, cell, stage, ledger, state)
        _binding(receipt, m, cell)
        _require(receipt["synthetic"] is self.synthetic
                 and _amount(event["gpu_hours_exact"]) <= _amount(m["caps"][cell][stage])
                 and proto._clean_counters(receipt) and proto._clean_counters(event),
                 "Invalid stage integrity or charge")
        if not self.synthetic:
            _require(receipt["lease_id"] == self.lease["lease_id"]
                     and receipt["launch_manifest_sha256"] == self.body["manifest_sha256"],
                     "Stage belongs to another allocation")
        if stage == "canary":
            _check_zeros(receipt)
            _check_zeros(event["metadata"])
        else:
            _require(type(receipt["completed_updates"]) is int and receipt["completed_updates"] == 528,
                     "Missing 528-update terminal")
        if stage == "train_audit":
            screen = proto.evaluate_c2c_hidden_train_audit(receipt["scores"])
            predictions = runner._artifact(self.out, cell, "train_audit_predictions")
            _require(screen == receipt["screen"] == event["metadata"]["screen"] and screen["integrity_passed"]
                     and receipt["terminal_pair"] == self.body["terminal_pair"]
                     and runner._file_digest(_file(predictions)) == receipt["predictions_sha256"],
                     "TRAIN audit integrity failure")
            self.active["screen_passed"] = screen["passed"]

    def stage(self, cell, stage):
        self.check_time()
        m = self.manifest
        self.failure_status = "stage_failed"
        directory = self.out / "heartbeats" / f"{cell}_{stage}"
        _path(directory).mkdir(parents=True)
        for path in _stage_outputs(self.out, cell, stage):
            _unused(_path(path))
        row = m["caps"][cell]
        residual = _arm_limit(row) - self.totals.get(cell, Decimal(0))
        effective_cap = min(_amount(row[stage]), residual)
        _require(effective_cap > 0, "C2c arm budget exhausted")
        limit = effective_cap * self.seconds_per_hour
        _require(limit > _amount(self.kill_timeout), "Insufficient stage cap for cancellation")
        # check_time also requires gross time strictly beyond shutdown + cancellation.
        start = self.check_time()
        self.stage_deadline = start + limit - _amount(self.kill_timeout)
        self.active = dict(cell=cell, stage=stage, start_mono=str(start), stage_cap_seconds=str(limit),
                           effective_stage_cap_gpu_h=str(effective_cap), arm_residual_before_gpu_h=str(residual),
                           stage_deadline_seconds=str(self.stage_deadline - start),
                           lease_id=self.lease["lease_id"], worker_pids=self.body["worker_pids"],
                           master_port=None, status="running", rank_results={}, published_success=False,
                           receipt_existed_before=False)
        self.body["stages"].append(self.active)
        self.persist()
        self.check_time()
        self.broadcast(command="RUN_STAGE", cell=cell, stage=stage, used_ports=sorted(self.ports),
                       heartbeat_dir=str(directory))
        self.watch([directory / f"rank_{r}.hb" for r in range(len(self.workers))])
        self.active["end_mono"] = str(self.check_time())
        self.failure_status = "canary_preflight_failed" if stage == "canary" else "integrity_failed"
        self.authenticate(cell, stage)
        self.check_time()
        self.check_lease(None)
        self.active.update(status="completed", receipt_exists_after=True, published_success=True)
        self.active = None
        self.persist()

    def execute(self):
        self.acquire()
        m = self.manifest
        for index, (cell, stage) in enumerate(AUTHORIZED_STAGE_SEQUENCE):
            self.check_time()
            if stage == "train_audit":
                self.failure_status = "integrity_failed"
                stamps, _ = runner._terminals(self.out, m["cpu_certificate_sha256"], self.registry,
                                               synthetic=self.synthetic)
                pair = {c: stamps[c]["adapter_sha256"] for c in _CELLS}
                _require(pair == self.body.setdefault("terminal_pair", pair), "C2c terminal pair changed")
            if stage != "canary":
                self.failure_status = "canary_preflight_failed"
                key = ("dual_canary", "dual_canary_before_g", "before_h_audit", "before_g_audit")[index - 2]
                self.body[key] = verify_dual_canary_receipts_for_training(
                    self.out, manifest=m, gross_elapsed_seconds=self.allocation_elapsed(), synthetic=self.synthetic,
                    remaining_stages=AUTHORIZED_STAGE_SEQUENCE[index:], manifest_sha256=self.body.get("manifest_sha256"),
                    lease_id=self.body.get("lease_id"), shutdown_margin_seconds=self.body.get("shutdown_margin_seconds", 0),
                    kill_timeout_seconds=self.body.get("kill_timeout_seconds", 0))
            self.stage(cell, stage)
        try:
            self.check_time()
            pair = runner.evaluate_c2c_pair(out_dir=self.out, synthetic=self.synthetic,
                                            campaign_registry_dir=m["registry_dir"])
            self.check_time()
        finally:
            if self.interrupt:
                self.body["pair_evaluation_interrupted"] = True
        self.body["pair_evaluation"] = pair
        _require(pair["pair_integrity_passed"] is True, "Incomplete or corrupted paired TRAIN evidence")
        self.body["status"] = "completed"

    def quarantine(self):
        """Move only this attempt's initially absent outputs, receipt first."""
        cell, stage = self.active["cell"], self.active["stage"]
        root = self.out / _QUARANTINE / f"{cell}_{stage}"
        moved = self.active["quarantined_artifacts"] = self.body["quarantined_artifacts"] = []
        receipt, extra = _stage_outputs(self.out, cell, stage)
        for path in (receipt, extra):
            if not os.path.lexists(path):
                continue
            try:
                target = root / path.relative_to(self.out)
                _path(target.parent).mkdir(parents=True, exist_ok=True)
                if os.path.lexists(target):
                    target = target.with_name(f"{uuid4().hex}_{target.name}")
                    _unused(target)
                _path(path.parent)
                path.rename(target)
                if _path(target).is_dir():
                    # Move the checkpoint as a unit, then hash each member.
                    files = {str(p.relative_to(target)): runner._file_digest(_file(p))
                             for p in sorted(target.rglob("*")) if not p.is_dir()}
                    digest = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
                    moved.append(dict(original_path=str(path), path=str(target), sha256=digest, files=files))
                else:
                    digest = runner._file_digest(_file(target))
                    moved.append(dict(original_path=str(path), path=str(target), sha256=digest))
            except (OSError, ValueError) as exc:
                self.body.setdefault("quarantine_errors", {})[str(path)] = str(exc)
        return os.path.lexists(receipt)

    def record_failures(self, reason):
        # The runner may have persisted a more specific exception before sending its RPC.
        failures = []
        if self.lease:
            try:
                lease = self.supervisor.recover_after_restart()
                _require(lease["lease_id"] == self.lease["lease_id"], "Lease changed during shutdown")
                failures = lease["worker_failures"]
                recorded = {f["pid"] for f in failures}
                self.failed_pids.update(recorded)
                if not self.failed_pids:
                    self.failed_pids.update(self.body["worker_pids"])
                for pid in sorted(self.failed_pids - recorded):
                    lease = self.supervisor.record_worker_failure(lease["lease_id"], pid, reason)
                    failures = lease["worker_failures"]
            except Exception as exc:
                self.body["lease_failure_record_error"] = str(exc)
        self.body.update(failed_pids=sorted(self.failed_pids), worker_failures=failures)

    def shutdown(self):
        body = self.body
        if body["status"] == "completed":
            for worker in self.workers:
                try:
                    _send(worker, command="STOP")
                except OSError:
                    self.failed_pids.add(worker.pid)
                    body["status"] = "teardown_failed"
            remaining = float(self.gross_deadline - self.allocation_elapsed()) + body["shutdown_margin_seconds"]
            deadline = time.perf_counter() + min(self.kill_timeout, remaining)
            while any(_group_alive(w) for w in self.workers):
                if self.interrupt or time.perf_counter() >= deadline:
                    body["status"] = "teardown_failed"
                    break
                time.sleep(.01)
            self.failed_pids.update(w.pid for w in self.workers if w.poll() != 0)
            if self.failed_pids:
                body["status"] = "teardown_failed"
        if self.interrupt:
            body.update(status="interrupted", trigger=self.interrupt)
        if body["status"] != "completed" and self.workers:
            grace, reap = self.kill_timeout, self.reap_timeout
            if self.interrupt == "SIGTERM":
                grace, reap = min(grace, self.signal_kill_timeout), min(reap, .1)
            cancellation = cancel_all_workers(self.workers, kill_timeout_seconds=grace, reap_timeout_seconds=reap,
                                              signal_deadline=lambda: self.signal_deadline)
            body.update(cancellation)
            if self.interrupt:
                body.update(status="interrupted", trigger=self.interrupt)
            reason = body.get("trigger", body["status"])
            self.record_failures(reason)
            if self.active:
                record = self.active
                after = self.quarantine()
                watchdog = body["status"] in ("aborted_by_watchdog", "gross_cap_exceeded", "interrupted")
                record.setdefault("end_mono", str(self.elapsed()))
                record.update(status="aborted_by_watchdog" if watchdog else "failed", trigger=reason,
                              receipt_exists_after=after, no_successful_publication_for_aborted_stage=not after,
                              failed_pids=body["failed_pids"], **cancellation)
                body["no_successful_publication_for_aborted_stage"] = not after
        body["worker_returncodes"] = [worker.poll() for worker in self.workers]
        for worker in self.workers:
            for stream in (worker.stdin, worker.stdout, worker.stderr):
                try:
                    stream.close()
                except OSError:
                    pass

    def collect_ledgers(self):
        """Include failed attempts and unsettled full-cap reservations after SIGKILL."""
        for cell in _CELLS:
            attempts = [s for s in self.body["stages"] if s["cell"] == cell]
            if not attempts:
                continue
            try:
                ledger = _ledger(self.out, cell, self.manifest, self.synthetic)
                if not ledger.path.exists() and not any(s["published_success"] for s in attempts):
                    continue
                state = ledger.read()
                _binding(state, self.manifest, cell)
                self.totals[cell] = max(self.totals.get(cell, Decimal(0)), _amount(state["total_spent_exact"]))
                for entry, event in zip(attempts, state["events"]):
                    _capture_event(entry, event)
                _require(len(state["events"]) == sum(s["published_success"] for s in attempts)
                         or not attempts[-1]["published_success"], "Missing stage settlement")
            except Exception as exc:
                self.body.setdefault("ledger_errors", {})[cell] = str(exc)
                if self.body["status"] == "completed":
                    self.body["status"] = "integrity_failed"
        self.body["inner_ledger_totals"] = {cell: str(total) for cell, total in self.totals.items()}
        return sum(self.totals.values(), Decimal(0))

    def seal(self):
        body = self.body
        self.shutdown()
        total = self.collect_ledgers()
        body["inner_ledger_sum_gpu_h_exact"] = str(total)
        body["alloc_end_mono"] = time.perf_counter()
        end_epoch = _epoch()
        body["alloc_end_epoch"] = str(end_epoch)
        body["alloc_end_utc"] = proto._utc_now()
        accounting = reconcile_c2c_allocation(
            continuous_allocation_seconds=max(_amount(body["alloc_end_mono"]) - _amount(self.start),
                                              end_epoch - self.allocation_start),
            world_size=body["world_size"], stages=body["stages"],
            inner_ledger_sum_gpu_h=total, gross_hard_cap_gpu_h=body["gross_hard_cap_gpu_h"],
            archived_prior_debit_gpu_h=body["archived_prior_debit_gpu_h"], amendment_id=body.get("amendment_id"),
            cumulative_ceiling_gpu_h=body["cumulative_ceiling_gpu_h"])
        body.update(_json_amounts(accounting))
        if self.interrupt:
            body.update(status="interrupted", trigger=self.interrupt)
        elif body["status"] == "completed" and not _within_limits(body):
            body["status"] = "gross_cap_exceeded"
        body.update(sealed=True, returncode=int(body["status"] != "completed"))
        _publish_once(self.out / OUTER_RECEIPT, proto.sign_c2c_receipt(body, self.key))
        (self.out / _RUNNING).unlink()
        return body["returncode"]


def verify_outer_receipt(out_dir):
    out = _path(out_dir)
    receipt = _read_record(_file(out / OUTER_RECEIPT))
    _require(proto.verify_c2c_receipt(receipt, _file(out / OUTER_KEY)) and receipt.get("sealed") is True
             and receipt.get("status") not in (None, "running"), "Unsealed or unauthenticated C2c outer receipt")
    return receipt


def _receipt_balance(outer, debit):
    balance = _balance(debit, outer.get("archived_prior_debit_gpu_h", 0),
                       outer["gross_hard_cap_gpu_h"], outer["cumulative_ceiling_gpu_h"],
                       amendment_id=outer.get("amendment_id"))
    _require(outer["carry_in_gpu_h"] == str(RATIFIED_CARRY_IN_GPU_H)
             and outer.get("effective_carry_in_gpu_h", outer["carry_in_gpu_h"]) == str(balance["effective_carry_in_gpu_h"])
             and ("combined_gross_hard_cap_gpu_h" not in balance
                  or outer.get("combined_gross_hard_cap_gpu_h") == str(balance["combined_gross_hard_cap_gpu_h"])),
             "Inconsistent C2c carry-in")
    if outer.get("amendment_id") is not None:
        balance["amendment_id"] = outer["amendment_id"]
    return _json_amounts(balance)


def _post_release_balance(outer, seconds):
    wall = _hours(seconds, outer["world_size"])
    debit = max(_amount(outer["reconciled_gpu_h"]), wall)
    fields = _receipt_balance(outer, debit)
    fields.update(scheduler_wall_gpu_h=str(wall), final_reconciled_gpu_h=str(debit),
                  final_cumulative_gpu_h=fields.pop("reconciled_cumulative_gpu_h"),
                  carry_in_gpu_h=outer["carry_in_gpu_h"], gross_hard_cap_gpu_h=outer["gross_hard_cap_gpu_h"],
                  cumulative_ceiling_gpu_h=outer["cumulative_ceiling_gpu_h"])
    return fields


def verify_completed_c2c_campaign(out_dir, *, synthetic=False, campaign_registry_dir=None, require_post_release=False):
    """Check the completed TRAIN pair and final debit. Option B2 always requires release."""
    out = _path(out_dir)
    receipt = verify_outer_receipt(out)
    _require(receipt["status"] == "completed" and receipt["synthetic"] is synthetic and _within_limits(receipt),
             "C2c campaign did not complete within budget")
    _check_budget(receipt, synthetic)
    balance = _receipt_balance(receipt, _amount(receipt["reconciled_gpu_h"]))
    _require(_within_limits(balance) and all(receipt.get(k) == v for k, v in balance.items()),
             "C2c campaign did not complete within budget")
    b2 = receipt.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID
    if b2:
        require_post_release = True
    has_final = os.path.lexists(out / POST_RELEASE_RECEIPT)
    _require(has_final or not require_post_release, "Missing post-release reconciliation")
    if has_final:
        final = _read_record(_file(out / POST_RELEASE_RECEIPT))
        _require(proto.verify_c2c_receipt(final, _file(out / OUTER_KEY)) and final.get("sealed") is True
                 and final.get("outer_receipt_sha256") == receipt["receipt_sha256"]
                 and final.get("amendment_id") == receipt.get("amendment_id")
                 and all(final.get(k) == receipt[k] for k in ("job_id", "lease_id", "world_size", "synthetic"))
                 and _within_limits(final), "Invalid or over-budget post-release reconciliation")
        balance = _post_release_balance(receipt, _amount(final["allocation_wall_seconds"], positive=True))
        _require(_within_limits(balance) and all(final.get(k) == v for k, v in balance.items()),
                 "Invalid or over-budget post-release reconciliation")
        if b2:
            _verify_released_lease(receipt, final)
    pair = runner.evaluate_c2c_pair(out_dir=out, synthetic=synthetic, campaign_registry_dir=campaign_registry_dir)
    _require(pair["pair_integrity_passed"] is True and pair == receipt["pair_evaluation"],
             "C2c pair differs from the completed campaign")
    return pair


def finalize_post_release_reconciliation(out_dir, *, lease_path=None, lease_id=None, job_id=None,
                                         scheduler_kind=None, scheduler_path=None, state_path=None,
                                         reserve_until_file=None, is_pid_alive=None, is_allocation_active=None,
                                         allocation_wall_seconds=None):
    """Confirm termination before signing the scheduler charge, even for failed preflights."""
    out = _path(out_dir)
    outer = verify_outer_receipt(out)
    if outer.get("job_id") is not None:
        _require(job_id is None or job_id == outer["job_id"], "Job ID differs from outer receipt")
        job_id = outer["job_id"]
    _require(isinstance(job_id, str) and job_id.strip(), "Missing scheduler job ID")
    if scheduler_kind is None:
        scheduler_kind = "scheduleurm" if job_id.startswith("t") and job_id[1:].isdigit() else "slurm"
    _require(scheduler_kind in ("slurm", "scheduleurm"), "Unknown scheduler")
    if outer.get("lease_id") is not None:
        _require(lease_path is not None and lease_id == outer["lease_id"]
                 and outer.get("lease_path") == str(_path(lease_path)), "Expected matching lease path and ID")
        lease = release_c2c_lease(lease_path, lease_id, scheduler_kind=scheduler_kind, scheduler_path=scheduler_path,
                                  state_path=state_path, reserve_until_file=reserve_until_file,
                                  is_pid_alive=is_pid_alive, is_allocation_active=is_allocation_active,
                                  resume_reconciliation=True)
        fields = ("lease_id", "job_id", "owner_pid", "worker_pids", "host", "gpu_indices")
        _require(lease["status"] == "released" and all(outer.get(k) == lease[k] for k in fields),
                 "Outer receipt does not match the released lease")
        released_at_utc = lease["released_at_utc"]
    else:
        _require(outer["status"] != "completed" and not outer["stages"] and lease_id is None,
                 "Expected a failed preflight without a lease")
        if is_allocation_active is None:
            is_allocation_active = make_allocation_active_checker(
                scheduler_kind, scheduler_path=scheduler_path, state_path=state_path,
                reserve_until_file=reserve_until_file)
        _require(is_allocation_active(job_id) is False,
                 "Cannot reconcile while scheduler allocation is active or unknown")
        released_at_utc = None
    if allocation_wall_seconds is None:
        seconds = _scheduler_wall_seconds(scheduler_kind, job_id, scheduler_path)
        source = scheduler_kind
    else:
        seconds = _amount(allocation_wall_seconds, positive=True)
        source = "explicit"
    body = dict(protocol=proto.ROUTE_C_C2C_PROTOCOL, sealed=True, synthetic=outer["synthetic"],
                lease_id=lease_id, job_id=job_id, released_at_utc=released_at_utc,
                scheduler_kind=scheduler_kind, wall_source=source,
                allocation_wall_seconds=str(seconds), world_size=outer["world_size"],
                outer_receipt_sha256=outer["receipt_sha256"], outer_reconciled_gpu_h=outer["reconciled_gpu_h"],
                **_post_release_balance(outer, seconds), **proto.C2C_PROVENANCE)
    signed = proto.sign_c2c_receipt(body, _file(out / OUTER_KEY))
    _publish_once(out / POST_RELEASE_RECEIPT, signed)
    return signed


def run_c2c_campaign(manifest_path, pin_path=None, *, synthetic=False, out_dir=None,
                     amendment=None, consumption_marker_path=None, expected_job_id=None,
                     archived_prior_debit_gpu_h=None, gross_hard_cap_gpu_h=None,
                     foreign_process_probe=None, poll_interval_seconds=.25, kill_timeout_seconds=5.,
                     shutdown_margin_seconds=30., peer_exit_grace_seconds=.25,
                     peer_completion_skew_seconds=60., heartbeat_timeout_seconds=None,
                     stage_stall_timeout_seconds=None, allocation_start_epoch=None, probe_timeout_seconds=5.,
                     signal_kill_timeout_seconds=.75, reap_timeout_seconds=5.):
    alloc_start_mono = time.perf_counter()
    alloc_start_utc = proto._utc_now()
    campaign = _Campaign(alloc_start_mono, alloc_start_utc, synthetic, foreign_process_probe)
    handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, campaign.on_signal)
        pin = runner._LAUNCH_PIN if pin_path is None else pin_path
        campaign.amendment = amendment
        header = marker_error = None
        try:
            if amendment in (None, "option_b2") and consumption_marker_path is None:
                # Recover an omitted B2 marker before opening the receipt destination.
                # Unreadable headers still go through metered preflight below.
                try:
                    header = _read_record(_file(manifest_path))
                except (OSError, ValueError):
                    pass
            header_b2 = header is not None and header.get("amendment_id") == AMENDED_OPTION_B2_AMENDMENT_ID
            if amendment == "option_b2" or consumption_marker_path is not None or header_b2:
                campaign.set_option_b2_limits(expected_job_id=expected_job_id)
                try:
                    if header_b2:
                        destination = out_dir if out_dir is not None else header.get("out_dir")
                        campaign.consume_option_b2_early(manifest_path, pin, _option_b2_header_marker(header), destination)
                        if amendment is None:
                            raise ValueError("Option B2 requires --amendment option_b2 --consumption-marker")
                    elif consumption_marker_path is not None:
                        campaign.consume_option_b2_early(manifest_path, pin, consumption_marker_path, out_dir)
                    _require(amendment == "option_b2" and consumption_marker_path is not None,
                             "Option B2 requires an independent consumption marker and amendment")
                except Exception as exc:
                    # Seal a rejected declaration or retry if its destination is usable.
                    marker_error = exc
            elif expected_job_id is not None:
                campaign.expected_job_id = campaign.body["job_id"] = expected_job_id
            campaign.enter(manifest_path, out_dir)
        except Exception as exc:
            print(f"Cannot open C2c allocation: {exc}", file=sys.stderr)
            return 1
        try:
            if campaign.b2_marker_path is not None:
                campaign.record_option_b2_marker()
            if marker_error is not None:
                campaign.set_allocation_start(allocation_start_epoch)
                raise marker_error
            if amendment == "option_a":
                campaign.set_option_a_limits()
            _require(amendment in _AMENDMENTS, "Unknown C2c amendment")
            campaign.read_header(manifest_path, pin, allocation_start_epoch,
                                 archived_prior_debit_gpu_h, gross_hard_cap_gpu_h, header)
            campaign.preflight(poll_interval_seconds, kill_timeout_seconds, shutdown_margin_seconds,
                               peer_exit_grace_seconds, peer_completion_skew_seconds, heartbeat_timeout_seconds,
                               stage_stall_timeout_seconds, probe_timeout_seconds, signal_kill_timeout_seconds,
                               reap_timeout_seconds)
            campaign.execute()
        except _Stop as exc:
            campaign.body.update(status=exc.status, trigger=exc.trigger)
        except BaseException as exc:
            campaign.body.update(status=campaign.failure_status, error=f"{type(exc).__name__}: {exc}")
        return campaign.seal()
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch", allow_abbrev=False)
    build = commands.add_parser("build-manifest", allow_abbrev=False)
    for sub in (launch, build):
        sub.add_argument("--manifest", "--manifest-path", dest="manifest_path", type=Path, required=True)
        sub.add_argument("--synthetic", action="store_true")
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--amendment", choices=("option_a", "option_b2"))
    launch.add_argument("--pin-path", type=Path)
    launch.add_argument("--job-id", dest="expected_job_id")
    launch.add_argument("--consumption-marker", type=Path, dest="consumption_marker_path")
    launch.add_argument("--allocation-start-epoch")
    launch.add_argument("--archived-prior-debit-gpu-h")
    launch.add_argument("--gross-hard-cap-gpu-h")
    build.add_argument("--prior-out-dir", type=Path)
    build.add_argument("--prior-lease-path", type=Path)
    build.add_argument("--prior-run2-out-dir", type=Path)
    build.add_argument("--prior-run2-lease-path", type=Path)
    build.add_argument("--consumption-marker", type=Path)
    build.add_argument("--shutdown-margin-seconds", type=float, default=30.)
    build.add_argument("--kill-timeout-seconds", type=float, default=5.)
    for name in ("poll-interval", "kill-timeout", "shutdown-margin", "peer-exit-grace",
                 "peer-completion-skew", "heartbeat-timeout", "stage-stall-timeout",
                 "probe-timeout", "signal-kill-timeout", "reap-timeout"):
        launch.add_argument("--" + name + "-seconds", type=float, default=argparse.SUPPRESS)
    for name in ("job-id", "datasets-dir", "lease-path", "registry-dir", "host", "campaign-id",
                 "model", "parent-ledger", "source-h", "source-g"):
        build.add_argument("--" + name, required=name in ("job-id", "datasets-dir", "lease-path"))
    build.add_argument("--gpu-indices", type=int, nargs="+", required=True)
    release = commands.add_parser("release-lease", allow_abbrev=False)
    release.add_argument("--lease-path", type=Path)
    release.add_argument("--lease-id")
    release.add_argument("--job-id", help="Scheduler job ID if a failed preflight could not read the manifest")
    release.add_argument("--scheduler-kind", choices=("slurm", "scheduleurm"), default=argparse.SUPPRESS)
    release.add_argument("--scheduler-path", type=Path)
    release.add_argument("--state-path", type=Path)
    release.add_argument("--reserve-until-file", type=Path)
    release.add_argument("--out-dir", type=Path)
    release.add_argument("--allocation-wall-seconds")
    verify = commands.add_parser("verify-outer-receipt", allow_abbrev=False)
    verify.add_argument("--out-dir", type=Path, required=True)
    worker = commands.add_parser("_worker", allow_abbrev=False)
    worker.add_argument("--rank", type=int, required=True)
    worker.add_argument("--parent-pid", type=int, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "_worker":
        return _worker(**args)
    if command == "launch":
        return run_c2c_campaign(**args)
    if command == "build-manifest":
        path = _path(args.pop("manifest_path"))
        _require(path != runner._LAUNCH_PIN, "The launch pin must be independently published")
        sources = {c: args.pop("source_" + c.lower()) for c in _CELLS}
        manifest = build_c2c_launch_manifest(**args, source_adapters=sources,
                                             world_size=len(args["gpu_indices"]))
        _check_manifest(manifest, args["synthetic"], None)
        _check_launch_paths(manifest, args["synthetic"])
        _publish_once(path, manifest)
        print(sha256(path.read_bytes()).hexdigest())
    elif command == "release-lease":
        if args["out_dir"] is not None:
            result = finalize_post_release_reconciliation(**args)
        else:
            if args.pop("allocation_wall_seconds") is not None or args.pop("job_id") is not None:
                parser.error("--allocation-wall-seconds and --job-id require --out-dir")
            if args["lease_path"] is None or not args["lease_id"]:
                parser.error("--lease-path and --lease-id are required without --out-dir")
            args.pop("out_dir")
            result = release_c2c_lease(**args)
        print(json.dumps(result, sort_keys=True))
    else:
        print(json.dumps(verify_outer_receipt(**args), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
