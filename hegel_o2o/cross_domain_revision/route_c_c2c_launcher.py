"""Single-allocation supervisor for matched C2c TRAIN and hidden TRAIN audits.

Build a manifest before allocation. Publish its SHA-256 independently at the
frozen runner's launch pin. Retire the lease after scheduler termination.
The outer receipt conveys evidence, never new GPU authority.
"""

import argparse
from copy import deepcopy
import ctypes
from datetime import datetime, timezone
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
PUBLISHED_C2C_R4_CERTIFICATE_SHA256 = "eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8"
PUBLISHED_C2C_R5_CERTIFICATE_SHA256 = "4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244"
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
AMENDED_OPTION_R4_OPT_AMENDMENT_ID = "c2c_v1_r4_opt_audit_batch12"
ARCHIVED_RUN3_TASK_ID = "t246088"
ARCHIVED_RUN3_LEASE_ID = "7d81cb20804841d2a125d925a053054f"
ARCHIVED_RUN3_MANIFEST_SHA256 = "40e85db0e941d1a6e3bc4e6b112fc87fcdfad7fe7e434a538acc8b21e46cfc8f"
ARCHIVED_RUN3_OUTER_RECEIPT_FILE_SHA256 = "2598042aba61f4ec4b4057c313c70537685c3db257ead81f126f91683d4dd649"
ARCHIVED_RUN3_OUTER_RECEIPT_SHA256 = "bc2d4e7160dc0509cfe8368d12f11bc188b41728ce2505c5545f1e07d03dad8d"
ARCHIVED_RUN3_POST_RELEASE_FILE_SHA256 = "9bcac091e7f93cc363bf8f3d3ca53e5bee53b1d7b140f2d0a9c05733267b196c"
ARCHIVED_RUN3_POST_RELEASE_SHA256 = "51df10e410437e2debd49555ea3145f0b6bce52bad99105bd1faa42eaf00478c"
ARCHIVED_RUN3_OPTION_B2_CONSUMED_FILE_SHA256 = "892ec4bc32a905071758f0502d2b6250db664882bb3f241d2fa6835e6441ed95"
ARCHIVED_RUN3_H_CANARY_RECEIPT_SHA256 = "ce3ab3d3236a4797380a407726bd3d861815da5a002d4692732e888cb9127508"
ARCHIVED_RUN3_H_CANARY_REPORT_SHA256 = "58fdef56411243b0a39c71ca1949462f0cb5046665a005f3ea94dca3d718de32"
ARCHIVED_RUN3_G_CANARY_RECEIPT_SHA256 = "8ce75dc55ba070acf13bb08c8499dbd9eb5fb90c7d78b3fd513ae8ebda1fc697"
ARCHIVED_RUN3_G_CANARY_REPORT_SHA256 = "4661be0ab0b702b1095b26c6267e3bd2b33c5cba2f25fe1e44130f4ad165fc55"
ARCHIVED_RUN3_H_LEDGER_FILE_SHA256 = "e28afcd9ab9c327f4e84ab09ecec6f5baeddb0613ed17c4ecd04003734253802"
ARCHIVED_RUN3_G_LEDGER_FILE_SHA256 = "33d0660640b9cf56fffec9f3b02c14a05c82a6dff640e5fac58f4de950f4fc24"
ARCHIVED_RUN3_DEBIT_GPU_H = Decimal("2.034887919")
ARCHIVED_R1_R2_R3_TASK_DEBIT_GPU_H = ARCHIVED_RUN1_DEBIT_GPU_H + ARCHIVED_RUN2_DEBIT_GPU_H + ARCHIVED_RUN3_DEBIT_GPU_H
ARCHIVED_IDLE_RESERVATION_HOLDS_GPU_H = {
    "t246043": Decimal("0.045609082"), "t246081": Decimal("0.052000162"), "t246088": Decimal("0.109083774")}
# Round the aggregate of the three exclusive holds up once to six places.
ARCHIVED_IDLE_RESERVATION_ADJUSTMENT_GPU_H = Decimal("0.206694000")
AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H = (
    ARCHIVED_R1_R2_R3_TASK_DEBIT_GPU_H + ARCHIVED_IDLE_RESERVATION_ADJUSTMENT_GPU_H)
AMENDED_OPTION_R4_OPT_EFFECTIVE_CARRY_IN_GPU_H = RATIFIED_CARRY_IN_GPU_H + AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H
AMENDED_OPTION_R4_OPT_COMBINED_GROSS_CAP_GPU_H = Decimal("13.400000000")
AMENDED_OPTION_R4_OPT_CUMULATIVE_CEILING_GPU_H = Decimal("67.650000000")
AMENDED_OPTION_R4_OPT_GROSS_HARD_CAP_GPU_H = (
    AMENDED_OPTION_R4_OPT_COMBINED_GROSS_CAP_GPU_H - AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H)
AMENDED_OPTION_R4_OPT_STAGE_CAPS_EXACT = {
    "H": dict(canary="0.250000000", train="2.750000000", train_audit="2.400000000", total="5.350000000"),
    "G": dict(canary="0.250000000", train="2.850000000", train_audit="2.400000000", total="5.450000000"),
}
OPTION_R4_OPT_CONSUMPTION_MARKER_NAME = "c2c_option_r4_opt_amendment_consumed.json"
AMENDED_OPTION_R5_OPT_B12_SYMM_AMENDMENT_ID = "c2c_v1_r5_opt_b12_symm"
OPTION_R5_OPT_B12_SYMM_CONSUMPTION_MARKER_NAME = "c2c_option_r5_opt_b12_symm_amendment_consumed.json"
ARCHIVED_RUN4_TASK_ID = "t246107"
ARCHIVED_RUN4_LEASE_ID = "c5114d1471af493497c7b4761ea4b76d"
ARCHIVED_RUN4_MANIFEST_SHA256 = "d9554a29f73fa6353e346e62d08e29974ac03302d22af79dafd5863296d43fe4"
ARCHIVED_RUN4_OUTER_RECEIPT_FILE_SHA256 = "2e8986b211f08d7d5fdcb08c31a24493c6aa6ea4ff7212774ba5e5d1eee169ea"
ARCHIVED_RUN4_OUTER_RECEIPT_SHA256 = "87cc265d8ca0b5625f570f669c55714f7281f577f59ae99678e893c1542c690e"
ARCHIVED_RUN4_POST_RELEASE_FILE_SHA256 = "38510a7f066bb72208a1c4ef0d95c728699b8e535627eac053e75caa638c40c5"
ARCHIVED_RUN4_POST_RELEASE_SHA256 = "50518f5ae93da54063c7b88af665d2abc06ec0d20603edd1f860f5c90c16779f"
ARCHIVED_RUN4_RELEASE_EVIDENCE_FILE_SHA256 = "930ab7a19b3bb854979dae5c89e3a13d8f2888eabdd632d72525b8645de2d2f1"
ARCHIVED_RUN4_RELEASE_EVIDENCE_SHA256 = "fd88a0984c2ed22af7453fa2180949e1ff21f22a161f49ae793b3d1e8dd97644"
ARCHIVED_RUN4_OPTION_R4_OPT_CONSUMED_FILE_SHA256 = "dd10719620ed2b2290c4947cbf5f14ede35a674819e5f06f203ed30c38c5e75e"
ARCHIVED_RUN4_H_LEDGER_FILE_SHA256 = "0d452851079bb3ba36656cbe355c8cb96fe64611a3a051cc7f22fcbe8e8c8253"
ARCHIVED_RUN4_QUARANTINED_H_CANARY_RECEIPT_SHA256 = "305f730363252aa44ec56da5eb4805cff0b6caa06ac9c2c4c0f43e4db675eb82"
ARCHIVED_RUN4_QUARANTINED_H_CANARY_REPORT_SHA256 = "a8afc9215f31f1d240d96087c43e1c420796fe793176c4674c55609335c1fffe"
ARCHIVED_RUN4_DEBIT_GPU_H = Decimal("0.212336654")
ARCHIVED_RUN4_GPU_UUID_SHA256S = (
    "2d63193c5035e354fa3037ae9f1eb94806fed34bc522b5bf6f3e0adb6e411037",
    "762106553d155013fa6a5a1db0eeb881d969cf9052f705748c5baed1d522b2bc",
)
AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H = (
    AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H + ARCHIVED_RUN4_DEBIT_GPU_H)
AMENDED_OPTION_R5_OPT_B12_SYMM_EFFECTIVE_CARRY_IN_GPU_H = (
    RATIFIED_CARRY_IN_GPU_H + AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H)
ARCHIVED_R1_R3_PRE_GATE_RESERVE_GPU_H = Decimal("0.002808000")
ARCHIVED_RUN4_START_CLOCK_RESERVE_GPU_H = Decimal("0.000067326")
AMENDED_OPTION_R5_OPT_B12_SYMM_EXTERNAL_RESERVES_TOTAL_GPU_H = (
    ARCHIVED_R1_R3_PRE_GATE_RESERVE_GPU_H + ARCHIVED_RUN4_START_CLOCK_RESERVE_GPU_H)
AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H = (
    AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H + AMENDED_OPTION_R5_OPT_B12_SYMM_EXTERNAL_RESERVES_TOTAL_GPU_H)
AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_CARRY_IN_GPU_H = (
    RATIFIED_CARRY_IN_GPU_H + AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H)
AMENDED_OPTION_R5_OPT_B12_SYMM_COMBINED_GROSS_CAP_GPU_H = Decimal("14.900000000")
AMENDED_OPTION_R5_OPT_B12_SYMM_CUMULATIVE_CEILING_GPU_H = Decimal("69.150000000")
AMENDED_OPTION_R5_OPT_B12_SYMM_GROSS_HARD_CAP_GPU_H = Decimal("12.180000000")
AMENDED_OPTION_R5_OPT_B12_SYMM_STAGE_CAPS_EXACT = {
    "H": dict(canary="0.250000000", train="2.750000000", train_audit="3.200000000", total="5.950000000"),
    "G": dict(canary="0.250000000", train="2.850000000", train_audit="3.200000000", total="6.100000000"),
}
assert AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H == Decimal("2.707788223")
assert AMENDED_OPTION_R5_OPT_B12_SYMM_EFFECTIVE_CARRY_IN_GPU_H == Decimal("56.930367417")
assert AMENDED_OPTION_R5_OPT_B12_SYMM_EXTERNAL_RESERVES_TOTAL_GPU_H == Decimal("0.002875326")
assert AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H == Decimal("2.710663549")
assert AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_CARRY_IN_GPU_H == Decimal("56.933242743")
assert (AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H + AMENDED_OPTION_R5_OPT_B12_SYMM_GROSS_HARD_CAP_GPU_H
        == Decimal("14.890663549") <= AMENDED_OPTION_R5_OPT_B12_SYMM_COMBINED_GROSS_CAP_GPU_H)
assert (AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_CARRY_IN_GPU_H + AMENDED_OPTION_R5_OPT_B12_SYMM_GROSS_HARD_CAP_GPU_H
        == Decimal("69.113242743") <= AMENDED_OPTION_R5_OPT_B12_SYMM_CUMULATIVE_CEILING_GPU_H)

_R5 = AMENDED_OPTION_R5_OPT_B12_SYMM_AMENDMENT_ID
_B2_RESERVES = dict(shutdown_margin_seconds=30., kill_timeout_seconds=5.)
_R5_RESERVES = dict(**_B2_RESERVES, external_release_allowance_seconds=90., clock_poll_uncertainty_seconds=10.)
_SCHEDULER_JOB_VARS = ("SLURM_JOB_ID", "SCHEDULER_TASK_ID", "SCHEDULEURM_TASK_ID")
_AMENDMENTS = {None: None, "option_a": AMENDED_OPTION_A_AMENDMENT_ID, "option_b2": AMENDED_OPTION_B2_AMENDMENT_ID,
               "option_r4_opt": AMENDED_OPTION_R4_OPT_AMENDMENT_ID, "option_r5_opt_b12_symm": _R5}
_SINGLE_USE = {AMENDED_OPTION_B2_AMENDMENT_ID: "Option B2", AMENDED_OPTION_R4_OPT_AMENDMENT_ID: "Option R4-OPT",
               _R5: "Option R5-OPT-B12-SYMM"}
_MARKER_PROFILES = {OPTION_B2_CONSUMPTION_MARKER_NAME: AMENDED_OPTION_B2_AMENDMENT_ID,
                    OPTION_R4_OPT_CONSUMPTION_MARKER_NAME: AMENDED_OPTION_R4_OPT_AMENDMENT_ID,
                    OPTION_R5_OPT_B12_SYMM_CONSUMPTION_MARKER_NAME: _R5}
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
    if amendment_id == _R5:
        return _Budget(AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H,
                       AMENDED_OPTION_R5_OPT_B12_SYMM_GROSS_HARD_CAP_GPU_H,
                       AMENDED_OPTION_R5_OPT_B12_SYMM_COMBINED_GROSS_CAP_GPU_H,
                       AMENDED_OPTION_R5_OPT_B12_SYMM_CUMULATIVE_CEILING_GPU_H,
                       AMENDED_OPTION_R5_OPT_B12_SYMM_STAGE_CAPS_EXACT)
    if amendment_id is None:
        return _Budget(Decimal(0), AUTHORIZED_GROSS_HARD_CAP_GPU_H, AUTHORIZED_GROSS_HARD_CAP_GPU_H,
                       AUTHORIZED_CUMULATIVE_CEILING_GPU_H, AUTHORIZED_STAGE_CAPS_EXACT)
    if amendment_id == AMENDED_OPTION_A_AMENDMENT_ID:
        return _Budget(ARCHIVED_RUN1_DEBIT_GPU_H, AMENDED_OPTION_A_GROSS_HARD_CAP_GPU_H,
                       AUTHORIZED_GROSS_HARD_CAP_GPU_H, AUTHORIZED_CUMULATIVE_CEILING_GPU_H,
                       AMENDED_OPTION_A_STAGE_CAPS_EXACT)
    if amendment_id == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
        return _Budget(AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H, AMENDED_OPTION_R4_OPT_GROSS_HARD_CAP_GPU_H,
                       AMENDED_OPTION_R4_OPT_COMBINED_GROSS_CAP_GPU_H, AMENDED_OPTION_R4_OPT_CUMULATIVE_CEILING_GPU_H,
                       AMENDED_OPTION_R4_OPT_STAGE_CAPS_EXACT)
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


def canonical_option_r4_opt_consumption_marker(prior_run3_out_dir):
    return _path(prior_run3_out_dir).parent / OPTION_R4_OPT_CONSUMPTION_MARKER_NAME


def canonical_option_r5_opt_b12_symm_consumption_marker(prior_run4_out_dir):
    return _path(prior_run4_out_dir).parent / OPTION_R5_OPT_B12_SYMM_CONSUMPTION_MARKER_NAME


def _archive_marker(amendment_id, folders):
    if amendment_id == _R5:
        return canonical_option_r5_opt_b12_symm_consumption_marker(folders[3])
    if amendment_id == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
        return canonical_option_r4_opt_consumption_marker(folders[2])
    return canonical_option_b2_consumption_marker(folders[1])


def _header_marker(header, amendment_id):
    """Recover the single-use destination from the relevant archive before pin validation."""
    if not header:
        return None
    index, canonical, previous = {
        AMENDED_OPTION_B2_AMENDMENT_ID: (1, canonical_option_b2_consumption_marker, AMENDED_OPTION_A_AMENDMENT_ID),
        AMENDED_OPTION_R4_OPT_AMENDMENT_ID: (2, canonical_option_r4_opt_consumption_marker, AMENDED_OPTION_B2_AMENDMENT_ID),
        _R5: (3, canonical_option_r5_opt_b12_symm_consumption_marker, AMENDED_OPTION_R4_OPT_AMENDMENT_ID),
    }[amendment_id]
    try:
        if index >= 2 and header.get("amendment_id") == previous:
            return canonical(_resolved(header["out_dir"]))
        attempt = header["archived_prior_attempts"][index]
        out = _resolved(attempt["prior_out_dir"])
        marker = canonical(out)
        if str(marker) == header.get("consumption_marker_path"):
            return marker
        # A damaged archive record can disagree with its own canary location.
        receipt = attempt.get("h_canary_receipt_path" if index == 2 else "quarantined_h_canary_receipt_path")
        if receipt is not None and not Path(receipt).is_relative_to(out):
            return None
        return marker
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def _idle_adjustment():
    return dict(archived_task_debit_gpu_h=str(ARCHIVED_R1_R2_R3_TASK_DEBIT_GPU_H),
                idle_reservation_adjustment_gpu_h=str(ARCHIVED_IDLE_RESERVATION_ADJUSTMENT_GPU_H),
                archived_idle_holds_gpu_h={k: str(v) for k, v in ARCHIVED_IDLE_RESERVATION_HOLDS_GPU_H.items()},
                archived_prior_debit_gpu_h=str(AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H))


def _r5_external_planning_reserves():
    return dict(r1_r3_pre_gate_reserve_gpu_h=str(ARCHIVED_R1_R3_PRE_GATE_RESERVE_GPU_H),
                run4_start_clock_reserve_gpu_h=str(ARCHIVED_RUN4_START_CLOCK_RESERVE_GPU_H),
                total_external_reserves_gpu_h=str(AMENDED_OPTION_R5_OPT_B12_SYMM_EXTERNAL_RESERVES_TOTAL_GPU_H),
                posted_archived_prior_debit_gpu_h=str(AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H),
                planning_archived_prior_debit_gpu_h=str(AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H),
                planning_effective_carry_in_gpu_h=str(AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_CARRY_IN_GPU_H))


def _r5_accounting_adjustments():
    return dict(idle_reservation_adjustment=_idle_adjustment(),
                external_planning_reserves=_r5_external_planning_reserves())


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


def _run3_attempt(out2, out, lease, synthetic):
    marker = canonical_option_b2_consumption_marker(out2)
    prior = dict(task_id=ARCHIVED_RUN3_TASK_ID, lease_id=ARCHIVED_RUN3_LEASE_ID,
                 prior_out_dir=str(out), prior_lease_path=str(lease), manifest_sha256=ARCHIVED_RUN3_MANIFEST_SHA256,
                 outer_receipt_file_sha256=ARCHIVED_RUN3_OUTER_RECEIPT_FILE_SHA256,
                 outer_receipt_sha256=ARCHIVED_RUN3_OUTER_RECEIPT_SHA256,
                 post_release_file_sha256=ARCHIVED_RUN3_POST_RELEASE_FILE_SHA256,
                 post_release_receipt_sha256=ARCHIVED_RUN3_POST_RELEASE_SHA256,
                 final_reconciled_gpu_h=str(ARCHIVED_RUN3_DEBIT_GPU_H),
                 option_b2_consumed_marker_path=str(marker),
                 option_b2_consumed_file_sha256=ARCHIVED_RUN3_OPTION_B2_CONSUMED_FILE_SHA256)
    if synthetic:
        prior.update(_synthetic_attempt(out), manifest_sha256=_read_record(out / OUTER_RECEIPT)["manifest_sha256"],
                     option_b2_consumed_file_sha256=runner._file_digest(_file(marker)))
    for cell, pins in (
            ("H", (ARCHIVED_RUN3_H_CANARY_RECEIPT_SHA256, ARCHIVED_RUN3_H_CANARY_REPORT_SHA256,
                   ARCHIVED_RUN3_H_LEDGER_FILE_SHA256)),
            ("G", (ARCHIVED_RUN3_G_CANARY_RECEIPT_SHA256, ARCHIVED_RUN3_G_CANARY_REPORT_SHA256,
                   ARCHIVED_RUN3_G_LEDGER_FILE_SHA256))):
        paths = (*_stage_outputs(out, cell, "canary"), runner._artifact(out, cell, "gpu_hours"))
        for kind, path, pin in zip(("canary_receipt", "canary_report", "ledger"), paths, pins):
            name = f"{cell.lower()}_{kind}"
            prior[name + "_path"] = str(path)
            prior[name + "_file_sha256"] = runner._file_digest(_file(path)) if synthetic else pin
    return prior


def _run4_attempt(out3, out, lease, synthetic):
    prior = dict(task_id=ARCHIVED_RUN4_TASK_ID, lease_id=ARCHIVED_RUN4_LEASE_ID,
                 prior_out_dir=str(out), prior_lease_path=str(lease), manifest_sha256=ARCHIVED_RUN4_MANIFEST_SHA256,
                 outer_receipt_file_sha256=ARCHIVED_RUN4_OUTER_RECEIPT_FILE_SHA256,
                 outer_receipt_sha256=ARCHIVED_RUN4_OUTER_RECEIPT_SHA256,
                 post_release_file_sha256=ARCHIVED_RUN4_POST_RELEASE_FILE_SHA256,
                 post_release_receipt_sha256=ARCHIVED_RUN4_POST_RELEASE_SHA256,
                 final_reconciled_gpu_h=str(ARCHIVED_RUN4_DEBIT_GPU_H),
                 release_evidence_sha256=ARCHIVED_RUN4_RELEASE_EVIDENCE_SHA256,
                 option_r4_opt_consumed_marker_path=str(canonical_option_r4_opt_consumption_marker(out3)),
                 option_r4_opt_consumed_file_sha256=ARCHIVED_RUN4_OPTION_R4_OPT_CONSUMED_FILE_SHA256)
    if synthetic:
        prior.update(_synthetic_attempt(out), manifest_sha256=_read_record(out / OUTER_RECEIPT)["manifest_sha256"],
                     option_r4_opt_consumed_file_sha256=runner._file_digest(_file(prior["option_r4_opt_consumed_marker_path"])),
                     release_evidence_sha256=_read_record(out / POST_RELEASE_RECEIPT)["release_evidence_sha256"])
    receipt, report = _stage_outputs(out / _QUARANTINE / "H_canary", "H", "canary")
    for name, path, pin in (
            ("release_evidence", out / f"c2c_release_evidence_{prior['task_id']}.json",
             ARCHIVED_RUN4_RELEASE_EVIDENCE_FILE_SHA256),
            ("h_ledger", runner._artifact(out, "H", "gpu_hours"), ARCHIVED_RUN4_H_LEDGER_FILE_SHA256),
            ("quarantined_h_canary_receipt", receipt, ARCHIVED_RUN4_QUARANTINED_H_CANARY_RECEIPT_SHA256),
            ("quarantined_h_canary_report", report, ARCHIVED_RUN4_QUARANTINED_H_CANARY_REPORT_SHA256)):
        prior[name + "_path"] = str(path)
        prior[name + "_file_sha256"] = runner._file_digest(_file(path)) if synthetic else pin
    return prior


def _verify_released_lease(outer, final):
    lease = proto.JobLifetimeReservationSupervisor(_file(outer["lease_path"])).recover_after_restart()
    _require(lease is not None and lease["status"] == "released" and lease["lease_id"] == outer["lease_id"]
             and lease["job_id"] == outer["job_id"] and lease["released_at_utc"] == final["released_at_utc"],
             "Expected matching released C2c lease")
    if outer.get("amendment_id") in (AMENDED_OPTION_R4_OPT_AMENDMENT_ID, _R5):
        _require(lease.get("acquired_at_utc") and len(lease["worker_pids"]) == outer["world_size"]
                 and all(lease[k] == outer[k] for k in ("worker_pids", "owner_pid", "host", "gpu_indices")),
                 "Missing activated lease or changed C2c allocation identity")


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


def _effective_reserve(shutdown_margin_seconds, kill_timeout_seconds,
                       external_release_allowance_seconds=0, clock_poll_uncertainty_seconds=0):
    return max(_amount(shutdown_margin_seconds) + _amount(kill_timeout_seconds),
               _amount(external_release_allowance_seconds) + _amount(clock_poll_uncertainty_seconds))


def _r5_timing(m):
    reserves = m["timing_reserves"]
    _require(isinstance(reserves, dict) and reserves.keys() == _R5_RESERVES.keys()
             and all(type(v) in (int, float) and math.isfinite(v) for v in reserves.values())
             and all(reserves[k] == v for k, v in _B2_RESERVES.items())
             and all(reserves[k] >= v for k, v in _R5_RESERVES.items())
             and reserves["external_release_allowance_seconds"] >= sum(_B2_RESERVES.values()),
             "Invalid R5 external timing reserves")
    _require(type(m["world_size"]) is int and m["world_size"] in proto.C2C_WORLD_SIZES, "Invalid allocation size")
    gross = _amount(m["gross_hard_cap_gpu_h"]) * (Decimal(3600) / m["world_size"])
    reserve = _effective_reserve(**reserves)
    _require(gross > reserve, "No usable R5 allocation interval")
    return dict(gross_cap_seconds=str(gross), effective_external_reserve_seconds=str(reserve),
                external_stop_trigger_seconds=str(gross - reserve))


def _check_archive_bindings(m, synthetic):
    """Validate launcher settings and ordered pins without opening the historical archives."""
    reserves = m["timing_reserves"]
    amendment = m["amendment_id"]
    r5 = amendment == _R5
    through_r3 = amendment in (AMENDED_OPTION_R4_OPT_AMENDMENT_ID, _R5)
    _require(amendment in _SINGLE_USE and (synthetic or m["world_size"] == 2)
             and m.get("expected_gpu_model") == AMENDED_OPTION_B2_EXPECTED_GPU_MODEL
             and m["launcher_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
             and m["authorized_stage_sequence"] == [list(pair) for pair in AUTHORIZED_STAGE_SEQUENCE]
             and isinstance(reserves, dict) and reserves.keys() == (_R5_RESERVES if r5 else _B2_RESERVES).keys()
             and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in reserves.values())
             and reserves["kill_timeout_seconds"] > 0 and (r5 or synthetic or reserves == _B2_RESERVES),
             "Invalid C2c launcher, GPU model, ranks, order or reserves")
    if through_r3:
        _require(m.get("decoder_helper_files_sha256") == proto.current_c2c_decoder_helper_files_sha256()
                 and m.get("inference_config") == proto.C2C_INFERENCE_CONFIG
                 and m.get("idle_reservation_adjustment") == _idle_adjustment(),
                 "Changed C2c decoder, inference configuration or idle reservation adjustment")
        hashes = m.get("expected_gpu_uuid_sha256s")
        _require((synthetic and hashes is None) or
                 (isinstance(hashes, list) and len(hashes) == m["world_size"]
                  and all(map(proto.valid_sha256, hashes)) and hashes == sorted(set(hashes))),
                 "Expected sorted C2c GPU identity digests")
    if r5:
        _require(m.get("external_planning_reserves") == _r5_external_planning_reserves()
                 and all(m.get(k) == v for k, v in _r5_timing(m).items()), "Changed R5 planning or timing reserves")
        _require(synthetic or (hashes == list(ARCHIVED_RUN4_GPU_UUID_SHA256S) and m["gpu_indices"] == [0, 1]),
                 "R5 requires both Run-4 GPU identities")
    attempts = m["archived_prior_attempts"]
    count = 4 if r5 else 3 if through_r3 else 2
    _require(isinstance(attempts, list) and len(attempts) == count and "archived_prior_attempt" not in m,
             "Incorrect C2c archive count")
    folders = [_resolved(r["prior_out_dir"]) for r in attempts]
    leases = [_resolved(r["prior_lease_path"]) for r in attempts]
    out, lease, marker = map(_resolved, (m["out_dir"], m["lease_path"], m["consumption_marker_path"]))
    registry = _resolved(m["registry_dir"])
    _require(marker == _archive_marker(amendment, folders), f"Non-canonical {_SINGLE_USE[amendment]} consumption marker")
    prior_ids = {r[k] for r in attempts for k in ("task_id", "lease_id")}
    _require(len({*folders, *leases, out, lease, marker}) == 2 * len(attempts) + 3 and marker != runner._LAUNCH_PIN
             and not any(_paths_overlap(a, b) for i, a in enumerate(folders) for b in folders[:i])
             and not any(_paths_overlap(path, archive) for path in (out, registry, lease) for archive in folders)
             and not any(marker.is_relative_to(folder) for folder in (*folders, out))
             and len(prior_ids) == 2 * len(attempts) and prior_ids.isdisjoint((m["job_id"], m["campaign_id"])),
             "Overlapping C2c archives, allocation or marker")
    expected = [_prior_attempt(folders[0], leases[0], False), _run2_attempt(folders[0], folders[1], leases[1], False)]
    if through_r3:
        expected.append(_run3_attempt(folders[1], folders[2], leases[2], False))
    if r5:
        expected.append(_run4_attempt(folders[2], folders[3], leases[3], False))
        if synthetic:
            expected[-1]["release_evidence_path"] = str(folders[3] / f"c2c_release_evidence_{attempts[3]['task_id']}.json")
    for prior, pins in zip(attempts, expected):
        if synthetic:
            for name in pins:
                if name.endswith("_sha256"):
                    _require(proto.valid_sha256(prior[name]), "Missing synthetic C2c archive digest")
                    pins[name] = prior[name]
            pins.update(task_id=prior["task_id"], lease_id=prior["lease_id"])
        _require(prior == pins, "Invalid C2c archived attempt binding")
    return attempts


def _authenticate_b2_archives(m, synthetic):
    r1, r2 = _check_archive_bindings(m, synthetic)[:2]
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
    receipt, _, key = _archived_quarantine(r2, outer2, "Run-2")
    _require(proto.verify_c2c_receipt(receipt, key) and receipt["cell"] == "H" and receipt["stage"] == "canary"
             and receipt["repricing_passed"] is False and receipt["lease_id"] == outer2["lease_id"]
             and receipt["launch_manifest_sha256"] == r2["manifest_sha256"], "Invalid Run-2 H canary veto")
    return outer1, outer2


def _archived_quarantine(prior, outer, label):
    out = Path(prior["prior_out_dir"])
    artifacts = []
    records = []
    for name, original in zip(("receipt", "report"), _stage_outputs(out, "H", "canary")):
        _unused(original)
        path = _file(prior[f"quarantined_h_canary_{name}_path"])
        digest = prior[f"quarantined_h_canary_{name}_file_sha256"]
        records.append(_read_record(path, digest))
        artifacts.append(dict(original_path=str(original), path=str(path), sha256=digest))
    _require(outer["quarantined_artifacts"] == artifacts, f"Invalid {label} H canary quarantine")
    return records[0], records[1], _file(out / proto.c2c_filename("H", "receipt_key.hex"))


def _archived_consumption_marker(prior, outer, option):
    path, digest = prior[option + "_consumed_marker_path"], prior[option + "_consumed_file_sha256"]
    marker = _read_record(_file(path), digest)
    _require(outer["consumption_marker_path"] == path and outer["consumption_marker_sha256"] == digest
             and marker["out_dir"] == prior["prior_out_dir"]
             and all(marker[k] == outer[k] for k in ("protocol", "amendment_id", "job_id", "owner_pid",
                     "alloc_start_utc", "alloc_start_epoch", "archived_prior_debit_gpu_h", "gross_hard_cap_gpu_h",
                     "combined_gross_hard_cap_gpu_h", "cumulative_ceiling_gpu_h")),
             f"Mismatched C2c {_SINGLE_USE[outer['amendment_id']]} consumption marker")
    return marker


def _authenticate_r3_archive(m, synthetic):
    outer1, outer2 = _authenticate_b2_archives(m, synthetic)
    r1, r2, r3 = m["archived_prior_attempts"][:3]
    outer, final = _archived_receipts(r3, synthetic)
    _require(outer["status"] == "stage_failed"
             and outer["amendment_id"] == final["amendment_id"] == AMENDED_OPTION_B2_AMENDMENT_ID
             and outer["manifest_sha256"] == r3["manifest_sha256"]
             and outer["archived_prior_attempts"] == [r1, r2]
             and len({r["campaign_id"] for r in (outer1, outer2, outer, m)}) == 4
             and final["final_reconciled_gpu_h"] == str(ARCHIVED_RUN3_DEBIT_GPU_H)
             and final["archived_prior_debit_gpu_h"] == str(AMENDED_OPTION_B2_ARCHIVED_PRIOR_DEBIT_GPU_H)
             and final["combined_c2c_gross_gpu_h"] == str(ARCHIVED_R1_R2_R3_TASK_DEBIT_GPU_H)
             and final["final_cumulative_gpu_h"] == str(RATIFIED_CARRY_IN_GPU_H + ARCHIVED_R1_R2_R3_TASK_DEBIT_GPU_H)
             and m["archived_prior_debit_gpu_h"] == str(_budget(m["amendment_id"]).archived),
             "Invalid C2c Run-3 linkage or debit")
    _archived_consumption_marker(r3, outer, "option_b2")
    out = Path(r3["prior_out_dir"])
    for path in _stage_outputs(out, "H", "train"):
        _unused(path)
    # Historical ledgers carry the Run-3 implementation, independent of today's closure.
    for cell in _CELLS:
        prefix = cell.lower() + "_"
        key = _file(out / proto.c2c_filename(cell, "receipt_key.hex"))
        ledger, receipt, report = (_read_record(_file(r3[prefix + k + "_path"]), r3[prefix + k + "_file_sha256"])
                                   for k in ("ledger", "canary_receipt", "canary_report"))
        events = ledger["events"]
        expected = [("canary", "completed")] + ([("train", "failed")] if cell == "H" else [])
        _binding(ledger, outer, cell)
        _binding(receipt, outer, cell)
        _require(all(proto.verify_c2c_receipt(r, key) and r["cell"] == cell and r["synthetic"] is synthetic
                     for r in (ledger, receipt))
                 and [(e["stage"], e["status"]) for e in events] == expected
                 and ledger["ledger_id"] == receipt["ledger_id"] and receipt["stage"] == "canary"
                 and ledger["hardware_profile"] == receipt["hardware_profile"]
                 and receipt["lease_id"] == outer["lease_id"] and receipt["launch_manifest_sha256"] == r3["manifest_sha256"]
                 and events[0]["metadata"]["receipt_sha256"] == report["receipt_file_sha256"]
                 == r3[prefix + "canary_receipt_file_sha256"]
                 and all(report.get(k) == v for k, v in receipt.items() if k not in ("receipt_sha256", "hmac_sha256")),
                 f"Invalid Run-3 {cell} canary or ledger")
        _check_zeros(receipt)
        _check_zeros(events[0]["metadata"])
    return outer1, outer2, outer


def _authenticate_r4_opt_archives(m, synthetic):
    _require(m["amendment_id"] == AMENDED_OPTION_R4_OPT_AMENDMENT_ID, "Expected R4-OPT amendment")
    _authenticate_r3_archive(m, synthetic)


def _authenticate_r5_opt_b12_symm_archives(m, synthetic):
    """Verify the completed H canary and the failed outer Run-4 attempt independently."""
    _require(m["amendment_id"] == _R5, "Expected R5-OPT-B12-SYMM amendment")
    previous = _authenticate_r3_archive(m, synthetic)
    r4 = m["archived_prior_attempts"][3]
    outer, final = _archived_receipts(r4, synthetic)
    _require(outer["status"] == "stage_failed" and outer["trigger"] == "rank_failure"
             and outer["amendment_id"] == final["amendment_id"] == AMENDED_OPTION_R4_OPT_AMENDMENT_ID
             and outer["manifest_sha256"] == r4["manifest_sha256"]
             and outer["archived_prior_attempts"] == m["archived_prior_attempts"][:3]
             and len({r["campaign_id"] for r in (*previous, outer, m)}) == 5
             and outer.get("expected_gpu_uuid_sha256s") == m.get("expected_gpu_uuid_sha256s")
             and outer["idle_reservation_adjustment"] == final["idle_reservation_adjustment"] == _idle_adjustment()
             and final["final_reconciled_gpu_h"] == r4["final_reconciled_gpu_h"] == final["exclusive_reservation_gpu_h"]
             and final["archived_prior_debit_gpu_h"] == str(AMENDED_OPTION_R4_OPT_ARCHIVED_PRIOR_DEBIT_GPU_H)
             and final["combined_c2c_gross_gpu_h"] == str(AMENDED_OPTION_R5_OPT_B12_SYMM_ARCHIVED_PRIOR_DEBIT_GPU_H)
             and final["final_cumulative_gpu_h"] == str(AMENDED_OPTION_R5_OPT_B12_SYMM_EFFECTIVE_CARRY_IN_GPU_H)
             and final["wall_source"] == "release_evidence", "Invalid C2c Run-4 linkage or debit")
    marker = _archived_consumption_marker(r4, outer, "option_r4_opt")
    historical = _read_record(_file(marker["manifest_path"]), r4["manifest_sha256"])
    _require(historical["out_dir"] == r4["prior_out_dir"] and all(historical[k] == outer[k] for k in
             ("amendment_id", "campaign_id", "job_id", "lease_path", "archived_prior_attempts", "cpu_certificate_sha256",
              "implementation_files_sha256", "inference_config", "consumption_marker_path")),
             "Invalid archived Run-4 manifest")
    evidence = _read_release_evidence(r4["release_evidence_path"], outer["job_id"], "scheduleurm",
                                      r4["release_evidence_file_sha256"])
    _require(evidence["evidence_sha256"] == final["release_evidence_sha256"] == r4["release_evidence_sha256"]
             and evidence["exclusive_reservation_seconds"] == final["exclusive_reservation_seconds"]
             and (synthetic or (evidence.get("gpu_idle_verified") is True
                                and _covers_gpus(evidence.get("idle_gpu_indices"), (0, 1)))),
             "Invalid Run-4 authoritative release evidence")

    out = Path(r4["prior_out_dir"])
    for cell in _CELLS:
        _unused(runner._checkpoint(out, cell))
    _unused(runner._artifact(out, "G", "gpu_hours"))
    stages = outer["stages"]
    _require(outer["no_successful_publication_for_aborted_stage"] is True and len(stages) == 1
             and stages[0]["cell"] == "H" and stages[0]["stage"] == "canary"
             and stages[0]["published_success"] is False and stages[0]["status"] == "failed"
             and stages[0]["inner_status"] == "completed", "Invalid Run-4 H canary stop")
    receipt, report, key = _archived_quarantine(r4, outer, "Run-4")
    ledger = _read_record(_file(r4["h_ledger_path"]), r4["h_ledger_file_sha256"])
    for record in (receipt, ledger):
        _require(proto.verify_c2c_receipt(record, key) and record["synthetic"] is synthetic,
                 "Invalid Run-4 H authentication")
        _binding(record, outer, "H")
    _require(receipt["stage"] == "canary" and receipt["repricing_passed"] is False
             and receipt["canary_equivalence_passed"] is False
             and proto._eq_int(receipt["canary_equivalence_mismatch_count"], 1)
             and receipt["lease_id"] == outer["lease_id"] and receipt["launch_manifest_sha256"] == r4["manifest_sha256"]
             and all(report.get(k) == v for k, v in receipt.items() if k not in ("receipt_sha256", "hmac_sha256")),
             "Invalid Run-4 quarantined H canary veto")
    events = ledger["events"]
    _require([(e["stage"], e["status"]) for e in events] == [("canary", "completed")]
             and ledger["ledger_id"] == receipt["ledger_id"] and ledger["hardware_profile"] == receipt["hardware_profile"]
             and events[0]["metadata"]["receipt_sha256"] == report["receipt_file_sha256"]
             == r4["quarantined_h_canary_receipt_file_sha256"]
             and all(receipt.get(k) == v for k, v in events[0]["metadata"].items() if k != "receipt_sha256"),
             "Invalid Run-4 completed H ledger")


def build_c2c_launch_manifest(*, out_dir, datasets_dir, lease_path, job_id, registry_dir=None,
                              campaign_id=None, host=None, world_size=2, gpu_indices=None,
                              model=None, parent_ledger=None, source_adapters=None, synthetic=False,
                              amendment=None, prior_out_dir=None, prior_lease_path=None,
                              prior_run2_out_dir=None, prior_run2_lease_path=None, consumption_marker=None,
                              prior_run3_out_dir=None, prior_run3_lease_path=None, expected_gpu_uuid_sha256s=None,
                              prior_run4_out_dir=None, prior_run4_lease_path=None,
                              shutdown_margin_seconds=30., kill_timeout_seconds=5.,
                              external_release_allowance_seconds=90., clock_poll_uncertainty_seconds=10.,
                              caps=None, gross_hard_cap_gpu_h=None, cumulative_ceiling_gpu_h=None):
    """Return JSON-ready fields. Building the manifest never installs the launch pin."""
    out, datasets = _path(out_dir), _path(datasets_dir)
    certificate = _file(datasets / proto.ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
    single_use = _AMENDMENTS.get(amendment) in _SINGLE_USE
    r5 = amendment == "option_r5_opt_b12_symm"
    through_r3 = r5 or amendment == "option_r4_opt"
    _require(amendment in _AMENDMENTS
             and all((p is not None) == bool(amendment) for p in (prior_out_dir, prior_lease_path))
             and all((p is not None) == single_use for p in (prior_run2_out_dir, prior_run2_lease_path))
             and all((p is not None) == through_r3 for p in (prior_run3_out_dir, prior_run3_lease_path))
             and all((p is not None) == r5 for p in (prior_run4_out_dir, prior_run4_lease_path))
             and (through_r3 or expected_gpu_uuid_sha256s is None)
             and (single_use or consumption_marker is None),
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
        if single_use:
            out2 = _path(prior_run2_out_dir)
            attempts = [run1, _run2_attempt(out1, out2, _path(prior_run2_lease_path), synthetic)]
            if through_r3:
                out3 = _path(prior_run3_out_dir)
                attempts.append(_run3_attempt(out2, out3, _path(prior_run3_lease_path), synthetic))
                manifest.update(idle_reservation_adjustment=_idle_adjustment(),
                                decoder_helper_files_sha256=proto.current_c2c_decoder_helper_files_sha256(),
                                inference_config=deepcopy(proto.C2C_INFERENCE_CONFIG))
                if expected_gpu_uuid_sha256s is not None:
                    manifest["expected_gpu_uuid_sha256s"] = sorted(expected_gpu_uuid_sha256s)
            if r5:
                attempts.append(_run4_attempt(out3, _path(prior_run4_out_dir), _path(prior_run4_lease_path), synthetic))
                manifest["external_planning_reserves"] = _r5_external_planning_reserves()
            if consumption_marker is None:
                consumption_marker = _archive_marker(manifest["amendment_id"], [r["prior_out_dir"] for r in attempts])
            manifest.update(archived_prior_attempts=attempts, combined_gross_hard_cap_gpu_h=str(budget.combined),
                            expected_gpu_model=AMENDED_OPTION_B2_EXPECTED_GPU_MODEL,
                            authorized_stage_sequence=[list(pair) for pair in AUTHORIZED_STAGE_SEQUENCE],
                            timing_reserves=dict(shutdown_margin_seconds=shutdown_margin_seconds,
                                                 kill_timeout_seconds=kill_timeout_seconds),
                            launcher_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                            consumption_marker_path=str(_path(consumption_marker)))
            if r5:
                manifest["timing_reserves"].update(external_release_allowance_seconds=external_release_allowance_seconds,
                                                   clock_poll_uncertainty_seconds=clock_poll_uncertainty_seconds)
                manifest.update(_r5_timing(manifest))
                _check_budget(manifest, synthetic)
            _check_archive_bindings(manifest, synthetic)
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
    if amendment == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
        _require(manifest.get("idle_reservation_adjustment") == _idle_adjustment(),
                 "Inconsistent R4-OPT idle reservation adjustment")
    if amendment == _R5:
        _require(all(manifest.get(k) == v for k, v in _r5_accounting_adjustments().items())
                 and AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H + gross <= budget.combined
                 and AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_CARRY_IN_GPU_H + gross <= ceiling,
                 "Inconsistent R5 planning reserves or budget")
    if amendment in _SINGLE_USE or "combined_gross_hard_cap_gpu_h" in manifest:
        _require(manifest.get("combined_gross_hard_cap_gpu_h") == str(budget.combined),
                 "Unapproved C2c combined allocation")
    _require(manifest["carry_in_gpu_h"] == str(RATIFIED_CARRY_IN_GPU_H)
             and manifest.get("archived_prior_debit_gpu_h", "0") == str(prior)
             and manifest.get("effective_carry_in_gpu_h", str(RATIFIED_CARRY_IN_GPU_H)) == str(effective)
             and gross <= budget.gross and prior + gross <= budget.combined
             and (synthetic or not amendment or gross == budget.gross)
             and effective + gross <= ceiling <= budget.ceiling
             and (synthetic or amendment not in _SINGLE_USE
                  or (manifest["gross_hard_cap_gpu_h"] == str(budget.gross)
                      and manifest["cumulative_ceiling_gpu_h"] == str(budget.ceiling))),
             "Unapproved C2c allocation budget")
    caps = manifest["caps"]
    _require(set(caps) == set(_CELLS) and (synthetic or caps == budget.caps),
             "Unapproved C2c stage caps")
    total = Decimal(0)
    for cell, row in caps.items():
        _require(set(_STAGES) <= row.keys() <= {*_STAGES, "total"}, "Invalid C2c stages")
        if amendment == _R5:
            _require(all(_amount(value) <= _amount(budget.caps[cell][k]) for k, value in row.items()),
                     "Unapproved R5 stage or arm cap")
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
    if m.get("amendment_id") in _SINGLE_USE:
        _check_archive_bindings(m, synthetic)
    elif m.get("amendment_id") == AMENDED_OPTION_A_AMENDMENT_ID:
        prior = m["archived_prior_attempt"]
        old_out, old_lease = _resolved(prior["prior_out_dir"]), _resolved(prior["prior_lease_path"])
        _require(old_out != out and old_lease != lease and prior["task_id"] != m["job_id"]
                 and prior["final_reconciled_gpu_h"] == str(ARCHIVED_RUN1_DEBIT_GPU_H)
                 and (synthetic or prior == _prior_attempt(old_out, old_lease, False)),
                 "Invalid C2c Run-1 binding or reused allocation")
    else:
        _require("archived_prior_attempt" not in m, "Unexpected C2c Run-1 binding")
    if m.get("amendment_id") not in _SINGLE_USE:
        _require("archived_prior_attempts" not in m and "consumption_marker_path" not in m,
                 "Unexpected C2c Option B2 binding")
    _require(lease not in (out / OUTER_KEY, out / _RUNNING, out / OUTER_RECEIPT, out / POST_RELEASE_RECEIPT)
             and not lease.is_relative_to(out / _QUARANTINE), "Overlapping lease")
    cert = _file(datasets / proto.ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
    digest = sha256(cert.read_bytes()).hexdigest()
    files = proto.current_c2c_implementation_files_sha256()
    _require(m["implementation_files_sha256"] == files and len(files) == 29 and m["cpu_certificate_sha256"] == digest,
             "C2c certificate or implementation changed")
    if not synthetic:
        if m.get("amendment_id") == _R5:
            _require(PUBLISHED_C2C_R5_CERTIFICATE_SHA256 is not None
                     and digest == PUBLISHED_C2C_R5_CERTIFICATE_SHA256
                     and digest not in (PUBLISHED_C2C_R3_CERTIFICATE_SHA256, PUBLISHED_C2C_R4_CERTIFICATE_SHA256)
                     and runner._file_digest(_file(runner._PUBLISHED_C2C_CERTIFICATE)) == digest,
                     "R5-OPT-B12-SYMM requires a pinned, published R5 CPU certificate")
        elif m.get("amendment_id") == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
            preserved = runner._PUBLISHED_C2C_CERTIFICATE.with_name("xpsr96_route_c_c2c_r4_cpu_certificate.json")
            published = preserved if preserved.exists() else runner._PUBLISHED_C2C_CERTIFICATE
            _require(PUBLISHED_C2C_R4_CERTIFICATE_SHA256 is not None
                     and digest == PUBLISHED_C2C_R4_CERTIFICATE_SHA256 != PUBLISHED_C2C_R3_CERTIFICATE_SHA256
                     and runner._file_digest(_file(published)) == digest,
                     "R4-OPT requires a pinned, published R4 CPU certificate")
        else:
            _require(digest == PUBLISHED_C2C_R3_CERTIFICATE_SHA256, "C2c certificate or implementation changed")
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
    if amendment_id in _SINGLE_USE:
        fields["combined_gross_hard_cap_gpu_h"] = budget.combined
    if amendment_id == _R5:
        planning_prior = AMENDED_OPTION_R5_OPT_B12_SYMM_PLANNING_PRIOR_DEBIT_GPU_H
        planning_combined = planning_prior + debit
        planning_cumulative = _round(RATIFIED_CARRY_IN_GPU_H + planning_combined)
        fields.update(planning_archived_prior_debit_gpu_h=planning_prior,
                      planning_combined_c2c_gross_gpu_h=planning_combined,
                      planning_cumulative_gpu_h=planning_cumulative,
                      within_planning_combined_gross_cap=planning_combined <= budget.combined,
                      within_planning_cumulative_ceiling=planning_cumulative <= ceiling)
    return fields


def _json_amounts(values):
    return {k: str(v) if isinstance(v, Decimal) else v for k, v in values.items()}


def _within_limits(record):
    planning = record.get("amendment_id") == _R5 or "planning_archived_prior_debit_gpu_h" in record
    return (record["within_gross_cap"] is True and record["within_cumulative_ceiling"] is True
            and record.get("within_combined_gross_cap", True) is True
            and record.get("within_planning_combined_gross_cap", not planning) is True
            and record.get("within_planning_cumulative_ceiling", not planning) is True)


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
    if manifest.get("amendment_id") == _R5:
        _require(record.get("inference_config") == manifest.get("inference_config") == proto.C2C_INFERENCE_CONFIG,
                 "Changed R5 inference configuration")


def _capture_event(entry, event):
    _require(entry["stage"] == event["stage"], "Unexpected inner stage")
    _amount(event["pre_reservation_validation_seconds"])
    if event["status"] != "reserved":
        _amount(event["wall_seconds"])
    entry.update(inner_status=event["status"], gpu_hours_exact=str(_amount(event["gpu_hours_exact"])),
                 pre_reservation_validation_seconds=event["pre_reservation_validation_seconds"])
    if "wall_seconds" in event:
        entry["wall_seconds"] = event["wall_seconds"]


def _check_zeros(record, *, replay=False):
    if replay or "canary_replay_version" in record:
        _require(not proto._has_legacy_r4_equivalence_fields(record) and proto._passed_canary_checks(record),
                 "Failed R5 canary replay or legacy equivalence evidence")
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
    if manifest.get("amendment_id") in _SINGLE_USE:
        model = manifest["expected_gpu_model"]
        _require(all(model in (cards[i][1] or "") for i in leased), f"C2c requires {model} on every leased GPU")
    assigned = [ids[i] for i in leased]
    if manifest.get("expected_gpu_uuid_sha256s") is not None:
        _require(sorted(sha256(uuid.encode("ascii")).hexdigest() for uuid in assigned)
                 == manifest["expected_gpu_uuid_sha256s"], "Leased GPU identity differs from manifest")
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


def _canary_forecast(cell, receipt, meta, manifest, synthetic):
    replay = (manifest.get("amendment_id") == _R5
              or any("canary_replay_version" in r for r in (receipt, meta)))
    for record in (receipt, meta):
        _check_zeros(record, replay=replay)
    if replay:
        _require(all(r.get("synthetic", synthetic) is synthetic for r in (receipt, meta))
                 and all(receipt.get(k) == meta.get(k) for k in receipt.keys() | meta.keys()
                         if k.startswith("canary_replay_") or k in ("audit_seconds", "adapter_sha256")),
                 "R5 canary replay differs from ledger")
    costs = {}
    for stage in ("train", "train_audit"):
        key = stage + "_proj_gpu_h"
        costs[stage] = _amount(receipt[key], positive=not synthetic)
        _require(costs[stage] == _amount(meta[key]), "Canary projection differs from ledger")
    if (replay or manifest.get("amendment_id") == AMENDED_OPTION_R4_OPT_AMENDMENT_ID
            or any(k + "_admit_gpu_h_exact" in r for k in costs for r in (receipt, meta))):
        if not replay:
            _require(all(r.get("canary_equivalence_passed") is True
                         and proto._eq_int(r.get("canary_equivalence_mismatch_count"), 0)
                         and proto._eq_int(r.get("reference_audit_integrity_errors"), 0) for r in (receipt, meta)),
                     "Failed historical C2c canary equivalence or integrity")
        stressed = proto.compute_stressed_c2c_repricing(
            cell, raw_canary_gpu_h=receipt["live_projected_gpu_h"]["canary"],
            raw_train_gpu_h=costs["train"], raw_train_audit_gpu_h=costs["train_audit"], synthetic=synthetic)
        for stage in ((*_STAGES, "total") if replay else costs):
            key = stage + "_admit_gpu_h_exact"
            _require(receipt.get(key) == meta.get(key) == stressed[key], "Incorrect stressed C2c admission charge")
            if stage in costs:
                costs[stage] = stressed[stage]
        if replay:
            row = manifest["caps"][cell]
            _require(stressed["canary"] <= _amount(row["canary"]) and stressed["total"] <= _arm_limit(row),
                     "Canary projection exceeds stage cap or arm total")
    _require(all(cost <= _amount(manifest["caps"][cell][k]) for k, cost in costs.items()),
             "Canary projection exceeds stage cap")
    return costs


def _settled_amount(state, manifest, cell):
    settled = _amount(state["total_spent_exact"])
    if manifest.get("amendment_id") == _R5:
        row = manifest["caps"][cell]
        charges = {e["stage"]: _amount(e["gpu_hours_exact"]) for e in state["events"]}
        _require(sum(charges.values()) == settled and all(v <= _amount(row[k]) for k, v in charges.items()),
                 "Inconsistent R5 settled balance or stage cap")
    return settled


def verify_dual_canary_receipts_for_training(out_dir, *, manifest, gross_elapsed_seconds, synthetic=False,
                                             remaining_stages=None, shutdown_margin_seconds=0,
                                             kill_timeout_seconds=0, manifest_sha256=None, lease_id=None,
                                             external_release_allowance_seconds=0, clock_poll_uncertainty_seconds=0):
    """Reprice the unsettled suffix against both arms and the live allocation."""
    out = _path(out_dir)
    remaining = AUTHORIZED_STAGE_SEQUENCE[2:] if remaining_stages is None else tuple(remaining_stages)
    index = len(AUTHORIZED_STAGE_SEQUENCE) - len(remaining)
    _require(index >= 2 and remaining and remaining == AUTHORIZED_STAGE_SEQUENCE[index:],
             "Invalid remaining training and audit stages")
    profiles, projected, inner = [], Decimal(0), Decimal(0)
    r5 = manifest.get("amendment_id") == _R5
    reserves = dict(shutdown_margin_seconds=shutdown_margin_seconds, kill_timeout_seconds=kill_timeout_seconds,
                    external_release_allowance_seconds=external_release_allowance_seconds,
                    clock_poll_uncertainty_seconds=clock_poll_uncertainty_seconds)
    try:
        if r5:
            _check_budget(manifest, synthetic)
            _require(all(manifest.get(k) == v for k, v in _r5_timing(manifest).items()),
                     "Changed R5 stop trigger")
            for key, value in manifest["timing_reserves"].items():
                minimum = _amount(value)
                reserves[key] = _amount(reserves[key]) or minimum
                _require(reserves[key] == minimum if key in _B2_RESERVES else reserves[key] >= minimum,
                         "R5 timing reserves differ from manifest")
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
            if not synthetic or (r5 and (manifest_sha256 is not None or lease_id is not None)):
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
            costs = _canary_forecast(cell, receipt, meta, manifest, synthetic)
            settled = _settled_amount(state, manifest, cell)
            inner += settled
            outstanding = sum(cost for stage, cost in costs.items() if (cell, stage) in remaining)
            _require(settled + outstanding <= _arm_limit(row), f"{cell} arm exceeds remaining allocation")
            projected += outstanding
        _require(profiles[0] == profiles[1] and (synthetic or all(
            profiles[0][k] == manifest[k] for k in ("gpu_indices", "host"))), "Unmatched canary hardware")
        if not synthetic and "expected_gpu_uuid_sha256s" in manifest:
            _require(profiles[0]["gpu_uuid_sha256s"] == manifest["expected_gpu_uuid_sha256s"],
                     "Canary GPU identities differ from manifest")
        spent = max(_hours(_amount(gross_elapsed_seconds), manifest["world_size"]), _round(inner))
        gross = _amount(manifest["gross_hard_cap_gpu_h"])
        _require(spent + projected <= gross,
                 "Combined canary projection exceeds remaining gross allocation")
        # Each projection already includes its settlement margin. Reserve shutdown once.
        seconds_per_hour = Decimal(3600) / manifest["world_size"]
        usable = gross * seconds_per_hour - _effective_reserve(**reserves)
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


def _task_interval(task, job_id):
    _require(_terminal_task(task, job_id), "Expected terminal scheduler task")
    start, end = _amount(task.get("started_at")), _amount(task.get("finished_at"))
    _require(end > start, "Expected positive scheduler task wall")
    return start, end


def _scheduler_wall_seconds(scheduler_kind, job_id, scheduler_path):
    """Require one unambiguous, positive allocation duration after release."""
    if scheduler_kind == "slurm":
        output = _scheduler_output(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "ElapsedRaw"])
        return _amount(output.strip(), positive=True)
    _require(scheduler_kind == "scheduleurm", "Unknown scheduler")
    task = _scheduleurm(Path(scheduler_path or _SCHEDULEURM).expanduser(), "show", job_id)
    start, end = _task_interval(task, job_id)
    return end - start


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


def _scheduler_queues(script, state_path):
    if state_path is not None:
        return [Path(state_path).expanduser()]
    queues = []
    configured = os.environ.get("SCHEDULER_STATE_FILE")
    if configured:
        queues.append(Path(configured).expanduser())
    if script.name == "scheduler.py" or script.resolve() == _SCHEDULEURM.resolve():
        queues.append(Path.home() / ".claude" / "scheduler" / "queue.json")
    queues.append(script.parent / "queue.json")
    return list(dict.fromkeys(queues))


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
            for queue in _scheduler_queues(script, state_path):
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
                    args = _stage_argv(manifest, path, cell, stage, synthetic)
                    if synthetic and manifest.get("amendment_id") == _R5:
                        rc = runner.main(args, synthetic_allocation=(ready["lease_id"], digest))
                    else:
                        rc = runner.main(args)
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
        self.marker_path = self.expected_job_id = self.amendment = None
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
        # A failed CLI parse can also leave us without an independent destination.
        if out_dir is None:
            out_dir = _resolved(_read_record(Path(manifest_path).expanduser())["out_dir"])
        self.out = _path(out_dir)
        if self.body.get("amendment_id") in _SINGLE_USE:
            _require(not any((p / OUTER_RECEIPT).is_file() for p in self.out.parents),
                     "C2c destination inside a historical archive")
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
            if self.marker_path is None and (
                    header.get("amendment_id") == AMENDED_OPTION_A_AMENDMENT_ID
                    or header.get("archived_prior_debit_gpu_h") == str(ARCHIVED_RUN1_DEBIT_GPU_H)):
                self.set_option_a_limits()
            self.read_identity(header)
            if self.marker_path is not None and not self.synthetic:
                _require(allocation_start_epoch is not None, "C2c requires --allocation-start-epoch")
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
        if self.marker_path is not None:
            # Only a pinned manifest may supply a job ID or override allocation limits.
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

    def set_single_use_limits(self, amendment_id, expected_job_id):
        self.expected_job_id = _trusted_scheduler_job_id(expected_job_id)
        _require(self.synthetic or self.expected_job_id is not None, "C2c requires a trusted scheduler job ID")
        budget = _budget(amendment_id)
        self.body.update(amendment_id=amendment_id, job_id=self.expected_job_id,
                         archived_prior_debit_gpu_h=str(budget.archived),
                         effective_carry_in_gpu_h=str(RATIFIED_CARRY_IN_GPU_H + budget.archived),
                         gross_hard_cap_gpu_h=str(budget.gross), combined_gross_hard_cap_gpu_h=str(budget.combined),
                         cumulative_ceiling_gpu_h=str(budget.ceiling))
        if amendment_id == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
            self.body["idle_reservation_adjustment"] = _idle_adjustment()
        if amendment_id == _R5:
            self.body.update(_r5_accounting_adjustments(), timing_reserves=dict(_R5_RESERVES))
            self.body.update(_r5_timing(self.body))

    def consume_early(self, manifest_path, pin_path, supplied, out_dir, header):
        amendment_id = self.body["amendment_id"]
        label = _SINGLE_USE[amendment_id]
        manifest = Path(manifest_path).expanduser().absolute() if manifest_path is not None else None
        pin = Path(pin_path).expanduser().absolute()
        if out_dir is None and header and isinstance(header.get("out_dir"), str):
            out_dir = header.get("out_dir")
        out = None if out_dir is None else os.path.abspath(os.path.expanduser(out_dir))

        def independent(path):
            _require(path not in (manifest, pin, runner._LAUNCH_PIN)
                     and (out is None or not path.is_relative_to(out))
                     and not any((parent / OUTER_RECEIPT).is_file() for parent in path.parents),
                     f"Expected an independent {label} marker outside campaign outputs")

        # A matching basename cannot redirect consumption away from the archive.
        header_id = header.get("amendment_id") if header else None
        marker = _header_marker(header, amendment_id) or supplied
        if supplied is None and header_id == amendment_id:
            marker = marker or header.get("consumption_marker_path")
            if amendment_id == AMENDED_OPTION_B2_AMENDMENT_ID:
                _require(str(marker) == header.get("consumption_marker_path"), "Non-canonical Option B2 consumption marker")
        _require(marker, f"{label} requires an independent consumption marker and amendment")
        marker = _path(marker)
        independent(marker)
        marker.parent.mkdir(parents=True, exist_ok=True)
        fields = {k: self.body[k] for k in ("protocol", "amendment_id", "job_id", "owner_pid", "alloc_start_utc",
                                             "alloc_start_epoch", "archived_prior_debit_gpu_h", "gross_hard_cap_gpu_h",
                                             "combined_gross_hard_cap_gpu_h", "cumulative_ceiling_gpu_h")}
        _publish_once(marker, dict(fields, out_dir=out, manifest_path=manifest and str(manifest), pin_path=str(pin)))
        self.marker_path = marker
        _require(header is None or header_id == amendment_id, "C2c amendment differs from launch declaration")
        _require(supplied is not None and _AMENDMENTS.get(self.amendment) == amendment_id,
                 f"{label} requires an independent consumption marker and amendment")
        _require(_path(supplied) == marker, f"Missing or mismatched preflight {label} consumption marker")

    def record_marker(self):
        marker = self.marker_path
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
        if amendment in _SINGLE_USE:
            _require(self.marker_path == Path(m["consumption_marker_path"]),
                     f"Missing or mismatched preflight {_SINGLE_USE[amendment]} consumption marker")
            if amendment in (AMENDED_OPTION_R4_OPT_AMENDMENT_ID, _R5):
                if amendment == _R5:
                    _authenticate_r5_opt_b12_symm_archives(m, self.synthetic)
                    self.body.update(timing_reserves=m["timing_reserves"], **_r5_timing(m))
                else:
                    _authenticate_r4_opt_archives(m, self.synthetic)
                self.body.update({k: m[k] for k in ("decoder_helper_files_sha256", "inference_config",
                                                    "expected_gpu_model", "expected_gpu_uuid_sha256s") if k in m})
            else:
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
                  probe_timeout, signal_kill_timeout, reap_timeout,
                  external_release_allowance_seconds=90., clock_poll_uncertainty_seconds=10.):
        m, digest = self.manifest, self.body["manifest_sha256"]
        reserves = dict(shutdown_margin_seconds=margin, kill_timeout_seconds=kill_timeout)
        if m.get("amendment_id") == _R5:
            reserves.update(external_release_allowance_seconds=external_release_allowance_seconds,
                            clock_poll_uncertainty_seconds=clock_poll_uncertainty_seconds)
            _require(poll_interval <= clock_poll_uncertainty_seconds, "Polling exceeds R5 clock allowance")
        if m.get("amendment_id") in _SINGLE_USE:
            _require(m["timing_reserves"] == reserves, "C2c timing reserves differ from manifest")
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
        self.gross_deadline = gross - _effective_reserve(**reserves)
        self.body.update(gross_cap_seconds=str(gross), gross_deadline_seconds=str(self.gross_deadline), **reserves)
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

    def _check_h_to_g_admission(self):
        m = self.manifest
        spent = max(_hours(_amount(self.allocation_elapsed()), m["world_size"]), self.totals["H"])
        g_train_floor = Decimal(0) if self.synthetic else proto.C2C_R3_CPU_TRAIN_ANCHOR_GPU_H["G"]
        required = spent + self._h_canary_outstanding + g_train_floor
        _require(required <= _amount(m["gross_hard_cap_gpu_h"])
                 and required * Decimal(3600) / m["world_size"] <= _amount(m["external_stop_trigger_seconds"]),
                 "H forecast and G training floor exceed usable watchdog allowance before G canary")

    def authenticate(self, cell, stage):
        m = self.manifest
        ledger = _ledger(self.out, cell, m, self.synthetic)
        state = ledger.verify_no_overruns()
        _binding(state, m, cell)
        self.totals[cell] = _settled_amount(state, m, cell)
        event = state["events"][-1]
        _capture_event(self.active, event)
        receipt = runner._read_receipt(self.out, cell, stage, ledger, state)
        _binding(receipt, m, cell)
        _require(receipt["synthetic"] is self.synthetic
                 and _amount(event["gpu_hours_exact"]) <= _amount(m["caps"][cell][stage])
                 and proto._clean_counters(receipt) and proto._clean_counters(event),
                 "Invalid stage integrity or charge")
        if not self.synthetic or m.get("amendment_id") == _R5:
            _require(receipt["lease_id"] == self.lease["lease_id"]
                     and receipt["launch_manifest_sha256"] == self.body["manifest_sha256"],
                     "Stage belongs to another allocation")
        if stage == "canary":
            if m.get("amendment_id") == _R5:
                forecast = _canary_forecast(cell, receipt, event["metadata"], m, self.synthetic)
                outstanding = sum(forecast.values())
                _require(self.totals[cell] + outstanding <= _arm_limit(m["caps"][cell]),
                         f"{cell} arm exceeds remaining allocation")
                if cell == "H":
                    self._h_canary_outstanding = outstanding
                    self._check_h_to_g_admission()
            else:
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
        # The allocation clock separately reserves end-to-end shutdown and release.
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
            elif cell == "G" and m.get("amendment_id") == _R5:
                self._check_h_to_g_admission()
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


def _post_release_balance(outer, seconds, exclusive=None):
    wall = _hours(seconds, outer["world_size"])
    debit = max(_amount(outer["reconciled_gpu_h"]), wall)
    if outer.get("amendment_id") == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
        _require(exclusive is not None and outer.get("idle_reservation_adjustment") == _idle_adjustment(),
                 "R4-OPT requires the full reservation interval and historical idle adjustment")
    if outer.get("amendment_id") == _R5:
        _require((exclusive is not None or outer["lease_id"] is None)
                 and all(outer.get(k) == v for k, v in _r5_accounting_adjustments().items()),
                 "R5 requires an exclusive interval and unchanged accounting adjustments")
    if exclusive is not None:
        reserved = _hours(exclusive, outer["world_size"])
        debit = max(debit, reserved)
    fields = _receipt_balance(outer, debit)
    if exclusive is not None:
        fields.update(exclusive_reservation_seconds=str(exclusive), exclusive_reservation_gpu_h=str(reserved))
    if outer.get("amendment_id") == AMENDED_OPTION_R4_OPT_AMENDMENT_ID:
        fields["idle_reservation_adjustment"] = _idle_adjustment()
    if outer.get("amendment_id") == _R5:
        fields.update(_r5_accounting_adjustments())
    fields.update(scheduler_wall_gpu_h=str(wall), final_reconciled_gpu_h=str(debit),
                  final_cumulative_gpu_h=fields.pop("reconciled_cumulative_gpu_h"),
                  carry_in_gpu_h=outer["carry_in_gpu_h"], gross_hard_cap_gpu_h=outer["gross_hard_cap_gpu_h"],
                  cumulative_ceiling_gpu_h=outer["cumulative_ceiling_gpu_h"])
    return fields


def _check_r5_release_interval(outer, start, released, exclusive):
    controller_start, worker_start = _amount(start), _amount(outer["allocation_start_epoch"])
    end = _amount(released)
    _require(controller_start <= worker_start, "Controller reservation start postdates worker allocation start")
    _require(end >= _amount(outer["alloc_end_epoch"]), "Authoritative release predates outer allocation end")
    _require(exclusive >= end - min(controller_start, worker_start), "Incomplete R5 exclusive reservation interval")


def _verified_post_release(out, outer):
    final = _read_record(_file(out / POST_RELEASE_RECEIPT))
    _require(proto.verify_c2c_receipt(final, _file(out / OUTER_KEY)) and final.get("sealed") is True
             and final.get("outer_receipt_sha256") == outer["receipt_sha256"]
             and final.get("outer_reconciled_gpu_h") == outer["reconciled_gpu_h"]
             and final.get("amendment_id") == outer.get("amendment_id")
             and (outer.get("job_id") is None or final.get("job_id") == outer["job_id"])
             and all(final.get(k) == outer[k] for k in ("lease_id", "world_size", "synthetic")),
             "Invalid or over-budget post-release reconciliation")
    exclusive = final.get("exclusive_reservation_seconds")
    if exclusive is not None:
        exclusive = _amount(exclusive, positive=True)
    if outer.get("amendment_id") == _R5 and (not outer["synthetic"] or outer["lease_id"] is not None):
        _require(final.get("wall_source") == "release_evidence" and final.get("start_clock_gap_seconds") == "0"
                 and proto.valid_sha256(final.get("release_evidence_sha256")) and exclusive is not None,
                 "Missing R5 authoritative release")
        _check_r5_release_interval(outer, final.get("common_exclusive_start_epoch"),
                                   final.get("authoritative_released_at_epoch"), exclusive)
    balance = _post_release_balance(outer, _amount(final["allocation_wall_seconds"], positive=True), exclusive)
    _require(all(final.get(k) == v for k, v in balance.items()), "Invalid or over-budget post-release reconciliation")
    if outer.get("amendment_id") in _SINGLE_USE and (outer["lease_id"] is not None or outer["status"] == "completed"):
        _verify_released_lease(outer, final)
    return final


def verify_completed_c2c_campaign(out_dir, *, synthetic=False, campaign_registry_dir=None, require_post_release=False):
    """Check the completed TRAIN pair and final debit, including mandatory single-use release."""
    out = _path(out_dir)
    receipt = verify_outer_receipt(out)
    _require(receipt["status"] == "completed" and receipt["synthetic"] is synthetic and _within_limits(receipt),
             "C2c campaign did not complete within budget")
    _check_budget(receipt, synthetic)
    if receipt.get("amendment_id") == _R5:
        _require(receipt.get("inference_config") == proto.C2C_INFERENCE_CONFIG
                 and all(receipt.get(k) == v for k, v in _r5_timing(receipt).items())
                 and receipt.get("gross_deadline_seconds") == receipt["external_stop_trigger_seconds"],
                 "Changed R5 inference or external stop policy")
    balance = _receipt_balance(receipt, _amount(receipt["reconciled_gpu_h"]))
    _require(_within_limits(balance) and all(receipt.get(k) == v for k, v in balance.items()),
             "C2c campaign did not complete within budget")
    if receipt.get("amendment_id") in _SINGLE_USE:
        require_post_release = True
    has_final = os.path.lexists(out / POST_RELEASE_RECEIPT)
    _require(has_final or not require_post_release, "Missing post-release reconciliation")
    if has_final:
        _require(_within_limits(_verified_post_release(out, receipt)), "Invalid or over-budget post-release reconciliation")
    pair = runner.evaluate_c2c_pair(out_dir=out, synthetic=synthetic, campaign_registry_dir=campaign_registry_dir)
    _require(pair["pair_integrity_passed"] is True and pair == receipt["pair_evaluation"],
             "C2c pair differs from the completed campaign")
    return pair


def _release_target(outer, job_id, lease_path, lease_id):
    if outer.get("job_id") is not None:
        _require(job_id is None or job_id == outer["job_id"], "Job ID differs from outer receipt")
        job_id = outer["job_id"]
    _require(isinstance(job_id, str) and job_id.strip(), "Missing scheduler job ID")
    if outer["lease_id"] is None:
        # The second spawn or acquire() itself can fail. The lease path may
        # belong to an entirely different job, even with both workers recorded.
        _require(outer["status"] != "completed" and not outer["stages"] and lease_id is None,
                 "Expected a failed preflight without a lease")
    else:
        _require(lease_path is not None and lease_id == outer["lease_id"]
                 and outer.get("lease_path") == str(_file(lease_path)), "Expected matching lease path and ID")
        lease = proto.JobLifetimeReservationSupervisor(lease_path).recover_after_restart()
        fields = ("job_id", "lease_id", "host", "gpu_indices", "owner_pid", "worker_pids")
        _require(lease and all(lease[k] == outer.get(k) for k in fields)
                 and len(lease["worker_pids"]) == len(lease["gpu_indices"]) == outer["world_size"],
                 "Outer receipt does not match reservation owner or workers")
    return job_id


def _covers_gpus(indices, expected):
    return (isinstance(indices, (tuple, list)) and bool(indices)
            and all(type(i) is int and i >= 0 for i in indices)
            and list(indices) == list(expected))


def _default_gpu_process_probe(gpu_indices):
    _require(gpu_indices, "Missing GPU indices for release verification")
    return _foreign_processes(gpu_indices, set())


def _require_idle(owner_pid, worker_pids, is_pid_alive, gpu_process_probe):
    pids = ([owner_pid] if owner_pid is not None else []) + list(worker_pids or ())
    alive = is_pid_alive or proto._posix_alive
    _require(all(alive(pid) is False for pid in pids), "Cannot finalize while owner or worker is alive")
    if gpu_process_probe is not None:
        _require(gpu_process_probe() == [], "Active compute processes on leased GPUs")


def _read_release_evidence(path, job_id, scheduler_kind, file_sha256=None):
    record = _read_record(_file(path), file_sha256)
    digest = record.pop("evidence_sha256", None)
    _require(digest == proto._digest(record) and record.get("job_id") == job_id
             and record.get("scheduler_kind") == scheduler_kind and record.get("released") is True,
             "Invalid or mismatched scheduler release evidence")
    return dict(record, evidence_sha256=digest)


def _reservation_start(task, start, marker, owned=None, reservation_start_epoch=None, ready_gate_path=None):
    starts = [start]
    gates = [gate for gate in (task.get("ready_gate_path"), ready_gate_path) if gate is not None]
    if gates:
        starts.extend(Decimal(_file(gate).stat().st_mtime_ns) * _NANO for gate in gates)
    if owned or marker is not None:
        # The reservation can predate the ready gate. Submission survives queue pruning.
        for value in ((owned or {}).get("created_at"), task.get("submitted_at")):
            if value is not None:
                starts.append(_amount(value))
    if reservation_start_epoch is not None:
        starts.append(_amount(reservation_start_epoch))
    return min(starts)


def _task_marker(task, reserve_until_file):
    marker = _path(reserve_until_file) if reserve_until_file is not None else None
    if task.get("reserve_until_file"):
        recorded = _path(task["reserve_until_file"])
        _require(marker is None or recorded == marker, "Mismatched reservation marker")
        return recorded
    return marker


def _live_release_floors(scheduler_kind, job_id, scheduler_path, state_path, reserve_until_file, evidence=None):
    if scheduler_kind != "scheduleurm":
        return _scheduler_wall_seconds(scheduler_kind, job_id, scheduler_path), None
    script = Path(scheduler_path or _SCHEDULEURM).expanduser()
    task = _scheduleurm(script, "show", job_id)
    start, end = _task_interval(task, job_id)
    marker = _task_marker(task, reserve_until_file)
    owned = _owned_reservation(script, state_path, task, marker, allow_successor=evidence is not None)
    if owned and not marker:
        marker = owned.get("until_file") or owned.get("reserve_until_file")
    reserve = _reservation_start(task, start, marker, owned)
    # A worker reconciling controller evidence can run long after release.
    released = [end]
    if marker:
        released.append(Decimal(_file(marker).stat().st_mtime_ns) * _NANO)
    if evidence is not None:
        released.append(_amount(evidence.get("authoritative_released_at_epoch", end)))
    elif not marker:
        released.append(_epoch())
    return end - start, max(released) - reserve


def finalize_post_release_reconciliation(out_dir, *, lease_path=None, lease_id=None, job_id=None,
                                         scheduler_kind=None, scheduler_path=None, state_path=None,
                                         reserve_until_file=None, is_pid_alive=None, is_allocation_active=None,
                                         allocation_wall_seconds=None, exclusive_reservation_seconds=None,
                                         release_evidence_path=None, gpu_process_probe=None):
    """Retire the local lease and sign the charge using controller evidence or live scheduler state."""
    out = _path(out_dir)
    outer = verify_outer_receipt(out)
    if release_evidence_path is not None and outer["lease_id"] is not None:
        if lease_path is None:
            lease_path = outer["lease_path"]
        if lease_id is None:
            lease_id = outer["lease_id"]
    job_id = _release_target(outer, job_id, lease_path, lease_id)
    if scheduler_kind is None:
        scheduleurm = release_evidence_path is not None or (job_id.startswith("t") and job_id[1:].isdigit())
        scheduler_kind = "scheduleurm" if scheduleurm else "slurm"
    _require(scheduler_kind in ("slurm", "scheduleurm"), "Unknown scheduler")
    r4 = outer.get("amendment_id") == AMENDED_OPTION_R4_OPT_AMENDMENT_ID
    r5 = outer.get("amendment_id") == _R5
    if r5:
        _require(release_evidence_path is not None or (outer["synthetic"] and outer["lease_id"] is None),
                 "Production and leased R5 runs require scheduler release evidence")
        balance = _receipt_balance(outer, _amount(outer["reconciled_gpu_h"]))
        _require(all(outer.get(k) == v for k, v in balance.items())
                 and all(outer.get(k) == v for k, v in _r5_accounting_adjustments().items()),
                 "Inconsistent R5 outer balance or planning reserves")
    evidence = None
    seconds = exclusive = None
    source = scheduler_kind
    if release_evidence_path is not None:
        evidence = _read_release_evidence(release_evidence_path, job_id, scheduler_kind)
        seconds = _amount(evidence.get("task_wall_seconds"), positive=True)
        exclusive = _amount(evidence.get("exclusive_reservation_seconds"), positive=True)
        _require(exclusive >= seconds and evidence.get("authoritative_released_at_utc"),
                 "Incomplete scheduler release evidence")
        if r5:
            _check_r5_release_interval(outer, evidence.get("reservation_start_epoch"),
                                       evidence.get("authoritative_released_at_epoch"), exclusive)
            if not outer["synthetic"]:
                expected_gpus = outer.get("gpu_indices") or list(range(outer["world_size"]))
                _require(evidence.get("gpu_idle_verified") is True
                         and _covers_gpus(evidence.get("idle_gpu_indices"), expected_gpus),
                         "R5 requires controller idle evidence for both GPUs")
        if (out / POST_RELEASE_RECEIPT).exists():
            final = _verified_post_release(out, outer)
            _require(final.get("release_evidence_sha256") == evidence["evidence_sha256"],
                     "Post-release receipt differs from release evidence")
            return final
        # This job's release was observed on the controller. A later node
        # occupant says nothing about this job and the worker needs no queue.
        source = "release_evidence"

        def active(job):
            return job != evidence["job_id"]
    else:
        _require(not r4 or lease_id is None, "Leased R4-OPT runs require scheduler release evidence")
        active = is_allocation_active or make_allocation_active_checker(
            scheduler_kind, scheduler_path=scheduler_path, state_path=state_path, reserve_until_file=reserve_until_file)
    # A controller Boolean alone says nothing about coverage. Use the full
    # authenticated allocation even if only the first worker started.
    if not outer["synthetic"] and (lease_id is not None or outer["worker_pids"]):
        indices = outer["gpu_indices"]
        _require(len(indices) == outer["world_size"] and _covers_gpus(indices, sorted(set(indices))),
                 "Invalid GPU indices in outer receipt")
        covered = (evidence is not None and evidence.get("gpu_idle_verified") is True
                   and _covers_gpus(evidence.get("idle_gpu_indices"), indices))
        if not covered and gpu_process_probe is None:
            gpu_process_probe = lambda: _default_gpu_process_probe(indices)
    if lease_id is not None:
        if gpu_process_probe is not None:
            _require(gpu_process_probe() == [], "Active compute processes on leased GPUs")
        lease = release_c2c_lease(lease_path, lease_id, scheduler_kind=scheduler_kind, is_pid_alive=is_pid_alive,
                                  is_allocation_active=active, resume_reconciliation=True)
        released_at_utc = lease["released_at_utc"]
    else:
        _require(active(job_id) is False, "Cannot reconcile while scheduler allocation is active or unknown")
        _require_idle(outer.get("owner_pid"), outer["worker_pids"], is_pid_alive, gpu_process_probe)
        released_at_utc = None

    # An injected liveness check establishes termination only. Use every
    # available duration floor, including explicit scheduler inputs on a worker.
    wall = _amount(allocation_wall_seconds, positive=True) if allocation_wall_seconds is not None else None
    paths_supplied = any(p is not None for p in (scheduler_path, state_path, reserve_until_file))
    if not outer["synthetic"] and (paths_supplied or evidence is None):
        isolated = (not paths_supplied and is_allocation_active is not None and wall is not None
                    and not (_SCHEDULEURM.is_file() if scheduler_kind == "scheduleurm" else shutil.which("sacct")))
        if isolated:
            _require(wall >= _amount(outer["continuous_allocation_seconds"]),
                     "Explicit wall is shorter than the observed allocation")
        else:
            wall_floor, reserve_floor = _live_release_floors(
                scheduler_kind, job_id, scheduler_path, state_path, reserve_until_file, evidence)
            seconds = max(seconds or Decimal(0), wall_floor)
            if reserve_floor is not None:
                exclusive = max(exclusive or Decimal(0), reserve_floor)
            _require(not r4 or exclusive is not None, "Missing authoritative exclusive reservation interval")
    if seconds is None:
        if wall is None:
            seconds = _scheduler_wall_seconds(scheduler_kind, job_id, scheduler_path)
        else:
            source = "explicit"
    if wall is not None:
        seconds = max(seconds or Decimal(0), wall)
    if exclusive_reservation_seconds is not None:
        exclusive = max(exclusive or Decimal(0), _amount(exclusive_reservation_seconds, positive=True))
    if exclusive is not None:
        exclusive = max(exclusive, seconds)
    return _seal_post_release(out, outer, job_id, released_at_utc, scheduler_kind, source, seconds, exclusive, evidence)


def _seal_post_release(out, outer, job_id, released_at_utc, scheduler_kind, source, seconds, exclusive, evidence):
    body = dict(protocol=proto.ROUTE_C_C2C_PROTOCOL, sealed=True, synthetic=outer["synthetic"],
                lease_id=outer["lease_id"], job_id=job_id, released_at_utc=released_at_utc,
                scheduler_kind=scheduler_kind, wall_source=source,
                allocation_wall_seconds=str(seconds), world_size=outer["world_size"],
                outer_receipt_sha256=outer["receipt_sha256"], outer_reconciled_gpu_h=outer["reconciled_gpu_h"],
                **_post_release_balance(outer, seconds, exclusive), **proto.C2C_PROVENANCE)
    if evidence is not None:
        body.update(release_evidence_sha256=evidence["evidence_sha256"],
                    authoritative_released_at_utc=evidence["authoritative_released_at_utc"])
        if outer.get("amendment_id") == _R5:
            body.update(common_exclusive_start_epoch=evidence["reservation_start_epoch"], start_clock_gap_seconds="0",
                        authoritative_released_at_epoch=evidence["authoritative_released_at_epoch"])
    signed = proto.sign_c2c_receipt(body, _file(out / OUTER_KEY))
    _publish_once(out / POST_RELEASE_RECEIPT, signed)
    return signed


def _owned_reservation(script, state_path, task, marker, *, allow_successor=False):
    """Bind the completion marker to the owner before making the node available."""
    job_id = task["id"]
    node = task.get("node") or task.get("last_node")
    owned = None
    queues = [q for q in _scheduler_queues(script, state_path) if state_path is not None or q.exists()]
    states = (_read_record(q) for q in queues)
    if allow_successor and not queues:
        states = [_scheduleurm(script, "status", "--json", "--readonly")]
    for state in states:
        if allow_successor:
            _require(isinstance(state.get("node_reservations"), list), "Missing scheduler reservation table")
        rows = state.get("tasks", [])
        if isinstance(rows, dict):
            rows = rows.values()
        for row in rows:
            if row["id"] == job_id:
                _require(_terminal_task(row, job_id), "Scheduler task is still active")
        for entry in state.get("node_reservations", []):
            path = entry.get("until_file") or entry.get("reserve_until_file")
            nodes = entry.get("nodes", [])
            if entry.get("owner_task_id") != job_id:
                _require((node not in nodes or (allow_successor and entry.get("owner_task_id")))
                         and (marker is None or str(marker) != path),
                         "Exclusive reservation belongs to another owner task")
                continue
            _require(owned is None and node in nodes and (marker is None or str(marker) == path),
                     "Mismatched scheduler owner, node or reservation marker")
            prefix = entry.get("signature_prefix")
            if prefix:
                _require(not any(r.get("status") in ("running", "launching", "queued")
                                 and str(r.get("signature") or "").startswith(prefix) for r in rows),
                         "Reservation still has active campaign tasks")
            owned = entry
    return owned


def _node_probes(task, host, gpu_indices, is_pid_alive, gpu_process_probe):
    node = task.get("node") or task.get("last_node")
    if (host or node) in (None, socket.gethostname()):
        if gpu_indices and gpu_process_probe is None:
            gpu_process_probe = lambda: _default_gpu_process_probe(gpu_indices)
        return is_pid_alive or proto._posix_alive, gpu_process_probe
    # On a separate controller, check the worker's PID namespace and physical
    # indices, without reading worker files.
    if is_pid_alive is not None and (gpu_process_probe is not None or not gpu_indices):
        return is_pid_alive, gpu_process_probe
    _require(node, "Missing scheduler node for termination probes")
    ssh = ["ssh", "-o", "BatchMode=yes", node]
    if host is not None:
        _require(_scheduler_output([*ssh, "hostname"]).strip() == host, "Wrong scheduler node")
    if is_pid_alive is None:
        live = {int(pid) for pid in _scheduler_output([*ssh, "ps", "-e", "-o", "pid="]).split()}
        _require(live, "Missing worker node process list")
        is_pid_alive = live.__contains__

    def processes():
        indices = ",".join(map(str, gpu_indices))
        output = _scheduler_output([*ssh, "nvidia-smi", "-i", indices, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"])
        return [int(pid) for pid in output.split()]

    return is_pid_alive, gpu_process_probe or (processes if gpu_indices else None)


def _reservation_marker(marker, marker_payload, job_id, idle_indices):
    """Publish after probing, or recover the job and GPU checks saved before release."""
    _require(marker != runner._LAUNCH_PIN, "Reservation completion cannot publish a launch pin")
    payload = marker_payload
    if payload is None:
        payload = dict(job_id=job_id, idle_gpu_indices=list(idle_indices)) if idle_indices else job_id + "\n"
    job_bound = isinstance(payload, dict) and payload.get("job_id") == job_id
    if isinstance(payload, dict):
        payload = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    _require(isinstance(payload, str) and payload.strip(), "Expected a nonempty reservation marker")
    if marker.exists():
        saved = _file(marker).read_text()
        if marker_payload is None and saved.strip() == job_id:
            return True, False
        _require(saved == payload, "Changed reservation marker")
        return job_bound or saved.strip() == job_id, marker_payload is None and bool(idle_indices)
    with proto.training.atomic_file(marker) as tmp:
        tmp.write_text(payload, encoding="utf-8")


def release_scheduler_reservation(*, job_id, evidence_path, scheduler_kind="scheduleurm", scheduler_path=None,
                                  state_path=None, reserve_until_file=None, marker_payload=None,
                                  reservation_start_epoch=None, ready_gate_path=None, owner_pid=None, worker_pids=(),
                                  is_pid_alive=None, gpu_process_probe=None, release_node_fn=None,
                                  is_allocation_active=None, host=None, gpu_indices=None, _synthetic_interval=None,
                                  _task_override=None, _clock_fn=None):
    """Controller step. Persist the observed end of this reservation without any worker keys."""
    path = _path(evidence_path)
    _require(scheduler_kind == "scheduleurm" and isinstance(job_id, str) and job_id.strip(),
             "Expected a scheduleurm job ID")
    _require(path != runner._LAUNCH_PIN, "Release evidence cannot publish a launch pin")
    if _synthetic_interval is None and (worker_pids or gpu_indices is not None):
        _require(_covers_gpus(gpu_indices, (0, 1)), "Controller must verify both GPUs 0 and 1")
    if path.exists():
        return _read_release_evidence(path, job_id, scheduler_kind)

    script = Path(scheduler_path or _SCHEDULEURM).expanduser()
    clock = _epoch if _clock_fn is None else _clock_fn
    if _synthetic_interval is None:
        task = _scheduleurm(script, "show", job_id) if _task_override is None else _task_override
        start, end = _task_interval(task, job_id)
    else:
        # Existing CPU rehearsals supply a task clock and an in-memory reservation.
        _require(release_node_fn is not None and is_allocation_active is not None, "Missing simulated scheduler")
        task, owned = {}, None
        start, end = _synthetic_interval
    marker = _task_marker(task, reserve_until_file)
    # An out-of-band owner's row may disappear as soon as its marker is written.
    # Keep its path and start beside the evidence for same-command crash recovery.
    locator = _path(path.with_name(path.name + ".owner.json"))
    saved_start = None
    if locator.exists():
        saved = _read_record(_file(locator))
        _require(saved["job_id"] == job_id, "Mismatched reservation owner")
        marker = _task_marker(saved, marker)
        saved_start = _amount(saved["reservation_start_epoch"])
    _require(marker not in (path, locator), "Release evidence must be independent of the reservation marker")
    previous_marker = marker is not None and marker.exists()
    idle_indices = gpu_indices
    job_marker = prior_gpu_check = False
    if previous_marker:
        job_marker, prior_gpu_check = _reservation_marker(marker, marker_payload, job_id, idle_indices)
    if _synthetic_interval is None:
        owned = _owned_reservation(script, state_path, task, marker, allow_successor=job_marker)
        needs_release = owned is not None
        if needs_release and marker is None:
            value = owned.get("until_file") or owned.get("reserve_until_file")
            _require(value and marker_payload is None, "Owned reservation requires a job-bound marker")
            marker = _path(value)
            _require(marker not in (path, locator, runner._LAUNCH_PIN) and str(marker) == value,
                     "Invalid owned reservation marker")
            previous_marker = marker.exists()
            if previous_marker:
                job_marker, prior_gpu_check = _reservation_marker(marker, marker_payload, job_id, idle_indices)
    else:
        needs_release = is_allocation_active(job_id) is not False
    reserve = _reservation_start(task, start, marker, owned, reservation_start_epoch, ready_gate_path)
    if saved_start is not None:
        reserve = min(reserve, saved_start)
    recovering = job_marker and not needs_release
    if recovering:
        # The marker was published after the idle check. Only the original
        # PIDs matter now, since another job can already be using the GPUs.
        gpu_indices = gpu_process_probe = None
    elif not needs_release:
        active = is_allocation_active or make_allocation_active_checker(
            scheduler_kind, scheduler_path=script, state_path=state_path, reserve_until_file=marker)
        _require(active(job_id) is False, "Missing or mismatched scheduler reservation")
    if owner_pid is not None or worker_pids or gpu_indices:
        is_pid_alive, gpu_process_probe = _node_probes(task, host, gpu_indices, is_pid_alive, gpu_process_probe)
    _require_idle(owner_pid, worker_pids, is_pid_alive, gpu_process_probe)

    # A nonempty marker can itself free the node. Check ownership, termination
    # and idleness first, then request release only for the verified owner.
    path.parent.mkdir(parents=True, exist_ok=True)
    if owned and saved_start is None and not task.get("reserve_until_file") and reserve_until_file is None:
        _publish_once(locator, dict(job_id=job_id, reserve_until_file=str(marker), reservation_start_epoch=str(reserve)))
    if marker is not None and not previous_marker:
        _reservation_marker(marker, marker_payload, job_id, idle_indices)
    if needs_release:
        if release_node_fn is not None:
            release_node_fn(job_id)
        else:
            _scheduler_output(["python3", str(script), "release-node", "--owner-task", job_id])
        # Confirm just this owner and checkpoint before any worker reconciliation.
        if _synthetic_interval is None:
            _require(_owned_reservation(script, state_path, task, marker, allow_successor=True) is None,
                     "Scheduler reservation still active")
        else:
            _require(is_allocation_active(job_id) is False, "Scheduler reservation still active or unknown")
        released = _amount(clock())
    elif previous_marker:
        # Recovery of a reservation already pruned before evidence was published.
        released = max(end, Decimal(marker.stat().st_mtime_ns) * _NANO)
    else:
        released = _amount(clock())
    record = dict(job_id=job_id, scheduler_kind=scheduler_kind, released=True,
                  gpu_idle_verified=prior_gpu_check or gpu_process_probe is not None,
                  idle_gpu_indices=list(idle_indices or ()) if prior_gpu_check or gpu_process_probe is not None else [],
                  authoritative_released_at_epoch=str(released),
                  authoritative_released_at_utc=datetime.fromtimestamp(float(released), timezone.utc).isoformat(),
                  task_start_epoch=str(start), task_end_epoch=str(end), reservation_start_epoch=str(reserve),
                  task_wall_seconds=str(end - start),
                  exclusive_reservation_seconds=str(max(end, released) - reserve))
    record["evidence_sha256"] = proto._digest(record)
    _publish_once(path, record)
    return record


def supervise_c2c_scheduler_allocation(*, job_id, evidence_path, common_exclusive_start_epoch,
                                       gross_cap_seconds=Decimal("21924"), external_stop_trigger_seconds=Decimal("21824"),
                                       gpu_indices=(0, 1), scheduler_kind="scheduleurm", scheduler_path=None,
                                       state_path=None, reserve_until_file=None, ready_gate_path=None, marker_payload=None,
                                       host=None, owner_pid=None, worker_pids=(), poll_interval_seconds=2.0,
                                       cancel_poll_interval_seconds=0.5, cancel_timeout_seconds=60.0,
                                       show_task_fn=None, cancel_task_fn=None, clock_fn=None, sleep_fn=None,
                                       is_pid_alive=None, gpu_process_probe=None, release_node_fn=None,
                                       is_allocation_active=None, _synthetic_interval=None):
    """Enforce the exclusive deadline from an independent scheduleurm controller."""
    _require(scheduler_kind == "scheduleurm" and isinstance(job_id, str) and job_id.strip(),
             "Expected a scheduleurm job ID")
    _require(_covers_gpus(gpu_indices, (0, 1)), "Controller must verify both GPUs 0 and 1")
    poll = _amount(poll_interval_seconds, positive=True)
    cancel_poll = _amount(cancel_poll_interval_seconds, positive=True)
    cancel_timeout = _amount(cancel_timeout_seconds, positive=True)
    cap = _amount(gross_cap_seconds, positive=True)
    trigger = _amount(external_stop_trigger_seconds, positive=True)
    _require(cap - trigger >= Decimal("100"), "Controller requires at least 100 seconds for termination and release")
    effective_start = _amount(common_exclusive_start_epoch)
    clock = _epoch if clock_fn is None else clock_fn
    sleep = time.sleep if sleep_fn is None else sleep_fn
    script = Path(scheduler_path or _SCHEDULEURM).expanduser()
    default_show = show_task_fn is None
    # Keep 10 seconds for clocks/polling and 50 for the release path
    # (hostname, ps, GPU probe, release-node and optional confirmation).
    # One deadline covers cancellation AND confirmation, including any retry.
    rpc_errors = (OSError, subprocess.SubprocessError, ValueError, RuntimeError)
    triggered_at = stop_elapsed = None
    gate = None
    show_errors = 0
    request_cancel = cancel_uncertain = False

    def time_left():
        # Even a controller resumed past its cutoff must request an emergency
        # stop. Never interpret a missed deadline as permission to release.
        latest = max(triggered_at + Decimal("10"), effective_start + cap - Decimal("60"))
        deadline = min(triggered_at + cancel_timeout, latest)
        remaining = deadline - _amount(clock())
        if remaining <= 0:
            raise TimeoutError("Controller cancel did not terminate task within timeout")
        return remaining

    while True:
        if ready_gate_path is not None and Path(ready_gate_path).expanduser().exists():
            gate = ready_gate_path
            effective_start = min(effective_start, Decimal(_file(gate).stat().st_mtime_ns) * _NANO)
        now = _amount(clock())
        elapsed = now - effective_start
        if triggered_at is None and (elapsed >= trigger or show_errors >= 2):
            triggered_at, stop_elapsed = now, elapsed
            request_cancel = True
        if request_cancel:
            # A lost acknowledgement can mean the job is already terminal.
            # Check it before reissuing a cancel for the same live job.
            request_cancel = cancel_uncertain = False
            remaining = time_left()
            wait = max(remaining / 2, remaining - Decimal("10"))
            try:
                if cancel_task_fn is None:
                    _scheduler_output(["python3", str(script), "cancel", job_id, "--force", "--force-lock-wait"],
                                      timeout_seconds=float(wait))
                else:
                    cancel_task_fn(job_id)
            except rpc_errors:
                cancel_uncertain = True
        budget = time_left() if triggered_at is not None else trigger - elapsed
        try:
            if default_show:
                task = _scheduleurm(script, "show", job_id, timeout_seconds=min(10., float(budget)))
            else:
                task = show_task_fn(job_id)
            _require(isinstance(task, dict) and task.get("id") == job_id, "Unknown scheduler task")
        except rpc_errors:
            show_errors += 1
            if triggered_at is not None:
                # No reliable status yet. Re-poll before any retry of cancel.
                sleep(float(min(cancel_poll, time_left())))
            elif show_errors < 2:
                remaining = trigger - (_amount(clock()) - effective_start)
                if remaining > 0:
                    sleep(float(min(poll, remaining)))
            continue
        show_errors = 0
        # Keep the earliest observation even if a later scheduler snapshot omits it.
        for key in ("submitted_at", "started_at"):
            if task.get(key) is not None:
                effective_start = min(effective_start, _amount(task[key]))
        if _terminal_task(task, job_id):
            break
        now = _amount(clock())
        elapsed = now - effective_start
        if triggered_at is not None:
            request_cancel = cancel_uncertain
            sleep(float(min(cancel_poll, time_left())))
        elif elapsed < trigger:
            sleep(float(min(poll, trigger - elapsed)))

    evidence = release_scheduler_reservation(
        job_id=job_id, evidence_path=evidence_path, scheduler_kind=scheduler_kind, scheduler_path=scheduler_path,
        state_path=state_path, reserve_until_file=reserve_until_file, marker_payload=marker_payload,
        reservation_start_epoch=effective_start, ready_gate_path=gate, owner_pid=owner_pid, worker_pids=worker_pids,
        is_pid_alive=is_pid_alive, gpu_process_probe=gpu_process_probe, release_node_fn=release_node_fn,
        is_allocation_active=is_allocation_active, host=host, gpu_indices=list(gpu_indices),
        _synthetic_interval=_synthetic_interval, _task_override=task, _clock_fn=clock)
    exclusive = _amount(evidence["exclusive_reservation_seconds"])
    exit_to_release = _amount(evidence["authoritative_released_at_epoch"]) - _amount(evidence["task_end_epoch"])
    return dict(job_id=job_id, common_exclusive_start_epoch=str(effective_start),
                external_stop_trigger_seconds=str(trigger), gross_cap_seconds=str(cap),
                external_stop_triggered=triggered_at is not None,
                external_stop_triggered_at_epoch=None if triggered_at is None else str(triggered_at),
                external_stop_elapsed_seconds=None if stop_elapsed is None else str(stop_elapsed),
                exit_to_release_seconds=str(exit_to_release), exclusive_reservation_seconds=str(exclusive),
                within_gross_cap_seconds=exclusive <= cap, evidence=evidence)


def finalize_c2c_scheduler_allocation(out_dir, *, job_id, lease_path=None, lease_id=None, scheduler_kind="scheduleurm",
                                      scheduler_path=None, state_path=None, reserve_until_file=None,
                                      marker_payload=None, allocation_wall_seconds=None,
                                      exclusive_reservation_seconds=None, reservation_start_epoch=None,
                                      release_end_epoch=None, task_start_epoch=None, is_pid_alive=None,
                                      is_allocation_active=None, gpu_process_probe=None, release_node_fn=None,
                                      release_evidence_path=None, ready_gate_path=None):
    """Single-filesystem epilogue. Validate ownership before handing the node back."""
    out = _path(out_dir)
    outer = verify_outer_receipt(out)
    job_id = _release_target(outer, job_id, lease_path, lease_id)
    path = release_evidence_path or out / f"c2c_release_evidence_{job_id}.json"
    expected_gpus = outer.get("gpu_indices")
    if outer.get("amendment_id") == _R5:
        if not outer["synthetic"]:
            # Preflight can fail before the manifest binds the two reserved cards.
            if expected_gpus is None:
                expected_gpus = list(range(outer["world_size"]))
            _require(_covers_gpus(expected_gpus, (0, 1)), "Controller must verify both GPUs 0 and 1")
        worker_start = _amount(outer["allocation_start_epoch"])
        if reservation_start_epoch is not None:
            _require(_amount(reservation_start_epoch) <= worker_start,
                     "Controller reservation start postdates worker allocation start")
        else:
            reservation_start_epoch = worker_start
    simulated = None
    if (outer["synthetic"] and allocation_wall_seconds is not None and release_node_fn is not None
            and is_allocation_active is not None and scheduler_path is state_path is None):
        start = _amount(task_start_epoch if task_start_epoch is not None else outer["allocation_start_epoch"])
        simulated = start, start + _amount(allocation_wall_seconds, positive=True)
    evidence = release_scheduler_reservation(
        job_id=job_id, evidence_path=path, scheduler_kind=scheduler_kind, scheduler_path=scheduler_path,
        state_path=state_path, reserve_until_file=reserve_until_file, marker_payload=marker_payload,
        reservation_start_epoch=reservation_start_epoch, ready_gate_path=ready_gate_path,
        owner_pid=outer.get("owner_pid"), worker_pids=outer["worker_pids"], host=outer.get("host"),
        gpu_indices=expected_gpus, is_pid_alive=is_pid_alive, gpu_process_probe=gpu_process_probe,
        release_node_fn=release_node_fn, is_allocation_active=is_allocation_active, _synthetic_interval=simulated)
    if release_end_epoch is not None:
        # A supplied endpoint can increase the charge, never move the observed release instant.
        start = min(_amount(evidence["task_start_epoch"]), _amount(evidence["reservation_start_epoch"]))
        exclusive_reservation_seconds = max(_amount(exclusive_reservation_seconds or 0),
                                            _amount(evidence["exclusive_reservation_seconds"]),
                                            _amount(release_end_epoch) - start)
    return finalize_post_release_reconciliation(
        out, job_id=job_id, lease_path=lease_path, lease_id=lease_id, scheduler_kind=scheduler_kind,
        is_pid_alive=is_pid_alive, release_evidence_path=path, allocation_wall_seconds=allocation_wall_seconds,
        exclusive_reservation_seconds=exclusive_reservation_seconds)


def run_c2c_campaign(manifest_path, pin_path=None, *, synthetic=False, out_dir=None,
                     amendment=None, consumption_marker_path=None, expected_job_id=None,
                     archived_prior_debit_gpu_h=None, gross_hard_cap_gpu_h=None,
                     foreign_process_probe=None, poll_interval_seconds=.25, kill_timeout_seconds=5.,
                     shutdown_margin_seconds=30., peer_exit_grace_seconds=.25,
                     external_release_allowance_seconds=90., clock_poll_uncertainty_seconds=10.,
                     peer_completion_skew_seconds=60., heartbeat_timeout_seconds=None,
                     stage_stall_timeout_seconds=None, allocation_start_epoch=None, probe_timeout_seconds=5.,
                     signal_kill_timeout_seconds=.75, reap_timeout_seconds=5., _cli_error=None):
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
            try:
                if manifest_path is not None:
                    header = _read_record(_file(manifest_path))
            except (OSError, ValueError):
                pass
            # An unverified header cannot redirect a declared single-use attempt.
            profile = _AMENDMENTS.get(amendment)
            if consumption_marker_path is not None and profile not in (AMENDED_OPTION_R4_OPT_AMENDMENT_ID, _R5):
                profile = _MARKER_PROFILES.get(Path(consumption_marker_path).name, profile)
            if profile not in _SINGLE_USE and header and isinstance(header.get("amendment_id"), str):
                profile = header["amendment_id"]
            if consumption_marker_path is not None and profile not in _SINGLE_USE:
                profile = AMENDED_OPTION_B2_AMENDMENT_ID
            if profile in _SINGLE_USE:
                campaign.set_single_use_limits(profile, expected_job_id)
                try:
                    campaign.consume_early(manifest_path, pin, consumption_marker_path, out_dir, header)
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
            if campaign.marker_path is not None:
                campaign.record_marker()
            if marker_error is not None or _cli_error is not None:
                campaign.set_allocation_start(allocation_start_epoch)
                raise _cli_error or marker_error
            if amendment == "option_a":
                campaign.set_option_a_limits()
            _require(amendment in _AMENDMENTS, "Unknown C2c amendment")
            campaign.read_header(manifest_path, pin, allocation_start_epoch,
                                 archived_prior_debit_gpu_h, gross_hard_cap_gpu_h, header)
            campaign.preflight(poll_interval_seconds, kill_timeout_seconds, shutdown_margin_seconds,
                               peer_exit_grace_seconds, peer_completion_skew_seconds, heartbeat_timeout_seconds,
                               stage_stall_timeout_seconds, probe_timeout_seconds, signal_kill_timeout_seconds,
                               reap_timeout_seconds, external_release_allowance_seconds, clock_poll_uncertainty_seconds)
            campaign.execute()
        except _Stop as exc:
            campaign.body.update(status=exc.status, trigger=exc.trigger)
        except BaseException as exc:
            campaign.body.update(status=campaign.failure_status, error=f"{type(exc).__name__}: {exc}")
        return campaign.seal()
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


class _ArgParseError(ValueError):
    pass


class _LaunchParser(argparse.ArgumentParser):
    def error(self, message):
        raise _ArgParseError(message)


def _launch_declaration(argv):
    """Recover metering inputs independently of errors elsewhere on the command line."""
    fields = {"--manifest": "manifest_path", "--manifest-path": "manifest_path", "--pin-path": "pin_path",
              "--consumption-marker": "consumption_marker_path", "--amendment": "amendment", "--out-dir": "out_dir",
              "--job-id": "expected_job_id", "--allocation-start-epoch": "allocation_start_epoch"}
    args = dict(manifest_path=None, synthetic="--synthetic" in argv)
    for index, token in enumerate(argv):
        flag, attached, value = token.partition("=")
        if flag not in fields:
            continue
        if not attached:
            if index + 1 == len(argv) or argv[index + 1].startswith("--"):
                continue
            value = argv[index + 1]
        if value:
            args[fields[flag]] = value
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    declaration = _launch_declaration(argv) if argv[:1] == ["launch"] else None
    parser_class = _LaunchParser if declaration is not None else argparse.ArgumentParser
    parser = parser_class(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch", allow_abbrev=False)
    build = commands.add_parser("build-manifest", allow_abbrev=False)
    for sub in (launch, build):
        sub.add_argument("--manifest", "--manifest-path", dest="manifest_path", type=Path, required=True)
        sub.add_argument("--synthetic", action="store_true")
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--external-release-allowance-seconds", type=float, default=90.)
        sub.add_argument("--clock-poll-uncertainty-seconds", type=float, default=10.)
    # A mistyped launch declaration must still reach single-use metering.
    launch.add_argument("--amendment")
    build.add_argument("--amendment", choices=tuple(name for name in _AMENDMENTS if name))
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
    build.add_argument("--prior-run3-out-dir", type=Path)
    build.add_argument("--prior-run3-lease-path", type=Path)
    build.add_argument("--prior-run4-out-dir", type=Path)
    build.add_argument("--prior-run4-lease-path", type=Path)
    build.add_argument("--expected-gpu-uuid-sha256s", nargs="+")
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
    controller = commands.add_parser("release-scheduler-reservation", allow_abbrev=False)
    supervise = commands.add_parser("supervise-allocation", allow_abbrev=False)
    finalize = commands.add_parser("finalize-allocation", allow_abbrev=False)
    for sub in (release, controller, supervise, finalize):
        sub.add_argument("--job-id", required=sub is not release)
        sub.add_argument("--scheduler-path", type=Path)
        sub.add_argument("--state-path", type=Path)
        sub.add_argument("--reserve-until-file", type=Path)
    for sub in (release, finalize):
        sub.add_argument("--lease-path", type=Path)
        sub.add_argument("--lease-id")
        sub.add_argument("--out-dir", type=Path, required=sub is finalize)
        sub.add_argument("--release-evidence", dest="release_evidence_path", type=Path)
        sub.add_argument("--allocation-wall-seconds")
        sub.add_argument("--exclusive-reservation-seconds")
    for sub in (controller, supervise, finalize):
        sub.add_argument("--scheduler-kind", choices=("scheduleurm",), default="scheduleurm")
        sub.add_argument("--marker-payload")
        sub.add_argument("--ready-gate-path", type=Path)
    for sub in (controller, finalize):
        sub.add_argument("--reservation-start-epoch")
    for sub in (controller, supervise):
        sub.add_argument("--evidence-path", "--release-evidence", type=Path, required=True)
        sub.add_argument("--owner-pid", type=int)
        sub.add_argument("--worker-pids", type=int, nargs="+")
    controller.add_argument("--gpu-indices", type=int, nargs="+")
    supervise.add_argument("--common-exclusive-start-epoch", "--reservation-start-epoch", required=True)
    supervise.add_argument("--gross-cap-seconds", default="21924")
    supervise.add_argument("--external-stop-trigger-seconds", default="21824")
    supervise.add_argument("--gpu-indices", type=int, nargs="+", default=[0, 1])
    supervise.add_argument("--host")
    for name in ("poll-interval", "cancel-poll-interval", "cancel-timeout"):
        supervise.add_argument("--" + name + "-seconds", type=float, default=argparse.SUPPRESS)
    finalize.add_argument("--release-end-epoch")
    finalize.add_argument("--task-start-epoch")
    release.add_argument("--scheduler-kind", choices=("slurm", "scheduleurm"), default=argparse.SUPPRESS)
    verify = commands.add_parser("verify-outer-receipt", allow_abbrev=False)
    verify.add_argument("--out-dir", type=Path, required=True)
    worker = commands.add_parser("_worker", allow_abbrev=False)
    worker.add_argument("--rank", type=int, required=True)
    worker.add_argument("--parent-pid", type=int, required=True)
    try:
        args = vars(parser.parse_args(argv))
    except _ArgParseError as exc:
        return run_c2c_campaign(**declaration, _cli_error=exc)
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
    elif command == "release-scheduler-reservation":
        _require(_covers_gpus(args["gpu_indices"], (0, 1)), "Controller must verify both GPUs 0 and 1")
        print(json.dumps(release_scheduler_reservation(**args), sort_keys=True))
    elif command == "supervise-allocation":
        result = supervise_c2c_scheduler_allocation(**args)
        print(json.dumps(result, sort_keys=True))
        return 0 if (result["within_gross_cap_seconds"] and result["evidence"]["released"] is True
                     and result["evidence"]["gpu_idle_verified"] is True) else 1
    elif command == "finalize-allocation":
        print(json.dumps(finalize_c2c_scheduler_allocation(**args), sort_keys=True))
    elif command == "release-lease":
        if args["out_dir"] is not None:
            result = finalize_post_release_reconciliation(**args)
        else:
            if any(args.pop(k) is not None for k in ("allocation_wall_seconds", "exclusive_reservation_seconds",
                                                      "job_id", "release_evidence_path")):
                parser.error("Scheduler accounting arguments require --out-dir")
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
