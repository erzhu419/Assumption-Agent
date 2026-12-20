"""Offline and explicitly authorized live calibration for Track B Mk2."""

from __future__ import annotations

import copy
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import re
import signal
import shutil
import statistics
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np
import pandas as pd
from causalchamber import lab
from causalchamber.lab.chamber import Batch
from scipy import stats
from scipy.optimize import least_squares

if __package__:
    from .dc_screen import DC_PLAN, DC_RECIPES, analyze_dc, dc_cells, dc_report
else:  # The standalone pilot CLI loads only Track B.
    from dc_screen import DC_PLAN, DC_RECIPES, analyze_dc, dc_cells, dc_report


PROTOCOL_ID = "HEGEL-TRACKB-PROSPECTIVE-MK2-V2"
CALIBRATION_REVISION = "L0-v2.1"
DC_REVISIONS = ("L0-DC-v1", "L0-DC-v1.1", "L0-DC-v1.2")
DC_REVISION, DC_RETRY_REVISION, DC_RECOVERY_REVISION = DC_REVISIONS
DC_CAP = 60
DC_GROSS_CEILINGS = {DC_REVISION: 260, DC_RETRY_REVISION: 320, DC_RECOVERY_REVISION: 380}
DC_NET_CEILING = 177
# The Run-2 registry binds the budget state but predates sealing its manifest.
RUN2_SESSION_ID = "eb9c3710-d456-4b8c-add6-81cb8f90aa05"
RUN2_MANIFEST_SHA256 = "c44f9feeb941db133f03631fd78b3ffa05200043a6938bf958efc06fa3b8aa49"
# The original ledgers predate transaction capture. Bind their verified
# provider session IDs and manifest hashes to the exact budget checkpoints.
DC_RESET_SESSIONS = ("01c5785d-73ce-4dc9-86a9-2728def43f90", "5a0d0838-081f-4dc0-aa44-03312486c259")
LEGACY_INTERRUPTION_SEALS = {
    "4db1787725f8e71c27569e30c1eacd87c6f0eb21d568cb73e12f71787898d1c4":
        ("26013cec7a173fe0bb4263d1dc0a3009e558f03ff543abda5b29011bee9b2525", DC_RESET_SESSIONS[0]),
    "543107059dbb03e1bd5129e7806d1c90a1f20bf8b185a3cc39be9e31471bf451":
        ("317a0ae5f8682c8d42ac24c678a6b45d1464679e6e544325e74737dc8554c630", DC_RESET_SESSIONS[1]),
}
DC_REASON = ("L0-v2.1 showed ~4.3-11% duty-dependent noise across channels; L0-DC-v1 tests "
             "full-scale RGB (B224/B254/B255/G255/C255) noise and preliminary (0,3)/(1,3) "
             "detector-gain invariance.")
DC_RETRY_REASON = ("Authorized traceable retry after ETH Remote Lab server-side chamber reset LabError "
                   "on L0-DC-v1 session 01c5785d-73ce-4dc9-86a9-2728def43f90 "
                   "(full 60-credit refund, 0 net credits spent).")
DC_RECOVERY_REASON = (
    f"ETH chamber-reset LabError at ~5.05 s in L0-DC-v1 session {DC_RESET_SESSIONS[0]} "
    f"and L0-DC-v1.1 session {DC_RESET_SESSIONS[1]} (each fully refunded +60, 0 net credits). "
    "L0-DC-v1.2 requires confirmed provider recovery before live launch. A ready poll is insufficient.")
DC_REASONS = {DC_REVISION: DC_REASON, DC_RETRY_REVISION: DC_RETRY_REASON,
              DC_RECOVERY_REVISION: DC_RECOVERY_REASON}
C3_REVISION = "C3-v1"
C3_CAP = 110
C3_GROSS_CEILING = 490
C3_NET_CEILING = 270
C3_REASON = (
    "Turn-6 pre-L1 promotion under DC-RGB-v1.1 from sealed L0-DC-v1.2 session "
    "7eef644e-b293-4ab7-b0d7-2334e4d50044 (alpha_hw=0.4008, spread=0.0085 < 0.02, "
    "ir_3 invariance <=0.41%, G255 vis_3 pooled CV 1.692% <= 2.0%, other 17 channels <= 1.5%, "
    "uniform m=1, discard=0, wait=0). Authorizes L1 exclusively up to 110 gross credits."
)
C3_L2_REVISION = "C3-v2"
C3_L2_CAP = 145
C3_L2_GROSS_CEILING = 635
C3_L2_NET_CEILING = 375
C3_L2_MIN_WALLET_AFTER = 625
C3_L2_EXPECTED_WALLET_BEFORE = 770
C3_L2_PROBE_ANGLE_DEG = 30.0
C3_V2_CONTRACT_VERSION = "optical-v1.1-c3-v2"
C3_L1_CERT_VERSION = "C3-v1-L1-CERT-v1"
C3_V1_SESSION_ID = "80404907-b572-4001-987d-9394dbb89b93"
C3_V1_MANIFEST_SHA256 = "12e429c3c87570a99780c60adff5e54e8a7cb14923cb00d343d02e6b50322884"
C3_V1_STATE_SHA256 = "2e0c5154053c0257547622e93819f80bdc61ace6a91eee8bc735679c6631f862"
C3_V1_CENTERED_NOMINAL_SIGNAL = {"G255": 257.5, "B255": 464.0, "C255": 719.5}
C3_V1_L1_SUBMISSION_SPECS = (
    ("sensitivity_grid", "0001_L1.csv", 56),
    ("malus_-1", "0002_L1.csv", 48),
    ("malus_1", "0003_L1.csv", 48),
    ("signed_fault_verification", "0004_L1.csv", 96),
)
POLARIZER_COMMANDS = ("pol_1", "pol_2")
POL_READBACK_ATOL_DEG = 1e-4
C3_L2_REASON = (
    "Turn-8 pre-L2 promotion from offline-certified sealed C3-v1 session "
    "80404907-b572-4001-987d-9394dbb89b93 (248/248 frames, b_mode=(0,3), "
    "alpha_hw=0.40068, spread=0.00131, signed_fault_verification.passed=True, "
    "versioned probe_angle_deg 35.0 -> 30.0 / quantized 30.0375 deg, 216+216+216 "
    "L2 split under 60 s SDK watchdog, strict ir_3_branch_aware). Authorizes "
    "interactive L2 exclusively up to 145 gross credits; L3-L4 strictly held."
)
C3_L2_CERT_VERSION = "C3-v2-L2-CERT-v1"
C3_V2_SESSION_ID = "ba5f554e-b861-4407-9020-33c3145d7f81"
C3_V2_MANIFEST_SHA256 = "f1de664b61802558051725d884bc18de8122bfd101ace93bcda3981d00d6bf6e"
C3_V2_STATE_SHA256 = "858f5a249f59059d49dd0859e425a5c4dd5f604edfde7c085f76299a810779e2"
C3_V2_L2_SUBMISSION_SPECS = (
    ("reference_train", "0001_L2.csv", 216),
    ("reference_held_out_-1", "0002_L2.csv", 216),
    ("reference_held_out_1", "0003_L2.csv", 216),
)
C3_L3_REVISION = "C3-v3"
C3_L3_CAP = 120
C3_L3_GROSS_CEILING = 755
C3_L3_NET_CEILING = 463
C3_L3_MIN_WALLET_AFTER = 537
C3_L3_EXPECTED_WALLET_BEFORE = 657
C3_L3_PROBE_ANGLE_DEG = 30.0
C3_V3_CONTRACT_VERSION = "optical-v1.1-c3-v3"
C3_V3_WORKLOAD_VERSION = "workload-v1.1-c3-v3"
C3_L3_REASON = (
    "Turn-10 pre-L3 conditional promotion from offline-certified sealed C3-v2 session "
    "ba5f554e-b861-4407-9020-33c3145d7f81 (648/648 frames, original_gate_passed=False, "
    "qualified_reference=None, l2_ready=False preserved; max_first_obs_error=0.02148 < 0.040, "
    "max_settled_conditional_bias=0.00786 < 0.010, frozen ir_3_branch_aware estimator, "
    "84-frame prospective L3 entry check + 64+64 quantized 30.0375 deg diagnostic passes). "
    "Authorizes interactive L3 exclusively up to 120 gross credits; L4-Wind-Reserve strictly held."
)
C3_L2_TRANSFER_CERT_VERSION = "C3-v3-L2-TRANSFER-CERT-v1"
C3_V3_SESSION_ID = "4ebafbe8-40fe-4f62-9825-cc87e2456fcf"
C3_V3_MANIFEST_SHA256 = "2af44ef16c81328e343453c917f6b5663fe8880177cc14651a06c37beba05a6e"
C3_V3_STATE_SHA256 = "96be38fed0bdd0224f9f923a87d1dfd4c2953c8599685183f8f5a6851dd38778"
C3_V3_RUNNER_SHA256 = "67e7fad070fb2bd82cb31894d1a64ce7c71c865a6361cfe39ccece672004e916"
C3_V3_REPORT_SHA256 = "0ae0717d260e073964ff6db5a37c7f583e22f347c71cc370a86b83db2b89ee25"
C3_V3_L3_ENTRY_SUBMISSION_SPECS = (
    ("l3_entry_check", "0001_L3.csv", 84),
)
C3_V4_REVISION = "C3-v4"
C3_V4_CAP = 115
C3_V4_GROSS_CEILING = 870
C3_V4_NET_CEILING = 495
C3_V4_MIN_WALLET_AFTER = 505
C3_V4_EXPECTED_WALLET_BEFORE = 620
C3_V4_PROBE_ANGLE_DEG = 30.0
C3_V4_CONTRACT_VERSION = "optical-v1.1-c3-v4"
C3_V4_WORKLOAD_VERSION = "workload-v1.1-c3-v4"
C3_V5_REVISION = "C3-v5"
C3_V5_CONTRACT_VERSION = "optical-v1.1-c3-v5"
C3_V5_WORKLOAD_VERSION = "workload-v1.1-c3-v5"
C3_V5_CAP = 130
C3_V5_GROSS_CEILING = 1000
C3_V5_NET_CEILING = 592
C3_V5_MIN_WALLET_AFTER = 408
C3_V5_EXPECTED_WALLET_BEFORE = 538
C3_V5_PROBE_ANGLE_DEG = 30.0
C3_V5_CAMPAIGN_DIR = Path(__file__).resolve().parents[4] / "workflow/02_p0_pilot"
C3_V5_PRE_OPENING_S = 2.7091904080007225
C3_V5_BOOT_S = 26.07837218901841
C3_V5_REQUEST_S = 4.48349292103012
C3_V5_FRAME_S = 0.11100581249957031
C3_V5_INTERVENTION_S = 0.1380123029994138
C3_V5_MOTION_S_PER_DEG = 0.009853960278754433
C3_V4_REASON = (
    "Turn-13 post-result engineering amendment from two-session offline transfer certificate "
    "(sealed C3-v2 session ba5f554e-b861-4407-9020-33c3145d7f81 648/648 frames and sealed C3-v3 "
    "session 4ebafbe8-40fe-4f62-9825-cc87e2456fcf 84/84 entry frames; original_l2_gate_passed=False, "
    "l2_ready=False, qualified_reference=None, c3_v3_entry_check_passed=False, "
    "c3_v3_diagnostics_acquired=False preserved). Restricts provisional ir_3_branch_aware scope "
    "exclusively to B255 illumination under C3-v4 L3 (44-frame B255 entry check + 64+64 B255 "
    "diagnostic passes) up to 115 gross credits; L4-Wind-Reserve strictly held."
)
DC_RECOVERY_SESSION_ID = "7eef644e-b293-4ab7-b0d7-2334e4d50044"
DC_RECOVERY_MANIFEST_SHA256 = "c96560b5b02019e018e16835a7880f1aa2cf201730c0904e5984f9c799ed3554"
DC_RECOVERY_STATE_SHA256 = "e3e281a84e05f839d8e6b35b58c4fb811a8e83271b748604866b73873f525e6c"
DC_EMPIRICAL_CADENCE_NO_INTERVENTION_S = 0.11031
DC_EMPIRICAL_CADENCE_INTERVENTION_S = 0.12801
CAPS = {"L0": 110, "L1": 110, "L2": 130, "L3": 120, "L4": 160,
        "W0": 100, "W1": 100, "W2": 90, "Reserve": 100}
QUEUE_BLOCKS = ("L0", "L1", "L2", "W0")
MODELS = {"standard": "Light Tunnel Mk2", "full": "Wind Tunnel Mk2"}
BUDGET_FILE = "pilot_budget_state.json"
GLOBAL_BUDGET_FILE = "pilot_global_budget.json"
GLOBAL_CEILING = 1000
HTTP_TIMEOUT_S = 60.
EPSILON_L = 0.04  # Absolute error divided by dark-corrected nominal high signal.
HEADROOM = 0.95 * 65535
OPTICAL_CHANNELS = ["ir_1", "vis_1", "ir_2", "vis_2", "ir_3", "vis_3"]
OPERATING_LEVELS = (128, 160, 192)
FIT_LEVELS = (96, *OPERATING_LEVELS)
MALUS_ANGLES = (0, 45, 90, 0, -45, 0)
MIN_VIS_SIGNAL = 80.
MALUS_ZERO = 1e-7  # ADC counts, also the boundary for reporting contrast.
NOMINAL = (1, 3)
ESSENTIAL_MODES = (NOMINAL, (0, 3), (1, 2))
STEP_DEG = 360 / 3200
LED_OFF = {f"led_{i}_{band}": 0 for i in (1, 2, 3) for band in ("uv", "ir")}
LIGHT_BASE = dict(LED_OFF, diode_ir_3=2, t_ir_3=3)
RGB = ("red", "green", "blue")
# Only this subset of the version 1.1 tables may be written by the pilot.
RANGES = {
    "standard": {
        **{name: (0, 4095) for name in LED_OFF},
        **{name: (0, 255) for name in RGB},
        "pol_1": (-270, 270), "pol_2": (-270, 270),
        "diode_ir_3": (0, 2), "diode_vis_3": (0, 1),
        "t_ir_3": (0, 3), "t_vis_3": (0, 3),
    },
    "full": {"load_in": (0, 1), "load_out": (0, 1), "hatch": (-45, 45)},
}


def sets(**values):
    return [("set", key, value) for key, value in values.items()]


def wait(ms):
    return ("wait", ms)


def measure(n=1):
    return ("measure", n)


def validate(config, instructions):
    for op, *args in instructions:
        if op == "set":
            name, value = args
            if name in RGB and (isinstance(value, bool) or not isinstance(value, (int, np.integer))):
                raise ValueError("Expected an integer RGB setting")
            lo, hi = RANGES[config].get(name, (1, 0))
            if not lo <= value <= hi:
                raise ValueError(f"Invalid {config} target or value for {name}")
            if config == "standard" and not name.startswith("pol_") and not float(value).is_integer():
                raise ValueError("Expected a discrete optical setting")
            if name in LIGHT_BASE and value != LIGHT_BASE[name]:
                raise ValueError("Fixed reference settings must be preserved")
        elif op not in ("wait", "measure") or type(args[0]) is not int or args[0] <= 0:
            raise ValueError("Invalid instruction")


class BudgetStop(Exception):
    """No more complete acquisitions fit this reservation."""


class CalibrationStop(Exception):
    """An observed engineering prerequisite failed."""


def _checkpoint_path(root, name):
    """Only Custody's root or a single run-* directory can own a checkpoint."""
    relative = Path(name)
    checkpoint = root / relative
    if (relative.name != "pilot_calibration.json" or relative.is_absolute()
            or not (len(relative.parts) == 1
                    or (len(relative.parts) == 2 and relative.parent.match("run-*")))
            or checkpoint.parent.is_symlink() or checkpoint.is_symlink()):
        raise ValueError("Invalid calibration checkpoint path")
    return checkpoint


def _verified_custody(checkpoint, state, mode, expected_digest=None):
    """Verify the whole seal, including interrupted runs with no reusable calibration."""
    manifest_path = checkpoint.parent / "pilot_custody_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("Invalid parent custody manifest")
    manifest = manifest_path.read_bytes()
    digest = _sha(manifest)
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("Custody manifest digest mismatch")
    seal = json.loads(manifest)
    digests = seal["sha256"]
    if (state["protocol"] != PROTOCOL_ID or seal["protocol"] != PROTOCOL_ID
            or seal["mode"] != state["mode"] or (mode == "live" and state["mode"] != "live")
            or not {"pilot_calibration.json", "pilot_report.md", "events.jsonl"} <= digests.keys()
            or seal["raw_frames"] != sum(name.endswith(".csv") for name in digests)):
        raise ValueError("Invalid parent custody manifest")
    calibration_data = checkpoint.read_bytes()
    for name, expected in digests.items():
        path = checkpoint.parent / name
        if Path(name).name != name or path.is_symlink():
            raise ValueError(f"Parent custody digest mismatch for {name}")
        payload = calibration_data if path == checkpoint else path.read_bytes()
        if _sha(payload) != expected:
            raise ValueError(f"Parent custody digest mismatch for {name}")
    calibration = json.loads(calibration_data)
    if calibration["protocol"] != PROTOCOL_ID or calibration["mode"] != state["mode"]:
        raise ValueError("Calibration disagrees with custody manifest")
    return digest, seal, calibration


def _parent_lineage(parent, mode, global_path, *, dc=False, c3=False, c3_l2=False, c3_l3=False, c3_v4=False):
    """Read the sealed evidence and cross-check the mutable parent checkpoint."""
    extended = dc or c3 or c3_l2 or c3_l3 or c3_v4
    state_bytes = (parent / BUDGET_FILE).read_bytes()
    state = json.loads(state_bytes)
    if state.get("wallet_reconciled") is False or not state.get("calibration"):
        raise ValueError("Unreconciled parent budget")
    checkpoint = _checkpoint_path(parent, state["calibration"])
    digest, seal, calibration = _verified_custody(checkpoint, state, mode)
    gross, net = state["reserved_credits"], state["wallet_delta"]
    if (state.get("calibration_sha256") != seal["sha256"]["pilot_calibration.json"]
            or sum(state["by_block"].values()) != gross
            or calibration.get("wallet_reconciled") is not True
            or calibration["cumulative_reserved_credits"] != gross
            or calibration["cumulative_wallet_delta"] != net
            or type(gross) is not int or type(net) is not int or not 0 <= net <= gross <= GLOBAL_CEILING):
        raise ValueError("Unreconciled parent budget")
    events = [json.loads(row) for row in (checkpoint.parent / "events.jsonl").read_bytes().splitlines()]
    starting = calibration.get("starting_wallet_credits")
    if starting is None:
        starting = next(row["credits"] for row in events if row["event"] == "preflight")
    if "global_budget_file" in calibration:
        original = Path(calibration["global_budget_file"])
        if (not original.is_file() or (original != global_path and not (extended and mode == "dry-run"))
                or state.get("global_budget_file") != str(original)):
            raise ValueError("A registered parent requires its original global budget")
    sessions = [row["session_id"] for row in events if row["event"] == "session"]
    lineage = dict(parent_dir=str(parent), parent_manifest_sha256=digest,
                   parent_chamber_id=state["light"], parent_runner_sha256=calibration["software"]["runner_sha256"],
                   parent_session_ids=sessions, starting_wallet_credits=starting)
    if extended:
        for key in ("global_gross_reserved", "global_net_spent", "parent_dir", "parent_manifest_sha256",
                    "parent_session_ids", "calibration_revision"):
            if state.get(key) != calibration.get(key):
                raise ValueError("Parent lineage disagrees with sealed calibration")
        attempts = [a["session_id"] for b in calibration["blocks"].values()
                    for a in b["attempts"] if a.get("session_id")]
        if (c3 or c3_l2 or c3_l3 or c3_v4) and (not attempts or attempts != sessions):
            raise ValueError("Parent session ledger disagrees with events")
        if c3 and (mode == "live" or calibration.get("parent_manifest_sha256") == RUN2_MANIFEST_SHA256):
            if attempts != [DC_RECOVERY_SESSION_ID]:
                raise ValueError("Unexpected L0-DC-v1.2 parent session ID")
        if c3_l2 and (mode == "live" or calibration.get("mode") == "live"):
            if attempts != [C3_V1_SESSION_ID]:
                raise ValueError("Unexpected C3-v1 parent session ID")
        if c3_l3 and (mode == "live" or calibration.get("mode") == "live"):
            if attempts != [C3_V2_SESSION_ID]:
                raise ValueError("Unexpected C3-v2 parent session ID")
        if c3_v4 and (mode == "live" or calibration.get("mode") == "live"):
            if attempts != [C3_V3_SESSION_ID]:
                raise ValueError("Unexpected C3-v3 parent session ID")
        ids = [*calibration.get("parent_session_ids", []), *attempts, *sessions]
        if RUN2_SESSION_ID in attempts and lineage["parent_manifest_sha256"] != RUN2_MANIFEST_SHA256:
            raise ValueError("Run-2 custody manifest digest mismatch")
        lineage.update(parent_session_ids=list(dict.fromkeys(ids)), parent_state_sha256=_sha(state_bytes))
    else:
        lineage["amendment_reason"] = "Run 1 showed a low-duty red response knee and first-frame deficit."
    return lineage, calibration


def _read_registry(path, mode):
    registry = json.loads(path.read_bytes())
    if registry["protocol"] != PROTOCOL_ID or registry["mode"] != mode:
        raise ValueError("Global pilot budget belongs to another mode or protocol")
    entries = registry["generations"].values()
    if (registry["global_gross_reserved"] != sum(e["reserved_credits"] for e in entries)
            or registry["global_net_spent"] != sum(e["wallet_delta"] for e in entries)):
        raise ValueError("Global budget totals disagree with registered generations")
    return registry


def require_live_budget(directory, light, global_budget_file):
    """Bind a live launch to existing campaign history before opening any files for writing."""
    root = Path(directory).resolve()
    sibling = root.parent / GLOBAL_BUDGET_FILE
    target = (Path(global_budget_file) if global_budget_file is not None else sibling).resolve()
    local = {sibling, target.parent / GLOBAL_BUDGET_FILE}
    campaigns = {workspace / "workflow/02_p0_pilot" / GLOBAL_BUDGET_FILE
                 for workspace in (Path.cwd(), Path(__file__).resolve().parents[4])}
    for source in local | campaigns:
        if not source.is_file() or source.resolve() == target:
            continue
        try:
            history = _read_registry(source, "live")["generations"]
            if source not in local:
                # Chamber IDs live in the digest-bound checkpoints. A registered
                # chamber keeps its history even when the output is external.
                matching = {}
                for generation, entry in history.items():
                    data = (Path(generation) / BUDGET_FILE).read_bytes()
                    if _sha(data) != entry["state_sha256"]:
                        raise ValueError("Global and local budget checkpoints disagree")
                    if json.loads(data)["light"] == light:
                        matching[generation] = entry
                if not matching:
                    continue
                history = matching
            selected = _read_registry(target, "live")["generations"]
            if history and all(selected.get(key) == entry for key, entry in history.items()):
                continue
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        raise ValueError("Live pilot for registered chamber must use the authoritative campaign global budget registry")
    return target


def _reset_pair(before, after, reserved):
    """Identify one fresh session even if the SDK's ten-row window rolled over."""
    if not reserved or not all(isinstance(row, dict) for row in (*before, *after)):
        return None
    fresh = [row for row in after if row not in before]
    if len(fresh) != 2 or len(after) < len(before):
        return None
    charge, refund = fresh
    if charge.get("amount") == reserved:
        charge, refund = refund, charge
    session = charge.get("session_id")
    if (not isinstance(session, str) or not session.strip() or refund.get("session_id") != session
            or any(row.get("session_id") == session for row in before)
            or any(type(row.get("amount")) is not int for row in fresh)
            or (charge["amount"], refund["amount"]) != (-reserved, reserved)
            or charge.get("kind") != "charge" or refund.get("kind") not in ("reconciliation", "refund")
            or not isinstance(refund.get("note"), str) or "reset" not in refund["note"].lower()):
        return None
    # Keep wallet history and free-form provider messages out of custody.
    return dict(session_id=session, charge=dict(session_id=session, kind="charge", amount=-reserved),
                refund=dict(session_id=session, kind=refund["kind"], amount=reserved, note="reset"))


@contextmanager
def _budget_lock(directory):
    """Lock a stable directory inode across atomic checkpoint replacements."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


class _CheckpointChanged(ValueError):
    """An external write invalidated the locked C3-v5 reservation."""


def _check_l4a_checkpoints(digests):
    for path, expected in digests.items():
        try:
            if expected is None:
                if os.path.lexists(path):
                    raise ValueError("Unexpected child checkpoint")
            else:
                _pinned_history_bytes(path, expected)
        except (OSError, ValueError) as exc:
            raise _CheckpointChanged(f"C3-v5 checkpoint changed: {path.name}") from exc


def _write_budget(path, directory_fd, data, *, checkpoints=None):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if checkpoints is not None:
            _check_l4a_checkpoints(checkpoints)
        os.replace(stream.name, path)
    except BaseException:
        Path(stream.name).unlink(missing_ok=True)
        raise
    if checkpoints is not None:
        checkpoints[path] = _sha(data)
    os.fsync(directory_fd)


@dataclass
class CreditGuard:
    """Bound gross reservations even if a reply, stop or refund is lost."""

    max_credits: int = 1000
    cleanup_margin: float = 6.0
    calibration_revision: str = CALIBRATION_REVISION
    provider_recovery_note: str | None = None
    l1_certificate: Path | str | None = None
    l2_certificate: Path | str | None = None
    transfer_certificate: Path | str | None = None

    def __post_init__(self):
        if self.calibration_revision not in (
                CALIBRATION_REVISION, *DC_REVISIONS,
                C3_REVISION, C3_L2_REVISION, C3_L3_REVISION, C3_V4_REVISION, C3_V5_REVISION):
            raise ValueError("Unknown calibration revision")
        self.dc = self.calibration_revision in DC_REVISIONS
        self.c3_rev = self.calibration_revision == C3_REVISION
        self.c3_l2_rev = self.calibration_revision == C3_L2_REVISION
        self.c3_l3_rev = self.calibration_revision == C3_L3_REVISION
        self.c3_v4_rev = self.calibration_revision == C3_V4_REVISION
        self.c3_v5_rev = self.calibration_revision == C3_V5_REVISION
        if self.c3_v5_rev:
            if self.provider_recovery_note is not None or self.cleanup_margin != 6.:
                raise ValueError("C3-v5 requires 6 s cleanup and forbids recovery")
            for source in (self.l1_certificate, self.l2_certificate, self.transfer_certificate):
                if source and Path(source).is_symlink():
                    raise ValueError("C3-v5 rejects certificate aliases")
        self.parent_calibration = {}
        self.c3_v2_parent_calibration = {}
        self.c3_v1_parent_calibration = {}
        self.dc_parent_calibration = {}
        self.ancestor_calibration = {}
        self.parent_root = None
        self.c3_v2_parent_root = None
        self.c3_v1_parent_root = None
        self.certified_l1_bundle = None
        self.certified_l2_bundle = None
        self.certified_transfer_bundle = None
        if not (self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev or self.c3_v5_rev) and self.l1_certificate is not None:
            raise ValueError("--l1-certificate is supported only for C3-v2, C3-v3, C3-v4 and C3-v5")
        if not (self.c3_l3_rev or self.c3_v4_rev or self.c3_v5_rev) and self.l2_certificate is not None:
            raise ValueError("--l2-certificate is supported only for C3-v3, C3-v4 and C3-v5")
        if not (self.c3_v4_rev or self.c3_v5_rev) and self.transfer_certificate is not None:
            raise ValueError("--transfer-certificate is supported only for C3-v4 and C3-v5")
        if self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev or self.c3_v5_rev:
            if self.l1_certificate is None or not str(self.l1_certificate).strip():
                raise ValueError(f"{self.calibration_revision} requires --l1-certificate")
            self.l1_certificate_path = Path(self.l1_certificate).resolve()
        else:
            self.l1_certificate_path = None
        if self.c3_l3_rev or self.c3_v4_rev or self.c3_v5_rev:
            if self.l2_certificate is None or not str(self.l2_certificate).strip():
                raise ValueError(f"{self.calibration_revision} requires --l2-certificate")
            self.l2_certificate_path = Path(self.l2_certificate).resolve()
            if self.l2_certificate_path == self.l1_certificate_path:
                raise ValueError("--l1-certificate and --l2-certificate must point to distinct certificate files")
        else:
            self.l2_certificate_path = None
        if self.c3_v4_rev or self.c3_v5_rev:
            if self.transfer_certificate is None or not str(self.transfer_certificate).strip():
                raise ValueError(f"{self.calibration_revision} requires --transfer-certificate")
            self.transfer_certificate_path = Path(self.transfer_certificate).resolve()
            if self.transfer_certificate_path in (self.l1_certificate_path, self.l2_certificate_path):
                raise ValueError(
                    "--l1-certificate, --l2-certificate and --transfer-certificate must point to distinct files"
                )
        else:
            self.transfer_certificate_path = None
        if type(self.max_credits) is not int or not 1 <= self.max_credits <= 1000:
            raise ValueError("Credit limit must be an integer from 1 to 1000")
        if self.c3_rev and self.max_credits > C3_CAP:
            raise ValueError(f"{C3_REVISION} credit limit must be an integer from 1 to {C3_CAP}")
        if self.c3_l2_rev and self.max_credits > C3_L2_CAP:
            raise ValueError(f"{C3_L2_REVISION} credit limit must be an integer from 1 to {C3_L2_CAP}")
        if self.c3_l3_rev and self.max_credits > C3_L3_CAP:
            raise ValueError(f"{C3_L3_REVISION} credit limit must be an integer from 1 to {C3_L3_CAP}")
        if self.c3_v4_rev and self.max_credits > C3_V4_CAP:
            raise ValueError(f"{C3_V4_REVISION} credit limit must be an integer from 1 to {C3_V4_CAP}")
        if self.c3_v5_rev and self.max_credits > C3_V5_CAP:
            raise ValueError("C3-v5 credit limit exceeds 130")
        if not math.isfinite(self.cleanup_margin) or self.cleanup_margin <= 0:
            raise ValueError("Invalid cleanup margin")
        self.committed = 0
        self.by_block = defaultdict(int)
        self.redirect = 0
        self.wallet_delta = 0
        self.path = None
        self.state = {}
        self.global_path = None
        self.revision_blocks = {}
        self._queued_l0 = False
        self.other_gross = self.other_net = 0
        self._reset_refunds = {}
        self.lineage = dict(calibration_revision=self.calibration_revision,
                            global_gross_ceiling=GLOBAL_CEILING, global_net_ceiling=GLOBAL_CEILING)
        if self.dc:
            self.lineage.update(amendment_reason=DC_REASONS[self.calibration_revision],
                                dc_gross_ceiling=DC_GROSS_CEILINGS[self.calibration_revision],
                                dc_net_ceiling=DC_NET_CEILING)
        if self.c3_rev:
            self.lineage.update(amendment_reason=C3_REASON,
                                c3_gross_ceiling=C3_GROSS_CEILING,
                                c3_net_ceiling=C3_NET_CEILING)
        if self.c3_l2_rev:
            self.lineage.update(amendment_reason=C3_L2_REASON,
                                c3_v2_gross_ceiling=C3_L2_GROSS_CEILING,
                                c3_v2_net_ceiling=C3_L2_NET_CEILING,
                                c3_v2_min_wallet_credits=C3_L2_MIN_WALLET_AFTER,
                                l1_certificate_file=str(self.l1_certificate_path))
        if self.c3_l3_rev:
            self.lineage.update(amendment_reason=C3_L3_REASON,
                                c3_v3_gross_ceiling=C3_L3_GROSS_CEILING,
                                c3_v3_net_ceiling=C3_L3_NET_CEILING,
                                c3_v3_min_wallet_credits=C3_L3_MIN_WALLET_AFTER,
                                l1_certificate_file=str(self.l1_certificate_path),
                                l2_certificate_file=str(self.l2_certificate_path))
        if self.c3_v4_rev:
            self.lineage.update(amendment_reason=C3_V4_REASON,
                                c3_v4_gross_ceiling=C3_V4_GROSS_CEILING,
                                c3_v4_net_ceiling=C3_V4_NET_CEILING,
                                c3_v4_min_wallet_credits=C3_V4_MIN_WALLET_AFTER,
                                l1_certificate_file=str(self.l1_certificate_path),
                                l2_certificate_file=str(self.l2_certificate_path),
                                transfer_certificate_file=str(self.transfer_certificate_path))
        if self.c3_v5_rev:
            self.lineage.update(
                amendment_reason="Turn 15 nominal routine timing and packed one-second screen only.",
                c3_v5_gross_ceiling=C3_V5_GROSS_CEILING, c3_v5_net_ceiling=C3_V5_NET_CEILING,
                c3_v5_min_wallet_credits=C3_V5_MIN_WALLET_AFTER,
                l1_certificate_file=str(self.l1_certificate_path),
                l2_certificate_file=str(self.l2_certificate_path),
                transfer_certificate_file=str(self.transfer_certificate_path))
        if self.calibration_revision == DC_RECOVERY_REVISION and self.provider_recovery_note is not None:
            if not isinstance(self.provider_recovery_note, str) or not self.provider_recovery_note.strip():
                raise ValueError("Expected a non-empty --provider-recovery-note")
            self.lineage["provider_recovery_note"] = self.provider_recovery_note.strip()

    @contextmanager
    def locked(self, directory, mode, light, wind, parent_dir=None, global_budget_file=None):
        """Serialize reservations and checkpoints, including across CLI processes."""
        self._queued_l0 = False
        root = Path(directory).resolve()
        parent = Path(parent_dir).resolve() if parent_dir is not None else None
        self.parent_root = parent
        if self.c3_v5_rev:
            if (mode not in ("live", "dry-run") or not parent or not global_budget_file or light != "lt-aeon-dlpv" or wind is not None
                    or root != parent.parent / "live_lt_aeon_dlpv_c3_v5"
                    or parent.name != "live_lt_aeon_dlpv_c3_v4"
                    or Path(global_budget_file).resolve() != parent.parent / GLOBAL_BUDGET_FILE
                    or any(Path(p).is_symlink() for p in (parent_dir, directory, global_budget_file))):
                raise ValueError("C3-v5 requires its canonical sibling, registry, parent and chamber")
            if (mode == "live") != (parent.parent == C3_V5_CAMPAIGN_DIR):
                raise ValueError("C3-v5 requires the registered live campaign or an isolated offline copy")
        if self.dc and mode == "live":
            if self.calibration_revision != DC_RECOVERY_REVISION:
                raise BudgetStop("Historical DC revisions are permanently locked")
            if "provider_recovery_note" not in self.lineage:
                raise ValueError("Live L0-DC-v1.2 requires a non-empty --provider-recovery-note")
            if not parent or light != "lt-aeon-dlpv" or wind or self.cleanup_margin != 6.:
                raise ValueError("Live L0-DC-v1.2 requires the registered Run-2 parent and lt-aeon-dlpv")
        if self.c3_rev:
            if not parent or wind or self.cleanup_margin != 6.:
                raise ValueError("C3-v1 requires a sealed L0-DC-v1.2 --parent-dir without wind and a 6 s cleanup margin")
            if mode == "live" and light != "lt-aeon-dlpv":
                raise ValueError("Live C3-v1 requires lt-aeon-dlpv")
        if self.c3_l2_rev:
            if not parent or wind or self.cleanup_margin != 6.:
                raise ValueError("C3-v2 requires a sealed C3-v1 --parent-dir without wind and a 6 s cleanup margin")
            if mode == "live" and light != "lt-aeon-dlpv":
                raise ValueError("Live C3-v2 requires lt-aeon-dlpv")
        if self.c3_l3_rev:
            if not parent or wind or self.cleanup_margin != 6.:
                raise ValueError("C3-v3 requires a sealed C3-v2 --parent-dir without wind and a 6 s cleanup margin")
            if mode == "live" and light != "lt-aeon-dlpv":
                raise ValueError("Live C3-v3 requires lt-aeon-dlpv")
        if self.c3_v4_rev:
            if not parent or wind or self.cleanup_margin != 6.:
                raise ValueError("C3-v4 requires a sealed C3-v3 --parent-dir without wind and a 6 s cleanup margin")
            if mode == "live" and light != "lt-aeon-dlpv":
                raise ValueError("Live C3-v4 requires lt-aeon-dlpv")
        if (self.dc or self.c3_rev or self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev) and mode == "dry-run" and global_budget_file is None:
            raise ValueError(f"{self.calibration_revision} dry runs require an isolated --global-budget-file")
        if mode == "live" and not self.c3_v5_rev:
            global_budget_file = require_live_budget(root, light, global_budget_file)
        elif global_budget_file is None and parent is not None:
            global_budget_file = root.parent / GLOBAL_BUDGET_FILE
        if global_budget_file is not None:
            self.global_path = Path(global_budget_file).resolve()
            self.lineage["global_budget_file"] = str(self.global_path)
        self.path = root / BUDGET_FILE
        if parent and (root.is_relative_to(parent) or self.global_path.is_relative_to(parent)):
            raise ValueError("Parent evidence must remain read-only")
        if self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev:
            if (self.l1_certificate_path is None or self.l1_certificate_path.is_symlink()
                    or not self.l1_certificate_path.is_file()):
                raise ValueError("Missing or invalid --l1-certificate file")
            if (self.l1_certificate_path.is_relative_to(parent)
                    or self.l1_certificate_path.is_relative_to(root)):
                raise ValueError("L1 certificate must reside outside parent and child custody directories")
            if self.c3_l3_rev or self.c3_v4_rev:
                if (self.l2_certificate_path is None or self.l2_certificate_path.is_symlink()
                        or not self.l2_certificate_path.is_file()):
                    raise ValueError("Missing or invalid --l2-certificate file")
                if (self.l2_certificate_path.is_relative_to(parent)
                        or self.l2_certificate_path.is_relative_to(root)):
                    raise ValueError("L2 certificate must reside outside parent and child custody directories")
            if self.c3_v4_rev:
                if (self.transfer_certificate_path is None or self.transfer_certificate_path.is_symlink()
                        or not self.transfer_certificate_path.is_file()):
                    raise ValueError("Missing or invalid --transfer-certificate file")
                if (self.transfer_certificate_path.is_relative_to(parent)
                        or self.transfer_certificate_path.is_relative_to(root)):
                    raise ValueError("Transfer certificate must reside outside parent and child custody directories")
            if not self.path.exists() and root.exists() and any(root.iterdir()):
                raise ValueError(f"{self.calibration_revision} requires a fresh empty child output directory")
        for target in (root, self.global_path):
            if target and any((ancestor / BUDGET_FILE).is_file() for ancestor in target.parents
                              if ancestor != root):
                raise ValueError("Cannot nest a generation or global budget in another pilot archive")
        if self.global_path == self.path:
            raise ValueError("Global and local budget files must differ")
        if self.global_path and self.global_path.parent == root and (
                self.global_path.name in {"pilot_calibration.json", "pilot_report.md",
                                          "pilot_custody_manifest.json", "events.jsonl", "dc_plan.json"}
                or self.global_path.suffix == ".csv"):
            raise ValueError("Global budget cannot replace custody evidence")
        with ExitStack() as locks:
            if self.global_path:
                self.global_fd = locks.enter_context(_budget_lock(self.global_path.parent))
            if self.c3_v5_rev:
                self._check_l4a_siblings()
                _bind_c3_v5_parent(self, parent)
                self._l4a_checkpoints = {self.global_path: C3_V5_REGISTRY_SHA256, self.path: None}
            elif parent:
                parent_opts = ({"c3": True} if self.c3_rev
                               else {"c3_l2": True} if self.c3_l2_rev
                               else {"c3_l3": True} if self.c3_l3_rev
                               else {"c3_v4": True} if self.c3_v4_rev else {})
                lineage, self.parent_calibration = _parent_lineage(
                    parent, mode, self.global_path, dc=self.dc, **parent_opts)
                self.lineage.update(lineage)
                if self.c3_rev:
                    if (mode == "live" or (light and light != "mock-light-mk2")) and lineage["parent_chamber_id"] != light:
                        raise ValueError("C3-v1 chamber disagrees with sealed L0-DC-v1.2 parent")
                    if self.parent_calibration.get("calibration_revision") != DC_RECOVERY_REVISION:
                        raise ValueError("C3-v1 requires a sealed L0-DC-v1.2 parent")
                    ancestor_dir = self.parent_calibration.get("parent_dir")
                    if not ancestor_dir:
                        raise ValueError("C3-v1 parent is missing its L0-v2.1 ancestor lineage")
                    ancestor_path = Path(ancestor_dir).resolve()
                    if root.is_relative_to(ancestor_path) or self.global_path.is_relative_to(ancestor_path):
                        raise ValueError("Ancestor evidence must remain read-only")
                    ancestor_lineage, self.ancestor_calibration = _parent_lineage(
                        ancestor_path, mode, self.global_path, dc=True)
                    if (self.ancestor_calibration.get("calibration_revision") != CALIBRATION_REVISION
                            or ancestor_lineage["parent_manifest_sha256"] != self.parent_calibration.get("parent_manifest_sha256")
                            or ancestor_lineage["parent_state_sha256"] != self.parent_calibration.get("parent_state_sha256")
                            or ancestor_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v1 ancestor L0-v2.1 lineage mismatch")
                if self.c3_l2_rev:
                    if (mode == "live" or (light and light != "mock-light-mk2")) and lineage["parent_chamber_id"] != light:
                        raise ValueError("C3-v2 chamber disagrees with sealed C3-v1 parent")
                    if self.parent_calibration.get("calibration_revision") != C3_REVISION:
                        raise ValueError("C3-v2 requires a sealed C3-v1 parent")
                    dc_dir = self.parent_calibration.get("parent_dir")
                    if not dc_dir:
                        raise ValueError("C3-v2 parent is missing its L0-DC-v1.2 lineage")
                    dc_path = Path(dc_dir).resolve()
                    if (root.is_relative_to(dc_path) or self.global_path.is_relative_to(dc_path)
                            or self.l1_certificate_path.is_relative_to(dc_path)):
                        raise ValueError("L0-DC-v1.2 evidence must remain read-only")
                    dc_lineage, self.dc_parent_calibration = _parent_lineage(
                        dc_path, mode, self.global_path, dc=True, c3=True)
                    if (self.dc_parent_calibration.get("calibration_revision") != DC_RECOVERY_REVISION
                            or dc_lineage["parent_manifest_sha256"] != self.parent_calibration.get("parent_manifest_sha256")
                            or dc_lineage["parent_state_sha256"] != self.parent_calibration.get("parent_state_sha256")
                            or dc_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v2 parent L0-DC-v1.2 lineage mismatch")
                    ancestor_dir = self.dc_parent_calibration.get("parent_dir")
                    if not ancestor_dir:
                        raise ValueError("C3-v2 L0-DC-v1.2 parent is missing its L0-v2.1 ancestor lineage")
                    ancestor_path = Path(ancestor_dir).resolve()
                    if (root.is_relative_to(ancestor_path) or self.global_path.is_relative_to(ancestor_path)
                            or self.l1_certificate_path.is_relative_to(ancestor_path)):
                        raise ValueError("Ancestor evidence must remain read-only")
                    ancestor_lineage, self.ancestor_calibration = _parent_lineage(
                        ancestor_path, mode, self.global_path, dc=True)
                    if (self.ancestor_calibration.get("calibration_revision") != CALIBRATION_REVISION
                            or ancestor_lineage["parent_manifest_sha256"] != self.dc_parent_calibration.get("parent_manifest_sha256")
                            or ancestor_lineage["parent_state_sha256"] != self.dc_parent_calibration.get("parent_state_sha256")
                            or ancestor_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v2 ancestor L0-v2.1 lineage mismatch")
                    self.certified_l1_bundle = verify_l1_certificate(
                        self.l1_certificate_path, parent, global_budget_file=self.global_path,
                        ignore_generations={str(root)}, mode=mode,
                    )
                    self.lineage.update(
                        l1_certificate_version=self.certified_l1_bundle["certificate_version"],
                        l1_certificate_sha256=self.certified_l1_bundle["certificate_sha256"],
                    )
                if self.c3_l3_rev:
                    if (mode == "live" or (light and light != "mock-light-mk2")) and lineage["parent_chamber_id"] != light:
                        raise ValueError("C3-v3 chamber disagrees with sealed C3-v2 parent")
                    if self.parent_calibration.get("calibration_revision") != C3_L2_REVISION:
                        raise ValueError("C3-v3 requires a sealed C3-v2 parent")
                    if (self.parent_calibration.get("l2_ready") is not False
                            or self.parent_calibration.get("L2", {}).get("qualified_reference") is not None):
                        raise ValueError("C3-v3 requires sealed C3-v2 to preserve l2_ready=False and qualified_reference=None")
                    c3_v1_dir = self.parent_calibration.get("parent_dir")
                    if not c3_v1_dir:
                        raise ValueError("C3-v3 parent is missing its C3-v1 lineage")
                    c3_v1_path = Path(c3_v1_dir).resolve()
                    self.c3_v1_parent_root = c3_v1_path
                    if (root.is_relative_to(c3_v1_path) or self.global_path.is_relative_to(c3_v1_path)
                            or self.l1_certificate_path.is_relative_to(c3_v1_path)
                            or self.l2_certificate_path.is_relative_to(c3_v1_path)):
                        raise ValueError("C3-v1 evidence must remain read-only")
                    c3_v1_lineage, self.c3_v1_parent_calibration = _parent_lineage(
                        c3_v1_path, mode, self.global_path, dc=True, c3_l2=True)
                    if (self.c3_v1_parent_calibration.get("calibration_revision") != C3_REVISION
                            or c3_v1_lineage["parent_manifest_sha256"] != self.parent_calibration.get("parent_manifest_sha256")
                            or c3_v1_lineage["parent_state_sha256"] != self.parent_calibration.get("parent_state_sha256")
                            or c3_v1_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v3 parent C3-v1 lineage mismatch")
                    dc_dir = self.c3_v1_parent_calibration.get("parent_dir")
                    if not dc_dir:
                        raise ValueError("C3-v3 C3-v1 parent is missing its L0-DC-v1.2 lineage")
                    dc_path = Path(dc_dir).resolve()
                    if (root.is_relative_to(dc_path) or self.global_path.is_relative_to(dc_path)
                            or self.l1_certificate_path.is_relative_to(dc_path)
                            or self.l2_certificate_path.is_relative_to(dc_path)):
                        raise ValueError("L0-DC-v1.2 evidence must remain read-only")
                    dc_lineage, self.dc_parent_calibration = _parent_lineage(
                        dc_path, mode, self.global_path, dc=True, c3=True)
                    if (self.dc_parent_calibration.get("calibration_revision") != DC_RECOVERY_REVISION
                            or dc_lineage["parent_manifest_sha256"] != self.c3_v1_parent_calibration.get("parent_manifest_sha256")
                            or dc_lineage["parent_state_sha256"] != self.c3_v1_parent_calibration.get("parent_state_sha256")
                            or dc_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v3 ancestor L0-DC-v1.2 lineage mismatch")
                    ancestor_dir = self.dc_parent_calibration.get("parent_dir")
                    if not ancestor_dir:
                        raise ValueError("C3-v3 L0-DC-v1.2 ancestor is missing its L0-v2.1 ancestor lineage")
                    ancestor_path = Path(ancestor_dir).resolve()
                    if (root.is_relative_to(ancestor_path) or self.global_path.is_relative_to(ancestor_path)
                            or self.l1_certificate_path.is_relative_to(ancestor_path)
                            or self.l2_certificate_path.is_relative_to(ancestor_path)):
                        raise ValueError("Ancestor evidence must remain read-only")
                    ancestor_lineage, self.ancestor_calibration = _parent_lineage(
                        ancestor_path, mode, self.global_path, dc=True)
                    if (self.ancestor_calibration.get("calibration_revision") != CALIBRATION_REVISION
                            or ancestor_lineage["parent_manifest_sha256"] != self.dc_parent_calibration.get("parent_manifest_sha256")
                            or ancestor_lineage["parent_state_sha256"] != self.dc_parent_calibration.get("parent_state_sha256")
                            or ancestor_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v3 ancestor L0-v2.1 lineage mismatch")
                    self.certified_l1_bundle = verify_l1_certificate(
                        self.l1_certificate_path, c3_v1_path, global_budget_file=self.global_path,
                        ignore_generations={str(root)}, mode=mode,
                    )
                    self.certified_l2_bundle = verify_l2_certificate(
                        self.l2_certificate_path, parent, c3_v1_dir=c3_v1_path,
                        l1_certificate=self.l1_certificate_path, global_budget_file=self.global_path,
                        ignore_generations={str(root)}, mode=mode,
                    )
                    if self.certified_l2_bundle["l1_certificate_sha256"] != self.certified_l1_bundle["certificate_sha256"]:
                        raise ValueError("L2 certificate L1 digest binding disagrees with verified L1 certificate")
                    self.lineage.update(
                        l1_certificate_version=self.certified_l1_bundle["certificate_version"],
                        l1_certificate_sha256=self.certified_l1_bundle["certificate_sha256"],
                        l2_certificate_version=self.certified_l2_bundle["certificate_version"],
                        l2_certificate_sha256=self.certified_l2_bundle["certificate_sha256"],
                    )
                if self.c3_v4_rev:
                    if (mode == "live" or (light and light != "mock-light-mk2")) and lineage["parent_chamber_id"] != light:
                        raise ValueError("C3-v4 chamber disagrees with sealed C3-v3 parent")
                    if self.parent_calibration.get("calibration_revision") != C3_L3_REVISION:
                        raise ValueError("C3-v4 requires a sealed C3-v3 parent")
                    parent_l3 = self.parent_calibration.get("L3", {})
                    if (self.parent_calibration.get("status") != "partial"
                            or self.parent_calibration.get("l2_ready") is not False
                            or self.parent_calibration.get("L2", {}).get("qualified_reference") is not None
                            or parent_l3.get("entry_check_passed") is not False
                            or parent_l3.get("entry_check", {}).get("passed") is not False
                            or parent_l3.get("trials") != []):
                        raise ValueError(
                            "C3-v4 requires sealed C3-v3 partial parent with failed entry check, "
                            "zero diagnostic trials, l2_ready=False and qualified_reference=None"
                        )
                    c3_v2_dir = self.parent_calibration.get("parent_dir")
                    if not c3_v2_dir:
                        raise ValueError("C3-v4 parent is missing its C3-v2 lineage")
                    c3_v2_path = Path(c3_v2_dir).resolve()
                    self.c3_v2_parent_root = c3_v2_path
                    cert_paths = (self.l1_certificate_path, self.l2_certificate_path, self.transfer_certificate_path)
                    if (root.is_relative_to(c3_v2_path) or self.global_path.is_relative_to(c3_v2_path)
                            or any(cp.is_relative_to(c3_v2_path) for cp in cert_paths)):
                        raise ValueError("C3-v2 evidence must remain read-only")
                    c3_v2_lineage, self.c3_v2_parent_calibration = _parent_lineage(
                        c3_v2_path, mode, self.global_path, dc=True, c3_l3=True
                    )
                    if (self.c3_v2_parent_calibration.get("calibration_revision") != C3_L2_REVISION
                            or self.c3_v2_parent_calibration.get("l2_ready") is not False
                            or self.c3_v2_parent_calibration.get("L2", {}).get("qualified_reference") is not None
                            or c3_v2_lineage["parent_manifest_sha256"] != self.parent_calibration.get("parent_manifest_sha256")
                            or c3_v2_lineage["parent_state_sha256"] != self.parent_calibration.get("parent_state_sha256")
                            or c3_v2_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v4 parent C3-v2 lineage mismatch")
                    c3_v1_dir = self.c3_v2_parent_calibration.get("parent_dir")
                    if not c3_v1_dir:
                        raise ValueError("C3-v4 C3-v2 ancestor is missing its C3-v1 lineage")
                    c3_v1_path = Path(c3_v1_dir).resolve()
                    self.c3_v1_parent_root = c3_v1_path
                    if (root.is_relative_to(c3_v1_path) or self.global_path.is_relative_to(c3_v1_path)
                            or any(cp.is_relative_to(c3_v1_path) for cp in cert_paths)):
                        raise ValueError("C3-v1 evidence must remain read-only")
                    c3_v1_lineage, self.c3_v1_parent_calibration = _parent_lineage(
                        c3_v1_path, mode, self.global_path, dc=True, c3_l2=True
                    )
                    if (self.c3_v1_parent_calibration.get("calibration_revision") != C3_REVISION
                            or c3_v1_lineage["parent_manifest_sha256"] != self.c3_v2_parent_calibration.get("parent_manifest_sha256")
                            or c3_v1_lineage["parent_state_sha256"] != self.c3_v2_parent_calibration.get("parent_state_sha256")
                            or c3_v1_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v4 ancestor C3-v1 lineage mismatch")
                    dc_dir = self.c3_v1_parent_calibration.get("parent_dir")
                    if not dc_dir:
                        raise ValueError("C3-v4 C3-v1 ancestor is missing its L0-DC-v1.2 lineage")
                    dc_path = Path(dc_dir).resolve()
                    if (root.is_relative_to(dc_path) or self.global_path.is_relative_to(dc_path)
                            or any(cp.is_relative_to(dc_path) for cp in cert_paths)):
                        raise ValueError("L0-DC-v1.2 evidence must remain read-only")
                    dc_lineage, self.dc_parent_calibration = _parent_lineage(
                        dc_path, mode, self.global_path, dc=True, c3=True
                    )
                    if (self.dc_parent_calibration.get("calibration_revision") != DC_RECOVERY_REVISION
                            or dc_lineage["parent_manifest_sha256"] != self.c3_v1_parent_calibration.get("parent_manifest_sha256")
                            or dc_lineage["parent_state_sha256"] != self.c3_v1_parent_calibration.get("parent_state_sha256")
                            or dc_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v4 ancestor L0-DC-v1.2 lineage mismatch")
                    ancestor_dir = self.dc_parent_calibration.get("parent_dir")
                    if not ancestor_dir:
                        raise ValueError("C3-v4 L0-DC-v1.2 ancestor is missing its L0-v2.1 ancestor lineage")
                    ancestor_path = Path(ancestor_dir).resolve()
                    if (root.is_relative_to(ancestor_path) or self.global_path.is_relative_to(ancestor_path)
                            or any(cp.is_relative_to(ancestor_path) for cp in cert_paths)):
                        raise ValueError("Ancestor evidence must remain read-only")
                    ancestor_lineage, self.ancestor_calibration = _parent_lineage(
                        ancestor_path, mode, self.global_path, dc=True
                    )
                    if (self.ancestor_calibration.get("calibration_revision") != CALIBRATION_REVISION
                            or ancestor_lineage["parent_manifest_sha256"] != self.dc_parent_calibration.get("parent_manifest_sha256")
                            or ancestor_lineage["parent_state_sha256"] != self.dc_parent_calibration.get("parent_state_sha256")
                            or ancestor_lineage["parent_chamber_id"] != lineage["parent_chamber_id"]):
                        raise ValueError("C3-v4 ancestor L0-v2.1 lineage mismatch")
                    self.certified_l1_bundle = verify_l1_certificate(
                        self.l1_certificate_path, c3_v1_path, global_budget_file=self.global_path,
                        ignore_generations={str(root)}, mode=mode,
                    )
                    self.certified_l2_bundle = verify_l2_certificate(
                        self.l2_certificate_path, c3_v2_path, c3_v1_dir=c3_v1_path,
                        l1_certificate=self.l1_certificate_path, global_budget_file=self.global_path,
                        ignore_generations={str(root)}, mode=mode,
                    )
                    self.certified_transfer_bundle = verify_l2_transfer_certificate(
                        self.transfer_certificate_path, parent, c3_v2_dir=c3_v2_path, c3_v1_dir=c3_v1_path,
                        l1_certificate=self.l1_certificate_path, l2_certificate=self.l2_certificate_path,
                        global_budget_file=self.global_path, ignore_generations={str(root)}, mode=mode,
                    )
                    if (self.certified_l2_bundle["l1_certificate_sha256"] != self.certified_l1_bundle["certificate_sha256"]
                            or self.certified_transfer_bundle["l1_certificate_sha256"] != self.certified_l1_bundle["certificate_sha256"]
                            or self.certified_transfer_bundle["l2_certificate_sha256"] != self.certified_l2_bundle["certificate_sha256"]):
                        raise ValueError("Transfer certificate digest binding disagrees with verified L1/L2 certificates")
                    self.lineage.update(
                        l1_certificate_version=self.certified_l1_bundle["certificate_version"],
                        l1_certificate_sha256=self.certified_l1_bundle["certificate_sha256"],
                        l2_certificate_version=self.certified_l2_bundle["certificate_version"],
                        l2_certificate_sha256=self.certified_l2_bundle["certificate_sha256"],
                        transfer_certificate_version=self.certified_transfer_bundle["certificate_version"],
                        transfer_certificate_sha256=self.certified_transfer_bundle["certificate_sha256"],
                    )
            self.dir_fd = (self.global_fd if self.global_path and self.global_path.parent == root
                           else locks.enter_context(_budget_lock(root)))
            if self.c3_v5_rev and any(root.iterdir()):
                raise BudgetStop("C3-v5 requires fresh output and forbids resume")
            self.state = dict(protocol=PROTOCOL_ID, mode=mode, light=light, wind=wind, **self.lineage)
            if self.path.exists():
                state = json.loads(self.path.read_text(encoding="utf8"))
                if (state["protocol"] != PROTOCOL_ID or state["mode"] != mode
                        or state["light"] != light or (wind and state["wind"] not in (None, wind))):
                    raise ValueError("Pilot budget belongs to another mode or chamber")
                if (any(state.get(k) != v for k, v in self.lineage.items())
                        or state.get("global_budget_file") != self.lineage.get("global_budget_file")
                        or state.get("parent_dir") != self.lineage.get("parent_dir")):
                    raise ValueError("Immutable calibration revision or budget lineage mismatch")
                self.state = state
                if wind:
                    state["wind"] = wind
                self.committed = state["reserved_credits"]
                self.wallet_delta = state["wallet_delta"]
                self.by_block.update(state["by_block"])
                self.redirect = state["redirected_wind_seconds"]
                if (type(self.committed) is not int or type(self.wallet_delta) is not int
                        or not 0 <= self.wallet_delta <= self.committed <= 1000
                        or self.redirect not in (0, CAPS["W1"] + CAPS["W2"])
                        or any(b not in CAPS or type(n) is not int or not 0 <= n <= self.limit(b)
                               for b, n in self.by_block.items())
                        or sum(self.by_block.values()) != self.committed):
                    raise ValueError("Inconsistent pilot budget")
            elif any(root.glob("run-*/events.jsonl")):
                raise ValueError("Existing pilot evidence has no budget state")
            elif (root / "events.jsonl").exists():
                # Preserve the pre-ledger synthetic fixture in its original
                # directory. Never reset a live or previously metered pilot.
                legacy = root / "pilot_calibration.json"
                if mode != "dry-run" or not legacy.is_file():
                    raise ValueError("Existing pilot evidence has no budget state")
                fixture = json.loads(legacy.read_text(encoding="utf8"))
                if fixture.get("mode") != "dry-run" or "cumulative_reserved_credits" in fixture:
                    raise ValueError("Missing pilot budget state")
            if self.global_path:
                self._reconcile_generations(parent, mode)
                if parent:
                    if self.dc:
                        # The sealed parent predates any later sibling reservations and refunds.
                        source = self.parent_calibration
                        source_gross = source.get("global_gross_reserved", source["cumulative_reserved_credits"])
                        source_net = source.get("global_net_spent", source["cumulative_wallet_delta"])
                        gross = max(self.other_gross, source_gross)
                        net = max(self.other_net, source_net)
                    elif self.c3_rev or self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev:
                        source = self.parent_calibration
                        source_gross = source.get("global_gross_reserved", source["cumulative_reserved_credits"])
                        source_net = source.get("global_net_spent", source["cumulative_wallet_delta"])
                        gross = max(self.state.get("prior_reserved_credits", self.other_gross), source_gross)
                        net = max(self.state.get("prior_wallet_spent", self.other_net), source_net)
                    else:
                        # Resumable generations retain their original starting totals.
                        gross = self.state.get("prior_reserved_credits", self.other_gross)
                        net = self.state.get("prior_wallet_spent", self.other_net)
                    if gross > self.other_gross or net > self.other_net:
                        raise ValueError("Global history is missing prior reservations or spending")
                    self.lineage.update(prior_reserved_credits=gross, prior_wallet_spent=net,
                                        prior_refund_credits=gross - net,
                                        generation_gross_ceiling=GLOBAL_CEILING - gross,
                                        expected_wallet_before_generation=self.lineage["starting_wallet_credits"] - net)
                    self.state.update(self.lineage)
            if self.dc and mode == "live" and not self.l0_reserved():
                if (self.lineage.get("parent_manifest_sha256") != RUN2_MANIFEST_SHA256
                        or self.other_gross != 320 or self.other_net != 117
                        or self.provider_reset_refunded_credits != 120
                        or self.lineage.get("expected_wallet_before_generation") != 883
                        or not all("L0" in self.revision_blocks.get(rev, {}) for rev in DC_REVISIONS[:2])):
                    raise ValueError("Unverified L0-DC-v1.2 parent, prior reservations or wallet history")
            if self.c3_rev and not self.l1_reserved():
                if (self.other_gross + self.max_credits > C3_GROSS_CEILING
                        or self.other_net + self.max_credits > C3_NET_CEILING):
                    raise ValueError("Prior reservations or spending exceed C3-v1 global release ceilings")
                if mode == "live":
                    if (self.lineage.get("parent_manifest_sha256") != DC_RECOVERY_MANIFEST_SHA256
                            or self.lineage.get("parent_state_sha256") != DC_RECOVERY_STATE_SHA256
                            or self.parent_calibration.get("parent_manifest_sha256") != RUN2_MANIFEST_SHA256
                            or DC_RECOVERY_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or RUN2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or self.other_gross != 380 or self.other_net != 160
                            or self.provider_reset_refunded_credits != 120
                            or self.lineage.get("expected_wallet_before_generation") != 840
                            or not all("L0" in self.revision_blocks.get(rev, {})
                                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
                        raise ValueError("Unverified C3-v1 parent, prior reservations or wallet history")
            if self.c3_l2_rev and not self.l2_reserved():
                starting_wallet = self.lineage.get("starting_wallet_credits", GLOBAL_CEILING)
                if (self.other_gross + self.max_credits > C3_L2_GROSS_CEILING
                        or self.other_net + self.max_credits > C3_L2_NET_CEILING
                        or starting_wallet - (self.other_net + self.max_credits) < C3_L2_MIN_WALLET_AFTER):
                    raise ValueError("Prior reservations or spending exceed C3-v2 global release ceilings")
                if mode == "live":
                    if (self.lineage.get("parent_manifest_sha256") != C3_V1_MANIFEST_SHA256
                            or self.lineage.get("parent_state_sha256") != C3_V1_STATE_SHA256
                            or self.parent_calibration.get("parent_manifest_sha256") != DC_RECOVERY_MANIFEST_SHA256
                            or self.parent_calibration.get("parent_state_sha256") != DC_RECOVERY_STATE_SHA256
                            or self.dc_parent_calibration.get("parent_manifest_sha256") != RUN2_MANIFEST_SHA256
                            or C3_V1_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or DC_RECOVERY_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or RUN2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or self.other_gross != 490 or self.other_net != 230
                            or self.provider_reset_refunded_credits != 120
                            or self.lineage.get("expected_wallet_before_generation") != C3_L2_EXPECTED_WALLET_BEFORE
                            or "L1" not in self.revision_blocks.get(C3_REVISION, {})
                            or not all("L0" in self.revision_blocks.get(rev, {})
                                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
                        raise ValueError("Unverified C3-v2 parent, prior reservations or wallet history")
            if self.c3_l3_rev and not self.l3_reserved():
                starting_wallet = self.lineage.get("starting_wallet_credits", GLOBAL_CEILING)
                if (self.other_gross + self.max_credits > C3_L3_GROSS_CEILING
                        or self.other_net + self.max_credits > C3_L3_NET_CEILING
                        or starting_wallet - (self.other_net + self.max_credits) < C3_L3_MIN_WALLET_AFTER):
                    raise ValueError("Prior reservations or spending exceed C3-v3 global release ceilings")
                if mode == "live":
                    if (self.lineage.get("parent_manifest_sha256") != C3_V2_MANIFEST_SHA256
                            or self.lineage.get("parent_state_sha256") != C3_V2_STATE_SHA256
                            or self.parent_calibration.get("parent_manifest_sha256") != C3_V1_MANIFEST_SHA256
                            or self.parent_calibration.get("parent_state_sha256") != C3_V1_STATE_SHA256
                            or self.c3_v1_parent_calibration.get("parent_manifest_sha256") != DC_RECOVERY_MANIFEST_SHA256
                            or self.c3_v1_parent_calibration.get("parent_state_sha256") != DC_RECOVERY_STATE_SHA256
                            or self.dc_parent_calibration.get("parent_manifest_sha256") != RUN2_MANIFEST_SHA256
                            or C3_V2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or C3_V1_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or DC_RECOVERY_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or RUN2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or self.other_gross != 635 or self.other_net != 343
                            or self.provider_reset_refunded_credits != 120
                            or self.lineage.get("expected_wallet_before_generation") != C3_L3_EXPECTED_WALLET_BEFORE
                            or "L2" not in self.revision_blocks.get(C3_L2_REVISION, {})
                            or "L1" not in self.revision_blocks.get(C3_REVISION, {})
                            or not all("L0" in self.revision_blocks.get(rev, {})
                                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
                        raise ValueError("Unverified C3-v3 parent, prior reservations or wallet history")
            if self.c3_v4_rev and not self.l3_reserved():
                starting_wallet = self.lineage.get("starting_wallet_credits", GLOBAL_CEILING)
                if (self.other_gross + self.max_credits > C3_V4_GROSS_CEILING
                        or self.other_net + self.max_credits > C3_V4_NET_CEILING
                        or starting_wallet - (self.other_net + self.max_credits) < C3_V4_MIN_WALLET_AFTER):
                    raise ValueError("Prior reservations or spending exceed C3-v4 global release ceilings")
                if mode == "live":
                    if (self.lineage.get("parent_manifest_sha256") != C3_V3_MANIFEST_SHA256
                            or self.lineage.get("parent_state_sha256") != C3_V3_STATE_SHA256
                            or self.parent_calibration.get("parent_manifest_sha256") != C3_V2_MANIFEST_SHA256
                            or self.parent_calibration.get("parent_state_sha256") != C3_V2_STATE_SHA256
                            or self.c3_v2_parent_calibration.get("parent_manifest_sha256") != C3_V1_MANIFEST_SHA256
                            or self.c3_v2_parent_calibration.get("parent_state_sha256") != C3_V1_STATE_SHA256
                            or self.c3_v1_parent_calibration.get("parent_manifest_sha256") != DC_RECOVERY_MANIFEST_SHA256
                            or self.c3_v1_parent_calibration.get("parent_state_sha256") != DC_RECOVERY_STATE_SHA256
                            or self.dc_parent_calibration.get("parent_manifest_sha256") != RUN2_MANIFEST_SHA256
                            or C3_V3_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or C3_V2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or C3_V1_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or DC_RECOVERY_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or RUN2_SESSION_ID not in self.lineage.get("parent_session_ids", ())
                            or len(self.registry.get("generations", {})) != 8
                            or self.other_gross != 755 or self.other_net != 380
                            or self.provider_reset_refunded_credits != 120
                            or self.lineage.get("expected_wallet_before_generation") != C3_V4_EXPECTED_WALLET_BEFORE
                            or "L3" not in self.revision_blocks.get(C3_L3_REVISION, {})
                            or "L2" not in self.revision_blocks.get(C3_L2_REVISION, {})
                            or "L1" not in self.revision_blocks.get(C3_REVISION, {})
                            or not all("L0" in self.revision_blocks.get(rev, {})
                                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
                        raise ValueError("Unverified C3-v4 parent, 8-generation history or wallet ledger")
            previous = self._previous()
            if self.c3_rev:
                previous = _c3_materialized_state(self, previous)
            elif self.c3_l2_rev:
                previous = _c3_v2_materialized_state(self, previous)
            elif self.c3_l3_rev:
                previous = _c3_v3_materialized_state(self, previous)
            elif self.c3_v4_rev:
                previous = _c3_v4_materialized_state(self, previous)
            elif self.c3_v5_rev:
                if (not self.available("L4A")
                        or self.lineage["expected_wallet_before_generation"] != C3_V5_EXPECTED_WALLET_BEFORE):
                    raise BudgetStop("C3-v5 requires an unused 130-credit slot and the 870/462 ledger")
                previous = _c3_v5_materialized_state(self, previous)
            yield previous

    def _check_l4a_siblings(self):
        """Check even unregistered siblings under the campaign lock."""
        if self.global_path.parent == C3_V5_CAMPAIGN_DIR and _l4a_mirror_destination().exists():
            raise BudgetStop("C3-v5 already has an archived reservation")
        for checkpoint in self.global_path.parent.glob(f"*/{BUDGET_FILE}"):
            if json.loads(checkpoint.read_bytes()).get("calibration_revision") == C3_V5_REVISION:
                raise BudgetStop("C3-v5 has already been reserved in this campaign")

    def _index_reservations(self, directory, state):
        # The original, unversioned Run 1 counts toward gross and net only.
        revision = state.get("calibration_revision")
        if not revision:
            return
        for block, reserved in state["by_block"].items():
            if not reserved:
                continue
            owners = self.revision_blocks.setdefault(revision, {}).setdefault(block, {})
            if ((block == "L0"
                 or (revision == C3_REVISION and block == "L1")
                 or (revision == C3_L2_REVISION and block == "L2")
                 or (revision == C3_L3_REVISION and block == "L3")
                 or (revision == C3_V4_REVISION and block == "L3")
                 or (revision == C3_V5_REVISION and block == "L4A"))
                    and owners and directory not in owners):
                raise ValueError(f"Duplicate {block} reservations for one calibration revision")
            owners[directory] = reserved

    def _provider_reset_refund(self, directory, entry, state, mode):
        """Audit only a fully reconciled, sealed reset of the entire generation."""
        if not state["reserved_credits"] or state["wallet_delta"] or state.get("wallet_reconciled") is not True:
            return
        legacy_digest, session = LEGACY_INTERRUPTION_SEALS.get(entry["state_sha256"], (None, None))
        digest = state.get("interrupted_manifest_sha256") or legacy_digest
        if not digest:
            return
        checkpoint = _checkpoint_path(directory, state.get("interrupted_calibration", "pilot_calibration.json"))
        _, seal, calibration = _verified_custody(checkpoint, state, mode, digest)
        reserved = state["reserved_credits"]
        if (seal.get("status") != "interrupted" or calibration.get("status") != "interrupted"
                or seal["raw_frames"] != 0 or calibration.get("interruption") != "LabError"
                or calibration.get("wallet_reconciled") is not True
                or calibration.get("wallet_delta") != 0 or calibration.get("cumulative_wallet_delta") != 0
                or calibration.get("reserved_credits") != reserved
                or calibration.get("cumulative_reserved_credits") != reserved
                or calibration.get("calibration_revision") != state.get("calibration_revision")):
            return
        events = [json.loads(line) for line in (checkpoint.parent / "events.jsonl").read_bytes().splitlines()]
        sequence = ("preflight", "opening", "interrupted", "reconciled")
        relevant = [e for e in events if e["event"] in (*sequence, "session", "dispatch")]
        if tuple(e["event"] for e in relevant) != sequence:
            return
        preflight, opening, interruption, reconciled = relevant
        if (opening["duration"] != reserved or interruption["reason"] != "LabError"
                or reconciled["matched"] is not True or reconciled["delta"] != 0):
            return
        if legacy_digest:
            # Only the two pinned histories may substitute counts for wallet rows.
            if reconciled["recent_transactions"] != preflight["recent_transactions"] + 2:
                return
        else:
            evidence = calibration.get("provider_reset_evidence")
            if not isinstance(evidence, dict):
                return
            pair = _reset_pair((), (evidence.get("charge"), evidence.get("refund")), reserved)
            if not pair or pair != evidence:
                return
            session = pair["session_id"]
        self._reset_refunds.setdefault(session, reserved)

    def _reconcile_generations(self, parent, mode):
        """Count each directory once, refusing missing or diverged checkpoints."""
        self.registry = dict(protocol=PROTOCOL_ID, mode=mode, generations={})
        original = self.parent_calibration.get("global_budget_file")
        extended = self.dc or self.c3_rev or self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev
        if self.c3_v5_rev:
            # The pinned registry contains absolute historical keys. Read the
            # sibling files just verified against the mirror, including on replay.
            self.registry = _read_registry(self.global_path, "live")
            self.registry["mode"] = mode
        elif self.global_path.exists():
            # A byte-for-byte copy of the parent's registry may seed a DC/C3
            # rehearsal. Never change modes on the original or an alias.
            if (extended and mode == "dry-run" and original and not self.global_path.samefile(original)
                    and self.global_path.read_bytes() == Path(original).read_bytes()):
                self.registry = dict(_read_registry(Path(original), self.parent_calibration["mode"]), mode=mode)
            else:
                self.registry = _read_registry(self.global_path, mode)
        if extended and original:
            # Only an offline replay may use another registry. Import the full
            # digest-bound history once, then verify it on every invocation.
            if original != str(self.global_path):
                source = _read_registry(Path(original), self.parent_calibration["mode"])
                if not self.global_path.exists():
                    self.registry = dict(source, mode=mode)
                for key, entry in source["generations"].items():
                    local = self.registry["generations"].get(key, {})
                    if any(local.get(k) != v for k, v in entry.items()):
                        raise ValueError("Isolated registry disagrees with parent history")
            if str(parent) not in self.registry["generations"]:
                raise ValueError("Registered parent missing from global budget")
            ancestor = self.parent_calibration.get("parent_dir")
            if ancestor:
                archived = self.registry["generations"].get(ancestor, {})
                if archived.get("manifest_sha256") != self.parent_calibration["parent_manifest_sha256"]:
                    raise ValueError("Missing or changed ancestor manifest")
                if (self.c3_rev or self.c3_l2_rev or self.c3_l3_rev or self.c3_v4_rev) and archived.get("state_sha256") != self.parent_calibration.get("parent_state_sha256"):
                    raise ValueError("Missing or changed ancestor state")
            if self.c3_l2_rev:
                grand = self.dc_parent_calibration.get("parent_dir")
                archived_grand = self.registry["generations"].get(grand, {}) if grand else {}
                if (archived_grand.get("manifest_sha256") != self.dc_parent_calibration.get("parent_manifest_sha256")
                        or archived_grand.get("state_sha256") != self.dc_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed L0-v2.1 ancestor in global budget")
            if self.c3_l3_rev:
                dc_anc = self.c3_v1_parent_calibration.get("parent_dir")
                archived_dc = self.registry["generations"].get(dc_anc, {}) if dc_anc else {}
                if (archived_dc.get("manifest_sha256") != self.c3_v1_parent_calibration.get("parent_manifest_sha256")
                        or archived_dc.get("state_sha256") != self.c3_v1_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed L0-DC-v1.2 ancestor in global budget")
                grand = self.dc_parent_calibration.get("parent_dir")
                archived_grand = self.registry["generations"].get(grand, {}) if grand else {}
                if (archived_grand.get("manifest_sha256") != self.dc_parent_calibration.get("parent_manifest_sha256")
                        or archived_grand.get("state_sha256") != self.dc_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed L0-v2.1 ancestor in global budget")
            if self.c3_v4_rev:
                c3_v1_anc = self.c3_v2_parent_calibration.get("parent_dir")
                archived_v1 = self.registry["generations"].get(c3_v1_anc, {}) if c3_v1_anc else {}
                if (archived_v1.get("manifest_sha256") != self.c3_v2_parent_calibration.get("parent_manifest_sha256")
                        or archived_v1.get("state_sha256") != self.c3_v2_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed C3-v1 ancestor in global budget")
                dc_anc = self.c3_v1_parent_calibration.get("parent_dir")
                archived_dc = self.registry["generations"].get(dc_anc, {}) if dc_anc else {}
                if (archived_dc.get("manifest_sha256") != self.c3_v1_parent_calibration.get("parent_manifest_sha256")
                        or archived_dc.get("state_sha256") != self.c3_v1_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed L0-DC-v1.2 ancestor in global budget")
                grand = self.dc_parent_calibration.get("parent_dir")
                archived_grand = self.registry["generations"].get(grand, {}) if grand else {}
                if (archived_grand.get("manifest_sha256") != self.dc_parent_calibration.get("parent_manifest_sha256")
                        or archived_grand.get("state_sha256") != self.dc_parent_calibration.get("parent_state_sha256")):
                    raise ValueError("Missing or changed L0-v2.1 ancestor in global budget")
        generations = self.registry["generations"]
        if self.c3_v5_rev:
            entry = next(e for key, e in generations.items() if Path(key).name == parent.name)
            entry["manifest_sha256"] = self.lineage["parent_manifest_sha256"]
        elif parent:
            data = (parent / BUDGET_FILE).read_bytes()
            state = json.loads(data)
            generations.setdefault(str(parent), dict(
                reserved_credits=state["reserved_credits"], wallet_delta=state["wallet_delta"],
                state_sha256=_sha(data)))
            entry = generations[str(parent)]
            if extended and entry["state_sha256"] != self.lineage["parent_state_sha256"]:
                raise ValueError("Parent state digest mismatch")
            digest = self.lineage["parent_manifest_sha256"]
            if entry.setdefault("manifest_sha256", digest) != digest:
                raise ValueError("Parent manifest has changed")
        if self.path.exists() and str(self.path.parent) not in generations:
            raise ValueError("Generation missing from global budget")
        # Rebuild from digest-verified checkpoints, including older registries
        # that predate the shared revision index.
        self.revision_blocks = {}
        self.other_gross = self.other_net = 0
        self._reset_refunds.clear()
        for directory, entry in generations.items():
            generation = self.global_path.parent / Path(directory).name if self.c3_v5_rev else Path(directory)
            path = generation / BUDGET_FILE
            data = path.read_bytes()
            state = json.loads(data)
            if (entry["state_sha256"] != _sha(data)
                    or entry["reserved_credits"] != state["reserved_credits"]
                    or entry["wallet_delta"] != state["wallet_delta"]
                    or not 0 <= state["wallet_delta"] <= state["reserved_credits"] <= GLOBAL_CEILING):
                raise ValueError("Global and local budget checkpoints disagree")
            self._index_reservations(directory, state)
            self._provider_reset_refund(path.parent, entry, state, mode)
            if path == self.path:
                if "manifest_sha256" in entry:
                    raise ValueError("An archived generation cannot be resumed")
                continue
            if not self.c3_v5_rev and "manifest_sha256" in entry and Path(directory) != parent:
                archived, _ = _parent_lineage(Path(directory), mode, self.global_path, dc=extended)
                if archived["parent_manifest_sha256"] != entry["manifest_sha256"]:
                    raise ValueError("Registered parent manifest has changed")
            self.other_gross += state["reserved_credits"]
            self.other_net += state["wallet_delta"]
        if self.registry.get("revision_blocks", self.revision_blocks) != self.revision_blocks:
            raise ValueError("Global revision reservations disagree with registered generations")
        self.registry["revision_blocks"] = self.revision_blocks
        if self._global_headroom() < 0:
            raise ValueError("Global budget exceeded")

    def _global_headroom(self):
        # Refund classifications never supply authority to reserve another credit.
        return GLOBAL_CEILING - max(self.other_gross + self.committed, self.other_net + self.wallet_delta)

    @property
    def provider_reset_refunded_credits(self):
        return sum(self._reset_refunds.values())

    def record_provider_reset(self, pair):
        """Include a verified opening reset in the totals sealed by this run."""
        self._reset_refunds.setdefault(pair["session_id"], pair["refund"]["amount"])

    @property
    def effective_gross_reserved(self):
        return self.other_gross + self.committed - self.provider_reset_refunded_credits

    def totals(self):
        return dict(global_gross_reserved=self.other_gross + self.committed,
                    global_net_spent=self.other_net + self.wallet_delta,
                    provider_reset_refunded_credits=self.provider_reset_refunded_credits,
                    effective_gross_reserved=self.effective_gross_reserved)

    def check_wallet(self, balance, duration):
        if self.c3_v5_rev:
            if (type(balance) is not int or balance != C3_V5_EXPECTED_WALLET_BEFORE
                    or duration != C3_V5_CAP or balance - duration < C3_V5_MIN_WALLET_AFTER
                    or self.committed or self.wallet_delta):
                raise BudgetStop("C3-v5 requires exactly 538 credits before its single reservation")
            self._l4a_wallet_checked = True
            return
        if balance < duration:
            raise BudgetStop("Wallet cannot fund the planned reservation")
        if self.dc and "expected_wallet_before_generation" in self.lineage:
            if balance != self.lineage["expected_wallet_before_generation"]:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
        elif self.c3_rev and "expected_wallet_before_generation" in self.lineage:
            if balance != self.lineage["expected_wallet_before_generation"] - self.wallet_delta:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
        elif self.c3_l2_rev and "expected_wallet_before_generation" in self.lineage:
            if balance != self.lineage["expected_wallet_before_generation"] - self.wallet_delta:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
            if balance - duration < C3_L2_MIN_WALLET_AFTER:
                raise BudgetStop("Planned C3-v2 reservation breaches minimum wallet floor")
        elif self.c3_l3_rev and "expected_wallet_before_generation" in self.lineage:
            if balance != self.lineage["expected_wallet_before_generation"] - self.wallet_delta:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
            if balance - duration < C3_L3_MIN_WALLET_AFTER:
                raise BudgetStop("Planned C3-v3 reservation breaches minimum wallet floor")
        elif self.c3_v4_rev and "expected_wallet_before_generation" in self.lineage:
            if self.committed or self.wallet_delta:
                raise BudgetStop("C3-v4 does not permit resume after any reservation")
            if balance != self.lineage["expected_wallet_before_generation"]:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
            if balance - duration < C3_V4_MIN_WALLET_AFTER:
                raise BudgetStop("Planned C3-v4 reservation breaches minimum wallet floor")
        elif self.state.get("mode") == "live" and "parent_dir" in self.lineage:
            if balance != self.lineage["starting_wallet_credits"] - self.totals()["global_net_spent"]:
                raise BudgetStop("Unexpected live wallet balance")

    def _previous(self):
        """Resume only from an intact calibration sealed by this pilot."""
        if self.state.get("wallet_reconciled") is False:
            raise CalibrationStop("Unreconciled wallet prevents calibration reuse")
        if "calibration" not in self.state:
            return {}
        data = _checkpoint_path(self.path.parent, self.state["calibration"]).read_bytes()
        if _sha(data) != self.state["calibration_sha256"]:
            raise ValueError("Previous calibration does not match the budget checkpoint")
        previous = json.loads(data)
        if previous.get("wallet_reconciled") is not True:
            raise CalibrationStop("Unreconciled wallet prevents calibration reuse")
        # JSON object keys are strings, but acquisition indexes by hardware setting.
        for stage, key in (("L1", "nominal_signal"), ("L1", "centered_nominal_signal"),
                           ("L1", "phase_by_level"), ("L4", "carryover")):
            if key in previous.get(stage, {}):
                previous[stage][key] = {int(k) if k.isdecimal() else k: v
                                        for k, v in previous[stage][key].items()}
        return previous

    def persist(self):
        if self.path is None or (self.c3_v5_rev and not self.committed):
            return
        self.state.update(reserved_credits=self.committed, wallet_delta=self.wallet_delta,
                          by_block=dict(self.by_block), redirected_wind_seconds=self.redirect,
                          **self.totals())
        data = _encode(self.state, 2).encode()
        if self.global_path:
            # Global first. A crash between writes fails reconciliation closed.
            self._index_reservations(str(self.path.parent), self.state)
            self.registry["generations"][str(self.path.parent)] = dict(
                reserved_credits=self.committed, wallet_delta=self.wallet_delta, state_sha256=_sha(data))
            self.registry.update(global_gross_reserved=self.state["global_gross_reserved"],
                                 global_net_spent=self.state["global_net_spent"],
                                 global_gross_ceiling=GLOBAL_CEILING, global_net_ceiling=GLOBAL_CEILING)
            _write_budget(self.global_path, self.global_fd, _encode(self.registry, 2).encode(),
                          checkpoints=self._l4a_checkpoints if self.c3_v5_rev else None)
        _write_budget(self.path, self.dir_fd, data,
                      checkpoints=self._l4a_checkpoints if self.c3_v5_rev else None)

    def limit(self, block):
        if self.dc:
            return DC_CAP if block == "L0" else 0
        if self.c3_rev:
            return C3_CAP if block == "L1" else 0
        if self.c3_l2_rev:
            return C3_L2_CAP if block == "L2" else 0
        if self.c3_l3_rev:
            return C3_L3_CAP if block == "L3" else 0
        if self.c3_v4_rev:
            return C3_V4_CAP if block == "L3" else 0
        if self.c3_v5_rev:
            return C3_V5_CAP if block == "L4A" else 0
        if block == "L4A":
            return 0
        if self.redirect and block in ("W1", "W2"):
            return 0
        return CAPS[block] + (self.redirect if block == "Reserve" else 0)

    def l0_reserved(self):
        revision = self.lineage["calibration_revision"]
        return bool(self.by_block.get("L0") or "L0" in self.revision_blocks.get(revision, {}))

    def l1_reserved(self):
        revision = self.lineage["calibration_revision"]
        return bool(self.by_block.get("L1") or "L1" in self.revision_blocks.get(revision, {}))

    def l2_reserved(self):
        revision = self.lineage["calibration_revision"]
        return bool(self.by_block.get("L2") or "L2" in self.revision_blocks.get(revision, {}))

    def l3_reserved(self):
        revision = self.lineage["calibration_revision"]
        return bool(self.by_block.get("L3") or "L3" in self.revision_blocks.get(revision, {}))

    def available(self, block):
        if self.c3_v5_rev:
            if (block != "L4A" or self.max_credits != C3_V5_CAP or self.committed or self.wallet_delta
                    or self.by_block.get("L4A") or self.revision_blocks.get(C3_V5_REVISION)
                    or self.other_gross != 870 or self.other_net != 462
                    or self.provider_reset_refunded_credits != 120
                    or self.other_gross + C3_V5_CAP > C3_V5_GROSS_CEILING
                    or self.other_net + C3_V5_CAP > C3_V5_NET_CEILING):
                return 0
            return C3_V5_CAP
        if block == "L0" and self.l0_reserved() and not self._queued_l0:
            return 0
        if self.dc:
            totals = self.totals()
            if (block != "L0" or self.max_credits < DC_CAP
                    or totals["global_gross_reserved"] + DC_CAP > DC_GROSS_CEILINGS[self.calibration_revision]
                    or totals["global_net_spent"] + DC_CAP > DC_NET_CEILING):
                return 0
            return DC_CAP
        if self.c3_rev:
            if block != "L1" or self.l1_reserved():
                return 0
            totals = self.totals()
            gross_rem = C3_GROSS_CEILING - totals["global_gross_reserved"]
            net_rem = C3_NET_CEILING - totals["global_net_spent"]
            return max(0, min(self.limit("L1") - self.by_block["L1"], self.max_credits - self.committed,
                              gross_rem, net_rem, self._global_headroom()))
        if self.c3_l2_rev:
            if block != "L2" or self.l2_reserved():
                return 0
            totals = self.totals()
            gross_rem = C3_L2_GROSS_CEILING - totals["global_gross_reserved"]
            net_rem = C3_L2_NET_CEILING - totals["global_net_spent"]
            return max(0, min(self.limit("L2") - self.by_block["L2"], self.max_credits - self.committed,
                              gross_rem, net_rem, self._global_headroom()))
        if self.c3_l3_rev:
            if block != "L3" or self.l3_reserved():
                return 0
            totals = self.totals()
            gross_rem = C3_L3_GROSS_CEILING - totals["global_gross_reserved"]
            net_rem = C3_L3_NET_CEILING - totals["global_net_spent"]
            return max(0, min(self.limit("L3") - self.by_block["L3"], self.max_credits - self.committed,
                              gross_rem, net_rem, self._global_headroom()))
        if self.c3_v4_rev:
            if block != "L3" or self.committed or self.l3_reserved():
                return 0
            totals = self.totals()
            gross_rem = C3_V4_GROSS_CEILING - totals["global_gross_reserved"]
            net_rem = C3_V4_NET_CEILING - totals["global_net_spent"]
            return max(0, min(self.limit("L3") - self.by_block["L3"], self.max_credits - self.committed,
                              gross_rem, net_rem, self._global_headroom()))
        return max(0, min(self.limit(block) - self.by_block[block], self.max_credits - self.committed,
                          self._global_headroom()))

    def commit(self, block, amount, *, queue=False):
        if self.c3_v5_rev and (
                queue or block != "L4A" or amount != C3_V5_CAP or self.path is None
                or not getattr(self, "_l4a_wallet_checked", False)
                or not getattr(self, "_l4a_admitted", False)):
            raise BudgetStop("C3-v5 requires one admitted interactive L4A reservation")
        # Queue quotes accrue within one invocation under the same lock.
        if self.dc and (queue or block != "L0" or amount != DC_CAP):
            raise BudgetStop(f"{self.calibration_revision} permits one interactive 60-credit L0 reservation")
        if self.c3_rev:
            if queue or block != "L1":
                raise BudgetStop(f"{self.calibration_revision} permits one interactive L1 reservation up to {C3_CAP} credits")
            if self.l1_reserved():
                raise BudgetStop("L1 has already been reserved for this calibration revision")
        if self.c3_l2_rev:
            if queue or block != "L2":
                raise BudgetStop(f"{self.calibration_revision} permits one interactive L2 reservation up to {C3_L2_CAP} credits")
            if self.l2_reserved():
                raise BudgetStop("L2 has already been reserved for this calibration revision")
        if self.c3_l3_rev:
            if queue or block != "L3":
                raise BudgetStop(f"{self.calibration_revision} permits one interactive L3 reservation up to {C3_L3_CAP} credits")
            if self.l3_reserved():
                raise BudgetStop("L3 has already been reserved for this calibration revision")
        if self.c3_v4_rev:
            if queue or block != "L3":
                raise BudgetStop(f"{self.calibration_revision} permits one interactive L3 reservation up to {C3_V4_CAP} credits")
            if self.committed or self.l3_reserved():
                raise BudgetStop("C3-v4 forbids resume after reservation; L3 has already been reserved for this calibration revision")
        if block == "L0" and self.l0_reserved() and not (queue and self._queued_l0):
            raise BudgetStop("L0 has already been reserved for this calibration revision")
        if type(amount) is not int or not 0 < amount <= self.available(block):
            raise BudgetStop("Reservation or quote exceeds remaining cap")
        if block == "L0":
            self._queued_l0 = queue
        self.by_block[block] += amount
        self.committed += amount
        self.persist()  # Durable before a paid call, even if the reply is lost.

    def fits(self, remaining, estimate):
        return 0 <= estimate and remaining >= estimate + self.cleanup_margin


class ChamberSessionAdapter(Protocol):
    """The paid boundary. All methods have an offline equivalent."""

    deadline_ts: float
    cleanup_ts: float
    def call(self, operation, *args, **kwargs): ...
    def clock(self) -> float: ...
    def wallet(self) -> int: ...
    def transactions(self) -> list: ...
    def inspect(self, chamber_id: str, config: str, queue: bool) -> dict: ...
    def session(self, chamber_id: str, config: str, duration: int): ...
    def protocol(self, chamber_id: str, config: str) -> lab.Protocol: ...
    def download(self, experiment_id: str) -> tuple[pd.DataFrame, dict]: ...


class LiveChamberAdapter:
    clock = staticmethod(time.monotonic)
    deadline_ts = cleanup_ts = math.inf

    def call(self, operation, *args, cleanup=False, **kwargs):
        """Bound the whole SDK call, including login, redirects and streamed reads.

        SDK 1.0.0 uses two different requests entry points with no timeout
        option. Use a POSIX main-thread watchdog scoped to each call.
        """
        remaining = (self.cleanup_ts if cleanup else self.deadline_ts) - self.clock()
        if cleanup and remaining <= 0:
            # Even a late response must trigger a bounded attempt to release
            # hardware. The caller records the actual overrun and stops.
            remaining = 1.
        if remaining <= 0:
            raise BudgetStop("Block deadline reached")
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError("Remote Lab requires an available watchdog timer")

        def expired(*_):
            if remaining <= HTTP_TIMEOUT_S and not cleanup:
                raise BudgetStop("Block deadline reached during SDK request")
            raise TimeoutError("Remote Lab request timeout")

        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, min(HTTP_TIMEOUT_S, remaining))
            return operation(*args, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    def __init__(self, credentials_file=None):
        credentials = None
        if credentials_file is None:
            user = os.getenv("CAUSALCHAMBER_USER")
            password = os.getenv("CAUSALCHAMBER_PASSWORD")
            if user or password:
                if not user or not password:
                    raise ValueError("Both Remote Lab environment variables are required")
                credentials = (user, password)
            else:
                credentials_file = "~/.config/causalchamber/credentials.ini"
        path = str(Path(credentials_file).expanduser()) if credentials_file else None
        try:
            self.rlab = self.call(lab.login, credentials_file=path, credentials=credentials, verbose=False)
        except Exception:
            raise RuntimeError("Remote Lab login failed") from None

    def wallet(self):
        return self.call(self.rlab.get_account)["wallet"]["credits"]

    def transactions(self):
        return self.call(self.rlab.get_transactions, verbose=False)

    def inspect(self, chamber_id, config, queue):
        data = self.call(self.rlab.get_chamber, chamber_id, verbose=False)
        mode = "queue" if queue else "interactive"
        valid = any(c["chamber_config"] == config and str(c["config_version"]) == "1.1"
                    for c in data["configs"])
        if (data["chamber_id"] != chamber_id or data["chamber_model"] != MODELS[config]
                or data["mode"] != mode or not valid or data["chamber_state"] == "unavailable"
                or (not queue and data.get("session") is not None)):
            raise CalibrationStop("Chamber, availability, configuration or mode mismatch")
        return {"chamber_id": chamber_id, "model": data["chamber_model"], "mode": mode,
                "config": config, "config_version": "1.1",
                "codebase_version": data.get("codebase_version"), "chamber_state": data["chamber_state"],
                "idle": "session" in data and data["session"] is None}

    @contextmanager
    def session(self, chamber_id, config, duration):
        # Session.__exit__ calls stop once, including on exceptions. SDK warnings
        # on a second failure may include unfiltered provider error text.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", module=r"causalchamber\.lab\.lab")
            session = self.call(self.rlab.new_session, chamber_id, config, duration, verbose=False)
            # V1 opens in new_session. __enter__ only returns the chamber.
            try:
                yield session.__enter__()
            finally:
                self.call(session.__exit__, *sys.exc_info(), cleanup=True)

    def protocol(self, chamber_id, config):
        return self.call(self.rlab.new_experiment, chamber_id, config)

    def download(self, experiment_id):
        deadline = self.deadline_ts if math.isfinite(self.deadline_ts) else self.clock() + HTTP_TIMEOUT_S
        status = None
        try:
            while True:
                if self.clock() >= deadline:
                    raise BudgetStop("Queue deadline reached")
                job = self.call(self.rlab.get_experiment, experiment_id)
                status = job["status"]
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise BudgetStop("Queue deadline reached during polling")
                if status == "DONE":
                    break
                if status in ("CANCELED", "FAILED", "STOPPING"):
                    raise RuntimeError("Queue experiment did not complete")
                time.sleep(min(2., remaining))
        finally:
            if status not in ("DONE", "CANCELED", "FAILED", "STOPPING"):
                self.call(self.rlab.cancel_experiment, experiment_id, cleanup=True)
        with tempfile.TemporaryDirectory() as root:
            data = self.call(self.rlab.download_data, experiment_id, root=root, verbose=False).dataframe
        if self.clock() >= deadline:
            raise BudgetStop("Queue deadline reached during download")
        return data, {k: job[k] for k in ("config_version", "codebase_version", "chamber_id",
                                         "chamber_config") if job.get(k) is not None}


class MockChamberAdapter:
    """Virtual clock and wallet. No Lab instance or credential lookup."""

    def __init__(self, *, seed=20261218, ir_drift=False, wind_mismatch=False,
                 switch_transient=False, slowdown=1.0, startup_s: float | None = None,
                 request_latency_s: float = 1.28, pre_opening_s: float | None = None, custody_s: float = 0.,
                 motor_s_per_deg: float | None = None, led_deadband: float = 13.0,
                 first_row_deficit: float | None = None, clip_channel: str | None = None,
                 clip_threshold_u: int | None = None, clip_spectrum: str | None = None,
                 incomplete_reply_on: str | None = None, dc_255_noise_scale: float | None = None,
                 clip_recipe: str | None = None, clip_on: str | None = None,
                 hardware_profile: str = "default", cv: float = .012):
        if hardware_profile not in ("default", "run2_lt_aeon_dlpv", "c3_lt_aeon_dlpv"):
            raise ValueError("Unknown mock hardware profile")
        if not math.isfinite(cv) or not 0 <= cv <= 1:
            raise ValueError("Mock cv must be a fractional SD in [0, 1]")
        self.hardware_profile = hardware_profile
        self.run2 = hardware_profile == "run2_lt_aeon_dlpv"
        self.c3_profile = hardware_profile == "c3_lt_aeon_dlpv"
        self.cv = cv if (self.run2 or self.c3_profile) else None
        self.cadence_s = .1110058 if self.c3_profile else (.11917 if self.run2 else .110)
        self.intervention_cadence_s = .1380123 if self.c3_profile else None
        self.theta_0_deg = 1.95 if self.c3_profile else (1.955 if self.run2 else 0.)
        self.ir_theta_0_deg = 1.995 if self.c3_profile else (1.351 if self.run2 else 0.)
        self.k_vis = .001 if self.c3_profile else (.00352 if self.run2 else None)
        self.k_ir = .0039 if self.c3_profile else (.00648 if self.run2 else None)
        if startup_s is None:
            startup_s = 26.078 if self.c3_profile else (26.6 if self.run2 else 27.)
        if pre_opening_s is None:
            pre_opening_s = 2.709 if self.c3_profile else (2.56 if self.run2 else 0.)
        if motor_s_per_deg is None:
            motor_s_per_deg = .00985396 if self.c3_profile else (.009854 if self.run2 else .010)
        if first_row_deficit is None:
            # Run 2 showed no systematic turn-on loss at operating intensities.
            first_row_deficit = 0. if (self.run2 or self.c3_profile) else .25
        if dc_255_noise_scale is None:
            dc_255_noise_scale = cv if (self.run2 or self.c3_profile) else .005
        # The optional image decoder announces missing torch on package import.
        with redirect_stdout(io.StringIO()):
            from causalchamber.simulators.lt.sensors.main import Deterministic
        if not math.isfinite(slowdown) or slowdown < 1:
            raise ValueError("Slowdown must be finite and at least one")
        if not all(math.isfinite(t) and t >= 0 for t in
                   (startup_s, request_latency_s, pre_opening_s, custody_s, motor_s_per_deg)):
            raise ValueError("Mock times must be finite and nonnegative")
        if not (0 <= led_deadband < 255 and 0 <= first_row_deficit <= 1):
            raise ValueError("Invalid LED deadband or first-row deficit")
        if clip_channel is not None and clip_channel not in OPTICAL_CHANNELS:
            raise ValueError("Expected an optical channel")
        if clip_threshold_u is not None and (clip_channel is None or type(clip_threshold_u) is not int
                                             or not 0 <= clip_threshold_u <= 255):
            raise ValueError("Clipping requires a channel and an integer level in [0, 255]")
        if clip_spectrum is not None and (clip_channel is None or clip_spectrum not in (*RGB, "white")):
            raise ValueError("Invalid clipping spectrum or missing channel")
        if not math.isfinite(dc_255_noise_scale) or not 0 <= dc_255_noise_scale <= 1:
            raise ValueError("Full-scale mock noise must be a fractional SD in [0, 1]")
        if clip_recipe is not None and (clip_recipe not in DC_RECIPES or not clip_channel):
            raise ValueError("Expected a DC recipe and clipping channel")
        if clip_on is not None and (clip_on not in DC_PLAN or not clip_channel):
            raise ValueError("Expected a DC submission and clipping channel")
        self.dc_255_noise_scale = dc_255_noise_scale
        self.clip_recipe = clip_recipe
        self.clip_on = clip_on
        self.startup_s = self.boot_s = startup_s
        self.request_latency_s = request_latency_s
        self.pre_opening_s = pre_opening_s
        self.custody_s = custody_s
        self.motor_s_per_deg = self.motion_s_per_deg = motor_s_per_deg
        self.led_deadband = led_deadband
        self.first_row_deficit = first_row_deficit
        self.clip_channel = clip_channel
        self.clip_spectrum = clip_spectrum
        self.clip_threshold_u = 1 if clip_threshold_u is None else clip_threshold_u
        self.incomplete_reply_on = incomplete_reply_on
        self.current_label = None
        self.dc = False
        self.slowdown = slowdown
        self.ir_drift = ir_drift
        self.wind_mismatch = wind_mismatch
        self.switch_transient = switch_transient
        self.rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        self.now = 0.0
        self._balance = None
        self.history = []
        self.counter = 0
        self.data = {}
        # Optical priors from causalchamber's tutorial_Deterministic.py,
        # fitted on separate hardware. Current uses the Run-1 scale in A.
        self.optics = Deterministic(
            S=np.array([[4.34165202, 2.8594438, 1.91565691],
                        [.89410569, 1.58679242, 2.68477163]]), d1=100, d2=170, d3=250,
            Ts=np.array([.42685688, .41231782, .46652526]),
            Tp=np.array([.2909342, .29624314, .30526271]),
            Tc=np.array([.00431032, .01447611, .02041075]),
            Q=np.full((1, 3), .00071), C0=.0595, A=1., a1=0., a2=0.)

    def _request_s(self, config):
        # Run 1 timed the light tunnel only. Preserve the independent wind
        # fixture until wind timing evidence is available.
        return (self.request_latency_s if config == "standard" else .06) * self.slowdown

    def _timeline(self, instructions, config, initial=None):
        """Use the same device times for queue quotes and simulated execution."""
        positions = dict(initial or {})
        changed = False
        for command in instructions:
            op, *args = command.split(",")
            if op == "WAIT":
                yield op, args, int(args[0]) / 1000
                continue
            if op == "MSR":
                n = int(args[0])
                if config == "standard" and self.c3_profile and self.intervention_cadence_s is not None and changed:
                    seconds = self.intervention_cadence_s + (n - 1) * self.cadence_s
                else:
                    cadence = .120 if not (self.run2 or self.c3_profile) and self.current_label in DC_PLAN else self.cadence_s
                    seconds = n * (cadence if config == "standard" else .085)
                changed = False
            else:
                changed = True
                name, value = args[0], float(args[1])
                travel = abs(value - positions.get(name, 0))
                positions[name] = value
                if config == "standard":
                    seconds = .005
                    if travel and name.startswith("pol_"):
                        # Run 2 measured the full moving-minus-stationary round trip.
                        seconds += self.motor_s_per_deg * travel + (0. if (self.run2 or self.c3_profile) else .05)
                else:
                    seconds = .002 + (.004 * travel if name == "hatch" else 0)
            yield op, args, seconds * self.slowdown

    def clock(self):
        return self.now

    @staticmethod
    def call(operation, *args, **kwargs):
        return operation(*args, **kwargs)

    @property
    def balance(self):
        return GLOBAL_CEILING if self._balance is None else self._balance

    @balance.setter
    def balance(self, value):
        self._balance = value

    def resume_wallet(self, balance):
        # Preserve any explicitly injected balance, including 1,000.
        if self._balance is None:
            self.balance = balance

    def wallet(self):
        return self.balance

    def transactions(self):
        return self.history.copy()

    def inspect(self, chamber_id, config, queue):
        if config == "standard" and not queue:
            self.now += self.pre_opening_s
            if self.dc:
                self.now = min(self.now, self.deadline_ts)
        return dict(chamber_id=chamber_id, model=MODELS[config], config=config,
                    config_version="1.1", codebase_version="offline-mk2", chamber_state="ready", idle=True,
                    mode="queue" if queue else "interactive")

    @contextmanager
    def session(self, chamber_id, config, duration, *, queued=False):
        self.counter += 1
        chamber = _MockSession(self, chamber_id, config, duration, queued=queued)
        try:
            yield chamber
        finally:
            chamber.stop()

    def protocol(self, chamber_id, config):
        return _MockProtocol(chamber_id, config, self)

    def download(self, experiment_id):
        return self.data.pop(experiment_id), {"codebase_version": "offline-mk2"}


class _MockSession(lab.Chamber):
    """Reuse v1's actual Chamber command builder and Batch serialization."""

    def __init__(self, owner, chamber_id, config, duration, *, queued=False):
        self.owner = owner
        self._config, self._chamber_id = config, chamber_id
        self._session_id = f"mock-{owner.counter}"
        self._chamber_model = MODELS[config]
        self._config_version, self._codebase_version = "1.1", "offline-mk2"
        self.start = owner.now
        self.end = owner.now + duration
        self.deadline = min(self.end, owner.deadline_ts) if owner.dc else self.end
        owner.balance -= duration
        if not queued:
            startup = owner.startup_s if config == "standard" else 1.8 * owner.slowdown
            owner.now = min(self.deadline, owner.now + startup)
        self.values = (dict(LIGHT_BASE, **_spectrum(0), pol_1=0, pol_2=0, diode_vis_3=1, t_vis_3=3)
                       if config == "standard" else dict(load_in=.01, load_out=.01, hatch=0))
        self.direction = {"pol_1": 0, "pol_2": 0}
        self.rising = False
        self.changed = False
        self.transient = self.count = 0
        self.pressure = 0.
        self.fans = np.zeros(2)

    def stop(self):
        self.owner.now = max(self.owner.now, min(self.end, self.owner.now + .1))
        refund = max(0, math.floor(self.end - self.owner.now))
        self.owner.balance += refund
        reserved = round(self.end - self.start)
        if getattr(self.owner, "l4a", False):
            self.owner.history.extend([
                dict(session_id=self.session_id, kind="charge", amount=-reserved),
                dict(session_id=self.session_id, kind="reconciliation", amount=refund)])
        else:
            self.owner.history.append(dict(session_id=self.session_id, amount=-reserved + refund))

    def _advance(self, seconds):
        if self.owner.now + seconds > self.deadline:
            self.owner.now = max(self.owner.now, self.deadline)
            raise BudgetStop("Mock acquisition deadline reached")
        self.owner.now += seconds
        if self.config == "full":
            opening = abs(self.values["hatch"]) / 45
            loads = np.array([self.values["load_in"], self.values["load_out"]])
            self.fans += (loads - self.fans) * (1 - math.exp(-seconds / .14))
            vent = 1 + (.55 if self.owner.wind_mismatch else -.55) * opening
            goal = 100 * (loads[0] ** 2 - loads[1] ** 2) * vent
            self.pressure += (goal - self.pressure) * (1 - math.exp(-seconds / (.2 + .2 * opening)))

    def _submit_instructions(self, instructions):
        self._advance(self.owner._request_s(self.config))
        rows = []
        for op, args, seconds in self.owner._timeline(instructions, self.config, self.values):
            if op == "SET":
                name, value = args[0], float(args[1])
                delta = value - self.values[name]
                if delta > 0 and name in RGB:
                    self.rising = True
                if delta and name.startswith("pol_"):
                    self.direction[name] = np.sign(delta)
                if delta and name in ("diode_vis_3", "t_vis_3"):
                    self.transient = 2
                self.values[name] = value
                self.changed = True
                self._advance(seconds)
            elif op == "WAIT":
                self._advance(seconds)
            else:
                count = int(args[0])
                first_step_s = (
                    self.owner.intervention_cadence_s * self.owner.slowdown
                    if (self.config == "standard" and self.owner.c3_profile
                        and self.owner.intervention_cadence_s is not None and self.changed and count > 1)
                    else seconds / count
                )
                rest_step_s = (seconds - first_step_s) / (count - 1) if count > 1 else first_step_s
                for frame_idx in range(count):
                    self._advance(first_step_s if frame_idx == 0 else rest_step_s)
                    self.count += 1
                    row = dict(self.values, timestamp=1_800_000_000 + self.owner.now,
                               counter=self.count, intervention=int(self.changed))
                    if self.config == "standard":
                        row.update(transient=self.transient, rising=self.rising, dir1=self.direction["pol_1"],
                                   dir2=self.direction["pol_2"])
                        self.rising = False
                        self.transient = max(0, self.transient - 1)
                    else:
                        ambient = 101325 + .4 * math.sin(self.owner.now / 6)
                        row.update(pressure_ambient=ambient, rpm_in=4500*self.fans[0],
                                   rpm_out=4500*self.fans[1], hatch_angle=self.values["hatch"],
                                   pressure_downwind=ambient+self.pressure+self.owner.rng.normal(0, .09))
                    rows.append(row)
                    self.changed = False
        if rows:
            frame = pd.DataFrame(rows)
            if self.config == "standard":
                self._light(frame)
            if self.owner.incomplete_reply_on and self.owner.current_label == self.owner.incomplete_reply_on:
                return frame.iloc[:-1]
            return frame

    def _dc_noise(self):
        """Generate controlled sample CVs, with independent patterns for each cell."""
        noise = []
        for recipe, _, count in DC_PLAN[self.owner.current_label]:
            level = max(DC_RECIPES[recipe])
            scale = self.owner.dc_255_noise_scale if level == 255 else .045
            z = self.owner.rng.normal(size=count)
            tail = z[2:]
            tail -= tail.mean()
            tail /= tail.std(ddof=1)
            noise.extend(z * scale if level else np.zeros(count))
        return np.asarray(noise)

    def _run2_signals(self, inp, raw):
        """Set distinct VIS and IR Malus phases in the digital encoder frame."""
        # Aligned counts at 192 from red, blue and the remainder of white.
        # Scale the full RGB vector so green and blue can reverse order in IR.
        reference_drive = 255 * (192 - 13) / (255 - 13)  # Run-2 LED knee at 13
        rgb = inp[list(RGB)].to_numpy() / reference_drive
        x = .046 * (np.rint(inp.pol_2.to_numpy() / .046) - np.rint(inp.pol_1.to_numpy() / .046))
        for name, aligned, phase, k, nominal_gain in (
                ("vis_3", (102., 181., 345.), self.owner.theta_0_deg, self.owner.k_vis, 4),
                ("ir_3", (1076., 663., 516.), self.owner.ir_theta_0_deg, self.owner.k_ir, 5)):
            gain = np.exp2((inp["diode_" + name] + inp["t_" + name]).to_numpy() - nominal_gain)
            raw[name] = (rgb @ aligned) * gain * (k + (1 - k) * np.cos(np.deg2rad(x - phase))**2)

    def _c3_signals(self, inp, raw):
        """Reproduce measured lt-aeon-dlpv C3-v1/C3-v2 optical scales and (0,3) alpha_hw."""
        rgb = inp[list(RGB)].to_numpy() / 255.0
        x = .046 * (np.rint(inp.pol_2.to_numpy() / .046) - np.rint(inp.pol_1.to_numpy() / .046))
        vis_gain = np.where(
            (inp["diode_vis_3"].to_numpy() == 0) & (inp["t_vis_3"].to_numpy() == 3),
            0.4006779661016949,
            np.exp2((inp["diode_vis_3"] + inp["t_vis_3"]).to_numpy() - 4),
        )
        k_vis = self.owner.k_vis
        raw["vis_3"] = (
            (rgb @ np.array([135.0, 257.5, 469.2]))
            * vis_gain
            * (k_vis + (1.0 - k_vis) * np.cos(np.deg2rad(x - self.owner.theta_0_deg)) ** 2)
        )
        ir_gain = np.exp2((inp["diode_ir_3"] + inp["t_ir_3"]).to_numpy() - 5)
        raw["ir_3"] = (
            ((rgb @ np.array([6.0, 4.2, 3.0]))
             + (rgb @ np.array([1425.0, 949.0, 684.0]))
             * np.cos(np.deg2rad(x - self.owner.ir_theta_0_deg)) ** 2)
            * ir_gain
            + 1.0
        )

    def _light(self, frame):
        inp = frame.copy()
        # Preserve the commanded RGB in custody. Apply the low-duty knee
        # to the effective light only, normalizing to full output at 255.
        knee = self.owner.led_deadband
        rgb = list(RGB)
        inp[rgb] = (inp[rgb] - knee).clip(lower=0) * (255 / (255 - knee))
        for i in (1, 2):
            inp[f"diode_ir_{i}"], inp[f"diode_vis_{i}"] = 2, 1
            inp[f"t_ir_{i}"] = inp[f"t_vis_{i}"] = 3
            inp[f"pol_{i}"] += .09 * frame.pop(f"dir{i}")
        if self.owner.c3_profile and any(self.owner.current_label == label for label, _ in _L4A_STREAMS):
            for name in _L4A_UPSTREAM:
                frame[name] = inp[name]
        inp["v_c"] = inp["v_angle_1"] = inp["v_angle_2"] = 5
        sim = self.owner.optics
        raw = dict(zip(sim.outputs_names, sim.simulate_from_inputs(inp), strict=True))
        if self.owner.run2:
            self._run2_signals(inp, raw)
        elif self.owner.c3_profile:
            self._c3_signals(inp, raw)
        transient = frame.pop("transient").to_numpy()
        rising = frame.pop("rising").to_numpy()
        for name, values in raw.items():
            signal = np.asarray(values).reshape(-1)
            if name == "current":
                frame["current_ls"] = signal + self.owner.rng.normal(0, .0002, len(frame))
            elif name.startswith("angle"):
                frame[name] = signal + self.owner.rng.normal(0, .025, len(frame))
                frame[name + "_digital"] = np.rint(signal / .046) * .046
            else:
                if name == "ir_3" and self.owner.ir_drift:
                    signal *= np.where(frame.diode_vis_3 == 0, 1.12, 1.)
                if name == "vis_3":
                    signal *= 1 - rising * self.owner.first_row_deficit
                    if self.owner.switch_transient:
                        signal *= 1 + transient * .05
                if self.owner.current_label in DC_PLAN:
                    # Distinct vis_3 offsets exercise both mode-specific baselines.
                    offset = np.where(frame.diode_vis_3 == 0, 12., 4.) if name == "vis_3" else 4.
                    counts = signal * (1 + self._dc_noise()) + offset
                elif self.owner.run2 or self.owner.c3_profile:
                    # Independent per-channel frame fluctuations plus ADC read
                    # noise. Extinction can legitimately reach the zero rail.
                    sd = np.hypot(self.owner.cv * signal, 1.) if self.owner.cv else 0.
                    counts = signal + self.owner.rng.normal(0, sd, len(signal))
                    if name.startswith("ir_"):
                        counts += 3.8
                else:
                    noise = self.owner.rng.normal(0, .7 + .00035 * signal)
                    counts = signal + noise + (3.8 if name.startswith("ir_") else 0)
                frame[name] = np.clip(np.rint(counts), 0, 65535).astype(int)
        if self.owner.clip_channel and self.owner.clip_on in (None, self.owner.current_label):
            level = frame[rgb].max(axis=1)
            saturated = level >= self.owner.clip_threshold_u
            if self.owner.clip_recipe:
                saturated = frame[rgb].eq(list(DC_RECIPES[self.owner.clip_recipe])).all(axis=1)
            if self.owner.clip_spectrum:
                for channel, value in _spectrum(level, self.owner.clip_spectrum).items():
                    saturated &= frame[channel] == value
            frame.loc[saturated, self.owner.clip_channel] = 65535


class _MockProtocol(lab.Protocol):
    def cost(self, verbose=True):
        device_s = sum(t for _, _, t in self._API._timeline(self.instructions, self.config))
        return math.ceil(self._API._request_s(self.config) + device_s + .1)

    def submit(self, tag=None):
        with self._API.session(self.chamber_id, self.config, self.cost(False), queued=True) as chamber:
            self._API.data[chamber.session_id] = chamber._submit_instructions(self.instructions)
            return chamber.session_id


# Shared acquisition

def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _encode(data, indent=None):
    return json.dumps(data, indent=indent, default=_json, allow_nan=False) + "\n"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _transport_error_class(exc):
    # Even a dynamically constructed exception name can contain provider text.
    name = type(exc).__name__
    return name if name in {
        "UserError", "LabError", "KeyboardInterrupt", "TimeoutError", "Timeout",
        "ReadTimeout", "ConnectTimeout", "ConnectionError", "ConnectionResetError",
        "ConnectionAbortedError", "ConnectionRefusedError", "HTTPError", "RequestException",
        "OSError", "RuntimeError", "ValueError", "TypeError", "BaseException", "Exception",
        "CalibrationStop", "BudgetStop",
    } else "UnexpectedError"


def _transport_diagnostic(exc, elapsed_s, wire=(), planned_frames=0):
    """Never stringify a provider error or parse its body, headers or URL."""
    def field(obj, key):
        try:
            return getattr(obj, key, None)
        except Exception:  # A broken SDK property must not mask the original stop.
            return None

    def identifier(key):
        value = field(exc, key)
        return value if type(value) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value) else None

    status = field(exc, "code")  # causalchamber 1.0.0
    if status is None:
        status = field(exc, "status_code")
    if status is None:
        status = field(exc, "http_status")
    if status is None:
        status = field(field(exc, "response"), "status_code")
    return dict(
        error_class=_transport_error_class(exc),
        http_status=status if type(status) is int and 400 <= status <= 599 else None,
        operation_count=len(wire), planned_frames=planned_frames,
        local_elapsed_s=elapsed_s if math.isfinite(elapsed_s) and elapsed_s >= 0 else None,
        plan_digest=_sha(_canonical_json_bytes(wire)),
        private=dict(request_id=identifier("request_id"), scheduler_id=identifier("scheduler_id")),
    )


class Custody:
    """Create each evidence file once. Repeated CLI runs get separate directories."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            self.root = Path(tempfile.mkdtemp(prefix="run-", dir=self.root))
        self.events = self.root / "events.jsonl"
        self.events.touch(mode=0o600, exist_ok=False)
        self.files = {}
        self.count = 0

    def log(self, kind, **fields):
        with self.events.open("a", encoding="utf8") as stream:
            stream.write(_encode(dict(utc=datetime.now(UTC).isoformat(),
                                      monotonic=time.monotonic(), event=kind, **fields)))
            stream.flush()
            os.fsync(stream.fileno())

    def save(self, name, contents):
        data = contents.encode()
        fd = os.open(self.root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.files[name] = _sha(data)

    def seal(self, result, report):
        self.save("pilot_calibration.json", _encode(result, 2))
        self.save("pilot_report.md", report)
        self.files[self.events.name] = _sha(self.events.read_bytes())
        manifest = dict(protocol=PROTOCOL_ID, mode=result["mode"], sha256=self.files,
                        raw_frames=self.count, status=result["status"])
        self.save("pilot_custody_manifest.json", _encode(manifest, 2))


class Pilot:
    def __init__(self, adapter: ChamberSessionAdapter, guard, custody, result, seed, queue,
                 budget_ceiling_usd=None):
        self.adapter = adapter
        self.guard = guard
        self.custody = custody
        self.results = result
        self.m = result.get("frames_per_observation", 1)
        contract = result.get("operating_contract", {})
        self.discard = contract.get("discard_frames_per_change", 0)
        self.settling_wait_ms = contract.get("settling_wait_ms", 0)
        self.probe_angle_deg = contract.get("probe_angle_deg", 45.)
        self.paired_k_values = tuple(contract.get("paired_k_values", (1, 4)))
        self.c3 = (guard.c3_rev or guard.c3_l2_rev or getattr(guard, "c3_l3_rev", False)
                   or getattr(guard, "c3_v4_rev", False)
                   or self.probe_angle_deg != 45 or max(self.paired_k_values) >= 10)
        self.c3_v5 = getattr(guard, "c3_v5_rev", False)
        self.branch_aware = contract.get("reference_strategy") == "ir_3_branch_aware"
        self.rng = np.random.default_rng(seed)
        self.queue = queue
        self.budget_ceiling_usd = budget_ceiling_usd
        self.chamber = None
        self.opening_duration = 0
        self.last_wall = 0.
        self.commanded_settings = {}
        self.block_submissions = []
        self.t_intervention_frame = None
        self.t_request_floor = None
        self.t_frame_floor = None
        self.t_intervention_frame_floor = None
        self.t_motion_per_deg_floor = None
        self._pending_l3_tail_estimate_s = 0.0
        if isinstance(adapter, MockChamberAdapter):
            adapter.dc = guard.dc
            adapter.l4a = self.c3_v5
        if guard.dc:
            self.dc_plan = _dc_plan()
            self.dc_frames = {}
            custody.save("dc_plan.json", _encode(self.dc_plan, 2))

    def _estimate(self, instructions, *, initial_positions=None):
        positions = (self.positions if initial_positions is None else initial_positions).copy()
        calibrated_request = (getattr(self.guard, "c3_l3_rev", False)
                              or getattr(self.guard, "c3_v4_rev", False) or self.c3_v5)
        seconds = self.t_request + (0. if calibrated_request else .05)
        if self.guard.dc:
            # No motion or waits. Allow 0.50 s for settings across both submissions.
            frames = sum(op[1] for op in instructions if op[0] == "measure")
            return seconds + .25 + frames * self.t_frame, positions
        changed = False
        for op, *args in instructions:
            if op == "measure":
                n = args[0]
                if changed and self.t_intervention_frame is not None:
                    seconds += self.t_intervention_frame + (n - 1) * self.t_frame
                else:
                    seconds += n * self.t_frame
                changed = False
            elif op == "wait":
                seconds += args[0] / 1000
            else:
                changed = True
                name, value = args
                seconds += .30 if name == "hatch" else .005
                if name in positions:
                    seconds += self.t_motion_per_deg * abs(value - positions[name]) + .05
                    positions[name] = value
        return seconds, positions

    def _resolve_rgb(self, level):
        if not isinstance(level, bool) and isinstance(level, (int, np.integer)) and int(level) == 0:
            return (0, 0, 0)
        if isinstance(level, str):
            return _recipe_rgb(level)
        spectrum = self.results.get("L0", {}).get("selected_spectrum")
        if spectrum not in (*RGB, "white"):
            raise CalibrationStop("Numeric illumination level requires a qualified L0 selected_spectrum")
        return _recipe_rgb(level, spectrum)

    def illuminate(self, level):
        """Write a complete RGB triplet, in safe order even across submissions."""
        rgb = self._resolve_rgb(level)
        changes = _rgb_transition(self.last_rgb, rgb)
        if self.last_rgb is not None:
            # Include unchanged settings for identical sham writes and readback.
            changes += [("set", name, value) for name, old, value in zip(RGB, self.last_rgb, rgb)
                        if old == value]
        self.last_rgb = rgb
        return changes

    def setup(self, level, p=0., mode=NOMINAL):
        return (sets(**LIGHT_BASE) + self.illuminate(level)
                + sets(pol_1=self.center + p, pol_2=0) + _mode(mode))

    @property
    def center(self):
        return self.results.get("L1", {}).get("pol_1_center_deg", 0.)

    @property
    def levels(self):
        return self.results.get("recipes") or self.results["L0"]["levels"]

    def delivery(self, level, p, theta):
        return self.illuminate(level) + sets(pol_1=self.center + p, pol_2=theta) + [measure(self.m)]

    def _operational_plan(self, instructions):
        """Charge settling once per group of writes, including identical sham writes."""
        if (self.config != "standard" or self.block == "L0"
                or not (self.discard or self.settling_wait_ms)):
            return instructions, []
        plan, excluded = [], []
        changed, offset = False, 0
        for command in instructions:
            if command[0] == "set":
                changed = True
            elif command[0] == "measure":
                if changed and self.settling_wait_ms:
                    plan.append(wait(self.settling_wait_ms))
                if changed and self.discard:
                    if self.discard > self.remaining() / self.t_frame:
                        raise BudgetStop("Insufficient time for discarded settling frames")
                    plan.append(measure(self.discard))
                    excluded.extend(range(offset, offset + self.discard))
                    offset += self.discard
                offset += command[1]
                changed = False
            plan.append(command)
        return plan, excluded

    def _admit_l4a(self, stage):
        """Price the complete pending suffix with the same cursors used by dispatch."""
        if len(self.l4a_plans) != 4 or not 0 <= self.l4a_next < 4:
            raise CalibrationStop("C3-v5 requires exactly four submissions")
        positions = self.positions.copy()
        prices = {}
        for i in range(self.l4a_next, 4):
            label, plan = self.l4a_plans[i]
            _validate_l4a_plan(i, label, plan)
            estimate, positions = self._estimate(plan, initial_positions=positions)
            prices[label] = estimate if math.isfinite(estimate) else None
            if i == self.l4a_next:
                current = (estimate, positions.copy())
        # At commit and opening, elapsed preflight is already on the clock.
        opening = (C3_V5_PRE_OPENING_S + C3_V5_BOOT_S if stage == "preflight"
                   else C3_V5_BOOT_S if stage in ("commit", "opening") else 0.)
        valid = all(p is not None and 0 < p < HTTP_TIMEOUT_S for p in prices.values())
        required = sum(prices.values()) + opening + self.guard.cleanup_margin if valid else None
        record = dict(stage=stage, next_request=self.l4a_next, estimates_s=prices,
                      initial_positions=self.positions.copy(), opening_s=opening, required_s=required)
        self.results["L4A"].setdefault("admission", []).append(record)
        self._check_l4a_remaining()
        return current

    def _check_l4a_remaining(self):
        """Use the latest clock and the entire priced suffix, including cleanup."""
        record = self.results["L4A"]["admission"][-1]
        required = record["required_s"]
        now = self.adapter.clock()
        remaining = self.adapter.cleanup_ts - now
        margin = remaining - required if required is not None and math.isfinite(remaining) else None
        admitted = margin is not None and margin >= 0 and remaining <= C3_V5_CAP
        record.update(remaining_s=remaining if math.isfinite(remaining) else None, margin_s=margin,
                      admitted=admitted)
        if not admitted:
            record["reason"] = "request watchdog" if required is None else "remaining time including cleanup"
            raise BudgetStop(f"L4A {record['stage']} refused by {record['reason']}")
        return now

    def _observe_l4a_latency(self, instructions, data):
        """Account for both axes between reads, including intermediate reversals."""
        pos = self.positions.copy()
        frames = []
        travel = waits = 0.
        writes = motors = 0
        for op, *args in instructions:
            if op == "set":
                name, value = args
                writes += 1
                if name in pos:
                    motors += 1
                    travel += abs(value - pos[name])
                    pos[name] = value
            elif op == "wait":
                waits += args[0] / 1000
            else:
                frames.append((travel, waits, .005 * writes + .05 * motors, bool(writes)))
                frames.extend([(0., 0., 0., False)] * (args[0] - 1))
                writes = motors = 0
                travel = waits = 0.
        if len(frames) != len(data) or not frames:
            raise CalibrationStop("Invalid L4A latency inputs")
        raw = self.last_wall - _duration(data)
        first_travel, first_wait, setup, changed = frames[0]
        unseen = (setup + first_wait + first_travel * self.t_motion_per_deg
                  + (self.t_intervention_frame if changed else self.t_frame))
        corrected = max(0., raw - unseen)
        self.t_request = max(self.t_request_floor, self.t_request, raw - first_wait)
        no_int, stationary, moving = [], [], []
        for dt, (distance, delay, overhead, changed) in zip(np.diff(data.timestamp), frames[1:]):
            if delay:
                continue
            if distance:
                moving.append((distance, dt - overhead))
            elif changed:
                stationary.append(float(dt))
            else:
                no_int.append(float(dt))
        if no_int:
            self.t_frame = max(self.t_frame_floor, self.t_frame, statistics.median(no_int))
        if stationary:
            self.t_intervention_frame = max(self.t_intervention_frame_floor, self.t_intervention_frame,
                                            statistics.median(stationary))
        motion = None
        if moving:
            motion = float(sum(max(0., dt - self.t_intervention_frame) for _, dt in moving)
                           / sum(distance for distance, _ in moving))
            self.t_motion_per_deg = max(self.t_motion_per_deg_floor, self.t_motion_per_deg, motion)
        self.last_request_overhead_s = corrected
        self.l4a_latency = dict(
            travel_deg=sum(x[0] for x in frames), travel_before_row_deg=[x[0] for x in frames],
            programmed_wait_s=sum(x[1] for x in frames), operations=len(instructions),
            wall_minus_span_s=raw, corrected_request_overhead_s=corrected,
            admission_request_s=self.t_request, motion_s_per_deg=motion,
            admission_motion_s_per_deg=self.t_motion_per_deg,
            admission_frame_s=self.t_frame, admission_intervention_frame_s=self.t_intervention_frame)
        for name, samples in (("no_intervention", no_int), ("stationary_intervention", stationary)):
            self.l4a_latency[name + "_median_s"] = statistics.median(samples) if samples else None
            self.l4a_latency[name + "_mean_s"] = statistics.mean(samples) if samples else None

    def _observe_latency(self, instructions, data):
        """Update request and frame costs independently of programmed waits."""
        if self.queue:
            return
        if self.c3_v5:
            self._observe_l4a_latency(instructions, data)
            return
        span = _duration(data) if data is not None else 0.
        # A wait before the first read or after the last read is invisible
        # to the timestamp span. Keep it out of the request estimate too.
        reads = [i for i, op in enumerate(instructions) if op[0] == "measure"]
        span += sum(op[1] / 1000 for i, op in enumerate(instructions)
                    if op[0] == "wait" and (not reads or i < reads[0] or i > reads[-1]))
        if self.block in ("L4", "Reserve") and reads:
            # Device timestamps exclude the first exposure and any writes
            # outside the observed span. Keep admission estimates conservative.
            unseen = self.t_frame
            positions = self.positions.copy()
            for i, command in enumerate(instructions):
                if command[0] != "set":
                    continue
                _, name, value = command
                if i < reads[0] or i > reads[-1]:
                    unseen += .005
                    if name in positions:
                        unseen += self.t_motion_per_deg * abs(value - positions[name])
                if name in positions:
                    positions[name] = value
            self.last_request_overhead_s = max(0., self.last_wall - span - unseen)
        # Respond quickly to slower requests; in C3-v4 never erode conservative planning floors.
        if getattr(self.guard, "c3_v4_rev", False):
            raw_overhead = max(0., self.last_wall - span)
            req_floor = self.t_request_floor if self.t_request_floor is not None else self.t_request
            self.t_request = max(req_floor, self.t_request, raw_overhead)
            if data is None or len(data) < 2:
                return
            diffs = np.diff(data.timestamp.to_numpy(dtype=float))
            if "intervention" in data:
                interventions = data.intervention.to_numpy(dtype=float)[1:]
                no_int = diffs[interventions == 0]
                if len(no_int):
                    frame_floor = self.t_frame_floor if self.t_frame_floor is not None else self.t_frame
                    self.t_frame = max(frame_floor, self.t_frame, float(np.median(no_int)))
                pol_moved = np.zeros_like(diffs, dtype=bool)
                if "pol_1" in data and "pol_2" in data:
                    pol_moved = (
                        (np.diff(data.pol_1.to_numpy(dtype=float)) != 0)
                        | (np.diff(data.pol_2.to_numpy(dtype=float)) != 0)
                    )
                stat_int = diffs[(interventions != 0) & ~pol_moved]
                if len(stat_int) and self.t_intervention_frame is not None:
                    int_floor = (
                        self.t_intervention_frame_floor
                        if self.t_intervention_frame_floor is not None else self.t_intervention_frame
                    )
                    self.t_intervention_frame = max(int_floor, self.t_intervention_frame, float(np.median(stat_int)))
                # Detect slower motor travel across measured moving boundaries without double-counting motor start overhead.
                sim_pos = self.positions.copy()
                pending_sets = 0
                pending_motor_sets = 0
                pending_travel_deg = 0.0
                measured_rows = 0
                moving_excess_s = 0.0
                moving_travel_deg = 0.0
                for op, *op_args in instructions:
                    if op == "set":
                        pending_sets += 1
                        name, val = op_args
                        if name in sim_pos:
                            pending_travel_deg += abs(float(val) - float(sim_pos[name]))
                            pending_motor_sets += 1
                            sim_pos[name] = float(val)
                    elif op == "measure":
                        count = op_args[0]
                        if measured_rows > 0 and pending_travel_deg > 0.0 and measured_rows - 1 < len(diffs):
                            dt_obs = float(diffs[measured_rows - 1])
                            base_int = (
                                self.t_intervention_frame
                                if self.t_intervention_frame is not None else self.t_frame
                            )
                            non_motion_s = base_int + 0.005 * pending_sets + 0.05 * pending_motor_sets
                            moving_excess_s += max(0.0, dt_obs - non_motion_s)
                            moving_travel_deg += pending_travel_deg
                        measured_rows += count
                        pending_sets = 0
                        pending_motor_sets = 0
                        pending_travel_deg = 0.0
                if moving_travel_deg > 0.0:
                    obs_motion_per_deg = moving_excess_s / moving_travel_deg
                    mot_floor = (
                        self.t_motion_per_deg_floor
                        if self.t_motion_per_deg_floor is not None else self.t_motion_per_deg
                    )
                    self.t_motion_per_deg = max(mot_floor, self.t_motion_per_deg, obs_motion_per_deg)
            return
        overhead = min(6., max(0., self.last_wall - span))
        self.t_request = max(overhead, .75 * self.t_request + .25 * overhead)
        if data is None or len(data) < 2:
            return
        # Initial SETs precede the first timestamp. Only uninterrupted device
        # intervals identify frame cadence, never gaps with waits or motion.
        if all(op[0] == "measure" for op in instructions[reads[0]:]):
            self.t_frame = float(np.median(np.diff(data.timestamp)))

    def remaining(self):
        seconds = self.adapter.cleanup_ts - self.adapter.clock()
        if self.queue:
            return min(self.guard.available(self.block), seconds - self.queue_delay)
        return seconds

    def check_deadline(self):
        if self.adapter.clock() >= self.adapter.deadline_ts:
            raise BudgetStop("Block deadline reached, stopping for cleanup")

    def can_fit(self, instructions):
        return self.guard.fits(self.remaining(), self._estimate(instructions)[0])

    def acquire(self, label, instructions):
        data, excluded = self._acquire_raw(label, instructions)
        if not self.c3_v5 and data is not None and self.config == "standard" and self.block != "L0":
            _check_operational_rows(self, label, data, excluded)
        if excluded:
            return data.drop(index=excluded).reset_index(drop=True)
        return data

    def _acquire_raw(self, label, instructions):
        """Log intent before dispatch and seal even malformed or partial replies."""
        if self.queue:
            self.last_rgb = None  # The next submission opens a fresh chamber.
            self.commanded_settings = {}
        if not self.c3_v5:  # L4A records the entire pending suffix even on a late opening.
            self.check_deadline()
        instructions, excluded = self._operational_plan(instructions)
        validate(self.config, instructions)
        if getattr(self.guard, "c3_v4_rev", False):
            _assert_c3_v4_b255_only_instructions(label, instructions, self.commanded_settings)
        if self.c3_v5:
            if self.queue or self.block != "L4A" or excluded or not _prereq_ready(self.results, self.block):
                raise CalibrationStop("Invalid C3-v5 dispatch scope")
            _validate_l4a_plan(self.l4a_next, label, instructions)
            estimate, positions = self._admit_l4a("dispatch")
        else:
            estimate, positions = self._estimate(instructions)
        if getattr(self.guard, "c3_v4_rev", False) and estimate >= HTTP_TIMEOUT_S:
            raise BudgetStop(f"Planned submission {label} exceeds 60 s SDK watchdog")
        tail_est = getattr(self, "_pending_l3_tail_estimate_s", 0.0) if getattr(self.guard, "c3_v4_rev", False) else 0.0
        if not self.c3_v5 and not self.guard.fits(self.remaining(), estimate + tail_est):
            raise BudgetStop(f"Insufficient time for {label} plus cleanup")
        batch = (self.adapter.protocol(self.chamber_id, self.config) if self.queue
                 else self.chamber.new_batch())
        for op, *args in instructions:
            if op == "measure":
                batch.measure(args[0], delay=0)
            elif op == "wait":
                batch.wait(args[0])
            else:
                batch.set(*args)
        quote = None
        if self.queue:
            quote = self.adapter.call(batch.cost, verbose=False)
            self.check_deadline()
            if (type(quote) is not int or quote <= 0 or quote > self.adapter.wallet()
                    or not self.guard.fits(self.remaining(), max(quote, estimate))):
                self.custody.log("quote_refused", block=self.block, label=label, quote=quote)
                raise BudgetStop("Queue quote exceeds remaining credits or margin")
        context = dict(block=self.block, label=label, session_id=self.session_id)
        if excluded:
            context["discarded_rows"] = excluded
        wire = tuple(batch.instructions)
        expected = sum(op[1] for op in instructions if op[0] == "measure")

        def submit(operation, *args, **kwargs):
            try:
                return self.adapter.call(operation, *args, **kwargs)
            except (Exception, KeyboardInterrupt) as exc:
                # Stop the request clock before release. Preserve the dispatch
                # diagnosis even if the session's cleanup also fails.
                self._submit_failure = _transport_diagnostic(
                    exc, self.adapter.clock() - start, wire, expected)
                raise

        self.custody.log("dispatch", **context, instructions=batch.instructions,
                         retries=0, quote=quote, estimate_s=estimate, remaining_s=self.remaining())
        if self.c3_v5:
            if batch.instructions != _l4a_wire_instructions(instructions):
                raise CalibrationStop("L4A SDK batch disagrees with admitted commands")
            estimate, positions = self._admit_l4a("after_logging")
        else:
            start = self.adapter.clock()
            if not self.guard.fits(self.remaining(), max(estimate + tail_est, quote or 0)):
                raise BudgetStop("Cleanup margin reached during logging")
        metadata = {}
        self._pending_l3_tail_estimate_s = 0.0
        if isinstance(self.adapter, MockChamberAdapter):
            self.adapter.current_label = label
        if self.queue:
            self.guard.commit(self.block, quote, queue=True)
            self.check_deadline()
            job_id = submit(batch.submit)
            context["experiment_id"] = job_id
            self.custody.log("queued", **context)
            data, metadata = self.adapter.download(job_id)
        elif self.c3_v5:
            start = self._check_l4a_remaining()
            self.l4a_next += 1
            data = submit(batch.submit)
        elif len(instructions) == 1 and instructions[0][0] == "measure":
            data = submit(self.chamber.measure, instructions[0][1], delay=0)
        elif len(instructions) == 1 and instructions[0][0] == "set":
            data = submit(self.chamber.set, *instructions[0][1:])
        else:
            data = submit(batch.submit)
        self.last_wall = self.adapter.clock() - start
        if isinstance(self.adapter, MockChamberAdapter):
            # Custody consumes deadline time outside the measured request.
            self.adapter.now += self.adapter.custody_s
            if self.guard.dc:
                self.adapter.now = min(self.adapter.now, self.adapter.deadline_ts)
        if self.queue:
            self.queue_delay = max(self.queue_delay, self.last_wall - quote)
        if data is None:
            if expected:
                raise CalibrationStop("No measurements returned")
            self._observe_latency(instructions, None)
            if not self.queue:
                self.positions = positions
                for op, *args in instructions:
                    if op == "set":
                        self.commanded_settings[args[0]] = args[1]
            self.block_submissions.append(dict(label=label, rows=0, estimate_s=estimate,
                                               wall_s=self.last_wall, device_span_s=0.))
            self.custody.log("acknowledged", **context, elapsed_s=self.last_wall)
            self.check_deadline()
            return None, []
        if isinstance(data, tuple) and data:
            if self.c3_v5 and len(data) > 1 and isinstance(data[1], dict):
                metadata = {k: data[1][k] for k in ("chamber_id", "chamber_config", "config_version",
                                                    "session_id", "model") if k in data[1]}
            data = data[0]
        if not isinstance(data, pd.DataFrame):
            raise CalibrationStop("Invalid measurement reply")
        name = f"{self.custody.count + 1:04d}_{self.block}.csv"
        self.custody.save(name, data.to_csv(index=False))
        self.custody.count += 1
        self.custody.log("received", **context, raw=name, sha256=self.custody.files[name],
                         rows=len(data), elapsed_s=self.last_wall, metadata=metadata)
        if self.c3_v5:
            out = self.results["L4A"]
            out.setdefault("received_rows", []).append(len(data))
            if (metadata.get("session_id", self.session_id) != self.session_id
                    or metadata.get("model", MODELS["standard"]) != MODELS["standard"]):
                raise CalibrationStop("L4A response metadata mismatch")
            if not 0 < self.last_wall < HTTP_TIMEOUT_S:
                raise BudgetStop("L4A invalid request wall time or watchdog timeout")
        if self.guard.dc:
            _dc_headroom(self, label, data)
        self.check_deadline()
        if (metadata.get("chamber_id", self.chamber_id) != self.chamber_id
                or metadata.get("chamber_config", self.config) != self.config
                or str(metadata.get("config_version", "1.1")) != "1.1"):
            raise CalibrationStop("Queue hardware metadata mismatch")
        if self.c3_v5:
            _check_l4a_readback(self, label, instructions, data, raw_csv=self.custody.root / name)
        required = ([*OPTICAL_CHANNELS, "angle_1", "angle_1_digital", "angle_2_digital",
                     *RGB, "current_ls"]
                    if self.config == "standard" else ["pressure_ambient", "pressure_downwind"])
        required.append("timestamp")
        if (data.empty or len(data) != expected or not data.columns.is_unique or not set(required).issubset(data)
                or not all(pd.api.types.is_numeric_dtype(data[k]) for k in required)
                or not np.isfinite(data[required].to_numpy(dtype=float, na_value=np.nan)).all()
                or not np.all(np.diff(data.timestamp) > 0)):
            raise CalibrationStop("Incomplete or invalid measurement frame")
        if self.config == "standard":
            readings = data[OPTICAL_CHANNELS].to_numpy(dtype=float)
            if (readings < 0).any() or (readings > 65535).any():
                raise CalibrationStop("Optical reading outside [0, 65535] ADC domain")
            if getattr(self.guard, "c3_v4_rev", False):
                _assert_c3_v4_b255_only_dataframe(label, data)
        if self.guard.dc:
            _check_dc_readback(data, self.dc_plan[label]["cells"])
        elif self.config == "standard" and not self.c3_v5:
            # Validate delivered spectrum, detector settings, fixed reference
            # settings and polarizer command readbacks against every planned cell.
            tracked = dict(self.commanded_settings)
            rgb = {c: tracked[c] for c in RGB if c in tracked}
            expected_rgb = []
            expected_cols = defaultdict(list)
            measured_so_far = 0
            for op, *args in instructions:
                if op == "set":
                    tracked[args[0]] = args[1]
                    if args[0] in RGB:
                        rgb[args[0]] = args[1]
                elif op == "measure":
                    count = args[0]
                    if len(rgb) == len(RGB):
                        expected_rgb.extend([tuple(rgb[c] for c in RGB)] * count)
                    for col, val in tracked.items():
                        if col not in RGB and col not in expected_cols and measured_so_far:
                            continue
                        expected_cols[col].extend([val] * count)
                    measured_so_far += count
            if expected_rgb and not np.array_equal(data[list(RGB)].to_numpy(), expected_rgb):
                raise CalibrationStop("RGB readback disagrees with the planned spectrum")
            for col, values in expected_cols.items():
                if col in RGB or len(values) != len(data):
                    continue
                if col not in data or not pd.api.types.is_numeric_dtype(data[col]):
                    raise CalibrationStop(f"Missing or non-numeric command readback column {col}")
                actual = data[col].to_numpy(dtype=float)
                target = np.asarray(values, dtype=float)
                matched = (np.allclose(actual, target, rtol=0., atol=POL_READBACK_ATOL_DEG)
                           if col in POLARIZER_COMMANDS else np.array_equal(actual, target))
                if not matched:
                    raise CalibrationStop(f"Command readback disagrees with planned cell for {col}")
            if not self.queue:
                self.commanded_settings = tracked
        if not self.queue:
            if data.timestamp.iloc[0] <= self.last_device_time:
                raise CalibrationStop("Device time reversed between batches")
            self.last_device_time = float(data.timestamp.iloc[-1])
        self._observe_latency(instructions, data)
        if not self.queue:
            self.positions = positions
        if self.c3_v5:
            record = dict(label=label, rows=len(data), estimate_s=estimate, wall_s=self.last_wall,
                          device_span_s=_duration(data), timestamps=data.timestamp.tolist(), **self.l4a_latency)
        else:
            record = _submission_timing_record(label, data, estimate, self.last_wall, self.config)
        self.block_submissions.append(record)
        return data.reset_index(drop=True), excluded

    def _start_block(self, block, chamber_id, config):
        """Initialize positions, readback and latency estimates for a fresh chamber."""
        self.block_start = self.adapter.clock()
        self.block, self.chamber_id, self.config = block, chamber_id, config
        self.queue_delay = 0.
        self.positions = {"pol_1": 0., "pol_2": 0.}
        self.last_rgb = None
        self.commanded_settings = {}
        self.block_submissions = []
        self.t_request = 1.50
        self.t_intervention_frame = None
        timing = self.results.get("provenance_inherited", self.results.get("L0", {}))
        self.t_frame = .110 if config == "standard" else .100
        if config == "standard" and block != "L0":
            self.t_frame = timing.get("cadence_s", self.t_frame)
        if (getattr(self.guard, "c3_l3_rev", False) or getattr(self.guard, "c3_v4_rev", False)) and config == "standard" and block == "L3":
            l2_cad = timing.get("l2_cadence_diagnostics", {})
            if isinstance(l2_cad.get("no_intervention_median_s"), (int, float)) and l2_cad["no_intervention_median_s"] > 0:
                self.t_frame = float(l2_cad["no_intervention_median_s"])
            if isinstance(l2_cad.get("stationary_intervention_median_s"), (int, float)) and l2_cad["stationary_intervention_median_s"] > 0:
                self.t_intervention_frame = float(l2_cad["stationary_intervention_median_s"])
            l2_req = timing.get("l2_conservative_request_overhead_s")
            if isinstance(l2_req, (int, float)) and l2_req > 0:
                self.t_request = max(self.t_request, float(l2_req))
        if self.guard.dc:
            self.t_frame = max(.120, timing.get("cadence_s", 0.))
        measured = timing.get("motion_s_per_deg")
        self.t_motion_per_deg = measured if measured and measured > 0 else .015
        if getattr(self.guard, "c3_v4_rev", False) and config == "standard" and block == "L3":
            self.t_request_floor = float(self.t_request)
            self.t_frame_floor = float(self.t_frame)
            self.t_intervention_frame_floor = (
                float(self.t_intervention_frame) if self.t_intervention_frame is not None else None
            )
            self.t_motion_per_deg_floor = float(self.t_motion_per_deg)
        if self.c3_v5:
            if block != "L4A" or config != "standard":
                raise CalibrationStop("C3-v5 timing is limited to L4A")
            self.t_request = self.t_request_floor = C3_V5_REQUEST_S
            self.t_frame = self.t_frame_floor = C3_V5_FRAME_S
            self.t_intervention_frame = self.t_intervention_frame_floor = C3_V5_INTERVENTION_S
            self.t_motion_per_deg = self.t_motion_per_deg_floor = C3_V5_MOTION_S_PER_DEG
            self.l4a_next = 0
            self.l4a_plans = _build_l4a_plans(self.results["operating_contract"])
            self.results["L4A"]["planning_floors"] = dict(
                request_s=self.t_request, frame_s=self.t_frame, intervention_frame_s=self.t_intervention_frame,
                motion_s_per_degree=self.t_motion_per_deg, cleanup_s=self.guard.cleanup_margin,
                pre_opening_s=C3_V5_PRE_OPENING_S, boot_s=C3_V5_BOOT_S)
        self.last_device_time = -math.inf
        self.session_id = None

    def execute(self, block, chamber_id, config, action):
        """One fresh reservation. The SDK stops the chamber before wallet inspection."""
        if self.c3_v5 or block == "L4A" or action is optical_l4a:
            if (not self.c3_v5 or block != "L4A" or self.queue or config != "standard"
                    or chamber_id != "lt-aeon-dlpv" or action is not optical_l4a
                    or not _prereq_ready(self.results, block) or self.results.get("blocks")):
                raise ValueError("C3-v5 requires a single interactive standard L4A action")
        if self.guard.dc and (block != "L0" or self.queue or action is not optical_dc):
            raise ValueError(f"{self.guard.calibration_revision} permits only the interactive L0 screen")
        if self.guard.c3_rev and (block != "L1" or self.queue or config != "standard" or action is not optical_grid):
            raise ValueError(f"{self.guard.calibration_revision} permits only interactive standard L1 calibration")
        if self.guard.c3_l2_rev and (
                block != "L2" or self.queue or config != "standard"
                or action is not optical_reference or not self.branch_aware):
            raise ValueError(f"{self.guard.calibration_revision} permits only interactive standard branch-aware L2 calibration")
        if getattr(self.guard, "c3_l3_rev", False) and (
                block != "L3" or self.queue or config != "standard"
                or action is not optical_diagnostics or not self.branch_aware):
            raise ValueError(f"{self.guard.calibration_revision} permits only interactive standard branch-aware L3 diagnostics")
        if getattr(self.guard, "c3_v4_rev", False) and (
                block != "L3" or self.queue or config != "standard"
                or action is not optical_diagnostics or not self.branch_aware):
            raise ValueError(f"{self.guard.calibration_revision} permits only interactive standard B255-only branch-aware L3 diagnostics")
        if block in ("L1", "L2", "L3", "L4") and not _prereq_ready(self.results, block):
            raise CalibrationStop(f"Qualified {REQUIRES[block]} required before {block}")
        start = self.adapter.clock()
        if self.c3_v5:
            start = getattr(self, "preflight_start", start)
        self._start_block(block, chamber_id, config)
        record = self.results["blocks"].setdefault(block, {"attempts": []})
        attempt = {"action": action.__name__, "chamber_id": chamber_id, "status": "interrupted"}
        self._submit_failure = None
        transport_start = start
        record["attempts"].append(attempt)
        self.custody.log("attempt", block=block, **attempt)
        before = None
        previous = self.guard.committed
        cap = self.guard.available(block)
        self.adapter.cleanup_ts = start + cap
        self.adapter.deadline_ts = self.adapter.cleanup_ts - self.guard.cleanup_margin
        try:
            if cap <= self.guard.cleanup_margin:
                raise BudgetStop("No remaining block or pilot budget for acquisition and cleanup")
            if self.c3_v5:
                self._admit_l4a("preflight")
            duration = cap
            if not self.c3_v5:
                self.check_deadline()
                before = self.adapter.wallet()
                self.guard.check_wallet(before, duration)
            self.check_deadline()
            try:
                info = self.adapter.inspect(chamber_id, config, self.queue)
            except (Exception, KeyboardInterrupt) as exc:
                if self.c3_v5:
                    attempt["inspection_error"] = _transport_error_class(exc)
                    self.custody.log("inspection_failed", block=block, chamber_id=chamber_id,
                                     config=config, reason=attempt["inspection_error"])
                raise
            self.custody.log("inspection", block=block, **info)
            self.check_deadline()
            if self.queue:
                action(self)
                self.check_deadline()
            else:
                if duration < 60:
                    raise BudgetStop("Fewer than 60 reservable seconds")
                if self.c3_v5:
                    expected = dict(chamber_id=chamber_id, config=config, config_version="1.1",
                                    model=MODELS[config], mode="interactive", chamber_state="ready", idle=True)
                    if any(info.get(key) != value for key, value in expected.items()):
                        raise CalibrationStop("L4A requires a ready, idle standard v1.1 chamber")
                    before = self.adapter.wallet()
                    self.guard.check_wallet(before, duration)
                    self.guard._check_l4a_siblings()
                    _verify_c3_v5_history(self.guard)
                    if not _prereq_ready(self.results, block):
                        raise CalibrationStop("L4A inherited scope changed during preflight")
                    self._admit_l4a("commit")
                    self.guard._l4a_admitted = True
                self.guard.commit(block, duration)
                attempt["opening_duration_s"] = duration
                if not self.c3_v5:
                    opening = self.adapter.clock()
                    attempt["pre_opening_s"] = opening - start
                self.custody.log("opening", block=block, duration=duration, **info)
                if self.c3_v5:
                    _verify_c3_v5_history(self.guard, after_reservation=True)
                    try:
                        self._admit_l4a("opening")
                        _check_l4a_checkpoints(self.guard._l4a_checkpoints)
                        opening = self._check_l4a_remaining()
                    except BudgetStop:
                        attempt["opening_refused"] = True
                        raise
                    attempt["pre_opening_s"] = opening - start
                else:
                    self.check_deadline()
                self.opening_duration = duration
                transport_start = opening
                with self.adapter.session(chamber_id, config, duration) as chamber:
                    self.opening_duration = 0
                    attempt["session_boot_s"] = self.adapter.clock() - opening
                    if (self.c3_v5 or block == "L0" or (self.guard.c3_rev and block == "L1")
                            or (self.guard.c3_l2_rev and block == "L2")
                            or ((getattr(self.guard, "c3_l3_rev", False) or getattr(self.guard, "c3_v4_rev", False)) and block == "L3")
                            or (config == "standard" and "session_boot_s" not in self.results)):
                        self.results["session_boot_s"] = attempt["session_boot_s"]
                    self.chamber = chamber
                    self.session_id = chamber.session_id
                    attempt["session_id"] = self.session_id
                    actual = {k: getattr(chamber, k) for k in
                              ("chamber_id", "session_id", "config", "config_version",
                               "model", "codebase_version")}
                    self.custody.log("session", block=block, session_boot_s=attempt["session_boot_s"], **actual)
                    if (chamber.config != config or chamber.chamber_id != chamber_id
                            or str(chamber.config_version) != "1.1" or chamber.model != MODELS[config]):
                        raise CalibrationStop("Session metadata mismatch")
                    if self.c3_v5 and (not self.session_id or self.session_id in self.results["parent_session_ids"]):
                        raise CalibrationStop("Missing or reused L4A session")
                    if not self.guard.dc and not self.c3_v5:  # DC and L4A record admission first.
                        self.check_deadline()
                    try:
                        action(self)
                        self.check_deadline()
                    finally:
                        if self.c3_v5:
                            attempt["release_started_s"] = self.adapter.clock() - start
            attempt["status"] = "complete"
        except (BudgetStop, CalibrationStop) as exc:
            if "inspection_error" in attempt:
                raise
            if self._submit_failure:
                attempt["transport_diagnostic"] = self._submit_failure
                reason = ("Block deadline reached during SDK request" if isinstance(exc, BudgetStop)
                          else "Calibration stopped during SDK request")
            else:
                reason = str(exc)  # Local admission or calibration check.
            attempt.update(status="partial", reason=reason)
            if block == "L0" and isinstance(exc, BudgetStop) and "L0" in self.results:
                self.results["L0"]["optional_probes"].setdefault("blue_192", {"status": "skipped_time_budget"})
        except (Exception, KeyboardInterrupt) as exc:
            # The existing closed event and sealed attempt carry this private
            # record. Keep the event order, release and reconciliation unchanged.
            attempt["transport_diagnostic"] = self._submit_failure or _transport_diagnostic(
                exc, self.adapter.clock() - transport_start)
            raise
        finally:
            self.chamber = None
            attempt["reserved"] = self.guard.committed - previous
            # The session is closed. Reconcile within the remaining cleanup
            # window and retain the gross debit if no response is available.
            self.adapter.deadline_ts = self.adapter.cleanup_ts
            try:
                delta = before - self.adapter.wallet() if before is not None else 0
            except BaseException as exc:
                if not self.c3_v5 and not isinstance(exc, Exception):
                    raise
                if self.c3_v5:
                    self.results["L4A"]["release_wallet_unavailable"] = True
                attempt.update(status="interrupted", reason="Wallet reconciliation failed")
                raise
            finally:
                attempt["elapsed_s"] = self.adapter.clock() - start
                if self.c3_v5 and "release_started_s" in attempt:
                    attempt["cleanup_s"] = attempt["elapsed_s"] - attempt["release_started_s"]
                attempt["submissions"] = list(self.block_submissions)
                if cap and self.adapter.clock() > self.adapter.cleanup_ts:
                    attempt.update(status="partial", reason="Block cap exceeded during acquisition or cleanup")
                self.adapter.deadline_ts = self.adapter.cleanup_ts = math.inf
                record.update(status=attempt["status"], reserved=attempt["reserved"])
                if block == "L1" and "L1" in self.results:
                    _finalize_l1_timing_provenance(self, attempt)
                if block == "L2" and "L2" in self.results:
                    _finalize_l2_timing_provenance(self, attempt)
                if block == "L3" and "L3" in self.results:
                    _finalize_l3_timing_provenance(self, attempt)
                if self.guard.dc:
                    dc = self.results["L0_DC"]
                    dc["acquisition_status"] = attempt["status"]
                    if "reason" in attempt:
                        dc["reason"] = attempt["reason"]
                elif block == "L0":
                    l0 = self.results.setdefault("L0", _empty_range())
                    l0["acquisition_status"] = attempt["status"]
                    if attempt["status"] != "complete":
                        l0["qualification_failures"].append("acquisition_incomplete")
                        l0.update(qualified=False, selected_spectrum=None, levels=[],
                                  spectrum_selection_status="incomplete")
                self.custody.log("closed", block=block, **attempt)
            attempt["wallet_delta"] = delta
            self.custody.log("wallet", block=block, delta=delta)
            if not 0 <= delta <= attempt["reserved"]:
                raise RuntimeError("Unreconciled wallet change")
            self.guard.wallet_delta += delta
            self.guard.persist()

# Optical calibration

def _mode(mode):
    return sets(diode_vis_3=mode[0], t_vis_3=mode[1])


def _rgb_transition(prev_rgb, next_rgb):
    """Clear outgoing light before raising any emitter, including across batches."""
    if prev_rgb is None:
        channels = sorted(zip(RGB, next_rgb, strict=True), key=lambda pair: pair[1] != 0)
        return [("set", name, value) for name, value in channels]
    changes = [(name, old, new) for name, old, new in zip(RGB, prev_rgb, next_rgb, strict=True)
               if old != new]
    return [("set", name, new) for name, old, new in sorted(changes, key=lambda c: c[2] > c[1])]


def _dc_plan():
    """Freeze the exact instructions and half-open frame windows before preflight."""
    plan = {}
    previous = mode = None
    for label in DC_PLAN:
        commands = sets(**LIGHT_BASE, pol_1=0., pol_2=0.) if previous is None else []
        cells = list(dc_cells(label))
        for cell in cells:
            rgb, detector = cell["rgb"], cell["mode"]
            commands.extend(_rgb_transition(previous, rgb))
            if detector != mode:
                commands.extend(_mode(detector))
            commands.append(measure(cell["count"]))
            previous, mode = rgb, detector
        plan[label] = dict(cells=cells, frames=cells[-1]["settled_stop"], instructions=commands)
    return plan


def _check_dc_readback(data, cells):
    for cell in cells:
        expected = dict(LIGHT_BASE, pol_1=0., pol_2=0., diode_vis_3=cell["mode"][0],
                        t_vis_3=cell["mode"][1], **dict(zip(RGB, cell["rgb"], strict=True)))
        rows = data.iloc[cell["offset"]:cell["settled_stop"]]
        if not all(k in rows and rows[k].eq(v).fillna(False).all() for k, v in expected.items()):
            raise CalibrationStop(f"DC settings readback mismatch at {cell['recipe']}")


def _dc_headroom(r, label, data):
    """Log every returned rail hit, even on warm-up, dark or truncated frames."""
    dc = r.results["L0_DC"]
    channels = [c for c in OPTICAL_CHANNELS if c in data and pd.api.types.is_numeric_dtype(data[c])]
    values = data[channels].to_numpy(dtype=float, na_value=np.nan)
    plan = [cell for cell in r.dc_plan[label]["cells"] for _ in range(cell["count"])]
    for i, j in np.argwhere(np.isfinite(values) & (values >= HEADROOM)):
        cell = plan[i] if i < len(plan) else {}
        dc["headroom_violations"].append(dict(
            submission=label, recipe=cell.get("recipe"), mode=cell.get("mode"), row=int(i),
            channel=channels[j], value=float(values[i, j])))
    if dc["headroom_violations"]:
        dc["headroom_clipped"] = True
        r.custody.log("headroom_clipped", violations=dc["headroom_violations"])


def optical_dc(r: Pilot):
    """Check the entire plan on opening and readmit B against the actual cost of A."""
    a, b = r.dc_plan
    dc = r.results["L0_DC"]
    est_a, est_b = (r._estimate(batch["instructions"])[0] for batch in r.dc_plan.values())
    remaining = r.remaining()
    admission = dict(remaining_s=remaining, est_a=est_a, est_b=est_b, est_total=est_a + est_b,
                     fits_both=r.guard.fits(remaining, est_a + est_b), fits_a=r.guard.fits(remaining, est_a))
    dc["complete_plan_admission"] = r.results["complete_plan_admission"] = admission
    r.custody.log("complete_plan_admission", **admission)
    if not admission["fits_a"]:
        raise BudgetStop(f"Insufficient time for {a} plus cleanup")
    r.dc_frames[a] = r.acquire(a, r.dc_plan[a]["instructions"])
    if dc["headroom_clipped"]:
        raise CalibrationStop(f"Headroom reached in {a}, withholding {b}")
    est_b = r._estimate(r.dc_plan[b]["instructions"])[0]
    remaining = r.remaining()
    check = dict(remaining_s=remaining, est_b=est_b, fits_b=r.guard.fits(remaining, est_b))
    dc["submission_b_admission"] = check
    r.custody.log("submission_b_admission", **check)
    if not check["fits_b"]:
        raise BudgetStop(f"Insufficient time for {b} plus cleanup")
    r.dc_frames[b] = r.acquire(b, r.dc_plan[b]["instructions"])


def _spectrum(level, spectrum="red"):
    """Clear unused channels before raising the selected single-color emitter."""
    if spectrum not in (*RGB, "white", "dark"):
        raise ValueError(f"Unsupported illumination spectrum {spectrum}")
    channels = sorted(RGB, key=lambda channel: channel == spectrum)
    return {channel: level if spectrum in (channel, "white") else 0 for channel in channels}


def _recipe_rgb(spec, spectrum=None):
    """Resolve an illumination ID without reducing different colors to one duty."""
    if not isinstance(spec, bool) and isinstance(spec, (int, np.integer)) and int(spec) == 0:
        return (0, 0, 0)
    if isinstance(spec, str):
        if spec in DC_RECIPES:
            return DC_RECIPES[spec]
        spectrum, _, level = spec.partition(":")
        if not level.isdecimal() or spectrum not in (*RGB, "white"):
            raise ValueError(f"Invalid RGB recipe {spec}")
        spec = int(level)
    if isinstance(spec, bool) or not isinstance(spec, (int, np.integer)) or not 0 <= spec <= 255:
        raise ValueError("Expected an integer brightness in [0, 255]")
    if int(spec) == 0:
        return (0, 0, 0)
    values = _spectrum(int(spec), spectrum or "red")
    return tuple(values[channel] for channel in RGB)


def _optical(level, p=0, theta=0, mode=NOMINAL, spectrum="red"):
    return sets(**LIGHT_BASE, **_spectrum(level, spectrum), pol_1=p, pol_2=theta) + _mode(mode)


def _clipped(data):
    return bool((data[OPTICAL_CHANNELS] >= HEADROOM).any().any())


def _duration(data):
    return float(data.timestamp.iloc[-1] - data.timestamp.iloc[0])


def _empty_range():
    return dict(clock_valid=False, qualified=False, levels=[], selected_spectrum=None,
                spectrum_selection_status="incomplete", qualification_failures=[],
                spectra={}, optional_probes={})


def _settling(rows, dark):
    """Summarize one planned cell without filtering or mutating the raw reply."""
    diagnostics = {}
    for name in OPTICAL_CHANNELS:
        samples = rows[name].to_numpy(dtype=float)
        settled = samples[1:]
        mean, tail = float(settled.mean()), float(settled[1:].mean())
        net = mean - dark[name]
        sd = float(settled.std(ddof=1))
        cv = sd / mean if mean > 0 else None
        diagnostics[name] = dict(
            settled_mean=mean, dark_corrected=net, sd=sd, cv=cv,
            dark_corrected_cv=sd / net if net > 0 else None,
            sem_over_mean=cv / math.sqrt(len(settled)) if cv is not None else None,
            row0_deficit_frac=float((mean - samples[0]) / max(mean, 1e-9)),
            row1_vs_tail_frac=float((samples[1] - tail) / max(tail, 1e-9)),
            raw_max=float(samples.max()))
    return diagnostics


def _headroom_stop(sweep, rows, level, label):
    """A new violation also invalidates previously safe settings at or above it."""
    if not _clipped(rows):
        return False
    sweep.update(headroom_stop=level, headroom_label=label,
                 headroom_channels=[c for c in OPTICAL_CHANNELS if rows[c].max() >= HEADROOM],
                 safe_levels=[u for u in sweep["safe_levels"] if u < level])
    return True


def _sweep(r, spectrum, dark):
    result = r.results["L0"]["spectra"][spectrum] = dict(
        ascending={}, repeats={}, safe_levels=[], headroom_stop=None)
    if spectrum == "red":
        batches = {"low": (64, 96, 128), "high": (160, 192)}
    else:
        batches = {"low": (64, 96), **{str(u): (u,) for u in OPERATING_LEVELS}}
    for label, levels in batches.items():
        plan = []
        for level in levels:
            plan += _optical(level, spectrum=spectrum) + [measure(6)]
        batch = r.acquire(f"{spectrum}_{label}", plan)
        # The entire reply is sealed. Only cells before the first clip can
        # authorize further measurements, even within a packed reply.
        for i, level in enumerate(levels):
            rows = batch.iloc[6*i:6*i+6]
            result["ascending"][level] = _settling(rows, dark)
            if _headroom_stop(result, rows, level, "ascending"):
                break
            result["safe_levels"].append(level)
        if result["headroom_stop"] is not None:
            break
    if 160 in result["safe_levels"]:
        for label in ("descending", "sham"):
            # Separate submissions preserve the identical-setting write boundary.
            rows = r.acquire(f"{spectrum}_160_{label}", _optical(160, spectrum=spectrum) + [measure(6)])
            result["repeats"][label] = _settling(rows, dark)
            if _headroom_stop(result, rows, 160, label):
                break
    return result


def _validate_clock(r, red):
    level = 160 if red["headroom_stop"] is None else 0
    plan = _optical(level, spectrum="red")
    for ms in (0, 100, 500):
        plan += ([measure()] + ([wait(ms)] if ms else []) + [measure()]) * 3
    frames = r.acquire("clock", plan)
    _headroom_stop(red, frames, level, "clock")
    pairs = frames.timestamp.to_numpy().reshape(3, 3, 2)
    deltas = pairs[:, :, 1] - pairs[:, :, 0]
    cadence = float(np.median(deltas[0]))
    waits = {ms: row.tolist() for ms, row in zip((0, 100, 500), deltas, strict=True)}
    valid = all(abs(dt - cadence - ms / 1000) <= .035
                for ms in (100, 500) for dt in waits[ms])
    r.results["L0"].update(clock_valid=valid, clock_level=level, waits_s=waits, cadence_s=cadence)


def _harmonic_fit(angles, response):
    phase = 2 * np.deg2rad(angles)
    design = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
    coeffs, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    c, a, b = map(float, coeffs)
    amplitude = math.hypot(a, b)
    peak, trough = c + amplitude, c - amplitude
    return dict(c=c, a=a, b=b, amplitude=amplitude, rank=int(rank),
                theta_0_deg=.5 * math.degrees(math.atan2(b, a)),
                k_hat=trough / peak if peak > 0 and rank == 3 else None,
                contrast_ratio=peak / trough if trough >= MALUS_ZERO else None)


def _constrained_malus_fit(angles, response):
    """Fit equal-weight cell means, parameterizing the peak as floor plus span."""
    x, y = np.asarray(angles, dtype=float), np.asarray(response, dtype=float)
    harmonic = _harmonic_fit(x, y)
    low = max(0., min(float(y.min()), harmonic["c"] - harmonic["amplitude"]))
    span = max(0., float(y.max()) - low)

    def residual(params):
        floor, amplitude, phase = params
        return floor + amplitude * np.cos(np.deg2rad(x - phase))**2 - y

    fit = least_squares(residual, [low, span, harmonic["theta_0_deg"]],
                        bounds=([0., 0., -90.], [np.inf, np.inf, 90.]))
    if not fit.success:
        raise CalibrationStop("Constrained Malus fit did not converge")
    trough, span, phase = map(float, fit.x)
    # A zero optimum can lie just inside the solver bounds even with a few
    # positive samples. Only a vanishing peak invalidates the whole fit.
    if y.max() <= 0 or trough + span < MALUS_ZERO:
        trough = span = 0.
    peak = trough + span
    boundary = trough < MALUS_ZERO
    return dict(peak=peak, trough=trough, floor_boundary=boundary,
                k_hat=trough / peak if peak > 0 else None, theta_0_deg=phase,
                rms_over_peak=float(np.sqrt(np.mean(fit.fun**2))) / peak if peak > 0 else None,
                contrast_ratio=None if boundary else peak / trough)


def _valid_vis_modulation(sweep, aligned, *, basis="encoder"):
    """Require identifiable polarizer motion and a resolved VIS response at this level."""
    fit = sweep[f"constrained_{basis}_fit"]["vis_3"]
    peak, trough = fit["peak"], fit["trough"]
    k, rms = fit["k_hat"], fit["rms_over_peak"]
    return (sweep[f"{basis}_fit"]["vis_3"]["rank"] == 3
            and all(v is not None and math.isfinite(v)
                    for v in (peak, trough, fit["theta_0_deg"], k, rms, aligned))
            and peak > 0 and trough >= 0 and peak - trough >= max(10., .5 * aligned)
            and 0 <= k < .10 and 0 <= rms <= .25)


def _direct_malus(points):
    """Compare signed relative responses using each channel's own aligned mean."""
    out, normalized = {}, {}
    for channel in ("vis_3", "ir_3"):
        means = {angle: statistics.mean(p[channel]["dark_corrected"] for p in points
                                        if p["commanded_deg"] == angle)
                 for angle in (0, 45, -45, 90)}
        aligned, crossed = means[0], means[90]
        out[channel] = dict(aligned=aligned, crossed=crossed,
                            direct_k=crossed / aligned if aligned > 0 else None,
                            direct_contrast_ratio=aligned / crossed if aligned > 0 and crossed > 0 else None)
        if aligned > 0:
            normalized[channel] = {angle: value / aligned for angle, value in means.items()}
    out["vis_minus_ir_pp"] = {
        str(a): 100 * (normalized["vis_3"][a] - normalized["ir_3"][a]) if len(normalized) == 2 else None
        for a in (45, -45, 90)}
    return out


def _malus_screen(r, spectrum, sweep, dark):
    if not sweep["safe_levels"]:
        sweep["malus"] = {"status": "no_safe_level"}
        return
    level = max(sweep["safe_levels"])
    plan = _optical(level, spectrum=spectrum) + [measure(6)]
    for angle in MALUS_ANGLES[1:]:
        plan += sets(pol_2=angle) + [measure(6)]
    rows = r.acquire(f"{spectrum}_malus", plan)
    points, measured = [], []
    for i, angle in enumerate(MALUS_ANGLES):
        cell = rows.iloc[6*i:6*i+6]
        tail = cell.iloc[1:]
        relative = float((tail.angle_2_digital - tail.angle_1_digital).mean())
        measured.append(relative)
        points.append(dict(commanded_deg=angle, encoder_deg=relative, **_settling(cell, dark)))
    encoder, commanded, constrained_encoder, constrained_commanded = {}, {}, {}, {}
    for channel in ("vis_3", "ir_3"):
        y = [p[channel]["dark_corrected"] for p in points]
        encoder[channel] = _harmonic_fit(measured, y)
        commanded[channel] = _harmonic_fit(MALUS_ANGLES, y)
        constrained_encoder[channel] = _constrained_malus_fit(measured, y)
        constrained_commanded[channel] = _constrained_malus_fit(MALUS_ANGLES, y)
    vis, ir = (encoder[c]["k_hat"] for c in ("vis_3", "ir_3"))
    sweep["malus"] = dict(
        status="complete", level=level, points=points, clipped=_headroom_stop(sweep, rows, level, "malus"),
        sign_convention="angle_2_digital - angle_1_digital (degrees)",
        encoder_fit=encoder, commanded_fit=commanded,
        constrained_encoder_fit=constrained_encoder, constrained_commanded_fit=constrained_commanded,
        direct_malus=_direct_malus(points),
        chromatic_k_diff=vis - ir if None not in (vis, ir) else None)


def _motor_and_dark_close(r, red):
    level = 160 if red["headroom_stop"] is None else 0
    plan = _optical(level, spectrum="red")
    for angle in (0, 45):
        trip = [measure()] + sets(pol_1=angle) + [measure()] + sets(pol_1=0) + [measure()]
        plan += trip * 3
    plan += _optical(0) + [measure(6)]
    batch = r.acquire("motor_and_dark_close", plan)
    motion = {}
    for angle, rows in ((0, batch.iloc[0:9]), (45, batch.iloc[9:18])):
        _headroom_stop(red, rows, level, f"motion_{angle}")
        times = rows.timestamp.to_numpy().reshape(3, 3)
        motion[angle] = (times[:, 2] - times[:, 0]).tolist()
    overhead = statistics.median(motion[45]) - statistics.median(motion[0])
    r.results["L0"].update(round_trip_s=motion, motion_overhead_s=overhead,
                           motion_s_per_deg=overhead / 90)
    return batch.iloc[18:24]


def _blue_probe(r, dark):
    """Require 12 s before cleanup at probe admission, plus a separate fit check."""
    probes = r.results["L0"]["optional_probes"]
    plan = (_optical(192, spectrum="blue") + [measure(6)]
            + sets(pol_2=90) + [measure(6)] + sets(pol_2=0) + [measure(2)])
    if r.remaining() - r.guard.cleanup_margin < 12 or not r.can_fit(plan):
        probes["blue_192"] = {"status": "skipped_time_budget"}
        return
    rows = r.acquire("blue_192_screen", plan)
    aligned, crossed = _settling(rows.iloc[:6], dark), _settling(rows.iloc[6:12], dark)
    contrast = {c: aligned[c]["dark_corrected"] / crossed[c]["dark_corrected"]
                if crossed[c]["dark_corrected"] > 0 else None
                for c in ("vis_3", "ir_3")}
    probes["blue_192"] = dict(status="complete", aligned=aligned, crossed=crossed,
                              contrast_ratio=contrast, clipped=_clipped(rows))


def _affine_fit(cells, channel):
    # This fixed grid is independent of the observed SNR and goodness of fit.
    y = np.array([cells[u][channel]["dark_corrected"] for u in FIT_LEVELS])
    fit = stats.linregress(FIT_LEVELS, y)
    residual = y - (fit.intercept + fit.slope * np.array(FIT_LEVELS))
    fractional = np.abs(residual) / np.maximum(np.abs(y), 1e-9)
    return dict(levels=list(FIT_LEVELS), intercept=float(fit.intercept), slope=float(fit.slope),
                r2=float(fit.rvalue ** 2) if np.ptp(y) else 0.,
                residuals=residual.tolist(), max_fractional_residual=float(fractional.max()))


def _qualify_spectrum(sweep, max_dark, sd_dark):
    cells = sweep["ascending"]
    checks = {"headroom": sweep["headroom_stop"] is None and all(
        u in cells and all(cells[u][c]["raw_max"] < HEADROOM for c in OPTICAL_CHANNELS)
        for u in OPERATING_LEVELS)}
    if all(u in cells for u in FIT_LEVELS):
        fit = sweep["affine"] = {c: _affine_fit(cells, c) for c in ("vis_3", "ir_3")}
        vis = fit["vis_3"]
        checks.update(positive_slope=vis["slope"] > 0, r2=vis["r2"] >= .995,
                      fractional_residual=vis["max_fractional_residual"] <= .05)
    else:
        checks["complete_fit_grid"] = False
    if all(u in cells for u in OPERATING_LEVELS):
        low = cells[128]["vis_3"]
        checks.update(minimum_signal=low["dark_corrected"] >= MIN_VIS_SIGNAL,
                      dark_floor=low["settled_mean"] > max_dark + 3 * sd_dark)
        for channel in ("vis_3", "ir_3"):
            values = [cells[u][channel]["dark_corrected"] for u in OPERATING_LEVELS]
            checks[f"monotone_{channel}"] = bool(np.all(np.diff(values) > 0))
        for level in OPERATING_LEVELS:
            cv = cells[level]["vis_3"]["cv"]
            checks[f"cv_{level}"] = cv is not None and cv <= .03
    else:
        checks["complete_operating_grid"] = False
    for label in ("descending", "sham"):
        repeat = sweep["repeats"].get(label)
        if repeat is None:
            checks[label] = False
            continue
        anchor = cells[160]["vis_3"]["dark_corrected"]
        delta = repeat["vis_3"]["dark_corrected"] - anchor
        frac = delta / max(anchor, 1e-9)
        repeat.update(delta_counts=delta, delta_frac=frac)
        checks[label] = abs(frac) <= .03
    malus = sweep["malus"]
    if malus["status"] == "complete":
        aligned = malus["direct_malus"]["vis_3"]["aligned"]
        crossed = malus["points"][MALUS_ANGLES.index(90)]["vis_3"]
        checks.update(malus_headroom=not malus["clipped"],
                      crossed_signal=crossed["settled_mean"] >= 0
                      and crossed["dark_corrected"] >= -max(3 * sd_dark, 5.),
                      modulation=aligned >= MIN_VIS_SIGNAL and aligned > max_dark + 3 * sd_dark
                      and _valid_vis_modulation(malus, aligned))
    else:
        checks["malus"] = False
    sweep.update(checks=checks, qualified=all(checks.values()),
                 qualification_failures=[key for key, ok in checks.items() if not ok])


def _select_spectrum(out):
    spectra = out["spectra"]
    for sweep in spectra.values():
        _qualify_spectrum(sweep, out["max_dark"], out["sd_dark"])
    # Break ties by the frozen spectrum preference, including when both fail.
    ranking = sorted(("white", "red"), key=lambda name: not spectra[name]["qualified"])
    out["ranking"] = ranking
    best = spectra[ranking[0]]
    failures = out["qualification_failures"]
    if not out["clock_valid"]:
        failures.append("clock_valid")
    if not best["qualified"]:
        failures.extend(f"{name}.{key}" for name in ranking
                        for key in spectra[name]["qualification_failures"])
    if failures:
        out["spectrum_selection_status"] = "unqualified"
        return
    lookup = {u: best["ascending"][u]["vis_3"]["dark_corrected"] for u in OPERATING_LEVELS}
    out.update(qualified=True, selected_spectrum=ranking[0], spectrum_selection_status="provisional",
               levels=list(OPERATING_LEVELS), mid_anchor=160, I_ref=lookup)


def optical_range(r: Pilot):
    out = r.results["L0"] = _empty_range()
    opening = r.acquire("dark_open", _optical(0) + [measure(10)])
    dark = opening[OPTICAL_CHANNELS].mean().to_dict()
    out.update(dark=dark, max_dark=float(opening.vis_3.max()), sd_dark=float(opening.vis_3.std()))
    if _clipped(opening):
        out["qualification_failures"].append("dark_open_headroom")
        out["optional_probes"]["blue_192"] = {"status": "skipped_headroom"}
        raise CalibrationStop("dark_open_headroom")
    red = _sweep(r, "red", dark)
    _validate_clock(r, red)
    white = _sweep(r, "white", dark)
    _malus_screen(r, "red", red, dark)
    _malus_screen(r, "white", white, dark)
    closing = _motor_and_dark_close(r, red)
    out["dark_close"] = _settling(closing, dark)
    if _clipped(closing):
        out["qualification_failures"].append("dark_close_headroom")
        out["optional_probes"]["blue_192"] = {"status": "skipped_headroom"}
    else:
        _blue_probe(r, dark)
    _select_spectrum(out)


def _key(mode):
    return f"{mode[0]}/{mode[1]}"


def _motor_angle(angle):
    return round(angle / STEP_DEG) * STEP_DEG


def _classify_optical_transition(prev_rgb, prev_mode, prev_pol, next_rgb, next_mode, next_pol, *,
                                 approach_moved=False):
    detector_changed = tuple(next_mode) != tuple(prev_mode)
    rgb_changed = tuple(next_rgb) != tuple(prev_rgb)
    mechanical_changed = bool(
        approach_moved or any(not math.isclose(a, b, abs_tol=1e-9) for a, b in zip(next_pol, prev_pol))
    )
    if detector_changed and rgb_changed:
        optical_transition = "combined"
    elif detector_changed:
        optical_transition = "detector_only"
    elif rgb_changed:
        optical_transition = "rgb_only"
    else:
        optical_transition = "sham"
    transition_type = (
        optical_transition if (detector_changed or rgb_changed or not mechanical_changed) else "mechanical_only"
    )
    return dict(transition_type=transition_type, optical_transition=optical_transition,
                detector_changed=detector_changed, rgb_changed=rgb_changed,
                mechanical_changed=mechanical_changed)


def _four_frame_frac(delta_counts: float, tail_net: float) -> float | None:
    if not math.isfinite(tail_net) or tail_net <= 1e-9:
        return None
    return float(delta_counts / tail_net)


def _is_valid_settling_frac_entry(entry: dict) -> bool:
    tail_net = entry.get("settled_tail_2_3_net")
    r0 = entry.get("row0_vs_tail_2_3_frac")
    r1 = entry.get("row1_vs_tail_2_3_frac")
    return (
        isinstance(tail_net, (int, float))
        and math.isfinite(tail_net)
        and tail_net > 1e-9
        and isinstance(r0, (int, float))
        and isinstance(r1, (int, float))
        and math.isfinite(r0)
        and math.isfinite(r1)
    )


def _summarize_four_frame_settling(entries, *, legacy_schema: bool = False):
    valid = [e for e in entries if "settled_tail_2_3_net" in e]
    if not valid:
        return {}

    def _agg(subset):
        frac_valid = [e for e in subset if _is_valid_settling_frac_entry(e)]
        excluded_count = len(subset) - len(frac_valid)
        if frac_valid:
            mean_r0 = statistics.mean(e["row0_vs_tail_2_3_frac"] for e in frac_valid)
            mean_r1 = statistics.mean(e["row1_vs_tail_2_3_frac"] for e in frac_valid)
            max_r0 = max(abs(e["row0_vs_tail_2_3_frac"]) for e in frac_valid)
            max_r1 = max(abs(e["row1_vs_tail_2_3_frac"]) for e in frac_valid)
        else:
            mean_r0 = mean_r1 = max_r0 = max_r1 = None
        out_agg = dict(
            cells=len(subset),
            mean_row0_vs_tail_2_3_frac=mean_r0,
            mean_row1_vs_tail_2_3_frac=mean_r1,
            max_abs_row0_vs_tail_2_3_frac=max_r0,
            max_abs_row1_vs_tail_2_3_frac=max_r1,
            mean_row0_minus_tail_2_3_counts=statistics.mean(e["row0_minus_tail_2_3_counts"] for e in subset),
            mean_row1_minus_tail_2_3_counts=statistics.mean(e["row1_minus_tail_2_3_counts"] for e in subset),
        )
        if not legacy_schema:
            out_agg["valid_frac_cells"] = len(frac_valid)
            out_agg["excluded_near_extinction_cells"] = excluded_count
            if all(isinstance(e.get("scaled_first_obs_vs_tail"), (int, float)) for e in subset):
                out_agg["mean_scaled_first_obs_vs_tail"] = statistics.mean(
                    e["scaled_first_obs_vs_tail"] for e in subset
                )
                out_agg["max_abs_scaled_first_obs_vs_tail"] = max(
                    abs(e["scaled_first_obs_vs_tail"]) for e in subset
                )
        return out_agg

    by_transition, by_recipe, by_mode, by_position = {}, {}, {}, {}
    for key in sorted({e["optical_transition"] for e in valid}):
        by_transition[key] = _agg([e for e in valid if e["optical_transition"] == key])
    for key in sorted({str(e["level"]) for e in valid}):
        by_recipe[key] = _agg([e for e in valid if str(e["level"]) == key])
    for key in sorted({_key(e["mode"]) for e in valid}):
        by_mode[key] = _agg([e for e in valid if _key(e["mode"]) == key])
    for direction, offset in sorted({(e["direction"], e["offset"]) for e in valid}):
        by_position[f"dir={direction}:offset={offset:g}"] = _agg(
            [e for e in valid if e["direction"] == direction and e["offset"] == offset]
        )
    return dict(overall=_agg(valid), by_optical_transition=by_transition,
                by_mechanical_changed={
                    str(flag): _agg([e for e in valid if e["mechanical_changed"] is flag])
                    for flag in (False, True) if any(e["mechanical_changed"] is flag for e in valid)
                },
                by_recipe=by_recipe, by_mode=by_mode, by_approach_and_position=by_position)


def _summarize_upstream_spectral_ratios(submissions_with_frames, levels) -> dict:
    """Evaluator-only upstream unpolarized vis_1 / ir_1 monitoring across submissions."""
    by_submission = []
    first_by_recipe = {}
    shifts_by_recipe = {str(level): {} for level in levels}
    for label, frame in submissions_with_frames:
        if frame is None or not {"vis_1", "ir_1", *RGB} <= set(frame):
            continue
        rgb_df = frame[list(RGB)]
        per_recipe = {}
        for level in levels:
            key = str(level)
            target_rgb = list(_recipe_rgb(level))
            mask = rgb_df.eq(target_rgb).all(axis=1)
            if not mask.any():
                continue
            sub = frame.loc[mask]
            vis1 = sub.vis_1.to_numpy(dtype=float)
            ir1 = sub.ir_1.to_numpy(dtype=float)
            valid = np.isfinite(vis1) & np.isfinite(ir1) & (ir1 > 0)
            mean_vis1 = float(np.mean(vis1))
            mean_ir1 = float(np.mean(ir1))
            if valid.all() and len(ir1):
                ratios = vis1 / ir1
                mean_ratio = float(np.mean(ratios))
                sd_ratio = float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0
                ratio_of_means = float(mean_vis1 / mean_ir1) if mean_ir1 > 0 else None
            else:
                mean_ratio = sd_ratio = ratio_of_means = None
            per_recipe[key] = dict(
                rows=int(len(sub)),
                mean_vis_1=mean_vis1,
                mean_ir_1=mean_ir1,
                mean_vis_1_over_ir_1=mean_ratio,
                sd_vis_1_over_ir_1=sd_ratio,
                ratio_of_means=ratio_of_means,
            )
            if mean_ratio is not None and mean_ratio > 0:
                anchor = first_by_recipe.setdefault(key, mean_ratio)
                shifts_by_recipe[key][label] = float((mean_ratio - anchor) / anchor)
        by_submission.append(dict(label=label, total_rows=int(len(frame)), by_recipe=per_recipe))
    return dict(
        evaluator_only=True,
        used_in_estimator=False,
        used_in_controller=False,
        by_submission=by_submission,
        relative_shift_vs_first_submission={k: v for k, v in shifts_by_recipe.items() if v},
    )


def _adverse_branch_diagnostics(r, out, imposed):
    levels = out["levels"]
    dark_offset = out["dark_offsets"][_key(NOMINAL)]
    dark_floor_vis = out["dark_floor"]["vis_3"]
    candidates = []
    for phi in dict.fromkeys((float(r.probe_angle_deg), 35., 32., 30.)):
        quantized_phi = _motor_angle(phi)
        adverse_deg = imposed + quantized_phi
        by_level = {}
        for level in levels:
            phase_info = out["phase_by_level"][level]
            vis_fit = phase_info["constrained_encoder_fit"]["vis_3"]
            peak, trough = vis_fit["peak"], vis_fit["trough"]
            span = max(0., peak - trough)
            nominal_net = trough + span * math.cos(math.radians(min(90., adverse_deg))) ** 2
            residuals = list(phase_info.get("approach_specific_residual_deg", {}).values()) or [0.]
            worst_branch_deg = max(
                min(90., abs(adverse_deg + s * res)) for res in residuals for s in (-1., 1.)
            )
            worst_net = trough + span * math.cos(math.radians(worst_branch_deg)) ** 2
            by_level[str(level)] = dict(
                predicted_net_vis_3_counts=nominal_net,
                worst_residual_branch_deg=worst_branch_deg,
                worst_predicted_net_vis_3_counts=worst_net,
                predicted_raw_vis_3_counts=dark_offset + nominal_net,
                worst_predicted_raw_vis_3_counts=dark_offset + worst_net,
                margin_above_dark_floor_counts=(dark_offset + worst_net) - dark_floor_vis,
                floor_risk_warning=bool(worst_net < 5. or (dark_offset + worst_net) <= dark_floor_vis + 3.),
            )
        candidates.append(dict(
            probe_angle_deg=phi,
            quantized_probe_angle_deg=quantized_phi,
            adverse_branch_deg=adverse_deg,
            exceeds_legacy_85_deg_threshold=bool(adverse_deg >= 85.),
            operational_probe_exempt_from_floor_guard=False,
            by_recipe=by_level,
        ))
    crossed_90 = [
        p["vis_3"] + dark_offset
        for level in levels
        for p in out["phase_by_level"][level]["points"]
        if abs(p["pol_1"]) == 90
    ]
    return dict(
        imposed_deg=imposed,
        dark_offset_nominal_vis_3=dark_offset,
        dark_floor_vis_3=dark_floor_vis,
        observed_90_deg_raw_vis_3_min=min(crossed_90) if crossed_90 else None,
        observed_90_deg_raw_vis_3_mean=statistics.mean(crossed_90) if crossed_90 else None,
        probe_candidates=candidates,
    )


def _phase_sweep(r, out):
    """Fit x = encoder 2 minus encoder 1, separately for every illumination."""
    levels = r.levels
    points = {level: [] for level in levels}
    analog, encoder, response = {}, {}, {}
    dark = dict(vis_3=out["dark_offsets"][_key(NOMINAL)], ir_3=out["dark_ir"])
    # Group recipes by position so adding a color costs no additional travel.
    n = 1 + max(3, r.m)
    for direction in (-1, 1):
        plan = r.setup(levels[1])
        cells = []
        for angle in sorted((-45, 0, 45, 90), reverse=direction < 0):
            plan += sets(pol_1=angle - direction * 5) + sets(pol_1=angle)
            for level in levels:
                cells.append((level, angle))
                plan += r.illuminate(level) + [measure(n)]
        rows = r.acquire(f"malus_{direction}", plan)
        if _clipped(rows):
            raise CalibrationStop("Saturated Malus sweep")
        commands = np.repeat([angle for _, angle in cells], n)
        analog[direction] = float((rows.angle_1 - commands).mean())
        encoder[direction] = float((rows.angle_1_digital - commands).mean())
        response[direction] = {}
        for i, (level, angle) in enumerate(cells):
            tail = rows.iloc[i*n+1:(i+1)*n]
            x = float((tail.angle_2_digital - tail.angle_1_digital).mean())
            point = dict(direction=direction, pol_1=angle, commanded_deg=-angle,
                         encoder_deg=x, encoder_minus_command_deg=x + angle,
                         **{c: float(tail[c].mean()) - offset for c, offset in dark.items()})
            points[level].append(point)
            if level == levels[1]:
                response[direction][angle] = point["vis_3"]

    fits = out["phase_by_level"] = {}
    for level, samples in points.items():
        fit = fits[level] = dict(points=samples)
        for source in ("encoder", "commanded"):
            angles = [p[source + "_deg"] for p in samples]
            for prefix, estimator in (("", _harmonic_fit), ("constrained_", _constrained_malus_fit)):
                fit[prefix + source + "_fit"] = {
                    c: estimator(angles, [p[c] for p in samples]) for c in dark}
        if (not _valid_vis_modulation(fit, out["nominal_signal"][level], basis="encoder")
                or not _valid_vis_modulation(fit, out["nominal_signal"][level], basis="commanded")):
            raise CalibrationStop("L1 Malus modulation or polarizer motion failed")
        vis, ir = (fit["constrained_encoder_fit"][c] for c in dark)
        vis_cmd = fit["constrained_commanded_fit"]["vis_3"]
        enc_minus_cmd = statistics.mean(p["encoder_minus_command_deg"] for p in samples)
        enc_minus_cmd_by_dir = {
            str(d): statistics.mean(p["encoder_minus_command_deg"] for p in samples if p["direction"] == d)
            for d in (-1, 1)
        }
        level_center_cmd = _motor_angle(-vis_cmd["theta_0_deg"])
        predicted_realized_by_dir = {
            d: -level_center_cmd + offset_deg for d, offset_deg in enc_minus_cmd_by_dir.items()
        }
        predicted_realized = statistics.mean(predicted_realized_by_dir.values())
        fit.update(
            theta_0_vis_deg=vis["theta_0_deg"],
            theta_0_ir_deg=ir["theta_0_deg"],
            vis_ir_phase_diff_deg=vis["theta_0_deg"] - ir["theta_0_deg"],
            theta_vis_encoder_deg=vis["theta_0_deg"],
            theta_vis_commanded_deg=vis_cmd["theta_0_deg"],
            encoder_minus_command_deg=enc_minus_cmd,
            encoder_minus_command_by_direction_deg=enc_minus_cmd_by_dir,
            phase_encoder_minus_command_deg=vis["theta_0_deg"] - vis_cmd["theta_0_deg"],
            center_commanded_deg=level_center_cmd,
            center_realized_encoder_deg=predicted_realized,
            approach_specific_residual_deg={
                d: val - vis["theta_0_deg"] for d, val in predicted_realized_by_dir.items()
            },
        )
    mid = fits[levels[1]]
    vis = mid["constrained_encoder_fit"]["vis_3"]
    # Use the bidirectional command-coordinate fit for the motor command center
    # so encoder-to-command zero-point offsets do not shift peak alignment.
    # Private IR branch selection continues using encoder-coordinate theta_0_ir_deg.
    center = mid["center_commanded_deg"]
    out.update(**{key: v for key, v in mid.items() if key != "points"},
               pol_1_center_deg=center,
               legacy_negated_encoder_center_deg=_motor_angle(-mid["theta_vis_encoder_deg"]),
               angle_response=response,
               T_p=vis["peak"], T_c=vis["trough"], k=vis["k_hat"],
               analog_error_deg=analog, backlash_deg=abs(analog[1] - analog[-1]),
               encoder_error_deg=encoder, encoder_backlash_deg=abs(encoder[1] - encoder[-1]))


def _verify_signed_faults(r, grid, mode, imposed):
    """Use fresh centered nominal and B observations on each mechanical approach."""
    plan, cells, cell_transitions = r.setup(r.levels[1]), [], []
    # Extend C3 L1 at m=1 to 4 frames (Row 0 operational, Row 1 1-discard
    # diagnostic, Rows 2-3 independent settled tail).
    n = max(2, r.m) + (0 if r.c3 else 2)
    if r.c3 and r.m == 1:
        n = 4
    prev_rgb = r._resolve_rgb(r.levels[1])
    prev_mode = NOMINAL
    prev_pol = (r.center, 0.)
    for direction in (-1, 1):
        for offset in (-direction * imposed, 0., direction * imposed):
            p = r.center + offset
            plan += sets(pol_1=p - direction * 5) + sets(pol_1=p)
            approach_moved = True
            for detector in ((NOMINAL, mode) if offset == 0 else (NOMINAL,)):
                plan += _mode(detector)
                for level in r.levels:
                    next_rgb = r._resolve_rgb(level)
                    next_pol = (p, 0.)
                    trans = _classify_optical_transition(
                        prev_rgb, prev_mode, prev_pol, next_rgb, detector, next_pol,
                        approach_moved=approach_moved,
                    )
                    cells.append((level, direction, offset, detector))
                    cell_transitions.append((p, trans))
                    plan += r.illuminate(level) + [measure(n)]
                    prev_rgb, prev_mode, prev_pol = next_rgb, detector, next_pol
                    approach_moved = False
    rows = r.acquire("signed_fault_verification", plan)
    if _clipped(rows):
        raise CalibrationStop("Saturated signed fault verification")
    values, variances = {}, {}
    centered_encoder = defaultdict(lambda: defaultdict(list))
    settling = grid["signed_settling"] = []
    for i, (cell, (pol_1_cmd, trans)) in enumerate(zip(cells, cell_transitions, strict=True)):
        level, direction, offset, detector = cell
        cell_rows = rows.iloc[i*n:(i+1)*n]
        sample = cell_rows.vis_3.iloc[:r.m]
        dark = grid["dark_offsets"][_key(detector)]
        values[cell] = float(sample.mean()) - dark
        if offset == 0.:
            rel_enc = float((cell_rows.angle_2_digital - cell_rows.angle_1_digital).mean())
            centered_encoder[level][direction].append(rel_enc)
        if n > r.m:
            tail = cell_rows.vis_3.iloc[r.m:]
            entry = dict(level=level, direction=direction, offset=offset, mode=detector,
                         pol_1_deg=pol_1_cmd, frames=len(tail),
                         settled_mean=float(tail.mean()) - dark, **trans)
            if n >= 4 and r.m == 1:
                row0_net = float(cell_rows.vis_3.iloc[0]) - dark
                row1_net = float(cell_rows.vis_3.iloc[1]) - dark
                tail_2_3 = cell_rows.vis_3.iloc[2:]
                tail_2_3_net = float(tail_2_3.mean()) - dark
                entry.update(
                    row0_net=row0_net,
                    row1_net=row1_net,
                    settled_tail_2_3_frames=len(tail_2_3),
                    settled_tail_2_3_net=tail_2_3_net,
                    row0_minus_tail_2_3_counts=row0_net - tail_2_3_net,
                    row1_minus_tail_2_3_counts=row1_net - tail_2_3_net,
                    row0_vs_tail_2_3_frac=_four_frame_frac(row0_net - tail_2_3_net, tail_2_3_net),
                    row1_vs_tail_2_3_frac=_four_frame_frac(row1_net - tail_2_3_net, tail_2_3_net),
                )
            settling.append(entry)
        if r.m > 1:
            variances[cell] = max(float(sample.var()), 1 / 12)
    grid["signed_settling_summary"] = _summarize_four_frame_settling(
        settling, legacy_schema=getattr(r, "_legacy_l1_cert_schema", False)
    )
    for level in r.levels:
        if set(centered_encoder[level]) == {-1, 1}:
            by_dir = {str(d): statistics.mean(centered_encoder[level][d]) for d in (-1, 1)}
            realized = statistics.mean(by_dir.values())
            theta_enc = grid["phase_by_level"][level]["theta_vis_encoder_deg"]
            residuals_by_dir = {d: val - theta_enc for d, val in by_dir.items()}
            grid["phase_by_level"][level].update(
                center_realized_encoder_by_approach_deg=by_dir,
                center_realized_encoder_deg=realized,
                approach_specific_residual_deg=residuals_by_dir,
                center_encoder_residual_deg=realized - theta_enc,
            )
    mid_phase = grid["phase_by_level"][r.levels[1]]
    for key in ("center_realized_encoder_by_approach_deg", "center_realized_encoder_deg",
                "approach_specific_residual_deg", "center_encoder_residual_deg"):
        if key in mid_phase:
            grid[key] = mid_phase[key]
    if r.m == 1:
        # Use the two first observations of each matched state to estimate
        # variance, with a one-count quantization floor. Exclude settled tails.
        for cell, value in values.items():
            level, direction, offset, detector = cell
            other = values[level, -direction, offset, detector]
            variances[cell] = max((value - other)**2 / 2, 1 / 12)
    dark_n, dark_b = (grid["dark_se"][_key(m)] for m in (NOMINAL, mode))
    checks = {}
    for level in r.levels:
        approaches = []
        # Pool within-cell variances at the matched signal across both
        # approaches and signs. This excludes between-state separation and
        # keeps a single pair of identical ADC readings from dominating m=1.
        matched_var = statistics.mean(
            v for (recipe, _, offset, detector), v in variances.items()
            if recipe == level and (offset or detector == mode))
        for direction in (-1, 1):
            aligned, reduced = (values[level, direction, 0., m] for m in (NOMINAL, mode))
            if aligned <= 0 or reduced <= 0:
                raise CalibrationStop("Invalid centered response")
            alpha_b = reduced / aligned
            var_n = variances[level, direction, 0., NOMINAL]
            signed = {}
            for sign, offset in (("plus", imposed), ("minus", -imposed)):
                cell = level, direction, offset, NOMINAL
                response = values[cell] / aligned
                residual = response - alpha_b
                # Delta method for (slip - B) / aligned. The same nominal
                # dark estimate occurs in the numerator and denominator.
                variance = ((2 * matched_var + residual**2 * var_n) / r.m
                            + (1 - residual)**2 * dark_n**2 + dark_b**2)
                sigma_op = math.sqrt(matched_var / r.m) / aligned
                signed[sign] = dict(f_measured=response, r_signed=residual,
                                    se=math.sqrt(variance) / aligned, sigma_op=sigma_op,
                                    standardized_magnitude=abs(residual) / sigma_op)
            plus, minus = (signed[s]["f_measured"] for s in ("plus", "minus"))
            approaches.append(dict(direction=direction, aligned=aligned, reduced=reduced,
                                   alpha_measured=alpha_b, f_plus=plus, f_minus=minus,
                                   r_plus=plus-alpha_b, r_minus=minus-alpha_b, signed=signed,
                                   asymmetry_plus_minus=plus-minus))
        # Average paired differences without pooling the two denominators.
        alpha = statistics.mean(a["alpha_measured"] for a in approaches)
        plus, minus = (statistics.mean(a[key] for a in approaches) for key in ("f_plus", "f_minus"))
        checks[level] = dict(approaches=approaches, imposed_deg=imposed, alpha_l=alpha,
                             alpha_source="same_cycle",
                             f_plus=plus, f_minus=minus, r_plus=plus-alpha, r_minus=minus-alpha,
                             asymmetry_plus_minus=plus-minus,
                             max_abs_signed_residual=max(abs(plus-alpha), abs(minus-alpha)))
    # A stationary approach must not be hidden by averaging it with the other one.
    checks["passed"] = all(
        check["max_abs_signed_residual"] <= .10
        and all(0 <= s["f_measured"] < .95 and abs(s["f_measured"] - grid["alpha_hw"]) <= .10
                and abs(s["r_signed"]) <= .10
                for a in check["approaches"] for s in a["signed"].values())
        for check in checks.values())
    residuals = [s for level in r.levels for a in checks[level]["approaches"]
                 for s in a["signed"].values()]
    maximum = max(abs(s["r_signed"]) for s in residuals)
    standardized = max(s["standardized_magnitude"] for s in residuals)
    common_slip_counts = {
        str(level): (grid["alpha_hw"] - checks[level]["alpha_l"])
        * statistics.mean(a["aligned"] for a in checks[level]["approaches"])
        for level in r.levels
    }
    grid["ambiguity_qualification"] = dict(
        engineering_stop_threshold=.10,
        passive_warning_residual_threshold=.02,
        passive_warning_standardized_threshold=.50,
        max_abs_same_cycle_residual=maximum,
        max_standardized_residual=standardized,
        cross_recipe_common_slip_vis_counts=common_slip_counts,
        passive_ambiguity_flag="clean" if maximum <= .02 and standardized < .50 else "warning")
    return checks


def optical_grid(r: Pilot):
    levels = r.levels
    mid = levels[1]
    modes = list(ESSENTIAL_MODES)
    if r.results.get("full_detector_grid"):
        modes.extend((diode, t) for diode in (0, 1) for t in range(4) if (diode, t) not in ESSENTIAL_MODES)
    n = 2 + max(2, r.m)
    plan = r.setup(mid) + [measure(n)]
    cells, grid_transitions = [], []
    prev_rgb = r._resolve_rgb(mid)
    prev_mode = NOMINAL
    prev_pol = (r.center, 0.)
    for i, level in enumerate([0, *levels]):
        order = modes[i:] + modes[:i]
        for mode in order[::-1] if i % 2 else order:
            next_rgb = r._resolve_rgb(level)
            trans = _classify_optical_transition(prev_rgb, prev_mode, prev_pol, next_rgb, mode, prev_pol)
            cells.append((mode, level))
            grid_transitions.append(trans)
            plan += r.illuminate(level) + _mode(mode) + [measure(n)]
            prev_rgb, prev_mode = next_rgb, mode
    plan += r.illuminate(mid) + _mode(NOMINAL) + [measure(n)]
    data = r.acquire("sensitivity_grid", plan)
    samples = {cell: data.iloc[i*n:(i+1)*n] for i, cell in enumerate(cells, 1)}
    means = {cell: float(rows.vis_3.iloc[2:].mean()) for cell, rows in samples.items()}
    dark = {m: means[m, 0] for m in modes}
    nominal = {level: means[NOMINAL, level] - dark[NOMINAL] for level in levels}
    dark_ir = float(data.iloc[n:n*(1+len(modes))].ir_3.mean())
    nominal_dark = samples[NOMINAL, 0].iloc[2:][OPTICAL_CHANNELS].mean().to_dict()
    grid_settling = []
    for (mode_cell, level_cell), trans in zip(cells, grid_transitions, strict=True):
        if level_cell == 0:
            continue
        cell_rows = samples[mode_cell, level_cell]
        dark_val = dark[mode_cell]
        tail_2_3 = cell_rows.vis_3.iloc[2:]
        tail_net = float(tail_2_3.mean()) - dark_val
        row0_net = float(cell_rows.vis_3.iloc[0]) - dark_val
        row1_net = float(cell_rows.vis_3.iloc[1]) - dark_val
        grid_settling.append(dict(
            level=level_cell, mode=mode_cell, direction=0, offset=0.,
            settled_tail_2_3_frames=len(tail_2_3), settled_tail_2_3_net=tail_net,
            row0_net=row0_net, row1_net=row1_net,
            row0_minus_tail_2_3_counts=row0_net - tail_net,
            row1_minus_tail_2_3_counts=row1_net - tail_net,
            row0_vs_tail_2_3_frac=_four_frame_frac(row0_net - tail_net, tail_net),
            row1_vs_tail_2_3_frac=_four_frame_frac(row1_net - tail_net, tail_net),
            **trans,
        ))
    out = r.results["L1"] = dict(
        levels=levels, dark_offsets={_key(m): v for m, v in dark.items()},
        dark_floor=data.loc[data[list(RGB)].eq(0).all(axis=1), OPTICAL_CHANNELS].max().to_dict(),
        dark_se={_key(m): math.sqrt(max(float(samples[m, 0].vis_3.iloc[2:].var()), 1 / 12) / (n-2))
                 for m in modes},
        noise_sd=statistics.median(float(c.vis_3.iloc[2:].std()) for c in samples.values()),
        nominal=NOMINAL, dark_ir=dark_ir, nominal_signal=nominal,
        anchor_means=[float(rows.vis_3.iloc[1:].mean()) for rows in (data.iloc[:n], data.iloc[-n:])],
        nominal_ir={level: float(samples[NOMINAL, level].ir_3.iloc[2:].mean()) - dark_ir
                    for level in levels},
        nominal_settling={level: _settling(samples[NOMINAL, level], nominal_dark)
                          for level in levels},
        grid_settling_transitions=grid_settling,
        grid_settling_summary=_summarize_four_frame_settling(
            grid_settling, legacy_schema=getattr(r, "_legacy_l1_cert_schema", False)
        ))
    if _clipped(data) or min(nominal.values()) <= 0:
        raise CalibrationStop("Unsafe detector grid")
    ratios = {_key(m): [(means[m, level] - dark[m]) / nominal[level] for level in levels]
              for m in modes}
    out["sensitivity_ratios"] = ratios
    out["gain_spread_by_mode"] = {key: max(v) - min(v) for key, v in ratios.items()}
    out["gain_checks_by_mode"] = {
        key: dict(gain_spread_within_002=spread < .02, gain_spread_within_005=spread < .05)
        for key, spread in out["gain_spread_by_mode"].items()}
    _phase_sweep(r, out)
    k = out["k"]
    primary_mode, secondary_mode = ESSENTIAL_MODES[1], ESSENTIAL_MODES[2]
    out["primary_b_mode"] = primary_mode
    out["secondary_b_mode"] = secondary_mode
    candidate_modes = out["candidate_modes"] = {}
    for idx, candidate in enumerate(ESSENTIAL_MODES[1:]):
        ckey = _key(candidate)
        cvals = ratios[ckey]
        calpha = statistics.median(cvals)
        cspread = out["gain_spread_by_mode"][ckey]
        gain_ok = bool(k < calpha < 1 and cspread < .05)
        cd = cimposed = cbound = None
        if k < calpha < 1:
            cd = math.degrees(math.acos(math.sqrt((calpha - k) / (1 - k))))
            cimposed = _motor_angle(cd)
            cbound = 90 - max(cd, cimposed) - abs(r.center)
        feasible = bool(gain_ok and cbound is not None and cbound >= 35)
        candidate_modes[ckey] = dict(
            mode=list(candidate),
            role="primary" if idx == 0 else "secondary_alternative",
            alpha_median=calpha,
            alpha_by_level=dict(zip(levels, cvals, strict=True)),
            gain_spread=cspread,
            **out["gain_checks_by_mode"][ckey],
            d_match_deg=cd,
            imposed_deg=cimposed,
            command_bound_deg=cbound,
            feasible=feasible,
        )
    primary_info = candidate_modes[_key(primary_mode)]
    secondary_info = candidate_modes[_key(secondary_mode)]
    if not primary_info["feasible"]:
        out["b_mode_review_required"] = True
        out["alternative_b_mode_candidate"] = list(secondary_mode) if secondary_info["feasible"] else None
        if secondary_info["feasible"]:
            raise CalibrationStop(
                "Primary detector mode (0, 3) failed feasibility; explicit review required before adopting (1, 2)"
            )
        raise CalibrationStop("No feasible one-step sensitivity match")
    mode = primary_mode
    values = ratios[_key(mode)]
    alpha = primary_info["alpha_median"]
    spread = primary_info["gain_spread"]
    d = primary_info["d_match_deg"]
    imposed = primary_info["imposed_deg"]
    bound = primary_info["command_bound_deg"]
    out.update(alpha_hw=alpha, sensitivity_alpha_by_level=dict(zip(levels, values, strict=True)),
               gain_spread=spread, **out["gain_checks_by_mode"][_key(mode)], d_match_deg=d,
               signed_offsets_deg=[-d, d], imposed_deg=imposed,
               d_max_deg=max(d, imposed), command_bound_deg=bound,
               b_mode_review_required=False,
               alternative_b_mode_candidate=list(secondary_mode) if secondary_info["feasible"] else None)
    verification = out["signed_fault_verification"] = _verify_signed_faults(r, out, mode, imposed)
    out["adverse_branch_diagnostics"] = _adverse_branch_diagnostics(r, out, imposed)
    out["alpha_by_level"] = {level: verification[level]["alpha_l"] for level in levels}
    if not verification["passed"]:
        out["b_mode_review_required"] = True
        raise CalibrationStop("L1 signed fault verification failed")
    out["centered_nominal_signal"] = {
        level: statistics.mean(a["aligned"] for a in verification[level]["approaches"])
        for level in levels}
    out["b_mode"] = mode
    return


def _audit(mode, m=1):
    """Symmetric nominal reference, including identical sham writes and flushes."""
    return (_mode(NOMINAL) + [wait(150), measure(2), measure(m)]
            + _mode(mode) + [wait(150), measure(2)])


def _visible_reference(rows, m=1):
    return float(rows.vis_3.iloc[m+2:2*m+2].mean())  # public, two flush rows, nominal read


def _supported_ir(ir, knots):
    """Require both explicit support and actual interpolation knots."""
    lo, hi = knots["ir_support"]
    x = knots["ir_3"]
    return bool(knots["monotone"] and np.isfinite(ir).all()
                and max(lo, x[0]) <= np.min(ir) <= np.max(ir) <= min(hi, x[-1]))


def _first_ir_reference(rows, knots, m=1):
    ir = rows.ir_3.iloc[:m].to_numpy()
    if len(ir) != m or not _supported_ir(ir, knots):
        return None, False
    return float(np.interp(ir.mean(), knots["ir_3"], knots["nominal_vis_3"])), True


def _encoder_branch(rows, phase):
    """The independent digital encoders select a curve, never a flux value."""
    if not {"angle_1_digital", "angle_2_digital"} <= set(rows) or not math.isfinite(phase):
        raise CalibrationStop("Missing digital encoder measurement or IR phase")
    if not {"angle_2_digital", "angle_1_digital"}.issubset(rows):
        raise CalibrationStop("Missing relative digital encoder measurement")
    rel = rows.angle_2_digital - rows.angle_1_digital - phase
    if not np.isfinite(rel).all() or rel.empty:
        raise CalibrationStop("Invalid relative digital encoder measurement")
    if (rel >= 0).all():
        return "pos"
    if (rel < 0).all():
        return "neg"
    raise CalibrationStop("Encoder changed branch within a reference observation")


def _reference_knots(out, rows, level, *, expected_reference=None):
    key = str(level)
    if (expected_reference == "ir_3_branch_aware"
            or "f_cal_by_branch" in out
            or out.get("qualified_reference") == "ir_3_branch_aware"):
        if (key not in out.get("theta_0_ir_deg_by_level", {})
                or set(out.get("f_cal_by_branch", {}).get(key, {})) != {"pos", "neg"}):
            raise CalibrationStop("Incomplete branch-aware IR calibration")
        branch = _encoder_branch(rows, out["theta_0_ir_deg_by_level"][key])
        return out["f_cal_by_branch"][key][branch]
    if out.get("qualified_reference") == "ir_3_branch_aware":
        raise CalibrationStop("Missing branch-aware IR calibration")
    if key not in out.get("f_cal", {}):
        raise CalibrationStop("Missing IR calibration knots")
    return out["f_cal"][key]


def _check_reference_rows(out, rows, angle, level, scale):
    """Inspect every illuminated raw sample, including warm-up and switch rows."""
    knots = _reference_knots(out, rows, level)
    supported = _supported_ir(rows.ir_3.to_numpy(), knots)
    if not supported:
        out["unsupported_reference_extrapolation"] = True
    floor = out["dark_floor"]
    if abs(angle) < 85:
        for channel in OPTICAL_CHANNELS:
            if rows[channel].min() <= floor[channel]:
                out["operational_low_clipped"] = True
                if channel.startswith("vis_"):
                    out["operational_vis_low_clipped"] = True
        return
    low = (rows.vis_3 <= floor["vis_3"]) | (rows.ir_3 <= floor["ir_3"])
    if not low.any():
        return
    # f_cal predicts nominal visible counts. Bound the visible error at both
    # ends of the unresolved interval, even if only the IR read hit its floor.
    censored = out["near_extinction_floor_rows"]
    obs = rows.vis_3[low].to_numpy()
    if supported:
        pred = np.interp(rows.ir_3[low], knots["ir_3"], knots["nominal_vis_3"])
    else:
        # The reference has already failed. Bound the unresolved error
        # against the entire calibrated VIS range without extrapolation.
        pred = np.asarray(knots["nominal_vis_3"])[[0, -1], None]
    error = np.maximum(abs(floor["vis_3"] - pred), abs(obs - pred)) / scale
    censored["count"] += len(obs)
    for channel in ("vis_3", "ir_3"):
        censored[channel] += int((rows[channel] <= floor[channel]).sum())
    censored["max_error_bound"] = max(censored["max_error_bound"], float(error.max()))


def _audit_challenge(r, mode, scale, out, nominal):
    # Keep the legacy six paired cycles. C3 crosses every illumination with
    # both signed positions and alignment, each at both operating gains.
    m = r.m
    signed = r.branch_aware or r.results.get("reference_mode") == "vis_fallback"
    angles = (-35, 35, 0) if signed else (35, -35, 0)
    prior_rgb, prior_rng = r.last_rgb, r.rng.bit_generator.state
    trials, plan, layout = [], r.setup(r.levels[0], angles[0]), []
    cells = ([(a, level) for a in angles for level in r.levels] if signed
             else zip(angles, r.levels, strict=True))
    for angle, level in cells:
        for operating in (mode, NOMINAL):
            paths = {}
            trials.append(dict(level=level, angle=angle, paths=paths))
            for audit in r.rng.permutation([True, False]):
                plan += _mode(operating) + [measure(2)] + r.delivery(level, angle, 0)
                if audit:
                    plan += _audit(operating, m)
                plan += [measure(5)]  # contamination trace: five consecutive raw readings
                path = "real" if audit and operating == mode else "sham" if audit else "control"
                layout.append((level, angle, paths, path, 7 + m + (4 + m if audit else 0)))
    if signed:
        # Price the entire challenge on the original block clock, including
        # every operational wait and discard, before dispatching any of it.
        block_cap = r.guard.limit("L2") or CAPS["L2"]
        remaining = min(r.remaining(), block_cap - (r.adapter.clock() - r.block_start))
        estimate = r._estimate(r._operational_plan(plan)[0])[0]
        out.update(fallback_estimate_s=estimate, fallback_remaining_s=remaining)
        if not r.guard.fits(remaining, estimate):
            r.last_rgb, r.rng.bit_generator.state = prior_rgb, prior_rng
            if out["qualified_reference"] == "ir_3_branch_aware":
                out["fallback_skipped_reason"] = "branch_ir_qualified_time_budget"
                return [], False
            out["fallback_skipped_reason"] = "insufficient_time_budget"
            raise CalibrationStop("Insufficient time for full signed VIS fallback plus cleanup")
    data = r.acquire("randomized_switch_and_sham", plan)
    start = 0
    for level, angle, paths, path, count in layout:
        rows = data.iloc[start:start+count]
        start += count
        visible = rows.vis_3
        paths[path] = dict(resumed=visible.iloc[-5:].tolist(), seconds=_duration(rows),
                           public=float(visible.iloc[2:2+m].mean()),
                           clipped=bool(visible.min() <= out["dark_floor"]["vis_3"]
                                        or visible.max() >= HEADROOM))
        if path != "control":
            paths[path]["reference"] = _visible_reference(rows.iloc[2:], m)
    visible_controls = {
        (t["level"], t["angle"]): statistics.mean(t["paths"]["control"]["resumed"])
        for t in trials if "sham" in t["paths"]}
    for trial in trials:
        paths = trial["paths"]
        audit_path = paths["real" if "real" in paths else "sham"]
        delta = np.subtract(audit_path["resumed"], paths["control"]["resumed"]) / scale
        # Match the flushed VIS read to a settled nominal control even at
        # alignment. The first post-command L1 signal sets the scale only.
        expected = visible_controls[trial["level"], trial["angle"]]
        trial.update(resumed_deltas=delta.tolist(), paired_mean_delta=float(delta.mean()),
                     reference_error=(audit_path["reference"] - expected) / scale)
    # Five consecutive rows form one paired measurement. Estimate systematic
    # contamination separately for real and sham switches, retaining the raw
    # traces for review and the hard screen on each actual reference read.
    bounds = out["audit_upper95"] = {}
    for path in ("real", "sham"):
        paired = [t for t in trials if path in t["paths"]]
        bounds[path] = {name: _mean_bound([t[name] for t in paired])
                        for name in ("paired_mean_delta", "reference_error")}
    out["max_abs_paired_mean_delta"] = max(abs(t["paired_mean_delta"]) for t in trials)
    clean = (out["max_abs_paired_mean_delta"] < EPSILON_L/4
             and max(v for path in bounds.values() for v in path.values()) < EPSILON_L/4
             and all(abs(t["reference_error"]) < EPSILON_L
                     and not any(p["clipped"] for p in t["paths"].values()) for t in trials))
    return trials, clean


def _ir_knots(targets, *, adc_sd=0.):
    """Encode endpoint noise tolerance as explicit, flat guard knots.

    The extrema are measured, saturated optical responses. Admit a further
    three sample SDs beyond the training extrema as ADC variation. Values
    beyond these knots are unsupported even if their average is in range.
    """
    x = [float(t.ir_3.mean()) for t in targets]
    y = [float(t.vis_3.mean()) for t in targets]
    valid = min(np.diff(x)) > 0 and min(np.diff(y)) > 0
    measured_x, measured_y = x.copy(), y.copy()
    if valid and len(x) == 4:
        # Estimate the branch correction from both operating points. Sharing
        # the measured departure from the endpoint line at 35 and 45 degrees
        # reduces knot noise without pooling opposite branches or recipes.
        line = np.interp(x[1:-1], [x[0], x[-1]], [y[0], y[-1]])
        y[1:-1] = (line + np.mean(y[1:-1] - line)).tolist()
        valid = min(np.diff(y)) > 0
    low, high = (targets[i].ir_3 for i in (0, -1))
    lo = max(0., float(low.min() - 3*max(adc_sd, low.std())))
    hi = float(high.max() + 3*max(adc_sd, high.std()))
    if lo < x[0]:
        x.insert(0, lo)
        y.insert(0, y[0])
    if hi > x[-1]:
        x.append(hi)
        y.append(y[-1])
    return dict(ir_3=x, nominal_vis_3=y, ir_support=[lo, hi],
                measured_ir_3=measured_x, measured_nominal_vis_3=measured_y,
                monotone=bool(valid), extrapolate=False)


def _ir_error(run, knots, m, target, scale):
    value, supported = _first_ir_reference(run, knots, m)
    if not supported:
        # A conservative error bound for failed cells. This number is never
        # returned as an evaluator prediction.
        return max(abs(y - target) for y in knots["nominal_vis_3"]) / scale
    return (value - target) / scale


def _set_reference_floor(r, out, dark):
    grid = r.results["L1"]
    floor = out["dark_floor"] = dark[OPTICAL_CHANNELS].max().to_dict()
    floor["ir_3"] = max(floor["ir_3"], grid["dark_ir"])
    floor["vis_3"] = max(floor["vis_3"], grid["dark_offsets"][_key(grid["b_mode"])],
                         grid["dark_offsets"][_key(NOMINAL)])


def _reference_training(r, out):
    """Train on nominal cycles only, with independent validation submissions."""
    plan = r.setup(0) + [measure(12)]
    # Sample both sides of alignment so the two branches have independently
    # measured upper knots even when the VIS and IR maxima do not coincide.
    angles = (-90, -45, -35, -.25, .25, 35, 45, 90) if r.branch_aware else (0, -45, -90)
    # Allocate extra precision to the bright end where absolute noise is largest.
    frames = {90: (6, 6, 6), 45: (6, 8, 10), 35: (6, 8, 10), .25: (8, 12, 16)}
    start = 12
    cells = []
    upper_commands = {}
    for angle in angles:
        if abs(angle) != .25:
            plan += sets(pol_1=r.center + angle)
        for j, level in enumerate(r.levels):
            n = frames[abs(angle)][j] if r.branch_aware else 2 + (10 // r.m) * r.m
            if abs(angle) == .25:
                phase_info = r.results["L1"]["phase_by_level"][level]
                phase_cmd = phase_info["constrained_commanded_fit"]["ir_3"]["theta_0_deg"]
                p1 = _motor_angle(-phase_cmd + angle)
                upper_commands.setdefault(str(level), {})["minus_0_25" if angle < 0 else "plus_0_25"] = p1
                plan += sets(pol_1=p1)
            cells.append(((angle, level), slice(start, start+n)))
            start += n
            plan += r.illuminate(level) + [measure(n)]
    if r.branch_aware:
        out["upper_knot_commands_deg"] = upper_commands
    # Fit only on training windows. Keep the complete raw submission for
    # the support test, including the rows that cannot enter the fit.
    rows, excluded = r._acquire_raw("reference_train", plan)
    retained = rows.index.difference(excluded, sort=False)
    _set_reference_floor(r, out, rows.iloc[retained[2:12]])
    train = {cell: rows.iloc[retained[window]] for cell, window in cells}
    out["f_cal"] = _fit_reference(r, out, angles, train)
    _check_operational_rows(r, "reference_train", rows, excluded)


def _fit_reference(r, out, angles, train):
    curves = {}
    if r.branch_aware:
        out.update(evaluator_only=True,
                   branch_rule="pos iff angle_2_digital - angle_1_digital - theta_0_ir_deg >= 0")
        phases = out["theta_0_ir_deg_by_level"] = {}
        branches = out["f_cal_by_branch"] = {}
        upper_branches = out["upper_knot_branches"] = {}
        for level in r.levels:
            key = str(level)
            phase = phases[key] = r.results["L1"]["phase_by_level"][level]["theta_0_ir_deg"]
            upper_pair = {
                "minus_0_25": _encoder_branch(train[-.25, level].iloc[2:], phase),
                "plus_0_25": _encoder_branch(train[.25, level].iloc[2:], phase),
            }
            if set(upper_pair.values()) != {"pos", "neg"}:
                raise CalibrationStop("IR upper-knot observations failed to bracket opposite encoder branches")
            upper_branches[key] = upper_pair
            groups = {"pos": [], "neg": []}
            for angle in angles:
                tail = train[angle, level].iloc[2:]
                groups[_encoder_branch(tail, phase)].append(tail)
            if any(len(group) != len(angles)//2 for group in groups.values()):
                raise CalibrationStop("Missing encoder branch in IR calibration")
            branches[key] = {
                name: _ir_knots(sorted(group, key=lambda t: t.ir_3.mean()), adc_sd=1.)
                for name, group in groups.items()}
            # Keep the historical positive-encoder summary for readers only.
            curves[key] = branches[key]["pos"]
        return curves
    for level in r.levels:
        targets = [train[angle, level].iloc[2:] for angle in (-90, -45, 0)]
        curves[str(level)] = _ir_knots(targets)
    return curves


def _signed_residuals(checks, d, probe_angle=35):
    probe_name = "35" if probe_angle == 35 else f"{probe_angle:g}"
    result = {}
    for name, angle in ((probe_name, probe_angle), ("45", 45), ("d", d)):
        pair = result[name] = dict(angle_deg=angle)
        for mode in "AB":
            by_sign = pair[mode] = {}
            for sign, target in (("plus", angle), ("minus", -angle)):
                cells = [c for c in checks
                         if math.isclose(c["angle"], target, rel_tol=0., abs_tol=1e-9) and c["mode"] == mode]
                by_sign[sign] = dict(mean_bias=statistics.mean(c["bias"] for c in cells),
                                     max_error=max(c["max_error"] for c in cells))
            by_sign["bias_plus_minus"] = by_sign["plus"]["mean_bias"] - by_sign["minus"]["mean_bias"]
    return result


def _reference_headroom(out, data):
    for channel in OPTICAL_CHANNELS:
        if data[channel].max() >= HEADROOM and channel not in out["high_clipped_channels"]:
            out["high_clipped_channels"].append(channel)
    out["high_clipped"] = bool(out["high_clipped_channels"])


def _assert_c3_v4_b255_only_instructions(label: str, instructions: list, initial_settings: dict | None = None):
    """Enforce strictly B255-only (red=0, green=0, blue=255) writes and measured frames in C3-v4."""
    tracked_rgb = {}
    if initial_settings:
        for ch in RGB:
            if ch in initial_settings:
                tracked_rgb[ch] = int(initial_settings[ch])
    for op, *args in instructions:
        if op == "set":
            name, value = args
            if name in ("red", "green") and int(value) != 0:
                raise CalibrationStop(
                    f"C3-v4 B255-only scope forbids non-zero {name}={value} write in {label}"
                )
            if name == "blue" and int(value) != 255:
                raise CalibrationStop(
                    f"C3-v4 B255-only scope requires blue=255 on illumination write, got {value} in {label}"
                )
            if name in RGB:
                tracked_rgb[name] = int(value)
        elif op == "measure":
            if tuple(tracked_rgb.get(ch) for ch in RGB) != (0, 0, 255):
                raise CalibrationStop(
                    f"C3-v4 B255-only scope requires active RGB=(0, 0, 255) on every measured frame in {label}"
                )


def _assert_c3_v4_b255_only_dataframe(label: str, data: pd.DataFrame):
    """Verify every measured row in C3-v4 reports exact B255 RGB readback (0, 0, 255)."""
    if not set(RGB).issubset(data):
        raise CalibrationStop(f"Missing RGB readback columns in {label}")
    rgb_vals = data[list(RGB)].to_numpy(dtype=float)
    expected = np.array([0.0, 0.0, 255.0], dtype=float)
    if not len(rgb_vals) or not np.array_equal(rgb_vals, np.broadcast_to(expected, rgb_vals.shape)):
        raise CalibrationStop(f"C3-v4 measurement RGB readback violated B255-only scope in {label}")


def _active_l3_provisional_reference(results: dict, *, stage: str | None = None) -> str | None:
    """Return C3-v3/C3-v4 L3-only candidate IR reference without mutating L2 qualification."""
    rev = results.get("calibration_revision")
    if (results.get("wallet_reconciled") is False
            or rev not in (C3_L3_REVISION, C3_V4_REVISION)
            or results.get("l1_certified") is not True
            or results.get("l2_evidence_certified") is not True
            or results.get("l2_ready") is not False
            or not _ready(results, "L1")):
        return None
    l2_cert = results.get("l2_certificate_summary", {})
    if (l2_cert.get("version") != C3_L2_CERT_VERSION
            or l2_cert.get("acquisition_complete") is not True
            or l2_cert.get("original_gate_passed") is not False
            or l2_cert.get("qualified_reference") is not None
            or l2_cert.get("l2_ready") is not False
            or l2_cert.get("candidate_reference") != "ir_3_branch_aware"
            or l2_cert.get("eligible_for_l3_transfer_check") is not True
            or l2_cert.get("authorized_child_revision") != C3_L3_REVISION
            or l2_cert.get("authorized_child_blocks") != ["L3"]):
        return None
    fit = results.get("L2", {})
    recipes = results.get("recipes") or ()
    if (fit.get("qualified_reference") is not None
            or list(recipes) != list(DC_CANDIDATES)
            or not isinstance(fit.get("dark_floor"), dict)
            or not isinstance(fit.get("theta_0_ir_deg_by_level"), dict)
            or not isinstance(fit.get("f_cal_by_branch"), dict)):
        return None
    for level in recipes:
        key = str(level)
        if (key not in fit["theta_0_ir_deg_by_level"]
                or set(fit["f_cal_by_branch"].get(key, {})) != {"pos", "neg"}):
            return None
    if rev == C3_V4_REVISION:
        if (results.get("l2_transfer_certified") is not True
                or results.get("c3_v3_entry_check_passed") is not False):
            return None
        tr_cert = results.get("transfer_certificate_summary", {})
        if (tr_cert.get("version") != C3_L2_TRANSFER_CERT_VERSION
                or tr_cert.get("l2_acquired") is not True
                or tr_cert.get("original_l2_gate_passed") is not False
                or tr_cert.get("l2_ready") is not False
                or tr_cert.get("qualified_reference") is not None
                or tr_cert.get("c3_v3_entry_acquired") is not True
                or tr_cert.get("c3_v3_entry_check_passed") is not False
                or tr_cert.get("c3_v3_diagnostics_acquired") is not False
                or tr_cert.get("retroactive_l2_qualification_mutation") is not False
                or tr_cert.get("candidate_reference") != "ir_3_branch_aware"
                or tr_cert.get("eligible_for_b255_l3_transfer_check") is not True
                or tr_cert.get("authorized_child_revision") != C3_V4_REVISION
                or tr_cert.get("authorized_child_blocks") != ["L3"]
                or tr_cert.get("authorized_illumination") != "B255"):
            return None
        l3_state = results.get("L3")
        if stage in ("preflight", "l3_b255_entry_check"):
            if isinstance(l3_state, dict) and (
                l3_state.get("c3_v3_entry_check_passed") is not False
                or l3_state.get("b255_entry_passed") is False
            ):
                return None
            return "ir_3_branch_aware"
        # Fail closed on absent or False b255_entry_passed for diagnostic passes or generic L3 lookup.
        if (not isinstance(l3_state, dict)
                or l3_state.get("c3_v3_entry_check_passed") is not False
                or "b255_entry_passed" not in l3_state
                or l3_state.get("b255_entry_passed") is not True
                or l3_state.get("b255_entry_check", {}).get("passed") is not True):
            return None
    return "ir_3_branch_aware"


def _effective_reference(results: dict, *, block: str | None = None, stage: str | None = None) -> str | None:
    """Resolve either a qualified L2 reference or C3-v3/C3-v4's L3-only provisional IR reference."""
    if results.get("calibration_revision") == C3_V5_REVISION:
        return None
    fit = results.get("L2", {})
    qualified = fit.get("qualified_reference")
    rev = results.get("calibration_revision")
    if rev in (C3_L3_REVISION, C3_V4_REVISION):
        if qualified is not None:
            return None
        return _active_l3_provisional_reference(results, stage=stage) if block == "L3" else None
    if qualified in ("ir_3_fixed", "ir_3_branch_aware", "vis_3_symmetric_fallback"):
        return qualified
    return None


def _check_raw_ir(r, rows, crossed, reference, *, label: str | None = None):
    """Match each raw IR value to its illumination and measured encoder branch."""
    fit = r.results["L2"]
    expected_ref = (
        None if reference
        else _effective_reference(r.results, block=getattr(r, "block", None), stage=label)
    )
    rev = r.results.get("calibration_revision")
    if rev in (C3_L3_REVISION, C3_V4_REVISION) and not reference:
        if expected_ref != "ir_3_branch_aware":
            raise CalibrationStop(f"Missing authorized {rev} provisional branch-aware IR reference")
    rgb = rows[list(RGB)]
    if rev == C3_V4_REVISION and not reference:
        _assert_c3_v4_b255_only_dataframe(label or "L3", rows)
    nominal_map = r.results["L1"].get("centered_nominal_signal", r.results["L1"]["nominal_signal"])
    scale = nominal_map[r.levels[-1]]
    supported = True
    allowed_levels = ("B255",) if (rev == C3_V4_REVISION and not reference) else tuple(r.levels)
    for level in allowed_levels:
        mask = rgb.eq(list(r._resolve_rgb(level))).all(axis=1)
        if not mask.any():
            continue
        groups = [mask]
        if expected_ref == "ir_3_branch_aware" or "f_cal_by_branch" in fit:
            if (str(level) not in fit.get("theta_0_ir_deg_by_level", {})
                    or set(fit.get("f_cal_by_branch", {}).get(str(level), {})) != {"pos", "neg"}):
                raise CalibrationStop("Incomplete branch-aware IR calibration")
            phase = fit["theta_0_ir_deg_by_level"][str(level)]
            positive = rows.angle_2_digital - rows.angle_1_digital - phase >= 0
            groups = [mask & positive, mask & ~positive]
        for group in groups:
            if not group.any():
                continue
            sample = rows.loc[group]
            knots = _reference_knots(fit, sample, level, expected_reference=expected_ref)
            if not _supported_ir(sample.ir_3.to_numpy(), knots):
                supported = False
            if reference and (group & crossed).any():
                _check_reference_rows(fit, rows.loc[group & crossed], 90, level, scale)
    return supported


def _dark_floor_source(r, label, rows, illuminated):
    grid = r.results.get("L1", {})
    fit = r.results.get("L2", {})
    if label == "sensitivity_grid" and (~illuminated).any():
        return rows.loc[~illuminated, OPTICAL_CHANNELS].max()
    if r.block != "L1" and "dark_floor" in fit:
        return fit["dark_floor"]
    if "dark_floor" in grid:
        return grid["dark_floor"]
    l0 = r.results.get("L0", {})
    if "dark" in l0:
        return l0["dark"]
    inherited = r.results.get("provenance_inherited", {})
    if "dc_dark_floor" in inherited:
        return inherited["dc_dark_floor"]
    raise CalibrationStop(f"Missing dark floor reference in {label}")


def _is_reference_held_out_label(label):
    return label in ("reference_held_out", "reference_held_out_-1", "reference_held_out_1")


def _check_operational_rows(r, label, rows, excluded):
    """Validate the raw batch before any operational discards or projections."""
    fit = r.results.get("L2", {})
    held_out = _is_reference_held_out_label(label)
    reference = held_out or label in ("reference_train", "randomized_switch_and_sham", "reference_dark")
    eff_ref = _effective_reference(r.results, block=getattr(r, "block", None), stage=label)
    rev = r.results.get("calibration_revision")
    if rev in (C3_L3_REVISION, C3_V4_REVISION) and getattr(r, "block", None) == "L3":
        if eff_ref != "ir_3_branch_aware":
            raise CalibrationStop(f"{rev} L3 requires an active provisional branch-aware IR reference for {label}")
    ir = ("f_cal" in fit if reference else
          r.block != "L1" and eff_ref in ("ir_3_fixed", "ir_3_branch_aware"))
    illuminated = rows[list(RGB)].ne(0).any(axis=1)
    # Only intentional +-90 deg extinction calibration cells (pol_2 == 0) and
    # private evaluator-only opposite-sign crossed remedy cells in L3 (pol_2 == 0)
    # are exempted from the operational floor check; active diagnostic probes
    # (pol_2 != 0, including ~85.8 deg adverse branches) are never exempted.
    cmd_center = 0. if label in ("malus_-1", "malus_1") else r.center
    calibration_extinction = (
        (held_out or label in ("malus_-1", "malus_1", "reference_train"))
        & rows.pol_2.eq(0)
        & ((rows.pol_1 - cmd_center).abs() >= 88)
    )
    remedy_crossed = (
        label.startswith("diagnostics_")
        & rows.pol_2.eq(0)
        & ((rows.pol_1 - cmd_center).abs() >= 85)
    )
    crossed = (calibration_extinction | remedy_crossed) & (
        (rows.angle_1_digital - rows.angle_2_digital - cmd_center).abs() >= 85
    )
    floor = _dark_floor_source(r, label, rows, illuminated)
    low = rows.loc[illuminated & ~crossed, OPTICAL_CHANNELS].le(pd.Series(floor)).any()
    high = _clipped(rows)
    unsupported = ir and not _check_raw_ir(r, rows, crossed, reference, label=label)
    if reference:
        _reference_headroom(fit, rows)
        fit["unsupported_reference_extrapolation"] |= unsupported
        fit["operational_low_clipped"] |= bool(low.any())
        fit["operational_vis_low_clipped"] |= any(low[c] for c in OPTICAL_CHANNELS if c.startswith("vis_"))
        fit["low_clipped"] = fit["operational_low_clipped"]
        fit["clipped"] = fit["high_clipped"] or fit["low_clipped"]

    # An unsupported fixed-IR replay can still test independent VIS when
    # every row remains available. No IR evaluator may use that replay.
    legacy_vis = reference and not r.branch_aware and not excluded
    if high or low.any() or (unsupported and not legacy_vis):
        if reference:
            fit.update(qualified_reference=None, fallback_validated=False)
            if fit["near_extinction_floor_rows"]["count"]:
                fit["max_prediction_error"] = fit["near_extinction_floor_rows"]["max_error_bound"]
        reason = "Headroom reached" if high else "Operational floor reached" if low.any() else "Unsupported IR reference"
        raise CalibrationStop(f"{reason} in {label}")


def _mean_bound(values):
    return float(abs(statistics.mean(values)) +
                 stats.t.ppf(.975, len(values)-1) * statistics.stdev(values) / math.sqrt(len(values)))


def _validate_branches(r, out, scale, nominal):
    """Score disjoint held-out cycles on both physical approaches."""
    grid = r.results["L1"]
    mode, d = grid["b_mode"], grid["imposed_deg"]
    requested_probe = float(r.probe_angle_deg)
    quantized_probe = _motor_angle(requested_probe)
    out.update(requested_probe_angle_deg=requested_probe,
               quantized_probe_angle_deg=quantized_probe)
    angles = sorted({0., -quantized_probe, quantized_probe, -45., 45., -d, d, -90., 90.})
    cycles = out["cycles"]
    # Reserve an independent settled tail. In particular m=4 must not
    # compare the first observation with a subset of itself.
    n = max(4, 2*r.m)
    first = int(r.rng.integers(2))
    prev_vis_rgb = (0, 0, 0)
    prev_vis_mode = NOMINAL
    prev_vis_pol = (r.center + angles[-1], 0.)
    vis_transitions = []
    plans = {}
    for direction in (-1, 1):
        if direction == -1:
            dir_plan = r.setup(0, angles[-1])
        else:
            if r.queue:
                r.last_rgb = None
                dir_plan = sets(**LIGHT_BASE, pol_2=0)
            else:
                dir_plan = []
        for i, angle in enumerate(sorted(angles, reverse=direction < 0)):
            p = r.center + angle
            dir_plan += sets(pol_1=p - direction*2) + sets(pol_1=p)
            approach_moved = True
            for j in r.rng.permutation(len(r.levels)).tolist():
                level = r.levels[j]
                order = ("AB", "BA")[(i+j+first+int(direction > 0)) % 2]
                cycles.append(dict(level=level, angle=angle, approach=direction, order=order))
                dir_plan += r.illuminate(level)
                next_rgb = r._resolve_rgb(level)
                next_pol = (p, 0.)
                for key in order:
                    det = NOMINAL if key == "A" else mode
                    trans = _classify_optical_transition(
                        prev_vis_rgb, prev_vis_mode, prev_vis_pol, next_rgb, det, next_pol,
                        approach_moved=approach_moved,
                    )
                    vis_transitions.append((level, angle, direction, key, det, trans))
                    dir_plan += _mode(det) + [measure(n)]
                    prev_vis_rgb, prev_vis_mode, prev_vis_pol = next_rgb, det, next_pol
                    approach_moved = False
        plans[direction] = dir_plan
    held_frames = [
        r.acquire(f"reference_held_out_{direction}", plans[direction])
        for direction in (-1, 1)
    ]
    rows = pd.concat(held_frames, ignore_index=True)
    runs = {}
    for i, cell in enumerate(cycles):
        cycle = rows.iloc[2*i*n:2*(i+1)*n]
        for j, key in enumerate(cell["order"]):
            runs[cell["level"], cell["angle"], cell["approach"], key] = cycle.iloc[j*n:(j+1)*n]
    vis_settling_cells = []
    for idx, (level, angle, approach, key, det, trans) in enumerate(vis_transitions):
        cell_rows = rows.iloc[idx*n:(idx+1)*n]
        dark_val = grid["dark_offsets"][_key(det)]
        tail_rows = cell_rows.vis_3.iloc[n//2:]
        tail_net = float(tail_rows.mean()) - dark_val
        row0_net = float(cell_rows.vis_3.iloc[0]) - dark_val
        row1_net = float(cell_rows.vis_3.iloc[1]) - dark_val
        vis_settling_cells.append(dict(
            level=level, mode=det, state_key=key, direction=approach, offset=angle,
            settled_tail_2_3_frames=len(tail_rows), settled_tail_2_3_net=tail_net,
            row0_net=row0_net, row1_net=row1_net,
            row0_minus_tail_2_3_counts=row0_net - tail_net,
            row1_minus_tail_2_3_counts=row1_net - tail_net,
            row0_vs_tail_2_3_frac=_four_frame_frac(row0_net - tail_net, tail_net),
            row1_vs_tail_2_3_frac=_four_frame_frac(row1_net - tail_net, tail_net),
            scaled_first_obs_vs_tail=(float(cell_rows.vis_3.iloc[:r.m].mean()) - float(tail_rows.mean())) / scale,
            **trans,
        ))
    out["public_vis_settling"] = dict(
        cells=vis_settling_cells,
        summary=_summarize_four_frame_settling(vis_settling_cells),
        max_abs_scaled_first_obs_vs_tail=max(abs(c["scaled_first_obs_vs_tail"]) for c in vis_settling_cells),
    )

    checks = out["held_out"] = []
    conditional = defaultdict(list)
    for cell in cycles:
        level, angle, approach = cell["level"], cell["angle"], cell["approach"]
        for key in "AB":
            run = runs[level, angle, approach, key]
            # A uses a disjoint nominal replicate. B has a contemporaneous
            # nominal partner on the same approach. Balance backlash below.
            partner = -approach if key == "A" else approach
            target = float(runs[level, angle, partner, "A"].vis_3.mean())
            branch = _encoder_branch(run, out["theta_0_ir_deg_by_level"][str(level)])
            knots = out["f_cal_by_branch"][str(level)][branch]
            first = _ir_error(run, knots, r.m, target, scale)
            tail = run.iloc[n//2:]
            settled = _ir_error(tail, knots, len(tail), target, scale)
            check = dict(**cell, mode=key, branch=branch, bias=first, first_obs_error=first,
                         first_row_errors=[_ir_error(run, knots, 1, target, scale)],
                         observation_errors=[first], max_error=abs(first),
                         settled_tail=tail.ir_3.tolist(), settled_bias=settled,
                         switch_transient=first-settled,
                         supported=_supported_ir(run.ir_3.to_numpy(), knots))
            checks.append(check)
            conditional[level, angle, key].append(check)

    # Resolve bias separately for every recipe, signed angle and detector
    # mode. Each individual observation still faces the prediction bound.
    cells = out["conditional_bias"] = []
    for (level, angle, key), pair in conditional.items():
        bias = statistics.mean(c["first_obs_error"] for c in pair)
        cells.append(dict(level=level, angle=angle, mode=key, bias=bias, first_obs_bias=bias,
                          settled_bias=statistics.mean(c["settled_bias"] for c in pair),
                          max_first_obs_error=max(c["max_error"] for c in pair),
                          switch_transient=statistics.mean(c["switch_transient"] for c in pair)))
    worst = max(abs(c["first_obs_bias"]) for c in cells)
    switch = max(abs(c["switch_transient"]) for c in cells)
    bound, biases = {}, {}
    for key in "AB":
        group = [c for c in checks if c["mode"] == key]
        biases[key] = statistics.mean(c["bias"] for c in group)
        bound[key] = _mean_bound([c["bias"] for c in group])
    observation = max(c["max_error"] for c in checks)
    error = max(out["near_extinction_floor_rows"]["max_error_bound"], observation)
    clipped = out["high_clipped"] or out["operational_low_clipped"]
    out.update(signed_angle_residuals=_signed_residuals(checks, d, probe_angle=quantized_probe),
               mode_bias=biases, cycle_bias_upper95=bound, max_conditional_bias=worst,
               max_first_row_error=max(abs(c["first_row_errors"][0]) for c in checks),
               max_first_obs_conditional_bias=worst, max_first_obs_error=observation,
               max_observation_error=observation, max_prediction_error=error,
               max_switch_transient=switch,
               clipped=clipped, low_clipped=out["operational_low_clipped"],
               audits=[], fallback_validated=False)
    if clipped or out["unsupported_reference_extrapolation"]:
        raise CalibrationStop("Clipping or unsupported branch-aware IR reference")
    if max(worst, switch, *bound.values()) < EPSILON_L/4 and error < EPSILON_L:
        out["qualified_reference"] = "ir_3_branch_aware"
    if r.guard.c3_l2_rev:
        out["fallback_skipped_reason"] = "suppressed_c3_v2_ir_only"
        if out["qualified_reference"] != "ir_3_branch_aware":
            raise CalibrationStop("Branch-aware IR reference failed qualification under C3-v2")
        return
    out["audits"], clean = _audit_challenge(r, mode, scale, out, nominal)
    out["fallback_validated"] = clean
    if out["qualified_reference"]:
        return
    if not clean:
        raise CalibrationStop("Neither physical reference passed")
    out["qualified_reference"] = "vis_3_symmetric_fallback"


def optical_reference(r: Pilot):
    levels, grid = r.levels, r.results["L1"]
    mode = grid["b_mode"]
    nominal = grid.get("centered_nominal_signal", grid["nominal_signal"])
    scale = nominal[levels[-1]]
    out = r.results["L2"] = dict(
        qualified_reference=None, epsilon_L=EPSILON_L, bias_threshold=EPSILON_L/4,
        reference_mode=r.results.get("reference_mode", "auto"), audits=[], fallback_validated=False,
        prediction_bound=EPSILON_L, flush_rows=2, wait_ms=150, cycles=[],
        near_extinction_floor_rows=dict(count=0, vis_3=0, ir_3=0, max_error_bound=0.),
        operational_low_clipped=False, operational_vis_low_clipped=False,
        high_clipped_channels=[], high_clipped=False, unsupported_reference_extrapolation=False)
    if r.guard.c3_l2_rev:
        out["fallback_skipped_reason"] = "suppressed_c3_v2_ir_only"
    if out["reference_mode"] == "vis_fallback":
        dark = r.acquire("reference_dark", r.setup(0) + [measure(12)])
        _set_reference_floor(r, out, dark.iloc[2:])
        out["audits"], clean = _audit_challenge(r, mode, scale, out, nominal)
        if not clean:
            raise CalibrationStop("Symmetric VIS fallback failed")
        out.update(qualified_reference="vis_3_symmetric_fallback", fallback_validated=True)
        return
    _reference_training(r, out)
    if r.branch_aware:
        _validate_branches(r, out, scale, nominal)
        return

    # Counterbalance approach and mode order. Each delivery starts on the
    # first post-command frame, including every detector switch and sham.
    d = grid["imposed_deg"]
    angles = sorted({0, -35, 35, -45, 45, -d, d, 90})
    plan = r.setup(0, angles[0])
    cycles = out["cycles"]
    first = int(r.rng.integers(2))
    n = max(4, r.m)
    for i, angle in enumerate(angles):
        for j in r.rng.permutation(len(levels)).tolist():
            level = levels[j]
            direction = (-1, 1)[(i+j+first) % 2]
            pattern = ("ABBA", "BAAB")[(i//2+j+first) % 2]
            cycles.append(dict(level=level, angle=angle, approach=direction, order=pattern))
            plan += sets(pol_1=r.center + angle - direction*2)
            for index, key in enumerate(pattern):
                plan += _mode(NOMINAL if key == "A" else mode)
                plan += r.delivery(level, angle, 0) if index == 0 else [measure(r.m)]
                if n > r.m:
                    plan += [measure(n - r.m)]
    rows = r.acquire("reference_held_out", plan)
    checks = []
    for i, cell in enumerate(cycles):
        cycle = rows.iloc[i*4*n:(i+1)*4*n]
        level = cell["level"]
        groups = {key: [cycle.iloc[j*n:(j+1)*n] for j, code in enumerate(cell["order"]) if code == key]
                  for key in "AB"}
        # For m>1 the scored window includes the settled tail. Cross-pair A
        # with the other nominal run to keep its visible target disjoint.
        targets = np.array([run.vis_3.iloc[2:].mean() for run in groups["A"]])
        knots = out["f_cal"][str(level)]
        for key, group in groups.items():
            target = targets[::-1] if r.m > 1 and key == "A" else np.full(2, targets.mean())
            residual, first_residual, settled = [], [], []
            for run, expected in zip(group, target, strict=True):
                residual.append(_ir_error(run, knots, r.m, expected, scale))
                first_residual.append(_ir_error(run, knots, 1, expected, scale))
                settled.append([_ir_error(run.iloc[i:i+1], knots, 1, expected, scale)
                                for i in range(2, len(run))])
            residual, first_residual, settled = map(np.asarray, (residual, first_residual, settled))
            transient = residual - settled.mean(axis=1)
            supported = all(_supported_ir(run.ir_3.to_numpy(), knots) for run in group)
            checks.append(dict(**cell, mode=key, first_row_errors=first_residual.tolist(),
                               observation_errors=residual.tolist(),
                               bias=float(residual.mean()), settled_bias=float(settled.mean()),
                               max_switch_transient=float(abs(transient).max()),
                               max_error=float(max(abs(residual).max(), abs(settled).max())),
                               supported=bool(supported)))
    out["held_out"] = checks
    out["signed_angle_residuals"] = _signed_residuals(checks, d)
    # Retain the completed IR diagnostic even when a separate fallback
    # challenge cannot be admitted inside the remaining reservation.
    worst = max(max(abs(c["bias"]), abs(c["settled_bias"])) for c in checks)
    out["max_conditional_bias"] = worst
    audits, clean = _audit_challenge(r, mode, scale, out, nominal)
    # An isolated IR failure may use the independent VIS fallback. Unsafe
    # visible readings elsewhere in the challenge invalidate that path too.
    clean = clean and not out["operational_vis_low_clipped"] and not (
        set(out["high_clipped_channels"]) - {"ir_3"})
    biases = {key: statistics.mean(c["bias"] for c in checks if c["mode"] == key) for key in "AB"}
    first_error = max(abs(e) for c in checks for e in c["first_row_errors"])
    observation_error = max(abs(e) for c in checks for e in c["observation_errors"])
    switch_error = max(c["max_switch_transient"] for c in checks)
    max_error = max(out["near_extinction_floor_rows"]["max_error_bound"],
                    max(c["max_error"] for c in checks))
    # Conservative engineering screen on cycle means, never on pooled frames.
    bias_bounds = {}
    for key in "AB":
        values = [c["bias"] for c in checks if c["mode"] == key]
        bias_bounds[key] = float(abs(biases[key]) + stats.t.ppf(.975, len(values)-1) * stats.sem(values))
    clipped = out["high_clipped"] or out["operational_low_clipped"]
    qualified = (not clipped and not out["unsupported_reference_extrapolation"]
                 and max(bias_bounds.values()) < EPSILON_L/4
                 and max(worst, switch_error) < EPSILON_L/4 and max_error < EPSILON_L)
    reference = "ir_3_fixed" if qualified else "vis_3_symmetric_fallback" if clean else None
    out.update(mode_bias=biases, cycle_bias_upper95=bias_bounds, max_conditional_bias=worst,
               max_first_row_error=first_error, max_observation_error=observation_error,
               max_switch_transient=switch_error,
               max_prediction_error=max_error, clipped=clipped,
               low_clipped=out["operational_low_clipped"], audits=audits,
               fallback_validated=clean, qualified_reference=reference)
    if reference is None:
        raise CalibrationStop("Neither physical reference passed")


def _reference(rows, fit, level, m=1, *, effective_reference=None):
    ref_kind = effective_reference if effective_reference is not None else fit.get("qualified_reference")
    if ref_kind == "vis_3_symmetric_fallback":
        return _visible_reference(rows, m)
    if effective_reference is not None and ref_kind not in ("ir_3_fixed", "ir_3_branch_aware"):
        raise CalibrationStop("Missing qualified or provisional IR reference")
    knots = _reference_knots(fit, rows.iloc[:m], level, expected_reference=ref_kind)
    reference, supported = _first_ir_reference(rows, knots, m)
    if not supported:
        raise CalibrationStop("Reference outside calibrated support")
    return reference


def _projection(rows, m=1):
    # Encoder, time, source and reference remain in private custody.
    return rows.vis_3.to_numpy().reshape(-1, m).mean(axis=1).tolist()


def _separation(trials, feature):
    """First-pass centroids tested on fresh opposite-approach realizations."""
    centers = {t["state"]: np.atleast_1d(t[feature]) for t in trials if t["pass"] == 0}
    hits = {}
    for t in trials:
        if t["pass"] == 1:
            distances = {s: np.linalg.norm(x - t[feature]) for s, x in centers.items()}
            guess = min(distances, key=distances.get)
            # Reversing the known operating move exchanges the two angular
            # hypotheses. Neither the test label nor private telemetry enters.
            if feature in ("ordinary", "micro"):
                guess = {"A+": "A-", "A-": "A+"}.get(guess, guess)
            hits[t["state"]] = guess
    gaps = [np.linalg.norm(centers[a] - centers[b]) for a in centers for b in centers if a != b]
    return dict(min_gap=float(min(gaps)), predictions=hits,
                accuracy=sum(s == guess for s, guess in hits.items()) / len(hits))


def _plan_illuminate(prev_rgb, level):
    rgb = (0, 0, 0) if (not isinstance(level, bool) and isinstance(level, (int, np.integer)) and int(level) == 0) else _recipe_rgb(level)
    changes = _rgb_transition(prev_rgb, rgb)
    if prev_rgb is not None:
        changes += [("set", name, value) for name, old, value in zip(RGB, prev_rgb, rgb) if old == value]
    return changes, rgb


def _plan_setup(center, prev_rgb, level, p=0., mode=NOMINAL):
    illum, next_rgb = _plan_illuminate(prev_rgb, level)
    return sets(**LIGHT_BASE) + illum + sets(pol_1=center + p, pol_2=0) + _mode(mode), next_rgb


def _build_l3_entry_check_plan(center: float, b_mode: tuple[int, int], phi: float, start_rgb):
    """Construct the exact 84-frame C3-v3 L3 conditioning and prospective transfer check."""
    p_target = center + phi
    plan, rgb = _plan_setup(center, start_rgb, "B255", 0., NOMINAL)
    plan += [measure(48)]
    prev_vis_rgb, prev_vis_mode, prev_vis_pol = rgb, NOMINAL, (center, 0.)
    bursts = []
    offset_cursor = 48
    schedule = (
        (-1, (("C255", "AB"), ("B255", "BA"))),
        (1, (("B255", "AB"), ("C255", "BA"))),
    )
    for approach, pairs in schedule:
        plan += sets(pol_1=p_target - approach * 2) + sets(pol_1=p_target)
        approach_moved = True
        for level, order in pairs:
            illum, rgb = _plan_illuminate(rgb, level)
            plan += illum
            next_pol = (p_target, 0.)
            for key in order:
                det = NOMINAL if key == "A" else tuple(b_mode)
                trans = _classify_optical_transition(
                    prev_vis_rgb, prev_vis_mode, prev_vis_pol, rgb, det, next_pol,
                    approach_moved=approach_moved,
                )
                plan += _mode(det) + [measure(4)]
                bursts.append(dict(
                    level=level, angle=phi, pol_1_deg=p_target, approach=approach,
                    mode=key, detector=list(det), start=offset_cursor, stop=offset_cursor + 4,
                    transition=trans,
                ))
                offset_cursor += 4
                prev_vis_rgb, prev_vis_mode, prev_vis_pol = rgb, det, next_pol
                approach_moved = False
    illum, rgb = _plan_illuminate(rgb, "B255")
    plan += illum + sets(pol_1=center, pol_2=0) + _mode(NOMINAL) + [measure(4)]
    layout = dict(
        conditioning_slice=(0, 48),
        targeted_slice=(48, 80),
        restoration_slice=(80, 84),
        total_frames=84,
        target_offset_deg=phi,
        target_pol_1_deg=p_target,
        bursts=bursts,
    )
    return plan, layout, rgb


def _build_l3_b255_entry_check_plan(center: float, b_mode: tuple[int, int], phi: float, start_rgb=None):
    """Construct the exact 44-frame C3-v4 B255-only private entry submission."""
    p_target = center + phi
    plan, rgb = _plan_setup(center, start_rgb, "B255", 0., NOMINAL)
    plan += [measure(24)]
    prev_vis_rgb, prev_vis_mode, prev_vis_pol = rgb, NOMINAL, (center, 0.)
    bursts = []
    offset_cursor = 24
    schedule = (
        (-1, "BA"),
        (1, "AB"),
    )
    for approach, order in schedule:
        plan += sets(pol_1=p_target - approach * 2) + sets(pol_1=p_target)
        approach_moved = True
        next_pol = (p_target, 0.)
        for key in order:
            det = NOMINAL if key == "A" else tuple(b_mode)
            trans = _classify_optical_transition(
                prev_vis_rgb, prev_vis_mode, prev_vis_pol, rgb, det, next_pol,
                approach_moved=approach_moved,
            )
            plan += _mode(det) + [measure(4)]
            bursts.append(dict(
                level="B255",
                angle=phi,
                pol_1_deg=p_target,
                approach=approach,
                mode=key,
                detector=list(det),
                start=offset_cursor,
                stop=offset_cursor + 4,
                transition=trans,
            ))
            offset_cursor += 4
            prev_vis_rgb, prev_vis_mode, prev_vis_pol = rgb, det, next_pol
            approach_moved = False
    plan += sets(pol_1=center, pol_2=0) + _mode(NOMINAL) + [measure(4)]
    layout = dict(
        conditioning_slice=(0, 24),
        conditioning_scored_slice=(20, 24),
        targeted_slice=(24, 40),
        restoration_slice=(40, 44),
        total_frames=44,
        target_offset_deg=phi,
        target_pol_1_deg=p_target,
        pol_1_center_deg=center,
        b_mode=list(b_mode),
        bursts=bursts,
    )
    return plan, layout, rgb


def _build_l3_diagnostic_pass_plan(
    r: Pilot, *, center: float, mid, m: int, phi: float, ordinary_phi: float | None = None,
    d: float, bound: float, b_mode: tuple[int, int], fallback: bool, direction: int,
    states: list[str], start_rgb
):
    """Build one 64-frame (at m=1, IR ref) L3 diagnostic pass without mutating Pilot state."""
    ord_angle = phi if ordinary_phi is None else ordinary_phi
    offsets = {"A+": d, "A-": -d, "B": 0, "sham": 0}
    plan, orders = [], []
    rgb = start_rgb
    for state, following in zip(states, states[1:] + ["sham"], strict=True):
        offset = offsets[state]
        det = tuple(b_mode) if state == "B" else NOMINAL
        if isinstance(mid, str):
            setup_cmds, rgb = _plan_setup(center, rgb, mid, offset - direction * 5, det)
        else:
            spectrum = r.results["L0"]["selected_spectrum"]
            next_rgb = _recipe_rgb(mid, spectrum)
            changes = _rgb_transition(rgb, next_rgb)
            if rgb is not None:
                changes += [("set", name, val) for name, old, val in zip(RGB, rgb, next_rgb) if old == val]
            rgb = next_rgb
            setup_cmds = sets(**LIGHT_BASE) + changes + sets(pol_1=center + offset - direction * 5, pol_2=0) + _mode(det)
        plan += setup_cmds
        p = center + offset
        plan += sets(pol_1=p) + [measure(4 * m)]
        plan += sets(pol_2=ord_angle * direction) + [measure(m)]
        plan += sets(pol_2=0, pol_1=p + 2 * direction) + [measure(m)]
        plan += sets(pol_1=p) + [measure()]
        for angle in (phi, 0):
            plan += sets(pol_2=angle) + [measure(m if angle else 1)]
        plan += [measure()]
        for angle in (phi, -phi, 0):
            plan += sets(pol_2=angle) + [measure(m if angle else 1)]
        actions = {"A+": -bound, "A-": bound, "B": 0}
        order = ("B", "A+", "A-") if offsets[following] > offset else ("B", "A-", "A+")
        orders.append(order)
        for label in order:
            plan += sets(pol_1=p + actions[label]) + [measure(m)]
            if fallback:
                plan += _audit(det, m)
    return plan, orders, rgb


def _admit_l3_remaining_schedule(r: Pilot, out: dict, stage: str, current_label: str, pending_plans: list[tuple[str, list]]):
    """Dynamically reprice current + all remaining L3 submissions + 6 s cleanup before dispatch."""
    pos = r.positions.copy()
    estimates = {}
    for label, raw_plan in pending_plans:
        op_plan, _ = r._operational_plan(raw_plan)
        est_s, pos = r._estimate(op_plan, initial_positions=pos)
        estimates[label] = float(est_s)
    total_est = float(sum(estimates.values()))
    rem_s = float(r.remaining())
    below_watchdog = all(est < HTTP_TIMEOUT_S for est in estimates.values())
    fits_all = bool(below_watchdog and r.guard.fits(rem_s, total_est))
    admission = dict(
        stage=stage,
        current_label=current_label,
        remaining_s=rem_s,
        cleanup_margin_s=float(r.guard.cleanup_margin),
        sdk_watchdog_timeout_s=HTTP_TIMEOUT_S,
        t_request_s=float(r.t_request),
        t_frame_no_intervention_s=float(r.t_frame),
        t_frame_intervention_s=(float(r.t_intervention_frame) if r.t_intervention_frame is not None else None),
        t_motion_per_deg_s=float(r.t_motion_per_deg),
        pending_estimates_s=estimates,
        total_remaining_estimate_s=total_est,
        projected_post_cleanup_margin_s=float(rem_s - total_est - r.guard.cleanup_margin),
        all_pending_below_watchdog=below_watchdog,
        fits_remaining_schedule=fits_all,
    )
    out.setdefault("schedule_admissions", []).append(admission)
    r.custody.log("l3_schedule_admission", block=r.block, **admission)
    if not below_watchdog:
        r._pending_l3_tail_estimate_s = 0.0
        raise BudgetStop(f"Planned L3 submission in {stage} exceeds 60 s SDK watchdog")
    if not fits_all:
        r._pending_l3_tail_estimate_s = 0.0
        raise BudgetStop(f"Insufficient remaining session time for L3 schedule at {current_label} plus cleanup")
    r._pending_l3_tail_estimate_s = max(0.0, float(total_est - estimates.get(current_label, 0.0)))
    return admission


def _evaluate_l3_entry_check(
    r: Pilot, batch: pd.DataFrame, layout: dict, grid: dict, fit: dict, phi: float, ref_scale: float
) -> dict:
    """Evaluate the 84-frame C3-v3 prospective transfer check without refitting or retries."""
    if len(batch) != 84:
        raise CalibrationStop("Incomplete L3 entry check reply")
    if not np.allclose(batch.pol_2.to_numpy(dtype=float), 0.0, rtol=0., atol=POL_READBACK_ATOL_DEG):
        raise CalibrationStop("L3 entry check requires pol_2 == 0 across all 84 frames")
    cond_start, cond_stop = layout.get("conditioning_slice", (0, 48))
    rest_start, rest_stop = layout.get("restoration_slice", (80, 84))
    if (cond_start, cond_stop) != (0, 48) or (rest_start, rest_stop) != (80, 84):
        raise CalibrationStop("Invalid L3 entry check conditioning or restoration slice")
    cond_rows = batch.iloc[cond_start:cond_stop]
    rest_rows = batch.iloc[rest_start:rest_stop]
    runs = {}
    settling_cells = []
    for info in layout["bursts"]:
        cell_rows = batch.iloc[info["start"]:info["stop"]]
        runs[info["level"], info["approach"], info["mode"]] = cell_rows
        det_tuple = tuple(info["detector"])
        dark_val = grid["dark_offsets"][_key(det_tuple)]
        tail_rows = cell_rows.vis_3.iloc[2:]
        tail_net = float(tail_rows.mean()) - dark_val
        row0_net = float(cell_rows.vis_3.iloc[0]) - dark_val
        row1_net = float(cell_rows.vis_3.iloc[1]) - dark_val
        settling_cells.append(dict(
            level=info["level"], mode=list(det_tuple), state_key=info["mode"],
            direction=info["approach"], offset=phi,
            settled_tail_2_3_frames=len(tail_rows), settled_tail_2_3_net=tail_net,
            row0_net=row0_net, row1_net=row1_net,
            row0_minus_tail_2_3_counts=row0_net - tail_net,
            row1_minus_tail_2_3_counts=row1_net - tail_net,
            row0_vs_tail_2_3_frac=_four_frame_frac(row0_net - tail_net, tail_net),
            row1_vs_tail_2_3_frac=_four_frame_frac(row1_net - tail_net, tail_net),
            scaled_first_obs_vs_tail=(float(cell_rows.vis_3.iloc[:r.m].mean()) - float(tail_rows.mean())) / ref_scale,
            **info["transition"],
        ))

    burst_checks = []
    by_cell = defaultdict(list)
    all_supported = True
    for info in layout["bursts"]:
        level, approach, key = info["level"], info["approach"], info["mode"]
        run = runs[level, approach, key]
        partner = -approach if key == "A" else approach
        target = float(runs[level, partner, "A"].vis_3.mean())
        phase = fit["theta_0_ir_deg_by_level"][str(level)]
        branch = _encoder_branch(run, phase)
        knots = fit["f_cal_by_branch"][str(level)][branch]
        first_val, first_ok = _first_ir_reference(run, knots, r.m)
        tail = run.iloc[2:]
        settled_val, settled_ok = _first_ir_reference(tail, knots, len(tail))
        raw_ok = _supported_ir(run.ir_3.to_numpy(), knots)
        supported = bool(first_ok and settled_ok and raw_ok)
        all_supported = all_supported and supported
        first_err = _ir_error(run, knots, r.m, target, ref_scale)
        settled_err = _ir_error(tail, knots, len(tail), target, ref_scale)
        transient = first_err - settled_err
        rec = dict(
            level=level, angle=phi, pol_1_deg=info["pol_1_deg"], approach=approach,
            mode=key, branch=branch, supported=supported,
            target_nominal_vis_3=target,
            first_ir_pred_vis_3=first_val,
            settled_ir_pred_vis_3=settled_val,
            first_obs_error=first_err,
            settled_error=settled_err,
            settled_bias=settled_err,
            switch_transient=transient,
            max_abs_error=max(abs(first_err), abs(settled_err)),
        )
        burst_checks.append(rec)
        by_cell[level, key].append(rec)

    b255_phase = fit["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = fit["f_cal_by_branch"]["B255"]
    cond_tail_start = cond_stop - 4
    for warm_idx in range(cond_start, cond_tail_start):
        warm_df = batch.iloc[warm_idx:warm_idx + 1]
        warm_branch = _encoder_branch(warm_df, b255_phase)
        warm_knots = b255_branches[warm_branch]
        all_supported = all_supported and bool(_supported_ir(warm_df.ir_3.to_numpy(), warm_knots))

    def _score_nominal_b255_frame(row_idx: int, segment: str) -> dict:
        row_df = batch.iloc[row_idx:row_idx + 1]
        branch = _encoder_branch(row_df, b255_phase)
        knots = b255_branches[branch]
        ir_pred, pred_ok = _first_ir_reference(row_df, knots, 1)
        raw_ok = _supported_ir(row_df.ir_3.to_numpy(), knots)
        supported = bool(pred_ok and raw_ok)
        obs_vis = float(row_df.vis_3.iloc[0])
        signed_err = float(_ir_error(row_df, knots, 1, obs_vis, ref_scale))
        abs_err = float(abs(signed_err))
        return dict(
            segment=segment,
            row=int(row_idx),
            level="B255",
            mode="A",
            branch=branch,
            supported=supported,
            ir_3=float(row_df.ir_3.iloc[0]),
            nominal_vis_3=obs_vis,
            ir_pred_vis_3=ir_pred,
            signed_error=signed_err,
            error=signed_err,
            abs_error=abs_err,
            passed=bool(supported and abs_err < EPSILON_L),
        )

    conditioning_tail_checks = [
        _score_nominal_b255_frame(idx, "conditioning_tail")
        for idx in range(cond_tail_start, cond_stop)
    ]
    restoration_checks = [
        _score_nominal_b255_frame(idx, "restoration")
        for idx in range(rest_start, rest_stop)
    ]
    all_supported = (
        all_supported
        and all(c["supported"] for c in conditioning_tail_checks)
        and all(c["supported"] for c in restoration_checks)
    )
    max_cond_tail_abs = max(c["abs_error"] for c in conditioning_tail_checks)
    max_rest_abs = max(c["abs_error"] for c in restoration_checks)
    cond_tail_passed = bool(
        len(conditioning_tail_checks) == 4
        and all(c["passed"] for c in conditioning_tail_checks)
        and max_cond_tail_abs < EPSILON_L
    )
    rest_passed = bool(
        len(restoration_checks) == 4
        and all(c["passed"] for c in restoration_checks)
        and max_rest_abs < EPSILON_L
    )

    cell_summaries = {}
    for (level, key), pair in by_cell.items():
        cell_summaries[f"{level}_{key}"] = dict(
            level=level,
            angle=phi,
            mode=key,
            replicates=len(pair),
            mean_first_obs_bias=statistics.mean(c["first_obs_error"] for c in pair),
            mean_settled_bias=statistics.mean(c["settled_error"] for c in pair),
            mean_switch_transient=statistics.mean(c["switch_transient"] for c in pair),
            max_first_obs_abs_error=max(abs(c["first_obs_error"]) for c in pair),
            max_settled_abs_error=max(abs(c["settled_error"]) for c in pair),
        )

    max_first_abs = max(abs(c["first_obs_error"]) for c in burst_checks)
    max_settled_abs = max(abs(c["settled_error"]) for c in burst_checks)
    b255_a_bias = cell_summaries["B255_A"]["mean_first_obs_bias"]
    c255_b_transient = cell_summaries["C255_B"]["mean_switch_transient"]

    cond_ir1 = cond_rows.ir_1.to_numpy(dtype=float)
    cond_vis1 = cond_rows.vis_1.to_numpy(dtype=float)
    cond_ratios = cond_vis1 / cond_ir1 if (cond_ir1 > 0).all() else None
    cond_first8 = float(np.mean(cond_ratios[:8])) if cond_ratios is not None else None
    cond_last8 = float(np.mean(cond_ratios[-8:])) if cond_ratios is not None else None

    gate_checks = dict(
        all_rows_ir_supported=bool(all_supported),
        conditioning_tail_4_abs_error_lt_0_040=bool(cond_tail_passed),
        max_first_obs_abs_error_lt_0_040=bool(max_first_abs < EPSILON_L),
        max_settled_abs_error_lt_0_040=bool(max_settled_abs < EPSILON_L),
        restoration_4_abs_error_lt_0_040=bool(rest_passed),
        b255_nominal_mean_first_obs_bias_lt_0_010=bool(abs(b255_a_bias) < EPSILON_L / 4),
        c255_reduced_mean_switch_transient_lt_0_010=bool(abs(c255_b_transient) < EPSILON_L / 4),
    )
    failed_checks = [name for name, ok in gate_checks.items() if not ok]
    return dict(
        passed=not failed_checks,
        failed_checks=failed_checks,
        gate_checks=gate_checks,
        total_frames=84,
        conditioning_frames=48,
        targeted_frames=32,
        restoration_frames=4,
        target_offset_deg=phi,
        target_pol_1_deg=layout["target_pol_1_deg"],
        pol_2_deg=0.0,
        reference_scale_counts=ref_scale,
        epsilon_L=EPSILON_L,
        bias_threshold=EPSILON_L / 4,
        max_conditioning_tail_abs_error=max_cond_tail_abs,
        max_first_obs_abs_error=max_first_abs,
        max_settled_abs_error=max_settled_abs,
        max_restoration_abs_error=max_rest_abs,
        conditioning_tail_passed=cond_tail_passed,
        restoration_passed=rest_passed,
        b255_nominal_mean_first_obs_bias=b255_a_bias,
        c255_reduced_mean_switch_transient=c255_b_transient,
        conditioning_tail_checks=conditioning_tail_checks,
        restoration_checks=restoration_checks,
        conditioning_summary=dict(
            recipe="B255",
            frames=48,
            mean_vis_3=float(cond_rows.vis_3.mean()),
            mean_ir_3=float(cond_rows.ir_3.mean()),
            first_8_vis_1_over_ir_1=cond_first8,
            last_8_vis_1_over_ir_1=cond_last8,
            rel_shift_last8_vs_first8=(
                float((cond_last8 - cond_first8) / cond_first8)
                if cond_first8 and cond_last8 is not None else None
            ),
            tail_rows=[c["row"] for c in conditioning_tail_checks],
            tail_abs_errors=[c["abs_error"] for c in conditioning_tail_checks],
            max_tail_abs_error=max_cond_tail_abs,
            tail_passed=cond_tail_passed,
        ),
        restoration_summary=dict(
            recipe="B255",
            frames=4,
            mean_vis_3=float(rest_rows.vis_3.mean()),
            mean_ir_3=float(rest_rows.ir_3.mean()),
            rows=[c["row"] for c in restoration_checks],
            abs_errors=[c["abs_error"] for c in restoration_checks],
            max_abs_error=max_rest_abs,
            passed=rest_passed,
        ),
        burst_checks=burst_checks,
        cell_summaries=cell_summaries,
        public_vis_settling=dict(
            cells=settling_cells,
            summary=_summarize_four_frame_settling(settling_cells),
            max_abs_scaled_first_obs_vs_tail=max(abs(c["scaled_first_obs_vs_tail"]) for c in settling_cells),
        ),
        upstream_spectral_sections=_summarize_upstream_spectral_ratios(
            [
                ("conditioning", cond_rows),
                ("approach_-1", batch.iloc[48:64]),
                ("approach_1", batch.iloc[64:80]),
                ("restoration", rest_rows),
            ],
            r.levels,
        ),
        retroactive_l2_qualification_mutation=False,
    )


def _evaluate_l3_b255_entry_check(
    r: Pilot, batch: pd.DataFrame, layout: dict, grid: dict, fit: dict, phi: float, ref_scale: float
) -> dict:
    """Evaluate the 44-frame C3-v4 B255-only private entry check without refitting or C255 imputation."""
    if len(batch) != 44:
        raise CalibrationStop("Incomplete C3-v4 B255 entry check reply")
    _assert_c3_v4_b255_only_dataframe("l3_b255_entry_check", batch)
    required_cols = [
        *OPTICAL_CHANNELS, "angle_1", "angle_1_digital", "angle_2_digital",
        *RGB, "pol_1", "pol_2", "diode_vis_3", "t_vis_3", "timestamp",
    ]
    if (not set(required_cols).issubset(batch)
            or not all(pd.api.types.is_numeric_dtype(batch[k]) for k in required_cols)
            or not np.isfinite(batch[required_cols].to_numpy(dtype=float, na_value=np.nan)).all()):
        raise CalibrationStop("Non-numeric or non-finite values in C3-v4 B255 entry check")
    ts = batch.timestamp.to_numpy(dtype=float)
    if not np.all(np.diff(ts) > 0):
        raise CalibrationStop("Non-monotonic timestamps in C3-v4 B255 entry check")
    if not np.allclose(batch.pol_2.to_numpy(dtype=float), 0.0, rtol=0., atol=POL_READBACK_ATOL_DEG):
        raise CalibrationStop("C3-v4 B255 entry check requires pol_2 == 0 across all 44 frames")

    cond_start, cond_stop = layout.get("conditioning_slice", (0, 24))
    cond_score_start, cond_score_stop = layout.get("conditioning_scored_slice", (20, 24))
    targ_start, targ_stop = layout.get("targeted_slice", (24, 40))
    rest_start, rest_stop = layout.get("restoration_slice", (40, 44))
    if ((cond_start, cond_stop) != (0, 24)
            or (cond_score_start, cond_score_stop) != (20, 24)
            or (targ_start, targ_stop) != (24, 40)
            or (rest_start, rest_stop) != (40, 44)
            or len(layout.get("bursts", ())) != 4):
        raise CalibrationStop("Invalid C3-v4 B255 entry check slice layout")

    center = float(layout.get("pol_1_center_deg", r.center))
    p_target = float(layout["target_pol_1_deg"])
    floor = fit.get("dark_floor", grid.get("dark_floor", {}))
    if not set(OPTICAL_CHANNELS).issubset(floor):
        raise CalibrationStop("Missing six-channel dark floor in C3-v4 B255 entry check")
    if _clipped(batch) or batch[OPTICAL_CHANNELS].le(pd.Series(floor)[OPTICAL_CHANNELS]).any().any():
        raise CalibrationStop("Operational bounds violated in C3-v4 B255 entry check")

    cond_rows = batch.iloc[cond_start:cond_stop]
    rest_rows = batch.iloc[rest_start:rest_stop]
    for seg_rows, exp_pol1, exp_det in (
        (cond_rows, center, NOMINAL),
        (rest_rows, center, NOMINAL),
    ):
        if (not np.allclose(seg_rows.pol_1.to_numpy(dtype=float), exp_pol1, rtol=0., atol=POL_READBACK_ATOL_DEG)
                or not (seg_rows.diode_vis_3.to_numpy(dtype=float) == exp_det[0]).all()
                or not (seg_rows.t_vis_3.to_numpy(dtype=float) == exp_det[1]).all()):
            raise CalibrationStop("Centered segment readback mismatch in C3-v4 B255 entry check")

    runs = {}
    settling_cells = []
    for info in layout["bursts"]:
        if info["level"] != "B255":
            raise CalibrationStop("C3-v4 B255 entry check forbids non-B255 burst metadata")
        cell_rows = batch.iloc[info["start"]:info["stop"]]
        det_tuple = tuple(info["detector"])
        if (len(cell_rows) != 4
                or not np.allclose(cell_rows.pol_1.to_numpy(dtype=float), p_target, rtol=0., atol=POL_READBACK_ATOL_DEG)
                or not (cell_rows.diode_vis_3.to_numpy(dtype=float) == det_tuple[0]).all()
                or not (cell_rows.t_vis_3.to_numpy(dtype=float) == det_tuple[1]).all()):
            raise CalibrationStop("Targeted burst readback mismatch in C3-v4 B255 entry check")
        runs[info["level"], info["approach"], info["mode"]] = cell_rows
        dark_val = grid["dark_offsets"][_key(det_tuple)]
        tail_rows = cell_rows.vis_3.iloc[2:]
        tail_net = float(tail_rows.mean()) - dark_val
        row0_net = float(cell_rows.vis_3.iloc[0]) - dark_val
        row1_net = float(cell_rows.vis_3.iloc[1]) - dark_val
        settling_cells.append(dict(
            level="B255",
            mode=list(det_tuple),
            state_key=info["mode"],
            direction=info["approach"],
            offset=phi,
            settled_tail_2_3_frames=len(tail_rows),
            settled_tail_2_3_net=tail_net,
            row0_net=row0_net,
            row1_net=row1_net,
            row0_minus_tail_2_3_counts=row0_net - tail_net,
            row1_minus_tail_2_3_counts=row1_net - tail_net,
            row0_vs_tail_2_3_frac=_four_frame_frac(row0_net - tail_net, tail_net),
            row1_vs_tail_2_3_frac=_four_frame_frac(row1_net - tail_net, tail_net),
            scaled_first_obs_vs_tail=(float(cell_rows.vis_3.iloc[:r.m].mean()) - float(tail_rows.mean())) / ref_scale,
            **info["transition"],
        ))

    b255_phase = fit["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = fit["f_cal_by_branch"]["B255"]
    all_supported = True
    for warm_idx in range(cond_start, cond_score_start):
        warm_df = batch.iloc[warm_idx:warm_idx + 1]
        warm_branch = _encoder_branch(warm_df, b255_phase)
        warm_knots = b255_branches[warm_branch]
        all_supported = all_supported and bool(_supported_ir(warm_df.ir_3.to_numpy(), warm_knots))

    burst_checks = []
    by_cell = defaultdict(list)
    for info in layout["bursts"]:
        level, approach, key = info["level"], info["approach"], info["mode"]
        run = runs[level, approach, key]
        partner = -approach if key == "A" else approach
        target = float(runs[level, partner, "A"].vis_3.mean())
        branch = _encoder_branch(run, b255_phase)
        knots = b255_branches[branch]
        first_val, first_ok = _first_ir_reference(run, knots, r.m)
        tail = run.iloc[2:]
        settled_val, settled_ok = _first_ir_reference(tail, knots, len(tail))
        raw_ok = _supported_ir(run.ir_3.to_numpy(), knots)
        supported = bool(first_ok and settled_ok and raw_ok)
        all_supported = all_supported and supported
        first_err = float(_ir_error(run, knots, r.m, target, ref_scale))
        settled_err = float(_ir_error(tail, knots, len(tail), target, ref_scale))
        first_minus_tail = float(first_err - settled_err)
        first_passed = bool(supported and math.isfinite(first_err) and abs(first_err) < EPSILON_L)
        settled_passed = bool(supported and math.isfinite(settled_err) and abs(settled_err) < EPSILON_L)
        rec = dict(
            level="B255",
            angle=phi,
            pol_1_deg=info["pol_1_deg"],
            approach=int(approach),
            mode=key,
            rows=[int(info["start"]), int(info["stop"])],
            branch=branch,
            supported=supported,
            target_nominal_vis_3=target,
            first_ir_pred_vis_3=first_val,
            settled_ir_pred_vis_3=settled_val,
            first_obs_error=first_err,
            settled_error=settled_err,
            settled_bias=settled_err,
            first_minus_tail=first_minus_tail,
            switch_transient=first_minus_tail,
            max_abs_error=max(abs(first_err), abs(settled_err)),
            first_passed=first_passed,
            settled_passed=settled_passed,
        )
        burst_checks.append(rec)
        by_cell[level, key].append(rec)

    def _score_nominal_b255_frame(row_idx: int, segment: str) -> dict:
        row_df = batch.iloc[row_idx:row_idx + 1]
        branch = _encoder_branch(row_df, b255_phase)
        knots = b255_branches[branch]
        ir_pred, pred_ok = _first_ir_reference(row_df, knots, 1)
        raw_ok = _supported_ir(row_df.ir_3.to_numpy(), knots)
        supported = bool(pred_ok and raw_ok)
        obs_vis = float(row_df.vis_3.iloc[0])
        signed_err = float(_ir_error(row_df, knots, 1, obs_vis, ref_scale))
        abs_err = float(abs(signed_err))
        return dict(
            segment=segment,
            row=int(row_idx),
            level="B255",
            mode="A",
            branch=branch,
            supported=supported,
            ir_3=float(row_df.ir_3.iloc[0]),
            nominal_vis_3=obs_vis,
            ir_pred_vis_3=ir_pred,
            signed_error=signed_err,
            error=signed_err,
            abs_error=abs_err,
            passed=bool(supported and math.isfinite(abs_err) and abs_err < EPSILON_L),
        )

    conditioning_tail_checks = [
        _score_nominal_b255_frame(idx, "conditioning_tail")
        for idx in range(cond_score_start, cond_score_stop)
    ]
    restoration_checks = [
        _score_nominal_b255_frame(idx, "restoration")
        for idx in range(rest_start, rest_stop)
    ]
    centered_checks = [*conditioning_tail_checks, *restoration_checks]
    all_supported = (
        all_supported
        and all(c["supported"] for c in conditioning_tail_checks)
        and all(c["supported"] for c in restoration_checks)
    )
    max_cond_tail_abs = max(c["abs_error"] for c in conditioning_tail_checks)
    max_rest_abs = max(c["abs_error"] for c in restoration_checks)
    max_centered_abs = max(max_cond_tail_abs, max_rest_abs)
    cond_tail_passed = bool(
        len(conditioning_tail_checks) == 4
        and all(c["passed"] for c in conditioning_tail_checks)
        and math.isfinite(max_cond_tail_abs)
        and max_cond_tail_abs < EPSILON_L
    )
    rest_passed = bool(
        len(restoration_checks) == 4
        and all(c["passed"] for c in restoration_checks)
        and math.isfinite(max_rest_abs)
        and max_rest_abs < EPSILON_L
    )
    centered_8_passed = bool(cond_tail_passed and rest_passed and len(centered_checks) == 8)

    cell_summaries = {}
    for (level, key), pair in sorted(by_cell.items()):
        by_dir = {
            f"approach_{int(c['approach']):+d}": dict(
                first_obs_bias=c["first_obs_error"],
                settled_bias=c["settled_error"],
                first_minus_tail=c["first_minus_tail"],
                branch=c["branch"],
            )
            for c in sorted(pair, key=lambda item: item["approach"])
        }
        cell_summaries[f"{level}_{key}"] = dict(
            level=level,
            angle=phi,
            mode=key,
            replicates=len(pair),
            mean_first_obs_bias=statistics.mean(c["first_obs_error"] for c in pair),
            mean_settled_bias=statistics.mean(c["settled_error"] for c in pair),
            mean_first_minus_tail=statistics.mean(c["first_minus_tail"] for c in pair),
            mean_switch_transient=statistics.mean(c["switch_transient"] for c in pair),
            max_first_obs_abs_error=max(abs(c["first_obs_error"]) for c in pair),
            max_settled_abs_error=max(abs(c["settled_error"]) for c in pair),
            by_approach=by_dir,
        )
    if set(cell_summaries) != {"B255_A", "B255_B"}:
        raise CalibrationStop("C3-v4 B255 entry check must evaluate strictly B255_A and B255_B without C255 cells")

    max_first_abs = max(abs(c["first_obs_error"]) for c in burst_checks)
    max_settled_abs = max(abs(c["settled_error"]) for c in burst_checks)
    all_4_first_passed = bool(
        len(burst_checks) == 4
        and all(c["first_passed"] for c in burst_checks)
        and math.isfinite(max_first_abs)
        and max_first_abs < EPSILON_L
    )
    all_4_settled_passed = bool(
        len(burst_checks) == 4
        and all(c["settled_passed"] for c in burst_checks)
        and math.isfinite(max_settled_abs)
        and max_settled_abs < EPSILON_L
    )
    b255_a_bias = float(cell_summaries["B255_A"]["mean_first_obs_bias"])

    cond_ir1 = cond_rows.ir_1.to_numpy(dtype=float)
    cond_vis1 = cond_rows.vis_1.to_numpy(dtype=float)
    cond_ratios = cond_vis1 / cond_ir1 if (cond_ir1 > 0).all() else None
    cond_first8 = float(np.mean(cond_ratios[:8])) if cond_ratios is not None else None
    cond_last8 = float(np.mean(cond_ratios[-8:])) if cond_ratios is not None else None

    all_ir1 = batch.ir_1.to_numpy(dtype=float)
    all_vis1 = batch.vis_1.to_numpy(dtype=float)
    all_ratios = all_vis1 / all_ir1 if (all_ir1 > 0).all() else None
    elapsed_device_span_s = float(_duration(batch))

    gate_checks = dict(
        all_rows_ir_supported=bool(all_supported),
        conditioning_tail_4_abs_error_lt_0_040=bool(cond_tail_passed),
        restoration_4_abs_error_lt_0_040=bool(rest_passed),
        centered_8_abs_error_lt_0_040=bool(centered_8_passed),
        all_4_first_obs_abs_error_lt_0_040=bool(all_4_first_passed),
        all_4_settled_abs_error_lt_0_040=bool(all_4_settled_passed),
        b255_nominal_mean_first_obs_bias_lt_0_010=bool(
            math.isfinite(b255_a_bias) and abs(b255_a_bias) < EPSILON_L / 4
        ),
    )
    failed_checks = [name for name, ok in gate_checks.items() if not ok]
    return dict(
        passed=not failed_checks,
        failed_checks=failed_checks,
        gate_checks=gate_checks,
        illumination_scope="B255",
        c255_cells_evaluated=0,
        c255_cells_imputed=False,
        reduced_b_transient_gate_applied=False,
        total_frames=44,
        conditioning_frames=24,
        conditioning_scored_frames=4,
        targeted_frames=16,
        restoration_frames=4,
        target_offset_deg=phi,
        target_pol_1_deg=p_target,
        pol_1_center_deg=center,
        pol_2_deg=0.0,
        reference_scale_counts=ref_scale,
        epsilon_L=EPSILON_L,
        bias_threshold=EPSILON_L / 4,
        max_conditioning_tail_abs_error=max_cond_tail_abs,
        max_restoration_abs_error=max_rest_abs,
        max_centered_8_abs_error=max_centered_abs,
        max_first_obs_abs_error=max_first_abs,
        max_settled_abs_error=max_settled_abs,
        conditioning_tail_passed=cond_tail_passed,
        restoration_passed=rest_passed,
        centered_8_passed=centered_8_passed,
        b255_nominal_mean_first_obs_bias=b255_a_bias,
        b255_nominal_mean_settled_bias=float(cell_summaries["B255_A"]["mean_settled_bias"]),
        b255_nominal_mean_first_minus_tail=float(cell_summaries["B255_A"]["mean_first_minus_tail"]),
        b255_reduced_mean_first_obs_bias=float(cell_summaries["B255_B"]["mean_first_obs_bias"]),
        b255_reduced_mean_settled_bias=float(cell_summaries["B255_B"]["mean_settled_bias"]),
        b255_reduced_mean_first_minus_tail=float(cell_summaries["B255_B"]["mean_first_minus_tail"]),
        elapsed_illumination_time_s=elapsed_device_span_s,
        illumination_timing=dict(
            first_timestamp_s=float(ts[0]),
            last_timestamp_s=float(ts[-1]),
            device_timestamp_span_s=elapsed_device_span_s,
            exposure_inclusive_span_s=float(elapsed_device_span_s + r.t_frame),
            submission_wall_s=float(r.last_wall),
        ),
        upstream_vis1_ir1=dict(
            vis_1_mean=float(np.mean(all_vis1)),
            vis_1_min=float(np.min(all_vis1)),
            vis_1_max=float(np.max(all_vis1)),
            ir_1_mean=float(np.mean(all_ir1)),
            ir_1_min=float(np.min(all_ir1)),
            ir_1_max=float(np.max(all_ir1)),
            vis_1_over_ir_1_mean=(float(np.mean(all_ratios)) if all_ratios is not None else None),
            vis_1_over_ir_1_sd=(float(np.std(all_ratios, ddof=1)) if all_ratios is not None else None),
        ),
        conditioning_tail_checks=conditioning_tail_checks,
        restoration_checks=restoration_checks,
        centered_frame_checks=centered_checks,
        conditioning_summary=dict(
            recipe="B255",
            frames=24,
            mean_vis_3=float(cond_rows.vis_3.mean()),
            mean_ir_3=float(cond_rows.ir_3.mean()),
            first_8_vis_1_over_ir_1=cond_first8,
            last_8_vis_1_over_ir_1=cond_last8,
            rel_shift_last8_vs_first8=(
                float((cond_last8 - cond_first8) / cond_first8)
                if cond_first8 and cond_last8 is not None else None
            ),
            tail_rows=[c["row"] for c in conditioning_tail_checks],
            tail_abs_errors=[c["abs_error"] for c in conditioning_tail_checks],
            max_tail_abs_error=max_cond_tail_abs,
            tail_passed=cond_tail_passed,
        ),
        restoration_summary=dict(
            recipe="B255",
            frames=4,
            mean_vis_3=float(rest_rows.vis_3.mean()),
            mean_ir_3=float(rest_rows.ir_3.mean()),
            rows=[c["row"] for c in restoration_checks],
            abs_errors=[c["abs_error"] for c in restoration_checks],
            max_abs_error=max_rest_abs,
            passed=rest_passed,
        ),
        burst_checks=burst_checks,
        cell_summaries=cell_summaries,
        public_vis_settling=dict(
            cells=settling_cells,
            summary=_summarize_four_frame_settling(settling_cells),
            max_abs_scaled_first_obs_vs_tail=max(abs(c["scaled_first_obs_vs_tail"]) for c in settling_cells),
        ),
        upstream_spectral_sections=_summarize_upstream_spectral_ratios(
            [
                ("conditioning", cond_rows),
                ("approach_-1", batch.iloc[24:32]),
                ("approach_1", batch.iloc[32:40]),
                ("restoration", rest_rows),
            ],
            r.levels,
        ),
        retroactive_l2_qualification_mutation=False,
    )


def optical_diagnostics(r: Pilot):
    grid, fit = r.results["L1"], r.results["L2"]
    mid, m = r.levels[1], r.m
    requested_phi = float(r.probe_angle_deg)
    phi = _motor_angle(requested_phi)
    c3_v3 = getattr(r.guard, "c3_l3_rev", False)
    c3_v4 = getattr(r.guard, "c3_v4_rev", False)
    provisional_l3 = bool(c3_v3 or c3_v4)
    active_workload = _workload_for_contract(r.results.get("operating_contract"))
    ordinary_phi = (
        phi if r.c3
        else _motor_angle(max(abs(theta) for theta, _ in active_workload if theta != 0))
    )
    initial_stage = "l3_b255_entry_check" if c3_v4 else None
    eff_ref = _effective_reference(r.results, block="L3", stage=initial_stage)
    if eff_ref is None:
        raise CalibrationStop("Missing qualified or authorized provisional physical reference for L3")
    contract = r.results.get("operating_contract", {})
    if c3_v3:
        if (eff_ref != "ir_3_branch_aware"
                or fit.get("qualified_reference") is not None
                or r.results.get("l2_ready") is not False
                or m != 1 or r.discard != 0 or r.settling_wait_ms != 0
                or contract.get("public_observable") != "vis_3"):
            raise CalibrationStop("C3-v3 L3 contract or provisional reference invariant violated")
    elif c3_v4:
        if (eff_ref != "ir_3_branch_aware"
                or fit.get("qualified_reference") is not None
                or r.results.get("l2_ready") is not False
                or r.results.get("c3_v3_entry_check_passed") is not False
                or r.results.get("l2_transfer_certified") is not True
                or list(r.levels) != list(DC_CANDIDATES)
                or mid != "B255"
                or m != 1 or r.discard != 0 or r.settling_wait_ms != 0
                or contract.get("version") != C3_V4_CONTRACT_VERSION
                or contract.get("public_observable") != "vis_3"):
            raise CalibrationStop("C3-v4 L3 contract or B255-only provisional reference invariant violated")
    elif "public_observable" in contract and contract["public_observable"] != "vis_3":
        raise CalibrationStop("Controller passive observability requires public_observable == 'vis_3'")
    nominal_map = grid.get("centered_nominal_signal", grid["nominal_signal"])
    ref_scale = float(nominal_map[r.levels[-1]])
    signal, dark = float(grid["T_p"]), float(grid["dark_offsets"]["1/3"])
    remedy_error_envelope = float(2.0 * EPSILON_L * ref_scale / signal)
    d = grid["imposed_deg"]
    bound = min(d, grid["command_bound_deg"])
    b_mode = tuple(grid["b_mode"])
    offsets = {"A+": d, "A-": -d, "B": 0, "sham": 0}
    actions = {"A+": -bound, "A-": bound, "B": 0}
    trials = []
    out = r.results["L3"] = dict(
        trials=trials,
        probe_angle_deg=phi,
        requested_probe_angle_deg=requested_phi,
        quantized_probe_angle_deg=phi,
        reference_source=eff_ref,
        provisional_reference=provisional_l3,
        diagnostic_passes_planned=2,
        diagnostic_passes_acquired=0,
        diagnostics_acquired=False,
        diagnostic_acquisition_status="not_started",
        calibration_status="incomplete",
    )
    if c3_v4:
        out["c3_v3_entry_check_passed"] = False
        out["authorized_illumination"] = "B255"
    fallback = eff_ref == "vis_3_symmetric_fallback"
    size = 2 * m + 4 if fallback else m
    # Six public observations, three diagnostic probes, and four timestamp markers.
    remedies = 9 * m + 4
    stride = remedies + 3 * size
    spectral_batches = []

    if c3_v3:
        initial_rng_state = copy.deepcopy(r.rng.bit_generator.state)
        entry_plan, entry_layout, rgb_after_entry = _build_l3_entry_check_plan(
            r.center, b_mode, phi, r.last_rgb
        )
        preview_rng = np.random.default_rng()
        preview_rng.bit_generator.state = copy.deepcopy(initial_rng_state)
        preview_rgb = rgb_after_entry
        preview_diags = []
        for repeat, direction in enumerate((1, -1)):
            p_states = preview_rng.permutation(list(offsets)).tolist()
            p_plan, _, preview_rgb = _build_l3_diagnostic_pass_plan(
                r, center=r.center, mid=mid, m=m, phi=phi, ordinary_phi=ordinary_phi, d=d, bound=bound,
                b_mode=b_mode, fallback=fallback, direction=direction,
                states=p_states, start_rgb=preview_rgb,
            )
            preview_diags.append((f"diagnostics_{repeat}", p_plan))
        _admit_l3_remaining_schedule(
            r, out, "before_l3_entry_check", "l3_entry_check",
            [("l3_entry_check", entry_plan), *preview_diags],
        )
        r.last_rgb = rgb_after_entry
        entry_batch = r.acquire("l3_entry_check", entry_plan)
        spectral_batches.append(("l3_entry_check", entry_batch))
        if r.rng.bit_generator.state != initial_rng_state:
            raise RuntimeError("L3 entry check unexpectedly mutated diagnostic RNG state")
        entry_report = _evaluate_l3_entry_check(r, entry_batch, entry_layout, grid, fit, phi, ref_scale)
        out["entry_check"] = entry_report
        out["entry_check_passed"] = entry_report["passed"]
        if not entry_report["passed"]:
            out["calibration_status"] = "entry_check_failed"
            raise CalibrationStop(
                f"L3 prospective entry check failed ({', '.join(entry_report['failed_checks'])})"
            )
    elif c3_v4:
        initial_rng_state = copy.deepcopy(r.rng.bit_generator.state)
        entry_plan, entry_layout, rgb_after_entry = _build_l3_b255_entry_check_plan(
            r.center, b_mode, phi, r.last_rgb
        )
        _assert_c3_v4_b255_only_instructions("l3_b255_entry_check", entry_plan)
        preview_rng = np.random.default_rng()
        preview_rng.bit_generator.state = copy.deepcopy(initial_rng_state)
        preview_rgb = rgb_after_entry
        preview_diags = []
        for repeat, direction in enumerate((1, -1)):
            p_states = preview_rng.permutation(list(offsets)).tolist()
            p_plan, _, preview_rgb = _build_l3_diagnostic_pass_plan(
                r, center=r.center, mid=mid, m=m, phi=phi, ordinary_phi=ordinary_phi, d=d, bound=bound,
                b_mode=b_mode, fallback=fallback, direction=direction,
                states=p_states, start_rgb=preview_rgb,
            )
            _assert_c3_v4_b255_only_instructions(f"diagnostics_{repeat}", p_plan, {"red": 0, "green": 0, "blue": 255})
            preview_diags.append((f"diagnostics_{repeat}", p_plan))
        try:
            _admit_l3_remaining_schedule(
                r, out, "before_l3_b255_entry_check", "l3_b255_entry_check",
                [("l3_b255_entry_check", entry_plan), *preview_diags],
            )
            r.last_rgb = rgb_after_entry
            entry_batch = r.acquire("l3_b255_entry_check", entry_plan)
        except Exception:
            out["b255_entry_passed"] = False
            out["calibration_status"] = "entry_check_acquisition_failed"
            raise
        spectral_batches.append(("l3_b255_entry_check", entry_batch))
        if r.rng.bit_generator.state != initial_rng_state:
            out["b255_entry_passed"] = False
            raise RuntimeError("C3-v4 B255 entry check unexpectedly mutated diagnostic RNG state")
        try:
            entry_report = _evaluate_l3_b255_entry_check(r, entry_batch, entry_layout, grid, fit, phi, ref_scale)
        except Exception:
            out["b255_entry_passed"] = False
            out["calibration_status"] = "entry_check_failed"
            raise
        out["b255_entry_check"] = entry_report
        out["b255_entry_passed"] = bool(entry_report["passed"])
        if not entry_report["passed"]:
            out["calibration_status"] = "entry_check_failed"
            raise CalibrationStop(
                f"C3-v4 B255 entry check failed ({', '.join(entry_report['failed_checks'])})"
            )
        if _effective_reference(r.results, block="L3", stage="diagnostics_0") != "ir_3_branch_aware":
            out["calibration_status"] = "unauthorized_diagnostic_reference"
            raise CalibrationStop("C3-v4 diagnostic reference remained locked after B255 entry check")

    pass_specs = []
    plan_rgb = r.last_rgb
    for repeat, direction in enumerate((1, -1)):
        states = r.rng.permutation(list(offsets)).tolist()
        plan, orders, plan_rgb = _build_l3_diagnostic_pass_plan(
            r, center=r.center, mid=mid, m=m, phi=phi, ordinary_phi=ordinary_phi, d=d, bound=bound,
            b_mode=b_mode, fallback=fallback, direction=direction,
            states=states, start_rgb=plan_rgb,
        )
        if c3_v4:
            _assert_c3_v4_b255_only_instructions(f"diagnostics_{repeat}", plan, {"red": 0, "green": 0, "blue": 255})
        pass_specs.append((repeat, direction, states, plan, orders, plan_rgb))
    out["diagnostic_passes_planned"] = len(pass_specs)

    evaluated_diag_rows = 0
    floor = fit.get("dark_floor", grid.get("dark_floor", {}))
    is_ir_ref = eff_ref in ("ir_3_fixed", "ir_3_branch_aware")
    use_branch_ref = bool(
        is_ir_ref and (
            eff_ref == "ir_3_branch_aware"
            or "f_cal_by_branch" in fit
            or fit.get("qualified_reference") == "ir_3_branch_aware"
        )
    )
    planned_mid_rgb = [int(v) for v in r._resolve_rgb(mid)]
    crossed_remedy_rows = 0
    censored_floor_rows = 0
    censored_vis3_rows = 0
    censored_ir3_rows = 0
    max_censored_error_bound = 0.0
    nominal_remedy_errors = []
    nominal_remedy_comparisons = []
    sham_remedies_by_pass = {}
    duplicate_sham_keys = []
    b_remedies_by_pass = []
    b_to_sham_errors = []
    b_to_sham_comparisons = []
    remedies_evaluated = 0
    acquired_batches = []

    for pass_idx, (repeat, direction, states, plan, orders, next_rgb) in enumerate(pass_specs):
        label_pass = f"diagnostics_{repeat}"
        if provisional_l3:
            remaining_plans = [(f"diagnostics_{rep}", pl) for rep, _, _, pl, _, _ in pass_specs[pass_idx:]]
            try:
                _admit_l3_remaining_schedule(
                    r, out, f"before_{label_pass}", label_pass, remaining_plans
                )
            except Exception:
                out["diagnostic_acquisition_status"] = "partial" if acquired_batches else "not_started"
                out["calibration_status"] = "schedule_admission_failed"
                raise
        r.last_rgb = next_rgb
        try:
            batch = r.acquire(label_pass, plan)
        except Exception:
            out["diagnostic_acquisition_status"] = "partial" if acquired_batches else "incomplete"
            out["calibration_status"] = "diagnostic_acquisition_failed"
            raise
        if c3_v4:
            _assert_c3_v4_b255_only_dataframe(label_pass, batch)
        acquired_batches.append((pass_idx, repeat, direction, states, orders, label_pass, batch))
        spectral_batches.append((label_pass, batch))
        out["diagnostic_passes_acquired"] = len(acquired_batches)
        if len(acquired_batches) == len(pass_specs):
            out["diagnostics_acquired"] = True
            out["diagnostic_acquisition_status"] = "complete"
        else:
            out["diagnostic_acquisition_status"] = "partial"

    for _, repeat, direction, states, orders, label_pass, batch in acquired_batches:
        if is_ir_ref:
            for row_idx in range(len(batch)):
                row_df = batch.iloc[row_idx:row_idx + 1]
                row_knots = _reference_knots(fit, row_df, mid, expected_reference=eff_ref)
                if not _supported_ir(row_df.ir_3.to_numpy(), row_knots):
                    out["calibration_status"] = "failed_row_support"
                    raise CalibrationStop(f"Unsupported IR reference on row {row_idx} of {label_pass}")
                evaluated_diag_rows += 1
        else:
            evaluated_diag_rows += int(len(batch))

        for index, state in enumerate(states):
            trial_start = index * stride
            data = batch.iloc[trial_start:(index + 1) * stride]
            public_slice = data.iloc[:6 * m][["vis_3"]]
            public = (np.asarray(_projection(public_slice, m)) - dark) / signal
            trial = {"pass": repeat, "state": state, "approach": direction,
                     "first_row": (float(public_slice.vis_3.iloc[0]) - dark) / signal,
                     "first_observation": public[0], "aligned": public[-3],
                     "aligned_history": public[:4].tolist(), "ordinary": public[4],
                     "micro": public[5], "macro_seconds": {}, "remedy_losses": {}}
            trials.append(trial)
            for name, rows in (("one_sided", data.iloc[6 * m:7 * m + 2]),
                               ("two_sided", data.iloc[7 * m + 2:remedies])):
                macro_public = rows.iloc[1:-1][["vis_3"]]
                trial[name] = ((np.asarray(_projection(macro_public, m)) - dark) / signal).tolist()
                trial["macro_seconds"][name] = _duration(rows)
            # Verify no public or active-probe row in [:remedies] was exempted as a crossed remedy.
            public_and_probe = data.iloc[:remedies]
            if ((public_and_probe.pol_2.eq(0)) & ((public_and_probe.pol_1 - r.center).abs() >= 85)).any():
                out["calibration_status"] = "failed_crossed_exemption"
                raise CalibrationStop("Unexpected crossed-remedy exemption on public or probe rows")
            # Hold the remedy target at peak mid-level transmission. Each
            # candidate action belongs to the same feasible domain in all states.
            for i, label in enumerate(orders[index]):
                rem_rel_start = remedies + i * size
                rem_rows = data.iloc[rem_rel_start:rem_rel_start + size]
                batch_row = int(trial_start + rem_rel_start)
                batch_rows = list(range(batch_row, batch_row + min(m, len(rem_rows))))
                flux = _reference(rem_rows, fit, mid, m, effective_reference=eff_ref)
                trial["remedy_losses"][label] = abs((flux - dark) / signal - 1)
                remedies_evaluated += 1
                if is_ir_ref:
                    rem_obs = rem_rows.iloc[:m]
                    rem_branch = (
                        _encoder_branch(rem_obs, fit["theta_0_ir_deg_by_level"][str(mid)])
                        if use_branch_ref else None
                    )
                    planned_pol_1 = float(r.center + offsets[state] + actions[label])
                    planned_pol_2 = 0.0
                    planned_det = list(b_mode) if state == "B" else list(NOMINAL)
                    readback_pol_1 = float(rem_obs.pol_1.iloc[0])
                    readback_pol_2 = float(rem_obs.pol_2.iloc[0])
                    readback_det = [int(rem_obs.diode_vis_3.iloc[0]), int(rem_obs.t_vis_3.iloc[0])]
                    readback_rgb = [int(rem_obs[ch].iloc[0]) for ch in RGB]
                    cmd_matched = bool(
                        math.isfinite(readback_pol_1)
                        and math.isfinite(readback_pol_2)
                        and np.allclose(rem_obs.pol_1.to_numpy(dtype=float), planned_pol_1, rtol=0., atol=POL_READBACK_ATOL_DEG)
                        and np.allclose(rem_obs.pol_2.to_numpy(dtype=float), planned_pol_2, rtol=0., atol=POL_READBACK_ATOL_DEG)
                        and (rem_obs.diode_vis_3.to_numpy(dtype=float) == planned_det[0]).all()
                        and (rem_obs.t_vis_3.to_numpy(dtype=float) == planned_det[1]).all()
                        and (rem_obs[list(RGB)].to_numpy(dtype=float) == np.asarray(planned_mid_rgb, dtype=float)).all()
                    )
                    cmd_meta = dict(
                        planned_pol_1_deg=planned_pol_1,
                        planned_pol_2_deg=planned_pol_2,
                        planned_detector=planned_det,
                        planned_rgb=planned_mid_rgb,
                        readback_pol_1_deg=readback_pol_1,
                        readback_pol_2_deg=readback_pol_2,
                        readback_detector=readback_det,
                        readback_rgb=readback_rgb,
                    )
                    is_crossed_rem = bool(
                        rem_obs.pol_2.eq(0).all()
                        and ((rem_obs.pol_1 - r.center).abs() >= 85).all()
                        and ((rem_obs.angle_1_digital - rem_obs.angle_2_digital - r.center).abs() >= 85).all()
                    )
                    low_mask = (
                        (rem_obs.vis_3 <= floor["vis_3"]) | (rem_obs.ir_3 <= floor["ir_3"])
                        if {"vis_3", "ir_3"} <= set(floor) else pd.Series(False, index=rem_obs.index)
                    )
                    if is_crossed_rem:
                        if state == "B":
                            out["calibration_status"] = "failed_crossed_exemption"
                            raise CalibrationStop("Reduced-gain state B unexpectedly entered crossed-remedy domain")
                        crossed_remedy_rows += len(rem_obs)
                        if low_mask.any():
                            rem_knots = _reference_knots(fit, rem_obs, mid, expected_reference=eff_ref)
                            low_obs = rem_obs.vis_3[low_mask].to_numpy(dtype=float)
                            low_pred = np.interp(rem_obs.ir_3[low_mask], rem_knots["ir_3"], rem_knots["nominal_vis_3"])
                            err_bound = np.maximum(abs(floor["vis_3"] - low_pred), abs(low_obs - low_pred)) / ref_scale
                            censored_floor_rows += int(low_mask.sum())
                            censored_vis3_rows += int((rem_obs.vis_3 <= floor["vis_3"]).sum())
                            censored_ir3_rows += int((rem_obs.ir_3 <= floor["ir_3"]).sum())
                            max_censored_error_bound = max(max_censored_error_bound, float(err_bound.max()))
                    elif low_mask.any():
                        out["calibration_status"] = "failed_dark_floor"
                        raise CalibrationStop("Uncrossed remedy row hit dark floor")
                    if state != "B":
                        obs_vis = float(rem_obs.vis_3.mean())
                        signed_nom_err = float((flux - obs_vis) / ref_scale)
                        if is_crossed_rem and low_mask.any():
                            rem_err = float(max(abs(floor["vis_3"] - flux), abs(obs_vis - flux)) / ref_scale)
                        else:
                            rem_err = float(abs(signed_nom_err))
                        nom_finite = bool(
                            math.isfinite(flux)
                            and math.isfinite(obs_vis)
                            and math.isfinite(signed_nom_err)
                            and math.isfinite(rem_err)
                        )
                        nominal_remedy_errors.append(rem_err)
                        nominal_remedy_comparisons.append(dict(
                            **{"pass": int(repeat)},
                            key=f"pass_{int(repeat)}:{state}:{label}",
                            state=state,
                            action_label=label,
                            approach=int(direction),
                            trial_index=int(index),
                            row=batch_row,
                            rows=batch_rows,
                            commands=cmd_meta,
                            commands_matched=cmd_matched,
                            branch=rem_branch,
                            crossed_censored=bool(is_crossed_rem and low_mask.any()),
                            ir_pred=float(flux),
                            nominal_vis=obs_vis,
                            signed_error=signed_nom_err,
                            abs_error=rem_err,
                            finite=nom_finite,
                            passed=bool(nom_finite and cmd_matched and rem_err < EPSILON_L),
                        ))
                        if state == "sham":
                            sham_key = (int(repeat), label)
                            if sham_key in sham_remedies_by_pass:
                                duplicate_sham_keys.append(sham_key)
                            else:
                                sham_remedies_by_pass[sham_key] = dict(
                                    row=batch_row,
                                    rows=batch_rows,
                                    approach=int(direction),
                                    branch=rem_branch,
                                    commands=cmd_meta,
                                    commands_matched=cmd_matched,
                                    nominal_vis=obs_vis,
                                    ir_pred=float(flux),
                                )
                    else:
                        b_remedies_by_pass.append(dict(
                            repeat=int(repeat),
                            action_label=label,
                            approach=int(direction),
                            trial_index=int(index),
                            b_row=batch_row,
                            b_rows=batch_rows,
                            commands=cmd_meta,
                            commands_matched=cmd_matched,
                            branch=rem_branch,
                            ir_pred=float(flux),
                            reduced_vis=float(rem_obs.vis_3.mean()),
                        ))
            correct = "B" if state == "sham" else state
            losses = trial["remedy_losses"]
            other_losses = [v for k, v in losses.items() if k != correct]
            trial["wrong_minus_correct"] = (
                min(other_losses) - losses[correct]
                if correct in losses and other_losses else float("nan")
            )

    missing_sham_pairs = []
    if is_ir_ref:
        for b_rec in b_remedies_by_pass:
            pair_key = (b_rec["repeat"], b_rec["action_label"])
            if pair_key not in sham_remedies_by_pass:
                missing_sham_pairs.append(pair_key)
                b_to_sham_comparisons.append(dict(
                    **{"pass": int(b_rec["repeat"])},
                    key=f"pass_{int(b_rec['repeat'])}:{b_rec['action_label']}",
                    action_label=b_rec["action_label"],
                    approach=int(b_rec["approach"]),
                    b_row=int(b_rec["b_row"]),
                    b_rows=b_rec["b_rows"],
                    sham_row=None,
                    sham_rows=None,
                    b_branch=b_rec["branch"],
                    sham_branch=None,
                    commands=dict(b=b_rec["commands"], sham=None),
                    commands_matched=False,
                    missing_partner=True,
                    ir_pred=float(b_rec["ir_pred"]),
                    sham_vis=None,
                    signed_error=None,
                    abs_error=None,
                    finite=False,
                    passed=False,
                ))
                continue
            sham_rec = sham_remedies_by_pass[pair_key]
            ir_pred = float(b_rec["ir_pred"])
            sham_vis = float(sham_rec["nominal_vis"])
            signed_b_err = float((ir_pred - sham_vis) / ref_scale)
            abs_b_err = float(abs(signed_b_err))
            b_cmd = b_rec["commands"]
            s_cmd = sham_rec["commands"]
            pair_cmd_matched = bool(
                b_rec["commands_matched"]
                and sham_rec["commands_matched"]
                and b_rec["approach"] == sham_rec["approach"]
                and abs(b_cmd["planned_pol_1_deg"] - s_cmd["planned_pol_1_deg"]) <= 1e-12
                and abs(b_cmd["readback_pol_1_deg"] - s_cmd["readback_pol_1_deg"]) <= POL_READBACK_ATOL_DEG
                and abs(b_cmd["readback_pol_2_deg"] - s_cmd["readback_pol_2_deg"]) <= POL_READBACK_ATOL_DEG
                and b_cmd["readback_rgb"] == s_cmd["readback_rgb"]
                and b_cmd["readback_detector"] == list(b_mode)
                and s_cmd["readback_detector"] == list(NOMINAL)
            )
            b_finite = bool(
                math.isfinite(ir_pred)
                and math.isfinite(sham_vis)
                and math.isfinite(signed_b_err)
                and math.isfinite(abs_b_err)
            )
            b_to_sham_errors.append(abs_b_err)
            b_to_sham_comparisons.append(dict(
                **{"pass": int(b_rec["repeat"])},
                key=f"pass_{int(b_rec['repeat'])}:{b_rec['action_label']}",
                action_label=b_rec["action_label"],
                approach=int(b_rec["approach"]),
                b_row=int(b_rec["b_row"]),
                b_rows=b_rec["b_rows"],
                sham_row=int(sham_rec["row"]),
                sham_rows=sham_rec["rows"],
                b_branch=b_rec["branch"],
                sham_branch=sham_rec["branch"],
                commands=dict(b=b_cmd, sham=s_cmd),
                commands_matched=pair_cmd_matched,
                missing_partner=False,
                ir_pred=ir_pred,
                sham_vis=sham_vis,
                signed_error=signed_b_err,
                abs_error=abs_b_err,
                finite=b_finite,
                passed=bool(b_finite and pair_cmd_matched and abs_b_err < EPSILON_L),
            ))

    expected_nominal_keys = {
        (int(rep), st, act)
        for rep, *_ in pass_specs
        for st in ("sham", "A+", "A-")
        for act in ("B", "A+", "A-")
    }
    expected_b_keys = {
        (int(rep), act)
        for rep, *_ in pass_specs
        for act in ("B", "A+", "A-")
    }
    observed_nominal_keys = [(c["pass"], c["state"], c["action_label"]) for c in nominal_remedy_comparisons]
    observed_b_keys = [
        (c["pass"], c["action_label"])
        for c in b_to_sham_comparisons
        if not c.get("missing_partner", False)
    ]
    nominal_keys_complete_unique = bool(
        len(observed_nominal_keys) == len(expected_nominal_keys)
        and len(set(observed_nominal_keys)) == len(expected_nominal_keys)
        and set(observed_nominal_keys) == expected_nominal_keys
    )
    b_keys_complete_unique = bool(
        not missing_sham_pairs
        and not duplicate_sham_keys
        and len(b_to_sham_comparisons) == len(expected_b_keys)
        and len(observed_b_keys) == len(expected_b_keys)
        and len(set(observed_b_keys)) == len(expected_b_keys)
        and set(observed_b_keys) == expected_b_keys
        and set(sham_remedies_by_pass) == expected_b_keys
    )
    nominal_commands_matched = bool(
        nominal_remedy_comparisons and all(c["commands_matched"] for c in nominal_remedy_comparisons)
    )
    b_commands_matched = bool(
        b_to_sham_comparisons and all(c["commands_matched"] for c in b_to_sham_comparisons)
    )

    max_nom_remedy_err = max(nominal_remedy_errors) if nominal_remedy_errors else 0.0
    max_b_remedy_err = max(b_to_sham_errors) if b_to_sham_errors else 0.0
    max_all_remedy_err = max(max_nom_remedy_err, max_b_remedy_err)
    if is_ir_ref:
        nominal_consistent = bool(
            nominal_keys_complete_unique
            and nominal_commands_matched
            and all(c["passed"] for c in nominal_remedy_comparisons)
            and math.isfinite(max_nom_remedy_err)
            and max_nom_remedy_err < EPSILON_L
        )
        b_to_sham_consistent = bool(
            b_keys_complete_unique
            and b_commands_matched
            and len(b_to_sham_errors) == len(expected_b_keys)
            and all(c["passed"] for c in b_to_sham_comparisons)
            and math.isfinite(max_b_remedy_err)
            and max_b_remedy_err < EPSILON_L
        )
    else:
        nominal_consistent = True
        b_to_sham_consistent = True
    censored_within_eps = bool(math.isfinite(max_censored_error_bound) and max_censored_error_bound < EPSILON_L)
    remedy_consistent = bool(nominal_consistent and b_to_sham_consistent and censored_within_eps)

    distinct_pass0_states = {t["state"] for t in trials if t["pass"] == 0}
    distinct_pass1_states = {t["state"] for t in trials if t["pass"] == 1}
    if len(distinct_pass0_states) >= 2 and distinct_pass1_states:
        metrics = {key: _separation(trials, key) for key in
                   ("first_row", "first_observation", "aligned", "ordinary", "micro", "one_sided", "two_sided")}
        # Compare like-signed operating moves within each pass, since their signs
        # reverse between passes. Only diagnostics have identical fixed commands.
        for key in ("ordinary", "micro"):
            within_pairs = [
                abs(a[key] - b[key]) for a in trials for b in trials
                if a["pass"] == b["pass"] and a["state"] != b["state"]
            ]
            metrics[key]["within_pass_min_gap"] = min(within_pairs) if within_pairs else 0.0
    else:
        metrics = {
            key: dict(min_gap=0.0, predictions={}, accuracy=0.0, within_pass_min_gap=0.0)
            for key in ("first_row", "first_observation", "aligned", "ordinary", "micro", "one_sided", "two_sided")
        }
    costs = {name: statistics.median(t["macro_seconds"][name] for t in trials)
             for name in ("one_sided", "two_sided")}
    valid = [name for name in costs if metrics[name]["accuracy"] == 1
             and metrics[name]["min_gap"] > max(EPSILON_L, 6 * grid["noise_sd"] / signal)]
    cheapest = min(valid, key=costs.get) if valid else None
    aligned = [t["aligned"] for t in trials if t["state"] != "sham"]
    remedy_sep = float(min(t["wrong_minus_correct"] for t in trials))
    remedy_robust = bool(
        remedy_consistent
        and math.isfinite(remedy_sep)
        and remedy_sep > remedy_error_envelope
    )
    entry_ok = (not c3_v4) or (out.get("b255_entry_passed") is True)
    if not censored_within_eps:
        cal_status = "failed_crossed_censoring"
    elif is_ir_ref and missing_sham_pairs:
        cal_status = "incomplete_remedy_pairs"
    elif is_ir_ref and not b_to_sham_consistent:
        cal_status = "failed_b_to_sham_consistency"
    elif is_ir_ref and not nominal_consistent:
        cal_status = "failed_nominal_consistency"
    elif not remedy_robust:
        cal_status = "unresolved_remedy_ordering"
    elif cheapest is None:
        cal_status = "missing_qualified_primitive"
    elif out["diagnostic_acquisition_status"] == "complete" and entry_ok:
        cal_status = "qualified"
    else:
        cal_status = "unqualified"

    out.update(
        metrics=metrics,
        ambiguity_span=(max(aligned) - min(aligned)) if aligned else 0.0,
        dual_control_separation=metrics["micro"]["within_pass_min_gap"],
        diagnostic_seconds=costs,
        cheapest_primitive=cheapest,
        remedy_loss_separation=remedy_sep,
        remedy_reference_scale_counts=ref_scale,
        remedy_target_signal_counts=signal,
        remedy_error_envelope=remedy_error_envelope,
        remedy_reference_consistent=remedy_consistent,
        remedy_ordering_robust=remedy_robust,
        remedy_ordering_status="robust" if remedy_robust else "unresolved",
        calibration_status=cal_status,
        l3_qualified=bool(cal_status == "qualified"),
        diagnostic_row_support_verified=True,
        evaluated_diagnostic_rows=evaluated_diag_rows,
        remedy_reference_consistency=dict(
            reference_source=eff_ref,
            remedies_evaluated=remedies_evaluated,
            nominal_remedies_checked=len(nominal_remedy_errors),
            reduced_b_remedies_checked=len(b_to_sham_errors),
            total_remedies_checked=len(nominal_remedy_errors) + len(b_to_sham_errors),
            nominal_keys_complete_unique=nominal_keys_complete_unique,
            b_to_sham_keys_complete_unique=b_keys_complete_unique,
            nominal_commands_matched=nominal_commands_matched,
            b_to_sham_commands_matched=b_commands_matched,
            missing_b_to_sham_pairs=[list(k) for k in missing_sham_pairs],
            duplicate_sham_keys=[list(k) for k in duplicate_sham_keys],
            max_nominal_remedy_abs_error=max_nom_remedy_err,
            max_b_to_sham_remedy_abs_error=max_b_remedy_err,
            max_remedy_abs_error=max_all_remedy_err,
            nominal_passed=nominal_consistent,
            b_to_sham_passed=b_to_sham_consistent,
            b_to_sham_error_matrix=b_to_sham_comparisons,
            nominal_error_matrix=nominal_remedy_comparisons,
            epsilon_L=EPSILON_L,
            consistent=remedy_consistent,
        ),
        crossed_remedy_censoring=dict(
            crossed_remedy_rows=crossed_remedy_rows,
            censored_floor_rows=censored_floor_rows,
            vis_3_floor_rows=censored_vis3_rows,
            ir_3_floor_rows=censored_ir3_rows,
            max_censored_error_bound=max_censored_error_bound,
            within_epsilon_L=censored_within_eps,
        ),
        passive_observability=dict(
            public_observable="vis_3",
            private_channels_excluded=["ir_1", "vis_1", "ir_2", "vis_2", "ir_3",
                                       "angle_1", "angle_1_digital", "angle_2_digital"],
            remedy_rows_excluded_from_controller=True,
            b255_entry_check_excluded_from_controller=bool(c3_v4),
            verified=True,
        ),
        upstream_spectral_monitoring=_summarize_upstream_spectral_ratios(spectral_batches, r.levels),
    )
    if not censored_within_eps:
        raise CalibrationStop("Crossed-remedy censored floor error bound exceeded epsilon_L")
    if is_ir_ref and missing_sham_pairs:
        miss_rep, miss_act = missing_sham_pairs[0]
        raise CalibrationStop(f"Missing paired sham remedy for pass {miss_rep} action {miss_act}")
    if is_ir_ref and not b_to_sham_consistent:
        raise CalibrationStop(
            "Reduced-detector B remedy IR reference disagreed with paired sham VIS observation"
        )
    if is_ir_ref and not nominal_consistent:
        raise CalibrationStop("Remedy IR reference disagreed with nominal VIS observation")


# Each quarter contains two aligned and two off-axis targets. Level indices
# select low, mid, high from L0. The order is fixed before any timing data.
WORKLOAD = ((0, 1), (35, 2), (0, 0), (-35, 1),
            (0, 2), (-35, 0), (0, 1), (35, 1),
            (0, 0), (35, 1), (0, 2), (-35, 1),
            (0, 1), (-35, 2), (0, 1), (35, 0))


def _workload_for_contract(contract: dict | None = None):
    version = contract.get("version") if isinstance(contract, dict) else None
    if version == C3_V5_CONTRACT_VERSION:
        phi = contract.get("quantized_probe_angle_deg", 30.0375)
        if phi != 30.0375 or contract.get("probe_angle_deg", 30.) != C3_V5_PROBE_ANGLE_DEG:
            raise CalibrationStop("L4A requires the quantized 30.0375 degree workload")
    elif version in (C3_V3_CONTRACT_VERSION, C3_V4_CONTRACT_VERSION):
        default_probe = C3_V4_PROBE_ANGLE_DEG if version == C3_V4_CONTRACT_VERSION else C3_L3_PROBE_ANGLE_DEG
        phi = float(contract.get("quantized_probe_angle_deg",
                                 _motor_angle(contract.get("probe_angle_deg", default_probe))))
    else:
        return WORKLOAD
    return tuple((0 if theta == 0 else (phi if theta > 0 else -phi), level)
                 for theta, level in WORKLOAD)


# Turn 15 pins the complete internal streams, including redundant writes and
# the RGB cursor carried from the previous submission.
_L4A_STREAMS = (
    ("routine_0", "3f2fef69f91f974445c3629869346d7b7352d20f720542d4f548b81a5be4e2f2"),
    ("routine_1", "0c826abb717adcc9c9900d53f8828c362bbd21fd7f68941de9521ae90036b097"),
    ("routine_2", "616e2f24469e2c78d2c4f25bb3c7b4c00e27562bcbdbe80e1caebf5a34b4ca13"),
    ("carryover_1s_packed", "ba95d665e1331700934d7b333d8aa284817ae17ddd0e7e61b6333c0dda6e7a5a"),
)
_L4A_WINDOWS = (("hot", 0, 8), ("probe_-1", 8, 19), ("motion_-1", 19, 27),
                ("probe_1", 27, 38), ("motion_1", 38, 46))
_L4A_UPSTREAM = {f"{name}_{i}": value for i in (1, 2)
                 for name, value in (("diode_ir", 2), ("diode_vis", 1), ("t_ir", 3), ("t_vis", 3))}


def _validate_l4a_plan(index, label, instructions):
    try:
        digest = _sha(_canonical_json_bytes(instructions))
    except (ValueError, TypeError) as exc:
        raise CalibrationStop(f"Invalid L4A command in {label}") from exc
    if type(index) is not int or not 0 <= index < len(_L4A_STREAMS) or (label, digest) != _L4A_STREAMS[index]:
        raise CalibrationStop(f"Unexpected L4A command stream or submission order for {label}")
    validate("standard", instructions)
    return digest


def _build_l4a_plans(contract):
    """Build all four submissions without changing the live RGB or motor cursors."""
    if contract.get("version") != C3_V5_CONTRACT_VERSION:
        raise CalibrationStop("L4A requires the C3-v5 operating contract")
    workload = _workload_for_contract(contract)
    phi = workload[1][0]
    center, rgb = -1.9125, None
    recipes = ("G255", "B255", "C255")
    plans = []
    for i, (recipe, approach) in enumerate((("G255", -5), ("C255", 5), ("G255", -5))):
        plan, rgb = _plan_setup(center, rgb, recipe, approach)
        plan += sets(pol_1=center) + [measure()]
        for theta, level in workload:
            writes, rgb = _plan_illuminate(rgb, recipes[level])
            plan += writes + sets(pol_1=center + theta, pol_2=theta) + [measure()]
        plans.append((f"routine_{i}", plan))

    packed = []
    for history, _, _ in _L4A_WINDOWS:
        setup, rgb = _plan_setup(center, rgb, "B255", -5)
        packed += setup + sets(pol_1=center) + [measure(4)]
        if history == "hot":
            writes, rgb = _plan_illuminate(rgb, "C255")
            packed += writes + [wait(500), measure()]
        elif history.startswith("probe_"):
            angle = -phi if history == "probe_-1" else phi
            for theta in (angle, -angle, angle, -angle):
                packed += sets(pol_2=theta) + [measure()]
            packed += sets(pol_2=0)
        else:
            excursion = -45 if history == "motion_-1" else 45
            packed += sets(pol_1=center + excursion) + [measure()]
        writes, rgb = _plan_illuminate(rgb, "B255")
        packed += sets(pol_1=center - 5) + sets(pol_1=center) + writes + [wait(1000), measure(3)]
    plans.append(("carryover_1s_packed", packed))
    for i, (label, plan) in enumerate(plans):
        _validate_l4a_plan(i, label, plan)
    return plans


def _l4a_device_clock(data):
    stamps = data.timestamp.to_numpy(dtype=float).tolist()
    differences = [b - a for a, b in zip(stamps, stamps[1:])]
    if (len(stamps) < 2 or not math.isfinite(stamps[-1] - stamps[0])
            or not all(math.isfinite(dt) and dt > 0 for dt in differences)):
        raise CalibrationStop("Invalid L4A device timestamps")
    return stamps, differences


# The offline chamber emits the measured fields. Standard v1.1 also emits
# the auxiliary hardware fields present in the sealed C3-v4 CSVs.
_L4A_MEASURED_COLUMNS = {
    *LIGHT_BASE, *RGB, *POLARIZER_COMMANDS, *OPTICAL_CHANNELS, *_L4A_UPSTREAM, "diode_vis_3", "t_vis_3",
    "timestamp", "current_ls", "counter", "intervention", "angle_1", "angle_2", "angle_1_digital", "angle_2_digital",
}
_L4A_STANDARD_COLUMNS = _L4A_MEASURED_COLUMNS | {
    "flag", "current_supply", "current_supply_raw", "pot_1_volts", "pot_2_volts",
    *(f"mot_{i}_{field}" for i in (1, 2) for field in ("steps", "enabled", "max")),
    *(field.format(name) for name in ("current_ls", "angle_1", "angle_2", "current_mot_1", "current_mot_2",
                                      *(f"current_{led}" for led in LED_OFF))
      for field in ("{}", "{}_raw", "offset_{}", "sps_{}", "res_{}")),
}


def _check_l4a_readback(r, label, instructions, data, *, raw_csv=None):
    """Verify each read against its commands. Encoder residuals remain evaluator-only."""
    checks = r.results["L4A"].setdefault("batch_checks", [])
    digest = _validate_l4a_plan(len(checks), label, instructions)
    settings, expected, waits = {}, [], []
    for op, *args in instructions:
        if op == "set":
            settings[args[0]] = args[1]
        elif op == "wait":
            waits.append([len(expected), args[0]])
        else:
            expected.extend(dict(settings, intervention=int(i == 0)) for i in range(args[0]))
    check = dict(label=label, command=dict(operations_sha256=digest, rows=len(expected),
                                         waits_before_row_ms=waits, passed=True),
                 readback=dict(rows=len(data), passed=False), private_encoder=None)
    checks.append(check)
    # The SDK discards the multipart header and pandas can turn a duplicate
    # into a unique alias such as vis_3.1. Check both the schema and saved header.
    columns = data.columns.tolist()
    if raw_csv is not None:
        with raw_csv.open(encoding="utf8", newline="") as stream:
            if next(csv.reader(stream), None) != columns:
                raise CalibrationStop(f"L4A CSV header disagrees with the SDK response in {label}")
    if not data.columns.is_unique or set(columns) not in (_L4A_MEASURED_COLUMNS, _L4A_STANDARD_COLUMNS):
        raise CalibrationStop(f"Duplicate or unexpected L4A measurement columns in {label}")
    if (len(data) != len(expected)
            or not all(t.kind in "iuf" for t in data.dtypes)
            or not np.isfinite(data.to_numpy(dtype=float, na_value=np.nan)).all()):
        raise CalibrationStop(f"Incomplete or invalid L4A measurement frame in {label}")
    _, dt = _l4a_device_clock(data)
    counters = data.counter.tolist()
    if (any(b - a != 1 for a, b in zip(counters, counters[1:]))
            or any(dt[i - 1] < ms / 1000 for i, ms in waits)):
        raise CalibrationStop(f"Invalid L4A clock, row counter or programmed wait in {label}")
    targets = pd.DataFrame(expected).assign(**_L4A_UPSTREAM)
    discrete = targets.columns.difference(POLARIZER_COMMANDS)
    if not np.array_equal(data[discrete].to_numpy(), targets[discrete].to_numpy()):
        raise CalibrationStop(f"L4A discrete readback mismatch in {label}")
    for name in POLARIZER_COMMANDS:
        actual, target = data[name].to_numpy(dtype=float), targets[name].to_numpy(dtype=float)
        check["readback"][f"max_abs_{name}_error_deg"] = float(np.max(np.abs(actual - target)))
        if not np.allclose(actual, target, atol=POL_READBACK_ATOL_DEG, rtol=0.):
            raise CalibrationStop(f"L4A polarizer readback mismatch for {name}")
    check["private_encoder"] = dict(
        evaluator_only=True,
        max_abs_residual_deg={
            name: float(np.max(np.abs(data[f"angle_{i}_digital"].to_numpy() - targets[name].to_numpy())))
            for i, name in enumerate(POLARIZER_COMMANDS, start=1)
        },
    )
    floors = r.results["L2"]["dark_floor"]
    for channel in OPTICAL_CHANNELS:
        low, high = data[channel].min(), data[channel].max()
        floor = floors.get(channel)
        if not 0 <= low <= high <= 65535 or high >= HEADROOM:
            raise CalibrationStop(f"L4A ADC or headroom violation for {channel}")
        if floor is None or not math.isfinite(floor) or low <= floor:
            raise CalibrationStop(f"L4A operational floor reached for {channel}")
    check["readback"]["passed"] = True
    r.commanded_settings = settings


def _score_l4a_carryover(data, scale):
    """Only the first return enters the gate. Compare decimal ADC values before rounding."""
    from decimal import Decimal

    if scale != 470.5 or len(data) != 46:
        raise CalibrationStop("L4A requires the certified B255 nominal signal and all 46 rows")
    values = data.vis_3.to_numpy(dtype=float)
    stamps, _ = _l4a_device_clock(data)
    if not np.isfinite(values).all():
        raise CalibrationStop("Invalid L4A carryover data")
    histories = []
    for name, a, b in _L4A_WINDOWS:
        baseline = values[a+1:a+4].tolist()
        returns = values[b-3:b].tolist()
        # Cancellation in (e.g.) 104.705 - 100 can otherwise admit the exact boundary.
        total = sum(Decimal(str(x)) for x in baseline)
        difference3 = 3 * Decimal(str(returns[0])) - total
        denominator = 3 * Decimal(str(scale))
        bias = float(difference3 / denominator)
        histories.append(dict(
            history=name, slice=[a, b], baseline_rows=list(range(a+1, a+4)), history_rows=list(range(a+4, b-3)),
            first_return_row=b-3, descriptive_extra_rows=[b-2, b-1], baseline=baseline, anchor=float(total / 3),
            returns=returns, first=returns[0], signed_raw_difference=float(difference3 / 3),
            bias=bias, abs_bias=abs(bias), passed=abs(difference3) < Decimal("0.010") * denominator,
            challenge_to_return_s=float(stamps[b-3] - stamps[b-4]),
            first_minus_tail=returns[0] - statistics.mean(returns[1:]),
        ))
    if len(histories) != 5 or len({h["history"] for h in histories}) != 5:
        raise CalibrationStop("Incomplete or duplicate L4A histories")
    worst = max(histories, key=lambda h: h["abs_bias"])
    return dict(histories=histories, nominal_signal_b255=scale, worst_history=worst["history"],
                max_abs_bias=worst["abs_bias"], screen_passed=all(h["passed"] for h in histories))


def _record_l4a_batch(result, label, data):
    """Freeze the device rate on the third valid trace, independently of the screen."""
    out = result["L4A"]
    routines = out.setdefault("routine", [])
    i = len(routines)
    if (i > 3 or label != _L4A_STREAMS[i][0] or out.get("histories")
            or [row["label"] for row in routines] != [name for name, _ in _L4A_STREAMS[:i]]):
        raise CalibrationStop(f"Unexpected or duplicate L4A trace {label}")
    if i == 3:
        out.update(_score_l4a_carryover(data, result["L1"]["nominal_signal"]["B255"]))
        return
    stamps, differences = _l4a_device_clock(data)
    duration = stamps[-1] - stamps[0]
    if (len(data) != 17 or not math.isfinite(16 / duration)
            or not np.isfinite(data.vis_3.to_numpy(dtype=float)).all()):
        raise CalibrationStop(f"Invalid L4A routine {label}")
    routines.append(dict(label=label, timestamps=stamps, differences_s=differences,
                         services=_projection(data.iloc[1:]), duration_s=duration))
    out["routine_seconds"] = [row["duration_s"] for row in routines]
    if len(routines) == 3:
        out["s_0"] = statistics.median(out["routine_seconds"]) / 16
        out["gamma_star"] = 1 / out["s_0"]


def _service(r, task):
    theta, level = task
    return r.delivery(r.levels[level], theta, theta)


def _timed_acquire(r, label, plan):
    """Retain each measured request cost, including setups and restorations."""
    rows = r.acquire(label, plan)
    out = r.results["L4"]
    submissions = out.setdefault("submissions", [])
    timing = dict(label=label, request_overhead_s=r.last_request_overhead_s,
                  wall_s=r.last_wall, evaluator_device_s=0., evaluator_compute_s=0.)
    submissions.append(timing)
    out["request_overhead_s"] = statistics.median(s["request_overhead_s"] for s in submissions)
    return rows, timing


def routine(r: Pilot):
    if r.results.get("calibration_revision") == C3_V5_REVISION:
        raise CalibrationStop("C3-v5 requires the frozen L4A routine plans")
    active_workload = _workload_for_contract(r.results.get("operating_contract"))
    out = r.results.setdefault("L4", dict(workload=active_workload, routine_seconds=[], q_0=1.,
                                          s_0=None, gamma_star=None, washout_s=None))
    out.update(probe_angle_deg=r.probe_angle_deg, paired_k_values=list(r.paired_k_values))
    durations = out["routine_seconds"]
    while len(durations) < 3:
        i = len(durations)
        # Initial approach and conditioning are outside the two device stamps.
        plan = r.setup(r.levels[2 if i % 2 else 0], 5 if i % 2 else -5)
        plan += sets(pol_1=r.center) + [measure()]
        for task in active_workload:
            plan += _service(r, task)
        rows, _ = _timed_acquire(r, f"routine_{i}", plan)
        if _clipped(rows):
            raise CalibrationStop("Saturated routine trace")
        durations.append(_duration(rows))
        out.setdefault("routine_vis_3", []).append(_projection(rows.iloc[1:], r.m))
    out["s_0"] = statistics.median(durations) / len(active_workload)
    out["gamma_star"] = out["q_0"] / out["s_0"]


def carryover_channel(results: dict, *, block: str = "L4") -> str:
    eff_ref = _effective_reference(results, block=block)
    return eff_ref if eff_ref in ("ir_3_fixed", "ir_3_branch_aware") else "nominal_vis_3"


def carryover(r: Pilot):
    if r.results.get("calibration_revision") == C3_V5_REVISION:
        raise CalibrationStop("C3-v5 forbids adaptive carryover")
    out = r.results["L4"]
    mid, m = r.levels[1], r.m
    challenges = out.setdefault("carryover", {})
    scale = r.results["L1"]["nominal_signal"][mid]
    fit = r.results.get("L2", {})
    eff_ref = _effective_reference(r.results, block=r.block)
    ir = eff_ref in ("ir_3_fixed", "ir_3_branch_aware")
    out["carryover_channel"] = carryover_channel(r.results, block=r.block)
    histories = {"hot": [wait(500), measure(m)]}
    contract = r.results.get("operating_contract", {})
    probe_base = float(contract["quantized_probe_angle_deg"]) if "quantized_probe_angle_deg" in contract else r.probe_angle_deg
    for direction in (-1, 1):
        probe = []
        phi = probe_base * direction
        for angle in (phi, -phi, phi, -phi):
            probe += sets(pol_2=angle) + [measure(m)]
        histories[f"probe_{direction}"] = probe + sets(pol_2=0)
        histories[f"motion_{direction}"] = sets(pol_1=r.center + direction*45) + [measure(m)]
    candidates = (1, 3, 6)
    out["washout_s"] = None
    for seconds in candidates:
        biases = challenges.setdefault(seconds, {})
        for name, history in histories.items():
            if name in biases:
                continue
            n = max(3, m)
            plan = r.setup(mid, -5) + sets(pol_1=r.center) + [measure(1+n)]
            if name == "hot":
                plan += r.illuminate(r.levels[-1])
            plan += history + sets(pol_1=r.center-5) + sets(pol_1=r.center) + r.illuminate(mid)
            rows, timing = _timed_acquire(r, f"reset_{seconds}_{name}",
                                          plan + [wait(seconds*1000), measure(n)])
            before, after = rows.iloc[1:n+1], rows.iloc[-n:]
            if ir:
                start = r.adapter.clock()
                anchor = statistics.mean(_reference(before.iloc[i:i+m], fit, mid, m, effective_reference=eff_ref)
                                         for i in range(0, n, m))
                next_delivery = _reference(after, fit, mid, m, effective_reference=eff_ref)
                timing["evaluator_compute_s"] = r.adapter.clock() - start
            else:
                # The full washout challenge is fault-free at nominal gain.
                anchor, next_delivery = before.vis_3.mean(), after.vis_3.iloc[:m].mean()
            biases[name] = float((next_delivery - anchor) / scale)
        if max(map(abs, biases.values())) < EPSILON_L/4:
            out["washout_s"] = seconds
            break
    out["untested_washouts_s"] = [s for s in candidates if s not in challenges]
    out["reset_design"] = "within_session" if out["washout_s"] else "matched_sessions"


def paired_timing(r: Pilot):
    """Replay the same workload with one actual submission per feedback boundary."""
    if r.results.get("calibration_revision") == C3_V5_REVISION:
        raise CalibrationStop("C3-v5 forbids paired execution")
    levels, m = r.levels, r.m
    fit, out = r.results["L2"], r.results["L4"]
    eff_ref = _effective_reference(r.results, block=r.block)
    if eff_ref is None:
        raise CalibrationStop("Missing qualified physical reference for L4 paired timing")
    fallback = eff_ref == "vis_3_symmetric_fallback"
    paired = out["paired_trial"] = {}
    active_workload = _workload_for_contract(r.results.get("operating_contract"))
    tasks = active_workload[:max(r.paired_k_values)]
    start = r.adapter.clock()
    for k in r.rng.permutation(r.paired_k_values).tolist():
        begin = r.adapter.clock()
        setup = r.setup(levels[1]) + [wait(1000*(out["washout_s"] or 6)), measure()]
        _timed_acquire(r, f"paired_setup_{k}", setup)
        public, private = [], []
        for i in range(0, len(tasks), k):
            plan = []
            # A shorter final batch (e.g. 10 + 2) keeps every arm matched.
            group = tasks[i:i+k]
            for task in group:
                plan += _service(r, task)
                if fallback:
                    plan += _audit(NOMINAL, m)
            rows, timing = _timed_acquire(r, f"paired_K{k}_{i}", plan)
            stride = 2*m + 4 if fallback else m
            batch = []
            for j, (_, level) in enumerate(group):
                delivery = rows.iloc[j*stride:(j+1)*stride]
                batch.extend(_projection(delivery.iloc[:m], m))
                # IR shares the public exposure. VIS incurs two switches,
                # both flushes, the reference exposure and restoration.
                if fallback:
                    timing["evaluator_device_s"] += _duration(delivery.iloc[m-1:])
                evaluation_start = r.adapter.clock()
                private.append(_reference(delivery, fit, levels[level], m, effective_reference=eff_ref))
                timing["evaluator_compute_s"] += r.adapter.clock() - evaluation_start
            public.append(batch)
        _timed_acquire(r, f"paired_restore_{k}", r.setup(levels[1]) + [measure()])
        paired[k] = dict(wall_s=r.adapter.clock() - begin, public_batches=public,
                         private_reference=private)
    out["paired_wall_s"] = r.adapter.clock() - start
    out["evaluator_timing"] = dict(
        reference=eff_ref, simultaneous_ir=not fallback,
        device_s=sum(s["evaluator_device_s"] for s in out["submissions"]),
        compute_s=sum(s["evaluator_compute_s"] for s in out["submissions"]))
    out["p1_planning"] = dict(options={"A": 12000, "B": 13200, "C": 9600},
                              light_seconds_per_session=240, joint_power_lcb_required=.80,
                              selection="pending independent power and high-quantile billing review")


def optical_timing(r: Pilot):
    if r.results.get("calibration_revision") == C3_V5_REVISION:
        raise CalibrationStop("C3-v5 forbids full L4")
    routine(r)
    carryover(r)
    if _effective_reference(r.results, block="L4"):
        paired_timing(r)


L4A_PREVIEW_VERSION = "C3-v5-L4A-Lambda-v1"


def _l4a_curve(delta_ell, tau_s, s_0):
    """Evaluate the scalar 16-delivery prediction without constructing executable tasks."""
    if not all(math.isfinite(x) and x > 0 for x in (s_0, tau_s)) or not math.isfinite(delta_ell):
        raise ValueError("Invalid crossover inputs")
    gamma = 1. / s_0
    price = gamma * tau_s
    crossing = price / delta_ell if delta_ell > 0 else None
    first = math.floor(crossing) + 1 if crossing is not None else None
    grid = []
    for k in range(1, 13):
        benefit = k * delta_ell
        ratio = benefit / price
        tag = ("forced_design_candidate" if k in (1, 4, 12) else
               "operating_horizon" if k == 10 else "analytic_grid")
        grid.append(dict(K=k, tag=tag, Lambda=ratio, predicted_A_16=(benefit - price) / 16,
                         status="neutral" if ratio == 1 else "positive" if ratio > 1 else "negative"))
    return dict(delta_ell=delta_ell, tau_s=tau_s, s_0=s_0, gamma_star=gamma,
                probe_price=price, K_star=crossing, first_strictly_positive_integer=first,
                crossing_out_of_range=crossing is None or not 1 <= crossing <= 12,
                first_positive_out_of_range=first is None or first > 12, grid=grid)


def _l4a_benchmarks(l1, l3):
    """Compare perfect diagnosis to the common B action, with zero weight on sham."""
    d, b, k = l1["imposed_deg"], l1["command_bound_deg"], l1["k"]
    physical = .5 * (1 - k) * (math.sin(math.radians(d)) ** 2
                                - math.sin(math.radians(max(0., d - b))) ** 2)
    prior = {"A+": .25, "A-": .25, "B": .5}
    losses = {(t["pass"], t["state"]): t["remedy_losses"] for t in l3["trials"]}
    savings = [{z: losses[j, z]["B"] - losses[j, z][z] for z in prior} for j in (0, 1)]
    observed = [sum(prior[z] * trial[z] for z in prior) for trial in savings]
    return dict(delta_ell_phys=physical, delta_ell_observed=statistics.mean(observed),
                geometry=dict(imposed_deg=d, command_bound_deg=b, k=k), prior=prior,
                loss_saved_by_pass_and_state=savings, delta_ell_observed_by_pass=observed)


def _l4a_upstream_summary(rows):
    """Summarize only like spectra, retaining counts for every excluded ratio."""
    recipes = {row["recipe"] for row in rows}
    if len(recipes) != 1:
        raise ValueError("Expected one spectrum per upstream comparison")
    summary = dict(recipe=recipes.pop(), rows=len(rows))
    for channel in ("vis_1", "ir_1", "vis_1_over_ir_1"):
        values = [row[channel] for row in rows if row[channel] is not None]
        summary[channel] = dict(count=len(values), mean=statistics.mean(values) if values else None,
                                last_minus_first=values[-1] - values[0] if len(values) >= 2 else None)
    return summary


def _l4a_approaches(positions, directions, operations):
    """Last nonzero approach on each axis, including backoffs between reads."""
    for op in operations:
        if op[0] == "set" and op[1] in positions:
            _, axis, target = op
            if positions[axis] != target:
                directions[axis] = 1 if target > positions[axis] else -1
                positions[axis] = target
        elif op[0] == "measure":
            for _ in range(op[1]):
                yield directions.copy()


def _l4a_upstream_monitoring(result, directory):
    """Read only validated batches after release, binding diagnostics to saved CSV bytes."""
    out = result["L4A"]
    floors = result["L2"]["dark_floor"]
    recipes = {_recipe_rgb(level): level for level in result["L1"]["levels"]}
    plans = _build_l4a_plans(result["operating_contract"])
    positions = dict.fromkeys(POLARIZER_COMMANDS, 0.)
    directions = dict.fromkeys(POLARIZER_COMMANDS, 0)
    batches = []
    by_recipe = defaultdict(list)
    by_approach = defaultdict(list)
    for i, (label, operations) in enumerate(plans):
        if i == 3 and not out.get("histories"):
            break  # A lost or rejected fourth response cannot invalidate the three rates.
        name = f"{i+1:04d}_L4A.csv"
        raw = (Path(directory) / name).read_bytes()
        if _sha(raw) != out["input_digests"][name]:
            raise ValueError("L4A raw digest mismatch")
        frame = pd.read_csv(io.BytesIO(raw), converters={"timestamp": float})
        if i < 3:
            trace = out["routine"][i]
            if trace["label"] != label or frame.timestamp.tolist() != trace["timestamps"]:
                raise ValueError("Routine trace disagrees with raw timestamps")
        batch = []
        approaches = _l4a_approaches(positions, directions, operations)
        for index, (row, direction) in enumerate(zip(frame.itertuples(), approaches, strict=True)):
            recipe = recipes[row.red, row.green, row.blue]
            ratio = row.vis_1 / row.ir_1 if row.ir_1 > 0 else None
            reason = None
            if ratio is None or not math.isfinite(ratio):
                reason = "nonpositive_ir_1" if row.ir_1 <= 0 else "nonfinite_ratio"
                ratio = None
            observation = dict(
                label=label, row=index, timestamp=row.timestamp, recipe=recipe,
                vis_1=row.vis_1, ir_1=row.ir_1, vis_1_over_ir_1=ratio, ratio_exclusion_reason=reason,
                approach_direction=direction,
                encoder_minus_command_deg=dict(pol_1=row.angle_1_digital - row.pol_1,
                                               pol_2=row.angle_2_digital - row.pol_2),
                relative_encoder_deg=row.angle_2_digital - row.angle_1_digital,
                above_dark_floor={c: getattr(row, c) - floors[c] for c in OPTICAL_CHANNELS},
                headroom={c: HEADROOM - getattr(row, c) for c in OPTICAL_CHANNELS},
            )
            batch.append(observation)
            by_recipe[recipe].append(observation)
            by_approach[recipe, direction["pol_1"], direction["pol_2"]].append(observation)
        batches.append(batch)
    matched = [dict(delivery=i, **_l4a_upstream_summary([batch[i] for batch in batches[:3]]))
               for i in range(1, 17)]
    contrasts = {}
    for history in out.get("histories", []):
        a, b = history["slice"]
        baseline = _l4a_upstream_summary(batches[3][a+1:a+4])
        first = batches[3][b-3]
        delta = {}
        for c in ("vis_1", "ir_1", "vis_1_over_ir_1"):
            anchor = baseline[c]["mean"]
            delta[c] = first[c] - anchor if first[c] is not None and anchor is not None else None
        contrasts[history["history"]] = dict(
            baseline=baseline, first_return_row=b-3, first_return={c: first[c] for c in delta},
            first_minus_baseline=delta)
    return dict(evaluator_only=True, used_in_estimator=False, used_in_controller=False,
                dark_floor=floors, saturation_threshold=HEADROOM,
                by_recipe={recipe: _l4a_upstream_summary(rows) for recipe, rows in by_recipe.items()},
                by_recipe_and_approach=[dict(approach_direction=rows[0]["approach_direction"],
                                             **_l4a_upstream_summary(rows)) for rows in by_approach.values()],
                matched_deliveries=matched, carryover=contrasts,
                chronological_rows=[row for batch in batches for row in batch])


def _finalize_l4a_preview(result, directory):
    """Export an evaluator-only prediction after release without changing the measured rate."""
    out = result["L4A"]
    out.update(lambda_preview=None, lambda_preview_formula_version=L4A_PREVIEW_VERSION,
               lambda_preview_unavailable_reason=None, paired_feedback_pricing_available=False)
    traces = out.get("routine", [])
    if len(traces) != 3 or out.get("s_0") is None or out.get("gamma_star") is None:
        out["lambda_preview_unavailable_reason"] = "requires_three_valid_routine_traces"
        return
    try:
        spans = []
        for trace in traces:
            stamps = trace["timestamps"]
            if (len(stamps) != 17 or not all(math.isfinite(t) for t in stamps)
                    or any(a >= b for a, b in zip(stamps, stamps[1:]))
                    or stamps[-1] - stamps[0] != trace["duration_s"]):
                raise ValueError("Invalid routine span")
            spans.append(trace["duration_s"])
        rates = [span / 16 for span in spans]
        s0 = statistics.median(rates)
        if out["s_0"] != s0 or out["gamma_star"] != 1 / s0:
            raise ValueError("Inconsistent routine rate")
        durations = _verified_l3_probe_medians(result["L3"])
        benchmarks = _l4a_benchmarks(result["L1"], result["L3"])
        curves = {}
        for primitive, tau in durations.items():
            curves[primitive] = {}
            for key in ("delta_ell_phys", "delta_ell_observed"):
                median = _l4a_curve(benchmarks[key], tau, s0)
                individual = [_l4a_curve(benchmarks[key], tau, rate) for rate in rates]
                for index, point in enumerate(median["grid"]):
                    point["sign_disagreement"] = any(
                        curve["grid"][index]["status"] != point["status"] for curve in individual)
                median.update(per_trace=individual, sign_disagreement=any(
                    point["sign_disagreement"] for point in median["grid"]))
                curves[primitive][key] = median
        travel = 2 * 15 * result["L3"]["quantized_probe_angle_deg"] / 16
        coefficient = result["provenance_inherited"]["motion_s_per_deg"]
        motion = travel * coefficient
        preview = dict(
            formula_version=L4A_PREVIEW_VERSION, input_digests=out["input_digests"].copy(),
            exploratory_only=True, evaluator_only=True, qualified_for_p1=False,
            paired_feedback_pricing_available=False, washout_unresolved=out.get("washout_s") != 1,
            wallet_reconciled=result.get("wallet_reconciled") is True,
            focal_benchmark="delta_ell_phys", focal_primitive="one_sided",
            routine_seconds=spans, s_0_i=rates, gamma_star_i=[1 / rate for rate in rates],
            s_0=s0, gamma_star=1 / s0, diagnostic_seconds=durations, curves=curves, **benchmarks,
            service_time_consistency=dict(mean_travel_deg=travel, inherited_motion_s_per_deg=coefficient,
                                          motion_time_s=motion, s_base=s0 - motion,
                                          s_base_i=[rate - motion for rate in rates],
                                          model_mismatch=s0 <= motion),
            upstream_spectral_monitoring=_l4a_upstream_monitoring(result, directory))
        _encode(preview)  # Never place a nonfinite derived value in the seal.
    except (ArithmeticError, AttributeError, CalibrationStop, LookupError, OSError, TypeError, ValueError) as exc:
        out["lambda_preview_unavailable_reason"] = f"invalid_preview_inputs: {type(exc).__name__}"
        return
    out["lambda_preview"] = preview


# Wind calibration

_WIND_STEPS = {"full": 0.80, "ordinary": 0.55}
_MATCH_PA = 0.5
_RECOVERY_CAP_S = 4.5
_WIND_EVIDENCE = ("Two pilot rounds provide feasibility engineering evidence only. "
                  "Independent Stage P1/P2 confirmation is required.")


def _pressure(frame):
    return (frame.pressure_downwind - frame.pressure_ambient).to_numpy(dtype=float)


def _steady(frame, target=None):
    """Require two consecutive six-row windows within level and trend limits."""
    p = _pressure(frame)[-12:]
    t = frame.timestamp.to_numpy(dtype=float)[-12:]
    if len(t) != 12 or not np.all(np.diff(t) > 0):
        return False
    reference = p.mean() if target is None else target
    for window in (slice(0, 6), slice(6, 12)):
        y, x = p[window], t[window]
        slope = np.polyfit(x - x[0], y, 1)[0]
        if abs(y.mean() - reference) > _MATCH_PA or abs(slope) > 1.25:
            return False
    return abs(p[:6].mean() - p[6:].mean()) <= _MATCH_PA


def _wind_level(r, label, load_in, load_out, hatch, n=24):
    # Repeat the complete setpoint so a queued protocol can start from reset.
    for size in (n, n + 12, n + 24):
        data = r.acquire(label, sets(load_in=load_in, load_out=load_out, hatch=hatch)
                         + [measure(size)])
        if _steady(data):
            return float(_pressure(data)[-12:].mean())
    return None


def wind_match(r: Pilot) -> None:
    """Select the first signed, bracketed drop and verify it on fresh readings."""
    w = r.results["W0"] = {"matched": False, "reason": "incomplete"}
    w["fan_off_pa"] = _wind_level(r, "off", 0, 0, 0, 12)
    w["baseline_pa"] = _wind_level(r, "baseline", 0.50, 0.20, 0)
    base = w["baseline_pa"]
    if base is None or w["fan_off_pa"] is None or base - w["fan_off_pa"] < 1.0:
        w["reason"] = "unstable or insufficient positive baseline"
        return
    hatch, exhaust = {}, {0.20: base}
    w.update(hatch_pa=hatch, exhaust_pa=exhaust)
    for angle in (30, 45):
        hatch[angle] = _wind_level(r, f"hatch_{angle}", 0.50, 0.20, angle)
    for load in (0.25, 0.35, 0.45):
        exhaust[load] = _wind_level(r, f"exhaust_{load}", 0.50, load, 0)
    if None in (*hatch.values(), *exhaust.values()) or not np.all(np.diff(list(exhaust.values())) < 0):
        w["reason"] = "unstable or nonmonotone sweep"
        return
    for angle, pressure in hatch.items():
        if not exhaust[0.45] <= pressure <= base - _MATCH_PA:
            continue
        load = float(np.interp(pressure, list(exhaust.values())[::-1], list(exhaust)[::-1]))
        a = _wind_level(r, "verify_hatch", 0.50, 0.20, angle)
        b = _wind_level(r, "verify_exhaust", 0.50, load, 0)
        w.update(hatch=angle, load_out=load, verified_hatch_pa=a, verified_exhaust_pa=b)
        if a is not None and b is not None:
            w.update(signed_changes_pa=[a - base, b - base], mismatch_pa=abs(a - b))
            if max(a, b) <= base - _MATCH_PA and abs(a - b) <= _MATCH_PA:
                w.update(matched=True, reason="verified")
                return
        break
    w["reason"] = "no verified signed pressure match"


def _wind_step(r, label, path, setup):
    """Use the last pre-step device timestamp in the same batch as time zero."""
    plan = (setup + [measure(12)] + sets(load_in=_WIND_STEPS[path]) + [measure(24)]
            + sets(load_in=0.50) + [measure(24)])
    data = r.acquire(label, plan).iloc[-60:]
    pre, pulse, recovery = data.iloc[:12], data.iloc[12:36], data.iloc[36:]
    anchor = float(_pressure(pre).mean())
    for _ in range(3):
        if _steady(recovery, anchor):
            break
        extra = r.acquire(label + "_recovery", [measure(6)])
        recovery = pd.concat([recovery, extra], ignore_index=True)
    zero = pre.timestamp.iloc[-1]
    t = pulse.timestamp.to_numpy(dtype=float) - zero
    delta = _pressure(pulse) - anchor
    window = (t >= 0.5) & (t <= 1.0)
    if (not _steady(pre) or not _steady(recovery, anchor) or window.sum() < 2
            or not np.all(np.diff(np.r_[0, t, recovery.timestamp - zero]) > 0)):
        return None
    return dict(prefix_pa=anchor, feature_pa=float(delta[window].mean()),
                slope_pa_s=float(np.polyfit(t[window], delta[window], 1)[0]),
                peak_pa=float(delta.max()), area_pa_s=float(np.trapezoid(delta, t)),
                plateau_pa=float(_pressure(pulse)[-6:].mean()),
                recovery_s=float(recovery.timestamp.iloc[-1] - pulse.timestamp.iloc[-1]),
                complete_s=float(recovery.timestamp.iloc[-1] - zero))


def _wind_states(r):
    w = r.results["W0"]
    return {"exhaust": (w["load_out"], 0), "hatch": (0.20, w["hatch"])}


def _wind_setup(load, angle):
    return sets(load_in=0.50, load_out=load, hatch=angle) + [measure(24)]


def wind_dynamics(r: Pilot) -> None:
    """Train features and interpolate actions on measured common support only."""
    states = _wind_states(r)
    trials = []
    w = r.results["W1"] = dict(ready=False, trials=trials)
    base = w["baseline_pa"] = _wind_level(r, "baseline", 0.50, 0.20, 0)
    if base is None:
        return
    order = list(states)
    for pair in range(3):
        if pair and not r.can_fit((_wind_setup(*states["hatch"]) + [measure(144)]) * 2):
            break
        for name in (order[::-1] if pair % 2 else order):
            load, angle = states[name]
            trial = {"state": name}
            trials.append(trial)
            trial["full"] = _wind_step(r, name + "_full", "full", _wind_setup(load, angle))
            if trial["full"] is None:
                w.update(ready=False, reason="invalid full probe or recovery")
                return
            trial["ordinary"] = _wind_step(r, name + "_ordinary", "ordinary", [])
            trial["low_pa"] = _wind_level(r, name + "_low", 0.40, load, angle)
            if trial["ordinary"] is None or trial["low_pa"] is None:
                w.update(ready=False, reason="invalid ordinary step or low plateau")
                return
        # Freeze a usable fit after every complete pair in case the next is interrupted.
        profiles, curves = {}, {}
        for state in states:
            runs = [v for v in trials if v["state"] == state]
            profiles[state] = {path: statistics.mean(v[path]["feature_pa"] for v in runs)
                               for path in ("ordinary", "full")}
            profiles[state]["no_change"] = statistics.mean(v["full"]["prefix_pa"] for v in runs)
            curves[state] = [statistics.mean(v["low_pa"] for v in runs),
                             profiles[state]["no_change"],
                             statistics.mean(v["ordinary"]["plateau_pa"] for v in runs),
                             statistics.mean(v["full"]["plateau_pa"] for v in runs)]
        low = max(curve[2] for curve in curves.values())
        high = min(curve[3] for curve in curves.values())
        if low >= high or any(min(np.diff(c)) <= 0 for c in curves.values()):
            w.update(ready=False, reason="no monotone common high target")
            return
        target = (low + high) / 2
        remedies = {s: float(np.interp(target, c, [0.40, 0.50, 0.55, 0.80]))
                    for s, c in curves.items()}
        w.update(ready=True, profiles=profiles, target_pa=target, remedies=remedies,
                 curves_pa=curves, complete_pairs=pair + 1)


def _wind_predict(fit, path, prefix, change):
    """Blinded classifier. Its inputs contain only public differential pressures."""
    profiles = fit["profiles"]
    if prefix > (fit["baseline_pa"] + max(v["no_change"] for v in profiles.values())) / 2:
        return "sham"
    value = prefix if path == "no_change" else change
    return min(profiles, key=lambda s: abs(profiles[s][path] - value))


def _wind_screen():
    checks = dict(signed_pressure_match=False, incremental_discrimination=False,
                  distinct_remedies=False, complete_recovery=False, budget_compatible=False)
    return dict(passed=False, checks=checks, rounds_completed=0, evidence=_WIND_EVIDENCE,
                reason="Challenge unavailable")


def _option_b(timing, ceiling):
    """Scale the L4 paired trial to five arms, retaining the §4.1 planning floor."""
    seconds = timing.get("paired_wall_s")
    plan = dict(budget_ceiling_usd=ceiling, measured_paired_wall_s=seconds, projected_usd=None,
                light_sessions=40, wind_sessions=20, wind_seconds_per_session=180,
                usd_per_credit=.016, contingency_fraction=.15, compatible=False)
    if not seconds or not timing.get("washout_s"):
        plan["reason"] = "L4 paired timing and a validated within-session reset required"
        return plan
    # Each K path delivers four units and includes setup, washout and restoration.
    scaled = math.ceil(seconds * 5 * len(WORKLOAD) / 8)
    light = max(240, scaled)
    credits = plan["light_sessions"] * light + plan["wind_sessions"] * plan["wind_seconds_per_session"]
    cost = credits * plan["usd_per_credit"] / (1 - plan["contingency_fraction"])
    plan.update(scaled_light_seconds=scaled, light_seconds_per_session=light,
                projected_credits=credits, projected_usd=cost,
                compatible=ceiling is not None and cost <= ceiling)
    if ceiling is None:
        plan["reason"] = "No budget ceiling supplied"
    elif cost > ceiling:
        plan["reason"] = "Projected Option B cost exceeds the ceiling"
    return plan


def _wind_round(r, index, order):
    """Alternate the two measured actions. A steady pre-step hold scores no change."""
    fit = r.results["W1"]
    challenge = r.results["W2"]
    current = {"trials": [], "remedy_losses_pa": {}, "complete": False}
    challenge["rounds"].append(current)
    states = _wind_states(r)
    for i, state in enumerate(order):
        load, angle = states.get(state, (0.20, 0))
        setup = _wind_setup(load, angle)
        paths = list(_WIND_STEPS)
        # Reverse action order within each matched state regardless of sham position.
        if (state == "hatch") != bool(index):
            paths.reverse()
        for path in paths:
            result = _wind_step(r, f"held_out_{index}_{i}_{path}", path, setup)
            if result is None:
                challenge["reason"] = "Invalid time window or recovery"
                return False
            if setup:
                # The no-change rule sees only the first 12 steady baseline readings.
                # Reuse that exact pre-step window, never a post-probe measurement.
                prefix = result["prefix_pa"]
                guess = _wind_predict(fit, "no_change", prefix, None)
                current["trials"].append(dict(state=state, path="no_change", prefix_pa=prefix,
                                              guess=guess, shared_prefix_with=path))
                setup = []
            guess = _wind_predict(fit, path, result["prefix_pa"], result["feature_pa"])
            current["trials"].append(dict(state=state, path=path, guess=guess, **result))
        if state != "sham":
            losses = current["remedy_losses_pa"][state] = {}
            for j, (name, action) in enumerate(fit["remedies"].items()):
                value = _wind_level(r, f"remedy_{index}_{i}_{j}", action, load, angle)
                if value is None:
                    challenge["reason"] = "Unstable remedy pressure"
                    return False
                losses[name] = abs(value - fit["target_pa"])
    current["complete"] = True
    return True


def wind_challenge(r: Pilot) -> None:
    """Two held-out matched pairs and one randomized sham within W2 alone."""
    states = list(_wind_states(r))
    r.results["W2"] = {"rounds": []}
    first = states[::-1]
    first.insert(int(r.rng.integers(3)), "sham")
    if _wind_round(r, 0, first):
        _wind_round(r, 1, states)


def wind_feasibility_screen(results, budget_ceiling_usd=None):
    """Evaluate the held-out rounds without spending credits, including after resume."""
    screen = _wind_screen()
    checks = screen["checks"]
    screen["option_b"] = _option_b(results.get("L4", {}), budget_ceiling_usd)
    checks["budget_compatible"] = screen["option_b"]["compatible"]
    match = results.get("W0", {})
    checks["signed_pressure_match"] = (match.get("matched", False)
                                       and max(match["signed_changes_pa"]) <= -_MATCH_PA
                                       and match["mismatch_pa"] <= _MATCH_PA)
    if not checks["signed_pressure_match"]:
        screen["reason"] = match.get("reason", "W0 signed match unavailable")
        return screen
    fit = results.get("W1", {})
    if not fit.get("ready"):
        screen["reason"] = "W1 did not establish a usable calibration"
        return screen
    challenge = results.get("W2", {})
    rounds = challenge.get("rounds", [])
    screen["rounds_completed"] = sum(v["complete"] for v in rounds)
    if len(rounds) != 2 or screen["rounds_completed"] != 2:
        screen["reason"] = challenge.get("reason", "Incomplete held-out rounds")
        return screen
    del screen["reason"]
    states = list(fit["remedies"])
    trials = [trial for v in rounds for trial in v["trials"]]
    counts, accuracy = {}, {}
    for path in (*_WIND_STEPS, "no_change"):
        sample = [t for t in trials if t["path"] == path]
        counts[path] = {}
        for state in (*states, "sham"):
            cases = [t for t in sample if t["state"] == state]
            hits = sum(t["guess"] == state for t in cases)
            counts[path][state] = dict(correct=hits, n=len(cases))
        accuracy[path] = statistics.mean(counts[path][s]["correct"] / counts[path][s]["n"] for s in states)
    prefixes = [statistics.mean(t["prefix_pa"] for t in trials
                                if t["state"] == s and t["path"] == "no_change") for s in states]
    improvements = [losses[other] - losses[state] for v in rounds
                    for state, losses in v["remedy_losses_pa"].items() for other in states if other != state]
    durations = [t["complete_s"] for t in trials if t["path"] == "full"]
    p95 = float(np.quantile(durations, 0.95, method="higher"))
    checks["signed_pressure_match"] = abs(prefixes[0] - prefixes[1]) <= _MATCH_PA
    gain = accuracy["full"] - accuracy["ordinary"]
    checks["incremental_discrimination"] = gain > 0
    checks["distinct_remedies"] = (abs(fit["remedies"]["exhaust"] - fit["remedies"]["hatch"]) >= 0.01
                                    and min(improvements) > _MATCH_PA)
    checks["complete_recovery"] = p95 <= _RECOVERY_CAP_S
    screen.update(passed=all(checks.values()), counts=counts, matched_accuracy=accuracy,
                  accuracy_gain_over_ordinary=gain, prefix_gap_pa=abs(prefixes[0] - prefixes[1]),
                  min_remedy_gain_pa=min(improvements), complete_p95_s=p95, recovery_cap_s=_RECOVERY_CAP_S,
                  failed_checks=[name for name, passed in checks.items() if not passed])
    return screen


# Orchestration


ACTIONS = dict(L0=optical_range, L1=optical_grid, L2=optical_reference,
               L3=optical_diagnostics, L4=optical_timing,
               W0=wind_match, W1=wind_dynamics, W2=wind_challenge)
REQUIRES = {"L1": "L0", "L2": "L1", "L3": "L2", "L4": "L1", "W1": "W0", "W2": "W1"}


def _l0_qualified(results):
    l0 = results.get("L0", {})
    return (l0.get("clock_valid") is True and l0.get("qualified") is True
            and isinstance(l0.get("levels"), list) and len(l0["levels"]) == 3
            and l0.get("selected_spectrum") in (*RGB, "white"))


def _l1_entry_qualified(results):
    if results.get("wallet_reconciled") is False:
        return False
    rev = results.get("calibration_revision")
    if rev not in (C3_REVISION, C3_L2_REVISION, C3_L3_REVISION, C3_V4_REVISION, C3_V5_REVISION):
        return False
    if rev in (C3_L2_REVISION, C3_L3_REVISION, C3_V4_REVISION, C3_V5_REVISION) and (
            results.get("l1_certified") is not True
            or results.get("l1_certificate_summary", {}).get("version") != C3_L1_CERT_VERSION
            or results.get("l1_certificate_summary", {}).get("ready_L1") is not True):
        return False
    if rev in (C3_V4_REVISION, C3_V5_REVISION) and (
            results.get("l2_evidence_certified") is not True
            or results.get("l2_transfer_certified") is not True
            or results.get("l2_ready") is not False
            or results.get("c3_v3_entry_check_passed") is not False):
        return False
    qual = results.get("l1_entry_qualification", {})
    promo = qual.get("promotion", {})
    inherited = results.get("provenance_inherited", {})
    return (results.get("l1_entry_ready") is True
            and qual.get("version") == RECIPE_AMENDMENT_VERSION
            and qual.get("qualified") is True
            and qual.get("source_revision") == DC_RECOVERY_REVISION
            and promo.get("version") == RECIPE_AMENDMENT_VERSION
            and promo.get("recipes") == list(DC_CANDIDATES)
            and results.get("recipes") == list(DC_CANDIDATES)
            and inherited.get("clock_valid") is True
            and isinstance(inherited.get("cadence_s"), (int, float))
            and isinstance(inherited.get("motion_s_per_deg"), (int, float)))


def _ready(results, block):
    if results.get("wallet_reconciled") is False:
        return False
    if block is None:
        return True
    if block == "L4A":
        return _l4a_complete(results)
    if results.get("calibration_revision") == C3_V5_REVISION and block != "L1":
        return False
    if results.get("calibration_revision") in DC_REVISIONS:
        return False
    if block == "L0":
        return _l0_qualified(results)
    if block in ("L1", "L2"):
        if not (_l0_qualified(results) or _l1_entry_qualified(results)):
            return False
        # Reject checkpoints that only recorded signed measurements without testing them.
        grid = results.get("L1", {})
        verified = grid.get("signed_fault_verification", {})
        levels = results.get("recipes") or results.get("L0", {}).get("levels", ())
        if ("pol_1_center_deg" not in grid or not grid.get("b_mode")
                or grid.get("b_mode_review_required") is True
                or (results.get("calibration_revision") in (C3_REVISION, C3_L2_REVISION, C3_L3_REVISION, C3_V4_REVISION)
                    and tuple(grid["b_mode"]) != (0, 3))
                or verified.get("passed") is not True
                or not levels
                or set(map(str, verified)) != {"passed", *map(str, levels)}):
            return False
        if block == "L2" and results.get("calibration_revision") == C3_L2_REVISION:
            return results.get("L2", {}).get("qualified_reference") == "ir_3_branch_aware"
        if block == "L2" and results.get("calibration_revision") in (C3_L3_REVISION, C3_V4_REVISION):
            return False
    key = {"L1": "b_mode", "L2": "qualified_reference",
           "W0": "matched", "W1": "ready"}[block]
    return bool(results.get(block, {}).get(key))


def _prereq_ready(results, block):
    if results.get("calibration_revision") == C3_V5_REVISION:
        contract = results.get("operating_contract", {})
        l3 = results.get("L3", {})
        return (block == "L4A" and _ready(results, "L1")
                and results.get("l4_scope") == "L4A_nominal_routine_and_1s_carryover"
                and "L4" not in results and results.get("L4A", {}).get("carryover_channel") == "nominal_vis_3"
                and results.get("calibration_status") == "engineering_only"
                and results.get("l3_b255_calibration_status") == "qualified"
                and all(results.get(k) is False for k in ("l2_ready", "c3_v3_entry_check_passed",
                    "paired_k_execution_authorized", "paired_timing_acquired", "l4_full_complete", "qualified_for_p1"))
                and all(results.get(k) is True for k in ("l1_certified", "l2_evidence_certified", "l2_transfer_certified"))
                and tuple(results["L1"]["b_mode"]) == (0, 3)
                and results["L1"].get("nominal_signal", {}).get("B255") == 470.5
                and results.get("L2", {}).get("qualified_reference", False) is None
                and l3.get("b255_entry_passed") is True and l3.get("remedy_ordering_robust") is True
                and l3.get("diagnostic_acquisition_status") == "complete"
                and contract.get("version") == C3_V5_CONTRACT_VERSION
                and contract.get("reference_strategy") == "nominal_vis_3"
                and contract.get("paired_k_execution_authorized") is False
                and results.get("reference_mode", "auto") == "auto")
    if block == "L4A":
        return False
    if results.get("calibration_revision") == C3_L3_REVISION:
        return (block == "L3"
                and _ready(results, "L1")
                and _effective_reference(results, block="L3") == "ir_3_branch_aware")
    if results.get("calibration_revision") == C3_V4_REVISION:
        return (block == "L3"
                and _ready(results, "L1")
                and results.get("l2_ready") is False
                and results.get("c3_v3_entry_check_passed") is False
                and _effective_reference(results, block="L3", stage="preflight") == "ir_3_branch_aware")
    prereq = REQUIRES.get(block)
    if prereq is None:
        return _ready(results, None)
    if block == "L1":
        return _ready(results, "L0") or _l1_entry_qualified(results)
    return _ready(results, prereq)


def _optical_rescue(r):
    for task in r.rescue_tasks:
        r.custody.log("rescue", task=task.__name__)
        if task == optical_reference:
            r.results["L2_initial"] = r.results.get("L2", {})
        if task == carryover:
            timing = r.results["L4"]
            if timing.get("reset_design") == "matched_sessions":
                timing["initial_carryover"] = timing.pop("carryover")
        task(r)


def _reserve(r, light, selected):
    result = r.results
    timing = result.get("L4", {})
    tasks = []
    if _ready(result, "L1"):
        check_timing = "L4" in selected or "L4" in result
        if check_timing and len(timing.get("routine_seconds", [])) < 3:
            tasks.append(routine)
        if ("L2" in selected or "L2" in result) and not _ready(result, "L2"):
            tasks.append(optical_reference)
        if check_timing and not timing.get("washout_s"):
            tasks.append(carryover)
    reserve = result["reserve"]
    reserve.update(available=r.guard.available("Reserve"),
                   priorities=[task.__name__ for task in tasks])
    if tasks:
        r.rescue_tasks = tasks
        r.execute("Reserve", light, "standard", _optical_rescue)
        record = result["blocks"]["Reserve"]
        reserve.update(status=record["status"], reserved=record["reserved"],
                       wallet_delta=record["attempts"][-1]["wallet_delta"])
    else:
        reserve.update(status="skipped_not_needed", reserved=0, wallet_delta=0, credits_spent=0)
        result["blocks"]["Reserve"] = dict(status=reserve["status"], reserved=0, attempts=[])
        r.custody.log("skipped", block="Reserve", reason=reserve["status"], credits_spent=0)


def optical_l4a(r: Pilot):
    """Acquire only the three routine traces and one packed nominal screen."""
    if (not r.c3_v5 or r.block != "L4A" or r.queue or r.l4a_next or r.guard.committed != C3_V5_CAP
            or not _prereq_ready(r.results, r.block)):
        raise CalibrationStop("Invalid L4A execution scope")
    for label, instructions in r.l4a_plans:
        data = r.acquire(label, instructions)
        _record_l4a_batch(r.results, label, data)


def _run_blocks(r, light, wind, selected):
    result = r.results
    if r.guard.c3_v5_rev:
        if selected != ["L4A"] or wind is not None:
            raise CalibrationStop("C3-v5 forbids other blocks")
        r.execute("L4A", light, "standard", optical_l4a)
        result["status"] = result["blocks"]["L4A"]["status"]
        return
    for block in selected:
        if block == "Reserve":
            _reserve(r, light, selected)
            continue
        prereq = REQUIRES.get(block)
        if not _prereq_ready(result, block):
            result["skipped"][block] = f"{prereq} did not qualify"
            r.custody.log("skipped", block=block, reason=result["skipped"][block])
            continue
        optical = block.startswith("L")
        action = optical_dc if r.guard.dc else ACTIONS[block]
        r.execute(block, light if optical else wind, "standard" if optical else "full", action)
        if block == "W0" and "W0" in result and not _ready(result, "W0"):
            # Quarantine all unlaunched downstream wind reservations for optics.
            r.guard.redirect = CAPS["W1"] + CAPS["W2"]
            result["reserve"]["redirected_wind_seconds"] = r.guard.redirect
            r.custody.log("wind_stop", redirected=r.guard.redirect,
                          reason=result.get("W0", {}).get("reason", "incomplete W0"))
    if "W0" in result:
        result["wind_feasibility_screen"] = wind_feasibility_screen(result, r.budget_ceiling_usd)
    partial = bool(result["skipped"]) or any(
        b["status"] not in ("complete", "skipped_not_needed") for b in result["blocks"].values())
    result["status"] = "partial" if partial else "complete"


def _budget_report(result):
    return (f"Global gross reserved = {result['global_gross_reserved']}. "
            f"Global net spent = {result['global_net_spent']}. "
            f"Audit only, provider_reset_refunded_credits = {result['provider_reset_refunded_credits']}, "
            f"effective_gross_reserved = {result['effective_gross_reserved']}. "
            "Refunds do not restore reservation capacity.")


def _report(result):
    lines = ["# Track B Mk2 P0 calibration", "", PROTOCOL_ID, "",
             f"calibration_revision = {result['calibration_revision']}", "",
             f"Operational frames per observation = {result['frames_per_observation']}.",
             f"Mode **{result['mode']}**. Run **{result['status']}**. "
             f"Acquisition **{result['acquisition_status']}**.",
             f"Wallet reconciled = {result.get('wallet_reconciled', 'unknown')}. "
             f"L0 ready = {result['l0_ready']}."
             + (f" L1 entry ready = {result['l1_entry_ready']}." if "l1_entry_ready" in result else "")
             + (f" L1 certified = {result['l1_certified']}." if "l1_certified" in result else "")
             + (f" L2 ready = {result['l2_ready']}." if "l2_ready" in result else "")
             + (f" L2 evidence certified = {result['l2_evidence_certified']}."
                if "l2_evidence_certified" in result else "")
             + (f" L2 transfer certified = {result['l2_transfer_certified']}."
                if "l2_transfer_certified" in result else "")
             + (f" C3-v3 entry check passed = {result['c3_v3_entry_check_passed']}."
                if "c3_v3_entry_check_passed" in result else "")
             + (f" Diagnostic acquisition = {result['diagnostic_acquisition_status']}."
                if "diagnostic_acquisition_status" in result else "")
             + (f" Calibration status = {result['calibration_status']}."
                if "calibration_status" in result else ""),
             f"Real credits spent **{result['credits_spent']}**. "
             f"Gross reservations this run {result['reserved_credits']}. "
             f"Cumulative reservations {result['cumulative_reserved_credits']} of {result['max_credits']}.",
             _budget_report(result),
             "", "Dry-run readings are synthetic. P1 requires independent power and cost review.",
             "", "| Block | Outcome | Reserved | Wallet delta | Elapsed seconds |",
             "|---|---|---:|---:|---:|"]
    for block, record in result["blocks"].items():
        if record["status"] == "skipped_not_needed":
            lines.append("| Reserve | skipped_not_needed | 0 | 0 | 0 |")
        for item in record["attempts"]:
            outcome = item.get("reason", item["status"])
            lines.append(f"| {block} | {outcome} | {item.get('reserved', 0)} | "
                         f"{item.get('wallet_delta', 'unknown')} | {item.get('elapsed_s', 0):.3f} |")
    for block, reason in result["skipped"].items():
        lines.append(f"| {block} | Skipped because {reason} | 0 | 0 | 0 |")
    if result.get("calibration_revision") == C3_V5_REVISION:
        out = result["L4A"]
        lines += ["", "## L4A nominal one-second screen", "",
                  f"- Inherited B255 calibration = {result['l3_b255_calibration_status']}.",
                  f"- Screen = {result['l4a_status']}. Nominal washout in seconds = {out['washout_s']}.",
                  f"- Routine seconds per delivery = {out['s_0']}. Focal rate = {out['gamma_star']}.",
                  f"- Worst history = {out.get('worst_history')}. Maximum absolute bias = {out.get('max_abs_bias')}.",
                  "- The 3 s and 6 s washouts remain untested. Reset design awaits review.",
                  "- Paired timing was neither authorized nor acquired. Full L4 and P1 remain held."]
        preview = out.get("lambda_preview")
        if preview:
            lines.append(f"- Exploratory benefits from geometry and observed remedies are "
                         f"{preview['delta_ell_phys']:.8f} and {preview['delta_ell_observed']:.8f}.")
        return "\n".join(lines) + "\n"
    if "L0_DC" in result:
        lines += ["", result["amendment_reason"], ""]
        if result.get("interruption"):
            lines.append("Interrupted by " + result["interruption"])
        lines.extend(dc_report(result["L0_DC"]))
        return "\n".join(lines) + "\n"
    if result["reserve"].get("status") == "skipped_not_needed":
        lines += ["", "Reserve: skipped_not_needed (0 credits spent)"]
    lines += ["", "## Calibration results", ""]
    l0 = result.get("L0", {})
    if l0.get("ranking"):
        lines += ["| Spectrum | Net VIS at 128 | VIS R² | Max residual | Constrained VIS k | Failed checks |",
                  "|---|---:|---:|---:|---:|---|"]
        for name in l0["ranking"]:
            sweep = l0["spectra"][name]
            levels = sweep["ascending"]
            low = levels.get(128, levels.get("128", {})).get("vis_3", {}).get("dark_corrected")
            fit = sweep.get("affine", {}).get("vis_3", {})
            k = sweep["malus"].get("constrained_encoder_fit", {}).get("vis_3", {}).get("k_hat")
            values = (low, fit.get("r2"), fit.get("max_fractional_residual"), k)
            metrics = " | ".join("—" if v is None else f"{v:.6g}" for v in values)
            failures = ", ".join(sweep["qualification_failures"]) or "None"
            lines.append(f"| {name} | {metrics} | {failures} |")
        lines.append("")
    for block, keys in (("L0", ("acquisition_status", "qualified", "qualification_failures",
                                "selected_spectrum", "levels", "clock_valid", "cadence_s",
                                "motion_s_per_deg")), ("L1", ("k", "alpha_hw", "pol_1_center_deg",
                         "imposed_deg", "command_bound_deg", "gain_spread")),
                        ("L2", ("reference_mode", "qualified_reference", "max_conditional_bias",
                                "max_first_obs_conditional_bias", "max_first_obs_error", "max_switch_transient",
                                "max_abs_paired_mean_delta", "fallback_validated", "fallback_skipped_reason",
                                "operational_low_clipped", "high_clipped", "unsupported_reference_extrapolation")),
                        ("L3", ("entry_check_passed", "b255_entry_passed", "c3_v3_entry_check_passed",
                                "diagnostic_acquisition_status", "calibration_status",
                                "cheapest_primitive", "dual_control_separation",
                                "remedy_loss_separation", "remedy_error_envelope",
                                "remedy_reference_consistent",
                                "remedy_ordering_robust", "remedy_ordering_status")),
                        ("L4", ("s_0", "gamma_star", "washout_s", "paired_wall_s")),
                        ("W0", ("matched", "reason")), ("W1", ("complete_pairs",))):
        if block in result:
            lines.append(f"- {block} " + ", ".join(f"{k} = {result[block][k]}" for k in keys if k in result[block]))
    screen = result["wind_feasibility_screen"]
    lines += [f"- Wind seconds redirected to optical reserve = {result['reserve']['redirected_wind_seconds']}.",
              "", "The focal rate uses complete routine traces only. The paired trial includes "
              "setup, feedback, private reference acquisition and restoration.",
              "", "## Pilot wind feasibility screen", "", screen["evidence"], "",
              f"- Completed held-out rounds = {screen['rounds_completed']}. Screen passed = {screen['passed']}."]
    if "reason" in screen:
        lines.append(f"- {screen['reason']}.")
    else:
        lines += [f"- {name} = {passed}" for name, passed in screen["checks"].items()]
        lines += ["- Each round tests both matched faults. The first includes one randomized sham. "
                  "No-change predictions reuse the first steady pre-step window.",
                  f"- Matched accuracy gain over ordinary = {screen['accuracy_gain_over_ordinary']:.3f}.",
                  f"- Full probe and recovery p95 = {screen['complete_p95_s']:.3f} s "
                  f"against {screen['recovery_cap_s']} s."]
    plan = screen.get("option_b", {})
    if plan.get("projected_usd") is not None:
        ceiling = plan["budget_ceiling_usd"]
        lines += [f"- Option B projects ${plan['projected_usd']:.2f} pre-VAT, including 15% contingency. "
                  f"Ceiling in USD = {ceiling if ceiling is not None else 'unspecified'}.",
                  f"- 40 optical sessions at {plan['light_seconds_per_session']} s "
                  f"(L4 scaled to 5 × 16 deliveries, minimum 240 s), plus 20 wind sessions at 180 s. "
                  "The forced substudy needs a separate budget."]
    if "reason" in plan:
        lines.append(f"- {plan['reason']}.")
    lines += ["", "Raw CSV files and the event ledger are private evaluator data. "
              "Verify their SHA-256 hashes against the custody manifest.", ""]
    if result.get("interruption"):
        lines.append("Interrupted by " + result["interruption"])
    return "\n".join(lines) + "\n"


DC_CANDIDATES = ("G255", "B255", "C255")
RECIPE_VERSION = "DC-RGB-v1"
RECIPE_AMENDMENT_VERSION = "DC-RGB-v1.1"


def promote_dc_recipes(dc_calibration):
    """Return a versioned candidate for operational validation, never live authority."""
    dc = dc_calibration.get("L0_DC", {})
    mode = dc.get("operating_mode", {}).get("all", {})
    if (dc_calibration.get("protocol") != PROTOCOL_ID
            or dc_calibration.get("calibration_revision") not in DC_REVISIONS
            or dc_calibration.get("status") != "complete"
            or dc_calibration.get("wallet_reconciled") is not True
            or dc.get("acquisition_status") != "complete" or dc.get("screen_qualified") is not True
            or dc.get("validated_frames") != {k: sum(n for _, _, n in v) for k, v in DC_PLAN.items()}
            or dc.get("headroom_clipped") is not False or dc.get("headroom_violations") != []
            or dc.get("usable_signal") is not True or dc.get("replicates_agree") is not True
            or mode.get("replicates_agree") is not True or mode.get("recommendation") != "single_frame_m1"):
        return None
    # Require all candidate colors and channels, even if the summary is stale.
    samples = dc.get("nominal_replicates", {})
    for recipe in DC_CANDIDATES:
        for channel in OPTICAL_CHANNELS:
            cell = samples.get(recipe, {}).get(channel, {})
            for key, limit in (("relative_delta", .03), ("cv_pooled", .015)):
                value = cell.get(key)
                if type(value) not in (int, float) or not 0 <= value <= limit:
                    return None
    worst = mode.get("max_settled_cv")
    if type(worst) not in (int, float) or not 0 <= worst <= .015:
        return None
    return dict(version=RECIPE_VERSION, source_revision=dc_calibration["calibration_revision"],
                recipes=list(DC_CANDIDATES), rgb={k: list(DC_RECIPES[k]) for k in DC_CANDIDATES},
                frames_per_observation=1, max_settled_cv=worst, live_authorized=False)


def promote_dc_recipes_v1_1(dc_calibration, *, frames_per_observation=1, discard_frames=0, settling_wait_ms=0):
    """Qualify sealed L0-DC-v1.2 under the Turn-6 DC-RGB-v1.1 L1-only amendment."""
    if (frames_per_observation != 1 or discard_frames != 0 or settling_wait_ms != 0
            or type(frames_per_observation) is not int
            or type(discard_frames) is not int
            or type(settling_wait_ms) is not int):
        return None
    dc = dc_calibration.get("L0_DC", {})
    mode = dc.get("operating_mode", {}).get("all", {})
    expected_frames = {k: sum(n for _, _, n in v) for k, v in DC_PLAN.items()}
    if (dc_calibration.get("protocol") != PROTOCOL_ID
            or dc_calibration.get("calibration_revision") != DC_RECOVERY_REVISION
            or dc_calibration.get("status") != "complete"
            or dc_calibration.get("acquisition_status") != "complete"
            or dc_calibration.get("wallet_reconciled") is not True
            or dc.get("acquisition_status") != "complete"
            or dc.get("screen_qualified") is not True
            or dc.get("validated_frames") != expected_frames
            or dc.get("headroom_clipped") is not False
            or dc.get("headroom_violations") != []
            or dc.get("usable_signal") is not True
            or dc.get("replicates_agree") is not True
            or mode.get("replicates_agree") is not True
            or mode.get("recommendation") not in ("single_frame_m1", "single_frame_stronger_L2")):
        return None
    samples = dc.get("nominal_replicates", {})
    max_other_cv = 0.
    max_delta = 0.
    g255_vis3_cv = None
    for recipe in DC_CANDIDATES:
        for channel in OPTICAL_CHANNELS:
            cell = samples.get(recipe, {}).get(channel, {})
            delta = cell.get("relative_delta")
            cv_val = cell.get("cv_pooled")
            cv_limit = .02 if (recipe == "G255" and channel == "vis_3") else .015
            if (type(delta) not in (int, float) or not (math.isfinite(delta) and 0 <= delta <= .03)
                    or type(cv_val) not in (int, float) or not (math.isfinite(cv_val) and 0 <= cv_val <= cv_limit)):
                return None
            max_delta = max(max_delta, float(delta))
            if recipe == "G255" and channel == "vis_3":
                g255_vis3_cv = float(cv_val)
            else:
                max_other_cv = max(max_other_cv, float(cv_val))
    worst = mode.get("max_settled_cv")
    if g255_vis3_cv is None or type(worst) not in (int, float) or not (math.isfinite(worst) and 0 <= worst <= .02):
        return None
    gain = dc.get("detector_gain", {})
    alpha_by_recipe = gain.get("alpha_by_recipe", {})
    ir_by_recipe = gain.get("ir_3_by_recipe", {})
    spread = gain.get("alpha_spread")
    alpha_med = gain.get("alpha_median")
    if (type(spread) not in (int, float) or not (math.isfinite(spread) and 0 <= spread < .02)
            or gain.get("spread_lt_0_02") is not True
            or type(alpha_med) not in (int, float) or not (math.isfinite(alpha_med) and 0 < alpha_med < 1)
            or gain.get("ir_3_invariant") is not True):
        return None
    max_ir_dev = 0.
    for recipe in DC_CANDIDATES:
        a_val = alpha_by_recipe.get(recipe)
        ir_val = ir_by_recipe.get(recipe)
        if (type(a_val) not in (int, float) or not (math.isfinite(a_val) and 0 < a_val < 1)
                or type(ir_val) not in (int, float) or not (math.isfinite(ir_val) and abs(ir_val - 1.) <= .03)):
            return None
        max_ir_dev = max(max_ir_dev, abs(float(ir_val) - 1.))
    return dict(
        version=RECIPE_AMENDMENT_VERSION,
        source_revision=DC_RECOVERY_REVISION,
        recipes=list(DC_CANDIDATES),
        rgb={k: list(DC_RECIPES[k]) for k in DC_CANDIDATES},
        frames_per_observation=1,
        discard_frames_per_change=0,
        settling_wait_ms=0,
        max_settled_cv=float(worst),
        g255_vis_3_cv_pooled=g255_vis3_cv,
        max_other_17_cv_pooled=max_other_cv,
        max_replicate_delta=max_delta,
        alpha_hw_preliminary=float(alpha_med),
        alpha_spread=float(spread),
        max_ir_3_deviation=max_ir_dev,
        promotion_status="eligible_for_L1_with_stronger_L2_validation",
        live_authorized=True,
        authorized_blocks=["L1"],
    )


def _submission_timing_record(label, data, estimate, wall_s, config):
    span = _duration(data) if len(data) >= 2 else 0.
    record = dict(label=label, rows=int(len(data)), estimate_s=float(estimate),
                  wall_s=float(wall_s), device_span_s=span)
    if config == "standard" and len(data) >= 2 and "intervention" in data:
        diffs = np.diff(data.timestamp.to_numpy(dtype=float))
        interventions = data.intervention.to_numpy(dtype=float)[1:]
        no_int = diffs[interventions == 0]
        pol_moved = np.zeros_like(diffs, dtype=bool)
        if "pol_1" in data and "pol_2" in data:
            pol_moved = (
                (np.diff(data.pol_1.to_numpy(dtype=float)) != 0)
                | (np.diff(data.pol_2.to_numpy(dtype=float)) != 0)
            )
        stat_int = diffs[(interventions != 0) & ~pol_moved]
        record.update(
            no_intervention_median_s=float(np.median(no_int)) if len(no_int) else None,
            no_intervention_mean_s=float(np.mean(no_int)) if len(no_int) else None,
            stationary_intervention_median_s=float(np.median(stat_int)) if len(stat_int) else None,
            stationary_intervention_mean_s=float(np.mean(stat_int)) if len(stat_int) else None,
        )
    return record


def _finalize_l1_timing_provenance(r: Pilot, attempt: dict):
    timing_src = r.results.get("provenance_inherited", r.results.get("L0", {}))
    submissions = list(attempt.get("submissions", ()))
    no_int_medians = [s["no_intervention_median_s"] for s in submissions if s.get("no_intervention_median_s") is not None]
    stat_int_medians = [
        s["stationary_intervention_median_s"] for s in submissions
        if s.get("stationary_intervention_median_s") is not None
    ]
    r.results["L1"]["timing_provenance"] = dict(
        inherited_run2_cadence_s=timing_src.get("cadence_s"),
        inherited_run2_motion_s_per_deg=timing_src.get("motion_s_per_deg"),
        dc_cadence_diagnostics=r.results.get("provenance_inherited", {}).get(
            "dc_cadence_diagnostics",
            dict(
                no_intervention_cadence_s=DC_EMPIRICAL_CADENCE_NO_INTERVENTION_S,
                intervention_cadence_s=DC_EMPIRICAL_CADENCE_INTERVENTION_S,
            ),
        ),
        opening_duration_s=attempt.get("opening_duration_s", attempt.get("reserved", 0)),
        pre_opening_s=attempt.get("pre_opening_s"),
        session_boot_s=attempt.get("session_boot_s"),
        block_elapsed_s=attempt.get("elapsed_s"),
        total_submission_wall_s=float(sum(s["wall_s"] for s in submissions)),
        total_raw_frames=int(sum(s["rows"] for s in submissions)),
        submissions=submissions,
        observed_l1_cadence_diagnostics=dict(
            no_intervention_median_s=statistics.median(no_int_medians) if no_int_medians else None,
            stationary_intervention_median_s=statistics.median(stat_int_medians) if stat_int_medians else None,
        ),
        contracted_observation_unit=dict(
            frames_per_observation=r.m,
            discard_frames_per_change=r.discard,
            settling_wait_ms=r.settling_wait_ms,
            public_observable="vis_3",
        ),
    )


def _finalize_l2_timing_provenance(r: Pilot, attempt: dict):
    timing_src = r.results.get("provenance_inherited", r.results.get("L0", {}))
    l1_tp = r.results.get("L1", {}).get("timing_provenance", {})
    submissions = list(attempt.get("submissions", ()))
    no_int_medians = [
        s["no_intervention_median_s"] for s in submissions
        if s.get("no_intervention_median_s") is not None
    ]
    stat_int_medians = [
        s["stationary_intervention_median_s"] for s in submissions
        if s.get("stationary_intervention_median_s") is not None
    ]
    contract = r.results.get("operating_contract", {})
    requested_probe = float(contract.get("requested_probe_angle_deg", r.probe_angle_deg))
    quantized_probe = float(contract.get("quantized_probe_angle_deg", _motor_angle(requested_probe)))
    r.results["L2"]["timing_provenance"] = dict(
        inherited_run2_cadence_s=timing_src.get("cadence_s"),
        inherited_run2_motion_s_per_deg=timing_src.get("motion_s_per_deg"),
        inherited_l1_session_boot_s=l1_tp.get("session_boot_s", timing_src.get("c3_v1_session_boot_s")),
        inherited_l1_cadence_diagnostics=l1_tp.get("observed_l1_cadence_diagnostics"),
        opening_duration_s=attempt.get("opening_duration_s", attempt.get("reserved", 0)),
        pre_opening_s=attempt.get("pre_opening_s"),
        session_boot_s=attempt.get("session_boot_s"),
        block_elapsed_s=attempt.get("elapsed_s"),
        sdk_watchdog_timeout_s=HTTP_TIMEOUT_S,
        max_submission_estimate_s=float(max((s["estimate_s"] for s in submissions), default=0.)),
        max_submission_wall_s=float(max((s["wall_s"] for s in submissions), default=0.)),
        all_submissions_below_watchdog=bool(
            submissions and all(s["wall_s"] < HTTP_TIMEOUT_S and s["estimate_s"] < HTTP_TIMEOUT_S
                                for s in submissions)
        ),
        total_submission_wall_s=float(sum(s["wall_s"] for s in submissions)),
        total_raw_frames=int(sum(s["rows"] for s in submissions)),
        submissions=submissions,
        observed_l2_cadence_diagnostics=dict(
            no_intervention_median_s=statistics.median(no_int_medians) if no_int_medians else None,
            stationary_intervention_median_s=statistics.median(stat_int_medians) if stat_int_medians else None,
        ),
        contracted_observation_unit=dict(
            frames_per_observation=r.m,
            discard_frames_per_change=r.discard,
            settling_wait_ms=r.settling_wait_ms,
            requested_probe_angle_deg=requested_probe,
            quantized_probe_angle_deg=quantized_probe,
            public_observable="vis_3",
        ),
    )


def _finalize_l3_timing_provenance(r: Pilot, attempt: dict):
    timing_src = r.results.get("provenance_inherited", r.results.get("L0", {}))
    l1_tp = r.results.get("L1", {}).get("timing_provenance", {})
    l2_tp = r.results.get("L2", {}).get("timing_provenance", {})
    submissions = list(attempt.get("submissions", ()))
    no_int_medians = [
        s["no_intervention_median_s"] for s in submissions
        if s.get("no_intervention_median_s") is not None
    ]
    stat_int_medians = [
        s["stationary_intervention_median_s"] for s in submissions
        if s.get("stationary_intervention_median_s") is not None
    ]
    contract = r.results.get("operating_contract", {})
    requested_probe = float(contract.get("requested_probe_angle_deg", r.probe_angle_deg))
    quantized_probe = float(contract.get("quantized_probe_angle_deg", _motor_angle(requested_probe)))
    r.results["L3"]["timing_provenance"] = dict(
        inherited_run2_cadence_s=timing_src.get("cadence_s"),
        inherited_run2_motion_s_per_deg=timing_src.get("motion_s_per_deg"),
        inherited_l1_session_boot_s=l1_tp.get("session_boot_s", timing_src.get("c3_v1_session_boot_s")),
        inherited_l2_session_boot_s=l2_tp.get("session_boot_s", timing_src.get("c3_v2_session_boot_s")),
        inherited_l2_pre_opening_s=l2_tp.get("pre_opening_s", timing_src.get("c3_v2_pre_opening_s")),
        inherited_l2_cadence_diagnostics=(
            l2_tp.get("observed_l2_cadence_diagnostics") or timing_src.get("l2_cadence_diagnostics")
        ),
        inherited_l2_conservative_request_overhead_s=timing_src.get("l2_conservative_request_overhead_s"),
        inherited_c3_v3_session_boot_s=timing_src.get("c3_v3_session_boot_s"),
        cleanup_margin_s=float(r.guard.cleanup_margin),
        opening_duration_s=attempt.get("opening_duration_s", attempt.get("reserved", 0)),
        pre_opening_s=attempt.get("pre_opening_s"),
        session_boot_s=attempt.get("session_boot_s"),
        block_elapsed_s=attempt.get("elapsed_s"),
        sdk_watchdog_timeout_s=HTTP_TIMEOUT_S,
        max_submission_estimate_s=float(max((s["estimate_s"] for s in submissions), default=0.)),
        max_submission_wall_s=float(max((s["wall_s"] for s in submissions), default=0.)),
        all_submissions_below_watchdog=bool(
            submissions and all(s["wall_s"] < HTTP_TIMEOUT_S and s["estimate_s"] < HTTP_TIMEOUT_S
                                for s in submissions)
        ),
        total_submission_wall_s=float(sum(s["wall_s"] for s in submissions)),
        total_raw_frames=int(sum(s["rows"] for s in submissions)),
        submissions=submissions,
        schedule_admissions=list(r.results["L3"].get("schedule_admissions", ())),
        observed_l3_cadence_diagnostics=dict(
            no_intervention_median_s=statistics.median(no_int_medians) if no_int_medians else None,
            stationary_intervention_median_s=statistics.median(stat_int_medians) if stat_int_medians else None,
        ),
        contracted_observation_unit=dict(
            frames_per_observation=r.m,
            discard_frames_per_change=r.discard,
            settling_wait_ms=r.settling_wait_ms,
            requested_probe_angle_deg=requested_probe,
            quantized_probe_angle_deg=quantized_probe,
            public_observable="vis_3",
        ),
    )


def _canonical_json_bytes(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json, allow_nan=False).encode("utf8")


class _ReadOnlyReplayCustody:
    def log(self, *args, **kwargs):
        raise RuntimeError("Offline L1 replay custody is strictly read-only")

    def save(self, *args, **kwargs):
        raise RuntimeError("Offline L1 replay custody is strictly read-only")

    def seal(self, *args, **kwargs):
        raise RuntimeError("Offline L1 replay custody is strictly read-only")


class _SealedL1ReplayPilot(Pilot):
    """Deterministic, strictly read-only replay of sealed L1 CSVs and events."""

    def __init__(self, c3_v1_root: Path, result: dict, sealed_batches: list[dict], chamber_id: str):
        replay_guard = SimpleNamespace(dc=False, c3_rev=True, c3_l2_rev=False, cleanup_margin=6.0)
        super().__init__(
            adapter=SimpleNamespace(clock=lambda: 0.0, cleanup_ts=math.inf, deadline_ts=math.inf),
            guard=replay_guard,
            custody=_ReadOnlyReplayCustody(),
            result=result,
            seed=0,
            queue=False,
        )
        self._c3_v1_root = c3_v1_root
        self._pending_batches = list(sealed_batches)
        self._legacy_l1_cert_schema = True
        self._start_block("L1", chamber_id, "standard")
        self.max_abs_pol_readback_diff_deg = {"pol_1": 0.0, "pol_2": 0.0}
        self.max_abs_discrete_readback_diff = 0.0

    def _acquire_raw(self, label, instructions):
        if not self._pending_batches:
            raise ValueError(f"Unexpected extra L1 replay submission {label}")
        spec = self._pending_batches.pop(0)
        if label != spec["label"]:
            raise ValueError(f"L1 replay submission order mismatch: expected {spec['label']}, got {label}")
        instructions, excluded = self._operational_plan(instructions)
        if excluded:
            raise ValueError("C3-v1 L1 replay expected zero discarded rows")
        validate("standard", instructions)
        batch = Batch(None)
        for op, *args in instructions:
            if op == "measure":
                batch.measure(args[0], delay=0)
            elif op == "wait":
                batch.wait(args[0])
            else:
                batch.set(*args)
        if batch.instructions != spec["instructions"]:
            raise ValueError(f"Planned wire instructions disagree with sealed events.jsonl for {label}")
        csv_path = self._c3_v1_root / spec["raw"]
        if csv_path.is_symlink() or not csv_path.is_file():
            raise ValueError(f"Missing or invalid sealed raw CSV {spec['raw']}")
        csv_bytes = csv_path.read_bytes()
        if _sha(csv_bytes) != spec["sha256"]:
            raise ValueError(f"Sealed CSV SHA-256 mismatch for {spec['raw']}")
        data = pd.read_csv(io.BytesIO(csv_bytes))
        expected = sum(op[1] for op in instructions if op[0] == "measure")
        required = [*OPTICAL_CHANNELS, "angle_1", "angle_1_digital", "angle_2_digital",
                    *RGB, "current_ls", "timestamp"]
        if (data.empty or len(data) != expected or len(data) != spec["rows"]
                or not data.columns.is_unique or not set(required).issubset(data)
                or not all(pd.api.types.is_numeric_dtype(data[k]) for k in required)
                or not np.isfinite(data[required].to_numpy(dtype=float, na_value=np.nan)).all()
                or not np.all(np.diff(data.timestamp) > 0)):
            raise CalibrationStop(f"Incomplete or invalid sealed measurement frame in {spec['raw']}")
        readings = data[OPTICAL_CHANNELS].to_numpy(dtype=float)
        if (readings < 0).any() or (readings > 65535).any():
            raise CalibrationStop(f"Optical reading outside [0, 65535] ADC domain in {spec['raw']}")
        tracked = dict(self.commanded_settings)
        rgb = {c: tracked[c] for c in RGB if c in tracked}
        expected_rgb = []
        expected_cols = defaultdict(list)
        measured_so_far = 0
        for op, *args in instructions:
            if op == "set":
                tracked[args[0]] = args[1]
                if args[0] in RGB:
                    rgb[args[0]] = args[1]
            elif op == "measure":
                count = args[0]
                if len(rgb) == len(RGB):
                    expected_rgb.extend([tuple(rgb[c] for c in RGB)] * count)
                for col, val in tracked.items():
                    if col not in RGB and col not in expected_cols and measured_so_far:
                        continue
                    expected_cols[col].extend([val] * count)
                measured_so_far += count
        if not expected_rgb or not np.array_equal(data[list(RGB)].to_numpy(), expected_rgb):
            raise CalibrationStop(f"RGB readback disagrees with planned spectrum in {spec['raw']}")
        for col, values in expected_cols.items():
            if col in RGB or len(values) != len(data):
                continue
            if col not in data or not pd.api.types.is_numeric_dtype(data[col]):
                raise CalibrationStop(f"Missing or non-numeric command readback column {col} in {spec['raw']}")
            actual = data[col].to_numpy(dtype=float)
            target = np.asarray(values, dtype=float)
            diff = float(np.max(np.abs(actual - target))) if len(actual) else 0.0
            if col in POLARIZER_COMMANDS:
                self.max_abs_pol_readback_diff_deg[col] = max(self.max_abs_pol_readback_diff_deg[col], diff)
                matched = np.allclose(actual, target, rtol=0., atol=POL_READBACK_ATOL_DEG)
            else:
                self.max_abs_discrete_readback_diff = max(self.max_abs_discrete_readback_diff, diff)
                matched = np.array_equal(actual, target)
            if not matched:
                raise CalibrationStop(f"Command readback disagrees with planned cell for {col} in {spec['raw']}")
        self.commanded_settings = tracked
        if data.timestamp.iloc[0] <= self.last_device_time:
            raise CalibrationStop(f"Device time reversed before {spec['raw']}")
        self.last_device_time = float(data.timestamp.iloc[-1])
        self.last_wall = float(spec["elapsed_s"])
        _, self.positions = self._estimate(instructions)
        self._observe_latency(instructions, data)
        self.block_submissions.append(
            _submission_timing_record(label, data, float(spec["estimate_s"]), self.last_wall, "standard")
        )
        return data.reset_index(drop=True), excluded


def certify_l1_from_sealed(
    c3_v1_dir: Path | str,
    *,
    global_budget_file: Path | str | None = None,
    expected_session_id: str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
) -> dict:
    """Deterministically certify sealed C3-v1 L1 evidence without modifying any file."""
    c3_v1_root = Path(c3_v1_dir).resolve()
    if not c3_v1_root.is_dir() or c3_v1_root.is_symlink():
        raise ValueError("Invalid sealed C3-v1 directory")
    state_path = c3_v1_root / BUDGET_FILE
    if not state_path.is_file() or state_path.is_symlink():
        raise ValueError("Missing sealed C3-v1 pilot_budget_state.json")
    state_bytes = state_path.read_bytes()
    state_sha256 = _sha(state_bytes)
    state = json.loads(state_bytes)
    if (state.get("protocol") != PROTOCOL_ID
            or state.get("calibration_revision") != C3_REVISION
            or state.get("wallet_reconciled") is not True
            or not state.get("calibration")):
        raise ValueError("Sealed C3-v1 budget state is not reconciled or has wrong revision")
    checkpoint = _checkpoint_path(c3_v1_root, state["calibration"])
    manifest_sha256, seal, calibration = _verified_custody(checkpoint, state, state["mode"])
    expected_custody_files = {
        *(raw for _, raw, _ in C3_V1_L1_SUBMISSION_SPECS),
        "pilot_calibration.json", "pilot_report.md", "events.jsonl",
    }
    gross, net = state.get("reserved_credits"), state.get("wallet_delta")
    if (state.get("calibration_sha256") != seal["sha256"]["pilot_calibration.json"]
            or set(seal["sha256"]) != expected_custody_files
            or seal.get("raw_frames") != 4
            or state.get("by_block") != {"L1": gross}
            or calibration.get("calibration_revision") != C3_REVISION
            or calibration.get("wallet_reconciled") is not True
            or calibration.get("cumulative_reserved_credits") != gross
            or calibration.get("cumulative_wallet_delta") != net
            or type(gross) is not int or type(net) is not int
            or not 0 <= net <= gross <= C3_CAP):
        raise ValueError("Sealed C3-v1 custody manifest or budget state failed integrity check")
    mode = state["mode"]
    if mode == "live":
        if (state.get("light") != "lt-aeon-dlpv"
                or manifest_sha256 != C3_V1_MANIFEST_SHA256
                or state_sha256 != C3_V1_STATE_SHA256
                or seal.get("status") != "partial"
                or calibration.get("status") != "partial"
                or gross != 110 or net != 70
                or state.get("global_gross_reserved") != 490
                or state.get("global_net_spent") != 230
                or state.get("provider_reset_refunded_credits") != 120
                or state.get("effective_gross_reserved") != 370):
            raise ValueError("Live C3-v1 custody hashes or ledger totals disagree with Turn-8 specification")
    contract = calibration.get("operating_contract", {})
    if (calibration.get("recipes") != list(DC_CANDIDATES)
            or calibration.get("frames_per_observation") != 1
            or calibration.get("full_detector_grid") is not False
            or calibration.get("queue") is not False
            or contract.get("frames_per_observation") != 1
            or contract.get("discard_frames_per_change") != 0
            or contract.get("settling_wait_ms") != 0
            or contract.get("public_observable") != "vis_3"
            or contract.get("reference_strategy") != "ir_3_branch_aware"):
        raise ValueError("Sealed C3-v1 observation contract disagrees with C3 specification")

    # Verify two-hop parent lineage: L0-v2.1 -> L0-DC-v1.2 -> C3-v1.
    dc_dir_str = state.get("parent_dir")
    if not dc_dir_str or dc_dir_str != calibration.get("parent_dir"):
        raise ValueError("Sealed C3-v1 is missing consistent L0-DC-v1.2 parent_dir")
    dc_root = Path(dc_dir_str).resolve()
    dc_state_bytes = (dc_root / BUDGET_FILE).read_bytes()
    dc_state_sha256 = _sha(dc_state_bytes)
    dc_state = json.loads(dc_state_bytes)
    dc_manifest_sha256, _, dc_cal = _verified_custody(
        _checkpoint_path(dc_root, dc_state["calibration"]), dc_state, dc_state["mode"]
    )
    if (dc_state_sha256 != state.get("parent_state_sha256")
            or dc_state_sha256 != calibration.get("parent_state_sha256")
            or dc_manifest_sha256 != state.get("parent_manifest_sha256")
            or dc_manifest_sha256 != calibration.get("parent_manifest_sha256")
            or dc_cal.get("calibration_revision") != DC_RECOVERY_REVISION
            or dc_state.get("light") != state.get("light")):
        raise ValueError("L0-DC-v1.2 parent lineage disagrees with sealed C3-v1")
    dc_promotion = promote_dc_recipes_v1_1(dc_cal)
    if dc_promotion is None:
        raise ValueError("Parent L0-DC-v1.2 failed DC-RGB-v1.1 promotion verification")
    dc_cadence = _dc_empirical_cadence(dc_root, dc_state["calibration"])
    dc_sessions = [a["session_id"] for b in dc_cal.get("blocks", {}).values()
                   for a in b.get("attempts", ()) if a.get("session_id")]
    if dc_state["mode"] == "live" and (
            dc_manifest_sha256 != DC_RECOVERY_MANIFEST_SHA256
            or dc_state_sha256 != DC_RECOVERY_STATE_SHA256
            or dc_sessions != [DC_RECOVERY_SESSION_ID]):
        raise ValueError("Live L0-DC-v1.2 parent hashes or session ID mismatch")

    anc_dir_str = dc_cal.get("parent_dir")
    if not anc_dir_str:
        raise ValueError("L0-DC-v1.2 is missing its L0-v2.1 ancestor parent_dir")
    anc_root = Path(anc_dir_str).resolve()
    anc_state_bytes = (anc_root / BUDGET_FILE).read_bytes()
    anc_state_sha256 = _sha(anc_state_bytes)
    anc_state = json.loads(anc_state_bytes)
    anc_manifest_sha256, _, anc_cal = _verified_custody(
        _checkpoint_path(anc_root, anc_state["calibration"]), anc_state, anc_state["mode"]
    )
    anc_l0 = anc_cal.get("L0", {})
    clock_fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if (anc_state_sha256 != dc_cal.get("parent_state_sha256")
            or anc_manifest_sha256 != dc_cal.get("parent_manifest_sha256")
            or anc_cal.get("calibration_revision") != CALIBRATION_REVISION
            or anc_state.get("light") != state.get("light")
            or anc_l0.get("clock_valid") is not True
            or not all(k in anc_l0 for k in clock_fields)):
        raise ValueError("L0-v2.1 ancestor lineage or clock calibration mismatch")
    anc_sessions = [a["session_id"] for b in anc_cal.get("blocks", {}).values()
                    for a in b.get("attempts", ()) if a.get("session_id")]
    if anc_state["mode"] == "live" and (
            anc_manifest_sha256 != RUN2_MANIFEST_SHA256
            or anc_sessions != [RUN2_SESSION_ID]):
        raise ValueError("Live L0-v2.1 ancestor manifest hash or session ID mismatch")

    # Verify global pilot budget registry without mutating it.
    budget_target = (Path(global_budget_file).resolve() if global_budget_file is not None
                     else Path(state["global_budget_file"]).resolve())
    if not budget_target.is_file() or budget_target.is_symlink():
        raise ValueError("Missing global budget registry for L1 certification")
    raw_reg = json.loads(budget_target.read_bytes())
    if raw_reg.get("protocol") != PROTOCOL_ID or raw_reg.get("mode") not in (mode, "dry-run"):
        raise ValueError("Global budget registry protocol or mode mismatch")
    all_entries = raw_reg.get("generations", {})
    if (raw_reg.get("global_gross_reserved") != sum(e["reserved_credits"] for e in all_entries.values())
            or raw_reg.get("global_net_spent") != sum(e["wallet_delta"] for e in all_entries.values())):
        raise ValueError("Global budget totals disagree with registered generations")
    ignored = {str(Path(p).resolve()) for p in ignore_generations}
    if str(c3_v1_root) in ignored or str(c3_v1_root) not in all_entries:
        raise ValueError("Sealed C3-v1 generation missing from global budget registry")
    audit_guard = CreditGuard()
    filtered_generations = {}
    filtered_gross = filtered_net = 0
    reached_c3_v1 = False
    for gen_dir, entry in all_entries.items():
        if str(Path(gen_dir).resolve()) in ignored:
            continue
        gen_path = Path(gen_dir) / BUDGET_FILE
        gen_bytes = gen_path.read_bytes()
        gen_state = json.loads(gen_bytes)
        if (entry.get("state_sha256") != _sha(gen_bytes)
                or entry.get("reserved_credits") != gen_state.get("reserved_credits")
                or entry.get("wallet_delta") != gen_state.get("wallet_delta")
                or not 0 <= gen_state["wallet_delta"] <= gen_state["reserved_credits"] <= GLOBAL_CEILING):
            raise ValueError(f"Global budget disagrees with local checkpoint at {gen_dir}")
        normalized_entry = dict(
            reserved_credits=entry["reserved_credits"],
            wallet_delta=entry["wallet_delta"],
            state_sha256=entry["state_sha256"],
        )
        if "manifest_sha256" in entry:
            gen_chk = _checkpoint_path(Path(gen_dir), gen_state["calibration"])
            gen_man_sha, _, _ = _verified_custody(gen_chk, gen_state, gen_state["mode"])
            if gen_man_sha != entry["manifest_sha256"]:
                raise ValueError(f"Registered manifest hash mismatch at {gen_dir}")
            normalized_entry["manifest_sha256"] = gen_man_sha
        elif Path(gen_dir).resolve() == c3_v1_root:
            normalized_entry["manifest_sha256"] = manifest_sha256
        if not reached_c3_v1:
            audit_guard._index_reservations(gen_dir, gen_state)
            audit_guard._provider_reset_refund(gen_path.parent, entry, gen_state, gen_state["mode"])
            filtered_generations[gen_dir] = normalized_entry
            filtered_gross += gen_state["reserved_credits"]
            filtered_net += gen_state["wallet_delta"]
            if Path(gen_dir).resolve() == c3_v1_root:
                reached_c3_v1 = True
    if (filtered_generations[str(c3_v1_root)]["manifest_sha256"] != manifest_sha256
            or filtered_generations[str(c3_v1_root)]["state_sha256"] != state_sha256
            or str(dc_root) not in filtered_generations
            or filtered_generations[str(dc_root)].get("manifest_sha256") != dc_manifest_sha256
            or filtered_generations[str(dc_root)]["state_sha256"] != dc_state_sha256
            or str(anc_root) not in filtered_generations
            or filtered_generations[str(anc_root)].get("manifest_sha256") != anc_manifest_sha256
            or filtered_generations[str(anc_root)]["state_sha256"] != anc_state_sha256):
        raise ValueError("Global budget registry missing verified two-hop ancestor seals")
    reset_refunded = audit_guard.provider_reset_refunded_credits
    effective_gross = filtered_gross - reset_refunded
    if (filtered_gross != state.get("global_gross_reserved")
            or filtered_net != state.get("global_net_spent")
            or reset_refunded != state.get("provider_reset_refunded_credits", 0)
            or effective_gross != state.get("effective_gross_reserved", filtered_gross)):
        raise ValueError("Global budget totals up to C3-v1 disagree with sealed C3-v1 state")
    if mode == "live" and (
            filtered_gross != 490 or filtered_net != 230 or reset_refunded != 120 or effective_gross != 370
            or audit_guard.revision_blocks.get(C3_REVISION) != {"L1": {str(c3_v1_root): 110}}
            or not all("L0" in audit_guard.revision_blocks.get(rev, {})
                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
        raise ValueError("Live global budget history disagrees with Turn-8 pre-L2 checkpoint")

    # Verify session identity, events.jsonl dispatches, and all 4 CSVs (56+48+48+96=248 rows).
    event_rows = [json.loads(line) for line in (checkpoint.parent / "events.jsonl").read_bytes().splitlines()]
    session_events = [e for e in event_rows if e.get("event") == "session"]
    l1_attempts = calibration.get("blocks", {}).get("L1", {}).get("attempts", ())
    if len(session_events) != 1 or len(l1_attempts) != 1:
        raise ValueError("Expected exactly one L1 session in sealed C3-v1 custody")
    session_ev = session_events[0]
    attempt = l1_attempts[0]
    target_session = expected_session_id or (C3_V1_SESSION_ID if mode == "live" else session_ev.get("session_id"))
    if (not isinstance(target_session, str) or not target_session.strip()
            or session_ev.get("session_id") != target_session
            or attempt.get("session_id") != target_session
            or session_ev.get("block") != "L1"
            or session_ev.get("chamber_id") != state.get("light")
            or attempt.get("chamber_id") != state.get("light")
            or session_ev.get("config") != "standard"
            or str(session_ev.get("config_version")) != "1.1"
            or session_ev.get("model") != MODELS["standard"]):
        raise ValueError("Sealed C3-v1 session identity or hardware metadata mismatch")
    if mode == "live" and attempt.get("reason") != "Command readback disagrees with planned cell for pol_1":
        raise ValueError("Unexpected sealed C3-v1 partial stop reason")

    dispatches = [e for e in event_rows if e.get("event") == "dispatch"]
    receiveds = [e for e in event_rows if e.get("event") == "received"]
    if len(dispatches) != 4 or len(receiveds) != 4:
        raise ValueError("Expected exactly 4 L1 dispatch and 4 L1 received events")
    sealed_batches = []
    for (exp_label, exp_raw, exp_rows), disp, recv in zip(
            C3_V1_L1_SUBMISSION_SPECS, dispatches, receiveds, strict=True):
        if (disp.get("block") != "L1" or recv.get("block") != "L1"
                or disp.get("session_id") != target_session or recv.get("session_id") != target_session
                or disp.get("label") != exp_label or recv.get("label") != exp_label
                or disp.get("retries") != 0
                or recv.get("raw") != exp_raw or recv.get("rows") != exp_rows
                or recv.get("sha256") != seal["sha256"].get(exp_raw)):
            raise ValueError(f"Sealed event ledger mismatch for {exp_label} ({exp_raw})")
        sealed_batches.append(dict(
            label=exp_label,
            raw=exp_raw,
            rows=exp_rows,
            sha256=recv["sha256"],
            instructions=disp["instructions"],
            estimate_s=disp["estimate_s"],
            elapsed_s=recv["elapsed_s"],
        ))
    if sum(b["rows"] for b in sealed_batches) != 248:
        raise ValueError("Sealed L1 row count total must equal 248")

    # Execute full signed replay via pinned optical_grid() in strictly read-only memory.
    replay_result = dict(
        protocol=PROTOCOL_ID,
        mode=mode,
        calibration_revision=C3_REVISION,
        wallet_reconciled=True,
        l1_entry_ready=True,
        recipes=list(DC_CANDIDATES),
        frames_per_observation=1,
        full_detector_grid=False,
        operating_contract=json.loads(_encode(contract)),
        provenance_inherited=json.loads(_encode(calibration["provenance_inherited"])),
        l1_entry_qualification=json.loads(_encode(calibration["l1_entry_qualification"])),
    )
    replay_pilot = _SealedL1ReplayPilot(c3_v1_root, replay_result, sealed_batches, state["light"])
    optical_grid(replay_pilot)
    if replay_pilot._pending_batches:
        raise ValueError("Offline L1 replay did not consume all 4 sealed CSVs")
    replay_attempt = dict(
        attempt,
        status="certified_offline",
        submissions=list(replay_pilot.block_submissions),
    )
    _finalize_l1_timing_provenance(replay_pilot, replay_attempt)
    l1_materialized = json.loads(_encode(replay_pilot.results["L1"]))
    replay_result["L1"] = l1_materialized
    ready_l1 = _ready(replay_result, "L1")
    tp = l1_materialized.get("timing_provenance", {})
    if (not ready_l1
            or tuple(l1_materialized.get("b_mode", ())) != (0, 3)
            or l1_materialized.get("signed_fault_verification", {}).get("passed") is not True
            or tp.get("total_raw_frames") != 248
            or [s["rows"] for s in tp.get("submissions", ())] != [56, 48, 48, 96]
            or replay_pilot.max_abs_discrete_readback_diff != 0.0):
        raise CalibrationStop("Offline L1 replay failed qualification or frame completeness checks")
    if mode == "live" and l1_materialized.get("centered_nominal_signal") != C3_V1_CENTERED_NOMINAL_SIGNAL:
        raise CalibrationStop("Live C3-v1 centered_nominal_signal disagrees with {G255: 257.5, B255: 464.0, C255: 719.5}")

    finished_events = [e for e in event_rows if e.get("event") == "finished"]
    sealed_finished_utc = finished_events[-1]["utc"] if finished_events else session_ev.get("utc")
    cert_payload = dict(
        certificate_version=C3_L1_CERT_VERSION,
        protocol=PROTOCOL_ID,
        mode=mode,
        source_calibration_revision=C3_REVISION,
        authorized_child_revision=C3_L2_REVISION,
        authorized_child_blocks=["L2"],
        chamber_id=state["light"],
        session_id=target_session,
        sealed_finished_utc=sealed_finished_utc,
        sealed_runner_sha256=calibration["software"]["runner_sha256"],
        source_c3_v1=dict(
            dir=str(c3_v1_root),
            sealed_status=seal["status"],
            manifest_sha256=manifest_sha256,
            state_sha256=state_sha256,
            calibration_sha256=seal["sha256"]["pilot_calibration.json"],
            events_sha256=seal["sha256"]["events.jsonl"],
            report_sha256=seal["sha256"]["pilot_report.md"],
            raw_csv_sha256={raw: seal["sha256"][raw] for _, raw, _ in C3_V1_L1_SUBMISSION_SPECS},
            raw_csv_rows={raw: rows for _, raw, rows in C3_V1_L1_SUBMISSION_SPECS},
            total_raw_frames=248,
            reserved_credits=gross,
            wallet_delta=net,
            wallet_reconciled=True,
            sealed_global_budget_file=state.get("global_budget_file"),
        ),
        lineage=dict(
            ancestor_l0_v2_1=dict(
                revision=CALIBRATION_REVISION,
                dir=str(anc_root),
                manifest_sha256=anc_manifest_sha256,
                state_sha256=anc_state_sha256,
                session_ids=anc_sessions,
            ),
            parent_l0_dc_v1_2=dict(
                revision=DC_RECOVERY_REVISION,
                dir=str(dc_root),
                manifest_sha256=dc_manifest_sha256,
                state_sha256=dc_state_sha256,
                session_ids=dc_sessions,
                dc_cadence_diagnostics=dc_cadence,
            ),
            c3_v1=dict(
                revision=C3_REVISION,
                dir=str(c3_v1_root),
                manifest_sha256=manifest_sha256,
                state_sha256=state_sha256,
                session_id=target_session,
            ),
        ),
        global_budget_snapshot=dict(
            protocol=PROTOCOL_ID,
            mode=mode,
            generations=filtered_generations,
            revision_blocks=audit_guard.revision_blocks,
            global_gross_reserved=filtered_gross,
            global_net_spent=filtered_net,
            provider_reset_refunded_credits=reset_refunded,
            effective_gross_reserved=effective_gross,
        ),
        readback_verification=dict(
            polarizer_commands=list(POLARIZER_COMMANDS),
            pol_readback_atol_deg=POL_READBACK_ATOL_DEG,
            pol_readback_rtol=0.0,
            discrete_exact_equality=True,
            max_abs_discrete_readback_diff=replay_pilot.max_abs_discrete_readback_diff,
            max_abs_pol_1_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_1"],
            max_abs_pol_2_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_2"],
            monotonic_timestamps_verified=True,
            six_channel_headroom_and_floor_verified=True,
        ),
        ready_L1=True,
        L1=l1_materialized,
    )
    cert_payload["certificate_sha256"] = _sha(_canonical_json_bytes(cert_payload))
    return cert_payload


def verify_l1_certificate(
    certificate: Path | str | dict,
    c3_v1_dir: Path | str,
    *,
    global_budget_file: Path | str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
    mode: str | None = None,
) -> dict:
    """Verify L1 certificate self-digest AND exact deterministic replay against sealed custody."""
    c3_v1_root = Path(c3_v1_dir).resolve()
    if isinstance(certificate, (str, Path)):
        cert_path = Path(certificate).resolve()
        if cert_path.is_symlink() or not cert_path.is_file():
            raise ValueError("Missing or invalid L1 certificate file")
        if cert_path.is_relative_to(c3_v1_root):
            raise ValueError("L1 certificate must reside outside the sealed C3-v1 parent directory")
        try:
            cert = json.loads(cert_path.read_text(encoding="utf8"))
        except Exception as exc:
            raise ValueError("Malformed L1 certificate JSON") from exc
    elif isinstance(certificate, dict):
        cert = json.loads(_encode(certificate))
    else:
        raise ValueError("Expected an L1 certificate path or dictionary")

    if (not isinstance(cert, dict)
            or cert.get("certificate_version") != C3_L1_CERT_VERSION
            or cert.get("protocol") != PROTOCOL_ID
            or cert.get("ready_L1") is not True
            or not isinstance(cert.get("certificate_sha256"), str)):
        raise ValueError("Invalid L1 certificate schema or version")
    if mode == "live" and cert.get("mode") != "live":
        raise ValueError("Live C3-v2 requires a live L1 certificate")
    body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    if _sha(_canonical_json_bytes(body)) != cert["certificate_sha256"]:
        raise ValueError("L1 certificate self-integrity digest mismatch")
    recomputed = certify_l1_from_sealed(
        c3_v1_root,
        global_budget_file=global_budget_file,
        ignore_generations=ignore_generations,
    )
    if cert != recomputed:
        raise ValueError("L1 certificate disagrees with sealed C3-v1 custody, lineage or replay")
    return recomputed


class _SealedL2ReplayPilot(Pilot):
    """Deterministic, strictly read-only replay of sealed C3-v2 L2 CSVs and events."""

    def __init__(self, c3_v2_root: Path, result: dict, sealed_batches: list[dict], chamber_id: str, seed: int):
        replay_guard = SimpleNamespace(
            dc=False, c3_rev=False, c3_l2_rev=True, c3_l3_rev=False, cleanup_margin=6.0
        )
        super().__init__(
            adapter=SimpleNamespace(clock=lambda: 0.0, cleanup_ts=math.inf, deadline_ts=math.inf),
            guard=replay_guard,
            custody=_ReadOnlyReplayCustody(),
            result=result,
            seed=seed,
            queue=False,
        )
        self._c3_v2_root = c3_v2_root
        self._pending_batches = list(sealed_batches)
        self.consumed_frames: list[tuple[str, pd.DataFrame]] = []
        self._start_block("L2", chamber_id, "standard")
        self.max_abs_pol_readback_diff_deg = {"pol_1": 0.0, "pol_2": 0.0}
        self.max_abs_discrete_readback_diff = 0.0

    def _acquire_raw(self, label, instructions):
        if not self._pending_batches:
            raise ValueError(f"Unexpected extra L2 replay submission {label}")
        spec = self._pending_batches.pop(0)
        if label != spec["label"]:
            raise ValueError(f"L2 replay submission order mismatch: expected {spec['label']}, got {label}")
        instructions, excluded = self._operational_plan(instructions)
        if excluded:
            raise ValueError("C3-v2 L2 replay expected zero discarded rows")
        validate("standard", instructions)
        batch = Batch(None)
        for op, *args in instructions:
            if op == "measure":
                batch.measure(args[0], delay=0)
            elif op == "wait":
                batch.wait(args[0])
            else:
                batch.set(*args)
        if batch.instructions != spec["instructions"]:
            raise ValueError(f"Planned wire instructions disagree with sealed events.jsonl for {label}")
        csv_path = self._c3_v2_root / spec["raw"]
        if csv_path.is_symlink() or not csv_path.is_file():
            raise ValueError(f"Missing or invalid sealed raw CSV {spec['raw']}")
        csv_bytes = csv_path.read_bytes()
        if _sha(csv_bytes) != spec["sha256"]:
            raise ValueError(f"Sealed CSV SHA-256 mismatch for {spec['raw']}")
        data = pd.read_csv(io.BytesIO(csv_bytes))
        expected = sum(op[1] for op in instructions if op[0] == "measure")
        required = [*OPTICAL_CHANNELS, "angle_1", "angle_1_digital", "angle_2_digital",
                    *RGB, "current_ls", "timestamp"]
        if (data.empty or len(data) != expected or len(data) != spec["rows"]
                or not data.columns.is_unique or not set(required).issubset(data)
                or not all(pd.api.types.is_numeric_dtype(data[k]) for k in required)
                or not np.isfinite(data[required].to_numpy(dtype=float, na_value=np.nan)).all()
                or not np.all(np.diff(data.timestamp) > 0)):
            raise CalibrationStop(f"Incomplete or invalid sealed measurement frame in {spec['raw']}")
        readings = data[OPTICAL_CHANNELS].to_numpy(dtype=float)
        if (readings < 0).any() or (readings > 65535).any():
            raise CalibrationStop(f"Optical reading outside [0, 65535] ADC domain in {spec['raw']}")
        tracked = dict(self.commanded_settings)
        rgb = {c: tracked[c] for c in RGB if c in tracked}
        expected_rgb = []
        expected_cols = defaultdict(list)
        measured_so_far = 0
        for op, *args in instructions:
            if op == "set":
                tracked[args[0]] = args[1]
                if args[0] in RGB:
                    rgb[args[0]] = args[1]
            elif op == "measure":
                count = args[0]
                if len(rgb) == len(RGB):
                    expected_rgb.extend([tuple(rgb[c] for c in RGB)] * count)
                for col, val in tracked.items():
                    if col not in RGB and col not in expected_cols and measured_so_far:
                        continue
                    expected_cols[col].extend([val] * count)
                measured_so_far += count
        if not expected_rgb or not np.array_equal(data[list(RGB)].to_numpy(), expected_rgb):
            raise CalibrationStop(f"RGB readback disagrees with planned spectrum in {spec['raw']}")
        for col, values in expected_cols.items():
            if col in RGB or len(values) != len(data):
                continue
            if col not in data or not pd.api.types.is_numeric_dtype(data[col]):
                raise CalibrationStop(f"Missing or non-numeric command readback column {col} in {spec['raw']}")
            actual = data[col].to_numpy(dtype=float)
            target = np.asarray(values, dtype=float)
            diff = float(np.max(np.abs(actual - target))) if len(actual) else 0.0
            if col in POLARIZER_COMMANDS:
                self.max_abs_pol_readback_diff_deg[col] = max(self.max_abs_pol_readback_diff_deg[col], diff)
                matched = np.allclose(actual, target, rtol=0., atol=POL_READBACK_ATOL_DEG)
            else:
                self.max_abs_discrete_readback_diff = max(self.max_abs_discrete_readback_diff, diff)
                matched = np.array_equal(actual, target)
            if not matched:
                raise CalibrationStop(f"Command readback disagrees with planned cell for {col} in {spec['raw']}")
        self.commanded_settings = tracked
        if data.timestamp.iloc[0] <= self.last_device_time:
            raise CalibrationStop(f"Device time reversed before {spec['raw']}")
        self.last_device_time = float(data.timestamp.iloc[-1])
        self.last_wall = float(spec["elapsed_s"])
        _, self.positions = self._estimate(instructions)
        self._observe_latency(instructions, data)
        self.block_submissions.append(
            _submission_timing_record(label, data, float(spec["estimate_s"]), self.last_wall, "standard")
        )
        clean_df = data.reset_index(drop=True)
        self.consumed_frames.append((label, clean_df))
        return clean_df, excluded


def certify_l2_from_sealed(
    c3_v2_dir: Path | str,
    *,
    c3_v1_dir: Path | str | None = None,
    l1_certificate: Path | str | dict | None = None,
    global_budget_file: Path | str | None = None,
    expected_session_id: str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
    seed: int = 20261218,
) -> dict:
    """Deterministically certify sealed C3-v2 L2 evidence while preserving its original failed gate."""
    c3_v2_root = Path(c3_v2_dir).resolve()
    if not c3_v2_root.is_dir() or c3_v2_root.is_symlink():
        raise ValueError("Invalid sealed C3-v2 directory")
    state_path = c3_v2_root / BUDGET_FILE
    if not state_path.is_file() or state_path.is_symlink():
        raise ValueError("Missing sealed C3-v2 pilot_budget_state.json")
    state_bytes = state_path.read_bytes()
    state_sha256 = _sha(state_bytes)
    state = json.loads(state_bytes)
    if (state.get("protocol") != PROTOCOL_ID
            or state.get("calibration_revision") != C3_L2_REVISION
            or state.get("wallet_reconciled") is not True
            or state.get("l1_entry_ready") is not True
            or state.get("l1_certified") is not True
            or state.get("l2_ready") is not False
            or not state.get("calibration")):
        raise ValueError("Sealed C3-v2 budget state failed reconciliation, revision or non-qualification check")
    checkpoint = _checkpoint_path(c3_v2_root, state["calibration"])
    manifest_sha256, seal, calibration = _verified_custody(checkpoint, state, state["mode"])
    expected_custody_files = {
        *(raw for _, raw, _ in C3_V2_L2_SUBMISSION_SPECS),
        "pilot_calibration.json", "pilot_report.md", "events.jsonl",
    }
    gross, net = state.get("reserved_credits"), state.get("wallet_delta")
    if (state.get("calibration_sha256") != seal["sha256"]["pilot_calibration.json"]
            or set(seal["sha256"]) != expected_custody_files
            or seal.get("raw_frames") != 3
            or state.get("by_block") != {"L2": gross}
            or calibration.get("calibration_revision") != C3_L2_REVISION
            or calibration.get("wallet_reconciled") is not True
            or calibration.get("l2_ready") is not False
            or calibration.get("L2", {}).get("qualified_reference") is not None
            or calibration.get("cumulative_reserved_credits") != gross
            or calibration.get("cumulative_wallet_delta") != net
            or type(gross) is not int or type(net) is not int
            or not 0 <= net <= gross <= C3_L2_CAP):
        raise ValueError("Sealed C3-v2 custody manifest, budget state or original failed gate check failed")
    if type(seed) is not int or seed < 0 or calibration.get("seed_commitment") != _sha(str(seed).encode()):
        raise ValueError("Seed disagrees with sealed C3-v2 seed_commitment")

    mode = state["mode"]
    if mode == "live":
        if (state.get("light") != "lt-aeon-dlpv"
                or manifest_sha256 != C3_V2_MANIFEST_SHA256
                or state_sha256 != C3_V2_STATE_SHA256
                or seal.get("status") != "partial"
                or calibration.get("status") != "partial"
                or gross != 145 or net != 113
                or state.get("global_gross_reserved") != 635
                or state.get("global_net_spent") != 343
                or state.get("provider_reset_refunded_credits") != 120
                or state.get("effective_gross_reserved") != 515):
            raise ValueError("Live C3-v2 custody hashes or ledger totals disagree with Turn-10 specification")
    contract = calibration.get("operating_contract", {})
    if (calibration.get("recipes") != list(DC_CANDIDATES)
            or calibration.get("frames_per_observation") != 1
            or calibration.get("full_detector_grid") is not False
            or calibration.get("queue") is not False
            or contract.get("version") != C3_V2_CONTRACT_VERSION
            or contract.get("frames_per_observation") != 1
            or contract.get("discard_frames_per_change") != 0
            or contract.get("settling_wait_ms") != 0
            or contract.get("requested_probe_angle_deg") != C3_L2_PROBE_ANGLE_DEG
            or contract.get("quantized_probe_angle_deg") != _motor_angle(C3_L2_PROBE_ANGLE_DEG)
            or contract.get("public_observable") != "vis_3"
            or contract.get("reference_strategy") != "ir_3_branch_aware"):
        raise ValueError("Sealed C3-v2 observation contract disagrees with Turn-8/Turn-10 specification")

    c3_v1_dir_str = str(c3_v1_dir) if c3_v1_dir is not None else state.get("parent_dir")
    if not c3_v1_dir_str or Path(c3_v1_dir_str).resolve() != Path(calibration.get("parent_dir", "")).resolve():
        raise ValueError("Sealed C3-v2 is missing consistent C3-v1 parent_dir")
    c3_v1_root = Path(c3_v1_dir_str).resolve()
    budget_target = (Path(global_budget_file).resolve() if global_budget_file is not None
                     else Path(state["global_budget_file"]).resolve())
    if not budget_target.is_file() or budget_target.is_symlink():
        raise ValueError("Missing global budget registry for L2 certification")
    l1_cert_target = l1_certificate if l1_certificate is not None else state.get("l1_certificate_file")
    if l1_cert_target is None:
        raise ValueError("Missing L1 certificate for L2 certification")
    verified_l1 = verify_l1_certificate(
        l1_cert_target,
        c3_v1_root,
        global_budget_file=budget_target,
        ignore_generations=ignore_generations,
        mode=mode,
    )
    if (state.get("l1_certificate_sha256") != verified_l1["certificate_sha256"]
            or calibration.get("l1_certificate_sha256") != verified_l1["certificate_sha256"]
            or state.get("parent_manifest_sha256") != verified_l1["source_c3_v1"]["manifest_sha256"]
            or calibration.get("parent_manifest_sha256") != verified_l1["source_c3_v1"]["manifest_sha256"]
            or state.get("parent_state_sha256") != verified_l1["source_c3_v1"]["state_sha256"]
            or calibration.get("parent_state_sha256") != verified_l1["source_c3_v1"]["state_sha256"]
            or verified_l1["chamber_id"] != state.get("light")):
        raise ValueError("Sealed C3-v2 parent C3-v1 lineage or L1 certificate binding mismatch")

    dc_root = Path(verified_l1["lineage"]["parent_l0_dc_v1_2"]["dir"]).resolve()
    anc_root = Path(verified_l1["lineage"]["ancestor_l0_v2_1"]["dir"]).resolve()

    raw_reg = json.loads(budget_target.read_bytes())
    if raw_reg.get("protocol") != PROTOCOL_ID or raw_reg.get("mode") not in (mode, "dry-run"):
        raise ValueError("Global budget registry protocol or mode mismatch")
    all_entries = raw_reg.get("generations", {})
    if (raw_reg.get("global_gross_reserved") != sum(e["reserved_credits"] for e in all_entries.values())
            or raw_reg.get("global_net_spent") != sum(e["wallet_delta"] for e in all_entries.values())):
        raise ValueError("Global budget totals disagree with registered generations")
    ignored = {str(Path(p).resolve()) for p in ignore_generations}
    if str(c3_v2_root) in ignored or str(c3_v2_root) not in all_entries:
        raise ValueError("Sealed C3-v2 generation missing from global budget registry")

    audit_guard = CreditGuard()
    filtered_generations = {}
    filtered_gross = filtered_net = 0
    reached_c3_v2 = False
    for gen_dir, entry in all_entries.items():
        if str(Path(gen_dir).resolve()) in ignored:
            continue
        gen_path = Path(gen_dir) / BUDGET_FILE
        gen_bytes = gen_path.read_bytes()
        gen_state = json.loads(gen_bytes)
        if (entry.get("state_sha256") != _sha(gen_bytes)
                or entry.get("reserved_credits") != gen_state.get("reserved_credits")
                or entry.get("wallet_delta") != gen_state.get("wallet_delta")
                or not 0 <= gen_state["wallet_delta"] <= gen_state["reserved_credits"] <= GLOBAL_CEILING):
            raise ValueError(f"Global budget disagrees with local checkpoint at {gen_dir}")
        normalized_entry = dict(
            reserved_credits=entry["reserved_credits"],
            wallet_delta=entry["wallet_delta"],
            state_sha256=entry["state_sha256"],
        )
        if "manifest_sha256" in entry:
            gen_chk = _checkpoint_path(Path(gen_dir), gen_state["calibration"])
            gen_man_sha, _, _ = _verified_custody(gen_chk, gen_state, gen_state["mode"])
            if gen_man_sha != entry["manifest_sha256"]:
                raise ValueError(f"Registered manifest hash mismatch at {gen_dir}")
            normalized_entry["manifest_sha256"] = gen_man_sha
        elif Path(gen_dir).resolve() == c3_v2_root:
            normalized_entry["manifest_sha256"] = manifest_sha256
        elif Path(gen_dir).resolve() == c3_v1_root:
            normalized_entry["manifest_sha256"] = verified_l1["source_c3_v1"]["manifest_sha256"]
        if not reached_c3_v2:
            audit_guard._index_reservations(gen_dir, gen_state)
            audit_guard._provider_reset_refund(gen_path.parent, entry, gen_state, gen_state["mode"])
            filtered_generations[gen_dir] = normalized_entry
            filtered_gross += gen_state["reserved_credits"]
            filtered_net += gen_state["wallet_delta"]
            if Path(gen_dir).resolve() == c3_v2_root:
                reached_c3_v2 = True

    if (filtered_generations[str(c3_v2_root)]["manifest_sha256"] != manifest_sha256
            or filtered_generations[str(c3_v2_root)]["state_sha256"] != state_sha256
            or str(c3_v1_root) not in filtered_generations
            or filtered_generations[str(c3_v1_root)].get("manifest_sha256") != verified_l1["source_c3_v1"]["manifest_sha256"]
            or filtered_generations[str(c3_v1_root)]["state_sha256"] != verified_l1["source_c3_v1"]["state_sha256"]
            or str(dc_root) not in filtered_generations
            or filtered_generations[str(dc_root)].get("manifest_sha256") != verified_l1["lineage"]["parent_l0_dc_v1_2"]["manifest_sha256"]
            or filtered_generations[str(dc_root)]["state_sha256"] != verified_l1["lineage"]["parent_l0_dc_v1_2"]["state_sha256"]
            or str(anc_root) not in filtered_generations
            or filtered_generations[str(anc_root)].get("manifest_sha256") != verified_l1["lineage"]["ancestor_l0_v2_1"]["manifest_sha256"]
            or filtered_generations[str(anc_root)]["state_sha256"] != verified_l1["lineage"]["ancestor_l0_v2_1"]["state_sha256"]):
        raise ValueError("Global budget registry missing verified three-hop ancestor seals up to C3-v2")
    reset_refunded = audit_guard.provider_reset_refunded_credits
    effective_gross = filtered_gross - reset_refunded
    if (filtered_gross != state.get("global_gross_reserved")
            or filtered_net != state.get("global_net_spent")
            or reset_refunded != state.get("provider_reset_refunded_credits", 0)
            or effective_gross != state.get("effective_gross_reserved", filtered_gross)):
        raise ValueError("Global budget totals up to C3-v2 disagree with sealed C3-v2 state")
    if mode == "live" and (
            filtered_gross != 635 or filtered_net != 343 or reset_refunded != 120 or effective_gross != 515
            or audit_guard.revision_blocks.get(C3_L2_REVISION) != {"L2": {str(c3_v2_root): 145}}
            or audit_guard.revision_blocks.get(C3_REVISION) != {"L1": {str(c3_v1_root): 110}}
            or not all("L0" in audit_guard.revision_blocks.get(rev, {})
                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
        raise ValueError("Live global budget history disagrees with Turn-10 pre-L3 checkpoint")

    event_rows = [json.loads(line) for line in (checkpoint.parent / "events.jsonl").read_bytes().splitlines()]
    session_events = [e for e in event_rows if e.get("event") == "session"]
    l2_attempts = calibration.get("blocks", {}).get("L2", {}).get("attempts", ())
    if len(session_events) != 1 or len(l2_attempts) != 1:
        raise ValueError("Expected exactly one L2 session in sealed C3-v2 custody")
    session_ev = session_events[0]
    attempt = l2_attempts[0]
    target_session = expected_session_id or (C3_V2_SESSION_ID if mode == "live" else session_ev.get("session_id"))
    if (not isinstance(target_session, str) or not target_session.strip()
            or session_ev.get("session_id") != target_session
            or attempt.get("session_id") != target_session
            or session_ev.get("block") != "L2"
            or session_ev.get("chamber_id") != state.get("light")
            or attempt.get("chamber_id") != state.get("light")
            or session_ev.get("config") != "standard"
            or str(session_ev.get("config_version")) != "1.1"
            or session_ev.get("model") != MODELS["standard"]):
        raise ValueError("Sealed C3-v2 session identity or hardware metadata mismatch")
    expected_stop_reason = "Branch-aware IR reference failed qualification under C3-v2"
    if attempt.get("reason") != expected_stop_reason:
        raise ValueError("Unexpected sealed C3-v2 partial stop reason")

    dispatches = [e for e in event_rows if e.get("event") == "dispatch"]
    receiveds = [e for e in event_rows if e.get("event") == "received"]
    if len(dispatches) != 3 or len(receiveds) != 3:
        raise ValueError("Expected exactly 3 L2 dispatch and 3 L2 received events")
    sealed_batches = []
    for (exp_label, exp_raw, exp_rows), disp, recv in zip(
            C3_V2_L2_SUBMISSION_SPECS, dispatches, receiveds, strict=True):
        if (disp.get("block") != "L2" or recv.get("block") != "L2"
                or disp.get("session_id") != target_session or recv.get("session_id") != target_session
                or disp.get("label") != exp_label or recv.get("label") != exp_label
                or disp.get("retries") != 0
                or recv.get("raw") != exp_raw or recv.get("rows") != exp_rows
                or recv.get("sha256") != seal["sha256"].get(exp_raw)):
            raise ValueError(f"Sealed event ledger mismatch for {exp_label} ({exp_raw})")
        sealed_batches.append(dict(
            label=exp_label,
            raw=exp_raw,
            rows=exp_rows,
            sha256=recv["sha256"],
            instructions=disp["instructions"],
            estimate_s=disp["estimate_s"],
            elapsed_s=recv["elapsed_s"],
        ))
    if sum(b["rows"] for b in sealed_batches) != 648:
        raise ValueError("Sealed L2 row count total must equal 648")

    replay_result = dict(
        protocol=PROTOCOL_ID,
        mode=mode,
        calibration_revision=C3_L2_REVISION,
        wallet_reconciled=True,
        l1_entry_ready=True,
        l1_certified=True,
        recipes=list(DC_CANDIDATES),
        frames_per_observation=1,
        full_detector_grid=False,
        reference_mode="auto",
        operating_contract=json.loads(_encode(contract)),
        provenance_inherited=json.loads(_encode(calibration["provenance_inherited"])),
        l1_entry_qualification=json.loads(_encode(calibration["l1_entry_qualification"])),
        l1_certificate_summary=json.loads(_encode(calibration["l1_certificate_summary"])),
        L1=json.loads(_encode(verified_l1["L1"])),
    )
    replay_pilot = _SealedL2ReplayPilot(c3_v2_root, replay_result, sealed_batches, state["light"], seed=seed)
    caught_reason = None
    try:
        optical_reference(replay_pilot)
    except CalibrationStop as stop_exc:
        caught_reason = str(stop_exc)
    if caught_reason != expected_stop_reason:
        raise CalibrationStop("Offline L2 replay did not reproduce original C3-v2 qualification stop")
    if replay_pilot._pending_batches or len(replay_pilot.consumed_frames) != 3:
        raise ValueError("Offline L2 replay did not consume all 3 sealed CSVs")

    replay_attempt = dict(
        attempt,
        status="evidence_certified_offline",
        submissions=list(replay_pilot.block_submissions),
    )
    _finalize_l2_timing_provenance(replay_pilot, replay_attempt)
    l2_materialized = json.loads(_encode(replay_pilot.results["L2"]))
    spectral_monitoring = _summarize_upstream_spectral_ratios(replay_pilot.consumed_frames, list(DC_CANDIDATES))
    l2_materialized["upstream_spectral_monitoring"] = spectral_monitoring
    max_settled_cond_bias = float(max(abs(c["settled_bias"]) for c in l2_materialized["conditional_bias"]))
    l2_materialized["max_settled_conditional_bias"] = max_settled_cond_bias
    replay_result["L2"] = l2_materialized

    if _ready(replay_result, "L2"):
        raise CalibrationStop("Offline L2 evidence replay must preserve _ready(..., 'L2') == False")

    tp = l2_materialized.get("timing_provenance", {})
    sealed_l2 = calibration.get("L2", {})
    for exact_key in (
        "qualified_reference", "f_cal_by_branch", "theta_0_ir_deg_by_level", "dark_floor",
        "upper_knot_commands_deg", "upper_knot_branches", "held_out", "conditional_bias",
        "signed_angle_residuals", "mode_bias", "cycle_bias_upper95", "max_conditional_bias",
        "max_switch_transient", "max_first_obs_error", "max_prediction_error",
        "near_extinction_floor_rows", "operational_low_clipped", "operational_vis_low_clipped",
        "high_clipped", "clipped", "unsupported_reference_extrapolation", "fallback_skipped_reason",
    ):
        if l2_materialized.get(exact_key) != sealed_l2.get(exact_key):
            raise CalibrationStop(f"Offline L2 replay disagreed with sealed calibration on {exact_key}")

    exceeded_cond_cells = [
        c for c in l2_materialized["conditional_bias"] if abs(c["first_obs_bias"]) >= EPSILON_L / 4
    ]
    exceeded_switch_cells = [
        c for c in l2_materialized["conditional_bias"] if abs(c["switch_transient"]) >= EPSILON_L / 4
    ]
    censored_bound = float(l2_materialized["near_extinction_floor_rows"]["max_error_bound"])
    if (l2_materialized.get("qualified_reference") is not None
            or l2_materialized.get("clipped") is not False
            or l2_materialized.get("operational_low_clipped") is not False
            or l2_materialized.get("high_clipped") is not False
            or l2_materialized.get("unsupported_reference_extrapolation") is not False
            or l2_materialized.get("fallback_validated") is not False
            or l2_materialized.get("fallback_skipped_reason") != "suppressed_c3_v2_ir_only"
            or not (0.0 <= censored_bound < EPSILON_L)
            or not (0.0 < l2_materialized["max_first_obs_error"] < EPSILON_L)
            or not (0.0 < l2_materialized["max_prediction_error"] < EPSILON_L)
            or not (0.0 <= max_settled_cond_bias < EPSILON_L / 4)
            or max(l2_materialized["cycle_bias_upper95"].values()) >= EPSILON_L / 4
            or not exceeded_cond_cells
            or not exceeded_switch_cells
            or tp.get("total_raw_frames") != 648
            or [s["rows"] for s in tp.get("submissions", ())] != [216, 216, 216]
            or tp.get("all_submissions_below_watchdog") is not True
            or replay_pilot.max_abs_discrete_readback_diff != 0.0):
        raise CalibrationStop("Offline L2 evidence replay failed integrity, error bound or exceedance reproduction")

    if mode == "live":
        if (len(exceeded_cond_cells) != 1
                or (exceeded_cond_cells[0]["level"], exceeded_cond_cells[0]["angle"], exceeded_cond_cells[0]["mode"])
                != ("B255", 30.0375, "A")
                or len(exceeded_switch_cells) != 1
                or (exceeded_switch_cells[0]["level"], exceeded_switch_cells[0]["angle"], exceeded_switch_cells[0]["mode"])
                != ("C255", 30.0375, "B")):
            raise CalibrationStop("Live C3-v2 exceedances disagree with Turn-10 forensic specification")

    finished_events = [e for e in event_rows if e.get("event") == "finished"]
    sealed_finished_utc = finished_events[-1]["utc"] if finished_events else session_ev.get("utc")
    cert_payload = dict(
        certificate_version=C3_L2_CERT_VERSION,
        protocol=PROTOCOL_ID,
        mode=mode,
        source_calibration_revision=C3_L2_REVISION,
        acquisition_complete=True,
        original_gate_passed=False,
        qualified_reference=None,
        l2_ready=False,
        candidate_reference="ir_3_branch_aware",
        eligible_for_l3_transfer_check=True,
        authorized_child_revision=C3_L3_REVISION,
        authorized_child_blocks=["L3"],
        chamber_id=state["light"],
        session_id=target_session,
        seed=seed,
        seed_commitment=calibration["seed_commitment"],
        sealed_finished_utc=sealed_finished_utc,
        sealed_runner_sha256=calibration["software"]["runner_sha256"],
        l1_certificate_version=verified_l1["certificate_version"],
        l1_certificate_sha256=verified_l1["certificate_sha256"],
        source_c3_v2=dict(
            dir=str(c3_v2_root),
            sealed_status=seal["status"],
            manifest_sha256=manifest_sha256,
            state_sha256=state_sha256,
            calibration_sha256=seal["sha256"]["pilot_calibration.json"],
            events_sha256=seal["sha256"]["events.jsonl"],
            report_sha256=seal["sha256"]["pilot_report.md"],
            raw_csv_sha256={raw: seal["sha256"][raw] for _, raw, _ in C3_V2_L2_SUBMISSION_SPECS},
            raw_csv_rows={raw: rows for _, raw, rows in C3_V2_L2_SUBMISSION_SPECS},
            total_raw_frames=648,
            reserved_credits=gross,
            wallet_delta=net,
            wallet_reconciled=True,
            sealed_global_budget_file=state.get("global_budget_file"),
        ),
        lineage=dict(
            ancestor_l0_v2_1=verified_l1["lineage"]["ancestor_l0_v2_1"],
            ancestor_l0_dc_v1_2=verified_l1["lineage"]["parent_l0_dc_v1_2"],
            parent_c3_v1=dict(
                verified_l1["lineage"]["c3_v1"],
                l1_certificate_version=verified_l1["certificate_version"],
                l1_certificate_sha256=verified_l1["certificate_sha256"],
            ),
            c3_v2=dict(
                revision=C3_L2_REVISION,
                dir=str(c3_v2_root),
                manifest_sha256=manifest_sha256,
                state_sha256=state_sha256,
                session_id=target_session,
            ),
        ),
        global_budget_snapshot=dict(
            protocol=PROTOCOL_ID,
            mode=mode,
            generations=filtered_generations,
            revision_blocks=audit_guard.revision_blocks,
            global_gross_reserved=filtered_gross,
            global_net_spent=filtered_net,
            provider_reset_refunded_credits=reset_refunded,
            effective_gross_reserved=effective_gross,
        ),
        readback_verification=dict(
            polarizer_commands=list(POLARIZER_COMMANDS),
            pol_readback_atol_deg=POL_READBACK_ATOL_DEG,
            pol_readback_rtol=0.0,
            discrete_exact_equality=True,
            max_abs_discrete_readback_diff=replay_pilot.max_abs_discrete_readback_diff,
            max_abs_pol_1_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_1"],
            max_abs_pol_2_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_2"],
            monotonic_timestamps_verified=True,
            six_channel_headroom_and_floor_verified=True,
        ),
        gate_reproduction=dict(
            original_gate_passed=False,
            original_stop_reason=caught_reason,
            epsilon_L=EPSILON_L,
            cell_bias_threshold=EPSILON_L / 4,
            max_conditional_bias=l2_materialized["max_conditional_bias"],
            max_switch_transient=l2_materialized["max_switch_transient"],
            max_settled_conditional_bias=max_settled_cond_bias,
            max_first_obs_error=l2_materialized["max_first_obs_error"],
            max_prediction_error=l2_materialized["max_prediction_error"],
            censored_near_extinction_max_error_bound=censored_bound,
            cycle_bias_upper95=l2_materialized["cycle_bias_upper95"],
            mode_bias=l2_materialized["mode_bias"],
            operational_low_clipped=False,
            high_clipped=False,
            unsupported_reference_extrapolation=False,
            exceeded_conditional_bias_cells=exceeded_cond_cells,
            exceeded_switch_transient_cells=exceeded_switch_cells,
        ),
        upstream_spectral_monitoring=spectral_monitoring,
        l2_cadence_diagnostics=tp.get("observed_l2_cadence_diagnostics"),
        boot_provenance=dict(
            opening_duration_s=tp.get("opening_duration_s"),
            pre_opening_s=tp.get("pre_opening_s"),
            session_boot_s=tp.get("session_boot_s"),
            block_elapsed_s=tp.get("block_elapsed_s"),
        ),
        f_cal_by_branch=l2_materialized["f_cal_by_branch"],
        theta_0_ir_deg_by_level=l2_materialized["theta_0_ir_deg_by_level"],
        dark_floor=l2_materialized["dark_floor"],
        L2=l2_materialized,
    )
    cert_payload["certificate_sha256"] = _sha(_canonical_json_bytes(cert_payload))
    return cert_payload


def verify_l2_certificate(
    certificate: Path | str | dict,
    c3_v2_dir: Path | str,
    *,
    c3_v1_dir: Path | str | None = None,
    l1_certificate: Path | str | dict | None = None,
    global_budget_file: Path | str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
    mode: str | None = None,
) -> dict:
    """Verify L2 evidence certificate self-digest, restricted semantics AND deterministic replay."""
    c3_v2_root = Path(c3_v2_dir).resolve()
    c3_v1_root = Path(c3_v1_dir).resolve() if c3_v1_dir is not None else None
    if isinstance(certificate, (str, Path)):
        cert_path = Path(certificate).resolve()
        if cert_path.is_symlink() or not cert_path.is_file():
            raise ValueError("Missing or invalid L2 certificate file")
        if cert_path.is_relative_to(c3_v2_root) or (c3_v1_root is not None and cert_path.is_relative_to(c3_v1_root)):
            raise ValueError("L2 certificate must reside outside sealed C3-v1 and C3-v2 directories")
        try:
            cert = json.loads(cert_path.read_text(encoding="utf8"))
        except Exception as exc:
            raise ValueError("Malformed L2 certificate JSON") from exc
    elif isinstance(certificate, dict):
        cert = json.loads(_encode(certificate))
    else:
        raise ValueError("Expected an L2 certificate path or dictionary")

    if (not isinstance(cert, dict)
            or cert.get("certificate_version") != C3_L2_CERT_VERSION
            or cert.get("protocol") != PROTOCOL_ID
            or cert.get("source_calibration_revision") != C3_L2_REVISION
            or cert.get("acquisition_complete") is not True
            or cert.get("original_gate_passed") is not False
            or cert.get("qualified_reference") is not None
            or cert.get("l2_ready") is not False
            or cert.get("candidate_reference") != "ir_3_branch_aware"
            or cert.get("eligible_for_l3_transfer_check") is not True
            or cert.get("authorized_child_revision") != C3_L3_REVISION
            or cert.get("authorized_child_blocks") != ["L3"]
            or not isinstance(cert.get("certificate_sha256"), str)):
        raise ValueError("Invalid L2 certificate schema, non-null qualified_reference or unauthorized scope")
    if mode == "live" and cert.get("mode") != "live":
        raise ValueError("Live C3-v3 requires a live L2 certificate")
    body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    if _sha(_canonical_json_bytes(body)) != cert["certificate_sha256"]:
        raise ValueError("L2 certificate self-integrity digest mismatch")
    cert_seed = cert.get("seed", 20261218)
    if type(cert_seed) is not int or cert_seed < 0:
        raise ValueError("Invalid seed in L2 certificate")
    recomputed = certify_l2_from_sealed(
        c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_certificate,
        global_budget_file=global_budget_file,
        ignore_generations=ignore_generations,
        seed=cert_seed,
    )
    if cert != recomputed:
        raise ValueError("L2 certificate disagrees with sealed C3-v2 custody, lineage or replay")
    return recomputed


def _is_full_sha256_hex(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


class _SealedC3V3EntryReplayPilot(Pilot):
    """Deterministic, strictly read-only replay of sealed C3-v3 84-frame L3 entry check."""

    def __init__(self, c3_v3_root: Path, result: dict, sealed_batches: list[dict], chamber_id: str, seed: int):
        replay_guard = SimpleNamespace(
            dc=False,
            c3_rev=False,
            c3_l2_rev=False,
            c3_l3_rev=True,
            c3_v4_rev=False,
            cleanup_margin=6.0,
            fits=lambda rem_s, est_s: True,
        )
        super().__init__(
            adapter=SimpleNamespace(clock=lambda: 0.0, cleanup_ts=120.0, deadline_ts=114.0),
            guard=replay_guard,
            custody=SimpleNamespace(
                log=lambda *a, **k: None,
                save=self._forbid_write,
                seal=self._forbid_write,
            ),
            result=result,
            seed=seed,
            queue=False,
        )
        self._c3_v3_root = c3_v3_root
        self._pending_batches = list(sealed_batches)
        self.consumed_frames: list[tuple[str, pd.DataFrame]] = []
        self._start_block("L3", chamber_id, "standard")
        self.max_abs_pol_readback_diff_deg = {"pol_1": 0.0, "pol_2": 0.0}
        self.max_abs_discrete_readback_diff = 0.0

    @staticmethod
    def _forbid_write(*args, **kwargs):
        raise RuntimeError("Offline C3-v3 replay custody is strictly read-only")

    def _acquire_raw(self, label, instructions):
        if not self._pending_batches:
            raise ValueError(f"Unexpected extra C3-v3 replay submission {label}")
        spec = self._pending_batches.pop(0)
        if label != spec["label"]:
            raise ValueError(f"C3-v3 replay submission order mismatch: expected {spec['label']}, got {label}")
        instructions, excluded = self._operational_plan(instructions)
        if excluded:
            raise ValueError("C3-v3 L3 entry replay expected zero discarded rows")
        validate("standard", instructions)
        batch = Batch(None)
        for op, *args in instructions:
            if op == "measure":
                batch.measure(args[0], delay=0)
            elif op == "wait":
                batch.wait(args[0])
            else:
                batch.set(*args)
        if batch.instructions != spec["instructions"]:
            raise ValueError(f"Planned wire instructions disagree with sealed events.jsonl for {label}")
        csv_path = self._c3_v3_root / spec["raw"]
        if csv_path.is_symlink() or not csv_path.is_file():
            raise ValueError(f"Missing or invalid sealed raw CSV {spec['raw']}")
        csv_bytes = csv_path.read_bytes()
        if _sha(csv_bytes) != spec["sha256"]:
            raise ValueError(f"Sealed CSV SHA-256 mismatch for {spec['raw']}")
        data = pd.read_csv(io.BytesIO(csv_bytes))
        expected = sum(op[1] for op in instructions if op[0] == "measure")
        required = [*OPTICAL_CHANNELS, "angle_1", "angle_1_digital", "angle_2_digital",
                    *RGB, "current_ls", "timestamp"]
        if (data.empty or len(data) != expected or len(data) != spec["rows"]
                or not data.columns.is_unique or not set(required).issubset(data)
                or not all(pd.api.types.is_numeric_dtype(data[k]) for k in required)
                or not np.isfinite(data[required].to_numpy(dtype=float, na_value=np.nan)).all()
                or not np.all(np.diff(data.timestamp) > 0)):
            raise CalibrationStop(f"Incomplete or invalid sealed measurement frame in {spec['raw']}")
        readings = data[OPTICAL_CHANNELS].to_numpy(dtype=float)
        if (readings < 0).any() or (readings > 65535).any():
            raise CalibrationStop(f"Optical reading outside [0, 65535] ADC domain in {spec['raw']}")
        tracked = dict(self.commanded_settings)
        rgb = {c: tracked[c] for c in RGB if c in tracked}
        expected_rgb = []
        expected_cols = defaultdict(list)
        measured_so_far = 0
        for op, *args in instructions:
            if op == "set":
                tracked[args[0]] = args[1]
                if args[0] in RGB:
                    rgb[args[0]] = args[1]
            elif op == "measure":
                count = args[0]
                if len(rgb) == len(RGB):
                    expected_rgb.extend([tuple(rgb[c] for c in RGB)] * count)
                for col, val in tracked.items():
                    if col not in RGB and col not in expected_cols and measured_so_far:
                        continue
                    expected_cols[col].extend([val] * count)
                measured_so_far += count
        if not expected_rgb or not np.array_equal(data[list(RGB)].to_numpy(), expected_rgb):
            raise CalibrationStop(f"RGB readback disagrees with planned spectrum in {spec['raw']}")
        for col, values in expected_cols.items():
            if col in RGB or len(values) != len(data):
                continue
            if col not in data or not pd.api.types.is_numeric_dtype(data[col]):
                raise CalibrationStop(f"Missing or non-numeric command readback column {col} in {spec['raw']}")
            actual = data[col].to_numpy(dtype=float)
            target = np.asarray(values, dtype=float)
            diff = float(np.max(np.abs(actual - target))) if len(actual) else 0.0
            if col in POLARIZER_COMMANDS:
                self.max_abs_pol_readback_diff_deg[col] = max(self.max_abs_pol_readback_diff_deg[col], diff)
                matched = np.allclose(actual, target, rtol=0., atol=POL_READBACK_ATOL_DEG)
            else:
                self.max_abs_discrete_readback_diff = max(self.max_abs_discrete_readback_diff, diff)
                matched = np.array_equal(actual, target)
            if not matched:
                raise CalibrationStop(f"Command readback disagrees with planned cell for {col} in {spec['raw']}")
        self.commanded_settings = tracked
        if data.timestamp.iloc[0] <= self.last_device_time:
            raise CalibrationStop(f"Device time reversed before {spec['raw']}")
        self.last_device_time = float(data.timestamp.iloc[-1])
        self.last_wall = float(spec["elapsed_s"])
        _, self.positions = self._estimate(instructions)
        self._observe_latency(instructions, data)
        self.block_submissions.append(
            _submission_timing_record(label, data, float(spec["estimate_s"]), self.last_wall, "standard")
        )
        clean_df = data.reset_index(drop=True)
        self.consumed_frames.append((label, clean_df))
        return clean_df, excluded


def _two_session_descriptive_summary(
    l2_materialized: dict,
    c3_v3_entry: dict,
    *,
    c3_v2_session_id: str,
    c3_v3_session_id: str,
    phi: float,
    ref_scale: float,
) -> dict:
    """Compute raw full-precision two-session descriptive statistics across C3-v2 and C3-v3."""
    s1_by_cell_dir = {}
    for item in l2_materialized.get("held_out", ()):
        if item.get("level") in ("B255", "C255") and abs(float(item.get("angle", 0.0)) - phi) <= 1e-9:
            key = (str(item["level"]), str(item["mode"]), int(item["approach"]))
            if key in s1_by_cell_dir:
                raise ValueError(f"Duplicate C3-v2 held-out cell at +{phi} deg for {key}")
            s1_by_cell_dir[key] = dict(
                first_bias=float(item["first_obs_error"]),
                settled_bias=float(item["settled_bias"]),
                first_minus_tail=float(item["switch_transient"]),
                branch=str(item["branch"]),
                supported=bool(item["supported"]),
            )
    s2_by_cell_dir = {}
    for item in c3_v3_entry.get("burst_checks", ()):
        if item.get("level") in ("B255", "C255") and abs(float(item.get("angle", 0.0)) - phi) <= 1e-9:
            key = (str(item["level"]), str(item["mode"]), int(item["approach"]))
            if key in s2_by_cell_dir:
                raise ValueError(f"Duplicate C3-v3 entry burst at +{phi} deg for {key}")
            s2_by_cell_dir[key] = dict(
                first_bias=float(item["first_obs_error"]),
                settled_bias=float(item["settled_error"]),
                first_minus_tail=float(item["switch_transient"]),
                branch=str(item["branch"]),
                supported=bool(item["supported"]),
            )

    expected_cells = (("B255", "A"), ("B255", "B"), ("C255", "A"), ("C255", "B"))
    cells_out = {}
    for level, mode_key in expected_cells:
        for approach in (-1, 1):
            if (level, mode_key, approach) not in s1_by_cell_dir or (level, mode_key, approach) not in s2_by_cell_dir:
                raise ValueError(f"Incomplete two-session bursts for {level} {mode_key} approach {approach}")
        cell_name = f"{level}_{mode_key}"
        metrics_summary = {}
        for metric_key in ("first_bias", "settled_bias", "first_minus_tail"):
            s1_neg = s1_by_cell_dir[level, mode_key, -1][metric_key]
            s1_pos = s1_by_cell_dir[level, mode_key, 1][metric_key]
            s2_neg = s2_by_cell_dir[level, mode_key, -1][metric_key]
            s2_pos = s2_by_cell_dir[level, mode_key, 1][metric_key]
            s1_session_val = 0.5 * (s1_neg + s1_pos)
            s2_session_val = 0.5 * (s2_neg + s2_pos)
            pooled_signed = 0.5 * (s1_session_val + s2_session_val)
            mean_abs_session = 0.5 * (abs(s1_session_val) + abs(s2_session_val))
            burst_records = [
                dict(session="c3_v2", session_id=c3_v2_session_id, approach=-1, value=s1_neg, abs_value=abs(s1_neg)),
                dict(session="c3_v2", session_id=c3_v2_session_id, approach=1, value=s1_pos, abs_value=abs(s1_pos)),
                dict(session="c3_v3", session_id=c3_v3_session_id, approach=-1, value=s2_neg, abs_value=abs(s2_neg)),
                dict(session="c3_v3", session_id=c3_v3_session_id, approach=1, value=s2_pos, abs_value=abs(s2_pos)),
            ]
            worst_burst = max(burst_records, key=lambda b: b["abs_value"])
            metrics_summary[metric_key] = dict(
                pooled_equal_session_signed=pooled_signed,
                mean_abs_session_value=mean_abs_session,
                session_signed_values=dict(
                    session_1_c3_v2=s1_session_val,
                    session_2_c3_v3=s2_session_val,
                ),
                per_approach=dict(
                    approach_minus_1=dict(
                        session_1_c3_v2=s1_neg,
                        session_2_c3_v3=s2_neg,
                        two_session_equal_mean=0.5 * (s1_neg + s2_neg),
                    ),
                    approach_plus_1=dict(
                        session_1_c3_v2=s1_pos,
                        session_2_c3_v3=s2_pos,
                        two_session_equal_mean=0.5 * (s1_pos + s2_pos),
                    ),
                ),
                worst_burst=worst_burst,
                max_abs_burst=float(worst_burst["abs_value"]),
            )
        # Verify exact algebraic identity: settled_bias == first_bias - first_minus_tail.
        fb = metrics_summary["first_bias"]["pooled_equal_session_signed"]
        sb = metrics_summary["settled_bias"]["pooled_equal_session_signed"]
        tr = metrics_summary["first_minus_tail"]["pooled_equal_session_signed"]
        if abs(sb - (fb - tr)) > 1e-12:
            raise ValueError(f"Two-session algebraic identity failed for {cell_name}")
        cells_out[cell_name] = dict(
            level=level,
            mode=mode_key,
            target_angle_deg=phi,
            branches=dict(
                session_1_c3_v2={
                    "-1": s1_by_cell_dir[level, mode_key, -1]["branch"],
                    "+1": s1_by_cell_dir[level, mode_key, 1]["branch"],
                },
                session_2_c3_v3={
                    "-1": s2_by_cell_dir[level, mode_key, -1]["branch"],
                    "+1": s2_by_cell_dir[level, mode_key, 1]["branch"],
                },
            ),
            pooled_first_bias=fb,
            pooled_settled_bias=sb,
            pooled_first_minus_tail=tr,
            metrics=metrics_summary,
        )

    b255_a_fb = cells_out["B255_A"]["metrics"]["first_bias"]
    c255_b_tr = cells_out["C255_B"]["metrics"]["first_minus_tail"]
    c255_b_fb = cells_out["C255_B"]["metrics"]["first_bias"]
    return dict(
        status="descriptive_pilot_evidence_only",
        post_result_engineering_amendment=True,
        noise_mechanism_identified=False,
        equivalence_guarantee_claimed=False,
        false_failure_probability_claimed=False,
        retroactive_l2_qualification_mutation=False,
        session_cluster_count=2,
        equal_session_weights=[0.5, 0.5],
        shared_calibration_source_session_id=c3_v2_session_id,
        session_ids=[c3_v2_session_id, c3_v3_session_id],
        target_offset_deg=phi,
        reference_scale_counts=ref_scale,
        denominator_interpretation="fixed_full_scale_c255_nominal_counts_not_local_relative_error",
        cells=cells_out,
        b255_nominal_a_direction_dependence=dict(
            session_1_mean_first_bias=b255_a_fb["session_signed_values"]["session_1_c3_v2"],
            session_2_mean_first_bias=b255_a_fb["session_signed_values"]["session_2_c3_v3"],
            pooled_equal_session_first_bias=b255_a_fb["pooled_equal_session_signed"],
            pooled_approach_minus_1_first_bias=b255_a_fb["per_approach"]["approach_minus_1"]["two_session_equal_mean"],
            pooled_approach_plus_1_first_bias=b255_a_fb["per_approach"]["approach_plus_1"]["two_session_equal_mean"],
            approach_minus_1_minus_plus_1=(
                b255_a_fb["per_approach"]["approach_minus_1"]["two_session_equal_mean"]
                - b255_a_fb["per_approach"]["approach_plus_1"]["two_session_equal_mean"]
            ),
        ),
        c255_reduced_b_sign_reversal=dict(
            session_1_signed_first_minus_tail=c255_b_tr["session_signed_values"]["session_1_c3_v2"],
            session_2_signed_first_minus_tail=c255_b_tr["session_signed_values"]["session_2_c3_v3"],
            opposite_sign=bool(
                c255_b_tr["session_signed_values"]["session_1_c3_v2"]
                * c255_b_tr["session_signed_values"]["session_2_c3_v3"] < 0.0
            ),
            both_session_magnitudes_exceed_0_010=bool(
                abs(c255_b_tr["session_signed_values"]["session_1_c3_v2"]) >= EPSILON_L / 4
                and abs(c255_b_tr["session_signed_values"]["session_2_c3_v3"]) >= EPSILON_L / 4
            ),
            equal_session_signed_mean=c255_b_tr["pooled_equal_session_signed"],
            mean_abs_session_contrast=c255_b_tr["mean_abs_session_value"],
            approach_plus_1_session_1=c255_b_tr["per_approach"]["approach_plus_1"]["session_1_c3_v2"],
            approach_plus_1_session_2=c255_b_tr["per_approach"]["approach_plus_1"]["session_2_c3_v3"],
            max_observed_first_abs_error=c255_b_fb["max_abs_burst"],
        ),
    )


def verify_eight_generation_archive_mirror(
    global_budget_file: Path | str,
    archive_dir: Path | str,
    *,
    l1_certificate: Path | str | None = None,
    l2_certificate: Path | str | None = None,
) -> dict:
    """Verify byte-identical SHA-256 parity between worktree 8-generation custody and off-worktree archive."""
    budget_path = Path(global_budget_file).resolve()
    archive_root = Path(archive_dir).resolve()
    if not budget_path.is_file() or budget_path.is_symlink():
        raise ValueError("Missing or invalid worktree global budget file")
    if not archive_root.is_dir() or archive_root.is_symlink():
        raise ValueError("Missing or invalid off-worktree archive root directory")
    if archive_root.is_relative_to(budget_path.parent):
        raise ValueError("Archive mirror directory must reside outside the active pilot tree")

    archive_budget = archive_root / budget_path.name
    if not archive_budget.is_file() or archive_budget.is_symlink():
        raise ValueError("Missing off-worktree archive pilot_global_budget.json")
    budget_bytes = budget_path.read_bytes()
    if _sha(budget_bytes) != _sha(archive_budget.read_bytes()):
        raise ValueError("Worktree pilot_global_budget.json disagrees with off-worktree archive mirror")

    reg = json.loads(budget_bytes)
    generations = reg.get("generations", {})
    if len(generations) != 8:
        raise ValueError(f"Expected 8 registered generations for archive comparison, found {len(generations)}")

    checked_files = 0
    for gen_dir_str in generations:
        gen_root = Path(gen_dir_str).resolve()
        arch_gen_root = archive_root / gen_root.name
        if not arch_gen_root.is_dir() or arch_gen_root.is_symlink():
            raise ValueError(f"Missing archived generation directory {arch_gen_root}")
        wt_files = sorted(p.relative_to(gen_root) for p in gen_root.rglob("*") if p.is_file() and not p.is_symlink())
        ar_files = sorted(
            p.relative_to(arch_gen_root) for p in arch_gen_root.rglob("*") if p.is_file() and not p.is_symlink()
        )
        if wt_files != ar_files or not wt_files:
            raise ValueError(f"File inventory mismatch against archive mirror for {gen_root.name}")
        for rel in wt_files:
            if _sha((gen_root / rel).read_bytes()) != _sha((arch_gen_root / rel).read_bytes()):
                raise ValueError(f"Archive SHA-256 mismatch for {gen_root.name}/{rel}")
            checked_files += 1

    cert_hashes = {}
    for label, cert_arg, default_name in (
        ("l1", l1_certificate, "c3_v1_l1_cert_v1.json"),
        ("l2", l2_certificate, "c3_v2_l2_cert_v1.json"),
    ):
        if cert_arg is not None:
            wt_cert = Path(cert_arg).resolve()
            ar_cert = archive_root / "certificates" / default_name
            if not wt_cert.is_file() or wt_cert.is_symlink() or not ar_cert.is_file() or ar_cert.is_symlink():
                raise ValueError(f"Missing {default_name} in worktree or off-worktree archive")
            wt_sha = _sha(wt_cert.read_bytes())
            if wt_sha != _sha(ar_cert.read_bytes()):
                raise ValueError(f"Certificate {default_name} disagrees with off-worktree archive mirror")
            cert_hashes[label] = wt_sha

    return dict(
        verified=True,
        generations_verified=len(generations),
        custody_files_verified=checked_files,
        global_budget_sha256=_sha(budget_bytes),
        certificate_file_sha256=cert_hashes,
    )


def certify_l2_transfer_from_sealed(
    c3_v3_dir: Path | str,
    *,
    c3_v2_dir: Path | str | None = None,
    c3_v1_dir: Path | str | None = None,
    l1_certificate: Path | str | dict | None = None,
    l2_certificate: Path | str | dict | None = None,
    global_budget_file: Path | str | None = None,
    expected_session_id: str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
    seed: int = 20261218,
    archive_dir: Path | str | None = None,
) -> dict:
    """Deterministically certify two-session L2/C3-v3 evidence for B255-only C3-v4 L3 without mutating L2."""
    c3_v3_root = Path(c3_v3_dir).resolve()
    if not c3_v3_root.is_dir() or c3_v3_root.is_symlink():
        raise ValueError("Invalid sealed C3-v3 directory")
    state_path = c3_v3_root / BUDGET_FILE
    if not state_path.is_file() or state_path.is_symlink():
        raise ValueError("Missing sealed C3-v3 pilot_budget_state.json")
    state_bytes = state_path.read_bytes()
    state_sha256 = _sha(state_bytes)
    state = json.loads(state_bytes)
    if (state.get("protocol") != PROTOCOL_ID
            or state.get("calibration_revision") != C3_L3_REVISION
            or state.get("wallet_reconciled") is not True
            or state.get("l2_ready") is not False
            or not state.get("calibration")):
        raise ValueError("Sealed C3-v3 budget state is not reconciled, mutated l2_ready or has wrong revision")

    checkpoint = _checkpoint_path(c3_v3_root, state["calibration"])
    manifest_sha256, seal, calibration = _verified_custody(checkpoint, state, state["mode"])
    expected_custody_files = {
        *(raw for _, raw, _ in C3_V3_L3_ENTRY_SUBMISSION_SPECS),
        "pilot_calibration.json",
        "pilot_report.md",
        "events.jsonl",
    }
    gross, net = state.get("reserved_credits"), state.get("wallet_delta")
    if (state.get("calibration_sha256") != seal["sha256"]["pilot_calibration.json"]
            or set(seal["sha256"]) != expected_custody_files
            or seal.get("raw_frames") != 1
            or seal.get("status") != "partial"
            or calibration.get("status") != "partial"
            or calibration.get("acquisition_status") != "partial"
            or state.get("by_block") != {"L3": gross}
            or calibration.get("calibration_revision") != C3_L3_REVISION
            or calibration.get("wallet_reconciled") is not True
            or calibration.get("l2_ready") is not False
            or calibration.get("l2_evidence_certified") is not True
            or calibration.get("L2", {}).get("qualified_reference") is not None
            or calibration.get("L3", {}).get("entry_check_passed") is not False
            or calibration.get("L3", {}).get("trials") != []
            or calibration.get("automatic_retries") != 0
            or calibration.get("cumulative_reserved_credits") != gross
            or calibration.get("cumulative_wallet_delta") != net
            or type(gross) is not int or type(net) is not int
            or not 0 <= net <= gross <= C3_L3_CAP):
        raise ValueError("Sealed C3-v3 custody manifest, partial status or failed entry invariants did not hold")
    if type(seed) is not int or seed < 0 or calibration.get("seed_commitment") != _sha(str(seed).encode()):
        raise ValueError("Seed disagrees with sealed C3-v3 seed_commitment")

    mode = state["mode"]
    runner_sha = calibration.get("software", {}).get("runner_sha256")
    report_sha = seal["sha256"].get("pilot_report.md")
    if not all(_is_full_sha256_hex(h) for h in (
        state_sha256, manifest_sha256, runner_sha, report_sha,
        *seal["sha256"].values(),
    )):
        raise ValueError("Refusing missing or truncated SHA-256 digest in sealed C3-v3 custody")

    if mode == "live":
        if (state.get("light") != "lt-aeon-dlpv"
                or manifest_sha256 != C3_V3_MANIFEST_SHA256
                or state_sha256 != C3_V3_STATE_SHA256
                or runner_sha != C3_V3_RUNNER_SHA256
                or report_sha != C3_V3_REPORT_SHA256
                or gross != 120 or net != 37
                or state.get("global_gross_reserved") != 755
                or state.get("global_net_spent") != 380
                or state.get("provider_reset_refunded_credits") != 120
                or state.get("effective_gross_reserved") != 635):
            raise ValueError("Live C3-v3 custody hashes or 120/37 ledger totals disagree with Turn-13 specification")

    contract = calibration.get("operating_contract", {})
    if (calibration.get("recipes") != list(DC_CANDIDATES)
            or calibration.get("frames_per_observation") != 1
            or calibration.get("full_detector_grid") is not False
            or calibration.get("queue") is not False
            or contract.get("version") != C3_V3_CONTRACT_VERSION
            or contract.get("frames_per_observation") != 1
            or contract.get("discard_frames_per_change") != 0
            or contract.get("settling_wait_ms") != 0
            or contract.get("requested_probe_angle_deg") != C3_L3_PROBE_ANGLE_DEG
            or contract.get("quantized_probe_angle_deg") != _motor_angle(C3_L3_PROBE_ANGLE_DEG)
            or contract.get("public_observable") != "vis_3"
            or contract.get("reference_strategy") != "ir_3_branch_aware"):
        raise ValueError("Sealed C3-v3 observation contract disagrees with Turn-10/Turn-13 specification")

    c3_v2_dir_str = str(c3_v2_dir) if c3_v2_dir is not None else state.get("parent_dir")
    if not c3_v2_dir_str or Path(c3_v2_dir_str).resolve() != Path(calibration.get("parent_dir", "")).resolve():
        raise ValueError("Sealed C3-v3 is missing consistent C3-v2 parent_dir")
    c3_v2_root = Path(c3_v2_dir_str).resolve()
    c3_v2_state = json.loads((c3_v2_root / BUDGET_FILE).read_bytes())
    c3_v1_dir_str = str(c3_v1_dir) if c3_v1_dir is not None else c3_v2_state.get("parent_dir")
    if not c3_v1_dir_str:
        raise ValueError("Sealed C3-v2 ancestor is missing C3-v1 parent_dir")
    c3_v1_root = Path(c3_v1_dir_str).resolve()

    budget_target = (
        Path(global_budget_file).resolve()
        if global_budget_file is not None else Path(state["global_budget_file"]).resolve()
    )
    if not budget_target.is_file() or budget_target.is_symlink():
        raise ValueError("Missing global budget registry for L2 transfer certification")

    l1_cert_target = (
        l1_certificate
        if l1_certificate is not None
        else calibration.get("l1_certificate_summary", {}).get("certificate_file")
    )
    l2_cert_target = (
        l2_certificate
        if l2_certificate is not None
        else calibration.get("l2_certificate_summary", {}).get("certificate_file")
    )
    if l1_cert_target is None or l2_cert_target is None:
        raise ValueError("Missing L1 or L2 certificate for L2 transfer certification")

    if archive_dir is not None:
        verify_eight_generation_archive_mirror(
            budget_target,
            archive_dir,
            l1_certificate=l1_cert_target if isinstance(l1_cert_target, (str, Path)) else None,
            l2_certificate=l2_cert_target if isinstance(l2_cert_target, (str, Path)) else None,
        )

    verified_l1 = verify_l1_certificate(
        l1_cert_target,
        c3_v1_root,
        global_budget_file=budget_target,
        ignore_generations=ignore_generations,
        mode=mode,
    )
    verified_l2 = verify_l2_certificate(
        l2_cert_target,
        c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_cert_target,
        global_budget_file=budget_target,
        ignore_generations=ignore_generations,
        mode=mode,
    )
    l1_file_sha = (
        _sha(Path(l1_cert_target).resolve().read_bytes())
        if isinstance(l1_cert_target, (str, Path)) else _sha(_encode(verified_l1, 2).encode("utf8"))
    )
    l2_file_sha = (
        _sha(Path(l2_cert_target).resolve().read_bytes())
        if isinstance(l2_cert_target, (str, Path)) else _sha(_encode(verified_l2, 2).encode("utf8"))
    )
    if (l1_file_sha != _sha(_encode(verified_l1, 2).encode("utf8"))
            or l2_file_sha != _sha(_encode(verified_l2, 2).encode("utf8"))):
        raise ValueError("L1 or L2 certificate file bytes differ from canonical certificate serialization")
    if (verified_l2.get("authorized_child_revision") != C3_L3_REVISION
            or verified_l2.get("original_gate_passed") is not False
            or verified_l2.get("l2_ready") is not False
            or verified_l2.get("qualified_reference") is not None
            or verified_l2.get("seed") != seed):
        raise ValueError("Original L2 certificate child revision, seed or failed-gate flags were altered")
    if (state.get("l1_certificate_sha256") != verified_l1["certificate_sha256"]
            or calibration.get("l1_certificate_sha256") != verified_l1["certificate_sha256"]
            or state.get("l2_certificate_sha256") != verified_l2["certificate_sha256"]
            or calibration.get("l2_certificate_sha256") != verified_l2["certificate_sha256"]
            or state.get("parent_manifest_sha256") != verified_l2["source_c3_v2"]["manifest_sha256"]
            or calibration.get("parent_manifest_sha256") != verified_l2["source_c3_v2"]["manifest_sha256"]
            or state.get("parent_state_sha256") != verified_l2["source_c3_v2"]["state_sha256"]
            or calibration.get("parent_state_sha256") != verified_l2["source_c3_v2"]["state_sha256"]
            or verified_l2["chamber_id"] != state.get("light")):
        raise ValueError("Sealed C3-v3 parent C3-v2 lineage or L1/L2 certificate digest binding mismatch")

    dc_root = Path(verified_l1["lineage"]["parent_l0_dc_v1_2"]["dir"]).resolve()
    anc_root = Path(verified_l1["lineage"]["ancestor_l0_v2_1"]["dir"]).resolve()

    raw_reg = json.loads(budget_target.read_bytes())
    if raw_reg.get("protocol") != PROTOCOL_ID or raw_reg.get("mode") not in (mode, "dry-run"):
        raise ValueError("Global budget registry protocol or mode mismatch")
    all_entries = raw_reg.get("generations", {})
    if (raw_reg.get("global_gross_reserved") != sum(e["reserved_credits"] for e in all_entries.values())
            or raw_reg.get("global_net_spent") != sum(e["wallet_delta"] for e in all_entries.values())):
        raise ValueError("Global budget totals disagree with registered generations")
    ignored = {str(Path(p).resolve()) for p in ignore_generations}
    if str(c3_v3_root) in ignored or str(c3_v3_root) not in all_entries:
        raise ValueError("Sealed C3-v3 generation missing from global budget registry")

    audit_guard = CreditGuard()
    filtered_generations = {}
    filtered_gross = filtered_net = 0
    reached_c3_v3 = False
    for gen_dir, entry in all_entries.items():
        if str(Path(gen_dir).resolve()) in ignored:
            continue
        gen_root = Path(gen_dir).resolve()
        gen_path = gen_root / BUDGET_FILE
        if not gen_path.is_file() or gen_path.is_symlink():
            raise ValueError(f"Missing registered budget checkpoint at {gen_dir}")
        gen_bytes = gen_path.read_bytes()
        gen_state_sha = _sha(gen_bytes)
        gen_state = json.loads(gen_bytes)
        if (entry.get("state_sha256") != gen_state_sha
                or not _is_full_sha256_hex(gen_state_sha)
                or entry.get("reserved_credits") != gen_state.get("reserved_credits")
                or entry.get("wallet_delta") != gen_state.get("wallet_delta")
                or not 0 <= gen_state["wallet_delta"] <= gen_state["reserved_credits"] <= GLOBAL_CEILING):
            raise ValueError(f"Global budget disagrees with local checkpoint at {gen_dir}")
        if "calibration" in gen_state:
            gen_chk = _checkpoint_path(gen_root, gen_state["calibration"])
            gen_man_sha, _, _ = _verified_custody(gen_chk, gen_state, gen_state["mode"])
        else:
            legacy_man, _ = LEGACY_INTERRUPTION_SEALS.get(gen_state_sha, (None, None))
            exp_man = gen_state.get("interrupted_manifest_sha256") or legacy_man
            if not exp_man:
                raise ValueError(f"Unsealed interrupted generation in global budget at {gen_dir}")
            gen_chk = _checkpoint_path(gen_root, gen_state.get("interrupted_calibration", "pilot_calibration.json"))
            gen_man_sha, _, _ = _verified_custody(gen_chk, gen_state, gen_state["mode"], exp_man)
        if not _is_full_sha256_hex(gen_man_sha):
            raise ValueError(f"Invalid manifest SHA-256 at {gen_dir}")
        if "manifest_sha256" in entry and entry["manifest_sha256"] != gen_man_sha:
            raise ValueError(f"Registered manifest hash mismatch at {gen_dir}")
        normalized_entry = dict(
            reserved_credits=int(entry["reserved_credits"]),
            wallet_delta=int(entry["wallet_delta"]),
            state_sha256=gen_state_sha,
            manifest_sha256=gen_man_sha,
        )
        if not reached_c3_v3:
            audit_guard._index_reservations(gen_dir, gen_state)
            audit_guard._provider_reset_refund(gen_path.parent, entry, gen_state, gen_state["mode"])
            filtered_generations[gen_dir] = normalized_entry
            filtered_gross += gen_state["reserved_credits"]
            filtered_net += gen_state["wallet_delta"]
            if gen_root == c3_v3_root:
                reached_c3_v3 = True

    if (not reached_c3_v3
            or filtered_generations[str(c3_v3_root)]["manifest_sha256"] != manifest_sha256
            or filtered_generations[str(c3_v3_root)]["state_sha256"] != state_sha256
            or str(c3_v2_root) not in filtered_generations
            or filtered_generations[str(c3_v2_root)]["manifest_sha256"] != verified_l2["source_c3_v2"]["manifest_sha256"]
            or filtered_generations[str(c3_v2_root)]["state_sha256"] != verified_l2["source_c3_v2"]["state_sha256"]
            or str(c3_v1_root) not in filtered_generations
            or filtered_generations[str(c3_v1_root)]["manifest_sha256"] != verified_l1["source_c3_v1"]["manifest_sha256"]
            or filtered_generations[str(c3_v1_root)]["state_sha256"] != verified_l1["source_c3_v1"]["state_sha256"]
            or str(dc_root) not in filtered_generations
            or filtered_generations[str(dc_root)]["manifest_sha256"] != verified_l1["lineage"]["parent_l0_dc_v1_2"]["manifest_sha256"]
            or filtered_generations[str(dc_root)]["state_sha256"] != verified_l1["lineage"]["parent_l0_dc_v1_2"]["state_sha256"]
            or str(anc_root) not in filtered_generations
            or filtered_generations[str(anc_root)]["manifest_sha256"] != verified_l1["lineage"]["ancestor_l0_v2_1"]["manifest_sha256"]
            or filtered_generations[str(anc_root)]["state_sha256"] != verified_l1["lineage"]["ancestor_l0_v2_1"]["state_sha256"]):
        raise ValueError("Global budget registry missing verified four-hop ancestor seals up to C3-v3")

    reset_refunded = audit_guard.provider_reset_refunded_credits
    effective_gross = filtered_gross - reset_refunded
    if (filtered_gross != state.get("global_gross_reserved")
            or filtered_net != state.get("global_net_spent")
            or reset_refunded != state.get("provider_reset_refunded_credits", 0)
            or effective_gross != state.get("effective_gross_reserved", filtered_gross)):
        raise ValueError("Global budget totals up to C3-v3 disagree with sealed C3-v3 state")
    if mode == "live" and (
            len(filtered_generations) != 8
            or filtered_gross != 755
            or filtered_net != 380
            or reset_refunded != 120
            or effective_gross != 635
            or audit_guard.revision_blocks.get(C3_L3_REVISION) != {"L3": {str(c3_v3_root): 120}}
            or audit_guard.revision_blocks.get(C3_L2_REVISION) != {"L2": {str(c3_v2_root): 145}}
            or audit_guard.revision_blocks.get(C3_REVISION) != {"L1": {str(c3_v1_root): 110}}
            or not all("L0" in audit_guard.revision_blocks.get(rev, {})
                       for rev in (CALIBRATION_REVISION, *DC_REVISIONS))):
        raise ValueError("Live 8-generation global budget history disagrees with Turn-13 pre-C3-v4 checkpoint")

    event_rows = [json.loads(line) for line in (checkpoint.parent / "events.jsonl").read_bytes().splitlines()]
    session_events = [e for e in event_rows if e.get("event") == "session"]
    l3_attempts = calibration.get("blocks", {}).get("L3", {}).get("attempts", ())
    if len(session_events) != 1 or len(l3_attempts) != 1:
        raise ValueError("Expected exactly one L3 session in sealed C3-v3 custody")
    session_ev = session_events[0]
    attempt = l3_attempts[0]
    target_session = expected_session_id or (C3_V3_SESSION_ID if mode == "live" else session_ev.get("session_id"))
    if (not isinstance(target_session, str) or not target_session.strip()
            or session_ev.get("session_id") != target_session
            or attempt.get("session_id") != target_session
            or session_ev.get("block") != "L3"
            or session_ev.get("chamber_id") != state.get("light")
            or attempt.get("chamber_id") != state.get("light")
            or session_ev.get("config") != "standard"
            or str(session_ev.get("config_version")) != "1.1"
            or session_ev.get("model") != MODELS["standard"]):
        raise ValueError("Sealed C3-v3 session identity or hardware metadata mismatch")
    expected_stop_reason = "L3 prospective entry check failed (c255_reduced_mean_switch_transient_lt_0_010)"
    if (attempt.get("status") != "partial"
            or attempt.get("reason") != expected_stop_reason
            or attempt.get("reserved") != gross
            or attempt.get("wallet_delta") != net):
        raise ValueError("Unexpected sealed C3-v3 terminal stop reason or 120/37 attempt accounting")

    dispatches = [e for e in event_rows if e.get("event") == "dispatch"]
    receiveds = [e for e in event_rows if e.get("event") == "received"]
    if any(
        str(e.get("label", "")).startswith("diagnostics_")
        for e in event_rows if e.get("event") in ("dispatch", "received", "queued", "acknowledged")
    ):
        raise ValueError("Sealed C3-v3 unexpectedly contains diagnostic dispatch events")
    if len(dispatches) != 1 or len(receiveds) != 1:
        raise ValueError("Expected exactly 1 l3_entry_check dispatch and 1 received event in sealed C3-v3")

    sealed_batches = []
    for (exp_label, exp_raw, exp_rows), disp, recv in zip(
            C3_V3_L3_ENTRY_SUBMISSION_SPECS, dispatches, receiveds, strict=True):
        if (disp.get("block") != "L3" or recv.get("block") != "L3"
                or disp.get("session_id") != target_session or recv.get("session_id") != target_session
                or disp.get("label") != exp_label or recv.get("label") != exp_label
                or disp.get("retries") != 0
                or recv.get("raw") != exp_raw or recv.get("rows") != exp_rows
                or recv.get("sha256") != seal["sha256"].get(exp_raw)):
            raise ValueError(f"Sealed C3-v3 event ledger mismatch for {exp_label} ({exp_raw})")
        sealed_batches.append(dict(
            label=exp_label,
            raw=exp_raw,
            rows=exp_rows,
            sha256=recv["sha256"],
            instructions=disp["instructions"],
            estimate_s=disp["estimate_s"],
            elapsed_s=recv["elapsed_s"],
        ))
    if sum(b["rows"] for b in sealed_batches) != 84:
        raise ValueError("Sealed C3-v3 row count total must equal 84")

    replay_result = dict(
        protocol=PROTOCOL_ID,
        mode=mode,
        calibration_revision=C3_L3_REVISION,
        wallet_reconciled=True,
        l1_entry_ready=True,
        l1_certified=True,
        l2_evidence_certified=True,
        l2_ready=False,
        recipes=list(DC_CANDIDATES),
        frames_per_observation=1,
        full_detector_grid=False,
        reference_mode="auto",
        operating_contract=json.loads(_encode(contract)),
        provenance_inherited=json.loads(_encode(calibration["provenance_inherited"])),
        l1_entry_qualification=json.loads(_encode(calibration["l1_entry_qualification"])),
        l1_certificate_summary=json.loads(_encode(calibration["l1_certificate_summary"])),
        l2_certificate_summary=json.loads(_encode(calibration["l2_certificate_summary"])),
        L1=json.loads(_encode(verified_l1["L1"])),
        L2=json.loads(_encode(verified_l2["L2"])),
    )
    replay_pilot = _SealedC3V3EntryReplayPilot(
        c3_v3_root, replay_result, sealed_batches, state["light"], seed=seed
    )
    caught_reason = None
    try:
        optical_diagnostics(replay_pilot)
    except CalibrationStop as stop_exc:
        caught_reason = str(stop_exc)
    if caught_reason != expected_stop_reason:
        raise CalibrationStop(
            f"Offline C3-v3 replay did not reproduce exact C255 reduced transient miss (got {caught_reason!r})"
        )
    if replay_pilot._pending_batches or len(replay_pilot.consumed_frames) != 1:
        raise ValueError("Offline C3-v3 replay did not consume exactly the single 84-frame CSV")
    if _ready(replay_result, "L2"):
        raise CalibrationStop("Offline C3-v3 replay must preserve _ready(..., 'L2') == False")

    replayed_l3 = json.loads(_encode(replay_pilot.results["L3"]))
    replayed_entry = replayed_l3.get("entry_check", {})
    sealed_entry = calibration.get("L3", {}).get("entry_check", {})
    expected_gates = dict(
        all_rows_ir_supported=True,
        conditioning_tail_4_abs_error_lt_0_040=True,
        max_first_obs_abs_error_lt_0_040=True,
        max_settled_abs_error_lt_0_040=True,
        restoration_4_abs_error_lt_0_040=True,
        b255_nominal_mean_first_obs_bias_lt_0_010=True,
        c255_reduced_mean_switch_transient_lt_0_010=False,
    )
    if (replayed_l3.get("entry_check_passed") is not False
            or replayed_l3.get("trials") != []
            or replayed_entry.get("passed") is not False
            or replayed_entry.get("failed_checks") != ["c255_reduced_mean_switch_transient_lt_0_010"]
            or replayed_entry.get("gate_checks") != expected_gates
            or replayed_entry != sealed_entry
            or replay_pilot.max_abs_discrete_readback_diff != 0.0):
        raise CalibrationStop("Offline C3-v3 replay disagreed with sealed entry check or R38 gates")

    phi = float(contract["quantized_probe_angle_deg"])
    nominal_map = verified_l1["L1"].get("centered_nominal_signal", verified_l1["L1"]["nominal_signal"])
    ref_scale = float(nominal_map[DC_CANDIDATES[-1]])
    two_session_summary = _two_session_descriptive_summary(
        verified_l2["L2"],
        replayed_entry,
        c3_v2_session_id=verified_l2["session_id"],
        c3_v3_session_id=target_session,
        phi=phi,
        ref_scale=ref_scale,
    )

    budget_snapshot_body = dict(
        protocol=PROTOCOL_ID,
        mode=mode,
        generation_count=len(filtered_generations),
        generations=filtered_generations,
        revision_blocks=audit_guard.revision_blocks,
        global_gross_reserved=filtered_gross,
        global_net_spent=filtered_net,
        provider_reset_refunded_credits=reset_refunded,
        effective_gross_reserved=effective_gross,
    )
    budget_snapshot = dict(
        budget_snapshot_body,
        snapshot_sha256=_sha(_canonical_json_bytes(budget_snapshot_body)),
    )

    finished_events = [e for e in event_rows if e.get("event") == "finished"]
    sealed_finished_utc = finished_events[-1]["utc"] if finished_events else session_ev.get("utc")
    wire_instructions = sealed_batches[0]["instructions"]

    cert_payload = dict(
        certificate_version=C3_L2_TRANSFER_CERT_VERSION,
        protocol=PROTOCOL_ID,
        mode=mode,
        analysis_version="Turn13-C3-v4-B255-Transfer-v1",
        source_calibration_revisions=[C3_L2_REVISION, C3_L3_REVISION],
        l2_acquired=True,
        original_l2_gate_passed=False,
        l2_ready=False,
        qualified_reference=None,
        c3_v3_entry_acquired=True,
        c3_v3_entry_check_passed=False,
        c3_v3_diagnostics_acquired=False,
        retroactive_l2_qualification_mutation=False,
        candidate_reference="ir_3_branch_aware",
        eligible_for_b255_l3_transfer_check=True,
        authorized_child_revision=C3_V4_REVISION,
        authorized_child_blocks=["L3"],
        authorized_illumination="B255",
        chamber_id=state["light"],
        chamber_configuration=dict(
            chamber_id=state["light"],
            config="standard",
            config_version="1.1",
            model=MODELS["standard"],
            execution_mode="interactive",
            queue=False,
        ),
        session_ids=dict(
            c3_v1=verified_l1["session_id"],
            c3_v2=verified_l2["session_id"],
            c3_v3=target_session,
        ),
        seed=seed,
        seed_commitment=calibration["seed_commitment"],
        prior_operating_contract=json.loads(_encode(contract)),
        amendment_scope=dict(
            post_result_pilot_amendment=True,
            pooled_statistics_status="descriptive_only",
            permission=(
                "Eligible for a fresh 44-frame B255 check after separate Turn-14 release. "
                "No immediate dispatch or general qualification."
            ),
            immediate_live_dispatch_authorized=False,
            general_l2_qualification=False,
            transfer_to_other_spectra=False,
            l4_authorized=False,
            simulator_calibration_loader_authorized=False,
            stage_p1_authorized=False,
        ),
        l1_certificate_version=verified_l1["certificate_version"],
        l1_certificate_sha256=verified_l1["certificate_sha256"],
        l1_certificate_file_sha256=l1_file_sha,
        l2_certificate_version=verified_l2["certificate_version"],
        l2_certificate_sha256=verified_l2["certificate_sha256"],
        l2_certificate_file_sha256=l2_file_sha,
        l2_certificate_authorized_child_revision=verified_l2["authorized_child_revision"],
        source_c3_v2=dict(
            verified_l2["source_c3_v2"],
            session_id=verified_l2["session_id"],
            runner_sha256=verified_l2["sealed_runner_sha256"],
        ),
        source_c3_v3=dict(
            dir=str(c3_v3_root),
            session_id=target_session,
            sealed_status=seal["status"],
            sealed_finished_utc=sealed_finished_utc,
            runner_sha256=runner_sha,
            dc_screen_sha256=calibration.get("software", {}).get("dc_screen_sha256"),
            manifest_sha256=manifest_sha256,
            state_sha256=state_sha256,
            calibration_sha256=seal["sha256"]["pilot_calibration.json"],
            events_sha256=seal["sha256"]["events.jsonl"],
            report_sha256=report_sha,
            raw_csv_sha256={raw: seal["sha256"][raw] for _, raw, _ in C3_V3_L3_ENTRY_SUBMISSION_SPECS},
            raw_csv_rows={raw: rows for _, raw, rows in C3_V3_L3_ENTRY_SUBMISSION_SPECS},
            total_raw_frames=84,
            entry_wire_instructions_sha256=_sha(_canonical_json_bytes(wire_instructions)),
            entry_wire_instruction_count=len(wire_instructions),
            dispatched_labels=["l3_entry_check"],
            diagnostics_0_dispatched=False,
            diagnostics_1_dispatched=False,
            automatic_retries=0,
            reserved_credits=gross,
            wallet_delta=net,
            early_release_unused_credits=gross - net,
            wallet_reconciled=True,
            terminal_reason=caught_reason,
            sealed_global_budget_file=state.get("global_budget_file"),
        ),
        lineage=dict(
            ancestor_l0_v2_1=verified_l2["lineage"]["ancestor_l0_v2_1"],
            ancestor_l0_dc_v1_2=verified_l2["lineage"]["ancestor_l0_dc_v1_2"],
            ancestor_c3_v1=verified_l2["lineage"]["parent_c3_v1"],
            ancestor_c3_v2=dict(
                verified_l2["lineage"]["c3_v2"],
                l2_certificate_version=verified_l2["certificate_version"],
                l2_certificate_sha256=verified_l2["certificate_sha256"],
            ),
            parent_c3_v3=dict(
                revision=C3_L3_REVISION,
                dir=str(c3_v3_root),
                manifest_sha256=manifest_sha256,
                state_sha256=state_sha256,
                session_id=target_session,
            ),
        ),
        global_budget_snapshot=budget_snapshot,
        c3_v2_gate_reproduction=verified_l2["gate_reproduction"],
        c3_v3_entry_reproduction=dict(
            evaluator="_evaluate_l3_entry_check",
            passed=False,
            failed_checks=replayed_entry["failed_checks"],
            gate_checks=replayed_entry["gate_checks"],
            original_stop_reason=caught_reason,
            readback_verification=dict(
                polarizer_commands=list(POLARIZER_COMMANDS),
                pol_readback_atol_deg=POL_READBACK_ATOL_DEG,
                pol_readback_rtol=0.0,
                discrete_exact_equality=True,
                max_abs_discrete_readback_diff=replay_pilot.max_abs_discrete_readback_diff,
                max_abs_pol_1_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_1"],
                max_abs_pol_2_readback_diff_deg=replay_pilot.max_abs_pol_readback_diff_deg["pol_2"],
                monotonic_timestamps_verified=True,
                six_channel_headroom_and_floor_verified=True,
                all_84_rows_ir_supported=True,
            ),
            entry_check=replayed_entry,
        ),
        two_session_descriptive_summary=two_session_summary,
        f_cal_by_branch=verified_l2["f_cal_by_branch"],
        theta_0_ir_deg_by_level=verified_l2["theta_0_ir_deg_by_level"],
        dark_floor=verified_l2["dark_floor"],
    )
    cert_payload["certificate_sha256"] = _sha(_canonical_json_bytes(cert_payload))
    return cert_payload


def verify_l2_transfer_certificate(
    certificate: Path | str | dict,
    c3_v3_dir: Path | str,
    *,
    c3_v2_dir: Path | str | None = None,
    c3_v1_dir: Path | str | None = None,
    l1_certificate: Path | str | dict | None = None,
    l2_certificate: Path | str | dict | None = None,
    global_budget_file: Path | str | None = None,
    ignore_generations: tuple[str, ...] | set[str] = (),
    mode: str | None = None,
    archive_dir: Path | str | None = None,
) -> dict:
    """Verify two-session L2 transfer certificate self-digest, file bytes, scope AND full replay."""
    c3_v3_root = Path(c3_v3_dir).resolve()
    c3_v2_root = Path(c3_v2_dir).resolve() if c3_v2_dir is not None else None
    c3_v1_root = Path(c3_v1_dir).resolve() if c3_v1_dir is not None else None
    cert_file_bytes = None
    if isinstance(certificate, (str, Path)):
        cert_path = Path(certificate).resolve()
        if cert_path.is_symlink() or not cert_path.is_file():
            raise ValueError("Missing or invalid L2 transfer certificate file")
        for sealed_root in (c3_v3_root, c3_v2_root, c3_v1_root):
            if sealed_root is not None and cert_path.is_relative_to(sealed_root):
                raise ValueError("L2 transfer certificate must reside outside all sealed custody directories")
        cert_file_bytes = cert_path.read_bytes()
        try:
            cert = json.loads(cert_file_bytes.decode("utf8"))
        except Exception as exc:
            raise ValueError("Malformed L2 transfer certificate JSON") from exc
    elif isinstance(certificate, dict):
        cert = json.loads(_encode(certificate))
    else:
        raise ValueError("Expected an L2 transfer certificate path or dictionary")

    if (not isinstance(cert, dict)
            or cert.get("certificate_version") != C3_L2_TRANSFER_CERT_VERSION
            or cert.get("protocol") != PROTOCOL_ID
            or cert.get("source_calibration_revisions") != [C3_L2_REVISION, C3_L3_REVISION]
            or cert.get("l2_acquired") is not True
            or cert.get("original_l2_gate_passed") is not False
            or cert.get("l2_ready") is not False
            or cert.get("qualified_reference") is not None
            or cert.get("c3_v3_entry_acquired") is not True
            or cert.get("c3_v3_entry_check_passed") is not False
            or cert.get("c3_v3_diagnostics_acquired") is not False
            or cert.get("retroactive_l2_qualification_mutation") is not False
            or cert.get("candidate_reference") != "ir_3_branch_aware"
            or cert.get("eligible_for_b255_l3_transfer_check") is not True
            or cert.get("authorized_child_revision") != C3_V4_REVISION
            or cert.get("authorized_child_blocks") != ["L3"]
            or cert.get("authorized_illumination") != "B255"
            or cert.get("l2_certificate_authorized_child_revision") != C3_L3_REVISION
            or not _is_full_sha256_hex(cert.get("certificate_sha256"))):
        raise ValueError("Invalid L2 transfer certificate schema, mutated L2 status or unauthorized scope")
    if mode == "live" and cert.get("mode") != "live":
        raise ValueError("Live C3-v4 requires a live L2 transfer certificate")
    body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    if _sha(_canonical_json_bytes(body)) != cert["certificate_sha256"]:
        raise ValueError("L2 transfer certificate self-integrity digest mismatch")
    cert_seed = cert.get("seed", 20261218)
    if type(cert_seed) is not int or cert_seed < 0:
        raise ValueError("Invalid seed in L2 transfer certificate")
    recomputed = certify_l2_transfer_from_sealed(
        c3_v3_root,
        c3_v2_dir=c3_v2_root,
        c3_v1_dir=c3_v1_root,
        l1_certificate=l1_certificate,
        l2_certificate=l2_certificate,
        global_budget_file=global_budget_file,
        ignore_generations=ignore_generations,
        seed=cert_seed,
        archive_dir=archive_dir,
    )
    if cert != recomputed:
        raise ValueError("L2 transfer certificate disagrees with sealed C3-v2/C3-v3 custody, lineage or replay")
    if cert_file_bytes is not None and cert_file_bytes != _encode(recomputed, 2).encode("utf8"):
        raise ValueError("L2 transfer certificate file bytes differ from canonical strict-JSON serialization")
    return recomputed


def _dc_empirical_cadence(parent_root, parent_calibration_rel):
    checkpoint = _checkpoint_path(parent_root, parent_calibration_rel)
    csv_paths = [checkpoint.parent / f"{i:04d}_L0.csv" for i in (1, 2)]
    if not all(p.is_file() and not p.is_symlink() for p in csv_paths):
        raise ValueError("Missing sealed L0-DC-v1.2 raw CSV custody files")
    dfs = [pd.read_csv(p) for p in csv_paths]
    if [len(df) for df in dfs] != [46, 70]:
        raise ValueError("L0-DC-v1.2 raw CSV row counts disagree with 46 + 70 plan")
    dt0_a = np.diff(dfs[0].timestamp.to_numpy(dtype=float))[dfs[0].intervention.to_numpy(dtype=float)[1:] == 0]
    dt0_all = np.concatenate([
        np.diff(df.timestamp.to_numpy(dtype=float))[df.intervention.to_numpy(dtype=float)[1:] == 0]
        for df in dfs
    ])
    dt1_all = np.concatenate([
        np.diff(df.timestamp.to_numpy(dtype=float))[df.intervention.to_numpy(dtype=float)[1:] != 0]
        for df in dfs
    ])
    return dict(
        no_intervention_cadence_s=DC_EMPIRICAL_CADENCE_NO_INTERVENTION_S,
        intervention_cadence_s=DC_EMPIRICAL_CADENCE_INTERVENTION_S,
        measured_batch_a_no_intervention_mean_s=float(np.mean(dt0_a)),
        measured_pooled_no_intervention_median_s=float(np.median(dt0_all)),
        measured_pooled_intervention_median_s=float(np.median(dt1_all)),
    )


def _c3_provenance(guard):
    parent_cal = guard.parent_calibration
    ancestor_cal = guard.ancestor_calibration
    l0 = ancestor_cal.get("L0", {})
    inherited = parent_cal.get("provenance_inherited", {})
    fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if (l0.get("clock_valid") is not True
            or inherited.get("clock_valid") is not True
            or not all(k in l0 and inherited.get(k) == l0[k] for k in fields)):
        raise ValueError("C3-v1 requires verified Run-2 clock and motor provenance through L0-DC-v1.2")
    parent_state = json.loads((guard.parent_root / BUDGET_FILE).read_bytes())
    dc_cadence = _dc_empirical_cadence(guard.parent_root, parent_state["calibration"])
    dc_dark = parent_cal.get("L0_DC", {}).get("dark_baselines", {})
    dc_dark_floor = None
    if "nominal" in dc_dark and "reduced" in dc_dark:
        dc_dark_floor = {
            ch: max(float(dc_dark["nominal"][ch]), float(dc_dark["reduced"][ch]))
            for ch in OPTICAL_CHANNELS
            if ch in dc_dark["nominal"] and ch in dc_dark["reduced"]
        }
    dc_attempts = parent_cal.get("blocks", {}).get("L0", {}).get("attempts", ())
    dc_session = dc_attempts[-1].get("session_id") if dc_attempts else None
    startup_est = parent_cal.get("session_boot_s", ancestor_cal.get("session_boot_s"))
    out = dict(
        calibration_revision=CALIBRATION_REVISION,
        qualified=l0["qualified"],
        ancestor_dir=parent_cal["parent_dir"],
        ancestor_manifest_sha256=parent_cal["parent_manifest_sha256"],
        ancestor_state_sha256=parent_cal["parent_state_sha256"],
        dc_parent_revision=parent_cal["calibration_revision"],
        dc_parent_l0_ready=parent_cal.get("l0_ready", False),
        dc_parent_manifest_sha256=guard.lineage["parent_manifest_sha256"],
        dc_parent_state_sha256=guard.lineage["parent_state_sha256"],
        dc_parent_session_id=dc_session,
        dc_parent_session_boot_s=parent_cal.get("session_boot_s"),
        run2_session_boot_s=ancestor_cal.get("session_boot_s"),
        campaign_startup_estimate_s=startup_est,
        dc_cadence_diagnostics=dc_cadence,
        **{k: l0[k] for k in fields},
    )
    if dc_dark_floor and len(dc_dark_floor) == len(OPTICAL_CHANNELS):
        out["dc_dark_floor"] = dc_dark_floor
    return out


def _c3_materialized_state(guard, previous):
    provenance = _c3_provenance(guard)
    promotion = promote_dc_recipes_v1_1(guard.parent_calibration)
    if promotion is None:
        raise CalibrationStop("Parent L0-DC-v1.2 did not qualify under DC-RGB-v1.1")
    historical_v1 = promote_dc_recipes(guard.parent_calibration)
    qualification = dict(
        version=RECIPE_AMENDMENT_VERSION,
        qualified=True,
        source_revision=DC_RECOVERY_REVISION,
        source_manifest_sha256=guard.lineage["parent_manifest_sha256"],
        source_state_sha256=guard.lineage["parent_state_sha256"],
        source_session_id=provenance["dc_parent_session_id"],
        ancestor_revision=CALIBRATION_REVISION,
        ancestor_manifest_sha256=provenance["ancestor_manifest_sha256"],
        ancestor_state_sha256=provenance["ancestor_state_sha256"],
        parent_results_preserved=dict(
            l0_v2_1_qualified=bool(guard.ancestor_calibration["L0"]["qualified"]),
            l0_dc_v1_2_l0_ready=bool(guard.parent_calibration.get("l0_ready", False)),
            dc_rgb_v1_candidate=historical_v1,
        ),
        promotion=promotion,
    )
    guard.state.update(l1_entry_ready=True, recipe_promotion_version=RECIPE_AMENDMENT_VERSION)
    if previous:
        if (previous.get("calibration_revision") != C3_REVISION
                or previous.get("recipes") != list(DC_CANDIDATES)
                or previous.get("l1_entry_ready") is not True):
            raise CalibrationStop("Resumed C3-v1 checkpoint lost L1 entry qualification")
        merged = dict(previous)
        merged.setdefault("provenance_inherited", provenance)
        merged.setdefault("l1_entry_qualification", qualification)
        if "session_boot_s" not in merged and provenance["campaign_startup_estimate_s"] is not None:
            merged["session_boot_s"] = provenance["campaign_startup_estimate_s"]
        return merged
    materialized = dict(
        calibration_revision=C3_REVISION,
        recipes=list(DC_CANDIDATES),
        provenance_inherited=provenance,
        l1_entry_qualification=qualification,
        l1_entry_ready=True,
    )
    if provenance["campaign_startup_estimate_s"] is not None:
        materialized["session_boot_s"] = provenance["campaign_startup_estimate_s"]
    return materialized


def _c3_v2_operating_contract(parent_cal: dict, certified_l1: dict, *,
                              m: int, discard: int, wait_ms: int,
                              probe_angle_deg: float, paired_k_values: tuple[int, ...],
                              l1_qualification: dict) -> dict:
    if m != 1 or discard != 0 or wait_ms != 0:
        raise ValueError("C3-v2 requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
    if float(probe_angle_deg) != C3_L2_PROBE_ANGLE_DEG:
        raise ValueError(f"C3-v2 requires --probe-angle-deg {C3_L2_PROBE_ANGLE_DEG:g}")
    parent_contract = parent_cal.get("operating_contract", {})
    inherited_paired = parent_contract.get("paired_k_values", [1, 10, 12])
    if list(paired_k_values) != list(inherited_paired):
        raise ValueError(f"C3-v2 requires inherited paired_k_values={tuple(inherited_paired)}")
    if (parent_contract.get("frames_per_observation") != 1
            or parent_contract.get("discard_frames_per_change") != 0
            or parent_contract.get("settling_wait_ms") != 0
            or parent_contract.get("public_observable") != "vis_3"):
        raise ValueError("Parent C3-v1 observation unit disagrees with C3-v2 contract")
    requested = float(probe_angle_deg)
    quantized = _motor_angle(requested)
    promotion = dict(l1_qualification["promotion"])
    return dict(
        version=C3_V2_CONTRACT_VERSION,
        inherited_l1_contract_version=parent_contract.get("version", "optical-v1"),
        inherited_l1_probe_angle_deg=float(parent_contract.get("probe_angle_deg", 35.0)),
        probe_angle_amendment=(
            "Turn-8 R25: 35.0 -> 30.0 deg (quantized 30.0375 deg) to clear measured "
            "k_vis~0 adverse-branch dark floor while retaining (0,3) and symmetric slip"
        ),
        dc_screen_discard_frames=2,
        discard_frames_per_change=0,
        frames_per_observation=1,
        settling_wait_ms=0,
        aggregation="mean of consecutive frames after each write group, including shams",
        dark_correction="subtract detector-specific L1 dark means for transmission ratios",
        reference_strategy="ir_3_branch_aware",
        probe_angle_deg=requested,
        requested_probe_angle_deg=requested,
        quantized_probe_angle_deg=quantized,
        symmetric_imposed_deg=float(certified_l1["imposed_deg"]),
        paired_k_values=list(paired_k_values),
        recipe_promotion_contract=dict(
            version=RECIPE_AMENDMENT_VERSION,
            g255_vis_3_max_settled_cv=.02,
            other_17_max_settled_cv=.015,
            max_replicate_delta=.03,
            historical_dc_rgb_v1_candidate=l1_qualification["parent_results_preserved"]["dc_rgb_v1_candidate"],
            candidate=promotion,
            live_authorized=True,
            authorized_blocks=["L2"],
        ),
        public_observable="vis_3",
    )


def _c3_v2_provenance(guard, cert: dict) -> dict:
    c3_v1_cal = guard.parent_calibration
    dc_cal = guard.dc_parent_calibration
    ancestor_cal = guard.ancestor_calibration
    l0 = ancestor_cal.get("L0", {})
    inherited = c3_v1_cal.get("provenance_inherited", {})
    fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if (l0.get("clock_valid") is not True
            or inherited.get("clock_valid") is not True
            or not all(k in l0 and inherited.get(k) == l0[k] for k in fields)):
        raise ValueError("C3-v2 requires verified Run-2 clock and motor provenance through L0-DC-v1.2 and C3-v1")
    out = dict(
        json.loads(_encode(inherited)),
        c3_v1_parent_revision=C3_REVISION,
        c3_v1_parent_dir=str(guard.parent_root),
        c3_v1_parent_manifest_sha256=guard.lineage["parent_manifest_sha256"],
        c3_v1_parent_state_sha256=guard.lineage["parent_state_sha256"],
        c3_v1_parent_session_id=cert["session_id"],
        c3_v1_session_boot_s=cert["L1"].get("timing_provenance", {}).get("session_boot_s"),
        l1_certificate_version=cert["certificate_version"],
        l1_certificate_sha256=cert["certificate_sha256"],
    )
    if out.get("c3_v1_session_boot_s") is not None:
        out["campaign_startup_estimate_s"] = out["c3_v1_session_boot_s"]
    return out


def _c3_v2_materialized_state(guard, previous):
    cert = guard.certified_l1_bundle
    if cert is None:
        raise ValueError("C3-v2 requires a verified L1 certificate bundle")
    provenance = _c3_v2_provenance(guard, cert)
    promotion = promote_dc_recipes_v1_1(guard.dc_parent_calibration)
    if promotion is None:
        raise CalibrationStop("Ancestor L0-DC-v1.2 did not qualify under DC-RGB-v1.1")
    historical_v1 = promote_dc_recipes(guard.dc_parent_calibration)
    qualification = dict(
        version=RECIPE_AMENDMENT_VERSION,
        qualified=True,
        source_revision=DC_RECOVERY_REVISION,
        source_manifest_sha256=cert["lineage"]["parent_l0_dc_v1_2"]["manifest_sha256"],
        source_state_sha256=cert["lineage"]["parent_l0_dc_v1_2"]["state_sha256"],
        source_session_id=(cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"][-1]
                           if cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"] else None),
        ancestor_revision=CALIBRATION_REVISION,
        ancestor_manifest_sha256=cert["lineage"]["ancestor_l0_v2_1"]["manifest_sha256"],
        ancestor_state_sha256=cert["lineage"]["ancestor_l0_v2_1"]["state_sha256"],
        parent_results_preserved=dict(
            l0_v2_1_qualified=bool(guard.ancestor_calibration["L0"]["qualified"]),
            l0_dc_v1_2_l0_ready=bool(guard.dc_parent_calibration.get("l0_ready", False)),
            c3_v1_sealed_status=cert["source_c3_v1"]["sealed_status"],
            dc_rgb_v1_candidate=historical_v1,
        ),
        promotion=promotion,
    )
    certified_l1 = json.loads(_encode(cert["L1"]))
    cert_summary = dict(
        version=cert["certificate_version"],
        certificate_sha256=cert["certificate_sha256"],
        certificate_file=str(guard.l1_certificate_path),
        source_session_id=cert["session_id"],
        source_manifest_sha256=cert["source_c3_v1"]["manifest_sha256"],
        source_state_sha256=cert["source_c3_v1"]["state_sha256"],
        total_raw_frames=cert["source_c3_v1"]["total_raw_frames"],
        pol_readback_atol_deg=cert["readback_verification"]["pol_readback_atol_deg"],
        max_abs_pol_1_readback_diff_deg=cert["readback_verification"]["max_abs_pol_1_readback_diff_deg"],
        max_abs_pol_2_readback_diff_deg=cert["readback_verification"]["max_abs_pol_2_readback_diff_deg"],
        ready_L1=cert["ready_L1"],
    )
    default_paired = tuple(guard.parent_calibration.get("operating_contract", {}).get("paired_k_values", (1, 10, 12)))
    versioned_contract = _c3_v2_operating_contract(
        guard.parent_calibration, certified_l1, m=1, discard=0, wait_ms=0,
        probe_angle_deg=C3_L2_PROBE_ANGLE_DEG, paired_k_values=default_paired,
        l1_qualification=qualification,
    )
    guard.state.update(
        l1_entry_ready=True,
        l1_certified=True,
        recipe_promotion_version=RECIPE_AMENDMENT_VERSION,
        operating_contract_version=C3_V2_CONTRACT_VERSION,
    )
    if previous:
        if (previous.get("calibration_revision") != C3_L2_REVISION
                or previous.get("recipes") != list(DC_CANDIDATES)
                or previous.get("l1_entry_ready") is not True
                or previous.get("l1_certified") is not True
                or previous.get("l1_certificate_summary", {}).get("certificate_sha256") != cert["certificate_sha256"]):
            raise CalibrationStop("Resumed C3-v2 checkpoint lost L1 certification or entry qualification")
        merged = dict(previous)
        merged.setdefault("provenance_inherited", provenance)
        merged.setdefault("l1_entry_qualification", qualification)
        merged.setdefault("l1_certificate_summary", cert_summary)
        merged.setdefault("L1", certified_l1)
        merged.setdefault("operating_contract", versioned_contract)
        return merged
    return dict(
        calibration_revision=C3_L2_REVISION,
        recipes=list(DC_CANDIDATES),
        provenance_inherited=provenance,
        l1_entry_qualification=qualification,
        l1_certificate_summary=cert_summary,
        l1_entry_ready=True,
        l1_certified=True,
        L1=certified_l1,
        operating_contract=versioned_contract,
    )


def _c3_v3_operating_contract(parent_cal: dict, certified_l1: dict, *,
                              m: int, discard: int, wait_ms: int,
                              probe_angle_deg: float, paired_k_values: tuple[int, ...],
                              l1_qualification: dict) -> dict:
    if m != 1 or discard != 0 or wait_ms != 0:
        raise ValueError("C3-v3 requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
    if float(probe_angle_deg) != C3_L3_PROBE_ANGLE_DEG:
        raise ValueError(f"C3-v3 requires --probe-angle-deg {C3_L3_PROBE_ANGLE_DEG:g}")
    parent_contract = parent_cal.get("operating_contract", {})
    inherited_paired = parent_contract.get("paired_k_values", [1, 10, 12])
    if list(paired_k_values) != list(inherited_paired):
        raise ValueError(f"C3-v3 requires inherited paired_k_values={tuple(inherited_paired)}")
    if (parent_contract.get("version") != C3_V2_CONTRACT_VERSION
            or parent_contract.get("frames_per_observation") != 1
            or parent_contract.get("discard_frames_per_change") != 0
            or parent_contract.get("settling_wait_ms") != 0
            or parent_contract.get("public_observable") != "vis_3"
            or parent_contract.get("reference_strategy") != "ir_3_branch_aware"):
        raise ValueError("Parent C3-v2 observation contract disagrees with C3-v3 requirements")
    requested = float(probe_angle_deg)
    quantized = _motor_angle(requested)
    promotion = dict(l1_qualification["promotion"])
    quantized_workload = [
        list(task) for task in _workload_for_contract(
            dict(version=C3_V3_CONTRACT_VERSION, quantized_probe_angle_deg=quantized)
        )
    ]
    return dict(
        version=C3_V3_CONTRACT_VERSION,
        inherited_l1_contract_version=parent_contract.get("inherited_l1_contract_version", "optical-v1"),
        inherited_l2_contract_version=parent_contract.get("version", C3_V2_CONTRACT_VERSION),
        inherited_l1_probe_angle_deg=float(parent_contract.get("inherited_l1_probe_angle_deg", 35.0)),
        probe_angle_amendment=(
            "Turn-8 R25 & Turn-10 R33: 35.0 -> 30.0 deg (quantized 30.0375 deg) across L2 held-out, "
            "both ordinary and active L3 diagnostic moves, and versioned C3-v3 workload while "
            "preserving historical L2 training knots"
        ),
        workload_version=C3_V3_WORKLOAD_VERSION,
        workload=quantized_workload,
        dc_screen_discard_frames=2,
        discard_frames_per_change=0,
        frames_per_observation=1,
        settling_wait_ms=0,
        aggregation="mean of consecutive frames after each write group, including shams",
        dark_correction="subtract detector-specific L1 dark means for transmission ratios",
        reference_strategy="ir_3_branch_aware",
        provisional_l3_reference=True,
        probe_angle_deg=requested,
        requested_probe_angle_deg=requested,
        quantized_probe_angle_deg=quantized,
        symmetric_imposed_deg=float(certified_l1["imposed_deg"]),
        paired_k_values=list(paired_k_values),
        recipe_promotion_contract=dict(
            version=RECIPE_AMENDMENT_VERSION,
            g255_vis_3_max_settled_cv=.02,
            other_17_max_settled_cv=.015,
            max_replicate_delta=.03,
            historical_dc_rgb_v1_candidate=l1_qualification["parent_results_preserved"]["dc_rgb_v1_candidate"],
            candidate=promotion,
            live_authorized=True,
            authorized_blocks=["L3"],
        ),
        public_observable="vis_3",
    )


def _c3_v3_provenance(guard, l1_cert: dict, l2_cert: dict) -> dict:
    c3_v2_cal = guard.parent_calibration
    ancestor_cal = guard.ancestor_calibration
    l0 = ancestor_cal.get("L0", {})
    inherited = c3_v2_cal.get("provenance_inherited", {})
    fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if (l0.get("clock_valid") is not True
            or inherited.get("clock_valid") is not True
            or not all(k in l0 and inherited.get(k) == l0[k] for k in fields)):
        raise ValueError("C3-v3 requires verified Run-2 clock and motor provenance through L0-DC-v1.2, C3-v1 and C3-v2")
    l2_tp = l2_cert["L2"].get("timing_provenance", {})
    l2_subs = l2_tp.get("submissions", ())
    l2_overheads = [
        float(s["wall_s"] - s["device_span_s"]) for s in l2_subs
        if isinstance(s.get("wall_s"), (int, float)) and isinstance(s.get("device_span_s"), (int, float))
    ]
    l2_conservative_req = max(l2_overheads) if l2_overheads else 4.483492921030123
    l2_boot = l2_tp.get("session_boot_s")
    out = dict(
        json.loads(_encode(inherited)),
        c3_v2_parent_revision=C3_L2_REVISION,
        c3_v2_parent_dir=str(guard.parent_root),
        c3_v2_parent_manifest_sha256=guard.lineage["parent_manifest_sha256"],
        c3_v2_parent_state_sha256=guard.lineage["parent_state_sha256"],
        c3_v2_parent_session_id=l2_cert["session_id"],
        c3_v2_session_boot_s=l2_boot,
        c3_v2_pre_opening_s=l2_tp.get("pre_opening_s"),
        l2_cadence_diagnostics=l2_tp.get("observed_l2_cadence_diagnostics"),
        l2_conservative_request_overhead_s=l2_conservative_req,
        l1_certificate_version=l1_cert["certificate_version"],
        l1_certificate_sha256=l1_cert["certificate_sha256"],
        l2_certificate_version=l2_cert["certificate_version"],
        l2_certificate_sha256=l2_cert["certificate_sha256"],
    )
    if l2_boot is not None:
        out["campaign_startup_estimate_s"] = l2_boot
    return out


def _c3_v3_materialized_state(guard, previous):
    l1_cert = guard.certified_l1_bundle
    l2_cert = guard.certified_l2_bundle
    if l1_cert is None or l2_cert is None:
        raise ValueError("C3-v3 requires verified L1 and L2 certificate bundles")
    provenance = _c3_v3_provenance(guard, l1_cert, l2_cert)
    promotion = promote_dc_recipes_v1_1(guard.dc_parent_calibration)
    if promotion is None:
        raise CalibrationStop("Ancestor L0-DC-v1.2 did not qualify under DC-RGB-v1.1")
    historical_v1 = promote_dc_recipes(guard.dc_parent_calibration)
    qualification = dict(
        version=RECIPE_AMENDMENT_VERSION,
        qualified=True,
        source_revision=DC_RECOVERY_REVISION,
        source_manifest_sha256=l1_cert["lineage"]["parent_l0_dc_v1_2"]["manifest_sha256"],
        source_state_sha256=l1_cert["lineage"]["parent_l0_dc_v1_2"]["state_sha256"],
        source_session_id=(l1_cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"][-1]
                           if l1_cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"] else None),
        ancestor_revision=CALIBRATION_REVISION,
        ancestor_manifest_sha256=l1_cert["lineage"]["ancestor_l0_v2_1"]["manifest_sha256"],
        ancestor_state_sha256=l1_cert["lineage"]["ancestor_l0_v2_1"]["state_sha256"],
        parent_results_preserved=dict(
            l0_v2_1_qualified=bool(guard.ancestor_calibration["L0"]["qualified"]),
            l0_dc_v1_2_l0_ready=bool(guard.dc_parent_calibration.get("l0_ready", False)),
            c3_v1_sealed_status=l1_cert["source_c3_v1"]["sealed_status"],
            c3_v2_sealed_status=l2_cert["source_c3_v2"]["sealed_status"],
            c3_v2_original_gate_passed=False,
            c3_v2_qualified_reference=None,
            c3_v2_l2_ready=False,
            dc_rgb_v1_candidate=historical_v1,
        ),
        promotion=promotion,
    )
    certified_l1 = json.loads(_encode(l1_cert["L1"]))
    certified_l2 = json.loads(_encode(l2_cert["L2"]))
    if certified_l2.get("qualified_reference") is not None:
        raise ValueError("C3-v3 requires certified L2 qualified_reference to remain None")
    l1_cert_summary = dict(
        version=l1_cert["certificate_version"],
        certificate_sha256=l1_cert["certificate_sha256"],
        certificate_file=str(guard.l1_certificate_path),
        source_session_id=l1_cert["session_id"],
        source_manifest_sha256=l1_cert["source_c3_v1"]["manifest_sha256"],
        source_state_sha256=l1_cert["source_c3_v1"]["state_sha256"],
        total_raw_frames=l1_cert["source_c3_v1"]["total_raw_frames"],
        pol_readback_atol_deg=l1_cert["readback_verification"]["pol_readback_atol_deg"],
        max_abs_pol_1_readback_diff_deg=l1_cert["readback_verification"]["max_abs_pol_1_readback_diff_deg"],
        max_abs_pol_2_readback_diff_deg=l1_cert["readback_verification"]["max_abs_pol_2_readback_diff_deg"],
        ready_L1=l1_cert["ready_L1"],
    )
    gate_rep = l2_cert["gate_reproduction"]
    l2_cert_summary = dict(
        version=l2_cert["certificate_version"],
        certificate_sha256=l2_cert["certificate_sha256"],
        certificate_file=str(guard.l2_certificate_path),
        source_session_id=l2_cert["session_id"],
        source_manifest_sha256=l2_cert["source_c3_v2"]["manifest_sha256"],
        source_state_sha256=l2_cert["source_c3_v2"]["state_sha256"],
        total_raw_frames=l2_cert["source_c3_v2"]["total_raw_frames"],
        acquisition_complete=l2_cert["acquisition_complete"],
        original_gate_passed=l2_cert["original_gate_passed"],
        qualified_reference=l2_cert["qualified_reference"],
        l2_ready=l2_cert["l2_ready"],
        candidate_reference=l2_cert["candidate_reference"],
        eligible_for_l3_transfer_check=l2_cert["eligible_for_l3_transfer_check"],
        authorized_child_revision=l2_cert["authorized_child_revision"],
        authorized_child_blocks=list(l2_cert["authorized_child_blocks"]),
        max_conditional_bias=gate_rep["max_conditional_bias"],
        max_switch_transient=gate_rep["max_switch_transient"],
        max_settled_conditional_bias=gate_rep["max_settled_conditional_bias"],
        max_first_obs_error=gate_rep["max_first_obs_error"],
        max_prediction_error=gate_rep["max_prediction_error"],
    )
    default_paired = tuple(guard.parent_calibration.get("operating_contract", {}).get("paired_k_values", (1, 10, 12)))
    versioned_contract = _c3_v3_operating_contract(
        guard.parent_calibration, certified_l1, m=1, discard=0, wait_ms=0,
        probe_angle_deg=C3_L3_PROBE_ANGLE_DEG, paired_k_values=default_paired,
        l1_qualification=qualification,
    )
    guard.state.update(
        l1_entry_ready=True,
        l1_certified=True,
        l2_evidence_certified=True,
        l2_ready=False,
        recipe_promotion_version=RECIPE_AMENDMENT_VERSION,
        operating_contract_version=C3_V3_CONTRACT_VERSION,
    )
    if previous:
        if (previous.get("calibration_revision") != C3_L3_REVISION
                or previous.get("recipes") != list(DC_CANDIDATES)
                or previous.get("l1_entry_ready") is not True
                or previous.get("l1_certified") is not True
                or previous.get("l2_evidence_certified") is not True
                or previous.get("l2_ready") is not False
                or previous.get("L2", {}).get("qualified_reference") is not None
                or previous.get("l1_certificate_summary", {}).get("certificate_sha256") != l1_cert["certificate_sha256"]
                or previous.get("l2_certificate_summary", {}).get("certificate_sha256") != l2_cert["certificate_sha256"]):
            raise CalibrationStop("Resumed C3-v3 checkpoint lost L1/L2 certification or violated L2 non-qualification")
        merged = dict(previous)
        merged.setdefault("provenance_inherited", provenance)
        merged.setdefault("l1_entry_qualification", qualification)
        merged.setdefault("l1_certificate_summary", l1_cert_summary)
        merged.setdefault("l2_certificate_summary", l2_cert_summary)
        merged.setdefault("L1", certified_l1)
        merged.setdefault("L2", certified_l2)
        merged.setdefault("operating_contract", versioned_contract)
        if "session_boot_s" not in merged and provenance.get("campaign_startup_estimate_s") is not None:
            merged["session_boot_s"] = provenance["campaign_startup_estimate_s"]
        return merged
    materialized = dict(
        calibration_revision=C3_L3_REVISION,
        recipes=list(DC_CANDIDATES),
        provenance_inherited=provenance,
        l1_entry_qualification=qualification,
        l1_certificate_summary=l1_cert_summary,
        l2_certificate_summary=l2_cert_summary,
        l1_entry_ready=True,
        l1_certified=True,
        l2_evidence_certified=True,
        l2_ready=False,
        L1=certified_l1,
        L2=certified_l2,
        operating_contract=versioned_contract,
    )
    if provenance.get("campaign_startup_estimate_s") is not None:
        materialized["session_boot_s"] = provenance["campaign_startup_estimate_s"]
    return materialized


def _c3_v4_operating_contract(parent_cal: dict, certified_l1: dict, *,
                              m: int, discard: int, wait_ms: int,
                              probe_angle_deg: float, paired_k_values: tuple[int, ...],
                              l1_qualification: dict) -> dict:
    if m != 1 or discard != 0 or wait_ms != 0:
        raise ValueError("C3-v4 requires uniform frames_per_observation=1, discard_frames=0 and settling_wait_ms=0")
    if float(probe_angle_deg) != C3_V4_PROBE_ANGLE_DEG:
        raise ValueError(f"C3-v4 requires --probe-angle-deg {C3_V4_PROBE_ANGLE_DEG:g}")
    parent_contract = parent_cal.get("operating_contract", {})
    inherited_paired = parent_contract.get("paired_k_values", [1, 10, 12])
    if list(paired_k_values) != list(inherited_paired):
        raise ValueError(f"C3-v4 requires inherited paired_k_values={tuple(inherited_paired)}")
    if (parent_contract.get("version") != C3_V3_CONTRACT_VERSION
            or parent_contract.get("frames_per_observation") != 1
            or parent_contract.get("discard_frames_per_change") != 0
            or parent_contract.get("settling_wait_ms") != 0
            or parent_contract.get("public_observable") != "vis_3"):
        raise ValueError("Parent C3-v3 observation unit disagrees with C3-v4 contract")
    requested = float(probe_angle_deg)
    quantized = _motor_angle(requested)
    promotion = dict(l1_qualification["promotion"])
    return dict(
        version=C3_V4_CONTRACT_VERSION,
        inherited_l1_contract_version=parent_contract.get("inherited_l1_contract_version", "optical-v1"),
        inherited_l2_contract_version=C3_V2_CONTRACT_VERSION,
        inherited_c3_v3_contract_version=C3_V3_CONTRACT_VERSION,
        inherited_l1_probe_angle_deg=float(parent_contract.get("inherited_l1_probe_angle_deg", 35.0)),
        probe_angle_amendment=parent_contract.get("probe_angle_amendment"),
        l3_b255_scope_amendment=(
            "Turn-13 R41-R45: post-result two-session B255-only L3 amendment with mandatory "
            "44-frame B255 private transfer check (rows 0-23, 24-31, 32-39, 40-43) and "
            "two 64-frame B255 diagnostic passes; L2 remains unqualified and L4 remains closed"
        ),
        dc_screen_discard_frames=2,
        discard_frames_per_change=0,
        frames_per_observation=1,
        settling_wait_ms=0,
        aggregation="mean of consecutive frames after each write group, including shams",
        dark_correction="subtract detector-specific L1 dark means for transmission ratios",
        reference_strategy="ir_3_branch_aware",
        reference_qualification_status="provisional_b255_l3_only_pending_b255_entry_check",
        authorized_illumination="B255",
        entry_check_frames=44,
        diagnostic_pass_frames=[64, 64],
        total_planned_frames=172,
        probe_angle_deg=requested,
        requested_probe_angle_deg=requested,
        quantized_probe_angle_deg=quantized,
        ordinary_angle_deg=quantized,
        symmetric_imposed_deg=float(certified_l1["imposed_deg"]),
        paired_k_values=list(paired_k_values),
        paired_k_execution_authorized=False,
        workload_version=C3_V4_WORKLOAD_VERSION,
        recipe_promotion_contract=dict(
            version=RECIPE_AMENDMENT_VERSION,
            g255_vis_3_max_settled_cv=.02,
            other_17_max_settled_cv=.015,
            max_replicate_delta=.03,
            historical_dc_rgb_v1_candidate=l1_qualification["parent_results_preserved"]["dc_rgb_v1_candidate"],
            candidate=promotion,
            live_authorized=True,
            authorized_blocks=["L3"],
            authorized_illumination="B255",
        ),
        public_observable="vis_3",
    )


def _c3_v4_provenance(guard, l1_cert: dict, l2_cert: dict, transfer_cert: dict) -> dict:
    c3_v3_cal = guard.parent_calibration
    ancestor_cal = guard.ancestor_calibration
    l0 = ancestor_cal.get("L0", {})
    inherited = c3_v3_cal.get("provenance_inherited", {})
    fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if (l0.get("clock_valid") is not True
            or inherited.get("clock_valid") is not True
            or not all(k in l0 and inherited.get(k) == l0[k] for k in fields)):
        raise ValueError(
            "C3-v4 requires verified Run-2 clock and motor provenance through L0-DC-v1.2, C3-v1, C3-v2 and C3-v3"
        )
    l2_tp = l2_cert["L2"].get("timing_provenance", {})
    l2_subs = l2_tp.get("submissions", ())
    l2_overheads = [
        float(s["wall_s"] - s["device_span_s"]) for s in l2_subs
        if isinstance(s.get("wall_s"), (int, float)) and isinstance(s.get("device_span_s"), (int, float))
    ]
    l2_conservative_req = max(l2_overheads) if l2_overheads else 4.483492921030123
    l2_boot = l2_tp.get("session_boot_s")
    c3_v3_tp = c3_v3_cal.get("L3", {}).get("timing_provenance", {})
    out = dict(
        json.loads(_encode(inherited)),
        c3_v3_parent_revision=C3_L3_REVISION,
        c3_v3_parent_dir=str(guard.parent_root),
        c3_v3_parent_manifest_sha256=guard.lineage["parent_manifest_sha256"],
        c3_v3_parent_state_sha256=guard.lineage["parent_state_sha256"],
        c3_v3_parent_session_id=transfer_cert["session_ids"]["c3_v3"],
        c3_v3_session_boot_s=c3_v3_tp.get("session_boot_s", c3_v3_cal.get("session_boot_s")),
        c3_v3_pre_opening_s=c3_v3_tp.get("pre_opening_s"),
        l2_cadence_diagnostics=l2_tp.get("observed_l2_cadence_diagnostics"),
        l2_conservative_request_overhead_s=l2_conservative_req,
        l1_certificate_version=l1_cert["certificate_version"],
        l1_certificate_sha256=l1_cert["certificate_sha256"],
        l2_certificate_version=l2_cert["certificate_version"],
        l2_certificate_sha256=l2_cert["certificate_sha256"],
        transfer_certificate_version=transfer_cert["certificate_version"],
        transfer_certificate_sha256=transfer_cert["certificate_sha256"],
    )
    if l2_boot is not None:
        out["campaign_startup_estimate_s"] = l2_boot
    return out


def _c3_v4_materialized_state(guard, previous):
    if previous or guard.committed or guard.wallet_delta or "calibration" in guard.state or "interrupted_calibration" in guard.state:
        raise BudgetStop("C3-v4 does not permit resume after any reservation or existing checkpoint")
    l1_cert = guard.certified_l1_bundle
    l2_cert = guard.certified_l2_bundle
    tr_cert = guard.certified_transfer_bundle
    if l1_cert is None or l2_cert is None or tr_cert is None:
        raise ValueError("C3-v4 requires verified L1, L2 and two-session L2 transfer certificate bundles")
    provenance = _c3_v4_provenance(guard, l1_cert, l2_cert, tr_cert)
    promotion = promote_dc_recipes_v1_1(guard.dc_parent_calibration)
    if promotion is None:
        raise CalibrationStop("Ancestor L0-DC-v1.2 did not qualify under DC-RGB-v1.1")
    historical_v1 = promote_dc_recipes(guard.dc_parent_calibration)
    qualification = dict(
        version=RECIPE_AMENDMENT_VERSION,
        qualified=True,
        source_revision=DC_RECOVERY_REVISION,
        source_manifest_sha256=l1_cert["lineage"]["parent_l0_dc_v1_2"]["manifest_sha256"],
        source_state_sha256=l1_cert["lineage"]["parent_l0_dc_v1_2"]["state_sha256"],
        source_session_id=(l1_cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"][-1]
                           if l1_cert["lineage"]["parent_l0_dc_v1_2"]["session_ids"] else None),
        ancestor_revision=CALIBRATION_REVISION,
        ancestor_manifest_sha256=l1_cert["lineage"]["ancestor_l0_v2_1"]["manifest_sha256"],
        ancestor_state_sha256=l1_cert["lineage"]["ancestor_l0_v2_1"]["state_sha256"],
        parent_results_preserved=dict(
            l0_v2_1_qualified=bool(guard.ancestor_calibration["L0"]["qualified"]),
            l0_dc_v1_2_l0_ready=bool(guard.dc_parent_calibration.get("l0_ready", False)),
            c3_v1_sealed_status=l1_cert["source_c3_v1"]["sealed_status"],
            c3_v2_sealed_status=l2_cert["source_c3_v2"]["sealed_status"],
            c3_v2_original_gate_passed=False,
            c3_v2_qualified_reference=None,
            c3_v2_l2_ready=False,
            c3_v3_sealed_status=tr_cert["source_c3_v3"]["sealed_status"],
            c3_v3_entry_check_passed=False,
            c3_v3_diagnostics_acquired=False,
            dc_rgb_v1_candidate=historical_v1,
        ),
        promotion=promotion,
    )
    certified_l1 = json.loads(_encode(l1_cert["L1"]))
    certified_l2 = json.loads(_encode(l2_cert["L2"]))
    if certified_l2.get("qualified_reference") is not None:
        raise ValueError("C3-v4 requires certified L2 qualified_reference to remain None")
    l1_cert_summary = dict(
        version=l1_cert["certificate_version"],
        certificate_sha256=l1_cert["certificate_sha256"],
        certificate_file=str(guard.l1_certificate_path),
        source_session_id=l1_cert["session_id"],
        source_manifest_sha256=l1_cert["source_c3_v1"]["manifest_sha256"],
        source_state_sha256=l1_cert["source_c3_v1"]["state_sha256"],
        total_raw_frames=l1_cert["source_c3_v1"]["total_raw_frames"],
        pol_readback_atol_deg=l1_cert["readback_verification"]["pol_readback_atol_deg"],
        max_abs_pol_1_readback_diff_deg=l1_cert["readback_verification"]["max_abs_pol_1_readback_diff_deg"],
        max_abs_pol_2_readback_diff_deg=l1_cert["readback_verification"]["max_abs_pol_2_readback_diff_deg"],
        ready_L1=l1_cert["ready_L1"],
    )
    gate_rep = l2_cert["gate_reproduction"]
    l2_cert_summary = dict(
        version=l2_cert["certificate_version"],
        certificate_sha256=l2_cert["certificate_sha256"],
        certificate_file=str(guard.l2_certificate_path),
        source_session_id=l2_cert["session_id"],
        source_manifest_sha256=l2_cert["source_c3_v2"]["manifest_sha256"],
        source_state_sha256=l2_cert["source_c3_v2"]["state_sha256"],
        total_raw_frames=l2_cert["source_c3_v2"]["total_raw_frames"],
        acquisition_complete=l2_cert["acquisition_complete"],
        original_gate_passed=l2_cert["original_gate_passed"],
        qualified_reference=l2_cert["qualified_reference"],
        l2_ready=l2_cert["l2_ready"],
        candidate_reference=l2_cert["candidate_reference"],
        eligible_for_l3_transfer_check=l2_cert["eligible_for_l3_transfer_check"],
        authorized_child_revision=l2_cert["authorized_child_revision"],
        authorized_child_blocks=list(l2_cert["authorized_child_blocks"]),
        max_conditional_bias=gate_rep["max_conditional_bias"],
        max_switch_transient=gate_rep["max_switch_transient"],
        max_settled_conditional_bias=gate_rep["max_settled_conditional_bias"],
        max_first_obs_error=gate_rep["max_first_obs_error"],
        max_prediction_error=gate_rep["max_prediction_error"],
    )
    transfer_file_sha = _sha(guard.transfer_certificate_path.read_bytes())
    transfer_cert_summary = dict(
        version=tr_cert["certificate_version"],
        certificate_sha256=tr_cert["certificate_sha256"],
        certificate_file_sha256=transfer_file_sha,
        certificate_file=str(guard.transfer_certificate_path),
        session_ids=dict(tr_cert["session_ids"]),
        source_c3_v3_manifest_sha256=tr_cert["source_c3_v3"]["manifest_sha256"],
        source_c3_v3_state_sha256=tr_cert["source_c3_v3"]["state_sha256"],
        source_c3_v3_total_raw_frames=tr_cert["source_c3_v3"]["total_raw_frames"],
        l2_acquired=tr_cert["l2_acquired"],
        original_l2_gate_passed=tr_cert["original_l2_gate_passed"],
        l2_ready=tr_cert["l2_ready"],
        qualified_reference=tr_cert["qualified_reference"],
        c3_v3_entry_acquired=tr_cert["c3_v3_entry_acquired"],
        c3_v3_entry_check_passed=tr_cert["c3_v3_entry_check_passed"],
        c3_v3_diagnostics_acquired=tr_cert["c3_v3_diagnostics_acquired"],
        retroactive_l2_qualification_mutation=tr_cert["retroactive_l2_qualification_mutation"],
        candidate_reference=tr_cert["candidate_reference"],
        eligible_for_b255_l3_transfer_check=tr_cert["eligible_for_b255_l3_transfer_check"],
        authorized_child_revision=tr_cert["authorized_child_revision"],
        authorized_child_blocks=list(tr_cert["authorized_child_blocks"]),
        authorized_illumination=tr_cert["authorized_illumination"],
    )
    default_paired = tuple(guard.parent_calibration.get("operating_contract", {}).get("paired_k_values", (1, 10, 12)))
    versioned_contract = _c3_v4_operating_contract(
        guard.parent_calibration,
        certified_l1,
        m=1,
        discard=0,
        wait_ms=0,
        probe_angle_deg=C3_V4_PROBE_ANGLE_DEG,
        paired_k_values=default_paired,
        l1_qualification=qualification,
    )
    guard.state.update(
        l1_entry_ready=True,
        l1_certified=True,
        l2_evidence_certified=True,
        l2_transfer_certified=True,
        l2_ready=False,
        c3_v3_entry_check_passed=False,
        recipe_promotion_version=RECIPE_AMENDMENT_VERSION,
        operating_contract_version=C3_V4_CONTRACT_VERSION,
    )
    materialized = dict(
        calibration_revision=C3_V4_REVISION,
        recipes=list(DC_CANDIDATES),
        provenance_inherited=provenance,
        l1_entry_qualification=qualification,
        l1_certificate_summary=l1_cert_summary,
        l2_certificate_summary=l2_cert_summary,
        transfer_certificate_summary=transfer_cert_summary,
        l1_entry_ready=True,
        l1_certified=True,
        l2_evidence_certified=True,
        l2_transfer_certified=True,
        l2_ready=False,
        c3_v3_entry_check_passed=False,
        L1=certified_l1,
        L2=certified_l2,
        operating_contract=versioned_contract,
    )
    if provenance.get("campaign_startup_estimate_s") is not None:
        materialized["session_boot_s"] = provenance["campaign_startup_estimate_s"]
    return materialized


# The v4 software record contains source digests, not the Git revision. These
# are the two source blobs at this commit, independent of the child checkout.
C3_V4_COMMIT = "d901868eddb16de6e28685817774c50b91ef6b12"
C3_V4_RUNNER_SHA256 = "d35da08cdd1fad1f68037d25c2d887978eef0d5bafcef287c968816c6db68e7e"
C3_V4_DC_SCREEN_SHA256 = "d10681638cd5c390ec471cc9f186b4e8f626a0106bdf8b0cb3e709cacc5fe4ca"
C3_V4_SESSION_ID = "ef037c92-a2b4-49d6-98ef-4dd89943949b"
C3_V4_DIRECTORY = "live_lt_aeon_dlpv_c3_v4"
C3_V4_MANIFEST_SHA256 = "ab1c3038885dfb0f011335d56015f5dd33ccab003aa8d7dd3daf4eebe95f61ad"
C3_V4_STATE_SHA256 = "0e012a00b24802b902b9bbbf8847005f129f53994091833cc5eb5a7d066a30b7"
C3_V4_CALIBRATION_SHA256 = "cd9251944e7ae8588ff256dd4569ecaa074e75c0bf6eb249ff98a7f49e26f61f"
C3_V4_FILE_SHA256 = {
    "pilot_custody_manifest.json": C3_V4_MANIFEST_SHA256,
    BUDGET_FILE: C3_V4_STATE_SHA256,
    "pilot_calibration.json": C3_V4_CALIBRATION_SHA256,
    "pilot_report.md": "49c8b9d760cc1f0385457d6f9256318c9d4941f48acadb4eb674aebfc8a4506b",
    "events.jsonl": "f983fd538b317f8b3234885021ed25954657da6b160c739e9938a2c54d7defbd",
    "0001_L3.csv": "89ab749723a1e39726706e726af73d389289453f8628423241558d6656870433",
    "0002_L3.csv": "61d894d53fde4f47b0a73801070d92f46a6895d406aef4e993eee51334e27bf0",
    "0003_L3.csv": "c2d24c8aeddfb6dd852627d283f35be11f62df7abe9773309c179930be39ec2a",
}
C3_V5_REGISTRY_SHA256 = "0807f00b43d34e536fca15a0dcc62e414e22a0cafc91490f8545f34a40c12e23"
C3_V5_CERTIFICATES = {
    "l1": ("c3_v1_l1_cert_v1.json", "cd429480da778ace309574f0ab75c90f0d7836a25e8ba209b2c674ce79e83503"),
    "l2": ("c3_v2_l2_cert_v1.json", "31cfda14285f779ce698f9ab12338dc8ed94ed65e47068b2742ff6e2c1a479ce"),
    "transfer": ("c3_v3_l2_transfer_cert_v1.json", "73bd4d91c3ecaa2cc42938fc72c8d1abec9833014a4e051a6926a2ae8dc3330c"),
}
_WORKTREE = Path(__file__).resolve().parents[4]
C3_V5_ARCHIVE_DIR = (
    _WORKTREE.parent.parent if _WORKTREE.parent.name == ".worktrees" else _WORKTREE
) / "data/track_b_live_archive"


def _pinned_history_bytes(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid C3-v5 evidence file {path.name}")
    data = path.read_bytes()
    if _sha(data) != expected:
        raise ValueError(f"C3-v5 history SHA-256 mismatch for {path.name}")
    return data


def _verify_c3_v5_reservation(budget, snapshot):
    """Allow one new slot, one state digest and the corresponding aggregate debit."""
    current = json.loads(budget.read_bytes())
    entries = current["generations"]
    child = budget.parent / "live_lt_aeon_dlpv_c3_v5"
    blocks = {**snapshot["revision_blocks"], C3_V5_REVISION: {"L4A": {str(child): C3_V5_CAP}}}
    if (current["mode"] not in ("live", "dry-run") or current["protocol"] != PROTOCOL_ID
            or current["global_gross_ceiling"] != GLOBAL_CEILING or current["global_net_ceiling"] != GLOBAL_CEILING
            or set(entries) != {*snapshot["generations"], str(child)} or current["revision_blocks"] != blocks
            or child.is_symlink() or not child.is_dir()):
        raise ValueError("Unexpected C3-v5 reservation or changed historical slots")
    for key, entry in snapshot["generations"].items():
        # The ledger adds the parent's manifest when its first child commits.
        expected = dict(entry, manifest_sha256=C3_V4_MANIFEST_SHA256) if Path(key).name == C3_V4_DIRECTORY else entry
        if entries[key] != expected:
            raise ValueError("A historical generation changed after C3-v5 reservation")
    entry = entries[str(child)]
    state = json.loads(_pinned_history_bytes(child / BUDGET_FILE, entry["state_sha256"]))
    delta = entry["wallet_delta"]
    resets = 120
    if "provider_reset_evidence" in state:
        evidence = state["provider_reset_evidence"]
        if (delta != 0 or state.get("wallet_reconciled") is not True
                or _reset_pair((), [evidence["charge"], evidence["refund"]], C3_V5_CAP) != evidence):
            raise ValueError("Unverified C3-v5 reset refund")
        resets += C3_V5_CAP
    if (state["mode"] != current["mode"] or state["protocol"] != PROTOCOL_ID
            or state["calibration_revision"] != C3_V5_REVISION or state["light"] != "lt-aeon-dlpv"
            or state["parent_manifest_sha256"] != C3_V4_MANIFEST_SHA256
            or state["parent_state_sha256"] != C3_V4_STATE_SHA256
            or state["global_budget_file"] != str(budget) or state["by_block"] != {"L4A": C3_V5_CAP}
            or entry["reserved_credits"] != C3_V5_CAP or state["reserved_credits"] != C3_V5_CAP
            or type(delta) is not int or not 0 <= delta <= C3_V5_CAP or state["wallet_delta"] != delta
            or current["global_gross_reserved"] != C3_V5_GROSS_CEILING
            or state["global_gross_reserved"] != C3_V5_GROSS_CEILING
            or current["global_net_spent"] != 462 + delta or state["global_net_spent"] != 462 + delta
            or state["provider_reset_refunded_credits"] != resets
            or state["effective_gross_reserved"] != C3_V5_GROSS_CEILING - resets):
        raise ValueError("C3-v5 child state and campaign ledger disagree")


def verify_nine_generation_archive_mirror(
    global_budget_file: Path | str, archive_dir: Path | str, *,
    l1_certificate=None, l2_certificate=None, transfer_certificate=None, after_reservation=False,
) -> dict:
    """Verify the current nine seals separately from the historical certificate replay."""
    budget, archive = Path(global_budget_file).absolute(), Path(archive_dir).absolute()
    tree = budget.parent
    if (tree.resolve() != tree or archive.resolve() != archive or archive.is_relative_to(tree)
            or tree.is_relative_to(archive) or budget.name != GLOBAL_BUDGET_FILE):
        raise ValueError("C3-v5 requires a distinct off-worktree archive and campaign registry")
    original = archive / GLOBAL_BUDGET_FILE
    snapshot = json.loads(_pinned_history_bytes(original, C3_V5_REGISTRY_SHA256))
    if budget.is_symlink() or not budget.is_file() or budget.samefile(original):
        raise ValueError("Missing C3-v5 registry or alias of the archived snapshot")
    generations = snapshot["generations"]
    if not after_reservation:
        _pinned_history_bytes(budget, C3_V5_REGISTRY_SHA256)
    else:
        _verify_c3_v5_reservation(budget, snapshot)

    count = 0
    for key, entry in generations.items():
        # A byte-for-byte rehearsal contains the original absolute registry
        # keys. Read only the equivalent sibling files in the copied tree.
        name = Path(key).name
        local, mirrored = tree / name, archive / name
        if any(folder.is_symlink() or not folder.is_dir() for folder in (local, mirrored)):
            raise ValueError(f"Missing C3-v5 history directory {name}")
        state_hash = entry["state_sha256"]
        manifest_hash = entry.get("manifest_sha256")
        if name == C3_V4_DIRECTORY:
            manifest_hash = C3_V4_MANIFEST_SHA256
        elif state_hash in LEGACY_INTERRUPTION_SEALS:
            manifest_hash = LEGACY_INTERRUPTION_SEALS[state_hash][0]
        if not manifest_hash:
            raise ValueError(f"Unbound custody manifest for {name}")
        seal = json.loads(_pinned_history_bytes(local / "pilot_custody_manifest.json", manifest_hash))
        files = {**seal["sha256"], BUDGET_FILE: state_hash, "pilot_custody_manifest.json": manifest_hash}
        if (name == C3_V4_DIRECTORY and files != C3_V4_FILE_SHA256
                or any({p.name for p in folder.iterdir()} != files.keys() for folder in (local, mirrored))):
            raise ValueError(f"C3-v5 custody inventory mismatch for {name}")
        for filename, digest in files.items():
            _pinned_history_bytes(local / filename, digest)
            _pinned_history_bytes(mirrored / filename, digest)
            if (local / filename).samefile(mirrored / filename):
                raise ValueError(f"Archive aliases campaign evidence for {name}/{filename}")
        count += len(seal["sha256"])
    if len(generations) != 9 or count != 62:
        raise ValueError("Expected nine registered generations and 62 custody files")

    hashes = {}
    supplied = dict(l1=l1_certificate, l2=l2_certificate, transfer=transfer_certificate)
    for label, (filename, digest) in C3_V5_CERTIFICATES.items():
        source, backup = tree / "certificates" / filename, archive / "certificates" / filename
        if ((supplied[label] is not None and Path(supplied[label]).absolute() != source)
                or source.parent.is_symlink() or backup.parent.is_symlink()):
            raise ValueError(f"Invalid C3-v5 {label} certificate path")
        _pinned_history_bytes(source, digest)
        _pinned_history_bytes(backup, digest)
        if source.samefile(backup):
            raise ValueError("Certificate archive aliases campaign evidence")
        hashes[label] = digest
    return dict(verified=True, generations_verified=len(generations), custody_files_verified=count,
                global_budget_sha256=C3_V5_REGISTRY_SHA256, certificate_file_sha256=hashes)


def _verify_c3_v5_history(guard, *, after_reservation=False):
    if after_reservation:
        _check_l4a_checkpoints(guard._l4a_checkpoints)
    if after_reservation and (guard.global_path.read_bytes() != _encode(guard.registry, 2).encode()
                              or guard.path.read_bytes() != _encode(guard.state, 2).encode()):
        raise ValueError("C3-v5 ledger changed outside the campaign lock")
    return verify_nine_generation_archive_mirror(
        guard.global_path, C3_V5_ARCHIVE_DIR, l1_certificate=guard.l1_certificate_path,
        l2_certificate=guard.l2_certificate_path, transfer_certificate=guard.transfer_certificate_path,
        after_reservation=after_reservation,
    )


def _verified_l3_probe_medians(l3):
    trials = l3["trials"]
    pairs = {(j, z) for j in (0, 1) for z in ("sham", "B", "A+", "A-")}
    if len(trials) != len(pairs) or {(t["pass"], t["state"]) for t in trials} != pairs:
        raise ValueError("C3-v4 requires eight unique diagnostic trials")
    durations = {}
    for name in ("one_sided", "two_sided"):
        spans = [t["macro_seconds"][name] for t in trials]
        if (not all(type(s) in (float, int) and math.isfinite(s) and s > 0 for s in spans)
                or statistics.median(spans) != l3["diagnostic_seconds"][name]):
            raise ValueError(f"C3-v4 {name} probe duration disagrees with the eight trials")
        durations[name] = l3["diagnostic_seconds"][name]
    return durations


def _verify_c3_v4_remedies(cal):
    l3 = cal["L3"]
    check = l3["remedy_reference_consistency"]
    actions = {"A+", "A-", "B"}
    scale, signal = cal["L1"]["centered_nominal_signal"]["C255"], cal["L1"]["T_p"]
    if (l3["remedy_reference_consistent"] is not True or check["consistent"] is not True
            or check["missing_b_to_sham_pairs"] or check["duplicate_sham_keys"]
            or check["total_remedies_checked"] != 24 or check["epsilon_L"] != EPSILON_L):
        raise ValueError("C3-v4 remedy consistency failed")
    for kind, states in (("nominal", ("sham", "A+", "A-")), ("b_to_sham", ("B",))):
        matrix = check[kind + "_error_matrix"]
        expected = {(j, z, a) for j in (0, 1) for z in states for a in actions}
        keys = {(r["pass"], r.get("state", "B"), r["action_label"]) for r in matrix}
        if (len(matrix) != len(expected) or keys != expected
                or check[kind + "_keys_complete_unique"] is not True
                or check[kind + "_passed"] is not True
                or max(r["abs_error"] for r in matrix) != check[f"max_{kind}_remedy_abs_error"]):
            raise ValueError(f"C3-v4 {kind} keyed remedy matrix incomplete or inconsistent")
        for row in matrix:
            partner = row["nominal_vis" if kind == "nominal" else "sham_vis"]
            key = f"pass_{row['pass']}:" + (row["state"] + ":" if kind == "nominal" else "") + row["action_label"]
            if (row["key"] != key or row.get("missing_partner") or row["commands_matched"] is not True
                    or row["passed"] is not True or row["finite"] is not True
                    or row["signed_error"] != (row["ir_pred"] - partner) / scale
                    or not abs(row["signed_error"]) == row["abs_error"] < EPSILON_L):
                raise ValueError(f"C3-v4 invalid remedy comparison {key}")
    censor = l3["crossed_remedy_censoring"]
    floor = cal["L2"]["dark_floor"]["vis_3"]
    censored = [r for r in check["nominal_error_matrix"] if r["crossed_censored"]]
    bound = max((max(abs(floor - r["ir_pred"]), abs(r["nominal_vis"] - r["ir_pred"])) / scale
                 for r in censored), default=0.)
    if (censor["crossed_remedy_rows"] != 4 or censor["censored_floor_rows"] != len(censored)
            or censor["within_epsilon_L"] is not True or not bound == censor["max_censored_error_bound"] < EPSILON_L):
        raise ValueError("C3-v4 crossed-remedy censor bound failed")
    envelope = 2 * EPSILON_L * scale / signal
    for trial in l3["trials"]:
        losses = trial["remedy_losses"]
        correct = "B" if trial["state"] == "sham" else trial["state"]
        if (set(losses) != actions or not all(math.isfinite(x) and x >= 0 for x in losses.values())
                or min(losses[a] for a in actions - {correct}) - losses[correct] != trial["wrong_minus_correct"]):
            raise ValueError("C3-v4 remedy loss table disagrees with reported margin")
    minimum = min(t["wrong_minus_correct"] for t in l3["trials"])
    if (l3["remedy_ordering_robust"] is not True or l3["remedy_loss_separation"] != minimum
            or l3["remedy_error_envelope"] != envelope or not minimum > envelope):
        raise ValueError("C3-v4 remedy ordering is not strictly robust")


def _verify_c3_v4_acquisition(parent, state, cal):
    if (state["protocol"] != PROTOCOL_ID or cal["protocol"] != PROTOCOL_ID or state["mode"] != "live"
            or cal["mode"] != "live" or cal["queue"] is not False or cal["automatic_retries"] != 0
            or state["light"] != "lt-aeon-dlpv" or state["by_block"] != {"L3": 115}
            or state["calibration_sha256"] != C3_V4_CALIBRATION_SHA256
            or cal["software"]["runner_sha256"] != C3_V4_RUNNER_SHA256
            or cal["software"]["dc_screen_sha256"] != C3_V4_DC_SCREEN_SHA256
            or cal["status"] != "complete" or cal["acquisition_status"] != "complete"
            or cal["L2"]["qualified_reference"] is not None
            or cal["selected"] != ["L3"] or set(cal["blocks"]) != {"L3"}
            or cal["provenance_inherited"]["clock_valid"] is not True):
        raise ValueError("C3-v4 parent protocol, software, clock or status mismatch")
    for record in (state, cal):
        if (record["calibration_revision"] != C3_V4_REVISION or record["reserved_credits"] != 115
                or record["wallet_delta"] != 82 or record["wallet_reconciled"] is not True
                or record["global_gross_reserved"] != 870 or record["global_net_spent"] != 462
                or record["provider_reset_refunded_credits"] != 120 or record["effective_gross_reserved"] != 750
                or record["b255_entry_passed"] is not True or record["calibration_status"] != "qualified"
                or record["diagnostic_acquisition_status"] != "complete"
                or record["l2_ready"] is not False or record["c3_v3_entry_check_passed"] is not False):
            raise ValueError("C3-v4 qualification or budget mismatch")
    l3 = cal["L3"]
    entry = l3["b255_entry_check"]
    if (l3["calibration_status"] != "qualified" or l3["l3_qualified"] is not True
            or l3["b255_entry_passed"] is not True or entry["passed"] is not True
            or entry["failed_checks"] or len(entry["gate_checks"]) != 7
            or not all(v is True for v in entry["gate_checks"].values())
            or l3["diagnostic_passes_acquired"] != 2 or l3["quantized_probe_angle_deg"] != 30.0375):
        raise ValueError("C3-v4 B255 entry or diagnostic qualification failed")
    _verified_l3_probe_medians(l3)
    _verify_c3_v4_remedies(cal)
    events = defaultdict(list)
    for line in _pinned_history_bytes(parent / "events.jsonl", C3_V4_FILE_SHA256["events.jsonl"]).splitlines():
        row = json.loads(line)
        events[row["event"]].append(row)
    attempt, = cal["blocks"]["L3"]["attempts"]
    session, = events["session"]
    reconciled, = events["reconciled"]
    if (session["session_id"] != C3_V4_SESSION_ID or session["block"] != "L3"
            or session["config"] != "standard" or session["config_version"] != "1.1"
            or session["model"] != MODELS["standard"] or session["chamber_id"] != state["light"]
            or attempt["session_id"] != C3_V4_SESSION_ID or attempt["chamber_id"] != state["light"]
            or attempt["status"] != "complete" or attempt["action"] != "optical_diagnostics"
            or attempt["reserved"] != 115 or attempt["wallet_delta"] != 82
            or reconciled["matched"] is not True or reconciled["delta"] != 82):
        raise ValueError("C3-v4 L3 session, chamber or wallet mismatch")
    previous = -math.inf
    batches = (("l3_b255_entry_check", 44), ("diagnostics_0", 64), ("diagnostics_1", 64))
    for i, ((label, n), receipt, sub) in enumerate(zip(batches, events["received"], attempt["submissions"], strict=True)):
        name = f"{i + 1:04d}_L3.csv"
        raw = _pinned_history_bytes(parent / name, C3_V4_FILE_SHA256[name])
        stamps = pd.read_csv(io.BytesIO(raw), usecols=["timestamp"], dtype=str).timestamp.to_numpy(dtype=float)
        if (receipt["session_id"] != C3_V4_SESSION_ID or receipt["raw"] != name or receipt["sha256"] != _sha(raw)
                or receipt["label"] != label or sub["label"] != label or receipt["rows"] != n or sub["rows"] != n
                or len(stamps) != n or not np.isfinite(stamps).all() or not np.all(np.diff(stamps) > 0)
                or stamps[0] <= previous or stamps[-1] - stamps[0] != sub["device_span_s"]):
            raise ValueError(f"C3-v4 {label} receipt, count or clock mismatch")
        previous = stamps[-1]
        if i:
            for trial, ts in zip(l3["trials"][(i - 1) * 4:i * 4], stamps.reshape(4, 16), strict=True):
                if (trial["pass"] != i - 1 or trial["macro_seconds"] !=
                        dict(one_sided=ts[8] - ts[6], two_sided=ts[12] - ts[9])):
                    raise ValueError("C3-v4 trial spans disagree with raw timestamps")


def _bind_c3_v5_parent(guard, parent):
    """Load only the exact v4 evidence and three historical certificate preimages."""
    if parent != guard.global_path.parent / C3_V4_DIRECTORY:
        raise ValueError("C3-v5 requires the registered C3-v4 sibling")
    guard.archive_verification = _verify_c3_v5_history(guard)
    state = json.loads(_pinned_history_bytes(parent / BUDGET_FILE, C3_V4_STATE_SHA256))
    cal = json.loads(_pinned_history_bytes(parent / "pilot_calibration.json", C3_V4_CALIBRATION_SHA256))
    _verify_c3_v4_acquisition(parent, state, cal)
    certs = {}
    for label, (_, digest) in C3_V5_CERTIFICATES.items():
        path = getattr(guard, f"{label}_certificate_path")
        cert = json.loads(_pinned_history_bytes(path, digest))
        body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
        if (_sha(_canonical_json_bytes(body)) != cert["certificate_sha256"]
                or cert["certificate_sha256"] != cal[f"{label}_certificate_sha256"]
                or cert["certificate_version"] != cal[f"{label}_certificate_version"]
                or cert["protocol"] != PROTOCOL_ID or cert["mode"] != "live"
                or cert["chamber_id"] != state["light"] or cert["authorized_child_revision"] == C3_V5_REVISION):
            raise ValueError(f"C3-v4 parent disagrees with {label} certificate")
        certs[label] = cert
        for key in ("certificate_sha256", "certificate_version"):
            guard.lineage[f"{label}_{key}"] = cert[key]
    if (cal["L1"] != certs["l1"]["L1"] or certs["l1"]["ready_L1"] is not True
            or cal["L1"]["pol_1_center_deg"] != -1.9125 or cal["L1"]["nominal_signal"]["B255"] != 470.5
            or cal["L2"] != certs["l2"]["L2"] or cal["L2"]["qualified_reference"] is not None
            or any(certs[k]["l2_ready"] is not False or certs[k]["qualified_reference"] is not None
                   for k in ("l2", "transfer"))
            or certs["transfer"]["c3_v3_entry_check_passed"] is not False):
        raise ValueError("C3-v4 inherited L1 or unqualified L2 evidence mismatch")
    guard.parent_root = parent
    guard.parent_calibration = cal
    guard.certified_l1_bundle = certs["l1"]
    guard.certified_l2_bundle = certs["l2"]
    guard.certified_transfer_bundle = certs["transfer"]
    guard.lineage.update(
        parent_dir=str(parent), parent_commit=C3_V4_COMMIT, parent_manifest_sha256=C3_V4_MANIFEST_SHA256,
        parent_state_sha256=C3_V4_STATE_SHA256, parent_calibration_sha256=C3_V4_CALIBRATION_SHA256,
        parent_chamber_id=state["light"], parent_runner_sha256=C3_V4_RUNNER_SHA256,
        parent_session_ids=[*cal["parent_session_ids"], C3_V4_SESSION_ID],
        starting_wallet_credits=state["starting_wallet_credits"],
    )


def _c3_v5_operating_contract(parent_cal):
    inherited = parent_cal["operating_contract"]
    phi = _motor_angle(C3_V5_PROBE_ANGLE_DEG)
    if (inherited["version"] != C3_V4_CONTRACT_VERSION or inherited["quantized_probe_angle_deg"] != phi
            or inherited["paired_k_values"] != [1, 10, 12] or inherited["paired_k_execution_authorized"] is not False):
        raise ValueError("C3-v4 workload disagrees with the nominal C3-v5 schedule")
    return dict(
        version=C3_V5_CONTRACT_VERSION, workload_version=C3_V5_WORKLOAD_VERSION,
        inherited_c3_v4_contract_version=C3_V4_CONTRACT_VERSION,
        frames_per_observation=1, discard_frames_per_change=0, settling_wait_ms=0,
        public_observable="vis_3", reference_strategy="nominal_vis_3", reference_qualification_status="unqualified",
        nominal_vis_settings=list(NOMINAL), fixed_ir_settings=[2, 3], fault_injection=False,
        probe_angle_deg=C3_V5_PROBE_ANGLE_DEG, requested_probe_angle_deg=C3_V5_PROBE_ANGLE_DEG,
        quantized_probe_angle_deg=phi, paired_k_values=[1, 10, 12], paired_k_execution_authorized=False,
        total_planned_frames=97, submission_frames=[17, 17, 17, 46],
        recipe_promotion_contract=dict(copy.deepcopy(inherited["recipe_promotion_contract"]),
                                       authorized_blocks=["L4A"], authorized_illumination=list(DC_CANDIDATES)),
    )


def _c3_v5_materialized_state(guard, previous):
    if previous or guard.committed or guard.wallet_delta or {"calibration", "interrupted_calibration"} & guard.state.keys():
        raise BudgetStop("C3-v5 does not permit reservation reuse or resume")
    parent = guard.parent_calibration
    if (parent["status"] != "complete" or parent["l2_ready"] is not False
            or parent["L2"]["qualified_reference"] is not None or parent["c3_v3_entry_check_passed"] is not False
            or _sha(_encode(parent, 2).encode()) != C3_V4_CALIBRATION_SHA256):
        raise ValueError("Contradictory C3-v4 parent qualification")
    provenance = dict(
        copy.deepcopy(parent["provenance_inherited"]),
        c3_v4_parent_revision=C3_V4_REVISION, c3_v4_parent_dir=str(guard.parent_root),
        c3_v4_parent_session_id=C3_V4_SESSION_ID, c3_v4_parent_manifest_sha256=C3_V4_MANIFEST_SHA256,
        c3_v4_parent_state_sha256=C3_V4_STATE_SHA256, c3_v4_parent_calibration_sha256=C3_V4_CALIBRATION_SHA256,
        c3_v4_session_boot_s=parent["session_boot_s"], c3_v4_pre_opening_s=parent["L3"]["timing_provenance"]["pre_opening_s"],
        c3_v4_calibration_status=parent["calibration_status"], archive_verification=guard.archive_verification,
    )
    digests = {
        GLOBAL_BUDGET_FILE: C3_V5_REGISTRY_SHA256,
        **{f"{C3_V4_DIRECTORY}/{k}": v for k, v in C3_V4_FILE_SHA256.items()},
        **{f"certificates/{k}": v for k, v in C3_V5_CERTIFICATES.values()},
    }
    scope = dict(
        l4_scope="L4A_nominal_routine_and_1s_carryover", paired_k_execution_authorized=False,
        paired_timing_acquired=False, l4_full_complete=False, qualified_for_p1=False,
        l3_b255_calibration_status="qualified", calibration_status="engineering_only",
        l1_entry_ready=True, l1_certified=True, l2_evidence_certified=True, l2_transfer_certified=True,
        l2_ready=False, c3_v3_entry_check_passed=False, l4a_status="incomplete",
        reset_design="pending_review", untested_washouts_s=[3, 6],
    )
    guard.state.update(scope, recipe_promotion_version=RECIPE_AMENDMENT_VERSION,
                       operating_contract_version=C3_V5_CONTRACT_VERSION)
    evidence = {key: copy.deepcopy(parent[key]) for key in (
        "L1", "L2", "L3", "l1_entry_qualification", "l1_certificate_summary",
        "l2_certificate_summary", "transfer_certificate_summary",
    )}
    return dict(
        **scope, **evidence, calibration_revision=C3_V5_REVISION, recipes=list(DC_CANDIDATES),
        provenance_inherited=provenance, operating_contract=_c3_v5_operating_contract(parent),
        automatic_retries=0, l0_ready=False,
        L4A=dict(carryover_channel="nominal_vis_3", washout_s=None, s_0=None, gamma_star=None,
                 reset_design="pending_review", untested_washouts_s=[3, 6], input_digests=digests),
    )


def _operating_contract(m, discard, wait_ms, probe, paired):
    if type(m) is not int or m not in (1, 4, 6, 9):
        raise ValueError("frames_per_observation must be 1, 4, 6 or 9")
    if any(type(value) is not int or value < 0 for value in (discard, wait_ms)):
        raise ValueError("Discarded frames and settling wait must be nonnegative integers")
    if type(probe) not in (float, int) or not 0 < probe <= 90:
        raise ValueError("probe_angle_deg must be in (0, 90]")
    if (not isinstance(paired, (list, tuple)) or not paired
            or any(type(k) is not int or k not in (1, 2, 4, 6, 8, 10, 12) for k in paired)
            or len(set(paired)) != len(paired)):
        raise ValueError("paired_k_values requires distinct supported batch sizes")
    return dict(version="optical-v1", dc_screen_discard_frames=2, discard_frames_per_change=discard,
                frames_per_observation=m, settling_wait_ms=wait_ms,
                aggregation="mean of consecutive frames after each write group, including shams",
                dark_correction="subtract detector-specific L1 dark means for transmission ratios",
                reference_strategy="ir_3_branch_aware" if probe != 45 or max(paired) >= 10 else "ir_3_fixed",
                probe_angle_deg=float(probe), paired_k_values=list(paired),
                recipe_promotion_contract=dict(version=RECIPE_VERSION, max_settled_cv=.015,
                                               max_replicate_delta=.03, candidate=None, live_authorized=False))


def _finalize_dc(result, frames, promotable):
    """Keep acquisition evidence independent of fallible post-session diagnostics."""
    acquisition = result["L0_DC"]
    result["l0_ready"] = False
    try:
        dc = {**acquisition, **analyze_dc(frames, OPTICAL_CHANNELS)}
        dc["screen_qualified"] = (promotable and dc["acquisition_status"] == "complete"
                                  and not dc["headroom_clipped"] and dc["replicates_agree"]
                                  and dc["usable_signal"])
        # Check strict JSON and render before committing any derived values to custody.
        _encode(dc)
        report = _report(dict(result, L0_DC=dc))
    except (Exception, KeyboardInterrupt) as exc:
        # Do not include provider data from exception messages or retry failed analysis.
        failure = f"DC analysis or report failed ({type(exc).__name__})"
        reason = " ".join(filter(None, (acquisition.get("reason"), failure)))
        acquisition.update(reason=reason, screen_qualified=False, usable_signal=False,
                           replicates_agree=False, cells=[],
                           validated_frames={label: len(data) for label, data in frames.items()})
        result["status"] = "interrupted"
        result.setdefault("interruption", type(exc).__name__)
        report = (f"# Track B {result['calibration_revision']} calibration\n\n"
                  f"{result['amendment_reason']}\n\n"
                  f"{_budget_report(result)}\n\n"
                  f"Acquisition **{acquisition['acquisition_status']}**. {reason}\n\n"
                  "Screen qualified = False. L0 ready = False. All downstream blocks remain on hold.\n")
        return report, False
    result["L0_DC"] = dc
    result["operating_contract"]["recipe_promotion_contract"]["candidate"] = promote_dc_recipes(result)
    return report, promotable


def _dc_provenance(guard, live, light):
    source = guard.parent_calibration
    l0 = source.get("L0", {})
    if live and (source.get("calibration_revision") != CALIBRATION_REVISION
                 or "global_budget_file" not in source or guard.lineage["parent_chamber_id"] != light):
        raise ValueError(f"Live {guard.calibration_revision} requires the registered L0-v2.1 parent "
                         "on the same chamber")
    if source.get("calibration_revision") != CALIBRATION_REVISION:
        return {}
    fields = ("clock_valid", "cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg")
    if l0.get("clock_valid") is not True or not all(k in l0 for k in fields):
        raise ValueError(f"{guard.calibration_revision} requires verified parent clock and motor calibration")
    return dict(calibration_revision=source["calibration_revision"], qualified=l0["qualified"],
                parent_manifest_sha256=guard.lineage["parent_manifest_sha256"],
                parent_state_sha256=guard.lineage["parent_state_sha256"],
                **{k: l0[k] for k in fields})


def _reconcile_l4a(result, before, after, prior, transactions):
    """Bind one session's debit to its fresh provider rows. Never retain account notes."""
    debit = before - after
    audit = dict(wallet_before=before, wallet_after=after, debit=debit, matched=False,
                 preflight_count=len(prior), transaction_count=len(transactions))
    result["L4A"]["billing"] = audit
    if (type(before) is not int or type(after) is not int or before != C3_V5_EXPECTED_WALLET_BEFORE
            or not 0 <= debit <= C3_V5_CAP or after < C3_V5_MIN_WALLET_AFTER
            or 462 + debit > C3_V5_NET_CEILING):
        return False
    fresh = [row for row in transactions if row not in prior]
    ids = [row["transaction_id"] for row in fresh if "transaction_id" in row]
    if (any(type(value) not in (str, int) or not str(value).strip() for value in ids)
            or len(set(ids)) != len(ids) or any(row.get("transaction_id") in ids for row in prior)):
        return False
    attempts = result.get("blocks", {}).get("L4A", {}).get("attempts", [])
    if not result["reserved_credits"] or (len(attempts) == 1 and attempts[0].get("opening_refused") is True):
        audit["matched"] = not fresh and debit == 0
        return audit["matched"]
    attempt, = attempts
    session = attempt.get("session_id") or result.get("provider_reset_evidence", {}).get("session_id")
    if (not session or any(row.get("session_id") == session for row in prior)
            or len(transactions) < len(prior)
            or any(row.get("session_id") != session or type(row.get("amount")) is not int for row in fresh)):
        return False
    charge = [r for r in fresh if r.get("kind") == "charge"]
    credit = [r for r in fresh if r.get("kind") in ("refund", "reconciliation")]
    refund = C3_V5_CAP - debit
    if (len(charge) != 1 or charge[0]["amount"] != -C3_V5_CAP
            or charge[0].get("balance_after", C3_V5_MIN_WALLET_AFTER) != C3_V5_MIN_WALLET_AFTER
            or len(fresh) != 1 + len(credit) or len(credit) > 1
            or sum(row["amount"] for row in credit) != refund
            or any(row.get("balance_after", after) != after for row in credit)):
        return False
    audit.update(matched=True, session_id=session, charge=C3_V5_CAP, refund=refund,
                 transactions=[dict(kind=r["kind"], amount=r["amount"]) for r in fresh])
    return True


def _l4a_complete(result):
    out = result.get("L4A", {})
    return (result.get("calibration_revision") == C3_V5_REVISION and result.get("selected") == ["L4A"]
            and _prereq_ready(result, "L4A") and result.get("wallet_reconciled") is True
            and result.get("acquisition_status") == result.get("status") == "complete"
            and result.get("l4a_status") == "passed" and out.get("washout_s") == 1
            and out.get("validation_status") == "complete" and out.get("screen_passed") is True
            and out.get("billing", {}).get("matched") is True and out.get("history_verified") is True
            and out.get("s_0") is not None and out.get("gamma_star") is not None)


def _l4a_wire_instructions(instructions):
    return [f"SET,{cmd[1]},{float(cmd[2])}" if cmd[0] == "set"
            else f"MSR,{cmd[1]},0" if cmd[0] == "measure" else f"WAIT,{cmd[1]}"
            for cmd in instructions]


def _verify_l4a_receipts(result, custody, *, finished=False):
    """Replay the single attempt in order, including a possible final unanswered dispatch."""
    for name, digest in custody.files.items():
        _pinned_history_bytes(custody.root / name, digest)
    events = iter(custody.events.read_bytes().splitlines())
    last = -math.inf

    def take(kind, *, extra=(), **fields):
        nonlocal last
        line = next(events, b"null")
        row = json.loads(line)
        if not isinstance(row, dict) or _encode(row).encode() != line + b"\n" or row.pop("event") != kind:
            raise ValueError(f"Missing or out-of-order L4A {kind} event")
        stamp = row.pop("monotonic")
        if not math.isfinite(stamp) or stamp < last or datetime.fromisoformat(row.pop("utc")).tzinfo is None:
            raise ValueError("Invalid L4A event clock")
        last = stamp
        if (_canonical_json_bytes({k: row.pop(k) for k in fields}) != _canonical_json_bytes(fields)
                or extra is not None and set(row) != set(extra)):
            raise ValueError(f"L4A {kind} event disagrees with the attempt")
        return row

    out = result["L4A"]
    reserved = result["reserved_credits"]
    plan = take("plan", extra=None)
    if (_sha(_encode(plan).encode()) != out["plan_event_sha256"]
            or plan["operating_contract"] != result["operating_contract"]):
        raise ValueError("L4A plan event disagrees with the admitted configuration")
    record = result["blocks"].get("L4A")
    billing = out.get("billing", {})
    reason = out.get("acquisition_interruption") if out.get("wallet_unavailable") else result.get("interruption")
    if record:
        attempt, = record["attempts"]
        if (attempt["status"] != record["status"] or attempt["reserved"] != record["reserved"]
                or reserved != attempt["reserved"] or reserved != result["cumulative_reserved_credits"]
                or result["global_gross_reserved"] != 870 + reserved or reserved not in (0, C3_V5_CAP)):
            raise ValueError("L4A attempt disagrees with the reservation")
        before = take("preflight", extra=("recent_transactions",), credits=C3_V5_EXPECTED_WALLET_BEFORE)
        if billing and before["recent_transactions"] != billing["preflight_count"]:
            raise ValueError("L4A preflight transaction count disagrees with billing")
        take("attempt", block="L4A", action="optical_l4a", chamber_id="lt-aeon-dlpv", status="interrupted")
        if "inspection_error" in attempt:
            admissions = out["admission"]
            if (reserved or not reason or attempt["inspection_error"] != reason or len(admissions) != 1
                    or admissions[0]["stage"] != "preflight" or not admissions[0]["admitted"]):
                raise ValueError("L4A failed inspection disagrees with the attempted opening")
            take("inspection_failed", block="L4A", chamber_id=attempt["chamber_id"], config="standard", reason=reason)
        elif reserved:
            config = dict(block="L4A", chamber_id="lt-aeon-dlpv", config="standard",
                          config_version="1.1", model=MODELS["standard"])
            inspected = take("inspection", extra=("codebase_version",), **config,
                             mode="interactive", chamber_state="ready", idle=True)
            take("opening", **config, **inspected, mode="interactive", chamber_state="ready", idle=True,
                 duration=C3_V5_CAP)
        elif any(a["stage"] == "preflight" and a["admitted"] for a in out.get("admission", [])):
            take("inspection", extra=None, block="L4A", chamber_id=attempt["chamber_id"])
        session = attempt.get("session_id")
        if session:
            if (not reserved or session in result["parent_session_ids"]
                    or result["session_boot_s"] != attempt["session_boot_s"]):
                raise ValueError("Unexpected L4A session")
            take("session", extra=("codebase_version",), **config, session_id=session,
                 session_boot_s=attempt["session_boot_s"])
        _verify_l4a_batches(result, custody, attempt, take)
        # The wallet delta is added to the attempt only after the chamber is closed.
        closure = {k: v for k, v in attempt.items() if k != "wallet_delta"}
        take("closed", block="L4A", **closure)
        if "wallet_delta" in attempt:
            take("wallet", block="L4A", delta=attempt["wallet_delta"])
    elif reserved or custody.count:
        raise ValueError("Missing L4A attempt")

    if reason and reason != "WalletReconciliationFailed":
        take("interrupted", reason=reason)
    if out.get("wallet_unavailable"):
        take("wallet_unavailable")
        if result["wallet_reconciled"]:
            raise ValueError("Missing L4A wallet reconciliation")
    elif billing or record:
        delta = result["wallet_delta"]
        matched = result["wallet_reconciled"]
        take("reconciled", delta=delta, matched=matched, recent_transactions=billing["transaction_count"])
        if record and (billing["debit"] != delta or billing["wallet_before"] != C3_V5_EXPECTED_WALLET_BEFORE
                       or billing["wallet_after"] != billing["wallet_before"] - delta
                       or "wallet_delta" in attempt and attempt["wallet_delta"] != delta):
            raise ValueError("L4A billing events disagree with the wallet")
        if record and matched and (not billing["matched"] or attempt["wallet_delta"] != delta
                                   or result["cumulative_wallet_delta"] != delta
                                   or result["global_net_spent"] != 462 + delta
                                   or session and billing["session_id"] != session):
            raise ValueError("L4A wallet reconciliation disagrees with the ledger or session")
    if finished:
        take("finished", status=result["status"], reserved=reserved)
    if next(events, None) is not None:
        raise ValueError("Unexpected extra L4A events")


def _verify_l4a_batches(result, custody, attempt, take):
    """Require an ordered, digest-bound prefix even when acquisition stopped early."""
    out = result["L4A"]
    timeline = out.get("admission", [])
    admissions = [(j, a) for j, a in enumerate(timeline) if a["stage"] == "dispatch" and a["admitted"]]
    rows, checks, submissions = out.get("received_rows", []), out.get("batch_checks", []), attempt["submissions"]
    if (not len(submissions) <= len(checks) <= len(rows) == custody.count <= len(admissions) <= 4
            or len(admissions) > len(submissions) + 1 or admissions and not attempt.get("session_id")
            or attempt["status"] == "complete" and len(submissions) != 4):
        raise ValueError("Inconsistent L4A dispatch, receipt or validation counts")
    plans = _build_l4a_plans(result["operating_contract"])
    for i, (j, admission) in enumerate(admissions):
        label, instructions = plans[i]
        context = dict(block="L4A", label=label, session_id=attempt["session_id"])
        price = admission["estimates_s"][label]
        intent = take("dispatch", extra=("remaining_s",), **context,
                      instructions=_l4a_wire_instructions(instructions), retries=0, quote=None, estimate_s=price)
        remaining = intent["remaining_s"]
        after = timeline[j + 1] if j + 1 < len(timeline) else None
        if (type(remaining) not in (int, float) or not math.isfinite(remaining)
                or admission["next_request"] != i or remaining > admission["remaining_s"]
                or after is not None and (after["stage"] != "after_logging" or after["next_request"] != i
                                          or remaining < after["remaining_s"])
                or i < len(rows) and (remaining < 0 or after is None or not after["admitted"])):
            raise ValueError("Invalid L4A dispatch clock")
        if i >= len(rows):
            break
        name = f"{i+1:04d}_L4A.csv"
        receipt = take("received", extra=("elapsed_s", "metadata"), **context,
                       rows=rows[i], raw=name, sha256=custody.files[name])
        expected = dict(chamber_id=attempt["chamber_id"], chamber_config="standard", config_version="1.1",
                        session_id=attempt["session_id"], model=MODELS["standard"])
        metadata = receipt["metadata"]
        if not isinstance(metadata, dict) or any(expected[k] != v for k, v in metadata.items()):
            raise ValueError("L4A receipt metadata disagrees with the session")
        if i < len(checks):
            check = checks[i]
            if (check["label"] != label or check["command"]["operations_sha256"] != _L4A_STREAMS[i][1]
                    or check["readback"]["rows"] != rows[i]):
                raise ValueError("L4A receipt disagrees with the command or readback")
        if i < len(submissions):
            sub = submissions[i]
            if (sub["label"] != label or sub["rows"] != rows[i] or sub["wall_s"] != receipt["elapsed_s"]
                    or sub["estimate_s"] != price or checks[i]["readback"]["passed"] is not True
                    or checks[i]["command"]["rows"] != rows[i]):
                raise ValueError("L4A receipt disagrees with the validated submission")


def _finalize_l4a(result, guard, custody):
    """Resolve the screen only after release, wallet checks and full raw custody."""
    out = result["L4A"]
    out["input_digests"].update({name: sha for name, sha in custody.files.items() if name.endswith(".csv")})
    attempts = result["blocks"].get("L4A", {}).get("attempts", [])
    submissions = attempts[0].get("submissions", []) if attempts else []
    out.update(validated_requests=len(submissions), validated_frames=sum(s["rows"] for s in submissions),
               command_travel_deg=sum(s["travel_deg"] for s in submissions),
               operations=sum(s["operations"] for s in submissions), history_verified=False)
    try:
        _verify_c3_v5_history(guard, after_reservation=bool(guard.committed))
        _verify_l4a_receipts(result, custody)
        out["history_verified"] = True
    except (OSError, ValueError, KeyError, TypeError):
        result.update(status="interrupted", interruption="HistoryVerificationFailed")
    valid = (result["status"] == result["acquisition_status"] == out["validation_status"] == "complete"
             and out["validated_requests"] == 4 and out["validated_frames"] == 97 and out["operations"] == 486
             and result["wallet_reconciled"] is True and _prereq_ready(result, "L4A")
             and result["reserved_credits"] == C3_V5_CAP and result["global_gross_reserved"] == C3_V5_GROSS_CEILING
             and result["global_net_spent"] == 462 + result["wallet_delta"]
             and out.get("s_0") is not None and out.get("gamma_star") is not None)
    out["washout_s"] = None
    if valid and out.get("screen_passed") is True:
        result["l4a_status"] = "passed"
        out["washout_s"] = 1
    else:
        if result["status"] != "interrupted":
            result["status"] = "partial"
        if out.get("wallet_unavailable") or out.get("release_wallet_unavailable"):
            result["l4a_status"] = "interrupted_unreconciled"
        else:
            result["l4a_status"] = "washout_unresolved" if valid else "incomplete"
    out["engineering_data_eligible"] = bool(result["wallet_reconciled"] and out["history_verified"]
                                           and out.get("s_0") is not None)
    _finalize_l4a_preview(result, custody.root)


def _l4a_mirror_destination():
    return C3_V5_ARCHIVE_DIR.with_name(C3_V5_ARCHIVE_DIR.name + "_c3_v5")


def _l4a_checkpoint(guard, custody, result):
    state = dict(guard.state, status=result["status"], acquisition_status=result["acquisition_status"],
                 l4a_status=result["l4a_status"], washout_s=result["L4A"]["washout_s"])
    name = "pilot_calibration.json"
    if _l4a_complete(result):
        state.update(calibration=name, calibration_sha256=custody.files[name])
    else:
        state.update(interrupted_calibration=name,
                     interrupted_manifest_sha256=custody.files["pilot_custody_manifest.json"])
    return state


_L4A_PROMOTION_FILES = ("pilot_calibration.json", BUDGET_FILE)


def _l4a_archive_ledger(guard, digests):
    registry = copy.deepcopy(guard.registry)
    registry["generations"][str(guard.path.parent)]["state_sha256"] = digests[BUDGET_FILE]
    return _encode(registry, 2).encode()


def _verify_l4a_files(root, digests):
    if root.is_symlink() or set(p.name for p in root.iterdir()) != set(digests):
        raise ValueError("Unexpected L4A custody contents")
    for name, digest in digests.items():
        _pinned_history_bytes(root / name, digest)


def _verify_l4a_archive(archive, child_name, digests, ledger, *, pending):
    if archive.is_symlink() or set(p.name for p in archive.iterdir()) != {GLOBAL_BUDGET_FILE, child_name}:
        raise ValueError("Unexpected L4A archive contents")
    _pinned_history_bytes(archive / GLOBAL_BUDGET_FILE, _sha(ledger))
    files = digests.copy()
    if pending:
        for name in _L4A_PROMOTION_FILES:
            files[f".{name}.pending"] = files.pop(name)
    _verify_l4a_files(archive / child_name, files)


def _mirror_l4a(guard, custody):
    """Publish all bytes for readback, withholding the calibration and checkpoint names."""
    destination = _l4a_mirror_destination()
    ledger = _l4a_archive_ledger(guard, custody.files)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".l4a-") as staging:
        archive = Path(staging) / "archive"
        child = archive / guard.path.parent.name
        with _budget_lock(archive) as archive_fd:
            shutil.copytree(custody.root, child, symlinks=True)
            for name in _L4A_PROMOTION_FILES:
                (child / name).rename(child / f".{name}.pending")
            _write_budget(archive / GLOBAL_BUDGET_FILE, archive_fd, ledger)
        _verify_l4a_archive(archive, child.name, custody.files, ledger, pending=True)
        _check_l4a_checkpoints(guard._l4a_checkpoints)
        if os.path.lexists(destination):
            raise FileExistsError("C3-v5 archive already exists")
        custody.mirror_identity = archive.stat()
        archive.rename(destination)


def _quarantine_l4a_archive(result, candidate):
    """Retain even a damaged copy, moving only the directory published by this attempt."""
    archive = _l4a_mirror_destination()
    identity = getattr(candidate, "mirror_identity", None)
    if identity is not None and archive.exists() and os.path.samestat(identity, archive.lstat()):
        failed = tempfile.mkdtemp(dir=archive.parent, prefix=".l4a-failed-")
        archive.rename(failed)
        result["archive_quarantine_dir"] = failed


def _withdraw_l4a_link(path, digest):
    if not os.path.lexists(path):
        return
    if not path.is_symlink() and path.is_file() and _sha(path.read_bytes()) == digest:
        path.unlink()
    else:
        # Keep changed evidence separate from the failure report that replaces it.
        path.rename(path.with_suffix(path.suffix + ".conflict"))


def _restore_l4a_events(original, events, finished_digest):
    # A contradictory event must survive even if it arrived during the final write.
    if not events.is_symlink() and events.is_file() and _sha(events.read_bytes()) == finished_digest:
        original.replace(events)


def _stage_l4a(result, guard, custody, staging):
    """Seal privately and bind the original event prefix before local publication."""
    candidate = Custody(staging / "child")
    candidate.count = custody.count
    candidate.files = custody.files.copy()
    shutil.copyfile(custody.events, candidate.events)
    prefix = _sha(candidate.events.read_bytes())
    for name in custody.files:
        shutil.copy(custody.root / name, candidate.root / name)
    candidate.log("finished", status=result["status"], reserved=guard.committed)
    candidate.seal(result, _report(result))
    _verify_l4a_receipts(result, candidate, finished=True)
    _verify_c3_v5_history(guard, after_reservation=True)
    _pinned_history_bytes(custody.events, prefix)
    for name, digest in custody.files.items():
        _pinned_history_bytes(custody.root / name, digest)
    state = _l4a_checkpoint(guard, candidate, result)
    candidate.save(BUDGET_FILE, _encode(state, 2))
    return candidate, state, prefix


def _publish_l4a(result, guard, custody, staging):
    candidate, state, prefix = _stage_l4a(result, guard, custody, staging)
    digests = candidate.files.copy()
    ledger = _l4a_archive_ledger(guard, digests)
    archive = _l4a_mirror_destination()
    live = result["mode"] == "live"
    with ExitStack() as rollback:
        def install(name):
            target = custody.root / name
            os.link(candidate.root / name, target)
            rollback.callback(_withdraw_l4a_link, target, digests[name])

        install("pilot_report.md")
        install("pilot_custody_manifest.json")
        if live:
            rollback.callback(_quarantine_l4a_archive, result, candidate)
            _mirror_l4a(guard, candidate)
            _verify_l4a_archive(archive, custody.root.name, digests, ledger, pending=True)
        # Re-read both sources after copying. The primary still has its original event prefix.
        _verify_l4a_files(candidate.root, digests)
        _check_l4a_checkpoints(guard._l4a_checkpoints)
        for name in (*custody.files, "pilot_report.md", "pilot_custody_manifest.json"):
            _pinned_history_bytes(custody.root / name, digests[name])
        original = staging / "original.jsonl"
        os.link(custody.events, original)
        _pinned_history_bytes(custody.events, prefix)
        candidate.events.replace(custody.events)
        rollback.callback(_restore_l4a_events, original, custody.events, digests[custody.events.name])
        install("pilot_calibration.json")
        rollback.callback(setattr, guard, "state", guard.state)
        guard.state = state
        guard.persist()
        _verify_l4a_files(custody.root, digests)
        _pinned_history_bytes(guard.global_path, _sha(ledger))
        if live:
            child = archive / custody.root.name
            _verify_l4a_archive(archive, child.name, digests, ledger, pending=True)
            for name in _L4A_PROMOTION_FILES:
                (child / f".{name}.pending").rename(child / name)
            _verify_l4a_archive(archive, child.name, digests, ledger, pending=False)
        rollback.pop_all()
        digests.pop(BUDGET_FILE)
        custody.files = digests


def _seal_l4a(result, guard, custody):
    """Keep the single-use debit even when closure, custody or publication fails."""
    guard.state.update(status="pending_archive", l4a_status="pending_archive", washout_s=None,
                       acquisition_status=result["acquisition_status"])
    try:
        guard.persist()
    except _CheckpointChanged:
        result.update(status="interrupted", interruption="CheckpointChanged")
    _finalize_l4a(result, guard, custody)
    out = result["L4A"]
    if guard.committed and out["history_verified"]:
        try:
            with tempfile.TemporaryDirectory(dir=custody.root.parent, prefix=".l4a-") as staging:
                _publish_l4a(result, guard, custody, Path(staging))
            return
        except (Exception, KeyboardInterrupt) as exc:
            result.update(archive_status="failed", archive_error=type(exc).__name__)
            if result["status"] != "interrupted":
                result["status"] = "partial"
            if result["l4a_status"] != "interrupted_unreconciled":
                result["l4a_status"] = "archive_failed"
            out.update(washout_s=None, history_verified=False, engineering_data_eligible=False)
            if out.get("lambda_preview"):
                out["lambda_preview"]["washout_unresolved"] = True
            # Receipts retain the acquisition digests. Seal the bytes actually left on disk.
            for name, expected in custody.files.items():
                path = custody.root / name
                if not path.is_symlink() and path.is_file():
                    observed = _sha(path.read_bytes())
                    if observed != expected:
                        out.setdefault("publication_conflicts", {})[name] = dict(expected=expected, observed=observed)
                        custody.files[name] = observed
    custody.log("finished", status=result["status"], reserved=guard.committed)
    custody.seal(result, _report(result))
    guard.state = _l4a_checkpoint(guard, custody, result)
    try:
        guard.persist()
    except _CheckpointChanged:
        # Preserve both on-disk files for inspection. Never reconstruct a damaged ledger.
        pass


def run_pilot(out_dir, *, mode="dry-run", light_chamber_id=None, wind_chamber_id=None,
              credentials_file=None, blocks=None, max_credits=1000, queue=False,
              confirm_live=False, seed=20261218, adapter=None, budget_ceiling_usd=None,
              parent_dir: Path | None = None, global_budget_file: Path | None = None,
              calibration_revision=CALIBRATION_REVISION, frames_per_observation: int = 1,
              full_detector_grid: bool = False, recipes=None, provider_recovery_note: str | None = None,
              discard_frames: int = 0, settling_wait_ms: int = 0, probe_angle_deg: float = 45.,
              paired_k_values: tuple[int, ...] = (1, 4), reference_mode: str = "auto",
              l1_certificate: Path | str | None = None,
              l2_certificate: Path | str | None = None,
              transfer_certificate: Path | str | None = None):
    """Run one capped pilot. A live account is accessed only after explicit opt-in."""
    guard = CreditGuard(max_credits, calibration_revision=calibration_revision,
                        provider_recovery_note=provider_recovery_note,
                        l1_certificate=l1_certificate,
                        l2_certificate=l2_certificate,
                        transfer_certificate=transfer_certificate)
    contract = _operating_contract(frames_per_observation, discard_frames, settling_wait_ms,
                                   probe_angle_deg, paired_k_values)
    if reference_mode not in ("auto", "vis_fallback"):
        raise ValueError("reference_mode must be auto or vis_fallback")
    if guard.c3_rev:
        if (queue or wind_chamber_id is not None or full_detector_grid
                or list(blocks or ()) != ["L1"]):
            raise ValueError(
                f"{calibration_revision} requires --blocks L1 only, without --queue, "
                "--wind-chamber-id or --full-detector-grid"
            )
        if not isinstance(recipes, (list, tuple)) or tuple(recipes) != DC_CANDIDATES:
            raise ValueError(f"{calibration_revision} requires exact ordered recipes ('G255', 'B255', 'C255')")
        if frames_per_observation != 1 or discard_frames != 0 or settling_wait_ms != 0:
            raise ValueError(
                f"{calibration_revision} requires uniform frames_per_observation=1, "
                "discard_frames=0 and settling_wait_ms=0"
            )
        recipes = list(DC_CANDIDATES)
    elif guard.c3_l2_rev:
        if (queue or wind_chamber_id is not None or full_detector_grid
                or list(blocks or ()) != ["L2"]):
            raise ValueError(
                f"{calibration_revision} requires --blocks L2 only, without --queue, "
                "--wind-chamber-id or --full-detector-grid"
            )
        if not isinstance(recipes, (list, tuple)) or tuple(recipes) != DC_CANDIDATES:
            raise ValueError(f"{calibration_revision} requires exact ordered recipes ('G255', 'B255', 'C255')")
        if frames_per_observation != 1 or discard_frames != 0 or settling_wait_ms != 0:
            raise ValueError(
                f"{calibration_revision} requires uniform frames_per_observation=1, "
                "discard_frames=0 and settling_wait_ms=0"
            )
        if float(probe_angle_deg) != C3_L2_PROBE_ANGLE_DEG:
            raise ValueError(f"{calibration_revision} requires --probe-angle-deg {C3_L2_PROBE_ANGLE_DEG:g}")
        if reference_mode != "auto":
            raise ValueError(f"{calibration_revision} requires --reference-mode auto (ir_3_branch_aware only)")
        recipes = list(DC_CANDIDATES)
    elif guard.c3_l3_rev:
        if (queue or wind_chamber_id is not None or full_detector_grid
                or list(blocks or ()) != ["L3"]):
            raise ValueError(
                f"{calibration_revision} requires --blocks L3 only, without --queue, "
                "--wind-chamber-id or --full-detector-grid"
            )
        if not isinstance(recipes, (list, tuple)) or tuple(recipes) != DC_CANDIDATES:
            raise ValueError(f"{calibration_revision} requires exact ordered recipes ('G255', 'B255', 'C255')")
        if frames_per_observation != 1 or discard_frames != 0 or settling_wait_ms != 0:
            raise ValueError(
                f"{calibration_revision} requires uniform frames_per_observation=1, "
                "discard_frames=0 and settling_wait_ms=0"
            )
        if float(probe_angle_deg) != C3_L3_PROBE_ANGLE_DEG:
            raise ValueError(f"{calibration_revision} requires --probe-angle-deg {C3_L3_PROBE_ANGLE_DEG:g}")
        if reference_mode != "auto":
            raise ValueError(f"{calibration_revision} requires --reference-mode auto (frozen ir_3_branch_aware only)")
        recipes = list(DC_CANDIDATES)
    elif guard.c3_v4_rev:
        if (queue or wind_chamber_id is not None or full_detector_grid
                or list(blocks or ()) != ["L3"]):
            raise ValueError(
                f"{calibration_revision} requires --blocks L3 only, without --queue, "
                "--wind-chamber-id or --full-detector-grid"
            )
        if not isinstance(recipes, (list, tuple)) or tuple(recipes) != DC_CANDIDATES:
            raise ValueError(f"{calibration_revision} requires exact ordered recipes ('G255', 'B255', 'C255')")
        if frames_per_observation != 1 or discard_frames != 0 or settling_wait_ms != 0:
            raise ValueError(
                f"{calibration_revision} requires uniform frames_per_observation=1, "
                "discard_frames=0 and settling_wait_ms=0"
            )
        if float(probe_angle_deg) != C3_V4_PROBE_ANGLE_DEG:
            raise ValueError(f"{calibration_revision} requires --probe-angle-deg {C3_V4_PROBE_ANGLE_DEG:g}")
        if reference_mode != "auto":
            raise ValueError(
                f"{calibration_revision} requires --reference-mode auto (B255-only ir_3_branch_aware only)"
            )
        recipes = list(DC_CANDIDATES)
    elif guard.c3_v5_rev:
        if (list(blocks or ()) != ["L4A"] or queue or wind_chamber_id is not None or full_detector_grid
                or light_chamber_id != "lt-aeon-dlpv" or max_credits != C3_V5_CAP
                or not parent_dir or not global_budget_file or Path(out_dir).is_symlink()):
            raise ValueError("C3-v5 requires a fresh interactive 130-credit L4A generation on lt-aeon-dlpv")
        if (not isinstance(recipes, (list, tuple)) or tuple(recipes) != DC_CANDIDATES
                or frames_per_observation != 1 or discard_frames or settling_wait_ms
                or probe_angle_deg != C3_V5_PROBE_ANGLE_DEG or tuple(paired_k_values) != (1, 10, 12)
                or reference_mode != "auto" or seed != 20261218):
            raise ValueError("C3-v5 requires the frozen nominal L4A settings and seed")
        recipes = list(recipes)
    elif recipes is not None:
        # Current live L0 qualifies only the same-spectrum intensity grid.
        if (mode != "dry-run" or guard.dc or not isinstance(recipes, (list, tuple))
                or len(recipes) != 3 or not all(isinstance(key, str) for key in recipes)
                or len({_recipe_rgb(key) for key in recipes} - {(0, 0, 0)}) != 3):
            raise ValueError("Expected three distinct illuminated recipe IDs for an offline optical pilot")
        recipes = list(recipes)
    if guard.dc and (queue or wind_chamber_id is not None or list(blocks or ()) != ["L0"]):
        raise ValueError(f"{calibration_revision} requires --blocks L0 only, without --queue or --wind-chamber-id")
    if mode not in ("live", "dry-run") or type(seed) is not int or seed < 0:
        raise ValueError("Invalid mode or seed")
    if budget_ceiling_usd is not None and (
            not math.isfinite(budget_ceiling_usd) or budget_ceiling_usd < 0):
        raise ValueError("Invalid Option B planning ceiling")
    live = mode == "live"
    if live and (confirm_live is not True or not light_chamber_id or adapter is not None):
        raise ValueError("Live execution requires confirmation and a light chamber ID")
    if live and (guard.c3_rev or guard.c3_l2_rev or guard.c3_l3_rev or guard.c3_v4_rev) and light_chamber_id != "lt-aeon-dlpv":
        raise ValueError(f"Live {calibration_revision} requires light_chamber_id='lt-aeon-dlpv'")
    if not live and adapter is not None and not isinstance(adapter, MockChamberAdapter):
        raise ValueError("Dry-run requires an offline mock adapter")
    light = light_chamber_id or "mock-light-mk2"
    wind = (
        wind_chamber_id
        if (live or guard.dc or guard.c3_rev or guard.c3_l2_rev or guard.c3_l3_rev or guard.c3_v4_rev or guard.c3_v5_rev)
        else wind_chamber_id or "mock-wind-mk2"
    )
    allowed = ("L4A",) if guard.c3_v5_rev else QUEUE_BLOCKS if queue else tuple(CAPS)
    if blocks is None:
        blocks = [b for b in allowed if wind or not b.startswith("W")]
    if (not blocks or len(set(blocks)) != len(blocks) or set(blocks) - set(allowed)
            or (not wind and any(b.startswith("W") for b in blocks))):
        raise ValueError("Invalid blocks, missing prerequisite or missing wind chamber")
    selected = [name for name in allowed if name in blocks]
    if version("causalchamber") != "1.0.0":
        raise RuntimeError("This runner requires causalchamber 1.0.0")
    # mkdtemp returns an absolute custody directory on Python 3.12, even
    # when the CLI supplies a relative budget directory.
    out_dir = Path(out_dir).resolve()
    with guard.locked(out_dir, mode, light, wind, parent_dir, global_budget_file) as previous:
        if "L0" in selected and guard.l0_reserved():
            raise BudgetStop("L0 has already been reserved for this calibration revision")
        if guard.c3_rev and "L1" in selected and guard.l1_reserved():
            raise BudgetStop("L1 has already been reserved for this calibration revision")
        if guard.c3_l2_rev and "L2" in selected and guard.l2_reserved():
            raise BudgetStop("L2 has already been reserved for this calibration revision")
        if guard.c3_l3_rev and "L3" in selected and guard.l3_reserved():
            raise BudgetStop("L3 has already been reserved for this calibration revision")
        if guard.c3_v4_rev and "L3" in selected and guard.l3_reserved():
            raise BudgetStop("L3 has already been reserved for this calibration revision")
        if guard.dc:
            provenance = _dc_provenance(guard, live, light)
        if guard.c3_rev:
            promotion = previous["l1_entry_qualification"]["promotion"]
            contract["public_observable"] = "vis_3"
            contract["recipe_promotion_contract"] = dict(
                version=RECIPE_AMENDMENT_VERSION,
                g255_vis_3_max_settled_cv=.02,
                other_17_max_settled_cv=.015,
                max_replicate_delta=.03,
                historical_dc_rgb_v1_candidate=previous["l1_entry_qualification"]["parent_results_preserved"][
                    "dc_rgb_v1_candidate"
                ],
                candidate=promotion,
                live_authorized=True,
                authorized_blocks=["L1"],
            )
        if guard.c3_l2_rev:
            contract = _c3_v2_operating_contract(
                guard.parent_calibration,
                previous["L1"],
                m=frames_per_observation,
                discard=discard_frames,
                wait_ms=settling_wait_ms,
                probe_angle_deg=probe_angle_deg,
                paired_k_values=paired_k_values,
                l1_qualification=previous["l1_entry_qualification"],
            )
        if guard.c3_l3_rev:
            contract = _c3_v3_operating_contract(
                guard.parent_calibration,
                previous["L1"],
                m=frames_per_observation,
                discard=discard_frames,
                wait_ms=settling_wait_ms,
                probe_angle_deg=probe_angle_deg,
                paired_k_values=paired_k_values,
                l1_qualification=previous["l1_entry_qualification"],
            )
        if guard.c3_v4_rev:
            contract = _c3_v4_operating_contract(
                guard.parent_calibration,
                previous["L1"],
                m=frames_per_observation,
                discard=discard_frames,
                wait_ms=settling_wait_ms,
                probe_angle_deg=probe_angle_deg,
                paired_k_values=paired_k_values,
                l1_qualification=previous["l1_entry_qualification"],
            )
        if guard.c3_v5_rev:
            contract = previous["operating_contract"]
            if not _prereq_ready(previous, "L4A"):
                raise CalibrationStop("Invalid L4A inherited qualification")
        # A standalone VIS schedule may be chosen when L2 starts after a
        # separate L1 invocation. Carry the choice into all later blocks.
        if "L2" in previous or ("L1" in previous and "L2" not in selected):
            reference_mode = previous.get("reference_mode", "auto")
        if reference_mode == "vis_fallback":
            contract["reference_strategy"] = "vis_3_symmetric_fallback"
        if "L1" in previous:
            locked = previous.get("operating_contract") or _operating_contract(
                previous.get("frames_per_observation", 1), 0, 0, 45., (1, 4))
            if "L2" in selected and "L2" not in previous:
                locked = dict(locked, reference_strategy=contract["reference_strategy"])
            if (contract != locked
                    or recipes is not None and recipes != previous.get("recipes")):
                raise ValueError("Cannot change the observation unit or recipes after L1")
            recipes = previous.get("recipes")
            full_detector_grid = previous.get("full_detector_grid", False)
        for name in selected:
            if (name in ("L1", "L2", "L3", "L4") and "L0" not in selected
                    and not (_ready(previous, "L0") or _l1_entry_qualified(previous))):
                raise CalibrationStop(f"L0 did not qualify for {name}")
            prereq = REQUIRES.get(name)
            if prereq and prereq not in selected and not _prereq_ready(previous, name):
                raise ValueError(f"Missing qualified prerequisite {prereq} for {name}")
        prior_reserved, prior_delta = guard.committed, guard.wallet_delta
        custody = Custody(out_dir)
        caps_map = ({"L0": DC_CAP} if guard.dc
                    else {"L1": C3_CAP} if guard.c3_rev
                    else {"L2": C3_L2_CAP} if guard.c3_l2_rev
                    else {"L3": C3_L3_CAP} if guard.c3_l3_rev
                    else {"L3": C3_V4_CAP} if guard.c3_v4_rev
                    else {"L4A": C3_V5_CAP} if guard.c3_v5_rev
                    else CAPS)
        active_workload = _workload_for_contract(contract)
        design_meta = dict(
            workload=[list(task) for task in active_workload],
            headroom=HEADROOM,
            reference_bias=EPSILON_L/4,
            washout_bias=EPSILON_L/4,
            pressure_match_pa=_MATCH_PA,
            cleanup_margin_s=guard.cleanup_margin,
        )
        if guard.c3_l3_rev:
            design_meta["workload_version"] = C3_V3_WORKLOAD_VERSION
        elif guard.c3_v4_rev:
            design_meta["workload_version"] = C3_V4_WORKLOAD_VERSION
        elif guard.c3_v5_rev:
            design_meta["workload_version"] = C3_V5_WORKLOAD_VERSION
        result = dict(protocol=PROTOCOL_ID, mode=mode, status="interrupted", queue=queue, **guard.lineage,
                      output_dir=str(custody.root), selected=selected, max_credits=max_credits,
                      reserved_credits=0, credits_spent=None if live else 0, blocks={}, skipped={},
                      reserve={"redirected_wind_seconds": guard.redirect}, caps=caps_map,
                      wind_feasibility_screen=_wind_screen(), budget_ceiling_usd=budget_ceiling_usd,
                      seed_commitment=_sha(str(seed).encode()), epsilon_L=EPSILON_L,
                      frames_per_observation=frames_per_observation, recipes=recipes, operating_contract=contract,
                      full_detector_grid=full_detector_grid, reference_mode=reference_mode,
                      design=design_meta,
                      software=dict(python=platform.python_version(), causalchamber=version("causalchamber"),
                                    numpy=np.__version__, pandas=pd.__version__, scipy=version("scipy"),
                                    runner_sha256=_sha(Path(__file__).read_bytes())))
        if guard.dc:
            result.update(provenance_inherited=provenance, automatic_retries=0, l0_ready=False,
                          L0_DC=dict(acquisition_status="interrupted", screen_qualified=False,
                                     headroom_clipped=False, headroom_violations=[]))
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if guard.c3_rev:
            result.update(
                provenance_inherited=previous["provenance_inherited"],
                l1_entry_qualification=previous["l1_entry_qualification"],
                l1_entry_ready=True,
                l0_ready=False,
                automatic_retries=0,
            )
            if "session_boot_s" in previous:
                result["session_boot_s"] = previous["session_boot_s"]
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if guard.c3_l2_rev:
            result.update(
                provenance_inherited=previous["provenance_inherited"],
                l1_entry_qualification=previous["l1_entry_qualification"],
                l1_certificate_summary=previous["l1_certificate_summary"],
                l1_entry_ready=True,
                l1_certified=True,
                l0_ready=False,
                automatic_retries=0,
            )
            if "session_boot_s" in previous:
                result["session_boot_s"] = previous["session_boot_s"]
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if guard.c3_l3_rev:
            result.update(
                provenance_inherited=previous["provenance_inherited"],
                l1_entry_qualification=previous["l1_entry_qualification"],
                l1_certificate_summary=previous["l1_certificate_summary"],
                l2_certificate_summary=previous["l2_certificate_summary"],
                l1_entry_ready=True,
                l1_certified=True,
                l2_evidence_certified=True,
                l2_ready=False,
                l0_ready=False,
                automatic_retries=0,
            )
            if "session_boot_s" in previous:
                result["session_boot_s"] = previous["session_boot_s"]
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if guard.c3_v4_rev:
            result.update(
                provenance_inherited=previous["provenance_inherited"],
                l1_entry_qualification=previous["l1_entry_qualification"],
                l1_certificate_summary=previous["l1_certificate_summary"],
                l2_certificate_summary=previous["l2_certificate_summary"],
                transfer_certificate_summary=previous["transfer_certificate_summary"],
                l1_entry_ready=True,
                l1_certified=True,
                l2_evidence_certified=True,
                l2_transfer_certified=True,
                l2_ready=False,
                c3_v3_entry_check_passed=False,
                l0_ready=False,
                automatic_retries=0,
                diagnostic_acquisition_status="not_started",
                calibration_status="incomplete",
            )
            if "session_boot_s" in previous:
                result["session_boot_s"] = previous["session_boot_s"]
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if guard.c3_v5_rev:
            result.update(previous)
            result["session_boot_s"] = None
        if not live:
            if adapter is None:
                default_profile = "c3_lt_aeon_dlpv" if (guard.c3_l3_rev or guard.c3_v4_rev or guard.c3_v5_rev) else "default"
                adapter = MockChamberAdapter(seed=seed, hardware_profile=default_profile)
            if parent_dir:
                adapter.resume_wallet(guard.lineage["starting_wallet_credits"] - guard.totals()["global_net_spent"])
            result["mock"] = {k: getattr(adapter, k) for k in
                              ("hardware_profile", "cv", "cadence_s", "theta_0_deg", "ir_theta_0_deg",
                               "k_vis", "k_ir", "slowdown", "ir_drift", "switch_transient", "wind_mismatch",
                               "startup_s", "request_latency_s", "pre_opening_s", "custody_s",
                               "motor_s_per_deg", "led_deadband", "first_row_deficit",
                               "clip_channel", "clip_threshold_u", "clip_spectrum", "incomplete_reply_on",
                               "dc_255_noise_scale", "clip_on", "clip_recipe")}
        if guard.c3_v5_rev:
            plan_digest = _sha(_encode(result).encode())
        custody.log("plan", **result)
        if guard.c3_v5_rev:
            result["L4A"]["plan_event_sha256"] = plan_digest
        if previous:
            # Reuse only measurements and materialized lineage from this same
            # budget and hardware. Never carry over accounting or attempt ledgers.
            result.update({b: previous[b] for b in ACTIONS if b in previous})
            for key in ("provenance_inherited", "l1_entry_qualification", "l1_certificate_summary",
                        "l2_certificate_summary", "transfer_certificate_summary", "l1_entry_ready", "l1_certified",
                        "l2_evidence_certified", "l2_transfer_certified", "l2_ready",
                        "c3_v3_entry_check_passed", "session_boot_s"):
                if key in previous and key not in result:
                    result[key] = previous[key]
            if "calibration" in guard.state:
                result["resumed_from"] = guard.state["calibration"]
                custody.log("resume", calibration=result["resumed_from"],
                            sha256=guard.state["calibration_sha256"], reserved=prior_reserved)
        before = runner = None
        preflight = ()
        try:
            if live:
                adapter = LiveChamberAdapter(credentials_file)
            if guard.c3_v5_rev:
                preflight_start = adapter.clock()
            before = adapter.wallet()
            # If this directory later becomes a parent, a resumed preflight
            # already reflects prior debits. Retain the original balance.
            result.setdefault("starting_wallet_credits", previous.get("starting_wallet_credits", before))
            guard.check_wallet(before, guard.available(selected[0]))
            preflight = tuple(adapter.transactions())
            custody.log("preflight", credits=before, recent_transactions=len(preflight))
            runner = Pilot(adapter, guard, custody, result, seed, queue, budget_ceiling_usd)
            if guard.c3_v5_rev:
                runner.preflight_start = preflight_start
            _run_blocks(runner, light, wind, selected)
        except BaseException as exc:
            if not isinstance(exc, (Exception, KeyboardInterrupt)) and not (
                    guard.c3_v5_rev and result["L4A"].get("release_wallet_unavailable")):
                raise
            # Raw provider exceptions may contain authentication or download data.
            result.update(status="interrupted", interruption=_transport_error_class(exc))
            custody.log("interrupted", reason=result["interruption"])
            if not live and not guard.c3_v5_rev and not isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            if guard.c3_v5_rev:
                out = result["L4A"]
                result["acquisition_status"] = ("complete" if out.get("received_rows") == [17, 17, 17, 46]
                                                else "partial" if custody.count else "not_acquired")
                out["validation_status"] = ("complete" if len(out.get("routine", [])) == 3
                                            and len(out.get("histories", [])) == 5 else "incomplete")
                result["wallet_reconciled"] = False
            else:
                result["acquisition_status"] = result["status"]
            result["reserved_credits"] = guard.committed - prior_reserved
            result["cumulative_reserved_credits"] = guard.committed
            if before is not None:
                try:
                    after = adapter.wallet()
                    if guard.c3_v5_rev and (type(before) is not int or type(after) is not int):
                        raise ValueError("Invalid wallet data")
                    delta = before - after
                    result["wallet_delta"] = delta
                    valid_delta = 0 <= delta <= result["reserved_credits"]
                    if valid_delta:
                        guard.wallet_delta = prior_delta + delta
                    result["credits_spent"] = delta if live else 0
                    result["wallet_reconciled"] = valid_delta and delta == sum(
                        entry.get("wallet_delta", 0) for b in result["blocks"].values()
                        for entry in b["attempts"])
                    transactions = adapter.transactions()
                    if (result.get("interruption") == "LabError" and runner is not None
                            and runner.opening_duration and runner.opening_duration == result["reserved_credits"]
                            and result["reserved_credits"] == guard.committed
                            and result["wallet_reconciled"] and delta == 0 and custody.count == 0):
                        pair = _reset_pair(preflight, transactions, runner.opening_duration)
                        if pair:
                            result["provider_reset_evidence"] = pair
                    if guard.c3_v5_rev:
                        matched = _reconcile_l4a(result, before, after, preflight, transactions)
                        result["wallet_reconciled"] = (result["wallet_reconciled"] and matched
                                                       and not out.get("release_wallet_unavailable"))
                    custody.log("reconciled", delta=delta, matched=result["wallet_reconciled"],
                                recent_transactions=len(transactions))
                except BaseException as exc:
                    if not guard.c3_v5_rev and not isinstance(exc, Exception):
                        raise
                    if guard.c3_v5_rev:
                        out["wallet_unavailable"] = True
                        out["acquisition_interruption"] = result.get("interruption")
                        result.update(status="interrupted", interruption=_transport_error_class(exc))
                    result["wallet_reconciled"] = False
                    custody.log("wallet_unavailable")
                # Keep the last good checkpoint for audit, but prevent its reuse
                # if this invocation left the generation's wallet unresolved.
                guard.state["wallet_reconciled"] = result["wallet_reconciled"]
                if result["wallet_reconciled"] and "provider_reset_evidence" in result:
                    guard.record_provider_reset(result["provider_reset_evidence"])
                    if guard.c3_v5_rev:
                        guard.state["provider_reset_evidence"] = result["provider_reset_evidence"]
                if not result["wallet_reconciled"]:
                    result["status"] = "interrupted"
                    result.setdefault("interruption", "WalletReconciliationFailed")
            promotable = result["status"] != "interrupted" and result.get("wallet_reconciled") is True
            result["l0_ready"] = promotable and _ready(result, "L0")
            if guard.c3_rev or guard.c3_l2_rev or guard.c3_l3_rev or guard.c3_v4_rev:
                result["l1_entry_ready"] = promotable and _l1_entry_qualified(result)
                guard.state["l1_entry_ready"] = result["l1_entry_ready"]
            if guard.c3_l2_rev:
                result["l1_certified"] = promotable and result["l1_entry_ready"] and _ready(result, "L1")
                guard.state["l1_certified"] = result["l1_certified"]
                result["l2_ready"] = promotable and _ready(result, "L2")
                guard.state["l2_ready"] = result["l2_ready"]
            if guard.c3_l3_rev:
                result["l1_certified"] = promotable and result["l1_entry_ready"] and _ready(result, "L1")
                guard.state["l1_certified"] = result["l1_certified"]
                result["l2_evidence_certified"] = (
                    promotable
                    and result["l1_certified"]
                    and result.get("l2_certificate_summary", {}).get("version") == C3_L2_CERT_VERSION
                    and result.get("L2", {}).get("qualified_reference") is None
                )
                guard.state["l2_evidence_certified"] = result["l2_evidence_certified"]
                result["l2_ready"] = False
                guard.state["l2_ready"] = False
            if guard.c3_v4_rev:
                result["l1_certified"] = promotable and result["l1_entry_ready"] and _ready(result, "L1")
                guard.state["l1_certified"] = result["l1_certified"]
                result["l2_evidence_certified"] = (
                    promotable
                    and result["l1_certified"]
                    and result.get("l2_certificate_summary", {}).get("version") == C3_L2_CERT_VERSION
                    and result.get("L2", {}).get("qualified_reference") is None
                )
                guard.state["l2_evidence_certified"] = result["l2_evidence_certified"]
                result["l2_transfer_certified"] = (
                    promotable
                    and result["l2_evidence_certified"]
                    and result.get("transfer_certificate_summary", {}).get("version") == C3_L2_TRANSFER_CERT_VERSION
                    and result.get("transfer_certificate_summary", {}).get("c3_v3_entry_check_passed") is False
                    and result.get("L2", {}).get("qualified_reference") is None
                )
                guard.state["l2_transfer_certified"] = result["l2_transfer_certified"]
                result["l2_ready"] = False
                guard.state["l2_ready"] = False
                result["c3_v3_entry_check_passed"] = False
                guard.state["c3_v3_entry_check_passed"] = False
                l3_out = result.get("L3")
                if isinstance(l3_out, dict):
                    result["b255_entry_passed"] = bool(l3_out.get("b255_entry_passed", False))
                    result["diagnostic_acquisition_status"] = l3_out.get("diagnostic_acquisition_status", "not_started")
                    if result["status"] == "interrupted" and l3_out.get("calibration_status") == "qualified":
                        l3_out["calibration_status"] = "interrupted_after_acquisition"
                        l3_out["l3_qualified"] = False
                    result["calibration_status"] = l3_out.get("calibration_status", "incomplete")
                else:
                    result["b255_entry_passed"] = False
                    result["diagnostic_acquisition_status"] = "not_started"
                    result["calibration_status"] = (
                        "interrupted" if result["status"] == "interrupted" else "incomplete"
                    )
                guard.state["b255_entry_passed"] = result["b255_entry_passed"]
                guard.state["diagnostic_acquisition_status"] = result["diagnostic_acquisition_status"]
                guard.state["calibration_status"] = result["calibration_status"]
            result["cumulative_wallet_delta"] = guard.wallet_delta
            result.update(guard.totals())
            if guard.c3_v5_rev:
                _seal_l4a(result, guard, custody)
            else:
                guard.persist()
                if guard.dc:
                    report, promotable = _finalize_dc(result, runner.dc_frames if runner else {}, promotable)
                else:
                    report = _report(result)
                custody.log("finished", status=result["status"], reserved=guard.committed)
                custody.seal(result, report)
                if promotable:
                    guard.state.update(calibration=str((custody.root / "pilot_calibration.json").relative_to(out_dir)),
                                       calibration_sha256=custody.files["pilot_calibration.json"])
                    guard.persist()
                elif result["status"] == "interrupted" and guard.global_path:
                    # Bind the interruption to the digest-verified ledger without
                    # promoting it to a resumable checkpoint.
                    guard.state.update(
                        interrupted_calibration=str((custody.root / "pilot_calibration.json").relative_to(out_dir)),
                        interrupted_manifest_sha256=custody.files["pilot_custody_manifest.json"])
                    guard.persist()
        return result
