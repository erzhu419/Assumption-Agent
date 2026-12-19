"""Offline and explicitly authorized live calibration for Track B Mk2."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import platform
import signal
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
from typing import Protocol

import numpy as np
import pandas as pd
from causalchamber import lab
from scipy import stats
from scipy.optimize import least_squares

if __package__:
    from .dc_screen import DC_PLAN, DC_RECIPES, analyze_dc, dc_cells, dc_report
else:  # The standalone pilot CLI loads only Track B.
    from dc_screen import DC_PLAN, DC_RECIPES, analyze_dc, dc_cells, dc_report


PROTOCOL_ID = "HEGEL-TRACKB-PROSPECTIVE-MK2-V2"
CALIBRATION_REVISION = "L0-v2.1"
DC_REVISIONS = ("L0-DC-v1", "L0-DC-v1.1")
DC_REVISION, DC_RETRY_REVISION = DC_REVISIONS
DC_CAP = 60
DC_GROSS_CEILINGS = {DC_REVISION: 260, DC_RETRY_REVISION: 320}
DC_NET_CEILING = 177
# The Run-2 registry binds the budget state but predates sealing its manifest.
RUN2_SESSION_ID = "eb9c3710-d456-4b8c-add6-81cb8f90aa05"
RUN2_MANIFEST_SHA256 = "c44f9feeb941db133f03631fd78b3ffa05200043a6938bf958efc06fa3b8aa49"
# Interrupted runs have no resumable checkpoint. The two original reset
# ledgers predate the separate interruption seal, so pin it by state digest.
LEGACY_INTERRUPTION_SEALS = {
    "4db1787725f8e71c27569e30c1eacd87c6f0eb21d568cb73e12f71787898d1c4":
        "26013cec7a173fe0bb4263d1dc0a3009e558f03ff543abda5b29011bee9b2525",
    "543107059dbb03e1bd5129e7806d1c90a1f20bf8b185a3cc39be9e31471bf451":
        "317a0ae5f8682c8d42ac24c678a6b45d1464679e6e544325e74737dc8554c630",
}
DC_REASON = ("L0-v2.1 showed ~4.3-11% duty-dependent noise across channels; L0-DC-v1 tests "
             "full-scale RGB (B224/B254/B255/G255/C255) noise and preliminary (0,3)/(1,3) "
             "detector-gain invariance.")
DC_RETRY_REASON = ("Authorized traceable retry after ETH Remote Lab server-side chamber reset LabError "
                   "on L0-DC-v1 session 01c5785d-73ce-4dc9-86a9-2728def43f90 "
                   "(full 60-credit refund, 0 net credits spent).")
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


def _parent_lineage(parent, mode, global_path, *, dc=False):
    """Read the sealed evidence and cross-check the mutable parent checkpoint."""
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
        if (not original.is_file() or (original != global_path and not (dc and mode == "dry-run"))
                or state.get("global_budget_file") != str(original)):
            raise ValueError("A registered parent requires its original global budget")
    sessions = [row["session_id"] for row in events if row["event"] == "session"]
    lineage = dict(parent_dir=str(parent), parent_manifest_sha256=digest,
                   parent_chamber_id=state["light"], parent_runner_sha256=calibration["software"]["runner_sha256"],
                   parent_session_ids=sessions, starting_wallet_credits=starting)
    if dc:
        for key in ("global_gross_reserved", "global_net_spent", "parent_dir", "parent_manifest_sha256",
                    "parent_session_ids", "calibration_revision"):
            if state.get(key) != calibration.get(key):
                raise ValueError("Parent lineage disagrees with sealed calibration")
        attempts = [a["session_id"] for b in calibration["blocks"].values()
                    for a in b["attempts"] if a.get("session_id")]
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


def _write_budget(path, directory_fd, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    os.fsync(directory_fd)


@dataclass
class CreditGuard:
    """Bound gross reservations even if a reply, stop or refund is lost."""

    max_credits: int = 1000
    cleanup_margin: float = 6.0
    calibration_revision: str = CALIBRATION_REVISION

    def __post_init__(self):
        if self.calibration_revision not in (CALIBRATION_REVISION, *DC_REVISIONS):
            raise ValueError("Unknown calibration revision")
        self.dc = self.calibration_revision in DC_REVISIONS
        self.parent_calibration = {}
        if type(self.max_credits) is not int or not 1 <= self.max_credits <= 1000:
            raise ValueError("Credit limit must be an integer from 1 to 1000")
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
        self._provider_reset_refunded = 0
        self.lineage = dict(calibration_revision=self.calibration_revision,
                            global_gross_ceiling=GLOBAL_CEILING, global_net_ceiling=GLOBAL_CEILING)
        if self.dc:
            self.lineage["amendment_reason"] = (
                DC_RETRY_REASON if self.calibration_revision == DC_RETRY_REVISION else DC_REASON)

    @contextmanager
    def locked(self, directory, mode, light, wind, parent_dir=None, global_budget_file=None):
        """Serialize reservations and checkpoints, including across CLI processes."""
        self._queued_l0 = False
        root = Path(directory).resolve()
        parent = Path(parent_dir).resolve() if parent_dir is not None else None
        if self.dc and mode == "dry-run" and global_budget_file is None:
            raise ValueError(f"{self.calibration_revision} dry runs require an isolated --global-budget-file")
        if global_budget_file is None and (mode == "live" or parent is not None):
            global_budget_file = root.parent / GLOBAL_BUDGET_FILE
        if global_budget_file is not None:
            self.global_path = Path(global_budget_file).resolve()
            self.lineage["global_budget_file"] = str(self.global_path)
        self.path = root / BUDGET_FILE
        if parent and (root.is_relative_to(parent) or self.global_path.is_relative_to(parent)):
            raise ValueError("Parent evidence must remain read-only")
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
            if parent:
                lineage, self.parent_calibration = _parent_lineage(parent, mode, self.global_path, dc=self.dc)
                self.lineage.update(lineage)
            self.dir_fd = (self.global_fd if self.global_path and self.global_path.parent == root
                           else locks.enter_context(_budget_lock(root)))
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
            yield self._previous()

    def _index_reservations(self, directory, state):
        # The original, unversioned Run 1 counts toward gross and net only.
        revision = state.get("calibration_revision")
        if not revision:
            return
        for block, reserved in state["by_block"].items():
            if not reserved:
                continue
            owners = self.revision_blocks.setdefault(revision, {}).setdefault(block, {})
            if block == "L0" and owners and directory not in owners:
                raise ValueError("Duplicate L0 reservations for one calibration revision")
            owners[directory] = reserved

    @staticmethod
    def _provider_reset_refund(directory, entry, state, mode):
        """Audit only a fully reconciled, sealed reset of the entire generation."""
        if not state["reserved_credits"] or state["wallet_delta"] or state.get("wallet_reconciled") is not True:
            return 0
        digest = state.get("interrupted_manifest_sha256") or LEGACY_INTERRUPTION_SEALS.get(entry["state_sha256"])
        if not digest:
            return 0
        checkpoint = _checkpoint_path(directory, state.get("interrupted_calibration", "pilot_calibration.json"))
        _, seal, calibration = _verified_custody(checkpoint, state, mode, digest)
        if (seal.get("status") == calibration.get("status") == "interrupted"
                and seal["raw_frames"] == 0 and calibration.get("interruption") == "LabError"
                and calibration.get("wallet_reconciled") is True
                and calibration.get("wallet_delta") == calibration.get("cumulative_wallet_delta") == 0
                and calibration.get("reserved_credits") == state["reserved_credits"]
                and calibration.get("cumulative_reserved_credits") == state["reserved_credits"]
                and calibration.get("calibration_revision") == state.get("calibration_revision")):
            return state["reserved_credits"]
        return 0

    def _reconcile_generations(self, parent, mode):
        """Count each directory once, refusing missing or diverged checkpoints."""
        self.registry = dict(protocol=PROTOCOL_ID, mode=mode, generations={})
        if self.global_path.exists():
            self.registry = _read_registry(self.global_path, mode)
        original = self.parent_calibration.get("global_budget_file")
        if self.dc and original:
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
        generations = self.registry["generations"]
        if parent:
            data = (parent / BUDGET_FILE).read_bytes()
            state = json.loads(data)
            generations.setdefault(str(parent), dict(
                reserved_credits=state["reserved_credits"], wallet_delta=state["wallet_delta"],
                state_sha256=_sha(data)))
            entry = generations[str(parent)]
            if self.dc and entry["state_sha256"] != self.lineage["parent_state_sha256"]:
                raise ValueError("Parent state digest mismatch")
            digest = self.lineage["parent_manifest_sha256"]
            if entry.setdefault("manifest_sha256", digest) != digest:
                raise ValueError("Parent manifest has changed")
        if self.path.exists() and str(self.path.parent) not in generations:
            raise ValueError("Generation missing from global budget")
        # Rebuild from digest-verified checkpoints, including older registries
        # that predate the shared revision index.
        self.revision_blocks = {}
        self.other_gross = self.other_net = self._provider_reset_refunded = 0
        for directory, entry in generations.items():
            path = Path(directory) / BUDGET_FILE
            data = path.read_bytes()
            state = json.loads(data)
            if (entry["state_sha256"] != _sha(data)
                    or entry["reserved_credits"] != state["reserved_credits"]
                    or entry["wallet_delta"] != state["wallet_delta"]
                    or not 0 <= state["wallet_delta"] <= state["reserved_credits"] <= GLOBAL_CEILING):
                raise ValueError("Global and local budget checkpoints disagree")
            self._index_reservations(directory, state)
            if path == self.path:
                if "manifest_sha256" in entry:
                    raise ValueError("An archived generation cannot be resumed")
                continue
            if "manifest_sha256" in entry and Path(directory) != parent:
                archived, _ = _parent_lineage(Path(directory), mode, self.global_path, dc=self.dc)
                if archived["parent_manifest_sha256"] != entry["manifest_sha256"]:
                    raise ValueError("Registered parent manifest has changed")
            self.other_gross += state["reserved_credits"]
            self.other_net += state["wallet_delta"]
            self._provider_reset_refunded += self._provider_reset_refund(path.parent, entry, state, mode)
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
        return self._provider_reset_refunded

    @property
    def effective_gross_reserved(self):
        return self.other_gross + self.committed - self.provider_reset_refunded_credits

    def totals(self):
        return dict(global_gross_reserved=self.other_gross + self.committed,
                    global_net_spent=self.other_net + self.wallet_delta,
                    provider_reset_refunded_credits=self.provider_reset_refunded_credits,
                    effective_gross_reserved=self.effective_gross_reserved)

    def check_wallet(self, balance, duration):
        if balance < duration:
            raise BudgetStop("Wallet cannot fund the planned reservation")
        if self.dc and "expected_wallet_before_generation" in self.lineage:
            if balance != self.lineage["expected_wallet_before_generation"]:
                raise BudgetStop(f"Unexpected wallet balance before {self.calibration_revision}")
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
                           ("L4", "carryover")):
            if key in previous.get(stage, {}):
                previous[stage][key] = {int(k) if k.isdecimal() else k: v
                                        for k, v in previous[stage][key].items()}
        return previous

    def persist(self):
        if self.path is None:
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
            _write_budget(self.global_path, self.global_fd, _encode(self.registry, 2).encode())
        _write_budget(self.path, self.dir_fd, data)

    def limit(self, block):
        if self.dc:
            return DC_CAP if block == "L0" else 0
        if self.redirect and block in ("W1", "W2"):
            return 0
        return CAPS[block] + (self.redirect if block == "Reserve" else 0)

    def l0_reserved(self):
        revision = self.lineage["calibration_revision"]
        return bool(self.by_block.get("L0") or "L0" in self.revision_blocks.get(revision, {}))

    def available(self, block):
        if block == "L0" and self.l0_reserved() and not self._queued_l0:
            return 0
        if self.dc:
            totals = self.totals()
            if (block != "L0" or self.max_credits < DC_CAP
                    or totals["global_gross_reserved"] + DC_CAP > DC_GROSS_CEILINGS[self.calibration_revision]
                    or totals["global_net_spent"] + DC_CAP > DC_NET_CEILING):
                return 0
            return DC_CAP
        return max(0, min(self.limit(block) - self.by_block[block], self.max_credits - self.committed,
                          self._global_headroom()))

    def commit(self, block, amount, *, queue=False):
        # Queue quotes accrue within one invocation under the same lock.
        if self.dc and (queue or block != "L0" or amount != DC_CAP):
            raise BudgetStop(f"{self.calibration_revision} permits one interactive 60-credit L0 reservation")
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
                "codebase_version": data.get("codebase_version")}

    @contextmanager
    def session(self, chamber_id, config, duration):
        # Session.__exit__ calls stop once, including on exceptions. SDK warnings
        # on a second failure may include unfiltered provider error text.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", module=r"causalchamber\.lab\.lab")
            session = self.call(self.rlab.new_session, chamber_id, config, duration, verbose=False)
            # V1 opens in new_session. __enter__ only returns the chamber.
            chamber = session.__enter__()
            try:
                yield chamber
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
        if hardware_profile not in ("default", "run2_lt_aeon_dlpv"):
            raise ValueError("Unknown mock hardware profile")
        if not math.isfinite(cv) or not 0 <= cv <= 1:
            raise ValueError("Mock cv must be a fractional SD in [0, 1]")
        self.hardware_profile = hardware_profile
        self.run2 = hardware_profile == "run2_lt_aeon_dlpv"
        self.cv = cv if self.run2 else None
        self.cadence_s = .11917 if self.run2 else .110
        self.theta_0_deg = 1.955 if self.run2 else 0.
        self.ir_theta_0_deg = 1.351 if self.run2 else 0.
        self.k_vis = .00352 if self.run2 else None
        self.k_ir = .00648 if self.run2 else None
        if startup_s is None:
            startup_s = 26.6 if self.run2 else 27.
        if pre_opening_s is None:
            pre_opening_s = 2.56 if self.run2 else 0.
        if motor_s_per_deg is None:
            motor_s_per_deg = .009854 if self.run2 else .010
        if first_row_deficit is None:
            # Run 2 showed no systematic turn-on loss at operating intensities.
            first_row_deficit = 0. if self.run2 else .25
        if dc_255_noise_scale is None:
            dc_255_noise_scale = cv if self.run2 else .005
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
        for command in instructions:
            op, *args = command.split(",")
            if op == "WAIT":
                yield op, args, int(args[0]) / 1000
                continue
            if op == "MSR":
                cadence = .120 if not self.run2 and self.current_label in DC_PLAN else self.cadence_s
                seconds = int(args[0]) * (cadence if config == "standard" else .085)
            else:
                name, value = args[0], float(args[1])
                travel = abs(value - positions.get(name, 0))
                positions[name] = value
                if config == "standard":
                    seconds = .005
                    if travel and name.startswith("pol_"):
                        # Run 2 measured the full moving-minus-stationary round trip.
                        seconds += self.motor_s_per_deg * travel + (0. if self.run2 else .05)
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
                    config_version="1.1", codebase_version="offline-mk2",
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
        self.owner.history.append(dict(session_id=self.session_id,
                                       amount=-round(self.end - self.start) + refund))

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
                for _ in range(count):
                    self._advance(seconds / count)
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
        inp["v_c"] = inp["v_angle_1"] = inp["v_angle_2"] = 5
        sim = self.owner.optics
        raw = dict(zip(sim.outputs_names, sim.simulate_from_inputs(inp), strict=True))
        if self.owner.run2:
            self._run2_signals(inp, raw)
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
                elif self.owner.run2:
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
        self.rng = np.random.default_rng(seed)
        self.queue = queue
        self.budget_ceiling_usd = budget_ceiling_usd
        self.chamber = None
        self.last_wall = 0.
        if isinstance(adapter, MockChamberAdapter):
            adapter.dc = guard.dc
        if guard.dc:
            self.dc_plan = _dc_plan()
            self.dc_frames = {}
            custody.save("dc_plan.json", _encode(self.dc_plan, 2))

    def _estimate(self, instructions):
        positions = self.positions.copy()
        seconds = self.t_request + .05  # custody and fsync
        if self.guard.dc:
            # No motion or waits. Allow 0.50 s for settings across both submissions.
            frames = sum(op[1] for op in instructions if op[0] == "measure")
            return seconds + .25 + frames * self.t_frame, positions
        for op, *args in instructions:
            if op == "measure":
                seconds += args[0] * self.t_frame
            elif op == "wait":
                seconds += args[0] / 1000
            else:
                name, value = args
                seconds += .30 if name == "hatch" else .005
                if name in positions:
                    seconds += self.t_motion_per_deg * abs(value - positions[name]) + .05
                    positions[name] = value
        return seconds, positions

    def illuminate(self, level):
        """Write a complete RGB triplet, in safe order even across submissions."""
        rgb = _recipe_rgb(level, self.results["L0"]["selected_spectrum"])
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

    def _observe_latency(self, instructions, data):
        """Update request and frame costs independently of programmed waits."""
        if self.queue:
            return
        span = _duration(data) if data is not None else 0.
        # A wait before the first read or after the last read is invisible
        # to the timestamp span. Keep it out of the request estimate too.
        reads = [i for i, op in enumerate(instructions) if op[0] == "measure"]
        span += sum(op[1] / 1000 for i, op in enumerate(instructions)
                    if op[0] == "wait" and (not reads or i < reads[0] or i > reads[-1]))
        # Respond quickly to slower requests, decay toward faster observations.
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
        """Log intent before dispatch and seal even malformed or partial replies."""
        if self.queue:
            self.last_rgb = None  # The next submission opens a fresh chamber.
        self.check_deadline()
        validate(self.config, instructions)
        estimate, positions = self._estimate(instructions)
        if not self.guard.fits(self.remaining(), estimate):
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
        self.custody.log("dispatch", **context, instructions=batch.instructions,
                         retries=0, quote=quote, estimate_s=estimate, remaining_s=self.remaining())
        start = self.adapter.clock()
        metadata = {}
        if not self.guard.fits(self.remaining(), max(estimate, quote or 0)):
            raise BudgetStop("Cleanup margin reached during logging")
        if isinstance(self.adapter, MockChamberAdapter):
            self.adapter.current_label = label
        if self.queue:
            self.guard.commit(self.block, quote, queue=True)
            self.check_deadline()
            job_id = self.adapter.call(batch.submit)
            context["experiment_id"] = job_id
            self.custody.log("queued", **context)
            data, metadata = self.adapter.download(job_id)
        elif len(instructions) == 1 and instructions[0][0] == "measure":
            data = self.adapter.call(self.chamber.measure, instructions[0][1], delay=0)
        elif len(instructions) == 1 and instructions[0][0] == "set":
            data = self.adapter.call(self.chamber.set, *instructions[0][1:])
        else:
            data = self.adapter.call(batch.submit)
        self.last_wall = self.adapter.clock() - start
        if isinstance(self.adapter, MockChamberAdapter):
            # Custody consumes deadline time outside the measured request.
            self.adapter.now += self.adapter.custody_s
            if self.guard.dc:
                self.adapter.now = min(self.adapter.now, self.adapter.deadline_ts)
        if self.queue:
            self.queue_delay = max(self.queue_delay, self.last_wall - quote)
        else:
            self.positions = positions
        expected = sum(op[1] for op in instructions if op[0] == "measure")
        if data is None:
            if expected:
                raise CalibrationStop("No measurements returned")
            self._observe_latency(instructions, None)
            self.custody.log("acknowledged", **context, elapsed_s=self.last_wall)
            self.check_deadline()
            return None
        if isinstance(data, tuple) and data:
            data = data[0]
        if not isinstance(data, pd.DataFrame):
            raise CalibrationStop("Invalid measurement reply")
        name = f"{self.custody.count + 1:04d}_{self.block}.csv"
        self.custody.save(name, data.to_csv(index=False))
        self.custody.count += 1
        self.custody.log("received", **context, raw=name, sha256=self.custody.files[name],
                         rows=len(data), elapsed_s=self.last_wall, metadata=metadata)
        if self.guard.dc:
            _dc_headroom(self, label, data)
        self.check_deadline()
        if (metadata.get("chamber_id", self.chamber_id) != self.chamber_id
                or metadata.get("chamber_config", self.config) != self.config
                or str(metadata.get("config_version", "1.1")) != "1.1"):
            raise CalibrationStop("Queue hardware metadata mismatch")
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
        if self.guard.dc:
            _check_dc_readback(data, self.dc_plan[label]["cells"])
        elif self.config == "standard":
            # Validate the delivered spectrum against every planned cell,
            # including changes inside one packed submission.
            rgb = {}
            expected_rgb = []
            for op, *args in instructions:
                if op == "set" and args[0] in RGB:
                    rgb[args[0]] = args[1]
                if op == "measure" and len(rgb) == len(RGB):
                    expected_rgb.extend([tuple(rgb[c] for c in RGB)] * args[0])
            if expected_rgb and not np.array_equal(data[list(RGB)].to_numpy(), expected_rgb):
                raise CalibrationStop("RGB readback disagrees with the planned spectrum")
        if not self.queue:
            if data.timestamp.iloc[0] <= self.last_device_time:
                raise CalibrationStop("Device time reversed between batches")
            self.last_device_time = float(data.timestamp.iloc[-1])
        self._observe_latency(instructions, data)
        return data.reset_index(drop=True)

    def _start_block(self, block, chamber_id, config):
        """Initialize positions, readback and latency estimates for a fresh chamber."""
        self.block, self.chamber_id, self.config = block, chamber_id, config
        self.queue_delay = 0.
        self.positions = {"pol_1": 0., "pol_2": 0.}
        self.last_rgb = None
        self.t_request = 1.50
        timing = self.results.get("provenance_inherited", self.results.get("L0", {}))
        self.t_frame = .110 if config == "standard" else .100
        if config == "standard" and block != "L0":
            self.t_frame = timing.get("cadence_s", self.t_frame)
        if self.guard.dc:
            self.t_frame = max(.120, timing.get("cadence_s", 0.))
        measured = timing.get("motion_s_per_deg")
        self.t_motion_per_deg = measured if measured and measured > 0 else .015
        self.last_device_time = -math.inf
        self.session_id = None

    def execute(self, block, chamber_id, config, action):
        """One fresh reservation. The SDK stops the chamber before wallet inspection."""
        if self.guard.dc and (block != "L0" or self.queue or action is not optical_dc):
            raise ValueError(f"{self.guard.calibration_revision} permits only the interactive L0 screen")
        if block in ("L1", "L2", "L3", "L4") and not _ready(self.results, REQUIRES[block]):
            raise CalibrationStop(f"Qualified {REQUIRES[block]} required before {block}")
        start = self.adapter.clock()
        self._start_block(block, chamber_id, config)
        record = self.results["blocks"].setdefault(block, {"attempts": []})
        attempt = {"action": action.__name__, "chamber_id": chamber_id, "status": "interrupted"}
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
            self.check_deadline()
            before = self.adapter.wallet()
            duration = cap
            self.guard.check_wallet(before, duration)
            self.check_deadline()
            info = self.adapter.inspect(chamber_id, config, self.queue)
            self.custody.log("inspection", block=block, **info)
            self.check_deadline()
            if self.queue:
                action(self)
                self.check_deadline()
            else:
                if duration < 60:
                    raise BudgetStop("Fewer than 60 reservable seconds")
                self.guard.commit(block, duration)
                opening = self.adapter.clock()
                self.custody.log("opening", block=block, duration=duration, **info)
                self.check_deadline()
                with self.adapter.session(chamber_id, config, duration) as chamber:
                    attempt["session_boot_s"] = self.adapter.clock() - opening
                    if block == "L0":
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
                    if not self.guard.dc:  # DC first records admission even if A cannot fit.
                        self.check_deadline()
                    action(self)
                    self.check_deadline()
            attempt["status"] = "complete"
        except (BudgetStop, CalibrationStop) as exc:
            attempt.update(status="partial", reason=str(exc))
            if block == "L0" and isinstance(exc, BudgetStop) and "L0" in self.results:
                self.results["L0"]["optional_probes"].setdefault("blue_192", {"status": "skipped_time_budget"})
        finally:
            self.chamber = None
            attempt["reserved"] = self.guard.committed - previous
            # The session is closed. Reconcile within the remaining cleanup
            # window and retain the gross debit if no response is available.
            self.adapter.deadline_ts = self.adapter.cleanup_ts
            try:
                delta = before - self.adapter.wallet() if before is not None else 0
            except Exception:
                attempt.update(status="interrupted", reason="Wallet reconciliation failed")
                raise
            finally:
                attempt["elapsed_s"] = self.adapter.clock() - start
                if cap and self.adapter.clock() > self.adapter.cleanup_ts:
                    attempt.update(status="partial", reason="Block cap exceeded during acquisition or cleanup")
                self.adapter.deadline_ts = self.adapter.cleanup_ts = math.inf
                record.update(status=attempt["status"], reserved=attempt["reserved"])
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
    if isinstance(spec, str):
        if spec in DC_RECIPES:
            return DC_RECIPES[spec]
        spectrum, _, level = spec.partition(":")
        if not level.isdecimal() or spectrum not in (*RGB, "white"):
            raise ValueError(f"Invalid RGB recipe {spec}")
        spec = int(level)
    if isinstance(spec, bool) or not isinstance(spec, (int, np.integer)) or not 0 <= spec <= 255:
        raise ValueError("Expected an integer brightness in [0, 255]")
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


def _valid_vis_modulation(sweep, aligned):
    """Require identifiable encoder motion and a resolved VIS response at this level."""
    fit = sweep["constrained_encoder_fit"]["vis_3"]
    peak, trough = fit["peak"], fit["trough"]
    k, rms = fit["k_hat"], fit["rms_over_peak"]
    return (sweep["encoder_fit"]["vis_3"]["rank"] == 3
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
        if not _valid_vis_modulation(fit, out["nominal_signal"][level]):
            raise CalibrationStop("L1 Malus modulation or polarizer motion failed")
        vis, ir = (fit["constrained_encoder_fit"][c] for c in dark)
        fit.update(theta_0_vis_deg=vis["theta_0_deg"], theta_0_ir_deg=ir["theta_0_deg"],
                   vis_ir_phase_diff_deg=vis["theta_0_deg"] - ir["theta_0_deg"])
    mid = fits[levels[1]]
    vis = mid["constrained_encoder_fit"]["vis_3"]
    # At pol_2=0, x increases when pol_1 decreases. Never add the VIS phase.
    center = _motor_angle(-mid["theta_0_vis_deg"])
    out.update(**{key: v for key, v in mid.items() if key != "points"},
               pol_1_center_deg=center, angle_response=response,
               T_p=vis["peak"], T_c=vis["trough"], k=vis["k_hat"],
               analog_error_deg=analog, backlash_deg=abs(analog[1] - analog[-1]),
               encoder_error_deg=encoder, encoder_backlash_deg=abs(encoder[1] - encoder[-1]))


def _verify_signed_faults(r, grid, mode, imposed):
    """Use fresh centered nominal and B observations on each mechanical approach."""
    plan, cells = r.setup(r.levels[1]), []
    n = 2 + max(2, r.m)
    for direction in (-1, 1):
        for offset in (-direction * imposed, 0., direction * imposed):
            p = r.center + offset
            plan += sets(pol_1=p - direction * 5) + sets(pol_1=p)
            for detector in ((NOMINAL, mode) if offset == 0 else (NOMINAL,)):
                plan += _mode(detector)
                for level in r.levels:
                    cells.append((level, direction, offset, detector))
                    plan += r.illuminate(level) + [measure(n)]
    rows = r.acquire("signed_fault_verification", plan)
    if _clipped(rows):
        raise CalibrationStop("Saturated signed fault verification")
    values = {}
    for i, cell in enumerate(cells):
        values[cell] = (float(rows.vis_3.iloc[i*n+2:(i+1)*n].mean())
                        - grid["dark_offsets"][_key(cell[-1])])
    checks = {}
    for level in r.levels:
        approaches = []
        for direction in (-1, 1):
            aligned, reduced = (values[level, direction, 0., m] for m in (NOMINAL, mode))
            if aligned <= 0 or reduced <= 0:
                raise CalibrationStop("Invalid centered response")
            plus, minus = (values[level, direction, d, NOMINAL] / aligned for d in (imposed, -imposed))
            approaches.append(dict(direction=direction, aligned=aligned, reduced=reduced,
                                   alpha_measured=reduced / aligned, f_plus=plus, f_minus=minus))
        alpha = grid["alpha_by_level"][level]
        plus, minus = (statistics.mean(a[key] for a in approaches) for key in ("f_plus", "f_minus"))
        checks[level] = dict(approaches=approaches, imposed_deg=imposed, alpha_l=alpha,
                             f_plus=plus, f_minus=minus, r_plus=plus-alpha, r_minus=minus-alpha,
                             asymmetry_plus_minus=plus-minus,
                             max_abs_signed_residual=max(abs(plus-alpha), abs(minus-alpha)))
    # A stationary approach must not be hidden by averaging it with the other one.
    checks["passed"] = all(
        check["max_abs_signed_residual"] <= .10
        and all(0 <= f < .95 and abs(f - grid["alpha_hw"]) <= .10
                for a in check["approaches"] for f in (a["f_plus"], a["f_minus"]))
        for check in checks.values())
    return checks


def optical_grid(r: Pilot):
    levels = r.levels
    mid = levels[1]
    modes = list(ESSENTIAL_MODES)
    if r.results.get("full_detector_grid"):
        modes.extend((diode, t) for diode in (0, 1) for t in range(4) if (diode, t) not in ESSENTIAL_MODES)
    n = 2 + max(2, r.m)
    plan = r.setup(mid) + [measure(n)]
    cells = []
    for i, level in enumerate([0, *levels]):
        order = modes[i:] + modes[:i]
        for mode in order[::-1] if i % 2 else order:
            cells.append((mode, level))
            plan += r.illuminate(level) + _mode(mode) + [measure(n)]
    plan += r.illuminate(mid) + _mode(NOMINAL) + [measure(n)]
    data = r.acquire("sensitivity_grid", plan)
    samples = {cell: data.iloc[i*n:(i+1)*n] for i, cell in enumerate(cells, 1)}
    means = {cell: float(rows.vis_3.iloc[2:].mean()) for cell, rows in samples.items()}
    dark = {m: means[m, 0] for m in modes}
    nominal = {level: means[NOMINAL, level] - dark[NOMINAL] for level in levels}
    dark_ir = float(data.iloc[n:n*(1+len(modes))].ir_3.mean())
    nominal_dark = samples[NOMINAL, 0].iloc[2:][OPTICAL_CHANNELS].mean().to_dict()
    out = r.results["L1"] = dict(
        levels=levels, dark_offsets={_key(m): v for m, v in dark.items()},
        noise_sd=statistics.median(float(c.vis_3.iloc[2:].std()) for c in samples.values()),
        nominal=NOMINAL, dark_ir=dark_ir, nominal_signal=nominal,
        anchor_means=[float(rows.vis_3.iloc[1:].mean()) for rows in (data.iloc[:n], data.iloc[-n:])],
        nominal_ir={level: float(samples[NOMINAL, level].ir_3.iloc[2:].mean()) - dark_ir
                    for level in levels},
        nominal_settling={level: _settling(samples[NOMINAL, level], nominal_dark)
                          for level in levels})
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
    for mode in ESSENTIAL_MODES[1:]:
        values = ratios[_key(mode)]
        alpha = statistics.median(values)
        spread = out["gain_spread_by_mode"][_key(mode)]
        if k < alpha < 1 and spread < .05:
            d = math.degrees(math.acos(math.sqrt((alpha - k) / (1 - k))))
            imposed = _motor_angle(d)
            bound = 90 - max(d, imposed) - abs(r.center)
            if bound < 35:
                continue
            out.update(alpha_hw=alpha, alpha_by_level=dict(zip(levels, values, strict=True)),
                       gain_spread=spread, **out["gain_checks_by_mode"][_key(mode)], d_match_deg=d,
                       signed_offsets_deg=[-d, d], imposed_deg=imposed,
                       d_max_deg=max(d, imposed), command_bound_deg=bound)
            verification = out["signed_fault_verification"] = _verify_signed_faults(r, out, mode, imposed)
            if not verification["passed"]:
                raise CalibrationStop("L1 signed fault verification failed")
            out["centered_nominal_signal"] = {
                level: statistics.mean(a["aligned"] for a in verification[level]["approaches"])
                for level in levels}
            out["b_mode"] = mode
            return
    raise CalibrationStop("No feasible one-step sensitivity match")


def _audit(mode, m=1):
    """Symmetric nominal reference, including identical sham writes and flushes."""
    return (_mode(NOMINAL) + [wait(150), measure(2), measure(m)]
            + _mode(mode) + [wait(150), measure(2)])


def _visible_reference(rows, m=1):
    return float(rows.vis_3.iloc[m+2:2*m+2].mean())  # public, two flush rows, nominal read


def _first_ir_reference(rows, knots, m=1):
    ir = rows.ir_3.iloc[:m]
    lo, hi = knots["ir_support"]
    value = float(np.interp(ir.mean(), knots["ir_3"], knots["nominal_vis_3"]))
    return value, bool(knots["monotone"] and lo <= ir.min() and ir.max() <= hi)


def _check_reference_rows(out, rows, angle, level, scale):
    """Inspect every illuminated raw sample, including warm-up and switch rows."""
    knots = out["f_cal"][str(level)]
    lo, hi = knots["ir_support"]
    if not knots["monotone"] or not lo <= rows.ir_3.min() <= rows.ir_3.max() <= hi:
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
    pred = np.interp(rows.ir_3[low], knots["ir_3"], knots["nominal_vis_3"])
    error = np.maximum(abs(floor["vis_3"] - pred), abs(obs - pred)) / scale
    censored["count"] += len(obs)
    for channel in ("vis_3", "ir_3"):
        censored[channel] += int((rows[channel] <= floor[channel]).sum())
    censored["max_error_bound"] = max(censored["max_error_bound"], float(error.max()))


def _audit_challenge(r, mode, scale, out, nominal):
    # Compare each resumed row to the corresponding no-switch row at the
    # same operating gain. The nominal sham receives identical writes.
    trials, plan, layout = [], r.setup(r.levels[0]), []
    m = r.m
    for level in r.levels:
        for operating in (mode, NOMINAL):
            paths = {}
            trials.append(dict(level=level, paths=paths))
            for audit in r.rng.permutation([True, False]):
                plan += _mode(operating) + [measure(2)] + r.delivery(level, 0, 0)
                if audit:
                    plan += _audit(operating, m)
                plan += [measure(5)]  # contamination trace: five consecutive raw readings
                path = "real" if audit and operating == mode else "sham" if audit else "control"
                layout.append((level, paths, path, 7 + m + (4 + m if audit else 0)))
    data = r.acquire("randomized_switch_and_sham", plan)
    _reference_headroom(out, data)
    start = 0
    previous = r.levels[0]
    for level, paths, path, count in layout:
        rows = data.iloc[start:start+count]
        start += count
        _check_reference_rows(out, rows.iloc[:2], 0, previous, scale)
        _check_reference_rows(out, rows.iloc[2:], 0, level, scale)
        previous = level
        # A failed IR channel must not disqualify an independent visible audit.
        visible = rows.vis_3
        paths[path] = dict(resumed=visible.iloc[-5:].tolist(), seconds=_duration(rows),
                           public=float(visible.iloc[2:2+m].mean()),
                           clipped=bool(visible.min() <= out["dark_floor"]["vis_3"]
                                        or visible.max() >= HEADROOM))
        if path != "control":
            paths[path]["reference"] = _visible_reference(rows.iloc[2:], m)
    nominal_dark = r.results["L1"]["dark_offsets"][_key(NOMINAL)]
    for trial in trials:
        paths = trial["paths"]
        audit_path = paths["real" if "real" in paths else "sham"]
        delta = np.subtract(audit_path["resumed"], paths["control"]["resumed"]) / scale
        expected = nominal[trial["level"]] + nominal_dark
        trial.update(resumed_deltas=delta.tolist(),
                     reference_error=(audit_path["reference"] - expected) / scale)
    clean = all(max(map(abs, trial["resumed_deltas"])) < EPSILON_L/4
                and abs(trial["reference_error"]) < EPSILON_L/4
                and not any(p["clipped"] for p in trial["paths"].values()) for trial in trials)
    return trials, clean


def _reference_training(r):
    """Fit one private monotone IR curve per illumination on nominal cycles."""
    plan = r.setup(0) + [measure(12)]
    # Two warm-ups followed by whole contiguous observation windows.
    n = 2 + (10 // r.m) * r.m
    cells = []
    # Train on the negative side and test the opposite crossed endpoint.
    for angle in (0, -45, -90):
        plan += sets(pol_1=r.center + angle)
        for level in r.levels:
            cells.append((angle, level))
            plan += r.illuminate(level) + [measure(n)]
    rows = r.acquire("reference_train", plan)
    train = {cell: rows.iloc[12+i*n:12+(i+1)*n] for i, cell in enumerate(cells)}
    curves = {}
    for level in r.levels:
        targets = [train[angle, level].iloc[2:] for angle in (-90, -45, 0)]
        x = [float(t.ir_3.mean()) for t in targets]
        y = [float(t.vis_3.mean()) for t in targets]
        bounds = [float(targets[0].ir_3.min() - 3*targets[0].ir_3.std()),
                  float(targets[-1].ir_3.max() + 3*targets[-1].ir_3.std())]
        curves[str(level)] = dict(ir_3=x, nominal_vis_3=y, ir_support=bounds,
                                  monotone=bool(min(np.diff(x)) > 0 and min(np.diff(y)) > 0),
                                  extrapolate=False)
    return rows, train, curves


def _signed_residuals(checks, d):
    result = {}
    for name, angle in (("35", 35), ("45", 45), ("d", d)):
        pair = result[name] = dict(angle_deg=angle)
        for mode in "AB":
            by_sign = pair[mode] = {}
            for sign, target in (("plus", angle), ("minus", -angle)):
                cells = [c for c in checks if c["angle"] == target and c["mode"] == mode]
                by_sign[sign] = dict(mean_bias=statistics.mean(c["bias"] for c in cells),
                                     max_error=max(c["max_error"] for c in cells))
            by_sign["bias_plus_minus"] = by_sign["plus"]["mean_bias"] - by_sign["minus"]["mean_bias"]
    return result


def _reference_headroom(out, data):
    for channel in OPTICAL_CHANNELS:
        if data[channel].max() >= HEADROOM and channel not in out["high_clipped_channels"]:
            out["high_clipped_channels"].append(channel)
    out["high_clipped"] = bool(out["high_clipped_channels"])


def optical_reference(r: Pilot):
    levels, grid = r.levels, r.results["L1"]
    mode = grid["b_mode"]
    nominal = grid.get("centered_nominal_signal", grid["nominal_signal"])
    scale = nominal[levels[-1]]
    out = r.results["L2"] = dict(
        qualified_reference=None, epsilon_L=EPSILON_L, bias_threshold=EPSILON_L/4,
        prediction_bound=EPSILON_L, flush_rows=2, wait_ms=150, cycles=[],
        near_extinction_floor_rows=dict(count=0, vis_3=0, ir_3=0, max_error_bound=0.),
        operational_low_clipped=False, operational_vis_low_clipped=False,
        high_clipped_channels=[], unsupported_reference_extrapolation=False)
    train, cells, out["f_cal"] = _reference_training(r)
    dark = train.iloc[2:12]
    floor = out["dark_floor"] = dark[OPTICAL_CHANNELS].max().to_dict()
    floor["ir_3"] = max(floor["ir_3"], grid["dark_ir"])
    floor["vis_3"] = max(floor["vis_3"], grid["dark_offsets"][_key(mode)],
                         grid["dark_offsets"][_key(NOMINAL)])
    _reference_headroom(out, train)
    for (angle, level), cell in cells.items():
        _check_reference_rows(out, cell, angle, level, scale)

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
    _reference_headroom(out, rows)
    checks = []
    for i, cell in enumerate(cycles):
        cycle = rows.iloc[i*4*n:(i+1)*4*n]
        level = cell["level"]
        _check_reference_rows(out, cycle, cell["angle"], level, scale)
        groups = {key: [cycle.iloc[j*n:(j+1)*n] for j, code in enumerate(cell["order"]) if code == key]
                  for key in "AB"}
        # For m>1 the scored window includes the settled tail. Cross-pair A
        # with the other nominal run to keep its visible target disjoint.
        targets = np.array([run.vis_3.iloc[2:].mean() for run in groups["A"]])
        knots = out["f_cal"][str(level)]
        lo, hi = knots["ir_support"]
        for key, group in groups.items():
            target = targets[::-1] if r.m > 1 and key == "A" else np.full(2, targets.mean())
            scored = [_first_ir_reference(run, knots, r.m)[0] for run in group]
            residual = (np.asarray(scored) - target) / scale
            first_prediction = np.interp([run.ir_3.iloc[0] for run in group],
                                         knots["ir_3"], knots["nominal_vis_3"])
            first_residual = (first_prediction - target) / scale
            tails = np.array([run.ir_3.iloc[2:].to_numpy() for run in group])
            settled = (np.interp(tails, knots["ir_3"], knots["nominal_vis_3"]) - target[:, None]) / scale
            transient = residual - settled.mean(axis=1)
            supported = knots["monotone"] and all(lo <= run.ir_3.min() <= run.ir_3.max() <= hi
                                                   for run in group)
            checks.append(dict(**cell, mode=key, first_row_errors=first_residual.tolist(),
                               observation_errors=residual.tolist(),
                               bias=float(residual.mean()), settled_bias=float(settled.mean()),
                               max_switch_transient=float(abs(transient).max()),
                               max_error=float(max(abs(residual).max(), abs(settled).max())),
                               supported=bool(supported)))
    out["held_out"] = checks
    out["signed_angle_residuals"] = _signed_residuals(checks, d)
    audits, clean = _audit_challenge(r, mode, scale, out, nominal)
    # An isolated IR failure may use the independent VIS fallback. Unsafe
    # visible readings elsewhere in the challenge invalidate that path too.
    clean = clean and not out["operational_vis_low_clipped"] and not (
        set(out["high_clipped_channels"]) - {"ir_3"})
    biases = {key: statistics.mean(c["bias"] for c in checks if c["mode"] == key) for key in "AB"}
    worst = max(max(abs(c["bias"]), abs(c["settled_bias"])) for c in checks)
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


def _reference(rows, fit, level, m=1):
    if fit["qualified_reference"] == "vis_3_symmetric_fallback":
        return _visible_reference(rows, m)
    reference, supported = _first_ir_reference(rows, fit["f_cal"][str(level)], m)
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


def optical_diagnostics(r: Pilot):
    grid, fit = r.results["L1"], r.results["L2"]
    mid, m = r.levels[1], r.m
    signal, dark = grid["T_p"], grid["dark_offsets"]["1/3"]
    d = grid["imposed_deg"]
    bound = min(d, grid["command_bound_deg"])
    offsets = {"A+": d, "A-": -d, "B": 0, "sham": 0}
    trials = []
    out = r.results["L3"] = {"trials": trials}
    fallback = fit["qualified_reference"] == "vis_3_symmetric_fallback"
    size = 2*m + 4 if fallback else m
    # Six public observations, three diagnostic probes, and four timestamp markers.
    remedies = 9*m + 4
    stride = remedies + 3*size
    for repeat, direction in enumerate((1, -1)):
        # Pack each predetermined pass. No decision depends on intermediate
        # reads, and each diagnostic still has separate aligned timestamps.
        states = r.rng.permutation(list(offsets)).tolist()
        plan, orders = [], []
        for state, following in zip(states, states[1:] + ["sham"], strict=True):
            offset = offsets[state]
            mode = grid["b_mode"] if state == "B" else NOMINAL
            plan += r.setup(mid, offset - direction*5, mode)
            p = r.center + offset
            plan += sets(pol_1=p) + [measure(4*m)]
            plan += sets(pol_2=35*direction) + [measure(m)]
            plan += sets(pol_2=0, pol_1=p + 2*direction) + [measure(m)]
            plan += sets(pol_1=p) + [measure()]
            for angle in (45, 0):
                plan += sets(pol_2=angle) + [measure(m if angle else 1)]
            plan += [measure()]
            for angle in (45, -45, 0):
                plan += sets(pol_2=angle) + [measure(m if angle else 1)]
            # Start at the aligned command, then visit both extrema, ending
            # toward the next randomized state to avoid a redundant traversal.
            actions = {"A+": -bound, "A-": bound, "B": 0}
            order = ("B", "A+", "A-") if offsets[following] > offset else ("B", "A-", "A+")
            orders.append(order)
            for label in order:
                plan += sets(pol_1=p + actions[label]) + [measure(m)]
                if fallback:
                    plan += _audit(mode, m)
        batch = r.acquire(f"diagnostics_{repeat}", plan)
        for index, state in enumerate(states):
            data = batch.iloc[index*stride:(index+1)*stride]
            public = (np.asarray(_projection(data.iloc[:6*m], m)) - dark) / signal
            trial = {"pass": repeat, "state": state, "approach": direction,
                     "first_row": (float(data.vis_3.iloc[0]) - dark) / signal,
                     "first_observation": public[0], "aligned": public[-3],
                     "aligned_history": public[:4].tolist(), "ordinary": public[4],
                     "micro": public[5], "macro_seconds": {}, "remedy_losses": {}}
            trials.append(trial)
            for name, rows in (("one_sided", data.iloc[6*m:7*m+2]),
                               ("two_sided", data.iloc[7*m+2:remedies])):
                trial[name] = ((np.asarray(_projection(rows.iloc[1:-1], m)) - dark) / signal).tolist()
                trial["macro_seconds"][name] = _duration(rows)
            # Hold the remedy target at peak mid-level transmission. Each
            # candidate action belongs to the same feasible domain in all states.
            for i, label in enumerate(orders[index]):
                flux = _reference(data.iloc[remedies+i*size:remedies+(i+1)*size], fit, mid, m)
                trial["remedy_losses"][label] = abs((flux - dark) / signal - 1)
            correct = "B" if state == "sham" else state
            losses = trial["remedy_losses"]
            trial["wrong_minus_correct"] = min(v for k, v in losses.items() if k != correct) - losses[correct]
    metrics = {key: _separation(trials, key) for key in
               ("first_row", "first_observation", "aligned", "ordinary", "micro", "one_sided", "two_sided")}
    # Compare like-signed operating moves within each pass, since their signs
    # reverse between passes. Only diagnostics have identical fixed commands.
    for key in ("ordinary", "micro"):
        metrics[key]["within_pass_min_gap"] = min(
            abs(a[key] - b[key]) for a in trials for b in trials
            if a["pass"] == b["pass"] and a["state"] != b["state"])
    costs = {name: statistics.median(t["macro_seconds"][name] for t in trials)
             for name in ("one_sided", "two_sided")}
    valid = [name for name in costs if metrics[name]["accuracy"] == 1
             and metrics[name]["min_gap"] > max(EPSILON_L, 6 * grid["noise_sd"] / signal)]
    aligned = [t["aligned"] for t in trials if t["state"] != "sham"]
    out.update(metrics=metrics, ambiguity_span=max(aligned) - min(aligned),
               dual_control_separation=metrics["micro"]["within_pass_min_gap"],
               diagnostic_seconds=costs, cheapest_primitive=min(valid, key=costs.get) if valid else None,
               remedy_loss_separation=min(t["wrong_minus_correct"] for t in trials))


# Each quarter contains two aligned and two off-axis targets. Level indices
# select low, mid, high from L0. The order is fixed before any timing data.
WORKLOAD = ((0, 1), (35, 2), (0, 0), (-35, 1),
            (0, 2), (-35, 0), (0, 1), (35, 1),
            (0, 0), (35, 1), (0, 2), (-35, 1),
            (0, 1), (-35, 2), (0, 1), (35, 0))


def _service(r, task):
    theta, level = task
    return r.delivery(r.levels[level], theta, theta)


def routine(r: Pilot):
    out = r.results.setdefault("L4", dict(workload=WORKLOAD, routine_seconds=[], q_0=1.,
                                          s_0=None, gamma_star=None, washout_s=None))
    durations = out["routine_seconds"]
    while len(durations) < 3:
        i = len(durations)
        # Initial approach and conditioning are outside the two device stamps.
        plan = r.setup(r.levels[2 if i % 2 else 0], 5 if i % 2 else -5)
        plan += sets(pol_1=r.center) + [measure()]
        for task in WORKLOAD:
            plan += _service(r, task)
        rows = r.acquire(f"routine_{i}", plan)
        if _clipped(rows):
            raise CalibrationStop("Saturated routine trace")
        durations.append(_duration(rows))
        out.setdefault("routine_vis_3", []).append(_projection(rows.iloc[1:], r.m))
    out["s_0"] = statistics.median(durations) / len(WORKLOAD)
    out["gamma_star"] = out["q_0"] / out["s_0"]


def carryover(r: Pilot):
    out = r.results["L4"]
    mid, m = r.levels[1], r.m
    challenges = out.setdefault("carryover", {})
    scale = r.results["L1"]["nominal_signal"][mid]
    fit = r.results.get("L2", {})
    fixed_ir = fit.get("qualified_reference") == "ir_3_fixed"
    out["carryover_channel"] = "ir_3_fixed" if fixed_ir else "nominal_vis_3"
    histories = {"hot": [wait(500), measure(m)]}
    for direction in (-1, 1):
        probe = []
        for angle in (45, -45, 45, -45):
            probe += sets(pol_2=angle * direction) + [measure(m)]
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
            rows = r.acquire(f"reset_{seconds}_{name}", plan + [wait(seconds*1000), measure(n)])
            before, after = rows.iloc[1:n+1], rows.iloc[-n:]
            if fixed_ir:
                anchor = statistics.mean(_reference(before.iloc[i:i+m], fit, mid, m)
                                         for i in range(0, n, m))
                next_delivery = _reference(after, fit, mid, m)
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
    """Compare identical deliveries under real K=1 and K=4 feedback boundaries."""
    levels, m = r.levels, r.m
    fit, out = r.results["L2"], r.results["L4"]
    fallback = fit["qualified_reference"] == "vis_3_symmetric_fallback"
    paired = out["paired_trial"] = {}
    start = r.adapter.clock()
    for k in r.rng.permutation([1, 4]).tolist():
        begin = r.adapter.clock()
        setup = r.setup(levels[1]) + [wait(1000*(out["washout_s"] or 6)), measure()]
        r.acquire(f"paired_setup_{k}", setup)
        public, private = [], []
        for i in range(0, 4, k):
            plan = []
            for task in WORKLOAD[i:i+k]:
                plan += _service(r, task)
                if fallback:
                    plan += _audit(NOMINAL, m)
            rows = r.acquire(f"paired_K{k}_{i}", plan)
            stride = 2*m + 4 if fallback else m
            batch = []
            for j, (_, level) in enumerate(WORKLOAD[i:i+k]):
                delivery = rows.iloc[j*stride:(j+1)*stride]
                batch.extend(_projection(delivery.iloc[:m], m))
                private.append(_reference(delivery, fit, levels[level], m))
            public.append(batch)
        r.acquire(f"paired_restore_{k}", r.setup(levels[1]) + [measure()])
        paired[k] = dict(wall_s=r.adapter.clock() - begin, public_batches=public,
                         private_reference=private)
    out["paired_wall_s"] = r.adapter.clock() - start
    out["p1_planning"] = dict(options={"A": 12000, "B": 13200, "C": 9600},
                              light_seconds_per_session=240, joint_power_lcb_required=.80,
                              selection="pending independent power and high-quantile billing review")


def optical_timing(r: Pilot):
    routine(r)
    carryover(r)
    if r.results.get("L2", {}).get("qualified_reference"):
        paired_timing(r)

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


def _ready(results, block):
    if results.get("wallet_reconciled") is False:
        return False
    if block is None:
        return True
    if results.get("calibration_revision") in DC_REVISIONS:
        return False
    if block in ("L0", "L1", "L2"):
        l0 = results.get("L0", {})
        if not (l0.get("clock_valid") is True and l0.get("qualified") is True
                and isinstance(l0.get("levels"), list) and len(l0["levels"]) == 3
                and l0.get("selected_spectrum") in (*RGB, "white")):
            return False
        if block == "L0":
            return True
        # Reject checkpoints that only recorded signed measurements without testing them.
        grid = results.get("L1", {})
        verified = grid.get("signed_fault_verification", {})
        levels = results.get("recipes") or l0["levels"]
        if ("pol_1_center_deg" not in grid or not grid.get("b_mode")
                or verified.get("passed") is not True
                or set(map(str, verified)) != {"passed", *map(str, levels)}):
            return False
    key = {"L1": "b_mode", "L2": "qualified_reference",
           "W0": "matched", "W1": "ready"}[block]
    return bool(results.get(block, {}).get(key))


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


def _run_blocks(r, light, wind, selected):
    result = r.results
    for block in selected:
        if block == "Reserve":
            _reserve(r, light, selected)
            continue
        prereq = REQUIRES.get(block)
        if not _ready(result, prereq):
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
             f"L0 ready = {result['l0_ready']}.",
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
                        ("L2", ("qualified_reference", "max_conditional_bias", "operational_low_clipped",
                                "high_clipped", "unsupported_reference_extrapolation")),
                        ("L3", ("cheapest_primitive", "dual_control_separation", "remedy_loss_separation")),
                        ("L4", ("s_0", "gamma_star", "washout_s", "paired_wall_s")),
                        ("W0", ("matched", "reason")), ("W1", ("complete_pairs",))):
        if block in result:
            lines.append(f"- {block} " + ", ".join(f"{k} = {result[block].get(k)}" for k in keys))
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


def run_pilot(out_dir, *, mode="dry-run", light_chamber_id=None, wind_chamber_id=None,
              credentials_file=None, blocks=None, max_credits=1000, queue=False,
              confirm_live=False, seed=20261218, adapter=None, budget_ceiling_usd=None,
              parent_dir: Path | None = None, global_budget_file: Path | None = None,
              calibration_revision=CALIBRATION_REVISION, frames_per_observation: int = 1,
              full_detector_grid: bool = False, recipes=None):
    """Run one capped pilot. A live account is accessed only after explicit opt-in."""
    guard = CreditGuard(max_credits, calibration_revision=calibration_revision)
    if type(frames_per_observation) is not int or frames_per_observation not in (1, 4, 6, 9):
        raise ValueError("frames_per_observation must be 1, 4, 6 or 9")
    if recipes is not None:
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
    if not live and adapter is not None and not isinstance(adapter, MockChamberAdapter):
        raise ValueError("Dry-run requires an offline mock adapter")
    light = light_chamber_id or "mock-light-mk2"
    wind = wind_chamber_id if live or guard.dc else wind_chamber_id or "mock-wind-mk2"
    allowed = QUEUE_BLOCKS if queue else tuple(CAPS)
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
        if guard.dc:
            provenance = _dc_provenance(guard, live, light)
        if "L1" in previous:
            if (frames_per_observation != previous.get("frames_per_observation", 1)
                    or recipes is not None and recipes != previous.get("recipes")):
                raise ValueError("Cannot change the observation unit or recipes after L1")
            recipes = previous.get("recipes")
            full_detector_grid = previous.get("full_detector_grid", False)
        for name in selected:
            if (name in ("L1", "L2", "L3", "L4") and "L0" not in selected
                    and not _ready(previous, "L0")):
                raise CalibrationStop(f"L0 did not qualify for {name}")
            prereq = REQUIRES.get(name)
            if prereq and prereq not in selected and not _ready(previous, prereq):
                raise ValueError(f"Missing qualified prerequisite {prereq} for {name}")
        prior_reserved, prior_delta = guard.committed, guard.wallet_delta
        custody = Custody(out_dir)
        result = dict(protocol=PROTOCOL_ID, mode=mode, status="interrupted", queue=queue, **guard.lineage,
                      output_dir=str(custody.root), selected=selected, max_credits=max_credits,
                      reserved_credits=0, credits_spent=None if live else 0, blocks={}, skipped={},
                      reserve={"redirected_wind_seconds": guard.redirect}, caps={"L0": DC_CAP} if guard.dc else CAPS,
                      wind_feasibility_screen=_wind_screen(), budget_ceiling_usd=budget_ceiling_usd,
                      seed_commitment=_sha(str(seed).encode()), epsilon_L=EPSILON_L,
                      frames_per_observation=frames_per_observation, recipes=recipes,
                      full_detector_grid=full_detector_grid,
                      design=dict(workload=[list(task) for task in WORKLOAD],
                                  headroom=HEADROOM, reference_bias=EPSILON_L/4,
                                  washout_bias=EPSILON_L/4, pressure_match_pa=_MATCH_PA,
                                  cleanup_margin_s=guard.cleanup_margin),
                      software=dict(python=platform.python_version(), causalchamber=version("causalchamber"),
                                    numpy=np.__version__, pandas=pd.__version__, scipy=version("scipy"),
                                    runner_sha256=_sha(Path(__file__).read_bytes())))
        if guard.dc:
            result.update(provenance_inherited=provenance, automatic_retries=0, l0_ready=False,
                          L0_DC=dict(acquisition_status="interrupted", screen_qualified=False,
                                     headroom_clipped=False, headroom_violations=[]))
            result["software"]["dc_screen_sha256"] = _sha(Path(__file__).with_name("dc_screen.py").read_bytes())
        if not live:
            if adapter is None:
                adapter = MockChamberAdapter(seed=seed)
            if parent_dir:
                adapter.resume_wallet(guard.lineage["starting_wallet_credits"] - guard.totals()["global_net_spent"])
            result["mock"] = {k: getattr(adapter, k) for k in
                              ("hardware_profile", "cv", "cadence_s", "theta_0_deg", "ir_theta_0_deg",
                               "k_vis", "k_ir", "slowdown", "ir_drift", "switch_transient", "wind_mismatch",
                               "startup_s", "request_latency_s", "pre_opening_s", "custody_s",
                               "motor_s_per_deg", "led_deadband", "first_row_deficit",
                               "clip_channel", "clip_threshold_u", "clip_spectrum", "incomplete_reply_on",
                               "dc_255_noise_scale", "clip_on", "clip_recipe")}
        custody.log("plan", **result)
        if previous:
            # Reuse only measurements from this same budget and hardware. Never
            # carry over the previous run's accounting, status or attempt ledger.
            result.update({b: previous[b] for b in ACTIONS if b in previous})
            if "session_boot_s" in previous:
                result["session_boot_s"] = previous["session_boot_s"]
            result["resumed_from"] = guard.state["calibration"]
            custody.log("resume", calibration=result["resumed_from"],
                        sha256=guard.state["calibration_sha256"], reserved=prior_reserved)
        before = runner = None
        try:
            if live:
                adapter = LiveChamberAdapter(credentials_file)
            before = adapter.wallet()
            # If this directory later becomes a parent, a resumed preflight
            # already reflects prior debits. Retain the original balance.
            result.setdefault("starting_wallet_credits", previous.get("starting_wallet_credits", before))
            guard.check_wallet(before, guard.available(selected[0]))
            custody.log("preflight", credits=before, recent_transactions=len(adapter.transactions()))
            runner = Pilot(adapter, guard, custody, result, seed, queue, budget_ceiling_usd)
            _run_blocks(runner, light, wind, selected)
        except (Exception, KeyboardInterrupt) as exc:
            # Raw provider exceptions may contain authentication or download data.
            result.update(status="interrupted", interruption=type(exc).__name__)
            custody.log("interrupted", reason=result["interruption"])
            if not live and not isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            result["acquisition_status"] = result["status"]
            result["reserved_credits"] = guard.committed - prior_reserved
            result["cumulative_reserved_credits"] = guard.committed
            if before is not None:
                try:
                    delta = before - adapter.wallet()
                    result["wallet_delta"] = delta
                    valid_delta = 0 <= delta <= result["reserved_credits"]
                    if valid_delta:
                        guard.wallet_delta = prior_delta + delta
                    result["credits_spent"] = delta if live else 0
                    result["wallet_reconciled"] = valid_delta and delta == sum(
                        entry.get("wallet_delta", 0) for b in result["blocks"].values()
                        for entry in b["attempts"])
                    custody.log("reconciled", delta=delta, matched=result["wallet_reconciled"],
                                recent_transactions=len(adapter.transactions()))
                except Exception:
                    result["wallet_reconciled"] = False
                    custody.log("wallet_unavailable")
                # Keep the last good checkpoint for audit, but prevent its reuse
                # if this invocation left the generation's wallet unresolved.
                guard.state["wallet_reconciled"] = result["wallet_reconciled"]
                if not result["wallet_reconciled"]:
                    result["status"] = "interrupted"
                    result.setdefault("interruption", "WalletReconciliationFailed")
            promotable = result["status"] != "interrupted" and result.get("wallet_reconciled") is True
            result["l0_ready"] = promotable and _ready(result, "L0")
            result["cumulative_wallet_delta"] = guard.wallet_delta
            result.update(guard.totals())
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
