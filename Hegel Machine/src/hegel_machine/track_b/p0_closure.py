"""Turn 17 offline evidence index and fourth-request counterfactuals.

The sealed registries carry absolute paths. Bind their original bytes, but
resolve *only* the pinned basenames under the caller's local evidence roots.
This module has no lab, transport, credential or production runner dependency.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from .protocol import PROTOCOL_ID

_WORKTREE = Path(__file__).resolve().parents[4]
_DATA = (_WORKTREE.parent.parent if _WORKTREE.parent.name == ".worktrees" else _WORKTREE) / "data"
PILOT_DIR = _WORKTREE / "workflow/02_p0_pilot"
ARCHIVE_DIR = _DATA / "track_b_live_archive"
C3_V5_ARCHIVE_DIR = _DATA / "track_b_live_archive_c3_v5"
CHILD_DIR = "live_lt_aeon_dlpv_c3_v5"
EXECUTED_COMMIT = "9fe0e0449e286bed916072be1c88a1cb517233c6"
SESSION_ID = "e8456f6d-97d7-4191-b90d-ba064cb2cce1"
CALIBRATION_SHA256 = "42601e624febb2dc471a931c41360794c51c33eac2a727c2a11f7d031e5aaaff"
RUNNER_SHA256 = "6931979a69ee045879ed0d21b3ea1c78ca9fd869ab6e873227575bc9d05c57bd"
REGISTRY_SHA256 = "6118e8730661c80eb57d8ba0f777dbc68e40f54db1e78e81c5cc3626af3774c6"
PRE_CHILD_REGISTRY_SHA256 = "0807f00b43d34e536fca15a0dcc62e414e22a0cafc91490f8545f34a40c12e23"
_REGISTRY = "pilot_global_budget.json"
_STATE = "pilot_budget_state.json"
_MANIFEST = "pilot_custody_manifest.json"
_CALIBRATION = "pilot_calibration.json"
_EVENTS = "events.jsonl"
_RUNNER = "Hegel Machine/src/hegel_machine/track_b/remote_pilot.py"
# Completed ancestors are pinned by the registry. These interrupted
# generations have no manifest_sha256 field in that registry.
_INTERRUPTED_MANIFESTS = {
    "live_lt_aeon_dlpv_dc_v1": "26013cec7a173fe0bb4263d1dc0a3009e558f03ff543abda5b29011bee9b2525",
    "live_lt_aeon_dlpv_dc_v1_1": "317a0ae5f8682c8d42ac24c678a6b45d1464679e6e544325e74737dc8554c630",
    CHILD_DIR: "78dcba3aa0929bf0993e78de6a0197522c55a20714534a674abf0de881aa89a1",
}
_CERTIFICATES = {
    "l1": ("c3_v1_l1_cert_v1.json", "cd429480da778ace309574f0ab75c90f0d7836a25e8ba209b2c674ce79e83503"),
    "l2": ("c3_v2_l2_cert_v1.json", "31cfda14285f779ce698f9ab12338dc8ed94ed65e47068b2742ff6e2c1a479ce"),
    "transfer": ("c3_v3_l2_transfer_cert_v1.json", "73bd4d91c3ecaa2cc42938fc72c8d1abec9833014a4e051a6926a2ae8dc3330c"),
}


def _digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _read(path: Path, digest: str, mirror: Path | None = None) -> bytes:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid evidence file {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    if mirror is not None:
        copy = mirror / path.name
        if mirror.is_symlink() or copy.is_symlink() or not copy.is_file() or copy.samefile(path):
            raise ValueError(f"Missing or invalid independent mirror of {path.name}")
        if copy.read_bytes() != raw:
            raise ValueError(f"Archive mismatch for {path.name}")
    return raw


def _runner_source_status(snapshot):
    """Check source bytes independently of the runner hash in the sealed calibration."""
    if snapshot is not None:
        _read(Path(snapshot), RUNNER_SHA256)
        return "verified_snapshot"
    missing = "unverified_missing_git_object"
    if not re.fullmatch(r"[0-9a-f]{40}", EXECUTED_COMMIT):
        return missing
    # Disable every transport even on Git releases predating GIT_NO_LAZY_FETCH.
    # Ignore replace refs and ambient repository overrides. Never hash the working copy.
    env = dict(PATH=os.environ.get("PATH", os.defpath), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
    try:
        blob = subprocess.run(
            ["git", "cat-file", "blob", f"{EXECUTED_COMMIT}:{_RUNNER}"],
            cwd=_WORKTREE, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return missing
    if blob.returncode:
        return missing
    if hashlib.sha256(blob.stdout).hexdigest() != RUNNER_SHA256:
        raise ValueError("SHA-256 mismatch for the executed runner Git blob")
    return "verified_git_blob"


def _archive(root: Path, pilot_dir: Path) -> Path | None:
    if not root.exists() and not root.is_symlink():
        return None
    if root.is_symlink() or root.resolve().is_relative_to(pilot_dir.resolve()):
        raise ValueError("Require a separate archive outside pilot evidence")
    if not root.is_dir():
        raise ValueError("Invalid archive directory")
    return root


def _certificates(pilot_dir, archive, child):
    result = {}
    for key, (name, sha) in _CERTIFICATES.items():
        cert = json.loads(_read(pilot_dir / "certificates" / name, sha,
                                archive / "certificates" if archive else None))
        canonical = cert.pop("certificate_sha256")
        if (canonical != _digest(cert) or canonical != child[f"{key}_certificate_sha256"]
                or cert["protocol"] != PROTOCOL_ID):
            raise ValueError(f"Invalid {key} certificate")
        result[key] = dict(file=name, file_sha256=sha, certificate_sha256=canonical,
                           version=cert["certificate_version"])
    return result


def _generations(pilot_dir, registry, archive, child_archive):
    records = {}
    child = session = None
    verified = 0
    for original, entry in registry["generations"].items():
        name = Path(original).name
        if name in records:
            raise ValueError("Duplicate generation")
        root = pilot_dir / name
        source = child_archive if name == CHILD_DIR else archive
        mirror = source / name if source else None
        manifest_sha = entry.get("manifest_sha256") or _INTERRUPTED_MANIFESTS[name]
        manifest = json.loads(_read(root / _MANIFEST, manifest_sha, mirror))
        state = json.loads(_read(root / _STATE, entry["state_sha256"], mirror))
        files = manifest["sha256"]
        expected = {*files, _MANIFEST, _STATE}
        for directory in (root, mirror):
            if directory and {f.name for f in directory.iterdir()} != expected:
                raise ValueError(f"Unexpected file set in {name}")
        cal = json.loads(_read(root / _CALIBRATION, files[_CALIBRATION], mirror))
        if name == CHILD_DIR:
            child = cal
        for filename, digest in files.items():
            if filename == _CALIBRATION:
                continue
            data = _read(root / filename, digest, mirror)
            if filename == _EVENTS and name == CHILD_DIR:
                session, = (e for e in map(json.loads, data.splitlines()) if e["event"] == "session")
        if mirror:
            verified += len(files)
        if (any(d["protocol"] != PROTOCOL_ID or d["mode"] != "live" for d in (state, manifest, cal))
                or cal["status"] != manifest["status"] or state["light"] != "lt-aeon-dlpv"
                or any(entry[k] != state[k] or state[k] != cal[k] for k in ("reserved_credits", "wallet_delta"))):
            raise ValueError(f"Inconsistent generation {name}")
        parent = Path(cal["parent_dir"]).name if "parent_dir" in cal else None
        if parent and (parent not in records or records[parent]["manifest_sha256"] != cal["parent_manifest_sha256"]
                       or "parent_state_sha256" in cal and records[parent]["state_sha256"] != cal["parent_state_sha256"]):
            raise ValueError(f"Invalid parent of {name}")
        records[name] = dict(entry, manifest_sha256=manifest_sha, file_count=len(files),
                             status=cal["status"], acquisition_status=cal.get("acquisition_status"),
                             parent=parent, calibration_sha256=files[_CALIBRATION])
    if (len(records) != 10 or child is None or session is None
            or records[CHILD_DIR]["calibration_sha256"] != CALIBRATION_SHA256
            or sum(r["file_count"] for r in records.values()) != 68):
        raise ValueError("Wrong P0 lineage or manifest coverage")
    return records, verified, child, session


def _accounting(registry, records, child):
    gross = sum(r["reserved_credits"] for r in records.values())
    net = sum(r["wallet_delta"] for r in records.values())
    refunds = sum(records[k]["reserved_credits"] - records[k]["wallet_delta"]
                  for k in _INTERRUPTED_MANIFESTS if k != CHILD_DIR)
    bill = child["L4A"]["billing"]
    if not (gross == registry["global_gross_reserved"] == registry["global_gross_ceiling"]
            == child["global_gross_reserved"] == 1000
            and net == registry["global_net_spent"] == child["global_net_spent"] == 516
            and refunds == child["provider_reset_refunded_credits"] == 120
            and gross - refunds == child["effective_gross_reserved"] == 880
            and child["wallet_reconciled"] and bill["matched"]
            and bill["charge"] == 130 and bill["refund"] == 76
            and bill["charge"] - bill["refund"] == bill["debit"] == child["wallet_delta"] == 54
            and child["prior_wallet_spent"] == 462 and child["prior_wallet_spent"] + bill["debit"] == net
            and bill["wallet_before"] == 538
            and bill["wallet_before"] - bill["debit"] == child["starting_wallet_credits"] - net
            == bill["wallet_after"] == 484):
        raise ValueError("Unbalanced P0 accounting")
    return dict(global_gross_reserved=gross, global_net_spent=net, remaining_p0_gross=0,
                provider_reset_refunded_credits=refunds, reset_refunds_audit_only=True,
                effective_gross_reserved=gross - refunds, wallet_balance_reference=bill["wallet_after"],
                prior_wallet_spent=child["prior_wallet_spent"], billing=bill)


def build_p0_closure(pilot_dir=PILOT_DIR, *, archive_dir=None, c3_v5_archive_dir=None,
                     runner_snapshot_path=None) -> dict:
    """Check all available copies. Missing archives never count as verification."""
    root = Path(pilot_dir)
    archive = _archive(ARCHIVE_DIR if archive_dir is None else Path(archive_dir), root)
    child_archive = _archive(C3_V5_ARCHIVE_DIR if c3_v5_archive_dir is None else Path(c3_v5_archive_dir), root)
    ledger = json.loads(_read(root / _REGISTRY, REGISTRY_SHA256, child_archive))
    if archive:
        previous = json.loads(_read(archive / _REGISTRY, PRE_CHILD_REGISTRY_SHA256))
        # The child reservation filled in the direct parent's manifest digest.
        before = dict(previous["generations"])
        parent = next(reversed(before))
        before[parent] = dict(before[parent], manifest_sha256=ledger["generations"][parent]["manifest_sha256"])
        if before != {k: v for k, v in ledger["generations"].items() if Path(k).name != CHILD_DIR}:
            raise ValueError("Parent registry changed")
    records, verified, cal, session = _generations(root, ledger, archive, child_archive)
    certificates = _certificates(root, archive, cal)
    l1, l2, l3, l4a = cal["l1_certificate_summary"], cal["l2_certificate_summary"], cal["L3"], cal["L4A"]
    preview = l4a["lambda_preview"]
    if (session["session_id"] != SESSION_ID or l4a["billing"]["session_id"] != SESSION_ID
            or (session["chamber_id"], session["config"], session["config_version"]) != ("lt-aeon-dlpv", "standard", "1.1")
            or cal["software"]["runner_sha256"] != RUNNER_SHA256):
        raise ValueError("Wrong executed P0 configuration")
    if (records["live_lt_aeon_dlpv_c3_v1"]["acquisition_status"] != "partial"
            or not l1["ready_L1"] or l1["total_raw_frames"] != 248
            or l2["original_gate_passed"] or cal["l2_ready"] or cal["L2"]["qualified_reference"] is not None
            or cal["c3_v3_entry_check_passed"] or not l3["l3_qualified"] or l3["authorized_illumination"] != "B255"
            or cal["status"] != "interrupted" or cal["acquisition_status"] != "partial"
            or cal["calibration_status"] != "engineering_only" or not l4a["engineering_data_eligible"]
            or cal["l4a_status"] != "incomplete" or l4a["washout_s"] is not None or cal["reset_design"] != "pending_review"
            or cal["paired_timing_acquired"] or cal["l4_full_complete"] or cal["qualified_for_p1"]):
        raise ValueError("P0 historical qualification or acquisition flags changed")
    runner_status = _runner_source_status(runner_snapshot_path)
    return dict(
        version="p0_optical_closure_v1", protocol=PROTOCOL_ID, executed_commit=EXECUTED_COMMIT,
        p0_frozen=True, chamber_id=session["chamber_id"], config=session["config"],
        config_version=session["config_version"], session_id=SESSION_ID, software=cal["software"],
        codebase_version=session["codebase_version"], runner_sha256=RUNNER_SHA256,
        runner_source_verified=runner_status in ("verified_git_blob", "verified_snapshot"),
        runner_source_verification_status=runner_status,
        calibration_sha256=CALIBRATION_SHA256, pilot_global_budget_sha256=REGISTRY_SHA256,
        pre_child_registry_sha256=PRE_CHILD_REGISTRY_SHA256, generations=records, certificates=certificates,
        manifest_file_count=68, verified_file_count=verified, archive_custody_verified=verified == 68,
        archive_verification_status="verified" if verified == 68 else "unverified_missing_archive",
        L1=dict(original_acquisition_status=records["live_lt_aeon_dlpv_c3_v1"]["acquisition_status"],
                total_raw_frames=l1["total_raw_frames"], offline_certified=l1["ready_L1"],
                certificate=certificates["l1"]["file"]),
        L2=dict(original_gate_passed=l2["original_gate_passed"], qualified_reference=cal["L2"]["qualified_reference"]),
        l2_ready=cal["l2_ready"], c3_v3_entry_check_passed=cal["c3_v3_entry_check_passed"],
        L3=dict(revision="C3-v4", authorized_illumination=l3["authorized_illumination"],
                l3_qualified=l3["l3_qualified"], calibration_status=l3["calibration_status"]),
        calibration_revision=cal["calibration_revision"], status=cal["status"], acquisition_status=cal["acquisition_status"],
        l4a_status=cal["l4a_status"], washout_s=l4a["washout_s"], reset_design=cal["reset_design"],
        paired_timing_acquired=cal["paired_timing_acquired"], l4_full_complete=cal["l4_full_complete"],
        qualified_for_p1=cal["qualified_for_p1"], calibration_status=cal["calibration_status"],
        engineering_data_eligible=l4a["engineering_data_eligible"], interruption=cal["interruption"],
        attribution="unattributed_provider_error", automatic_retries=cal["automatic_retries"],
        engineering_constants=dict(
            s_0=l4a["s_0"], gamma_star=l4a["gamma_star"], s_base=preview["service_time_consistency"]["s_base"],
            motion_s_per_deg=cal["provenance_inherited"]["motion_s_per_deg"], diagnostic_seconds=l3["diagnostic_seconds"],
            delta_ell_phys=preview["delta_ell_phys"], delta_ell_observed=preview["delta_ell_observed"]),
        **_accounting(ledger, records, cal),
    )


def build_inactive_p1_ledger() -> dict:
    return dict(version="p1_budget_ledger_inactive_v1", protocol=PROTOCOL_ID, status="inactive",
                authorized_reservations=0, max_gross_credits=0, p0_gross_transfer_allowed=False,
                wallet_balance_reference=484, wallet_balance_grants_spending_authority=False)


def validate_inactive_p1_ledger(ledger, *, p0_gross_transfer=0, reservation=0) -> None:
    """Validate an audit record. There is no activation or debit path."""
    if _digest(ledger) != _digest(build_inactive_p1_ledger()) or p0_gross_transfer != 0 or reservation != 0:
        raise ValueError("P0 is frozen and the inactive P1 ledger permits no reservations")


# The fixture digest covers the baseline and stressed timing inputs too.
_FIXTURE = _WORKTREE / "Hegel Machine/tests/test_track_b_l4a_fixture.json"
_FIXTURE_SHA256 = "274f42fe942e746608ec82831b30273aacbbdbaf02b48eda98a502c3913bb763"
_OPERATIONS_SHA256 = "ba95d665e1331700934d7b333d8aa284817ae17ddd0e7e61b6333c0dda6e7a5a"


def _price_request(ops, initial, timing, histories):
    """Replay the Turn 15 estimator. All row and operation indices are zero-based."""
    positions = initial.copy()
    wire, waits, response_indices, windows = [], [], [], []
    frames = sets = moves = programmed_ms = 0
    travel = 0.
    changed = False
    baseline, stressed = timing["request_s"], timing["stress_request_s"]
    for i, (kind, *args) in enumerate(ops):
        if kind == "set":
            name, value = args
            wire.append(f"SET,{name},{float(value)}")
            baseline += timing["per_set_s"]
            stressed += timing["per_set_s"]
            if name in positions:
                distance = abs(value - positions[name])
                motion = timing["motion_s_per_degree"] * distance
                baseline += motion + timing["extra_motor_set_s"]
                stressed += motion * timing["stress_motion_factor"] + timing["extra_motor_set_s"]
                travel += distance
                positions[name] = value
                moves += 1
            sets += 1
            changed = True
        elif kind == "wait":
            wire.append(f"WAIT,{args[0]}")
            waits.append([frames, args[0]])
            programmed_ms += args[0]
            baseline += args[0] / 1000
            stressed += args[0] / 1000
        elif kind == "measure":
            n, = args
            wire.append(f"MSR,{n},0")
            first = timing["intervention_frame_s" if changed else "frame_s"]
            response_indices.append(dict(operation=i, first_row=frames, end_exclusive=frames + n,
                                         cumulative_wait_ms=programmed_ms, baseline_first_row_s=baseline + first,
                                         stressed_first_row_s=stressed + first,
                                         positions=positions.copy()))
            seconds = first + (n - 1) * timing["frame_s"]
            baseline += seconds
            stressed += seconds
            if n == 4:
                start = frames
            elif n == 3:
                windows.append(dict(history=histories[len(windows)], start_inclusive=start, end_exclusive=frames + 3,
                                    baseline_rows=list(range(start + 1, start + 4)),
                                    history_rows=list(range(start + 4, frames)), first_return_row=frames,
                                    descriptive_extra_rows=[frames + 1, frames + 2]))
            frames += n
            changed = False
        else:
            raise ValueError("Unknown operation")
    if len(windows) != len(histories):
        raise ValueError("Incomplete carryover history")
    return dict(operation_count=len(ops), set_count=sets, measure_count=len(response_indices),
                planned_frames=frames, polarizer_set_count=moves, wait_count=len(waits),
                programmed_wait_s=programmed_ms / 1000, waits_before_row_ms=waits,
                wait_operation_indices=[i for i, op in enumerate(ops) if op[0] == "wait"],
                initial_motor_positions=initial, final_motor_positions=positions, travel_deg=travel,
                response_indices=response_indices, score_windows=windows, wire=wire,
                operations_sha256=_digest(ops), plan_digest=_digest(wire), baseline_s=baseline, stressed_s=stressed)


def price_wait_variants(pilot_dir=PILOT_DIR, *, fixture_path=_FIXTURE) -> dict:
    """Reproduce the unanswered dispatch and price timing changes, without submission.

    The historical ba95… hash binds internal commands. plan_digest binds
    rendered wire strings, including the MSR delay and float representation.
    """
    fixture = json.loads(_read(Path(fixture_path), _FIXTURE_SHA256))
    root = Path(pilot_dir) / CHILD_DIR
    manifest = json.loads(_read(root / _MANIFEST, _INTERRUPTED_MANIFESTS[CHILD_DIR]))
    raw = _read(root / _EVENTS, manifest["sha256"][_EVENTS])
    dispatches = [e for e in map(json.loads, raw.splitlines()) if e["event"] == "dispatch"]
    original = fixture["plans"][3]
    ops = original["operations"]
    timing = fixture["timing"]
    histories = [w["history"] for w in fixture["carryover_windows"]]
    # Each intact history ends with its own three return frames.
    ends = [i + 1 for i, op in enumerate(ops) if op == ["measure", 3]]
    splits = [ops[first:last] for first, last in zip([0] + ends[:-1], ends, strict=True)]
    variants = {
        "original": [ops],
        "split_500ms_waits": [[part for op in ops for part in
                               ([["wait", 500], ["wait", 500]] if op == ["wait", 1000] else [op])]],
        "no_recovery_waits": [[op for op in ops if op != ["wait", 1000]]],
        "zero_waits": [[op for op in ops if op[0] != "wait"]],
        "five_single_history_splits": splits,
    }
    results = {}
    for name, batches in variants.items():
        initial = original["initial_motor_positions"]
        requests = []
        split = len(batches) > 1
        for i, batch in enumerate(batches):
            request = _price_request(batch, initial, timing, [histories[i]] if split else histories)
            initial = request["final_motor_positions"]
            requests.append(request)
        totals = {key: sum(r[key] for r in requests) for key in (
            "operation_count", "planned_frames", "set_count", "measure_count", "wait_count",
            "programmed_wait_s", "baseline_s", "stressed_s", "travel_deg")}
        results[name] = dict(
            **totals, request_count=len(requests), requests=requests,
            operations_sha256=_digest(batches) if split else requests[0]["operations_sha256"],
            plan_digest=_digest([r["wire"] for r in requests]) if split else requests[0]["plan_digest"],
            hot_challenge_altered=name == "zero_waits", inter_history_timing_changed=split,
            added_request_overhead_s=(len(requests) - 1) * timing["request_s"],
            added_stressed_request_overhead_s=(len(requests) - 1) * timing["stress_request_s"],
        )
    replay = results["original"]["requests"][0]
    if (len(dispatches) != 4 or dispatches[3]["label"] != "carryover_1s_packed"
            or dispatches[3]["instructions"] != replay["wire"] or replay["operations_sha256"] != _OPERATIONS_SHA256
            or replay["score_windows"] != fixture["carryover_windows"]
            or replay["waits_before_row_ms"] != original["waits_before_row_ms"]
            or replay["final_motor_positions"] != original["final_motor_positions"]
            or not math.isclose(replay["baseline_s"], original["estimate_s"], rel_tol=1e-12)
            or not math.isclose(replay["stressed_s"], original["stress_estimate_s"], rel_tol=1e-12)):
        raise ValueError("Fourth-request replay disagrees with sealed evidence or Turn 15 fixture")
    results["original"]["attribution"] = "unattributed_provider_error"
    return results
