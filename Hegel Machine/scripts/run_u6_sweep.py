#!/usr/bin/env python3
"""Multi-worker, resumable, single-threaded-BLAS sweep runner for Hegel Machine U6
(`U6_FROZEN_SPEC_v6`).

Supports:
  --mode dev          : Track-A u6_v6_development diagnostic sweep
                        (672 primary 6-arm runs across 7 conditions x 16 lineages x 6 arms
                         + 64 dev-only GraphDisabled_Diag ablation runs on DH_P1/DH_P2 = 736 total)
  --mode conf_track_a : LOCKED Track-A u6_v6_confirmation_track_a sweep
                        (48 lineages x 7 conditions x 6 arms = 2,016 runs, 42 cells)
  --mode conf_track_b : LOCKED Track-B u6_v6_confirmation_track_b sweep
                        (24 lineages x 4 conditions x 6 arms = 576 runs, 24 cells)

Confirmation modes (--mode conf_track_a / conf_track_b) are HARD-BLOCKED unless:
  1. APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST and APPROVED_GO_U6CONF_V6_FREEZE_TOKEN are pinned
     directly in tracked `scripts/run_u6_sweep.py` after dual Codex + 6 Pro Max GO_U6CONF_V6
     sign-off (binding BOTH confirmation namespaces with distinct master_key_id_sha256,
     absolute canonical_out_dir, external absolute canonical_lock_dir, runtime_pin, and hashes);
  2. --confirm-locked-authorized, --go-u6conf-token (authenticating freeze_token + live HEAD +
     sweep_script_sha256), and --master-root-hex-file (external 32-byte OS CSPRNG secret outside
     the Git worktree/repo) are supplied, and --out-dir equals the manifest's absolute canonical_out_dir;
  3. Pinned 16/16 V6 G0 receipts strictly verify all 16 named checks (outer & detail passed is True),
     manifest_sha256, mandatory u6_src_tree_sha256, commit-typed g0_code_sha, and zero diff.
"""

from __future__ import annotations

import os

# Pin single-threaded BLAS BEFORE importing NumPy/SciPy (mandatory OpenBLAS safety rule)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Hard-locked V6 confirmation freeze bindings. BOTH remain None (and the freeze manifest JSON
# does not exist) until dual Codex + 6 Pro Max GO_U6CONF_V6 approves the simultaneous freeze;
# while locked, conf_track_a & conf_track_b are unconditionally REFUSED.
APPROVED_GO_U6CONF_V6_FREEZE_TOKEN: Optional[str] = None
APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST: Optional[Dict[str, Any]] = None
REQUIRED_FORMAL_P_IN_MC_DRAWS: int = 4096

EXPECTED_16_G0_CHECK_KEYS: Tuple[str, ...] = (
    "1_hidden_truth_invariance",
    "2_domain_and_var_renaming_equivariance",
    "3_future_probe_and_assess_row_isolation",
    "4_tree_equals_flat_semantic_and_coding",
    "5_empty_prior_recovers_noprior",
    "6_quarantine_epoch_and_anti_reuse",
    "7_bit_level_kraft_codec_and_rejections",
    "8_seed_and_digest_disjointness_vs_u4_u5",
    "9_correspondence_and_certified_false_prior_enclosures",
    "10_zero_magic_constants_static_audit",
    "11_revocation_truncation_and_cert_controls",
    "12_synthetic_gate_evaluator_fixtures",
    "13_single_lineage_6arm_fair_budget_smoke",
    "14_closed_179_catalog_and_noprior_strength",
    "15_v6_zero_leakage_codec_and_e4",
    "16_v6_6arm_selector_separation_and_metering",
)

import numpy as np
import scipy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hegel_machine.cognition.checkpoint_storage import write_text_incrementally
from hegel_machine.u6.u6_benchmark_worlds import (
    V6StreamKeyRing,
    build_v6_track_a_lineage,
    build_v6_track_b_lineage,
)
from hegel_machine.u6.u6_gate_evaluator import (
    compute_cell_certification_metrics,
    evaluate_v6_track_a_gates,
    evaluate_v6_track_b_gates,
    paired_t_summary,
)
from hegel_machine.u6.u6_manifest import (
    U6_ALL_ARMS,
    U6_SPEC_VERSION,
    U6_V6_CONF_TRACK_A_N,
    U6_V6_CONF_TRACK_B_N,
    U6_V6_DEV_DIAG_ARMS,
    U6_V6_DEV_DIAG_CONDITIONS,
    U6_V6_DEV_N,
    U6_V6_NS_CONF_TRACK_A,
    U6_V6_NS_CONF_TRACK_B,
    U6_V6_NS_DEVELOPMENT,
    U6_V6_TRACK_A_CONDITIONS,
    U6_V6_TRACK_B_CONDITIONS,
    manifest_sha256,
)
from hegel_machine.u6.u6_runner import run_single_lineage_arm


def _u6_src_tree_sha256() -> str:
    """Compute canonical SHA-256 over all executable Python files in src/hegel_machine/u6/."""
    h = hashlib.sha256()
    u6_dir = SRC_DIR / "hegel_machine" / "u6"
    for path in sorted(u6_dir.glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _sweep_script_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _current_runtime_pin() -> Dict[str, str]:
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
        "openblas_num_threads": str(os.environ.get("OPENBLAS_NUM_THREADS", "")),
    }


def _fsync_parent_dir(path: Path) -> None:
    """Fsync parent directory so atomic renames and newly created files survive host power loss."""
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_text(path: Path, text: str) -> None:
    """Crash-safe atomic write via shared cognition.checkpoint_storage + parent directory fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_incrementally(path, text)
    _fsync_parent_dir(path)


def _is_hex_sha(val: Any, length: int) -> bool:
    return isinstance(val, str) and len(val) == length and all(c in "0123456789abcdef" for c in val)


def _git_forbidden_secret_roots(project_root: Path) -> Tuple[Path, ...]:
    """Return actual Git worktree toplevel, common-dir checkout root, and project root."""
    roots: List[Path] = [project_root.resolve()]
    for cmd in (["git", "rev-parse", "--show-toplevel"], ["git", "rev-parse", "--git-common-dir"]):
        res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True, check=True, timeout=15)
        raw = res.stdout.strip()
        if raw:
            p = Path(raw)
            if not p.is_absolute():
                p = (project_root / p).resolve()
            else:
                p = p.resolve()
            roots.append(p)
            if cmd[-1] == "--git-common-dir":
                roots.append(p.parent.resolve())
    # Deduplicate preserving order
    out: List[Path] = []
    for r in roots:
        if r not in out:
            out.append(r)
    return tuple(out)


def _path_is_inside_any(target: Path, roots: Sequence[Path]) -> Optional[Path]:
    resolved = target.resolve()
    for root in roots:
        r_res = root.resolve()
        if resolved == r_res or r_res in resolved.parents:
            return r_res
    return None


def compute_freeze_manifest_sha256(manifest_obj: Dict[str, Any]) -> str:
    """Canonical SHA-256 authenticating EVERY field of APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST."""
    canon = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(f"u6_v6_conf_freeze_manifest_v2|{canon}".encode("utf-8")).hexdigest()


def compute_cli_execution_token(freeze_token: str, git_head: str, sweep_sha: str) -> str:
    """Canonical CLI launch token authenticating freeze_token + live git HEAD + sweep script SHA."""
    payload = f"u6_v6_conf_exec_v2|{freeze_token}|{git_head}|{sweep_sha}"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _validate_canonical_abs_path(raw: Any, label: str) -> Path:
    """Reject relative paths, '..'/'.', pseudo-filesystems (/proc, /dev, /sys), and ANY symlink
    component so two checkouts or working directories can NEVER alias one string to two paths!"""
    if not isinstance(raw, str) or not raw.strip():
        raise SystemExit(f"REFUSED: {label} must be a non-empty canonical absolute path string!")
    norm = os.path.normpath(raw)
    if norm != raw or not os.path.isabs(raw):
        raise SystemExit(f"REFUSED: {label}={raw!r} MUST be a normalized canonical absolute path!")
    if raw in ("/proc", "/dev", "/sys") or raw.startswith(("/proc/", "/dev/", "/sys/")):
        raise SystemExit(f"REFUSED: {label}={raw!r} uses forbidden pseudo-filesystem path!")
    p = Path(raw)
    for anc in (p, *p.parents):
        if anc.is_symlink():
            raise SystemExit(f"REFUSED: {label}={raw!r} contains symlink component {anc}!")
    resolved = p.resolve()
    if str(resolved) != raw:
        raise SystemExit(f"REFUSED: {label}={raw!r} resolves to {resolved}, not itself!")
    return resolved


def verify_g0_receipts(
    g0_path: Path,
    project_root: Path,
    cur_manifest_sha: str,
    cur_src_tree_sha: str,
) -> Dict[str, Any]:
    """Strictly verify pinned 16/16 V6 G0 receipts (exact spec_version, boolean `is True` on
    aggregate + outer & inner detail with structured evidence on all 16 checks, matching
    manifest_sha256, mandatory u6_src_tree_sha256, commit-typed g0_code_sha strictly prior to
    the committed HEAD receipt blob, exact HEAD Git blob match, and zero diff vs g0_code_sha)."""
    if not g0_path.exists():
        return {"passed": False, "reason": "g0_receipts_missing", "g0_code_sha": "", "g0_sha256": None}
    raw_bytes = g0_path.read_bytes()
    g0_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"passed": False, "reason": f"g0_json_invalid:{exc}", "g0_code_sha": "", "g0_sha256": g0_sha}
    if not isinstance(data, dict):
        return {"passed": False, "reason": "g0_not_object", "g0_code_sha": "", "g0_sha256": g0_sha}
    if data.get("spec_version") != U6_SPEC_VERSION:
        return {"passed": False, "reason": f"spec_version_mismatch:{data.get('spec_version')!r}", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    if data.get("all_16_passed") is not True:
        return {"passed": False, "reason": "all_16_passed_not_strict_true", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    checks = data.get("checks")
    if not isinstance(checks, dict):
        return {"passed": False, "reason": "checks_not_dict", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    if set(checks.keys()) != set(EXPECTED_16_G0_CHECK_KEYS):
        return {"passed": False, "reason": "checks_key_set_mismatch", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    for key in EXPECTED_16_G0_CHECK_KEYS:
        entry = checks.get(key)
        if not isinstance(entry, dict) or entry.get("passed") is not True:
            return {"passed": False, "reason": f"check_not_strict_true:{key}", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
        if not isinstance(entry.get("elapsed_sec"), (int, float)) or isinstance(entry.get("elapsed_sec"), bool):
            return {"passed": False, "reason": f"check_missing_elapsed_sec:{key}", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
        detail = entry.get("detail")
        if not isinstance(detail, dict) or detail.get("passed") is not True or len(detail) < 2:
            return {"passed": False, "reason": f"check_detail_not_strict_true:{key}", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    if data.get("passed_count") != len(EXPECTED_16_G0_CHECK_KEYS) or data.get("total_checks") != len(EXPECTED_16_G0_CHECK_KEYS):
        return {"passed": False, "reason": "check_counts_mismatch", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    if data.get("manifest_sha256") != cur_manifest_sha:
        return {"passed": False, "reason": "manifest_sha256_mismatch", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    if data.get("u6_src_tree_sha256") != cur_src_tree_sha:
        return {"passed": False, "reason": "u6_src_tree_sha256_missing_or_mismatch", "g0_code_sha": str(data.get("git_head_sha") or ""), "g0_sha256": g0_sha}
    g0_code_sha = data.get("git_head_sha")
    if not _is_hex_sha(g0_code_sha, 40):
        return {"passed": False, "reason": "invalid_g0_git_head_sha", "g0_code_sha": str(g0_code_sha or ""), "g0_sha256": g0_sha}
    obj_type_res = subprocess.run(
        ["git", "cat-file", "-t", g0_code_sha],
        cwd=str(project_root), capture_output=True, text=True, timeout=15,
    )
    if obj_type_res.returncode != 0 or obj_type_res.stdout.strip() != "commit":
        return {"passed": False, "reason": f"g0_git_head_sha_not_commit:{obj_type_res.stdout.strip()}", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    # Verify on-disk receipt bytes match the committed Git HEAD blob exactly AND g0_code_sha is strictly prior!
    try:
        top_res = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(project_root), capture_output=True, text=True, check=True, timeout=15,
        )
        repo_top = Path(top_res.stdout.strip()).resolve()
        rel_g0 = g0_path.resolve().relative_to(repo_top).as_posix()
    except (ValueError, subprocess.SubprocessError):
        return {"passed": False, "reason": "g0_receipts_outside_repo", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    head_blob_res = subprocess.run(
        ["git", "cat-file", "-p", f"HEAD:{rel_g0}"],
        cwd=str(project_root), capture_output=True, timeout=15,
    )
    if head_blob_res.returncode != 0 or head_blob_res.stdout != raw_bytes:
        return {"passed": False, "reason": "g0_receipts_not_committed_head_blob", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    anc_res = subprocess.run(
        ["git", "merge-base", "--is-ancestor", g0_code_sha, "HEAD"],
        cwd=str(project_root), capture_output=True, text=True, timeout=15,
    )
    if anc_res.returncode != 0:
        return {"passed": False, "reason": "g0_code_sha_not_ancestor_of_head", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    # Code pin MUST strictly precede the receipt commit (g0_code_sha cannot contain the exact same receipt blob!)
    code_blob_res = subprocess.run(
        ["git", "cat-file", "-p", f"{g0_code_sha}:{rel_g0}"],
        cwd=str(project_root), capture_output=True, timeout=15,
    )
    if code_blob_res.returncode == 0 and code_blob_res.stdout == raw_bytes:
        return {"passed": False, "reason": "g0_code_sha_equals_receipt_commit", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    diff_res = subprocess.run(
        ["git", "diff", "--name-only", g0_code_sha, "--", "src/hegel_machine/u6/"],
        cwd=str(project_root), capture_output=True, text=True, timeout=15,
    )
    if diff_res.returncode != 0:
        return {"passed": False, "reason": f"git_diff_failed:{diff_res.stderr.strip()}", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    if diff_res.stdout.strip():
        return {"passed": False, "reason": f"u6_src_differs_from_g0_code_sha:{diff_res.stdout.strip()}", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}
    return {"passed": True, "reason": "ok", "g0_code_sha": g0_code_sha, "g0_sha256": g0_sha}


def validate_confirmation_freeze(
    *,
    mode: str,
    namespace: str,
    requested_out_dir: Path,
    cli_token: str,
    root_commitment: str,
    master_key_id: str,
    git_head: str,
    src_tree_sha: str,
    sweep_sha: str,
    cur_manifest_sha: str,
    runtime_pin: Dict[str, str],
    g0_verif: Dict[str, Any],
    project_root: Path,
    approved_token: Optional[str] = None,
    approved_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate tracked inline simultaneous dual-namespace GO_U6CONF_V6 freeze manifest & full
    authenticated execution identity (manifest SHA + live HEAD + sweep script SHA + distinct
    master_key_id_sha256 + external absolute canonical_lock_dir & canonical_out_dir)."""
    eff_token = APPROVED_GO_U6CONF_V6_FREEZE_TOKEN if approved_token is None else approved_token
    manifest_obj: Optional[Dict[str, Any]] = (
        APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST if approved_manifest is None else approved_manifest
    )
    if eff_token is None or manifest_obj is None:
        raise SystemExit(
            f"REFUSED: --mode {mode} is HARD-LOCKED "
            "(APPROVED_GO_U6CONF_V6_FREEZE_TOKEN / APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST is None pending dual GO_U6CONF_V6)."
        )
    if not isinstance(manifest_obj, dict):
        raise SystemExit("REFUSED: APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST must be a dict!")
    if not g0_verif.get("passed"):
        raise SystemExit(f"REFUSED: pinned 16/16 V6 G0 receipts invalid ({g0_verif.get('reason')})!")

    # Authenticate ENTIRE manifest object against pinned APPROVED_GO_U6CONF_V6_FREEZE_TOKEN
    # and authenticate (freeze_token + live git HEAD + live sweep_script_sha256) via --go-u6conf-token!
    manifest_sha = compute_freeze_manifest_sha256(manifest_obj)
    if manifest_sha != eff_token:
        raise SystemExit("REFUSED: APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST digest != APPROVED_GO_U6CONF_V6_FREEZE_TOKEN!")
    if not _is_hex_sha(git_head, 40):
        raise SystemExit("REFUSED: invalid live git_head SHA!")
    expected_cli_token = compute_cli_execution_token(eff_token, git_head, sweep_sha)
    if cli_token.strip() != expected_cli_token:
        raise SystemExit(
            "REFUSED: --go-u6conf-token does not authenticate (APPROVED_GO_U6CONF_V6_FREEZE_TOKEN, live HEAD, sweep_script_sha256)!"
        )

    namespaces_map = manifest_obj.get("namespaces")
    if not isinstance(namespaces_map, dict) or set(namespaces_map.keys()) != {U6_V6_NS_CONF_TRACK_A, U6_V6_NS_CONF_TRACK_B}:
        raise SystemExit(
            "REFUSED: freeze manifest must simultaneously bind BOTH u6_v6_confirmation_track_a and u6_v6_confirmation_track_b!"
        )
    ns_a = namespaces_map[U6_V6_NS_CONF_TRACK_A]
    ns_b = namespaces_map[U6_V6_NS_CONF_TRACK_B]
    for ns_k, ns_entry in ((U6_V6_NS_CONF_TRACK_A, ns_a), (U6_V6_NS_CONF_TRACK_B, ns_b)):
        if not isinstance(ns_entry, dict) or not _is_hex_sha(ns_entry.get("root_commitment_sha256"), 64):
            raise SystemExit(f"REFUSED: invalid root_commitment_sha256 in freeze manifest for {ns_k}!")
        if not _is_hex_sha(ns_entry.get("master_key_id_sha256"), 64):
            raise SystemExit(f"REFUSED: invalid master_key_id_sha256 in freeze manifest for {ns_k}!")
        _validate_canonical_abs_path(ns_entry.get("canonical_out_dir"), f"canonical_out_dir[{ns_k}]")
    # Cryptographically prove Track A and Track B use DISTINCT 32-byte master secrets (namespace-independent key id!)
    if ns_a["master_key_id_sha256"] == ns_b["master_key_id_sha256"]:
        raise SystemExit("REFUSED: Track A and Track B share the same master secret (identical master_key_id_sha256)!")
    if ns_a["root_commitment_sha256"] == ns_b["root_commitment_sha256"]:
        raise SystemExit("REFUSED: Track A and Track B confirmation root commitments MUST be distinct!")

    canon_a = _validate_canonical_abs_path(ns_a["canonical_out_dir"], "canonical_out_dir[track_a]")
    canon_b = _validate_canonical_abs_path(ns_b["canonical_out_dir"], "canonical_out_dir[track_b]")
    if canon_a == canon_b:
        raise SystemExit("REFUSED: Track A and Track B canonical_out_dir MUST be distinct!")

    canonical_lock_dir = _validate_canonical_abs_path(manifest_obj.get("canonical_lock_dir"), "canonical_lock_dir")
    forbidden_roots = _git_forbidden_secret_roots(project_root)
    if _path_is_inside_any(canonical_lock_dir, forbidden_roots) is not None:
        raise SystemExit(f"REFUSED: canonical_lock_dir {canonical_lock_dir} MUST live outside any Git checkout/worktree!")

    # Bind exact parent commit of the freeze commit (`approved_parent_commit_sha == git rev-parse HEAD^`)
    # and require `git diff --name-only HEAD^..HEAD` to touch ONLY `scripts/run_u6_sweep.py`!
    approved_parent = manifest_obj.get("approved_parent_commit_sha")
    if not _is_hex_sha(approved_parent, 40):
        raise SystemExit("REFUSED: freeze manifest missing valid 40-hex approved_parent_commit_sha!")
    parent_res = subprocess.run(
        ["git", "rev-parse", f"{git_head}^"],
        cwd=str(project_root), capture_output=True, text=True, timeout=15,
    )
    if parent_res.returncode != 0 or parent_res.stdout.strip() != approved_parent:
        raise SystemExit(
            f"REFUSED: live HEAD parent ({parent_res.stdout.strip()!r}) != approved_parent_commit_sha ({approved_parent!r})!"
        )
    diff_parent = subprocess.run(
        ["git", "diff", "--name-only", f"{approved_parent}..{git_head}"],
        cwd=str(project_root), capture_output=True, text=True, check=True, timeout=15,
    ).stdout.splitlines()
    changed_in_freeze = [p.strip() for p in diff_parent if p.strip()]
    if not changed_in_freeze or any(not p.endswith("scripts/run_u6_sweep.py") for p in changed_in_freeze):
        raise SystemExit(
            f"REFUSED: freeze commit {git_head} must modify ONLY scripts/run_u6_sweep.py relative to {approved_parent}; got {changed_in_freeze}"
        )

    g0_code_sha = str(g0_verif["g0_code_sha"])
    g0_sha = str(g0_verif["g0_sha256"])
    for field_name, live_val in (
        ("g0_code_sha", g0_code_sha),
        ("u6_src_tree_sha256", src_tree_sha),
        ("g0_receipts_sha256", g0_sha),
        ("manifest_sha256", cur_manifest_sha),
    ):
        if manifest_obj.get(field_name) != live_val:
            raise SystemExit(f"REFUSED: freeze manifest {field_name} mismatch!")
    if manifest_obj.get("runtime_pin") != runtime_pin:
        raise SystemExit(f"REFUSED: live runtime_pin {runtime_pin} != freeze manifest {manifest_obj.get('runtime_pin')}!")

    # Verify clean tracked execution paths and commit-typed live HEAD
    head_type = subprocess.run(
        ["git", "cat-file", "-t", git_head],
        cwd=str(project_root), capture_output=True, text=True, timeout=15,
    )
    if head_type.returncode != 0 or head_type.stdout.strip() != "commit":
        raise SystemExit(f"REFUSED: live HEAD {git_head} is not a Git commit!")
    status_res = subprocess.run(
        ["git", "status", "--porcelain", "--", "src/", "scripts/", "workflow/02_implementation/"],
        cwd=str(project_root), capture_output=True, text=True, check=True, timeout=15,
    )
    if status_res.stdout.strip():
        raise SystemExit(f"REFUSED: uncommitted modifications in tracked execution paths:\n{status_res.stdout.strip()}")

    active_ns = namespaces_map[namespace]
    other_ns = ns_b if namespace == U6_V6_NS_CONF_TRACK_A else ns_a
    if active_ns["root_commitment_sha256"] != root_commitment:
        raise SystemExit(f"REFUSED: external master secret root_commitment does not match freeze manifest for {namespace}!")
    if active_ns["master_key_id_sha256"] != master_key_id:
        raise SystemExit(f"REFUSED: external master secret master_key_id_sha256 does not match freeze manifest for {namespace}!")
    if other_ns["master_key_id_sha256"] == master_key_id:
        raise SystemExit(f"REFUSED: external master secret duplicates the other confirmation namespace's master secret!")

    canonical_out_dir = Path(active_ns["canonical_out_dir"]).resolve()
    if requested_out_dir.resolve() != canonical_out_dir:
        raise SystemExit(
            f"REFUSED: --out-dir {requested_out_dir.resolve()} != freeze-bound absolute canonical_out_dir {canonical_out_dir}!"
        )

    return {
        "freeze_token": eff_token,
        "cli_execution_token": expected_cli_token,
        "freeze_manifest_sha256": manifest_sha,
        "canonical_out_dir": canonical_out_dir,
        "canonical_lock_dir": canonical_lock_dir,
    }


def acquire_confirmation_attempt_slot(
    attempt_path: Path,
    attempt_identity: Dict[str, Any],
) -> Dict[str, Any]:
    """Bind one confirmation namespace + freeze identity to ONE durable one-shot attempt record.
    Permanently blocks restarts once 'completed' or 'aborted'; allows crash-resume ONLY if exact
    execution identity and canonical_out_dir match an in-progress 'running' attempt."""
    if attempt_path.exists():
        rec = json.loads(attempt_path.read_text(encoding="utf-8"))
        status = rec.get("status")
        if status == "completed":
            raise SystemExit(
                f"REFUSED: one-shot confirmation already COMPLETED at {attempt_path} "
                f"(summary_sha256={rec.get('summary_sha256')})!"
            )
        if status == "aborted":
            raise SystemExit(
                f"REFUSED: one-shot confirmation attempt was ABORTED at {attempt_path} "
                f"(error={rec.get('error')}); fresh restart is forbidden!"
            )
        if status != "running":
            raise SystemExit(f"REFUSED: unknown confirmation attempt status={status!r} in {attempt_path}!")
        if rec.get("identity") != attempt_identity:
            raise SystemExit(
                f"REFUSED: existing running attempt in {attempt_path} has different execution identity!"
            )
        return rec

    new_rec = {
        "status": "running",
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "identity": attempt_identity,
    }
    _atomic_write_text(attempt_path, json.dumps(new_rec, indent=2, sort_keys=True, allow_nan=False))
    return new_rec


def _run_world_arms(
    task: Tuple[str, str, Optional[bytes], int, str, Tuple[str, ...], bool],
) -> List[Dict[str, Any]]:
    """Build one V6 lineage world ONCE and execute the requested arms inside a single-threaded worker."""
    track, namespace, master_root_opt, lineage_idx, condition, arms_to_run, audit_formal = task
    if master_root_opt is not None:
        ring = V6StreamKeyRing.from_master_root(namespace, master_root_opt)
    else:
        ring = V6StreamKeyRing.for_public_namespace(namespace)

    if track == "track_a":
        world = build_v6_track_a_lineage(namespace, lineage_idx, condition, key_ring=ring)
    elif track == "track_b":
        world = build_v6_track_b_lineage(namespace, lineage_idx, condition, key_ring=ring)
    else:
        raise ValueError(f"Unknown track: {track}")

    records: List[Dict[str, Any]] = []
    for arm in arms_to_run:
        res = run_single_lineage_arm(world, arm, lineage_idx=lineage_idx, audit_formal_p_in=audit_formal)
        compact_tels = []
        phase_totals = {
            "phase1_solves": 0,
            "active_refit_solves": 0,
            "tier1_solves": 0,
            "prior_solves": 0,
            "phase3_solves": 0,
            "retro_solves": 0,
            "retro_cand_evals": 0,
            "retro_aux_evals": 0,
            "main_aux_evals": 0,
            "retro_targets_checked": 0,
            "retro_targets_updated": 0,
        }
        for t in res["event_telemetry"]:
            phase_totals["phase1_solves"] += int(t["phase1_solves_used"])
            phase_totals["active_refit_solves"] += int(t["active_refit_solves_used"])
            phase_totals["tier1_solves"] += int(t["tier1_solves_used"])
            phase_totals["prior_solves"] += int(t["prior_solves_used"])
            phase_totals["phase3_solves"] += int(t["phase3_solves_used"])
            phase_totals["retro_solves"] += int(t["retro_solves_used"])
            phase_totals["retro_cand_evals"] += int(t["retro_cand_evals_used"])
            phase_totals["retro_aux_evals"] += int(t["retro_aux_evals_used"])
            phase_totals["main_aux_evals"] += int(t.get("main_aux_evals_used", 0))
            phase_totals["retro_targets_checked"] += int(t["retro_targets_checked"])
            phase_totals["retro_targets_updated"] += int(t["retro_targets_updated"])
            compact_tels.append({
                "event_idx": t["event_idx"],
                "event_id": t["event_id"],
                "domain_id": t["domain_id"],
                "solves_used": t["solves_used"],
                "candidate_evals_used": t["candidate_evals_used"],
                "screen_evals_used": t["screen_evals_used"],
                "auxiliary_evals_used": t["auxiliary_evals_used"],
                "main_aux_evals_used": t.get("main_aux_evals_used", 0),
                "retro_aux_evals_used": t["retro_aux_evals_used"],
                "surrogate_fg_evals_used": t["surrogate_fg_evals_used"],
                "phase1_solves_used": t["phase1_solves_used"],
                "active_refit_solves_used": t["active_refit_solves_used"],
                "tier1_solves_used": t["tier1_solves_used"],
                "prior_solves_used": t["prior_solves_used"],
                "phase3_solves_used": t["phase3_solves_used"],
                "retro_solves_used": t["retro_solves_used"],
                "retro_cand_evals_used": t["retro_cand_evals_used"],
                "retro_targets_checked": t["retro_targets_checked"],
                "retro_targets_updated": t["retro_targets_updated"],
                "active_queries_made": t["active_queries_made"],
                "support_shifted": t["support_shifted"],
                "winner_status": t["winner_status"],
                "winner_source_kind": t["winner_source_kind"],
                "winner_type_id": t["winner_type_id"],
                "winner_l_pf_bits": t["winner_l_pf_bits"],
                "certified_closure": t["certified_closure"],
                "receipt_issued": t["receipt_issued"],
                "receipt_certified": t["receipt_certified"],
                "truncated_by_budget": t["truncated_by_budget"],
            })
        res["phase_compute_totals"] = phase_totals
        res["event_telemetry"] = compact_tels
        records.append(res)
    return records


def _ancestor_pair_diag(
    by_key: Dict[Tuple[str, str, int], Dict[str, Any]],
    conditions: Sequence[str],
    n_lineages: int,
) -> Dict[str, Any]:
    """Named-arm honest ancestor E13/TB11 diagnostic (V6 §4.1 item 2)."""
    pairs = (
        ("Tree_WP_vs_Flat_WP", "U6_Tree_WithPrior", "AdaptiveFlat_WithPrior"),
        ("Tree_WP_vs_MatchedRev_WP", "U6_Tree_WithPrior", "AdaptiveFlat_WithPrior_MatchedRevision"),
        ("Tree_NoP_vs_Flat_NoP", "U6_Tree_NoPrior", "AdaptiveFlat_NoPrior"),
        ("Tree_NoP_vs_MatchedRev_NoP", "U6_Tree_NoPrior", "AdaptiveFlat_NoPrior_MatchedRevision"),
    )
    out: Dict[str, Any] = {}
    for cond in conditions:
        out[cond] = {}
        for label, a1, a2 in pairs:
            d_u, d_lpf, d_sol, d_fg = [], [], [], []
            a1_ok = 0
            a2_ok = 0
            for i in range(n_lineages):
                ad1 = by_key[(cond, a1, i)]["ancestor_diag"]
                ad2 = by_key[(cond, a2, i)]["ancestor_diag"]
                d_u.append(float(ad1["utility"]) - float(ad2["utility"]))
                d_lpf.append(float(ad1["l_pf_bits"]) - float(ad2["l_pf_bits"]))
                d_sol.append(float(ad1["solves"]) - float(ad2["solves"]))
                d_fg.append(float(ad1["surrogate_fg"]) - float(ad2["surrogate_fg"]))
                a1_ok += int(bool(ad1["rmse_le_tol"]))
                a2_ok += int(bool(ad2["rmse_le_tol"]))
            out[cond][label] = {
                "delta_U": paired_t_summary(d_u, f"{cond}_{label}_delta_U").__dict__,
                "delta_L_pf_bits_mean": float(np.mean(d_lpf)),
                "delta_solves_mean": float(np.mean(d_sol)),
                "delta_surrogate_fg_mean": float(np.mean(d_fg)),
                "pct_RMSE_le_tol_arm1": float(a1_ok / n_lineages),
                "pct_RMSE_le_tol_arm2": float(a2_ok / n_lineages),
            }
    return out


def _cell_diag_entry(grp: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "mean_u_all": float(np.mean([r["u_all"] for r in grp])),
        "mean_u_core": float(np.mean([r["u_core"] for r in grp])),
        "mean_u_rev": float(np.mean([r["u_rev"] for r in grp])),
        "mean_delta_e05_jump": float(np.mean([r["delta_e05_jump"] for r in grp])),
        "mean_cold_start": float(np.mean([r["subset_utilities"]["cold_start_subset"] for r in grp])),
        "mean_ancestor_return": float(np.mean([r["subset_utilities"]["ancestor_return_subset"] for r in grp])),
        "total_solves": sum(int(r["compute"]["total_solves"]) for r in grp),
        "total_candidate_evals": sum(int(r["compute"]["total_candidate_evals"]) for r in grp),
        "total_screen_evals": sum(int(r["compute"]["total_screen_evals"]) for r in grp),
        "total_auxiliary_evals": sum(int(r["compute"]["total_auxiliary_evals"]) for r in grp),
        "total_main_auxiliary_evals": sum(int(r["compute"]["total_main_auxiliary_evals"]) for r in grp),
        "total_retro_auxiliary_evals": sum(int(r["compute"]["total_retro_auxiliary_evals"]) for r in grp),
        "total_retro_solves": sum(int(r["compute"]["total_retro_solves"]) for r in grp),
        "total_retro_cand_evals": sum(int(r["compute"]["total_retro_cand_evals"]) for r in grp),
        "total_surrogate_fg_evals": sum(int(r["compute"]["total_surrogate_fg_evals"]) for r in grp),
        "mean_wall_ms": float(np.mean([r["compute"]["wall_ms"] for r in grp])),
        "total_active_queries": sum(int(r["compute"]["active_queries_used"]) for r in grp),
        "phase_compute_totals": {
            k: sum(int(r["phase_compute_totals"][k]) for r in grp)
            for k in grp[0]["phase_compute_totals"]
        },
        "sibling_b_violations": sum(int(r["sibling_b_noninterference_violations"]) for r in grp),
        "contract_errors": sum(len(r["contract_errors"]) for r in grp),
        "prior_ledger_totals": {
            k: sum(int(r["prior_ledger"][k]) for r in grp)
            for k in (
                "false_relation_total",
                "false_relation_revoked",
                "false_relation_unassessed",
                "valid_prior_total",
                "valid_prior_destroyed",
                "valid_exact_total",
                "valid_exact_destroyed",
                "valid_limiting_total",
                "valid_limiting_destroyed",
                "valid_relations_total",
                "valid_relations_revoked",
            )
        },
    }


def _aggregate_v6_track_a(
    primary_runs: Sequence[Dict[str, Any]],
    dev_diag_runs: Sequence[Dict[str, Any]],
    n_lineages: int,
    allow_dev_n: bool,
    g0_all_16_passed: bool,
) -> Dict[str, Any]:
    by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    all_opps: List[Dict[str, Any]] = []
    distinct_receipts: Dict[Tuple[str, str], int] = {}
    formal_false: Dict[Tuple[str, str], int] = {}
    formal_audited: Dict[Tuple[str, str], int] = {}

    for r in primary_runs:
        cond = str(r["condition"])
        arm = str(r["arm"])
        li = int(r["lineage_idx"])
        by_key[(cond, arm, li)] = r
        all_opps.extend(r["opportunities"])
        distinct_receipts[(cond, arm)] = distinct_receipts.get((cond, arm), 0) + int(r["distinct_receipts_issued"])
        formal_false[(cond, arm)] = formal_false.get((cond, arm), 0) + int(r["formally_false_p_in_receipts"])
        formal_audited[(cond, arm)] = formal_audited.get((cond, arm), 0) + int(
            r.get("formal_p_in_audit", {}).get("certified_receipts_audited", 0)
        )

    def _m(cond: str, arm: str, i: int, field: str) -> float:
        return float(by_key[(cond, arm, i)][field])

    def _cold(cond: str, arm: str, i: int) -> float:
        return float(by_key[(cond, arm, i)]["subset_utilities"]["cold_start_subset"])

    contrasts: Dict[str, List[float]] = {
        # Family 1 (6 contrasts)
        "DH_P1_delta_prior_core": [_m("DH_P1", "U6_Tree_WithPrior", i, "u_core") - _m("DH_P1", "U6_Tree_NoPrior", i, "u_core") for i in range(n_lineages)],
        "DH_P1_delta_prior_cold_start": [_cold("DH_P1", "U6_Tree_WithPrior", i) - _cold("DH_P1", "U6_Tree_NoPrior", i) for i in range(n_lineages)],
        "DH_P2_delta_prior_core": [_m("DH_P2", "U6_Tree_WithPrior", i, "u_core") - _m("DH_P2", "U6_Tree_NoPrior", i, "u_core") for i in range(n_lineages)],
        "DH_P4_delta_prior_core": [_m("DH_P4", "U6_Tree_WithPrior", i, "u_core") - _m("DH_P4", "U6_Tree_NoPrior", i, "u_core") for i in range(n_lineages)],
        "DH_P1_delta_rev_vs_flat": [_m("DH_P1", "U6_Tree_WithPrior", i, "u_rev") - _m("DH_P1", "AdaptiveFlat_WithPrior", i, "u_rev") for i in range(n_lineages)],
        "DH_P2_delta_rev_vs_flat": [_m("DH_P2", "U6_Tree_WithPrior", i, "u_rev") - _m("DH_P2", "AdaptiveFlat_WithPrior", i, "u_rev") for i in range(n_lineages)],
        # Family 2 (4 contrasts — PRIMARY Hierarchy)
        "DH_P1_delta_hier_WP": [_m("DH_P1", "U6_Tree_WithPrior", i, "u_rev") - _m("DH_P1", "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        "DH_P1_delta_hier_NoP": [_m("DH_P1", "U6_Tree_NoPrior", i, "u_rev") - _m("DH_P1", "AdaptiveFlat_NoPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        "DH_P2_delta_hier_WP": [_m("DH_P2", "U6_Tree_WithPrior", i, "u_rev") - _m("DH_P2", "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        "DH_P4_delta_hier_WP": [_m("DH_P4", "U6_Tree_WithPrior", i, "u_rev") - _m("DH_P4", "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        # G3 non-inferiority on U_all
        "DH_P3_noninf_U_all": [_m("DH_P3", "U6_Tree_WithPrior", i, "u_all") - _m("DH_P3", "U6_Tree_NoPrior", i, "u_all") for i in range(n_lineages)],
    }
    # Family 3 (4 contrasts — Capability-Matched Hierarchy-Prior Interaction)
    for cond in ("DH_P1", "DH_P2", "DH_P3", "DH_P4"):
        contrasts[f"Gamma_hier_{cond}"] = [
            (_m(cond, "U6_Tree_WithPrior", i, "u_rev") - _m(cond, "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev"))
            - (_m(cond, "U6_Tree_NoPrior", i, "u_rev") - _m(cond, "AdaptiveFlat_NoPrior_MatchedRevision", i, "u_rev"))
            for i in range(n_lineages)
        ]
    # 9 Full-stream non-regression inequalities on U_all
    for cond in ("DH_P1", "DH_P2", "DH_P4"):
        contrasts[f"{cond}_nonreg_U_all_TreeWP_vs_MatchedWP"] = [
            _m(cond, "U6_Tree_WithPrior", i, "u_all") - _m(cond, "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_all")
            for i in range(n_lineages)
        ]
        contrasts[f"{cond}_nonreg_U_all_TreeNoP_vs_MatchedNoP"] = [
            _m(cond, "U6_Tree_NoPrior", i, "u_all") - _m(cond, "AdaptiveFlat_NoPrior_MatchedRevision", i, "u_all")
            for i in range(n_lineages)
        ]
        contrasts[f"{cond}_nonreg_U_all_TreeWP_vs_FlatWP"] = [
            _m(cond, "U6_Tree_WithPrior", i, "u_all") - _m(cond, "AdaptiveFlat_WithPrior", i, "u_all")
            for i in range(n_lineages)
        ]
    # Descriptive 2x2 boundary contrasts on U_rev
    def _hier_wp(cond: str, i: int) -> float:
        return _m(cond, "U6_Tree_WithPrior", i, "u_rev") - _m(cond, "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev")

    def _hier_nop(cond: str, i: int) -> float:
        return _m(cond, "U6_Tree_NoPrior", i, "u_rev") - _m(cond, "AdaptiveFlat_NoPrior_MatchedRevision", i, "u_rev")

    contrasts["Boundary_Load_WP"] = [_hier_wp("DH_P1", i) - _hier_wp("DL_P1", i) for i in range(n_lineages)]
    contrasts["Boundary_Load_NoP"] = [_hier_nop("DH_P1", i) - _hier_nop("DL_P1", i) for i in range(n_lineages)]
    contrasts["Boundary_EarlyOracle_WP"] = [_hier_wp("DH_P1", i) - _hier_wp("EH_P1", i) for i in range(n_lineages)]
    contrasts["Boundary_Vs_EL_WP"] = [_hier_wp("DH_P1", i) - _hier_wp("EL_P1", i) for i in range(n_lineages)]

    cell_metrics = compute_cell_certification_metrics(
        all_opps,
        distinct_receipts_by_cell=distinct_receipts,
        formally_false_p_in_by_cell=formal_false,
    )
    for (cond, arm), cnt in formal_audited.items():
        ck = f"{cond}__{arm}"
        if ck in cell_metrics:
            cell_metrics[ck]["certified_receipts_audited_formal_p_in"] = cnt

    primary_only_contract_errors = sum(len(r["contract_errors"]) for r in primary_runs)
    diag_contract_errors = sum(len(r["contract_errors"]) for r in dev_diag_runs)
    primary_contract_errors = primary_only_contract_errors + diag_contract_errors
    b1_viol_p2 = sum(int(by_key[("DH_P2", arm, i)]["sibling_b_noninterference_violations"]) for arm in U6_ALL_ARMS for i in range(n_lineages))
    b1_viol_p4 = sum(int(by_key[("DH_P4", arm, i)]["sibling_b_noninterference_violations"]) for arm in U6_ALL_ARMS for i in range(n_lineages))

    p2_twp = [by_key[("DH_P2", "U6_Tree_WithPrior", i)] for i in range(n_lineages)]
    p4_twp = [by_key[("DH_P4", "U6_Tree_WithPrior", i)] for i in range(n_lineages)]
    p3_twp = [by_key[("DH_P3", "U6_Tree_WithPrior", i)] for i in range(n_lineages)]
    p3_tnp = [by_key[("DH_P3", "U6_Tree_NoPrior", i)] for i in range(n_lineages)]

    p3_solves_twp = sum(int(r["compute"]["total_solves"]) for r in p3_twp)
    p3_solves_tnp = sum(int(r["compute"]["total_solves"]) for r in p3_tnp)
    p3_evals_twp = sum(int(r["compute"]["total_candidate_evals"]) for r in p3_twp)
    p3_evals_tnp = sum(int(r["compute"]["total_candidate_evals"]) for r in p3_tnp)
    p3_solves_ratio: Optional[float] = float(p3_solves_twp / p3_solves_tnp) if p3_solves_tnp > 0 else None
    p3_evals_ratio: Optional[float] = float(p3_evals_twp / p3_evals_tnp) if p3_evals_tnp > 0 else None

    payload = {
        "g0_all_16_passed": g0_all_16_passed is True,
        "primary_contract_errors": primary_contract_errors,
        "primary_only_contract_errors": primary_only_contract_errors,
        "diag_contract_errors": diag_contract_errors,
        "allow_dev_n": bool(allow_dev_n),
        "expected_n": n_lineages,
        "contrasts": contrasts,
        "cell_cert_metrics": cell_metrics,
        "b1_noninterference_violations_all_6_arms_p2": b1_viol_p2,
        "b1_noninterference_violations_all_6_arms_p4": b1_viol_p4,
        "dh_p2_false_rel_revoked": sum(int(r["prior_ledger"]["false_relation_revoked"]) for r in p2_twp),
        "dh_p2_false_rel_total": sum(int(r["prior_ledger"]["false_relation_total"]) for r in p2_twp),
        "dh_p2_valid_prior_destroyed": sum(int(r["prior_ledger"]["valid_prior_destroyed"]) for r in p2_twp),
        "dh_p2_valid_prior_total": sum(int(r["prior_ledger"]["valid_prior_total"]) for r in p2_twp),
        "dh_p4_false_rel_revoked": sum(int(r["prior_ledger"]["false_relation_revoked"]) for r in p4_twp),
        "dh_p4_false_rel_total": sum(int(r["prior_ledger"]["false_relation_total"]) for r in p4_twp),
        "dh_p4_valid_prior_destroyed": sum(int(r["prior_ledger"]["valid_prior_destroyed"]) for r in p4_twp),
        "dh_p4_valid_prior_total": sum(int(r["prior_ledger"]["valid_prior_total"]) for r in p4_twp),
        "dh_p3_solves_ratio": p3_solves_ratio,
        "dh_p3_evals_ratio": p3_evals_ratio,
    }
    gate_eval = evaluate_v6_track_a_gates(payload)

    cell_diagnostics = {
        f"{cond}__{arm}": _cell_diag_entry([by_key[(cond, arm, i)] for i in range(n_lineages)])
        for cond in U6_V6_TRACK_A_CONDITIONS
        for arm in U6_ALL_ARMS
    }

    # Separate dev-only GraphDisabled_Diag ablation ledger (never contaminates confirmation multiplicity!)
    dev_ablation: Optional[Dict[str, Any]] = None
    if dev_diag_runs:
        diag_by_key = {(str(r["condition"]), str(r["arm"]), int(r["lineage_idx"])): r for r in dev_diag_runs}
        diag_cells = {
            f"{cond}__{arm}": _cell_diag_entry([diag_by_key[(cond, arm, i)] for i in range(n_lineages)])
            for cond in U6_V6_DEV_DIAG_CONDITIONS
            for arm in U6_V6_DEV_DIAG_ARMS
        }
        diag_contrasts: Dict[str, Any] = {}
        for cond in U6_V6_DEV_DIAG_CONDITIONS:
            for suffix, tree_arm, diag_arm, match_arm in (
                ("WP", "U6_Tree_WithPrior", "U6_Tree_WithPrior_GraphDisabled_Diag", "AdaptiveFlat_WithPrior_MatchedRevision"),
                ("NoP", "U6_Tree_NoPrior", "U6_Tree_NoPrior_GraphDisabled_Diag", "AdaptiveFlat_NoPrior_MatchedRevision"),
            ):
                d_tree_vs_gd = [
                    float(by_key[(cond, tree_arm, i)]["u_rev"]) - float(diag_by_key[(cond, diag_arm, i)]["u_rev"])
                    for i in range(n_lineages)
                ]
                d_gd_vs_match = [
                    float(diag_by_key[(cond, diag_arm, i)]["u_rev"]) - float(by_key[(cond, match_arm, i)]["u_rev"])
                    for i in range(n_lineages)
                ]
                diag_contrasts[f"{cond}_Tree_vs_GraphDisabled_{suffix}_u_rev"] = paired_t_summary(
                    d_tree_vs_gd, f"{cond}_Tree_vs_GraphDisabled_{suffix}_u_rev"
                ).__dict__
                diag_contrasts[f"{cond}_GraphDisabled_vs_MatchedRev_{suffix}_u_rev"] = paired_t_summary(
                    d_gd_vs_match, f"{cond}_GraphDisabled_vs_MatchedRev_{suffix}_u_rev"
                ).__dict__
        dev_ablation = {
            "total_diag_runs": len(dev_diag_runs),
            "diag_contract_errors": sum(len(r["contract_errors"]) for r in dev_diag_runs),
            "diag_cells": diag_cells,
            "causal_attribution_contrasts": diag_contrasts,
        }

    return {
        "gate_evaluation": gate_eval,
        "gate_payload_scalars": {k: v for k, v in payload.items() if k not in ("contrasts", "cell_cert_metrics")},
        "cell_cert_metrics": cell_metrics,
        "cell_diagnostics": cell_diagnostics,
        "ancestor_e13_diagnostics": _ancestor_pair_diag(by_key, U6_V6_TRACK_A_CONDITIONS, n_lineages),
        "dev_graph_disabled_ablation": dev_ablation,
        "contrasts_raw": contrasts,
    }


def _aggregate_v6_track_b(
    runs: Sequence[Dict[str, Any]],
    n_lineages: int,
    g0_all_16_passed: bool,
) -> Dict[str, Any]:
    by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    all_opps: List[Dict[str, Any]] = []
    distinct_receipts: Dict[Tuple[str, str], int] = {}
    formal_false: Dict[Tuple[str, str], int] = {}
    formal_audited: Dict[Tuple[str, str], int] = {}

    for r in runs:
        cond = str(r["condition"])
        arm = str(r["arm"])
        li = int(r["lineage_idx"])
        by_key[(cond, arm, li)] = r
        all_opps.extend(r["opportunities"])
        distinct_receipts[(cond, arm)] = distinct_receipts.get((cond, arm), 0) + int(r["distinct_receipts_issued"])
        formal_false[(cond, arm)] = formal_false.get((cond, arm), 0) + int(r["formally_false_p_in_receipts"])
        formal_audited[(cond, arm)] = formal_audited.get((cond, arm), 0) + int(
            r.get("formal_p_in_audit", {}).get("certified_receipts_audited", 0)
        )

    def _m(cond: str, arm: str, i: int, field: str) -> float:
        return float(by_key[(cond, arm, i)][field])

    contrasts: Dict[str, List[float]] = {
        "TB_DH_P1_delta_prior_core": [_m("TB_DH_P1", "U6_Tree_WithPrior", i, "u_core") - _m("TB_DH_P1", "U6_Tree_NoPrior", i, "u_core") for i in range(n_lineages)],
        "TB_DH_P1_delta_rev_vs_flat": [_m("TB_DH_P1", "U6_Tree_WithPrior", i, "u_rev") - _m("TB_DH_P1", "AdaptiveFlat_WithPrior", i, "u_rev") for i in range(n_lineages)],
        "TB_DH_P1_delta_hier_WP": [_m("TB_DH_P1", "U6_Tree_WithPrior", i, "u_rev") - _m("TB_DH_P1", "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        "TB_DH_P2_delta_hier_WP": [_m("TB_DH_P2", "U6_Tree_WithPrior", i, "u_rev") - _m("TB_DH_P2", "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_rev") for i in range(n_lineages)],
        "TB_DH_P3_noninf_U_all": [_m("TB_DH_P3", "U6_Tree_WithPrior", i, "u_all") - _m("TB_DH_P3", "U6_Tree_NoPrior", i, "u_all") for i in range(n_lineages)],
    }
    for cond in ("TB_DH_P1", "TB_DH_P2"):
        contrasts[f"{cond}_nonreg_U_all_TreeWP_vs_MatchedWP"] = [
            _m(cond, "U6_Tree_WithPrior", i, "u_all") - _m(cond, "AdaptiveFlat_WithPrior_MatchedRevision", i, "u_all")
            for i in range(n_lineages)
        ]
        contrasts[f"{cond}_nonreg_U_all_TreeNoP_vs_MatchedNoP"] = [
            _m(cond, "U6_Tree_NoPrior", i, "u_all") - _m(cond, "AdaptiveFlat_NoPrior_MatchedRevision", i, "u_all")
            for i in range(n_lineages)
        ]
        contrasts[f"{cond}_nonreg_U_all_TreeWP_vs_FlatWP"] = [
            _m(cond, "U6_Tree_WithPrior", i, "u_all") - _m(cond, "AdaptiveFlat_WithPrior", i, "u_all")
            for i in range(n_lineages)
        ]

    cell_metrics = compute_cell_certification_metrics(
        all_opps,
        distinct_receipts_by_cell=distinct_receipts,
        formally_false_p_in_by_cell=formal_false,
    )
    for (cond, arm), cnt in formal_audited.items():
        ck = f"{cond}__{arm}"
        if ck in cell_metrics:
            cell_metrics[ck]["certified_receipts_audited_formal_p_in"] = cnt

    tb_p2_twp = [by_key[("TB_DH_P2", "U6_Tree_WithPrior", i)] for i in range(n_lineages)]
    tb_p3_twp = [by_key[("TB_DH_P3", "U6_Tree_WithPrior", i)] for i in range(n_lineages)]
    tb_p3_tnp = [by_key[("TB_DH_P3", "U6_Tree_NoPrior", i)] for i in range(n_lineages)]
    s_twp = sum(int(r["compute"]["total_solves"]) for r in tb_p3_twp)
    s_tnp = sum(int(r["compute"]["total_solves"]) for r in tb_p3_tnp)
    e_twp = sum(int(r["compute"]["total_candidate_evals"]) for r in tb_p3_twp)
    e_tnp = sum(int(r["compute"]["total_candidate_evals"]) for r in tb_p3_tnp)

    payload = {
        "g0_all_16_passed": g0_all_16_passed is True,
        "primary_contract_errors": sum(len(r["contract_errors"]) for r in runs),
        "expected_n": n_lineages,
        "contrasts": contrasts,
        "cell_cert_metrics": cell_metrics,
        "b1_noninterference_violations_all_6_arms_tb_p2": sum(
            int(by_key[("TB_DH_P2", arm, i)]["sibling_b_noninterference_violations"])
            for arm in U6_ALL_ARMS for i in range(n_lineages)
        ),
        "tb_dh_p2_false_rel_revoked": sum(int(r["prior_ledger"]["false_relation_revoked"]) for r in tb_p2_twp),
        "tb_dh_p2_false_rel_total": sum(int(r["prior_ledger"]["false_relation_total"]) for r in tb_p2_twp),
        "tb_dh_p2_valid_prior_destroyed": sum(int(r["prior_ledger"]["valid_prior_destroyed"]) for r in tb_p2_twp),
        "tb_dh_p2_valid_prior_total": sum(int(r["prior_ledger"]["valid_prior_total"]) for r in tb_p2_twp),
        "tb_dh_p3_solves_ratio": float(s_twp / s_tnp) if s_tnp > 0 else None,
        "tb_dh_p3_evals_ratio": float(e_twp / e_tnp) if e_tnp > 0 else None,
    }
    gate_eval = evaluate_v6_track_b_gates(payload)
    cell_diagnostics = {
        f"{cond}__{arm}": _cell_diag_entry([by_key[(cond, arm, i)] for i in range(n_lineages)])
        for cond in U6_V6_TRACK_B_CONDITIONS
        for arm in U6_ALL_ARMS
    }
    return {
        "gate_evaluation": gate_eval,
        "gate_payload_scalars": {k: v for k, v in payload.items() if k not in ("contrasts", "cell_cert_metrics")},
        "cell_cert_metrics": cell_metrics,
        "cell_diagnostics": cell_diagnostics,
        "ancestor_tb11_diagnostics": _ancestor_pair_diag(by_key, U6_V6_TRACK_B_CONDITIONS, n_lineages),
        "contrasts_raw": contrasts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Hegel Machine U6 V6 sweeps cleanly with resumable checkpoints.")
    parser.add_argument("--mode", choices=("dev", "conf_track_a", "conf_track_b"), required=True)
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoint JSONL & summary JSON.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (single-threaded BLAS each).")
    parser.add_argument("--confirm-locked-authorized", action="store_true", help="Required safety flag for V6 conf sweeps.")
    parser.add_argument(
        "--go-u6conf-token",
        default="",
        help="Exact freeze binding '<code_sha>:<u6_src_tree_sha256>:<manifest_sha256>:<root_commitment_sha256>'.",
    )
    parser.add_argument(
        "--master-root-hex-file",
        default="",
        help="Path (outside Git) to 64-hex-char (32-byte) OS CSPRNG confirmation master root secret.",
    )
    parser.add_argument("--no-formal-p-in", action="store_true", help="Disable 4096-draw formal p_in MC audit (FORBIDDEN on conf!).")
    args = parser.parse_args()

    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True, timeout=15
    ).stdout.strip()
    src_tree_sha = _u6_src_tree_sha256()
    sweep_sha = _sweep_script_sha256()
    cur_manifest_sha = manifest_sha256()
    runtime_pin = _current_runtime_pin()
    g0_path = PROJECT_ROOT / "workflow" / "02_implementation" / "u6_v6_g0_receipts.json"
    g0_verif = verify_g0_receipts(g0_path, PROJECT_ROOT, cur_manifest_sha, src_tree_sha)
    g0_passed = g0_verif["passed"] is True
    g0_sha = g0_verif["g0_sha256"]
    g0_code_sha = str(g0_verif["g0_code_sha"] or "")

    master_root_bytes: Optional[bytes] = None
    if args.mode == "dev":
        track = "track_a"
        namespace = U6_V6_NS_DEVELOPMENT
        n_lineages = U6_V6_DEV_N
        conditions = list(U6_V6_TRACK_A_CONDITIONS)
        allow_dev_n = True
        ring = V6StreamKeyRing.for_public_namespace(namespace)
    elif args.mode == "conf_track_a":
        track = "track_a"
        namespace = U6_V6_NS_CONF_TRACK_A
        n_lineages = U6_V6_CONF_TRACK_A_N
        conditions = list(U6_V6_TRACK_A_CONDITIONS)
        allow_dev_n = False
        ring = None  # provisioned strictly from external CSPRNG secret below
    else:
        track = "track_b"
        namespace = U6_V6_NS_CONF_TRACK_B
        n_lineages = U6_V6_CONF_TRACK_B_N
        conditions = list(U6_V6_TRACK_B_CONDITIONS)
        allow_dev_n = False
        ring = None

    requested_out_dir = Path(args.out_dir).resolve()
    freeze_binding: Optional[Dict[str, Any]] = None
    is_conf = args.mode in ("conf_track_a", "conf_track_b")
    if is_conf:
        if APPROVED_GO_U6CONF_V6_FREEZE_TOKEN is None or APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST is None:
            raise SystemExit(
                f"REFUSED: --mode {args.mode} is HARD-LOCKED "
                "(APPROVED_GO_U6CONF_V6_FREEZE_TOKEN / APPROVED_GO_U6CONF_V6_FREEZE_MANIFEST is None pending dual GO_U6CONF_V6)."
            )
        if not args.confirm_locked_authorized or not args.go_u6conf_token.strip() or not args.master_root_hex_file.strip():
            raise SystemExit(
                f"REFUSED: --mode {args.mode} requires --confirm-locked-authorized, --go-u6conf-token, "
                "and --master-root-hex-file (32-byte OS CSPRNG master secret outside Git)!"
            )
        if args.no_formal_p_in:
            raise SystemExit("REFUSED: --no-formal-p-in is FORBIDDEN on locked confirmation sweeps!")
        secret_path = Path(args.master_root_hex_file).resolve()
        forbidden_roots = _git_forbidden_secret_roots(PROJECT_ROOT)
        matched_root = _path_is_inside_any(secret_path, forbidden_roots)
        if matched_root is not None:
            raise SystemExit(
                f"REFUSED: master root secret file {secret_path} MUST live outside Git worktree/repository ({matched_root})!"
            )
        master_root_bytes = bytes.fromhex(secret_path.read_text(encoding="ascii").strip())
        ring = V6StreamKeyRing.from_master_root(namespace, master_root_bytes)
        freeze_binding = validate_confirmation_freeze(
            mode=args.mode,
            namespace=namespace,
            requested_out_dir=requested_out_dir,
            cli_token=args.go_u6conf_token,
            root_commitment=ring.root_commitment_sha256,
            master_key_id=ring.master_key_id_sha256,
            git_head=git_head,
            src_tree_sha=src_tree_sha,
            sweep_sha=sweep_sha,
            cur_manifest_sha=cur_manifest_sha,
            runtime_pin=runtime_pin,
            g0_verif=g0_verif,
            project_root=PROJECT_ROOT,
        )

    assert ring is not None
    root_commitment = ring.root_commitment_sha256

    out_dir = freeze_binding["canonical_out_dir"] if freeze_binding is not None else requested_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_conf:
        assert freeze_binding is not None
        lock_dir: Path = freeze_binding["canonical_lock_dir"]
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / f"{namespace}.lock"
        attempt_path: Optional[Path] = lock_dir / f"{namespace}.attempt.json"
    else:
        lock_path = out_dir / f".{args.mode}.lock"
        attempt_path = None

    lock_fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_fh.close()
        raise SystemExit(f"REFUSED: another run_u6_sweep.py instance already holds exclusive lock {lock_path}") from exc

    attempt_record: Optional[Dict[str, Any]] = None
    completed: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    try:
        ckpt_path = out_dir / f"{args.mode}_runs_checkpoint.jsonl"
        summary_path = out_dir / f"{args.mode}_summary.json"
        require_formal = not args.no_formal_p_in
        expected_ckpt_meta: Dict[str, Any] = {
            "mode": args.mode,
            "track": track,
            "namespace": namespace,
            "git_head_sha": git_head,
            "g0_code_sha": g0_code_sha,
            "u6_src_tree_sha256": src_tree_sha,
            "sweep_script_sha256": sweep_sha,
            "g0_receipts_sha256": g0_sha,
            "manifest_sha256": cur_manifest_sha,
            "root_commitment_sha256": root_commitment,
            "master_key_id_sha256": ring.master_key_id_sha256,
            "freeze_token": freeze_binding["freeze_token"] if freeze_binding is not None else None,
            "cli_execution_token": freeze_binding["cli_execution_token"] if freeze_binding is not None else None,
            "freeze_manifest_sha256": freeze_binding["freeze_manifest_sha256"] if freeze_binding is not None else None,
            "runtime_pin": runtime_pin,
            "audit_formal_p_in": require_formal,
            "formal_p_in_mc_draws": REQUIRED_FORMAL_P_IN_MC_DRAWS if require_formal else 0,
        }
        if is_conf and attempt_path is not None:
            assert freeze_binding is not None
            attempt_identity = {
                **expected_ckpt_meta,
                "canonical_out_dir": str(out_dir),
                "canonical_lock_dir": str(freeze_binding["canonical_lock_dir"]),
            }
            attempt_record = acquire_confirmation_attempt_slot(attempt_path, attempt_identity)

        # Define exact expected (condition, arm) matrix (including separate dev GraphDisabled_Diag)
        expected_arms_by_cond: Dict[str, Tuple[str, ...]] = {
            cond: (
                (U6_ALL_ARMS + U6_V6_DEV_DIAG_ARMS)
                if (args.mode == "dev" and cond in U6_V6_DEV_DIAG_CONDITIONS)
                else U6_ALL_ARMS
            )
            for cond in conditions
        }
        total_expected = sum(len(arms) * n_lineages for arms in expected_arms_by_cond.values())

        # Load & strictly validate existing checkpoint if resuming
        if ckpt_path.exists():
            raw_text = ckpt_path.read_text(encoding="utf-8")
            raw_lines = raw_text.splitlines()
            valid_lines: List[str] = []
            needs_rewrite = bool(raw_text and not raw_text.endswith("\n"))
            for idx, raw_line in enumerate(raw_lines):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    if idx == len(raw_lines) - 1:
                        needs_rewrite = True
                        print(f"[u6_sweep] WARN: recovered torn final checkpoint line ({exc}); truncating cleanly.", flush=True)
                        break
                    raise ValueError(f"Corrupt non-final checkpoint line {idx + 1} in {ckpt_path}: {exc}") from exc
                key = (str(rec["condition"]), int(rec["lineage_idx"]), str(rec["arm"]))
                if key in completed:
                    raise ValueError(f"Duplicate checkpoint key {key} in {ckpt_path}")
                cond_k, li_k, arm_k = key
                if cond_k not in expected_arms_by_cond or arm_k not in expected_arms_by_cond[cond_k] or not (0 <= li_k < n_lineages):
                    raise ValueError(f"Unexpected checkpoint key {key} for mode={args.mode}")
                if rec.get("_ckpt_meta") != expected_ckpt_meta:
                    raise ValueError(f"Checkpoint provenance mismatch for {key}")
                if require_formal and int(rec.get("formal_p_in_audit", {}).get("n_mc_per_receipt", 0)) != REQUIRED_FORMAL_P_IN_MC_DRAWS:
                    raise ValueError(f"Checkpoint record {key} lacks required {REQUIRED_FORMAL_P_IN_MC_DRAWS}-draw formal p_in audit")
                completed[key] = rec
                valid_lines.append(line)
            if needs_rewrite:
                _atomic_write_text(ckpt_path, "\n".join(valid_lines) + ("\n" if valid_lines else ""))

        pending_tasks: List[Tuple[str, str, Optional[bytes], int, str, Tuple[str, ...], bool]] = []
        for cond in conditions:
            arms_here = expected_arms_by_cond[cond]
            for li in range(n_lineages):
                missing_arms = tuple(arm for arm in arms_here if (cond, li, arm) not in completed)
                if missing_arms:
                    pending_tasks.append((track, namespace, master_root_bytes, li, cond, missing_arms, require_formal))

        print(
            f"[u6_v6_sweep] mode={args.mode} ns={namespace} expected={total_expected} "
            f"already_done={len(completed)} pending_world_tasks={len(pending_tasks)} workers={args.workers}",
            flush=True,
        )

        t0 = time.perf_counter()
        if pending_tasks:
            n_workers = max(1, min(int(args.workers), len(pending_tasks)))
            ckpt_dir_synced = ckpt_path.exists()
            with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
                if n_workers == 1:
                    for idx, task in enumerate(pending_tasks, 1):
                        recs = _run_world_arms(task)
                        for rec in recs:
                            rec["_ckpt_meta"] = expected_ckpt_meta
                            ckpt_fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
                            completed[(str(rec["condition"]), int(rec["lineage_idx"]), str(rec["arm"]))] = rec
                        ckpt_fh.flush()
                        os.fsync(ckpt_fh.fileno())
                        if not ckpt_dir_synced:
                            _fsync_parent_dir(ckpt_path)
                            ckpt_dir_synced = True
                        if idx % 8 == 0 or idx == len(pending_tasks):
                            print(f"  progress: {len(completed)}/{total_expected} runs ({time.perf_counter() - t0:.1f}s)", flush=True)
                else:
                    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                        done_worlds = 0
                        for recs in pool.map(_run_world_arms, pending_tasks):
                            done_worlds += 1
                            for rec in recs:
                                rec["_ckpt_meta"] = expected_ckpt_meta
                                ckpt_fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
                                completed[(str(rec["condition"]), int(rec["lineage_idx"]), str(rec["arm"]))] = rec
                            ckpt_fh.flush()
                            os.fsync(ckpt_fh.fileno())
                            if not ckpt_dir_synced:
                                _fsync_parent_dir(ckpt_path)
                                ckpt_dir_synced = True
                            if done_worlds % 8 == 0 or done_worlds == len(pending_tasks):
                                print(f"  progress: {len(completed)}/{total_expected} runs ({time.perf_counter() - t0:.1f}s)", flush=True)

        assert len(completed) == total_expected, f"Incomplete sweep: {len(completed)} != {total_expected}"
        primary_runs = [
            completed[(cond, li, arm)]
            for cond in conditions
            for li in range(n_lineages)
            for arm in U6_ALL_ARMS
        ]
        dev_diag_runs = (
            [
                completed[(cond, li, arm)]
                for cond in U6_V6_DEV_DIAG_CONDITIONS
                for li in range(n_lineages)
                for arm in U6_V6_DEV_DIAG_ARMS
            ]
            if args.mode == "dev"
            else []
        )

        if track == "track_a":
            agg = _aggregate_v6_track_a(
                primary_runs, dev_diag_runs, n_lineages=n_lineages, allow_dev_n=allow_dev_n, g0_all_16_passed=g0_passed
            )
        else:
            agg = _aggregate_v6_track_b(primary_runs, n_lineages=n_lineages, g0_all_16_passed=g0_passed)

        elapsed_sec = time.perf_counter() - t0
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        summary_obj = {
            "mode": args.mode,
            "track": track,
            "namespace": namespace,
            "spec_version": U6_SPEC_VERSION,
            "n_lineages": n_lineages,
            "conditions": conditions,
            "arms": list(U6_ALL_ARMS),
            "dev_diag_arms": list(U6_V6_DEV_DIAG_ARMS) if args.mode == "dev" else [],
            "total_primary_runs": len(primary_runs),
            "total_dev_diag_runs": len(dev_diag_runs),
            "total_runs": len(primary_runs) + len(dev_diag_runs),
            "elapsed_sec": round(elapsed_sec, 3),
            "provenance": {
                "git_head_sha": git_head,
                "u6_src_tree_sha256": src_tree_sha,
                "sweep_script_sha256": sweep_sha,
                "manifest_sha256": cur_manifest_sha,
                "root_commitment_sha256": root_commitment,
                "master_key_id_sha256": ring.master_key_id_sha256,
                "g0_receipts_file": g0_path.name,
                "g0_receipts_sha256": g0_sha,
                "g0_receipts_git_head_sha": g0_code_sha,
                "g0_receipts_verification_reason": g0_verif["reason"],
                "g0_all_16_passed": g0_passed,
                "go_u6conf_token": freeze_binding["freeze_token"] if freeze_binding is not None else None,
                "cli_execution_token": freeze_binding["cli_execution_token"] if freeze_binding is not None else None,
                "freeze_manifest_sha256": freeze_binding["freeze_manifest_sha256"] if freeze_binding is not None else None,
                "checkpoint_file": str(ckpt_path.name),
                "checkpoint_sha256": ckpt_sha,
                **runtime_pin,
            },
            **agg,
        }
        _atomic_write_text(summary_path, json.dumps(summary_obj, indent=2, sort_keys=True, allow_nan=False))
        summary_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()
        if is_conf and attempt_path is not None and attempt_record is not None:
            completed_rec = {
                **attempt_record,
                "status": "completed",
                "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "summary_path": str(summary_path),
                "summary_sha256": summary_sha,
                "checkpoint_sha256": ckpt_sha,
                "total_runs": summary_obj["total_runs"],
            }
            _atomic_write_text(attempt_path, json.dumps(completed_rec, indent=2, sort_keys=True, allow_nan=False))
        verdict = summary_obj["gate_evaluation"]["verdict"]
        print(
            f"[u6_v6_sweep] DONE mode={args.mode} runs={summary_obj['total_runs']} elapsed={elapsed_sec:.2f}s "
            f"verdict={verdict} summary={summary_path} sha256={summary_sha}",
            flush=True,
        )
        return 0
    except BaseException as exc:
        if is_conf and attempt_path is not None and attempt_record is not None:
            aborted_rec = {
                **attempt_record,
                "status": "aborted",
                "aborted_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "error": repr(exc),
                "completed_runs_at_abort": len(completed),
            }
            _atomic_write_text(attempt_path, json.dumps(aborted_rec, indent=2, sort_keys=True, allow_nan=False))
        raise
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
