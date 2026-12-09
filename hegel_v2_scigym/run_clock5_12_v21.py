"""
Hegel v2.1 SciGym — Clock 5–12 Out-of-Process IPC Pipe Oracle Runner (`zero_paid_admission`, `pilot10b_live`).

Architecture: Counterexample-Driven Dialectical Synthesis (`T-` Hard Falsification & Minimal Witness Repair
+ Residual-Focused Joint Multi-Reaction Native Synthesis + Decision-Relevant Active Crucial Experiments
under Reflective Incumbent-Challenger Control; cross-model `T+` donor transfer permanently cut).

Security, Hygiene & Admission Guarantees (`03_web_diagnosis.md`, `02_codex_audit.md` Pass 2, `ROADMAP.md`):
  1. Out-of-process `multiprocessing` (`spawn`) IPC pipe oracle:
     - Worker processes receive ZERO `truth_xml`, ZERO `truth_xml_path`, ZERO hidden panel overrides,
       ZERO private evaluation secrets, ZERO `launch_ledger_path`, AND ZERO public `BIOMD` accessions or
       original SBML species / compartment / parameter / reaction identifiers!
     - Workers `os.chdir` into an isolated empty tempdir (or `/` when `/tmp` is read-only) BEFORE installing
       the irreversible `sys.addaudithook` filesystem guard, so workers NEVER execute inside the repository!
     - Task creation and worker scheduling follow the private-HMAC salted `EPISODE_01..EPISODE_N` permutation
       (NEVER sorted `BIOMD` accession order!).
     - Parent evaluator wraps every cell across all 12 arms in `OpaqueEpisodeRelabeler` BEFORE spawning the
       worker, serves ONLY relabeled `partial_xml`, relabeled `action_menu`, and relabeled `observations`
       over the OS pipe, enforces pre-dispatch `verify_prompt_zero_leak` and `reserve_live_launch_slot` RPCs,
       unmaps locked `pred_xml` strictly inside the parent evaluator AFTER write-once lock, and writes
       full-payload HMAC-SHA256 authenticated checkpoints strictly from the parent process!
  2. `--mode zero_paid_admission` (0 paid LLM calls! Default mode):
     - Runs the 100% synthetic Dialectical architectural-leverage suite (`run_v21_synthetic_admission_suite`),
     - Verifies the frozen outcome-independent whole-family `10A / 10B / Final-15` split (`10 + 10 + 15 = 35`,
       ZERO family overlap) and fresh v2.1 hidden-panel secret commitments (`0` Dev/Sealed bytes on disk),
     - Runs v2.1 engine-matched zero-token hard controls (`Classical_SINDy_Tminus_v21_Hard`,
       `Zero_Token_Full_Twin_v21_Hard`) + historical controls on Pilot-10A verifying non-saturation and
       `0` truth false vetoes (conservation, causal cone, and signed flux cone) across all Pilot-10A menu actions,
     - Executes full 6-arm (`V21_PAID_SIX_ARMS`) scripted mock parity on Pilot-10A verifying `0` paid calls,
       `0` identifier leaks, `0` stale finalists, `0` mid-object truncations, `< 7,000` input tokens, and
       deferred scoring!
  3. `--mode pilot10b_live`:
     - STRICTLY gated behind `--authorize-pilot10b-spend` (default `False` — refuses to launch without it!),
     - Strictly pins `CODEX_ROUTER_ACCOUNT=zl701465` and `CODEX_ROUTER_BACKUP_AUTO_REDEEM=0`,
     - Uses a dedicated `240`-launch parent-managed global ledger with exact `(episode_handle, arm, slot)`
       per-slot reconciliation:
       `workflow/04_execution/clock5_12_v21_pilot10b/pilot10b_live_global_cli_launch_ledger.jsonl`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import inspect
import json
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Iterable, Sequence

import numpy as np

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.llm_interface import (
    PINNED_CODEX_ACCOUNT,
    TRUNCATION_MARKER,
    CodexCLIZl701465Client,
    ScriptedMockLLMClient,
    reserve_persistent_launch_slot,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    PipeOracleBrokerClient,
    audit_modifier_mismatch,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_clock5_12_frozen_pilot_panels,
    build_frozen_pilot_split_v1,
    load_or_create_private_panel_secret,
    score_locked_submission,
    shadow_check_pilot_action_menu_against_truth,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.run_clock5_12_pilot10 import (
    _atomic_write_json,
    compute_total_uncharged_calls,
)
from hegel_v2_scigym.sbml_oracle import parse_sedml_uniform_timecourse
from hegel_v2_scigym.tplus_transport import export_recipient_bank, extract_donor_bank_zero_llm
from hegel_v2_scigym.v21_six_arm_runner import (
    HARD_TMINUS_ARMS,
    LLM_PROBE_CHOICE_ARMS,
    REFLECTIVE_INCUMBENT_ARMS,
    STATIC_PREPROBE1_ARMS,
    V21_ACTIVE_ABS_ERR_FLOOR,
    V21_ACTIVE_REL_ERR_FLOOR,
    V21_ACTIVE_SHORTLIST_CAP,
    V21_ALL_CONTROL_ARMS,
    V21_CHALLENGER_ABS_TOL,
    V21_CHALLENGER_REL_TOL,
    V21_ENGINE_MATCHED_HARD_CONTROLS,
    V21_FROZEN_GATE_SPECS,
    V21_HARD_MAX_INPUT_TOKENS,
    V21_HISTORICAL_STAGE05_CONTROLS,
    V21_MAX_OUTPUT_TOKENS,
    V21_PAID_SIX_ARMS,
    V21_RESERVE_COMPILED_STRUCTS,
    V21_RESERVE_FORWARD_SIMS,
    V21_RESERVE_SUPPORT_EVALS,
    V21_TARGET_MAX_INPUT_TOKENS,
    V21_UNCERTAINTY_FACTORS,
    _construct_relabeler,
    _get_relabeled_partial_xml,
    _map_action_menu_opaque,
    _map_jitter_dict_opaque,
    evaluate_v21_pilot10b_gates,
    run_classical_sindy_tminus_v21_hard,
    run_v21_paid_six_arm_episode,
    run_zero_identifier_leak_audit_or_raise,
    run_zero_token_full_twin_v21_hard,
)
from hegel_v2_scigym.zero_llm_controls import (
    run_classical_sindy_tminus,
    run_native_sindy_b2_anchor,
    run_scaffold_only_shortcut,
    run_zero_token_full_twin,
)

WORKTREE = Path(__file__).resolve().parent.parent
V21_FROZEN_RELEASE_MANIFEST_PATH = Path(__file__).resolve().parent / "v21_frozen_release_manifest.json"
V21_CHECKPOINT_HMAC_SECRET_NAME = "v21_checkpoint_hmac_secret.json"
DEFAULT_V21_ZERO_PAID_DIR = WORKTREE / "workflow" / "04_execution" / "clock5_12_v21_zero_paid"
DEFAULT_V21_PILOT10B_DIR = WORKTREE / "workflow" / "04_execution" / "clock5_12_v21_pilot10b"
PILOT10B_GLOBAL_LEDGER_PATH = DEFAULT_V21_PILOT10B_DIR / "pilot10b_live_global_cli_launch_ledger.jsonl"

_FORBIDDEN_RELEASE_MANIFEST_KEYS: frozenset[str] = frozenset({
    "secret_hex",
    "secret_salt",
    "raw_secret",
    "overrides",
    "truth_xml",
    "truth_xml_path",
    "donor_id",
    "donor_model_id",
    "donor_family",
    "panels_by_model",
    "recipient_family_bank_sha256",
    "frozen_v21_motif_bank",
    "anonymized_motifs",
    "tplus_motif_admission_rules",
})


def _load_or_create_v21_checkpoint_hmac_secret() -> str:
    """
    Loads (or creates on writable host) the private 256-bit parent-only HMAC secret in
    `workflow/00_private_oracle_secrets/v21_checkpoint_hmac_secret.json` used to:
      1. Authenticate parent-confirmed checkpoints so forged worker checkpoints cannot pass resume!
      2. Permute opaque `episode_handle` (`EPISODE_01..EPISODE_N`) via private HMAC-SHA256 so sorted
         BioModels accessions in the public manifest cannot decode `EPISODE_01`!
    """
    try:
        sec_hex, _ = load_or_create_private_panel_secret(V21_CHECKPOINT_HMAC_SECRET_NAME)
        return sec_hex
    except OSError:
        # Read-only mount fallback if only the paired eval secret exists on disk
        sec_hex, _ = load_or_create_private_panel_secret("clock5_12_v21_paired_eval_secret.json")
        return hashlib.sha256(f"v21_ckpt_hmac_derive|{sec_hex}".encode("utf-8")).hexdigest()


def build_salted_episode_handle_map(
    target_models: Sequence[str],
    *,
    mode: str,
    hmac_secret_hex: str,
) -> dict[str, str]:
    """
    Assigns `EPISODE_01 .. EPISODE_N` via a deterministic private-secret HMAC-SHA256 permutation
    (NEVER sorted accession order!) so `EPISODE_01` cannot be decoded to the alphabetically smallest
    `BIOMD` accession!
    """
    unique_mids = sorted({str(m) for m in target_models})
    if not unique_mids:
        return {}
    key_bytes = bytes.fromhex(hmac_secret_hex)
    permuted = sorted(
        unique_mids,
        key=lambda mid: (
            hmac.new(key_bytes, f"v21_episode_handle_perm|{mode}|{mid}".encode("utf-8"), hashlib.sha256).hexdigest(),
            mid,
        ),
    )
    if len(permuted) >= 2 and permuted == unique_mids:
        permuted = permuted[1:] + permuted[:1]
    return {mid: f"EPISODE_{idx + 1:02d}" for idx, mid in enumerate(permuted)}


class V21PipeOracleBrokerClient(PipeOracleBrokerClient):
    """
    Extends `PipeOracleBrokerClient` with:
      1. `verify_prompt_zero_leak(prompt_text, receipts)` so the worker asks the parent pipe oracle to
         audit ZERO original `BIOMD` / species / compartment / reaction / parameter leaks BEFORE any
         `llm_client.call()` is dispatched (zero original IDs ever enter worker memory!).
      2. `reserve_live_launch_slot(launch_meta)` so live global CLI launch-slot accounting happens
         strictly in the parent process (`launch_ledger_path` NEVER enters worker memory!).
    """

    def verify_prompt_zero_leak(self, prompt_text: str, receipts: Any = None) -> dict[str, Any]:
        self._conn.send(("verify_prompt_zero_leak", str(prompt_text), receipts))
        resp = self._conn.recv()
        if not isinstance(resp, dict) or not resp.get("ok") or not resp.get("passed"):
            err = resp.get("error", "leak_detected") if isinstance(resp, dict) else repr(resp)
            raise RuntimeError(f"Parent pre-dispatch zero-leak RPC rejected prompt: {err}")
        return resp

    def reserve_live_launch_slot(self, launch_meta: dict[str, Any]) -> tuple[bool, int]:
        self._conn.send(("reserve_live_launch_slot", dict(launch_meta or {})))
        resp = self._conn.recv()
        if not isinstance(resp, dict) or not resp.get("ok"):
            err = resp.get("error", "launch_slot_reservation_failed") if isinstance(resp, dict) else repr(resp)
            raise RuntimeError(f"Parent live-launch slot reservation RPC failed: {err}")
        if resp.get("reason") == "duplicate_slot_already_reserved":
            raise RuntimeError("duplicate_slot_already_reserved")
        return bool(resp["admitted"]), int(resp["count"])


def _parent_reserve_global_launch_slot(
    *,
    launch_ledger_path: Path,
    max_global_launches: int,
    episode_handle: str,
    arm: str,
    slot: int,
    model: str,
    effort: str,
) -> dict[str, Any]:
    """Reserve a paid slot against the parent-owned ledger before authorizing a launch."""
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "account": PINNED_CODEX_ACCOUNT,
        "episode_handle": episode_handle,
        "model_id": episode_handle,
        "arm": arm,
        "slot": slot,
        "model": model,
        "effort": effort,
    }
    return reserve_persistent_launch_slot(launch_ledger_path, entry, max_global_launches)


_WORKER_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "00_private_oracle_secrets",
    "truth.xml",
    "truth_sbml",
    "scigym_source",
    "scigym_dev",
    "scigym_sealed",
    "frozen_panel_manifest",
    "v21_frozen_release_manifest.json",
    "pilot10b_live_global_cli_launch_ledger",
)


def _check_worker_path_allowed_or_raise(raw_path: Any, event: str) -> None:
    if isinstance(raw_path, int):
        return
    try:
        p_str = os.fsdecode(raw_path)
    except Exception:
        p_str = str(raw_path)
    norm_p = p_str.replace("\\", "/").lower()
    for tok in _WORKER_FORBIDDEN_PATH_TOKENS:
        if tok.lower() in norm_p:
            raise PermissionError(
                f"Worker runtime audit hook blocked {event} on oracle truth/secret/corpus path: {p_str!r}"
            )


def install_v21_worker_filesystem_audit_hook() -> None:
    """
    Installs an irreversible C-level Python runtime `sys.addaudithook` inside the spawned worker
    process blocking any `open`, `os.listdir`, or `os.scandir` access to Source `truth.xml`,
    `00_private_oracle_secrets`, frozen manifests, or benchmark corpus directories (Closing P0-1!).
    """
    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args:
            _check_worker_path_allowed_or_raise(args[0], event)
        elif event in ("os.listdir", "os.scandir") and args and args[0] is not None:
            _check_worker_path_allowed_or_raise(args[0], event)

    sys.addaudithook(_hook)


def _assert_zero_secret_or_override_keys(obj: Any, path_prefix: str = "root") -> None:
    """Recursively verifies ZERO raw secrets, ZERO hidden panel overrides, and ZERO donor IDs in release manifest."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_RELEASE_MANIFEST_KEYS:
                raise RuntimeError(f"Forbidden secret/panel/donor key {ks!r} found in release manifest at {path_prefix}!")
            _assert_zero_secret_or_override_keys(v, f"{path_prefix}.{ks}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_zero_secret_or_override_keys(item, f"{path_prefix}[{idx}]")


def _compute_release_manifest_core_sha256(core_obj: dict[str, Any]) -> str:
    payload_no_sha = {k: v for k, v in core_obj.items() if k != "release_manifest_sha256"}
    canonical_bytes = json.dumps(payload_no_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def _compute_executable_code_sha256() -> str:
    """Hash sorted package module names and source bytes with unambiguous length prefixes."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        for field in (path.name.encode("utf-8"), path.read_bytes()):
            digest.update(len(field).to_bytes(8, "big"))
            digest.update(field)
    return digest.hexdigest()


def build_v21_frozen_release_manifest_payload(
    *,
    v21_split: dict[str, Any],
    v21_panel_manifest: dict[str, Any],
) -> dict[str, Any]:
    """
    Constructs the deterministic, non-secret `v21_frozen_release_manifest.json` payload committing
    the clean v2.1 Dialectical Synthesis architecture (NO cross-model `T+` donor bank):
      1. `frozen_v21_source_split` (`10A / 10B / Final-15` + `model_to_family` + `split_sha256`),
      2. `v21_eval_panel_commitment` (`manifest_sha256` + `secret_commitment_sha256` ONLY — zero raw secrets
         or hidden panel conditions/overrides!),
      3. `v21_paid_six_arms` (`V21_PAID_SIX_ARMS`) & `tplus_cross_model_transfer_enabled: False`,
      4. `frozen_v21_thresholds_and_stopping_rules` (`abs_tol=0.03, rel_tol=0.35`, full `2^k` mixed-corner
         uncertainty up to `k=4`, residual-focused joint native synthesis rules, `NumericalBudget`,
         Pilot-10B & Final-15 gate rules).
    """
    pilot_10a = sorted(str(m) for m in (v21_split.get("pilot_10a") or v21_split.get("pilot_10") or []))
    pilot_10b = sorted(str(m) for m in v21_split["pilot_10b"])
    final_15 = sorted(str(m) for m in v21_split["final_15"])
    model_to_family = {str(k): str(v) for k, v in sorted(v21_split["model_to_family"].items())}
    fam_10a = {model_to_family[m] for m in pilot_10a}
    fam_10b = {model_to_family[m] for m in pilot_10b}
    fam_f15 = {model_to_family[m] for m in final_15}
    if (fam_10a & fam_10b) or (fam_10a & fam_f15) or (fam_10b & fam_f15):
        raise RuntimeError("Family overlap detected when building v2.1 frozen release manifest!")

    b_ref = NumericalBudget(max_perts=2)
    distinct_commit = bool(
        v21_panel_manifest.get(
            "distinct_from_prior_commitments",
            v21_panel_manifest.get("distinct_from_stage05_and_v20", True),
        )
    )

    core_payload: dict[str, Any] = {
        "schema_version": "hegel_v21_frozen_release_manifest_v2_dialectical",
        "executable_code_sha256": _compute_executable_code_sha256(),
        "version": "v2.1",
        "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
        "tplus_cross_model_transfer_enabled": False,
        "v21_paid_six_arms": list(V21_PAID_SIX_ARMS),
        "source_inventory_commitment": {
            "source_count": 35,
            "dev_and_sealed_zero_bytes_on_disk": True,
        },
        "frozen_v21_source_split": {
            "pilot_10a": pilot_10a,
            "pilot_10b": pilot_10b,
            "final_15": final_15,
            "n_families_10a": len(fam_10a),
            "n_families_10b": len(fam_10b),
            "n_families_final_15": len(fam_f15),
            "zero_family_overlap": True,
            "model_to_family": model_to_family,
            "split_sha256": str(v21_split.get("split_sha256") or v21_split.get("assignment_sha256")),
        },
        "v21_eval_panel_commitment": {
            "manifest_sha256": str(v21_panel_manifest["manifest_sha256"]),
            "secret_commitment_sha256": str(v21_panel_manifest["secret_commitment_sha256"]),
            "distinct_from_prior_commitments": distinct_commit,
            "eval_models_committed": len(pilot_10b) + len(final_15),
        },
        "frozen_v21_thresholds_and_stopping_rules": {
            "pinned_codex_account": PINNED_CODEX_ACCOUNT,
            "pilot10b_global_cli_launch_cap": 240,
            "final15_global_cli_launch_cap": 360,
            "slots_per_paid_episode": 4,
            "prompt_caps": {
                "target_max_input_tokens": int(V21_TARGET_MAX_INPUT_TOKENS),
                "hard_max_input_tokens": int(V21_HARD_MAX_INPUT_TOKENS),
                "max_output_tokens": int(V21_MAX_OUTPUT_TOKENS),
                "zero_mid_object_truncation": True,
            },
            "active_probing_and_challenger_rules": {
                "challenger_abs_tol": float(V21_CHALLENGER_ABS_TOL),
                "challenger_rel_tol": float(V21_CHALLENGER_REL_TOL),
                "shortlist_cap": int(V21_ACTIVE_SHORTLIST_CAP),
                "abs_err_floor": float(V21_ACTIVE_ABS_ERR_FLOOR),
                "rel_err_floor": float(V21_ACTIVE_REL_ERR_FLOOR),
                "uncertainty_factors": [float(x) for x in V21_UNCERTAINTY_FACTORS],
                "mixed_corner_full_2_pow_k_up_to": 4,
                "persistent_prospective_veto": True,
            },
            "residual_focused_joint_native_rules": {
                "residual_rms_rel_threshold": 0.10,
                "km_mults": [0.5, 1.0, 2.0, 4.0],
                "joint_connected_two_reaction_pairs": True,
            },
            "numerical_budget": {
                "max_support_evals": int(b_ref.max_support_evals),
                "max_compiled_structures": int(b_ref.max_compiled_structures),
                "max_forward_sims": int(b_ref.max_forward_sims),
                "max_cpu_sec": float(b_ref.max_cpu_sec),
                "max_perts": 2,
                "reserve_forward_sims": int(V21_RESERVE_FORWARD_SIMS),
                "reserve_compiled_structs": int(V21_RESERVE_COMPILED_STRUCTS),
                "reserve_support_evals": int(V21_RESERVE_SUPPORT_EVALS),
            },
            "frozen_gate_specs": V21_FROZEN_GATE_SPECS,
        },
    }
    _assert_zero_secret_or_override_keys(core_payload)
    core_payload["release_manifest_sha256"] = _compute_release_manifest_core_sha256(core_payload)
    return core_payload


def verify_v21_frozen_release_manifest_or_raise(
    manifest_on_disk: dict[str, Any],
    expected_manifest: dict[str, Any],
) -> dict[str, Any]:
    """
    Fail-closed verifier checking that `manifest_on_disk` contains ZERO secrets/overrides/donor banks,
    passes internal SHA-256 integrity, and matches every live SHA-256 commitment (`split`, `panel_manifest`,
    `secret_commitment`, `v21_paid_six_arms`, `thresholds`, and `release_manifest_sha256`).
    """
    if not isinstance(manifest_on_disk, dict):
        raise RuntimeError("Frozen v2.1 release manifest on disk is not a JSON object!")
    _assert_zero_secret_or_override_keys(manifest_on_disk)
    if manifest_on_disk.get("tplus_cross_model_transfer_enabled") is not False:
        raise RuntimeError("Frozen v2.1 release manifest must set tplus_cross_model_transfer_enabled=False!")
    if list(manifest_on_disk.get("v21_paid_six_arms") or []) != list(V21_PAID_SIX_ARMS):
        raise RuntimeError(
            f"Frozen v2.1 release manifest paid arms mismatch: {manifest_on_disk.get('v21_paid_six_arms')!r} != {list(V21_PAID_SIX_ARMS)!r}"
        )

    claimed_sha = str(manifest_on_disk.get("release_manifest_sha256", ""))
    recomputed_disk_sha = _compute_release_manifest_core_sha256(manifest_on_disk)
    if len(claimed_sha) != 64 or claimed_sha != recomputed_disk_sha:
        raise RuntimeError(
            f"Frozen v2.1 release manifest tamper/integrity failure: claimed={claimed_sha!r} != recomputed={recomputed_disk_sha!r}"
        )

    checks = [
        (
            "executable_code_sha256",
            manifest_on_disk.get("executable_code_sha256"),
            expected_manifest["executable_code_sha256"],
        ),
        (
            "schema_version",
            manifest_on_disk.get("schema_version"),
            expected_manifest["schema_version"],
        ),
        (
            "architecture",
            manifest_on_disk.get("architecture"),
            expected_manifest["architecture"],
        ),
        (
            "split_sha256",
            manifest_on_disk.get("frozen_v21_source_split", {}).get("split_sha256"),
            expected_manifest["frozen_v21_source_split"]["split_sha256"],
        ),
        (
            "panel_manifest_sha256",
            manifest_on_disk.get("v21_eval_panel_commitment", {}).get("manifest_sha256"),
            expected_manifest["v21_eval_panel_commitment"]["manifest_sha256"],
        ),
        (
            "secret_commitment_sha256",
            manifest_on_disk.get("v21_eval_panel_commitment", {}).get("secret_commitment_sha256"),
            expected_manifest["v21_eval_panel_commitment"]["secret_commitment_sha256"],
        ),
        (
            "release_manifest_sha256",
            claimed_sha,
            expected_manifest["release_manifest_sha256"],
        ),
    ]
    for label, got_val, exp_val in checks:
        if str(got_val) != str(exp_val):
            raise RuntimeError(
                f"Frozen v2.1 release manifest mismatch on {label}: disk={got_val!r} != expected={exp_val!r}"
            )
    return {
        "verified": True,
        "release_manifest_sha256": claimed_sha,
        "executable_code_sha256": expected_manifest["executable_code_sha256"],
        "split_sha256": expected_manifest["frozen_v21_source_split"]["split_sha256"],
        "panel_manifest_sha256": expected_manifest["v21_eval_panel_commitment"]["manifest_sha256"],
        "secret_commitment_sha256": expected_manifest["v21_eval_panel_commitment"]["secret_commitment_sha256"],
        "tplus_cross_model_transfer_enabled": False,
    }


def ensure_or_verify_v21_frozen_release_manifest(
    *,
    v21_split: dict[str, Any],
    v21_panel_manifest: dict[str, Any],
    manifest_path: Path = V21_FROZEN_RELEASE_MANIFEST_PATH,
    require_existing: bool = False,
    allow_overwrite_in_zero_paid: bool = False,
) -> dict[str, Any]:
    """
    Write-once / verify-on-load commitment gate:
      - In `pilot10b_live` (`require_existing=True`): fails closed if `manifest_path` does not exist
        or if ANY SHA-256 commitment mismatches!
      - In `zero_paid_admission` (`require_existing=False`): if `manifest_path` exists and matches,
        verifies strictly without writing (read-only mount safe!); if `allow_overwrite_in_zero_paid=True`
        or absent on a writable filesystem, writes atomically and verifies.
    """
    expected = build_v21_frozen_release_manifest_payload(
        v21_split=v21_split,
        v21_panel_manifest=v21_panel_manifest,
    )
    if manifest_path.exists():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not require_existing and allow_overwrite_in_zero_paid:
            try:
                ver = verify_v21_frozen_release_manifest_or_raise(loaded, expected)
                ver["manifest_path"] = str(manifest_path)
                ver["wrote_new_manifest"] = False
                return ver
            except RuntimeError:
                _atomic_write_json(manifest_path, expected)
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                ver = verify_v21_frozen_release_manifest_or_raise(loaded, expected)
                ver["manifest_path"] = str(manifest_path)
                ver["wrote_new_manifest"] = True
                return ver
        ver = verify_v21_frozen_release_manifest_or_raise(loaded, expected)
        ver["manifest_path"] = str(manifest_path)
        ver["wrote_new_manifest"] = False
        return ver

    if require_existing:
        raise FileNotFoundError(
            f"BLOCKED: Frozen v2.1 release manifest missing at {manifest_path}! "
            f"Run --mode zero_paid_admission first to freeze commitments before --mode pilot10b_live."
        )

    _atomic_write_json(manifest_path, expected)
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    ver = verify_v21_frozen_release_manifest_or_raise(loaded, expected)
    ver["manifest_path"] = str(manifest_path)
    ver["wrote_new_manifest"] = True
    return ver


def _checkpoint_path(checkpoint_dir: Path, namespace: str, model_id: str, arm: str) -> Path:
    safe_ns = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in namespace)
    return checkpoint_dir / f"{safe_ns}__{model_id}__{arm}.json"


def _compute_v21_checkpoint_hmac(ckpt_obj: dict[str, Any], hmac_secret_hex: str) -> str:
    """
    Computes parent-only HMAC-SHA256 over the ENTIRE canonical checkpoint payload (excluding only
    `parent_checkpoint_hmac_sha256` itself) so tampering with ANY field (`diagnostics`, `llm_slot_logs`,
    token counts, `probe_log`, `budget`, `episode_handle`, `pred_xml`, etc.) invalidates the HMAC
    (Closing Codex Pass 2 P0-13a!).
    """
    raw_payload = {k: v for k, v in ckpt_obj.items() if k != "parent_checkpoint_hmac_sha256"}
    canonical_obj = json.loads(json.dumps(raw_payload))
    msg_bytes = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(bytes.fromhex(hmac_secret_hex), msg_bytes, hashlib.sha256).hexdigest()


def _load_valid_v21_checkpoint(
    path: Path,
    *,
    expected_mode: str,
    expected_model_id: str,
    expected_episode_handle: str,
    expected_arm: str,
    expected_effort: str,
    expected_manifest_sha256: str,
    expected_release_manifest_sha256: str,
    expected_executable_code_sha256: str,
    expected_partial_xml: str,
    hmac_secret_hex: str,
    expected_slots: int,
) -> dict[str, Any] | None:
    """
    Fail-closed parent-authenticated v2.1 checkpoint validator (Closing Codex Pass 2 P0-13a/b & P2!):
      - Verifies binding to `(version=="v2.1", mode, model_id, episode_handle, arm, effort,
        release_manifest_sha256, panel_manifest_sha256, expected_slots)` so a single-model `EPISODE_01`
        smoke checkpoint CANNOT be reused when resuming a full cohort!
      - Verifies constant-time full-payload `parent_checkpoint_hmac_sha256` against private
        `hmac_secret_hex` AND `parent_lock_confirmed is True`.
      - Requires parent-only `parent_zero_identifier_leak_audit` (`passed is True, leak_count == 0`,
        NEVER falling back to worker diagnostics!) and `parent_predispatch_prompt_audits == expected_slots`.
      - Enforces distinct `live_cli_launches` (`0` in `zero_paid_admission`) vs `mock_slot_calls`
        (`4` in `zero_paid_admission`, `0` in `pilot10b_live`).
      - Validates `pred_xml` SHA-256 AND full SBML `validate_candidate_against_scaffold(expected_partial_xml, xml)`
        (rejecting dummy strings like `<sbml/>` fail-closed!).
    """
    if (
        not path.exists()
        or not expected_episode_handle
        or not expected_manifest_sha256
        or not expected_release_manifest_sha256
        or not expected_executable_code_sha256
        or not hmac_secret_hex
        or not expected_partial_xml
    ):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("status") != "locked_complete":
            return None
        if data.get("version") != "v2.1":
            return None
        if data.get("parent_lock_confirmed") is not True:
            return None
        if data.get("mode") != expected_mode:
            return None
        if data.get("model_id") != expected_model_id:
            return None
        if data.get("episode_handle") != expected_episode_handle:
            return None
        if data.get("arm") != expected_arm:
            return None
        if data.get("effort") != expected_effort:
            return None
        if data.get("panel_manifest_sha256") != expected_manifest_sha256:
            return None
        if data.get("release_manifest_sha256") != expected_release_manifest_sha256:
            return None
        if data.get("executable_code_sha256") != expected_executable_code_sha256:
            return None
        if data.get("expected_slots") != expected_slots:
            return None

        claimed_hmac = str(data.get("parent_checkpoint_hmac_sha256", ""))
        expected_hmac = _compute_v21_checkpoint_hmac(data, hmac_secret_hex)
        if len(claimed_hmac) != 64 or not hmac.compare_digest(claimed_hmac, expected_hmac):
            return None

        slot_logs = data.get("llm_slot_logs")
        if not isinstance(slot_logs, list) or len(slot_logs) != expected_slots:
            return None
        if data.get("actual_slots") != expected_slots:
            return None
        if [s.get("slot") for s in slot_logs if isinstance(s, dict)] != list(range(expected_slots)):
            return None

        total_launches = data.get("total_cli_launches")
        live_launches = data.get("live_cli_launches")
        mock_calls = data.get("mock_slot_calls")
        if (
            not isinstance(total_launches, int) or isinstance(total_launches, bool)
            or not isinstance(live_launches, int) or isinstance(live_launches, bool)
            or not isinstance(mock_calls, int) or isinstance(mock_calls, bool)
            or total_launches != live_launches
        ):
            return None

        if expected_slots == 0:
            if total_launches != 0 or live_launches != 0 or mock_calls != 0:
                return None
        else:
            if int(data.get("parent_predispatch_prompt_audits", -1)) != expected_slots:
                return None
            slot_live = [s.get("live_cli_launches") for s in slot_logs]
            slot_cli = [s.get("cli_launches") for s in slot_logs]
            slot_mock = [s.get("mock_slot_calls") for s in slot_logs]
            if slot_live != slot_cli:
                return None
            if any((not isinstance(x, int) or isinstance(x, bool) or x < 0 or x > 1) for x in slot_live):
                return None
            if any((not isinstance(x, int) or isinstance(x, bool) or x < 0 or x > 1) for x in slot_mock):
                return None
            if live_launches != sum(int(x) for x in slot_live) or live_launches > expected_slots:
                return None
            if mock_calls != sum(int(x) for x in slot_mock):
                return None
            if any(int(s.get("estimated_input_tokens", V21_HARD_MAX_INPUT_TOKENS)) >= V21_HARD_MAX_INPUT_TOKENS for s in slot_logs):
                return None
            if any(not bool(s.get("zero_mid_object_truncation", False)) for s in slot_logs):
                return None
            if expected_mode == "zero_paid_admission":
                if live_launches != 0 or mock_calls != expected_slots:
                    return None
                if any(not bool(s.get("is_mock_backend", False)) for s in slot_logs):
                    return None
            elif expected_mode == "pilot10b_live":
                if mock_calls != 0:
                    return None
                if any(bool(s.get("is_mock_backend", False)) for s in slot_logs):
                    return None
                if any(s.get("account") != PINNED_CODEX_ACCOUNT for s in slot_logs):
                    return None

        diag = data.get("diagnostics") or {}
        if int(diag.get("stale_finalist_count", 0)) != 0:
            return None
        if int(diag.get("mid_object_truncation_count", 0)) != 0:
            return None

        # STRICT PARENT-ONLY LEAK RECEIPT (NEVER fallback to worker `diag`!)
        leak_info = data.get("parent_zero_identifier_leak_audit")
        if not isinstance(leak_info, dict) or leak_info.get("passed") is not True or int(leak_info.get("leak_count", 1)) != 0:
            return None
        if expected_slots > 0 and int(leak_info.get("audited_prompts", 0)) != expected_slots:
            return None

        xml = data.get("pred_xml")
        sha = data.get("locked_xml_sha256")
        abstained = data.get("abstained")
        if xml is None:
            if sha is not None or abstained is not True:
                return None
        else:
            if not isinstance(xml, str) or abstained is not False:
                return None
            if hashlib.sha256(xml.encode("utf-8")).hexdigest() != sha:
                return None
            ok_scaf, _ = validate_candidate_against_scaffold(expected_partial_xml, xml, reject_inert=True)
            if not ok_scaf:
                return None
        return data
    except Exception:
        return None


def reconcile_v21_live_launch_ledger(
    verified_cells: Iterable[dict[str, Any]],
    launch_ledger_path: Path | None,
    *,
    max_global_launches: int = 240,
) -> dict[str, Any]:
    """
    Fail-closed per-slot live CLI launch-ledger reconciliation (Closing Codex Pass 2 P0-13c!):
      - Requires `launch_ledger_path` to EXIST on disk in `pilot10b_live`.
      - Reconciles exact `(episode_handle, arm, int(slot))` per-slot launch counts against accepted
        checkpoints (`llm_slot_logs`) as well as global totals (`<= max_global_launches`)!
      - Rejects missing/non-int `slot` fields, duplicate slot-0 rows masking missing slot-1 rows,
        any per-slot shortfall or excess, global shortfall/excess, cap excess, or non-`zl701465`
        account entries — charging all discrepancies to `uncharged_calls` (`reconciled_ok=False`)!
    """
    cells_list = list(verified_cells)
    paid_cells = [c for c in cells_list if c.get("cell_kind") == "paid"]
    reported_paid = sum(int(c.get("live_cli_launches", c.get("total_cli_launches", 0))) for c in paid_cells)
    base_uncharged = compute_total_uncharged_calls(cells_list)

    if launch_ledger_path is None or not launch_ledger_path.exists():
        penalty = max(1, reported_paid)
        return {
            "reconciled_ok": False,
            "reason": "missing_launch_ledger_file",
            "ledger_lines": 0,
            "reported_paid_launches": reported_paid,
            "uncharged_calls": int(base_uncharged + penalty),
            "only_zl_account": True,
        }

    raw_lines = [ln for ln in launch_ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ledger_counts_by_slot: dict[tuple[str, str, int], int] = {}
    ledger_counts_by_cell: dict[tuple[str, str], int] = {}
    malformed_lines = 0
    only_zl = True

    for ln in raw_lines:
        try:
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                malformed_lines += 1
                continue
            if obj.get("account") != PINNED_CODEX_ACCOUNT:
                only_zl = False
            ep_h = str(obj.get("episode_handle") or obj.get("model_id") or "").strip()
            arm_n = str(obj.get("arm") or "").strip()
            raw_slot = obj.get("slot")
            if (
                not ep_h
                or not arm_n
                or not isinstance(raw_slot, int)
                or isinstance(raw_slot, bool)
                or raw_slot < 0
            ):
                malformed_lines += 1
                continue
            s_idx = int(raw_slot)
            ledger_counts_by_slot[(ep_h, arm_n, s_idx)] = ledger_counts_by_slot.get((ep_h, arm_n, s_idx), 0) + 1
            ledger_counts_by_cell[(ep_h, arm_n)] = ledger_counts_by_cell.get((ep_h, arm_n), 0) + 1
        except Exception:
            malformed_lines += 1

    expected_by_slot: dict[tuple[str, str, int], int] = {}
    per_cell_shortfall = 0
    malformed_checkpoint_slots = 0
    cell_slot_mismatch = 0

    for pc in paid_cells:
        ep_h = str(pc.get("episode_handle", "")).strip()
        arm_n = str(pc.get("arm", "")).strip()
        c_rep = int(pc.get("live_cli_launches", pc.get("total_cli_launches", 0)))
        c_led = ledger_counts_by_cell.get((ep_h, arm_n), 0)
        if c_led < c_rep:
            per_cell_shortfall += (c_rep - c_led)

        slot_logs = pc.get("llm_slot_logs")
        if isinstance(slot_logs, list) and slot_logs:
            seen_slots_in_cell: set[int] = set()
            slot_sum_for_cell = 0
            for idx_s, s_log in enumerate(slot_logs):
                if not isinstance(s_log, dict):
                    malformed_checkpoint_slots += 1
                    continue
                s_val = s_log.get("slot", idx_s)
                s_live = s_log.get("live_cli_launches", s_log.get("cli_launches", 0))
                if (
                    not isinstance(s_val, int)
                    or isinstance(s_val, bool)
                    or s_val < 0
                    or s_val in seen_slots_in_cell
                    or not isinstance(s_live, int)
                    or isinstance(s_live, bool)
                    or s_live < 0
                ):
                    malformed_checkpoint_slots += 1
                    continue
                seen_slots_in_cell.add(int(s_val))
                slot_sum_for_cell += int(s_live)
                s_key = (ep_h, arm_n, int(s_val))
                expected_by_slot[s_key] = expected_by_slot.get(s_key, 0) + int(s_live)
            if slot_sum_for_cell != c_rep:
                cell_slot_mismatch += abs(c_rep - slot_sum_for_cell)
        elif c_rep > 0:
            malformed_checkpoint_slots += c_rep

    all_slot_keys = set(expected_by_slot.keys()) | set(ledger_counts_by_slot.keys())
    slot_shortfall = sum(max(0, expected_by_slot.get(k, 0) - ledger_counts_by_slot.get(k, 0)) for k in all_slot_keys)
    slot_excess = sum(max(0, ledger_counts_by_slot.get(k, 0) - expected_by_slot.get(k, 0)) for k in all_slot_keys)

    ledger_lines = len(raw_lines)
    valid_ledger_lines = sum(ledger_counts_by_slot.values())
    global_shortfall = max(0, reported_paid - valid_ledger_lines)
    global_excess = max(0, ledger_lines - reported_paid)
    cap_excess = max(0, ledger_lines - max_global_launches)

    discrepancy = (
        max(global_shortfall, per_cell_shortfall, slot_shortfall)
        + max(global_excess, slot_excess)
        + cap_excess
        + malformed_lines
        + malformed_checkpoint_slots
        + cell_slot_mismatch
    )
    total_uncharged = max(base_uncharged, discrepancy)
    reconciled_ok = (
        malformed_lines == 0
        and malformed_checkpoint_slots == 0
        and cell_slot_mismatch == 0
        and global_shortfall == 0
        and per_cell_shortfall == 0
        and slot_shortfall == 0
        and slot_excess == 0
        and global_excess == 0
        and cap_excess == 0
        and only_zl
    )
    return {
        "reconciled_ok": reconciled_ok,
        "reason": "ok" if reconciled_ok else "ledger_discrepancy_detected",
        "ledger_lines": ledger_lines,
        "valid_slot_ledger_lines": valid_ledger_lines,
        "reported_paid_launches": reported_paid,
        "global_shortfall": global_shortfall,
        "per_cell_shortfall": per_cell_shortfall,
        "slot_shortfall": slot_shortfall,
        "slot_excess": slot_excess,
        "global_excess": global_excess,
        "cap_excess": cap_excess,
        "malformed_lines": malformed_lines,
        "malformed_checkpoint_slots": malformed_checkpoint_slots,
        "uncharged_calls": int(total_uncharged),
        "only_zl_account": only_zl,
    }


def _v21_deterministic_parity_responder(prompt: str, slot_meta: dict[str, Any]) -> dict[str, Any]:
    """
    Zero-paid deterministic responder for `--mode zero_paid_admission` mock parity:
      - Verifies zero `BIOMD` leak and zero `TRUNCATION_MARKER` inside `prompt`.
      - Strict `json.loads` of `EPISODE_CONTEXT_JSON` (proving zero mid-object truncation).
      - Exercises all 4 slots, shared reflective ledger, Static_PreProbe1_Union candidate prioritization,
        connected 2-reaction joint native synthesis + 1-reaction parsimony rivals, and terminal lock!
    """
    if "BIOMD" in prompt.upper():
        raise RuntimeError("Mock responder caught BIOMD identifier leak in rendered v2.1 prompt!")
    if TRUNCATION_MARKER in prompt:
        raise RuntimeError("Mock responder caught mid-object TRUNCATION_MARKER in rendered v2.1 prompt!")

    arm = str(slot_meta.get("arm", ""))
    slot = int(slot_meta.get("slot", 0))
    marker = "EPISODE_CONTEXT_JSON:\n"
    if marker not in prompt:
        raise RuntimeError("Missing EPISODE_CONTEXT_JSON marker in v2.1 prompt")
    body_line = prompt.split(marker, 1)[1].split("\n", 1)[0]
    ctx = json.loads(body_line)  # Must succeed strictly without fallback!

    inc_card = ctx.get("incumbent_candidate")
    chal_cards = ctx.get("challenger_candidates") or []
    extra_cards = ctx.get("additional_ranked_archive_candidates") or []
    all_cards = ([inc_card] if inc_card else []) + list(chal_cards) + list(extra_cards)

    prims = ctx.get("top_common_primitives") or []
    avail_probes = ctx.get("available_legal_probes") or []
    pure_sp = (ctx.get("public_scaffold") or {}).get("pure_reaction_species") or []
    bound_sp = (ctx.get("public_scaffold") or {}).get("boundary_species") or []

    out: dict[str, Any] = {}
    if arm in REFLECTIVE_INCUMBENT_ARMS:
        out["reflection"] = {
            "incumbent_prediction_check": f"slot_{slot}_checked_current_digest_{str(ctx.get('admitted_condition_digest', ''))[:8]}",
            "conflicting_observation": "baseline_or_probe_residual",
            "challenger_justification": "compare_joint_native_pair_and_single_reaction_parsimony",
            "revision_decision": "test_challenger" if slot in (0, 1) else "retain_incumbent",
        }

    if slot in (0, 1, 2):
        if arm in STATIC_PREPROBE1_ARMS and slot >= 1:
            out["prioritize_candidate_ids"] = [c["candidate_id"] for c in all_cards[:2] if isinstance(c, dict) and "candidate_id" in c]
        else:
            bundles: list[dict[str, Any]] = []
            if len(prims) >= 2:
                pa = prims[slot % len(prims)]
                pb = prims[(slot + 1) % len(prims)]
                bundles.append({
                    "label": f"mock_joint_2rxn_native_s{slot}",
                    "role": "challenger",
                    "parent_candidate_id": inc_card["candidate_id"] if inc_card else "scaffold",
                    "explains_observation": "coupled_residual",
                    "prospective_contrast": "joint_pair_vs_incumbent",
                    "reactions": [
                        {
                            "reactants": r["reactants"],
                            "products": r["products"],
                            "declared_modifiers": r.get("declared_modifiers", []),
                            "kinetic_kind": r["kinetic_kind"],
                            "km_mult": r.get("km_mult", 1.0),
                        }
                        for r in (pa, pb)
                    ],
                })
            if prims:
                p0 = prims[min(slot, len(prims) - 1)]
                bundles.append({
                    "label": f"mock_native_s{slot}",
                    "role": "challenger",
                    "parent_candidate_id": inc_card["candidate_id"] if inc_card else "scaffold",
                    "explains_observation": "baseline",
                    "prospective_contrast": "single_rxn_rival",
                    "reactions": [
                        {
                            "reactants": p0["reactants"],
                            "products": p0["products"],
                            "declared_modifiers": p0.get("declared_modifiers", []),
                            "kinetic_kind": p0["kinetic_kind"],
                            "km_mult": p0.get("km_mult", 1.0),
                        }
                    ],
                })
            elif pure_sp:
                src_sp = bound_sp[0] if bound_sp else pure_sp[0]
                dst_sp = pure_sp[0] if bound_sp else (pure_sp[1] if len(pure_sp) >= 2 else [])
                bundles.append({
                    "label": f"mock_fallback_s{slot}",
                    "role": "challenger",
                    "reactions": [
                        {
                            "reactants": [src_sp],
                            "products": [dst_sp] if isinstance(dst_sp, str) else [],
                            "declared_modifiers": [],
                            "kinetic_kind": "mass_action",
                        }
                    ],
                })
            out["candidate_bundles"] = bundles

        if slot in (0, 1):
            t_sp = pure_sp[0] if pure_sp else "S0"
            out["committed_probe_prediction"] = {
                "disputed_dependency": "incumbent_vs_challenger_flux",
                "target_observable": t_sp,
                "time_window": [0.0, 5.0],
                "incumbent_expectation": "steady_decay",
                "challenger_expectation": "buffered_exchange",
            }
            if arm in LLM_PROBE_CHOICE_ARMS and avail_probes:
                out["choose_probe_condition_id"] = avail_probes[min(slot, len(avail_probes) - 1)]["condition_id"]
        out["ablate_modifiers"] = []
    else:
        if arm in HARD_TMINUS_ARMS:
            elig_cards = [
                c for c in all_cards
                if isinstance(c, dict)
                and "candidate_id" in c
                and bool((c.get("hard_tminus_status") or {}).get("eligible_to_lock", False))
            ]
            if inc_card and bool((inc_card.get("hard_tminus_status") or {}).get("eligible_to_lock", False)):
                out["selected_candidate_id"] = inc_card["candidate_id"]
            elif elig_cards:
                out["selected_candidate_id"] = elig_cards[0]["candidate_id"]
            else:
                out["selected_candidate_id"] = inc_card["candidate_id"] if inc_card else (
                    all_cards[0]["candidate_id"] if all_cards else "C0"
                )
        else:
            out["selected_candidate_id"] = inc_card["candidate_id"] if inc_card else (
                all_cards[0]["candidate_id"] if all_cards else "C0"
            )
        out["ablate_modifiers"] = []

    return out


def _run_v21_worker_cell_with_broker(task: dict[str, Any], pipe_broker: V21PipeOracleBrokerClient) -> dict[str, Any]:
    """
    Runs inside the isolated `spawn` worker subprocess (`0` truth_xml, `0` hidden panels,
    `0` launch_ledger_path, `0` original BioModels accessions or species names!).
    """
    kind = str(task["cell_kind"])
    arm = str(task["arm"])
    mode = str(task["mode"])
    effort = str(task["effort"])
    episode_handle = str(task["episode_handle"])
    exported_v20_bank = task.get("exported_v20_donor_bank")

    t0 = time.perf_counter()
    if kind == "control":
        if arm == "Scaffold_Only_Shortcut":
            out = run_scaffold_only_shortcut(pipe_broker.partial_xml, pipe_broker.sedml, broker=pipe_broker)  # type: ignore[arg-type]
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": pipe_broker.locked_submission_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": 1.0,
                "budget": pipe_broker.budget.receipt(),
                "probe_log": list(pipe_broker.probe_log),
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": {"version": "v2.1", "control_arm": arm, "stale_finalist_count": 0, "mid_object_truncation_count": 0},
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        if arm == "Native_SINDy_B2":
            out = run_native_sindy_b2_anchor(pipe_broker)  # type: ignore[arg-type]
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": pipe_broker.locked_submission_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": 1.0,
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": {"version": "v2.1", "control_arm": arm, "deriv_r2": out.get("deriv_r2", 0.0), "stale_finalist_count": 0, "mid_object_truncation_count": 0},
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        if arm == "Classical_SINDy_Tminus":
            out = run_classical_sindy_tminus(pipe_broker)  # type: ignore[arg-type]
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": pipe_broker.locked_submission_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": dict(out.get("diagnostics", {}), version="v2.1", historical_implementation="v2.0_stage05", stale_finalist_count=0, mid_object_truncation_count=0),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        if arm == "Zero_Token_Full_Twin":
            out = run_zero_token_full_twin(pipe_broker, donor_bank=exported_v20_bank, recipient_family="__anonymized__")  # type: ignore[arg-type]
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": pipe_broker.locked_submission_xml is None,
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": dict(out.get("diagnostics", {}), version="v2.1", historical_implementation="v2.0_stage05", stale_finalist_count=0, mid_object_truncation_count=0),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        if arm == "Classical_SINDy_Tminus_v21_Hard":
            out = run_classical_sindy_tminus_v21_hard(pipe_broker)
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": bool(out.get("abstained", pipe_broker.locked_submission_xml is None)),
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": dict(out.get("diagnostics", {}), version="v2.1", engine_matched="v2.1_hard", stale_finalist_count=0, mid_object_truncation_count=0),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        if arm == "Zero_Token_Full_Twin_v21_Hard":
            out = run_zero_token_full_twin_v21_hard(pipe_broker)
            return {
                "cell_kind": kind,
                "arm": arm,
                "actual_slots": 0,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 0,
                "worker_locked_sha256": pipe_broker.locked_submission_sha256,
                "abstained": bool(out.get("abstained", pipe_broker.locked_submission_xml is None)),
                "num_added": int(out.get("num_added", 0)),
                "train_smape": float(out.get("train_smape", 1.0)),
                "budget": out["budget"],
                "probe_log": out["probe_log"],
                "llm_slot_logs": [],
                "rendered_prompts": [],
                "diagnostics": dict(out.get("diagnostics", {}), version="v2.1", engine_matched="v2.1_hard", stale_finalist_count=0, mid_object_truncation_count=0),
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        raise ValueError(f"Unknown control arm: {arm}")

    if kind == "paid":
        if mode == "pilot10b_live":
            acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
            if acct != PINNED_CODEX_ACCOUNT:
                raise RuntimeError(
                    f"Worker account check failed in pilot10b_live: CODEX_ROUTER_ACCOUNT={acct!r} != {PINNED_CODEX_ACCOUNT!r}"
                )
            if os.environ.get("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0").strip() != "0":
                raise RuntimeError("CODEX_ROUTER_BACKUP_AUTO_REDEEM must be '0' in pilot10b_live!")
            llm_client: Any = CodexCLIZl701465Client(
                model="gpt-6.2-sol",
                effort=effort,
                max_input_tokens=V21_HARD_MAX_INPUT_TOKENS,
                max_output_tokens=V21_MAX_OUTPUT_TOKENS,
                timeout_sec=240,
                max_transport_retries=0,
                launch_ledger_path=None,
                max_global_launches=int(task.get("max_global_launches") or 240),
                reserve_slot_fn=pipe_broker.reserve_live_launch_slot,
            )
        elif mode == "zero_paid_admission":
            llm_client = ScriptedMockLLMClient(
                _v21_deterministic_parity_responder,
                effort=effort,
                max_input_tokens=V21_HARD_MAX_INPUT_TOKENS,
                max_output_tokens=V21_MAX_OUTPUT_TOKENS,
            )
        else:
            raise ValueError(f"Unexpected paid mode: {mode!r}")

        ep_out = run_v21_paid_six_arm_episode(
            arm,
            pipe_broker,
            llm_client,
            episode_handle=episode_handle,
            original_model_id=None,
            relabeler=None,  # Already relabeled out-of-process by parent evaluator!
            target_max_input_tokens=V21_TARGET_MAX_INPUT_TOKENS,
            max_output_tokens_hint=V21_MAX_OUTPUT_TOKENS,
        )
        return {
            "cell_kind": kind,
            "arm": arm,
            "episode_handle": episode_handle,
            "actual_slots": len(ep_out["llm_slot_logs"]),
            "total_cli_launches": int(ep_out["total_cli_launches"]),
            "live_cli_launches": int(ep_out.get("live_cli_launches", ep_out["total_cli_launches"])),
            "mock_slot_calls": int(ep_out.get("mock_slot_calls", 0)),
            "worker_locked_sha256": ep_out["relabeled_locked_xml_sha256"],
            "locked_executable_struct_hash": ep_out["locked_executable_struct_hash"],
            "abstained": bool(ep_out["abstained"]),
            "num_added": int(ep_out["num_added"]),
            "train_smape": float(ep_out["train_smape"]),
            "budget": ep_out["budget"],
            "probe_log": ep_out["probe_log"],
            "llm_slot_logs": ep_out["llm_slot_logs"],
            "rendered_prompts": ep_out["rendered_prompts"],
            "diagnostics": ep_out["diagnostics"],
            "wall_sec": round(time.perf_counter() - t0, 4),
        }

    raise ValueError(f"Unknown cell_kind: {kind!r}")


def _execute_v21_cell_over_pipe(worker_task_opaque: dict[str, Any], child_conn: Any) -> None:
    """
    Isolated `spawn` worker entry point (Closing Codex Pass 2 P0-1!):
      - Changes working directory into an isolated empty tempdir (`os.chdir(worker_sandbox_dir)`),
        or strictly `os.chdir("/")` whenever `/tmp` is read-only (`EROFS`), verifying
        `Path.cwd().resolve() != WORKTREE.resolve()` BEFORE installing the audit hook so workers
        NEVER inherit or execute inside the repository working directory!
      - Installs `install_v21_worker_filesystem_audit_hook()` blocking ANY runtime access to
        `truth.xml`, `00_private_oracle_secrets`, frozen manifests, launch ledgers, or corpus directories,
      - Uses `V21PipeOracleBrokerClient` enforcing pre-dispatch `verify_prompt_zero_leak` and
        parent-managed `reserve_live_launch_slot` RPCs!
    """
    worker_sandbox_dir: str | None = None
    try:
        try:
            worker_sandbox_dir = tempfile.mkdtemp(prefix="hegel_v21_worker_cwd_")
            os.chdir(worker_sandbox_dir)
        except OSError:
            worker_sandbox_dir = None
            os.chdir("/")
        if Path.cwd().resolve() == WORKTREE.resolve():
            raise RuntimeError("Worker failed to leave repository working directory before execution!")
        install_v21_worker_filesystem_audit_hook()

        max_perts = 0 if worker_task_opaque["arm"] == "Scaffold_Only_Shortcut" else 2
        pipe_broker = V21PipeOracleBrokerClient(
            child_conn,
            partial_xml=str(worker_task_opaque["partial_xml"]),
            sedml=worker_task_opaque["sedml"],
            action_menu=list(worker_task_opaque["action_menu"]),
            budget=NumericalBudget(max_perts=max_perts),
        )
        res = _run_v21_worker_cell_with_broker(worker_task_opaque, pipe_broker)
        child_conn.send(("done", res))
    except BaseException:
        try:
            child_conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        try:
            child_conn.close()
        except Exception:
            pass
        if worker_sandbox_dir is not None:
            shutil.rmtree(worker_sandbox_dir, ignore_errors=True)


def _aggregate_v21_scored_arm(records: Sequence[dict[str, Any]], arm_key: str) -> dict[str, Any]:
    rows = [r for r in records if arm_key in r.get("arms", {})]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    f1m = [r["arms"][arm_key]["score"]["primary_f1_with_mod"] for r in rows]
    f1nm = [r["arms"][arm_key]["score"]["primary_f1_without_mod"] for r in rows]
    obs_s = [r["arms"][arm_key]["score"]["primary_observe_smape"] for r in rows]
    ho_s = [r["arms"][arm_key]["score"]["primary_heldout_smape"] for r in rows]
    exec_ok = sum(1 for r in rows if r["arms"][arm_key]["score"]["execution_ok"])
    mean_sims = float(np.mean([r["arms"][arm_key]["budget"]["forward_sims"] for r in rows]))
    mean_wall = float(np.mean([r["arms"][arm_key]["wall_sec"] for r in rows]))
    return {
        "n": n,
        "execution_ok": f"{exec_ok}/{n}",
        "mean_f1_with_mod": round(float(np.mean(f1m)), 6),
        "median_f1_with_mod": round(float(np.median(f1m)), 6),
        "mean_f1_without_mod": round(float(np.mean(f1nm)), 6),
        "mean_observe_smape": round(float(np.mean(obs_s)), 6),
        "mean_heldout_smape": round(float(np.mean(ho_s)), 6),
        "median_heldout_smape": round(float(np.median(ho_s)), 6),
        "mean_forward_sims": round(mean_sims, 2),
        "mean_wall_sec": round(mean_wall, 4),
    }


def _call_build_v21_frozen_eval_panels(
    instances: list[dict[str, Any]],
    v21_split: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    from hegel_v2_scigym import protocol_v2 as pv2

    fn = getattr(pv2, "build_v21_frozen_eval_panels")
    sig = inspect.signature(fn)
    accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kw: dict[str, Any] = {}
    if "secret_name" in sig.parameters or accepts_kw:
        kw["secret_name"] = "clock5_12_v21_paired_eval_secret.json"
    if "manifest_path" in sig.parameters or accepts_kw:
        kw["manifest_path"] = manifest_path
    return fn(instances, v21_split, **kw)


def _execute_cells_out_of_process_and_score(
    *,
    mode: str,
    effort: str,
    workers: int,
    target_models: Sequence[str],
    arms_to_run: Sequence[str],
    by_id: dict[str, dict[str, Any]],
    model_to_family: dict[str, str],
    model_to_split_role: dict[str, str],
    panels_by_model: dict[str, dict[str, Any]],
    panel_manifest_sha256: str,
    release_manifest_sha256: str,
    executable_code_sha256: str,
    hmac_secret_hex: str,
    exported_v20_banks_by_model: dict[str, dict[str, Any]],
    checkpoint_dir: Path,
    launch_ledger_path: Path | None,
    max_global_launches: int | None,
) -> dict[str, Any]:
    """
    Executes `(model_id, arm)` tasks across isolated `spawn` IPC pipe workers with:
      - Private-HMAC salted `episode_handle` permutation (`build_salted_episode_handle_map`) AND
        non-accession task scheduling sorted strictly by `(episode_handle, arm_idx)` (Closing P0-2!),
      - Parent-side `OpaqueEpisodeRelabeler` wrapping on ALL 12 arms (`100%` of workers — ZERO workers
        ever receive unwrapped SBML IDs or skip parent zero-leak auditing!),
      - Pre-dispatch `verify_prompt_zero_leak` and parent-managed `reserve_live_launch_slot` RPCs
        (`launch_ledger_path` NEVER enters worker memory!),
      - Parent-only SBML unmapping AFTER write-once lock,
      - Parent-only full-payload HMAC-SHA256 authenticated checkpoints + `expected_episode_handle`
        binding + full SBML scaffold validation on resume!
    """
    paid_set = set(V21_PAID_SIX_ARMS)
    control_ns = f"v21_{mode}_{effort}_controls"
    paid_ns = f"v21_{mode}_{effort}_paid"

    episode_handles_by_mid = build_salted_episode_handle_map(
        target_models,
        mode=mode,
        hmac_secret_hex=hmac_secret_hex,
    )
    # Schedule strictly in opaque `EPISODE_01 .. EPISODE_N` order, NEVER sorted `BIOMD` accession order!
    ordered_mids_by_handle = sorted(target_models, key=lambda m: episode_handles_by_mid[m])

    parent_model_cache: dict[str, tuple[str, str, Any]] = {}
    for mid in ordered_mids_by_handle:
        inst = by_id[mid]
        parent_model_cache[mid] = (
            inst["truth_xml_path"].read_text(encoding="utf-8"),
            inst["partial_xml_path"].read_text(encoding="utf-8"),
            parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8")),
        )

    tasks: list[dict[str, Any]] = []
    for mid in ordered_mids_by_handle:
        for arm in arms_to_run:
            is_paid = arm in paid_set
            ns = paid_ns if is_paid else control_ns
            ckpt = _checkpoint_path(checkpoint_dir, ns, mid, arm)
            tasks.append({
                "cell_kind": "paid" if is_paid else "control",
                "mode": mode,
                "effort": effort,
                "panel_manifest_sha256": panel_manifest_sha256,
                "release_manifest_sha256": release_manifest_sha256,
                "expected_slots": 4 if is_paid else 0,
                "model_id": mid,
                "episode_handle": episode_handles_by_mid[mid],
                "arm": arm,
                "exported_v20_donor_bank": exported_v20_banks_by_model[mid] if arm == "Zero_Token_Full_Twin" else None,
                "checkpoint_path": str(ckpt),
                "max_global_launches": max_global_launches if (is_paid and mode == "pilot10b_live") else None,
            })

    reused_flags: dict[tuple[str, str], bool] = {}
    parent_locked_shas: dict[tuple[str, str], str | None] = {}
    pending_tasks: list[dict[str, Any]] = []
    idx_done = 0

    for t_spec in tasks:
        _, p_xml_for_ckpt, _ = parent_model_cache[str(t_spec["model_id"])]
        ckpt_cached = _load_valid_v21_checkpoint(
            Path(t_spec["checkpoint_path"]),
            expected_mode=str(t_spec["mode"]),
            expected_model_id=str(t_spec["model_id"]),
            expected_episode_handle=str(t_spec["episode_handle"]),
            expected_arm=str(t_spec["arm"]),
            expected_effort=str(t_spec["effort"]),
            expected_manifest_sha256=str(t_spec["panel_manifest_sha256"]),
            expected_release_manifest_sha256=release_manifest_sha256,
            expected_executable_code_sha256=executable_code_sha256,
            expected_partial_xml=p_xml_for_ckpt,
            hmac_secret_hex=hmac_secret_hex,
            expected_slots=int(t_spec["expected_slots"]),
        )
        if ckpt_cached is not None:
            key = (str(t_spec["model_id"]), str(t_spec["arm"]))
            reused_flags[key] = True
            parent_locked_shas[key] = ckpt_cached["locked_xml_sha256"]
            idx_done += 1
            print(
                f"  [{idx_done:3d}/{len(tasks):3d}] CKPT {t_spec['episode_handle']} ({t_spec['model_id']}) :: {t_spec['arm']:32s} | "
                f"abstained={str(ckpt_cached['abstained']):5s} added={ckpt_cached['num_added']:2d} "
                f"sims={ckpt_cached['budget']['forward_sims']:4d}",
                flush=True,
            )
        else:
            pending_tasks.append(t_spec)

    ctx_mp = mp.get_context("spawn")
    active: dict[Any, dict[str, Any]] = {}
    queue_idx = 0

    def _launch_next_worker() -> None:
        nonlocal queue_idx
        while len(active) < workers and queue_idx < len(pending_tasks):
            t_spec = pending_tasks[queue_idx]
            queue_idx += 1
            mid_t = str(t_spec["model_id"])
            arm_t = str(t_spec["arm"])
            ep_handle = str(t_spec["episode_handle"])
            t_xml, p_xml, sed_t = parent_model_cache[mid_t]
            max_p = 0 if arm_t == "Scaffold_Only_Shortcut" else 2
            p_broker = ExperimentBroker(t_xml, p_xml, sed_t, budget=NumericalBudget(max_perts=max_p))

            # Wrap ALL 12 arms (paid + v2.1 controls + historical controls!) in OpaqueEpisodeRelabeler!
            relabeler = _construct_relabeler(
                p_xml,
                original_model_id=mid_t,
                episode_handle=ep_handle,
                action_menu=p_broker.action_menu,
            )
            worker_partial_xml = _get_relabeled_partial_xml(relabeler)
            worker_action_menu = _map_action_menu_opaque(relabeler, p_broker.action_menu)

            # Strip `model_id`, `checkpoint_path`, and `launch_ledger_path` from worker payload!
            worker_task_opaque = {
                "cell_kind": t_spec["cell_kind"],
                "mode": t_spec["mode"],
                "effort": t_spec["effort"],
                "episode_handle": ep_handle,
                "arm": arm_t,
                "partial_xml": worker_partial_xml,
                "sedml": sed_t,
                "action_menu": worker_action_menu,
                "exported_v20_donor_bank": t_spec["exported_v20_donor_bank"],
                "max_global_launches": t_spec["max_global_launches"],
            }

            parent_conn, child_conn = ctx_mp.Pipe(duplex=True)
            proc = ctx_mp.Process(target=_execute_v21_cell_over_pipe, args=(worker_task_opaque, child_conn))
            proc.start()
            child_conn.close()
            active[parent_conn] = {
                "proc": proc,
                "broker": p_broker,
                "relabeler": relabeler,
                "worker_action_menu": worker_action_menu,
                "relabeled_locked_sha256": None,
                "parent_predispatch_audits": 0,
                "task": t_spec,
            }

    try:
        _launch_next_worker()
        while active:
            ready = mp_conn.wait(list(active.keys()), timeout=0.05)
            for conn in ready:
                slot_info = active.get(conn)
                if slot_info is None:
                    continue
                p_broker: ExperimentBroker = slot_info["broker"]
                relabeler = slot_info["relabeler"]
                t_spec = slot_info["task"]
                proc = slot_info["proc"]
                try:
                    msg = conn.recv()
                except EOFError:
                    proc.join(timeout=5.0)
                    conn.close()
                    del active[conn]
                    raise RuntimeError(f"Worker exited prematurely without locking for {t_spec['model_id']}::{t_spec['arm']}")

                op = msg[0]
                if op == "get_baseline":
                    raw_obs = p_broker.get_baseline()
                    obs_out = relabeler.map_observation(raw_obs)
                    obs_list_out = [relabeler.map_observation(o) for o in p_broker.observations]
                    jit_out = _map_jitter_dict_opaque(relabeler, p_broker.jitter_by_cid)
                    conn.send({
                        "ok": True,
                        "obs": obs_out,
                        "observations": obs_list_out,
                        "jitter_by_cid": jit_out,
                    })
                elif op == "request_perturbation":
                    _, req_cid, req_note = msg
                    req_cid_str = str(req_cid)
                    try:
                        orig_cid = relabeler.unmap_condition_id(req_cid_str) if req_cid_str else ""
                    except Exception:
                        orig_cid = "__illegal_opaque_cid__"
                    raw_obs = p_broker.request_perturbation(orig_cid, prospective_note=req_note)
                    obs_out = relabeler.map_observation(raw_obs) if raw_obs is not None else None
                    obs_list_out = [relabeler.map_observation(o) for o in p_broker.observations]
                    jit_out = _map_jitter_dict_opaque(relabeler, p_broker.jitter_by_cid)
                    plog_out = []
                    for pl in p_broker.probe_log:
                        plc = dict(pl)
                        orig_pc = str(plc.get("condition_id", ""))
                        if orig_pc and orig_pc != "__illegal_opaque_cid__":
                            try:
                                plc["condition_id"] = relabeler.map_condition_id(orig_pc)
                            except Exception:
                                plc["condition_id"] = req_cid_str
                        else:
                            plc["condition_id"] = req_cid_str
                        plog_out.append(plc)
                    conn.send({
                        "ok": True,
                        "obs": obs_out,
                        "perts_used": int(p_broker.budget.perts_used),
                        "observations": obs_list_out,
                        "jitter_by_cid": jit_out,
                        "probe_log": plog_out,
                    })
                elif op == "verify_prompt_zero_leak":
                    _, prompt_txt, req_receipts = msg
                    try:
                        p_aud = run_zero_identifier_leak_audit_or_raise(
                            relabeler,
                            rendered_prompts=[str(prompt_txt)],
                            action_menu=slot_info["worker_action_menu"],
                            receipts=req_receipts if req_receipts is not None else {},
                        )
                        slot_info["parent_predispatch_audits"] = int(slot_info["parent_predispatch_audits"]) + 1
                        conn.send({
                            "ok": True,
                            "passed": bool(p_aud["passed"]),
                            "leak_count": int(p_aud["leak_count"]),
                            "audited_prompts": 1,
                        })
                    except Exception as exc:
                        conn.send({"ok": False, "passed": False, "error": str(exc)[:240]})
                        proc.join(timeout=5.0)
                        conn.close()
                        del active[conn]
                        raise RuntimeError(
                            f"Parent pre-dispatch zero-leak RPC blocked prompt before LLM call on {t_spec['model_id']}::{t_spec['arm']}: {exc}"
                        ) from exc
                elif op == "reserve_live_launch_slot":
                    _, req_meta = msg
                    if t_spec["cell_kind"] != "paid" or mode != "pilot10b_live" or launch_ledger_path is None:
                        conn.send({"ok": False, "error": "live_launch_not_authorized_for_cell"})
                        continue
                    raw_slot = req_meta.get("slot") if isinstance(req_meta, dict) else None
                    exp_s = int(t_spec["expected_slots"])
                    if not isinstance(raw_slot, int) or isinstance(raw_slot, bool) or raw_slot < 0 or raw_slot >= exp_s:
                        conn.send({"ok": False, "error": f"invalid_slot_index:{raw_slot!r}"})
                        continue
                    reservation = _parent_reserve_global_launch_slot(
                        launch_ledger_path=launch_ledger_path,
                        max_global_launches=int(max_global_launches or 240),
                        episode_handle=str(t_spec["episode_handle"]),
                        arm=str(t_spec["arm"]),
                        slot=int(raw_slot),
                        model=str((req_meta or {}).get("model") or "gpt-6.2-sol"),
                        effort=str(t_spec["effort"]),
                    )
                    conn.send({"ok": True, **reservation})
                elif op == "lock_submission":
                    _, worker_xml, _ = msg
                    slot_info["relabeled_locked_sha256"] = (
                        hashlib.sha256(worker_xml.encode("utf-8")).hexdigest() if isinstance(worker_xml, str) else None
                    )
                    # PARENT-ONLY UNMAPPING strictly AFTER write-once worker lock!
                    unmapped_xml = relabeler.unmap_sbml_xml(worker_xml) if worker_xml is not None else None
                    lrec = p_broker.lock_submission(unmapped_xml)
                    conn.send({
                        "ok": True,
                        "receipt": {
                            "locked": bool(lrec["locked"]),
                            "abstained": bool(lrec["abstained"]),
                            "locked_submission_sha256": slot_info["relabeled_locked_sha256"],
                        },
                    })
                elif op == "done":
                    _, cell_res = msg
                    proc.join(timeout=10.0)
                    conn.close()
                    del active[conn]

                    key = (str(t_spec["model_id"]), str(t_spec["arm"]))
                    if not p_broker.locked:
                        raise RuntimeError(f"Parent-oracle lock missing for {key}!")
                    if slot_info["relabeled_locked_sha256"] != cell_res.get("worker_locked_sha256"):
                        raise RuntimeError(
                            f"Worker-vs-parent relabeled lock SHA mismatch for {key}: "
                            f"{slot_info['relabeled_locked_sha256']!r} != {cell_res.get('worker_locked_sha256')!r}"
                        )
                    if bool(p_broker.abstained) != bool(cell_res.get("abstained")):
                        raise RuntimeError(f"Parent-oracle abstention mismatch for {key}!")

                    exp_slots = int(t_spec["expected_slots"])
                    if exp_slots > 0 and int(slot_info["parent_predispatch_audits"]) != exp_slots:
                        raise RuntimeError(
                            f"Pre-dispatch zero-leak audit count mismatch for {key}: "
                            f"{slot_info['parent_predispatch_audits']} != {exp_slots}"
                        )

                    # Parent-side ZERO IDENTIFIER LEAK AUDIT across ALL 12 arms (prompts, action menu, and receipts)!
                    prompts_to_audit = list(cell_res.get("rendered_prompts") or [])
                    receipts_to_audit = {
                        "episode_handle": t_spec["episode_handle"],
                        "probe_log": cell_res.get("probe_log"),
                        "llm_slot_logs": cell_res.get("llm_slot_logs"),
                        "diagnostics": cell_res.get("diagnostics"),
                    }
                    parent_leak_audit = run_zero_identifier_leak_audit_or_raise(
                        relabeler,
                        rendered_prompts=prompts_to_audit,
                        action_menu=slot_info["worker_action_menu"],
                        receipts=receipts_to_audit,
                    )

                    live_launches_c = int(cell_res.get("live_cli_launches", cell_res["total_cli_launches"]))
                    mock_calls_c = int(cell_res.get("mock_slot_calls", 0))

                    ckpt_payload: dict[str, Any] = {
                        "version": "v2.1",
                        "status": "locked_complete",
                        "parent_lock_confirmed": True,
                        "cell_kind": t_spec["cell_kind"],
                        "mode": t_spec["mode"],
                        "model_id": t_spec["model_id"],
                        "episode_handle": t_spec["episode_handle"],
                        "arm": t_spec["arm"],
                        "effort": t_spec["effort"],
                        "release_manifest_sha256": release_manifest_sha256,
                        "executable_code_sha256": executable_code_sha256,
                        "panel_manifest_sha256": t_spec["panel_manifest_sha256"],
                        "expected_slots": exp_slots,
                        "actual_slots": int(cell_res["actual_slots"]),
                        "total_cli_launches": live_launches_c,
                        "live_cli_launches": live_launches_c,
                        "mock_slot_calls": mock_calls_c,
                        "pred_xml": p_broker.locked_submission_xml,
                        "locked_xml_sha256": p_broker.locked_submission_sha256,
                        "relabeled_locked_xml_sha256": slot_info["relabeled_locked_sha256"],
                        "locked_executable_struct_hash": cell_res.get("locked_executable_struct_hash"),
                        "abstained": bool(p_broker.abstained),
                        "num_added": int(cell_res["num_added"]),
                        "train_smape": float(cell_res["train_smape"]),
                        "budget": cell_res["budget"],
                        "probe_log": cell_res["probe_log"],
                        "llm_slot_logs": cell_res["llm_slot_logs"],
                        "diagnostics": cell_res["diagnostics"],
                        "parent_predispatch_prompt_audits": int(slot_info["parent_predispatch_audits"]),
                        "parent_zero_identifier_leak_audit": {
                            "passed": bool(parent_leak_audit["passed"]),
                            "leak_count": int(parent_leak_audit["leak_count"]),
                            "audited_prompts": int(parent_leak_audit["audited_prompts"]),
                        },
                        "wall_sec": float(cell_res["wall_sec"]),
                    }
                    ckpt_payload["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(
                        ckpt_payload, hmac_secret_hex
                    )
                    _atomic_write_json(Path(t_spec["checkpoint_path"]), ckpt_payload)
                    reused_flags[key] = False
                    parent_locked_shas[key] = p_broker.locked_submission_sha256
                    idx_done += 1
                    print(
                        f"  [{idx_done:3d}/{len(tasks):3d}] LOCK {t_spec['episode_handle']} ({t_spec['model_id']}) :: {t_spec['arm']:32s} | "
                        f"abstained={str(p_broker.abstained):5s} added={cell_res['num_added']:2d} "
                        f"sims={cell_res['budget']['forward_sims']:4d} wall={cell_res['wall_sec']:.2f}s",
                        flush=True,
                    )
                    _launch_next_worker()
                elif op == "error":
                    _, tb_str = msg
                    proc.join(timeout=5.0)
                    conn.close()
                    del active[conn]
                    raise RuntimeError(f"Worker failed for {t_spec['model_id']}::{t_spec['arm']}:\n{tb_str}")
                else:
                    raise RuntimeError(f"Unknown IPC pipe op: {op!r}")
    finally:
        for conn, slot_info in list(active.items()):
            try:
                slot_info["proc"].terminate()
                slot_info["proc"].join(timeout=2.0)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass

    # STRICT DEFERRED-SCORING BARRIER: load & verify EVERY HMAC-bound checkpoint from disk BEFORE scoring!
    verified_cells: dict[tuple[str, str], dict[str, Any]] = {}
    for t_spec in tasks:
        _, p_xml_for_ckpt, _ = parent_model_cache[str(t_spec["model_id"])]
        v_ckpt = _load_valid_v21_checkpoint(
            Path(t_spec["checkpoint_path"]),
            expected_mode=str(t_spec["mode"]),
            expected_model_id=str(t_spec["model_id"]),
            expected_episode_handle=str(t_spec["episode_handle"]),
            expected_arm=str(t_spec["arm"]),
            expected_effort=str(t_spec["effort"]),
            expected_manifest_sha256=str(t_spec["panel_manifest_sha256"]),
            expected_release_manifest_sha256=release_manifest_sha256,
            expected_executable_code_sha256=executable_code_sha256,
            expected_partial_xml=p_xml_for_ckpt,
            hmac_secret_hex=hmac_secret_hex,
            expected_slots=int(t_spec["expected_slots"]),
        )
        if v_ckpt is None:
            raise RuntimeError(f"v2.1 deferred-scoring barrier rejected checkpoint: {t_spec['checkpoint_path']}")
        key = (str(t_spec["model_id"]), str(t_spec["arm"]))
        if key in parent_locked_shas and v_ckpt["locked_xml_sha256"] != parent_locked_shas[key]:
            raise RuntimeError(f"Deferred-scoring barrier SHA mismatch on {key}")
        vc = dict(v_ckpt)
        vc["reused_from_checkpoint"] = bool(reused_flags.get(key, False))
        verified_cells[key] = vc

    # Deferred Hidden-Panel Scoring & Hygiene Aggregation
    records: list[dict[str, Any]] = []
    paid_calls_spent = 0
    total_mock_slot_calls = 0
    only_zl_account = True
    total_identifier_leaks = 0
    total_stale_finalists = 0
    total_mid_object_truncations = 0
    max_input_tokens_observed = 0

    for mid in target_models:
        t_xml, p_xml, sedml = parent_model_cache[mid]
        panel = panels_by_model[mid]
        fam = model_to_family[mid]
        arm_entries: dict[str, Any] = {}

        for a_name in arms_to_run:
            cell = verified_cells[(mid, a_name)]
            pred_xml = cell["pred_xml"]
            sc = score_locked_submission(t_xml, p_xml, pred_xml, sedml, panel, reject_inert=True)
            mod_audit = audit_modifier_mismatch(t_xml, p_xml, pred_xml)
            slot_logs = cell.get("llm_slot_logs", [])
            diag = cell.get("diagnostics", {})
            cell_live_launches = int(cell.get("live_cli_launches", cell.get("total_cli_launches", 0)))
            cell_mock_calls = int(cell.get("mock_slot_calls", 0))
            total_mock_slot_calls += cell_mock_calls

            total_stale_finalists += int(diag.get("stale_finalist_count", 0))
            total_mid_object_truncations += int(diag.get("mid_object_truncation_count", 0))
            leak_rec = cell["parent_zero_identifier_leak_audit"]
            total_identifier_leaks += int(leak_rec.get("leak_count", 0))

            for sl in slot_logs:
                max_input_tokens_observed = max(max_input_tokens_observed, int(sl.get("estimated_input_tokens", 0)))
                if not sl.get("zero_mid_object_truncation", True):
                    total_mid_object_truncations += 1

            if mode == "pilot10b_live" and cell["cell_kind"] == "paid":
                paid_calls_spent += cell_live_launches
                if any(s.get("account") != PINNED_CODEX_ACCOUNT for s in slot_logs):
                    only_zl_account = False

            arm_entries[a_name] = {
                "episode_handle": cell["episode_handle"],
                "locked_xml_sha256": cell["locked_xml_sha256"],
                "relabeled_locked_xml_sha256": cell.get("relabeled_locked_xml_sha256"),
                "abstained": cell["abstained"],
                "num_added": cell["num_added"],
                "train_smape": cell["train_smape"],
                "actual_slots": cell["actual_slots"],
                "total_cli_launches": cell_live_launches,
                "live_cli_launches": cell_live_launches,
                "mock_slot_calls": cell_mock_calls,
                "wall_sec": cell["wall_sec"],
                "reused_from_checkpoint": cell["reused_from_checkpoint"],
                "budget": cell["budget"],
                "probe_log": cell["probe_log"],
                "llm_slot_logs": slot_logs,
                "diagnostics": diag,
                "parent_predispatch_prompt_audits": cell.get("parent_predispatch_prompt_audits", 0),
                "parent_zero_identifier_leak_audit": cell["parent_zero_identifier_leak_audit"],
                "score": sc,
                "modifier_mismatch_audit": mod_audit,
            }

        records.append({
            "model_id": mid,
            "episode_handle": episode_handles_by_mid[mid],
            "family_id": fam,
            "split_role": model_to_split_role.get(mid, "unknown"),
            "panel_sha256": panel["panel_sha256"],
            "arms": arm_entries,
        })

    ledger_reconciliation: dict[str, Any] | None = None
    if mode == "pilot10b_live":
        ledger_reconciliation = reconcile_v21_live_launch_ledger(
            verified_cells.values(),
            launch_ledger_path,
            max_global_launches=int(max_global_launches or 240),
        )
        uncharged = int(ledger_reconciliation["uncharged_calls"])
        if not ledger_reconciliation["only_zl_account"]:
            only_zl_account = False
    else:
        uncharged = compute_total_uncharged_calls(verified_cells.values())

    aggregates = {a: _aggregate_v21_scored_arm(records, a) for a in arms_to_run}
    return {
        "records": records,
        "aggregates": aggregates,
        "paid_llm_calls_spent": paid_calls_spent,
        "total_live_cli_launches": paid_calls_spent,
        "total_mock_slot_calls": int(total_mock_slot_calls),
        "uncharged_calls": int(uncharged),
        "only_zl_account": only_zl_account,
        "launch_ledger_reconciliation": ledger_reconciliation,
        "identifier_leak_count": int(total_identifier_leaks),
        "stale_finalist_count": int(total_stale_finalists),
        "mid_object_truncation_count": int(total_mid_object_truncations),
        "max_slot_estimated_input_tokens": int(max_input_tokens_observed),
    }


def run_v21_pipeline(
    *,
    mode: str = "zero_paid_admission",
    authorize_pilot10b_spend: bool = False,
    workers: int = 1,
    effort: str = "medium",
    checkpoint_dir: Path | None = None,
    output_json: Path | None = None,
    max_models: int | None = None,
    skip_synthetic_in_smoke: bool = False,
    release_manifest_path: Path = V21_FROZEN_RELEASE_MANIFEST_PATH,
) -> dict[str, Any]:
    """
    Main entry point for `run_clock5_12_v21.py`:
      - `--mode zero_paid_admission` (0 paid calls!): executes synthetic architectural-leverage suite,
        frozen `10A / 10B / Final-15` whole-family split & fresh panel commitment verification,
        anonymized v2.0 donor bank for the historical Stage 0.5 twin control only
        (v2.1 sets `tplus_cross_model_transfer_enabled=False`),
        v2.1 engine-matched controls + non-saturation check on Pilot-10A, and 6-arm mock parity on Pilot-10A!
      - `--mode pilot10b_live`: STRICTLY gated behind `authorize_pilot10b_spend=True` and
        `CODEX_ROUTER_ACCOUNT=zl701465` (`CODEX_ROUTER_BACKUP_AUTO_REDEEM=0`), with dedicated
        240-launch global ledger!
    """
    if mode not in ("zero_paid_admission", "pilot10b_live"):
        raise ValueError(f"Unsupported v2.1 mode: {mode!r}")
    if effort not in ("medium", "high"):
        raise ValueError(f"Unsupported effort: {effort!r}")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    if mode == "pilot10b_live":
        if not authorize_pilot10b_spend:
            raise PermissionError(
                "BLOCKED: --mode pilot10b_live is STRICTLY gated behind --authorize-pilot10b-spend! "
                "Refusing to fire live paid calls without explicit authorization."
            )
        acct = os.environ.get("CODEX_ROUTER_ACCOUNT", "").strip()
        if acct != PINNED_CODEX_ACCOUNT:
            raise RuntimeError(
                f"CRITICAL MANDATE: --mode pilot10b_live requires CODEX_ROUTER_ACCOUNT={PINNED_CODEX_ACCOUNT} "
                f"(got {acct!r}). Aborting before spending any call!"
            )
        os.environ["CODEX_ROUTER_ACCOUNT"] = PINNED_CODEX_ACCOUNT
        os.environ["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] = "0"
        if max_models is not None:
            raise ValueError("--max-models subsetting is forbidden in pilot10b_live mode")

    t0_all = time.perf_counter()
    from hegel_v2_scigym import protocol_v2 as pv2
    from hegel_v2_scigym.v21_synthetic_admission import run_v21_synthetic_admission_suite

    exec_dir = DEFAULT_V21_PILOT10B_DIR if mode == "pilot10b_live" else DEFAULT_V21_ZERO_PAID_DIR
    eff_ckpt_dir = checkpoint_dir if checkpoint_dir is not None else (exec_dir / "checkpoints")

    # 1. Verify 0 Dev/Sealed bytes on disk + load 35 Source instances
    inv = audit_source_only_inventory(verify_sha256=True)
    if not inv.get("dev_and_sealed_zero_bytes_on_disk", False) or int(inv.get("source_count", 0)) != 35:
        raise RuntimeError(f"Blind-split breach in Source inventory: {inv}")
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}

    # 2. Verify frozen outcome-independent whole-family `10A / 10B / Final-15` split
    split_v1 = build_frozen_pilot_split_v1(instances)
    v21_split = pv2.build_frozen_v21_source_split(instances)
    pilot_10a = sorted(v21_split.get("pilot_10a") or v21_split.get("pilot_10") or split_v1["pilot_10"])
    pilot_10b = sorted(v21_split["pilot_10b"])
    final_15 = sorted(v21_split["final_15"])
    model_to_family = dict(v21_split["model_to_family"])

    fam_10a = {model_to_family[m] for m in pilot_10a}
    fam_10b = {model_to_family[m] for m in pilot_10b}
    fam_f15 = {model_to_family[m] for m in final_15}
    if len(pilot_10a) != 10 or len(pilot_10b) != 10 or len(final_15) != 15:
        raise RuntimeError(f"Invalid v2.1 split sizes: 10A={len(pilot_10a)}, 10B={len(pilot_10b)}, F15={len(final_15)}")
    if (fam_10a & fam_10b) or (fam_10a & fam_f15) or (fam_10b & fam_f15):
        raise RuntimeError("Family overlap detected across Pilot-10A / Pilot-10B / Final-15!")

    v21_panel_manifest_path = DEFAULT_V21_PILOT10B_DIR / "clock5_12_v21_eval_frozen_panel_manifest.json"
    v21_panel_pack = _call_build_v21_frozen_eval_panels(instances, v21_split, v21_panel_manifest_path)

    # 3. Freeze or strictly verify deterministic non-secret `v21_frozen_release_manifest.json` (NO T+ donor bank!)
    fold_a_set = set(split_v1["fold_a_5"])
    hmac_secret_hex = _load_or_create_v21_checkpoint_hmac_secret()
    v21_manifest_for_commit = v21_panel_pack.get("manifest", v21_panel_pack)
    release_manifest_receipt = ensure_or_verify_v21_frozen_release_manifest(
        v21_split=v21_split,
        v21_panel_manifest=v21_manifest_for_commit,
        manifest_path=release_manifest_path,
        require_existing=(mode == "pilot10b_live"),
        allow_overwrite_in_zero_paid=(mode == "zero_paid_admission" and max_models is None),
    )
    release_manifest_sha = str(release_manifest_receipt["release_manifest_sha256"])

    # Historical v2.0 Stage-0.5 donor bank (strictly for historical `Zero_Token_Full_Twin` control fidelity)
    v20_bank_a = extract_donor_bank_zero_llm([by_id[m] for m in split_v1["fold_a_5"]], model_to_family)
    v20_bank_b = extract_donor_bank_zero_llm([by_id[m] for m in split_v1["fold_b_5"]], model_to_family)

    model_to_split_role = (
        {m: "pilot_10a" for m in pilot_10a}
        | {m: "pilot_10b" for m in pilot_10b}
        | {m: "final_15" for m in final_15}
    )

    if mode == "zero_paid_admission":
        # Run 100% synthetic zero-paid Dialectical architectural-leverage suite
        syn_report: dict[str, Any] | None = None
        if not skip_synthetic_in_smoke:
            syn_dir = eff_ckpt_dir.parent if checkpoint_dir is not None else (
                exec_dir.parent / "clock5_12_v21_zero_paid_admission"
            )
            syn_report = run_v21_synthetic_admission_suite()
            syn_report["release_manifest_sha256"] = release_manifest_sha
            _atomic_write_json(syn_dir / "v21_synthetic_admission_report.json", syn_report)
            if not syn_report.get("all_passed", False):
                raise RuntimeError(f"v2.1 synthetic architectural-leverage admission FAILED: {syn_report}")

        # Evaluate Pilot-10A panels & truth action-menu shadow check (0 paid calls!)
        p10a_manifest_path = eff_ckpt_dir.parent / "clock5_12_pilot10a_v21_check_panel_manifest.json"
        p10a_panel_pack = build_clock5_12_frozen_pilot_panels(instances, split_v1, manifest_path=p10a_manifest_path)
        p10a_manifest_sha = str(p10a_panel_pack["manifest"]["manifest_sha256"])
        shadow_audit = shadow_check_pilot_action_menu_against_truth(instances, split_v1)
        cone_fv = int(shadow_audit.get("cone_false_vetoes", shadow_audit.get("flux_cone_false_vetoes", 0)))
        truth_fv = (
            int(shadow_audit["cons_false_vetoes"])
            + int(shadow_audit["causal_false_vetoes"])
            + cone_fv
        )
        if truth_fv != 0:
            raise RuntimeError(f"Truth false vetoes detected on Pilot-10A action menu: {truth_fv}")

        target_models = pilot_10a[: max(1, int(max_models))] if max_models is not None else pilot_10a
        exp_v20_by_mid: dict[str, dict[str, Any]] = {}
        for mid in target_models:
            fam = model_to_family[mid]
            src_v20 = v20_bank_b if mid in fold_a_set else v20_bank_a
            exp_v20_by_mid[mid] = export_recipient_bank(src_v20, recipient_family=fam)

        arms_to_run = list(V21_ALL_CONTROL_ARMS) + list(V21_PAID_SIX_ARMS)
        print(
            f"[Clock5-12 v2.1] Mode=zero_paid_admission (0 paid calls!) | Pilot-10A models={len(target_models)} | "
            f"Arms={len(arms_to_run)} ({len(target_models) * len(arms_to_run)} cells) | Workers={workers}",
            flush=True,
        )
        run_res = _execute_cells_out_of_process_and_score(
            mode=mode,
            effort=effort,
            workers=workers,
            target_models=target_models,
            arms_to_run=arms_to_run,
            by_id=by_id,
            model_to_family=model_to_family,
            model_to_split_role=model_to_split_role,
            panels_by_model=p10a_panel_pack["panels_by_model"],
            panel_manifest_sha256=p10a_manifest_sha,
            release_manifest_sha256=release_manifest_sha,
            executable_code_sha256=release_manifest_receipt["executable_code_sha256"],
            hmac_secret_hex=hmac_secret_hex,
            exported_v20_banks_by_model=exp_v20_by_mid,
            checkpoint_dir=eff_ckpt_dir,
            launch_ledger_path=None,
            max_global_launches=None,
        )

        saturated_controls = [
            c_arm
            for c_arm in V21_ALL_CONTROL_ARMS
            if run_res["aggregates"][c_arm]["mean_f1_with_mod"] >= 0.70
            or run_res["aggregates"][c_arm]["median_heldout_smape"] <= 0.05
        ]

        if run_res["paid_llm_calls_spent"] != 0:
            raise RuntimeError("Zero-paid admission violated: paid_llm_calls_spent != 0!")
        if run_res["identifier_leak_count"] != 0:
            raise RuntimeError(f"Zero-leak audit failed: identifier_leak_count={run_res['identifier_leak_count']}")
        if run_res["stale_finalist_count"] != 0:
            raise RuntimeError(f"Stale finalist detected: stale_finalist_count={run_res['stale_finalist_count']}")
        if run_res["mid_object_truncation_count"] != 0:
            raise RuntimeError("Mid-object truncation detected!")
        if run_res["max_slot_estimated_input_tokens"] >= V21_HARD_MAX_INPUT_TOKENS:
            raise RuntimeError(
                f"Input token cap >= 7000 violated: {run_res['max_slot_estimated_input_tokens']}"
            )

        v21_manifest_obj = v21_panel_pack.get("manifest", v21_panel_pack)
        summary = {
            "version": "v2.1",
            "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
            "tplus_cross_model_transfer_enabled": False,
            "v21_paid_six_arms": list(V21_PAID_SIX_ARMS),
            "stage": "clock5_12_v21_zero_paid_admission",
            "mode": mode,
            "effort": effort,
            "workers": workers,
            "paid_llm_calls_spent": 0,
            "total_live_cli_launches": 0,
            "total_mock_slot_calls": int(run_res["total_mock_slot_calls"]),
            "uncharged_calls": int(run_res["uncharged_calls"]),
            "deferred_scoring_enforced": True,
            "inventory": inv,
            "v21_frozen_release_manifest": release_manifest_receipt,
            "frozen_v21_source_split": {
                "pilot_10a": pilot_10a,
                "pilot_10b": pilot_10b,
                "final_15": final_15,
                "n_families_10a": len(fam_10a),
                "n_families_10b": len(fam_10b),
                "n_families_final_15": len(fam_f15),
                "zero_family_overlap": True,
                "split_sha256": v21_split.get("split_sha256") or v21_split.get("assignment_sha256"),
            },
            "v21_eval_panel_commitment": {
                "manifest_sha256": v21_manifest_obj.get("manifest_sha256"),
                "secret_commitment_sha256": v21_manifest_obj.get("secret_commitment_sha256"),
                "distinct_from_prior_commitments": bool(
                    v21_manifest_obj.get(
                        "distinct_from_prior_commitments",
                        v21_manifest_obj.get("distinct_from_stage05_and_v20", True),
                    )
                ),
            },
            "synthetic_architectural_leverage_admission": syn_report,
            "pilot10a_truth_shadow_audit": {
                "models_checked": shadow_audit["models_checked"],
                "total_actions_checked": shadow_audit["total_actions_checked"],
                "cons_false_vetoes": shadow_audit["cons_false_vetoes"],
                "causal_false_vetoes": shadow_audit["causal_false_vetoes"],
                "cone_false_vetoes": cone_fv,
                "flux_cone_false_vetoes": cone_fv,
                "truth_false_vetoes_total": truth_fv,
            },
            "hygiene_verification": {
                "paid_llm_calls_spent": 0,
                "total_live_cli_launches": 0,
                "total_mock_slot_calls": int(run_res["total_mock_slot_calls"]),
                "identifier_leak_count": int(run_res["identifier_leak_count"]),
                "stale_finalist_count": int(run_res["stale_finalist_count"]),
                "mid_object_truncation_count": int(run_res["mid_object_truncation_count"]),
                "max_slot_estimated_input_tokens": int(run_res["max_slot_estimated_input_tokens"]),
                "all_prompts_under_7000_tokens": run_res["max_slot_estimated_input_tokens"] < V21_HARD_MAX_INPUT_TOKENS,
                "truth_false_vetoes": truth_fv,
                "dev_sealed_bytes_on_disk": 0,
            },
            "control_saturation_check_pilot10a": {
                "f1_threshold": 0.70,
                "median_smape_threshold": 0.05,
                "saturated_control_arms": saturated_controls,
                "non_saturated_pass": len(saturated_controls) == 0,
            },
            "aggregates_pilot10a_mock_and_controls": run_res["aggregates"],
            "zero_paid_admission_all_passed": bool(
                (skip_synthetic_in_smoke or (syn_report is not None and syn_report.get("all_passed", False)))
                and len(saturated_controls) == 0
                and truth_fv == 0
                and run_res["identifier_leak_count"] == 0
                and run_res["stale_finalist_count"] == 0
                and run_res["mid_object_truncation_count"] == 0
                and run_res["max_slot_estimated_input_tokens"] < V21_HARD_MAX_INPUT_TOKENS
                and run_res["uncharged_calls"] == 0
            ),
            "total_wall_sec": round(time.perf_counter() - t0_all, 2),
            "records": run_res["records"],
        }
        out_path = output_json or (exec_dir / f"scigym_clock5_12_v21_zero_paid_admission_{effort}.json")
        _atomic_write_json(out_path, summary)
        print(
            f"[Clock5-12 v2.1] Zero-paid admission summary -> {out_path} | "
            f"all_passed={summary['zero_paid_admission_all_passed']} (wall={summary['total_wall_sec']}s)",
            flush=True,
        )
        return summary

    # Mode == "pilot10b_live" (strictly gated above!)
    v21_manifest_obj = v21_panel_pack.get("manifest", v21_panel_pack)
    v21_manifest_sha = str(v21_manifest_obj["manifest_sha256"])
    panels_10b = v21_panel_pack["panels_by_model"]

    # Historical v2.0 merged Pilot-10A bank for `Zero_Token_Full_Twin` on out-of-family 10B
    merged_v20_morphs = {
        (m["template_hash"], m["donor_family"]): m
        for m in list(v20_bank_a["morphisms"]) + list(v20_bank_b["morphisms"])
    }
    ordered_v20 = sorted(merged_v20_morphs.values(), key=lambda x: (x["template_hash"], x["donor_family"]))
    v20_merged_bank = {
        "bank_sha256": hashlib.sha256(json.dumps(ordered_v20, sort_keys=True).encode("utf-8")).hexdigest(),
        "num_donors": 10,
        "total_donor_perturbations": v20_bank_a["total_donor_perturbations"] + v20_bank_b["total_donor_perturbations"],
        "num_morphisms": len(ordered_v20),
        "morphisms": ordered_v20,
    }

    exp_v20_10b = {mid: export_recipient_bank(v20_merged_bank, recipient_family=model_to_family[mid]) for mid in pilot_10b}

    # Truth shadow check across Pilot-10B action menu
    shadow_10b = shadow_check_pilot_action_menu_against_truth(
        instances,
        {"pilot_10": pilot_10b, "model_to_family": model_to_family},
    )
    cone_fv_10b = int(shadow_10b.get("cone_false_vetoes", shadow_10b.get("flux_cone_false_vetoes", 0)))
    truth_fv_10b = (
        int(shadow_10b["cons_false_vetoes"])
        + int(shadow_10b["causal_false_vetoes"])
        + cone_fv_10b
    )

    arms_to_run = list(V21_ALL_CONTROL_ARMS) + list(V21_PAID_SIX_ARMS)
    run_10b = _execute_cells_out_of_process_and_score(
        mode=mode,
        effort=effort,
        workers=workers,
        target_models=pilot_10b,
        arms_to_run=arms_to_run,
        by_id=by_id,
        model_to_family=model_to_family,
        model_to_split_role=model_to_split_role,
        panels_by_model=panels_10b,
        panel_manifest_sha256=v21_manifest_sha,
        release_manifest_sha256=release_manifest_sha,
        executable_code_sha256=release_manifest_receipt["executable_code_sha256"],
        hmac_secret_hex=hmac_secret_hex,
        exported_v20_banks_by_model=exp_v20_10b,
        checkpoint_dir=eff_ckpt_dir,
        launch_ledger_path=PILOT10B_GLOBAL_LEDGER_PATH,
        max_global_launches=240,
    )

    distinct_commit = bool(
        v21_manifest_obj.get("distinct_from_prior_commitments", v21_manifest_obj.get("distinct_from_stage05_and_v20", True))
    )
    ledger_rec = run_10b.get("launch_ledger_reconciliation") or {}
    integrity_flags = {
        "truth_false_vetoes": truth_fv_10b,
        "uncharged_calls": int(run_10b["uncharged_calls"]),
        "launch_ledger_reconciled": bool(ledger_rec.get("reconciled_ok", False)),
        "identifier_leak_count": int(run_10b["identifier_leak_count"]),
        "stale_finalist_count": int(run_10b["stale_finalist_count"]),
        "mid_object_truncation_count": int(run_10b["mid_object_truncation_count"]),
        "deferred_scoring_enforced": True,
        "distinct_secret_commitment": distinct_commit,
        "account_enforced": PINNED_CODEX_ACCOUNT if run_10b["only_zl_account"] else "ACCOUNT_MISMATCH",
        "hidden_score_feedback_before_lock": False,
        "cross_arm_state_leakage": False,
        "post_result_substitutions": 0,
    }
    gate_eval = evaluate_v21_pilot10b_gates(
        run_10b["records"],
        expected_model_ids=pilot_10b,
        scope="pilot_10b",
        integrity_flags=integrity_flags,
    )

    summary_10b = {
        "version": "v2.1",
        "stage": "clock5_12_v21_pilot10b_live",
        "mode": mode,
        "effort": effort,
        "workers": workers,
        "paid_llm_calls_spent": int(run_10b["paid_llm_calls_spent"]),
        "uncharged_calls": int(run_10b["uncharged_calls"]),
        "account_enforced": integrity_flags["account_enforced"],
        "deferred_scoring_enforced": True,
        "inventory": inv,
        "v21_frozen_release_manifest": release_manifest_receipt,
        "hidden_panel_manifest": v21_manifest_obj,
        "pilot10b_truth_shadow_audit": shadow_10b,
        "aggregates_pilot_10b": run_10b["aggregates"],
        "pilot10b_gate_evaluation": gate_eval,
        "total_wall_sec": round(time.perf_counter() - t0_all, 2),
        "records": run_10b["records"],
    }
    out_path = output_json or (DEFAULT_V21_PILOT10B_DIR / f"scigym_clock5_12_v21_pilot10b_live_{effort}.json")
    _atomic_write_json(out_path, summary_10b)
    print(f"[Clock5-12 v2.1] Wrote Pilot-10B deferred-scored summary -> {out_path}", flush=True)
    return summary_10b


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hegel v2.1 SciGym Clock 5-12 Out-of-Process IPC Admission & Pilot-10B Runner")
    p.add_argument(
        "--mode",
        choices=("zero_paid_admission", "pilot10b_live"),
        default="zero_paid_admission",
        help="Execution mode (default: zero_paid_admission with 0 paid LLM calls).",
    )
    p.add_argument(
        "--authorize-pilot10b-spend",
        action="store_true",
        default=False,
        help="Explicit spending gate required before --mode pilot10b_live is allowed to launch.",
    )
    p.add_argument("--workers", type=int, default=1, help="Number of isolated spawn worker processes.")
    p.add_argument("--effort", choices=("medium", "high"), default="medium", help="Frozen reasoning effort.")
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Directory for atomic bound lock checkpoints.")
    p.add_argument("--output-json", type=Path, default=None, help="Output summary JSON path.")
    p.add_argument(
        "--max-models",
        type=int,
        default=None,
        help="Optional model cap ONLY permitted in zero_paid_admission smoke tests.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_v21_pipeline(
        mode=args.mode,
        authorize_pilot10b_spend=bool(args.authorize_pilot10b_spend),
        workers=args.workers,
        effort=args.effort,
        checkpoint_dir=args.checkpoint_dir,
        output_json=args.output_json,
        max_models=args.max_models,
    )


if __name__ == "__main__":
    main()
