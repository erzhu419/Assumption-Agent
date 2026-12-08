#!/usr/bin/env python3
"""Frozen Stage 2B Unseen 5-Family Holdout Confirmation Runner & Cluster-Bootstrap Analyzer.

Strict Protocol Enforcement (`6 Pro Max` Round-2 §4.1–§4.8 + ALL `Codex P0-1..P0-7` Closures):
  1. Loads `cai_v2/holdout_manifest_v1.json` and verifies its SHA-256 integrity hash (fail-closed).
  2. Executes ONLY frozen named budget profiles (`wall_only_{1,3,5,10}s`, `req_budget_{8,20,40}`,
     `continuity_joint_5s_20c`) with explicit cap-event tracking (`wall_cap_refusals`,
     `wall_cap_shortened_reqs`, `call_cap_truncations`, `atom_cap_truncations`) and withholds
     confirmatory gates if a required nonbinding limit affects ANY search!
  3. Fresh, identically warmed `LeanVerifierBackend` per `(module, ordering, arm, budget)` stream
     (ZERO cross-stream timing/document/respawn carryover!).
  4. ONE unified fail-closed `validate_checkpoint()` validator enforced identically on commit,
     resume, AND analysis — verifying SHA-256, cell identity, budget, backend/workers, exact target
     ordering alignment, `replayed_count == expected_count == solved`, `rc == 0`, `has_axiom_decl == False`,
     and full distinct preregistered arms & orderings before issuing confirmatory gates.
  5. Fixed outcome-independent 7-contrast hypothesis family (`FIXED_CONTRAST_FAMILY`) with
     20,000-replicate paired module-cluster bootstrap (stratified & unstratified), Holm-Bonferroni
     p-values, simultaneous Bonferroni 95% CIs for BOTH solve rate and capped time, and adjusted
     lower-bound noninferiority (`simul_ci_pp[0] >= -2.0 pp`) on the scheduler time branch!
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from cai_v2.lean_backend import (
    LeanVerifierBackend,
    build_header,
    certify_full_arm_replay,
    get_initial_state,
    parse_file_preamble_and_theorems,
    reflect_types_and_relations,
)
from cai_v2.prover_engine import PRESET_ARMS, UnifiedProverSession
from cai_v2.upstream_dag import UpstreamDAGIndex

MANIFEST_PATH = WT / "cai_v2/holdout_manifest_v1.json"
RESULTS_ROOT = WT / "cai_v2/results_stage2b"

# Frozen named budget profiles (`Codex P0-3` / `6 Pro Max` §4.5):
# Wall-only profiles set `per_req_cap_s == wall_cap_s` so remaining wall allowance is the SOLE
# temporal governor (no artificial 2.5s request cap suppressing valid tactics within wall_cap_s!).
BUDGET_PROFILES: Dict[str, dict] = {
    "wall_only_1s": {
        "profile": "wall_only_1s", "axis": "wall_only",
        "wall_cap_s": 1.0, "max_calls": 200, "per_req_cap_s": 1.0, "max_atoms": None,
        "nonbinding_limit": "call_cap",
    },
    "wall_only_3s": {
        "profile": "wall_only_3s", "axis": "wall_only",
        "wall_cap_s": 3.0, "max_calls": 200, "per_req_cap_s": 3.0, "max_atoms": None,
        "nonbinding_limit": "call_cap",
    },
    "wall_only_5s": {
        "profile": "wall_only_5s", "axis": "wall_only",
        "wall_cap_s": 5.0, "max_calls": 200, "per_req_cap_s": 5.0, "max_atoms": None,
        "nonbinding_limit": "call_cap",
    },
    "wall_only_10s": {
        "profile": "wall_only_10s", "axis": "wall_only",
        "wall_cap_s": 10.0, "max_calls": 200, "per_req_cap_s": 10.0, "max_atoms": None,
        "nonbinding_limit": "call_cap",
    },
    "req_budget_8": {
        "profile": "req_budget_8", "axis": "request_budget",
        "wall_cap_s": 120.0, "max_calls": 8, "per_req_cap_s": 2.5, "max_atoms": None,
        "nonbinding_limit": "wall_cap",
    },
    "req_budget_20": {
        "profile": "req_budget_20", "axis": "request_budget",
        "wall_cap_s": 120.0, "max_calls": 20, "per_req_cap_s": 2.5, "max_atoms": None,
        "nonbinding_limit": "wall_cap",
    },
    "req_budget_40": {
        "profile": "req_budget_40", "axis": "request_budget",
        "wall_cap_s": 180.0, "max_calls": 40, "per_req_cap_s": 2.5, "max_atoms": None,
        "nonbinding_limit": "wall_cap",
    },
    "continuity_joint_5s_20c": {
        "profile": "continuity_joint_5s_20c", "axis": "joint",
        "wall_cap_s": 5.0, "max_calls": 20, "per_req_cap_s": 2.5, "max_atoms": None,
        "nonbinding_limit": None,
    },
}

# Fixed, outcome-independent primary contrast family (`Codex P0-7`): NEVER varies with observed outcomes!
FIXED_CONTRAST_FAMILY: Tuple[Tuple[str, str, str], ...] = (
    ("CTMR_Flat_vs_B0_Plus", "CTMR_Flat", "B0_Plus"),
    ("CTMR_Flat_vs_Flat_Strong", "CTMR_Flat", "Flat_Strong"),
    ("CTMR_Flat_vs_Flat_BridgeAssist", "CTMR_Flat", "Flat_BridgeAssist"),
    ("CTMR_Flat_vs_Core_FrozenSched", "CTMR_Flat", "Core_FrozenSched"),
    ("CTMR_Flat_vs_CTMR_NoWormhole", "CTMR_Flat", "CTMR_NoWormhole"),
    ("CTMR_Flat_vs_CTMR_NoMacro", "CTMR_Flat", "CTMR_NoMacro"),
    ("Scheduler_CTMR_Robust_vs_CTMR_Flat", "CTMR_Robust", "CTMR_Flat"),
)


def load_verified_manifest(path: Path = MANIFEST_PATH) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    claimed_sha = raw.get("manifest_sha256", "")
    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    actual_sha = hashlib.sha256(json.dumps(body, indent=2).encode("utf-8")).hexdigest()
    if not claimed_sha or claimed_sha != actual_sha:
        raise RuntimeError(
            f"FAIL-CLOSED manifest SHA-256 mismatch! claimed={claimed_sha} actual={actual_sha}"
        )
    if raw.get("total_families") != 5 or raw.get("total_modules") != 20 or raw.get("total_targets") != 400:
        raise RuntimeError(
            f"FAIL-CLOSED manifest dimensions invalid: {raw.get('total_families')}/{raw.get('total_modules')}/{raw.get('total_targets')}"
        )
    return raw


def _ckpt_path(exp_dir: Path, label: str, ordering: str, arm: str) -> Path:
    return exp_dir / f"{label}__{ordering}__{arm}.json"


def validate_checkpoint(
    payload: dict,
    *,
    expected_sha: str,
    expected_budget: dict,
    expected_backend: str,
    expected_n_workers: int,
    mod_spec: dict,
    expected_ordering: str,
    expected_arm: str,
) -> Tuple[bool, str]:
    """Single unified fail-closed checkpoint validator for commit, resume, AND analysis (`Codex P0-2`)."""
    if not isinstance(payload, dict):
        return False, "payload_not_dict"
    if payload.get("manifest_sha256") != expected_sha:
        return False, "manifest_sha256_mismatch"
    if payload.get("family") != mod_spec["family"]:
        return False, "family_mismatch"
    if payload.get("label") != mod_spec["label"]:
        return False, "label_mismatch"
    if payload.get("module") != mod_spec["module"]:
        return False, "module_mismatch"
    if payload.get("ordering") != expected_ordering:
        return False, "ordering_mismatch"
    if payload.get("arm") != expected_arm:
        return False, "arm_mismatch"
    if payload.get("backend") != expected_backend:
        return False, "backend_mismatch"
    if payload.get("n_workers") != expected_n_workers:
        return False, "n_workers_mismatch"
    if payload.get("budget") != expected_budget:
        return False, "budget_mismatch"

    targets = mod_spec["targets"]
    perm = mod_spec["orderings"].get(expected_ordering)
    if perm is None:
        return False, "unknown_ordering"
    expected_n = len(targets)
    if payload.get("n") != expected_n:
        return False, "n_mismatch"

    per_thm = payload.get("per_theorem")
    if not isinstance(per_thm, list) or len(per_thm) != expected_n:
        return False, "per_theorem_len_mismatch"
    expected_fqs = [targets[idx]["fq_name"] for idx in perm]
    actual_fqs = [r.get("fq_name") for r in per_thm if isinstance(r, dict)]
    if actual_fqs != expected_fqs:
        return False, "target_order_fq_mismatch"

    solved = payload.get("solved")
    if type(solved) is not int:
        return False, "solved_not_int"

    # Validate EVERY row's typed telemetry & cap-binding invariants (`Codex P0-2` + `P0-3`!)
    row_solved = 0
    row_wb = 0
    row_cb = 0
    row_ab = 0
    sum_cap = 0.0
    sum_el = 0.0
    sum_cl = 0
    sum_at = 0
    wall_cap_ms = float(expected_budget["wall_cap_s"]) * 1e3
    max_calls = int(expected_budget["max_calls"])
    max_atoms = expected_budget.get("max_atoms")
    for idx_r, r in enumerate(per_thm):
        if type(r.get("solved")) is not bool:
            return False, f"row_{idx_r}_solved_not_bool"
        for fl_k in ("capped_time_ms", "elapsed_ms"):
            val = r.get(fl_k)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or (not math.isfinite(val)) or val < 0:
                return False, f"row_{idx_r}_bad_{fl_k}"
        # Finite non-negative checks on persisted diagnostic floats & attempt timings (`Codex P1`)
        for diag_k in ("py_overhead_ms", "cert_work_ms"):
            if diag_k in r:
                dv = r[diag_k]
                if not isinstance(dv, (int, float)) or isinstance(dv, bool) or (not math.isfinite(dv)) or dv < 0:
                    return False, f"row_{idx_r}_bad_{diag_k}"
        if "attempts" in r:
            if not isinstance(r["attempts"], list):
                return False, f"row_{idx_r}_attempts_not_list"
            for a_idx, att in enumerate(r["attempts"]):
                if not isinstance(att, dict):
                    return False, f"row_{idx_r}_att_{a_idx}_not_dict"
                for afl_k in ("worker_elapsed_ms", "wall_at_finish_ms"):
                    if afl_k in att:
                        av_a = att[afl_k]
                        if not isinstance(av_a, (int, float)) or isinstance(av_a, bool) or (not math.isfinite(av_a)) or av_a < 0:
                            return False, f"row_{idx_r}_att_{a_idx}_bad_{afl_k}"
        for int_k in (
            "launched_calls", "atoms_submitted", "wall_cap_refusals",
            "wall_cap_shortened_reqs", "call_cap_truncations", "atom_cap_truncations", "late_ignored",
        ):
            val = r.get(int_k)
            if type(val) is not int or val < 0:
                return False, f"row_{idx_r}_bad_{int_k}"
        for b_k in ("wall_bound", "call_bound", "atom_bound"):
            if type(r.get(b_k)) is not bool:
                return False, f"row_{idx_r}_bad_{b_k}"
        # Hard-cap overrun checks (`Codex P0-2`!)
        if r["launched_calls"] > max_calls:
            return False, f"row_{idx_r}_launched_calls_overrun({r['launched_calls']}>{max_calls})"
        if max_atoms is not None and r["atoms_submitted"] > int(max_atoms):
            return False, f"row_{idx_r}_atoms_overrun({r['atoms_submitted']}>{max_atoms})"
        if r["solved"] and float(r["elapsed_ms"]) > wall_cap_ms:
            return False, f"row_{idx_r}_solved_over_wall_cap({r['elapsed_ms']}>{wall_cap_ms})"
        # Enforce EXACT canonical ledger capped-time value (ZERO tolerance! `Codex P0-2`!)
        exp_capped = min(float(r["elapsed_ms"]), wall_cap_ms) if r["solved"] else wall_cap_ms
        if float(r["capped_time_ms"]) != exp_capped:
            return False, f"row_{idx_r}_capped_time_formula_mismatch({r['capped_time_ms']}!={exp_capped})"
        # Row-level cap-binding consistency check (exact unrounded `elapsed_ms` preserves precision!)
        must_wb = bool(
            r["wall_cap_refusals"] > 0
            or r["wall_cap_shortened_reqs"] > 0
            or r["late_ignored"] > 0
            or ((not r["solved"]) and float(r["elapsed_ms"]) >= wall_cap_ms)
        )
        must_cb = bool(
            r["call_cap_truncations"] > 0
            or ((not r["solved"]) and r["launched_calls"] >= max_calls)
        )
        must_ab = bool(
            r["atom_cap_truncations"] > 0
            or (max_atoms is not None and (not r["solved"]) and r["atoms_submitted"] >= int(max_atoms))
        )
        if must_wb and not r["wall_bound"]:
            return False, f"row_{idx_r}_wall_bound_inconsistent"
        if must_cb and not r["call_bound"]:
            return False, f"row_{idx_r}_call_bound_inconsistent"
        if must_ab and not r["atom_bound"]:
            return False, f"row_{idx_r}_atom_bound_inconsistent"

        row_solved += int(r["solved"])
        row_wb += int(r["wall_bound"])
        row_cb += int(r["call_bound"])
        row_ab += int(r["atom_bound"])
        sum_cap += float(r["capped_time_ms"])
        sum_el += float(r["elapsed_ms"])
        sum_cl += int(r["launched_calls"])
        sum_at += int(r["atoms_submitted"])

    if solved != row_solved:
        return False, "solved_count_mismatch"
    if payload.get("wall_bound_count") != row_wb:
        return False, "wall_bound_count_mismatch"
    if payload.get("call_bound_count") != row_cb:
        return False, "call_bound_count_mismatch"
    if payload.get("atom_bound_count") != row_ab:
        return False, "atom_bound_count_mismatch"
    for agg_k, exp_v, tol in (
        ("mean_capped_ms", sum_cap / expected_n, 0.1),
        ("mean_wall_ms", sum_el / expected_n, 0.1),
        ("mean_launched_calls", sum_cl / expected_n, 0.05),
        ("mean_atoms_submitted", sum_at / expected_n, 0.05),
    ):
        av = payload.get(agg_k)
        if not isinstance(av, (int, float)) or isinstance(av, bool) or (not math.isfinite(av)) or abs(float(av) - exp_v) > tol:
            return False, f"agg_mismatch_{agg_k}"
    for top_diag_k in ("mean_py_ms", "mean_cert_ms", "mean_atoms_winning", "prep_s", "stream_wall_s"):
        if top_diag_k in payload:
            tdv = payload[top_diag_k]
            if not isinstance(tdv, (int, float)) or isinstance(tdv, bool) or (not math.isfinite(tdv)) or tdv < 0:
                return False, f"bad_diag_{top_diag_k}"

    # Require ALL NINE explicit typed replay certifier receipt fields (`Codex P0-2`!)
    rep = payload.get("replay_certified")
    if not isinstance(rep, dict):
        return False, "missing_replay_certified"
    if rep.get("ok") is not True:
        return False, "replay_not_ok"
    if "has_axiom_decl" not in rep or rep["has_axiom_decl"] is not False:
        return False, "replay_has_axiom_decl_invalid"
    if "timed_out" not in rep or rep["timed_out"] is not False:
        return False, "replay_timed_out_invalid"
    if "rc" not in rep or type(rep["rc"]) is not int or rep["rc"] != 0:
        return False, "replay_rc_invalid"
    if "bad_axioms" not in rep or not isinstance(rep["bad_axioms"], list) or len(rep["bad_axioms"]) != 0:
        return False, "replay_bad_axioms_invalid"
    if (
        "replayed_count" not in rep or type(rep["replayed_count"]) is not int
        or "expected_count" not in rep or type(rep["expected_count"]) is not int
        or rep["replayed_count"] != solved or rep["expected_count"] != solved
    ):
        return False, f"replay_counts_mismatch({rep.get('replayed_count')},{rep.get('expected_count')},{solved})"
    rm = rep.get("replay_ms")
    if "replay_ms" not in rep or not isinstance(rm, (int, float)) or isinstance(rm, bool) or (not math.isfinite(rm)) or rm < 0:
        return False, "replay_ms_invalid"
    if "error_tail" not in rep or not isinstance(rep["error_tail"], str) or rep["error_tail"] != "":
        return False, "replay_error_tail_invalid"
    return True, "ok"


def _is_valid_ckpt(
    p: Path,
    *,
    expected_sha: str,
    expected_budget: dict,
    expected_backend: str,
    expected_n_workers: int,
    mod_spec: dict,
    expected_ordering: str,
    expected_arm: str,
) -> bool:
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    ok, _ = validate_checkpoint(
        d,
        expected_sha=expected_sha,
        expected_budget=expected_budget,
        expected_backend=expected_backend,
        expected_n_workers=expected_n_workers,
        mod_spec=mod_spec,
        expected_ordering=expected_ordering,
        expected_arm=expected_arm,
    )
    return ok


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compact_theorem_record(lg, row: dict, meta_target: dict) -> dict:
    """Compact lossless theorem & attempt record via `AttemptRecord.to_dict()` (`Codex P0-1` + `P0-3`!)."""
    compact_attempts = []
    for a in lg.attempts:
        ad = a.to_dict() if hasattr(a, "to_dict") else dict(a)
        compact_attempts.append({
            "batch_idx": int(ad.get("batch_idx", 0)),
            "pos_in_batch": int(ad.get("pos_in_batch", 0)),
            "tactic": str(ad.get("tactic", ""))[:220],
            "source_kind": str(ad.get("source_kind", "")),
            "macro_id": ad.get("macro_id"),
            "status": str(ad.get("status", "")),
            "worker_elapsed_ms": round(float(ad.get("worker_elapsed_ms", 0.0)), 2),
            "wall_at_finish_ms": round(float(ad.get("wall_at_finish_ms", 0.0)), 2),
            "atoms_submitted": int(ad.get("atoms_submitted", 0)),
        })
    return {
        "idx": meta_target["idx"],
        "name": row["name"],
        "fq_name": row["fq_name"],
        "in_dev_upstream_dag": bool(meta_target.get("in_dev_upstream_dag")),
        "in_dev_effective_header": bool(meta_target.get("in_dev_effective_header")),
        "never_exposed_in_dev": bool(meta_target.get("never_exposed_in_dev")),
        "touches_dev_carrier_type": bool(meta_target.get("touches_dev_carrier_type")),
        "in_track2": bool(meta_target.get("in_track2_neural_panel")),
        "solved": bool(lg.solved),
        "win_tactic": lg.win_tactic,
        "win_source_kind": lg.win_source_kind,
        "win_macro_id": lg.win_macro_id,
        "win_axioms": list(lg.win_axioms or []),
        "elapsed_ms": float(lg.elapsed_s() * 1e3),
        "capped_time_ms": float(lg.capped_time_ms()),
        "launched_calls": int(lg.launched_calls),
        "atoms_submitted": int(lg.atoms_submitted),
        "atoms_on_winning_path": int(lg.atoms_on_winning_path),
        "py_overhead_ms": round(lg.py_overhead_ms, 2),
        "cert_work_ms": round(lg.cert_work_ms, 2),
        "wall_cap_refusals": int(lg.wall_cap_refusals),
        "wall_cap_shortened_reqs": int(lg.wall_cap_shortened_reqs),
        "call_cap_truncations": int(lg.call_cap_truncations),
        "atom_cap_truncations": int(lg.atom_cap_truncations),
        "late_ignored": int(lg.late_ignored_count),
        "wall_bound": bool(lg.wall_was_bound()),
        "call_bound": bool(lg.call_was_bound()),
        "atom_bound": bool(lg.atom_was_bound()),
        "attempts_count": len(compact_attempts),
        "attempts": compact_attempts,
    }


def run_module_holdout(
    mod_spec: dict,
    manifest_sha: str,
    exp_dir: Path,
    arms: Sequence[str],
    orderings: Sequence[str],
    backend_mode: str,
    n_workers: int,
    budget: dict,
) -> Tuple[str, int, int]:
    """Run all missing `(ordering, arm)` pairs for ONE Holdout module.

    Every single `(ordering, arm)` stream runs inside its OWN fresh, identically warmed
    `LeanVerifierBackend` so wall-clock timings carry ZERO cross-stream server/document state (`Codex P0-4`!).
    """
    # Reject duplicate arms/orderings fail-closed at runner entry point (`Codex P0-2`)!
    if len(set(arms)) != len(arms) or len(set(orderings)) != len(orderings):
        raise RuntimeError(f"FAIL-CLOSED duplicate arms or orderings in run_module_holdout: arms={arms}, orderings={orderings}")

    label = mod_spec["label"]
    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    targets_meta = mod_spec["targets"]
    n_targets = len(targets_meta)

    pending: List[Tuple[str, str]] = []
    for ord_nm in orderings:
        for arm_nm in arms:
            cp = _ckpt_path(exp_dir, label, ord_nm, arm_nm)
            if not _is_valid_ckpt(
                cp,
                expected_sha=manifest_sha,
                expected_budget=budget,
                expected_backend=backend_mode,
                expected_n_workers=n_workers,
                mod_spec=mod_spec,
                expected_ordering=ord_nm,
                expected_arm=arm_nm,
            ):
                pending.append((ord_nm, arm_nm))

    if not pending:
        print(f"  [CACHED] {label:18s} | all {len(orderings)*len(arms)} runs already certified", flush=True)
        return label, 0, len(orderings) * len(arms)

    meta, all_rows = parse_file_preamble_and_theorems(rel_path, max_cands=120)
    by_fq = {}
    for r in all_rows:
        if r["fq_name"] not in by_fq:
            by_fq[r["fq_name"]] = r
    ordered_base_rows: List[dict] = []
    for tm in targets_meta:
        fq = tm["fq_name"]
        if fq not in by_fq:
            raise RuntimeError(f"FAIL-CLOSED frozen target missing in {rel_path}: {fq}")
        ordered_base_rows.append(by_fq[fq])

    has_grind = any("Init.Grind" in imp for imp in extra_imports)
    has_omega = any("Init.Omega" in imp for imp in extra_imports)

    # Purely read-only initial-state reflection & upstream index (symmetric & immutable across all arms/orderings!)
    t_prep0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        raw_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r), ordered_base_rows)]
    type_info = reflect_types_and_relations(meta, extra_imports, raw_states)
    with ThreadPoolExecutor(max_workers=6) as ex:
        init_states = [st for st, _ in ex.map(lambda r: get_initial_state(meta, extra_imports, r, type_info=type_info), ordered_base_rows)]
    upstream_idx = UpstreamDAGIndex(rel_path, meta["imports"], max_depth=4, max_files=80)
    prefix_hdr = "\n".join(build_header(meta, extra_imports)) + "\n"
    prep_s = round(time.perf_counter() - t_prep0, 2)

    completed_now = 0
    for ord_nm, arm_nm in pending:
        perm = mod_spec["orderings"][ord_nm]
        assert len(perm) == n_targets and sorted(perm) == list(range(n_targets))
        cfg = PRESET_ARMS[arm_nm]
        # COMPLETE RESET of BOTH Python learner state AND verifier backend per `(module, ordering, arm)` stream!
        session = UnifiedProverSession(
            cfg=cfg, meta=meta, extra_imports=extra_imports,
            type_info=type_info, upstream_idx=upstream_idx,
            has_grind=has_grind, has_omega=has_omega,
        )
        t_run0 = time.perf_counter()
        ledgers = []
        accepted_pairs: List[Tuple[dict, str]] = []
        per_thm_rows = []
        with LeanVerifierBackend(mode=backend_mode, n_workers=n_workers) as backend:
            backend.warmup_prefix(prefix_hdr)
            for pos, idx in enumerate(perm):
                row = ordered_base_rows[idx]
                st = init_states[idx]
                tm = targets_meta[idx]
                lg = session.solve_theorem(
                    row, st, backend,
                    wall_cap_s=float(budget["wall_cap_s"]),
                    max_launched_calls=int(budget["max_calls"]),
                    max_atoms=budget.get("max_atoms"),
                    per_req_cap_s=float(budget["per_req_cap_s"]),
                )
                ledgers.append(lg)
                rec_t = _compact_theorem_record(lg, row, tm)
                rec_t["stream_pos"] = pos
                per_thm_rows.append(rec_t)
                if lg.solved and lg.win_tactic is not None:
                    accepted_pairs.append((row, lg.win_tactic))

        # MANDATORY FAIL-CLOSED G0 STANDALONE REPLAY CERTIFICATION!
        replay = certify_full_arm_replay(meta, extra_imports, accepted_pairs, timeout_s=90.0)
        if not replay.get("ok"):
            raise RuntimeError(f"FAIL-CLOSED G0 REPLAY FAILED on {label}/{ord_nm}/{arm_nm}: {replay}")

        solved = sum(1 for lg in ledgers if lg.solved)
        mac_summary = {}
        if session.macros is not None:
            mac_summary = {
                "macros_extracted": len(session.macros.macros),
                "distinct_macro_win_theorems": len(session.macros.distinct_macro_win_theorems),
                "direct_macro_win_theorems": len(session.macros.direct_macro_win_theorems),
                "rewire_win_theorems": len(session.macros.rewire_win_theorems),
                "synthesized_body_reuses": session.macros.synthesized_body_reuses,
                "rewired_aufhebung_wins": session.macros.rewired_aufhebung_wins,
                "macros_retired": session.macros.retired_count,
            }
        wh_summary = {}
        active_carrier = session.wormholes if session.wormholes is not None else session.bridge_helper
        if active_carrier is not None:
            wh_summary = {
                "engine_role": "wormhole" if session.wormholes is not None else "bridge_assist",
                "wormhole_wins": active_carrier.total_wormhole_wins,
                "near_miss_refinements": active_carrier.total_near_miss_refinements,
                "learned_wormholes": {
                    f"{k[0]}->{k[1]}": {"wins": v.verified_wins, "hyp_bridges": v.hyp_bridges}
                    for k, v in active_carrier.wormholes.items()
                },
            }

        payload = {
            "manifest_sha256": manifest_sha,
            "family": mod_spec["family"],
            "label": label,
            "module": rel_path,
            "ordering": ord_nm,
            "arm": arm_nm,
            "backend": backend_mode,
            "n_workers": n_workers,
            "budget": budget,
            "n": n_targets,
            "solved": solved,
            "rate": round(solved / max(1, n_targets), 4),
            "mean_wall_ms": round(sum(lg.elapsed_s() * 1e3 for lg in ledgers) / n_targets, 2),
            "mean_capped_ms": round(sum(lg.capped_time_ms() for lg in ledgers) / n_targets, 2),
            "mean_launched_calls": round(sum(lg.launched_calls for lg in ledgers) / n_targets, 2),
            "mean_atoms_submitted": round(sum(lg.atoms_submitted for lg in ledgers) / n_targets, 2),
            "mean_atoms_winning": round(sum(lg.atoms_on_winning_path for lg in ledgers) / max(1, solved), 2) if solved else 0.0,
            "mean_py_ms": round(sum(lg.py_overhead_ms for lg in ledgers) / n_targets, 2),
            "mean_cert_ms": round(sum(lg.cert_work_ms for lg in ledgers) / n_targets, 2),
            "wall_bound_count": sum(1 for r in per_thm_rows if r["wall_bound"]),
            "call_bound_count": sum(1 for r in per_thm_rows if r["call_bound"]),
            "atom_bound_count": sum(1 for r in per_thm_rows if r["atom_bound"]),
            "local_splits": session.scheduler.local_splits_created,
            "certified_pruned": session.total_certified_pruned,
            "prep_s": prep_s,
            "stream_wall_s": round(time.perf_counter() - t_run0, 2),
            "replay_certified": replay,
            "macros": mac_summary,
            "wormholes": wh_summary,
            "per_theorem": per_thm_rows,
        }
        v_ok, v_reason = validate_checkpoint(
            payload,
            expected_sha=manifest_sha,
            expected_budget=budget,
            expected_backend=backend_mode,
            expected_n_workers=n_workers,
            mod_spec=mod_spec,
            expected_ordering=ord_nm,
            expected_arm=arm_nm,
        )
        if not v_ok:
            raise RuntimeError(f"FAIL-CLOSED commit validation failed on {label}/{ord_nm}/{arm_nm}: {v_reason}")
        _atomic_write_json(_ckpt_path(exp_dir, label, ord_nm, arm_nm), payload)
        completed_now += 1
        print(
            f"  [DONE] {label:16s} | {ord_nm:8s} | {arm_nm:17s} | "
            f"solve={solved:2d}/{n_targets} ({solved*100/n_targets:5.1f}%) | "
            f"capped={payload['mean_capped_ms']:5.0f}ms | calls={payload['mean_launched_calls']:5.2f} | "
            f"wh={wh_summary.get('wormhole_wins',0):2d} mac={mac_summary.get('distinct_macro_win_theorems',0):2d} | "
            f"bound(w={payload['wall_bound_count']},c={payload['call_bound_count']}) | replay=OK",
            flush=True,
        )

    return label, completed_now, len(orderings) * len(arms) - len(pending)


# ---------------------------------------------------------------------------
# Preregistered Module-Cluster Paired Bootstrap + Simultaneous Inference
# ---------------------------------------------------------------------------

def _paired_cluster_bootstrap_exact(
    fam_to_mods: Dict[str, List[str]],
    mod_vals_a: Dict[str, Fraction],
    mod_vals_b: Dict[str, Fraction],
    n_boot: int = 20000,
    seed: int = 20260419,
    stratified: bool = True,
) -> dict:
    """Exact rational paired module-cluster bootstrap (`Codex P0-2` / `6 Pro Max` §4.7).

    Converts module `Fraction` differences to exact integer numerators over their LCM denominator
    so all 20,000 resamples execute in fast integer arithmetic with ZERO binary floating-point error!
    """
    rng = random.Random(seed)
    all_mods = [m for ms in fam_to_mods.values() for m in ms]
    diffs_f = {m: mod_vals_a[m] - mod_vals_b[m] for m in all_mods}
    n_m = len(all_mods)
    point_f = sum(diffs_f.values(), Fraction(0, 1)) / max(1, n_m)

    lcm_d = 1
    for f in diffs_f.values():
        lcm_d = math.lcm(lcm_d, f.denominator)
    diffs_i = {m: int(f * lcm_d) for m, f in diffs_f.items()}
    scale_denom = max(1, n_m) * lcm_d

    fams = sorted(fam_to_mods.keys())
    boot_ints: List[int] = []
    if stratified:
        fam_lists = [fam_to_mods[f] for f in fams]
        for _ in range(n_boot):
            tot = 0
            for ml in fam_lists:
                k = len(ml)
                for _j in range(k):
                    tot += diffs_i[ml[rng.randrange(k)]]
            boot_ints.append(tot)
    else:
        for _ in range(n_boot):
            tot = 0
            for _j in range(n_m):
                tot += diffs_i[all_mods[rng.randrange(n_m)]]
            boot_ints.append(tot)

    boot_ints.sort()
    lo_95 = Fraction(boot_ints[int(0.025 * n_boot)], scale_denom)
    hi_95 = Fraction(boot_ints[int(0.975 * n_boot)], scale_denom)
    p_le0 = sum(1 for x in boot_ints if x <= 0) / n_boot
    p_ge0 = sum(1 for x in boot_ints if x >= 0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "point": point_f,
        "ci95_lo": lo_95,
        "ci95_hi": hi_95,
        "p_two_sided": p_two,
        "boot_ints": boot_ints,
        "scale_denom": scale_denom,
    }


def _paired_cluster_bootstrap(
    fam_to_mods: Dict[str, List[str]],
    mod_vals_a: Dict[str, float],
    mod_vals_b: Dict[str, float],
    n_boot: int = 20000,
    seed: int = 20260419,
    stratified: bool = True,
) -> dict:
    """Exact paired module-cluster bootstrap (`6 Pro Max` §4.7) for continuous endpoints (capped time ms)."""
    rng = random.Random(seed)
    all_mods = [m for ms in fam_to_mods.values() for m in ms]
    diffs = {m: mod_vals_a[m] - mod_vals_b[m] for m in all_mods}
    n_m = len(all_mods)
    point = sum(diffs.values()) / max(1, n_m)

    fams = sorted(fam_to_mods.keys())
    boot_means: List[float] = []
    if stratified:
        fam_lists = [fam_to_mods[f] for f in fams]
        for _ in range(n_boot):
            tot = 0.0
            for ml in fam_lists:
                k = len(ml)
                for _j in range(k):
                    tot += diffs[ml[rng.randrange(k)]]
            boot_means.append(tot / n_m)
    else:
        for _ in range(n_boot):
            tot = 0.0
            for _j in range(n_m):
                tot += diffs[all_mods[rng.randrange(n_m)]]
            boot_means.append(tot / n_m)

    boot_means.sort()
    lo_95 = boot_means[int(0.025 * n_boot)]
    hi_95 = boot_means[int(0.975 * n_boot)]
    p_le0 = sum(1 for x in boot_means if x <= 0.0) / n_boot
    p_ge0 = sum(1 for x in boot_means if x >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "point": point,
        "ci95_lo": lo_95,
        "ci95_hi": hi_95,
        "p_two_sided": p_two,
        "boot_sorted": boot_means,
    }


def analyze_experiment(
    manifest: dict,
    exp_dir: Path,
    arms: Sequence[str],
    orderings: Sequence[str],
    *,
    expected_budget: dict,
    expected_backend: str = "persistent",
    expected_n_workers: int = 4,
    n_boot: int = 20000,
) -> dict:
    # Reject duplicate arms/orderings fail-closed (`Codex P0-2`)
    if len(set(arms)) != len(arms) or len(set(orderings)) != len(orderings):
        raise RuntimeError(f"FAIL-CLOSED duplicate arms or orderings: arms={arms}, orderings={orderings}")

    modules = manifest["modules"]
    fam_to_mods: Dict[str, List[str]] = defaultdict(list)
    for m in modules:
        fam_to_mods[m["family"]].append(m["label"])

    data: Dict[Tuple[str, str, str], dict] = {}
    invalid_cells: List[str] = []
    total_cells = 0
    valid_cells = 0
    expected_sha = manifest["manifest_sha256"]

    for m in modules:
        lb = m["label"]
        for o in orderings:
            for a in arms:
                total_cells += 1
                cp = _ckpt_path(exp_dir, lb, o, a)
                if not cp.exists():
                    invalid_cells.append(f"{lb}/{o}/{a}:missing")
                    continue
                try:
                    d = json.loads(cp.read_text(encoding="utf-8"))
                except Exception as exc:
                    invalid_cells.append(f"{lb}/{o}/{a}:json_err({exc})")
                    continue
                ok, reason = validate_checkpoint(
                    d,
                    expected_sha=expected_sha,
                    expected_budget=expected_budget,
                    expected_backend=expected_backend,
                    expected_n_workers=expected_n_workers,
                    mod_spec=m,
                    expected_ordering=o,
                    expected_arm=a,
                )
                if not ok:
                    invalid_cells.append(f"{lb}/{o}/{a}:{reason}")
                    continue
                data[(lb, o, a)] = d
                valid_cells += 1

    if invalid_cells:
        raise RuntimeError(
            f"FAIL-CLOSED analysis rejected {len(invalid_cells)}/{total_cells} invalid/missing checkpoints "
            f"(first 5: {invalid_cells[:5]})"
        )

    arm_summary: Dict[str, dict] = {}
    mod_solve_rate: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    mod_capped_ms: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    fam_solve_rate: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    ord_solve_rate: Dict[str, Dict[str, Fraction]] = {a: {} for a in arms}
    wall_cap_ms_exp = float(expected_budget["wall_cap_s"]) * 1e3
    wall_cap_ms_frac = Fraction(str(expected_budget["wall_cap_s"])) * 1000

    for a in arms:
        tot_solved = 0
        tot_n = 0
        sum_capped_f = Fraction(0, 1)
        sum_wall = 0.0
        sum_calls = 0.0
        sum_atoms = 0.0
        sum_wall_b = 0
        sum_call_b = 0
        sum_atom_b = 0
        sum_wh = 0
        sum_ba = 0
        sum_nm = 0
        roles_seen: set = set()
        sum_mac = 0
        sum_rw = 0
        strata_cnts = {
            "never_exposed_in_dev": [0, 0],
            "in_dev_upstream_dag": [0, 0],
            "in_dev_effective_header": [0, 0],
            "strict_unseen_carrier": [0, 0],
            "shared_dev_carrier": [0, 0],
        }

        for m in modules:
            lb = m["label"]
            m_rates: List[Fraction] = []
            m_caps: List[Fraction] = []
            targets_by_fq = {tm["fq_name"]: tm for tm in m["targets"]}
            for o in orderings:
                d = data[(lb, o, a)]
                # Derive ALL solve/time/cap/stratum aggregates strictly from validated row ledgers
                # using exact rational canonical capped-time & solve counts (`Codex P0`!)
                rows_o = d["per_theorem"]
                n_o = len(rows_o)
                s_o = sum(1 for pt in rows_o if pt["solved"])
                cap_o_f = sum(
                    (min(Fraction(str(pt["elapsed_ms"])), wall_cap_ms_frac) if pt["solved"] else wall_cap_ms_frac)
                    for pt in rows_o
                )
                wal_o = sum(float(pt["elapsed_ms"]) for pt in rows_o)
                cl_o = sum(int(pt["launched_calls"]) for pt in rows_o)
                at_o = sum(int(pt["atoms_submitted"]) for pt in rows_o)
                wb_o = sum(1 for pt in rows_o if pt["wall_bound"] or pt["wall_cap_refusals"] > 0 or pt["wall_cap_shortened_reqs"] > 0 or pt["late_ignored"] > 0)
                cb_o = sum(1 for pt in rows_o if pt["call_bound"] or pt["call_cap_truncations"] > 0)
                ab_o = sum(1 for pt in rows_o if pt["atom_bound"] or pt["atom_cap_truncations"] > 0)

                m_rates.append(Fraction(s_o, n_o))
                m_caps.append(cap_o_f / n_o)
                tot_solved += s_o
                tot_n += n_o
                sum_capped_f += cap_o_f
                sum_wall += wal_o
                sum_calls += cl_o
                sum_atoms += at_o
                sum_wall_b += wb_o
                sum_call_b += cb_o
                sum_atom_b += ab_o
                wh_d = d.get("wormholes") or {}
                if wh_d:
                    role = wh_d.get("engine_role", "wormhole")
                    roles_seen.add(role)
                    if role == "bridge_assist":
                        sum_ba += int(wh_d.get("wormhole_wins", 0))
                    else:
                        sum_wh += int(wh_d.get("wormhole_wins", 0))
                    sum_nm += int(wh_d.get("near_miss_refinements", 0))
                sum_mac += (d.get("macros") or {}).get("distinct_macro_win_theorems", 0)
                sum_rw += (d.get("macros") or {}).get("rewired_aufhebung_wins", 0)
                for pt in rows_o:
                    sv = int(pt["solved"])
                    mtm = targets_by_fq[pt["fq_name"]]
                    if mtm.get("never_exposed_in_dev"):
                        strata_cnts["never_exposed_in_dev"][0] += sv
                        strata_cnts["never_exposed_in_dev"][1] += 1
                    if mtm.get("in_dev_upstream_dag"):
                        strata_cnts["in_dev_upstream_dag"][0] += sv
                        strata_cnts["in_dev_upstream_dag"][1] += 1
                    if mtm.get("in_dev_effective_header"):
                        strata_cnts["in_dev_effective_header"][0] += sv
                        strata_cnts["in_dev_effective_header"][1] += 1
                    if mtm.get("touches_dev_carrier_type"):
                        strata_cnts["shared_dev_carrier"][0] += sv
                        strata_cnts["shared_dev_carrier"][1] += 1
                    else:
                        strata_cnts["strict_unseen_carrier"][0] += sv
                        strata_cnts["strict_unseen_carrier"][1] += 1
            mod_solve_rate[a][lb] = sum(m_rates, Fraction(0, 1)) / len(m_rates)
            mod_capped_ms[a][lb] = sum(m_caps, Fraction(0, 1)) / len(m_caps)

        for f, mlist in sorted(fam_to_mods.items()):
            fam_solve_rate[a][f] = sum((mod_solve_rate[a][lb] for lb in mlist), Fraction(0, 1)) / len(mlist)
        for o in orderings:
            s_o = sum(sum(1 for pt in data[(m["label"], o, a)]["per_theorem"] if pt["solved"]) for m in modules)
            n_o = sum(len(data[(m["label"], o, a)]["per_theorem"]) for m in modules)
            ord_solve_rate[a][o] = Fraction(s_o, max(1, n_o))

        carrier_role = sorted(roles_seen)[0] if len(roles_seen) == 1 else ("mixed" if roles_seen else "none")
        mean_capped_f = sum_capped_f / max(1, tot_n)
        arm_summary[a] = {
            "solve_rate": round(tot_solved / max(1, tot_n), 4),
            "_raw_solve_rate": Fraction(tot_solved, max(1, tot_n)),
            "solved_total": tot_solved,
            "target_evals_total": tot_n,
            "mean_capped_ms": round(float(mean_capped_f), 2),
            "_raw_mean_capped_ms": mean_capped_f,
            "mean_wall_ms": round(sum_wall / max(1, tot_n), 2),
            "mean_launched_calls": round(sum_calls / max(1, tot_n), 2),
            "mean_atoms_submitted": round(sum_atoms / max(1, tot_n), 2),
            "wall_bound_total": sum_wall_b,
            "call_bound_total": sum_call_b,
            "atom_bound_total": sum_atom_b,
            "carrier_engine_role": carrier_role,
            "wormhole_wins_total": sum_wh,
            "bridge_assist_wins_total": sum_ba,
            "near_miss_refinements_total": sum_nm,
            "macro_win_theorems_total": sum_mac,
            "rewire_wins_total": sum_rw,
            "by_family": {f: round(float(v), 4) for f, v in fam_solve_rate[a].items()},
            "by_ordering": {o: round(float(v), 4) for o, v in ord_solve_rate[a].items()},
            "strata": {
                k: {"rate": round(v[0] / max(1, v[1]), 4), "solved": v[0], "n": v[1]}
                for k, v in strata_cnts.items()
            },
        }

    # Check nonbinding outer limit integrity & frozen primary confirmatory settings (`Codex P0-3` + `P0-7`)
    nonbinding_limit = expected_budget.get("nonbinding_limit")
    nonbinding_violations = 0
    if nonbinding_limit == "call_cap":
        nonbinding_violations = sum(s["call_bound_total"] for s in arm_summary.values())
    elif nonbinding_limit == "wall_cap":
        nonbinding_violations = sum(s["wall_bound_total"] for s in arm_summary.values())
    nonbinding_ok = (nonbinding_violations == 0)

    primary_prof_name = (manifest.get("budgets") or {}).get("primary_profile", "wall_only_5s")
    primary_profile_ok = (expected_budget == BUDGET_PROFILES.get(primary_prof_name))
    req_boot = int((manifest.get("acceptance_gates") or {}).get("cluster_bootstrap_replicates", 20000))
    n_boot_ok = (int(n_boot) >= req_boot)

    full_arms_ok = (set(arms) == set(manifest["preregistered_arms"]))
    full_ords_ok = (set(orderings) == set(manifest["preregistered_orderings"]))
    confirmatory_eligible = bool(
        full_arms_ok
        and full_ords_ok
        and primary_profile_ok
        and n_boot_ok
        and nonbinding_ok
        and (valid_cells == total_cells)
    )

    # Fixed outcome-independent contrast family (`Codex P0-7`): ALWAYS uses exact `FIXED_CONTRAST_FAMILY`!
    comp_specs = [(cid, a, b) for cid, a, b in FIXED_CONTRAST_FAMILY if a in arms and b in arms]
    m_hyp = len(FIXED_CONTRAST_FAMILY)  # ALWAYS adjust for the full fixed family size (7) even on subsets!

    raw_comps = []
    for cid, a, b in comp_specs:
        bs_strat = _paired_cluster_bootstrap_exact(fam_to_mods, mod_solve_rate[a], mod_solve_rate[b], n_boot=n_boot, stratified=True)
        bs_unstrat = _paired_cluster_bootstrap_exact(fam_to_mods, mod_solve_rate[a], mod_solve_rate[b], n_boot=n_boot, stratified=False)
        bs_time = _paired_cluster_bootstrap_exact(fam_to_mods, mod_capped_ms[a], mod_capped_ms[b], n_boot=n_boot, stratified=True)
        lofo_raw: Dict[str, Fraction] = {}
        for drop_f in sorted(fam_to_mods.keys()):
            kept_m = [m["label"] for m in modules if m["family"] != drop_f]
            lofo_raw[drop_f] = Fraction(100, 1) * sum((mod_solve_rate[a][lb] - mod_solve_rate[b][lb] for lb in kept_m), Fraction(0, 1)) / len(kept_m)
        fam_deltas_raw: Dict[str, Fraction] = {f: Fraction(100, 1) * (fam_solve_rate[a][f] - fam_solve_rate[b][f]) for f in sorted(fam_to_mods.keys())}
        ord_deltas_raw: Dict[str, Fraction] = {o: Fraction(100, 1) * (ord_solve_rate[a][o] - ord_solve_rate[b][o]) for o in orderings}
        base_cap_f: Fraction = arm_summary[b]["_raw_mean_capped_ms"]
        a_cap_f: Fraction = arm_summary[a]["_raw_mean_capped_ms"]
        time_red_pct_f = (Fraction(100, 1) * (base_cap_f - a_cap_f) / base_cap_f) if base_cap_f > 0 else Fraction(0, 1)
        delta_pp_f = Fraction(100, 1) * bs_strat["point"]
        raw_comps.append({
            "id": cid, "arm_a": a, "arm_b": b,
            "delta_pp": round(float(delta_pp_f), 2),
            "strat_ci95_pp": [round(float(Fraction(100, 1) * bs_strat["ci95_lo"]), 2), round(float(Fraction(100, 1) * bs_strat["ci95_hi"]), 2)],
            "unstrat_ci95_pp": [round(float(Fraction(100, 1) * bs_unstrat["ci95_lo"]), 2), round(float(Fraction(100, 1) * bs_unstrat["ci95_hi"]), 2)],
            "p_raw": round(bs_strat["p_two_sided"], 5),
            "capped_time_delta_ms": round(float(bs_time["point"]), 2),
            "capped_time_ci95_ms": [round(float(bs_time["ci95_lo"]), 2), round(float(bs_time["ci95_hi"]), 2)],
            "p_time_raw": round(bs_time["p_two_sided"], 5),
            "capped_time_reduction_pct": round(float(time_red_pct_f), 2),
            "family_deltas_pp": {k: round(float(v), 2) for k, v in fam_deltas_raw.items()},
            "lofo_deltas_pp": {k: round(float(v), 2) for k, v in lofo_raw.items()},
            "ordering_deltas_pp": {k: round(float(v), 2) for k, v in ord_deltas_raw.items()},
            "_raw": {
                "delta_pp": delta_pp_f,
                "base_cap_f": base_cap_f,
                "a_cap_f": a_cap_f,
                "time_red_pct": time_red_pct_f,
                "fam_deltas": fam_deltas_raw,
                "lofo_deltas": lofo_raw,
                "ord_deltas": ord_deltas_raw,
            },
            "_boot_solve_ints": bs_strat["boot_ints"],
            "_boot_solve_denom": bs_strat["scale_denom"],
            "_boot_time_ints": bs_time["boot_ints"],
            "_boot_time_denom": bs_time["scale_denom"],
        })

    # Holm-Bonferroni p-values + strictly simultaneous Bonferroni 95% CIs (alpha / m_hyp) for BOTH solve AND time (exact Fraction!)
    alpha_simul = 0.05 / max(1, m_hyp)
    ranked_s = sorted(range(len(raw_comps)), key=lambda i: raw_comps[i]["p_raw"])
    rm_s = 0.0
    for rank, idx in enumerate(ranked_s):
        mult = max(1, m_hyp - rank)
        p_adj = min(1.0, max(rm_s, raw_comps[idx]["p_raw"] * mult))
        rm_s = p_adj
        bm_i = raw_comps[idx].pop("_boot_solve_ints")
        bm_d = raw_comps[idx].pop("_boot_solve_denom")
        lo_adj_f = Fraction(100 * bm_i[max(0, int((alpha_simul / 2.0) * len(bm_i)))], bm_d)
        hi_adj_f = Fraction(100 * bm_i[min(len(bm_i) - 1, int((1.0 - alpha_simul / 2.0) * len(bm_i)))], bm_d)
        raw_comps[idx]["p_holm"] = round(p_adj, 5)
        raw_comps[idx]["simul_ci_pp"] = [round(float(lo_adj_f), 2), round(float(hi_adj_f), 2)]
        raw_comps[idx]["_raw"]["simul_lo_pp"] = lo_adj_f
        raw_comps[idx]["_raw"]["simul_hi_pp"] = hi_adj_f

    ranked_t = sorted(range(len(raw_comps)), key=lambda i: raw_comps[i]["p_time_raw"])
    rm_t = 0.0
    for rank, idx in enumerate(ranked_t):
        mult = max(1, m_hyp - rank)
        p_adj_t = min(1.0, max(rm_t, raw_comps[idx]["p_time_raw"] * mult))
        rm_t = p_adj_t
        bmt_i = raw_comps[idx].pop("_boot_time_ints")
        bmt_d = raw_comps[idx].pop("_boot_time_denom")
        lo_t_f = Fraction(bmt_i[max(0, int((alpha_simul / 2.0) * len(bmt_i)))], bmt_d)
        hi_t_f = Fraction(bmt_i[min(len(bmt_i) - 1, int((1.0 - alpha_simul / 2.0) * len(bmt_i)))], bmt_d)
        raw_comps[idx]["p_time_holm"] = round(p_adj_t, 5)
        raw_comps[idx]["simul_time_ci_ms"] = [round(float(lo_t_f), 2), round(float(hi_t_f), 2)]
        raw_comps[idx]["_raw"]["simul_time_lo_ms"] = lo_t_f
        raw_comps[idx]["_raw"]["simul_time_hi_ms"] = hi_t_f

    comps_by_id = {c["id"]: c for c in raw_comps}
    flat_cands = [c for c in ("B0_Plus", "Flat_Strong", "Flat_BridgeAssist") if c in arms]
    strongest_flat = max(flat_cands, key=lambda c: arm_summary[c]["_raw_solve_rate"]) if flat_cands else None

    # Issue confirmatory acceptance gates ONLY when `confirmatory_eligible == True`!
    # Evaluate ALL gate predicates strictly on UNROUNDED floats (`Codex P1-6`!) and round ONLY for display!
    gates: Dict[str, dict] = {}
    withheld_reasons: List[str] = []
    if not full_arms_ok:
        withheld_reasons.append("incomplete_preregistered_arms")
    if not full_ords_ok:
        withheld_reasons.append("incomplete_preregistered_orderings")
    if not primary_profile_ok:
        withheld_reasons.append(f"non_primary_profile({expected_budget.get('profile')}!={primary_prof_name})")
    if not n_boot_ok:
        withheld_reasons.append(f"insufficient_bootstrap_replicates({n_boot}<{req_boot})")
    if not nonbinding_ok:
        withheld_reasons.append(f"nonbinding_limit_bound({nonbinding_limit}={nonbinding_violations})")

    if confirmatory_eligible and strongest_flat:
        sys_cid = f"CTMR_Flat_vs_{strongest_flat}"
        sys_c = comps_by_id[sys_cid]
        sr = sys_c["_raw"]
        sys_pass = (sr["delta_pp"] >= Fraction(5, 1)) and (sr["simul_lo_pp"] > 0)
        pos_fams = sum(1 for v in sr["fam_deltas"].values() if v > 0)
        min_fam_raw = min(sr["fam_deltas"].values())
        lofo_pos = all(v > 0 for v in sr["lofo_deltas"].values())
        pos_ords = sum(1 for v in sr["ord_deltas"].values() if v > 0)
        min_ord_raw = min(sr["ord_deltas"].values())
        breadth_pass = (
            (pos_fams >= 4)
            and (min_fam_raw >= Fraction(-5, 1))
            and lofo_pos
            and (pos_ords >= 4)
            and (min_ord_raw >= Fraction(-2, 1))
        )
        gates["system_value_gate"] = {
            "pass": sys_pass,
            "strongest_flat": strongest_flat,
            "fixed_family_contrast": sys_cid,
            "fixed_family_size": m_hyp,
            "delta_pp": sys_c["delta_pp"],
            "simul_ci_lo_pp": sys_c["simul_ci_pp"][0],
            "required": ">= +5.0 pp and simultaneous 95% LB > 0",
        }
        gates["breadth_gate"] = {
            "pass": breadth_pass,
            "positive_families": f"{pos_fams}/5",
            "min_family_pp": round(float(min_fam_raw), 2),
            "all_lofo_positive": lofo_pos,
            "positive_orderings": f"{pos_ords}/{len(orderings)}",
            "min_ordering_pp": round(float(min_ord_raw), 2),
        }
        sc = comps_by_id["Scheduler_CTMR_Robust_vs_CTMR_Flat"]
        scr = sc["_raw"]
        sched_solve_pass = (scr["delta_pp"] >= Fraction(2, 1)) and (scr["simul_lo_pp"] > 0)
        # Exact rational 10% comparison: `10 * (baseline - robust) >= baseline` (`Codex P0`!)
        sched_time_pass = (
            (scr["base_cap_f"] > 0)
            and (10 * (scr["base_cap_f"] - scr["a_cap_f"]) >= scr["base_cap_f"])
            and (scr["simul_time_hi_ms"] < 0)
            and (scr["simul_lo_pp"] >= Fraction(-2, 1))
        )
        gates["scheduler_extension_gate"] = {
            "pass": bool(sched_solve_pass or sched_time_pass),
            "delta_pp": sc["delta_pp"],
            "simul_ci_lo_pp": sc["simul_ci_pp"][0],
            "capped_time_reduction_pct": sc["capped_time_reduction_pct"],
            "simul_time_ci_hi_ms": sc["simul_time_ci_ms"][1],
            "solve_branch_pass": sched_solve_pass,
            "time_branch_pass": sched_time_pass,
            "verdict": "RETAIN_CTMR_ROBUST" if (sched_solve_pass or sched_time_pass) else "DEMOTE_TO_CTMR_FLAT",
        }

    # Strip internal unrounded scratch fields before JSON serialization
    for c in raw_comps:
        c.pop("_raw", None)
    for a in arms:
        arm_summary[a].pop("_raw_solve_rate", None)
        arm_summary[a].pop("_raw_mean_capped_ms", None)

    report = {
        "exp_dir": str(exp_dir),
        "manifest_sha256": expected_sha,
        "budget": expected_budget,
        "backend": expected_backend,
        "n_workers": expected_n_workers,
        "orderings": list(orderings),
        "arms": list(arms),
        "replays_certified": f"{valid_cells}/{total_cells}",
        "all_replays_ok": (valid_cells == total_cells and total_cells > 0),
        "nonbinding_limit_ok": nonbinding_ok,
        "nonbinding_limit_violations": nonbinding_violations,
        "confirmatory_eligible": confirmatory_eligible,
        "gates_withheld_reasons": withheld_reasons,
        "fixed_contrast_family_size": m_hyp,
        "strongest_flat_comparator": strongest_flat,
        "arm_summary": arm_summary,
        "paired_comparisons": raw_comps,
        "acceptance_gates": gates,
    }
    out_summary = exp_dir / "_SUMMARY_REPORT.json"
    _atomic_write_json(out_summary, report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-tag", type=str, required=True, help="Experiment directory name under cai_v2/results_stage2b/")
    ap.add_argument("--profile", choices=sorted(BUDGET_PROFILES.keys()), default="wall_only_5s")
    ap.add_argument("--backend", choices=("persistent", "subprocess"), default="persistent")
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--mod-concurrency", type=int, default=2)
    ap.add_argument("--arms", type=str, default="", help="Comma-separated arms (default: manifest preregistered_arms)")
    ap.add_argument("--orderings", type=str, default="source,reversed,perm_101,perm_202,perm_303")
    ap.add_argument("--modules", type=str, default="", help="Optional comma-separated module labels filter")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    manifest = load_verified_manifest(MANIFEST_PATH)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(manifest["preregistered_arms"])
    orderings = [o.strip() for o in args.orderings.split(",") if o.strip()]
    if len(set(arms)) != len(arms):
        raise RuntimeError(f"Duplicate arms in --arms: {arms}")
    if len(set(orderings)) != len(orderings):
        raise RuntimeError(f"Duplicate orderings in --orderings: {orderings}")

    budget = dict(BUDGET_PROFILES[args.profile])
    exp_dir = RESULTS_ROOT / args.exp_tag
    exp_dir.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        mods = list(manifest["modules"])
        if args.modules:
            wanted = {x.strip() for x in args.modules.split(",") if x.strip()}
            mods = [m for m in mods if m["label"] in wanted]
            if len(mods) != len(wanted):
                raise RuntimeError(f"Unknown module label in --modules: {wanted}")
        print(
            f"=== STAGE 2B FROZEN HOLDOUT [{args.exp_tag}] | profile={args.profile} | sha={manifest['manifest_sha256'][:12]} | "
            f"mods={len(mods)} | ords={len(orderings)} | arms={len(arms)} | budget={budget} ===",
            flush=True,
        )
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, args.mod_concurrency)) as ex:
            futs = [
                ex.submit(
                    run_module_holdout, m, manifest["manifest_sha256"], exp_dir,
                    arms, orderings, args.backend, args.n_workers, budget,
                )
                for m in mods
            ]
            tot_done, tot_cached = 0, 0
            for f in futs:
                _, d_cnt, c_cnt = f.result()
                tot_done += d_cnt
                tot_cached += c_cnt
        print(
            f"=== RUN COMPLETE [{args.exp_tag}] | newly_certified={tot_done} | cached={tot_cached} | wall={time.perf_counter()-t0:.1f}s ===",
            flush=True,
        )

    all_present = all(
        _ckpt_path(exp_dir, m["label"], o, a).exists()
        for m in manifest["modules"] for o in orderings for a in arms
    )
    if all_present or args.analyze_only:
        rep = analyze_experiment(
            manifest, exp_dir, arms, orderings,
            expected_budget=budget,
            expected_backend=args.backend,
            expected_n_workers=args.n_workers,
            n_boot=args.n_boot,
        )
        print("-" * 110, flush=True)
        print(
            f"SUMMARY [{args.exp_tag}] | replays={rep['replays_certified']} | "
            f"nonbinding_ok={rep['nonbinding_limit_ok']} | confirmatory={rep['confirmatory_eligible']} | "
            f"strongest_flat={rep['strongest_flat_comparator']}",
            flush=True,
        )
        for a in arms:
            s = rep["arm_summary"][a]
            print(
                f"  {a:18s} | solve={s['solve_rate']*100:5.2f}% ({s['solved_total']:4d}/{s['target_evals_total']:4d}) | "
                f"capped={s['mean_capped_ms']:6.0f}ms | calls={s['mean_launched_calls']:5.2f} | "
                f"neverDev={s['strata']['never_exposed_in_dev']['rate']*100:5.1f}% | "
                f"unseenCarr={s['strata']['strict_unseen_carrier']['rate']*100:5.1f}% | "
                f"wh={s['wormhole_wins_total']:3d} ba={s['bridge_assist_wins_total']:3d} mac={s['macro_win_theorems_total']:3d} | "
                f"bound(w={s['wall_bound_total']},c={s['call_bound_total']})",
                flush=True,
            )
        print("PAIRED COMPARISONS (fixed 7-contrast family, 20-cluster stratified bootstrap + simultaneous Bonferroni CIs):", flush=True)
        for c in rep["paired_comparisons"]:
            print(
                f"  {c['id']:36s} | Δ={c['delta_pp']:+6.2f}pp | CI95={c['strat_ci95_pp']} | "
                f"SimulCI={c['simul_ci_pp']} | p_holm={c['p_holm']:.4f} | "
                f"time={c['capped_time_reduction_pct']:+5.1f}% (SimulTimeCI={c['simul_time_ci_ms']})",
                flush=True,
            )
        if rep["acceptance_gates"]:
            print("GATES:", json.dumps(rep["acceptance_gates"], indent=2), flush=True)
        else:
            print("GATES WITHHELD:", rep["gates_withheld_reasons"], flush=True)


if __name__ == "__main__":
    main()
