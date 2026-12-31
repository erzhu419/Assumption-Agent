"""Standalone Phase-1 confirmatory analysis (fixed-observed-SE max-|Z| bootstrap).

Reads existing schema-v7 run JSON records directly without modifying solver code.
Implements the preregistered endpoint hierarchy, strict completeness/soundness
validation, input/output alias protection, exact Fraction-backed contrast
computation, exact integer tie resolution for discrete metrics, and stratified
paired-cluster OLS across grid arenas.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bound_and_lift.core.stats import _sign_test
from bound_and_lift.core.types import PHASE1_ARM_NAMES
from bound_and_lift.runner import NORMALIZATION, _count, _read_record, _strings, _support_coverage

DEADLINES = {"2": 30.0, "3_14s": 90.0, "3_30_1": 120.0, "3_30_2": 120.0, "3_30_2_cov": 120.0}
EXPECTED_OPTIONS = {
    "2": {},
    "3_14s": {"cold_start": True, "coverage_ranking": False},
    "3_30_1": {"cold_start": True, "coverage_ranking": False},
    "3_30_2": {"cold_start": True, "coverage_ranking": False},
    "3_30_2_cov": {"cold_start": True, "coverage_ranking": True},
}
EXPECTED_BASE_ARENA = {
    "2": "2",
    "3_14s": "3_14s",
    "3_30_1": "3_30_1",
    "3_30_2": "3_30_2",
    "3_30_2_cov": "3_30_2",
}
EXPECTED_ARMS = {
    "2": tuple(PHASE1_ARM_NAMES),
    "3_14s": tuple(PHASE1_ARM_NAMES),
    "3_30_1": tuple(PHASE1_ARM_NAMES),
    "3_30_2": tuple(PHASE1_ARM_NAMES),
    "3_30_2_cov": ("A2_cert_routing", "A2_routing_cuts", "D_static_routed"),
}
EXPECTED_SEEDS = (0, 1)
SPLIT_N_INSTANCES = {"phase1_eval": 24, "phase1_dev": 8}
GRID_ARENAS = ("3_14s", "3_30_1", "3_30_2")
ARENA_ORDER = ("2", "3_14s", "3_30_1", "3_30_2", "3_30_2_cov")
CUBE_ARMS = (
    "A0_scheduler_only",
    "A1_bound_only",
    "A0_cuts_only",
    "A1_bound_cuts",
    "A2_cert_routing",
    "A2_routing_cuts",
    "M_no_res_fb",
    "M_full",
)
REQUIRED_LEDGER_INT_FIELDS = ("n_false_cut_flags", "n_cuts", "n_support_cuts")


def _require_nonneg_int(obj: dict[str, Any], key: str, path: Path) -> int:
    if key not in obj:
        raise ValueError(f"Missing required integer field {key!r} in {path}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Invalid non-negative integer field {key!r}={val!r} in {path}")
    return int(val)


def _require_nonneg_float(obj: dict[str, Any], key: str, path: Path) -> float:
    if key not in obj:
        raise ValueError(f"Missing required numeric field {key!r} in {path}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"Invalid non-negative numeric field {key!r}={val!r} in {path}")
    return float(val)


def _support_audit_value(rec: dict[str, Any], primary_key: str, fallback_key: str, path: Path) -> int:
    if primary_key in rec:
        return _require_nonneg_int(rec, primary_key, path)
    if fallback_key in rec:
        return _require_nonneg_int(rec, fallback_key, path)
    raise ValueError(f"Missing required support audit field {primary_key!r} (or {fallback_key!r}) in {path}")


def _norm_u(arena_key: str, run: dict[str, Any]) -> float:
    """Normalized utility; infeasible runs map to -1.0 per runner.NORMALIZATION convention."""
    base = EXPECTED_BASE_ARENA[arena_key]
    floor, ceiling = NORMALIZATION[base]
    if not run["feasible"]:
        return -1.0
    return max(0.0, min(1.0, (float(run["returned_value"]) - floor) / (ceiling - floor)))


def _capped_ff(arena_key: str, run: dict[str, Any]) -> float:
    del arena_key
    deadline = float(run["cpu_deadline_sec"])
    return float(run["first_feasible_cpu_sec"]) if run["feasible"] else deadline


def _attained_at(t_cut: float, run: dict[str, Any]) -> float:
    return 1.0 if (bool(run["feasible"]) and float(run["first_feasible_cpu_sec"]) <= t_cut) else 0.0


def _validate_output_paths(out_json: Path, out_md: Path, input_paths: list[Path], base_dir: Path) -> None:
    """Reject identical outputs or any output path aliasing an input record or runs directory."""
    rj = os.path.realpath(out_json)
    rm = os.path.realpath(out_md)
    if rj == rm:
        raise ValueError(f"--out-json and --out-md resolve to the same path: {rj}")

    def _stat_id(p: Path) -> tuple[int, int] | None:
        if os.path.exists(p):
            st = os.stat(p)
            return (st.st_dev, st.st_ino)
        return None

    sj = _stat_id(out_json)
    sm = _stat_id(out_md)
    if sj is not None and sm is not None and sj == sm:
        raise ValueError(f"--out-json and --out-md alias the same inode: {out_json} / {out_md}")

    input_real = {os.path.realpath(p) for p in input_paths}
    input_inodes = {sid for p in input_paths if (sid := _stat_id(p)) is not None}
    runs_dirs = [os.path.realpath(base_dir / akey / "runs") for akey in ARENA_ORDER]

    for label, p, rp, sp in (("--out-json", out_json, rj, sj), ("--out-md", out_md, rm, sm)):
        if rp in input_real or (sp is not None and sp in input_inodes):
            raise ValueError(f"{label} ({p}) aliases an input run record and would overwrite it")
        for rd in runs_dirs:
            if rp == rd or rp.startswith(rd + os.sep):
                raise ValueError(f"{label} ({p}) resolves inside input runs directory {rd}")


def _load_arena_strict(
    in_dir: Path,
    arena_key: str,
    *,
    expected_split: str,
    expected_n_instances: int,
) -> tuple[dict[str, dict[tuple[str, int], dict[str, Any]]], list[Path]]:
    runs_dir = in_dir / "runs"
    if not runs_dir.is_dir():
        raise ValueError(f"Missing required runs directory: {runs_dir}")
    paths = sorted(runs_dir.glob("*.json"))
    if not paths:
        raise ValueError(f"No JSON records found in {runs_dir}")

    exp_arena = EXPECTED_BASE_ARENA[arena_key]
    exp_deadline = DEADLINES[arena_key]
    exp_opts = EXPECTED_OPTIONS[arena_key]
    exp_arms = set(EXPECTED_ARMS[arena_key])

    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    seen_keys: set[tuple[str, str, int]] = set()
    instance_params: dict[str, dict[str, Any]] = {}
    for path in paths:
        rec = _read_record(path)
        if rec.get("schema_version") != 7:
            raise ValueError(f"Expected schema_version 7 in {path}, got {rec.get('schema_version')}")
        if rec.get("arena") != exp_arena:
            raise ValueError(f"Arena mismatch in {path}: expected {exp_arena!r}, got {rec.get('arena')!r}")
        if rec.get("split") != expected_split:
            raise ValueError(f"Split mismatch in {path}: expected {expected_split!r}, got {rec.get('split')!r}")
        arm = rec.get("arm")
        if arm not in exp_arms:
            raise ValueError(f"Unexpected arm {arm!r} in {path} for config {arena_key!r}")
        raw_deadline = rec.get("cpu_deadline_sec")
        if type(raw_deadline) not in (int, float) or not math.isfinite(float(raw_deadline)):
            raise ValueError(f"Invalid cpu_deadline_sec={raw_deadline!r} in {path}")
        if abs(float(raw_deadline) - exp_deadline) > 1e-9:
            raise ValueError(
                f"Deadline mismatch in {path}: expected {exp_deadline}, got {raw_deadline}"
            )
        opts = rec.get("options")
        if not isinstance(opts, dict):
            raise ValueError(f"Missing or non-dict options in {path}")
        if set(opts.keys()) != set(exp_opts.keys()):
            raise ValueError(
                f"Option keys mismatch in {path}: expected {sorted(exp_opts)}, got {sorted(opts)}"
            )
        for opt_key, opt_exp in exp_opts.items():
            if type(opts[opt_key]) is not bool:
                raise ValueError(f"Option {opt_key!r} must be bool in {path}, got {type(opts[opt_key]).__name__}={opts[opt_key]!r}")
            if opts[opt_key] != opt_exp:
                raise ValueError(
                    f"{opt_key} mismatch in {path}: expected {opt_exp}, got {opts[opt_key]}"
                )
        raw_seed = rec.get("seed")
        if type(raw_seed) is not int or raw_seed not in EXPECTED_SEEDS:
            raise ValueError(f"Invalid seed {raw_seed!r} in {path}; expected int in {EXPECTED_SEEDS}")
        seed = raw_seed
        iid = rec.get("instance_id")
        if not isinstance(iid, str) or not iid:
            raise ValueError(f"Invalid instance_id {iid!r} in {path}")
        full_key = (arm, iid, seed)
        if full_key in seen_keys:
            raise ValueError(f"Duplicate run key {full_key} detected in {path}")
        seen_keys.add(full_key)

        params = rec.get("instance_parameters")
        if not isinstance(params, dict):
            raise ValueError(f"Missing or non-dict instance_parameters in {path}")
        if iid not in instance_params:
            instance_params[iid] = params
        elif instance_params[iid] != params:
            raise ValueError(f"Inconsistent instance_parameters for {iid!r} in {path}")

        # Validate required schema-v7 soundness fields and counter reconciliation
        ledger = rec.get("ledger")
        if not isinstance(ledger, dict):
            raise ValueError(f"Missing required ledger dict in {path}")
        for lf in REQUIRED_LEDGER_INT_FIELDS:
            _require_nonneg_int(ledger, lf, path)
        _require_nonneg_int(ledger, "n_shadow_cuts", path)
        _require_nonneg_float(ledger, "overrun_cpu_sec", path)
        ledger_deadline = ledger.get("cpu_deadline_sec")
        if type(ledger_deadline) not in (int, float) or not math.isfinite(float(ledger_deadline)):
            raise ValueError(f"Invalid ledger.cpu_deadline_sec={ledger_deadline!r} in {path}")
        if abs(float(ledger_deadline) - float(raw_deadline)) > 1e-9:
            raise ValueError(
                f"ledger.cpu_deadline_sec ({ledger_deadline}) disagrees with cpu_deadline_sec ({raw_deadline}) in {path}"
            )

        for req_key in ("oracle_audit", "cuts", "support_cuts", "oracle_audited_cuts", "unaudited_cuts"):
            if req_key not in rec:
                raise ValueError(f"Missing required schema-v7 field {req_key!r} in {path}")
        support = _support_coverage(rec, require_counts=True)

        cuts = rec["cuts"]
        if not isinstance(cuts, list):
            raise ValueError(f"cuts must be a list in {path}")
        for c in cuts:
            if not isinstance(c, dict) or type(c.get("shadow_only")) is not bool:
                raise ValueError(f"Invalid cut entry shadow_only in {path}")
        audited = rec["oracle_audited_cuts"]
        unaudited = rec["unaudited_cuts"]
        if not (_count(audited) and _count(unaudited)):
            raise ValueError(f"Invalid box audit counts ({audited!r}, {unaudited!r}) in {path}")
        n_shadow = sum(c["shadow_only"] for c in cuts)
        if ledger["n_shadow_cuts"] != n_shadow:
            raise ValueError(f"ledger.n_shadow_cuts ({ledger['n_shadow_cuts']}) disagrees with cuts ({n_shadow}) in {path}")
        if ledger["n_cuts"] != len(cuts) - n_shadow or ledger["n_cuts"] != audited + unaudited:
            raise ValueError(
                f"Box cut reconciliation failed in {path}: n_cuts={ledger['n_cuts']}, "
                f"non_shadow={len(cuts) - n_shadow}, audited+unaudited={audited + unaudited}"
            )

        audit = rec["oracle_audit"]
        if audit is None:
            # Do not reject nonzero n_false_cut_flags here so the hard soundness gate emits the report and exits 2.
            if audited != 0 or support["oracle_audited_support_cuts"] != 0:
                raise ValueError(f"oracle_audit is None but audited counts are nonzero in {path}")
        else:
            if not isinstance(audit, dict):
                raise ValueError(f"oracle_audit must be dict or None in {path}")
            for ak in ("n_checked", "n_support_checked", "n_unaudited_support_cuts", "n_invalid_bounds", "n_false_cuts"):
                if ak not in audit or not _count(audit[ak]):
                    raise ValueError(f"Invalid or missing oracle_audit.{ak} in {path}")
            for lk in ("invalid_bounds", "false_cuts", "invalid_support_bounds", "false_support_cuts"):
                if lk not in audit or not _strings(audit[lk]):
                    raise ValueError(f"Invalid or missing oracle_audit.{lk} in {path}")
            if audit["n_checked"] != audited:
                raise ValueError(f"oracle_audit.n_checked disagrees with oracle_audited_cuts in {path}")
            if audit["n_support_checked"] != support["oracle_audited_support_cuts"]:
                raise ValueError(f"oracle_audit.n_support_checked disagrees with support coverage in {path}")
            if audit["n_unaudited_support_cuts"] != support["unaudited_support_cuts"]:
                raise ValueError(f"oracle_audit.n_unaudited_support_cuts disagrees with support coverage in {path}")
            checked = audited + support["oracle_audited_support_cuts"]
            if not (audit["n_invalid_bounds"] == len(audit["invalid_bounds"]) <= checked):
                raise ValueError(f"oracle_audit.n_invalid_bounds inconsistent in {path}")
            if not (audit["n_false_cuts"] == len(audit["false_cuts"]) == ledger["n_false_cut_flags"] <= checked):
                raise ValueError(f"oracle_audit.n_false_cuts inconsistent in {path}")
            if len(audit["false_support_cuts"]) > audit["n_false_cuts"]:
                raise ValueError(f"oracle_audit.false_support_cuts exceeds n_false_cuts in {path}")
            if len(audit["invalid_support_bounds"]) > audit["n_invalid_bounds"]:
                raise ValueError(f"oracle_audit.invalid_support_bounds exceeds n_invalid_bounds in {path}")

        if bool(rec["feasible"]):
            ff = rec.get("first_feasible_cpu_sec")
            if ff is None or type(ff) not in (int, float) or not math.isfinite(float(ff)) or float(ff) < 0.0:
                raise ValueError(f"Invalid first_feasible_cpu_sec={ff!r} for feasible run in {path}")

        by_arm[arm][(iid, seed)] = rec

    if set(by_arm.keys()) != exp_arms:
        raise ValueError(
            f"Arm set mismatch in {arena_key}: missing={sorted(exp_arms - set(by_arm))}, "
            f"extra={sorted(set(by_arm) - exp_arms)}"
        )

    expected_pairs_count = expected_n_instances * len(EXPECTED_SEEDS)
    ref_keys = None
    for arm in EXPECTED_ARMS[arena_key]:
        keys = set(by_arm[arm].keys())
        if len(keys) != expected_pairs_count:
            raise ValueError(
                f"Incomplete run count in {arena_key}/{arm}: got {len(keys)}, expected {expected_pairs_count}"
            )
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            raise ValueError(
                f"Mismatched (instance_id, seed) keys in {arena_key}/{arm} vs reference arm"
            )
    assert ref_keys is not None
    inst_seeds: dict[str, set[int]] = defaultdict(set)
    for iid, s in ref_keys:
        inst_seeds[iid].add(s)
    if len(inst_seeds) != expected_n_instances:
        raise ValueError(
            f"Instance count mismatch in {arena_key}: got {len(inst_seeds)}, expected {expected_n_instances}"
        )
    bad_insts = {iid: sorted(ss) for iid, ss in inst_seeds.items() if ss != set(EXPECTED_SEEDS)}
    if bad_insts:
        raise ValueError(f"Incomplete matched seeds in {arena_key}: {bad_insts}")

    return by_arm, paths


def _exact_fraction_bootstrap_stats(
    exact_cols: list[list[Fraction]],
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, list[list[float]], list[float], list[float]]:
    """Unified exact-Fraction tie-preserving fixed-observed-SE max-|Z| bootstrap.

    Cancels the positive common factor sqrt((n - 1) / n):
      est_j = S_j / n,   err_j = sqrt(ss_j / (n * (n - 1)))
      obs_Z_k = (S_k / sqrt(ss_k)) * sqrt((n - 1) / n)
      Z_{b,j} = (C_{b,j} / sqrt(ss_j)) * sqrt((n - 1) / n)
    where S_j = sum_i d_{ij}, c_{ij} = d_{ij} - S_j / n, ss_j = sum_i c_{ij}^2,
    and C_{b,j} = sum_{i in b} c_{ij}.

    Uses a fast float64 pass across all bootstrap draws and invokes exact Fraction
    arithmetic ONLY for candidates inside the narrow near-tie band (1e-9 rel tol)
    around obs_Z, |obs_Z|, or the 95th-percentile critical value.
    """
    k = len(exact_cols)
    n = len(exact_cols[0])
    s_vec = [sum(col, Fraction(0)) for col in exact_cols]
    mu_vec = [s / n for s in s_vec]
    c_mat = [[d - mu_vec[j] for d in exact_cols[j]] for j in range(k)]
    ss_vec = [sum((c * c for c in c_mat[j]), Fraction(0)) for j in range(k)]
    s_sq_vec = [s * s for s in s_vec]

    c_arr = np.asarray([[float(c) for c in col] for col in c_mat], dtype=np.float64).T  # (n, k)
    ss_arr = np.asarray([float(ss) for ss in ss_vec], dtype=np.float64)
    sqrt_ss = np.sqrt(ss_arr)
    obs_ratio_arr = np.asarray([float(s) for s in s_vec], dtype=np.float64) / sqrt_ss
    abs_obs_ratio_arr = np.abs(obs_ratio_arr)

    rng = np.random.default_rng(seed)
    draws_per_chunk = 1024
    z_abs_float = np.empty(n_boot, dtype=np.float64)
    z_pos_float = np.empty(n_boot, dtype=np.float64)
    abs_exc = [0] * k
    pos_exc = [0] * k

    def _exact_abs_ge(c_val: Fraction, ss_j: Fraction, s_sq_k: Fraction, ss_k: Fraction) -> bool:
        return (c_val * c_val) * ss_k >= s_sq_k * ss_j

    def _exact_signed_ge(c_val: Fraction, ss_j: Fraction, s_k: Fraction, s_sq_k: Fraction, ss_k: Fraction) -> bool:
        if c_val >= 0 and s_k < 0:
            return True
        if c_val < 0 and s_k >= 0:
            return False
        lhs = (c_val * c_val) * ss_k
        rhs = s_sq_k * ss_j
        return lhs >= rhs if c_val >= 0 else lhs <= rhs

    chunk_starts = list(range(0, n_boot, draws_per_chunk))
    all_idx_chunks: list[np.ndarray] = []
    for start in chunk_starts:
        stop = min(start + draws_per_chunk, n_boot)
        idx = rng.integers(n, size=(stop - start, n))
        all_idx_chunks.append(idx)
        c_sum = c_arr[idx].sum(axis=1)  # (B, k)
        r_scaled = c_sum / sqrt_ss
        r_abs_b = np.abs(r_scaled).max(axis=1)
        r_pos_b = r_scaled.max(axis=1)
        z_abs_float[start:stop] = r_abs_b
        z_pos_float[start:stop] = r_pos_b

        for j in range(k):
            target_abs = float(abs_obs_ratio_arr[j])
            tol_abs = 1e-9 * max(1.0, target_abs)
            gt_abs = r_abs_b > target_abs + tol_abs
            lt_abs = r_abs_b < target_abs - tol_abs
            abs_exc[j] += int(np.count_nonzero(gt_abs))
            tie_abs_rows = np.flatnonzero(~(gt_abs | lt_abs))
            if tie_abs_rows.size:
                s_sq_j = s_sq_vec[j]
                ss_j = ss_vec[j]
                for r in tie_abs_rows:
                    row_idx = idx[r].tolist()
                    if any(
                        _exact_abs_ge(
                            sum((c_mat[col_j][ii] for ii in row_idx), Fraction(0)),
                            ss_vec[col_j],
                            s_sq_j,
                            ss_j,
                        )
                        for col_j in range(k)
                    ):
                        abs_exc[j] += 1

            target_pos = float(obs_ratio_arr[j])
            tol_pos = 1e-9 * max(1.0, abs(target_pos))
            gt_pos = r_pos_b > target_pos + tol_pos
            lt_pos = r_pos_b < target_pos - tol_pos
            pos_exc[j] += int(np.count_nonzero(gt_pos))
            tie_pos_rows = np.flatnonzero(~(gt_pos | lt_pos))
            if tie_pos_rows.size:
                s_j = s_vec[j]
                s_sq_j = s_sq_vec[j]
                ss_j = ss_vec[j]
                for r in tie_pos_rows:
                    row_idx = idx[r].tolist()
                    if any(
                        _exact_signed_ge(
                            sum((c_mat[col_j][ii] for ii in row_idx), Fraction(0)),
                            ss_vec[col_j],
                            s_j,
                            s_sq_j,
                            ss_j,
                        )
                        for col_j in range(k)
                    ):
                        pos_exc[j] += 1

    rank = math.ceil((1.0 - alpha) * n_boot) - 1
    approx_crit = float(np.partition(z_abs_float, rank)[rank])
    tol_crit = 1e-9 * max(1.0, approx_crit)
    crit_lo = approx_crit - tol_crit
    crit_hi = approx_crit + tol_crit
    n_below = int(np.count_nonzero(z_abs_float < crit_lo))
    band_fracs: list[Fraction] = []
    for start, idx in zip(chunk_starts, all_idx_chunks):
        stop = min(start + draws_per_chunk, n_boot)
        seg = z_abs_float[start:stop]
        cand_rows = np.flatnonzero(~((seg < crit_lo) | (seg > crit_hi)))
        for r in cand_rows:
            row_idx = idx[r].tolist()
            best_ratio_sq: Fraction | None = None
            for col_j in range(k):
                cv = sum((c_mat[col_j][ii] for ii in row_idx), Fraction(0))
                ratio_sq = (cv * cv) / ss_vec[col_j]
                if best_ratio_sq is None or ratio_sq > best_ratio_sq:
                    best_ratio_sq = ratio_sq
            assert best_ratio_sq is not None
            band_fracs.append(best_ratio_sq)

    band_fracs.sort()
    pos_in_band = rank - n_below
    if not (0 <= pos_in_band < len(band_fracs)):
        raise RuntimeError(
            f"Exact bootstrap critical band missed rank {rank} (n_below={n_below}, band={len(band_fracs)})"
        )
    crit_ratio_sq = band_fracs[pos_in_band]
    crit = math.sqrt(float(crit_ratio_sq * Fraction(n - 1, n)))

    cis: list[list[float]] = []
    for j in range(k):
        est = float(mu_vec[j])
        err = math.sqrt(float(ss_vec[j]) / (n * (n - 1)))
        half = crit * err
        # Rationalized exact-numerator form eliminates catastrophic cancellation near 0
        diff_sq = (s_sq_vec[j] - crit_ratio_sq * ss_vec[j]) / (n * n)
        if s_vec[j] >= 0:
            hi = est + half
            lo = 0.0 if diff_sq == 0 else float(diff_sq) / (est + half)
        else:
            lo = est - half
            hi = 0.0 if diff_sq == 0 else -float(diff_sq) / (half - est)
        cis.append([float(lo), float(hi)])

    p_two = [(c + 1) / (n_boot + 1) for c in abs_exc]
    p_pos = [(c + 1) / (n_boot + 1) for c in pos_exc]
    return crit, cis, p_two, p_pos


def _fixed_se_max_z_bootstrap(
    diff_matrix: np.ndarray,
    labels: list[str],
    *,
    exact_diffs: list[list[Fraction]] | None = None,
    n_boot: int = 50_000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Centered fixed-observed-SE max-|Z| simultaneous bootstrap over whole instances."""
    n, k = diff_matrix.shape
    if exact_diffs is not None:
        means = np.asarray([float(sum((row[j] for row in exact_diffs), Fraction(0)) / n) for j in range(k)])
        centered_full = np.empty((n, k), dtype=np.float64)
        for j in range(k):
            mu_f = sum((row[j] for row in exact_diffs), Fraction(0)) / n
            for i in range(n):
                centered_full[i, j] = float(exact_diffs[i][j] - mu_f)
    else:
        means = np.asarray([math.fsum(diff_matrix[:, j].tolist()) / n for j in range(k)])
        centered_full = diff_matrix - means

    ses = (
        np.sqrt((centered_full * centered_full).sum(axis=0) / (n - 1)) / math.sqrt(n)
        if n > 1
        else np.zeros(k)
    )
    spans = np.ptp(diff_matrix, axis=0) if n > 0 else np.zeros(k)
    scales = np.maximum(1.0, np.max(np.abs(diff_matrix), axis=0)) if n > 0 else np.ones(k)
    valid = np.isfinite(ses) & (ses > 0.0) & (spans > 1e-12 * scales)

    results: dict[str, dict[str, Any]] = {}
    for j, label in enumerate(labels):
        if exact_diffs is not None:
            sign_vec = np.asarray(
                [1.0 if row[j] > 0 else (-1.0 if row[j] < 0 else 0.0) for row in exact_diffs],
                dtype=np.float64,
            )
            sign = _sign_test(sign_vec)
        else:
            sign = _sign_test(diff_matrix[:, j])
        results[label] = {
            "mean_diff": float(means[j]),
            "se": float(ses[j]),
            "inferential_valid": bool(valid[j]),
            "ci_95": None,
            "p_max_z_two_sided": None,
            "p_max_z_one_sided_pos": None,
            "p_sign_two_sided": sign["two_sided"],
            "p_sign_one_sided_pos": sign["one_sided"],
        }
    if not valid.any():
        return {
            "n_instances": n,
            "n_boot": n_boot,
            "seed": seed,
            "exact_tie_resolution": False,
            "critical_value": None,
            "contrasts": results,
        }

    valid_idx = np.flatnonzero(valid)
    exact_cols = (
        [[row[j] for row in exact_diffs] for j in valid_idx]
        if exact_diffs is not None
        else [[Fraction(float(diff_matrix[i, j])) for i in range(n)] for j in valid_idx]
    )
    crit, cis, p_two, p_pos = _exact_fraction_bootstrap_stats(exact_cols, n_boot=n_boot, alpha=alpha, seed=seed)
    for pos, j in enumerate(valid_idx):
        label = labels[j]
        results[label]["ci_95"] = cis[pos]
        results[label]["p_max_z_two_sided"] = p_two[pos]
        results[label]["p_max_z_one_sided_pos"] = p_pos[pos]
    return {
        "n_instances": n,
        "n_boot": n_boot,
        "seed": seed,
        "exact_tie_resolution": True,
        "critical_value": crit,
        "contrasts": results,
    }


def _instance_matrix_exact(
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    arms: tuple[str, ...],
    metric_fn,
) -> tuple[list[str], list[tuple[str, int]], np.ndarray, list[list[Fraction]]]:
    """Return sorted instance_ids, common (id, seed) pairs, float matrix, and exact Fraction matrix."""
    common_keys = sorted(set.intersection(*(set(by_arm[a]) for a in arms)))
    by_inst: dict[str, list[int]] = defaultdict(list)
    for iid, s in common_keys:
        by_inst[iid].append(s)
    inst_ids = sorted(by_inst)
    exact_mat: list[list[Fraction]] = []
    mat = np.empty((len(inst_ids), len(arms)), dtype=np.float64)
    for i, iid in enumerate(inst_ids):
        seeds = sorted(by_inst[iid])
        row_f: list[Fraction] = []
        for j, arm in enumerate(arms):
            vals = [Fraction(float(metric_fn(by_arm[arm][(iid, s)]))) for s in seeds]
            mu = sum(vals, Fraction(0)) / len(vals)
            row_f.append(mu)
            mat[i, j] = float(mu)
        exact_mat.append(row_f)
    return inst_ids, common_keys, mat, exact_mat


def _build_contrasts_exact(
    arms: tuple[str, ...],
    exact_cube: list[list[Fraction]],
    extra_exact: dict[str, list[Fraction]] | None = None,
) -> tuple[list[str], np.ndarray, list[list[Fraction]]]:
    """Exact Fraction-backed 2x2x2 factorial and baseline contrasts."""
    idx = {a: i for i, a in enumerate(arms)}
    q = Fraction(1, 4)
    labels: list[str] = [
        "R_given_B0C0 (A2 - A0)",
        "C_given_B0R0 (A0_cuts - A0)",
        "C_given_B0R1 (A2_cuts - A2)",
        "C_given_B1R1 (M_full - M_nr)",
        "B_given_R1C0 (M_nr - A2)",
        "B_given_R1C1 (M_full - A2_cuts)",
        "R_main",
        "B_main",
        "C_main",
        "I_RC",
        "I_BR",
        "I_BC",
        "I_BRC",
    ]
    has_b2 = bool(extra_exact and "B2_flat_joint" in extra_exact)
    has_d = bool(extra_exact and "D_static" in extra_exact and "D_static_routed" in extra_exact)
    if has_b2:
        labels.append("Scheduler (A0 - B2)")
    if has_d:
        labels.extend([
            "D_routed - D_static",
            "A2 - D_routed",
            "A2_cuts - D_routed",
            "M_full - D_routed",
            "M_full - D_static",
        ])

    exact_diffs: list[list[Fraction]] = []
    for i, row in enumerate(exact_cube):
        a0 = row[idx["A0_scheduler_only"]]
        a1 = row[idx["A1_bound_only"]]
        a0c = row[idx["A0_cuts_only"]]
        a1c = row[idx["A1_bound_cuts"]]
        a2 = row[idx["A2_cert_routing"]]
        a2c = row[idx["A2_routing_cuts"]]
        mnr = row[idx["M_no_res_fb"]]
        m = row[idx["M_full"]]
        vals: list[Fraction] = [
            a2 - a0,
            a0c - a0,
            a2c - a2,
            m - mnr,
            mnr - a2,
            m - a2c,
            q * ((a2 - a0) + (a2c - a0c) + (mnr - a1) + (m - a1c)),
            q * ((a1 - a0) + (a1c - a0c) + (mnr - a2) + (m - a2c)),
            q * ((a0c - a0) + (a1c - a1) + (a2c - a2) + (m - mnr)),
            a2c - a2 - a0c + a0,
            mnr - a1 - a2 + a0,
            a1c - a1 - a0c + a0,
            (m - mnr - a2c + a2) - (a1c - a1 - a0c + a0),
        ]
        if has_b2:
            assert extra_exact is not None
            vals.append(a0 - extra_exact["B2_flat_joint"][i])
        if has_d:
            assert extra_exact is not None
            ds = extra_exact["D_static"][i]
            dr = extra_exact["D_static_routed"][i]
            vals.extend([dr - ds, a2 - dr, a2c - dr, m - dr, m - ds])
        exact_diffs.append(vals)

    diff_arr = np.asarray([[float(v) for v in row] for row in exact_diffs], dtype=np.float64)
    return labels, diff_arr, exact_diffs


def _soundness_audit(
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> dict[str, Any]:
    total_runs = 0
    n_false_cut_flags = 0
    total_cuts = 0
    total_support_cuts = 0
    oracle_audited_cuts = 0
    unaudited_cuts = 0
    oracle_audited_support_cuts = 0
    unaudited_support_cuts = 0
    max_overrun_cpu_sec = 0.0
    for arm_map in by_arm.values():
        for rec in arm_map.values():
            total_runs += 1
            ledger = rec["ledger"]
            n_false_cut_flags += int(ledger["n_false_cut_flags"])
            total_cuts += int(ledger["n_cuts"])
            total_support_cuts += int(ledger["n_support_cuts"])
            oracle_audited_cuts += int(rec["oracle_audited_cuts"])
            unaudited_cuts += int(rec["unaudited_cuts"])
            sup_aud = rec["n_oracle_audited_support_cuts"] if "n_oracle_audited_support_cuts" in rec else rec["oracle_audited_support_cuts"]
            sup_un = rec["n_unaudited_support_cuts"] if "n_unaudited_support_cuts" in rec else rec["unaudited_support_cuts"]
            oracle_audited_support_cuts += int(sup_aud)
            unaudited_support_cuts += int(sup_un)
            over = float(ledger["overrun_cpu_sec"])
            if over > max_overrun_cpu_sec:
                max_overrun_cpu_sec = over
    return {
        "total_runs": total_runs,
        "n_false_cut_flags": n_false_cut_flags,
        "total_cuts": total_cuts,
        "total_support_cuts": total_support_cuts,
        "oracle_audited_cuts": oracle_audited_cuts,
        "unaudited_cuts": unaudited_cuts,
        "oracle_audited_support_cuts": oracle_audited_support_cuts,
        "unaudited_support_cuts": unaudited_support_cuts,
        "max_overrun_cpu_sec": max_overrun_cpu_sec,
    }


def _aggregate_soundness(audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sum_keys = (
        "total_runs",
        "n_false_cut_flags",
        "total_cuts",
        "total_support_cuts",
        "oracle_audited_cuts",
        "unaudited_cuts",
        "oracle_audited_support_cuts",
        "unaudited_support_cuts",
    )
    out = {k: sum(int(a[k]) for a in audits.values()) for k in sum_keys}
    out["max_overrun_cpu_sec"] = max((float(a["max_overrun_cpu_sec"]) for a in audits.values()), default=0.0)
    return out


def _cross_seed_corr_bootstrap(
    blocks: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Pearson r with whole-instance bootstrap 95% CI.

    blocks has shape (n_inst, 2, 2): axis 1 is directed pair (0->1, 1->0),
    axis 2 is (W_A2(s_exp), outcome(s_out)).
    """
    n_inst = blocks.shape[0]
    flat = blocks.reshape(n_inst * 2, 2)
    wx, oy = flat[:, 0], flat[:, 1]
    sx, sy = float(np.std(wx)), float(np.std(oy))
    if n_inst < 3 or sx <= 0.0 or sy <= 0.0:
        return {"r": None, "ci_95": None, "n_valid_draws": 0}
    obs_r = float(np.corrcoef(wx, oy)[0, 1])

    rng = np.random.default_rng(seed)
    draws = np.full(n_boot, np.nan, dtype=np.float64)
    w_blk = blocks[:, :, 0]
    y_blk = blocks[:, :, 1]
    for start in range(0, n_boot, 1024):
        stop = min(start + 1024, n_boot)
        idx = rng.integers(n_inst, size=(stop - start, n_inst))
        wb = w_blk[idx].reshape(stop - start, n_inst * 2)
        yb = y_blk[idx].reshape(stop - start, n_inst * 2)
        wc = wb - wb.mean(axis=1, keepdims=True)
        yc = yb - yb.mean(axis=1, keepdims=True)
        num = (wc * yc).sum(axis=1)
        den = np.sqrt((wc * wc).sum(axis=1) * (yc * yc).sum(axis=1))
        ok = den > 0.0
        vals = np.full(stop - start, np.nan, dtype=np.float64)
        vals[ok] = num[ok] / den[ok]
        draws[start:stop] = vals

    valid = draws[np.isfinite(draws)]
    if valid.size < 100:
        return {"r": obs_r, "ci_95": None, "n_valid_draws": int(valid.size)}
    lo, hi = np.quantile(valid, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"r": obs_r, "ci_95": [float(lo), float(hi)], "n_valid_draws": int(valid.size)}


def _cross_seed_exposure_arena(
    arena_key: str,
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any] | None:
    """Instance-level cross-seed W_A2(s_exp) -> Δ(A2_cuts - A2)(s_out)."""
    a2_map, a2c_map = by_arm["A2_cert_routing"], by_arm["A2_routing_cuts"]
    insts = sorted({iid for iid, _ in (set(a2_map) & set(a2c_map))})
    blocks_feas = []
    blocks_cff = []
    for iid in insts:
        if not all((iid, s) in a2_map and (iid, s) in a2c_map for s in (0, 1)):
            continue
        pair_f = []
        pair_c = []
        ok = True
        for s_exp, s_out in ((0, 1), (1, 0)):
            r_exp = a2_map[(iid, s_exp)]
            av = r_exp.get("pre_dispatch_avoidable")
            if not (av and r_exp.get("support_accounting_mode") == "complete"):
                ok = False
                break
            w = float(av["avoidable_cpu_before_ff"]) / float(r_exp["cpu_deadline_sec"])
            dfeas = float(bool(a2c_map[(iid, s_out)]["feasible"])) - float(
                bool(a2_map[(iid, s_out)]["feasible"])
            )
            dcff = _capped_ff(arena_key, a2c_map[(iid, s_out)]) - _capped_ff(
                arena_key, a2_map[(iid, s_out)]
            )
            pair_f.append((w, dfeas))
            pair_c.append((w, dcff))
        if ok:
            blocks_feas.append(pair_f)
            blocks_cff.append(pair_c)
    if len(blocks_feas) < 3:
        return None
    arr_f = np.asarray(blocks_feas, dtype=np.float64)
    arr_c = np.asarray(blocks_cff, dtype=np.float64)
    res_f = _cross_seed_corr_bootstrap(arr_f, n_boot=n_boot, seed=seed)
    res_c = _cross_seed_corr_bootstrap(arr_c, n_boot=n_boot, seed=seed + 1)
    return {
        "n_instances": int(arr_f.shape[0]),
        "n_directed_pairs": int(arr_f.shape[0] * 2),
        "mean_W_A2": float(arr_f[:, :, 0].mean()),
        "corr_W_vs_delta_feas": res_f["r"],
        "corr_W_vs_delta_feas_ci_95": res_f["ci_95"],
        "corr_W_vs_delta_feas_valid_draws": res_f["n_valid_draws"],
        "corr_W_vs_delta_capped_ff": res_c["r"],
        "corr_W_vs_delta_capped_ff_ci_95": res_c["ci_95"],
        "corr_W_vs_delta_capped_ff_valid_draws": res_c["n_valid_draws"],
    }


def _pooled_cross_seed_ols(
    loaded: dict[str, dict[str, dict[tuple[str, int], dict[str, Any]]]],
    *,
    n_boot: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any] | None:
    """Pooled grid OLS of Δfeas and Δcapped_FF on W_A2(s_exp) controlling for arena FE and A0 capped FF(s_exp).

    Note: adjusts for arena fixed effects and A0 baseline difficulty (not instance-level
    static exclusion mask density). Resamples paired case30 instances (3_30_1 + 3_30_2)
    jointly as a single physical-instance cluster to preserve shared draws and search streams.
    """
    present = [a for a in GRID_ARENAS if a in loaded]
    if not present:
        return None
    for a in present:
        if not all(arm in loaded[a] for arm in ("A2_cert_routing", "A2_routing_cuts", "A0_scheduler_only")):
            return None

    ref_arena = present[0]
    dummy_arenas = present[1:]
    feature_names = ["intercept", "W_A2_exp"] + [f"I_{a}" for a in dummy_arenas] + ["A0_capped_ff_exp"]
    p = len(feature_names)

    # Collect per-(arena, instance_id) blocks
    per_arena_inst_x: dict[str, dict[str, np.ndarray]] = {}
    per_arena_inst_y: dict[str, dict[str, np.ndarray]] = {}
    for akey in present:
        by_arm = loaded[akey]
        a2_map = by_arm["A2_cert_routing"]
        a2c_map = by_arm["A2_routing_cuts"]
        a0_map = by_arm["A0_scheduler_only"]
        insts = sorted({iid for iid, _ in (set(a2_map) & set(a2c_map) & set(a0_map))})
        xm: dict[str, np.ndarray] = {}
        ym: dict[str, np.ndarray] = {}
        for iid in insts:
            if not all((iid, s) in a2_map and (iid, s) in a2c_map and (iid, s) in a0_map for s in (0, 1)):
                continue
            xi, yi = [], []
            ok = True
            for s_exp, s_out in ((0, 1), (1, 0)):
                r_exp = a2_map[(iid, s_exp)]
                av = r_exp.get("pre_dispatch_avoidable")
                if not (av and r_exp.get("support_accounting_mode") == "complete"):
                    ok = False
                    break
                w = float(av["avoidable_cpu_before_ff"]) / float(r_exp["cpu_deadline_sec"])
                a0_cff = _capped_ff(akey, a0_map[(iid, s_exp)])
                row = [1.0, w] + [1.0 if akey == da else 0.0 for da in dummy_arenas] + [a0_cff]
                dfeas = float(bool(a2c_map[(iid, s_out)]["feasible"])) - float(
                    bool(a2_map[(iid, s_out)]["feasible"])
                )
                dcff = _capped_ff(akey, a2c_map[(iid, s_out)]) - _capped_ff(
                    akey, a2_map[(iid, s_out)]
                )
                xi.append(row)
                yi.append((dfeas, dcff))
            if ok:
                xm[iid] = np.asarray(xi, dtype=np.float64)
                ym[iid] = np.asarray(yi, dtype=np.float64)
        if not xm:
            return None
        per_arena_inst_x[akey] = xm
        per_arena_inst_y[akey] = ym

    # Build independent physical-instance cluster groups:
    # - 3_14s forms one independent stratum
    # - 3_30_1 and 3_30_2 share physical draws & search streams -> paired cluster stratum by instance_id
    strata_xx: list[np.ndarray] = []
    strata_xy: list[np.ndarray] = []
    strata_info: dict[str, int] = {}
    all_x_rows: list[np.ndarray] = []
    all_y_rows: list[np.ndarray] = []

    if "3_14s" in present:
        ids_14 = sorted(per_arena_inst_x["3_14s"])
        bx = np.stack([per_arena_inst_x["3_14s"][i] for i in ids_14], axis=0)
        by = np.stack([per_arena_inst_y["3_14s"][i] for i in ids_14], axis=0)
        strata_xx.append(np.einsum("ikp,ikq->ipq", bx, bx))
        strata_xy.append(np.einsum("ikp,iko->ipo", bx, by))
        strata_info["3_14s"] = len(ids_14)
        all_x_rows.append(bx.reshape(-1, p))
        all_y_rows.append(by.reshape(-1, 2))

    if "3_30_1" in present and "3_30_2" in present:
        ids_30_1 = set(per_arena_inst_x["3_30_1"])
        ids_30_2 = set(per_arena_inst_x["3_30_2"])
        if ids_30_1 != ids_30_2:
            raise ValueError(
                f"Paired case30 ID mismatch in pooled OLS: only_30_1={sorted(ids_30_1 - ids_30_2)}, "
                f"only_30_2={sorted(ids_30_2 - ids_30_1)}"
            )
        ids_30 = sorted(ids_30_1)
        bx1 = np.stack([per_arena_inst_x["3_30_1"][i] for i in ids_30], axis=0)
        by1 = np.stack([per_arena_inst_y["3_30_1"][i] for i in ids_30], axis=0)
        bx2 = np.stack([per_arena_inst_x["3_30_2"][i] for i in ids_30], axis=0)
        by2 = np.stack([per_arena_inst_y["3_30_2"][i] for i in ids_30], axis=0)
        # Sum sufficient statistics inside each paired physical-instance cluster
        strata_xx.append(np.einsum("ikp,ikq->ipq", bx1, bx1) + np.einsum("ikp,ikq->ipq", bx2, bx2))
        strata_xy.append(np.einsum("ikp,iko->ipo", bx1, by1) + np.einsum("ikp,iko->ipo", bx2, by2))
        strata_info["paired_case30"] = len(ids_30)
        all_x_rows.extend([bx1.reshape(-1, p), bx2.reshape(-1, p)])
        all_y_rows.extend([by1.reshape(-1, 2), by2.reshape(-1, 2)])
    else:
        for akey in ("3_30_1", "3_30_2"):
            if akey in present:
                ids = sorted(per_arena_inst_x[akey])
                bx = np.stack([per_arena_inst_x[akey][i] for i in ids], axis=0)
                by = np.stack([per_arena_inst_y[akey][i] for i in ids], axis=0)
                strata_xx.append(np.einsum("ikp,ikq->ipq", bx, bx))
                strata_xy.append(np.einsum("ikp,iko->ipo", bx, by))
                strata_info[akey] = len(ids)
                all_x_rows.append(bx.reshape(-1, p))
                all_y_rows.append(by.reshape(-1, 2))

    X_all = np.concatenate(all_x_rows, axis=0)
    Y_all = np.concatenate(all_y_rows, axis=0)
    rank = int(np.linalg.matrix_rank(X_all))
    beta_obs, _, _, _ = np.linalg.lstsq(X_all, Y_all, rcond=None)

    rng = np.random.default_rng(seed + 100)
    boot_betas = np.full((n_boot, p, 2), np.nan, dtype=np.float64)
    for start in range(0, n_boot, 1024):
        stop = min(start + 1024, n_boot)
        bsz = stop - start
        xx_sum = np.zeros((bsz, p, p), dtype=np.float64)
        xy_sum = np.zeros((bsz, p, 2), dtype=np.float64)
        for xx_s, xy_s in zip(strata_xx, strata_xy):
            n_s = xx_s.shape[0]
            idx = rng.integers(n_s, size=(bsz, n_s))
            xx_sum += xx_s[idx].sum(axis=1)
            xy_sum += xy_s[idx].sum(axis=1)
        dets = np.linalg.slogdet(xx_sum)[0]
        conds = np.linalg.cond(xx_sum)
        ok = (dets != 0) & np.isfinite(conds) & (conds < 1e12)
        if ok.any():
            boot_betas[start:stop][ok] = np.linalg.solve(xx_sum[ok], xy_sum[ok])

    def _pack(col_idx: int) -> dict[str, Any]:
        out_c: dict[str, Any] = {}
        valid_mask = np.all(np.isfinite(boot_betas[:, :, col_idx]), axis=1)
        n_valid = int(np.count_nonzero(valid_mask))
        for j, name in enumerate(feature_names):
            ci = None
            if n_valid >= 100:
                lo, hi = np.quantile(boot_betas[valid_mask, j, col_idx], [alpha / 2.0, 1.0 - alpha / 2.0])
                ci = [float(lo), float(hi)]
            out_c[name] = {
                "coef": float(beta_obs[j, col_idx]),
                "ci_95": ci,
                "n_valid_draws": n_valid,
            }
        return out_c

    return {
        "reference_arena": ref_arena,
        "adjustment_note": "arena FE + A0 capped FF(s_exp) baseline adjustment (not instance-level static mask density)",
        "cluster_strata_counts": strata_info,
        "arena_instance_counts": {k: len(per_arena_inst_x[k]) for k in present},
        "n_independent_clusters": sum(strata_info.values()),
        "n_directed_pairs": int(X_all.shape[0]),
        "design_rank": rank,
        "n_features": p,
        "features": feature_names,
        "n_boot": n_boot,
        "seed": seed + 100,
        "delta_feas": _pack(0),
        "delta_capped_ff": _pack(1),
    }


def _jointly_feasible_costs(
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    jf: dict[str, Any] = {}
    for a, b in pairs:
        if a not in by_arm or b not in by_arm:
            continue
        common = sorted(set(by_arm[a]) & set(by_arm[b]))
        vals = [
            float(by_arm[a][k]["returned_value"]) - float(by_arm[b][k]["returned_value"])
            for k in common
            if by_arm[a][k]["feasible"] and by_arm[b][k]["feasible"]
        ]
        jf[f"{a} - {b}"] = {
            "n_joint_pairs": len(vals),
            "n_total_pairs": len(common),
            "mean_diff": (math.fsum(vals) / len(vals)) if vals else None,
        }
    return jf


def _analyze_arena(
    arena_key: str,
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"arena": arena_key, "soundness_audit": _soundness_audit(by_arm)}
    all_arms = tuple(a for a in (*CUBE_ARMS, "B2_flat_joint", "D_static", "D_static_routed") if a in by_arm)
    out["n_arms"] = len(all_arms)
    if all(a in by_arm for a in CUBE_ARMS):
        inferred_metrics: list[tuple[str, Any]] = [
            ("feas_rate", lambda r: float(bool(r["feasible"]))),
            ("norm_u", lambda r: _norm_u(arena_key, r)),
            ("capped_ff_cpu", lambda r: _capped_ff(arena_key, r)),
        ]
        if arena_key in ("3_30_1", "3_30_2"):
            inferred_metrics.append(("attained_60s", lambda r: _attained_at(60.0, r)))
        for mname, fn in inferred_metrics:
            inst_ids, common_keys, mat, exact_mat = _instance_matrix_exact(by_arm, all_arms, fn)
            del inst_ids
            exact_cube = [row[:8] for row in exact_mat]
            extra_exact = {a: [row[i] for row in exact_mat] for i, a in enumerate(all_arms) if i >= 8}
            labels, diff, exact_diffs = _build_contrasts_exact(CUBE_ARMS, exact_cube, extra_exact)
            out[mname] = {
                "n_instances": len(exact_mat),
                "n_pairs": len(common_keys),
                "arm_means": {a: float(mat[:, i].mean()) for i, a in enumerate(all_arms)},
                "bootstrap": _fixed_se_max_z_bootstrap(
                    diff, labels, exact_diffs=exact_diffs, n_boot=n_boot, seed=seed
                ),
            }
        # Descriptive-only raw_value (NO bootstrap / sign-test inference)
        inst_ids_r, common_keys_r, mat_r, _ = _instance_matrix_exact(
            by_arm, all_arms, lambda r: float(r["returned_value"])
        )
        out["raw_value"] = {
            "status": "descriptive_only",
            "units": "MHz" if arena_key == "2" else "USD/h (negated, penalized floor -50000)",
            "n_instances": len(inst_ids_r),
            "n_pairs": len(common_keys_r),
            "arm_means": {a: float(mat_r[:, i].mean()) for i, a in enumerate(all_arms)},
        }
        if arena_key != "2":
            out["jointly_feasible_cost"] = _jointly_feasible_costs(
                by_arm,
                [
                    ("A2_routing_cuts", "A2_cert_routing"),
                    ("M_full", "A2_cert_routing"),
                    ("M_full", "A2_routing_cuts"),
                    ("M_full", "M_no_res_fb"),
                    ("D_static_routed", "D_static"),
                    ("A2_cert_routing", "D_static_routed"),
                    ("M_full", "D_static_routed"),
                ],
            )
        xs = _cross_seed_exposure_arena(arena_key, by_arm, n_boot=n_boot, seed=seed + 10)
        if xs is not None:
            out["cross_seed_exposure"] = xs
    else:
        # Sensitivity subset (e.g., 3_30_2_cov)
        for mname, fn in [
            ("feas_rate", lambda r: float(bool(r["feasible"]))),
            ("norm_u", lambda r: _norm_u(arena_key, r)),
            ("capped_ff_cpu", lambda r: _capped_ff(arena_key, r)),
            ("attained_60s", lambda r: _attained_at(60.0, r)),
        ]:
            _, common_keys, mat, exact_mat = _instance_matrix_exact(by_arm, all_arms, fn)
            idx = {a: i for i, a in enumerate(all_arms)}
            labels: list[str] = []
            pair_specs: list[tuple[int, int]] = []
            if "A2_routing_cuts" in idx and "A2_cert_routing" in idx:
                labels.append("A2_cuts - A2")
                pair_specs.append((idx["A2_routing_cuts"], idx["A2_cert_routing"]))
            if "A2_cert_routing" in idx and "D_static_routed" in idx:
                labels.append("A2 - D_routed")
                pair_specs.append((idx["A2_cert_routing"], idx["D_static_routed"]))
            if "A2_routing_cuts" in idx and "D_static_routed" in idx:
                labels.append("A2_cuts - D_routed")
                pair_specs.append((idx["A2_routing_cuts"], idx["D_static_routed"]))
            exact_diffs = [[row[a_i] - row[b_i] for a_i, b_i in pair_specs] for row in exact_mat]
            diff = np.asarray([[float(v) for v in row] for row in exact_diffs], dtype=np.float64)
            out[mname] = {
                "n_instances": len(exact_mat),
                "n_pairs": len(common_keys),
                "arm_means": {a: float(mat[:, i].mean()) for i, a in enumerate(all_arms)},
                "bootstrap": _fixed_se_max_z_bootstrap(
                    diff, labels, exact_diffs=exact_diffs, n_boot=n_boot, seed=seed
                ),
            }
        # Descriptive-only raw_value (NO bootstrap / sign-test inference)
        inst_ids_r, common_keys_r, mat_r, _ = _instance_matrix_exact(
            by_arm, all_arms, lambda r: float(r["returned_value"])
        )
        out["raw_value"] = {
            "status": "descriptive_only",
            "units": "USD/h (negated, penalized floor -50000)",
            "n_instances": len(inst_ids_r),
            "n_pairs": len(common_keys_r),
            "arm_means": {a: float(mat_r[:, i].mean()) for i, a in enumerate(all_arms)},
        }
        out["jointly_feasible_cost"] = _jointly_feasible_costs(
            by_arm,
            [
                ("A2_routing_cuts", "A2_cert_routing"),
                ("A2_cert_routing", "D_static_routed"),
                ("A2_routing_cuts", "D_static_routed"),
            ],
        )
    return out


def _paired_regime_did(
    by_a: dict[str, dict[tuple[str, int], dict[str, Any]]],
    by_b: dict[str, dict[tuple[str, int], dict[str, Any]]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname, fn in [
        ("feas_rate", lambda r: float(bool(r["feasible"]))),
        ("norm_u", lambda r: _norm_u("3_30_2", r)),
        ("capped_ff_cpu", lambda r: _capped_ff("3_30_2", r)),
        ("attained_60s", lambda r: _attained_at(60.0, r)),
    ]:
        common = sorted(
            set.intersection(*(set(by_a[a]) & set(by_b[a]) for a in CUBE_ARMS))
        )
        by_inst: dict[str, list[int]] = defaultdict(list)
        for iid, s in common:
            by_inst[iid].append(s)
        insts = sorted(by_inst)
        exact_diffs: list[list[Fraction]] = []
        for iid in insts:
            seeds = sorted(by_inst[iid])

            def d(arm_map, arm) -> Fraction:
                vals = [Fraction(float(fn(arm_map[arm][(iid, s)]))) for s in seeds]
                return sum(vals, Fraction(0)) / len(vals)

            irc_a = (d(by_a, "A2_routing_cuts") - d(by_a, "A2_cert_routing")) - (
                d(by_a, "A0_cuts_only") - d(by_a, "A0_scheduler_only")
            )
            irc_b = (d(by_b, "A2_routing_cuts") - d(by_b, "A2_cert_routing")) - (
                d(by_b, "A0_cuts_only") - d(by_b, "A0_scheduler_only")
            )
            c_r1_a = d(by_a, "A2_routing_cuts") - d(by_a, "A2_cert_routing")
            c_r1_b = d(by_b, "A2_routing_cuts") - d(by_b, "A2_cert_routing")
            r_a = d(by_a, "A2_cert_routing") - d(by_a, "A0_scheduler_only")
            r_b = d(by_b, "A2_cert_routing") - d(by_b, "A0_scheduler_only")
            exact_diffs.append([irc_b - irc_a, c_r1_b - c_r1_a, r_b - r_a])
        labels = ["delta_I_RC", "delta_C_given_R1", "delta_R_given_B0C0"]
        diff_arr = np.asarray([[float(v) for v in row] for row in exact_diffs], dtype=np.float64)
        out[mname] = _fixed_se_max_z_bootstrap(
            diff_arr, labels, exact_diffs=exact_diffs, n_boot=n_boot, seed=seed
        )
    return out


def _fmt_ci(entry: dict[str, Any]) -> str:
    if not entry["inferential_valid"]:
        return "n/a (degenerate)"
    lo, hi = entry["ci_95"]
    return f"[{lo:+.4g}, {hi:+.4g}]"


def _fmt_p(val: float | None) -> str:
    return "—" if val is None else f"{val:.4g}"


def _fmt_opt_ci(ci: list[float] | None) -> str:
    if ci is None:
        return "n/a"
    return f"[{ci[0]:+.4g}, {ci[1]:+.4g}]"


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# Phase-1 Confirmatory Analysis — Fixed-Observed-SE max-|Z| Bootstrap",
        "",
        f"Split: `{report['expected_split']}` (`n={report['expected_n_instances']}`/arena) · Draws: `{report['n_boot']:,}` · Seed: `{report['seed']}` · Root: `{report['base_dir']}`",
        "",
    ]
    st = report["soundness_audit_total"]
    gate_str = "PASS (`0` false-cut flags)" if st["n_false_cut_flags"] == 0 else f"**FAIL (`{st['n_false_cut_flags']}` false-cut flags!)**"
    lines.extend([
        "## Soundness & Audit Coverage",
        "",
        f"Hard soundness gate: {gate_str} *(all reported cuts remain unaudited by exhaustive finite oracle unless nonzero below)*",
        "",
        "| Arena | Runs | False-Cut Flags | Cuts | Support Cuts | Oracle-Audited Cuts | Unaudited Cuts | Oracle-Audited Supp. Cuts | Unaudited Supp. Cuts | Max Overrun (s) |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for akey, adata in report["arenas"].items():
        sa = adata["soundness_audit"]
        lines.append(
            f"| `{akey}` | {sa['total_runs']} | {sa['n_false_cut_flags']} | {sa['total_cuts']} | "
            f"{sa['total_support_cuts']} | {sa['oracle_audited_cuts']} | {sa['unaudited_cuts']} | "
            f"{sa['oracle_audited_support_cuts']} | {sa['unaudited_support_cuts']} | {sa['max_overrun_cpu_sec']:.4g} |"
        )
    lines.append(
        f"| **Total** | **{st['total_runs']}** | **{st['n_false_cut_flags']}** | **{st['total_cuts']}** | "
        f"**{st['total_support_cuts']}** | **{st['oracle_audited_cuts']}** | **{st['unaudited_cuts']}** | "
        f"**{st['oracle_audited_support_cuts']}** | **{st['unaudited_support_cuts']}** | **{st['max_overrun_cpu_sec']:.4g}** |"
    )
    lines.append("")
    for akey, adata in report["arenas"].items():
        primary = "norm_u" if akey == "2" else "feas_rate"
        lines.extend([f"## Arena `{akey}` (Primary: `{primary}`)", ""])
        arms = list(adata["feas_rate"]["arm_means"])
        raw_label = "raw_value (MHz, desc.)" if akey == "2" else "raw_value (USD/h, desc.)"
        has_60s = "attained_60s" in adata
        hdr = f"| Arm | `feas_rate` | `norm_u` | `capped_ff_cpu` | `{raw_label}` |"
        sep = "|:---|---:|---:|---:|---:|"
        if has_60s:
            hdr += " `attained_60s` |"
            sep += "---:|"
        lines.extend(["### Arm Means (instance-averaged)", "", hdr, sep])
        for arm in arms:
            row = (
                f"| `{arm}` | {adata['feas_rate']['arm_means'][arm]:.4f} | "
                f"{adata['norm_u']['arm_means'][arm]:.4f} | "
                f"{adata['capped_ff_cpu']['arm_means'][arm]:.3f} | "
                f"{adata['raw_value']['arm_means'][arm]:.3f} |"
            )
            if has_60s:
                row += f" {adata['attained_60s']['arm_means'][arm]:.4f} |"
            lines.append(row)
        lines.append("")
        for mname in ("feas_rate", "norm_u", "capped_ff_cpu", "attained_60s"):
            if mname not in adata:
                continue
            blk = adata[mname]
            bs = blk["bootstrap"]
            exact_tag = ", exact ties" if bs.get("exact_tie_resolution") else ""
            lines.extend([
                f"### `{mname}` (`n_instances={blk['n_instances']}`, `n_pairs={blk['n_pairs']}`, `crit={_fmt_p(bs['critical_value'])}{exact_tag}`)",
                "",
                "| Contrast | Mean Δ | SE | 95% max-\\|Z\\| CI | p (2-sided) | p (+1-sided) | Sign p (2-s) |",
                "|:---|---:|---:|:---|---:|---:|---:|",
            ])
            for lbl, e in bs["contrasts"].items():
                lines.append(
                    f"| `{lbl}` | {e['mean_diff']:+.5g} | {e['se']:.4g} | {_fmt_ci(e)} | "
                    f"{_fmt_p(e['p_max_z_two_sided'])} | {_fmt_p(e['p_max_z_one_sided_pos'])} | "
                    f"{_fmt_p(e['p_sign_two_sided'])} |"
                )
            lines.append("")
        if "jointly_feasible_cost" in adata:
            lines.extend([
                "### Conditional Jointly-Feasible Operating Cost (negated USD/h, higher is better)",
                "",
                "| Contrast | Joint / Total Pairs | Mean Δ |",
                "|:---|---:|---:|",
            ])
            for lbl, jf in adata["jointly_feasible_cost"].items():
                md_str = "—" if jf["mean_diff"] is None else f"{jf['mean_diff']:+.4f}"
                lines.append(f"| `{lbl}` | {jf['n_joint_pairs']} / {jf['n_total_pairs']} | {md_str} |")
            lines.append("")
        if "cross_seed_exposure" in adata:
            xs = adata["cross_seed_exposure"]
            lines.append(
                f"- Cross-seed `W_A2` exposure (`n_instances={xs['n_instances']}`, `n_directed_pairs={xs['n_directed_pairs']}`, "
                f"whole-instance 95% bootstrap CI): mean `{xs['mean_W_A2']:.3f}`, "
                f"corr(W, Δfeas)=`{_fmt_p(xs['corr_W_vs_delta_feas'])}` {_fmt_opt_ci(xs['corr_W_vs_delta_feas_ci_95'])}, "
                f"corr(W, Δcapped_FF)=`{_fmt_p(xs['corr_W_vs_delta_capped_ff'])}` {_fmt_opt_ci(xs['corr_W_vs_delta_capped_ff_ci_95'])}"
            )
            lines.append("")
    if "pooled_cross_seed_ols" in report:
        ols = report["pooled_cross_seed_ols"]
        strata = ", ".join(f"`{k}`={v}" for k, v in ols["cluster_strata_counts"].items())
        lines.extend([
            "## Pooled Grid Cross-Seed Exposure OLS",
            "",
            f"Reference arena: `{ols['reference_arena']}` · Independent cluster strata: {strata} (`{ols['n_independent_clusters']}` clusters, `{ols['n_directed_pairs']}` directed pairs) · Rank: `{ols['design_rank']}/{ols['n_features']}` · Paired-cluster stratified bootstrap (`{ols['n_boot']:,}` draws, seed `{ols['seed']}`)",
            "",
            f"*{ols['adjustment_note']}*",
            "",
            "| Feature | Δfeas Coef | Δfeas 95% CI | Δcapped_FF Coef | Δcapped_FF 95% CI |",
            "|:---|---:|:---|---:|:---|",
        ])
        for feat in ols["features"]:
            ef = ols["delta_feas"][feat]
            ec = ols["delta_capped_ff"][feat]
            lines.append(
                f"| `{feat}` | {ef['coef']:+.5g} | {_fmt_opt_ci(ef['ci_95'])} | "
                f"{ec['coef']:+.5g} | {_fmt_opt_ci(ec['ci_95'])} |"
            )
        lines.append("")
    if "pair_30_2_minus_30_1" in report:
        lines.extend(["## Paired Regime Difference (`3_30_2 − 3_30_1`)", ""])
        for mname, bs in report["pair_30_2_minus_30_1"].items():
            exact_tag = ", exact ties" if bs.get("exact_tie_resolution") else ""
            lines.extend([
                f"### `{mname}` (`n_instances={bs['n_instances']}`, `crit={_fmt_p(bs['critical_value'])}{exact_tag}`)",
                "",
                "| Contrast | Mean Δ | SE | 95% max-\\|Z\\| CI | p (2-sided) | p (+1-sided) | Sign p (2-s) |",
                "|:---|---:|---:|:---|---:|---:|---:|",
            ])
            for lbl, e in bs["contrasts"].items():
                lines.append(
                    f"| `{lbl}` | {e['mean_diff']:+.5g} | {e['se']:.4g} | {_fmt_ci(e)} | "
                    f"{_fmt_p(e['p_max_z_two_sided'])} | {_fmt_p(e['p_max_z_one_sided_pos'])} | "
                    f"{_fmt_p(e['p_sign_two_sided'])} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def _infer_split(base_dir: Path) -> str:
    name = base_dir.name.lower()
    if "dev" in name:
        return "phase1_dev"
    return "phase1_eval"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase-1 confirmatory fixed-SE max-|Z| analysis")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--expected-split", choices=("phase1_eval", "phase1_dev"), default=None)
    parser.add_argument("--n-boot", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    if not args.base_dir.is_dir():
        raise ValueError(f"Input base directory does not exist: {args.base_dir}")

    expected_split = args.expected_split or _infer_split(args.base_dir)
    expected_n = SPLIT_N_INSTANCES[expected_split]

    loaded = {}
    all_input_paths: list[Path] = []
    for akey in ARENA_ORDER:
        by_arm, paths = _load_arena_strict(
            args.base_dir / akey,
            akey,
            expected_split=expected_split,
            expected_n_instances=expected_n,
        )
        loaded[akey] = by_arm
        all_input_paths.extend(paths)

    # Verify paired case30 regimes share identical instance IDs and physical parameters (excluding arena)
    ref_arm_30 = "A0_scheduler_only"
    insts_30_1 = {iid: {k: v for k, v in rec["instance_parameters"].items() if k != "arena"}
                  for (iid, s), rec in loaded["3_30_1"][ref_arm_30].items() if s == 0}
    insts_30_2 = {iid: {k: v for k, v in rec["instance_parameters"].items() if k != "arena"}
                  for (iid, s), rec in loaded["3_30_2"][ref_arm_30].items() if s == 0}
    if set(insts_30_1) != set(insts_30_2):
        raise ValueError(
            f"Paired case30 instance ID mismatch: only_30_1={sorted(set(insts_30_1) - set(insts_30_2))}, "
            f"only_30_2={sorted(set(insts_30_2) - set(insts_30_1))}"
        )
    for iid in sorted(insts_30_1):
        if insts_30_1[iid] != insts_30_2[iid]:
            raise ValueError(
                f"Paired case30 physical parameter mismatch for {iid!r}: "
                f"3_30_1={insts_30_1[iid]} vs 3_30_2={insts_30_2[iid]}"
            )
    # Also verify 3_30_2_cov matches 3_30_2 instance IDs and parameters
    ref_arm_cov = "A2_cert_routing"
    insts_cov = {iid: {k: v for k, v in rec["instance_parameters"].items() if k != "arena"}
                 for (iid, s), rec in loaded["3_30_2_cov"][ref_arm_cov].items() if s == 0}
    if insts_cov != insts_30_2:
        raise ValueError("3_30_2_cov instance IDs or physical parameters disagree with 3_30_2")

    # Validate output destinations BEFORE writing anything
    _validate_output_paths(args.out_json, args.out_md, all_input_paths, args.base_dir)

    arenas_out = {
        akey: _analyze_arena(akey, loaded[akey], n_boot=args.n_boot, seed=args.seed)
        for akey in ARENA_ORDER
    }
    soundness_total = _aggregate_soundness({k: v["soundness_audit"] for k, v in arenas_out.items()})

    report: dict[str, Any] = {
        "base_dir": str(args.base_dir),
        "expected_split": expected_split,
        "expected_n_instances": expected_n,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "method": "centered_fixed_observed_se_max_abs_z_bootstrap",
        "soundness_gate_passed": soundness_total["n_false_cut_flags"] == 0,
        "soundness_audit_total": soundness_total,
        "arenas": arenas_out,
    }
    pooled_ols = _pooled_cross_seed_ols(loaded, n_boot=args.n_boot, seed=args.seed)
    if pooled_ols is not None:
        report["pooled_cross_seed_ols"] = pooled_ols
    report["pair_30_2_minus_30_1"] = _paired_regime_did(
        loaded["3_30_1"], loaded["3_30_2"], n_boot=args.n_boot, seed=args.seed
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(report), encoding="utf-8")

    if soundness_total["n_false_cut_flags"] > 0:
        print(
            f"SOUNDNESS GATE FAILED: n_false_cut_flags={soundness_total['n_false_cut_flags']}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
