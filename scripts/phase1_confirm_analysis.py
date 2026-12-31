"""Standalone Phase-1 confirmatory analysis (fixed-observed-SE max-|Z| bootstrap).

Reads existing schema-v7 run JSON records directly without modifying solver code.
Implements the preregistered endpoint hierarchy and whole-instance paired bootstrap:
    Z_b^max = max_j |mean(d*_{bj}) - mean(d_j)| / SE_obs,j
with n_boot=50_000 draws and frozen seed=20261231.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from bound_and_lift.core.stats import _sign_test
from bound_and_lift.runner import NORMALIZATION, _read_record

DEADLINES = {"2": 30.0, "3_14s": 90.0, "3_30_1": 120.0, "3_30_2": 120.0, "3_30_2_cov": 120.0}
GRID_ARENAS = ("3_14s", "3_30_1", "3_30_2")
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


def _norm_u(arena_key: str, run: dict[str, Any]) -> float:
    base = "3_30_2" if arena_key == "3_30_2_cov" else arena_key
    floor, ceiling = NORMALIZATION[base]
    if not run["feasible"]:
        return -1.0
    return max(0.0, min(1.0, (run["returned_value"] - floor) / (ceiling - floor)))


def _capped_ff(arena_key: str, run: dict[str, Any]) -> float:
    deadline = float(run["cpu_deadline_sec"])
    return float(run["first_feasible_cpu_sec"]) if run["feasible"] else deadline


def _attained_at(t_cut: float, run: dict[str, Any]) -> float:
    return float(bool(run["feasible"]) and float(run["first_feasible_cpu_sec"]) <= t_cut)


def _load_arena(in_dir: Path, arena_key: str) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for path in sorted((in_dir / "runs").glob("*.json")):
        rec = _read_record(path)
        if rec["schema_version"] != 7:
            raise ValueError(f"Expected schema_version 7 in {path}, got {rec['schema_version']}")
        key = (rec["instance_id"], int(rec["seed"]))
        by_arm[rec["arm"]][key] = rec
    return by_arm


def _fixed_se_max_z_bootstrap(
    diff_matrix: np.ndarray,
    labels: list[str],
    *,
    n_boot: int = 50_000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Centered fixed-observed-SE max-|Z| simultaneous bootstrap over whole instances."""
    n, k = diff_matrix.shape
    means = diff_matrix.mean(axis=0)
    ses = diff_matrix.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.zeros(k)
    spans = np.ptp(diff_matrix, axis=0) if n > 0 else np.zeros(k)
    scales = np.maximum(1.0, np.max(np.abs(diff_matrix), axis=0)) if n > 0 else np.ones(k)
    valid = np.isfinite(ses) & (ses > 0.0) & (spans > 1e-12 * scales)
    results: dict[str, dict[str, Any]] = {}
    for j, label in enumerate(labels):
        col = diff_matrix[:, j]
        sign = _sign_test(col)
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
        return {"n_instances": n, "n_boot": n_boot, "seed": seed, "critical_value": None, "contrasts": results}

    centered = diff_matrix[:, valid] - means[valid]
    obs_se = ses[valid]
    rng = np.random.default_rng(seed)
    z_abs = np.empty(n_boot)
    z_pos = np.empty(n_boot)
    for start in range(0, n_boot, 1024):
        stop = min(start + 1024, n_boot)
        idx = rng.integers(n, size=(stop - start, n))
        z = centered[idx].mean(axis=1) / obs_se
        z_abs[start:stop] = np.abs(z).max(axis=1)
        z_pos[start:stop] = z.max(axis=1)

    rank = math.ceil((1.0 - alpha) * n_boot) - 1
    crit = float(np.partition(z_abs, rank)[rank])
    for j in np.flatnonzero(valid):
        label = labels[j]
        est, err = float(means[j]), float(ses[j])
        obs_z = est / err
        results[label]["ci_95"] = [est - crit * err, est + crit * err]
        results[label]["p_max_z_two_sided"] = (int(np.count_nonzero(z_abs >= abs(obs_z))) + 1) / (n_boot + 1)
        results[label]["p_max_z_one_sided_pos"] = (int(np.count_nonzero(z_pos >= obs_z)) + 1) / (n_boot + 1)
    return {
        "n_instances": n,
        "n_boot": n_boot,
        "seed": seed,
        "critical_value": crit,
        "contrasts": results,
    }


def _instance_matrix(
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    arms: tuple[str, ...],
    metric_fn,
) -> tuple[list[str], list[tuple[str, int]], np.ndarray]:
    """Return sorted instance_ids, common (id, seed) pairs, and (n_inst, n_arms) matrix."""
    common_keys = sorted(set.intersection(*(set(by_arm[a]) for a in arms)))
    by_inst: dict[str, list[int]] = defaultdict(list)
    for iid, s in common_keys:
        by_inst[iid].append(s)
    inst_ids = sorted(by_inst)
    mat = np.empty((len(inst_ids), len(arms)), dtype=float)
    for i, iid in enumerate(inst_ids):
        seeds = sorted(by_inst[iid])
        for j, arm in enumerate(arms):
            mat[i, j] = fmean(metric_fn(by_arm[arm][(iid, s)]) for s in seeds)
    return inst_ids, common_keys, mat


def _build_contrasts(
    inst_ids: list[str],
    arms: tuple[str, ...],
    mat: np.ndarray,
    extra_arms: dict[str, np.ndarray] | None = None,
) -> tuple[list[str], np.ndarray]:
    idx = {a: i for i, a in enumerate(arms)}
    a0 = mat[:, idx["A0_scheduler_only"]]
    a1 = mat[:, idx["A1_bound_only"]]
    a0c = mat[:, idx["A0_cuts_only"]]
    a1c = mat[:, idx["A1_bound_cuts"]]
    a2 = mat[:, idx["A2_cert_routing"]]
    a2c = mat[:, idx["A2_routing_cuts"]]
    mnr = mat[:, idx["M_no_res_fb"]]
    m = mat[:, idx["M_full"]]
    pairs = [
        ("R_given_B0C0 (A2 - A0)", a2 - a0),
        ("C_given_B0R0 (A0_cuts - A0)", a0c - a0),
        ("C_given_B0R1 (A2_cuts - A2)", a2c - a2),
        ("C_given_B1R1 (M_full - M_nr)", m - mnr),
        ("B_given_R1C0 (M_nr - A2)", mnr - a2),
        ("B_given_R1C1 (M_full - A2_cuts)", m - a2c),
        ("R_main", 0.25 * ((a2 - a0) + (a2c - a0c) + (mnr - a1) + (m - a1c))),
        ("B_main", 0.25 * ((a1 - a0) + (a1c - a0c) + (mnr - a2) + (m - a2c))),
        ("C_main", 0.25 * ((a0c - a0) + (a1c - a1) + (a2c - a2) + (m - mnr))),
        ("I_RC", a2c - a2 - a0c + a0),
        ("I_BR", mnr - a1 - a2 + a0),
        ("I_BC", a1c - a1 - a0c + a0),
        ("I_BRC", (m - mnr - a2c + a2) - (a1c - a1 - a0c + a0)),
    ]
    if extra_arms:
        if "B2_flat_joint" in extra_arms:
            pairs.append(("Scheduler (A0 - B2)", a0 - extra_arms["B2_flat_joint"]))
        if "D_static" in extra_arms and "D_static_routed" in extra_arms:
            ds, dr = extra_arms["D_static"], extra_arms["D_static_routed"]
            pairs.extend([
                ("D_routed - D_static", dr - ds),
                ("A2 - D_routed", a2 - dr),
                ("A2_cuts - D_routed", a2c - dr),
                ("M_full - D_routed", m - dr),
                ("M_full - D_static", m - ds),
            ])
    labels = [p[0] for p in pairs]
    return labels, np.column_stack([p[1] for p in pairs])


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
            n_false_cut_flags += int(ledger.get("n_false_cut_flags", 0))
            total_cuts += int(ledger.get("n_cuts", 0))
            total_support_cuts += int(ledger.get("n_support_cuts", 0))
            oracle_audited_cuts += int(rec.get("oracle_audited_cuts", 0))
            unaudited_cuts += int(rec.get("unaudited_cuts", 0))
            oracle_audited_support_cuts += int(
                rec.get("n_oracle_audited_support_cuts", rec.get("oracle_audited_support_cuts", 0))
            )
            unaudited_support_cuts += int(
                rec.get("n_unaudited_support_cuts", rec.get("unaudited_support_cuts", 0))
            )
            over = float(ledger.get("overrun_cpu_sec", 0.0))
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
    draws = np.full(n_boot, np.nan, dtype=float)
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
        vals = np.full(stop - start, np.nan, dtype=float)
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
    arr_f = np.asarray(blocks_feas, dtype=float)
    arr_c = np.asarray(blocks_cff, dtype=float)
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

    Uses exact instance-level sufficient statistics and stratified whole-instance
    cluster bootstrap (resampling instances independently within each arena block).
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

    arena_blocks_x: list[np.ndarray] = []
    arena_blocks_y: list[np.ndarray] = []
    arena_counts: dict[str, int] = {}
    for akey in present:
        by_arm = loaded[akey]
        a2_map = by_arm["A2_cert_routing"]
        a2c_map = by_arm["A2_routing_cuts"]
        a0_map = by_arm["A0_scheduler_only"]
        insts = sorted({iid for iid, _ in (set(a2_map) & set(a2c_map) & set(a0_map))})
        xs_inst = []
        ys_inst = []
        for iid in insts:
            if not all((iid, s) in a2_map and (iid, s) in a2c_map and (iid, s) in a0_map for s in (0, 1)):
                continue
            xi = []
            yi = []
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
                xs_inst.append(xi)
                ys_inst.append(yi)
        if not xs_inst:
            return None
        arena_blocks_x.append(np.asarray(xs_inst, dtype=float))
        arena_blocks_y.append(np.asarray(ys_inst, dtype=float))
        arena_counts[akey] = len(xs_inst)

    X_all = np.concatenate([bx.reshape(-1, p) for bx in arena_blocks_x], axis=0)
    Y_all = np.concatenate([by.reshape(-1, 2) for by in arena_blocks_y], axis=0)
    rank = int(np.linalg.matrix_rank(X_all))
    beta_obs, _, _, _ = np.linalg.lstsq(X_all, Y_all, rcond=None)

    # Precompute instance-level normal-equation blocks (exact for whole-instance OLS)
    xx_blocks = [np.einsum("ikp,ikq->ipq", bx, bx) for bx in arena_blocks_x]
    xy_blocks = [np.einsum("ikp,iko->ipo", bx, by) for bx, by in zip(arena_blocks_x, arena_blocks_y)]

    rng = np.random.default_rng(seed + 100)
    boot_betas = np.full((n_boot, p, 2), np.nan, dtype=float)
    for start in range(0, n_boot, 1024):
        stop = min(start + 1024, n_boot)
        bsz = stop - start
        xx_sum = np.zeros((bsz, p, p), dtype=float)
        xy_sum = np.zeros((bsz, p, 2), dtype=float)
        for xx_a, xy_a in zip(xx_blocks, xy_blocks):
            n_a = xx_a.shape[0]
            idx = rng.integers(n_a, size=(bsz, n_a))
            xx_sum += xx_a[idx].sum(axis=1)
            xy_sum += xy_a[idx].sum(axis=1)
        # Filter near-singular draws before batched solve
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
        "arena_instance_counts": arena_counts,
        "n_instances_total": sum(arena_counts.values()),
        "n_directed_pairs": int(X_all.shape[0]),
        "design_rank": rank,
        "n_features": p,
        "features": feature_names,
        "n_boot": n_boot,
        "seed": seed + 100,
        "delta_feas": _pack(0),
        "delta_capped_ff": _pack(1),
    }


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
        metrics: list[tuple[str, Any]] = [
            ("feas_rate", lambda r: float(bool(r["feasible"]))),
            ("norm_u", lambda r: _norm_u(arena_key, r)),
            ("capped_ff_cpu", lambda r: _capped_ff(arena_key, r)),
            ("raw_value", lambda r: float(r["returned_value"])),
        ]
        if arena_key in ("3_30_1", "3_30_2"):
            metrics.append(("attained_60s", lambda r: _attained_at(60.0, r)))
        for mname, fn in metrics:
            inst_ids, common_keys, mat = _instance_matrix(by_arm, all_arms, fn)
            cube_mat = mat[:, :8]
            extra = {a: mat[:, i] for i, a in enumerate(all_arms) if i >= 8}
            labels, diff = _build_contrasts(inst_ids, CUBE_ARMS, cube_mat, extra)
            out[mname] = {
                "n_instances": len(inst_ids),
                "n_pairs": len(common_keys),
                "arm_means": {a: float(mat[:, i].mean()) for i, a in enumerate(all_arms)},
                "bootstrap": _fixed_se_max_z_bootstrap(diff, labels, n_boot=n_boot, seed=seed),
            }
        # Conditional jointly-feasible operating costs (grid only)
        if arena_key != "2":
            jf = {}
            for a, b in [
                ("A2_routing_cuts", "A2_cert_routing"),
                ("M_full", "A2_cert_routing"),
                ("M_full", "A2_routing_cuts"),
                ("M_full", "M_no_res_fb"),
                ("D_static_routed", "D_static"),
                ("A2_cert_routing", "D_static_routed"),
                ("M_full", "D_static_routed"),
            ]:
                common = sorted(set(by_arm[a]) & set(by_arm[b]))
                vals = [
                    float(by_arm[a][k]["returned_value"]) - float(by_arm[b][k]["returned_value"])
                    for k in common
                    if by_arm[a][k]["feasible"] and by_arm[b][k]["feasible"]
                ]
                jf[f"{a} - {b}"] = {
                    "n_joint_pairs": len(vals),
                    "n_total_pairs": len(common),
                    "mean_diff": fmean(vals) if vals else None,
                }
            out["jointly_feasible_cost"] = jf
        xs = _cross_seed_exposure_arena(arena_key, by_arm, n_boot=n_boot, seed=seed + 10)
        if xs is not None:
            out["cross_seed_exposure"] = xs
    else:
        # Sensitivity subset (e.g., 3_30_2_cov)
        for mname, fn in [
            ("feas_rate", lambda r: float(bool(r["feasible"]))),
            ("norm_u", lambda r: _norm_u(arena_key, r)),
            ("capped_ff_cpu", lambda r: _capped_ff(arena_key, r)),
            ("raw_value", lambda r: float(r["returned_value"])),
            ("attained_60s", lambda r: _attained_at(60.0, r)),
        ]:
            inst_ids, common_keys, mat = _instance_matrix(by_arm, all_arms, fn)
            idx = {a: i for i, a in enumerate(all_arms)}
            labels, cols = [], []
            if "A2_routing_cuts" in idx and "A2_cert_routing" in idx:
                labels.append("A2_cuts - A2")
                cols.append(mat[:, idx["A2_routing_cuts"]] - mat[:, idx["A2_cert_routing"]])
            if "A2_cert_routing" in idx and "D_static_routed" in idx:
                labels.append("A2 - D_routed")
                cols.append(mat[:, idx["A2_cert_routing"]] - mat[:, idx["D_static_routed"]])
            if "A2_routing_cuts" in idx and "D_static_routed" in idx:
                labels.append("A2_cuts - D_routed")
                cols.append(mat[:, idx["A2_routing_cuts"]] - mat[:, idx["D_static_routed"]])
            out[mname] = {
                "n_instances": len(inst_ids),
                "n_pairs": len(common_keys),
                "arm_means": {a: float(mat[:, i].mean()) for i, a in enumerate(all_arms)},
                "bootstrap": _fixed_se_max_z_bootstrap(
                    np.column_stack(cols), labels, n_boot=n_boot, seed=seed
                ),
            }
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
        rows = []
        for iid in insts:
            seeds = sorted(by_inst[iid])

            def d(arm_map, arm):
                return fmean(fn(arm_map[arm][(iid, s)]) for s in seeds)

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
            rows.append((irc_b - irc_a, c_r1_b - c_r1_a, r_b - r_a))
        labels = ["delta_I_RC", "delta_C_given_R1", "delta_R_given_B0C0"]
        out[mname] = _fixed_se_max_z_bootstrap(
            np.asarray(rows, dtype=float), labels, n_boot=n_boot, seed=seed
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
        f"Draws: `{report['n_boot']:,}` · Seed: `{report['seed']}` · Root: `{report['base_dir']}`",
        "",
    ]
    if "soundness_audit_total" in report:
        lines.extend([
            "## Soundness & Audit Coverage",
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
        st = report["soundness_audit_total"]
        lines.append(
            f"| **Total** | **{st['total_runs']}** | **{st['n_false_cut_flags']}** | **{st['total_cuts']}** | "
            f"**{st['total_support_cuts']}** | **{st['oracle_audited_cuts']}** | **{st['unaudited_cuts']}** | "
            f"**{st['oracle_audited_support_cuts']}** | **{st['unaudited_support_cuts']}** | **{st['max_overrun_cpu_sec']:.4g}** |"
        )
        lines.append("")
    for akey, adata in report["arenas"].items():
        primary = "norm_u" if akey == "2" else "feas_rate"
        lines.extend([f"## Arena `{akey}` (Primary: `{primary}`)", ""])
        if "feas_rate" in adata:
            arms = list(adata["feas_rate"]["arm_means"])
            raw_label = "raw_value (MHz)" if akey == "2" else "raw_value (USD/h, desc.)"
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
            lines.extend([
                f"### `{mname}` (`n_instances={blk['n_instances']}`, `n_pairs={blk['n_pairs']}`, `crit={_fmt_p(bs['critical_value'])}`)",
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
        counts = ", ".join(f"`{k}`={v}" for k, v in ols["arena_instance_counts"].items())
        lines.extend([
            "## Pooled Grid Cross-Seed Exposure OLS",
            "",
            f"Reference arena: `{ols['reference_arena']}` · Instances: {counts} (total `{ols['n_instances_total']}`, `{ols['n_directed_pairs']}` directed pairs) · Rank: `{ols['design_rank']}/{ols['n_features']}` · Stratified whole-instance cluster bootstrap (`{ols['n_boot']:,}` draws, seed `{ols['seed']}`)",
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
            lines.extend([
                f"### `{mname}` (`n_instances={bs['n_instances']}`, `crit={_fmt_p(bs['critical_value'])}`)",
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase-1 confirmatory fixed-SE max-|Z| analysis")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    loaded = {}
    arenas_out = {}
    for akey in ("2", "3_14s", "3_30_1", "3_30_2", "3_30_2_cov"):
        adir = args.base_dir / akey
        if not (adir / "runs").is_dir():
            continue
        by_arm = _load_arena(adir, akey)
        loaded[akey] = by_arm
        arenas_out[akey] = _analyze_arena(akey, by_arm, n_boot=args.n_boot, seed=args.seed)

    report: dict[str, Any] = {
        "base_dir": str(args.base_dir),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "method": "centered_fixed_observed_se_max_abs_z_bootstrap",
        "soundness_audit_total": _aggregate_soundness(
            {k: v["soundness_audit"] for k, v in arenas_out.items()}
        ),
        "arenas": arenas_out,
    }
    pooled_ols = _pooled_cross_seed_ols(loaded, n_boot=args.n_boot, seed=args.seed)
    if pooled_ols is not None:
        report["pooled_cross_seed_ols"] = pooled_ols
    if "3_30_1" in loaded and "3_30_2" in loaded:
        report["pair_30_2_minus_30_1"] = _paired_regime_did(
            loaded["3_30_1"], loaded["3_30_2"], n_boot=args.n_boot, seed=args.seed
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
