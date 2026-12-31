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


def _analyze_arena(
    arena_key: str,
    by_arm: dict[str, dict[tuple[str, int], dict[str, Any]]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"arena": arena_key}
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
        # Cross-seed exposure prediction (seed 0 A2 W_A2 predicting seed 1 cut benefit & vice versa)
        xs_rows = []
        a2_map, a2c_map = by_arm["A2_cert_routing"], by_arm["A2_routing_cuts"]
        insts = sorted({iid for iid, _ in (set(a2_map) & set(a2c_map))})
        for iid in insts:
            if all((iid, s) in a2_map and (iid, s) in a2c_map for s in (0, 1)):
                for s_exp, s_out in ((0, 1), (1, 0)):
                    r_exp = a2_map[(iid, s_exp)]
                    av = r_exp.get("pre_dispatch_avoidable")
                    if av and r_exp.get("support_accounting_mode") == "complete":
                        w = float(av["avoidable_cpu_before_ff"]) / float(r_exp["cpu_deadline_sec"])
                        dfeas = float(bool(a2c_map[(iid, s_out)]["feasible"])) - float(
                            bool(a2_map[(iid, s_out)]["feasible"])
                        )
                        dcff = _capped_ff(arena_key, a2c_map[(iid, s_out)]) - _capped_ff(
                            arena_key, a2_map[(iid, s_out)]
                        )
                        xs_rows.append((w, dfeas, dcff))
        if len(xs_rows) >= 3:
            arr = np.asarray(xs_rows, dtype=float)
            out["cross_seed_exposure"] = {
                "n_obs": len(xs_rows),
                "mean_W_A2": float(arr[:, 0].mean()),
                "corr_W_vs_delta_feas": (
                    float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1])
                    if np.std(arr[:, 0]) > 0 and np.std(arr[:, 1]) > 0
                    else None
                ),
                "corr_W_vs_delta_capped_ff": (
                    float(np.corrcoef(arr[:, 0], arr[:, 2])[0, 1])
                    if np.std(arr[:, 0]) > 0 and np.std(arr[:, 2]) > 0
                    else None
                ),
            }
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


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# Phase-1 Confirmatory Analysis — Fixed-Observed-SE max-|Z| Bootstrap",
        "",
        f"Draws: `{report['n_boot']:,}` · Seed: `{report['seed']}` · Root: `{report['base_dir']}`",
        "",
    ]
    for akey, adata in report["arenas"].items():
        primary = "norm_u" if akey == "2" else "feas_rate"
        lines.extend([f"## Arena `{akey}` (Primary: `{primary}`)", ""])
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
        if "cross_seed_exposure" in adata:
            xs = adata["cross_seed_exposure"]
            lines.append(
                f"- Cross-seed `W_A2` exposure (`n={xs['n_obs']}`): mean `{xs['mean_W_A2']:.3f}`, "
                f"corr(W, Δfeas)=`{_fmt_p(xs['corr_W_vs_delta_feas'])}`, "
                f"corr(W, Δcapped_FF)=`{_fmt_p(xs['corr_W_vs_delta_capped_ff'])}`"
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
        "arenas": arenas_out,
    }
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
