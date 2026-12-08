#!/usr/bin/env python3
"""Frozen Stage 2B Unseen 5-Family Holdout Confirmation Runner & Cluster-Bootstrap Analyzer.

Strict Protocol Enforcement (`6 Pro Max` Round-2 §4.1–§4.8 + Zero-Leakage G0):
  1. Loads `cai_v2/holdout_manifest_v1.json` and verifies its SHA-256 integrity hash (fail-closed).
  2. Executes ONLY the exact 20 frozen modules × 20 frozen `fq_name` targets under the exact
     frozen orderings (`source`, `reversed`, `perm_101`, `perm_202`, `perm_303`), with COMPLETE
     session resets between every `(module, ordering, arm, budget)` stream.
  3. Supports separate resource axes without truncation bias:
       - Wall-only (`1s / 3s / 5s / 10s`, `max_calls=200` demonstrably nonbinding)
       - Request-budget (`8 / 20 / 40`, fixed `per_req_cap_s=2.5s`, outer wall cap nonbinding)
       - Continuity joint (`5s + 20 calls`)
  4. Runs standalone fail-closed `certify_full_arm_replay` on EVERY `(module, ordering, arm)` stream
     before atomically committing its compact checkpoint JSON.
  5. Computes exact paired module-cluster bootstrap (`20,000` family-stratified + unstratified
     replicates over 20 module clusters), Holm-Bonferroni simultaneous adjustments, LOFO breadth,
     ordering breadth, Dev-background exposure stratification (`dev_bg=0` vs `dev_bg=1`), and
     explicit pass/fail verdicts on all 3 preregistered Stage 2B gates.
"""
from __future__ import annotations

import argparse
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
        raise RuntimeError(f"FAIL-CLOSED manifest dimensions invalid: {raw.get('total_families')}/{raw.get('total_modules')}/{raw.get('total_targets')}")
    return raw


def _ckpt_path(exp_dir: Path, label: str, ordering: str, arm: str) -> Path:
    return exp_dir / f"{label}__{ordering}__{arm}.json"


def _is_valid_ckpt(
    p: Path,
    expected_sha: str,
    expected_budget: dict,
    expected_n: int,
) -> bool:
    if not p.exists():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if d.get("manifest_sha256") != expected_sha:
        return False
    if d.get("budget") != expected_budget:
        return False
    if d.get("n") != expected_n:
        return False
    rep = d.get("replay_certified") or {}
    return bool(rep.get("ok") is True and rep.get("checked") == d.get("solved"))


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compact_theorem_record(lg, row: dict, meta_target: dict) -> dict:
    """Compact, lossless verification record (omits huge raw Lean error strings for disk hygiene)."""
    compact_attempts = [
        {
            "tactic": a.get("tactic", "")[:220],
            "source_kind": a.get("source_kind", ""),
            "macro_id": a.get("macro_id", ""),
            "ok": bool(a.get("ok")),
            "elapsed_ms": round(float(a.get("elapsed_ms", 0.0)), 2),
            "atoms": int(a.get("atoms_submitted", 0)),
            "failure_class": a.get("failure_class", ""),
        }
        for a in lg.attempts
    ]
    return {
        "idx": meta_target["idx"],
        "name": row["name"],
        "fq_name": row["fq_name"],
        "in_dev_bg": bool(meta_target.get("in_dev_upstream_background")),
        "in_track2": bool(meta_target.get("in_track2_neural_panel")),
        "solved": bool(lg.solved),
        "win_tactic": lg.win_tactic,
        "win_source_kind": lg.win_source_kind,
        "win_macro_id": lg.win_macro_id,
        "win_axioms": list(lg.win_axioms or []),
        "elapsed_ms": round(lg.elapsed_s() * 1e3, 2),
        "capped_time_ms": round(lg.capped_time_ms(), 2),
        "launched_calls": int(lg.launched_calls),
        "atoms_submitted": int(lg.atoms_submitted),
        "atoms_on_winning_path": int(lg.atoms_on_winning_path),
        "py_overhead_ms": round(lg.py_overhead_ms, 2),
        "cert_work_ms": round(lg.cert_work_ms, 2),
        "wall_bound": bool((not lg.solved) and (lg.elapsed_s() >= lg.wall_cap_s * 0.98)),
        "call_bound": bool((not lg.solved) and (lg.launched_calls >= lg.max_launched_calls)),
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
    """Run all missing `(ordering, arm)` pairs for ONE Holdout module with shared reflection/DAG setup."""
    label = mod_spec["label"]
    rel_path = mod_spec["module"]
    extra_imports = list(mod_spec["extra_imports"])
    targets_meta = mod_spec["targets"]
    n_targets = len(targets_meta)

    pending: List[Tuple[str, str]] = []
    for ord_nm in orderings:
        for arm_nm in arms:
            cp = _ckpt_path(exp_dir, label, ord_nm, arm_nm)
            if not _is_valid_ckpt(cp, manifest_sha, budget, n_targets):
                pending.append((ord_nm, arm_nm))

    if not pending:
        print(f"  [CACHED] {label:18s} | all {len(orderings)*len(arms)} runs already certified", flush=True)
        return label, 0, len(orderings) * len(arms)

    # Parse source file and match exact frozen target `fq_name`s (FAIL-CLOSED if any target missing!)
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

    # Purely initial-state reflection (symmetric across all arms & orderings!)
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
    with LeanVerifierBackend(mode=backend_mode, n_workers=n_workers) as backend:
        backend.warmup_prefix(prefix_hdr)
        for ord_nm, arm_nm in pending:
            perm = mod_spec["orderings"][ord_nm]
            assert len(perm) == n_targets and sorted(perm) == list(range(n_targets))
            cfg = PRESET_ARMS[arm_nm]
            # COMPLETE RESET per (module, ordering, arm, budget) stream!
            session = UnifiedProverSession(
                cfg=cfg, meta=meta, extra_imports=extra_imports,
                type_info=type_info, upstream_idx=upstream_idx,
                has_grind=has_grind, has_omega=has_omega,
            )
            t_run0 = time.perf_counter()
            ledgers = []
            accepted_pairs: List[Tuple[dict, str]] = []
            per_thm_rows = []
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
                raise RuntimeError(
                    f"FAIL-CLOSED G0 REPLAY FAILED on {label}/{ord_nm}/{arm_nm}: {replay}"
                )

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
            if session.wormholes is not None:
                wh_summary = {
                    "wormhole_wins": session.wormholes.total_wormhole_wins,
                    "near_miss_refinements": session.wormholes.total_near_miss_refinements,
                    "learned_wormholes": {
                        f"{k[0]}->{k[1]}": {"wins": v.verified_wins, "hyp_bridges": v.hyp_bridges}
                        for k, v in session.wormholes.wormholes.items()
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
                "local_splits": session.scheduler.local_splits_created,
                "certified_pruned": session.total_certified_pruned,
                "prep_s": prep_s,
                "stream_wall_s": round(time.perf_counter() - t_run0, 2),
                "replay_certified": replay,
                "macros": mac_summary,
                "wormholes": wh_summary,
                "per_theorem": per_thm_rows,
            }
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
# Preregistered Module-Cluster Paired Bootstrap + Holm-Bonferroni Analysis
# ---------------------------------------------------------------------------

def _paired_cluster_bootstrap(
    fam_to_mods: Dict[str, List[str]],
    mod_vals_a: Dict[str, float],
    mod_vals_b: Dict[str, float],
    n_boot: int = 20000,
    seed: int = 20260419,
    stratified: bool = True,
) -> dict:
    """Exact paired module-cluster bootstrap (`6 Pro Max` §4.7): resamples modules, keeping arms & orderings together."""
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
    # Two-sided bootstrap p-value against null delta == 0 (percentile inversion)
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


def analyze_experiment(manifest: dict, exp_dir: Path, arms: Sequence[str], orderings: Sequence[str], n_boot: int = 20000) -> dict:
    modules = manifest["modules"]
    fam_to_mods: Dict[str, List[str]] = defaultdict(list)
    mod_to_fam: Dict[str, str] = {}
    for m in modules:
        fam_to_mods[m["family"]].append(m["label"])
        mod_to_fam[m["label"]] = m["family"]

    # Load all completed checkpoints
    data: Dict[Tuple[str, str, str], dict] = {}
    missing = []
    total_replays = 0
    replays_ok = 0
    for m in modules:
        lb = m["label"]
        for o in orderings:
            for a in arms:
                cp = _ckpt_path(exp_dir, lb, o, a)
                if not cp.exists():
                    missing.append(f"{lb}/{o}/{a}")
                    continue
                d = json.loads(cp.read_text(encoding="utf-8"))
                data[(lb, o, a)] = d
                total_replays += 1
                if (d.get("replay_certified") or {}).get("ok") is True:
                    replays_ok += 1

    if missing:
        raise RuntimeError(f"Cannot analyze incomplete experiment {exp_dir}: {len(missing)} missing checkpoints (first 5: {missing[:5]})")

    # Per-arm summary across all (module, ordering) cells
    arm_summary: Dict[str, dict] = {}
    mod_solve_rate: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    mod_capped_ms: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    fam_solve_rate: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    ord_solve_rate: Dict[str, Dict[str, float]] = {a: {} for a in arms}
    stratum_rates: Dict[str, Dict[str, float]] = {a: {} for a in arms}

    for a in arms:
        tot_solved = 0
        tot_n = 0
        sum_capped = 0.0
        sum_wall = 0.0
        sum_calls = 0.0
        sum_atoms = 0.0
        sum_wall_b = 0
        sum_call_b = 0
        sum_wh = 0
        sum_mac = 0
        sum_rw = 0
        dev0_s, dev0_n = 0, 0
        dev1_s, dev1_n = 0, 0

        for m in modules:
            lb = m["label"]
            m_rates = []
            m_caps = []
            for o in orderings:
                d = data[(lb, o, a)]
                m_rates.append(d["solved"] / d["n"])
                m_caps.append(d["mean_capped_ms"])
                tot_solved += d["solved"]
                tot_n += d["n"]
                sum_capped += d["mean_capped_ms"] * d["n"]
                sum_wall += d["mean_wall_ms"] * d["n"]
                sum_calls += d["mean_launched_calls"] * d["n"]
                sum_atoms += d["mean_atoms_submitted"] * d["n"]
                sum_wall_b += d.get("wall_bound_count", 0)
                sum_call_b += d.get("call_bound_count", 0)
                sum_wh += (d.get("wormholes") or {}).get("wormhole_wins", 0)
                sum_mac += (d.get("macros") or {}).get("distinct_macro_win_theorems", 0)
                sum_rw += (d.get("macros") or {}).get("rewired_aufhebung_wins", 0)
                for pt in d["per_theorem"]:
                    if pt.get("in_dev_bg"):
                        dev1_n += 1
                        dev1_s += int(pt["solved"])
                    else:
                        dev0_n += 1
                        dev0_s += int(pt["solved"])
            mod_solve_rate[a][lb] = sum(m_rates) / len(m_rates)
            mod_capped_ms[a][lb] = sum(m_caps) / len(m_caps)

        for f, mlist in sorted(fam_to_mods.items()):
            fam_solve_rate[a][f] = sum(mod_solve_rate[a][lb] for lb in mlist) / len(mlist)
        for o in orderings:
            s_o = sum(data[(m["label"], o, a)]["solved"] for m in modules)
            n_o = sum(data[(m["label"], o, a)]["n"] for m in modules)
            ord_solve_rate[a][o] = s_o / max(1, n_o)
        stratum_rates[a] = {
            "never_in_dev_bg_rate": round(dev0_s / max(1, dev0_n), 4),
            "never_in_dev_bg_n": dev0_n,
            "in_dev_bg_rate": round(dev1_s / max(1, dev1_n), 4),
            "in_dev_bg_n": dev1_n,
        }
        arm_summary[a] = {
            "solve_rate": round(tot_solved / max(1, tot_n), 4),
            "solved_total": tot_solved,
            "target_evals_total": tot_n,
            "mean_capped_ms": round(sum_capped / max(1, tot_n), 2),
            "mean_wall_ms": round(sum_wall / max(1, tot_n), 2),
            "mean_launched_calls": round(sum_calls / max(1, tot_n), 2),
            "mean_atoms_submitted": round(sum_atoms / max(1, tot_n), 2),
            "wall_bound_total": sum_wall_b,
            "call_bound_total": sum_call_b,
            "wormhole_wins_total": sum_wh,
            "macro_win_theorems_total": sum_mac,
            "rewire_wins_total": sum_rw,
            "by_family": {f: round(v, 4) for f, v in fam_solve_rate[a].items()},
            "by_ordering": {o: round(v, 4) for o, v in ord_solve_rate[a].items()},
            "dev_exposure_strata": stratum_rates[a],
        }

    # Preregistered paired comparisons (deduplicated Holm-Bonferroni + simultaneous Bonferroni CIs!)
    principal = "CTMR_Flat"
    flat_cands = [c for c in ("B0_Plus", "M2_Plus", "Flat_Strong", "Flat_BridgeAssist") if c in arms]
    strongest_flat = max(flat_cands, key=lambda c: arm_summary[c]["solve_rate"]) if flat_cands else None

    comp_specs: List[Tuple[str, str, str]] = []
    seen_pairs: set = set()
    if principal in arms and strongest_flat:
        comp_specs.append(("System_vs_StrongestFlat", principal, strongest_flat))
        seen_pairs.add((principal, strongest_flat))
    for base in ("Flat_Strong", "Flat_BridgeAssist", "Core_FrozenSched", "CTMR_NoWormhole", "CTMR_NoMacro"):
        if principal in arms and base in arms and (principal, base) not in seen_pairs:
            comp_specs.append((f"CTMR_Flat_vs_{base}", principal, base))
            seen_pairs.add((principal, base))
    if "CTMR_Robust" in arms and principal in arms and ("CTMR_Robust", principal) not in seen_pairs:
        comp_specs.append(("Scheduler_CTMR_Robust_vs_CTMR_Flat", "CTMR_Robust", principal))
        seen_pairs.add(("CTMR_Robust", principal))

    raw_comps = []
    for cid, a, b in comp_specs:
        bs_strat = _paired_cluster_bootstrap(fam_to_mods, mod_solve_rate[a], mod_solve_rate[b], n_boot=n_boot, stratified=True)
        bs_unstrat = _paired_cluster_bootstrap(fam_to_mods, mod_solve_rate[a], mod_solve_rate[b], n_boot=n_boot, stratified=False)
        bs_time = _paired_cluster_bootstrap(fam_to_mods, mod_capped_ms[a], mod_capped_ms[b], n_boot=n_boot, stratified=True)
        # Leave-one-family-out deltas
        lofo = {}
        for drop_f in sorted(fam_to_mods.keys()):
            kept_m = [m["label"] for m in modules if m["family"] != drop_f]
            lofo[drop_f] = round(100.0 * sum(mod_solve_rate[a][lb] - mod_solve_rate[b][lb] for lb in kept_m) / len(kept_m), 2)
        fam_deltas = {f: round(100.0 * (fam_solve_rate[a][f] - fam_solve_rate[b][f]), 2) for f in sorted(fam_to_mods.keys())}
        ord_deltas = {o: round(100.0 * (ord_solve_rate[a][o] - ord_solve_rate[b][o]), 2) for o in orderings}
        base_cap = arm_summary[b]["mean_capped_ms"]
        time_red_pct = round(100.0 * (base_cap - arm_summary[a]["mean_capped_ms"]) / max(1e-6, base_cap), 2)
        raw_comps.append({
            "id": cid, "arm_a": a, "arm_b": b,
            "delta_pp": round(100.0 * bs_strat["point"], 2),
            "strat_ci95_pp": [round(100.0 * bs_strat["ci95_lo"], 2), round(100.0 * bs_strat["ci95_hi"], 2)],
            "unstrat_ci95_pp": [round(100.0 * bs_unstrat["ci95_lo"], 2), round(100.0 * bs_unstrat["ci95_hi"], 2)],
            "p_raw": round(bs_strat["p_two_sided"], 5),
            "capped_time_delta_ms": round(bs_time["point"], 2),
            "capped_time_ci95_ms": [round(bs_time["ci95_lo"], 2), round(bs_time["ci95_hi"], 2)],
            "capped_time_reduction_pct": time_red_pct,
            "family_deltas_pp": fam_deltas,
            "lofo_deltas_pp": lofo,
            "ordering_deltas_pp": ord_deltas,
            "_boot_sorted": bs_strat["boot_sorted"],
        })

    # Holm-Bonferroni p-values + strictly conservative simultaneous Bonferroni 95% CIs (alpha / m_hyp)
    m_hyp = len(raw_comps)
    ranked = sorted(range(m_hyp), key=lambda i: raw_comps[i]["p_raw"])
    running_max = 0.0
    alpha_simul = 0.05 / max(1, m_hyp)
    for rank, idx in enumerate(ranked):
        mult = m_hyp - rank
        p_adj = min(1.0, max(running_max, raw_comps[idx]["p_raw"] * mult))
        running_max = p_adj
        bm = raw_comps[idx].pop("_boot_sorted")
        lo_adj = bm[max(0, int((alpha_simul / 2.0) * len(bm)))]
        hi_adj = bm[min(len(bm) - 1, int((1.0 - alpha_simul / 2.0) * len(bm)))]
        raw_comps[idx]["p_holm"] = round(p_adj, 5)
        raw_comps[idx]["holm_ci_pp"] = [round(100.0 * lo_adj, 2), round(100.0 * hi_adj, 2)]

    comps_by_id = {c["id"]: c for c in raw_comps}

    # Evaluate exact 3 Stage 2B acceptance gates (`6 Pro Max` §4.8)
    gates: Dict[str, dict] = {}
    if "System_vs_StrongestFlat" in comps_by_id:
        sys_c = comps_by_id["System_vs_StrongestFlat"]
        sys_pass = (sys_c["delta_pp"] >= 5.0) and (sys_c["holm_ci_pp"][0] > 0.0)
        pos_fams = sum(1 for v in sys_c["family_deltas_pp"].values() if v > 0.0)
        min_fam = min(sys_c["family_deltas_pp"].values())
        lofo_pos = all(v > 0.0 for v in sys_c["lofo_deltas_pp"].values())
        pos_ords = sum(1 for v in sys_c["ordering_deltas_pp"].values() if v > 0.0)
        min_ord = min(sys_c["ordering_deltas_pp"].values())
        breadth_pass = (pos_fams >= 4) and (min_fam >= -5.0) and lofo_pos and (pos_ords >= 4) and (min_ord >= -2.0)
        gates["system_value_gate"] = {
            "pass": sys_pass,
            "strongest_flat": strongest_flat,
            "delta_pp": sys_c["delta_pp"],
            "holm_ci_lo_pp": sys_c["holm_ci_pp"][0],
            "required": ">= +5.0 pp and Holm 95% LB > 0",
        }
        gates["breadth_gate"] = {
            "pass": breadth_pass,
            "positive_families": f"{pos_fams}/5",
            "min_family_pp": min_fam,
            "all_lofo_positive": lofo_pos,
            "positive_orderings": f"{pos_ords}/{len(orderings)}",
            "min_ordering_pp": min_ord,
        }
    if "Scheduler_CTMR_Robust_vs_CTMR_Flat" in comps_by_id:
        sc = comps_by_id["Scheduler_CTMR_Robust_vs_CTMR_Flat"]
        sched_solve_pass = (sc["delta_pp"] >= 2.0) and (sc["holm_ci_pp"][0] > 0.0)
        sched_time_pass = (sc["capped_time_reduction_pct"] >= 10.0) and (sc["capped_time_ci95_ms"][1] < 0.0) and (sc["delta_pp"] >= -2.0)
        gates["scheduler_extension_gate"] = {
            "pass": bool(sched_solve_pass or sched_time_pass),
            "delta_pp": sc["delta_pp"],
            "holm_ci_lo_pp": sc["holm_ci_pp"][0],
            "capped_time_reduction_pct": sc["capped_time_reduction_pct"],
            "verdict": "RETAIN_CTMR_ROBUST" if (sched_solve_pass or sched_time_pass) else "DEMOTE_TO_CTMR_FLAT",
        }

    report = {
        "exp_dir": str(exp_dir),
        "manifest_sha256": manifest["manifest_sha256"],
        "orderings": list(orderings),
        "arms": list(arms),
        "replays_certified": f"{replays_ok}/{total_replays}",
        "all_replays_ok": (replays_ok == total_replays and total_replays > 0),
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
    ap.add_argument("--wall-cap-s", type=float, default=5.0)
    ap.add_argument("--max-calls", type=int, default=200)
    ap.add_argument("--per-req-cap-s", type=float, default=0.0, help="0 => min(2.5, wall_cap_s)")
    ap.add_argument("--max-atoms", type=int, default=None)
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
    exp_dir = RESULTS_ROOT / args.exp_tag
    exp_dir.mkdir(parents=True, exist_ok=True)

    per_req = args.per_req_cap_s if args.per_req_cap_s > 0 else min(2.5, args.wall_cap_s)
    budget = {
        "wall_cap_s": float(args.wall_cap_s),
        "max_calls": int(args.max_calls),
        "per_req_cap_s": float(per_req),
        "max_atoms": args.max_atoms,
    }

    if not args.analyze_only:
        mods = list(manifest["modules"])
        if args.modules:
            wanted = {x.strip() for x in args.modules.split(",") if x.strip()}
            mods = [m for m in mods if m["label"] in wanted]
            if len(mods) != len(wanted):
                raise RuntimeError(f"Unknown module label in --modules: {wanted}")
        print(
            f"=== STAGE 2B FROZEN HOLDOUT [{args.exp_tag}] | sha={manifest['manifest_sha256'][:12]} | "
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

    # Attempt analysis if all 20 modules are present
    all_present = all(
        _ckpt_path(exp_dir, m["label"], o, a).exists()
        for m in manifest["modules"] for o in orderings for a in arms
    )
    if all_present:
        rep = analyze_experiment(manifest, exp_dir, arms, orderings, n_boot=args.n_boot)
        print("-" * 110, flush=True)
        print(f"SUMMARY [{args.exp_tag}] | replays={rep['replays_certified']} | strongest_flat={rep['strongest_flat_comparator']}", flush=True)
        for a in arms:
            s = rep["arm_summary"][a]
            print(
                f"  {a:18s} | solve={s['solve_rate']*100:5.2f}% ({s['solved_total']:4d}/{s['target_evals_total']:4d}) | "
                f"capped={s['mean_capped_ms']:6.0f}ms | calls={s['mean_launched_calls']:5.2f} | "
                f"dev0={s['dev_exposure_strata']['never_in_dev_bg_rate']*100:5.1f}% | "
                f"wh={s['wormhole_wins_total']:3d} mac={s['macro_win_theorems_total']:3d} | "
                f"bound(w={s['wall_bound_total']},c={s['call_bound_total']})",
                flush=True,
            )
        print("PAIRED COMPARISONS (20-cluster stratified bootstrap + Holm-Bonferroni):", flush=True)
        for c in rep["paired_comparisons"]:
            print(
                f"  {c['id']:36s} | Δ={c['delta_pp']:+6.2f}pp | CI95={c['strat_ci95_pp']} | "
                f"HolmCI={c['holm_ci_pp']} | p_holm={c['p_holm']:.4f} | time={c['capped_time_reduction_pct']:+5.1f}%",
                flush=True,
            )
        print("GATES:", json.dumps(rep["acceptance_gates"], indent=2), flush=True)
    elif args.analyze_only:
        analyze_experiment(manifest, exp_dir, arms, orderings, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
