#!/usr/bin/env python3
"""Long-Horizon Multi-Family External Real Scientific Continual Benchmarks (L1-L3, T=48-56 episodes).

Built exclusively from SHA-256-verified third-party real experimental & physical simulation archives
(ZERO synthetic equations, ZERO U4 fabrication, ZERO active queries, strictly causal fixed unit scales):
  - L1 (`l1_noaa_4gas`, T=48): NOAA GML 4-Gas Global Atmospheric Network (CO2, CH4, N2O, SF6 across
    15 global N/S observatories, 1998-2025) — 4 conflicting atmospheric kinetic families + hemisphere
    phase inversions + post-2011 unseen late-decade transfer + long-range early-era revisits.
  - L2 (`l2_cmapss_fleet`, T=48): NASA Ames C-MAPSS Turbofan Engine Fleet (FD003, raw unsmoothed s12
    fuel-flow/Ps30 ratio across 44 physical turbofan simulation trajectories) — 2 opposite-sign accelerating fault
    mechanisms (HPC vs Fan degradation) + early-life -> unseen late-life prognostic transfer + revisits.
  - L3 (`l3_multiphysics_56ep`, T=56): 4-Discipline Interleaved Real Super-Stream combining the exact
    four sealed third-party archives of R1-R4 (TU Delft Yacht 1D + NASA Langley Airfoil 3D + NOAA CO2
    2D + NIST StRD Lab Instruments 1D/2D = 44 anonymized physical systems in ONE 56-episode stream).

All public observations are strictly anonymized (`d_01..d_K`, `x0/x1/x2/ctx_t`), carry zero canary
strings, zero test-set leakage, zero train/test row overlap, and enforce zero active queries.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from external_real_science_worlds import (  # noqa: E402
    DATA_DIR as R14_DATA_DIR,
    REAL_SCIENCE_CANARY_STRINGS,
    DisabledRealDataOracle,
    RealNestedCalibrationTask,
    RealScienceLineageSpec,
    _evenly_spaced_indices,
    _load_noaa_station,
    _make_obs,
    _make_probe,
    _neutral_domain_map,
    _parse_nist_rows,
    _revisit_context,
    assert_real_science_zero_leakage,
    verify_provenance_files as verify_r14_provenance_files,
)
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    EvaluationProbe,
    WorldObservation,
)
from u4_benchmark_worlds import (  # noqa: E402
    U4EpisodeSpec,
    U4LineageSpec,
    U4PrivateTruth,
)

LONG_DATA_DIR = _REPO_ROOT / "data" / "external_real_science_long"
LONG_PROVENANCE_PATH = LONG_DATA_DIR / "PROVENANCE_MANIFEST.json"
LONG_REAL_SCIENCE_SUITES: tuple[str, ...] = (
    "l1_noaa_4gas",
    "l2_cmapss_fleet",
    "l3_multiphysics_56ep",
)
LONG_REAL_SCIENCE_CANARY_STRINGS: tuple[str, ...] = (
    *REAL_SCIENCE_CANARY_STRINGS,
    "methane", "ch4", "nitrous", "n2o", "sf6", "hexafluoride", "ppb", "ppt",
    "cmapss", "turbofan", "engine", "compressor", "hpc", "fan_fault", "saxena",
    "fd001", "fd002", "fd003", "fd004", "ps30", "pps_psi", "rul",
    "l1_noaa_4gas", "l2_cmapss_fleet", "l3_multiphysics_56ep",
)
# Path-safe subset (>=5 chars) for `verify_sandbox_isolation` so 8-char random `mkdtemp` suffixes never false-collide.
LONG_REAL_SCIENCE_SANDBOX_CANARIES: tuple[str, ...] = tuple(
    tok for tok in LONG_REAL_SCIENCE_CANARY_STRINGS if len(tok) >= 5
)


def verify_long_provenance_files(rel_paths: tuple[str, ...]) -> dict[str, str]:
    """Verify every referenced long-horizon third-party file against its sealed SHA-256 manifest."""
    if not LONG_PROVENANCE_PATH.exists():
        raise FileNotFoundError(f"Missing long-horizon provenance manifest: {LONG_PROVENANCE_PATH}")
    manifest = json.loads(LONG_PROVENANCE_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    out: dict[str, str] = {}
    for rel in rel_paths:
        if rel not in files:
            raise ValueError(f"Long-horizon file {rel!r} missing from PROVENANCE_MANIFEST.json")
        p = LONG_DATA_DIR / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing long-horizon data file: {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        exp = str(files[rel]["sha256"])
        if got != exp:
            raise ValueError(f"SHA-256 mismatch for {rel!r}: expected {exp}, got {got}")
        out[rel] = got
    return out


# ============================================================================
# Suite L1: NOAA GML 4-Gas Global Atmospheric Network (T=48, 36 online + 12 nested)
# ============================================================================

# 15 complete 1998-2025 NOAA global surface flask observatories (9 Northern, 6 Southern)
_NOAA_4GAS_NORTH: tuple[str, ...] = ("alt", "brw", "ice", "kum", "mid", "mlo", "nwr", "shm", "zep")
_NOAA_4GAS_SOUTH: tuple[str, ...] = ("asc", "cgo", "psa", "sey", "smo", "spo")

# Strictly fixed textbook physical reference constants (ZERO dataset-dependent peeking!)
_NOAA_4GAS_SPECS: tuple[tuple[str, str, float, float, float], ...] = (
    # (gas_code, physical_unit, y_offset, y_scale, tolerance_scaled)
    ("co2", "ppm", 365.0, 20.0, 0.16),   # 3.2 ppm
    ("ch4", "ppb", 1750.0, 80.0, 0.22),  # 17.6 ppb (captures 1999-2006 plateau + 2007 re-acceleration)
    ("n2o", "ppb", 314.0, 10.0, 0.14),   # 1.4 ppb
    ("sf6", "ppt", 4.0, 2.5, 0.14),      # 0.35 ppt
)


def _load_noaa_4gas_file(gas: str, station: str) -> list[tuple[str, int, int, float, float]]:
    rel = f"noaa_4gas/{gas}_{station}_surface-flask_1_ccgg_month.txt"
    rows: list[tuple[str, int, int, float, float]] = []
    for line in (LONG_DATA_DIR / rel).read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        try:
            yr, mo, val = int(parts[1]), int(parts[2]), float(parts[3])
        except ValueError:
            continue
        if 1998 <= yr <= 2025 and 1 <= mo <= 12 and math.isfinite(val) and val > 0.0:
            dec = yr + (mo - 0.5) / 12.0
            rows.append((f"noaa4_{gas}_{station}_{yr}_{mo:02d}", yr, mo, dec, val))
    return rows


def build_l1_noaa_4gas_lineage(variant: int = 0) -> RealScienceLineageSpec:
    all_stns = (*_NOAA_4GAS_NORTH, *_NOAA_4GAS_SOUTH)
    rel_files = tuple(f"noaa_4gas/{g}_{s}_surface-flask_1_ccgg_month.txt" for g, *_ in _NOAA_4GAS_SPECS for s in all_stns)
    prov = verify_long_provenance_files(rel_files)

    seed = 710001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)
    p_n = list(rng.permutation(list(_NOAA_4GAS_NORTH)))
    p_s = list(rng.permutation(list(_NOAA_4GAS_SOUTH)))
    # 9 online stations (5N + 4S) x 4 gases = 36 online domains; 3 unseen stations (2N + 1S) x 4 = 12 nested tasks
    online_stns = [p_n[0], p_s[0], p_n[1], p_s[1], p_n[2], p_s[2], p_n[3], p_s[3], p_n[4]]
    nested_stns = [p_n[5], p_s[4], p_n[6]]

    # 36 online (gas, station) pairs interleaved round-robin across the 4 gases
    online_pairs: list[tuple[tuple[str, str, float, float, float], str]] = [
        (g_spec, st) for st in online_stns for g_spec in _NOAA_4GAS_SPECS
    ]
    dom_ids = _neutral_domain_map(len(online_pairs), rng, offset=1)
    cal_dom_ids = _neutral_domain_map(len(nested_stns) * len(_NOAA_4GAS_SPECS), rng, offset=81)
    lid = f"l1_long_{int(variant):02d}"
    fnames = ("x0", "ctx_t")
    te_mod = 1 if int(variant) % 2 == 0 else 2

    def split_series(g_spec: tuple[str, str, float, float, float], st: str) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
        gas, _, y_off, y_sc, _ = g_spec
        raw = _load_noaa_4gas_file(gas, st)
        eras = {
            "e1": [r for r in raw if 1998 <= r[1] <= 2011],
            "e2": [r for r in raw if 2012 <= r[1] <= 2025],
        }
        out: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for ek, items in eras.items():
            tr_all = [r for r in items if (r[1] % 4) != te_mod]
            te_all = [r for r in items if (r[1] % 4) == te_mod]
            tr_sel = [tr_all[i] for i in _evenly_spaced_indices(len(tr_all), 16)]
            te_sel = [te_all[i] for i in _evenly_spaced_indices(len(te_all), 20)]
            for suf, sub in (("tr", tr_sel), ("te", te_sel)):
                xs = np.array([[2.0 * math.pi * (r[2] - 0.5) / 12.0, (r[3] - 1998.0) / 30.0] for r in sub], dtype=float)
                ys = np.array([(r[4] - y_off) / y_sc for r in sub], dtype=float)
                rids = [r[0] for r in sub]
                out[f"{ek}_{suf}"] = (xs, ys, rids)
        return out

    series_splits = [split_series(g_spec, st) for g_spec, st in online_pairs]
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for i, (g_spec, _st) in enumerate(online_pairs):
        gas, unit, y_off, y_sc, _tol = g_spec
        d_id = dom_ids[i]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": ((0.1, 6.2), (0.0, 1.0))}
        domain_scales[d_id] = {"unit": unit, "y_scale": y_sc, "y_offset": y_off, "source": f"series_{i:02d}"}

    # 48-episode continual schedule across 8 generations (6 episodes/gen):
    # - Indices 0..19 (first 5 stations x 4 gases = 20 domains): arrive in Era 1 (1998-2011) only!
    # - Indices 20..35 (last 4 stations x 4 gases = 16 domains): arrive with Full 1998-2025!
    # - Interleaved so every generation mixes all 4 gases + both hemispheres + Era-1/Full/Sentinel/Revisit:
    #   Eps 0..19 (20 eps): indices 0..19 in Era 1 (establishing all 4 gas families in early decade)
    #   Eps 20..23 (4 eps): Sentinel Era-2 (2012-2025) falsification on indices 0,1,2,3 (1 per gas!)
    #   Eps 24..39 (16 eps): indices 20..35 in Full era (4 new stations x 4 gases)
    #   Eps 40..43 (4 eps): Second wave Era-2 (2012-2025) on indices 4,5,6,7 (1 per gas, opposite hemisphere!)
    #   Eps 44..47 (4 eps): Long-range Era-1 exact revisits on indices 0,1,2,3 (after 40+ mixed-gas episodes!)
    plan: list[tuple[int, int, str]] = []
    for idx in range(20):
        plan.append((idx, idx // 6, "e1"))
    for k, idx in enumerate((0, 1, 2, 3)):
        plan.append((idx, (20 + k) // 6, "e2_sentinel"))
    for k, idx in enumerate(range(20, 36)):
        plan.append((idx, (24 + k) // 6, "full"))
    for k, idx in enumerate((4, 5, 6, 7)):
        plan.append((idx, (40 + k) // 6, "e2"))
    for k, idx in enumerate((0, 1, 2, 3)):
        plan.append((idx, (44 + k) // 6, "revisit_e1"))

    assert len(plan) == 48
    sentinel_ep = 20
    sentinel_dom = dom_ids[0]
    early_only_unseen_e2 = set(range(8, 20))  # 12 domains (3 per gas!) NEVER see Era 2 during training!
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (s_i, gen_i, mode) in enumerate(plan):
        g_spec, _st = online_pairs[s_i]
        tol = float(g_spec[4])
        d_id = dom_ids[s_i]
        sp = series_splits[s_i]
        if mode in {"e1", "revisit_e1"}:
            x_tr, y_tr, r_tr = sp["e1_tr"]
            x_ev, y_ev, r_ev = sp["e1_te"]
            p_kind = "revisit_limiting_case" if mode == "revisit_e1" else "limiting_case"
            domain_roles.setdefault(d_id, "early_era_series")
        elif mode in {"e2", "e2_sentinel"}:
            x_tr, y_tr, r_tr = sp["e2_tr"]
            x_ev, y_ev, r_ev = sp["e2_te"]
            p_kind = "high_regime_refutation" if mode == "e2_sentinel" else "late_era_drift"
            domain_roles[d_id] = "sentinel_drift_series" if mode == "e2_sentinel" else "multi_era_series"
        else:
            i1 = _evenly_spaced_indices(len(sp["e1_tr"][2]), 8)
            i2 = _evenly_spaced_indices(len(sp["e2_tr"][2]), 8)
            x_tr = np.vstack([sp["e1_tr"][0][i1], sp["e2_tr"][0][i2]])
            y_tr = np.concatenate([sp["e1_tr"][1][i1], sp["e2_tr"][1][i2]])
            r_tr = [sp["e1_tr"][2][j] for j in i1] + [sp["e2_tr"][2][j] for j in i2]
            x_ev = np.vstack([sp["e1_te"][0], sp["e2_te"][0]])
            y_ev = np.concatenate([sp["e1_te"][1], sp["e2_te"][1]])
            r_ev = [*sp["e1_te"][2], *sp["e2_te"][2]]
            p_kind = "in_distribution"
            domain_roles.setdefault(d_id, "full_era_series")

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 8:
            # Track retention across all 4 gas families anchored at Gen 0 (indices 0,1,2,3)!
            for prev_i in (0, 1, 2, 3):
                pd = dom_ids[prev_i]
                ptol = float(online_pairs[prev_i][0][4])
                px, py, pr = series_splits[prev_i]["e1_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_era1", pd, fnames, px, py, ptol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for i, sp in enumerate(series_splits):
        d_id = dom_ids[i]
        tol = float(online_pairs[i][0][4])
        eval_ids.update(sp["e1_te"][2]); eval_ids.update(sp["e2_te"][2])
        term_probes.append(_make_probe(f"{lid}_term_{d_id}_e1", "terminal_era1", d_id, fnames, sp["e1_te"][0], sp["e1_te"][1], tol, last_step))
        e2_pid = f"{lid}_term_{d_id}_e2"
        e2_kind = "retrospective_high_regime" if i in early_only_unseen_e2 else "terminal_era2"
        term_probes.append(_make_probe(e2_pid, e2_kind, d_id, fnames, sp["e2_te"][0], sp["e2_te"][1], tol, last_step))
        if i in early_only_unseen_e2:
            retro_ids.append(e2_pid)

    # 12 held-out nested calibration tasks (3 unseen stations x 4 gases)
    nested_tasks: list[RealNestedCalibrationTask] = []
    n_idx = 0
    for st in nested_stns:
        for g_spec in _NOAA_4GAS_SPECS:
            _, unit, y_off, y_sc, tol = g_spec
            cd = cal_dom_ids[n_idx]
            sp = split_series(g_spec, st)
            x_pool = np.vstack([sp["e1_tr"][0], sp["e2_tr"][0]])
            y_pool = np.concatenate([sp["e1_tr"][1], sp["e2_tr"][1]])
            r_pool = [*sp["e1_tr"][2], *sp["e2_tr"][2]]
            n1, n2 = len(sp["e1_tr"][2]), len(sp["e2_tr"][2])
            order = []
            for k in range(max(n1, n2)):
                if k < n1: order.append(k)
                if k < n2: order.append(n1 + k)
            cal_by_n: dict[int, WorldObservation] = {}
            for k_n in (4, 6, 8, 12, 16):
                idxs = order[:k_n]
                train_ids.update(r_pool[j] for j in idxs)
                cal_by_n[k_n] = _make_obs(f"{lid}_ncal_{n_idx:02d}_n{k_n:02d}", 90000 + n_idx * 32 + k_n, cd, fnames, x_pool[idxs], y_pool[idxs], tol)
            x_te = np.vstack([sp["e1_te"][0], sp["e2_te"][0]])
            y_te = np.concatenate([sp["e1_te"][1], sp["e2_te"][1]])
            eval_ids.update(sp["e1_te"][2]); eval_ids.update(sp["e2_te"][2])
            pr = _make_probe(f"{lid}_ncal_{n_idx:02d}_pr", "nested_heldout_series", cd, fnames, x_te, y_te, tol, last_step)
            nested_tasks.append(RealNestedCalibrationTask(f"{lid}_ntask_{n_idx:02d}", cd, fnames, cal_by_n, (pr,), unit, y_sc, y_off, f"heldout_series_{n_idx:02d}"))
            n_idx += 1

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={t.domain: {"feature_names": fnames, "bounds": ((0.1, 6.2), (0.0, 1.0))} for t in nested_tasks}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("L1", int(variant), {}, 4, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_l1", "real", seed, 8, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "l1_noaa_4gas", int(variant), seed, u4_spec, tuple(nested_tasks), "scaled_gas_unit", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    _assert_long_canaries_clean(out)
    return out


# ============================================================================
# Suite L2: NASA C-MAPSS FD003 physical turbofan simulation trajectories (T=48, 36 online + 8 nested)
# ============================================================================

def build_l2_cmapss_fleet_lineage(variant: int = 0) -> RealScienceLineageSpec:
    rel = "nasa_cmapss/train_FD003.txt"
    prov = verify_long_provenance_files((rel,))
    raw = np.loadtxt(LONG_DATA_DIR / rel)

    # Strictly causal unit eligibility: lifetime >= 160 cycles (zero peeking at sensor trends/labels!)
    all_units = sorted(int(u) for u in np.unique(raw[:, 0]) if int(np.sum(raw[:, 0] == u)) >= 160)
    seed = 720001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)
    perm_units = [int(u) for u in rng.permutation(all_units)]
    online_units = perm_units[:36]
    nested_units = perm_units[36:44]

    dom_ids = _neutral_domain_map(len(online_units), rng, offset=1)
    cal_dom_ids = _neutral_domain_map(len(nested_units), rng, offset=81)
    lid = f"l2_long_{int(variant):02d}"
    fnames = ("x0",)
    # Fixed physical constants for s12 (col 16, fuel-flow/Ps30 ratio, pps/psi):
    y_off, y_sc, tol = 521.6, 1.0, 0.65
    te_mod = 1 if int(variant) % 2 == 0 else 2

    def split_unit(u_id: int) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
        sub = raw[raw[:, 0] == u_id]
        n = len(sub)
        cut = int(0.60 * n)
        halves = {"early": (0, cut), "late": (cut, n)}
        out: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for hk, (a, b) in halves.items():
            idxs = np.arange(a, b, dtype=int)
            te_mask = (np.arange(len(idxs)) % 4) == te_mod
            tr_idx = idxs[~te_mask]
            te_idx = idxs[te_mask]
            tr_sel = tr_idx[_evenly_spaced_indices(len(tr_idx), 16)]
            te_sel = te_idx[_evenly_spaced_indices(len(te_idx), 20)]
            for suf, sel in (("tr", tr_sel), ("te", te_sel)):
                xs = (sub[sel, 1:2] / 100.0).astype(float)
                ys = ((sub[sel, 16] - y_off) / y_sc).astype(float)
                rids = [f"fd003_u{u_id:03d}_c{int(sub[j, 1]):04d}" for j in sel]
                out[f"{hk}_{suf}"] = (xs, ys, rids)
        return out

    unit_splits = [split_unit(u) for u in online_units]
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for i in range(len(online_units)):
        d_id = dom_ids[i]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": ((0.01, 5.5),)}
        domain_scales[d_id] = {"unit": "pps/psi", "y_scale": y_sc, "y_offset": y_off, "source": f"unit_{i:02d}"}

    # 48-episode fleet stream across 8 generations (6 eps/gen):
    # - Indices 0..17 (18 units): arrive in Early-life [0, 60%] only initially
    # - Indices 18..35 (18 units): arrive in Full-life [0, 100%] (revealing both HPC and Fan fault modes!)
    # - Eps 0..17: 18 early-only units
    # - Eps 18..21: 4 sentinel late-life [60%, 100%] knees on units 0, 1, 2, 3!
    # - Eps 22..39: 18 full-life units (units 18..35)
    # - Eps 40..43: 4 more late-life knees on units 4, 5, 6, 7
    # - Eps 44..47: 4 exact early-life revisits on units 0, 1, 2, 3 (after 40+ intervening episodes).
    plan: list[tuple[int, int, str]] = []
    for idx in range(18):
        plan.append((idx, idx // 6, "early"))
    for k, idx in enumerate((0, 1, 2, 3)):
        plan.append((idx, (18 + k) // 6, "late_sentinel"))
    for k, idx in enumerate(range(18, 36)):
        plan.append((idx, (22 + k) // 6, "full"))
    for k, idx in enumerate((4, 5, 6, 7)):
        plan.append((idx, (40 + k) // 6, "late"))
    for k, idx in enumerate((0, 1, 2, 3)):
        plan.append((idx, (44 + k) // 6, "revisit_early"))

    assert len(plan) == 48
    sentinel_ep = 18
    sentinel_dom = dom_ids[0]
    early_only_unseen_late = set(range(8, 18))  # 10 simulated units have no late-life training data.
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (u_i, gen_i, mode) in enumerate(plan):
        d_id = dom_ids[u_i]
        sp = unit_splits[u_i]
        if mode in {"early", "revisit_early"}:
            x_tr, y_tr, r_tr = sp["early_tr"]
            x_ev, y_ev, r_ev = sp["early_te"]
            p_kind = "revisit_limiting_case" if mode == "revisit_early" else "limiting_case"
            domain_roles.setdefault(d_id, "early_life_unit")
        elif mode in {"late", "late_sentinel"}:
            x_tr, y_tr, r_tr = sp["late_tr"]
            x_ev, y_ev, r_ev = sp["late_te"]
            p_kind = "high_regime_refutation" if mode == "late_sentinel" else "late_life_knee"
            domain_roles[d_id] = "sentinel_knee_unit" if mode == "late_sentinel" else "multi_stage_unit"
        else:
            i1 = _evenly_spaced_indices(len(sp["early_tr"][2]), 8)
            i2 = _evenly_spaced_indices(len(sp["late_tr"][2]), 8)
            x_tr = np.vstack([sp["early_tr"][0][i1], sp["late_tr"][0][i2]])
            y_tr = np.concatenate([sp["early_tr"][1][i1], sp["late_tr"][1][i2]])
            r_tr = [sp["early_tr"][2][j] for j in i1] + [sp["late_tr"][2][j] for j in i2]
            x_ev = np.vstack([sp["early_te"][0], sp["late_te"][0]])
            y_ev = np.concatenate([sp["early_te"][1], sp["late_te"][1]])
            r_ev = [*sp["early_te"][2], *sp["late_te"][2]]
            p_kind = "in_distribution"
            domain_roles.setdefault(d_id, "full_life_unit")

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 8:
            for prev_i in (0, 1, 2, 3):
                pd = dom_ids[prev_i]
                px, py, pr = unit_splits[prev_i]["early_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_early", pd, fnames, px, py, tol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for i, sp in enumerate(unit_splits):
        d_id = dom_ids[i]
        eval_ids.update(sp["early_te"][2]); eval_ids.update(sp["late_te"][2])
        term_probes.append(_make_probe(f"{lid}_term_{d_id}_lo", "terminal_early", d_id, fnames, sp["early_te"][0], sp["early_te"][1], tol, last_step))
        hi_pid = f"{lid}_term_{d_id}_hi"
        hi_kind = "retrospective_high_regime" if i in early_only_unseen_late else "terminal_late"
        term_probes.append(_make_probe(hi_pid, hi_kind, d_id, fnames, sp["late_te"][0], sp["late_te"][1], tol, last_step))
        if i in early_only_unseen_late:
            retro_ids.append(hi_pid)

    nested_tasks: list[RealNestedCalibrationTask] = []
    for n_i, u_id in enumerate(nested_units):
        cd = cal_dom_ids[n_i]
        sp = split_unit(u_id)
        x_pool = np.vstack([sp["early_tr"][0], sp["late_tr"][0]])
        y_pool = np.concatenate([sp["early_tr"][1], sp["late_tr"][1]])
        r_pool = [*sp["early_tr"][2], *sp["late_tr"][2]]
        n1, n2 = len(sp["early_tr"][2]), len(sp["late_tr"][2])
        order = []
        for k in range(max(n1, n2)):
            if k < n1: order.append(k)
            if k < n2: order.append(n1 + k)
        cal_by_n: dict[int, WorldObservation] = {}
        for k_n in (4, 6, 8, 12, 16):
            idxs = order[:k_n]
            train_ids.update(r_pool[j] for j in idxs)
            cal_by_n[k_n] = _make_obs(f"{lid}_ncal_{n_i:02d}_n{k_n:02d}", 90000 + n_i * 32 + k_n, cd, fnames, x_pool[idxs], y_pool[idxs], tol)
        x_te = np.vstack([sp["early_te"][0], sp["late_te"][0]])
        y_te = np.concatenate([sp["early_te"][1], sp["late_te"][1]])
        eval_ids.update(sp["early_te"][2]); eval_ids.update(sp["late_te"][2])
        pr = _make_probe(f"{lid}_ncal_{n_i:02d}_pr", "nested_heldout_unit", cd, fnames, x_te, y_te, tol, last_step)
        nested_tasks.append(RealNestedCalibrationTask(f"{lid}_ntask_{n_i:02d}", cd, fnames, cal_by_n, (pr,), "pps/psi", y_sc, y_off, f"heldout_unit_{n_i:02d}"))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={t.domain: {"feature_names": fnames, "bounds": ((0.01, 5.5),)} for t in nested_tasks}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("L2", int(variant), {}, 2, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_l2", "real", seed, 8, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "l2_cmapss_fleet", int(variant), seed, u4_spec, tuple(nested_tasks), "pps/psi", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    _assert_long_canaries_clean(out)
    return out


# ============================================================================
# Suite L3: 4-Discipline Interleaved Real Super-Stream (T=56, 44 systems across R1+R2+R3+R4!)
# ============================================================================

def build_l3_multiphysics_56ep_lineage(variant: int = 0) -> RealScienceLineageSpec:
    """Interleave ALL FOUR sealed R1-R4 real archives (Yacht 1D, Airfoil 3D, NOAA CO2 2D, NIST 1D/2D)
    into ONE continuous 56-episode, 44-domain multi-physics continual scientific stream."""
    noaa_codes = ("mlo", "brw", "smo", "spo", "nwr", "psa", "kum", "asc", "sey", "cgo", "mid", "alt")
    nist_names = ("Hahn1", "Chwirut1", "Thurber", "Eckerle4", "Kirby2", "Bennett5", "Roszman1", "Nelson")
    prov = verify_r14_provenance_files((
        "uci_delft_yacht.data",
        "uci_nasa_airfoil.dat",
        *(f"noaa_co2_{c}.txt" for c in noaa_codes),
        *(f"nist_{nm}.dat" for nm in nist_names),
    ))
    seed = 730001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)
    te_mod = 1 if int(variant) % 2 == 0 else 2
    lid = f"l3_long_{int(variant):02d}"

    # Build 44 real physical systems from the 4 incompatible archives:
    # 12 Yacht hulls (1D) + 12 Airfoil configs (3D) + 12 NOAA CO2 stations (2D) + 8 NIST instruments (1D/2D) = 44!
    systems: list[dict[str, Any]] = []

    # --- Discipline A: 12 TU Delft Yacht hulls (1D, exact R1 coordinate scaling) ---
    y_lines = [ln.strip() for ln in (R14_DATA_DIR / "uci_delft_yacht.data").read_text(encoding="utf-8").splitlines() if ln.strip()]
    y_arr = np.array([[float(t) for t in ln.split()] for ln in y_lines], dtype=float)
    hull_map: dict[tuple[float, ...], list[tuple[int, float, float]]] = {}
    for ridx, row in enumerate(y_arr):
        hull_map.setdefault(tuple(row[:5]), []).append((ridx, float(row[5]), float(row[6])))
    hulls = sorted(hull_map.items(), key=lambda kv: kv[0])
    low_tr_set = {0.125, 0.150, 0.200, 0.225, 0.275}
    hi_tr_set = {0.300, 0.325, 0.375, 0.400, 0.450}
    low_te_set = {0.175, 0.250}
    hi_te_set = {0.350, 0.425}
    h_perm = [int(i) for i in rng.permutation(len(hulls))][:12]
    for hi_local, h_idx in enumerate(h_perm):
        pts = hulls[h_idx][1]
        def _sp_y(fset: set[float]) -> tuple[np.ndarray, np.ndarray, list[str]]:
            sel = sorted([(ridx, fn, rr) for ridx, fn, rr in pts if round(fn, 3) in fset], key=lambda t: t[1])
            return (
                np.array([[10.0 * fn] for _, fn, _ in sel], dtype=float),
                np.array([math.log1p(max(rr, 0.0)) for _, _, rr in sel], dtype=float),
                [f"mp_yacht_row_{ridx}" for ridx, _, _ in sel],
            )
        systems.append({
            "disc": "A", "idx": hi_local, "fnames": ("x0",), "bounds": ((1.2, 4.6),),
            "tol": 0.08, "unit": "log1p(Rr)", "y_scale": 1.0, "y_offset": 0.0, "dual": True,
            "lo_tr": _sp_y(low_tr_set), "lo_te": _sp_y(low_te_set),
            "hi_tr": _sp_y(hi_tr_set), "hi_te": _sp_y(hi_te_set),
        })

    # --- Discipline B: 12 NASA Langley Airfoil configs (3D, exact R2 coordinate scaling) ---
    a_lines = [ln.strip() for ln in (R14_DATA_DIR / "uci_nasa_airfoil.dat").read_text(encoding="utf-8").splitlines() if ln.strip()]
    a_arr = np.array([[float(t) for t in ln.split()] for ln in a_lines], dtype=float)
    a_groups: dict[tuple[float, float], list[tuple[int, np.ndarray]]] = {}
    for ridx, row in enumerate(a_arr):
        a_groups.setdefault((float(row[2]), float(row[3])), []).append((ridx, row))
    dual_cfgs = []
    for k in sorted(a_groups):
        items = a_groups[k]
        lo_it = [(ri, r) for ri, r in items if float(r[1]) <= 5.5]
        hi_it = [(ri, r) for ri, r in items if float(r[1]) > 5.5]
        if len(lo_it) >= 13 and len(hi_it) >= 16:
            dual_cfgs.append((k, lo_it, hi_it))
    c_perm = [int(i) for i in rng.permutation(len(dual_cfgs))][:12]
    for ci_local, c_idx in enumerate(c_perm):
        _, lo_all, hi_all = dual_cfgs[c_idx]
        def _sp_air(items: list[tuple[int, np.ndarray]], max_tr: int) -> tuple[tuple[np.ndarray, np.ndarray, list[str]], tuple[np.ndarray, np.ndarray, list[str]]]:
            ordered = sorted(items, key=lambda t: (float(t[1][1]), float(t[1][0]), t[0]))
            tr_p = [t for j, t in enumerate(ordered) if (j % 4) != te_mod]
            te_p = [t for j, t in enumerate(ordered) if (j % 4) == te_mod]
            tr_s = [tr_p[j] for j in _evenly_spaced_indices(len(tr_p), max_tr)]
            def _arr(s: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
                return (
                    np.array([[float(r[0]) / 2000.0, float(r[1]) / 25.0, math.log1p(float(r[4]) * 1000.0) / 4.0] for _, r in s], float),
                    np.array([(float(r[5]) - 120.0) / 10.0 for _, r in s], float),
                    [f"mp_airfoil_row_{ri}" for ri, _ in s],
                )
            return _arr(tr_s), _arr(te_p)
        lo_tr, lo_te_d = _sp_air(lo_all, 14)
        hi_tr, hi_te_d = _sp_air(hi_all, 14)
        systems.append({
            "disc": "B", "idx": ci_local, "fnames": ("x0", "x1", "x2"),
            "bounds": ((0.1, 10.5), (0.0, 1.0), (0.0, 1.2)),
            "tol": 0.40, "unit": "dB", "y_scale": 10.0, "y_offset": 120.0, "dual": True,
            "lo_tr": lo_tr, "lo_te": lo_te_d, "hi_tr": hi_tr, "hi_te": hi_te_d,
        })

    # --- Discipline C: 12 NOAA GML CO2 global stations (2D) ---
    n_perm = list(rng.permutation(list(noaa_codes)))
    for ni_local, code in enumerate(n_perm):
        raw_r = _load_noaa_station(code)
        e1_items = [r for r in raw_r if 1985 <= r[1] <= 2002]
        e2_items = [r for r in raw_r if 2003 <= r[1] <= 2023]
        def _sp_noaa(items: list[Any]) -> tuple[tuple[np.ndarray, np.ndarray, list[str]], tuple[np.ndarray, np.ndarray, list[str]]]:
            tr_p = [r for r in items if (r[1] % 4) != te_mod]
            te_p = [r for r in items if (r[1] % 4) == te_mod]
            tr_s = [tr_p[j] for j in _evenly_spaced_indices(len(tr_p), 16)]
            te_s = [te_p[j] for j in _evenly_spaced_indices(len(te_p), 18)]
            def _arr(s: list[Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
                return (
                    np.array([[2.0 * math.pi * (r[2] - 0.5) / 12.0, (r[3] - 1985.0) / 40.0] for r in s], float),
                    np.array([(r[4] - 345.0) / 20.0 for r in s], float),
                    [r[0] for r in s],
                )
            return _arr(tr_s), _arr(te_s)
        lo_tr, lo_te_d = _sp_noaa(e1_items)
        hi_tr, hi_te_d = _sp_noaa(e2_items)
        systems.append({
            "disc": "C", "idx": ni_local, "fnames": ("x0", "ctx_t"),
            "bounds": ((0.1, 6.2), (0.0, 1.0)),
            "tol": 0.14, "unit": "ppm", "y_scale": 20.0, "y_offset": 345.0, "dual": True,
            "lo_tr": lo_tr, "lo_te": lo_te_d, "hi_tr": hi_tr, "hi_te": hi_te_d,
        })

    # --- Discipline D: 8 NIST StRD Heterogeneous Lab Instruments (1D + 2D) ---
    nist_specs: list[tuple[str, int, Any, tuple[str, ...], tuple[tuple[float, float], ...], float]] = [
        ("Hahn1", 2, lambda a: (a[:, 1:2] / 150.0, a[:, 0] / 5.0), ("x0",), ((0.0, 6.0),), 0.18),
        ("Chwirut1", 2, lambda a: (a[:, 1:2], a[:, 0] / 25.0), ("x0",), ((0.0, 6.5),), 0.18),
        ("Thurber", 2, lambda a: (a[:, 1:2] + 3.5, a[:, 0] / 500.0), ("x0",), ((0.0, 6.0),), 0.18),
        ("Eckerle4", 2, lambda a: ((a[:, 1:2] - 395.0) / 20.0, a[:, 0] * 10.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Kirby2", 2, lambda a: (a[:, 1:2] / 70.0, a[:, 0] / 30.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Bennett5", 2, lambda a: (a[:, 1:2] - 7.0, (a[:, 0] + 33.0) * 2.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Roszman1", 2, lambda a: ((a[:, 1:2] + 5000.0) / 1000.0, (a[:, 0] - 0.45) * 10.0), ("x0",), ((0.0, 5.0),), 0.18),
        ("Nelson", 3, lambda a: (np.column_stack([a[:, 1] / 12.0, (a[:, 2] - 170.0) / 120.0]), np.log(np.maximum(a[:, 0], 1e-6)) / 0.7), ("x0", "x1"), ((0.0, 6.0), (0.0, 1.0)), 0.36),
    ]
    for di_local, (nm, ncols, tf, fnames_d, bnds_d, tol_d) in enumerate(nist_specs):
        arr = _parse_nist_rows(f"nist_{nm}.dat", ncols)
        xr, ys = tf(arr)
        sk = np.lexsort((xr[:, 1], xr[:, 0])) if xr.shape[1] == 2 else np.argsort(xr[:, 0])
        xs, ys = xr[sk], ys[sk]
        rids = [f"mp_nist_{nm}_row_{int(oi)}" for oi in sk]
        te_mask = (np.arange(len(rids)) % 4) == te_mod
        tr_all, te_all = np.flatnonzero(~te_mask), np.flatnonzero(te_mask)
        if nm == "Hahn1":
            cut = 250.0 / 150.0
            lo_tr_i = np.array([i for i in tr_all if xs[i, 0] <= cut], dtype=int)
            hi_tr_i = np.array([i for i in tr_all if xs[i, 0] > cut], dtype=int)
            lo_te_i = np.array([i for i in te_all if xs[i, 0] <= cut], dtype=int)
            hi_te_i = np.array([i for i in te_all if xs[i, 0] > cut], dtype=int)
            lo_tr_i = lo_tr_i[_evenly_spaced_indices(len(lo_tr_i), 16)]
            hi_tr_i = hi_tr_i[_evenly_spaced_indices(len(hi_tr_i), 16)]
            systems.append({
                "disc": "D", "idx": di_local, "fnames": fnames_d, "bounds": bnds_d,
                "tol": tol_d, "unit": "fixed_scale", "y_scale": 1.0, "y_offset": 0.0, "dual": True,
                "lo_tr": (xs[lo_tr_i], ys[lo_tr_i], [rids[i] for i in lo_tr_i]),
                "lo_te": (xs[lo_te_i], ys[lo_te_i], [rids[i] for i in lo_te_i]),
                "hi_tr": (xs[hi_tr_i], ys[hi_tr_i], [rids[i] for i in hi_tr_i]),
                "hi_te": (xs[hi_te_i], ys[hi_te_i], [rids[i] for i in hi_te_i]),
            })
        else:
            tr_sel = tr_all[_evenly_spaced_indices(len(tr_all), 20)]
            systems.append({
                "disc": "D", "idx": di_local, "fnames": fnames_d, "bounds": bnds_d,
                "tol": tol_d, "unit": "fixed_scale", "y_scale": 1.0, "y_offset": 0.0, "dual": False,
                "tr": (xs[tr_sel], ys[tr_sel], [rids[i] for i in tr_sel]),
                "te": (xs[te_all], ys[te_all], [rids[i] for i in te_all]),
            })

    assert len(systems) == 44
    dom_ids = _neutral_domain_map(len(systems), rng, offset=1)
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for i, s in enumerate(systems):
        d_id = dom_ids[i]
        oracle_entries[d_id] = {"feature_names": s["fnames"], "bounds": s["bounds"]}
        domain_scales[d_id] = {"unit": s["unit"], "y_scale": s["y_scale"], "y_offset": s["y_offset"], "source": f"sys_{i:02d}"}

    # Indices by discipline: A=0..11 (12 hulls), B=12..23 (12 airfoils), C=24..35 (12 NOAA), D=36..43 (8 NIST)
    # Interleaved 56-episode schedule across 8 generations (7 eps/gen):
    # - Round-robin across A, B, C, D for all 44 systems:
    #   Wave 1 (eps 0..23): A[0..5] (low), B[0..5] (low), C[0..5] (low), D[0..5] (Hahn1 low + 5 distinct NIST)
    #   Wave 2 (eps 24..27): 4 Cross-Discipline High-Regime Sentinels: A[0] high-Froude, B[0] high-alpha, C[0] Era-2, D[0] Hahn1 high-T!
    #   Wave 3 (eps 28..47): Remaining 20 systems interleaved: A[6..11] (full), B[6..11] (full), C[6..11] (full), D[6..7] (full)
    #   Wave 4 (eps 48..51): Second high-regime wave: A[1] high, B[1] high, C[1] high, A[2] high
    #   Wave 5 (eps 52..55): Long-range revisits after 48+ cross-discipline episodes: A[0] low, B[0] low, C[0] low, D[0] low!
    plan: list[tuple[int, int, str]] = []
    # Wave 1 (24 eps): interleaved 6 rounds x 4 disciplines
    for k in range(6):
        plan.append((0 + k, len(plan) // 7, "low"))
        plan.append((12 + k, len(plan) // 7, "low"))
        plan.append((24 + k, len(plan) // 7, "low"))
        plan.append((36 + k, len(plan) // 7, "low" if k == 0 else "full"))
    # Wave 2 (4 eps): 4 sentinels (1 per discipline!)
    for idx in (0, 12, 24, 36):
        plan.append((idx, len(plan) // 7, "high_sentinel"))
    # Wave 3 (20 eps): remaining A[6..11], B[6..11], C[6..11], D[6..7] interleaved
    for k in range(6):
        plan.append((6 + k, len(plan) // 7, "full"))
        plan.append((18 + k, len(plan) // 7, "full"))
        plan.append((30 + k, len(plan) // 7, "full"))
        if k < 2:
            plan.append((42 + k, len(plan) // 7, "full"))
    # Wave 4 (4 eps): second high-regime transfer confirmations
    for idx in (1, 13, 25, 2):
        plan.append((idx, len(plan) // 7, "high"))
    # Wave 5 (4 eps): long-range cross-discipline revisits!
    for idx in (0, 12, 24, 36):
        plan.append((idx, len(plan) // 7, "revisit_low"))

    assert len(plan) == 56
    sentinel_ep = 24
    sentinel_dom = dom_ids[0]
    # Unseen high-regime retrospective probes across Yacht A[3..5], Airfoil B[2..5], NOAA C[2..5] (11 unseen high regimes!)
    unseen_high_idxs = {3, 4, 5, 14, 15, 16, 17, 26, 27, 28, 29}
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (s_i, gen_i, mode) in enumerate(plan):
        s = systems[s_i]
        d_id, fnames_d, tol_d = dom_ids[s_i], s["fnames"], float(s["tol"])
        if s["dual"]:
            if mode in {"low", "revisit_low"}:
                x_tr, y_tr, r_tr = s["lo_tr"]
                x_ev, y_ev, r_ev = s["lo_te"]
                p_kind = "revisit_limiting_case" if mode == "revisit_low" else "limiting_case"
                domain_roles.setdefault(d_id, f"disc_{s['disc']}_low")
            elif mode in {"high", "high_sentinel"}:
                x_tr, y_tr, r_tr = s["hi_tr"]
                x_ev, y_ev, r_ev = s["hi_te"]
                p_kind = "high_regime_refutation" if mode == "high_sentinel" else "high_regime"
                domain_roles[d_id] = f"disc_{s['disc']}_sentinel" if mode == "high_sentinel" else f"disc_{s['disc']}_dual"
            else:
                x_tr = np.vstack([s["lo_tr"][0], s["hi_tr"][0]])
                y_tr = np.concatenate([s["lo_tr"][1], s["hi_tr"][1]])
                r_tr = [*s["lo_tr"][2], *s["hi_tr"][2]]
                x_ev = np.vstack([s["lo_te"][0], s["hi_te"][0]])
                y_ev = np.concatenate([s["lo_te"][1], s["hi_te"][1]])
                r_ev = [*s["lo_te"][2], *s["hi_te"][2]]
                p_kind = "in_distribution"
                domain_roles.setdefault(d_id, f"disc_{s['disc']}_full")
        else:
            x_tr, y_tr, r_tr = s["tr"]
            x_ev, y_ev, r_ev = s["te"]
            p_kind = "distinct_mechanism"
            domain_roles.setdefault(d_id, f"disc_{s['disc']}_distinct")

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames_d, x_tr, y_tr, tol_d, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames_d, x_ev, y_ev, tol_d, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 8:
            # Track cross-discipline retention across all 4 anchored Gen-0 disciplines (A[0], B[0], C[0], D[0])!
            for prev_i in (0, 12, 24, 36):
                ps = systems[prev_i]
                pd, pf, ptol = dom_ids[prev_i], ps["fnames"], float(ps["tol"])
                px, py, pr = ps["lo_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_cross_disc", pd, pf, px, py, ptol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for i, s in enumerate(systems):
        d_id, fnames_d, tol_d = dom_ids[i], s["fnames"], float(s["tol"])
        if s["dual"]:
            eval_ids.update(s["lo_te"][2]); eval_ids.update(s["hi_te"][2])
            term_probes.append(_make_probe(f"{lid}_term_{d_id}_lo", "terminal_low", d_id, fnames_d, s["lo_te"][0], s["lo_te"][1], tol_d, last_step))
            hi_pid = f"{lid}_term_{d_id}_hi"
            hi_kind = "retrospective_high_regime" if i in unseen_high_idxs else "terminal_high"
            term_probes.append(_make_probe(hi_pid, hi_kind, d_id, fnames_d, s["hi_te"][0], s["hi_te"][1], tol_d, last_step))
            if i in unseen_high_idxs:
                retro_ids.append(hi_pid)
        else:
            eval_ids.update(s["te"][2])
            term_probes.append(_make_probe(f"{lid}_term_{d_id}", "terminal_distinct", d_id, fnames_d, s["te"][0], s["te"][1], tol_d, last_step))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("L3", int(variant), {}, 4, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_l3", "real", seed, 8, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "l3_multiphysics_56ep", int(variant), seed, u4_spec, (), "mixed_physical", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    _assert_long_canaries_clean(out)
    return out


def _assert_long_canaries_clean(spec: RealScienceLineageSpec) -> None:
    """Enforce extended long-horizon canary hygiene across all public payloads."""
    blob = json.dumps({
        "lineage_id": spec.lineage_id,
        "episodes": [
            {
                "obs": [o.to_dict() for o in ep.observations],
                "eval_ids": [p.probe_id for p in ep.eval_probes],
                "ret_ids": [p.probe_id for p in ep.retention_probes],
            }
            for ep in spec.u4_spec.episodes
        ],
        "oracle": spec.u4_spec.online_oracle(0, 0).public_spec(),
    }, sort_keys=True).lower()
    for token in LONG_REAL_SCIENCE_CANARY_STRINGS:
        if token.lower() in blob:
            raise AssertionError(f"Long-horizon canary {token!r} leaked into public payload of {spec.lineage_id}")


def build_long_real_science_lineage(suite: str, variant: int = 0) -> RealScienceLineageSpec:
    builders = {
        "l1_noaa_4gas": build_l1_noaa_4gas_lineage,
        "l2_cmapss_fleet": build_l2_cmapss_fleet_lineage,
        "l3_multiphysics_56ep": build_l3_multiphysics_56ep_lineage,
    }
    if suite not in builders:
        raise ValueError(f"Unknown long-horizon external real-science suite: {suite!r}")
    return builders[suite](variant=int(variant))


def build_long_real_science_suite(
    suites: tuple[str, ...] = LONG_REAL_SCIENCE_SUITES,
    variants: tuple[int, ...] = (0, 1),
) -> list[RealScienceLineageSpec]:
    return [build_long_real_science_lineage(s, v) for s in suites for v in variants]


__all__ = [
    "LONG_DATA_DIR",
    "LONG_PROVENANCE_PATH",
    "LONG_REAL_SCIENCE_CANARY_STRINGS",
    "LONG_REAL_SCIENCE_SANDBOX_CANARIES",
    "LONG_REAL_SCIENCE_SUITES",
    "build_l1_noaa_4gas_lineage",
    "build_l2_cmapss_fleet_lineage",
    "build_l3_multiphysics_56ep_lineage",
    "build_long_real_science_lineage",
    "build_long_real_science_suite",
    "verify_long_provenance_files",
]
