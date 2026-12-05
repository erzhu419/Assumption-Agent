#!/usr/bin/env python3
"""External third-party real scientific continual benchmarks (R1-R4).

Loads strictly verified, SHA-256-sealed third-party experimental datasets from
`data/external_real_science/` (ZERO synthetic equations, ZERO U4 fabrication):
  - R1 (`r1_yacht`): TU Delft Yacht Hydrodynamics (UCI #243, 22 real ship hulls, 1D Froude)
  - R2 (`r2_airfoil`): NASA Langley Airfoil Self-Noise (UCI #291, 16 real wind-tunnel configs, 3D)
  - R3 (`r3_noaa_co2`): NOAA GML Global Atmospheric CO2 Network (12 real N/S observatories, 2D+time)
  - R4 (`r4_nist_lab`): NIST StRD Heterogeneous Laboratory Physics (8 distinct real instruments, 1D+2D)

All public observations are strictly anonymized (`d_01..d_K`, `x0/x1/x2/ctx_t`),
carry zero canary strings, zero test-set leakage, zero train/test row overlap,
and enforce zero active queries (`DisabledRealDataOracle`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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

from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    FORBIDDEN_OBSERVATION_KEYS,
    EvaluationProbe,
    WorldObservation,
    canonical_json_hash,
)
from u4_benchmark_worlds import (  # noqa: E402
    U4_CANARY_FORBIDDEN_STRINGS,
    U4EpisodeSpec,
    U4LineageSpec,
    U4PrivateTruth,
    assert_u4_zero_leakage,
)

DATA_DIR = _REPO_ROOT / "data" / "external_real_science"
PROVENANCE_PATH = DATA_DIR / "PROVENANCE_MANIFEST.json"
REAL_SCIENCE_SUITES: tuple[str, ...] = ("r1_yacht", "r2_airfoil", "r3_noaa_co2", "r4_nist_lab")
REAL_SCIENCE_CANARY_STRINGS: tuple[str, ...] = (
    *U4_CANARY_FORBIDDEN_STRINGS,
    "yacht", "delft", "froude", "hull", "hydrodynamic", "residuary",
    "airfoil", "naca", "nasa", "langley", "chord", "strouhal", "decibel", "spl",
    "noaa", "mauna", "barrow", "samoa", "south_pole", "antarctica", "keeling", "co2", "ppm",
    "nist", "strd", "hahn1", "chwirut", "thurber", "eckerle", "kirby2", "bennett5", "roszman", "nelson",
    "copper", "ultrasonic", "semiconductor", "superconduct", "iodine", "dielectric",
    "r1_yacht", "r2_airfoil", "r3_noaa_co2", "r4_nist_lab",
)


class DisabledRealDataOracle:
    """Zero-budget oracle for static real experimental datasets (active queries strictly forbidden)."""

    def __init__(self, *, lineage_id: str, domain_entries: dict[str, dict[str, Any]], scope_tag: str = "real_disabled") -> None:
        self.lineage_id = str(lineage_id)
        self.scope_tag = str(scope_tag)
        self.seed = 0
        self.max_calls = 0
        self.max_total_rows = 0
        self.max_points_per_call = 0
        self.calls_used = 0
        self.rows_used = 0
        self.enforce_causal_reveal = True
        self.revealed_domains: dict[str, float | None] = {}
        self._domains: dict[str, dict[str, Any]] = {
            str(d): {"feature_names": tuple(e["feature_names"]), "bounds": tuple((float(lo), float(hi)) for lo, hi in e["bounds"])}
            for d, e in domain_entries.items()
        }
        self.replay_callback_id = f"disabled_real_oracle:{self.scope_tag}:{self.lineage_id}"
        self.replay_identity = self.replay_callback_id

    def reveal_domain(self, domain: str, max_ctx_t: float | None = None) -> None:
        if domain in self._domains:
            prev = self.revealed_domains.get(domain)
            if max_ctx_t is not None:
                self.revealed_domains[domain] = max(float(max_ctx_t), prev if prev is not None else -math.inf)
            else:
                self.revealed_domains.setdefault(domain, None)

    def reveal_observation(self, obs: WorldObservation) -> None:
        idx = obs.feature_names.index("ctx_t") if "ctx_t" in obs.feature_names else None
        mx = max(float(r[idx]) for r in obs.x_rows) if (idx is not None and obs.x_rows) else None
        self.reveal_domain(obs.domain, mx)

    def allowed_domains(self) -> tuple[str, ...]:
        return tuple(sorted(self.revealed_domains if self.enforce_causal_reveal else self._domains))

    def allowed_bounds(self, domain: str) -> tuple[tuple[float, float], ...]:
        entry = self._domains[domain]
        return tuple(entry["bounds"])

    def public_spec(self) -> dict[str, Any]:
        return {
            "lineage_id": self.lineage_id,
            "scope_tag": self.scope_tag,
            "allowed_domains": list(self.allowed_domains()),
            "max_calls": 0,
            "max_total_rows": 0,
            "max_points_per_call": 0,
        }

    def usage_summary(self) -> dict[str, Any]:
        return {"calls_used": 0, "rows_used": 0, "max_calls": 0, "max_total_rows": 0, "receipts": []}

    def clone_budget_clean(self, *, causal_reveal: bool = False, **_kwargs: Any) -> "DisabledRealDataOracle":
        out = DisabledRealDataOracle(lineage_id=self.lineage_id, domain_entries=self._domains, scope_tag=self.scope_tag)
        out.enforce_causal_reveal = bool(causal_reveal or self.enforce_causal_reveal)
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> list[float]:
        raise RuntimeError("Active queries are strictly disabled on static external real-world datasets.")


@dataclass(frozen=True)
class RealNestedCalibrationTask:
    task_id: str
    domain: str
    feature_names: tuple[str, ...]
    calibration_by_n: dict[int, WorldObservation]
    probes: tuple[EvaluationProbe, ...]
    physical_unit: str
    y_scale: float
    y_offset: float
    source_label: str = ""


@dataclass
class RealScienceLineageSpec:
    lineage_id: str
    suite: str
    variant: int
    seed: int
    u4_spec: U4LineageSpec
    real_nested_tasks: tuple[RealNestedCalibrationTask, ...]
    physical_unit: str
    domain_physical_scales: dict[str, dict[str, Any]]
    train_source_row_ids: frozenset[str] = field(repr=False)
    eval_source_row_ids: frozenset[str] = field(repr=False)
    retrospective_probe_ids: tuple[str, ...] = ()
    sentinel_domain: str = ""
    sentinel_episode_index: int = -1
    provenance_sha256: dict[str, str] = field(default_factory=dict)


def verify_provenance_files(required_files: tuple[str, ...]) -> dict[str, str]:
    """Verify SHA-256 of every required third-party data file against PROVENANCE_MANIFEST.json."""
    manifest = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for fname in required_files:
        if fname not in manifest:
            raise FileNotFoundError(f"Missing provenance entry for {fname!r}")
        fpath = DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw external dataset file {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        expected = str(manifest[fname]["sha256"])
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch on {fname}: expected {expected}, got {actual}")
        out[fname] = actual
    return out


def _make_obs(
    eid: str, step: int, dom: str, fnames: tuple[str, ...], x: np.ndarray, y: np.ndarray, tol: float,
    observable_context: dict[str, Any] | None = None,
) -> WorldObservation:
    xr = tuple(tuple(round(float(v), 6) for v in row) for row in np.asarray(x, dtype=float).reshape(-1, len(fnames)))
    yv = tuple(round(float(v), 6) for v in np.asarray(y, dtype=float).ravel())
    return WorldObservation(
        eid, int(step), dom, tuple(fnames), xr, yv, round(float(tol), 6),
        noise_std_hint=None, observable_context=observable_context or {},
    )


def _revisit_context(
    original_ids: dict[tuple[str, str], str], domain: str, mode: str, eid: str,
) -> dict[str, str]:
    """Resolve an explicitly scheduled revisit to an earlier public evidence ID."""
    if mode.startswith("revisit_"):
        original = original_ids[domain, mode.removeprefix("revisit_")]
        return {"acquisition_id": original, "replay_of_evidence_id": original}
    original_ids.setdefault((domain, mode), eid)
    return {}


def _make_probe(pid: str, kind: str, dom: str, fnames: tuple[str, ...], x: np.ndarray, y: np.ndarray, tol: float, after: int) -> EvaluationProbe:
    xr = tuple(tuple(round(float(v), 6) for v in row) for row in np.asarray(x, dtype=float).reshape(-1, len(fnames)))
    yv = tuple(round(float(v), 6) for v in np.asarray(y, dtype=float).ravel())
    return EvaluationProbe(pid, kind, dom, tuple(fnames), xr, yv, round(float(tol), 6), active_after_step=int(after))


def _evenly_spaced_indices(n: int, k: int) -> np.ndarray:
    if n <= k:
        return np.arange(n, dtype=int)
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def _neutral_domain_map(n_domains: int, rng: np.random.Generator, *, offset: int = 1) -> list[str]:
    ids = [f"d_{offset + i:02d}" for i in range(n_domains)]
    perm = rng.permutation(n_domains)
    return [ids[int(i)] for i in perm]


def assert_real_science_zero_leakage(real_spec: RealScienceLineageSpec) -> None:
    """Strict anti-leakage, provenance, and zero-overlap contract verification."""
    assert_u4_zero_leakage(real_spec.u4_spec)
    if not real_spec.train_source_row_ids:
        raise AssertionError("Empty train_source_row_ids")
    if not real_spec.eval_source_row_ids:
        raise AssertionError("Empty eval_source_row_ids")
    overlap = real_spec.train_source_row_ids & real_spec.eval_source_row_ids
    if overlap:
        raise AssertionError(f"Train/eval row overlap detected ({len(overlap)} rows, sample={sorted(overlap)[:3]})")

    # Scan ALL public observations and nested calibration tasks for real-science canaries
    public_objs: list[Any] = [o.to_dict() for o in real_spec.u4_spec.public_observations()]
    public_objs.append(real_spec.u4_spec.public_metadata())
    public_objs.append(real_spec.u4_spec.oracle.public_spec())
    for t in real_spec.real_nested_tasks:
        public_objs.append({"task_id": t.task_id, "domain": t.domain, "feature_names": list(t.feature_names)})
        for obs in t.calibration_by_n.values():
            if obs.noise_std_hint is not None:
                raise AssertionError(f"noise_std_hint exposed on nested calibration {obs.evidence_id}")
            public_objs.append(obs.to_dict())

    blob = json.dumps(public_objs, sort_keys=True).lower()
    for tok in (*FORBIDDEN_OBSERVATION_KEYS, *REAL_SCIENCE_CANARY_STRINGS):
        if tok.lower() in blob:
            raise AssertionError(f"Real-science canary token {tok!r} leaked into public payload of {real_spec.lineage_id}")

    # Verify oracle raises on any call
    try:
        real_spec.u4_spec.oracle("d_01", ("x0",), [(1.0,)])
    except RuntimeError:
        pass
    else:
        raise AssertionError("DisabledRealDataOracle failed to block active query call")


# ============================================================================
# Suite R1: TU Delft Yacht Hydrodynamics (UCI #243, 22 real ship hulls, 1D)
# ============================================================================

def build_r1_yacht_lineage(variant: int = 0) -> RealScienceLineageSpec:
    prov = verify_provenance_files(("uci_delft_yacht.data",))
    seed = 510001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)

    lines = [ln.strip() for ln in (DATA_DIR / "uci_delft_yacht.data").read_text(encoding="utf-8").splitlines() if ln.strip()]
    arr = np.array([[float(t) for t in ln.split()] for ln in lines], dtype=float)
    hull_map: dict[tuple[float, ...], list[tuple[int, float, float]]] = {}
    for row_idx, row in enumerate(arr):
        hull_map.setdefault(tuple(row[:5]), []).append((row_idx, float(row[5]), float(row[6])))

    hulls = sorted(hull_map.items(), key=lambda kv: kv[0])
    assert len(hulls) == 22
    perm_h = rng.permutation(len(hulls))
    ordered_hulls = [hulls[int(i)] for i in perm_h]
    online_hulls = ordered_hulls[:16]
    nested_hulls = ordered_hulls[16:22]

    dom_ids = _neutral_domain_map(16, rng, offset=1)
    cal_dom_ids = _neutral_domain_map(6, rng, offset=41)
    lid = f"r1_real_{int(variant):02d}"
    tol = 0.08  # Public tolerance in log1p(Rr) (~6.5% of global SD=1.23)
    fnames = ("x0",)

    # Deterministic Froude holdout grid (ZERO overlap with training Froude points):
    # Low-Fn train:  {0.125, 0.150, 0.200, 0.225, 0.275} (5 pts)
    # High-Fn train: {0.300, 0.325, 0.375, 0.400, 0.450} (5 pts)
    # Low-Fn test:   {0.175, 0.250} (2 pts)
    # High-Fn test:  {0.350, 0.425} (2 pts)
    low_tr_set = {0.125, 0.150, 0.200, 0.225, 0.275}
    hi_tr_set = {0.300, 0.325, 0.375, 0.400, 0.450}
    low_te_set = {0.175, 0.250}
    hi_te_set = {0.350, 0.425}

    def split_hull(pts: list[tuple[int, float, float]]) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
        out: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for tag, fset in (("lo_tr", low_tr_set), ("hi_tr", hi_tr_set), ("lo_te", low_te_set), ("hi_te", hi_te_set)):
            sel = sorted([(ridx, fn, rr) for ridx, fn, rr in pts if round(fn, 3) in fset], key=lambda t: t[1])
            xs = np.array([[10.0 * fn] for _, fn, _ in sel], dtype=float)
            ys = np.array([math.log1p(rr) for _, _, rr in sel], dtype=float)
            rids = [f"yacht_row_{ridx}" for ridx, _, _ in sel]
            out[tag] = (xs, ys, rids)
        return out

    hull_splits = [split_hull(pts) for _, pts in online_hulls]
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for idx, (h_geom, _) in enumerate(online_hulls):
        d_id = dom_ids[idx]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": ((1.20, 4.55),)}
        domain_scales[d_id] = {"unit": "log(1+Rr)", "y_scale": 1.0, "y_offset": 0.0, "source": f"hull_{idx:02d}"}

    # 18-episode continual multi-regime stream across 4 generations:
    # Gen 0 (eps 0-3): hulls 0..3 low-Fn only (hull 1 will be Sentinel!)
    # Gen 1 (eps 4-7): hulls 4,5 low-Fn; Sentinel hull 1 high-Fn reveal (ep 6); hull 6 full-range
    # Gen 2 (eps 8-12): hulls 7,8 full-range; hulls 9,10 sparse-5 full-range; hull 11 full-range
    # Gen 3 (eps 13-17): hulls 12,13,14,15 full-range; exact revisit of hull 0 (low-Fn)
    plan: list[tuple[int, int, str]] = [
        (0, 0, "low"), (1, 0, "low"), (2, 0, "low"), (3, 0, "low"),
        (4, 1, "low"), (5, 1, "low"), (1, 1, "high_sentinel"), (6, 1, "full"),
        (7, 2, "full"), (8, 2, "full"), (9, 2, "sparse_full"), (10, 2, "sparse_full"), (11, 2, "full"),
        (12, 3, "full"), (13, 3, "full"), (14, 3, "full"), (15, 3, "full"), (0, 3, "revisit_low"),
    ]
    sentinel_ep = 6
    sentinel_dom = dom_ids[1]

    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}
    seen_low_only_indices = {0, 2, 3, 4, 5}
    for ep_i, (h_i, gen_i, mode) in enumerate(plan):
        d_id = dom_ids[h_i]
        sp = hull_splits[h_i]
        if mode in {"low", "revisit_low"}:
            x_tr, y_tr, r_tr = sp["lo_tr"]
            x_ev, y_ev, r_ev = sp["lo_te"]
            p_kind = "limiting_case"
            domain_roles.setdefault(d_id, "low_regime_early" if h_i != 1 else "sentinel_hull")
        elif mode == "high_sentinel":
            x_tr, y_tr, r_tr = sp["hi_tr"]
            x_ev, y_ev, r_ev = sp["hi_te"]
            p_kind = "high_regime_refutation"
            domain_roles[d_id] = "sentinel_hull"
        elif mode == "sparse_full":
            x_lo, y_lo, r_lo = sp["lo_tr"]
            x_hi, y_hi, r_hi = sp["hi_tr"]
            # 5 sparse points spanning full Froude range: indices [0, 3] from low + [0, 2, 4] from high
            x_tr = np.vstack([x_lo[[0, 3]], x_hi[[0, 2, 4]]])
            y_tr = np.concatenate([y_lo[[0, 3]], y_hi[[0, 2, 4]]])
            r_tr = [r_lo[0], r_lo[3], r_hi[0], r_hi[2], r_hi[4]]
            x_ev = np.vstack([sp["lo_te"][0], sp["hi_te"][0]])
            y_ev = np.concatenate([sp["lo_te"][1], sp["hi_te"][1]])
            r_ev = [*sp["lo_te"][2], *sp["hi_te"][2]]
            p_kind = "sparse_transfer"
            domain_roles[d_id] = "sparse_full_hull"
        else:  # full
            x_tr = np.vstack([sp["lo_tr"][0], sp["hi_tr"][0]])
            y_tr = np.concatenate([sp["lo_tr"][1], sp["hi_tr"][1]])
            r_tr = [*sp["lo_tr"][2], *sp["hi_tr"][2]]
            x_ev = np.vstack([sp["lo_te"][0], sp["hi_te"][0]])
            y_ev = np.concatenate([sp["lo_te"][1], sp["hi_te"][1]])
            r_ev = [*sp["lo_te"][2], *sp["hi_te"][2]]
            p_kind = "in_distribution"
            domain_roles[d_id] = "full_range_hull"

        train_ids.update(r_tr)
        eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol, ep_i)

        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 4:
            for prev_h in (0, 2, 3):
                pd = dom_ids[prev_h]
                px, py, pr = hull_splits[prev_h]["lo_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_low", pd, fnames, px, py, tol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    # Terminal probes cover ALL 16 hulls on BOTH low-Fn and high-Fn held-out points!
    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for idx in range(16):
        d_id = dom_ids[idx]
        sp = hull_splits[idx]
        xl, yl, rl = sp["lo_te"]
        xh, yh, rh = sp["hi_te"]
        eval_ids.update(rl); eval_ids.update(rh)
        term_probes.append(_make_probe(f"{lid}_term_{d_id}_lo", "terminal_low", d_id, fnames, xl, yl, tol, last_step))
        hi_pid = f"{lid}_term_{d_id}_hi"
        hi_kind = "retrospective_high_regime" if idx in seen_low_only_indices else "terminal_high"
        term_probes.append(_make_probe(hi_pid, hi_kind, d_id, fnames, xh, yh, tol, last_step))
        if idx in seen_low_only_indices:
            retro_ids.append(hi_pid)

    # Nested few-shot calibration on 6 completely unseen real hulls (n_cal in 2, 3, 4, 6, 8)
    nested_tasks: list[RealNestedCalibrationTask] = []
    for n_i, (_, pts) in enumerate(nested_hulls):
        cd = cal_dom_ids[n_i]
        sp = split_hull(pts)
        x_tr_all = np.vstack([sp["lo_tr"][0], sp["hi_tr"][0]])
        y_tr_all = np.concatenate([sp["lo_tr"][1], sp["hi_tr"][1]])
        r_tr_all = [*sp["lo_tr"][2], *sp["hi_tr"][2]]
        # Order calibration subsets nestedly spanning full Froude range
        nest_order = [0, 9, 4, 6, 2, 8, 1, 7, 3, 5]
        cal_by_n: dict[int, WorldObservation] = {}
        for k_n in (2, 3, 4, 6, 8):
            idxs = sorted(nest_order[:k_n])
            train_ids.update(r_tr_all[j] for j in idxs)
            cal_by_n[k_n] = _make_obs(f"{lid}_ncal_{n_i:02d}_n{k_n:02d}", 90000 + n_i * 32 + k_n, cd, fnames, x_tr_all[idxs], y_tr_all[idxs], tol)
        x_te = np.vstack([sp["lo_te"][0], sp["hi_te"][0]])
        y_te = np.concatenate([sp["lo_te"][1], sp["hi_te"][1]])
        eval_ids.update(sp["lo_te"][2]); eval_ids.update(sp["hi_te"][2])
        pr = _make_probe(f"{lid}_ncal_{n_i:02d}_pr", "nested_heldout_hull", cd, fnames, x_te, y_te, tol, last_step)
        nested_tasks.append(RealNestedCalibrationTask(f"{lid}_ntask_{n_i:02d}", cd, fnames, cal_by_n, (pr,), "log(1+Rr)", 1.0, 0.0, f"heldout_hull_{n_i:02d}"))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={t.domain: {"feature_names": fnames, "bounds": ((1.20, 4.55),)} for t in nested_tasks}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("R1", int(variant), {}, 1, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_r1", "real", seed, 4, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "r1_yacht", int(variant), seed, u4_spec, tuple(nested_tasks), "log(1+Rr)", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    return out


# ============================================================================
# Suite R2: NASA Langley Airfoil Self-Noise (UCI #291, 16 real wind-tunnel configs, 3D)
# ============================================================================

def build_r2_airfoil_lineage(variant: int = 0) -> RealScienceLineageSpec:
    prov = verify_provenance_files(("uci_nasa_airfoil.dat",))
    seed = 520001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)

    lines = [ln.strip() for ln in (DATA_DIR / "uci_nasa_airfoil.dat").read_text(encoding="utf-8").splitlines() if ln.strip()]
    arr = np.array([[float(t) for t in ln.split()] for ln in lines], dtype=float)
    groups: dict[tuple[float, float], list[tuple[int, np.ndarray]]] = {}
    for ridx, row in enumerate(arr):
        groups.setdefault((float(row[2]), float(row[3])), []).append((ridx, row))

    # Select all dual-regime (chord, velocity) configs with >=13 low-AoA (<=5.5) and >=16 high-AoA (>5.5)
    dual_configs = []
    for k in sorted(groups):
        items = groups[k]
        lo = [(ri, r) for ri, r in items if float(r[1]) <= 5.5]
        hi = [(ri, r) for ri, r in items if float(r[1]) > 5.5]
        if len(lo) >= 13 and len(hi) >= 16:
            dual_configs.append((k, lo, hi))
    assert len(dual_configs) >= 16, f"Expected >=16 dual-regime airfoil configs, got {len(dual_configs)}"

    perm_c = rng.permutation(len(dual_configs))[:16]
    selected = [dual_configs[int(i)] for i in perm_c]
    online_cfgs = selected[:12]
    nested_cfgs = selected[12:16]

    dom_ids = _neutral_domain_map(12, rng, offset=1)
    cal_dom_ids = _neutral_domain_map(4, rng, offset=41)
    lid = f"r2_real_{int(variant):02d}"
    tol = 0.40  # 4.0 dB public experimental tolerance (~58% of 6.9 dB SD; high-AoA stall extrap ~15.6 dB)
    fnames = ("x0", "x1", "x2")

    def encode_rows(items: list[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        # Sort by (aoa, freq) for deterministic stratified splitting
        ordered = sorted(items, key=lambda t: (float(t[1][1]), float(t[1][0]), t[0]))
        xs = np.array([[float(r[0]) / 2000.0, float(r[1]) / 25.0, math.log1p(float(r[4]) * 1000.0) / 4.0] for _, r in ordered], dtype=float)
        ys = np.array([(float(r[5]) - 120.0) / 10.0 for _, r in ordered], dtype=float)
        rids = [f"airfoil_row_{ri}" for ri, _ in ordered]
        return xs, ys, rids

    def split_regime(items: list[tuple[int, np.ndarray]], max_train: int = 16) -> tuple[tuple[np.ndarray, np.ndarray, list[str]], tuple[np.ndarray, np.ndarray, list[str]]]:
        xs, ys, rids = encode_rows(items)
        # Hold out every 4th row (25% stratified across AoA & freq!)
        te_mask = (np.arange(len(rids)) % 4) == (1 if variant % 2 == 0 else 2)
        tr_idx_all = np.flatnonzero(~te_mask)
        te_idx = np.flatnonzero(te_mask)
        tr_idx = tr_idx_all[_evenly_spaced_indices(len(tr_idx_all), max_train)]
        return (xs[tr_idx], ys[tr_idx], [rids[i] for i in tr_idx]), (xs[te_idx], ys[te_idx], [rids[i] for i in te_idx])

    cfg_splits = []
    for k, lo, hi in online_cfgs:
        lo_tr, lo_te = split_regime(lo, max_train=16)
        hi_tr, hi_te = split_regime(hi, max_train=16)
        cfg_splits.append({"key": k, "lo_tr": lo_tr, "lo_te": lo_te, "hi_tr": hi_tr, "hi_te": hi_te})

    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for i, sp in enumerate(cfg_splits):
        d_id = dom_ids[i]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": ((0.08, 10.2), (0.0, 0.95), (0.05, 1.10))}
        domain_scales[d_id] = {"unit": "dB", "y_scale": 10.0, "y_offset": 120.0, "source": f"cfg_{i:02d}"}

    # 16-episode continual stream across 4 generations:
    # Gen 0 (eps 0-3): configs 0..3 low-AoA attached flow (config 1 is Sentinel!)
    # Gen 1 (eps 4-7): configs 4,5 low-AoA; Sentinel config 1 high-AoA stall reveal (ep 6); config 6 full-AoA
    # Gen 2 (eps 8-11): configs 7,8,9,10 full-AoA (distinct chords & velocities -> Strouhal shift!)
    # Gen 3 (eps 12-15): config 11 full-AoA; config 2 high-AoA reveal; exact revisits of config 0 and config 6
    plan: list[tuple[int, int, str]] = [
        (0, 0, "low"), (1, 0, "low"), (2, 0, "low"), (3, 0, "low"),
        (4, 1, "low"), (5, 1, "low"), (1, 1, "high_sentinel"), (6, 1, "full"),
        (7, 2, "full"), (8, 2, "full"), (9, 2, "full"), (10, 2, "full"),
        (11, 3, "full"), (2, 3, "high_reveal"), (0, 3, "revisit_low"), (6, 3, "revisit_full"),
    ]
    sentinel_ep = 6
    sentinel_dom = dom_ids[1]
    low_only_indices = {0, 3, 4, 5}
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (c_i, gen_i, mode) in enumerate(plan):
        d_id = dom_ids[c_i]
        sp = cfg_splits[c_i]
        if mode in {"low", "revisit_low"}:
            x_tr, y_tr, r_tr = sp["lo_tr"]
            x_ev, y_ev, r_ev = sp["lo_te"]
            p_kind = "limiting_case"
            domain_roles.setdefault(d_id, "low_aoa_attached" if c_i != 1 else "sentinel_stall")
        elif mode in {"high_sentinel", "high_reveal"}:
            x_tr, y_tr, r_tr = sp["hi_tr"]
            x_ev, y_ev, r_ev = sp["hi_te"]
            p_kind = "high_regime_refutation" if mode == "high_sentinel" else "regime_expansion"
            domain_roles[d_id] = "sentinel_stall" if mode == "high_sentinel" else "expanded_stall"
        else:
            # Combined balanced batch (up to 10 low + 10 high = 20 rows)
            lo_i = _evenly_spaced_indices(len(sp["lo_tr"][2]), 10)
            hi_i = _evenly_spaced_indices(len(sp["hi_tr"][2]), 10)
            x_tr = np.vstack([sp["lo_tr"][0][lo_i], sp["hi_tr"][0][hi_i]])
            y_tr = np.concatenate([sp["lo_tr"][1][lo_i], sp["hi_tr"][1][hi_i]])
            r_tr = [sp["lo_tr"][2][j] for j in lo_i] + [sp["hi_tr"][2][j] for j in hi_i]
            x_ev = np.vstack([sp["lo_te"][0], sp["hi_te"][0]])
            y_ev = np.concatenate([sp["lo_te"][1], sp["hi_te"][1]])
            r_ev = [*sp["lo_te"][2], *sp["hi_te"][2]]
            p_kind = "in_distribution"
            domain_roles.setdefault(d_id, "full_aoa_config")

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 4:
            for prev_c in (0, 3):
                pd = dom_ids[prev_c]
                px, py, pr = cfg_splits[prev_c]["lo_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_low", pd, fnames, px, py, tol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for i, sp in enumerate(cfg_splits):
        d_id = dom_ids[i]
        eval_ids.update(sp["lo_te"][2]); eval_ids.update(sp["hi_te"][2])
        term_probes.append(_make_probe(f"{lid}_term_{d_id}_lo", "terminal_low", d_id, fnames, sp["lo_te"][0], sp["lo_te"][1], tol, last_step))
        hi_pid = f"{lid}_term_{d_id}_hi"
        hi_kind = "retrospective_high_regime" if i in low_only_indices else "terminal_high"
        term_probes.append(_make_probe(hi_pid, hi_kind, d_id, fnames, sp["hi_te"][0], sp["hi_te"][1], tol, last_step))
        if i in low_only_indices:
            retro_ids.append(hi_pid)

    # Nested few-shot calibration on 4 held-out wind-tunnel configs (n_cal in 4, 6, 8, 12, 16)
    nested_tasks: list[RealNestedCalibrationTask] = []
    for n_i, (_, lo, hi) in enumerate(nested_cfgs):
        cd = cal_dom_ids[n_i]
        lo_tr, lo_te = split_regime(lo, max_train=12)
        hi_tr, hi_te = split_regime(hi, max_train=12)
        x_pool = np.vstack([lo_tr[0], hi_tr[0]])
        y_pool = np.concatenate([lo_tr[1], hi_tr[1]])
        r_pool = [*lo_tr[2], *hi_tr[2]]
        # Deterministic interleaved low/high ordering so small n_cal covers both regimes
        n_lo, n_hi = len(lo_tr[2]), len(hi_tr[2])
        order: list[int] = []
        for step_k in range(max(n_lo, n_hi)):
            if step_k < n_lo:
                order.append(step_k)
            if step_k < n_hi:
                order.append(n_lo + step_k)
        cal_by_n: dict[int, WorldObservation] = {}
        for k_n in (4, 6, 8, 12, 16):
            idxs = order[: min(k_n, len(order))]
            train_ids.update(r_pool[j] for j in idxs)
            cal_by_n[k_n] = _make_obs(f"{lid}_ncal_{n_i:02d}_n{k_n:02d}", 90000 + n_i * 32 + k_n, cd, fnames, x_pool[idxs], y_pool[idxs], tol)
        x_te = np.vstack([lo_te[0], hi_te[0]])
        y_te = np.concatenate([lo_te[1], hi_te[1]])
        eval_ids.update(lo_te[2]); eval_ids.update(hi_te[2])
        pr = _make_probe(f"{lid}_ncal_{n_i:02d}_pr", "nested_heldout_config", cd, fnames, x_te, y_te, tol, last_step)
        nested_tasks.append(RealNestedCalibrationTask(f"{lid}_ntask_{n_i:02d}", cd, fnames, cal_by_n, (pr,), "dB", 10.0, 120.0, f"heldout_cfg_{n_i:02d}"))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={t.domain: {"feature_names": fnames, "bounds": ((0.08, 10.2), (0.0, 0.95), (0.05, 1.10))} for t in nested_tasks}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("R2", int(variant), {}, 1, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_r2", "real", seed, 4, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "r2_airfoil", int(variant), seed, u4_spec, tuple(nested_tasks), "dB", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    return out


# ============================================================================
# Suite R3: NOAA Global Atmospheric CO2 Network (12 real N/S observatories, 2D+time)
# ============================================================================

def _load_noaa_station(code: str) -> list[tuple[str, int, int, float, float]]:
    raw = (DATA_DIR / f"noaa_co2_{code}.txt").read_text(encoding="utf-8", errors="ignore")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
    rows: list[tuple[str, int, int, float, float]] = []
    if "site_code" in lines[0]:
        hdr = lines[0].split()
        yi, mi, vi = hdr.index("year"), hdr.index("month"), hdr.index("value")
        for idx, ln in enumerate(lines[1:]):
            p = ln.split()
            try:
                yr, mo, v = int(p[yi]), int(p[mi]), float(p[vi])
                if 1985 <= yr <= 2023 and 1 <= mo <= 12 and v > 250.0:
                    rows.append((f"noaa_{code}_{yr}_{mo:02d}_{idx}", yr, mo, yr + (mo - 0.5) / 12.0, v))
            except Exception:
                pass
    else:
        for idx, ln in enumerate(lines):
            p = ln.split()
            try:
                yr, mo, v = int(p[1]), int(p[2]), float(p[3])
                if 1985 <= yr <= 2023 and 1 <= mo <= 12 and v > 250.0:
                    rows.append((f"noaa_{code}_{yr}_{mo:02d}_{idx}", yr, mo, yr + (mo - 0.5) / 12.0, v))
            except Exception:
                pass
    return rows


def build_r3_noaa_co2_lineage(variant: int = 0) -> RealScienceLineageSpec:
    north_codes = ["mlo", "brw", "nwr", "kum", "mid", "alt"]
    south_codes = ["spo", "smo", "psa", "asc", "sey", "cgo"]
    all_codes = [*north_codes, *south_codes]
    prov = verify_provenance_files(tuple(f"noaa_co2_{c}.txt" for c in all_codes))
    seed = 530001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)

    p_n = [north_codes[int(i)] for i in rng.permutation(len(north_codes))]
    p_s = [south_codes[int(i)] for i in rng.permutation(len(south_codes))]
    # Balanced 8 online (4N + 4S interleaved) + 4 held-out (2N + 2S)
    online_codes = [p_n[0], p_s[0], p_n[1], p_s[1], p_n[2], p_s[2], p_n[3], p_s[3]]
    nested_codes = [p_n[4], p_s[4], p_n[5], p_s[5]]

    dom_ids = _neutral_domain_map(8, rng, offset=1)
    cal_dom_ids = _neutral_domain_map(4, rng, offset=41)
    lid = f"r3_real_{int(variant):02d}"
    tol = 0.14  # 2.8 ppm public tolerance
    fnames = ("x0", "ctx_t")

    def split_station(code: str) -> dict[str, tuple[np.ndarray, np.ndarray, list[str]]]:
        raw_rows = _load_noaa_station(code)
        eras = {
            "e1": [r for r in raw_rows if 1985 <= r[1] <= 1996],
            "e2": [r for r in raw_rows if 1997 <= r[1] <= 2009],
            "e3": [r for r in raw_rows if 2010 <= r[1] <= 2023],
        }
        out: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for ek, items in eras.items():
            # Hold out 25% of years deterministically (mod 4 == 1 or 2)
            te_mod = 1 if variant % 2 == 0 else 2
            tr_all = [r for r in items if (r[1] % 4) != te_mod]
            te_all = [r for r in items if (r[1] % 4) == te_mod]
            tr_sel = [tr_all[i] for i in _evenly_spaced_indices(len(tr_all), 18)]
            te_sel = [te_all[i] for i in _evenly_spaced_indices(len(te_all), 24)]
            for suf, sub in (("tr", tr_sel), ("te", te_sel)):
                xs = np.array([[2.0 * math.pi * (r[2] - 0.5) / 12.0, (r[3] - 1985.0) / 40.0] for r in sub], dtype=float)
                ys = np.array([(r[4] - 345.0) / 20.0 for r in sub], dtype=float)
                rids = [r[0] for r in sub]
                out[f"{ek}_{suf}"] = (xs, ys, rids)
        return out

    st_splits = [split_station(c) for c in online_codes]
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    for i, c in enumerate(online_codes):
        d_id = dom_ids[i]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": ((0.1, 6.2), (0.0, 1.0))}
        domain_scales[d_id] = {"unit": "ppm", "y_scale": 20.0, "y_offset": 345.0, "source": f"station_{i:02d}"}

    # 16-episode multi-era + cross-hemisphere stream across 4 generations:
    # Gen 0 (eps 0-3): stations 0,1,2,3 (N,S,N,S) in Era 1 (1985-1996)
    # Gen 1 (eps 4-7): stations 4,5 (N,S) in Era 1; Sentinel station (idx 0 in v0, idx 1 in v1 -> tests N and S!) hits Era 3 (ep 6); station 6 full-era
    # Gen 2 (eps 8-11): station 7 full-era; stations 2,3 get Era 2; station 4 gets Era 3
    # Gen 3 (eps 12-15): station 2 gets Era 3; station 5 gets Era 3; exact revisits of station 0 (Era 1) and station 6 (full)
    sent_idx = 0 if int(variant) % 2 == 0 else 1
    plan: list[tuple[int, int, str]] = [
        (0, 0, "e1"), (1, 0, "e1"), (2, 0, "e1"), (3, 0, "e1"),
        (4, 1, "e1"), (5, 1, "e1"), (sent_idx, 1, "e3_sentinel"), (6, 1, "full"),
        (7, 2, "full"), (2, 2, "e2"), (3, 2, "e2"), (4, 2, "e3"),
        (2, 3, "e3"), (5, 3, "e3"), (0, 3, "revisit_e1"), (6, 3, "revisit_full"),
    ]
    sentinel_ep = 6
    sentinel_dom = dom_ids[sent_idx]
    early_only_e3_unseen = {i for i in (0, 1, 3) if i != sent_idx}
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (s_i, gen_i, mode) in enumerate(plan):
        d_id = dom_ids[s_i]
        sp = st_splits[s_i]
        if mode in {"e1", "revisit_e1"}:
            x_tr, y_tr, r_tr = sp["e1_tr"]
            x_ev, y_ev, r_ev = sp["e1_te"]
            p_kind = "limiting_case"
            domain_roles.setdefault(d_id, "early_era_station")
        elif mode == "e2":
            x_tr, y_tr, r_tr = sp["e2_tr"]
            x_ev, y_ev, r_ev = sp["e2_te"]
            p_kind = "mid_era_drift"
            domain_roles[d_id] = "multi_era_station"
        elif mode in {"e3", "e3_sentinel"}:
            x_tr, y_tr, r_tr = sp["e3_tr"]
            x_ev, y_ev, r_ev = sp["e3_te"]
            p_kind = "high_regime_refutation" if mode == "e3_sentinel" else "late_era_drift"
            domain_roles[d_id] = "sentinel_drift_station" if mode == "e3_sentinel" else "multi_era_station"
        else:
            i1 = _evenly_spaced_indices(len(sp["e1_tr"][2]), 8)
            i2 = _evenly_spaced_indices(len(sp["e2_tr"][2]), 8)
            i3 = _evenly_spaced_indices(len(sp["e3_tr"][2]), 8)
            x_tr = np.vstack([sp["e1_tr"][0][i1], sp["e2_tr"][0][i2], sp["e3_tr"][0][i3]])
            y_tr = np.concatenate([sp["e1_tr"][1][i1], sp["e2_tr"][1][i2], sp["e3_tr"][1][i3]])
            r_tr = [sp["e1_tr"][2][j] for j in i1] + [sp["e2_tr"][2][j] for j in i2] + [sp["e3_tr"][2][j] for j in i3]
            x_ev = np.vstack([sp["e1_te"][0], sp["e2_te"][0], sp["e3_te"][0]])
            y_ev = np.concatenate([sp["e1_te"][1], sp["e2_te"][1], sp["e3_te"][1]])
            r_ev = [*sp["e1_te"][2], *sp["e2_te"][2], *sp["e3_te"][2]]
            p_kind = "in_distribution"
            domain_roles.setdefault(d_id, "full_era_station")

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol, _revisit_context(original_ids, d_id, mode, eid))
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 4:
            for prev_s in (0, 1):
                pd = dom_ids[prev_s]
                px, py, pr = st_splits[prev_s]["e1_te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_era1", pd, fnames, px, py, tol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    retro_ids: list[str] = []
    last_step = len(episodes) - 1
    for i, sp in enumerate(st_splits):
        d_id = dom_ids[i]
        eval_ids.update(sp["e1_te"][2]); eval_ids.update(sp["e3_te"][2])
        term_probes.append(_make_probe(f"{lid}_term_{d_id}_e1", "terminal_era1", d_id, fnames, sp["e1_te"][0], sp["e1_te"][1], tol, last_step))
        e3_pid = f"{lid}_term_{d_id}_e3"
        e3_kind = "retrospective_high_regime" if i in early_only_e3_unseen else "terminal_era3"
        term_probes.append(_make_probe(e3_pid, e3_kind, d_id, fnames, sp["e3_te"][0], sp["e3_te"][1], tol, last_step))
        if i in early_only_e3_unseen:
            retro_ids.append(e3_pid)

    # Nested calibration on 4 held-out global observatories (2N + 2S, n_cal in 4, 6, 8, 12, 16)
    nested_tasks: list[RealNestedCalibrationTask] = []
    for n_i, code in enumerate(nested_codes):
        cd = cal_dom_ids[n_i]
        sp = split_station(code)
        x_pool = np.vstack([sp["e1_tr"][0], sp["e2_tr"][0], sp["e3_tr"][0]])
        y_pool = np.concatenate([sp["e1_tr"][1], sp["e2_tr"][1], sp["e3_tr"][1]])
        r_pool = [*sp["e1_tr"][2], *sp["e2_tr"][2], *sp["e3_tr"][2]]
        # Interleave across all 3 eras so nested subsets span 1985-2023 + seasonal cycle
        n1, n2, n3 = len(sp["e1_tr"][2]), len(sp["e2_tr"][2]), len(sp["e3_tr"][2])
        order: list[int] = []
        for k in range(max(n1, n2, n3)):
            if k < n1: order.append(k)
            if k < n3: order.append(n1 + n2 + k)
            if k < n2: order.append(n1 + k)
        cal_by_n: dict[int, WorldObservation] = {}
        for k_n in (4, 6, 8, 12, 16):
            idxs = order[:k_n]
            train_ids.update(r_pool[j] for j in idxs)
            cal_by_n[k_n] = _make_obs(f"{lid}_ncal_{n_i:02d}_n{k_n:02d}", 90000 + n_i * 32 + k_n, cd, fnames, x_pool[idxs], y_pool[idxs], tol)
        x_te = np.vstack([sp["e1_te"][0], sp["e2_te"][0], sp["e3_te"][0]])
        y_te = np.concatenate([sp["e1_te"][1], sp["e2_te"][1], sp["e3_te"][1]])
        eval_ids.update(sp["e1_te"][2]); eval_ids.update(sp["e2_te"][2]); eval_ids.update(sp["e3_te"][2])
        pr = _make_probe(f"{lid}_ncal_{n_i:02d}_pr", "nested_heldout_station", cd, fnames, x_te, y_te, tol, last_step)
        nested_tasks.append(RealNestedCalibrationTask(f"{lid}_ntask_{n_i:02d}", cd, fnames, cal_by_n, (pr,), "ppm", 20.0, 345.0, f"heldout_station_{n_i:02d}"))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={t.domain: {"feature_names": fnames, "bounds": ((0.1, 6.2), (0.0, 1.0))} for t in nested_tasks}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("R3", int(variant), {}, 1, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_r3", "real", seed, 4, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "r3_noaa_co2", int(variant), seed, u4_spec, tuple(nested_tasks), "ppm", domain_scales, frozenset(train_ids), frozenset(eval_ids), tuple(retro_ids), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    return out


# ============================================================================
# Suite R4: NIST StRD Heterogeneous Lab Physics (8 distinct real instruments, 1D+2D)
# ============================================================================

def _parse_nist_rows(fname: str, expected_cols: int) -> np.ndarray:
    raw = (DATA_DIR / fname).read_text(encoding="utf-8", errors="ignore")
    idx = raw.find("Data:")
    rows = []
    for ln in raw[idx:].splitlines()[1:]:
        p = ln.split()
        if len(p) == expected_cols:
            try:
                rows.append([float(v) for v in p])
            except Exception:
                pass
    return np.array(rows, dtype=float)


def build_r4_nist_lab_lineage(variant: int = 0) -> RealScienceLineageSpec:
    # Strictly fixed public physical unit scales, fixed coordinate boxes, and fixed tolerances
    # (ZERO label-dependent normalization and ZERO held-out coordinate peeking across any split or era!).
    instruments: list[tuple[str, int, Any, tuple[str, ...], tuple[tuple[float, float], ...], float]] = [
        ("Hahn1", 2, lambda a: (a[:, 1:2] / 150.0, a[:, 0] / 5.0), ("x0",), ((0.0, 6.0),), 0.18),
        ("Chwirut1", 2, lambda a: (a[:, 1:2], a[:, 0] / 25.0), ("x0",), ((0.0, 6.5),), 0.18),
        ("Thurber", 2, lambda a: (a[:, 1:2] + 3.5, a[:, 0] / 500.0), ("x0",), ((0.0, 6.0),), 0.18),
        ("Eckerle4", 2, lambda a: ((a[:, 1:2] - 395.0) / 20.0, a[:, 0] * 10.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Kirby2", 2, lambda a: (a[:, 1:2] / 70.0, a[:, 0] / 30.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Bennett5", 2, lambda a: (a[:, 1:2] - 7.0, (a[:, 0] + 33.0) * 2.0), ("x0",), ((0.0, 5.5),), 0.18),
        ("Roszman1", 2, lambda a: ((a[:, 1:2] + 5000.0) / 1000.0, (a[:, 0] - 0.45) * 10.0), ("x0",), ((0.0, 5.0),), 0.18),
        ("Nelson", 3, lambda a: (np.column_stack([a[:, 1] / 12.0, (a[:, 2] - 170.0) / 120.0]), np.log(np.maximum(a[:, 0], 1e-6)) / 0.7), ("x0", "x1"), ((0.0, 6.0), (0.0, 1.0)), 0.36),
    ]
    prov = verify_provenance_files(tuple(f"nist_{nm}.dat" for nm, _, _, _, _, _ in instruments))
    seed = 540001 + 1009 * int(variant)
    rng = np.random.default_rng(seed)
    dom_ids = _neutral_domain_map(len(instruments), rng, offset=1)
    lid = f"r4_real_{int(variant):02d}"

    inst_splits: list[dict[str, Any]] = []
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    domain_scales: dict[str, dict[str, Any]] = {}
    oracle_entries: dict[str, dict[str, Any]] = {}
    domain_roles: dict[str, str] = {}

    te_mod = 1 if int(variant) % 2 == 0 else 2
    for idx, (nm, ncols, transform, fnames, bounds, tol_d) in enumerate(instruments):
        arr = _parse_nist_rows(f"nist_{nm}.dat", ncols)
        x_raw, y_scaled = transform(arr)
        # Sort deterministically by x0 (then x1) for clean stratified 75/25 holdout
        sort_key = np.lexsort((x_raw[:, 1], x_raw[:, 0])) if x_raw.shape[1] == 2 else np.argsort(x_raw[:, 0])
        x_s, y_s = x_raw[sort_key], y_scaled[sort_key]
        rids_s = [f"nist_{nm}_row_{int(orig_i)}" for orig_i in sort_key]

        te_mask = (np.arange(len(rids_s)) % 4) == te_mod
        tr_all_idx = np.flatnonzero(~te_mask)
        te_all_idx = np.flatnonzero(te_mask)

        d_id = dom_ids[idx]
        oracle_entries[d_id] = {"feature_names": fnames, "bounds": bounds}
        domain_scales[d_id] = {"unit": "fixed_scale", "y_scale": 1.0, "y_offset": 0.0, "source": f"inst_{idx:02d}"}

        if nm == "Hahn1":
            # Split into cryogenic low-T (x0 <= 250/150) vs high-T (x0 > 250/150)
            cut = 250.0 / 150.0
            lo_tr_i = np.array([i for i in tr_all_idx if x_s[i, 0] <= cut], dtype=int)
            hi_tr_i = np.array([i for i in tr_all_idx if x_s[i, 0] > cut], dtype=int)
            lo_te_i = np.array([i for i in te_all_idx if x_s[i, 0] <= cut], dtype=int)
            hi_te_i = np.array([i for i in te_all_idx if x_s[i, 0] > cut], dtype=int)
            lo_tr_i = lo_tr_i[_evenly_spaced_indices(len(lo_tr_i), 18)]
            hi_tr_i = hi_tr_i[_evenly_spaced_indices(len(hi_tr_i), 18)]
            inst_splits.append({
                "name": nm, "domain": d_id, "fnames": fnames, "tol": tol_d, "dual": True,
                "lo_tr": (x_s[lo_tr_i], y_s[lo_tr_i], [rids_s[i] for i in lo_tr_i]),
                "hi_tr": (x_s[hi_tr_i], y_s[hi_tr_i], [rids_s[i] for i in hi_tr_i]),
                "lo_te": (x_s[lo_te_i], y_s[lo_te_i], [rids_s[i] for i in lo_te_i]),
                "hi_te": (x_s[hi_te_i], y_s[hi_te_i], [rids_s[i] for i in hi_te_i]),
            })
            domain_roles[d_id] = "sentinel_cryogenic_to_high_t"
        else:
            tr_sel = tr_all_idx[_evenly_spaced_indices(len(tr_all_idx), 24)]
            inst_splits.append({
                "name": nm, "domain": d_id, "fnames": fnames, "tol": tol_d, "dual": False,
                "tr": (x_s[tr_sel], y_s[tr_sel], [rids_s[i] for i in tr_sel]),
                "te": (x_s[te_all_idx], y_s[te_all_idx], [rids_s[i] for i in te_all_idx]),
            })
            domain_roles[d_id] = "distinct_mechanism_2d" if len(fnames) == 2 else "distinct_mechanism_1d"

    # Permute arrival order of the 7 non-Hahn instruments per variant!
    other_idxs = [int(i) for i in rng.permutation(np.arange(1, len(instruments)))]
    # 14-episode heterogeneous stream across 4 generations:
    # Gen 0 (eps 0-3): Hahn1 low-T + 3 distinct instruments
    # Gen 1 (eps 4-7): 3 distinct instruments + revisit of other_idxs[0]
    # Gen 2 (eps 8-10): Hahn1 high-T sentinel (180x falsification!, ep 8) + last distinct instrument + revisit of other_idxs[1]
    # Gen 3 (eps 11-13): exact revisits of Hahn1 (low-T), other_idxs[2], other_idxs[3]
    plan: list[tuple[int, int, str]] = [
        (0, 0, "low"), (other_idxs[0], 0, "full"), (other_idxs[1], 0, "full"), (other_idxs[2], 0, "full"),
        (other_idxs[3], 1, "full"), (other_idxs[4], 1, "full"), (other_idxs[5], 1, "full"), (other_idxs[0], 1, "revisit"),
        (0, 2, "high_sentinel"), (other_idxs[6], 2, "full"), (other_idxs[1], 2, "revisit"),
        (0, 3, "revisit_low"), (other_idxs[2], 3, "revisit"), (other_idxs[3], 3, "revisit"),
    ]
    sentinel_ep = 8
    sentinel_dom = dom_ids[0]
    episodes: list[U4EpisodeSpec] = []
    original_ids: dict[tuple[str, str], str] = {}

    for ep_i, (inst_i, gen_i, mode) in enumerate(plan):
        sp = inst_splits[inst_i]
        d_id, fnames, tol_d = sp["domain"], sp["fnames"], sp["tol"]
        if sp["dual"]:
            if mode in {"low", "revisit_low"}:
                x_tr, y_tr, r_tr = sp["lo_tr"]
                x_ev, y_ev, r_ev = sp["lo_te"]
                p_kind = "limiting_case"
            else:
                x_tr, y_tr, r_tr = sp["hi_tr"]
                x_ev, y_ev, r_ev = sp["hi_te"]
                p_kind = "high_regime_refutation"
        else:
            x_tr, y_tr, r_tr = sp["tr"]
            x_ev, y_ev, r_ev = sp["te"]
            p_kind = "revisit_retention" if mode == "revisit" else "distinct_mechanism"

        train_ids.update(r_tr); eval_ids.update(r_ev)
        eid = f"{lid}_ep{ep_i:02d}_o0"
        context = _revisit_context(original_ids, d_id, "revisit_full" if mode == "revisit" else mode, eid)
        obs = _make_obs(eid, ep_i, d_id, fnames, x_tr, y_tr, tol_d, context)
        eval_pr = _make_probe(f"{lid}_ep{ep_i:02d}_ev", p_kind, d_id, fnames, x_ev, y_ev, tol_d, ep_i)
        ret_probes: list[EvaluationProbe] = []
        if ep_i >= 4:
            # Check retention on Gen-0 distinct instruments (false-sharing immunity!)
            for prev_i in (0, other_idxs[0], other_idxs[1]):
                psp = inst_splits[prev_i]
                pd, pf, ptol = psp["domain"], psp["fnames"], psp["tol"]
                px, py, pr = psp["lo_te"] if psp["dual"] else psp["te"]
                eval_ids.update(pr)
                ret_probes.append(_make_probe(f"{lid}_ep{ep_i:02d}_ret_{pd}", "retention_isolation", pd, pf, px, py, ptol, ep_i))
        episodes.append(U4EpisodeSpec(ep_i, gen_i, (obs,), (eval_pr,), tuple(ret_probes)))

    term_probes: list[EvaluationProbe] = []
    last_step = len(episodes) - 1
    for sp in inst_splits:
        d_id, fnames, tol_d = sp["domain"], sp["fnames"], sp["tol"]
        if sp["dual"]:
            eval_ids.update(sp["lo_te"][2]); eval_ids.update(sp["hi_te"][2])
            term_probes.append(_make_probe(f"{lid}_term_{d_id}_lo", "terminal_low", d_id, fnames, sp["lo_te"][0], sp["lo_te"][1], tol_d, last_step))
            term_probes.append(_make_probe(f"{lid}_term_{d_id}_hi", "terminal_high", d_id, fnames, sp["hi_te"][0], sp["hi_te"][1], tol_d, last_step))
        else:
            eval_ids.update(sp["te"][2])
            term_probes.append(_make_probe(f"{lid}_term_{d_id}", "terminal_distinct", d_id, fnames, sp["te"][0], sp["te"][1], tol_d, last_step))

    oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries=oracle_entries)
    cal_oracle = DisabledRealDataOracle(lineage_id=lid, domain_entries={}, scope_tag="real_cal_disabled")
    priv = U4PrivateTruth("R4", int(variant), {}, 2, sentinel_ep, domain_roles, {}, tuple(m for _, _, m in plan), {})
    u4_spec = U4LineageSpec(lid, "real_r4", "real", seed, 4, tuple(episodes), (), tuple(term_probes), oracle, cal_oracle, priv)  # type: ignore[arg-type]
    out = RealScienceLineageSpec(lid, "r4_nist_lab", int(variant), seed, u4_spec, (), "fixed_scale", domain_scales, frozenset(train_ids), frozenset(eval_ids), (), sentinel_dom, sentinel_ep, prov)
    assert_real_science_zero_leakage(out)
    return out


def build_real_science_lineage(suite: str, variant: int = 0) -> RealScienceLineageSpec:
    builders = {
        "r1_yacht": build_r1_yacht_lineage,
        "r2_airfoil": build_r2_airfoil_lineage,
        "r3_noaa_co2": build_r3_noaa_co2_lineage,
        "r4_nist_lab": build_r4_nist_lab_lineage,
    }
    if suite not in builders:
        raise ValueError(f"Unknown external real-science suite: {suite!r}")
    return builders[suite](variant=int(variant))


def build_real_science_suite(
    suites: tuple[str, ...] = REAL_SCIENCE_SUITES,
    variants: tuple[int, ...] = (0, 1),
) -> list[RealScienceLineageSpec]:
    return [build_real_science_lineage(s, v) for s in suites for v in variants]


__all__ = [
    "DATA_DIR",
    "DisabledRealDataOracle",
    "PROVENANCE_PATH",
    "REAL_SCIENCE_CANARY_STRINGS",
    "REAL_SCIENCE_SUITES",
    "RealNestedCalibrationTask",
    "RealScienceLineageSpec",
    "assert_real_science_zero_leakage",
    "build_r1_yacht_lineage",
    "build_r2_airfoil_lineage",
    "build_r3_noaa_co2_lineage",
    "build_r4_nist_lab_lineage",
    "build_real_science_lineage",
    "build_real_science_suite",
    "verify_provenance_files",
]
