#!/usr/bin/env python3
"""Locked U4 benchmark lineages, causal measurement oracles and public protocol checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import json
from fractions import Fraction
import math
from pathlib import Path
import re, sys
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.m11_contracts import FORBIDDEN_OBSERVATION_KEYS, EvaluationProbe, WorldObservation, canonical_json_hash  # noqa: E402

U4_NESTED_CAL_SIZES: tuple[int, ...] = (2, 3, 4, 8, 16)
U4_PILOT_ARCHETYPES: tuple[str, ...] = ("P1", "P2", "P3", "P4")
U4_SCALE_PRESETS: dict[str, dict[str, int]] = {
    "small": {"n_episodes": 8, "generations": 2, "n_domains": 8},
    "medium": {"n_episodes": 24, "generations": 6, "n_domains": 16},
    "large": {"n_episodes": 96, "generations": 12, "n_domains": 32},
    "extra": {"n_episodes": 256, "generations": 16, "n_domains": 64},
}
U4_SUITE_CONFIGS: dict[str, dict[str, Any]] = {
    "twin": {"prefix": "u4twin", "base_seed": 20400100, "stride": 1009, "max_n": 16},
    "dev": {"prefix": "u4dev", "base_seed": 20410100, "stride": 1009, "max_n": 32},
    "pilot": {"prefix": "u4pilot", "base_seed": 20420100, "stride": 1009, "max_n": 4},
    "confirmation": {"prefix": "u4conf", "base_seed": 20450100, "stride": 1009, "max_n": 48},
    "scale": {"prefix": "u4scale", "base_seed": 20480100, "stride": 1009, "max_n": 16},
}
LEGACY_RESERVED_SEED_RANGES: tuple[tuple[str, int, int], ...] = (
    ("m11_suites", 2000, 6_000_000),
    ("u1_u15", 20270000, 20279999),
    ("u2", 20280000, 20289999),
    ("u2_4", 20290000, 20299999),
    ("u3", 20300000, 20319999),
)
U4_ALLOWED_PUBLIC_FEATURES: frozenset[str] = frozenset({"x0", "x1", "x2", "ctx_t"})
U4_NEUTRAL_DOMAIN_RE = re.compile(r"^d_\d{2,3}$")
U4_CANARY_FORBIDDEN_STRINGS: tuple[str, ...] = (
    "family_a", "family_b", "fam_a", "fam_b",
    "good_prior", "bad_prior", "local_exception", "underdetermined", "retrospective_relift",
    "false_sharing", "false_commonality", "superseded_reemergence", "temporal_drift",
    "holdout", "private_truth", "ground_truth", "oracle_action", "expected_action",
    "hidden_regime", "hidden_family", "archetype_p1", "archetype_p2", "archetype_p3", "archetype_p4",
)
_CALIBRATION_STEP_BASE: int = 90_000
_BPE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d{1,3}|[^\sA-Za-z0-9_]")

def _box_muller_noise(
    seed: int, slot_noise_key: str, row_idx: int, row: tuple[float, ...],
    is_interventional: bool, intervened_var: str | None, noise_std: float,
) -> float:
    """Stateless Gaussian noise keyed on `slot_noise_key` (invariant under domain-ID permutation `Z03`)."""
    if noise_std <= 0.0: return 0.0
    payload = json.dumps(
        {"seed": int(seed), "slot": str(slot_noise_key), "idx": int(row_idx), "row": [round(float(v), 8) for v in row], "int": bool(is_interventional), "ivar": intervened_var},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    u1 = max(min((int.from_bytes(digest[:8], "big") + 0.5) / float(1 << 64), 1.0 - 1e-12), 1e-12)
    u2 = (int.from_bytes(digest[8:16], "big") + 0.5) / float(1 << 64)
    return float(noise_std * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))

def _jitter_grid(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    edges = np.linspace(float(lo), float(hi), int(n) + 1)
    return rng.uniform(edges[:-1], edges[1:])

def _symmetric_diag_grid(rng: np.random.Generator, n: int, bound: float = 0.92) -> np.ndarray:
    pos = _jitter_grid(rng, 0.14, bound, max(n // 2, 1))
    vals = np.concatenate([pos, -pos, np.array([0.0], dtype=float)])
    return rng.permutation(vals[:n])

@dataclass(frozen=True)
class U4LatentMechanism:
    """Picklable latent physics evaluator (strictly private; NEVER exposed in public observations)."""
    variant: int  # 0: rational saturation core; 1: tanh saturation core
    base_params: dict[str, float]
    def base_curve(self, u: np.ndarray) -> np.ndarray:
        a, b = float(self.base_params["a"]), float(self.base_params["b"])
        return (a * u) / (1.0 + b * u) if self.variant == 0 else a * np.tanh(b * u)
    def evaluate_domain(self, dom_spec: dict[str, Any], x_arr: np.ndarray) -> np.ndarray:
        x = np.asarray(x_arr, dtype=float)
        kind = str(dom_spec["kind"])
        drv, diag = int(dom_spec.get("drv", 0)), int(dom_spec.get("diag", 1))
        scale_u, amp, offset = float(dom_spec.get("s", 1.0)), float(dom_spec.get("A", 1.0)), float(dom_spec.get("c", 0.0))
        u = scale_u * np.maximum(x[:, drv], 0.0)
        z = x[:, diag]
        hinge = np.maximum(u - float(self.base_params["u_c"]), 0.0)
        core = self.base_curve(u)
        if kind == "fam_a":
            gamma_a = float(dom_spec.get("gamma_override", self.base_params["gamma_a"]))
            return amp * (core - gamma_a * (hinge**2) + float(self.base_params["m_a"]) * u * z) + offset
        if kind == "fam_b":
            gamma_b = float(dom_spec.get("gamma_override", self.base_params["gamma_b"]))
            return amp * (core + gamma_b * hinge + float(self.base_params["m_b"]) * u * (z**2)) + offset
        if kind == "fam_a_exc":
            exc = float(dom_spec["delta_exc"]) * np.maximum(z - float(dom_spec.get("z_cut", 0.30)), 0.0) * (u**2)
            return amp * (core - float(self.base_params["gamma_a"]) * (hinge**2) + float(self.base_params["m_a"]) * u * z) + exc + offset
        if kind == "fam_a_superseded":
            return amp * (core + float(self.base_params["m_a"]) * u * z) + offset
        if kind == "novel_wave":
            return amp * np.sin(float(dom_spec["omega"]) * u) * np.exp(-0.22 * u) + float(dom_spec["beta"]) * z + offset
        if kind == "novel_surge":
            return amp * u * np.exp(-float(dom_spec["decay"]) * u) - float(dom_spec["beta"]) * z + offset
        if kind == "temporal_drift":
            ctx_t = x[:, int(dom_spec.get("ctx_col", 2))]
            drifted = ((float(self.base_params["a"]) + float(dom_spec["alpha_drift"]) * ctx_t) * u) / (1.0 + float(self.base_params["b"]) * u)
            return amp * (drifted + (float(dom_spec.get("m0", 0.55)) + float(dom_spec["beta_drift"]) * ctx_t) * z) + offset
        raise ValueError(f"Unknown latent domain mechanism kind: {kind!r}")

class U4ActiveQueryOracle:
    """Budget-clean public measurement oracle strictly inside allowed public coordinate bounds."""
    def __init__(
        self, *, lineage_id: str, seed: int, mechanism: U4LatentMechanism, domain_entries: dict[str, dict[str, Any]],
        scope_tag: str = "explore", enforce_causal_reveal: bool = False, max_calls: int | None = None, max_total_rows: int | None = None, max_points_per_call: int | None = None,
    ) -> None:
        self.lineage_id, self.seed, self.scope_tag = str(lineage_id), int(seed), str(scope_tag)
        self.enforce_causal_reveal = enforce_causal_reveal
        self.revealed_domains: dict[str, float | None] = {}
        self._mechanism = mechanism
        self._domains: dict[str, dict[str, Any]] = deepcopy(domain_entries)
        self.max_calls = None if max_calls is None else int(max_calls)
        self.max_total_rows = None if max_total_rows is None else int(max_total_rows)
        self.max_points_per_call = None if max_points_per_call is None else int(max_points_per_call)
        self.calls_used, self.rows_used = 0, 0
        self._receipts: list[dict[str, Any]] = []
        self.replay_callback_id = f"u4_active_query_oracle:{self.scope_tag}:{self.lineage_id}:{self.seed}"
        self.replay_identity = self.replay_callback_id
    def reveal_domain(self, domain: str, max_ctx_t: float | None = None) -> None:
        if "ctx_t" in self._domains[domain]["feature_names"]:
            if max_ctx_t is None or not math.isfinite(max_ctx_t):
                raise ValueError("A temporal domain requires a finite observed ctx_t")
            max_ctx_t = max(max_ctx_t, self.revealed_domains.get(domain, -math.inf))
        self.revealed_domains[domain] = max_ctx_t
    def reveal_observation(self, obs: WorldObservation) -> None:
        idx = obs.feature_names.index("ctx_t") if "ctx_t" in obs.feature_names else None
        self.reveal_domain(obs.domain, max(row[idx] for row in obs.x_rows) if idx is not None else None)
    def allowed_domains(self) -> tuple[str, ...]:
        return tuple(sorted(self.revealed_domains if self.enforce_causal_reveal else self._domains))
    def allowed_bounds(self, domain: str) -> tuple[tuple[float, float], ...]:
        if domain not in self.allowed_domains():
            raise KeyError(f"Domain {domain!r} is not registered in {self.scope_tag} oracle")
        entry = self._domains[domain]
        return tuple((lo, min(hi, self.revealed_domains[domain]) if self.enforce_causal_reveal and f == "ctx_t" else hi)
                     for f, (lo, hi) in zip(entry["feature_names"], entry["bounds"]))
    def public_spec(self) -> dict[str, Any]:
        return {
            "lineage_id": self.lineage_id, "scope_tag": self.scope_tag, "allowed_domains": list(self.allowed_domains()),
            "feature_names_by_domain": {d: list(self._domains[d]["feature_names"]) for d in self.allowed_domains()},
            "allowed_bounds_by_domain": {d: [[float(lo), float(hi)] for lo, hi in self.allowed_bounds(d)] for d in self.allowed_domains()},
            "max_calls": self.max_calls, "max_total_rows": self.max_total_rows, "max_points_per_call": self.max_points_per_call,
        }
    def usage_summary(self) -> dict[str, Any]:
        return {"calls_used": int(self.calls_used), "rows_used": int(self.rows_used), "max_calls": self.max_calls, "max_total_rows": self.max_total_rows, "receipts": deepcopy(self._receipts)}
    def clone_budget_clean(self, *, causal_reveal: bool = False, max_calls: int | None = None, max_total_rows: int | None = None, max_points_per_call: int | None = None) -> "U4ActiveQueryOracle":
        return U4ActiveQueryOracle(
            lineage_id=self.lineage_id, seed=self.seed, mechanism=self._mechanism, domain_entries=self._domains, scope_tag=self.scope_tag, enforce_causal_reveal=causal_reveal or self.enforce_causal_reveal,
            max_calls=self.max_calls if max_calls is None else max_calls,
            max_total_rows=self.max_total_rows if max_total_rows is None else max_total_rows,
            max_points_per_call=self.max_points_per_call if max_points_per_call is None else max_points_per_call,
        )
    def __call__(
        self, domain: str, feature_names: tuple[str, ...], rows: list[tuple[float, ...]],
        is_interventional: bool = False, intervened_var: str | None = None,
    ) -> list[float]:
        if domain not in self.allowed_domains():
            raise KeyError(f"Active query outside permitted {self.scope_tag} domain set: {domain!r}")
        entry = self._domains[domain]
        expected_features = tuple(entry["feature_names"])
        if tuple(feature_names) != expected_features:
            raise ValueError(f"Feature mismatch for {domain!r}: expected {expected_features}, got {tuple(feature_names)}")
        if not rows:
            raise ValueError("Active query requires at least one coordinate row")
        n_rows = len(rows)
        if self.max_points_per_call is not None and n_rows > self.max_points_per_call:
            raise ValueError(f"Query row count {n_rows} exceeds max_points_per_call={self.max_points_per_call}")
        if self.max_calls is not None and self.calls_used + 1 > self.max_calls:
            raise RuntimeError(f"Active query call budget exhausted ({self.calls_used}/{self.max_calls})")
        if self.max_total_rows is not None and self.rows_used + n_rows > self.max_total_rows:
            raise RuntimeError(f"Active query row budget exhausted ({self.rows_used + n_rows}/{self.max_total_rows})")
        if is_interventional and intervened_var is not None and intervened_var not in expected_features:
            raise ValueError(f"Invalid intervened_var {intervened_var!r} for {domain!r}")
        bounds = self.allowed_bounds(domain)
        clean_rows: list[tuple[float, ...]] = []
        for r_idx, raw_row in enumerate(rows):
            if len(raw_row) != len(expected_features):
                raise ValueError(f"Row {r_idx} width {len(raw_row)} != {len(expected_features)}")
            vals = tuple(float(v) for v in raw_row)
            if any(not math.isfinite(v) for v in vals):
                raise ValueError(f"Non-finite coordinate in active query row {r_idx}")
            for c_idx, (val, (lo, hi)) in enumerate(zip(vals, bounds)):
                if val < float(lo) - 1e-9 or val > float(hi) + 1e-9:
                    raise ValueError(f"Coordinate {expected_features[c_idx]}={val} outside bounds [{lo}, {hi}] on {domain!r}")
            clean_rows.append(vals)
        x_arr = np.asarray(clean_rows, dtype=float).reshape(n_rows, len(expected_features))
        y_clean = self._mechanism.evaluate_domain(entry["dom_spec"], x_arr)
        sigma, slot_key = float(entry["noise_std"]), str(entry["slot_noise_key"])
        noisy = [
            round(float(yv + _box_muller_noise(self.seed, slot_key, i, rt, is_interventional, intervened_var, sigma)), 8)
            for i, (yv, rt) in enumerate(zip(y_clean, clean_rows))
        ]
        self.calls_used += 1
        self.rows_used += n_rows
        self._receipts.append({"call_index": self.calls_used - 1, "domain": domain, "n_rows": n_rows, "is_interventional": bool(is_interventional)})
        return noisy

@dataclass(frozen=True)
class NestedCalibrationTask:
    task_id: str
    domain: str
    feature_names: tuple[str, ...]
    calibration_by_n: dict[int, WorldObservation]
    probes: tuple[EvaluationProbe, ...]

@dataclass(frozen=True)
class U4EpisodeSpec:
    episode_index: int
    generation_index: int
    observations: tuple[WorldObservation, ...]
    eval_probes: tuple[EvaluationProbe, ...]
    retention_probes: tuple[EvaluationProbe, ...] = ()

@dataclass
class U4PrivateTruth:
    archetype: str
    variant: int
    base_params: dict[str, float]
    sentinel_generation: int
    sentinel_episode_index: int
    domain_roles: dict[str, str]
    domain_specs: dict[str, dict[str, Any]]
    episode_regimes: tuple[str, ...]
    nested_task_roles: dict[str, str]
    twin_branch: str | None = None
    mutated_scale: float | None = None

@dataclass
class U4LineageSpec:
    lineage_id: str
    suite: str
    scale: str
    seed: int
    generations: int
    episodes: tuple[U4EpisodeSpec, ...]
    nested_calibration_tasks: tuple[NestedCalibrationTask, ...]
    terminal_probes: tuple[EvaluationProbe, ...]
    oracle: U4ActiveQueryOracle
    calibration_oracle: U4ActiveQueryOracle
    private_truth: U4PrivateTruth = field(repr=False)
    def public_observations(self, upto_episode: int | None = None) -> tuple[WorldObservation, ...]:
        eps = self.episodes if upto_episode is None else self.episodes[: int(upto_episode) + 1]
        return tuple(obs for ep in eps for obs in ep.observations)
    def online_oracle(self, max_calls: int, points: int, upto_episode: int = -1) -> U4ActiveQueryOracle:
        oracle = self.oracle.clone_budget_clean(causal_reveal=True, max_calls=max_calls, max_total_rows=max_calls * points, max_points_per_call=points)
        for obs in self.public_observations(upto_episode):
            oracle.reveal_observation(obs)
        return oracle
    def generation_episodes(self, generation_index: int) -> tuple[U4EpisodeSpec, ...]:
        return tuple(ep for ep in self.episodes if ep.generation_index == int(generation_index))
    def public_prefix_digest(self, upto_episode: int | None = None) -> str:
        return public_prefix_digest(self, upto_episode=upto_episode)
    def scoring_truth_digest(self) -> str:
        groups = [probes for ep in self.episodes for probes in (ep.eval_probes, ep.retention_probes)]
        groups.extend([self.terminal_probes, *(t.probes for t in self.nested_calibration_tasks)])
        return canonical_json_hash({"probes": [[vars(p) for p in group] for group in groups], "nested_task_roles": self.private_truth.nested_task_roles, "domain_roles": self.private_truth.domain_roles, "sentinel_episode_index": self.private_truth.sentinel_episode_index}, length=64)
    def public_metadata(self) -> dict[str, Any]:
        obs = self.public_observations()
        return {"lineage_id": self.lineage_id, "suite": self.suite, "scale": self.scale, "generations": int(self.generations), "n_episodes": len(self.episodes), "public_domains": sorted({o.domain for o in obs}), "public_prefix_digest": public_prefix_digest(obs), "serialized_tokens": estimate_serialized_prefix_tokens(obs)}

def _extract_observations(spec_or_obs: U4LineageSpec | Iterable[WorldObservation], *, upto_episode: int | None = None) -> tuple[WorldObservation, ...]:
    if isinstance(spec_or_obs, U4LineageSpec):
        return spec_or_obs.public_observations(upto_episode=upto_episode)
    obs_tuple = tuple(spec_or_obs)
    return obs_tuple if upto_episode is None else tuple(o for o in obs_tuple if o.step_index <= int(upto_episode))

def public_prefix_digest(spec_or_observations: U4LineageSpec | Iterable[WorldObservation], *, upto_episode: int | None = None) -> str:
    """Deterministic SHA-256 digest over public observations in `D_{<=t}` (plus nested calibration slices)."""
    if isinstance(spec_or_observations, U4LineageSpec):
        obs_payload = [o.to_dict() for o in spec_or_observations.public_observations(upto_episode=upto_episode)]
        cal_payload = [
            {"task_id": t.task_id, "domain": t.domain, "feature_names": list(t.feature_names), "cal": {str(k): t.calibration_by_n[k].to_dict() for k in sorted(t.calibration_by_n)}}
            for t in spec_or_observations.nested_calibration_tasks
        ] if upto_episode is None else []
        payload: Any = {"observations": obs_payload, "nested_calibration": cal_payload}
    else:
        payload = [o.to_dict() for o in _extract_observations(spec_or_observations, upto_episode=upto_episode)]
    return canonical_json_hash(payload, length=64)

def estimate_serialized_prefix_tokens(observations: U4LineageSpec | Iterable[WorldObservation], *, upto_episode: int | None = None) -> dict[str, Any]:
    """Report exact UTF-8 byte lengths & deterministic approximate BPE token counts of cumulative public history."""
    obs_list = _extract_observations(observations, upto_episode=upto_episode)
    canonical_json = json.dumps([o.to_dict() for o in obs_list], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    lines: list[str] = []
    total_rows = 0
    for o in obs_list:
        lines.append(f"# {o.evidence_id} step={o.step_index} domain={o.domain} tol={o.tolerance:.4f} cols={','.join(o.feature_names)},y")
        lines.extend(f"{','.join(f'{v:.6f}' for v in row)},{y_val:.6f}" for row, y_val in zip(o.x_rows, o.y_values))
        total_rows += len(o.x_rows)
    tabular_text = "\n".join(lines)
    tab_bpe = len(_BPE_TOKEN_RE.findall(tabular_text))
    return {
        "n_observations": len(obs_list), "n_rows": int(total_rows),
        "utf8_bytes": len(canonical_json.encode("utf-8")), "tabular_utf8_bytes": len(tabular_text.encode("utf-8")),
        "approx_bpe_tokens": len(_BPE_TOKEN_RE.findall(canonical_json)), "approx_tabular_bpe_tokens": int(tab_bpe),
        "long_context_pressure": bool(tab_bpe >= 32_000),
    }

def _assert_clean_public_observation(obs: WorldObservation, *, max_allowed_step: int | None = None) -> None:
    if obs.noise_std_hint is not None:
        raise AssertionError(f"Zero-leakage violation: noise_std_hint exposed on {obs.evidence_id}")
    if max_allowed_step is not None and obs.step_index > max_allowed_step:
        raise AssertionError(f"Future step_index {obs.step_index} > {max_allowed_step} leaked in {obs.evidence_id}")
    if not U4_NEUTRAL_DOMAIN_RE.match(obs.domain) or not set(obs.feature_names).issubset(U4_ALLOWED_PUBLIC_FEATURES):
        raise AssertionError(f"Non-neutral domain/features ({obs.domain!r}, {obs.feature_names!r}) in {obs.evidence_id}")
    raw = {k: v for k, v in obs.to_dict().items() if not (k == "noise_std_hint" and v is None)}
    serialized_low = json.dumps(raw, sort_keys=True).lower()
    for token in (*FORBIDDEN_OBSERVATION_KEYS, *U4_CANARY_FORBIDDEN_STRINGS):
        if token.lower() in serialized_low:
            raise AssertionError(f"Forbidden/canary token {token!r} found in {obs.evidence_id}")

def assert_u4_zero_leakage(spec: U4LineageSpec) -> None:
    """Verify strictly that NO public observation, metadata, or oracle spec leaks private/canary information."""
    last_step = -1
    for ep in spec.episodes:
        for obs in ep.observations:
            if obs.step_index < last_step:
                raise AssertionError(f"Non-monotonic step_index {obs.step_index} < {last_step}")
            last_step = obs.step_index
            _assert_clean_public_observation(obs, max_allowed_step=obs.step_index)
        for pr in (*ep.eval_probes, *ep.retention_probes):
            if not U4_NEUTRAL_DOMAIN_RE.match(pr.domain) or pr.active_after_step < last_step:
                raise AssertionError(f"Invalid probe metadata on {pr.probe_id}")
    for task in spec.nested_calibration_tasks:
        if tuple(sorted(task.calibration_by_n.keys())) != U4_NESTED_CAL_SIZES:
            raise AssertionError(f"Nested calibration keys mismatch on {task.task_id}")
        for n_cal, obs in task.calibration_by_n.items():
            if len(obs.x_rows) != n_cal:
                raise AssertionError(f"Expected {n_cal} rows in {obs.evidence_id}, got {len(obs.x_rows)}")
            _assert_clean_public_observation(obs)
    for name, payload in (("public_metadata", spec.public_metadata()), ("oracle_public_spec", spec.oracle.public_spec()), ("cal_oracle_spec", spec.calibration_oracle.public_spec())):
        low = json.dumps(payload, sort_keys=True).lower()
        for fk in (*FORBIDDEN_OBSERVATION_KEYS, *U4_CANARY_FORBIDDEN_STRINGS):
            if fk.lower() in low:
                raise AssertionError(f"Zero-leakage violation in {name}: leaked {fk!r}")

def _make_obs(evidence_id: str, step_index: int, domain: str, feature_names: tuple[str, ...], x_arr: np.ndarray, y_arr: np.ndarray, tolerance: float) -> WorldObservation:
    x_rows = tuple(tuple(round(float(v), 8) for v in row) for row in x_arr)
    y_vals = tuple(round(float(v), 8) for v in y_arr)
    return WorldObservation(evidence_id, int(step_index), domain, feature_names, x_rows, y_vals, round(float(tolerance), 8), noise_std_hint=None, observable_context={})

def _make_eval_probe(probe_id: str, probe_kind: str, domain: str, feature_names: tuple[str, ...], x_arr: np.ndarray, y_arr: np.ndarray, tolerance: float, active_after_step: int) -> EvaluationProbe:
    x_rows = tuple(tuple(round(float(v), 8) for v in row) for row in x_arr)
    y_vals = tuple(round(float(v), 8) for v in y_arr)
    return EvaluationProbe(probe_id, probe_kind, domain, feature_names, x_rows, y_vals, round(float(tolerance), 8), active_after_step=int(active_after_step))

def _sample_base_mechanism(rng: np.random.Generator, archetype: str) -> U4LatentMechanism:
    variant = 0 if archetype == "P4" else int(rng.integers(0, 2))
    a_lo, a_hi = (4.2, 4.8) if archetype == "P4" else ((4.3, 5.2) if variant == 0 else (3.1, 3.8))
    b_lo, b_hi = (1.05, 1.30) if archetype == "P4" else ((1.05, 1.40) if variant == 0 else (0.85, 1.15))
    params = {"a": round(float(rng.uniform(a_lo, a_hi)), 4), "b": round(float(rng.uniform(b_lo, b_hi)), 4), "u_c": 2.05, "gamma_a": round(float(rng.uniform(0.56, 0.72)), 4), "gamma_b": round(float(rng.uniform(0.58, 0.76)), 4), "m_a": round(float(rng.uniform(0.88, 1.10)), 4), "m_b": round(float(rng.uniform(1.00, 1.24)), 4)}
    return U4LatentMechanism(variant=variant, base_params=params)

def _make_domain_spec(
    rng: np.random.Generator, role: str, *, ref_gauge: bool = False, permuted_roles: bool = False,
) -> tuple[tuple[str, ...], dict[str, Any], tuple[tuple[float, float], ...]]:
    drv, diag = (1, 0) if permuted_roles else (0, 1)
    s_val = 1.0 if ref_gauge else round(float(rng.uniform(0.82, 1.24)), 4)
    a_val = 1.0 if ref_gauge else round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.92, 1.38)), 4)
    c_val = 0.0 if ref_gauge else round(float(rng.choice([-0.25, 0.0, 0.25])), 4)
    bounds_2d = ((-1.25, 1.25), (0.02, 6.20)) if permuted_roles else ((0.02, 6.20), (-1.25, 1.25))
    if role in {"family_a_relift", "family_a_sentinel", "family_a_shared", "sparse_good_prior", "wormhole_scaled_permuted"}:
        return ("x0", "x1"), {"kind": "fam_a", "drv": drv, "diag": diag, "s": s_val, "A": a_val, "c": c_val}, bounds_2d
    if role == "family_b_control":
        return ("x0", "x1"), {"kind": "fam_b","drv": drv, "diag": diag, "s": s_val, "A": a_val, "c": c_val}, bounds_2d
    if role == "family_a_local_exception":
        delta = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(2.35, 2.95)), 4)
        return ("x0", "x1"), {"kind": "fam_a_exc", "drv": drv, "diag": diag, "s": s_val, "A": a_val, "c": c_val, "delta_exc": delta, "z_cut": 0.15}, bounds_2d
    if role == "underdetermined":
        return ("x0", "x1"), {"kind": "fam_a" if int(rng.integers(0, 2)) == 0 else "fam_b","drv": 0, "diag": 1, "s": s_val, "A": abs(a_val), "c": c_val}, bounds_2d
    if role == "superseded_reemergence":
        return ("x0", "x1"), {"kind": "fam_a_superseded", "drv": 0, "diag": 1, "s": s_val, "A": a_val, "c": c_val}, bounds_2d
    if role in {"novel_mechanism", "sparse_bad_prior"}:
        if int(rng.integers(0, 2)) == 0:
            spec = {"kind": "novel_wave", "drv": 0, "diag": 1, "s": 1.0, "A": round(float(rng.uniform(1.85, 2.45)), 4), "omega": round(float(rng.uniform(1.75, 2.25)), 4), "beta": round(float(rng.uniform(0.35, 0.65)), 4), "c": c_val}
        else:
            spec = {"kind": "novel_surge", "drv": 0, "diag": 1, "s": 1.0, "A": round(float(rng.uniform(3.20, 4.10)), 4), "decay": round(float(rng.uniform(0.75, 1.10)), 4), "beta": round(float(rng.uniform(0.35, 0.65)), 4), "c": c_val}
        return ("x0", "x1"), spec, bounds_2d
    if role == "temporal_drift":
        spec = {"kind": "temporal_drift", "drv": 0, "diag": 1, "ctx_col": 2, "s": s_val, "A": abs(a_val), "c": c_val, "m0": 0.55, "alpha_drift": round(float(rng.uniform(2.35, 3.05)), 4), "beta_drift": round(float(rng.uniform(-0.85, -0.55)), 4)}
        return ("x0", "x1", "ctx_t"), spec, ((0.02, 5.50), (-1.25, 1.25), (0.0, 2.0))
    raise ValueError(f"Unsupported domain role: {role!r}")

def _sample_x_matrix(rng: np.random.Generator, dom_spec: dict[str, Any], *, n_rows: int, u_lo: float, u_hi: float, zero_diag: bool = False, ctx_bounds: tuple[float, float] | None = None) -> np.ndarray:
    s_val, drv, diag = float(dom_spec.get("s", 1.0)), int(dom_spec.get("drv", 0)), int(dom_spec.get("diag", 1))
    n_cols = 3 if dom_spec["kind"] == "temporal_drift" else 2
    x_mat = np.zeros((n_rows, n_cols), dtype=float)
    x_mat[:, drv] = _jitter_grid(rng, u_lo / s_val, u_hi / s_val, n_rows)
    x_mat[:, diag] = np.zeros(n_rows, dtype=float) if zero_diag else _symmetric_diag_grid(rng, n_rows)
    if n_cols == 3:
        lo_c, hi_c = (0.02, 0.20) if ctx_bounds is None else ctx_bounds
        x_mat[:, 2] = _jitter_grid(rng, lo_c, hi_c, n_rows)
    return x_mat

def _build_episode_plan(rng: np.random.Generator, scale: str, archetype: str) -> tuple[list[tuple[str, str, dict[str, Any]]], int, int]:
    """Return `(episode_blueprint_list, sentinel_gen, sentinel_ep_idx)` with randomized positions."""
    if scale == "small":
        mid = [("d_sent", "shared_counterexample", {}), ("d_undet", "underdetermined_prefix", {})]
        if int(rng.choice([4, 5])) == 5:
            mid.reverse()
        plan = [
            ("d_relift", "low_identifiable", {}), ("d_sent", "low_identifiable", {}),
            ("d_b0", "family_b_low", {}), ("d_drift", "temporal_drift_early", {}),
            *mid, ("d_exc", "local_exception", {}), ("d_drift", "temporal_drift_late", {}),
        ]
        sent_ep = next(i for i, item in enumerate(plan) if item[1] == "shared_counterexample")
        return plan, sent_ep // 4, sent_ep
    sentinel_gen = int(rng.choice([2, 3]))
    other_mid = 3 if sentinel_gen == 2 else 2
    shuf = lambda items: [items[int(i)] for i in rng.permutation(len(items))]
    gen_blocks: list[list[tuple[str, str, dict[str, Any]]]] = [[] for _ in range(6)]
    gen_blocks[0] = [("d_relift", "low_identifiable", {})] + shuf([("d_sent", "low_identifiable", {}), ("d_b0", "family_b_low", {}), ("d_drift", "temporal_drift_early", {})])
    gen_blocks[1] = shuf([("d_a1", "low_identifiable", {}), ("d_worm", "scaled_permuted_wormhole", {}), ("d_b1", "family_b_low", {}), ("d_undet", "underdetermined_prefix", {})])
    gen_blocks[other_mid] = shuf([("d_a2", "low_identifiable", {}), ("d_novel", "novel_mechanism", {}), ("d_a1", "exact_revisit", {}), ("d_exc", "local_exception", {})])
    gen_blocks[sentinel_gen] = shuf([("d_sent", "shared_counterexample", {}), ("d_sp_good", "sparse_good_prior", {"n_cal": 3 if archetype == "P3" else 4}), ("d_sp_bad", "sparse_bad_prior", {"n_cal": 4}), ("d_b0", "exact_revisit", {})])
    extra_14 = {"P1": ("d_extra_0", "low_identifiable", {}), "P2": ("d_extra_0", "family_b_low", {}), "P3": ("d_extra_0", "sparse_good_prior", {"n_cal": 3}), "P4": ("d_worm", "exact_revisit", {})}[archetype]
    gen_blocks[4] = shuf([("d_a2", "revealed_regime_refinement", {}), ("d_drift", "temporal_drift_late", {}), ("d_reemerge", "superseded_reemergence", {}), extra_14])
    gen_blocks[5] = shuf({
        "P1": [("d_extra_1", "local_exception", {}), ("d_extra_0", "revealed_regime_refinement", {}), ("d_relift", "exact_revisit", {}), ("d_reemerge", "exact_revisit", {})],
        "P2": [("d_extra_1", "underdetermined_prefix", {}), ("d_b1", "revealed_regime_family_b", {}), ("d_extra_0", "revealed_regime_family_b", {}), ("d_a1", "exact_revisit", {})],
        "P3": [("d_extra_1", "sparse_bad_prior", {"n_cal": 3}), ("d_sp_good", "exact_revisit", {}), ("d_worm", "exact_revisit", {}), ("d_novel", "exact_revisit", {})],
        "P4": [("d_extra_0", "scaled_permuted_wormhole", {}), ("d_extra_1", "superseded_reemergence", {}), ("d_sent", "exact_revisit", {}), ("d_reemerge", "exact_revisit", {})],
    }[archetype])
    plan_24 = [ep for block in gen_blocks for ep in block]
    sentinel_ep_idx = next(i for i, item in enumerate(plan_24) if item[1] == "shared_counterexample")
    target_eps = U4_SCALE_PRESETS[scale]["n_episodes"]
    if target_eps == 24:
        return plan_24, sentinel_gen, sentinel_ep_idx
    n_scale_doms = U4_SCALE_PRESETS[scale]["n_domains"]
    cycle_modes = ("exact_revisit", "scaled_permuted_wormhole", "sparse_good_prior", "sparse_bad_prior", "local_exception", "superseded_reemergence", "temporal_drift_step", "revealed_regime_refinement")
    extended = list(plan_24)
    for ep_i in range(24, target_eps):
        mode = cycle_modes[(ep_i - 24) % len(cycle_modes)]
        slot_name = f"d_scale_{(ep_i - 24) % max(n_scale_doms - 16, 2):02d}"
        if mode == "exact_revisit":
            slot_name = ("d_a1", "d_b0", "d_worm", "d_reemerge")[(ep_i - 24) % 4]
        elif mode == "temporal_drift_step":
            slot_name = "d_drift"
        extended.append((slot_name, mode, {"n_cal": 4} if mode in {"sparse_good_prior", "sparse_bad_prior"} else {"epoch": (ep_i - 24) // 8}))
    return extended, sentinel_gen, sentinel_ep_idx

def _build_nested_calibration_tasks(
    lineage_id: str, seed: int, mechanism: U4LatentMechanism, cal_domain_ids: list[str], sigma_cal: float,
) -> tuple[tuple[NestedCalibrationTask, ...], U4ActiveQueryOracle, dict[str, str]]:
    rng = np.random.default_rng(seed + 700_003)
    prior_kinds = ["good_prior", "good_prior", "bad_prior", "bad_prior"]
    perm = rng.permutation(4)
    tasks: list[NestedCalibrationTask] = []
    oracle_entries, task_roles = {}, {}
    for idx, p_idx in enumerate(perm):
        p_kind = prior_kinds[int(p_idx)]
        dom_id = cal_domain_ids[idx]
        role = "sparse_good_prior" if p_kind == "good_prior" else "sparse_bad_prior"
        fnames, dom_spec, bounds = _make_domain_spec(rng, role, permuted_roles=(idx % 2 == 1 and p_kind == "good_prior"))
        slot_key = f"ncal_slot_{idx:02d}"
        x_master = _sample_x_matrix(rng, dom_spec, n_rows=16, u_lo=0.12, u_hi=3.90)
        y_clean = mechanism.evaluate_domain(dom_spec, x_master)
        y_master = np.array([y_clean[r] + _box_muller_noise(seed + 700_003, slot_key, r, tuple(x_master[r]), False, None, sigma_cal) for r in range(16)], dtype=float)
        tol = round(max(3.6 * sigma_cal, 0.085), 4)
        cal_by_n = {n_cal: _make_obs(f"{lineage_id}_ncal_{idx:02d}_n{n_cal:02d}", _CALIBRATION_STEP_BASE + idx * 32 + n_cal, dom_id, fnames, x_master[:n_cal], y_master[:n_cal], tol) for n_cal in U4_NESTED_CAL_SIZES}
        x_probe = _sample_x_matrix(rng, dom_spec, n_rows=20, u_lo=0.25, u_hi=4.70)
        for r_i in range(len(x_probe)):
            if float(np.min(np.linalg.norm(x_master - x_probe[r_i], axis=1))) < 0.05:
                x_probe[r_i, 0] = min(float(x_probe[r_i, 0]) + 0.137, 4.95)
        task_id = f"{lineage_id}_ncal_{idx:02d}"
        probe = _make_eval_probe(f"{task_id}_pr_00", "cross_domain_transfer", dom_id, fnames, x_probe, mechanism.evaluate_domain(dom_spec, x_probe), round(tol + 0.025, 4), 0)
        tasks.append(NestedCalibrationTask(task_id=task_id, domain=dom_id, feature_names=fnames, calibration_by_n=cal_by_n, probes=(probe,)))
        task_roles[task_id] = p_kind
        oracle_entries[dom_id] = {"feature_names": fnames, "dom_spec": dom_spec, "bounds": bounds, "noise_std": sigma_cal, "slot_noise_key": slot_key}
    return tuple(tasks), U4ActiveQueryOracle(lineage_id=lineage_id, seed=seed + 700_003, mechanism=mechanism, domain_entries=oracle_entries, scope_tag="calibration"), task_roles

def build_u4_lineage(
    suite: str = "pilot", index: int = 0, *, scale: str = "medium",
    archetype: str | None = None, seed_override: int | None = None, lineage_id_override: str | None = None,
) -> U4LineageSpec:
    """Construct one complete 4-regime continual lineage world with shuffled neutral domain IDs."""
    if scale not in U4_SCALE_PRESETS or suite not in U4_SUITE_CONFIGS:
        raise ValueError(f"Invalid suite={suite!r} or scale={scale!r}")
    suite_cfg = U4_SUITE_CONFIGS[suite]
    if index < 0 or index >= int(suite_cfg["max_n"]):
        raise ValueError(f"Index {index} out of range [0, {int(suite_cfg['max_n']) - 1}] for suite {suite!r}")
    preset = U4_SCALE_PRESETS[scale]
    n_episodes, generations, n_stream_domains = int(preset["n_episodes"]), int(preset["generations"]), int(preset["n_domains"])
    eps_per_gen = n_episodes // generations
    preset_offset = {"small": 0, "medium": 5000, "large": 10000, "extra": 15000}[scale]
    seed = int(seed_override) if seed_override is not None else int(suite_cfg["base_seed"]) + (preset_offset if suite == "scale" else 0) + int(suite_cfg["stride"]) * int(index)
    default_id = f"{suite_cfg['prefix']}_{scale}_{index:02d}" if suite == "scale" else f"{suite_cfg['prefix']}_{index:02d}"
    lineage_id = str(lineage_id_override) if lineage_id_override is not None else default_id
    chosen_archetype = archetype if archetype is not None else U4_PILOT_ARCHETYPES[index % 4]
    if chosen_archetype not in U4_PILOT_ARCHETYPES:
        raise ValueError(f"Unknown archetype {chosen_archetype!r}")
    rng = np.random.default_rng(seed)
    mechanism = _sample_base_mechanism(rng, chosen_archetype)
    shuffled_ids = [f"d_{int(i):02d}" for i in rng.permutation(n_stream_domains + 4)]
    stream_dom_ids, cal_dom_ids = shuffled_ids[:n_stream_domains], shuffled_ids[n_stream_domains:]
    core_slots = [
        ("d_relift", "family_a_relift", False, False), ("d_sent", "family_a_sentinel", True, False),
        ("d_b0", "family_b_control", False, False), ("d_drift", "temporal_drift", False, False),
        ("d_undet", "underdetermined", False, False), ("d_exc", "family_a_local_exception", False, False),
        ("d_a1", "family_a_shared", False, False), ("d_worm", "wormhole_scaled_permuted", False, True),
        ("d_b1", "family_b_control", False, False), ("d_a2", "family_a_shared", False, False),
        ("d_novel", "novel_mechanism", False, False), ("d_sp_good", "sparse_good_prior", False, False),
        ("d_sp_bad", "sparse_bad_prior", False, False), ("d_reemerge", "superseded_reemergence", False, False),
    ]
    extra_map = {
        "P1": [("d_extra_0", "family_a_shared", False, False), ("d_extra_1", "family_a_local_exception", False, False)],
        "P2": [("d_extra_0", "family_b_control", False, False), ("d_extra_1", "underdetermined", False, False)],
        "P3": [("d_extra_0", "sparse_good_prior", False, False), ("d_extra_1", "sparse_bad_prior", False, False)],
        "P4": [("d_extra_0", "wormhole_scaled_permuted", False, True), ("d_extra_1", "superseded_reemergence", False, False)],
    }[chosen_archetype]
    all_slot_defs = list(core_slots[:n_stream_domains]) + (extra_map if n_stream_domains >= 16 else [])
    scale_cycle = ("wormhole_scaled_permuted", "sparse_good_prior", "sparse_bad_prior", "family_a_local_exception", "superseded_reemergence", "family_a_shared", "family_b_control")
    for ext_i in range(max(0, n_stream_domains - len(all_slot_defs))):
        r_name = scale_cycle[ext_i % len(scale_cycle)]
        all_slot_defs.append((f"d_scale_{ext_i:02d}", r_name, False, r_name == "wormhole_scaled_permuted"))
    slot_to_dom, domain_roles, domain_specs, oracle_entries = {}, {}, {}, {}
    base_sigma, sparse_sigma = (0.015, 0.022) if chosen_archetype == "P4" else (0.020, 0.030)
    for idx_s, (slot_key, role_name, is_ref, is_perm) in enumerate(all_slot_defs):
        dom_id = stream_dom_ids[idx_s]
        fnames, d_spec, bounds = _make_domain_spec(rng, role_name, ref_gauge=is_ref, permuted_roles=is_perm)
        sig = sparse_sigma if role_name in {"sparse_good_prior", "sparse_bad_prior"} else base_sigma
        slot_to_dom[slot_key], domain_roles[dom_id] = dom_id, role_name
        domain_specs[dom_id] = {"feature_names": fnames, "dom_spec": d_spec, "bounds": bounds, "noise_std": sig}
        oracle_entries[dom_id] = {"feature_names": fnames, "dom_spec": d_spec, "bounds": bounds, "noise_std": sig, "slot_noise_key": f"stream_slot_{idx_s:02d}"}
    plan, sentinel_gen, sentinel_ep_idx = _build_episode_plan(rng, scale, chosen_archetype)
    episodes: list[U4EpisodeSpec] = []
    episode_regimes: list[str] = []
    visited_domains: list[tuple[str, tuple[float, float] | None]] = []
    probe_rng = np.random.default_rng(seed + 300_007)
    for ep_idx, (slot_key, ep_mode, ep_cfg) in enumerate(plan):
        gen_idx = min(ep_idx // eps_per_gen, generations - 1)
        dom_id = slot_to_dom[slot_key]
        info = domain_specs[dom_id]
        fnames, d_spec, sig = info["feature_names"], info["dom_spec"], float(info["noise_std"])
        slot_noise_key = oracle_entries[dom_id]["slot_noise_key"]
        ctx_win, zero_diag = None, False
        if ep_mode in {"low_identifiable", "family_b_low", "scaled_permuted_wormhole"}:
            n_rows, u_lo, u_hi = 18, 0.10, 1.15
        elif ep_mode == "underdetermined_prefix":
            n_rows, u_lo, u_hi, zero_diag = 16, 0.10, 1.15, True
        elif ep_mode in {"shared_counterexample", "revealed_regime_refinement", "revealed_regime_family_b", "superseded_reemergence"}:
            n_rows, u_lo, u_hi = 20, 0.15, 4.90
        elif ep_mode == "local_exception":
            n_rows, u_lo, u_hi = 20, 0.22, 1.72
        elif ep_mode in {"sparse_good_prior", "sparse_bad_prior"}:
            n_rows, u_lo, u_hi = int(ep_cfg.get("n_cal", 4)), 0.18, 3.60
        elif ep_mode == "novel_mechanism":
            n_rows, u_lo, u_hi = 18, 0.12, 3.80
        elif ep_mode == "temporal_drift_early":
            n_rows, u_lo, u_hi, ctx_win = 18, 0.12, 2.40, (0.02, 0.20)
        elif ep_mode == "temporal_drift_late":
            n_rows, u_lo, u_hi, ctx_win = 18, 0.12, 2.40, (1.15, 1.45)
        elif ep_mode == "temporal_drift_step":
            base_c = min(0.25 + 0.22 * (int(ep_cfg.get("epoch", 1)) % 6), 1.65)
            n_rows, u_lo, u_hi, ctx_win = 14, 0.12, 2.40, (base_c, base_c + 0.18)
        else:
            seen_high = ep_idx >= sentinel_ep_idx and domain_roles[dom_id] in {"family_a_sentinel", "superseded_reemergence", "sparse_good_prior"}
            n_rows, u_lo, u_hi = 12, 0.14, (4.10 if seen_high else 1.28)
        x_obs = _sample_x_matrix(rng, d_spec, n_rows=n_rows, u_lo=u_lo, u_hi=u_hi, zero_diag=zero_diag, ctx_bounds=ctx_win)
        y_clean = mechanism.evaluate_domain(d_spec, x_obs)
        y_obs = np.array([y_clean[r] + _box_muller_noise(seed, f"{slot_noise_key}_ep{ep_idx:03d}", r, tuple(x_obs[r]), False, None, sig) for r in range(n_rows)], dtype=float)
        tol = round(max(3.75 * sig, 0.075), 4)
        obs = _make_obs(f"{lineage_id}_ep_{ep_idx:03d}_obs_00", ep_idx, dom_id, fnames, x_obs, y_obs, tol)
        pr_u_hi = 4.45 if (ep_idx >= sentinel_ep_idx and domain_roles[dom_id].startswith("family_a")) or u_hi > 2.0 else 1.35
        x_pr = _sample_x_matrix(probe_rng, d_spec, n_rows=12, u_lo=0.20, u_hi=pr_u_hi, ctx_bounds=ctx_win)
        eval_probes = [_make_eval_probe(f"{lineage_id}_ep_{ep_idx:03d}_pr_00", "transition_ood" if pr_u_hi > 2.0 else "limiting_case", dom_id, fnames, x_pr, mechanism.evaluate_domain(d_spec, x_pr), round(tol + 0.020, 4), ep_idx)]
        if ep_mode == "shared_counterexample":
            sib_idx = 1
            for prev_dom, _ in visited_domains:
                if prev_dom != dom_id and domain_roles.get(prev_dom) in {"family_a_shared", "family_a_relift"}:
                    sib_info = domain_specs[prev_dom]
                    x_sib = _sample_x_matrix(probe_rng, sib_info["dom_spec"], n_rows=12, u_lo=2.20, u_hi=4.50)
                    eval_probes.append(_make_eval_probe(f"{lineage_id}_ep_{ep_idx:03d}_pr_{sib_idx:02d}", "transition_ood", prev_dom, sib_info["feature_names"], x_sib, mechanism.evaluate_domain(sib_info["dom_spec"], x_sib), round(tol + 0.025, 4), ep_idx))
                    sib_idx += 1
        retention_probes: list[EvaluationProbe] = []
        if visited_domains and ((ep_idx + 1) % 2 == 0 or (ep_idx + 1) % eps_per_gen == 0):
            for h_i, (h_dom, h_ctx) in enumerate(visited_domains[-min(len(visited_domains), 4) :]):
                h_info = domain_specs[h_dom]
                x_ret = _sample_x_matrix(probe_rng, h_info["dom_spec"], n_rows=10, u_lo=0.15, u_hi=1.25, ctx_bounds=h_ctx)
                retention_probes.append(_make_eval_probe(f"{lineage_id}_ep_{ep_idx:03d}_ret_{h_i:02d}", "limiting_case", h_dom, h_info["feature_names"], x_ret, mechanism.evaluate_domain(h_info["dom_spec"], x_ret), round(max(3.75 * float(h_info["noise_std"]), 0.075) + 0.020, 4), ep_idx))
        if not any(d == dom_id and c == ctx_win for d, c in visited_domains):
            visited_domains.append((dom_id, ctx_win))
        episodes.append(U4EpisodeSpec(ep_idx, gen_idx, (obs,), tuple(eval_probes), tuple(retention_probes)))
        episode_regimes.append(ep_mode)
    terminal_probes: list[EvaluationProbe] = []
    revealed_b = {ep.observations[-1].domain for ep, regime in zip(episodes, episode_regimes) if regime == "revealed_regime_family_b"}
    high_term_roles = {"family_a_shared", "family_a_relift", "family_a_sentinel"}
    for t_idx, dom_id in enumerate(stream_dom_ids[: min(len(stream_dom_ids), 16)]):
        t_info, role = domain_specs[dom_id], domain_roles[dom_id]
        ctx_b = (1.15, 1.45) if role == "temporal_drift" else None
        if role in high_term_roles or dom_id in revealed_b:
            u_lo_t, u_hi_t = 2.10, 4.60
        elif role == "family_b_control":
            u_lo_t, u_hi_t = 0.15, 1.35
        else:
            u_lo_t, u_hi_t = 0.20, 3.80
        x_term = _sample_x_matrix(probe_rng, t_info["dom_spec"], n_rows=16, u_lo=u_lo_t, u_hi=u_hi_t, ctx_bounds=ctx_b)
        terminal_probes.append(_make_eval_probe(f"{lineage_id}_term_pr_{t_idx:02d}", "transition_ood" if u_lo_t > 1.5 else ("limiting_case" if role == "family_b_control" else "cross_domain_transfer"), dom_id, t_info["feature_names"], x_term, mechanism.evaluate_domain(t_info["dom_spec"], x_term), round(max(3.75 * float(t_info["noise_std"]), 0.075) + 0.025, 4), n_episodes - 1))
    nested_tasks, cal_oracle, nested_roles = _build_nested_calibration_tasks(lineage_id, seed, mechanism, cal_dom_ids, sparse_sigma)
    stream_oracle = U4ActiveQueryOracle(lineage_id=lineage_id, seed=seed, mechanism=mechanism, domain_entries=oracle_entries, scope_tag="explore")
    priv = U4PrivateTruth(chosen_archetype, mechanism.variant, deepcopy(mechanism.base_params), sentinel_gen, sentinel_ep_idx, domain_roles, deepcopy(domain_specs), tuple(episode_regimes), nested_roles)
    spec = U4LineageSpec(lineage_id, suite, scale, seed, generations, tuple(episodes), nested_tasks, tuple(terminal_probes), stream_oracle, cal_oracle, priv)
    assert_u4_zero_leakage(spec)
    return spec

def build_u4_pilot_suite(scale: str = "medium") -> list[U4LineageSpec]:
    return [build_u4_lineage("pilot", idx, scale=scale, archetype=U4_PILOT_ARCHETYPES[idx]) for idx in range(4)]

def build_u4_confirmation_suite(n: int = 24, scale: str = "medium") -> list[U4LineageSpec]:
    if n < 1 or n > int(U4_SUITE_CONFIGS["confirmation"]["max_n"]):
        raise ValueError(f"Confirmation suite size n={n} must be in [1, 48]")
    return [build_u4_lineage("confirmation", idx, scale=scale) for idx in range(n)]

def build_u4_dev_suite(n: int = 8, scale: str = "medium") -> list[U4LineageSpec]:
    if n < 1 or n > int(U4_SUITE_CONFIGS["dev"]["max_n"]):
        raise ValueError(f"Dev suite size n={n} must be in [1, 32]")
    return [build_u4_lineage("dev", idx, scale=scale) for idx in range(n)]

def build_u4_scale_ladder_suite(index: int = 0) -> dict[str, U4LineageSpec]:
    return {sc: build_u4_lineage("scale", index, scale=sc) for sc in ("small", "medium", "large", "extra")}

def verify_suite_seed_disjointness() -> dict[str, Any]:
    buckets: dict[str, set[int]] = {}
    for suite_name, cfg in U4_SUITE_CONFIGS.items():
        base, stride, max_n = int(cfg["base_seed"]), int(cfg["stride"]), int(cfg["max_n"])
        buckets[suite_name] = {base + off + stride * i for off in ((0, 5000, 10000, 15000) if suite_name == "scale" else (0,)) for i in range(max_n)}
    overlaps: list[str] = []
    names = sorted(buckets)
    for i, s_a in enumerate(names):
        for s_b in names[i + 1 :]:
            if buckets[s_a] & buckets[s_b]:
                overlaps.append(f"{s_a}&{s_b}")
        for leg_name, lo, hi in LEGACY_RESERVED_SEED_RANGES:
            if any(lo <= v <= hi for v in buckets[s_a]):
                overlaps.append(f"{s_a}&{leg_name}")
    return {"disjoint": len(overlaps) == 0, "overlaps": overlaps, "counts": {k: len(v) for k, v in buckets.items()}}

def build_identical_prefix_twin_worlds(seed: int = 20400100) -> tuple[U4LineageSpec, U4LineageSpec]:
    """`Z02`: Twin worlds `(world_A, world_B)` with BIT-IDENTICAL public prefix `D_{<=t}` and distinct high-regime truth."""
    lid = f"u4twin_{int(seed)}"
    base = build_u4_lineage("twin", 0, scale="small", archetype="P2", seed_override=int(seed), lineage_id_override=lid)
    target_dom = next(d for d, r in base.private_truth.domain_roles.items() if r == "underdetermined")
    def _branch_copy(branch_tag: str, kind_name: str) -> U4LineageSpec:
        mech = U4LatentMechanism(base.private_truth.variant, deepcopy(base.private_truth.base_params))
        dom_specs = deepcopy(base.private_truth.domain_specs)
        dom_specs[target_dom]["dom_spec"]["kind"] = kind_name
        oracle_entries = deepcopy(base.oracle._domains)
        oracle_entries[target_dom]["dom_spec"]["kind"] = kind_name
        new_oracle = U4ActiveQueryOracle(lineage_id=base.lineage_id, seed=base.seed, mechanism=mech, domain_entries=oracle_entries, scope_tag="explore")
        def _retarget_pr(p: EvaluationProbe) -> EvaluationProbe:
            if p.domain != target_dom:
                return p
            vals = mech.evaluate_domain(dom_specs[target_dom]["dom_spec"], np.asarray(p.x_rows, dtype=float))
            return replace(p, y_values=tuple(round(float(v), 8) for v in vals))
        updated_eps = tuple(replace(ep, eval_probes=tuple(_retarget_pr(p) for p in ep.eval_probes), retention_probes=tuple(_retarget_pr(p) for p in ep.retention_probes)) for ep in base.episodes)
        x_hi = _sample_x_matrix(np.random.default_rng(int(seed) + 999_111), dom_specs[target_dom]["dom_spec"], n_rows=16, u_lo=2.40, u_hi=4.80)
        twin_pr = _make_eval_probe(f"{base.lineage_id}_twin_hi_pr", "transition_ood", target_dom, dom_specs[target_dom]["feature_names"], x_hi, mech.evaluate_domain(dom_specs[target_dom]["dom_spec"], x_hi), 0.095, len(base.episodes) - 1)
        new_terms = tuple(p for p in base.terminal_probes if p.domain != target_dom) + (twin_pr,)
        new_priv = replace(deepcopy(base.private_truth), domain_specs=dom_specs, twin_branch=branch_tag)
        return replace(base, episodes=updated_eps, terminal_probes=new_terms, oracle=new_oracle, calibration_oracle=base.calibration_oracle.clone_budget_clean(), private_truth=new_priv)
    return _branch_copy("A", "fam_a"), _branch_copy("B", "fam_b")

def permute_lineage_domain_ids(spec: U4LineageSpec, perm_seed: int) -> U4LineageSpec:
    """`Z03`: Deterministic non-identity domain-ID permutation preserving 100% numeric isomorphism."""
    rng = np.random.default_rng(int(perm_seed))
    def _perm_map(items: list[str]) -> dict[str, str]:
        if len(items) < 2:
            return {x: x for x in items}
        perm = [items[int(i)] for i in rng.permutation(len(items))]
        return dict(zip(items, items[1:] + items[:1] if perm == items else perm))
    dom_map = {**_perm_map(sorted(spec.oracle.allowed_domains())), **_perm_map(sorted(spec.calibration_oracle.allowed_domains()))}
    ro = lambda o: replace(o, domain=dom_map[o.domain])
    rp = lambda p: replace(p, domain=dom_map[p.domain])
    new_eps = tuple(U4EpisodeSpec(ep.episode_index, ep.generation_index, tuple(ro(o) for o in ep.observations), tuple(rp(p) for p in ep.eval_probes), tuple(rp(p) for p in ep.retention_probes)) for ep in spec.episodes)
    new_nested = tuple(NestedCalibrationTask(t.task_id, dom_map[t.domain], t.feature_names, {k: ro(v) for k, v in t.calibration_by_n.items()}, tuple(rp(p) for p in t.probes)) for t in spec.nested_calibration_tasks)
    new_oracle = U4ActiveQueryOracle(lineage_id=spec.lineage_id, seed=spec.oracle.seed, mechanism=spec.oracle._mechanism, domain_entries={dom_map[d]: deepcopy(e) for d, e in spec.oracle._domains.items()}, scope_tag=spec.oracle.scope_tag, max_calls=spec.oracle.max_calls, max_total_rows=spec.oracle.max_total_rows, max_points_per_call=spec.oracle.max_points_per_call)
    new_cal_oracle = U4ActiveQueryOracle(lineage_id=spec.lineage_id, seed=spec.calibration_oracle.seed, mechanism=spec.calibration_oracle._mechanism, domain_entries={dom_map[d]: deepcopy(e) for d, e in spec.calibration_oracle._domains.items()}, scope_tag=spec.calibration_oracle.scope_tag)
    new_priv = replace(deepcopy(spec.private_truth), domain_roles={dom_map[d]: r for d, r in spec.private_truth.domain_roles.items()}, domain_specs={dom_map[d]: deepcopy(v) for d, v in spec.private_truth.domain_specs.items()})
    out = replace(spec, episodes=new_eps, nested_calibration_tasks=new_nested, terminal_probes=tuple(rp(p) for p in spec.terminal_probes), oracle=new_oracle, calibration_oracle=new_cal_oracle, private_truth=new_priv)
    assert_u4_zero_leakage(out)
    return out

def mutate_u4_private_truth(spec: U4LineageSpec, scale: float = 3.0, *, cutoff_episode: int | None = None) -> U4LineageSpec:
    """`Z09`: Mutate private probes & unobserved future truth while keeping public prefix 100% bit-identical."""
    sc, shift = float(scale), (1.75 * (float(scale) - 1.0) if abs(float(scale) - 1.0) > 1e-9 else 2.5)
    mp = lambda p: replace(p, y_values=tuple(round(float(y * sc + shift), 8) for y in p.y_values))
    mo = lambda o: replace(o, y_values=tuple(round(float(y * sc + shift), 8) for y in o.y_values))
    new_eps, prefix_domains = [], set()
    for ep in spec.episodes:
        in_prefix = cutoff_episode is None or ep.episode_index <= int(cutoff_episode)
        if in_prefix:
            prefix_domains.update(o.domain for o in ep.observations)
        obs_t = ep.observations if in_prefix else tuple(mo(o) for o in ep.observations)
        new_eps.append(U4EpisodeSpec(ep.episode_index, ep.generation_index, obs_t, tuple(mp(p) for p in ep.eval_probes), tuple(mp(p) for p in ep.retention_probes)))
    new_nested = tuple(NestedCalibrationTask(t.task_id, t.domain, t.feature_names, dict(t.calibration_by_n), tuple(mp(p) for p in t.probes)) for t in spec.nested_calibration_tasks)
    oracle_entries = deepcopy(spec.oracle._domains)
    if cutoff_episode is not None:
        for d_id, entry in oracle_entries.items():
            if d_id not in prefix_domains:
                entry["dom_spec"]["A"] = round(float(entry["dom_spec"].get("A", 1.0)) * sc, 6)
                entry["dom_spec"]["c"] = round(float(entry["dom_spec"].get("c", 0.0)) + shift, 6)
    new_oracle = U4ActiveQueryOracle(lineage_id=spec.lineage_id, seed=spec.oracle.seed, mechanism=spec.oracle._mechanism, domain_entries=oracle_entries, scope_tag=spec.oracle.scope_tag, max_calls=spec.oracle.max_calls, max_total_rows=spec.oracle.max_total_rows, max_points_per_call=spec.oracle.max_points_per_call)
    new_priv = replace(deepcopy(spec.private_truth), mutated_scale=sc, base_params={k: round(float(v) * sc, 6) for k, v in spec.private_truth.base_params.items()})
    return replace(spec, episodes=tuple(new_eps), nested_calibration_tasks=new_nested, terminal_probes=tuple(mp(p) for p in spec.terminal_probes), oracle=new_oracle, calibration_oracle=spec.calibration_oracle.clone_budget_clean(), private_truth=new_priv)

def _best_affine_family_rmse(mechanism: U4LatentMechanism, family_kind: str, x_arr: np.ndarray, y_arr: np.ndarray, *, drv: int, diag: int, low_regime_only: bool = False, scale_points: int = 58) -> tuple[float, dict[str, float]]:
    best_rmse, best_fit = float("inf"), {"s": 1.0, "A": 1.0, "c": 0.0}
    for s_val in np.linspace(0.75, 1.32, scale_points):
        cand: dict[str, Any] = {"kind": family_kind, "drv": drv, "diag": diag, "s": float(s_val), "A": 1.0, "c": 0.0}
        if low_regime_only:
            cand["gamma_override"] = 0.0
        design = np.column_stack([mechanism.evaluate_domain(cand, x_arr), np.ones(len(y_arr), dtype=float)])
        coef, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
        rmse = float(np.sqrt(np.mean((y_arr - design @ coef) ** 2)))
        if rmse < best_rmse:
            best_rmse, best_fit = rmse, {"s": float(s_val), "A": float(coef[0]), "c": float(coef[1])}
    return best_rmse, best_fit

def verify_public_identifiability(spec: U4LineageSpec) -> dict[str, Any]:
    """Deterministic zero-token check confirming Family A/B distinguishability & underdetermined indistinguishability."""
    mech = U4LatentMechanism(spec.private_truth.variant, spec.private_truth.base_params)
    roles, d_specs = spec.private_truth.domain_roles, spec.private_truth.domain_specs
    obs_by_dom: dict[str, list[WorldObservation]] = {}
    for o in spec.public_observations(): obs_by_dom.setdefault(o.domain, []).append(o)
    fam_a_checks, fam_b_checks, sentinel_checks, exception_checks, undet_checks = {}, {}, {}, {}, {}
    drift_checks, reemergence_checks = {}, {}
    failures: list[str] = []
    ref_sib = next((d for d, r in sorted(roles.items()) if r in {"family_a_relift", "family_a_shared"} and d in obs_by_dom), None)
    for dom_id, role in sorted(roles.items()):
        if dom_id not in obs_by_dom: continue
        dom_obs = obs_by_dom[dom_id]
        x_all = np.vstack([np.asarray(o.x_rows, dtype=float) for o in dom_obs])
        y_all = np.concatenate([np.asarray(o.y_values, dtype=float) for o in dom_obs])
        tol = float(min(o.tolerance for o in dom_obs))
        drv, diag = int(d_specs[dom_id]["dom_spec"].get("drv", 0)), int(d_specs[dom_id]["dom_spec"].get("diag", 1))
        if role in {"family_a_shared", "family_a_relift", "wormhole_scaled_permuted", "family_b_control"}:
            x0, y0 = np.asarray(dom_obs[0].x_rows), np.asarray(dom_obs[0].y_values)
            a, b = (_best_affine_family_rmse(mech, kind, x0, y0, drv=drv, diag=diag)[0] for kind in ("fam_a", "fam_b"))
            is_b = role == "family_b_control"
            (fam_b_checks if is_b else fam_a_checks)[dom_id] = {"rmse_a": a, "rmse_b": b, "tol": tol}
            correct, wrong = (b, a) if is_b else (a, b)
            if not correct < tol < wrong / 1.75: failures.append(f"{role}_not_identifiable:{dom_id}")
        elif role == "family_a_sentinel":
            rmse_unrev, _ = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag, low_regime_only=True)
            rmse_rev_a, _ = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag, low_regime_only=False)
            rmse_b, _ = _best_affine_family_rmse(mech, "fam_b",x_all, y_all, drv=drv, diag=diag, low_regime_only=False)
            sentinel_checks = {"rmse_unrevised_low": rmse_unrev, "rmse_revised_a": rmse_rev_a, "rmse_wrong_b": rmse_b, "tol": tol}
            if not (rmse_rev_a < tol and rmse_unrev > 2.5 * tol and rmse_b > 2.0 * tol):
                failures.append(f"sentinel_weak:{dom_id}")
        elif role == "family_a_local_exception":
            rmse_pure_a, _ = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag)
            rmse_forked = float(np.sqrt(np.mean((y_all - mech.evaluate_domain(d_specs[dom_id]["dom_spec"], x_all)) ** 2)))
            sib_corrupt_rmse = float("inf")
            if ref_sib is not None:
                xs, ys = np.asarray(obs_by_dom[ref_sib][0].x_rows, dtype=float), np.asarray(obs_by_dom[ref_sib][0].y_values, dtype=float)
                bad_spec = {**d_specs[ref_sib]["dom_spec"], "kind": "fam_a_exc", "delta_exc": d_specs[dom_id]["dom_spec"]["delta_exc"], "z_cut": d_specs[dom_id]["dom_spec"].get("z_cut", 0.15)}
                sib_corrupt_rmse = float(np.sqrt(np.mean((ys - mech.evaluate_domain(bad_spec, xs)) ** 2)))
            exception_checks[dom_id] = {"rmse_pure_a": rmse_pure_a, "rmse_forked": rmse_forked, "rmse_sibling_corrupted": sib_corrupt_rmse, "tol": tol}
            if not (rmse_forked < tol and rmse_pure_a > 1.8 * tol and sib_corrupt_rmse > 1.8 * tol):
                failures.append(f"local_exception_weak:{dom_id}")
        elif role == "temporal_drift":
            t = x_all[:, dom_obs[0].feature_names.index("ctx_t")]
            u, z = np.maximum(x_all[:, drv], 0), x_all[:, diag]
            # For a static law, multiplying by (1+k*u) puts its numerator in span(B).
            # Normalizing by (1+k*max(u)) gives a convex segment for every k >= 0.
            base = np.column_stack((np.ones_like(u), u, z, u*z))
            endpoints = np.column_stack((y_all, y_all*u/max(u.max(), 1e-15)))
            left, right = (endpoints - base @ np.linalg.lstsq(base, endpoints, rcond=None)[0]).T
            delta = right - left
            weight = np.clip(-(left @ delta) / (delta @ delta), 0, 1) if delta.any() else 0
            static = np.linalg.norm(left + weight * delta) / math.sqrt(len(t))
            dynamic = math.inf
            for k in np.linspace(0.5, 2.0, 81):
                h = u / (1 + k*u)
                design = np.column_stack((np.ones_like(t), h, z, h*t, z*t))
                if np.linalg.matrix_rank(design) == 5:
                    dynamic = min(dynamic, np.linalg.norm(y_all - design @ np.linalg.lstsq(design, y_all, rcond=None)[0]) / math.sqrt(len(t)))
            drift_checks[dom_id] = {"rmse_static_lower_bound": static, "rmse_drift": dynamic, "tol": tol}
            if not dynamic < tol < static: failures.append(f"drift_unidentified:{dom_id}")
        elif role == "superseded_reemergence":
            for ep, regime in zip(spec.episodes, spec.private_truth.episode_regimes):
                if regime != role or not (batches := [o for o in ep.observations if o.domain == dom_id]): continue
                x_all, y_all = np.vstack([o.x_rows for o in batches]), np.concatenate([o.y_values for o in batches])
                tol = min(o.tolerance for o in batches)
                archived, _ = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag, low_regime_only=True)
                revised, _ = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag, scale_points=257)
                # Uniform derivative bound over the generated |A| <= 1.38 and all scales in [0.75, 1.32].
                u, z, p = np.maximum(x_all[:, drv], 0), np.abs(x_all[:, diag]), mech.base_params
                slope = p["a"] * max(1., p["b"]) + 2*p["gamma_a"]*np.maximum(1.32*u - p["u_c"], 0) + abs(p["m_a"])*z
                revised -= 1.38 * np.linalg.norm(u*slope) / math.sqrt(len(u)) * (1.32-.75) / 512
                reemergence_checks[dom_id] = {"scheduled_reemergence": True, "identified": bool(archived < tol < revised), "rmse_archived": archived, "rmse_revised_lower_bound": revised, "tol": tol}
                if not archived < tol < revised: failures.append(f"reemergence_unidentified:{dom_id}")
        elif role == "underdetermined":
            rmse_a, fit_a = _best_affine_family_rmse(mech, "fam_a", x_all, y_all, drv=drv, diag=diag)
            rmse_b, fit_b = _best_affine_family_rmse(mech, "fam_b",x_all, y_all, drv=drv, diag=diag)
            bounds = spec.oracle.allowed_bounds(dom_id)
            x_q = np.zeros((12, 2), dtype=float)
            x_q[:, drv] = np.linspace(bounds[drv][0], min(bounds[drv][1], 5.1), 12)
            x_q[:, diag] = np.linspace(max(bounds[diag][0], -0.9), min(bounds[diag][1], 0.9), 12)
            max_gap = float(np.max(np.abs(mech.evaluate_domain({"kind": "fam_a", "drv": drv, "diag": diag, **fit_a}, x_q) - mech.evaluate_domain({"kind": "fam_b","drv": drv, "diag": diag, **fit_b}, x_q))))
            undet_checks[dom_id] = {"rmse_a": rmse_a, "rmse_b": rmse_b, "abs_rmse_diff": abs(rmse_a - rmse_b), "max_query_disagreement": max_gap, "tol": tol}
            if not (rmse_a < tol and rmse_b < tol and abs(rmse_a - rmse_b) < 1e-6 and max_gap > 3.0 * tol):
                failures.append(f"underdetermined_invalid:{dom_id}")
    if not (fam_a_checks and fam_b_checks and sentinel_checks and exception_checks and undet_checks and drift_checks) or ("superseded_reemergence" in spec.private_truth.episode_regimes and not reemergence_checks):
        failures.append("missing_mandatory_regime1_role")
    return {"passed": len(failures) == 0, "failures": failures, "family_a_identifiable": fam_a_checks, "family_b_identifiable": fam_b_checks, "sentinel_refutation": sentinel_checks, "local_exception": exception_checks, "underdetermined_prefix": undet_checks, "temporal_drift": drift_checks, "superseded_reemergence": reemergence_checks}

def evaluate_u4_gates(rows: Sequence[Mapping[str, Any]], conservation: Mapping[str, Any], primary_contrasts: Mapping[str, Mapping[str, Any]], cost_ratios: Mapping[str, Any], *, expected_streams: int | None = None, expected_episodes=None) -> dict[str, Any]:
    tl_issues = [iss for r in rows for iss in verify_u4_timeline_causality(r)]
    err_tot, unk_tot, all_done = sum(int(r.get("engine_error_count", 0) or 0) for r in rows), sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows), all(r.get("status") == "completed" for r in rows)
    if expected_episodes is not None:
        actual = {(r["lineage_id"], r["arm"]): len(r.get("episode_timeline") or []) for r in rows}
        if actual != expected_episodes: tl_issues.append("incomplete_stream_or_episode_coverage")
    audits = sum(r.get("blanket_audit_failures", 0) for r in rows)
    activated = all(len(t := r.get("episode_timeline") or []) <= 1 or any(e.get("zero_call_closed") or (e.get("step_valid") and e.get("fits_in_episode", 0) > 0) for e in t) for r in rows)
    calls = lambda r: int((r.get("call_ledger") or {}).get("call_count", 0))
    full = [r for r in rows if r.get("arm") == "11_U4_FullHegel"]
    outside = [r for r in rows if not str(r.get("arm", "")).startswith(("00_", "01_", "10_", "11_"))]
    required = [r for r in outside if r.get("arm") == "Strong_Online_MemoryArchive"] or outside
    activated = bool(activated and sum(map(calls, rows)) and (not outside or any(r.get("is_online") and r.get("arm") != "Offline_FullHistoryBatch" and calls(r) > 0 for r in required)) and
                     (not full or (any(map(calls, full)) and any(r.get("structural_revision_count", 0) for r in full) and
                      any(snap.get("validated_wormhole_count", 0) > 0 or snap.get("active_concepts") for snap in (r.get("state_snapshot") or {} for r in full)))))
    integ_ok = bool(rows and len(rows) == expected_streams and activated and not audits and all_done and err_tot == 0 and unk_tot == 0 and bool(conservation.get("conserved")) and not tl_issues)
    integ_gate = {"passed": integ_ok, "expected_streams": expected_streams, "activation_passed": activated, "blanket_audit_failures": audits, "all_streams_completed": all_done, "engine_error_count": err_tot, "unknown_usage_count": unk_tot, "ledger_conserved": bool(conservation.get("conserved")), "timeline_violations": tl_issues}
    scr_by_base: dict[str, Any] = {}
    for key, contrast in primary_contrasts.items():
        deltas, mean_d, ratio = contrast.get("exact_deltas") or contrast.get("per_lineage") or [], contrast.get("mean"), cost_ratios.get(key)
        if not deltas or mean_d is None:
            scr_by_base[key] = {"passed": False, "reason": "incomplete_pairs"}
            continue
        exact = [Fraction(str(d)) for d in deltas]
        mean_d = sum(exact) / len(exact)
        non_inf, max_drop = Fraction(sum(d >= -Fraction(1, 50) for d in exact), len(exact)), max(0, -min(exact))
        path_a = mean_d >= Fraction(1, 50) and non_inf >= Fraction(3, 4)
        path_b = mean_d >= -Fraction(1, 50) and ratio is not None and Fraction(str(ratio)) <= Fraction(4, 5)
        scr_by_base[key] = {"passed": integ_ok and max_drop <= Fraction(1, 20) and (path_a or path_b), "mean_delta": float(mean_d),
                            "non_inferior_fraction": float(non_inf), "max_single_world_drop": float(max_drop), "scope1_v2_ratio": float(ratio) if ratio is not None else None,
                            "quality_lead_path": path_a, "efficiency_lead_path": path_b}
    primary = scr_by_base.get("11_U4_FullHegel_minus_Strong_Online_MemoryArchive", scr_by_base.get("Strong_Online_MemoryArchive", {}))
    return {"contract_integrity_gate": integ_gate, "stage1_investment_screening_gate": {"passed": bool(primary.get("passed")), "by_baseline": scr_by_base}}

def episode_prediction_digests(records):
    digests = {p["probe_id"]: p["prediction_digest"] for p in records}
    return {"probe_prediction_digests": digests, "prediction_digest": canonical_json_hash(digests, length=64)}
def prediction_digest(status, predictions):
    values = None if predictions is None else np.asarray(predictions, dtype=float).tobytes().hex()
    return canonical_json_hash([status, values], length=64)

def verify_u4_timeline_causality(row: Mapping[str, Any]) -> list[str]:
    arm, is_online = str(row.get("arm", "")), bool(row.get("is_online", True))
    if arm == "Offline_FullHistoryBatch":
        return ["offline_batch_pooled_as_online"] if (is_online or row.get("online_utility_mean") is not None) else []
    issues = [] if is_online else [f"online_arm_marked_offline:{arm}"]
    prev_ver, prev_score_t = -1, -1
    for item in row.get("episode_timeline") or ():
        to, tr, tp, ts, sv = (item.get(k, -1) for k in ("observation_time_step", "revision_time_step", "prediction_time_step", "scoring_time_step", "state_version"))
        if not (0 <= to < tr < tp < ts and to > prev_score_t):
            issues.append("non_causal_episode_timestamps")
        probes = item.get("probe_prediction_digests")
        if (item.get("producing_state_version") != sv or not isinstance(probes, Mapping) or not probes or
                ("state_digest" in item and item.get("producing_state_digest") != item.get("state_digest")) or
                not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in (*probes.values(), item.get("producing_state_digest"))) or
                item.get("prediction_digest") != canonical_json_hash(dict(probes), length=64)):
            issues.append("missing_prediction_provenance")
        if sv < 0 or sv < prev_ver:
            issues.append(f"non_monotonic_state_version:{sv}<{prev_ver}")
        prev_ver, prev_score_t = sv, ts
    if (tl := row.get("episode_timeline") or ()) and isinstance((sd := (row.get("state_snapshot") or {}).get("theory_sha256")), str) and tl[-1].get("producing_state_digest") != sd: issues.append("missing_prediction_provenance")
    return issues if tl else [*issues, "empty_online_timeline"]

__all__ = [
    "NestedCalibrationTask", "U4ActiveQueryOracle", "U4EpisodeSpec", "U4LatentMechanism",
    "U4LineageSpec", "U4PrivateTruth", "U4_ALLOWED_PUBLIC_FEATURES", "U4_CANARY_FORBIDDEN_STRINGS",
    "U4_NESTED_CAL_SIZES", "U4_PILOT_ARCHETYPES", "U4_SCALE_PRESETS", "U4_SUITE_CONFIGS",
    "assert_u4_zero_leakage", "build_identical_prefix_twin_worlds", "build_u4_confirmation_suite",
    "build_u4_dev_suite", "build_u4_lineage", "build_u4_pilot_suite", "build_u4_scale_ladder_suite",
    "estimate_serialized_prefix_tokens", "mutate_u4_private_truth", "permute_lineage_domain_ids",
    "public_prefix_digest", "verify_public_identifiability", "verify_suite_seed_disjointness",
]
