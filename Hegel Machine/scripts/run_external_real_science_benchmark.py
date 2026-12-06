#!/usr/bin/env python3
"""Run Hegel Machine vs equal-power external baselines on external real scientific datasets (R1-R4 / L1-L3).

Guarantees:
  - ZERO active queries (`max_active_queries_per_lineage=0`) across ALL arms.
  - Strict information parity across all arms (`allowed_bounds=None` prefix-derived bounds; `oracle=None` on Hegel).
  - Identical LLM, sandbox OS isolation (`bwrap`), numerical fitter (`fit_symbolic_regularized`),
    symmetric lossless static-prefix wire serialization, and per-call Scope-1 v2 token accounting.
  - Protocol-frozen completed-run checkpoint identity (`source_code_digest`, `world_prefix_digest`,
    `scoring_truth_digest`, `provenance_sha256`, and explicit context/wire/adoption policy versions).
  - Reports BOTH physical-unit / uncapped normalized error / tail / worst-domain metrics AND
    exact U4 utility, universal `zero_call_heldout_success`, per-episode diagnostic traces, and retention.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from external_real_science_worlds import (  # noqa: E402
    REAL_SCIENCE_CANARY_STRINGS,
    REAL_SCIENCE_SUITES,
    RealNestedCalibrationTask,
    RealScienceLineageSpec,
    assert_real_science_zero_leakage,
    build_real_science_suite,
)
from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import read_json_checkpoint, write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    EvaluationProbe,
    WorldObservation,
    canonical_json_hash,
)
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    ProposerCallReceipt,
    _matches_output_schema,
    verify_sandbox_isolation,
)
from hegel_machine.cognition.m11_revision_blanket import (  # noqa: E402
    DynamicRevisionBlanket,
    audit_blanket_with_fault_injection,
)
from hegel_machine.cognition.m11_theory_state import (  # noqa: E402
    GlobalTheoryState,
    SymbolicMechanism,
    compute_observation_noise_scale,
    evaluate_basis_term,
    evaluate_scope_guard_mask,
    extract_basis_variables,
    fit_symbolic_regularized,
)
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LearnedRevisionPolicy,
    update_policy_from_generation_trajectories,
)
import run_u4_empowered_dialectical_benchmark as u4r  # noqa: E402
from u4_benchmark_worlds import estimate_serialized_prefix_tokens  # noqa: E402
import u4_external_baselines as u4ext  # noqa: E402
import u4_transport  # noqa: E402

REAL_BENCH_ARMS: tuple[str, ...] = (
    "11_U4_FullHegel",
    "Strong_Online_MemoryArchive",
    "Online_PrefixFullHistory",
    "00_U4_LocalFixed",
)
DEFAULT_REAL_MAX_CALLS: int = 24
DEFAULT_CONTEXT_POLICY_VERSION: str = "u5_bounded_prefix_v1"
DEFAULT_CONTEXT_TOKEN_BUDGET: int = 6500
DEFAULT_WIRE_FORMAT_VERSION: str = "u5_compact_prefix_v2"
DEFAULT_ADOPTION_POLICY_VERSION: str = "u5_multi_arity_upgrade_v1"
DEFAULT_MAX_ADOPTION_TARGETS: int = 8
ALLOWED_BOUNDS_PARITY_MODE: str = "prefix_only_none"


def _json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def real_science_source_code_digest() -> str:
    """Protocol-frozen source digest covering Hegel core + all real-science/U4 benchmark runner & world scripts."""
    scripts_dir = Path(__file__).resolve().parent
    tracked_scripts = (
        "run_u4_empowered_dialectical_benchmark.py",
        "u4_benchmark_worlds.py",
        "u4_external_baselines.py",
        "u4_transport.py",
        "run_u3_bare_gpt_baseline.py",
        "external_real_science_worlds.py",
        "external_real_science_long_worlds.py",
        "run_external_real_science_benchmark.py",
        "run_external_real_science_long_benchmark.py",
    )
    parts: list[str] = [u4r.source_code_digest()]
    for fname in tracked_scripts:
        fpath = scripts_dir / fname
        parts.append(f"{fname}:{u4r.sha256_bytes(fpath)}" if fpath.exists() else f"{fname}:missing")
    return _json_sha256(parts)


def real_spec_scoring_digest(real_spec: RealScienceLineageSpec) -> str:
    """Protocol-frozen digest of ALL real-science scoring truth, scales, schedule, and nested tasks (`P1-06`)."""
    spec = real_spec.u4_spec
    ep_schedule = [(int(ep.episode_index), int(ep.generation_index)) for ep in spec.episodes]
    nested_payload = [
        {
            "task_id": str(t.task_id),
            "domain": str(t.domain),
            "physical_unit": str(t.physical_unit),
            "y_scale": float(t.y_scale),
            "y_offset": float(t.y_offset),
            "calibration": {str(k): o.observation_digest() for k, o in sorted(t.calibration_by_n.items())},
            "probes": [
                {
                    "probe_id": str(p.probe_id),
                    "domain": str(p.domain),
                    "probe_kind": str(p.probe_kind),
                    "feature_names": list(p.feature_names),
                    "x_rows": [[float(v) for v in r] for r in p.x_rows],
                    "y_values": [float(v) for v in p.y_values],
                    "tolerance": float(p.tolerance),
                    "active_after_step": int(p.active_after_step),
                    "is_interventional": bool(p.is_interventional),
                    "intervened_var": p.intervened_var,
                }
                for p in t.probes
            ],
        }
        for t in real_spec.real_nested_tasks
    ]
    return _json_sha256({
        "u4_scoring_truth_digest": spec.scoring_truth_digest(),
        "provenance_sha256": str(real_spec.provenance_sha256),
        "physical_unit": str(real_spec.physical_unit),
        "domain_physical_scales": dict(sorted((str(k), dict(v)) for k, v in real_spec.domain_physical_scales.items())),
        "retrospective_probe_ids": list(real_spec.retrospective_probe_ids),
        "episode_schedule": ep_schedule,
        "real_nested_tasks": nested_payload,
    })


def _annotate_real_pause(paused: Mapping[str, Any], real_spec: RealScienceLineageSpec) -> dict[str, Any]:
    out = dict(paused)
    out.setdefault("suite", real_spec.suite)
    out.setdefault("variant", int(real_spec.variant))
    out.setdefault("physical_unit", real_spec.physical_unit)
    return out


def _enforce_directory_protocol(out_dir: Path, protocol_payload: Mapping[str, Any]) -> None:
    """Enforce single-treatment directory protocol isolation (`P1-06`: reuse U4 directory-protocol invariant)."""
    if (out_dir / "SHA256SUMS.txt").exists():
        raise u4r.U4ProtocolError(f"{out_dir} is already sealed with SHA256SUMS.txt; use a fresh --out-dir.")
    proto_path = out_dir / "checkpoints" / "real_science_protocol.json"
    if proto_path.exists():
        existing = read_json_checkpoint(proto_path)
        if not isinstance(existing, dict):
            raise u4r.U4ProtocolError(f"Corrupted protocol file {proto_path}")
        for key in sorted(set(existing.keys()) | set(protocol_payload.keys())):
            if existing.get(key) != protocol_payload.get(key):
                raise u4r.U4ProtocolError(
                    f"Directory protocol mismatch in {out_dir} on {key!r}: "
                    f"existing={existing.get(key)!r} != requested={protocol_payload.get(key)!r}. "
                    "Use a distinct --out-dir per treatment/ablation."
                )
    else:
        ckpt_root = out_dir / "checkpoints"
        if ckpt_root.exists() and any(ckpt_root.rglob("*.json")):
            raise u4r.U4ProtocolError(
                f"{out_dir} contains existing unmarked checkpoints/journals without real_science_protocol.json; "
                "use a distinct --out-dir per treatment/ablation."
            )
        write_json_checkpoint(proto_path, dict(protocol_payload), base=proto_path, allow_nan=False)


def _summarize_uncapped_probe_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute uncapped normalized error, tail quantile, worst-domain, and catastrophic failure statistics (`P1-07`)."""
    n_total = len(records)
    if n_total == 0:
        return {
            "n_probes": 0,
            "mean_rmse_over_tolerance": None,
            "median_rmse_over_tolerance": None,
            "p90_rmse_over_tolerance": None,
            "max_rmse_over_tolerance": None,
            "mean_rmse_over_y_std": None,
            "worst_probe_r2": None,
            "catastrophic_failure_count": 0,
            "catastrophic_failure_rate": 0.0,
            "worst_domain_rmse_over_tolerance": None,
        }
    tol_ratios = [float(r["rmse_over_tolerance"]) for r in records if r.get("rmse_over_tolerance") is not None and math.isfinite(float(r["rmse_over_tolerance"]))]
    std_ratios = [float(r["rmse_over_y_std"]) for r in records if r.get("rmse_over_y_std") is not None and math.isfinite(float(r["rmse_over_y_std"]))]
    r2_vals = [float(r["r2"]) for r in records if r.get("r2") is not None and math.isfinite(float(r["r2"]))]
    cat_count = sum(1 for r in records if bool(r.get("catastrophic_failure")))
    has_lineage = any(bool(r.get("lineage_id")) for r in records)
    by_dom: dict[tuple[str, str], list[float]] = {}
    for r in records:
        rv = r.get("rmse_over_tolerance")
        if rv is not None and math.isfinite(float(rv)):
            key = (str(r.get("lineage_id") or "") if has_lineage else "", str(r["domain"]))
            by_dom.setdefault(key, []).append(float(rv))
    worst_dom = None
    if by_dom:
        dom_means = [(float(np.mean(vs)), key) for key, vs in by_dom.items()]
        dom_means.sort(key=lambda item: (-item[0], item[1]))
        mean_val, (lin_id, dom_name) = dom_means[0]
        worst_dom = (
            {"lineage_id": lin_id, "domain": dom_name, "mean_rmse_over_tolerance": round(mean_val, 6)}
            if has_lineage
            else {"domain": dom_name, "mean_rmse_over_tolerance": round(mean_val, 6)}
        )
    return {
        "n_probes": n_total,
        "mean_rmse_over_tolerance": round(float(np.mean(tol_ratios)), 6) if tol_ratios else None,
        "median_rmse_over_tolerance": round(float(np.median(tol_ratios)), 6) if tol_ratios else None,
        "p90_rmse_over_tolerance": round(float(np.percentile(tol_ratios, 90)), 6) if tol_ratios else None,
        "max_rmse_over_tolerance": round(float(np.max(tol_ratios)), 6) if tol_ratios else None,
        "mean_rmse_over_y_std": round(float(np.mean(std_ratios)), 6) if std_ratios else None,
        "worst_probe_r2": round(float(np.min(r2_vals)), 6) if r2_vals else None,
        "catastrophic_failure_count": int(cat_count),
        "catastrophic_failure_rate": round(float(cat_count) / float(n_total), 6),
        "worst_domain_rmse_over_tolerance": worst_dom,
    }


def _real_forbidden_strings(real_spec: RealScienceLineageSpec, *, upto_episode: int | None = None) -> tuple[str, ...]:
    # Filter to >=5-char tokens for `verify_sandbox_isolation` so 8-char random `mkdtemp` suffixes never false-collide
    # (short tokens like 'co2'/'ppm'/'spl' are already enforced on all serialized public payloads by zero-leakage checks).
    toks = {t for t in REAL_SCIENCE_CANARY_STRINGS if len(t) >= 5}
    toks.update(t for t in u4ext.u4_lineage_forbidden_strings(real_spec.u4_spec, upto_episode=upto_episode) if len(t) >= 5)
    for t in real_spec.real_nested_tasks:
        toks.update([t.task_id, t.domain, *(o.evidence_id for o in t.calibration_by_n.values()), *(p.probe_id for p in t.probes)])
    return tuple(sorted(x for x in toks if x))


def _score_probes_with_physical_metrics(
    probes: Sequence[EvaluationProbe],
    predict_fn: Callable[[EvaluationProbe], dict[str, Any]],
    domain_scales: Mapping[str, Mapping[str, Any]],
    state_version: int,
    state_digest: str,
) -> dict[str, Any]:
    """Score probes strictly read-only, recording both U4 utility AND physical-unit RMSE / R^2."""
    records: list[dict[str, Any]] = []
    all_y_true_phys: list[float] = []
    all_y_pred_phys: list[float] = []
    all_y_true_norm: list[float] = []
    all_y_pred_norm: list[float] = []
    for pr in probes:
        det = predict_fn(pr)
        vals = None if det["predictions"] is None else np.array(det["predictions"], copy=True, dtype=float)
        st = str(det["status"])
        scored = u4ext.score_u4_predictions_on_probe(vals, pr, status=st, error_message=str(det.get("error_message", "")))
        p_dig = u4ext.prediction_digest(det.get("execution_status", st), vals)
        sc = domain_scales.get(pr.domain) or {"y_scale": 1.0, "y_offset": 0.0, "unit": "unit"}
        y_scale = float(sc.get("y_scale", 1.0))
        y_offset = float(sc.get("y_offset", 0.0))
        y_true = np.asarray(pr.y_values, dtype=float)
        rmse_val = float(scored["rmse"]) if scored["rmse"] is not None and math.isfinite(float(scored["rmse"])) else None
        rmse_phys = float(rmse_val * y_scale) if rmse_val is not None else None
        tol_pr = max(float(pr.tolerance), 1e-9)
        rmse_over_tol = (rmse_val / tol_pr) if rmse_val is not None else None
        y_std = float(np.std(y_true)) if len(y_true) >= 2 else 0.0
        rmse_over_y_std = (rmse_val / max(y_std, 1e-6)) if (rmse_val is not None and len(y_true) >= 2) else None
        r2_val: float | None = None
        if scored["classification"] == "evaluated" and vals is not None and len(y_true) >= 2:
            ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
            ss_res = float(np.sum((y_true - vals) ** 2))
            r2_val = round(1.0 - ss_res / ss_tot, 6) if ss_tot > 1e-12 else None
            all_y_true_norm.extend(y_true.tolist())
            all_y_pred_norm.extend(vals.tolist())
            all_y_true_phys.extend((y_true * y_scale + y_offset).tolist())
            all_y_pred_phys.extend((vals * y_scale + y_offset).tolist())
        catastrophic = bool(
            scored["classification"] != "evaluated"
            or (r2_val is not None and r2_val < 0.0)
            or (rmse_over_tol is not None and rmse_over_tol > 5.0)
        )
        records.append({
            "probe_id": pr.probe_id,
            "domain": pr.domain,
            "probe_kind": pr.probe_kind,
            "prediction_status": st,
            "prediction_digest": p_dig,
            "producing_state_version": int(state_version),
            "producing_state_digest": state_digest,
            "physical_unit": str(sc.get("unit", "unit")),
            "rmse_physical": round(rmse_phys, 6) if rmse_phys is not None else None,
            "rmse_over_tolerance": round(rmse_over_tol, 6) if rmse_over_tol is not None else None,
            "rmse_over_y_std": round(rmse_over_y_std, 6) if rmse_over_y_std is not None else None,
            "r2": r2_val,
            "catastrophic_failure": catastrophic,
            **scored,
        })
    pooled_r2: float | None = None
    pooled_rmse_phys: float | None = None
    if len(all_y_true_norm) >= 2:
        yt_n, yp_n = np.asarray(all_y_true_norm, dtype=float), np.asarray(all_y_pred_norm, dtype=float)
        ss_t = float(np.sum((yt_n - float(np.mean(yt_n))) ** 2))
        if ss_t > 1e-12:
            pooled_r2 = round(1.0 - float(np.sum((yt_n - yp_n) ** 2)) / ss_t, 6)
        yt_p, yp_p = np.asarray(all_y_true_phys, dtype=float), np.asarray(all_y_pred_phys, dtype=float)
        pooled_rmse_phys = round(float(np.sqrt(np.mean((yt_p - yp_p) ** 2))), 6)
    valid_rmses = [float(r["rmse_physical"]) for r in records if r["rmse_physical"] is not None]
    uncapped = _summarize_uncapped_probe_metrics(records)
    return {
        "utility": u4ext.probe_utility(records),
        "mean_rmse_physical": round(float(np.mean(valid_rmses)), 6) if valid_rmses else None,
        "pooled_rmse_physical": pooled_rmse_phys,
        "pooled_r2": pooled_r2,
        "uncapped_metrics": uncapped,
        "probes": records,
        "per_probe": {r["probe_id"]: r for r in records},
        "producing_state_digest": state_digest,
        "engine_error_count": sum(r["classification"] == "engine_contract_error" for r in records),
        "scientific_abstention_count": sum(r["classification"] == "scientific_abstention" for r in records),
    }


def _neutral_linear_template(fnames: tuple[str, ...]) -> tuple[str, tuple[str, ...], dict[str, float]]:
    if len(fnames) == 1:
        return f"loc_a * {fnames[0]} + loc_c", ("loc_a", "loc_c"), {"loc_a": 0.5, "loc_c": 0.0}
    if len(fnames) == 2:
        return f"loc_a * {fnames[0]} + loc_b * {fnames[1]} + loc_c", ("loc_a", "loc_b", "loc_c"), {"loc_a": 0.5, "loc_b": 0.5, "loc_c": 0.0}
    return f"loc_a * {fnames[0]} + loc_b * {fnames[1]} + loc_d * {fnames[2]} + loc_c", ("loc_a", "loc_b", "loc_d", "loc_c"), {"loc_a": 0.5, "loc_b": 0.5, "loc_d": 0.5, "loc_c": 0.0}


def _neutral_calibrate_hegel_slice(
    theory: GlobalTheoryState,
    cal_obs: WorldObservation,
    *,
    allow_concepts: bool,
    fit_fn: Callable[..., dict[str, Any]],
) -> GlobalTheoryState:
    """Neutral U4-template-free post-hoc calibration using ONLY learned concepts/nodes + linear fallback."""
    th_c = u4r._light_structural_clone(theory)
    fnames = tuple(cal_obs.feature_names)
    x_mat = np.asarray(cal_obs.x_rows, dtype=float).reshape(-1, len(fnames))
    y_vec = np.asarray(cal_obs.y_values, dtype=float)
    n_rows = len(cal_obs.x_rows)
    tol = max(float(cal_obs.tolerance), 1e-6)
    sigma = max(compute_observation_noise_scale(cal_obs), 1e-6)
    cands: list[tuple[float, float, Any]] = []
    c_idx = th_c.active_concept_index()
    score_fn = lambda r, k: (r / tol) ** 2 + 0.03 * max(k, 1) / max(n_rows, 1)

    def _safe_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fit_fn(*args, **kwargs)
        except Exception:  # noqa: BLE001
            return {"ok": False}

    def record(fit: Mapping[str, Any], node_args: tuple[Any, ...], concept_update: Any = None) -> None:
        reg = {**c_idx, concept_update[0].concept_id: replace(concept_update[0], version=concept_update[1], parameter_values=concept_update[2])} if concept_update else c_idx
        if u4_transport.strict_expression_valid_on_box(node_args[2], fnames, x_mat, fit["params"], role_map=(node_args[8] if len(node_args) > 8 else None), concept_registry=reg):
            cands.append((score_fn(float(fit["rmse"]), int(fit["effective_dof"])), float(fit["rmse"]), (node_args, concept_update)))

    if allow_concepts:
        for cid, c_obj in list(c_idx.items())[:6]:
            arity = len(c_obj.input_roles)
            if arity > len(fnames):
                continue
            ord_f = fnames[:arity]
            args_s = ", ".join(f"loc_s * maximum({f}, 0.0)" if i == 0 else f for i, f in enumerate(ord_f))
            expr = f"loc_a * {cid}({args_s}) + loc_c"
            c_p, loc_p = tuple(c_obj.parameter_names), ("loc_s", "loc_a", "loc_c")
            bnds = {**c_obj.parameter_constraints, "loc_s": (0.25, 4.0), "loc_a": (-200.0, 200.0), "loc_c": (-200.0, 200.0)}
            a0, c0 = 1.0, 0.0
            try:
                env0 = {f: x_mat[:, i] for i, f in enumerate(fnames)}
                g0 = np.asarray(np.broadcast_to(evaluate_basis_term(f"{cid}({args_s})", {**env0, **c_obj.parameter_values, "loc_s": 1.0}, strict=True, concept_registry=c_idx), y_vec.shape), dtype=float)
                if np.all(np.isfinite(g0)) and float(np.std(g0)) > 1e-8:
                    sol0 = np.linalg.lstsq(np.column_stack([g0, np.ones_like(g0)]), y_vec, rcond=None)[0]
                    a0, c0 = float(np.clip(sol0[0], -200.0, 200.0)), float(np.clip(sol0[1], -200.0, 200.0))
            except Exception:  # noqa: BLE001
                pass
            init = {**c_obj.parameter_values, "loc_s": 1.0, "loc_a": a0, "loc_c": c0}
            modes: list[tuple[Any, Any, Any]] = [({**c_obj.parameter_values, "loc_s": 1.0}, None, None)]
            if n_rows >= 3:
                modes.append((c_obj.parameter_values if c_p else None, {"loc_s": 1.0} if n_rows <= 4 else None, {"loc_s": 0.35} if n_rows <= 4 else None))
            if c_p and n_rows >= 5:
                modes.append((None, {**c_obj.parameter_values, "loc_s": 1.0}, {**{p: 0.45 for p in c_p}, "loc_s": 0.35}))
            for frz, pm, ps in modes:
                fit = _safe_fit(expr, fnames, x_mat, y_vec, (*c_p, *loc_p), param_bounds=bnds, param_init=init, prior_mean=pm, prior_precision_sqrt=ps, prior_param_names=tuple(pm or ()), frozen_params=frz, noise_sigma=sigma, concept_registry=c_idx, max_nfev=80, compute_support_summary=False)
                if fit.get("ok"):
                    ver, upd = int(c_obj.version), None
                    if c_p and (frz is None or any(p not in frz for p in c_p)):
                        ver, upd = ver + 1, (c_obj, ver + 1, {p: float(fit["params"][p]) for p in c_p})
                    record(fit, (f"ncal_{cal_obs.domain}", cal_obs.domain, expr, ("loc_a", "loc_c"), ("loc_s",), {k: fit["params"][k] for k in loc_p}, {cid: ver}, bnds), upd)

    for item in th_c.retrieve_executable_hypotheses(cal_obs, include_archived=True, max_candidates=8)[:4]:
        nd = th_c.nodes.get(str(item.get("node_id", "")))
        sm_raw = (nd.metadata or {}).get("symbolic_mechanism") if nd is not None else None
        if not isinstance(sm_raw, dict) or any(cid in str(sm_raw.get("expression", "")) for cid in c_idx):
            continue
        sm = SymbolicMechanism.from_dict(sm_raw)
        rmap = {k: v for k, v in (nd.feature_role_map or {}).items() if v in fnames} if nd is not None else {}
        if all_p := tuple(dict.fromkeys([*sm.linear_parameters, *sm.nonlinear_parameters])):
            fit_d = _safe_fit(sm.expression, fnames, x_mat, y_vec, all_p, param_bounds={p: sm.parameter_constraints.get(p, (-200.0, 200.0)) for p in all_p}, param_init=sm.parameter_values, feature_role_map=rmap or None, prior_mean=sm.parameter_values, prior_precision_sqrt={p: 0.35 for p in all_p}, prior_param_names=all_p, noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
            if fit_d.get("ok"):
                record(fit_d, (f"ncal_d_{cal_obs.domain}", cal_obs.domain, sm.expression, sm.linear_parameters, sm.nonlinear_parameters, {p: fit_d["params"][p] for p in all_p}, None, sm.parameter_constraints, rmap or None))

    # Neutral linear fallback ONLY (zero synthetic nonlinear templates!)
    if n_rows >= 2:
        t_expr, t_p, t_init = _neutral_linear_template(fnames)
        fb_bnds = {p: (-200.0, 200.0) for p in t_p}
        fit_l = _safe_fit(t_expr, fnames, x_mat, y_vec, t_p, param_bounds=fb_bnds, param_init=t_init, noise_sigma=sigma, max_nfev=60, compute_support_summary=False)
        if fit_l.get("ok"):
            record(fit_l, (f"ncal_lin_{cal_obs.domain}", cal_obs.domain, t_expr, t_p, (), {p: fit_l["params"][p] for p in t_p}, None, fb_bnds))

    if not cands:
        return th_c
    node_args, upd = min(cands, key=lambda it: (it[0], it[1]))[2]
    winner = u4r._light_structural_clone(th_c)
    if upd:
        concept, version, params = upd
        winner.register_concept_node(replace(concept, version=version, parameter_values=params))
    u4r._upsert_mech_node(winner, *node_args)
    return winner


def _neutral_calibrate_external_slice(state: u4ext.U4MemoryArchiveState, cal_obs: WorldObservation) -> u4ext.U4MemoryArchiveState:
    """Neutral U4-template-free post-hoc calibration for external archive baselines (1D/2D/3D fair)."""
    trial = state.clone()
    fnames = tuple(cal_obs.feature_names)
    x_mat = np.asarray(cal_obs.x_rows, dtype=float).reshape(-1, len(fnames))
    y_vec = np.asarray(cal_obs.y_values, dtype=float)
    n_rows, tol, sigma = len(y_vec), max(float(cal_obs.tolerance), 1e-6), max(compute_observation_noise_scale(cal_obs), 1e-6)
    cands: list[dict[str, Any]] = []

    def _try(raw_expr: str, fid: str | None, sh_n: Sequence[str], loc_n: Sequence[str], bnds: Mapping[str, Any], init: Mapping[str, float], pm: Any = None, ps: Any = None, pn: Sequence[str] = (), frz: Any = None) -> None:
        try:
            exp_e = u4ext._expand_shared_calls(raw_expr, trial.shared_models)
        except Exception:  # noqa: BLE001
            return
        used = set(extract_basis_variables([exp_e]))
        sh_u = tuple(p for p in sh_n if p in used)
        loc_u = tuple(p for p in loc_n if p in used and p not in sh_u)
        frz_c = {k: float(v) for k, v in (frz or {}).items() if k in used}
        pm_a, ps_a, pn_a = u4ext._align_prior(sh_u, frz_c, pm, ps, pn)
        try:
            fit = fit_symbolic_regularized(exp_e, fnames, x_mat, y_vec, (*sh_u, *loc_u), param_bounds=bnds, param_init=init, prior_mean=pm_a, prior_precision_sqrt=ps_a, prior_param_names=pn_a, frozen_params=frz_c or None, noise_sigma=sigma, max_nfev=80, compute_support_summary=False)
        except Exception:  # noqa: BLE001
            return
        trial.fit_count += 1
        trial.cpu_ms += float(fit.get("fit_cpu_ms", 0.0))
        if not fit.get("ok") or not u4_transport.strict_expression_valid_on_box(exp_e, fnames, x_mat, fit["params"]):
            return
        sc = (float(fit["rmse"]) / tol) ** 2 + 0.03 * max(int(fit["effective_dof"]), 1) / max(n_rows, 1)
        cands.append({"score": sc, "rmse": float(fit["rmse"]), "raw": raw_expr, "fid": fid, "sh_u": sh_u, "loc_u": loc_u, "params": dict(fit["params"]), "bnds": dict(bnds)})

    for fid in sorted(trial.shared_models):
        fam = trial.shared_models[fid]
        in_vars = list(fam.get("input_vars") or ())
        if not in_vars or len(in_vars) > len(fnames):
            continue
        sh_vals = {str(k): float(v) for k, v in (fam.get("shared_params") or {}).items()}
        sh_n = tuple(str(p) for p in (fam.get("shared_param_names") or sh_vals.keys()))
        sh_b = u4ext._norm_bounds_dict(fam.get("param_bounds"))
        args_c = [f"loc_s * maximum({fnames[i]}, 0.0)" if i == 0 else fnames[i] for i in range(len(in_vars))]
        call_s, wrap_e = f"{fid}({', '.join(args_c)})", f"loc_a * {fid}({', '.join(args_c)}) + loc_c"
        try:
            oa, oc = u4ext._ols_affine_init(u4ext._expand_shared_calls(call_s, trial.shared_models), fnames, x_mat, y_vec, sh_vals)
        except Exception:  # noqa: BLE001
            oa, oc = 1.0, 0.0
        bnds = {**u4ext._DEFAULT_BOUNDS, **sh_b, "loc_s": (0.25, 4.0), "loc_a": (-200.0, 200.0), "loc_c": (-200.0, 200.0)}
        init = {**sh_vals, "loc_s": 1.0, "loc_a": oa, "loc_c": oc}
        _try(wrap_e, fid, sh_n, ("loc_s", "loc_a", "loc_c"), bnds, init, frz={**sh_vals, "loc_s": 1.0})
        if n_rows >= 3:
            _try(wrap_e, fid, sh_n, ("loc_s", "loc_a", "loc_c"), bnds, init, frz=sh_vals)
        if n_rows >= 5 and fam.get("prior_mean") and fam.get("prior_precision_sqrt") is not None:
            _try(wrap_e, fid, sh_n, ("loc_s", "loc_a", "loc_c"), bnds, init, pm=fam["prior_mean"], ps=fam["prior_precision_sqrt"], pn=sh_n)

    seen: set[str] = set()
    for src in [*trial.domain_models.values(), *(m for m in trial.archived_models if m.get("kind") == "domain")]:
        ex = str(src.get("expression", "")).strip()
        if not src.get("family_id") and tuple(src.get("feature_names") or ()) == fnames and ex and ex not in seen:
            seen.add(ex)
            lps = tuple(str(p) for p in (src.get("local_param_names") or (src.get("local_params") or {}).keys()))
            _try(ex, None, (), lps, {**u4ext._DEFAULT_BOUNDS, **u4ext._norm_bounds_dict(src.get("param_bounds"))}, src.get("local_params") or {})

    if n_rows >= 2:
        t_expr, t_p, t_init = _neutral_linear_template(fnames)
        _try(t_expr, None, (), t_p, {p: (-200.0, 200.0) for p in t_p}, t_init)

    if cands:
        win = min(cands, key=lambda c: (c["score"], c["rmse"]))
        sh_set = set(win["sh_u"])
        base_sh = (trial.shared_models.get(str(win["fid"])) or {}).get("shared_params") or {}
        sh_ov = {k: float(win["params"][k]) for k in win["sh_u"] if win["fid"] and k in win["params"] and abs(float(win["params"][k]) - float(base_sh.get(k, 0.0))) > 0.0}
        trial.set_domain_model(cal_obs.domain, feature_names=fnames, expression=win["raw"], family_id=win["fid"], local_param_names=win["loc_u"], local_params={k: float(v) for k, v in win["params"].items() if k not in sh_set}, shared_param_overrides=sh_ov, param_bounds=win["bnds"])
    return trial


def _evaluate_real_nested_tasks(
    tasks: Sequence[RealNestedCalibrationTask],
    calibrate_and_score_fn: Callable[[RealNestedCalibrationTask, int], dict[str, Any]],
) -> dict[str, Any]:
    if not tasks:
        return {"by_n_cal": {}, "rmse_physical_by_n_cal": {}, "per_task": {}, "engine_error_count": 0, "scientific_abstention_count": 0}
    n_grid = sorted({k for t in tasks for k in t.calibration_by_n})
    per_task: dict[str, Any] = {}
    errors = abstentions = 0
    for t in tasks:
        per_task[t.task_id] = {}
        for k_n in sorted(t.calibration_by_n):
            res = calibrate_and_score_fn(t, k_n)
            per_task[t.task_id][str(k_n)] = {
                "utility": round(float(res["utility"] or 0.0), 6),
                "rmse_physical": res["mean_rmse_physical"],
                "r2": res["pooled_r2"],
            }
            errors += int(res["engine_error_count"])
            abstentions += int(res["scientific_abstention_count"])
    by_n_u: dict[str, float] = {}
    by_n_rmse: dict[str, float | None] = {}
    for k_n in n_grid:
        ks = str(k_n)
        us = [per_task[t.task_id][ks]["utility"] for t in tasks if ks in per_task[t.task_id]]
        rs = [per_task[t.task_id][ks]["rmse_physical"] for t in tasks if ks in per_task[t.task_id] and per_task[t.task_id][ks]["rmse_physical"] is not None]
        by_n_u[ks] = round(float(np.mean(us)), 6) if us else 0.0
        by_n_rmse[ks] = round(float(np.mean(rs)), 6) if rs else None
    return {
        "by_n_cal": by_n_u,
        "rmse_physical_by_n_cal": by_n_rmse,
        "per_task": per_task,
        "state_digest_unchanged": True,
        "engine_error_count": errors,
        "scientific_abstention_count": abstentions,
    }


def _fit_proposed_family_nd(work: u4ext.U4MemoryArchiveState, sh_raw: Mapping[str, Any], domains: Sequence[Mapping[str, Any]], prefix_by_dom: Mapping[str, Sequence[WorldObservation]]) -> bool:
    """1D/2D/3D-fair shared-family joint fitter matching `u4_external_baselines._fit_proposed_family`."""
    fid = str(sh_raw["family_id"])
    in_vars = [str(v) for v in (sh_raw.get("input_vars") or ("v0",))]
    sh_expr = str(sh_raw["expression"]).strip()
    sh_pnames = [str(p) for p in (sh_raw.get("shared_param_names") or ())]
    sh_bnds = {**u4ext._DEFAULT_BOUNDS, **u4ext._norm_bounds_dict(sh_raw.get("param_bounds"))}
    members = [str(d) for d in (sh_raw.get("member_domains") or ()) if str(d) in prefix_by_dom]
    if not members:
        return False
    prev_fam, req_anc = work.shared_models.get(fid), str(sh_raw.get("gauge_anchor_domain") or "")
    expr_by_d, lps_by_d, ds_by_d, local_bounds, guards = {}, {}, {}, {}, {}
    for m_dom in members:
        mb = list(prefix_by_dom[m_dom])
        ds_by_d[m_dom] = mb
        cand_u = next((u for u in domains if u["domain"] == m_dom and u.get("family_id") == fid), None)
        if cand_u is not None:
            local_bounds[m_dom] = u4ext._norm_bounds_dict(cand_u.get("param_bounds"))
            guards[m_dom] = cand_u.get("scope_guards") or []
            if guards[m_dom]:
                scoped = []
                for batch in mb:
                    mask = evaluate_scope_guard_mask(guards[m_dom], batch.feature_names, np.asarray(batch.x_rows))
                    if np.any(mask):
                        scoped.append(replace(batch, x_rows=tuple(r for r, k in zip(batch.x_rows, mask) if k), y_values=tuple(y for y, k in zip(batch.y_values, mask) if k)))
                if not scoped:
                    return False
                ds_by_d[m_dom] = scoped
            expr_by_d[m_dom], lps_by_d[m_dom] = str(cand_u["expression"]), tuple(str(p) for p in (cand_u.get("local_param_names") or ()))
        else:
            fn = mb[0].feature_names
            if len(in_vars) > len(fn):
                return False
            args_s = ", ".join(f"loc_s * maximum({fn[i]}, 0.0)" if i == 0 else fn[i] for i in range(len(in_vars)))
            expr_by_d[m_dom], lps_by_d[m_dom] = f"loc_a * {fid}({args_s}) + loc_c", ("loc_s", "loc_a", "loc_c")
    anchor = req_anc if req_anc in ds_by_d else members[0]
    prev_sh = (prev_fam or {}).get("shared_params") or {}
    sh_init = {p: float(prev_sh.get(p, 1.0)) for p in sh_pnames}
    registry = {**work.shared_models, fid: {"expression": sh_expr, "input_vars": in_vars}}
    u4ext._expand_shared_calls(sh_expr, registry)
    expanded = {md: u4ext._expand_shared_calls(ex, registry) for md, ex in expr_by_d.items()}
    loc_init = {}
    for md in members:
        xm = np.vstack([np.asarray(b.x_rows, dtype=float) for b in ds_by_d[md]])
        ym = np.concatenate([np.asarray(b.y_values, dtype=float) for b in ds_by_d[md]])
        oa, oc = u4ext._ols_affine_init(expanded[md], ds_by_d[md][0].feature_names, xm, ym, sh_init)
        loc_init[md] = {"loc_s": 1.0, "loc_a": oa, "loc_c": oc}
    lo, hi = local_bounds.get(anchor, {}).get("loc_a", u4ext._DEFAULT_BOUNDS["loc_a"])
    anc_pin = {"loc_a": float(np.clip(math.copysign(1.0, loc_init[anchor]["loc_a"]), -math.inf if lo is None else lo, math.inf if hi is None else hi))} if "loc_a" in lps_by_d[anchor] else None
    j_res = work.fit_joint_family(fid, ds_by_d, expression_by_domain=expanded, shared_params=sh_pnames, local_params_by_domain=lps_by_d, param_bounds=sh_bnds, local_param_bounds_by_domain=local_bounds, param_init=sh_init, local_param_init_by_domain=loc_init, gauge_anchor_domain=anchor, anchor_local_values=anc_pin, max_nfev=95, commit=False)
    if not j_res["ok"]:
        return False
    work.register_shared_model(fid, expression=sh_expr, input_vars=in_vars, shared_param_names=sh_pnames, shared_params=j_res["shared_params"], param_bounds=sh_bnds, prior_mean=j_res["shared_params"], prior_precision_sqrt=j_res["prior_precision_sqrt"], support_summary=j_res["support_summary"], member_domains=members, gauge_anchor_domain=anchor)
    work.shared_models[fid]["core_domains"] = list(members)
    for md in members:
        work.set_domain_model(md, feature_names=ds_by_d[md][0].feature_names, expression=expr_by_d[md], family_id=fid, local_param_names=lps_by_d[md], local_params=j_res["local_params_by_domain"][md], param_bounds={**sh_bnds, **local_bounds.get(md, {})}, scope_guards=guards.get(md), support_summary=j_res["support_summary"])
    direct = set((prev_fam or {}).get("member_domains", ())) | set(members)
    siblings = set(direct)
    for dom, model in work.domain_models.items():
        branches = model.get("scoped_branches") or [model]
        deps = {b.get("family_id") for b in branches}
        if fid in deps:
            direct.add(dom)
        for br in branches:
            u4ext._expand_shared_calls(br["expression"], work.shared_models, dependencies=deps)
        if fid in deps:
            siblings.add(dom)
    for dom in siblings:
        if dom not in work.domain_models or not prefix_by_dom.get(dom):
            return False
        if not u4ext._domain_batches_pass(work, dom, prefix_by_dom[dom] if prev_fam or dom not in members else ds_by_d[dom], margin=1.0)[0]:
            return False
    work.shared_models[fid]["member_domains"] = sorted(direct)
    return True


def _apply_real_external_proposal(state: u4ext.U4MemoryArchiveState, parsed: Mapping[str, Any], prefix_by_dom: Mapping[str, Sequence[WorldObservation]], *, reset_prior_state: bool = False) -> u4ext.U4MemoryArchiveState:
    work = u4ext.U4MemoryArchiveState(version=state.version) if reset_prior_state else state.clone()
    work.fit_count, work.verify_count, work.cpu_ms = state.fit_count, state.verify_count, state.cpu_ms
    try:
        domains = [d for d in parsed.get("domain_updates", ()) if d["domain"] in prefix_by_dom]
        revised: set[str] = set()
        for fam in parsed.get("shared_model_updates", ()):
            with work.counted_trial() as staged:
                try:
                    if _fit_proposed_family_nd(staged, fam, domains, prefix_by_dom):
                        work = staged
                        revised.add(str(fam["family_id"]))
                except u4ext._PROPOSAL_ERRORS:
                    pass
        rejected = {str(f["family_id"]) for f in parsed.get("shared_model_updates", ())} - revised
        for dom in dict.fromkeys(d["domain"] for d in domains):
            items = [d for d in domains if d["domain"] == dom and d.get("family_id") not in rejected and (not d.get("family_id") or d["family_id"] in work.shared_models)]
            u4ext._fit_domain_candidates(work, dom, items, prefix_by_dom[dom], revised)
    except u4ext._PROPOSAL_ERRORS:
        pass
    if reset_prior_state and (not work.domain_models or state.domain_models.keys() - work.domain_models.keys()):
        state.fit_count, state.verify_count, state.cpu_ms = work.fit_count, work.verify_count, work.cpu_ms
        return state
    return work


def _make_generic_real_mock_hegel_fn(*, allow_concept_invention: bool) -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    """Generic dataset-agnostic polynomial/smooth mock proposer for contract & smoke testing ONLY."""
    def _mock(sandbox_dir: Path, _host_ctx: dict[str, Any]) -> dict[str, Any]:
        pub = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        cur = pub["current_observation"]
        verify_sandbox_isolation(sandbox_dir, current_step_index=int(cur["step_index"]), extra_forbidden_strings=REAL_SCIENCE_CANARY_STRINGS)
        dom, fnames = str(cur["domain"]), [str(f) for f in cur["feature_names"]]
        cur_dom_ids = list((pub.get("routing_hints") or {}).get("current_domain_active_node_ids") or [])
        op_dom, tgt_ids = ("Generalize", cur_dom_ids[:1]) if cur_dom_ids else ("Specialize", [])
        wide_guard = None if cur_dom_ids else [{"field": fnames[0], "op": ">=", "value": -1000.0}]
        patches: list[dict[str, Any]] = []
        if len(fnames) == 1:
            f0 = fnames[0]
            patches.append(u4r._patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"p0 * ({f0} ** 2) + p1 * {f0} + p2", lin=["p0", "p1", "p2"], nlin=[], bnds=[], claim=f"Quadratic mock on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
            if allow_concept_invention:
                cspec = {"concept_id": "c_mock_1d", "input_roles": ["__a0"], "output_role": "y", "body_ir": "k0 * (__a0 ** 2) + k1 * __a0 + k2 * exp(k3 * __a0)", "parameter_names": ["k0", "k1", "k2", "k3"], "parameter_constraints": [{"param": "k3", "low": -2.0, "high": 2.0}], "dependency_concept_versions": [], "applicability_guard": None}
                patches.append(u4r._patch_item(op="InventOperator", dom=dom, tgt=tgt_ids, expr=f"loc_a * c_mock_1d(loc_s * maximum({f0}, 0.0)) + loc_c", lin=["loc_a", "loc_c"], nlin=["loc_s"], bnds=[("loc_s", 0.3, 3.0)], claim=f"Shared 1D mock concept on {dom}", allow_c=True, cspec=cspec))
        elif len(fnames) == 2:
            f0, f1 = fnames
            patches.append(u4r._patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"p0 * {f0} + p1 * {f1} + p2 * ({f1} ** 2) + p3 * sin({f0}) + p4 * cos({f0}) + p5", lin=["p0", "p1", "p2", "p3", "p4", "p5"], nlin=[], bnds=[], claim=f"Smooth 2D mock on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
        else:
            f0, f1, f2 = fnames[:3]
            patches.append(u4r._patch_item(op=op_dom, dom=dom, tgt=tgt_ids, expr=f"p0 * log1p(maximum({f0}, 0.0)) + p1 * {f1} + p2 * {f2} + p3", lin=["p0", "p1", "p2", "p3"], nlin=[], bnds=[], claim=f"Smooth 3D mock on {dom}", allow_c=allow_concept_invention, guard=wide_guard))
        structured = {"scientific_rationale": f"Generic mock synthesis for {dom}.", "patches": patches[:4]}
        if not _matches_output_schema(structured, schema):
            raise AssertionError(f"Generic mock patch failed schema on {dom}")
        return {"patches": structured["patches"], "usage": {"prompt_tokens": 800, "cached_tokens": 100, "completion_tokens": 120}}
    return _mock


def _make_generic_real_mock_external_fn() -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    def _mock(sandbox_dir: Path, _pub_ctx: dict[str, Any]) -> dict[str, Any]:
        disk_ctx = u4_transport.expand_u4_external_context_refs(json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8")))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        dom_updates = []
        for d_rec in disk_ctx.get("observed_domains") or ():
            dom, fnames = str(d_rec["domain"]), [str(f) for f in d_rec["feature_names"]]
            if len(fnames) == 1:
                ex, lps = f"p0 * ({fnames[0]} ** 2) + p1 * {fnames[0]} + p2", ["p0", "p1", "p2"]
            elif len(fnames) == 2:
                ex, lps = f"p0 * {fnames[0]} + p1 * {fnames[1]} + p2 * ({fnames[1]} ** 2) + p3 * sin({fnames[0]}) + p4 * cos({fnames[0]}) + p5", ["p0", "p1", "p2", "p3", "p4", "p5"]
            else:
                ex, lps = f"p0 * log1p(maximum({fnames[0]}, 0.0)) + p1 * {fnames[1]} + p2 * {fnames[2]} + p3", ["p0", "p1", "p2", "p3"]
            dom_updates.append({"domain": dom, "family_id": None, "expression": ex, "local_param_names": lps, "param_bounds": [], "scope_guards": [], "scope_mode": "replace"})
        structured = {"scientific_rationale": "Generic external mock synthesis.", "shared_model_updates": [], "domain_updates": dom_updates}
        if not _matches_output_schema(structured, schema):
            raise AssertionError("Generic external mock violated schema")
        return {"response": structured, "usage": {"prompt_tokens": 850 + 30 * len(dom_updates), "cached_tokens": 120, "completion_tokens": 130}}
    return _mock


def _eval_probes_pass_tolerance(ev_probes: Sequence[Mapping[str, Any]]) -> bool:
    """Exact unrounded held-out tolerance check across all arms for `zero_call_heldout_success` (`P1-03` / `P2-09`)."""
    if not ev_probes:
        return False
    for p in ev_probes:
        if str(p.get("classification")) != "evaluated":
            return False
        if "passed" in p:
            if not bool(p["passed"]):
                return False
        else:
            rmse = p.get("rmse")
            tol = p.get("tolerance")
            if rmse is None or tol is None or not (math.isfinite(float(rmse)) and float(rmse) <= float(tol)):
                return False
    return True


def _snapshot_domain_concepts(th_obj: GlobalTheoryState) -> dict[str, dict[str, Any]]:
    from hegel_machine.cognition.m11_theory_state import extract_node_called_concepts  # noqa: PLC0415

    act_c = th_obj.active_concept_index()
    by_dom: dict[str, dict[str, Any]] = {}
    for nd in th_obj.active_nodes():
        if nd.layer_role == "concept":
            continue
        dom_k = str(nd.domain)
        rec = by_dom.setdefault(dom_k, {"node_ids": [], "versions": {}, "arities": {}})
        rec["node_ids"].append(str(nd.node_id))
        b_vers = (getattr(nd, "metadata", None) or {}).get("bound_concept_versions") or {}
        for cid in extract_node_called_concepts(nd):
            if cid in act_c:
                cid_s = str(cid)
                ver_v = int(b_vers.get(cid_s, act_c[cid].version))
                rec["versions"][cid_s] = max(int(rec["versions"].get(cid_s, 0)), ver_v)
                rec["arities"][cid_s] = len(act_c[cid].input_roles)
    return {
        d: {
            "node_ids": sorted(v["node_ids"]),
            "versions": dict(sorted(v["versions"].items())),
            "arities": dict(sorted(v["arities"].items())),
        }
        for d, v in by_dom.items()
    }


def _diff_committed_historical_adoptions(
    pre_concepts: Mapping[str, Mapping[str, Any]],
    post_concepts: Mapping[str, Mapping[str, Any]],
    *,
    episode_index: int,
    trigger_domain: str,
    trigger_evidence_id: str,
    executed_action: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify read-only per-observation historical concept adoptions and version/ID upgrades (`R4-P1-03`)."""
    new_adoptions: list[dict[str, Any]] = []
    stale_upgrades: list[dict[str, Any]] = []
    for h_dom, pre_info in sorted(pre_concepts.items()):
        if h_dom == trigger_domain:
            continue
        post_info = post_concepts.get(h_dom)
        if not post_info or not post_info["versions"]:
            continue
        pre_vers = pre_info["versions"]
        post_vers = post_info["versions"]
        added_or_upgraded = {
            cid: {
                "before_version": pre_vers.get(cid),
                "after_version": int(post_ver),
                "arity": int(post_info["arities"][cid]),
            }
            for cid, post_ver in post_vers.items()
            if cid not in pre_vers or int(post_ver) > int(pre_vers[cid])
        }
        if not added_or_upgraded:
            continue
        max_added_arity = max((int(v["arity"]) for v in added_or_upgraded.values()), default=0)
        witness = {
            "episode_index": int(episode_index),
            "trigger_domain": str(trigger_domain),
            "trigger_evidence_id": str(trigger_evidence_id),
            "executed_action": str(executed_action),
            "target_domain": h_dom,
            "before_concepts": sorted(pre_vers),
            "before_concept_versions": dict(pre_vers),
            "after_concepts": sorted(post_vers),
            "after_concept_versions": dict(post_vers),
            "added_or_upgraded_concepts": dict(sorted(added_or_upgraded.items())),
            "max_added_arity": max_added_arity,
        }
        if not pre_vers:
            new_adoptions.append(witness)
        else:
            stale_upgrades.append(witness)
    return new_adoptions, stale_upgrades


def run_real_hegel_stream(
    real_spec: RealScienceLineageSpec,
    arm: str,
    *,
    out_dir: Path | None = None,
    transport: str = "mock",
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    timeout_seconds: float = u4r.DEFAULT_TIMEOUT_SECONDS,
    max_calls_per_lineage: int = DEFAULT_REAL_MAX_CALLS,
    max_retries: int = 1,
    use_bwrap_isolation: bool = True,
    account_name: str | None = None,
    run_nonce: str = "real_rbench_v1",
    context_policy_version: str = DEFAULT_CONTEXT_POLICY_VERSION,
    proposal_context_token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    deferred_adoption_policy_version: str = DEFAULT_ADOPTION_POLICY_VERSION,
    max_deferred_adoption_targets_per_event: int = DEFAULT_MAX_ADOPTION_TARGETS,
) -> dict[str, Any]:
    assert_real_science_zero_leakage(real_spec)
    spec = real_spec.u4_spec
    stream_key = f"{spec.lineage_id}__{arm}"
    src_digest = real_science_source_code_digest()
    prefix_digest = spec.public_prefix_digest()
    scoring_digest = real_spec_scoring_digest(real_spec)
    proto_dict = {
        "suite": real_spec.suite,
        "variant": real_spec.variant,
        "arm": arm,
        "transport": transport,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_calls_per_lineage": int(max_calls_per_lineage),
        "max_retries": int(max_retries),
        "timeout_seconds": float(timeout_seconds),
        "use_bwrap_isolation": bool(use_bwrap_isolation),
        "max_active_queries_per_lineage": 0,
        "allowed_bounds_mode": ALLOWED_BOUNDS_PARITY_MODE,
        "context_policy_version": str(context_policy_version),
        "proposal_context_token_budget": int(proposal_context_token_budget),
        "deferred_adoption_policy_version": str(deferred_adoption_policy_version),
        "max_deferred_adoption_targets_per_event": int(max_deferred_adoption_targets_per_event),
        "source_code_digest": src_digest,
        "world_prefix_digest": prefix_digest,
        "real_scoring_digest": scoring_digest,
        "run_nonce": run_nonce,
    }
    account_name = u4r._stream_account(account_name, transport, use_bwrap_isolation, proto_dict)
    proto_dig = _json_sha256([proto_dict, scoring_digest])
    stream_ckpt = (Path(out_dir) / "checkpoints" / "streams" / f"{stream_key}.json") if out_dir is not None else None
    flags = u4r.U4_HEGEL_ARM_FLAGS[arm]
    budget = {
        **u4r.U4_BUDGET_DEFAULTS,
        "max_calls_per_lineage": int(max_calls_per_lineage),
        "max_retries": int(max_retries),
        "max_active_queries_per_step": 0,
        "max_active_queries_per_generation": 0,
        "max_active_queries_per_lineage": 0,
    }
    if paused := u4r._disk_pause(out_dir, spec, arm, account_name, transport, budget["max_calls_per_lineage"], budget["max_retries"]):
        return _annotate_real_pause(paused, real_spec)
    proposer = None if transport == "zero_token" else u4r.U4JournaledProposer(
        stream_key=stream_key,
        allow_concept_invention=flags["structure_growth"],
        transport=transport,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        max_calls_per_lineage=int(budget["max_calls_per_lineage"]),
        max_retries=int(budget["max_retries"]),
        max_patches=int(budget["max_patches"]),
        use_bwrap_isolation=use_bwrap_isolation,
        out_dir=out_dir,
        run_nonce=run_nonce,
        mock_response_fn=(_make_generic_real_mock_hegel_fn(allow_concept_invention=flags["structure_growth"]) if transport == "mock" else None),
        extra_forbidden_strings=_real_forbidden_strings(real_spec),
        context_policy_version=context_policy_version,
        proposal_context_token_budget=int(proposal_context_token_budget),
    )
    if stream_ckpt is not None and stream_ckpt.exists() and not (proposer and proposer.orphan_intent):
        cached = read_json_checkpoint(stream_ckpt)
        if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
            return dict(cached["result"])

    state, policy, current_gen = GlobalTheoryState(), u4r.build_u4_calibrated_initial_policy(), 0
    state.lineage_id, state.generation_index = spec.lineage_id, 0
    eng = u4r.make_u4_hegel_engine(
        arm,
        policy,
        oracle=None,
        external_proposer=proposer,
        transport=transport,
        budget=budget,
        deferred_adoption_policy_version=deferred_adoption_policy_version,
        max_deferred_adoption_targets_per_event=int(max_deferred_adoption_targets_per_event),
    )
    t0_cpu = time.process_time()
    public_trajectory, episode_timeline, blanket_ratios, domain_hist_utils = [], [], [], {}
    all_online_ev_probes: list[dict[str, Any]] = []
    structural_revisions = total_abstentions = total_errors = blanket_failures = 0
    observed: list[WorldObservation] = []
    status = "completed"
    cum_adopt_stats: dict[str, int] = {}

    committed_new_adoptions_all: list[dict[str, Any]] = []
    committed_stale_upgrades_all: list[dict[str, Any]] = []
    stream_hist_retention_rates: list[float] = []

    for ep in spec.episodes:
        if proposer and proposer.orphan_intent:
            status = "paused_unknown_usage"
            break
        if int(ep.generation_index) > current_gen:
            if flags["policy_learning"] and public_trajectory:
                policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)
            current_gen = state.generation_index = int(ep.generation_index)
            eng = u4r.make_u4_hegel_engine(
                arm,
                policy,
                oracle=None,
                external_proposer=proposer,
                transport=transport,
                budget=budget,
                deferred_adoption_policy_version=deferred_adoption_policy_version,
                max_deferred_adoption_targets_per_event=int(max_deferred_adoption_targets_per_event),
            )
        pred_step = 4 * int(ep.episode_index)
        pre_state = state.clone(purpose="revision_candidate")
        last_obs_pre = ep.observations[-1]
        incumbent_nids = sorted(nd.node_id for nd in pre_state.active_nodes(last_obs_pre.domain))
        adopt_before = dict(getattr(eng.engine, "deferred_adoption_stats", {}) or {})
        exp_b, cand_b = u4r._receipt_count(state, "explain_obligation"), u4r._receipt_count(state, "candidate_eval")
        rep = None
        ep_ret_rates: list[float] = []
        ep_committed_new: list[dict[str, Any]] = []
        ep_committed_upgrades: list[dict[str, Any]] = []
        try:
            for obs in ep.observations:
                observed.append(obs)
                pre_obs_concepts = _snapshot_domain_concepts(state)
                with u4r._account_env_context(account_name):
                    rep = eng.hegel_step(state, obs)
                h_ret = getattr(rep, "historical_retention_rate", None)
                if isinstance(h_ret, (int, float)) and not isinstance(h_ret, bool) and math.isfinite(float(h_ret)):
                    ep_ret_rates.append(float(h_ret))
                post_obs_concepts = _snapshot_domain_concepts(state)
                step_new, step_upg = _diff_committed_historical_adoptions(
                    pre_obs_concepts,
                    post_obs_concepts,
                    episode_index=int(ep.episode_index),
                    trigger_domain=str(obs.domain),
                    trigger_evidence_id=str(obs.evidence_id),
                    executed_action=str(getattr(rep, "chosen_action", "")),
                )
                ep_committed_new.extend(step_new)
                committed_new_adoptions_all.extend(step_new)
                ep_committed_upgrades.extend(step_upg)
                committed_stale_upgrades_all.extend(step_upg)
        except InfraExecutionPausedError:
            status = "paused_cli_failure"
            break
        if proposer is not None and any((not r.usage_known) or r.usage_unknown_attempt_count > 0 for r in proposer.call_receipts):
            status = "paused_unknown_usage"
            break
        if proposer and any(u4r._isolation_failed(r.to_dict(), transport) for r in proposer.call_receipts):
            status = "paused_isolation_failure"
            break
        assert rep is not None
        calls_ep = sum(r.evidence_id in {o.evidence_id for o in ep.observations} for r in proposer.call_receipts) if proposer else 0
        verif_ep, fits_ep = u4r._receipt_count(state, "explain_obligation") - exp_b, u4r._receipt_count(state, "candidate_eval") - cand_b
        dts = [deepcopy(d) for d in (getattr(rep, "decision_transitions", None) or ())]
        for dt_it in dts:
            if isinstance(dt_it, dict) and isinstance(dt_it.get("actual_action_cost"), dict):
                dt_it["actual_action_cost"].pop("elapsed_ms", None)
        dt0 = dts[0] if dts and isinstance(dts[0], dict) else {}
        v_ratio: float | None = None
        if len(pre_state.obligations) > 0 and rep.chosen_action not in {"Reuse", "NoChange"}:
            if int(ep.episode_index) in {1, len(spec.episodes) // 2, len(spec.episodes) - 1}:
                b_aud = audit_blanket_with_fault_injection(u4r._light_structural_clone(pre_state), u4r._light_structural_clone(state), fault_mode="none")
                blanket_failures += int(not b_aud.get("audit_passed"))
                v_ratio = round(float(b_aud["v_blanket_over_v_full"]), 6) if (b_aud.get("audit_passed") and b_aud.get("v_blanket_over_v_full") is not None) else None
            else:
                tb = DynamicRevisionBlanket.compute_candidate_blanket(pre_state, state)
                v_ratio = round(len(tb.obligations_to_reverify) / float(len(pre_state.obligations)), 6)
            if v_ratio is not None:
                blanket_ratios.append(v_ratio)
        last_obs = ep.observations[-1]
        step_valid = bool(rep.contradiction_resolved and math.isfinite(float(rep.final_rmse)) and float(rep.final_rmse) <= float(last_obs.tolerance) + 1e-9)
        public_trajectory.append(u4r._traj_step_record(ep.generation_index, last_obs, rep, dts, verif_ep=verif_ep, fits_ep=fits_ep, step_valid=step_valid))
        clone_ro = u4r._light_structural_clone(state)
        scored = _score_probes_with_physical_metrics((*ep.eval_probes, *ep.retention_probes), lambda p: u4r._predict_theory(clone_ro, p), real_spec.domain_physical_scales, clone_ro.theory_version, clone_ro.theory_sha256())
        structural_revisions += int(pre_state.theory_sha256() != scored["producing_state_digest"])
        total_abstentions += scored["scientific_abstention_count"]
        total_errors += scored["engine_error_count"]
        probes = scored["probes"]
        gate_passed = any((dt.get("zero_call_gate") or {}).get("passed") is True or dt.get("zero_call_gate_passed") is True for dt in dts)
        for pr_m in probes:
            domain_hist_utils.setdefault((pr_m["domain"], pr_m["probe_kind"]), []).append((int(ep.episode_index), float(pr_m["utility"])))
        ev_probes_s = probes[: len(ep.eval_probes)]
        ret_probes_s = probes[len(ep.eval_probes) :]
        all_online_ev_probes.extend(ev_probes_s)
        ev_rmses = [float(p["rmse_physical"]) for p in ev_probes_s if p["rmse_physical"] is not None]
        zc_heldout_ok = bool(calls_ep == 0 and step_valid and _eval_probes_pass_tolerance(ev_probes_s))
        adopt_after = dict(getattr(eng.engine, "deferred_adoption_stats", {}) or {})
        adopt_delta: dict[str, int] = {}
        for k_ad, v_ad in adopt_after.items():
            dv = int(v_ad) - int(adopt_before.get(k_ad, 0))
            if dv != 0:
                adopt_delta[str(k_ad)] = dv
                cum_adopt_stats[str(k_ad)] = cum_adopt_stats.get(str(k_ad), 0) + dv
        ep_hist_ret_min = round(min(ep_ret_rates), 6) if ep_ret_rates else None
        if ep_hist_ret_min is not None:
            stream_hist_retention_rates.append(ep_hist_ret_min)
        zc_gate_obj = dt0.get("zero_call_gate") if isinstance(dt0.get("zero_call_gate"), dict) else {}
        zc_gate_reason = str(zc_gate_obj.get("reason") or ("passed" if gate_passed else "gate_failed"))
        pol_sel = str(dt0.get("policy_selected_action") or dt0.get("selected_meta_action") or "")
        auth_act = str(dt0.get("authorized_action") or "")
        exec_act = str(dt0.get("executed_action") or rep.chosen_action)
        override_reason = str(dt0.get("override_reason") or "")
        cand_sums = list(getattr(rep, "candidate_summaries", ()) or ())
        rej_reasons = [str(c.get("rejection_reason") or c.get("reason")) for c in cand_sums if isinstance(c, dict) and not c.get("gate_passed") and (c.get("rejection_reason") or c.get("reason"))]
        init_rmse_v = float(getattr(rep, "initial_rmse", float("inf")))
        ep_diag_trace = {
            "incumbent_node_ids": incumbent_nids,
            "incumbent_rmse": round(init_rmse_v, 6) if math.isfinite(init_rmse_v) else None,
            "zero_call_gate_passed": bool(gate_passed),
            "zero_call_gate_reason": zc_gate_reason,
            "policy_selected_action": pol_sel,
            "authorized_action": auth_act,
            "executed_action": exec_act,
            "override_reason": override_reason,
            "candidates_evaluated": int(len(cand_sums) or fits_ep),
            "candidates_passed": int(sum(1 for c in cand_sums if isinstance(c, dict) and c.get("gate_passed"))),
            "rejected_reasons_top": rej_reasons[:5],
            "llm_called": bool(calls_ep > 0),
            "paid_call_reason": "none" if calls_ep == 0 else (zc_gate_reason if zc_gate_reason != "passed" else (override_reason or auth_act or "policy_explore")),
            "deferred_adoption_delta": adopt_delta,
            "committed_historical_adoptions": ep_committed_new,
            "committed_stale_concept_upgrades": ep_committed_upgrades,
        }
        episode_timeline.append({
            "episode_index": int(ep.episode_index),
            "generation_index": int(ep.generation_index),
            "domain": last_obs.domain,
            "observation_time_step": pred_step,
            "revision_time_step": pred_step + 1,
            "prediction_time_step": pred_step + 2,
            "scoring_time_step": pred_step + 3,
            "state_version": int(state.theory_version),
            "producing_state_version": int(state.theory_version),
            "producing_state_digest": scored["producing_state_digest"],
            **u4ext.episode_prediction_digests(probes),
            "step_valid": step_valid,
            "episode_utility": u4ext.probe_utility(ev_probes_s),
            "episode_rmse_physical": round(float(np.mean(ev_rmses)), 6) if ev_rmses else None,
            "retention_utility": u4ext.probe_utility(ret_probes_s),
            "historical_retention_rate": ep_hist_ret_min,
            "zero_call_gate_passed": gate_passed,
            "zero_call_closed": bool(calls_ep == 0 and step_valid and gate_passed),
            "zero_call_heldout_success": zc_heldout_ok,
            "executed_action": exec_act,
            "episode_diagnostic_trace": ep_diag_trace,
            "llm_calls_in_episode": calls_ep,
            "active_queries_in_episode": 0,
            "fits_in_episode": fits_ep,
            "verifications_in_episode": verif_ep,
            "v_blanket_over_v_full": v_ratio,
        })

    if status == "completed" and flags["policy_learning"] and public_trajectory:
        policy = update_policy_from_generation_trajectories(policy, [{"trajectory_id": stream_key, "split": "public", "steps": list(public_trajectory)}], delayed_reuse_weight=0.5)

    raw_receipts = [{**(r.to_dict() if isinstance(r, ProposerCallReceipt) else dict(r)), "lineage_id": spec.lineage_id, "arm_label": arm} for r in (proposer.call_receipts if proposer is not None else ())]
    unk_cnt = sum(1 for r in raw_receipts if (not bool(r.get("usage_known", True))) or int(r.get("usage_unknown_attempt_count", 0) or 0) > 0)
    if unk_cnt > 0:
        status = "paused_unknown_usage"
    if any(u4r._isolation_failed(r, transport) for r in raw_receipts):
        status = "paused_isolation_failure"

    term_eval: dict[str, Any] = {"utility": None, "mean_rmse_physical": None, "pooled_rmse_physical": None, "pooled_r2": None, "per_probe": {}, "probes": [], "engine_error_count": 0, "scientific_abstention_count": 0}
    nested_curve: dict[str, Any] = {}
    retro_summary: dict[str, Any] = {}
    if status == "completed":
        pre_dig = state.full_checkpoint_digest(policy)
        clone_t = u4r._light_structural_clone(state)
        term_eval = _score_probes_with_physical_metrics(spec.terminal_probes, lambda p: u4r._predict_theory(clone_t, p), real_spec.domain_physical_scales, clone_t.theory_version, clone_t.theory_sha256())
        if state.full_checkpoint_digest(policy) != pre_dig:
            raise u4r.U4ProtocolError("Terminal probe evaluation mutated Hegel state digest!")
        if real_spec.retrospective_probe_ids:
            r_prs = [term_eval["per_probe"][pid] for pid in real_spec.retrospective_probe_ids if pid in term_eval["per_probe"]]
            r_rmses = [float(p["rmse_physical"]) for p in r_prs if p["rmse_physical"] is not None]
            retro_summary = {
                "n_probes": len(r_prs),
                "utility": u4ext.probe_utility(r_prs),
                "mean_rmse_physical": round(float(np.mean(r_rmses)), 6) if r_rmses else None,
                **_summarize_uncapped_probe_metrics(r_prs),
            }
        # Neutral nested calibration (read-only digest verified!)
        def _cal_score(task: RealNestedCalibrationTask, k_n: int) -> dict[str, Any]:
            trial = _neutral_calibrate_hegel_slice(state, task.calibration_by_n[k_n], allow_concepts=flags["structure_growth"], fit_fn=fit_symbolic_regularized)
            return _score_probes_with_physical_metrics(task.probes, lambda p: u4r._predict_theory(trial, p), {task.domain: {"unit": task.physical_unit, "y_scale": task.y_scale, "y_offset": task.y_offset}}, trial.theory_version, trial.theory_sha256())
        nested_curve = _evaluate_real_nested_tasks(real_spec.real_nested_tasks, _cal_score)
        if state.full_checkpoint_digest(policy) != pre_dig:
            raise u4r.U4ProtocolError("Nested calibration mutated terminal Hegel state digest!")

    total_errors += int(term_eval["engine_error_count"]) + int(nested_curve.get("engine_error_count", 0))
    total_abstentions += int(term_eval["scientific_abstention_count"]) + int(nested_curve.get("scientific_abstention_count", 0))
    if total_errors and status == "completed":
        status = "engine_contract_error"

    ep_utils = [float(e["episode_utility"]) for e in episode_timeline if e["episode_utility"] is not None]
    ep_rmses = [float(e["episode_rmse_physical"]) for e in episode_timeline if e["episode_rmse_physical"] is not None]
    ret_utils = [float(e["retention_utility"]) for e in episode_timeline if e["retention_utility"] is not None]
    forgetting_drop = 0.0
    for seq_u in domain_hist_utils.values():
        peak = -1.0
        for _, uv in seq_u:
            forgetting_drop = max(forgetting_drop, peak - uv)
            peak = max(peak, uv)
    zc_rate = round(sum(1 for e in episode_timeline if e["zero_call_closed"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    zc_heldout_rate = round(sum(1 for e in episode_timeline if e["zero_call_heldout_success"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    online_uncapped = _summarize_uncapped_probe_metrics(all_online_ev_probes)
    tok_est = estimate_serialized_prefix_tokens(observed)
    result: dict[str, Any] = {
        "lineage_id": spec.lineage_id,
        "suite": real_spec.suite,
        "variant": int(real_spec.variant),
        "physical_unit": real_spec.physical_unit,
        "arm": arm,
        "is_online": True,
        "status": status,
        "assigned_account": account_name,
        "protocol_metadata": dict(proto_dict),
        "structural_revision_count": structural_revisions,
        "online_utility_mean_exact": u4ext.exact_mean(ep_utils) if status == "completed" else None,
        "online_utility_mean": round(float(np.mean(ep_utils)), 6) if (status == "completed" and ep_utils) else None,
        "online_rmse_physical_mean": round(float(np.mean(ep_rmses)), 6) if (status == "completed" and ep_rmses) else None,
        "online_uncapped_metrics": online_uncapped if status == "completed" else {},
        "terminal_utility": term_eval["utility"] if status == "completed" else None,
        "terminal_rmse_physical": term_eval["mean_rmse_physical"] if status == "completed" else None,
        "terminal_pooled_rmse_physical": term_eval["pooled_rmse_physical"] if status == "completed" else None,
        "terminal_pooled_r2": term_eval["pooled_r2"] if status == "completed" else None,
        "terminal_uncapped_metrics": term_eval.get("uncapped_metrics", {}) if status == "completed" else {},
        "retrospective_regime_metrics": retro_summary,
        "historical_retention_mean": round(float(np.mean(ret_utils)), 6) if ret_utils else None,
        "min_historical_retention_rate": round(min(stream_hist_retention_rates), 6) if stream_hist_retention_rates else None,
        "forgetting_max_drop": round(float(forgetting_drop), 6),
        "nested_calibration_curve": nested_curve,
        "episode_timeline": episode_timeline,
        "terminal_probe_records": term_eval["probes"],
        "successful_zero_call_closure_rate": zc_rate,
        "zero_call_heldout_success_rate": zc_heldout_rate,
        "deferred_adoption_stats": dict(cum_adopt_stats),
        "committed_adoption_summary": {
            "new_adoption_count": len(committed_new_adoptions_all),
            "new_multi_arity_adoption_count": sum(1 for w in committed_new_adoptions_all if int(w["max_added_arity"]) >= 2),
            "stale_concept_upgrade_count": len(committed_stale_upgrades_all),
            "stale_multi_arity_upgrade_count": sum(1 for w in committed_stale_upgrades_all if int(w["max_added_arity"]) >= 2),
            "new_adoptions": committed_new_adoptions_all,
            "stale_concept_upgrades": committed_stale_upgrades_all,
        },
        "call_ledger": u4r._format_ledger(raw_receipts),
        "non_llm_work": {
            "fits": sum(e["fits_in_episode"] for e in episode_timeline),
            "verifications": sum(e["verifications_in_episode"] for e in episode_timeline),
            "cpu_ms": round((time.process_time() - t0_cpu) * 1000.0, 3),
            "actual_prompt_tokens_sent": sum(r["prompt_tokens"] for r in raw_receipts),
            "serialized_prefix_tokens": int(tok_est["approx_bpe_tokens"]),
            "v_blanket_over_v_full": round(float(np.mean(blanket_ratios)), 6) if blanket_ratios else None,
            "active_query_attempts": 0,
            "successful_zero_call_closure_rate": zc_rate,
            "zero_call_heldout_success_rate": zc_heldout_rate,
            "budget_exhaustion": getattr(proposer, "budget_exhaustion", None),
        },
        "final_state_digest": u4r._deterministic_hegel_state_digest(state, policy),
        "state_snapshot": u4r._build_state_snapshot(state, policy),
        "raw_call_receipts": raw_receipts,
        "engine_error_count": int(total_errors),
        "scientific_abstention_count": int(total_abstentions),
        "blanket_audit_failures": int(blanket_failures),
        "unknown_usage_count": int(unk_cnt) + int(bool(proposer and proposer.orphan_intent)),
    }
    if stream_ckpt is not None and status == "completed":
        write_json_checkpoint(stream_ckpt, {"protocol_digest": proto_dig, "status": status, "result": result}, base=stream_ckpt, allow_nan=False)
    return result


def run_real_external_stream(
    real_spec: RealScienceLineageSpec,
    arm: str,
    *,
    out_dir: Path | None = None,
    transport: str = "mock",
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    timeout_seconds: float = u4r.DEFAULT_TIMEOUT_SECONDS,
    max_calls_per_lineage: int = DEFAULT_REAL_MAX_CALLS,
    max_retries: int = 1,
    use_bwrap_isolation: bool = True,
    account_name: str | None = None,
    run_nonce: str = "real_rbench_v1",
    wire_format_version: str = DEFAULT_WIRE_FORMAT_VERSION,
) -> dict[str, Any]:
    assert_real_science_zero_leakage(real_spec)
    if arm not in u4ext.U4_ONLINE_EXTERNAL_ARMS:
        raise ValueError(f"Unsupported real external online arm {arm!r}")
    spec = real_spec.u4_spec
    stream_key = f"{spec.lineage_id}__{arm}"
    src_digest = real_science_source_code_digest()
    prefix_digest = spec.public_prefix_digest()
    scoring_digest = real_spec_scoring_digest(real_spec)
    proto_dict = {
        "suite": real_spec.suite,
        "variant": real_spec.variant,
        "arm": arm,
        "transport": transport,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_calls_per_lineage": int(max_calls_per_lineage),
        "max_retries": int(max_retries),
        "timeout_seconds": float(timeout_seconds),
        "use_bwrap_isolation": bool(use_bwrap_isolation),
        "max_active_queries_per_lineage": 0,
        "allowed_bounds_mode": ALLOWED_BOUNDS_PARITY_MODE,
        "wire_format_version": str(wire_format_version),
        "source_code_digest": src_digest,
        "world_prefix_digest": prefix_digest,
        "real_scoring_digest": scoring_digest,
        "run_nonce": run_nonce,
    }
    account_name = u4r._stream_account(account_name, transport, use_bwrap_isolation, proto_dict)
    proto_dig = _json_sha256([proto_dict, scoring_digest])
    stream_ckpt = (Path(out_dir) / "checkpoints" / "streams" / f"{stream_key}.json") if out_dir is not None else None
    temp_out = Path(tempfile.mkdtemp(prefix="hegel_real_ext_")) if out_dir is None else None
    work_dir = Path(out_dir) if out_dir is not None else temp_out
    assert work_dir is not None
    journal = u4ext.U4CallJournal(work_dir, stream_key)
    if paused := u4r._disk_pause(work_dir, spec, arm, account_name, transport, int(max_calls_per_lineage), int(max_retries)):
        if temp_out is not None:
            shutil.rmtree(temp_out, ignore_errors=True)
        return _annotate_real_pause(paused, real_spec)
    if stream_ckpt is not None and stream_ckpt.exists():
        uncom = journal.inspect_uncommitted_state()
        if not (uncom["unresolved_intents"] or uncom["orphaned_raw_attempts"]):
            cached = read_json_checkpoint(stream_ckpt)
            if isinstance(cached, dict) and cached.get("protocol_digest") == proto_dig and cached.get("status") == "completed":
                return dict(cached["result"])

    run_id = hashlib.sha256(f"{run_nonce}:{stream_key}:{transport}".encode("utf-8")).hexdigest()[:16]
    client = u4ext.IsolatedU4ExternalGPTClient(
        arm=arm,
        model=model,
        reasoning_effort=reasoning_effort,
        mode=transport,
        run_id=run_id,
        journal=journal,
        forbidden_strings=_real_forbidden_strings(real_spec),
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        mock_response_fn=(_make_generic_real_mock_external_fn() if transport == "mock" else None),
        use_bwrap_isolation=use_bwrap_isolation,
        wire_format_version=wire_format_version,
    ) if transport in {"mock", "live"} else None

    state, prefix_by_dom = u4ext.U4MemoryArchiveState(), {}
    episode_timeline, best_regime_u = [], {}
    all_online_ev_probes: list[dict[str, Any]] = []
    max_forgetting_drop, total_eng_errors, total_abstentions, status = 0.0, 0, 0, "completed"
    saved = {r.evidence_id: r for r in client.call_receipts} if client else {}
    calls_used = len(client.call_receipts) if client else 0
    t_start = time.process_time()

    def _propose_and_apply(tag: str, step: int, focus_d: str | None, full_r: bool, upto_ep: int) -> None:
        nonlocal state, calls_used
        prev = saved.get(tag)
        if client and not prev:
            left = u4r._attempts_left(client.call_receipts, int(max_calls_per_lineage), int(max_retries))
            if calls_used >= int(max_calls_per_lineage) or left <= 0:
                return
            client.max_retries = min(int(max_retries), left - 1)
        before = prev.call_seq - 1 if prev else calls_used
        pub_ctx = u4ext._build_u4_public_context(arm=arm, lineage_id=spec.lineage_id, prefix_by_dom=prefix_by_dom, state=state, step_index=step, focus_domain=focus_d, remaining_calls=max(0, int(max_calls_per_lineage) - before), full_prefix_resynthesis=full_r, refine_round=0)
        if client is None:
            return
        parsed = client.invoke_u4_call(call_tag=tag, step_index=step, domain_tag=focus_d or "all_domains", public_context=pub_ctx, replay_receipt=prev, extra_forbidden_strings=_real_forbidden_strings(real_spec, upto_episode=upto_ep))
        calls_used = len(client.call_receipts)
        if any(u4r._isolation_failed(r.to_dict(), transport) for r in client.call_receipts):
            raise InfraExecutionPausedError("isolation_failure", client.call_receipts[-1], None)
        state = _apply_real_external_proposal(state, parsed, prefix_by_dom, reset_prior_state=full_r)

    try:
        with u4r._account_env_context(account_name):
            if client and any((not r.usage_known) or r.usage_unknown_attempt_count for r in client.call_receipts):
                raise InfraExecutionPausedError("unknown_usage_unbounded", client.call_receipts[-1], None)
            for ep in spec.episodes:
                fits_b, ver_b = state.fit_count, state.verify_count
                obs_step, f_obs = int(ep.observations[-1].step_index), ep.observations[-1]
                pre_inc = state.domain_models.get(f_obs.domain)
                pre_inc_exists = pre_inc is not None
                pre_inc_fid = (pre_inc or {}).get("family_id")
                for o in ep.observations:
                    prefix_by_dom.setdefault(o.domain, []).append(o)
                # Strict `P1-03` information parity: `allowed_bounds=None` uses only public prefix-derived bounds.
                ok_z, st_z, z_reason = u4ext._try_zero_call_archive_reuse(state, f_obs, prefix_by_dom, allowed_bounds=None)
                if ok_z:
                    state = st_z
                else:
                    full_r = arm == "Online_PrefixFullHistory"
                    _propose_and_apply(f"{f_obs.evidence_id}", obs_step, None if full_r else f_obs.domain, full_r, ep.episode_index)
                calls_ep = sum(r.evidence_id == f_obs.evidence_id for r in client.call_receipts) if client else 0
                step_valid = u4ext._domain_batches_pass(state, f_obs.domain, ep.observations, margin=1.0)[0]
                state.version += 1
                dig = state.state_digest()
                scored = _score_probes_with_physical_metrics((*ep.eval_probes, *ep.retention_probes), lambda p: state.predict_domain_detailed(p.domain, p.feature_names, p.x_rows), real_spec.domain_physical_scales, state.version, dig)
                all_ep_pr = scored["probes"]
                total_eng_errors += scored["engine_error_count"]
                total_abstentions += scored["scientific_abstention_count"]
                for pr_it in all_ep_pr:
                    rk, uc = (str(pr_it["domain"]), str(pr_it["probe_kind"])), float(pr_it["utility"])
                    if rk in best_regime_u:
                        max_forgetting_drop = max(max_forgetting_drop, best_regime_u[rk] - uc)
                    best_regime_u[rk] = max(best_regime_u.get(rk, 0.0), uc)
                ev_ps = all_ep_pr[: len(ep.eval_probes)]
                ret_ps = all_ep_pr[len(ep.eval_probes) :]
                all_online_ev_probes.extend(ev_ps)
                ev_rmses = [float(p["rmse_physical"]) for p in ev_ps if p["rmse_physical"] is not None]
                zc_heldout_ok = bool(calls_ep == 0 and step_valid and _eval_probes_pass_tolerance(ev_ps))
                post_fid = (state.domain_models.get(f_obs.domain) or {}).get("family_id")
                ep_diag_trace = {
                    "incumbent_exists": bool(pre_inc_exists),
                    "incumbent_family_id": pre_inc_fid,
                    "zero_call_gate_passed": bool(ok_z),
                    "zero_call_gate_reason": str(z_reason),
                    "llm_called": bool(calls_ep > 0),
                    "paid_call_reason": "none" if calls_ep == 0 else str(z_reason),
                    "post_step_family_id": post_fid,
                }
                episode_timeline.append({
                    "episode_index": int(ep.episode_index),
                    "generation_index": int(ep.generation_index),
                    "domain": f_obs.domain,
                    "observation_time_step": obs_step * 4,
                    "revision_time_step": obs_step * 4 + 1,
                    "prediction_time_step": obs_step * 4 + 2,
                    "scoring_time_step": obs_step * 4 + 3,
                    **u4ext.episode_prediction_digests(all_ep_pr),
                    "producing_state_version": int(state.version),
                    "state_version": int(state.version),
                    "producing_state_digest": dig,
                    "state_digest": dig,
                    "episode_utility": u4ext.probe_utility(ev_ps),
                    "episode_rmse_physical": round(float(np.mean(ev_rmses)), 6) if ev_rmses else None,
                    "retention_utility": u4ext.probe_utility(ret_ps),
                    "step_valid": step_valid,
                    "zero_call_gate_passed": bool(ok_z),
                    "zero_call_closed": bool(calls_ep == 0 and step_valid and ok_z),
                    "zero_call_heldout_success": zc_heldout_ok,
                    "episode_diagnostic_trace": ep_diag_trace,
                    "llm_calls_in_episode": int(calls_ep),
                    "active_queries_in_episode": 0,
                    "fits_in_episode": int(state.fit_count - fits_b),
                    "verifications_in_episode": int(state.verify_count - ver_b),
                })
    except InfraExecutionPausedError:
        status = "paused_cli_failure"
    finally:
        raw_receipts = [{**item["receipt"], "lineage_id": spec.lineage_id, "arm_label": arm} for item in journal.load_calls()]
        if temp_out is not None:
            shutil.rmtree(temp_out, ignore_errors=True)

    unk_cnt = sum(int(c.get("usage_unknown_attempt_count", 0) or 0) + (1 if (not bool(c.get("usage_known", True))) and int(c.get("usage_unknown_attempt_count", 0) or 0) == 0 else 0) for c in raw_receipts)
    if out_dir is not None:
        uncom = journal.inspect_uncommitted_state()
        if uncom["unresolved_intents"] or uncom["orphaned_raw_attempts"]:
            unk_cnt = max(unk_cnt, 1)
    if any(u4r._isolation_failed(r, transport) for r in raw_receipts):
        status = "paused_isolation_failure"
    elif unk_cnt > 0:
        status = "paused_unknown_usage"

    term_eval: dict[str, Any] = {"utility": None, "mean_rmse_physical": None, "pooled_rmse_physical": None, "pooled_r2": None, "per_probe": {}, "probes": [], "engine_error_count": 0, "scientific_abstention_count": 0}
    nested_curve: dict[str, Any] = {}
    retro_summary: dict[str, Any] = {}
    if status == "completed":
        pre_dig = state.state_digest()
        term_eval = _score_probes_with_physical_metrics(spec.terminal_probes, lambda p: state.predict_domain_detailed(p.domain, p.feature_names, p.x_rows), real_spec.domain_physical_scales, state.version, pre_dig)
        if state.state_digest() != pre_dig:
            raise AssertionError("Terminal probe evaluation mutated U4MemoryArchiveState!")
        if real_spec.retrospective_probe_ids:
            r_prs = [term_eval["per_probe"][pid] for pid in real_spec.retrospective_probe_ids if pid in term_eval["per_probe"]]
            r_rmses = [float(p["rmse_physical"]) for p in r_prs if p["rmse_physical"] is not None]
            retro_summary = {
                "n_probes": len(r_prs),
                "utility": u4ext.probe_utility(r_prs),
                "mean_rmse_physical": round(float(np.mean(r_rmses)), 6) if r_rmses else None,
                **_summarize_uncapped_probe_metrics(r_prs),
            }
        def _ext_cal(task: RealNestedCalibrationTask, k_n: int) -> dict[str, Any]:
            trial = _neutral_calibrate_external_slice(state, task.calibration_by_n[k_n])
            return _score_probes_with_physical_metrics(task.probes, lambda p: trial.predict_domain_detailed(p.domain, p.feature_names, p.x_rows), {task.domain: {"unit": task.physical_unit, "y_scale": task.y_scale, "y_offset": task.y_offset}}, trial.version, trial.state_digest())
        nested_curve = _evaluate_real_nested_tasks(real_spec.real_nested_tasks, _ext_cal)
        if state.state_digest() != pre_dig:
            raise AssertionError("Nested calibration mutated U4MemoryArchiveState!")

    total_eng_errors += int(term_eval["engine_error_count"]) + int(nested_curve.get("engine_error_count", 0))
    total_abstentions += int(term_eval["scientific_abstention_count"]) + int(nested_curve.get("scientific_abstention_count", 0))
    if total_eng_errors and status == "completed":
        status = "engine_contract_error"

    ep_utils = [float(e["episode_utility"]) for e in episode_timeline if e["episode_utility"] is not None]
    ep_rmses = [float(e["episode_rmse_physical"]) for e in episode_timeline if e["episode_rmse_physical"] is not None]
    ret_utils = [float(e["retention_utility"]) for e in episode_timeline if e["retention_utility"] is not None]
    zc_rate = round(sum(1 for e in episode_timeline if e["zero_call_closed"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    zc_heldout_rate = round(sum(1 for e in episode_timeline if e["zero_call_heldout_success"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    online_uncapped = _summarize_uncapped_probe_metrics(all_online_ev_probes)
    tok_est = estimate_serialized_prefix_tokens(o for bs in prefix_by_dom.values() for o in bs)
    result: dict[str, Any] = {
        "lineage_id": spec.lineage_id,
        "suite": real_spec.suite,
        "variant": int(real_spec.variant),
        "physical_unit": real_spec.physical_unit,
        "arm": arm,
        "is_online": True,
        "status": status,
        "assigned_account": account_name,
        "protocol_metadata": dict(proto_dict),
        "online_utility_mean_exact": u4ext.exact_mean(ep_utils) if status == "completed" else None,
        "online_utility_mean": round(float(np.mean(ep_utils)), 6) if (status == "completed" and ep_utils) else None,
        "online_rmse_physical_mean": round(float(np.mean(ep_rmses)), 6) if (status == "completed" and ep_rmses) else None,
        "online_uncapped_metrics": online_uncapped if status == "completed" else {},
        "terminal_utility": term_eval["utility"] if status == "completed" else None,
        "terminal_rmse_physical": term_eval["mean_rmse_physical"] if status == "completed" else None,
        "terminal_pooled_rmse_physical": term_eval["pooled_rmse_physical"] if status == "completed" else None,
        "terminal_pooled_r2": term_eval["pooled_r2"] if status == "completed" else None,
        "terminal_uncapped_metrics": term_eval.get("uncapped_metrics", {}) if status == "completed" else {},
        "retrospective_regime_metrics": retro_summary,
        "historical_retention_mean": round(float(np.mean(ret_utils)), 6) if ret_utils else None,
        "forgetting_max_drop": round(float(max_forgetting_drop), 6),
        "nested_calibration_curve": nested_curve,
        "episode_timeline": episode_timeline,
        "terminal_probe_records": term_eval["probes"],
        "successful_zero_call_closure_rate": zc_rate,
        "zero_call_heldout_success_rate": zc_heldout_rate,
        "call_ledger": u4r._format_ledger(raw_receipts),
        "non_llm_work": {
            "fits": int(state.fit_count),
            "verifications": int(state.verify_count),
            "cpu_ms": round((time.process_time() - t_start) * 1000.0, 3),
            "actual_prompt_tokens_sent": sum(r["prompt_tokens"] for r in raw_receipts),
            "serialized_prefix_tokens": int(tok_est["approx_bpe_tokens"]),
            "active_query_attempts": 0,
            "successful_zero_call_closure_rate": zc_rate,
            "zero_call_heldout_success_rate": zc_heldout_rate,
        },
        "final_state_digest": state.state_digest(),
        "state_snapshot": state.to_dict(),
        "raw_call_receipts": raw_receipts,
        "engine_error_count": int(total_eng_errors),
        "scientific_abstention_count": int(total_abstentions),
        "blanket_audit_failures": 0,
        "unknown_usage_count": int(unk_cnt),
    }
    if stream_ckpt is not None and status == "completed":
        write_json_checkpoint(stream_ckpt, {"protocol_digest": proto_dig, "status": status, "result": result}, base=stream_ckpt, allow_nan=False)
    return result


def _real_worker(job: tuple[Any, ...]) -> dict[str, Any]:
    real_spec, arm, cfg, account = job
    common = dict(
        out_dir=Path(cfg["out_dir"]),
        transport=str(cfg["transport"]),
        model=str(cfg["model"]),
        reasoning_effort=str(cfg["reasoning_effort"]),
        timeout_seconds=float(cfg["timeout_seconds"]),
        max_calls_per_lineage=int(cfg["max_calls_per_lineage"]),
        max_retries=int(cfg["max_retries"]),
        use_bwrap_isolation=bool(cfg["use_bwrap_isolation"]),
        account_name=account,
        run_nonce=str(cfg["run_nonce"]),
    )
    if arm in u4r.U4_HEGEL_ARMS:
        return run_real_hegel_stream(
            real_spec,
            arm,
            **common,
            context_policy_version=str(cfg.get("context_policy_version", DEFAULT_CONTEXT_POLICY_VERSION)),
            proposal_context_token_budget=int(cfg.get("proposal_context_token_budget", DEFAULT_CONTEXT_TOKEN_BUDGET)),
            deferred_adoption_policy_version=str(cfg.get("deferred_adoption_policy_version", DEFAULT_ADOPTION_POLICY_VERSION)),
            max_deferred_adoption_targets_per_event=int(cfg.get("max_deferred_adoption_targets_per_event", DEFAULT_MAX_ADOPTION_TARGETS)),
        )
    return run_real_external_stream(
        real_spec,
        arm,
        **common,
        wire_format_version=str(cfg.get("wire_format_version", DEFAULT_WIRE_FORMAT_VERSION)),
    )


def aggregate_real_benchmark_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any],
    expected_streams: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    all_raw = [c for r in rows for c in (r.get("raw_call_receipts") or ())]
    per_arm_ledgers: dict[str, Any] = {}
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    arm_summaries: dict[str, Any] = {}
    for arm, items in sorted(by_arm.items()):
        led = u4r._format_ledger([c for it in items for c in (it.get("raw_call_receipts") or ())])
        per_arm_ledgers[arm] = led
        done = [it for it in items if it.get("status") == "completed"]
        mean_k = lambda key: round(float(np.mean(vs)), 6) if (vs := [float(it[key]) for it in done if it.get(key) is not None]) else None
        per_suite: dict[str, Any] = {}
        for suite_name in sorted({str(it.get("suite") or "unknown") for it in items}):
            sub = [it for it in done if str(it.get("suite") or "unknown") == suite_name]
            sub_led = u4r._format_ledger([c for it in sub for c in (it.get("raw_call_receipts") or ())])
            sub_mean = lambda key: round(float(np.mean(vs)), 6) if (vs := [float(it[key]) for it in sub if it.get(key) is not None]) else None
            retro_u = [float(it["retrospective_regime_metrics"]["utility"]) for it in sub if (it.get("retrospective_regime_metrics") or {}).get("utility") is not None]
            retro_r = [float(it["retrospective_regime_metrics"]["mean_rmse_physical"]) for it in sub if (it.get("retrospective_regime_metrics") or {}).get("mean_rmse_physical") is not None]
            sub_term_probes = [
                {**p, "lineage_id": str(it.get("lineage_id") or "")}
                for it in sub
                for p in (it.get("terminal_probe_records") or ())
            ]
            sub_uncapped = _summarize_uncapped_probe_metrics(sub_term_probes)
            per_suite[suite_name] = {
                "n_streams": len(sub),
                "physical_unit": str(sub[0].get("physical_unit", "")) if sub else "",
                "online_utility_mean": sub_mean("online_utility_mean"),
                "online_rmse_physical_mean": sub_mean("online_rmse_physical_mean"),
                "terminal_utility": sub_mean("terminal_utility"),
                "terminal_rmse_physical": sub_mean("terminal_rmse_physical"),
                "terminal_pooled_rmse_physical": sub_mean("terminal_pooled_rmse_physical"),
                "terminal_pooled_r2": sub_mean("terminal_pooled_r2"),
                "terminal_uncapped_metrics": sub_uncapped,
                "retrospective_utility": round(float(np.mean(retro_u)), 6) if retro_u else None,
                "retrospective_rmse_physical": round(float(np.mean(retro_r)), 6) if retro_r else None,
                "historical_retention_mean": sub_mean("historical_retention_mean"),
                "forgetting_max_drop": sub_mean("forgetting_max_drop"),
                "zero_call_closure_rate": sub_mean("successful_zero_call_closure_rate"),
                "zero_call_heldout_success_rate": sub_mean("zero_call_heldout_success_rate"),
                "total_llm_calls": int(sub_led["call_count"]),
                "mean_llm_calls": round(float(sub_led["call_count"]) / max(len(sub), 1), 3),
                "total_scope1_v2_cost": float(sub_led["scope1_v2_known"]),
                "mean_scope1_v2_cost": round(float(sub_led["scope1_v2_known"]) / max(len(sub), 1), 2),
            }
        arm_term_probes = [
            {**p, "lineage_id": str(it.get("lineage_id") or "")}
            for it in done
            for p in (it.get("terminal_probe_records") or ())
        ]
        arm_summaries[arm] = {
            "n_streams": len(items),
            "completed_streams": len(done),
            "online_utility_mean": mean_k("online_utility_mean"),
            "terminal_utility": mean_k("terminal_utility"),
            "terminal_pooled_r2": mean_k("terminal_pooled_r2"),
            "terminal_uncapped_metrics": _summarize_uncapped_probe_metrics(arm_term_probes),
            "historical_retention_mean": mean_k("historical_retention_mean"),
            "forgetting_max_drop": mean_k("forgetting_max_drop"),
            "zero_call_closure_rate": mean_k("successful_zero_call_closure_rate"),
            "zero_call_heldout_success_rate": mean_k("zero_call_heldout_success_rate"),
            "total_llm_calls": int(led["call_count"]),
            "mean_llm_calls": round(float(led["call_count"]) / max(len(done), 1), 3),
            "total_scope1_v2_cost": float(led["scope1_v2_known"]),
            "mean_scope1_v2_cost": round(float(led["scope1_v2_known"]) / max(len(done), 1), 2),
            "engine_error_count": sum(int(it.get("engine_error_count", 0)) for it in items),
            "unknown_usage_count": sum(int(it.get("unknown_usage_count", 0)) for it in items),
            "blanket_audit_failures": sum(int(it.get("blanket_audit_failures", 0)) for it in items),
            "per_suite": per_suite,
        }

    # Exact hierarchical ledger conservation check + unknown-usage + disk-ledger cross-check (`P1-06`/`P1-07`)!
    grand_ledger = u4r._format_ledger(all_raw)
    cons_ok = True
    cons_err = ""
    total_unknown_usage = sum(int(r.get("unknown_usage_count", 0) or 0) for r in rows)
    try:
        cost_policy.assert_hierarchical_ledger_conservation(
            reference_arm_ledger=grand_ledger,
            named_partition_ledgers={"by_arm": list(per_arm_ledgers.values())},
            context_label="external_real_science",
        )
    except Exception as exc:  # noqa: BLE001
        cons_ok, cons_err = False, str(exc)
    if cons_ok and (total_unknown_usage > 0 or int(grand_ledger.get("usage_unknown_attempt_count", 0) or 0) > 0):
        cons_ok, cons_err = False, "unknown_usage_present"
    if cons_ok and out_dir is not None:
        calls_root = out_dir / "checkpoints" / "calls"
        disk_calls = (
            [
                dict(item.get("receipt", item), stream_key=p.parent.name)
                for p in sorted(calls_root.glob("*/c*.json"))
                for item in [read_json_checkpoint(p)]
            ]
            if calls_root.exists()
            else []
        )
        disk_identities = {
            (str(r["stream_key"]), str(r["call_uuid"]), u4r._usage_vector(r))
            for r in disk_calls
        }
        row_identities = {
            (f"{r['lineage_id']}__{r['arm_label']}", str(r["call_uuid"]), u4r._usage_vector(r))
            for r in all_raw
        }
        if (
            len({r["call_uuid"] for r in disk_calls}) != len(disk_calls)
            or len(disk_calls) != len(all_raw)
            or disk_identities != row_identities
            or u4r._format_ledger(disk_calls) != grand_ledger
        ):
            cons_ok, cons_err = False, "disk_receipts_mismatch"

    completed_count = sum(1 for r in rows if r.get("status") == "completed")
    batch_complete = bool(
        len(rows) > 0
        and (expected_streams is None or len(rows) == int(expected_streams))
        and completed_count == len(rows)
        and total_unknown_usage == 0
        and cons_ok
    )

    # Paired contrasts vs 11_U4_FullHegel across all completed lineages
    paired_contrasts: dict[str, Any] = {}
    if "11_U4_FullHegel" in by_arm:
        h_map = {str(r["lineage_id"]): r for r in by_arm["11_U4_FullHegel"] if r.get("status") == "completed"}
        for base_arm in sorted(by_arm):
            if base_arm == "11_U4_FullHegel":
                continue
            b_map = {str(r["lineage_id"]): r for r in by_arm[base_arm] if r.get("status") == "completed"}
            common = sorted(set(h_map) & set(b_map))
            if not common:
                continue
            key = f"11_U4_FullHegel_minus_{base_arm}"
            h_cost = sum(float(h_map[l]["call_ledger"]["scope1_v2_known"]) for l in common)
            b_cost = sum(float(b_map[l]["call_ledger"]["scope1_v2_known"]) for l in common)
            h_calls = sum(int(h_map[l]["call_ledger"]["call_count"]) for l in common)
            b_calls = sum(int(b_map[l]["call_ledger"]["call_count"]) for l in common)
            paired_contrasts[key] = {
                "n_lineages": len(common),
                "lineages": common,
                "online_utility": u4r.compute_u4_paired_contrast([h_map[l]["online_utility_mean"] for l in common], [b_map[l]["online_utility_mean"] for l in common], estimand=f"OnlineU({key})"),
                "terminal_utility": u4r.compute_u4_paired_contrast([h_map[l]["terminal_utility"] for l in common], [b_map[l]["terminal_utility"] for l in common], estimand=f"TermU({key})"),
                "zero_call_closure": u4r.compute_u4_paired_contrast([h_map[l]["successful_zero_call_closure_rate"] for l in common], [b_map[l]["successful_zero_call_closure_rate"] for l in common], estimand=f"ZC({key})"),
                "zero_call_heldout_success": u4r.compute_u4_paired_contrast([h_map[l].get("zero_call_heldout_success_rate", 0.0) for l in common], [b_map[l].get("zero_call_heldout_success_rate", 0.0) for l in common], estimand=f"ZCHeldout({key})"),
                "scope1_v2_cost_ratio": round(h_cost / b_cost, 6) if b_cost > 0 else None,
                "call_count_ratio": round(h_calls / b_calls, 6) if b_calls > 0 else None,
                "hegel_total_calls": h_calls,
                "baseline_total_calls": b_calls,
                "hegel_total_cost": round(h_cost, 1),
                "baseline_total_cost": round(b_cost, 1),
            }

    return {
        "schema_version": "external_real_science_benchmark_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "batch_status": "completed" if batch_complete else "paused_incomplete",
        "expected_streams": expected_streams if expected_streams is not None else len(rows),
        "observed_streams": len(rows),
        "completed_streams": completed_count,
        "meta": dict(meta),
        "grand_call_ledger": grand_ledger,
        "ledger_conservation": {"conserved": cons_ok, "error": cons_err},
        "arm_summaries": arm_summaries,
        "paired_contrasts": paired_contrasts,
        "streams": list(rows),
    }


def _seal_sha256_manifest(out_dir: Path) -> Path:
    lines: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    manifest_path = out_dir / "SHA256SUMS.txt"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run External Real Scientific Continual Benchmark (R1-R4).")
    ap.add_argument("--suites", default=",".join(REAL_SCIENCE_SUITES), help="Comma-separated suites from r1_yacht,r2_airfoil,r3_noaa_co2,r4_nist_lab")
    ap.add_argument("--variants", default="0,1", help="Comma-separated variant indices (e.g. 0,1)")
    ap.add_argument("--arms", default=",".join(REAL_BENCH_ARMS), help="Comma-separated arms")
    ap.add_argument("--transport", choices=("zero_token", "mock", "live"), default="mock")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--accounts", default="erzhu419-gmail,zl701465")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-workers-per-account", type=int, default=2)
    ap.add_argument("--max-calls-per-lineage", type=int, default=DEFAULT_REAL_MAX_CALLS)
    ap.add_argument("--timeout-seconds", type=float, default=u4r.DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-nonce", default="real_rbench_v1")
    ap.add_argument("--context-policy", default=DEFAULT_CONTEXT_POLICY_VERSION)
    ap.add_argument("--context-token-budget", type=int, default=DEFAULT_CONTEXT_TOKEN_BUDGET)
    ap.add_argument("--wire-format", default=DEFAULT_WIRE_FORMAT_VERSION)
    ap.add_argument("--adoption-policy", default=DEFAULT_ADOPTION_POLICY_VERSION)
    ap.add_argument("--max-adoption-targets", type=int, default=DEFAULT_MAX_ADOPTION_TARGETS)
    ap.add_argument("--no-bwrap", action="store_true")
    args = ap.parse_args(argv)

    suites = tuple(s.strip() for s in args.suites.split(",") if s.strip())
    variants = tuple(int(v.strip()) for v in args.variants.split(",") if v.strip())
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    accounts = u4r.parse_u4_codex_accounts(args.accounts) if args.transport == "live" else (None,)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_real_science_suite(suites=suites, variants=variants)
    cfg = {
        "out_dir": str(out_dir),
        "transport": args.transport,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "timeout_seconds": float(args.timeout_seconds),
        "max_calls_per_lineage": int(args.max_calls_per_lineage),
        "max_retries": 1,
        "use_bwrap_isolation": not bool(args.no_bwrap),
        "run_nonce": args.run_nonce,
        "context_policy_version": str(args.context_policy),
        "proposal_context_token_budget": int(args.context_token_budget),
        "wire_format_version": str(args.wire_format),
        "deferred_adoption_policy_version": str(args.adoption_policy),
        "max_deferred_adoption_targets_per_event": int(args.max_adoption_targets),
        "allowed_bounds_mode": ALLOWED_BOUNDS_PARITY_MODE,
        "source_code_digest": real_science_source_code_digest(),
    }
    dir_protocol = {
        **{k: v for k, v in cfg.items() if k != "out_dir"},
        "suites": list(suites),
        "variants": list(variants),
        "arms": list(arms),
        "world_prefix_digest": _json_sha256([sp.u4_spec.public_prefix_digest() for sp in specs]),
        "real_scoring_digest": _json_sha256([real_spec_scoring_digest(sp) for sp in specs]),
    }
    _enforce_directory_protocol(out_dir, dir_protocol)
    jobs = [(sp, arm, cfg) for sp in specs for arm in arms]
    if args.workers <= 1 or len(jobs) == 1:
        rows = [_real_worker((*j, accounts[0])) for j in jobs]
        peak, disp_meta = {accounts[0]: 1}, {"effective_cap": 1}
    else:
        rows, peak, disp_meta = u4_transport.dispatch_u4_jobs_bounded(
            jobs,
            worker_fn=_real_worker,
            workers=int(args.workers),
            accounts=accounts,
            max_workers_per_account=int(args.max_workers_per_account),
            transport_mode=args.transport,
        )
    completed_rows = [r for r in rows if r is not None]
    report = aggregate_real_benchmark_results(
        completed_rows,
        meta={**cfg, "suites": list(suites), "variants": list(variants), "arms": list(arms), "accounts": list(accounts), "peak_per_account": peak, "dispatch": disp_meta},
        expected_streams=len(jobs),
        out_dir=out_dir,
    )
    summary_path = out_dir / "real_science_benchmark_summary.json"
    write_json_checkpoint(summary_path, report, base=summary_path, allow_nan=False)
    is_complete = report["batch_status"] == "completed"
    if is_complete:
        _seal_sha256_manifest(out_dir)

    banner = "COMPLETE" if is_complete else "PAUSED / INCOMPLETE"
    print(f"\n=== EXTERNAL REAL-SCIENCE BENCHMARK {banner} ({args.transport}) ===")
    print(f"Summary: {summary_path}")
    print(f"Batch status: {report['batch_status']} ({report['completed_streams']}/{report['expected_streams']}) | Ledger conserved: {report['ledger_conservation']['conserved']} | Total calls: {report['grand_call_ledger']['call_count']} | Total Scope-1 v2: {report['grand_call_ledger']['scope1_v2_display']}")
    for arm, s in report["arm_summaries"].items():
        print(f"  {arm:28s}: done={s['completed_streams']}/{s['n_streams']} onlineU={s['online_utility_mean']} termU={s['terminal_utility']} R2={s['terminal_pooled_r2']} ZC={s['zero_call_closure_rate']} calls={s['total_llm_calls']} cost={s['total_scope1_v2_cost']:.1f} errs={s['engine_error_count']}")
    return 0 if is_complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
