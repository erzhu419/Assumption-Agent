#!/usr/bin/env python3
"""Stage U4 Equal-Power External Continual Baselines (`u4_external_baselines.py`, <900 lines)."""
from __future__ import annotations
from dataclasses import replace
from fractions import Fraction
import ast, hashlib, json, math, shutil, sys, tempfile, time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any
import numpy as np
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
from hegel_machine.cognition import cost_policy, m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition.m11_contracts import EvaluationProbe, ParameterSupportSummary, WorldObservation, canonical_json_hash  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import InfraExecutionPausedError  # noqa: E402
from hegel_machine.cognition.m11_theory_state import (  # noqa: E402
    _ALLOWED_AST_CALLS, analyze_parameter_identifiability, build_feature_env, compute_aicc_safe, compute_observation_noise_scale,
    evaluate_basis_term, evaluate_scope_guard_mask, extract_basis_variables, fit_joint_shared_mechanism, fit_symbolic_regularized, scope_guard_for_time_window,
)
import run_u3_bare_gpt_baseline as u3_bare  # noqa: E402
from u4_benchmark_worlds import episode_prediction_digests, prediction_digest, U4_CANARY_FORBIDDEN_STRINGS, U4_NESTED_CAL_SIZES, U4ActiveQueryOracle, U4LineageSpec, assert_u4_zero_leakage, estimate_serialized_prefix_tokens  # noqa: E402
U4_EXTERNAL_ARMS: tuple[str, ...] = ("Strong_Online_MemoryArchive", "Online_PrefixFullHistory", "Online_SelfRefine", "Offline_FullHistoryBatch")
U4_ONLINE_EXTERNAL_ARMS: tuple[str, ...] = ("Strong_Online_MemoryArchive", "Online_PrefixFullHistory", "Online_SelfRefine")
_CANONICAL_SLOTS: tuple[str, ...] = ("v0", "v1", "v2")
_DEFAULT_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "p_a": (0.4, 15.0), "p_b": (0.10, 6.0), "p_g": (0.0, 5.0), "p_m": (0.05, 5.0), "p0": (-200.0, 200.0), "p1": (-200.0, 200.0),
    "p2": (0.05, 8.0), "p3": (-200.0, 200.0), "p4": (-200.0, 200.0), "loc_s": (0.35, 2.50), "loc_a": (-200.0, 200.0), "loc_c": (-200.0, 200.0),
    "loc_d": (-200.0, 200.0), "loc_z0": (-0.60, 0.80), "loc_w": (0.4, 5.0), "loc_k": (0.05, 4.0), "loc_b": (-200.0, 200.0),
}
def score_u4_predictions_on_probe(preds: np.ndarray | Sequence[float] | None, probe: EvaluationProbe, *, status: str = "valid", error_message: str = "") -> dict[str, Any]:
    if status == "abstained":
        return {"passed": False, "rmse": None, "loss": 10.0, "normalized_loss": 10.0, "utility": 0.0, "classification": "scientific_abstention", "error_record": None}
    err_out = lambda et, msg: {"passed": False, "rmse": None, "loss": 10.0, "normalized_loss": 10.0, "utility": 0.0, "classification": "engine_contract_error", "error_record": {"domain": probe.domain, "probe_id": probe.probe_id, "error_type": et, "error_message": msg}}
    if status != "valid" or preds is None:
        return err_out(status, error_message or "Prediction execution failed")
    arr, y_true = np.asarray(preds, dtype=float), np.asarray(probe.y_values, dtype=float)
    if arr.shape != y_true.shape or not np.all(np.isfinite(arr)):
        return err_out("NONFINITE" if arr.shape == y_true.shape else "SHAPE_MISMATCH", error_message or "Invalid predictions")
    rmse = float(np.sqrt(np.mean((arr - y_true) ** 2)))
    if not math.isfinite(rmse): return err_out("NONFINITE_RMSE", "Non-finite RMSE")
    loss = min(10.0, rmse / max(float(probe.tolerance), 1e-6))
    return {"passed": bool(rmse <= float(probe.tolerance)), "rmse": rmse, "loss": float(loss), "normalized_loss": float(loss), "utility": 1.0 - float(loss) / 10.0, "classification": "evaluated", "error_record": None}
_EXPAND_CACHE: dict[tuple[Any, ...], str] = {}
class _VarSubst(ast.NodeTransformer):
    def __init__(self, arg_map: Mapping[str, ast.AST]) -> None:
        self.arg_map = arg_map
    def visit_Name(self, node: ast.Name) -> ast.AST:
        return deepcopy(self.arg_map[node.id]) if node.id in self.arg_map else node
def _expand_shared_calls(expression: str, shared_models: Mapping[str, Mapping[str, Any]], _depth: int = 0, *, dependencies=None) -> str:
    if _depth > 6: raise ValueError("Shared function call depth exceeded")
    ck = (expression, tuple((k, str(v.get("expression", "")), tuple(v.get("input_vars") or ())) for k, v in sorted(shared_models.items()))) if _depth == 0 else None
    if dependencies is None and ck in _EXPAND_CACHE: return _EXPAND_CACHE[ck]
    class _Expander(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            tx_args = [self.visit(a) for a in node.args]
            if isinstance(node.func, ast.Name) and node.func.id in shared_models and node.func.id not in _ALLOWED_AST_CALLS:
                if dependencies is not None: dependencies.add(node.func.id)
                fam = shared_models[node.func.id]
                in_vars = list(fam.get("input_vars") or _CANONICAL_SLOTS[: len(tx_args)])
                if len(tx_args) != len(in_vars):
                    raise ValueError(f"Shared function {node.func.id!r} expects {len(in_vars)} args, got {len(tx_args)}")
                body = _VarSubst(dict(zip(in_vars, tx_args))).visit(ast.parse(str(fam["expression"]).strip(), mode="eval").body)
                return ast.parse(_expand_shared_calls(ast.unparse(body), shared_models, _depth + 1, dependencies=dependencies), mode="eval").body
            return ast.Call(func=deepcopy(node.func), args=tx_args, keywords=[])
    res = ast.unparse(ast.Expression(body=_Expander().visit(ast.parse(expression.strip(), mode="eval").body)))
    if ck is not None and len(_EXPAND_CACHE) < 4096: _EXPAND_CACHE[ck] = res
    return res
def _norm_bounds_dict(raw: Any) -> dict[str, tuple[float | None, float | None]]:
    out: dict[str, tuple[float | None, float | None]] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                out[str(k)] = (None if v[0] is None else float(v[0]), None if v[1] is None else float(v[1]))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for it in raw:
            if isinstance(it, Mapping) and "param" in it:
                out[str(it["param"])] = (None if it.get("low") is None else float(it["low"]), None if it.get("high") is None else float(it["high"]))
    return out
def _json_clean(val: Any) -> Any:
    if hasattr(val, "to_dict") and callable(val.to_dict):
        return _json_clean(val.to_dict())
    if isinstance(val, bool): return val
    if isinstance(val, (int, np.integer)): return int(val)
    if isinstance(val, (float, np.floating)): return float(val) if math.isfinite(float(val)) else None
    if isinstance(val, Mapping): return {str(k): _json_clean(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, np.ndarray)): return [_json_clean(x) for x in val]
    return val
def _ols_affine_init(expr_unit: str, fnames: Sequence[str], x_mat: np.ndarray, y_vec: np.ndarray, base_params: Mapping[str, float], rmap: Mapping[str, str] | None = None) -> tuple[float, float]:
    try:
        env = {**build_feature_env(tuple(fnames), x_mat, dict(rmap) if rmap else None), **base_params, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0}
        col = np.asarray(np.broadcast_to(evaluate_basis_term(expr_unit, env, strict=False), y_vec.shape), dtype=float)
        if np.all(np.isfinite(col)) and float(np.std(col)) > 1e-9:
            cf = np.linalg.lstsq(np.column_stack([col, np.ones_like(y_vec)]), y_vec, rcond=None)[0]
            return float(np.clip(cf[0], -14.0, 14.0)), float(np.clip(cf[1], -9.0, 9.0))
    except Exception:  # noqa: BLE001
        pass
    return 1.0, 0.0
def _align_prior(sh_u: tuple[str, ...], frz_c: Mapping[str, float], p_mean: Mapping[str, float] | None, p_sqrt: Any, p_names: Sequence[str]) -> tuple[dict[str, float] | None, Any, tuple[str, ...]]:
    if p_mean is None or p_sqrt is None: return None, None, ()
    if isinstance(p_sqrt, Mapping):
        sq = {k: float(v) for k, v in p_sqrt.items() if k in sh_u and k not in frz_c}
        return {k: float(p_mean[k]) for k in sq if k in p_mean}, sq, tuple(p for p in (p_names or sh_u) if p in sq)
    arr_sq, base_ord = np.asarray(p_sqrt, dtype=float), list(p_names or sh_u)
    if arr_sq.size > 0 and len(base_ord) == arr_sq.shape[-1] and all(p in sh_u and p not in frz_c for p in base_ord):
        return {p: float(p_mean[p]) for p in base_ord}, arr_sq, tuple(base_ord)
    if arr_sq.ndim == 2 and arr_sq.shape[0] == arr_sq.shape[1] and len(base_ord) == arr_sq.shape[0]:
        keep = [i for i, p in enumerate(base_ord) if p in sh_u and p not in frz_c]
        if keep:
            pm = (arr_sq.T @ arr_sq)[np.ix_(keep, keep)]
            ev, evec = np.linalg.eigh(0.5 * (pm + pm.T))
            ord_k = tuple(base_ord[i] for i in keep)
            return {p: float(p_mean[p]) for p in ord_k}, np.diag(np.sqrt(np.where(ev > 1e-12, ev, 0.0))) @ evec.T, ord_k
    return None, None, ()
class U4MemoryArchiveState:
    """Equal-power plain-dict memory archive using canonical `m11_theory_state` fitters (`Z01`)."""
    def __init__(self, *, shared_models: Mapping[str, Mapping[str, Any]] | None = None, domain_models: Mapping[str, Mapping[str, Any]] | None = None, archived_models: Sequence[Mapping[str, Any]] = (), version: int = 0, fit_count: int = 0, verify_count: int = 0, cpu_ms: float = 0.0) -> None:
        self.shared_models: dict[str, dict[str, Any]] = {str(k): deepcopy(dict(v)) for k, v in (shared_models or {}).items()}
        self.domain_models: dict[str, dict[str, Any]] = {str(k): deepcopy(dict(v)) for k, v in (domain_models or {}).items()}
        self.archived_models: list[dict[str, Any]] = [deepcopy(dict(m)) for m in archived_models]
        self.version, self.fit_count, self.verify_count, self.cpu_ms = int(version), int(fit_count), int(verify_count), float(cpu_ms)
    def clone(self) -> "U4MemoryArchiveState":
        out = U4MemoryArchiveState.__new__(U4MemoryArchiveState)
        out.shared_models, out.domain_models, out.archived_models = {k: dict(v) for k, v in self.shared_models.items()}, {k: dict(v) for k, v in self.domain_models.items()}, list(self.archived_models)
        out.version, out.fit_count, out.verify_count, out.cpu_ms = self.version, self.fit_count, self.verify_count, self.cpu_ms
        return out
    @contextmanager
    def counted_trial(self):
        trial = self.clone()
        try:
            yield trial
        finally:
            self.fit_count, self.verify_count, self.cpu_ms = trial.fit_count, trial.verify_count, trial.cpu_ms
    def to_dict(self) -> dict[str, Any]:
        return {"shared_models": _json_clean(self.shared_models), "domain_models": _json_clean(self.domain_models), "archived_models": _json_clean(self.archived_models), "version": int(self.version), "fit_count": int(self.fit_count), "verify_count": int(self.verify_count)}
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "U4MemoryArchiveState":
        return cls(shared_models=data.get("shared_models") or {}, domain_models=data.get("domain_models") or {}, archived_models=data.get("archived_models") or (), version=int(data.get("version", 0)), fit_count=int(data.get("fit_count", 0)), verify_count=int(data.get("verify_count", 0)), cpu_ms=float(data.get("cpu_ms", 0.0)))
    def state_digest(self) -> str:
        s = self.to_dict()
        return canonical_json_hash({"shared_models": s["shared_models"], "domain_models": s["domain_models"], "archived_models": s["archived_models"], "version": s["version"]}, length=64)
    def register_shared_model(self, family_id: str, *, expression: str, input_vars: Sequence[str] = ("v0", "v1"), shared_param_names: Sequence[str] = (), shared_params: Mapping[str, float] | None = None, param_bounds: Any = None, prior_mean: Mapping[str, float] | None = None, prior_precision_sqrt: Any = None, support_summary: Any = None, member_domains: Sequence[str] = (), gauge_anchor_domain: str = "", adaptation_mode: str = "affine_scale") -> dict[str, Any]:
        fid = str(family_id)
        if fid in self.shared_models:
            self.archived_models = [*self.archived_models, _json_clean({"kind": "shared", **deepcopy(self.shared_models[fid])})][-48:]
        sp_vals = {str(k): float(v) for k, v in (shared_params or prior_mean or {}).items()}
        entry = {"family_id": fid, "input_vars": [str(v) for v in input_vars], "expression": str(expression).strip(), "shared_param_names": list(dict.fromkeys([*(str(p) for p in shared_param_names), *sp_vals.keys()])), "shared_params": sp_vals, "param_bounds": {pk: [pv[0], pv[1]] for pk, pv in _norm_bounds_dict(param_bounds).items()}, "prior_mean": {str(k): float(v) for k, v in (prior_mean if prior_mean is not None else sp_vals).items()}, "prior_precision_sqrt": _json_clean(prior_precision_sqrt), "support_summary": _json_clean(support_summary), "member_domains": sorted({str(d) for d in member_domains}), "gauge_anchor_domain": str(gauge_anchor_domain), "adaptation_mode": str(adaptation_mode), "version": int(self.shared_models.get(fid, {}).get("version", 0)) + 1}
        self.shared_models[fid] = entry
        return entry
    def set_domain_model(self, domain: str, *, feature_names: Sequence[str], expression: str, family_id: str | None = None, local_param_names: Sequence[str] = (), local_params: Mapping[str, float] | None = None, shared_param_overrides: Mapping[str, float] | None = None, param_bounds: Any = None, role_map: Mapping[str, str] | None = None, scope_guards: Sequence[Mapping[str, Any]] | None = None, support_summary: Any = None, append_scoped_branch: bool = False) -> dict[str, Any]:
        dom, lp_vals = str(domain), {str(k): float(v) for k, v in (local_params or {}).items()}
        br_item = {"expression": str(expression).strip(), "family_id": None if family_id is None else str(family_id), "local_param_names": list(dict.fromkeys([*(str(p) for p in local_param_names), *lp_vals.keys()])), "local_params": lp_vals, "shared_param_overrides": {str(k): float(v) for k, v in (shared_param_overrides or {}).items()}, "param_bounds": {pk: [pv[0], pv[1]] for pk, pv in _norm_bounds_dict(param_bounds).items()}, "role_map": {str(k): str(v) for k, v in (role_map or {}).items()}, "scope_guards": [dict(g) for g in (scope_guards or ())], "support_summary": _json_clean(support_summary)}
        ex = self.domain_models.get(dom)
        if ex is not None and not append_scoped_branch:
            self.archived_models = [*self.archived_models, _json_clean({"kind": "domain", **deepcopy(ex)})][-48:]
        old_b = (list(ex.get("scoped_branches") or ()) or ([{k: deepcopy(ex.get(k)) for k in br_item if k in ex}] if ex.get("expression") else [])) if (append_scoped_branch and ex is not None) else []
        entry = {"domain": dom, "feature_names": [str(f) for f in feature_names], **br_item, "scoped_branches": [*old_b, deepcopy(br_item)] if (append_scoped_branch and ex is not None) else [], "version": int((ex or {}).get("version", 0)) + 1}
        self.domain_models[dom] = entry
        if family_id and family_id in self.shared_models:
            self.shared_models[family_id]["member_domains"] = sorted({*(self.shared_models[family_id].get("member_domains") or ()), dom})
        return entry
    def _resolve_branch(self, branch: Mapping[str, Any]) -> tuple[str, dict[str, float], dict[str, tuple[float | None, float | None]], tuple[str, ...], tuple[str, ...]]:
        raw_expr, fid = str(branch.get("expression", "")).strip(), branch.get("family_id")
        fam = self.shared_models.get(str(fid)) if fid else None
        sh_p = {str(k): float(v) for k, v in ((fam or {}).get("shared_params") or (fam or {}).get("params") or {}).items()}
        sh_b = _norm_bounds_dict((fam or {}).get("param_bounds") or (fam or {}).get("bounds"))
        sh_n = [str(p) for p in ((fam or {}).get("shared_param_names") or sh_p.keys())] if fam else []
        loc_p = {str(k): float(v) for k, v in (branch.get("local_params") or branch.get("params") or {}).items()}
        ov_p = {str(k): float(v) for k, v in (branch.get("shared_param_overrides") or {}).items()}
        return _expand_shared_calls(raw_expr, self.shared_models), {**sh_p, **ov_p, **loc_p}, {**_DEFAULT_BOUNDS, **sh_b, **_norm_bounds_dict(branch.get("param_bounds") or branch.get("bounds"))}, tuple(sh_n), tuple(str(p) for p in (branch.get("local_param_names") or loc_p.keys()))
    def predict_domain_detailed(self, domain: str, feature_names: Sequence[str], x_arr: Any) -> dict[str, Any]:
        dom = str(domain)
        if dom not in self.domain_models:
            return {"status": "abstained", "predictions": None, "error_message": ""}
        try:
            x_mat = np.asarray(x_arr, dtype=float)
            x_mat = x_mat.reshape(-1, len(feature_names)) if x_mat.ndim == 1 else x_mat
        except Exception as exc:  # noqa: BLE001
            return {"status": "engine_contract_error", "predictions": None, "error_message": str(exc)}
        f_names = tuple(str(f) for f in feature_names)
        if x_mat.ndim != 2 or x_mat.shape[1] != len(f_names) or (x_mat.size > 0 and not np.all(np.isfinite(x_mat))):
            return {"status": "engine_contract_error", "predictions": None, "error_message": "Invalid or non-finite x_arr"}
        if x_mat.shape[0] == 0:
            return {"status": "valid", "predictions": np.empty(0, dtype=float), "error_message": ""}
        entry = self.domain_models[dom]
        if tuple(entry.get("feature_names") or f_names) != f_names:
            return {"status": "abstained", "predictions": None, "error_message": ""}
        branches = list(entry.get("scoped_branches") or ()) or [entry]
        y_pred, assigned = np.full(x_mat.shape[0], np.nan, dtype=float), np.zeros(x_mat.shape[0], dtype=bool)
        try:
            for br in reversed(branches):
                unassigned = np.flatnonzero(~assigned)
                if unassigned.size == 0:
                    break
                guards, rmap = list(br.get("scope_guards") or ()), dict(br.get("role_map") or {})
                rows = unassigned[evaluate_scope_guard_mask(guards, f_names, x_mat[unassigned], rmap or None)] if guards else unassigned
                if rows.size > 0:
                    expr, p_vals, _, _, _ = self._resolve_branch(br)
                    y_pred[rows], assigned[rows] = np.asarray(np.broadcast_to(evaluate_basis_term(expr, {**build_feature_env(f_names, x_mat[rows], rmap or None), **p_vals}, strict=True), (rows.size,)), dtype=float), True
            if not assigned.all():
                return {"status": "abstained", "predictions": None, "error_message": "OUT_OF_SCOPE"}
            return {"status": "valid", "predictions": y_pred, "error_message": ""} if np.all(np.isfinite(y_pred)) else {"status": "engine_contract_error", "predictions": None, "error_message": "Non-finite prediction"}
        except Exception as exc:  # noqa: BLE001
            return {"status": "engine_contract_error", "predictions": None, "error_message": str(exc)}
    def predict_domain(self, domain: str, feature_names: Sequence[str], x_arr: Any) -> np.ndarray | None:
        det = self.predict_domain_detailed(domain, feature_names, x_arr)
        return None if det["status"] == "abstained" else (det["predictions"] if det["status"] == "valid" else np.full(len(x_arr) if hasattr(x_arr, "__len__") else 1, np.nan, dtype=float))
    def fit_joint_family(self, family_id: str, domain_datasets: Mapping[str, Any], *, expression_by_domain: Mapping[str, str] | str, shared_params: Sequence[str], local_params_by_domain: Mapping[str, Sequence[str]] | None = None, param_bounds: Mapping[str, tuple[float | None, float | None]] | None = None, local_param_bounds_by_domain: Mapping[str, Mapping[str, tuple[float | None, float | None]]] | None = None, param_init: Mapping[str, float] | None = None, local_param_init_by_domain: Mapping[str, Mapping[str, float]] | None = None, feature_role_maps: Mapping[str, Mapping[str, str]] | None = None, prior_mean: Mapping[str, float] | None = None, prior_precision_sqrt: Any = None, prior_param_names: Sequence[str] = (), frozen_params: Mapping[str, float] | None = None, gauge_anchor_domain: str = "", anchor_local_values: Mapping[str, float] | None = None, max_nfev: int = 300, seed: int = 11, commit: bool = True) -> dict[str, Any]:
        exp_exprs = _expand_shared_calls(expression_by_domain, self.shared_models) if isinstance(expression_by_domain, str) else {str(d): _expand_shared_calls(str(ex), self.shared_models) for d, ex in expression_by_domain.items()}
        res = fit_joint_shared_mechanism(domain_datasets=domain_datasets, expression_by_domain=exp_exprs, shared_params=shared_params, local_params_by_domain=local_params_by_domain, param_bounds=param_bounds, local_param_bounds_by_domain=local_param_bounds_by_domain, param_init=param_init, local_param_init_by_domain=local_param_init_by_domain, feature_role_maps=feature_role_maps, prior_mean=prior_mean, prior_precision_sqrt=prior_precision_sqrt, prior_param_names=prior_param_names, frozen_params=frozen_params, gauge_anchor_domain=gauge_anchor_domain, anchor_local_values=anchor_local_values, max_nfev=max_nfev, seed=seed)
        self.fit_count, self.cpu_ms = self.fit_count + 1, self.cpu_ms + float(res.get("fit_cpu_ms", 0.0))
        if commit and res["ok"]:
            fam_prev = self.shared_models.get(str(family_id), {})
            default_ex = expression_by_domain if isinstance(expression_by_domain, str) else next(iter(expression_by_domain.values()))
            self.register_shared_model(family_id, expression=str(fam_prev.get("expression") or default_ex), input_vars=fam_prev.get("input_vars") or _CANONICAL_SLOTS[:2], shared_param_names=shared_params, shared_params=res["shared_params"], param_bounds=param_bounds or fam_prev.get("param_bounds"), prior_mean=res["shared_params"], prior_precision_sqrt=res["prior_precision_sqrt"], support_summary=res["support_summary"], member_domains=sorted(domain_datasets.keys()), gauge_anchor_domain=gauge_anchor_domain, adaptation_mode=str(fam_prev.get("adaptation_mode", "affine_scale")))
            for dom in sorted(domain_datasets.keys()):
                ds = domain_datasets[dom]
                fnames = ds.feature_names if isinstance(ds, WorldObservation) else (ds[0].feature_names if isinstance(ds, (list, tuple)) and ds and isinstance(ds[0], WorldObservation) else tuple(ds["feature_names"]))
                dom_expr = expression_by_domain if isinstance(expression_by_domain, str) else expression_by_domain[dom]
                self.set_domain_model(dom, feature_names=fnames, expression=dom_expr, family_id=family_id, local_param_names=tuple((local_params_by_domain or {}).get(dom) or ()), local_params=res["local_params_by_domain"].get(dom, {}), param_bounds={**(param_bounds or {}), **((local_param_bounds_by_domain or {}).get(dom) or {})}, role_map=(feature_role_maps or {}).get(dom), support_summary=res["support_summary"])
        return res
    def calibrate_on_observation(self, obs: WorldObservation, *, allow_shared_freeze: bool = True, allow_partial_pooling: bool = True, family_id: str | None = None, noise_sigma: float | None = None, max_nfev: int = 250, seed: int = 11, commit: bool = True, allow_local_fallback: bool = True, compute_support: bool = True) -> dict[str, Any]:
        fnames, x_mat, y_vec = tuple(obs.feature_names), np.asarray(obs.x_rows, dtype=float), np.asarray(obs.y_values, dtype=float)
        n_rows, tol, sigma = int(y_vec.size), max(float(obs.tolerance), 1e-6), (float(noise_sigma) if noise_sigma is not None else compute_observation_noise_scale(obs))
        candidates: list[dict[str, Any]] = []
        def _try_fit(*, label: str, raw_expr: str, fid: str | None, sh_names: Sequence[str], loc_names: Sequence[str], bounds_map: Mapping[str, tuple[float | None, float | None]], init_map: Mapping[str, float] | None, p_mean: Mapping[str, float] | None = None, p_sqrt: Any = None, p_names: Sequence[str] = (), frz: Mapping[str, float] | None = None, rmap: Mapping[str, str] | None = None) -> float:
            try: expanded = _expand_shared_calls(raw_expr, self.shared_models)
            except _PROPOSAL_ERRORS: return float("inf")
            used_v = set(extract_basis_variables([expanded]))
            sh_u, loc_u = tuple(p for p in sh_names if p in used_v), tuple(p for p in loc_names if p in used_v and p not in sh_names)
            frz_c = {k: float(v) for k, v in (frz or {}).items() if k in used_v}
            pm_a, ps_a, pn_a = _align_prior(sh_u, frz_c, p_mean, p_sqrt, p_names)
            try:
                fit = fit_symbolic_regularized(expression=expanded, feature_names=fnames, x_rows=x_mat, y_values=y_vec, param_names=(*sh_u, *loc_u), param_bounds=bounds_map, param_init=init_map, feature_role_map=rmap, prior_mean=pm_a, prior_precision_sqrt=ps_a, prior_param_names=pn_a, frozen_params=frz_c or None, noise_sigma=sigma, max_nfev=max_nfev, seed=seed, shared_param_names=sh_u, compute_support_summary=False)
            except Exception:  # noqa: BLE001
                return float("inf")
            self.fit_count, self.cpu_ms = self.fit_count + 1, self.cpu_ms + float(fit.get("fit_cpu_ms", 0.0))
            if not fit["ok"]: return float("inf")
            score = (float(fit["rmse"]) / tol) ** 2 + 0.02 * float(max(0, int(fit["effective_dof"]) - 1)) / float(max(n_rows, 1))
            candidates.append({"ok": True, "mode": label, "family_id": fid, "raw_expression": raw_expr, "expression": expanded, "shared_param_names": sh_u, "local_param_names": loc_u, "params": dict(fit["params"]), "param_bounds": dict(bounds_map), "role_map": dict(rmap or {}), "rmse": float(fit["rmse"]), "rss": float(fit["rss"]), "regularized_objective": float(fit["regularized_objective"]), "predictions": fit["predictions"], "support_summary": fit["support_summary"], "aicc_status": fit["aicc_status"], "aicc_value": fit["aicc_value"], "effective_dof": fit["effective_dof"], "score": score, "_frz_c": frz_c, "_reg_set": set(pn_a)})
            return float(fit["rmse"])
        dom_ex = self.domain_models.get(obs.domain)
        if dom_ex is not None and tuple(dom_ex.get("feature_names") or fnames) == fnames and (family_id is None or dom_ex.get("family_id") == family_id):
            try: ex_fid, (exp_d, m_p, m_b, sh_n, loc_n) = dom_ex.get("family_id"), self._resolve_branch(dom_ex)
            except _PROPOSAL_ERRORS: return {"ok": False, "mode": "invalid_incumbent", "family_id": family_id, "rmse": float("inf"), "params": {}, "candidates": []}
            fam_obj = self.shared_models.get(str(ex_fid)) if ex_fid else None
            if fam_obj is not None:
                if "loc_a" in loc_n and "loc_c" in loc_n:
                    oa, oc = _ols_affine_init(exp_d, fnames, x_mat, y_vec, fam_obj.get("shared_params") or {}, dom_ex.get("role_map"))
                    m_p = {**m_p, "loc_a": oa, "loc_c": oc}
                id_map = (fam_obj.get("support_summary") or {}).get("identifiability_status") or {}
                id_sh = {p: float(fam_obj["shared_params"][p]) for p in sh_n if p in (fam_obj.get("shared_params") or {}) and (not id_map or id_map.get(p) in {"identified", "regularized"})}
                r_fr = _try_fit(label="domain_shared_frozen", raw_expr=dom_ex["expression"], fid=str(ex_fid), sh_names=sh_n, loc_names=loc_n, bounds_map=m_b, init_map=m_p, frz=id_sh, rmap=dom_ex.get("role_map")) if (allow_shared_freeze and id_sh and loc_n) else float("inf")
                if allow_partial_pooling and fam_obj.get("prior_mean") and fam_obj.get("prior_precision_sqrt") is not None and (n_rows <= 4 or 0.85 * tol < r_fr < 3.0 * tol):
                    _try_fit(label="domain_partial_pool", raw_expr=dom_ex["expression"], fid=str(ex_fid), sh_names=sh_n, loc_names=loc_n, bounds_map=m_b, init_map=m_p, p_mean=fam_obj["prior_mean"], p_sqrt=fam_obj["prior_precision_sqrt"], p_names=fam_obj.get("shared_param_names") or sh_n, rmap=dom_ex.get("role_map"))
            else:
                _try_fit(label="domain_local_refit", raw_expr=dom_ex["expression"], fid=None, sh_names=(), loc_names=loc_n, bounds_map=m_b, init_map=m_p, rmap=dom_ex.get("role_map"))
        for fid in ([family_id] if family_id is not None and family_id in self.shared_models else sorted(self.shared_models.keys())):
            if dom_ex is not None and dom_ex.get("family_id") == fid and tuple(dom_ex.get("feature_names") or ()) == fnames:
                continue
            fam = self.shared_models[fid]
            in_vars, sh_vals = list(fam.get("input_vars") or _CANONICAL_SLOTS[: min(len(fnames), 2)]), {str(k): float(v) for k, v in (fam.get("shared_params") or fam.get("params") or {}).items()}
            sh_n, sh_b, p_mean, p_sqrt = tuple(str(p) for p in (fam.get("shared_param_names") or sh_vals.keys())), _norm_bounds_dict(fam.get("param_bounds") or fam.get("bounds")), {str(k): float(v) for k, v in (fam.get("prior_mean") or sh_vals).items()}, fam.get("prior_precision_sqrt")
            id_map = (fam.get("support_summary") or {}).get("identifiability_status") or {}
            id_sh, expr_vars = {p: sh_vals[p] for p in sh_n if p in sh_vals and (not id_map or id_map.get(p) == "identified")}, set(extract_basis_variables([str(fam["expression"])]))
            if str(fam.get("adaptation_mode", "affine_scale")) == "direct" or expr_vars.issubset(set(fnames) | set(sh_n)):
                d_expr = str(fam["expression"]) if expr_vars.issubset(set(fnames) | set(sh_n)) else f"{fid}({', '.join(fnames[:len(in_vars)])})"
                d_expr = str(fam["domain_template"]).replace("{call}", f"{fid}({', '.join(fnames[:len(in_vars)])})") if fam.get("domain_template") else d_expr
                loc_t, all_b = tuple(str(p) for p in (fam.get("local_param_names") or ())), {**_DEFAULT_BOUNDS, **sh_b, **_norm_bounds_dict(fam.get("local_param_bounds"))}
                if allow_shared_freeze and id_sh and (loc_t or not allow_partial_pooling):
                    _try_fit(label="shared_frozen", raw_expr=d_expr, fid=fid, sh_names=sh_n, loc_names=loc_t, bounds_map=all_b, init_map=sh_vals, frz=id_sh)
                if allow_partial_pooling and p_mean and p_sqrt is not None:
                    _try_fit(label="shared_partial_pool", raw_expr=d_expr, fid=fid, sh_names=sh_n, loc_names=loc_t, bounds_map=all_b, init_map=sh_vals, p_mean=p_mean, p_sqrt=p_sqrt, p_names=sh_n)
                elif not candidates:
                    _try_fit(label="shared_unreg", raw_expr=d_expr, fid=fid, sh_names=sh_n, loc_names=loc_t, bounds_map=all_b, init_map=sh_vals)
                continue
            is_2d = len(fnames) >= 2 and len(in_vars) >= 2
            m0, m1, mx0, mx1 = (float(np.min(x_mat[:, 0])), float(np.min(x_mat[:, 1])), float(np.max(x_mat[:, 0])), float(np.max(x_mat[:, 1]))) if is_2d else (0.0, -1.0, 2.0, 0.0)
            c_ords = [(1, 0, *range(2, len(fnames)))] if ((m0 < -0.02 and m1 >= 0.0) or mx1 > 1.30) else ([tuple(range(len(fnames)))] if (m1 < -0.02 or mx0 > 1.30) else [tuple(range(len(fnames))), (1, 0, *range(2, len(fnames)))])
            for col_ord in c_ords:
                args_c = [f"loc_s * maximum({fnames[col_ord[pos % len(fnames)]]}, 0.0)" if pos == 0 else fnames[col_ord[pos % len(fnames)]] for pos in range(len(in_vars))]
                call_s, wrap_expr = f"{fid}({', '.join(args_c)})", f"loc_a * {fid}({', '.join(args_c)}) + loc_c"
                oa, oc = _ols_affine_init(_expand_shared_calls(call_s, self.shared_models), fnames, x_mat, y_vec, sh_vals)
                init_w, all_b = {**sh_vals, "loc_s": 1.0, "loc_a": oa, "loc_c": oc}, {**_DEFAULT_BOUNDS, **sh_b}
                r_fr = _try_fit(label="shared_frozen", raw_expr=wrap_expr, fid=fid, sh_names=sh_n, loc_names=("loc_s", "loc_a", "loc_c"), bounds_map=all_b, init_map=init_w, frz=id_sh) if (allow_shared_freeze and id_sh) else float("inf")
                if allow_partial_pooling and p_mean and p_sqrt is not None and r_fr > 0.65 * tol and (n_rows <= 4 or r_fr < 3.0 * tol):
                    _try_fit(label="shared_partial_pool", raw_expr=wrap_expr, fid=fid, sh_names=sh_n, loc_names=("loc_s", "loc_a", "loc_c"), bounds_map=all_b, init_map=init_w, p_mean=p_mean, p_sqrt=p_sqrt, p_names=sh_n)
        if family_id is None and allow_local_fallback and min((c["rmse"] for c in candidates), default=float("inf")) > tol:
            seen_st: set[str] = set()
            for src in [*self.domain_models.values(), *(m for m in self.archived_models if m.get("kind") == "domain")]:
                if min((c["rmse"] for c in candidates), default=float("inf")) <= 0.85 * tol:
                    break
                s_ex = str(src.get("expression", "")).strip()
                if not src.get("family_id") and tuple(src.get("feature_names") or ()) == fnames and s_ex and s_ex not in seen_st:
                    seen_st.add(s_ex)
                    _try_fit(label="archived_domain_transfer", raw_expr=s_ex, fid=None, sh_names=(), loc_names=tuple(str(p) for p in (src.get("local_param_names") or (src.get("local_params") or {}).keys())), bounds_map={**_DEFAULT_BOUNDS, **_norm_bounds_dict(src.get("param_bounds"))}, init_map=src.get("local_params"))
            if len(fnames) >= 2 and n_rows >= 2 and min((c["rmse"] for c in candidates), default=float("inf")) > tol:
                d_f, z_f = (fnames[1], fnames[0]) if float(np.min(x_mat[:, 0])) < -0.05 and float(np.min(x_mat[:, 1])) >= 0.0 else (fnames[0], fnames[1])
                _try_fit(label="local_linear", raw_expr=f"loc_a * {d_f} + loc_b * {z_f} + loc_c", fid=None, sh_names=(), loc_names=("loc_a", "loc_b", "loc_c"), bounds_map=_DEFAULT_BOUNDS, init_map={"loc_a": 1.0, "loc_b": 0.5, "loc_c": 0.0})
                if n_rows >= 6 and min((c["rmse"] for c in candidates), default=float("inf")) > tol:
                    w_t = ("local_wave", f"loc_a * sin(loc_w * maximum({d_f}, 0.0)) * exp(-0.22 * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_w", "loc_b", "loc_c"), {"loc_a": 2.0, "loc_w": 2.0, "loc_b": 0.5, "loc_c": 0.0}, {"loc_w": 2.0}, {"loc_w": 0.25})
                    s_t = ("local_surge", f"loc_a * maximum({d_f}, 0.0) * exp(-loc_k * maximum({d_f}, 0.0)) + loc_b * {z_f} + loc_c", ("loc_a", "loc_k", "loc_b", "loc_c"), {"loc_a": 3.5, "loc_k": 0.9, "loc_b": -0.5, "loc_c": 0.0}, {"loc_k": 0.9}, {"loc_k": 0.25})
                    for lb, ex_l, lp_l, in_l, pm_l, ps_l in ((w_t, s_t) if (np.min(y_vec) < -0.15 and np.max(y_vec) > 0.15) else (s_t, w_t)):
                        if _try_fit(label=lb, raw_expr=ex_l, fid=None, sh_names=(), loc_names=lp_l, bounds_map=_DEFAULT_BOUNDS, init_map=in_l, p_mean=pm_l, p_sqrt=ps_l) <= tol:
                            break
        if not candidates:
            return {"ok": False, "mode": "none", "family_id": None, "rmse": float("inf"), "params": {}, "candidates": []}
        win = min(candidates, key=lambda c: (c["score"], c["rmse"]))
        if compute_support:
            win["support_summary"] = analyze_parameter_identifiability(win["expression"], shared_params=win["shared_param_names"], local_params=win["local_param_names"], param_values=win["params"], y_values=y_vec, residual_sigma=sigma, regularized_params=win["_reg_set"], x_rows=x_mat, feature_names=fnames, feature_role_map=win["role_map"] or None, frozen_params=win["_frz_c"])
        if commit:
            sh_set, w_fid = set(win["shared_param_names"]), win["family_id"]
            base_sh = (self.shared_models.get(str(w_fid)) or {}).get("shared_params") or {}
            sh_ov = {k: float(win["params"][k]) for k in win["shared_param_names"] if w_fid and k in win["params"] and abs(float(win["params"][k]) - float(base_sh.get(k, 0.0))) > 0.0}
            self.set_domain_model(obs.domain, feature_names=fnames, expression=win["raw_expression"], family_id=w_fid, local_param_names=win["local_param_names"], local_params={k: v for k, v in win["params"].items() if k not in sh_set}, shared_param_overrides=sh_ov, param_bounds=win["param_bounds"], role_map=win["role_map"], support_summary=win["support_summary"])
        return {**win, "candidates": candidates}
def u4_lineage_forbidden_strings(spec: U4LineageSpec, *, upto_episode: int | None = None) -> tuple[str, ...]:
    tokens: set[str] = set(U4_CANARY_FORBIDDEN_STRINGS)
    for ep in spec.episodes:
        tokens.update(pr.probe_id for pr in (*ep.eval_probes, *ep.retention_probes))
        if upto_episode is not None and ep.episode_index > int(upto_episode):
            tokens.update(o.evidence_id for o in ep.observations)
    tokens.update(pr.probe_id for pr in spec.terminal_probes)
    for t in spec.nested_calibration_tasks:
        tokens.update([t.task_id, t.domain, *(c.evidence_id for c in t.calibration_by_n.values()), *(p.probe_id for p in t.probes)])
    return tuple(sorted(tok for tok in tokens if tok))
def build_u4_external_json_schema() -> dict[str, Any]:
    b_item = {"type": "object", "additionalProperties": False, "required": ["param", "low", "high"], "properties": {"param": {"type": "string"}, "low": {"type": ["number", "null"]}, "high": {"type": ["number", "null"]}}}
    g_item = {"type": "object", "additionalProperties": False, "required": ["field", "op", "value"], "properties": {"field": {"type": "string"}, "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "=="]}, "value": {"type": "number"}}}
    sh_item = {"type": "object", "additionalProperties": False, "required": ["family_id", "input_vars", "expression", "shared_param_names", "param_bounds", "member_domains", "gauge_anchor_domain"], "properties": {"family_id": {"type": "string"}, "input_vars": {"type": "array", "items": {"type": "string"}}, "expression": {"type": "string"}, "shared_param_names": {"type": "array", "items": {"type": "string"}}, "param_bounds": {"type": "array", "items": b_item}, "member_domains": {"type": "array", "items": {"type": "string"}}, "gauge_anchor_domain": {"type": "string"}}}
    dom_item = {"type": "object", "additionalProperties": False, "required": ["domain", "family_id", "expression", "local_param_names", "param_bounds", "scope_guards", "scope_mode"], "properties": {"domain": {"type": "string"}, "family_id": {"type": ["string", "null"]}, "expression": {"type": "string"}, "local_param_names": {"type": "array", "items": {"type": "string"}}, "param_bounds": {"type": "array", "items": b_item}, "scope_guards": {"type": "array", "items": g_item}, "scope_mode": {"type": "string", "enum": ["replace", "append_branch"]}}}
    return {"type": "object", "additionalProperties": False, "required": ["scientific_rationale", "shared_model_updates", "domain_updates"], "properties": {"scientific_rationale": {"type": "string"}, "shared_model_updates": {"type": "array", "items": sh_item}, "domain_updates": {"type": "array", "items": dom_item}}}
def build_u4_external_instructions(arm: str) -> str:
    return f"Autonomous scientific baseline ({arm}) in read-only sandbox (`public_context.json`, `patch_schema.json`, `instructions.txt`). Grammar: `+ - * / **`, `sin cos tanh exp log1p sqrt abs maximum minimum`. Propose `shared_model_updates` & `domain_updates` JSON."
@contextmanager
def _bind_u4_schema_and_forbidden(client: Any | None = None, extra_forbidden: tuple[str, ...] = ()):
    orig_s, orig_i, orig_f = u3_bare.build_bare_gpt_output_json_schema, u3_bare.build_bare_gpt_instructions, (client.canary_forbidden_strings if client is not None else ())
    u3_bare.build_bare_gpt_output_json_schema, u3_bare.build_bare_gpt_instructions = build_u4_external_json_schema, build_u4_external_instructions
    if client is not None and extra_forbidden:
        client.canary_forbidden_strings = tuple(dict.fromkeys([*orig_f, *extra_forbidden]))
    try:
        yield
    finally:
        u3_bare.build_bare_gpt_output_json_schema, u3_bare.build_bare_gpt_instructions = orig_s, orig_i
        if client is not None and extra_forbidden: client.canary_forbidden_strings = orig_f
def add_known_usage(call, usages):
    tokens = {k: call.get(k, 0) + sum(u[src] for u in usages) for k, src in
              (("prompt_tokens", "input_tokens"), ("cached_tokens", "cached_input_tokens"), ("completion_tokens", "output_tokens"))}
    call.update(cost_policy.score_single_call_usage(**tokens, wall_ms=call.get("wall_ms", 0)), scope1_v2_cost_units=bridge.compute_scope1_v2_cost_units(**tokens))
class U4CallJournal(u3_bare.BareCallJournal):
    def save_call(self, seq, payload):
        receipt = payload["receipt"]
        response = payload.get("parsed_response") or {}
        count = sum(len(response.get(key) or ()) for key in ("shared_model_updates", "shared_updates", "domain_updates", "patches"))
        receipt.update(parsed_proposals=count, valid_patches_parsed=count, raw_patches_returned=count)
        if not receipt["usage_known"]:
            partial = [a["known_usage"] for a in receipt["attempt_receipts"] if not a["usage_known"] and a.get("known_usage")]
            add_known_usage(receipt, partial)
            receipt["status"] = "unknown_usage"
        super().save_call(seq, payload)
class IsolatedU4ExternalGPTClient(u3_bare.IsolatedBareGPTClient):
    def __init__(self, *, mode: str, mock_response_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None, **kwargs: Any) -> None:
        mock = mock_response_fn or make_u4_external_mock_response_fn()
        def checked_mock(sandbox, context):
            response = mock(sandbox, context)
            usage = response.get("usage") or {}
            p, c, o = (usage.get(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens"))
            if not all(type(v) is int and v >= 0 for v in (p, c, o)) or c > p: raise ValueError("Incomplete mock usage")
            return response
        with _bind_u4_schema_and_forbidden():
            super().__init__(mode=mode, mock_response_fn=checked_mock if mode == "mock" else None, **kwargs)
    def _persist_attempt_event(self, attempt, raw_event):
        if self.mode == "live" and not attempt["usage_known"]:
            p, c, o, _, _ = self._parse_codex_jsonl_events(raw_event.get("stdout"))
            partial = self._usage_fields(p, c, o)
            for record in (attempt, raw_event):
                record.update(known_usage=partial, scope1_v2_cost_units=partial["scope1_v2_cost_units"])
        super()._persist_attempt_event(attempt, raw_event)
    def invoke_u4_call(self, *, call_tag: str, step_index: int, domain_tag: str, public_context: dict[str, Any], extra_forbidden_strings: tuple[str, ...] = ()) -> dict[str, Any]:
        with _bind_u4_schema_and_forbidden(self, extra_forbidden_strings):
            return self.invoke_bare_call(call_tag=call_tag, step_index=step_index, domain_tag=domain_tag, public_context=public_context)
def _synthesize_public_u4_proposal(public_context: Mapping[str, Any]) -> dict[str, Any]:
    domains_info = list(public_context.get("observed_domains") or ())
    full_resynth, target_dom = bool(public_context.get("full_prefix_resynthesis", False)), public_context.get("focus_domain")
    prior_dom_models = dict(((public_context.get("archive_state") or {}).get("domain_models")) or {})
    odd_m, even_m, dom_updates, dom_stats = [], [], [], {}
    b_list = [{"param": k, "low": v[0], "high": v[1]} for k, v in sorted(_DEFAULT_BOUNDS.items())]
    mk_dom = lambda dom, fid, ex, lps, guards=(), mode="replace": {"domain": dom, "family_id": fid, "expression": ex, "local_param_names": list(lps), "param_bounds": [b for b in b_list if b["param"] in set(lps)], "scope_guards": list(guards), "scope_mode": mode}
    for d_rec in domains_info:
        dom, fnames, batches = str(d_rec["domain"]), [str(f) for f in d_rec["feature_names"]], d_rec["batches"]
        x_all, y_all = np.vstack([np.asarray(b["x_rows"], dtype=float) for b in batches]), np.concatenate([np.asarray(b["y_values"], dtype=float) for b in batches])
        min_step, tol = min(int(b["step_index"]) for b in batches), min(float(b["tolerance"]) for b in batches)
        if len(fnames) == 3 and "ctx_t" in fnames:
            dom_stats[dom] = {"kind": "ctx_window", "fnames": fnames, "batches": batches}
            continue
        drv_i, diag_i = (1, 0) if (x_all.shape[1] >= 2 and float(np.min(x_all[:, 0])) < -0.05 and float(np.min(x_all[:, 1])) >= 0.0) else (0, 1)
        u_col, z_col = x_all[:, drv_i], x_all[:, diag_i]
        u_max, z_std, u_pos = float(np.max(u_col)), float(np.std(z_col)), np.maximum(u_col, 0.0)
        def _best_scale_rmse(mode_tag: str) -> tuple[float, bool]:
            best_r, best_rat = float("inf"), True
            for sv in (0.85, 1.0, 1.18):
                us = sv * u_pos
                for is_r, cr in ((True, us / (1.0 + 1.18 * us)), (False, np.tanh(1.0 * us))):
                    h_t = np.maximum(us - 2.05, 0.0) ** 2 if mode_tag != "even" else np.maximum(us - 2.05, 0.0)
                    z_t = us * z_col if mode_tag != "even" else us * (z_col ** 2)
                    mat = np.column_stack([cr, z_t, np.ones_like(y_all)] if mode_tag == "noh" else [cr, h_t, z_t, *([np.maximum(z_col - 0.15, 0.0) * (us ** 2)] if mode_tag == "exc" else []), np.ones_like(y_all)])
                    rv = float(np.sqrt(np.mean((y_all - mat @ np.linalg.lstsq(mat, y_all, rcond=None)[0]) ** 2)))
                    if rv < best_r:
                        best_r, best_rat = rv, is_r
            return best_r, best_rat
        r_odd, t_rat = _best_scale_rmse("odd")
        r_even, _ = _best_scale_rmse("even")
        r_exc, _ = _best_scale_rmse("exc")
        r_noh, _ = _best_scale_rmse("noh") if u_max > 2.5 else (float("inf"), t_rat)
        if len(y_all) > 4 and z_std > 0.05 and u_max > 2.5 and r_noh <= 1.30 * tol and r_noh <= r_even:
            dom_stats[dom] = {"kind": "no_hinge_odd", "drv": fnames[drv_i], "diag": fnames[diag_i], "rat": t_rat}
        elif len(y_all) > 4 and z_std > 0.05 and min(r_odd, r_even) < 1.65 * tol:
            (even_m if r_even + 0.15 * tol < r_odd else odd_m).append((min_step, dom, fnames[drv_i], fnames[diag_i], u_max, int(np.sum((u_pos > 2.15) & (np.abs(z_col) > 1e-4)))))
            dom_stats[dom] = {"kind": "even" if r_even + 0.15 * tol < r_odd else "odd", "drv": fnames[drv_i], "diag": fnames[diag_i], "rat": t_rat}
        elif len(y_all) > 4 and z_std > 0.05 and r_exc < 1.35 * tol and r_odd > 1.45 * tol:
            dom_stats[dom] = {"kind": "override", "drv": fnames[drv_i], "diag": fnames[diag_i]}
        else:
            dom_stats[dom] = {"kind": "wave" if (np.min(y_all) < -0.15 and np.max(y_all) > 0.15 and len(y_all) >= 6) else "surge", "drv": fnames[drv_i], "diag": fnames[diag_i], "n": len(y_all), "r_odd": r_odd, "tol": tol}
    shared_updates: list[dict[str, Any]] = []
    use_rat = sum(1 for v in dom_stats.values() if v.get("rat")) >= (max(1, sum(1 for v in dom_stats.values() if "rat" in v)) + 1) // 2
    core_str = "(p_a * v0) / (1.0 + p_b * v0)" if use_rat else "p_a * tanh(p_b * v0)"
    for fid, m_list, is_even in (("shared_0", odd_m, False), ("shared_1", even_m, True)):
        if m_list:
            m_s = sorted(m_list)
            hi = max(m[4] for m in m_s) > 2.15
            p_n = ["p_a", "p_b", "p_g", "p_m"] if hi else ["p_a", "p_b", "p_m"]
            hinge = ("+ p_g * maximum(v0 - 2.05, 0.0) " if is_even else "- p_g * (maximum(v0 - 2.05, 0.0) ** 2) ") if hi else ""
            shared_updates.append({"family_id": fid, "input_vars": ["v0", "v1"], "expression": f"{core_str} {hinge}+ {'p_m * v0 * (v1 ** 2)' if is_even else 'p_m * v0 * v1'}", "shared_param_names": p_n, "param_bounds": [b for b in b_list if b["param"] in set(p_n)], "member_domains": [m[1] for m in m_s], "gauge_anchor_domain": max(m_s, key=lambda m: (m[5], round(m[4], 2), -m[0]))[1]})
    for d_rec in domains_info:
        dom, st = str(d_rec["domain"]), dom_stats[str(d_rec["domain"])]
        kind = st["kind"]
        if not full_resynth and target_dom and dom != target_dom and dom in prior_dom_models and kind not in {"odd", "even", "override"}:
            continue
        if kind in {"odd", "even"}:
            fid = "shared_0" if kind == "odd" else "shared_1"
            dom_updates.append(mk_dom(dom, fid, f"loc_a * {fid}(loc_s * maximum({st['drv']}, 0.0), {st['diag']}) + loc_c", ("loc_s", "loc_a", "loc_c")))
        elif kind == "no_hinge_odd":
            nh_c = f"(p0 * maximum({st['drv']}, 0.0)) / (1.0 + p2 * maximum({st['drv']}, 0.0))" if use_rat else f"p0 * tanh(p2 * maximum({st['drv']}, 0.0))"
            dom_updates.append(mk_dom(dom, None, f"{nh_c} + p3 * maximum({st['drv']}, 0.0) * {st['diag']} + loc_c", ("p0", "p2", "p3", "loc_c")))
        elif kind == "override":
            drv, diag = st["drv"], st["diag"]
            base_r = f"loc_a * shared_0(loc_s * maximum({drv}, 0.0), {diag})" if odd_m else f"loc_a * (({core_str.replace('v0', f'(loc_s * maximum({drv}, 0.0))')}) + p_m * (loc_s * maximum({drv}, 0.0)) * {diag})"
            lps = ("loc_s", "loc_a", "loc_d", "loc_c") if odd_m else ("p_a", "p_b", "p_m", "loc_s", "loc_a", "loc_d", "loc_c")
            dom_updates.append(mk_dom(dom, "shared_0" if odd_m else None, f"{base_r} + loc_d * maximum({diag} - 0.15, 0.0) * ((loc_s * maximum({drv}, 0.0)) ** 2) + loc_c", lps))
        elif kind == "ctx_window":
            batches = st["batches"]
            if len(batches) == 1:
                g_hi = round(max(float(r[2]) for r in batches[0]["x_rows"]) + 0.25, 4)
                dom_updates.append(mk_dom(dom, None, "loc_a * ((p0 * maximum(x0, 0.0)) / (1.0 + p2 * maximum(x0, 0.0)) + p3 * x1) + loc_c", ("loc_a", "p0", "p2", "p3", "loc_c"), scope_guard_for_time_window("ctx_t", 0.0, g_hi)))
            else:
                dom_updates.append(mk_dom(dom, None, "loc_a * (((p0 + p1 * ctx_t) * maximum(x0, 0.0)) / (1.0 + p2 * maximum(x0, 0.0)) + (p3 + p4 * ctx_t) * x1) + loc_c", ("loc_a", "p0", "p1", "p2", "p3", "p4", "loc_c")))
        else:
            if st["n"] <= 4 and odd_m and st["r_odd"] <= 1.25 * st["tol"]:
                dom_updates.append(mk_dom(dom, "shared_0", f"loc_a * shared_0(loc_s * maximum({st['drv']}, 0.0), {st['diag']}) + loc_c", ("loc_s", "loc_a", "loc_c")))
            w_ex, s_ex = f"loc_a * sin(loc_w * maximum({st['drv']}, 0.0)) * exp(-0.22 * maximum({st['drv']}, 0.0)) + loc_b * {st['diag']} + loc_c", f"loc_a * maximum({st['drv']}, 0.0) * exp(-loc_k * maximum({st['drv']}, 0.0)) + loc_b * {st['diag']} + loc_c"
            for ex_c, p_nl in ((w_ex, "loc_w"), (s_ex, "loc_k")) if kind == "wave" else ((s_ex, "loc_k"), (w_ex, "loc_w")):
                dom_updates.append(mk_dom(dom, None, ex_c, ("loc_a", p_nl, "loc_b", "loc_c")))
    for family in shared_updates:
        fid = family["family_id"]
        for dom, model in prior_dom_models.items():
            if model.get("family_id") == fid and not any(d["domain"] == dom for d in dom_updates):
                dom_updates.append(mk_dom(dom, fid, model["expression"], model["local_param_names"], model["scope_guards"]))
        siblings = [d["domain"] for d in dom_updates if d.get("family_id") == fid and prior_dom_models.get(d["domain"], {}).get("family_id") == fid]
        family["member_domains"] = list(dict.fromkeys([*family["member_domains"], *siblings]))
    return {"scientific_rationale": f"Public-prefix synthesis for {public_context.get('arm', 'external')}.", "shared_model_updates": shared_updates, "domain_updates": dom_updates}
def make_u4_external_mock_response_fn() -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    def _mock(sandbox_dir: Path, public_context: dict[str, Any]) -> dict[str, Any]:
        assert {p.name for p in sandbox_dir.iterdir()} == {"public_context.json", "patch_schema.json", "instructions.txt"}
        disk_ctx = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        assert disk_ctx["lineage_id"] == public_context["lineage_id"]
        structured = _synthesize_public_u4_proposal(disk_ctx)
        assert bridge._matches_output_schema(structured, schema), "Mock response violated U4 external schema"
        n_obs = len(disk_ctx.get("public_observations") or ())
        return {"response": structured, "usage": {"prompt_tokens": 900 + 45 * n_obs, "cached_tokens": 240 if n_obs > 2 else 0, "completion_tokens": 190}}
    return _mock
def _domain_batches_pass(state: U4MemoryArchiveState, dom: str, batches: Sequence[WorldObservation], *, margin: float = 1.05) -> tuple[bool, float]:
    worst = 0.0
    for b in batches:
        state.verify_count += 1
        det = state.predict_domain_detailed(dom, b.feature_names, b.x_rows)
        if det["status"] != "valid" or det["predictions"] is None:
            return False, float("inf")
        rmse = math.dist(det["predictions"], b.y_values) / math.sqrt(len(b.y_values)) if b.y_values else math.inf
        worst = max(worst, rmse / b.tolerance)
        if not math.isfinite(rmse) or worst > margin:
            return False, worst
    return True, worst
def _try_zero_call_archive_reuse(state: U4MemoryArchiveState, obs: WorldObservation, prefix_by_dom: Mapping[str, Sequence[WorldObservation]], *, allowed_bounds: Sequence[tuple[float, float]] | None = None) -> tuple[bool, U4MemoryArchiveState, str]:
    dom, dom_batches, tol = obs.domain, list(prefix_by_dom.get(obs.domain) or (obs,)), max(float(obs.tolerance), 1e-6)
    x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in dom_batches])
    if x_all.shape[1] == 2 and (float(np.std(x_all[:, 1])) < 1e-6 or float(np.std(x_all[:, 0])) < 1e-6):
        return False, state, "ambiguous_zero_variance_secondary_feature"
    if dom in state.domain_models:
        with state.counted_trial() as t_inc:
            if len(dom_batches) > 1 and t_inc.domain_models[dom].get("family_id"):
                t_inc.calibrate_on_observation(WorldObservation(obs.evidence_id, obs.step_index, dom, obs.feature_names, tuple(r for b in dom_batches for r in b.x_rows), tuple(y for b in dom_batches for y in b.y_values), min(float(b.tolerance) for b in dom_batches)), family_id=t_inc.domain_models[dom]["family_id"], allow_shared_freeze=True, allow_partial_pooling=False, allow_local_fallback=False, max_nfev=50, commit=True, compute_support=False)
            if _domain_batches_pass(t_inc, dom, dom_batches, margin=1.0)[0]:
                return True, t_inc, "incumbent_reuse"
    for arch in reversed(state.archived_models):
        if arch.get("kind") == "domain" and arch.get("domain") == dom and tuple(arch.get("feature_names") or ()) == obs.feature_names:
            with state.counted_trial() as t_a:
                t_a.set_domain_model(dom, feature_names=obs.feature_names, expression=arch["expression"], family_id=arch.get("family_id"), local_param_names=arch.get("local_param_names") or (), local_params=arch.get("local_params"), param_bounds=arch.get("param_bounds"), scope_guards=arch.get("scope_guards"))
                if _domain_batches_pass(t_a, dom, dom_batches, margin=1.0)[0]:
                    return True, t_a, "archived_reemergence_reuse"
    if not state.shared_models: return False, state, "empty_shared_archive"
    comb = WorldObservation(obs.evidence_id, obs.step_index, dom, obs.feature_names, tuple(r for b in dom_batches for r in b.x_rows), tuple(y for b in dom_batches for y in b.y_values), min(float(b.tolerance) for b in dom_batches))
    passing: list[tuple[float, str, U4MemoryArchiveState]] = []
    for fid in sorted(state.shared_models):
        if not (state.shared_models[fid].get("member_domains") or ()):
            continue
        with state.counted_trial() as t_f:
            cal = t_f.calibrate_on_observation(comb, family_id=fid, allow_shared_freeze=True, allow_partial_pooling=True, allow_local_fallback=False, max_nfev=50, commit=True, compute_support=(len(comb.x_rows) <= 4))
            supp: ParameterSupportSummary | None = cal.get("support_summary")
            if cal["ok"] and float(cal["rmse"]) <= tol and not (supp is not None and any(v == "unidentified" for v in supp.identifiability_status.values()) and len(comb.x_rows) <= 4) and _domain_batches_pass(t_f, dom, dom_batches, margin=1.02)[0]:
                passing.append((float(cal["rmse"]), fid, t_f))
    if not passing: return False, state, "no_passing_shared_candidate"
    passing.sort(key=lambda it: (it[0], it[1]))
    best_rmse, win_fid, best_t = passing[0]
    best_t.fit_count, best_t.verify_count, best_t.cpu_ms = state.fit_count, state.verify_count, state.cpu_ms
    if len(passing) == 1:
        return (True, best_t, "shared_archive_reuse") if (len(comb.x_rows) >= 3 and (len(state.shared_models[win_fid].get("member_domains") or ()) >= 2 or best_rmse <= 0.65 * tol)) else (False, state, "single_candidate_insufficient_corroboration")
    bnds = list(allowed_bounds) if allowed_bounds is not None else [(float(np.min(x_all[:, j])), float(np.max(x_all[:, j])) * 2.0 + 0.5) for j in range(x_all.shape[1])]
    q_grid = np.column_stack([np.linspace(lo, min(hi, lo + 4.5), 16) for lo, hi in bnds])
    p0 = best_t.predict_domain(dom, obs.feature_names, q_grid)
    for _, _, alt_t in passing[1:]:
        pa = alt_t.predict_domain(dom, obs.feature_names, q_grid)
        if p0 is not None and pa is not None and float(np.max(np.abs(p0 - pa))) > 2.0 * tol:
            return False, state, "competing_shared_disagreement"
    return True, best_t, "shared_archive_reuse"
def _maybe_active_query_disambiguate(oracle: U4ActiveQueryOracle, obs: WorldObservation, prefix_by_dom: dict[str, list[WorldObservation]], aq_stats: dict[str, int], *, max_queries_allowed: int, points_per_query: int = 4, force_high_regime: bool = False) -> bool:
    if aq_stats["attempts"] >= max_queries_allowed or obs.domain not in oracle.allowed_domains():
        return False
    batches = prefix_by_dom.get(obs.domain) or [obs]
    x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches])
    if x_all.shape[1] < 2 or not (float(np.std(x_all[:, 1])) < 1e-6 or float(np.std(x_all[:, 0])) < 1e-6 or force_high_regime):
        return False
    drv_col, diag_col = ((1, 0) if (float(np.std(x_all[:, 0])) < 1e-6 or (float(np.min(x_all[:, 0])) < -0.05 and float(np.min(x_all[:, 1])) >= 0.0)) else (0, 1))
    bounds = oracle.allowed_bounds(obs.domain)
    n_pts = min(int(points_per_query), int(oracle.max_points_per_call) if oracle.max_points_per_call is not None else int(points_per_query))
    if n_pts <= 0:
        return False
    alphas, z_fracs = np.linspace(0.42, 0.76, max(n_pts, 2))[:n_pts], (-0.38, 0.12, 0.40, -0.10, 0.28, -0.26, 0.44, -0.44)
    q_rows = [tuple(round(float(np.clip((lo + float(alphas[i]) * (hi - lo)) if c_i == drv_col else ((0.5 * (lo + hi) + z_fracs[i % len(z_fracs)] * (hi - lo)) if c_i == diag_col else 0.5 * (lo + hi)), lo + 1e-5, hi - 1e-5)), 6) for c_i, (lo, hi) in enumerate(bounds)) for i in range(n_pts)]
    aq_stats["attempts"], aq_stats["rows_requested"] = aq_stats["attempts"] + 1, aq_stats["rows_requested"] + len(q_rows)
    try:
        y_q = oracle(obs.domain, obs.feature_names, q_rows)
    except Exception:  # noqa: BLE001
        aq_stats["failed"] += 1
        return False
    aq_stats["succeeded"] += 1
    prefix_by_dom.setdefault(obs.domain, []).append(WorldObservation(f"{obs.evidence_id}__aq{aq_stats['succeeded']:02d}", obs.step_index, obs.domain, obs.feature_names, tuple(q_rows), tuple(float(v) for v in y_q), obs.tolerance))
    return True
def _apply_external_proposal(state: U4MemoryArchiveState, parsed: Mapping[str, Any], prefix_by_dom: Mapping[str, Sequence[WorldObservation]], *, reset_prior_state: bool = False) -> U4MemoryArchiveState:
    work = U4MemoryArchiveState(version=state.version) if reset_prior_state else state.clone()
    work.fit_count, work.verify_count, work.cpu_ms = state.fit_count, state.verify_count, state.cpu_ms
    try:
        domains = [d for d in parsed.get("domain_updates", ()) if d["domain"] in prefix_by_dom]
        revised = set()
        for family in parsed.get("shared_model_updates", ()):
            with work.counted_trial() as staged:
                try:
                    if _fit_proposed_family(staged, family, domains, prefix_by_dom):
                        work = staged
                        revised.add(family["family_id"])
                except _PROPOSAL_ERRORS:
                    pass
        rejected = {f["family_id"] for f in parsed.get("shared_model_updates", ())} - revised
        for dom in dict.fromkeys(d["domain"] for d in domains):
            items = [d for d in domains if d["domain"] == dom and d.get("family_id") not in rejected and (not d.get("family_id") or d["family_id"] in work.shared_models)]
            _fit_domain_candidates(work, dom, items, prefix_by_dom[dom], revised)
    except _PROPOSAL_ERRORS:
        pass
    if reset_prior_state and (not work.domain_models or state.domain_models.keys() - work.domain_models.keys()):
        state.fit_count, state.verify_count, state.cpu_ms = work.fit_count, work.verify_count, work.cpu_ms
        return state
    return work
_PROPOSAL_ERRORS = (SyntaxError, ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError)
def _fit_proposed_family(work, sh_raw, domains, prefix_by_dom):
    fid, in_vars, sh_expr = str(sh_raw["family_id"]), [str(v) for v in (sh_raw.get("input_vars") or ("v0", "v1"))], str(sh_raw["expression"]).strip()
    sh_pnames, sh_bnds = [str(p) for p in (sh_raw.get("shared_param_names") or ())], {**_DEFAULT_BOUNDS, **_norm_bounds_dict(sh_raw.get("param_bounds"))}
    members = [str(d) for d in (sh_raw.get("member_domains") or ()) if str(d) in prefix_by_dom]
    if not members: return False
    prev_fam, req_anc = work.shared_models.get(fid), str(sh_raw.get("gauge_anchor_domain") or "")
    expr_by_d, lps_by_d, ds_by_d, local_bounds, guards = {}, {}, {}, {}, {}
    for m_dom in members:
        mb = list(prefix_by_dom[m_dom])
        ds_by_d[m_dom], xm = mb, np.vstack([np.asarray(b.x_rows, dtype=float) for b in mb])
        cand_u = next((u for u in domains if u["domain"] == m_dom and u.get("family_id") == fid), None)
        if cand_u is not None:
            local_bounds[m_dom] = _norm_bounds_dict(cand_u.get("param_bounds"))
            guards[m_dom] = cand_u.get("scope_guards") or []
            if guards[m_dom]:
                scoped = []
                for batch in mb:
                    mask = evaluate_scope_guard_mask(guards[m_dom], batch.feature_names, np.asarray(batch.x_rows))
                    if np.any(mask):
                        scoped.append(replace(batch, x_rows=tuple(r for r, keep in zip(batch.x_rows, mask) if keep), y_values=tuple(y for y, keep in zip(batch.y_values, mask) if keep)))
                if not scoped:
                    return False
                ds_by_d[m_dom] = scoped
            expr_by_d[m_dom], lps_by_d[m_dom] = str(cand_u["expression"]), tuple(str(p) for p in (cand_u.get("local_param_names") or ()))
        else:
            fn = mb[0].feature_names
            d_c, z_c = (fn[1], fn[0]) if (len(fn) >= 2 and float(np.min(xm[:, 0])) < -0.05 and float(np.min(xm[:, 1])) >= 0.0) else (fn[0], fn[1] if len(fn) >= 2 else fn[0])
            expr_by_d[m_dom], lps_by_d[m_dom] = f"loc_a * {fid}(loc_s * maximum({d_c}, 0.0), {z_c}) + loc_c", ("loc_s", "loc_a", "loc_c")
    anchor = req_anc if req_anc in ds_by_d else members[0]
    prev_sh = (prev_fam or {}).get("shared_params") or {}
    sh_init = {"p_a": 4.2, "p_b": 1.10, "p_g": 0.65, "p_m": 1.0, **(prev_sh if float(prev_sh.get("p_a", 0.0)) > 1.0 else {})}
    registry = {**work.shared_models, fid: {"expression": sh_expr, "input_vars": in_vars}}
    _expand_shared_calls(sh_expr, registry)
    expanded = {md: _expand_shared_calls(ex, registry) for md, ex in expr_by_d.items()}
    loc_init = {md: {"loc_s": 1.0, "loc_a": oa, "loc_c": oc} for md in members for oa, oc in [_ols_affine_init(expanded[md], ds_by_d[md][0].feature_names, np.vstack([np.asarray(b.x_rows, dtype=float) for b in ds_by_d[md]]), np.concatenate([np.asarray(b.y_values, dtype=float) for b in ds_by_d[md]]), sh_init)]}
    lo, hi = local_bounds.get(anchor, {}).get("loc_a", _DEFAULT_BOUNDS["loc_a"])
    anc_pin = {"loc_a": float(np.clip(math.copysign(1., loc_init[anchor]["loc_a"]), -math.inf if lo is None else lo, math.inf if hi is None else hi))} if "loc_a" in lps_by_d[anchor] else None
    j_res = work.fit_joint_family(fid, ds_by_d, expression_by_domain=expanded, shared_params=sh_pnames, local_params_by_domain=lps_by_d, param_bounds=sh_bnds, local_param_bounds_by_domain=local_bounds, param_init=sh_init, local_param_init_by_domain=loc_init, gauge_anchor_domain=anchor, anchor_local_values=anc_pin, max_nfev=95, commit=False)
    if not j_res["ok"]: return False
    work.register_shared_model(fid, expression=sh_expr, input_vars=in_vars, shared_param_names=sh_pnames, shared_params=j_res["shared_params"], param_bounds=sh_bnds, prior_mean=j_res["shared_params"], prior_precision_sqrt=j_res["prior_precision_sqrt"], support_summary=j_res["support_summary"], member_domains=members, gauge_anchor_domain=anchor)
    work.shared_models[fid]["core_domains"] = list(members)
    for md in members:
        work.set_domain_model(md, feature_names=ds_by_d[md][0].feature_names, expression=expr_by_d[md], family_id=fid, local_param_names=lps_by_d[md], local_params=j_res["local_params_by_domain"][md], param_bounds={**sh_bnds, **local_bounds.get(md, {})}, scope_guards=guards.get(md), support_summary=j_res["support_summary"])
    direct = set((prev_fam or {}).get("member_domains", ())) | set(members)
    siblings = set(direct)
    for dom, model in work.domain_models.items():
        branches = model.get("scoped_branches") or [model]
        dependencies = {b.get("family_id") for b in branches}
        if fid in dependencies: direct.add(dom)
        for branch in branches:
            _expand_shared_calls(branch["expression"], work.shared_models, dependencies=dependencies)
        if fid in dependencies: siblings.add(dom)
    for dom in siblings:
        if dom not in work.domain_models or not prefix_by_dom.get(dom): return False
        if not _domain_batches_pass(work, dom, prefix_by_dom[dom] if prev_fam or dom not in members else ds_by_d[dom], margin=1.0)[0]: return False
    work.shared_models[fid]["member_domains"] = sorted(direct)
    return True
def _fit_domain_candidates(work, dom, cand_list, batches, revised_families):
    cur_fid = (work.domain_models.get(dom) or {}).get("family_id")
    ok_curr, ratio_curr = _domain_batches_pass(work, dom, batches, margin=1.05) if dom in work.domain_models else (False, float("inf"))
    if ok_curr and all(c.get("family_id") == cur_fid and not c.get("scope_guards") for c in cand_list) and not (cur_fid in revised_families and any("loc_d" in (c.get("local_param_names") or ()) for c in cand_list)):
        return
    fnames, x_all, y_all = batches[0].feature_names, np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches]), np.concatenate([np.asarray(b.y_values, dtype=float) for b in batches])
    sigma_d, best_cand = float(np.median([compute_observation_noise_scale(b) for b in batches])), None
    for c_item in cand_list:
        try:
            c_fid, raw_ex, guards = c_item.get("family_id"), str(c_item["expression"]).strip(), list(c_item.get("scope_guards") or ())
            expanded = _expand_shared_calls(raw_ex, work.shared_models)
            mg = evaluate_scope_guard_mask(guards, fnames, x_all) if guards else None
            if mg is not None and not np.any(mg):
                continue
            x_f, y_f = (x_all[mg], y_all[mg]) if (mg is not None and np.any(mg)) else (x_all, y_all)
            lps, bnds = tuple(str(p) for p in (c_item.get("local_param_names") or ())), {**_DEFAULT_BOUNDS, **_norm_bounds_dict(c_item.get("param_bounds"))}
            frz_sh = {k: float(v) for k, v in (work.shared_models[str(c_fid)].get("shared_params") or {}).items() if k in set(extract_basis_variables([expanded])) and k not in set(lps)} if (c_fid and str(c_fid) in work.shared_models) else {}
            oa, oc = _ols_affine_init(expanded, fnames, x_f, y_f, {**frz_sh, "loc_d": 0.0})
            fit = fit_symbolic_regularized(expression=expanded, feature_names=fnames, x_rows=x_f, y_values=y_f, param_names=(*frz_sh.keys(), *lps), param_bounds=bnds, param_init={**frz_sh, "loc_s": 1.0, "loc_a": oa, "loc_c": oc, "loc_d": 2.5 if float(np.mean(y_f)) > 0 else -2.5}, frozen_params=frz_sh or None, noise_sigma=sigma_d, max_nfev=75, compute_support_summary=False)
        except _PROPOSAL_ERRORS:
            continue
        work.fit_count, work.cpu_ms = work.fit_count + 1, work.cpu_ms + float(fit.get("fit_cpu_ms", 0.0))
        if fit["ok"] and (best_cand is None or float(fit["rmse"]) < best_cand[0]):
            best_cand = (float(fit["rmse"]), c_item, fit)
    if best_cand is not None:
        rmse_b, win_c, win_fit = best_cand
        if not ok_curr or (win_c.get("family_id") in revised_families) or (rmse_b / max(min(float(b.tolerance) for b in batches), 1e-6)) < ratio_curr:
            lps = tuple(str(p) for p in (win_c.get("local_param_names") or ()))
            work.set_domain_model(dom, feature_names=fnames, expression=str(win_c["expression"]), family_id=win_c.get("family_id"), local_param_names=lps, local_params={k: float(win_fit["params"][k]) for k in lps if k in win_fit["params"]}, param_bounds={**_DEFAULT_BOUNDS, **_norm_bounds_dict(win_c.get("param_bounds"))}, scope_guards=win_c.get("scope_guards") or (), support_summary=win_fit["support_summary"], append_scoped_branch=str(win_c.get("scope_mode", "replace")) == "append_branch")
def _build_u4_public_context(*, arm: str, lineage_id: str, prefix_by_dom: Mapping[str, Sequence[WorldObservation]], state: U4MemoryArchiveState, step_index: int, focus_domain: str | None, remaining_calls: int, full_prefix_resynthesis: bool, refine_round: int = 0) -> dict[str, Any]:
    obs_domains, chronological, residuals = [], [], []
    for dom in sorted(prefix_by_dom):
        batches, b_dicts = prefix_by_dom[dom], []
        for o in batches:
            if o.noise_std_hint is not None or int(o.step_index) > int(step_index):
                raise AssertionError(f"Zero-leakage/causal violation on {o.evidence_id}")
            item = {"evidence_id": o.evidence_id, "step_index": int(o.step_index), "domain": o.domain, "feature_names": list(o.feature_names), "n_rows": len(o.x_rows), "x_rows": [[round(float(v), 8) for v in r] for r in o.x_rows], "y_values": [round(float(v), 8) for v in o.y_values], "tolerance": float(o.tolerance)}
            b_dicts.append(item)
            chronological.append(item)
            det = state.predict_domain_detailed(dom, o.feature_names, o.x_rows)
            rv = float(np.sqrt(np.mean((det["predictions"] - np.asarray(o.y_values, dtype=float)) ** 2))) if det["status"] == "valid" and det["predictions"] is not None else None
            residuals.append({"evidence_id": o.evidence_id, "domain": dom, "rmse": round(rv, 6) if rv is not None and math.isfinite(rv) else None, "tolerance": float(o.tolerance), "passed": bool(rv is not None and rv <= float(o.tolerance))})
        obs_domains.append({"domain": dom, "feature_names": list(batches[0].feature_names), "batches": b_dicts})
    return {"schema_version": "u4_external_public_context_v1", "arm": arm, "lineage_id": lineage_id, "step_index": int(step_index), "focus_domain": focus_domain, "refine_round": int(refine_round), "remaining_calls": int(remaining_calls), "full_prefix_resynthesis": bool(full_prefix_resynthesis), "archive_state": None if full_prefix_resynthesis else state.to_dict(), "residual_diagnostics": residuals, "observed_domains": obs_domains, "public_observations": sorted(chronological, key=lambda r: (int(r["step_index"]), str(r["evidence_id"])))}
def exact_mean(values):
    values = [Fraction(str(v)) for v in values]
    return str(sum(values) / len(values)) if values else None
def probe_batch(probes, predict, score, version, digest):
    frozen = []
    for probe in probes:
        det = predict(probe)
        values = None if det["predictions"] is None else np.array(det["predictions"], copy=True)
        pred_digest = prediction_digest(det.get("execution_status", det["status"]), values)
        frozen.append((probe, values, det["status"], det.get("error_message", ""), pred_digest))
    records = []
    for probe, values, status, error, pred_digest in frozen:
        records.append({"probe_id": probe.probe_id, "domain": probe.domain, "probe_kind": probe.probe_kind,
                        "prediction_status": status, "prediction_digest": pred_digest, "producing_state_version": int(version), "producing_state_digest": digest,
                        **score(values, probe, status=status, error_message=error)})
    return records
def probe_utility(records):
    return sum(p["utility"] for p in records) / len(records) if records else None
def _evaluate_probes_readonly(state: U4MemoryArchiveState, probes: Sequence[EvaluationProbe], *, check_digest: bool = True) -> dict[str, Any]:
    digest = state.state_digest()
    records = probe_batch(probes, lambda p: state.predict_domain_detailed(p.domain, p.feature_names, p.x_rows),
                          score_u4_predictions_on_probe, state.version, digest)
    if check_digest and state.state_digest() != digest: raise AssertionError("Read-only probe evaluation mutated U4MemoryArchiveState!")
    return {"utility": probe_utility(records), "probes": records, "producing_state_digest": digest,
            "engine_error_count": sum(p["classification"] == "engine_contract_error" for p in records),
            "scientific_abstention_count": sum(p["classification"] == "scientific_abstention" for p in records)}
def _evaluate_nested_calibration_readonly(state: U4MemoryArchiveState, spec: U4LineageSpec) -> dict[str, Any]:
    pre_dig = state.state_digest()
    def score(task, n):
        with state.counted_trial() as trial:
            trial.calibrate_on_observation(task.calibration_by_n[n], max_nfev=80, compute_support=False)
            trial.verify_count += len(task.probes)
        return _evaluate_probes_readonly(trial, task.probes, check_digest=False)
    curve = nested_calibration_curve(spec, score)
    if state.state_digest() != pre_dig: raise AssertionError("Nested calibration mutated frozen U4MemoryArchiveState!")
    return curve
def nested_calibration_curve(spec, score):
    per_task, errors, abstentions = {}, 0, 0
    for task in spec.nested_calibration_tasks:
        values = per_task[task.task_id] = {}
        for n in U4_NESTED_CAL_SIZES:
            result = score(task, n)
            values[str(n)] = float(result["utility"] or 0.0)
            errors += result["engine_error_count"]
            abstentions += result["scientific_abstention_count"]
    def means(tasks, default=None):
        return {str(n): round(float(np.mean([per_task[t][str(n)] for t in tasks])), 6) if tasks else default for n in U4_NESTED_CAL_SIZES}
    good = [t for t in per_task if spec.private_truth.nested_task_roles.get(t) == "good_prior"]
    by_n = means(per_task, 0.0)
    return {"by_n_cal": by_n, "utilities_by_n": dict(by_n), "good_prior_by_n_cal": means(good), "bad_prior_by_n_cal": means([t for t in per_task if t not in good]),
            "per_task": per_task, "state_digest_unchanged": True, "engine_error_count": errors, "scientific_abstention_count": abstentions}
def _compute_selective_propagation_metrics(spec: U4LineageSpec, term_probes_scored: Sequence[Mapping[str, Any]], ep_probe_records: Sequence[tuple[int, Sequence[Mapping[str, Any]]]]) -> dict[str, float | None]:
    roles, sent_ep = spec.private_truth.domain_roles, int(spec.private_truth.sentinel_episode_index)
    mean_r = lambda rset: (round(float(np.mean(vs)), 6) if (vs := [float(p["utility"]) for p in term_probes_scored if roles.get(str(p["domain"])) in rset]) else None)
    pre_b = [float(p["utility"]) for ep_i, pl in ep_probe_records if ep_i < sent_ep for p in pl if roles.get(str(p["domain"])) == "family_b_control" and p["probe_kind"] == "limiting_case"]
    post_b = [float(p["utility"]) for ep_i, pl in ep_probe_records if ep_i >= sent_ep for p in pl if roles.get(str(p["domain"])) == "family_b_control" and p["probe_kind"] == "limiting_case"]
    if pre_b and post_b:
        b_deg = round(max(0.0, float(np.mean(pre_b)) - float(np.mean(post_b))), 6)
    else:
        b_deg = round(1.0 - value, 6) if (value := mean_r({"family_b_control"})) is not None else 0.0
    return {"family_a_high_utility": mean_r({"family_a_shared", "family_a_sentinel", "family_a_relift", "wormhole_scaled_permuted"}), "family_b_degradation": b_deg, "local_exception_utility": mean_r({"family_a_local_exception"}), "retro_relift_utility": mean_r({"family_a_relift"}), "underdetermined_utility": mean_r({"underdetermined"})}
def _select_offline_active_query_domains(prefix_by_dom: Mapping[str, Sequence[WorldObservation]]) -> list[str]:
    zero_z, sparse_d, even_low, even_has_hi = [], [], [], False
    for d_id in sorted(prefix_by_dom):
        bs = prefix_by_dom[d_id]
        if len(bs[0].feature_names) != 2:
            continue
        x_d, y_d, tol = np.vstack([np.asarray(b.x_rows, dtype=float) for b in bs]), np.concatenate([np.asarray(b.y_values, dtype=float) for b in bs]), float(bs[0].tolerance)
        if float(np.std(x_d[:, 0])) < 1e-6 or float(np.std(x_d[:, 1])) < 1e-6:
            zero_z.append(d_id)
        elif len(x_d) <= 4:
            sparse_d.append(d_id)
        else:
            drv_i, diag_i = (1, 0) if (float(np.min(x_d[:, 0])) < -0.05 and float(np.min(x_d[:, 1])) >= 0.0) else (0, 1)
            u_p, z_c = np.maximum(x_d[:, drv_i], 0.0), x_d[:, diag_i]
            m1, m2 = np.column_stack([u_p / (1.0 + u_p), u_p * z_c, np.ones_like(y_d)]), np.column_stack([u_p / (1.0 + u_p), u_p * (z_c ** 2), np.ones_like(y_d)])
            r1, r2 = float(np.sqrt(np.mean((y_d - m1 @ np.linalg.lstsq(m1, y_d, rcond=None)[0]) ** 2))), float(np.sqrt(np.mean((y_d - m2 @ np.linalg.lstsq(m2, y_d, rcond=None)[0]) ** 2)))
            if r2 < 1.65 * tol and r2 + 0.1 * tol < r1:
                even_has_hi = even_has_hi or float(np.max(u_p)) > 2.15
                if float(np.max(u_p)) <= 2.15:
                    even_low.append(d_id)
    return [*zero_z, *sparse_d, *(even_low[:2] if not even_has_hi else ())]
def run_u4_external_stream(spec: U4LineageSpec, arm: str, *, protocol: dict[str, Any] | Mapping[str, Any] | None = None, out_dir: Path | None = None, transport: str = "mock", model: str = "gpt-6.2-astra", reasoning_effort: str = "high", timeout_seconds: float = 1200.0, max_calls_per_lineage: int = 24, max_retries: int = 1, use_bwrap_isolation: bool = True, mock_response_fn: Any = None, account_name: str | None = None) -> dict[str, Any]:
    if arm not in U4_EXTERNAL_ARMS: raise ValueError(f"Unknown U4 external arm {arm!r}")
    assert_u4_zero_leakage(spec)
    proto = dict(protocol or {})
    b_sub = {**(proto.get("budget") or {}), **proto}
    eff_transport = str(proto.get("transport_mode", proto.get("transport", transport)))
    if eff_transport not in {"zero_token", "mock", "live"}: raise ValueError(f"Unsupported transport={eff_transport!r}")
    from run_u4_empowered_dialectical_benchmark import _stream_account, _account_env_context, _disk_pause, _isolation_failed, _attempts_left
    account_name = _stream_account(account_name, eff_transport, use_bwrap_isolation, proto)
    eff_model, eff_effort, eff_timeout = str(proto.get("model", model)), str(proto.get("reasoning_effort", reasoning_effort)), float(proto.get("timeout_seconds", timeout_seconds))
    eff_max_calls = max(0, int(proto.get("max_calls_per_lineage", b_sub.get("max_calls_per_lineage", max_calls_per_lineage))))
    eff_retries = max(0, int(proto.get("max_retries", b_sub.get("max_retries", max_retries))))
    max_aq_calls = max(0, int(proto.get("max_active_queries_per_lineage", proto.get("max_active_queries", b_sub.get("max_active_queries_per_lineage", 6)))))
    gen_limit, step_limit = (int(b_sub.get("max_active_queries_per_generation", 2)), int(b_sub.get("max_active_queries_per_step", 1)))
    aq_pts = int(proto.get("active_query_points_per_call", b_sub.get("active_query_points_per_call", spec.oracle.max_points_per_call if spec.oracle.max_points_per_call is not None else 4)))
    is_online, t_stream_start = arm in U4_ONLINE_EXTERNAL_ARMS, time.process_time()
    temp_out = Path(tempfile.mkdtemp(prefix="hegel_u4_ext_out_")) if out_dir is None else None
    work_dir = Path(out_dir) if out_dir is not None else temp_out
    assert work_dir is not None
    stream_key, journal = f"{spec.lineage_id}__{arm}", U4CallJournal(work_dir, f"{spec.lineage_id}__{arm}")
    if paused := _disk_pause(work_dir, spec, arm, account_name, eff_transport, eff_max_calls, eff_retries): return paused
    run_id = hashlib.sha256(f"{proto.get('run_nonce', 'u4_default')}:{stream_key}:{eff_transport}".encode("utf-8")).hexdigest()[:16]
    oracle = spec.oracle.clone_budget_clean(causal_reveal=is_online)
    client = IsolatedU4ExternalGPTClient(arm=arm, model=eff_model, reasoning_effort=eff_effort, mode=eff_transport, run_id=run_id, journal=journal, forbidden_strings=u4_lineage_forbidden_strings(spec), timeout_seconds=eff_timeout, max_retries=eff_retries, mock_response_fn=mock_response_fn, use_bwrap_isolation=use_bwrap_isolation) if eff_transport in {"mock", "live"} else None
    state, prefix_by_dom, aq_stats = U4MemoryArchiveState(), {}, {"attempts": 0, "succeeded": 0, "failed": 0, "rows_requested": 0}
    episode_timeline, ep_probe_records, best_regime_u = [], [], {}
    max_forgetting_drop, total_eng_errors, total_abstentions, status = 0.0, 0, 0, "completed"
    saved = {r.evidence_id: r for r in client.call_receipts} if client else {}
    calls_used = len(client.call_receipts) if client else 0
    def _propose_and_apply(tag: str, step: int, focus_d: str | None, full_r: bool, upto_ep: int | None, r_i: int = 0) -> None:
        nonlocal state, calls_used
        previous = saved.get(tag)
        if client and not previous:
            left = _attempts_left(client.call_receipts, eff_max_calls, eff_retries)
            if calls_used >= eff_max_calls or left <= 0: return
            client.max_retries = min(eff_retries, left - 1)
        before = previous.call_seq - 1 if previous else calls_used
        pub_ctx = _build_u4_public_context(arm=arm, lineage_id=spec.lineage_id, prefix_by_dom=prefix_by_dom, state=state, step_index=step, focus_domain=focus_d, remaining_calls=max(0, eff_max_calls - before), full_prefix_resynthesis=full_r, refine_round=r_i)
        if eff_transport == "zero_token":
            state = _apply_external_proposal(state, _synthesize_public_u4_proposal(pub_ctx), prefix_by_dom, reset_prior_state=full_r)
            return
        if previous:
            parts = [build_u4_external_instructions(arm), *(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) for obj in (build_u4_external_json_schema(), pub_ctx))]
            if hashlib.sha256("\0".join(parts).encode()).hexdigest() != previous.request_sha256 or previous.request_sha256 not in client._saved_responses_by_req:
                raise InfraExecutionPausedError("External resume request cannot be replayed", previous, None)
        parsed = client.invoke_u4_call(call_tag=tag, step_index=step, domain_tag=focus_d or "all_domains", public_context=pub_ctx, extra_forbidden_strings=u4_lineage_forbidden_strings(spec, upto_episode=upto_ep) if upto_ep is not None else ())
        calls_used = len(client.call_receipts)
        if any(_isolation_failed(r.to_dict(), eff_transport) for r in client.call_receipts):
            raise InfraExecutionPausedError("isolation_failure", client.call_receipts[-1], None)
        state = _apply_external_proposal(state, parsed, prefix_by_dom, reset_prior_state=full_r)
    try:
        with _account_env_context(account_name):
            if client and any(not r.usage_known or r.usage_unknown_attempt_count for r in client.call_receipts):
                raise InfraExecutionPausedError("unknown_usage_unbounded", client.call_receipts[-1], None)
            if is_online:
                generation_start = {}
                for ep in spec.episodes:
                    start = generation_start.setdefault(ep.generation_index, aq_stats["attempts"])
                    cap = min(max_aq_calls, start + gen_limit, aq_stats["attempts"] + step_limit)
                    fits_b, ver_b, aq_b = state.fit_count, state.verify_count, aq_stats["attempts"]
                    obs_step, f_obs = int(ep.observations[-1].step_index), ep.observations[-1]
                    for o in ep.observations:
                        oracle.reveal_observation(o)
                        prefix_by_dom.setdefault(o.domain, []).append(o)
                    bnds_d = oracle.allowed_bounds(f_obs.domain) if f_obs.domain in oracle.allowed_domains() else None
                    need_hi = len(f_obs.x_rows) <= 4 or (bool(state.shared_models) and len(f_obs.feature_names) == 2 and float(np.max(np.asarray(f_obs.x_rows, dtype=float))) < 1.5)
                    if arm in {"Strong_Online_MemoryArchive", "Online_PrefixFullHistory"}:
                        ok_z, st_z, reason = _try_zero_call_archive_reuse(state, f_obs, prefix_by_dom, allowed_bounds=bnds_d)
                        if not ok_z and _maybe_active_query_disambiguate(oracle, f_obs, prefix_by_dom, aq_stats, max_queries_allowed=cap, points_per_query=aq_pts, force_high_regime=need_hi or reason == "competing_shared_disagreement"):
                            ok_z, st_z, reason = _try_zero_call_archive_reuse(state, f_obs, prefix_by_dom, allowed_bounds=bnds_d)
                        if ok_z:
                            state = st_z
                        else:
                            full_r = arm == "Online_PrefixFullHistory"
                            _propose_and_apply(f"{f_obs.evidence_id}", obs_step, None if full_r else f_obs.domain, full_r, ep.episode_index)
                    elif not (ok_z := _domain_batches_pass(state, f_obs.domain, prefix_by_dom[f_obs.domain], margin=1.0)[0]):
                        _maybe_active_query_disambiguate(oracle, f_obs, prefix_by_dom, aq_stats, max_queries_allowed=cap, points_per_query=aq_pts, force_high_regime=need_hi)
                        for r_i in range(1 if eff_transport == "zero_token" else 2):
                            _propose_and_apply(f"{f_obs.evidence_id}_r{r_i}", obs_step, f_obs.domain, False, ep.episode_index, r_i)
                            if all(_domain_batches_pass(state, d, bs, margin=1.0)[0] for d, bs in prefix_by_dom.items()):
                                break
                    calls_ep = sum(r.evidence_id == f_obs.evidence_id or r.evidence_id.startswith(f_obs.evidence_id + "_r") for r in client.call_receipts) if client else 0
                    step_valid = _domain_batches_pass(state, f_obs.domain, ep.observations, margin=1.0)[0]
                    state.version += 1
                    scored = _evaluate_probes_readonly(state, (*ep.eval_probes, *ep.retention_probes), check_digest=False)
                    all_ep_pr = scored["probes"]
                    total_eng_errors += scored["engine_error_count"]
                    total_abstentions += scored["scientific_abstention_count"]
                    ep_probe_records.append((ep.episode_index, all_ep_pr))
                    for pr_it in all_ep_pr:
                        rk, uc = (str(pr_it["domain"]), str(pr_it["probe_kind"])), float(pr_it["utility"])
                        if rk in best_regime_u:
                            max_forgetting_drop = max(max_forgetting_drop, best_regime_u[rk] - uc)
                        best_regime_u[rk] = max(best_regime_u.get(rk, 0.0), uc)
                    episode_timeline.append({"episode_index": int(ep.episode_index), "generation_index": int(ep.generation_index), "domain": f_obs.domain, "prediction_time_step": obs_step * 4 + 2, "observation_time_step": obs_step * 4, "revision_time_step": obs_step * 4 + 1, **episode_prediction_digests(all_ep_pr), "producing_state_version": state.version, "state_version": int(state.version), "scoring_time_step": obs_step * 4 + 3, "producing_state_digest": scored["producing_state_digest"], "state_digest": scored["producing_state_digest"], "episode_utility": probe_utility(all_ep_pr[:len(ep.eval_probes)]), "retention_utility": probe_utility(all_ep_pr[len(ep.eval_probes):]), "step_valid": step_valid, "zero_call_gate_passed": bool(ok_z), "zero_call_closed": bool(calls_ep == 0 and step_valid and ok_z), "llm_calls_in_episode": int(calls_ep), "active_queries_in_episode": int(aq_stats["attempts"] - aq_b), "fits_in_episode": int(state.fit_count - fits_b), "verifications_in_episode": int(state.verify_count - ver_b)})
            else:
                all_pub = spec.public_observations()
                for o in all_pub:
                    prefix_by_dom.setdefault(o.domain, []).append(o)
                for q_dom in _select_offline_active_query_domains(prefix_by_dom):
                    _maybe_active_query_disambiguate(oracle, prefix_by_dom[q_dom][-1], prefix_by_dom, aq_stats, max_queries_allowed=min(max_aq_calls, gen_limit, step_limit), points_per_query=aq_pts, force_high_regime=True)
                _propose_and_apply(f"{spec.lineage_id}__{arm}__batch", max((int(o.step_index) for o in all_pub), default=0), None, True, None)
                state.version = 1
    except InfraExecutionPausedError:
        status = "paused_cli_failure"
    finally:
        raw_receipts = [{**item["receipt"], "lineage_id": spec.lineage_id, "arm_label": arm} for item in journal.load_calls()]
        if temp_out is not None: shutil.rmtree(temp_out, ignore_errors=True)
    unk_count = sum(int(c.get("usage_unknown_attempt_count", 0) or 0) + (1 if not bool(c.get("usage_known", True)) and int(c.get("usage_unknown_attempt_count", 0) or 0) == 0 else 0) for c in raw_receipts)
    if out_dir is not None:
        uncommitted = journal.inspect_uncommitted_state()
        if uncommitted["unresolved_intents"] or uncommitted["orphaned_raw_attempts"]:
            unk_count = max(unk_count, 1)
    if any(_isolation_failed(r, eff_transport) for r in raw_receipts): status = "paused_isolation_failure"
    elif unk_count > 0:
        status = "paused_unknown_usage"
    call_ledger, tok_est = cost_policy.aggregate_call_usages(raw_receipts, deduplicate_uuid=True), estimate_serialized_prefix_tokens(o for bs in prefix_by_dom.values() for o in bs)
    non_llm_base = {"actual_prompt_tokens_sent": sum(r["prompt_tokens"] for r in raw_receipts), "fit_cpu_ms": state.cpu_ms, "fits": int(state.fit_count), "verifications": int(state.verify_count), "cpu_ms": round((time.process_time() - t_stream_start) * 1000.0, 3), "serialized_prefix_tokens": int(tok_est["approx_bpe_tokens"]), "serialized_prefix_token_details": tok_est, "active_query_attempts": int(aq_stats["attempts"]), "active_query_succeeded": int(aq_stats["succeeded"]), "active_query_failed": int(aq_stats["failed"]), "active_query_rows_requested": int(aq_stats["rows_requested"])}
    if status != "completed":
        return {"lineage_id": spec.lineage_id, "arm": arm, "is_online": is_online, "status": status, "assigned_account": account_name, "online_utility_mean_exact": None, "online_utility_mean": None, "terminal_utility": None, "historical_retention_mean": None, "forgetting_max_drop": None, "selective_propagation_metrics": None, "nested_calibration_curve": None, "episode_timeline": episode_timeline, "successful_zero_call_closure_rate": 0.0, "call_ledger": call_ledger, "non_llm_work": non_llm_base, "final_state_digest": state.state_digest(), "state_snapshot": state.to_dict(), "raw_call_receipts": raw_receipts, "engine_error_count": int(total_eng_errors), "scientific_abstention_count": int(total_abstentions), "unknown_usage_count": int(unk_count)}
    term_eval, nested_curve = _evaluate_probes_readonly(state, spec.terminal_probes), _evaluate_nested_calibration_readonly(state, spec)
    total_eng_errors += int(term_eval["engine_error_count"]) + int(nested_curve["engine_error_count"])
    total_abstentions += int(term_eval["scientific_abstention_count"]) + int(nested_curve["scientific_abstention_count"])
    sel_metrics = _compute_selective_propagation_metrics(spec, term_eval["probes"], ep_probe_records)
    ret_vals = [float(e["retention_utility"]) for e in episode_timeline if e["retention_utility"] is not None]
    zero_rate = round(sum(1 for e in episode_timeline if e["zero_call_closed"]) / len(episode_timeline), 6) if episode_timeline else 0.0
    mean = exact_mean(e["episode_utility"] for e in episode_timeline if e["episode_utility"] is not None)
    non_llm_base.update(fits=state.fit_count, verifications=state.verify_count, fit_cpu_ms=state.cpu_ms)
    non_llm_base["cpu_ms"] = round((time.process_time() - t_stream_start) * 1000.0, 3)
    return {"lineage_id": spec.lineage_id, "arm": arm, "is_online": is_online, "status": "engine_contract_error" if total_eng_errors > 0 else "completed", "assigned_account": account_name, "online_utility_mean_exact": mean, "online_utility_mean": round(float(Fraction(mean)), 6) if mean else None, "terminal_utility": term_eval["utility"], "historical_retention_mean": round(float(np.mean(ret_vals)), 6) if is_online and ret_vals else None, "forgetting_max_drop": round(float(max_forgetting_drop), 6) if is_online else None, "selective_propagation_metrics": sel_metrics, "nested_calibration_curve": nested_curve, "episode_timeline": episode_timeline, "successful_zero_call_closure_rate": zero_rate, "call_ledger": call_ledger, "non_llm_work": non_llm_base, "final_state_digest": state.state_digest(), "state_snapshot": state.to_dict(), "raw_call_receipts": raw_receipts, "engine_error_count": int(total_eng_errors), "scientific_abstention_count": int(total_abstentions), "unknown_usage_count": int(unk_count)}
__all__ = ["IsolatedU4ExternalGPTClient", "U4MemoryArchiveState", "U4_EXTERNAL_ARMS", "U4_ONLINE_EXTERNAL_ARMS", "build_u4_external_instructions", "build_u4_external_json_schema", "make_u4_external_mock_response_fn", "run_u4_external_stream", "score_u4_predictions_on_probe", "u4_lineage_forbidden_strings"]
