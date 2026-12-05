"""U4 external request format and bounded benchmark worker dispatch."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import cycle, islice, product
from multiprocessing import get_context
from typing import Any

import numpy as np

from hegel_machine.cognition import experiment_runtime
from hegel_machine.cognition.m11_theory_state import build_feature_env, evaluate_basis_term
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers


def strict_expression_valid_on_box(
    expression: str,
    feature_names: Sequence[str],
    x_mat: Any,
    params: Mapping[str, float],
    role_map: Mapping[str, str] | None = None,
    concept_registry: Mapping[str, Any] | None = None,
) -> bool:
    """Reject fits whose strict evaluation fails on training rows or their bounding-box corners."""
    try:
        arr = np.asarray(x_mat, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, len(feature_names))
        if arr.size == 0:
            return True
        d = arr.shape[1]
        lo, hi = np.min(arr, axis=0).copy(), np.max(arr, axis=0).copy()
        any_signed = bool(np.any(lo < 0.0))
        for j in range(d):
            span_j = max(float(hi[j] - lo[j]), abs(float(hi[j])), abs(float(lo[j])), 1e-6)
            if lo[j] < 0.0 or (not any_signed and len(arr) <= 4 and float(hi[j]) <= 1.25):
                lo[j], hi[j] = min(float(lo[j]) - 0.15 * span_j, -1.25), max(float(hi[j]) + 0.15 * span_j, 1.25)
            else:
                if lo[j] > 0.0:
                    lo[j] = 0.25 * float(lo[j])
                hi[j] = float(hi[j]) + 0.15 * span_j
        if d <= 4:
            corners = np.asarray(list(product(*((float(lo[j]), float(hi[j])) for j in range(d)))), dtype=float)
        else:
            corners = np.vstack([lo, hi])
        mid = 0.5 * (lo + hi)
        axis_slices = []
        for j in range(d):
            if hi[j] > lo[j]:
                grid = np.repeat(mid.reshape(1, -1), 257, axis=0)
                grid[:, j] = np.linspace(float(lo[j]), float(hi[j]), 257)
                axis_slices.append(grid)
        probe_x = np.vstack([arr, corners, *axis_slices]) if axis_slices else np.vstack([arr, corners])
        env = {**build_feature_env(tuple(feature_names), probe_x, dict(role_map) if role_map else None), **params}
        vals = np.asarray(
            np.broadcast_to(
                evaluate_basis_term(expression, env, strict=True, concept_registry=concept_registry),
                (probe_x.shape[0],),
            ),
            dtype=float,
        )
        return bool(np.all(np.isfinite(vals)))
    except Exception:  # noqa: BLE001
        return False


U4_DEFAULT_TIMEOUT_SECONDS: float = 2400.0
U4_CODEX_EXTRA_ARGS: tuple[str, ...] = (
    "--ignore-user-config", "-c", 'cli_auth_credentials_store="file"',
    "-c", "suppress_unstable_features_warning=true", "--disable", "multi_agent_v2",
)
_COMPACT_CONTEXT_VERSION = "u4_compact_refs_v1"
_COMPACT_PREFIX_CONTEXT_VERSION = "u5_compact_prefix_v2"
_SUPPORTED_WIRE_FORMAT_VERSIONS: frozenset[str] = frozenset(
    {_COMPACT_CONTEXT_VERSION, _COMPACT_PREFIX_CONTEXT_VERSION}
)
_U5_EXTERNAL_FRONT_AND_MIDDLE_KEYS: tuple[str, ...] = (
    "schema_version",
    "context_format_version",
    "arm",
    "lineage_id",
    "full_prefix_resynthesis",
    "public_observations",
    "observed_domains",
    "archive_state",
    "residual_diagnostics",
)
_U5_EXTERNAL_BACK_KEYS: tuple[str, ...] = (
    "focus_domain",
    "step_index",
    "refine_round",
    "remaining_calls",
)
_U5_EXTERNAL_KNOWN_KEYS: frozenset[str] = frozenset(
    (*_U5_EXTERNAL_FRONT_AND_MIDDLE_KEYS, *_U5_EXTERNAL_BACK_KEYS)
)


def build_u4_external_json_schema() -> dict[str, Any]:
    def obj(**properties):
        return {"type": "object", "additionalProperties": False,
                "required": list(properties), "properties": properties}

    def array(items):
        return {"type": "array", "items": items}

    string = {"type": "string"}
    nullable_number = {"type": ["number", "null"]}
    bounds = array(obj(param=string, low=nullable_number, high=nullable_number))
    guards = array(obj(field=string, op={"type": "string", "enum": ["<", "<=", ">", ">=", "=="]},
                       value={"type": "number"}))
    shared = obj(family_id=string, input_vars=array(string), expression=string,
                 shared_param_names=array(string), param_bounds=bounds,
                 member_domains=array(string), gauge_anchor_domain=string)
    domain = obj(domain=string, family_id={"type": ["string", "null"]}, expression=string,
                 local_param_names=array(string), param_bounds=bounds, scope_guards=guards,
                 scope_mode={"type": "string", "enum": ["replace", "append_branch"]})
    return obj(scientific_rationale=string, shared_model_updates=array(shared), domain_updates=array(domain))


def build_u4_external_instructions(arm: str) -> str:
    """Give each arm the same scientific task and transport instructions."""
    return (
        "You are in a strict zero-tool, read-only sandbox. Public observations are supplied in this request. "
        "Answer directly. Do NOT call tools, run shell commands or Python, read files, browse, or spawn subagents.\n"
        "Propose expression structure and declare free numeric parameters. The host fits parameters by bounded "
        "nonlinear least squares on the supplied public data. For a shared model, the host jointly fits shared "
        "parameters across declared member domains and fits domain-local parameters under the supplied bounds "
        "and gauge. Do NOT estimate fitted coefficients by hand.\n"
        "Use exact public feature names. The expression grammar allows + - * / ** and "
        "sin cos tanh exp log1p sqrt abs maximum minimum. A domain expression can call a declared shared model "
        "by family_id, passing arguments in the order of input_vars. Supply membership, bounds, and scope guards "
        "through the schema fields.\n"
        "Return one JSON object matching the supplied output schema with scientific_rationale, "
        "shared_model_updates, and domain_updates."
    )


def serialize_u4_external_payload(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def _validate_wire_format_version(wire_format_version: str) -> str:
    ver = str(wire_format_version)
    if ver not in _SUPPORTED_WIRE_FORMAT_VERSIONS:
        raise ValueError(
            f"Unsupported wire_format_version={wire_format_version!r} "
            f"(expected one of {sorted(_SUPPORTED_WIRE_FORMAT_VERSIONS)})"
        )
    return ver


def _sort_nested_external_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sort_nested_external_value(value[k]) for k in sorted(value.keys(), key=str)}
    if isinstance(value, (list, tuple)):
        return [_sort_nested_external_value(item) for item in value]
    return value


def _order_u5_external_top_keys(obj: Mapping[str, Any]) -> dict[str, Any]:
    extra = sorted((str(k) for k in obj.keys() if str(k) not in _U5_EXTERNAL_KNOWN_KEYS), key=str)
    ordered_keys = [
        *(k for k in _U5_EXTERNAL_FRONT_AND_MIDDLE_KEYS if k in obj),
        *extra,
        *(k for k in _U5_EXTERNAL_BACK_KEYS if k in obj),
    ]
    return {k: _sort_nested_external_value(obj[k]) for k in ordered_keys}


def serialize_u4_external_wire_payload(
    obj: Any,
    *,
    wire_format_version: str = _COMPACT_CONTEXT_VERSION,
) -> str:
    ver = _validate_wire_format_version(wire_format_version)
    if ver == _COMPACT_CONTEXT_VERSION or not isinstance(obj, Mapping):
        return serialize_u4_external_payload(obj)
    ordered = _order_u5_external_top_keys(obj)
    return json.dumps(ordered, separators=(",", ":"), sort_keys=False, ensure_ascii=False)


def _same_observation(first, second):
    # The live builder shares the same dict. A deserialized full context has two
    # copies; compare their JSON values exactly, including the sign of zero.
    return first is second or serialize_u4_external_payload(first) == serialize_u4_external_payload(second)


def _public_observations_by_id(ctx):
    by_id = {}
    for observation in ctx.get("public_observations", ()):
        evidence_id = observation["evidence_id"]
        if evidence_id in by_id and not _same_observation(by_id[evidence_id], observation):
            raise ValueError(f"Conflicting public observations for {evidence_id!r}")
        by_id[evidence_id] = observation
    return by_id


def project_u4_external_context_for_transport(
    public_context: Mapping[str, Any],
    *,
    wire_format_version: str = _COMPACT_CONTEXT_VERSION,
) -> dict[str, Any]:
    """Keep the chronological public data intact and encode the grouped view by ID."""
    ver = _validate_wire_format_version(wire_format_version)
    ctx = dict(public_context)
    existing_ver = ctx.get("context_format_version")
    if existing_ver in _SUPPORTED_WIRE_FORMAT_VERSIONS:
        ctx["context_format_version"] = ver
        return _order_u5_external_top_keys(ctx) if ver == _COMPACT_PREFIX_CONTEXT_VERSION else ctx
    by_id = _public_observations_by_id(ctx)
    if "observed_domains" in ctx:
        groups = []
        for domain in ctx["observed_domains"]:
            group = dict(domain)
            ids = []
            for batch in group.pop("batches"):
                evidence_id = batch["evidence_id"]
                if evidence_id not in by_id or not _same_observation(by_id[evidence_id], batch):
                    raise ValueError(f"Grouped batch differs from public observation {evidence_id!r}")
                ids.append(evidence_id)
            group["batch_evidence_ids"] = ids
            groups.append(group)
        ctx["observed_domains"] = groups
    ctx["context_format_version"] = ver
    return _order_u5_external_top_keys(ctx) if ver == _COMPACT_PREFIX_CONTEXT_VERSION else ctx


def expand_u4_external_context_refs(ctx: Mapping[str, Any]) -> dict[str, Any]:
    full = dict(ctx)
    if full.get("context_format_version") not in _SUPPORTED_WIRE_FORMAT_VERSIONS:
        return full
    del full["context_format_version"]
    by_id = _public_observations_by_id(full)
    if "observed_domains" in full:
        groups = []
        for domain in full["observed_domains"]:
            group = dict(domain)
            group["batches"] = [by_id[evidence_id] for evidence_id in group.pop("batch_evidence_ids")]
            groups.append(group)
        full["observed_domains"] = groups
    return full


def resolve_u4_worker_stagger_seconds(mode: str, effective_cap: int, requested: float | None = None) -> float:
    if requested is None:
        return 1.5 if mode == "live" and effective_cap > 1 else 0.0
    seconds = float(requested)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("worker_stagger_sec must be finite and non-negative")
    return seconds


def build_worker_cpu_groups(cap: int, *, live_io_bound: bool) -> list[tuple[int, ...]]:
    if cap <= 0:
        return []
    if not live_io_bound:
        return experiment_runtime.physical_cpu_groups(cap, cap)
    physical_count = min(cap, len(experiment_runtime.physical_worker_cpus()))
    groups = experiment_runtime.physical_cpu_groups(physical_count, physical_count)
    if len(groups) < cap:
        permitted = sorted(os.sched_getaffinity(0))
        assigned = {cpu for group in groups for cpu in group}
        siblings = [cpu for cpu in permitted if cpu not in assigned]
        groups.extend((cpu,) for cpu in siblings[:cap - len(groups)])
        groups.extend((cpu,) for cpu in islice(cycle(permitted), cap - len(groups)))
    return groups


def _initialize_worker_from_queue(assignments):
    experiment_runtime._initialize_worker(assignments.get())


def dispatch_u4_jobs_bounded(
    jobs: Sequence[tuple[Any, ...]], *, worker_fn: Callable[[tuple[Any, ...]], dict[str, Any]],
    workers: int, accounts: tuple[str, ...], max_workers_per_account: int,
    transport_mode: str, worker_stagger_sec: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    if not accounts or len(set(accounts)) != len(accounts) or max_workers_per_account < 1:
        raise ValueError("Worker dispatch requires distinct accounts with positive capacity")
    requested = int(workers)
    limit = min(max(1, requested), len(jobs), len(accounts) * max_workers_per_account)
    live = transport_mode == "live"
    groups = build_worker_cpu_groups(limit, live_io_bound=live)
    cap = len(groups)
    stagger = resolve_u4_worker_stagger_seconds(transport_mode, cap, worker_stagger_sec)
    meta = {"requested_workers": requested, "effective_cap": cap, "worker_stagger_sec": stagger,
            "live_smt_enabled": live and cap > len(experiment_runtime.physical_worker_cpus())}
    peak = dict.fromkeys(accounts, 0)
    if not jobs:
        return [], peak, meta
    shutdown_prediction_workers()
    ctx = get_context("fork")
    assignments = ctx.Queue()
    active = dict.fromkeys(accounts, 0)
    results = [None] * len(jobs)
    try:
        for group in groups:
            assignments.put(group)
        with ProcessPoolExecutor(max_workers=cap, mp_context=ctx, initializer=_initialize_worker_from_queue,
                                 initargs=(assignments,)) as pool:
            pending = {}
            next_job = 0
            next_slot_at = 0.0
            while next_job < len(jobs) or pending:
                can_admit = next_job < len(jobs) and len(pending) < cap
                delay = max(0.0, next_slot_at - time.monotonic()) if next_job < cap else 0.0
                if can_admit and not delay and not any(future.done() for future in pending):
                    account = min(active, key=active.__getitem__)
                    # Moving the account to the end rotates subsequent equal-load ties.
                    active[account] = active.pop(account) + 1
                    peak[account] = max(peak[account], active[account])
                    future = pool.submit(worker_fn, (*jobs[next_job], account))
                    pending[future] = (next_job, account)
                    next_job += 1
                    next_slot_at = time.monotonic() + stagger
                    continue
                if not pending:
                    # All earlier jobs are accounted for, so no pause can be outstanding.
                    time.sleep(delay)
                    continue
                done, _ = wait(pending, timeout=delay if can_admit and delay else None,
                               return_when=FIRST_COMPLETED)
                for future in done:
                    position, account = pending.pop(future)
                    result = future.result()
                    active[account] -= 1
                    results[position] = result
                    if result["status"].startswith("paused"):
                        next_job = len(jobs)
    finally:
        assignments.close()
        assignments.join_thread()
    return [row for row in results if row is not None], peak, meta
