"""Read G1 trainer and precision bridge reports without loading model weights."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import _g1_bridge
from .canary import PEAKS

_RLOO_SERIES = ("step", "updated", "sampled_kl", "mean_net_utility",
                "frac_groups_semantic_diff", "frac_groups_all_tied")


def _read(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return report


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _peaks(report):
    # SFT and the rival trainers reduce peaks before saving. RLOO and the
    # precision bridge retain a separate memory record for each rank.
    rows = [report, *report.get("memory", [])]
    return {key: max((row[key] for row in rows if row.get(key) is not None), default=None)
            for key in PEAKS}


def training_curves(sft_summary=None, rloo_summary=None):
    curves = {}
    if sft_summary is not None:
        sft = _read(sft_summary)
        loss = sft.get("loss_curve")
        if not isinstance(loss, list) or not loss or not all(map(_finite_number, loss)):
            raise ValueError("SFT summary requires a non-empty loss_curve of finite numbers")
        steps = sft.get("steps", len(loss))
        if type(steps) is not int or steps != len(loss):
            raise ValueError("SFT loss_curve must contain one loss per step")
        curves["sft"] = dict(
            steps=len(loss), overflow_skips=sft.get("overflow_skips"),
            loss_curve=loss, initial_loss=loss[0], final_loss=loss[-1], min_loss=min(loss), **_peaks(sft),
        )
    if rloo_summary is not None:
        rloo = _read(rloo_summary)
        # Keep attempts in order, including overflow retries at a repeated step.
        history = rloo.get("history")
        if not isinstance(history, list) or not history:
            raise ValueError("RLOO summary requires a non-empty history list")
        previous = 0
        for i, row in enumerate(history):
            step = row.get("step") if isinstance(row, dict) else None
            if type(step) is not int or step not in (previous, previous + 1):
                raise ValueError(f"RLOO history[{i}] must repeat the current step or advance by one")
            previous = step
        steps = rloo.get("steps", previous)
        if type(steps) is not int or steps != previous:
            raise ValueError("RLOO history must cover all declared steps")
        overflow_count = rloo.get("overflow_count")
        if overflow_count is not None and overflow_count != len(history) - steps:
            raise ValueError("RLOO history must include all overflow attempts")
        series = {key: [row.get(key) for row in history] for key in _RLOO_SERIES}
        gap = "max_abs_sampling_replay_logprob_diff"
        gaps = [row[gap] for row in history if row.get(gap) is not None]
        if not all(map(_finite_number, gaps)):
            raise ValueError(f"RLOO history requires finite values for {gap}")
        last = history[-1]
        curves["rloo"] = dict(
            steps=steps,
            dataset_cursor=rloo.get("dataset_cursor", last.get("dataset_cursor")),
            overflow_count=overflow_count,
            max_abs_sampling_replay_logprob_diff=max(gaps, default=None),
            replay_drift_count_ge_0_05=sum(g >= 0.05 for g in gaps), replay_drift_observations=len(gaps),
            dual_multipliers=last.get("dual_multipliers", rloo.get("dual_multipliers")),
            **series, **_peaks(rloo),
        )
    return curves


def _validate_bridge(report, precision):
    """Check the fields consumed by the matched comparison and host summary."""
    def invalid(field):
        raise ValueError(f"{precision} bridge report has missing or invalid {field}")

    def records(rows, field):
        if not isinstance(rows, list):
            invalid(field)
        for i, row in enumerate(rows):
            path = f"{field}[{i}]"
            if not isinstance(row, dict):
                invalid(path)
            yield path, row

    if "dtype" not in report:
        invalid("dtype")
    for key in ("profile", "digests"):
        if not isinstance(report.get(key), dict):
            invalid(key)
    if type(report.get("overflow_count")) is not int or report["overflow_count"] < 0:
        invalid("overflow_count")
    for path, update in records(report.get("updates"), "updates"):
        if type(update.get("overflow")) is not bool:
            invalid(f"{path}.overflow")
        # An overflow can leave a recorded gradient norm unavailable.
        norm = update.get("grad_norm")
        if "grad_norm" not in update or (norm is not None and not _finite_number(norm)):
            invalid(f"{path}.grad_norm")
        for key in ("param_delta_l2", "param_delta_max", "rloo_loss"):
            if not _finite_number(update.get(key)):
                invalid(f"{path}.{key}")
        for trajectory, row in records(update.get("trajectories"), f"{path}.trajectories"):
            for key in ("group", "sibling"):
                if type(row.get(key)) is not int or row[key] < 0:
                    invalid(f"{trajectory}.{key}")
            for key in ("parent_id", "tokens_sha256"):
                if not isinstance(row.get(key), str) or not row[key]:
                    invalid(f"{trajectory}.{key}")
            for key in ("advantage", "kl", "loss"):
                if not _finite_number(row.get(key)):
                    invalid(f"{trajectory}.{key}")
            for key in ("actor_logprobs", "post_update_probe_logprobs"):
                if not isinstance(row.get(key), list) or not all(map(_finite_number, row[key])):
                    invalid(f"{trajectory}.{key}")

    for path, row in [("", report), *records(report.get("memory", []), "memory")]:
        for key in PEAKS:
            if row.get(key) is not None and not _finite_number(row[key]):
                invalid(f"{path}.{key}" if path else key)


def precision_bridge(fp16_path, bf16_path):
    fp16, bf16 = _read(fp16_path), _read(bf16_path)
    _validate_bridge(fp16, "FP16")
    _validate_bridge(bf16, "BF16")
    # Training writes torch dtype strings. Older reports also use short names.
    if (fp16["dtype"] not in ("torch.float16", "float16", "fp16")
            or bf16["dtype"] not in ("torch.bfloat16", "bfloat16", "bf16")):
        raise ValueError("Precision bridge comparison requires one float16 and one bfloat16 report")
    comparison = _g1_bridge.compare_precision_bridges(fp16, bf16)

    def host(report):
        return dict(node=report.get("node"), dtype=report["dtype"], updates=len(report["updates"]),
                    overflow_count=report["overflow_count"], **_peaks(report))

    return dict(comparison=comparison, fp16=host(fp16), bf16=host(bf16))


def _value(value):
    if value is None:
        return "—"
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def training_markdown(curves):
    lines = [
        "## Training curves", "",
        "| Stage | Steps | Overflows | Peak NVML (bytes) | Peak CUDA allocated (bytes) |",
        "|:------|------:|----------:|------------------:|----------------------------:|",
    ]
    for stage, row in curves.items():
        overflow = row.get("overflow_skips", row.get("overflow_count"))
        lines.append(f"| {stage.upper()} | {_value(row['steps'])} | {_value(overflow)} "
                     f"| {_value(row['nvml_peak_bytes'])} | {_value(row['cuda_peak_allocated_bytes'])} |")
    if "sft" in curves:
        sft = curves["sft"]
        lines.extend([
            "", f"SFT loss moved from {_value(sft['initial_loss'])} to {_value(sft['final_loss'])}. "
            f"The minimum was {_value(sft['min_loss'])}.",
        ])
    if "rloo" in curves:
        rloo = curves["rloo"]
        lines.extend([
            "", f"The RLOO dataset cursor reached {_value(rloo['dataset_cursor'])}. "
            f"The maximum sampling versus replay log-probability gap was "
            f"{_value(rloo['max_abs_sampling_replay_logprob_diff'])}. "
            f"{rloo['replay_drift_count_ge_0_05']} of {rloo['replay_drift_observations']} "
            "recorded gaps were ≥ 0.05.", "",
            "### RLOO trajectory", "",
            "| Attempt | Step | Updated | Sampled KL | Mean net utility | Semantic difference | All tied |",
            "|--------:|-----:|:--------|-----------:|-----------------:|--------------------:|---------:|",
        ])
        count = len(rloo["step"])
        indices = range(count) if count <= 10 else [round(i * (count - 1) / 9) for i in range(10)]
        for i in indices:
            cells = " | ".join(_value(rloo[key][i]) for key in _RLOO_SERIES)
            lines.append(f"| {i + 1} | {cells} |")
        if count > 10:
            lines.extend(["", f"Showing 10 of {count} attempts. The JSON includes every attempt."])
        lines.extend(["", "### Final dual multipliers", ""])
        dual = rloo["dual_multipliers"]
        if dual:
            lines.extend(f"- `{key}` = {_value(value)}" for key, value in dual.items())
        else:
            lines.append("Unavailable.")
    return lines


def bridge_markdown(bridge):
    lines = [
        "## FP16 and BF16 precision bridge", "",
        "| Input | Recorded dtype | Host | Updates | Overflows | Peak NVML (bytes) | Peak CUDA allocated (bytes) |",
        "|:------|:---------------|:-----|--------:|----------:|------------------:|----------------------------:|",
    ]
    for name in ("fp16", "bf16"):
        row = bridge[name]
        lines.append(f"| {name.upper()} | {_value(row['dtype'])} | {_value(row['node'])} "
                     f"| {row['updates']} | {row['overflow_count']} "
                     f"| {_value(row['nvml_peak_bytes'])} | {_value(row['cuda_peak_allocated_bytes'])} |")
    lines.extend(["", "| Matched comparison | Value |", "|:-------------------|------:|"])
    for key, value in bridge["comparison"].items():
        lines.append(f"| `{key}` | {value if value is not None else '—'} |")
    return lines
