"""Crash recovery for the two ordered logs of a single continual run."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

from .adapters.kernelbench_adapter import PRINCIPLE_IDS
from .core.controller import ARMS, MAX_PROMPT_CHARS, _reward, generation_seed
from .core.types import CandidateArtifact, TrialRecord


def append_row(file, data: dict) -> None:
    file.write(json.dumps(data, allow_nan=False) + "\n")
    file.flush()
    os.fsync(file.fileno())


def _rows(path: Path):
    """Only an incomplete final append can be discarded."""
    if not path.exists():
        return
    with path.open("r+b") as file:
        while raw := file.readline():
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if raw.endswith(b"\n"):
                    raise
                file.truncate(file.tell() - len(raw))
                os.fsync(file.fileno())
                break
            if not raw.endswith(b"\n"):
                file.write(b"\n")
                file.flush()
                os.fsync(file.fileno())
            yield data


def _validate_order(data, index, jobs, turns, base_seed):
    job, offset = divmod(index, turns)
    if job >= len(jobs):
        raise ValueError("Checkpoint exceeds the experiment budget")
    task_idx, arm, task_id = jobs[job]
    if (data["task_idx"], data["arm"], data["turn"]) != (task_idx, arm, offset + 1):
        raise ValueError("Checkpoint rows are duplicated or out of order")
    if (data["seed"] != generation_seed(base_seed, task_idx, offset + 1)
            or type(data["prompt_chars"]) is not int
            or not 0 < data["prompt_chars"] <= MAX_PROMPT_CHARS):
        raise ValueError("Checkpoint seed or prompt budget mismatch")
    return task_id


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate_trial(row, qualified, best, baselines):
    flags = (row.passed, row.prescreen_skipped, row.lint_skipped, row.is_infra_error)
    if (any(type(x) is not bool for x in flags)
            or qualified is not row.edge_qualified or not _finite(row.eval_s) or row.eval_s < 0
            or not isinstance(row.failure_class, str)
            or row.failure_class.startswith("pass_") != row.passed
            or (row.failure_class in {"infrastructure_error", "evaluator_error"} and not row.is_infra_error)):
        raise ValueError("Inconsistent checkpoint verdict")
    skipped = row.prescreen_skipped or row.lint_skipped
    arm = ARMS[row.arm]
    ids = row.retrieved_principles
    if (not isinstance(ids, (list, tuple)) or len(ids) > (2 if arm.priors else 0)
            or any(not isinstance(key, str) or key not in PRINCIPLE_IDS for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid checkpoint retrieved_principles")
    if ((skipped and (row.passed or row.is_infra_error or row.eval_s != 0))
            or (row.prescreen_skipped and (row.lint_skipped or not arm.negative or not row.prescreen_hit_rules))
            or (row.lint_skipped and not arm.lint)
            or row.lint_skipped != row.failure_class.startswith("lint/")):
        raise ValueError("Invalid checkpoint skip")
    if row.passed and (
        row.strict_fp32 is not True or row.multi_seed_ok is not True or row.is_infra_error
        or type(row.triton_launch_count) is not int or row.triton_launch_count < 1
        or not _finite(row.timing_ms) or row.timing_ms <= 0 or not row.candidate_code
        or type(row.edge_shape_ok) is not bool
    ):
        raise ValueError("Incomplete checkpoint pass certificate")
    ratios = (row.speedup_vs_eager, row.speedup_vs_compile, row.over_roofline)
    if not row.passed and any(x is not None for x in (row.timing_ms, *ratios)):
        raise ValueError("Unverified checkpoint timing")
    if row.passed:
        if any(x is not None and (not _finite(x) or x <= 0) for x in ratios):
            raise ValueError("Invalid checkpoint speed or roofline ratio")
        if baselines:
            eager, compiled, roof = baselines[row.task_id][:3]
            ms = row.timing_ms
            if ratios != (eager / ms, compiled / ms, ms / roof):
                raise ValueError("Checkpoint ratios disagree with baseline timings")
    if not _finite(row.reward) or row.reward != _reward(row.feedback(), best):
        raise ValueError("Inconsistent checkpoint reward")


def load_trials(path: Path, jobs: list[tuple], turns: int, base_seed: int, baselines=None) -> list[TrialRecord]:
    records = []
    best = None
    for data in _rows(path):
        task_id = _validate_order(data, len(records), jobs, turns, base_seed)
        if data["task_id"] != task_id or data.pop("wall_eval_s") != data["eval_s"]:
            raise ValueError("Inconsistent checkpoint task or evaluation timing")
        data["prescreen_hit_rules"] = tuple(data["prescreen_hit_rules"])
        qualified = data.pop("edge_qualified", None)
        row = TrialRecord(**data)
        if row.turn == 1:
            best = None
        _validate_trial(row, qualified, best, baselines)
        if row.edge_qualified and (best is None or row.timing_ms < best.median_ms):
            best = row.feedback()
        records.append(row)
    return records


class GenerationLog:
    """Reuse durable proposals that have no committed trial yet."""

    def __init__(self, path, jobs, turns, base_seed, trials, adapter):
        self.path = path
        self.pending = {}
        count = 0
        for data in _rows(path):
            _validate_order(data, count, jobs, turns, base_seed)
            key = (data.pop("arm"), data.pop("task_idx"), data.pop("turn"), data.pop("seed"))
            length, digest = data.pop("prompt_chars"), data.pop("prompt_sha256")
            artifact = CandidateArtifact(**data)
            if ((artifact.code, artifact.parse_error) != adapter.extract_code(artifact.raw_text)
                    or artifact.extracted_ok is not (artifact.code is not None)
                    or type(artifact.truncated) is not bool or type(artifact.out_tokens) is not int
                    or artifact.out_tokens < 0 or not _finite(artifact.gen_s) or artifact.gen_s < 0):
                raise ValueError("Inconsistent generation artifact")
            if count < len(trials):
                row = trials[count]
                if (length, artifact.code, artifact.out_tokens, artifact.truncated, artifact.gen_s) != (
                    row.prompt_chars, row.candidate_code, row.llm_tokens, row.truncated, row.gen_s
                ):
                    raise ValueError("Generation does not match committed trial")
            else:
                self.pending[key] = (length, digest, artifact)
            count += 1
        if count < len(trials):
            raise ValueError("Committed trial has no durable generation")

    def __call__(self, arm, task_idx, turn, seed, prompt, generate):
        key = (arm, task_idx, turn, seed)
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if key in self.pending:
            length, saved_digest, artifact = self.pending.pop(key)
            if (length, saved_digest) != (len(prompt), digest):
                raise ValueError("Pending generation belongs to a different prompt")
            return artifact
        artifact = generate()
        with self.path.open("a", encoding="utf-8") as file:
            append_row(file, {
                "arm": arm, "task_idx": task_idx, "turn": turn, "seed": seed,
                "prompt_chars": len(prompt), "prompt_sha256": digest, **asdict(artifact),
            })
        return artifact
