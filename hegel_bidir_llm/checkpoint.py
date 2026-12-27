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
from .core.types import CandidateArtifact, EvalFeedback, TrialRecord, generation_metadata


_GENERATION_FIELDS = tuple(generation_metadata(None))
_PASS_CLASSES = {"pass_faster_than_compile", "pass_faster_than_eager", "pass_slower_than_eager"}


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
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def kernelbench_pass_class(ms: float, eager: float, compiled: float) -> str:
    if ms < compiled:
        return "pass_faster_than_compile"
    return "pass_faster_than_eager" if ms < eager else "pass_slower_than_eager"


def validate_kernelbench_certificate(
    feedback: EvalFeedback, *, allow_mock: bool = False, baselines: dict | None = None,
    task_id: str | None = None,
) -> None:
    """Check the same verifier evidence on receipt and on checkpoint replay."""
    kind, ms = feedback.failure_class, feedback.median_ms
    ratios = (feedback.speedup_vs_eager, feedback.speedup_vs_compile, feedback.over_roofline)
    if type(feedback.passed) is not bool or not isinstance(kind, str):
        raise ValueError("Invalid KernelBench verdict")
    if not feedback.passed:
        if kind.startswith("pass_") or any(x is not None for x in (ms, *ratios)):
            raise ValueError("Failed KernelBench evaluation contains a pass or timing")
        return
    if kind not in _PASS_CLASSES and not (allow_mock and kind == "pass_mock"):
        raise ValueError("Invalid KernelBench pass class")
    if (feedback.strict_fp32 is not True or feedback.multi_seed_ok is not True
            or feedback.is_infra_error is not False or type(feedback.edge_shape_ok) is not bool
            or type(feedback.triton_launch_count) is not int
            or feedback.triton_launch_count < (1 if allow_mock else 3)
            or not _finite(ms) or ms <= 0):
        raise ValueError("Incomplete KernelBench pass certificate")
    if any(x is not None and (not _finite(x) or x <= 0) for x in ratios):
        raise ValueError("Invalid KernelBench speed or roofline ratio")
    if baselines is not None and task_id is not None and kind != "pass_mock":
        try:
            eager, compiled, roof = baselines[task_id][:3]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing KernelBench baseline timings") from exc
        if any(not _finite(x) or x <= 0 for x in (eager, compiled, roof)):
            raise ValueError("Invalid KernelBench baseline timings")
        if ratios != (eager / ms, compiled / ms, ms / roof):
            raise ValueError("KernelBench ratios disagree with baseline timings")
        if kind != kernelbench_pass_class(ms, eager, compiled):
            raise ValueError("KernelBench pass class disagrees with baseline timings")


def _trial_from_dict(data: dict) -> TrialRecord:
    """Restore JSON arrays without treating a malformed string as a sequence of IDs."""
    if any(k in data for k in _GENERATION_FIELDS) and not all(k in data for k in _GENERATION_FIELDS):
        raise ValueError("Incomplete checkpoint generation metadata")
    for key in ("prescreen_hit_rules", "speed_advice_rules"):
        if key in data:
            if not isinstance(data[key], (list, tuple)):
                raise ValueError(f"Invalid checkpoint {key}")
            data[key] = tuple(data[key])
    row = TrialRecord(**data)
    # Old logs predate the shadow flags and use the dataclass defaults.
    if (("lint_hit" in data and row.lint_hit != row.lint_skipped)
            or ("t_minus_matched" in data and row.t_minus_matched != bool(row.prescreen_hit_rules))
            or ("t_minus_would_skip" in data and row.prescreen_skipped and not row.t_minus_would_skip)):
        raise ValueError("Inconsistent checkpoint screening flags")
    return row


def _validate_generation_metadata(data, allowed_accounts, max_attempts):
    if max_attempts is None:
        max_attempts = 2 if allowed_accounts is not None else 1
    if allowed_accounts is None:
        allowed_accounts = ("",)
    account, attempts = data["llm_account"], data["llm_attempts"]
    tokens, cached = data["llm_input_tokens"], data["llm_cached_input_tokens"]
    if (not isinstance(account, str) or account not in allowed_accounts
            or type(attempts) is not int or not 1 <= attempts <= max_attempts
            or type(tokens) is not int or type(cached) is not int or not 0 <= cached <= tokens):
        raise ValueError("Invalid checkpoint generation metadata")


def _validate_policy(row, principle_ids, *, allowed_accounts=None, max_attempts=None):
    arm = ARMS[row.arm]
    ids = row.retrieved_principles
    if (not isinstance(ids, (list, tuple)) or len(ids) > (2 if arm.priors else 0)
            or any(not isinstance(key, str) or key not in principle_ids for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid checkpoint retrieved_principles")
    for name, enabled in (("prescreen_hit_rules", arm.negative), ("speed_advice_rules", arm.speed_memory)):
        rules = getattr(row, name)
        if (not isinstance(rules, tuple) or (rules and not enabled)
                or any(not isinstance(key, str) or not key for key in rules)
                or len(set(rules)) != len(rules)):
            raise ValueError(f"Invalid checkpoint {name}")
    flags = (row.passed, row.prescreen_skipped, row.lint_skipped, row.is_infra_error,
             row.lint_hit, row.t_minus_matched, row.t_minus_would_skip)
    skipped = row.prescreen_skipped or row.lint_skipped
    if (row.candidate_code is None and (skipped or row.lint_hit or row.t_minus_matched
                                        or row.t_minus_would_skip or row.prescreen_hit_rules)):
        raise ValueError("Checkpoint screening requires candidate code")
    if (any(type(x) is not bool for x in flags) or not isinstance(row.failure_class, str)
            or (skipped and (row.passed or row.is_infra_error or row.eval_s != 0))
            or (row.prescreen_skipped and (row.lint_skipped or not arm.negative
                                           or not arm.prescreen_skip or not row.prescreen_hit_rules))
            or (row.t_minus_would_skip and (not row.prescreen_hit_rules
                                            or (arm.prescreen_skip and not skipped)))
            or (row.lint_skipped and not arm.lint)
            or row.lint_skipped != row.failure_class.startswith("lint/")):
        raise ValueError("Invalid checkpoint skip")
    _validate_generation_metadata(vars(row), allowed_accounts, max_attempts)


def _validate_trial(row, qualified, best, baselines, *, allow_mock=False, allowed_accounts=None,
                    max_attempts=None):
    if (qualified is not row.edge_qualified or not _finite(row.eval_s) or row.eval_s < 0
            or not isinstance(row.failure_class, str)
            or (row.passed and (not isinstance(row.candidate_code, str) or not row.candidate_code.strip()))
            or (row.failure_class in {"infrastructure_error", "evaluator_error"} and not row.is_infra_error)):
        raise ValueError("Inconsistent checkpoint verdict")
    _validate_policy(row, PRINCIPLE_IDS, allowed_accounts=allowed_accounts, max_attempts=max_attempts)
    feedback = row.feedback()
    validate_kernelbench_certificate(feedback, allow_mock=allow_mock, baselines=baselines, task_id=row.task_id)
    if not _finite(row.reward) or row.reward != _reward(feedback, best):
        raise ValueError("Inconsistent checkpoint reward")


def load_trials(path: Path, jobs: list[tuple], turns: int, base_seed: int, baselines=None, *,
                allow_mock: bool = False, allowed_accounts=None, max_attempts=None) -> list[TrialRecord]:
    records = []
    best = None
    for data in _rows(path):
        task_id = _validate_order(data, len(records), jobs, turns, base_seed)
        if data["task_id"] != task_id or data.pop("wall_eval_s") != data["eval_s"]:
            raise ValueError("Inconsistent checkpoint task or evaluation timing")
        qualified = data.pop("edge_qualified", None)
        row = _trial_from_dict(data)
        if row.turn == 1:
            best = None
        _validate_trial(row, qualified, best, baselines, allow_mock=allow_mock,
                        allowed_accounts=allowed_accounts, max_attempts=max_attempts)
        if row.edge_qualified and (best is None or row.timing_ms < best.median_ms):
            best = row.feedback()
        records.append(row)
    return records


class GenerationLog:
    """Verify replayed prompts and reuse proposals awaiting a committed trial."""

    def __init__(self, path, jobs, turns, base_seed, trials, adapter, *, generator=None,
                 allowed_accounts=None, max_attempts=None):
        self.path = path
        self.generator = generator
        self.allowed_accounts = allowed_accounts
        self.max_attempts = max_attempts
        self.prompt_digests = {}
        self.pending = {}
        count = 0
        for data in _rows(path):
            _validate_order(data, count, jobs, turns, base_seed)
            key = (data.pop("arm"), data.pop("task_idx"), data.pop("turn"), data.pop("seed"))
            length, digest = data.pop("prompt_chars"), data.pop("prompt_sha256")
            meta = data.pop("call_meta", None)
            recorded = {k: data.pop(k, None) for k in _GENERATION_FIELDS}
            _validate_generation_metadata(recorded, allowed_accounts, max_attempts)
            artifact = CandidateArtifact(**data)
            if ((artifact.code, artifact.parse_error) != adapter.extract_code(artifact.raw_text)
                    or artifact.extracted_ok is not (artifact.code is not None)
                    or type(artifact.truncated) is not bool or type(artifact.out_tokens) is not int
                    or artifact.out_tokens < 0 or not _finite(artifact.gen_s) or artifact.gen_s < 0):
                raise ValueError("Inconsistent generation artifact")
            if recorded != self._metadata(meta, artifact.out_tokens):
                raise ValueError("Generation metadata disagrees with call telemetry")
            self.prompt_digests[key] = (length, digest)
            if count < len(trials):
                row = trials[count]
                _validate_generation_metadata(vars(row), allowed_accounts, max_attempts)
                if any(getattr(row, k) != v for k, v in recorded.items()):
                    raise ValueError("Generation metadata does not match committed trial")
                if type(length) is not int or length != row.prompt_chars:
                    raise ValueError("Committed generation prompt digest mismatch")
                if (artifact.code, artifact.out_tokens, artifact.truncated, artifact.gen_s) != (
                    row.candidate_code, row.llm_tokens, row.truncated, row.gen_s
                ):
                    raise ValueError("Generation does not match committed trial")
            else:
                self.pending[key] = (artifact, meta)
            count += 1
        if count < len(trials):
            raise ValueError("Committed trial has no durable generation")

    def _metadata(self, meta, out_tokens):
        fields = generation_metadata(meta)
        _validate_generation_metadata(fields, self.allowed_accounts, self.max_attempts)
        if meta is not None:
            final = meta.get("final_output_tokens", out_tokens)
            total = meta.get("output_tokens", out_tokens)
            if (type(final) is not int or final != out_tokens or type(total) is not int
                    or total < final or (fields["llm_attempts"] == 1 and total != final)):
                raise ValueError("Inconsistent generation output tokens")
        return fields

    def verify_prompt(self, arm, task_idx, turn, seed, prompt) -> None:
        key = (arm, task_idx, turn, seed)
        if self.prompt_digests.get(key) != (len(prompt), hashlib.sha256(prompt.encode()).hexdigest()):
            raise ValueError("Committed generation prompt digest mismatch")

    def __call__(self, arm, task_idx, turn, seed, prompt, generate):
        key = (arm, task_idx, turn, seed)
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if key in self.pending:
            if self.prompt_digests[key] != (len(prompt), digest):
                raise ValueError("Pending generation belongs to a different prompt")
            artifact, meta = self.pending.pop(key)
            if hasattr(self.generator, "last_call_meta"):
                self.generator.last_call_meta = meta
            return artifact
        artifact = generate()
        meta = getattr(self.generator, "last_call_meta", None)
        fields = self._metadata(meta, artifact.out_tokens)
        with self.path.open("a", encoding="utf-8") as file:
            append_row(file, {
                "arm": arm, "task_idx": task_idx, "turn": turn, "seed": seed,
                "prompt_chars": len(prompt), "prompt_sha256": digest, **asdict(artifact), **fields,
                **({"call_meta": meta} if meta else {}),
            })
        self.prompt_digests[key] = (len(prompt), digest)
        return artifact
