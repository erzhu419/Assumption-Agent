"""Shared values at the boundary between search and a domain verifier."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Protocol


@dataclass
class TaskSpec:
    task_id: str
    family: str
    level: int | str
    code: str
    baseline_eager_ms: float | None = None
    baseline_compile_ms: float | None = None
    roofline_ms: float | None = None
    roofline_regime: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateArtifact:
    raw_text: str
    code: str | None
    extracted_ok: bool
    parse_error: str | None = None
    out_tokens: int = 0
    truncated: bool = False
    gen_s: float = 0.0


def generation_metadata(meta: dict | None) -> dict:
    """Use the same telemetry fields in the proposal journal and its trial."""
    if meta is None:
        return dict(llm_account="", llm_attempts=1, llm_input_tokens=0, llm_cached_input_tokens=0)
    keys = ("account", "attempts", "input_tokens", "cached_input_tokens")
    if not isinstance(meta, dict) or not all(key in meta for key in keys):
        raise ValueError("Incomplete generation metadata")
    return {f"llm_{key}": meta[key] for key in keys}


class _VerificationScope:
    """A stock-shape pass only qualifies for certification after an explicit edge pass."""

    passed: bool
    edge_shape_ok: bool | None

    @property
    def edge_qualified(self) -> bool:
        return self.passed and self.edge_shape_ok is True


@dataclass
class EvalFeedback(_VerificationScope):
    passed: bool
    failure_class: str = ""
    error_message: str = ""
    normalized_signature: str = ""
    median_ms: float | None = None
    speedup_vs_eager: float | None = None
    speedup_vs_compile: float | None = None
    over_roofline: float | None = None
    edge_shape_ok: bool | None = None
    triton_launch_count: int = 0
    wall_eval_s: float = 0.0
    prescreen_skipped: bool = False
    lint_skipped: bool = False
    prescreen_hit_rules: tuple[str, ...] = ()
    strict_fp32: bool | None = None
    multi_seed_ok: bool | None = None
    is_infra_error: bool = False
    peak_vram_mb: float | None = None
    qwen_allocated_mb: float | None = None
    combined_peak_vram_mb: float | None = None
    lint_hit: bool = False
    t_minus_matched: bool = False
    t_minus_would_skip: bool = False
    speed_advice_rules: tuple[str, ...] = ()
    llm_account: str = ""
    llm_attempts: int = 1
    llm_input_tokens: int = 0
    llm_cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        # Remote evaluators transport rule tuples as JSON arrays.
        if isinstance(self.prescreen_hit_rules, list):
            self.prescreen_hit_rules = tuple(self.prescreen_hit_rules)
        if isinstance(self.speed_advice_rules, list):
            self.speed_advice_rules = tuple(self.speed_advice_rules)


@dataclass
class FailureClassNode:
    rule_id: str
    failure_class: str
    signature: str
    pattern_kind: str
    pattern_value: str
    count: int = 0
    distinct_tasks: int = 0
    first_task_idx: int = 0
    last_task_idx: int = 0
    fix_hint: str = ""
    soft_penalty: float = 1.0
    reversal_count: int = 0


@dataclass
class PrincipleCard:
    principle_id: str
    title: str
    trigger_classes: tuple[str, ...]
    guidance: str
    alpha: float = 1.0
    beta: float = 1.0
    uses: int = 0
    successes: int = 0
    last_gain: float = 0.0


@dataclass
class TrialRecord(_VerificationScope):
    """One model call, including enough evidence to replay every state transition."""

    arm: str
    task_idx: int
    task_id: str
    family: str
    turn: int
    seed: int
    prompt_chars: int
    llm_tokens: int
    gen_s: float
    eval_s: float
    prescreen_skipped: bool
    lint_skipped: bool
    prescreen_hit_rules: tuple[str, ...]
    retrieved_principles: list[str]
    aufhebung_triggered: bool
    dead_loop_detected: bool
    perf_stall_detected: bool
    t_minus_size: int
    candidate_code: str | None
    truncated: bool
    error_message: str
    failure_class: str
    normalized_signature: str
    passed: bool
    timing_ms: float | None
    speedup_vs_eager: float | None
    speedup_vs_compile: float | None
    over_roofline: float | None
    edge_shape_ok: bool | None
    triton_launch_count: int
    strict_fp32: bool | None
    multi_seed_ok: bool | None
    gap_class: str
    reward: float
    is_infra_error: bool = False
    peak_vram_mb: float | None = None
    qwen_allocated_mb: float | None = None
    combined_peak_vram_mb: float | None = None
    lint_hit: bool = False
    t_minus_matched: bool = False
    t_minus_would_skip: bool = False
    speed_advice_rules: tuple[str, ...] = ()
    llm_account: str = ""
    llm_attempts: int = 1
    llm_input_tokens: int = 0
    llm_cached_input_tokens: int = 0
    prior_task_advice_shown: bool = False
    donor_advice_shown: bool = False
    displayed_pitfall_chars: int = 0
    displayed_rule_ids: tuple[str, ...] = ()
    eval_retried: bool = False

    @property
    def wall_eval_s(self) -> float:
        return self.eval_s

    def to_dict(self) -> dict:
        return {**asdict(self), "edge_qualified": self.edge_qualified, "wall_eval_s": self.eval_s}

    def feedback(self) -> EvalFeedback:
        values = {f.name: getattr(self, f.name) for f in fields(EvalFeedback) if f.name != "median_ms"}
        return EvalFeedback(median_ms=self.timing_ms, **values)


class DomainAdapter(Protocol):
    name: str
    one_shot_example: str

    def extract_code(self, raw_text: str) -> tuple[str | None, str | None]: ...
    def generic_lint(self, code: str, task: TaskSpec) -> list[str]: ...
    def extract_failure_rule(
        self, code: str | None, feedback: EvalFeedback, task: TaskSpec,
    ) -> FailureClassNode | None: ...
    def prescreen_with_t_minus(
        self, code: str, learned_nodes: list[FailureClassNode], task: TaskSpec,
    ) -> list[tuple[FailureClassNode, str]]: ...
    def extract_gap_class(
        self, feedback: EvalFeedback | None, best_feedback: EvalFeedback | None,
        task: TaskSpec, stall_state: dict,
    ) -> str: ...
    def get_principles(self) -> list[PrincipleCard]: ...
    def evaluate(self, code: str, task: TaskSpec, job_id: str) -> EvalFeedback: ...
    def build_task_header(self, task: TaskSpec) -> str: ...
    def build_rules_block(self, task: TaskSpec) -> str: ...
