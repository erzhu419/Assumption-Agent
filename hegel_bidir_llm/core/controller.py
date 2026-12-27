"""One controller per arm, with an independent continual state and fixed call budget."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial

from .negative_tree import NegativeTree
from .positive_tree import PositiveTree, improved_by_five_percent
from .prior_bridge import PriorBridge
from .types import CandidateArtifact, DomainAdapter, EvalFeedback, TaskSpec, TrialRecord

MAX_PROMPT_CHARS = 4200
SEED_STRIDE = 100_000

# Input is the exact rendered prompt and seed. Output is text, token count,
# truncation flag and generation seconds. Extraction belongs to the adapter.
Generator = Callable[[str, int], tuple[str, int, bool, float]]
GenerationHook = Callable[[str, int, int, int, str, Callable[[], CandidateArtifact]], CandidateArtifact]


def generation_seed(base_seed: int, task_idx: int, turn: int) -> int:
    return base_seed + SEED_STRIDE * task_idx + turn


@dataclass(frozen=True)
class Arm:
    reflect: bool = True
    lint: bool = False
    negative: bool = False
    priors: bool = False


ARMS = {
    "arm0_best_of_n": Arm(reflect=False),
    "arm1a_raw_reflect": Arm(),
    "arm1b_raw_reflect_lint": Arm(lint=True),
    "arm2_t_minus_only": Arm(negative=True),
    "arm3_k_human_only": Arm(lint=True, priors=True),
    "arm4_hegel_bidir_full": Arm(lint=True, negative=True, priors=True),
}


def _history(tree: PositiveTree, limit: int) -> str:
    """Keep the newest feedback intact before allocating space to older turns."""
    lines = []
    for index in range(len(tree.history) - 1, -1, -1):
        if limit < 12 or len(lines) == 3:
            break
        _, feedback = tree.history[index]
        if feedback.is_infra_error:
            continue
        if feedback.passed:
            verdict = "PASS" if feedback.edge_qualified else "STOCK ONLY"
            detail = f"{verdict} {feedback.median_ms} ms, edge={feedback.edge_shape_ok}"
        else:
            message = " ".join((feedback.error_message or "").split())
            detail = f"{feedback.failure_class} {message}"
        line = f"Turn {index + 1} {detail}"[:min(limit, 400)]
        lines.append(line)
        limit -= len(line) + 1
    return "\n".join(reversed(lines))


def _reward(feedback: EvalFeedback, best: EvalFeedback | None) -> float:
    """Full credit for first success or a 5% improvement, half for a valid repeat."""
    if feedback.is_infra_error or not feedback.passed:
        return 0.0
    if not feedback.edge_qualified:
        return 0.25
    if best is None or (best.median_ms and feedback.median_ms
                        and improved_by_five_percent(feedback.median_ms, best.median_ms)):
        return 1.0
    return 0.5


class ContinualController:
    def __init__(
        self, adapter: DomainAdapter, arm: str, generate: Generator, *,
        turns: int = 6, base_seed: int = 0, render_prompt: Callable[[str], str] = str,
        generation_hook: GenerationHook | None = None,
    ) -> None:
        if turns < 1:
            raise ValueError("turns must be positive")
        self.adapter = adapter
        self.arm = arm
        self.config = ARMS[arm]
        self.generate = generate
        self.generation_hook = generation_hook
        self.render_prompt = render_prompt
        self.turns = turns
        self.base_seed = base_seed
        self.positive = PositiveTree()
        self.negative = NegativeTree() if self.config.negative else None
        self.bridge = PriorBridge(adapter.get_principles()) if self.config.priors else None

    def _prompt(self, task: TaskSpec, stall: dict) -> tuple[str, list[str], bool, str]:
        header = self.adapter.build_task_header(task)
        if task.code not in header:
            header += "\n" + task.code
        fixed = "\n".join((header, self.adapter.build_rules_block(task),
                           "Working example", "```", self.adapter.one_shot_example, "```"))
        # Include the model's chat template in the ceiling. Never shorten fixed input.
        budget = MAX_PROMPT_CHARS - len(self.render_prompt(fixed))
        if budget < 0:
            raise ValueError(f"{task.task_id} exceeds the fixed prompt budget by {-budget} chars")
        if not self.config.reflect:
            return self.render_prompt(fixed), [], False, ""

        parts = [fixed]

        def add(block: str) -> bool:
            nonlocal budget
            if block and len(block) + 1 <= budget:
                parts.append(block)
                budget -= len(block) + 1
                return True
            return False

        guards = self.negative.format_top_pitfalls(task.family, 300) if self.negative else ""
        gap = ""
        ids = []
        lifted = False
        if self.bridge:
            gap = self.adapter.extract_gap_class(
                self.positive.last_feedback, self.positive.best_feedback, task, stall,
            )
            for card in self.bridge.retrieve(gap, k=2):
                if add(f"{card.principle_id} {card.guidance}"):
                    ids.append(card.principle_id)
            directive = self.bridge.build_aufhebung_directive(stall, gap, guards.splitlines())
            lifted = add(directive)
        elif self.negative and stall["dead_loop_detected"]:
            add("Dead loop detected. Change the failing approach.")
        if guards and not lifted:
            add("T- pitfalls\n" + guards)
        add(self.positive.format_incumbent_summary(min(180, budget - 1)))
        add(_history(self.positive, budget - 1))
        return self.render_prompt("\n".join(parts)), ids, lifted, gap

    def _generate(self, prompt: str, seed: int) -> CandidateArtifact:
        raw, tokens, truncated, gen_s = self.generate(prompt, seed)
        code, error = self.adapter.extract_code(raw)
        return CandidateArtifact(raw, code, code is not None, error, tokens, truncated, gen_s)

    def _evaluate(self, artifact: CandidateArtifact, task: TaskSpec, job: str) -> EvalFeedback:
        code = artifact.code
        if code is None:
            return EvalFeedback(False, "llm_parse_or_truncation",
                                artifact.parse_error or "Missing complete artifact", "extraction")
        if self.config.lint:
            errors = self.adapter.generic_lint(code, task)
            if errors:
                category = errors[0].split(":", 1)[0][:64]
                return EvalFeedback(False, f"lint/{category}", "\n".join(errors), errors[0],
                                    lint_skipped=True)
        rule_ids = ()
        if self.negative:
            hits = self.negative.prescreen(self.adapter, code, task)
            rule_ids = tuple(node.rule_id for node, _ in hits)
            if self.negative.should_skip(rule_ids):
                first = hits[0][0]
                message = "[T-] " + " | ".join(hint for _, hint in hits)
                return EvalFeedback(False, first.failure_class, message, first.signature,
                                    prescreen_skipped=True, prescreen_hit_rules=rule_ids)
        feedback = self.adapter.evaluate(code, task, job)
        feedback.prescreen_hit_rules = rule_ids
        return feedback

    def _learn(self, record: TrialRecord, task: TaskSpec, artifact: CandidateArtifact) -> None:
        """Apply the same transition to fresh and checkpointed turns."""
        feedback = record.feedback()
        self.positive.record(artifact, feedback)
        if feedback.is_infra_error:
            return
        if self.negative:
            self.negative.hits.update(feedback.prescreen_hit_rules)
            if feedback.edge_qualified:
                for rule_id in feedback.prescreen_hit_rules:
                    self.negative.record_reversal(rule_id)
            elif artifact.extracted_ok and not feedback.prescreen_skipped and not feedback.lint_skipped:
                rule = self.adapter.extract_failure_rule(artifact.code, feedback, task)
                if rule is not None:
                    self.negative.record_failure(rule, record.task_idx)
        if self.bridge:
            self.bridge.update(record.retrieved_principles, record.reward)

    def run_task(
        self, task: TaskSpec, task_idx: int, *, completed: Sequence[TrialRecord] = (),
        on_trial: Callable[[TrialRecord], None] | None = None,
    ) -> list[TrialRecord]:
        """Replay completed trials, reusing any durable generation awaiting evaluation."""
        self.positive = PositiveTree()
        trials = list(completed)
        if len(trials) > self.turns:
            raise ValueError("Checkpoint exceeds turn budget")
        for turn, row in enumerate(trials, 1):
            if (row.arm, row.task_id, row.task_idx, row.turn) != (self.arm, task.task_id, task_idx, turn):
                raise ValueError("Checkpoint does not match task order")
            code = row.candidate_code
            artifact = CandidateArtifact(code or "", code, code is not None,
                                         None if code else row.error_message,
                                         row.llm_tokens, row.truncated, row.gen_s)
            self._learn(row, task, artifact)

        for turn in range(len(trials) + 1, self.turns + 1):
            stall = self.positive.stall_state()
            prompt, ids, lifted, gap = self._prompt(task, stall)
            assert len(prompt) <= MAX_PROMPT_CHARS
            seed = generation_seed(self.base_seed, task_idx, turn)
            generate = partial(self._generate, prompt, seed)
            artifact = (self.generation_hook(self.arm, task_idx, turn, seed, prompt, generate)
                        if self.generation_hook else generate())
            feedback = self._evaluate(artifact, task, f"{self.arm}_t{task_idx}_{turn}")
            values = asdict(feedback)
            values["eval_s"] = values.pop("wall_eval_s")
            values["timing_ms"] = values.pop("median_ms")
            record = TrialRecord(
                arm=self.arm, task_idx=task_idx, task_id=task.task_id, family=task.family,
                turn=turn, seed=seed, prompt_chars=len(prompt), llm_tokens=artifact.out_tokens,
                gen_s=artifact.gen_s, candidate_code=artifact.code, truncated=artifact.truncated,
                retrieved_principles=ids,
                gap_class=gap, aufhebung_triggered=lifted, dead_loop_detected=stall["dead_loop_detected"],
                perf_stall_detected=stall["perf_stall_detected"],
                t_minus_size=len(self.negative.nodes) if self.negative else 0,
                reward=_reward(feedback, self.positive.best_feedback), **values,
            )
            self._learn(record, task, artifact)
            trials.append(record)
            if on_trial:
                on_trial(record)
        return trials
