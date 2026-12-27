"""One controller per arm, with an independent continual state and fixed call budget."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from inspect import signature

from .negative_tree import NegativeTree
from .positive_tree import PositiveTree, improved_by_five_percent
from .prior_bridge import PriorBridge
from .speed_memory import SpeedMemory
from .types import CandidateArtifact, DomainAdapter, EvalFeedback, TaskSpec, TrialRecord, generation_metadata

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
    reset_between_tasks: bool = False
    prescreen_skip: bool = True
    text_memory: bool = False
    speed_memory: bool = False


ARMS = {
    "arm0_best_of_n": Arm(reflect=False),
    "arm1a_raw_reflect": Arm(),
    "arm1b_raw_reflect_lint": Arm(lint=True),
    "arm2_t_minus_only": Arm(negative=True),
    "arm3_k_human_only": Arm(lint=True, priors=True),
    "arm4_hegel_bidir_full": Arm(lint=True, negative=True, priors=True),
    "arm2L_t_minus_lint": Arm(lint=True, negative=True),
    "arm4_reset": Arm(lint=True, negative=True, priors=True, reset_between_tasks=True),
    "arm4_warn": Arm(lint=True, negative=True, priors=True, prescreen_skip=False),
    "arm_text_memory": Arm(lint=True, text_memory=True),
    "arm4S_hegel_speed_mem": Arm(lint=True, negative=True, priors=True, speed_memory=True),
    "arm4S_reset": Arm(lint=True, negative=True, priors=True, speed_memory=True,
                      reset_between_tasks=True),
}


class TextLessonMemory:
    """Family-specific observations for the prompt, with no decision rules."""

    def __init__(self) -> None:
        self._lessons: dict[str, dict[str, tuple[int, int]]] = {}
        self._clock = 0

    def record(self, family: str, feedback: EvalFeedback, code: str = "") -> None:
        if feedback.is_infra_error or feedback.prescreen_skipped:
            return
        if feedback.edge_qualified:
            # Transfer verbal observations without copying a solution into another task.
            features = [name for marker, name in (
                ("sin(", "sine"), ("cos(", "cosine"), ("tanh(", "saturation"),
                ("exp(", "exponentials"), ("log(", "logarithms"), ("**", "powers"),
                ("/", "division"), ("tl.dot(", "dot products"), ("tl.sum(", "reductions"),
            ) if marker in code]
            lesson = "Certified pass"
            if features:
                lesson += " using " + ", ".join(features[:3])
            lesson += ". Recheck edge cases when adapting the structure."
        elif feedback.passed:
            lesson = "Fix the edge-shape failure. Check ragged batch tails or parameter stability."
        elif feedback.failure_class:
            message = " ".join((feedback.normalized_signature or feedback.error_message).split())
            lesson = f"Avoid {feedback.failure_class}"
            if message and message != feedback.failure_class:
                lesson += f" — {message[:100]}"
        else:
            return
        lessons = self._lessons.setdefault(family, {})
        count, _ = lessons.get(lesson, (0, 0))
        self._clock += 1
        lessons[lesson] = (count + 1, self._clock)

    def format_lessons(self, task_family: str, max_chars: int = 300) -> str:
        lessons = self._lessons.get(task_family, {})
        ranked = sorted(lessons, key=lessons.get, reverse=True)
        return "\n".join(f"- {lesson}" for lesson in ranked)[:max(0, max_chars)]


def _history(tree: PositiveTree, limit: int, unit: str = "ms") -> str:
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
            detail = f"{verdict} {feedback.median_ms} {unit}, edge={feedback.edge_shape_ok}"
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
        self.text_memory = TextLessonMemory() if self.config.text_memory else None
        self._reset_search_memory()

    def _reset_search_memory(self) -> None:
        self.negative = NegativeTree() if self.config.negative else None
        self.bridge = PriorBridge(self.adapter.get_principles()) if self.config.priors else None
        self.speed_memory = SpeedMemory() if self.config.speed_memory else None

    def _prompt(self, task: TaskSpec, stall: dict) -> tuple[str, list[str], bool, str, tuple[str, ...]]:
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
            return self.render_prompt(fixed), [], False, "", ()

        parts = [fixed]

        def add(block: str) -> bool:
            nonlocal budget
            if block and len(block) + 1 <= budget:
                parts.append(block)
                budget -= len(block) + 1
                return True
            return False

        guards, speed_text, speed_rules = "", "", ()
        if self.speed_memory:
            speed_text, speed_rules = self.speed_memory.advise(task, max_chars=140)
        if self.text_memory:
            guards = self.text_memory.format_lessons(task.family, 300)
        elif self.negative:
            # The directive joins lines with " | ". Reserve its full cost so
            # even a long list of pitfalls leaves the speed advice intact.
            limit = 300 - len(speed_text) - 3 if speed_text else 300
            guards = self.negative.format_top_pitfalls(task.family, limit)
            if self.bridge:
                guards = guards[:max(0, limit - 2 * guards.count("\n"))]
            guards = "\n".join(filter(None, (guards, speed_text)))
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
            active_guards = guards.splitlines()
            directive = self.bridge.build_aufhebung_directive(stall, gap, active_guards)
            lifted = add(directive)
        elif self.negative and stall["dead_loop_detected"]:
            add("Dead loop detected. Change the failing approach.")
        if guards and not lifted:
            heading = "Lessons" if self.text_memory else "T- pitfalls"
            if not add(heading + "\n" + guards):
                speed_rules = ()
        unit = getattr(self.adapter, "objective_label", "ms")
        add(self.positive.format_incumbent_summary(min(180, budget - 1), unit=unit))
        incumbent_fn = getattr(self.adapter, "format_incumbent_code", None)
        if incumbent_fn:
            add(incumbent_fn(self.positive.best_artifact, self.positive.best_feedback,
                             self.positive.best_stock_artifact, self.positive.best_stock_feedback, 220))
        add(_history(self.positive, budget - 1, unit))
        return self.render_prompt("\n".join(parts)), ids, lifted, gap, speed_rules

    def _generate(self, prompt: str, seed: int) -> CandidateArtifact:
        raw, tokens, truncated, gen_s = self.generate(prompt, seed)
        code, error = self.adapter.extract_code(raw)
        return CandidateArtifact(raw, code, code is not None, error, tokens, truncated, gen_s)

    def _screen(
        self, artifact: CandidateArtifact, task: TaskSpec,
    ) -> tuple[EvalFeedback | None, tuple[str, ...], bool]:
        """Return any early rejection, ordered rule matches and the T- veto decision."""
        code = artifact.code
        if code is None:
            return EvalFeedback(False, "llm_parse_or_truncation",
                                artifact.parse_error or "Missing complete artifact", "extraction"), (), False
        errors = self.adapter.generic_lint(code, task) if self.config.lint else []
        hits = self.negative.prescreen(self.adapter, code, task) if self.negative else []
        rule_ids = tuple(node.rule_id for node, _ in hits)
        would_skip = self.negative.should_skip(rule_ids) if self.negative else False
        rejection = None
        if errors:
            category = errors[0].split(":", 1)[0][:64]
            rejection = EvalFeedback(False, f"lint/{category}", "\n".join(errors), errors[0],
                                     lint_skipped=True)
        elif would_skip and self.config.prescreen_skip:
            first = hits[0][0]
            message = "[T-] " + " | ".join(hint for _, hint in hits)
            rejection = EvalFeedback(False, first.failure_class, message, first.signature,
                                     prescreen_skipped=True)
        return rejection, rule_ids, would_skip

    def _evaluate(self, artifact: CandidateArtifact, task: TaskSpec, job: str) -> EvalFeedback:
        rejection, rule_ids, would_skip = self._screen(artifact, task)
        if rejection is None:
            assert artifact.code is not None
            feedback = self.adapter.evaluate(artifact.code, task, job)
            feedback.lint_skipped = feedback.prescreen_skipped = False
        else:
            feedback = rejection
        feedback.lint_hit = feedback.lint_skipped
        feedback.t_minus_matched = bool(rule_ids)
        feedback.t_minus_would_skip = would_skip
        feedback.prescreen_hit_rules = rule_ids
        return feedback

    def _validate_replay(self, row: TrialRecord, task: TaskSpec, artifact: CandidateArtifact) -> None:
        # Rendering advances the speed exploration counter exactly once per turn,
        # including the fifth match on which no advice is shown.
        stall = self.positive.stall_state()
        prompt, ids, lifted, gap, speed_rules = self._prompt(task, stall)
        if hasattr(self.generation_hook, "verify_prompt"):
            self.generation_hook.verify_prompt(row.arm, row.task_idx, row.turn, row.seed, prompt)
        rejection, rule_ids, would_skip = self._screen(artifact, task)
        lint_skip = rejection is not None and rejection.lint_skipped
        prescreen_skip = rejection is not None and rejection.prescreen_skipped
        # Lint diagnostics can themselves produce a learned rule.
        wrong_diagnostics = rejection is not None and (
            row.failure_class != rejection.failure_class
            or row.normalized_signature != rejection.normalized_signature
            or row.error_message != rejection.error_message
        )
        if (row.retrieved_principles != ids or row.aufhebung_triggered is not lifted
                or row.gap_class != gap
                or not isinstance(row.speed_advice_rules, (tuple, list))
                or tuple(row.speed_advice_rules) != speed_rules
                or row.dead_loop_detected is not stall["dead_loop_detected"]
                or row.perf_stall_detected is not stall["perf_stall_detected"]
                or type(row.t_minus_size) is not int
                or row.t_minus_size != (len(self.negative.nodes) if self.negative else 0)
                or type(row.prompt_chars) is not int or row.prompt_chars != len(prompt)
                or row.lint_hit is not lint_skip or row.lint_skipped is not lint_skip
                or row.t_minus_matched is not bool(rule_ids) or row.t_minus_would_skip is not would_skip
                or not isinstance(row.prescreen_hit_rules, (tuple, list))
                or tuple(row.prescreen_hit_rules) != rule_ids
                or row.prescreen_skipped is not prescreen_skip or wrong_diagnostics
                or type(row.reward) not in (int, float)
                or row.reward != _reward(row.feedback(), self.positive.best_feedback)):
            raise ValueError("Checkpoint disagrees with reconstructed pre-turn state")

    def _learn(self, record: TrialRecord, task: TaskSpec, artifact: CandidateArtifact) -> None:
        """Apply the same transition to fresh and checkpointed turns."""
        feedback = record.feedback()
        if self.speed_memory and not feedback.is_infra_error and feedback.edge_qualified and artifact.code:
            sig_fn = getattr(self.adapter, "extract_schedule_signature", None)
            if sig_fn:
                # Some adapters classify a schedule using the task's shape.
                try:
                    signature(sig_fn).bind(artifact.code, task)
                except TypeError:
                    sig = sig_fn(artifact.code)
                else:
                    sig = sig_fn(artifact.code, task)
                best = self.positive.best_feedback
                self.speed_memory.record_pass(task, record.task_idx, sig,
                                              feedback.median_ms, best.median_ms if best else None)
        self.positive.record(artifact, feedback)
        if feedback.is_infra_error:
            return
        if self.text_memory and artifact.extracted_ok:
            self.text_memory.record(task.family, feedback, artifact.code or "")
        if self.negative:
            if not feedback.lint_skipped:
                self.negative.hits.update(feedback.prescreen_hit_rules)
            if feedback.edge_qualified:
                for rule_id in feedback.prescreen_hit_rules:
                    self.negative.record_reversal(rule_id)
            elif artifact.extracted_ok and not feedback.prescreen_skipped:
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
        if self.config.reset_between_tasks:
            self._reset_search_memory()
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
            self._validate_replay(row, task, artifact)
            self._learn(row, task, artifact)

        for turn in range(len(trials) + 1, self.turns + 1):
            stall = self.positive.stall_state()
            prompt, ids, lifted, gap, speed_rules = self._prompt(task, stall)
            assert len(prompt) <= MAX_PROMPT_CHARS
            seed = generation_seed(self.base_seed, task_idx, turn)
            generate = partial(self._generate, prompt, seed)
            artifact = (self.generation_hook(self.arm, task_idx, turn, seed, prompt, generate)
                        if self.generation_hook else generate())
            meta = getattr(self.generate, "last_call_meta", None)
            feedback = self._evaluate(artifact, task, f"{self.arm}_t{task_idx}_{turn}")
            values = asdict(feedback)
            values.update(speed_advice_rules=speed_rules, **generation_metadata(meta))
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
