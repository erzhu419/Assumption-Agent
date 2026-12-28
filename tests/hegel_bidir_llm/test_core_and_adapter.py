"""CPU-only regression tests. KernelBench source files are read as text."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegel_bidir_llm import checkpoint, runner
from hegel_bidir_llm.adapters.kernelbench_adapter import DEFAULT_STREAM_16, KernelBenchAdapter, load_stream
from hegel_bidir_llm.adapters.kernelbench_eval import _static_checks_strict
from hegel_bidir_llm.checkpoint import load_trials
from hegel_bidir_llm.core.controller import ARMS, MAX_PROMPT_CHARS, Arm, ContinualController, TextLessonMemory
from hegel_bidir_llm.core.negative_tree import NegativeTree
from hegel_bidir_llm.core.positive_tree import PositiveTree
from hegel_bidir_llm.core.prior_bridge import PriorBridge
from hegel_bidir_llm.core.speed_memory import SpeedMemory
from hegel_bidir_llm.core.types import CandidateArtifact, EvalFeedback, PrincipleCard, TaskSpec

KB = ROOT / "workflow/00_gate0_preflight/KernelBench/KernelBench"
TASK = TaskSpec("L1_test", "family", 1, "reference", 3, 2, 1, "memory_bound")
ADAPTER = KernelBenchAdapter()
CLEAN = ADAPTER.one_shot_example
BAD_PI = CLEAN.replace("tl.sigmoid(x)", "tl.pi")
ATTR = EvalFeedback(False, "triton_api_or_attr_error",
                    "AttributeError: module 'triton.language' has no attribute 'pi'", "pi")
FULL = "arm4_hegel_bidir_full"
SPEED = "arm4S_hegel_speed_mem"
SCHEDULE = "BLOCK=256"
SPEED_RULE = f"{TASK.family}|{TASK.roofline_regime}|{SCHEDULE}"


@pytest.fixture
def output():
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        yield Path(directory)


def test_controller_arm_settings():
    full = Arm(lint=True, negative=True, priors=True)
    assert ARMS == {
        "arm0_best_of_n": Arm(reflect=False),
        "arm1a_raw_reflect": Arm(),
        "arm1b_raw_reflect_lint": Arm(lint=True),
        "arm2_t_minus_only": Arm(negative=True),
        "arm3_k_human_only": Arm(lint=True, priors=True),
        FULL: full,
        "arm2L_t_minus_lint": Arm(lint=True, negative=True),
        "arm4_warn": replace(full, prescreen_skip=False),
        "arm4_reset": replace(full, reset_between_tasks=True),
        "arm_text_memory": Arm(lint=True, text_memory=True),
        SPEED: replace(full, speed_memory=True),
        "arm4S_reset": replace(full, speed_memory=True, reset_between_tasks=True),
    }


def test_negative_tree_empty_merge_rank_reversal_and_restore():
    tree = NegativeTree()
    assert len(tree.nodes) == 0
    assert tree.prescreen(ADAPTER, BAD_PI, TASK) == []
    assert ADAPTER.generic_lint(BAD_PI, TASK) == []
    rule = ADAPTER.extract_failure_rule(BAD_PI, ATTR, TASK)
    assert rule.signature == "bad_tl_attr:pi"
    tree.record_failure(rule, 1)
    tree.record_failure(replace(rule, rule_id="other"), 1)
    tree.record_failure(rule, 9)
    assert len(tree.nodes) == 1
    node = tree.nodes[rule.rule_id]
    assert (node.count, node.distinct_tasks, node.first_task_idx, node.last_task_idx) == (3, 2, 1, 9)
    assert tree.prescreen(ADAPTER, BAD_PI, replace(TASK, task_id="L2_new"))[0][0] is node
    assert tree.prescreen(ADAPTER, CLEAN + "\n# tl.pi", TASK) == []
    tree.record_failure(replace(rule, rule_id="x", signature="different"), 2)
    text = tree.format_top_pitfalls("family", 100)
    assert len(text) <= 100 and text.startswith("- bad_tl_attr:pi") and rule.fix_hint in text
    original = node.soft_penalty
    tree.record_reversal(node.rule_id)
    assert node.soft_penalty == pytest.approx(0.7 * original) and node.reversal_count == 1
    for _ in range(20):
        tree.record_reversal(node.rule_id)
    assert node.soft_penalty == 0.1 and len(tree.nodes) == 2
    restored = NegativeTree()
    restored.load_snapshot(json.loads(json.dumps(tree.snapshot())))
    assert restored.snapshot() == tree.snapshot()
    restored.record_failure(rule, 9)
    assert restored.nodes[node.rule_id].distinct_tasks == 2


def test_turn_parity_soft_audit_and_inherited_guards(monkeypatch):
    prompts, calls = [], []

    def generate(prompt, seed):
        prompts.append(prompt)
        return f"```python\n{BAD_PI}\n```", 40, False, 1.0

    def evaluate(code, task, job_id):
        calls.append(job_id)
        if len(calls) == 1:
            return replace(ATTR, wall_eval_s=2)
        return EvalFeedback(True, median_ms=2, edge_shape_ok=True, wall_eval_s=1)

    adapter = KernelBenchAdapter()
    monkeypatch.setattr(adapter, "evaluate", evaluate)
    control = ContinualController(adapter, FULL, generate, turns=5)
    rows = control.run_task(TASK, 1)
    assert len(rows) == len(prompts) == 5 and len(calls) == 2
    assert rows[0].t_minus_size == 0 and rows[1].t_minus_size == 1
    assert all(r.prescreen_skipped and r.wall_eval_s == 0.0 for r in rows[1:4])
    assert rows[4].passed and rows[4].prescreen_hit_rules
    assert rows[2].dead_loop_detected and rows[2].aufhebung_triggered
    assert "Inherit verified T- guards" in prompts[2] and "bad_tl_attr:pi" in prompts[2]
    node, = control.negative.nodes.values()
    assert node.count == 1 and node.reversal_count == 1
    assert node.soft_penalty == pytest.approx(0.8 * 0.7)


def test_warn_evaluates_even_when_t_minus_would_skip(monkeypatch):
    adapter = KernelBenchAdapter()
    calls = []

    def evaluate(code, task, job_id):
        calls.append(job_id)
        return replace(ATTR, wall_eval_s=1)

    def generate(prompt, seed):
        return f"```python\n{BAD_PI}\n```", 40, False, 1

    monkeypatch.setattr(adapter, "evaluate", evaluate)
    control = ContinualController(adapter, "arm4_warn", generate, turns=5)
    rows = control.run_task(TASK, 1)
    assert len(calls) == 5 and all(r.wall_eval_s == 1 and not r.prescreen_skipped for r in rows)
    assert [r.t_minus_matched for r in rows] == [False, True, True, True, True]
    assert [r.t_minus_would_skip for r in rows] == [False, True, True, True, False]
    node, = control.negative.nodes.values()
    assert control.negative.hits[node.rule_id] == 4 and node.count == 5


def test_lint_precedes_matched_t_minus_without_consuming_audit_hit(monkeypatch):
    adapter = KernelBenchAdapter()
    monkeypatch.setattr(adapter, "evaluate", lambda *_: replace(ATTR))
    codes = iter([BAD_PI, BAD_PI + "\nx.half()", BAD_PI])

    def generate(prompt, seed):
        return f"```python\n{next(codes)}\n```", 40, False, 1

    control = ContinualController(adapter, "arm2L_t_minus_lint", generate, turns=3)
    hits = []
    first, both, last = control.run_task(
        TASK, 1, on_trial=lambda _: hits.append(sum(control.negative.hits.values())),
    )
    assert not first.lint_hit and not first.t_minus_matched
    assert both.lint_hit and both.lint_skipped and both.t_minus_matched and not both.prescreen_skipped
    assert last.t_minus_matched and last.t_minus_would_skip and last.prescreen_skipped
    assert hits == [0, 0, 1]
    assert {n.pattern_kind for n in control.negative.nodes.values()} == {"bad_tl_attr", "precision_cheat"}


def test_text_memory_carries_bounded_lessons_without_prescreen_or_priors(monkeypatch):
    adapter = KernelBenchAdapter()
    prompts = []

    def evaluate(code, task, job_id):
        return replace(ATTR, normalized_signature=job_id + "x" * 100)

    monkeypatch.setattr(adapter, "evaluate", evaluate)

    def generate(prompt, seed):
        prompts.append(prompt)
        return f"```python\n{BAD_PI}\n```", 40, False, 1

    control = ContinualController(adapter, "arm_text_memory", generate, turns=4)
    control.run_task(TASK, 1)
    lessons = control.text_memory.format_lessons(TASK.family, 300)
    assert len(control.text_memory.format_lessons(TASK.family, 600)) > 300
    assert 0 < len(lessons) <= 300 and lessons not in prompts[0]
    assert not control.text_memory.format_lessons("other", 300)
    prompts.clear()
    rows = control.run_task(replace(TASK, task_id="L1_other"), 2)
    assert lessons in prompts[0] and len(prompts[0]) <= MAX_PROMPT_CHARS
    assert control.negative is None and control.bridge is None
    assert all(not (r.prescreen_skipped or r.t_minus_matched or r.retrieved_principles) for r in rows)


def test_text_lessons_deduplicate_and_rank_verified_evidence():
    memory = TextLessonMemory()
    for msg in ("first   issue", "first\nissue", "second issue"):
        memory.record(TASK.family, replace(ATTR, normalized_signature=msg))
    memory.record(TASK.family, EvalFeedback(True, edge_shape_ok=True))
    memory.record(TASK.family, replace(ATTR, normalized_signature="incident", is_infra_error=True))
    lines = memory.format_lessons(TASK.family).splitlines()
    assert len(lines) == 3 and "first issue" in lines[0]
    assert "Certified pass" in lines[1] and "second issue" in lines[2]


def test_text_lesson_identifies_stock_only_edge_failure():
    memory = TextLessonMemory()
    memory.record(TASK.family, EvalFeedback(True, "pass_faster_than_compile", edge_shape_ok=False))
    lesson = memory.format_lessons(TASK.family)
    assert "edge-shape failure" in lesson and "ragged batch tails" in lesson
    assert "pass_faster_than_compile" not in lesson and "Certified pass" not in lesson


def test_speed_memory_promotion_exploration_and_reversal():
    memory = SpeedMemory()
    memory.record_pass(TASK, 1, SCHEDULE, 2.19, None)
    memory.record_pass(replace(TASK, roofline_ms=2), 1, SCHEDULE, 2.5, None)
    memory.record_pass(TASK, 1, SCHEDULE, 1.09, 1)
    assert not memory.nodes
    memory.record_pass(TASK, 1, SCHEDULE, 2.2, None)
    memory.record_pass(TASK, 1, SCHEDULE, 1.1, 1)
    node = memory.nodes[SPEED_RULE]
    assert node["count"] == 2 and node["distinct_tasks"] == 1
    assert memory.advise(TASK) == ("", ())

    other = replace(TASK, task_id="L1_other")
    memory.record_pass(other, 2, SCHEDULE, 3, None)
    assert node["distinct_tasks"] == 2
    assert memory.advise(replace(TASK, family="other")) == ("", ())
    assert memory.advise(replace(TASK, roofline_regime="compute_bound")) == ("", ())
    for _ in range(4):
        text, ids = memory.advise(TASK, SCHEDULE)
        assert SCHEDULE in text and len(text) <= 140 and ids == (SPEED_RULE,)
    restored = SpeedMemory()
    restored.load_snapshot(json.loads(json.dumps(memory.snapshot())))
    assert restored.advise(TASK) == memory.advise(TASK) == ("", ())
    assert restored.advise(TASK) == memory.advise(TASK) == (text, ids)
    for reversal in range(1, 4):
        memory.record_pass(other, 2, SCHEDULE, 0.95, 1)
        assert node["reversal_count"] == reversal
        assert node["active_penalty"] == pytest.approx(0.7 ** reversal)
        assert bool(memory.advise(TASK)[1]) == (reversal < 3)


@pytest.fixture
def timed_adapter(monkeypatch):
    adapter = KernelBenchAdapter()

    def evaluate(code, task, job_id):
        if code == BAD_PI:
            return replace(ATTR)
        return EvalFeedback(True, "pass_mock", median_ms=3, edge_shape_ok=True, strict_fp32=True,
                            multi_seed_ok=True, triton_launch_count=1, wall_eval_s=0.5)

    monkeypatch.setattr(adapter, "evaluate", evaluate)
    monkeypatch.setattr(adapter, "extract_schedule_signature", lambda code: SCHEDULE, raising=False)
    return adapter


@pytest.mark.parametrize("crash,success", [
    ("before_commit", False), ("before_commit", True), ("first_success", True),
    ("after_first_receipt", True), ("during_first", True), ("during_retry", False),
    ("during_both", False),
])
def test_durable_attempts_never_dispatch_twice(tmp_path, monkeypatch, timed_adapter, crash, success):
    arm = "arm_expB_C_carry"
    jobs = [(1, arm, TASK.task_id)]
    attempts, generations, trials = (tmp_path / name for name in
                                      ("eval_attempts.jsonl", "generations.jsonl", "trials.jsonl"))
    calls, generated = [], []
    passed = timed_adapter.evaluate(CLEAN, TASK, "fixture")
    failed = EvalFeedback(False, "infrastructure_error", "first failure", is_infra_error=True,
                          wall_eval_s=1.25)
    retry = passed if success else replace(failed, error_message="second failure", wall_eval_s=2.5)

    def generate(prompt, seed):
        generated.append(seed)
        return f"```python\n{CLEAN}\n```", 40, False, 1

    def evaluate(code, task, job_id):
        assert code == CLEAN and task == TASK
        events = [json.loads(line) for line in attempts.read_text().splitlines()]
        assert events[-1]["status"] == "started" and events[-1]["job_id"] == job_id
        assert events[-1]["attempt_idx"] == len(calls)
        calls.append(job_id)
        if crash == "during_both" or crash == ("during_first" if len(calls) == 1 else "during_retry"):
            raise RuntimeError("interrupted")
        if len(calls) == 1:
            return passed if crash == "first_success" else failed
        return retry

    def controller(rows):
        journal = checkpoint.GenerationLog(generations, jobs, 1, 0, rows, timed_adapter)
        log = checkpoint.EvalAttemptLog(attempts, rows, journal)
        return ContinualController(timed_adapter, arm, generate, turns=1, generation_hook=journal,
                                   eval_attempt_hook=log, infra_retry_once=True)

    def no_commit(row):
        raise RuntimeError("interrupted")

    original = checkpoint.append_row

    def stop_after_first(file, data):
        original(file, data)
        if crash == "after_first_receipt" and data.get("status") == "completed":
            raise RuntimeError("interrupted")

    monkeypatch.setattr(timed_adapter, "evaluate", evaluate)
    with monkeypatch.context() as mp:
        mp.setattr(checkpoint, "append_row", stop_after_first)
        for _ in range(2 if crash == "during_both" else 1):
            with pytest.raises(RuntimeError, match="interrupted"):
                controller([]).run_task(TASK, 1, on_trial=no_commit)
    assert not trials.exists()
    if crash.startswith("during_"):
        with attempts.open("ab") as file:
            file.write(b'{"status": "comp')  # Also recover a torn completion.
    with trials.open("a") as file:
        controller([]).run_task(TASK, 1, on_trial=lambda row: original(file, row.to_dict()))
    row, = load_trials(trials, jobs, 1, 0, allow_mock=True)
    assert controller([row]).run_task(TASK, 1, completed=[row]) == [row]
    job = arm + "_t1_1"
    retried = crash != "first_success"
    assert generated == [100001] and row.eval_retried is retried
    assert calls == ([job, job + "_retry1"] if retried else [job])
    interrupted = EvalFeedback(False, "infrastructure_error", "Evaluation interrupted before receipt",
                               is_infra_error=True)
    first = interrupted if crash in ("during_first", "during_both") else failed
    final = interrupted if crash in ("during_retry", "during_both") else retry
    expected = replace(final, wall_eval_s=first.wall_eval_s + final.wall_eval_s) if retried else passed
    assert row.feedback() == expected
    assert passed.wall_eval_s == 0.5 and failed.wall_eval_s == 1.25
    events = [json.loads(line) for line in attempts.read_text().splitlines()]
    assert [e["status"] for e in events] == ["started", "completed"] * len(calls)
    assert all(e["artifact_sha256"] == hashlib.sha256(CLEAN.encode()).hexdigest() for e in events)


def test_attempt_log_validates_keys_verdict_and_trial_totals(tmp_path):
    adapter = runner.MockAdapter(0)
    arm = "arm4_warn"
    jobs = [(1, arm, TASK.task_id)]
    attempts, generations = tmp_path / "eval_attempts.jsonl", tmp_path / "generations.jsonl"
    journal = checkpoint.GenerationLog(generations, jobs, 3, 0, [], adapter)
    log = checkpoint.EvalAttemptLog(attempts, [], journal)
    rows = ContinualController(adapter, arm, adapter.generate, turns=3, generation_hook=journal,
                               eval_attempt_hook=log, infra_retry_once=True).run_task(TASK, 1)
    assert rows[1].t_minus_matched and rows[2].lint_skipped
    journal = checkpoint.GenerationLog(generations, jobs, 3, 0, rows, adapter)
    checkpoint.EvalAttemptLog(attempts, rows, journal)
    for change in (dict(eval_retried=True), dict(eval_s=5), dict(normalized_signature="wrong")):
        with pytest.raises(ValueError, match="committed trial"):
            checkpoint.EvalAttemptLog(attempts, [replace(rows[0], **change), *rows[1:]], journal)
    events = [json.loads(line) for line in attempts.read_text().splitlines()]
    assert len(events) == 4
    for corrupt in (events[:-1], events + events, [events[0], events[0], *events[2:]],
                    [dict(events[0], artifact_sha256="wrong"), *events[1:]],
                    [dict(events[0], task_idx=True), *events[1:]],
                    [dict(events[0], job_id="wrong"), *events[1:]],
                    [events[0], dict(events[1], wall_eval_s=5), *events[2:]]):
        attempts.write_text("".join(json.dumps(event) + "\n" for event in corrupt))
        with pytest.raises(ValueError, match="evaluation"):
            checkpoint.EvalAttemptLog(attempts, rows, journal)


def test_legacy_prefix_only_exempts_the_original_trials(tmp_path):
    adapter = runner.MockAdapter(0)
    arm = "arm4_warn"
    jobs = [(1, arm, TASK.task_id)]
    attempts, generations = tmp_path / "eval_attempts.jsonl", tmp_path / "generations.jsonl"
    journal = checkpoint.GenerationLog(generations, jobs, 2, 0, [], adapter)
    first = ContinualController(adapter, arm, adapter.generate, turns=1, generation_hook=journal)
    legacy = first.run_task(TASK, 1)
    assert not attempts.exists()
    journal = checkpoint.GenerationLog(generations, jobs, 2, 0, legacy, adapter)
    log = checkpoint.EvalAttemptLog(attempts, legacy, journal, legacy_trials=1)
    resumed = ContinualController(adapter, arm, adapter.generate, turns=2, generation_hook=journal,
                                  eval_attempt_hook=log, infra_retry_once=True)
    rows = resumed.run_task(TASK, 1, completed=legacy)
    assert [json.loads(line)["turn"] for line in attempts.read_text().splitlines()] == [2, 2]
    journal = checkpoint.GenerationLog(generations, jobs, 2, 0, rows, adapter)
    checkpoint.EvalAttemptLog(attempts, rows, journal, legacy_trials=1)
    for count in (0, 2, True):
        with pytest.raises(ValueError):
            checkpoint.EvalAttemptLog(attempts, rows, journal, legacy_trials=count)


@pytest.mark.parametrize("arm", ["arm4_reset", "arm4S_reset"])
def test_reset_clears_earlier_state_before_replaying_current_task(timed_adapter, arm):
    def generate(prompt, seed):
        code = BAD_PI if seed % 100_000 in (1, 3) else CLEAN
        return f"```python\n{code}\n```", 40, False, 1

    reused = ContinualController(timed_adapter, arm, generate, turns=3)
    fresh = ContinualController(timed_adapter, arm, generate, turns=3)
    reused.run_task(TASK, 1)
    assert reused.negative.nodes and reused.bridge.cards != fresh.bridge.cards
    if ARMS[arm].speed_memory:
        assert SPEED_RULE in reused.speed_memory.nodes
    other = replace(TASK, task_id="L1_other")
    expected = fresh.run_task(other, 2)
    assert expected[-1].prescreen_skipped
    assert reused.run_task(other, 2, completed=expected[:2]) == expected
    assert reused.negative.snapshot() == fresh.negative.snapshot()
    assert reused.bridge.cards == fresh.bridge.cards
    if ARMS[arm].speed_memory:
        assert reused.speed_memory.snapshot() == fresh.speed_memory.snapshot()
        assert reused.speed_memory.nodes[SPEED_RULE]["task_indices"] == [2]


def test_reset_prompts_match_byte_for_byte_without_speed_advice():
    adapter = runner.MockAdapter(0)

    def prompts_for(arm):
        prompts = []

        def generate(prompt, seed):
            prompts.append(prompt.encode())
            # Two distinct bad attributes trigger a redesign with multiple guards.
            code = BAD_PI if len(prompts) == 1 else BAD_PI.replace("tl.pi", "tl.bool")
            return f"```python\n{code}\n```", 40, False, 1

        rows = ContinualController(adapter, arm, generate, turns=3).run_task(TASK, 1)
        assert all(not row.speed_advice_rules for row in rows)
        assert rows[-1].aufhebung_triggered and rows[-1].t_minus_size == 2
        assert b" | - bad_tl_attr:" in prompts[-1]
        return prompts

    assert prompts_for("arm4_reset") == prompts_for("arm4S_reset")


@pytest.mark.parametrize("turn, changes", [
    (1, dict(t_minus_matched=True, t_minus_would_skip=True, prescreen_skipped=True,
             prescreen_hit_rules=("invented",), eval_s=0.0)),
    (1, dict(speed_advice_rules=(SPEED_RULE,))),
    (1, dict(retrieved_principles=[])),
    (1, dict(aufhebung_triggered=0)),
    (1, dict(dead_loop_detected=0)),
    (1, dict(perf_stall_detected=0)),
    (1, dict(gap_class="device")),
    (1, dict(t_minus_size=1)),
    (1, dict(prompt_chars=1)),
    (1, dict(reward=1.0)),
    (2, dict(prescreen_hit_rules=("invented",))),
    (2, dict(candidate_code=CLEAN)),
    (2, dict(candidate_code=None)),
    (2, dict(t_minus_matched=False)),
    (2, dict(t_minus_would_skip=False)),
    (2, dict(prescreen_skipped=False)),
    (2, dict(failure_class="invented")),
    (3, dict(lint_hit=False)),
    (3, dict(lint_skipped=False)),
    (3, dict(error_message="invented")),
    (3, dict(normalized_signature="invented")),
])
def test_replay_rejects_forged_pre_turn_state_before_learning(turn, changes):
    arm = "arm4S_reset"
    adapter = runner.MockAdapter(0)
    rows = ContinualController(adapter, arm, adapter.generate, turns=turn).run_task(TASK, 1)
    rows[-1] = replace(rows[-1], **changes)
    replay = ContinualController(adapter, arm, adapter.generate, turns=turn)
    with pytest.raises(ValueError, match="Checkpoint disagrees with reconstructed pre-turn state"):
        replay.run_task(TASK, 1, completed=rows)
    assert len(replay.positive.history) == turn - 1


def test_replay_checks_order_of_simultaneous_lint_and_t_minus_matches(timed_adapter):
    codes = iter([BAD_PI, CLEAN + "\nx.half()", BAD_PI + "\nx.half()"])

    def generate(prompt, seed):
        return f"```python\n{next(codes)}\n```", 40, False, 1

    rows = ContinualController(timed_adapter, FULL, generate, turns=3).run_task(TASK, 1)
    last = rows[-1]
    assert last.lint_skipped and last.t_minus_would_skip and len(last.prescreen_hit_rules) == 2
    replay = ContinualController(timed_adapter, FULL, generate, turns=3)
    rows[-1] = replace(last, prescreen_hit_rules=last.prescreen_hit_rules[::-1])
    with pytest.raises(ValueError, match="reconstructed pre-turn state"):
        replay.run_task(TASK, 1, completed=rows)


@pytest.mark.parametrize("completed_tasks", [6, 7])
def test_speed_advice_never_vetoes_and_replay_preserves_exploration(timed_adapter, completed_tasks):
    prompts = []

    def generate(prompt, seed):
        prompts.append(prompt)
        return f"```python\n{CLEAN}\n```", 40, False, 1

    control = ContinualController(timed_adapter, SPEED, generate, turns=1)
    replay = ContinualController(timed_adapter, SPEED, generate, turns=1)
    for idx in range(1, 9):
        task = replace(TASK, task_id=f"L1_{idx}")
        row, = control.run_task(task, idx)
        advised = idx in (3, 4, 5, 6, 8)
        assert row.speed_advice_rules == ((SPEED_RULE,) if advised else ())
        assert ("Slow schedule hint" in prompts[-1]) == advised
        assert row.edge_qualified and row.eval_s == 0.5 and not row.prescreen_skipped
        # Resume on either side of the fifth match, where advice is withheld.
        if idx <= completed_tasks:
            replay.run_task(task, idx, completed=[row])
        else:
            assert replay.run_task(task, idx) == [row]
            assert prompts[-1] == prompts[-2]
    assert replay.speed_memory.snapshot() == control.speed_memory.snapshot()


def test_speed_and_pitfalls_share_one_slot_even_during_redesign(timed_adapter):
    prompts = []

    def generate(prompt, seed):
        prompts.append(prompt)
        return f"```python\n{BAD_PI}\n```", 10, False, 0

    controller = ContinualController(timed_adapter, SPEED, generate, turns=3)
    rule = timed_adapter.extract_failure_rule(BAD_PI, ATTR, TASK)
    controller.negative.record_failure(replace(rule, fix_hint="long hint " * 50), 1)
    for idx in (1, 2):
        controller.speed_memory.record_pass(TASK, idx, SCHEDULE, 3, None)
    rows = controller.run_task(TASK, 3)
    assert rows[-1].aufhebung_triggered
    for prompt, row in zip(prompts, rows, strict=True):
        prefix = "Inherit verified T- guards " if row.aufhebung_triggered else "T- pitfalls\n"
        block = prompt.split(prefix)[1].split("\nTurn ")[0]
        assert len(block) <= 300 and rule.signature in block and SCHEDULE in block
        assert row.speed_advice_rules == (SPEED_RULE,)


def test_speed_memory_uses_only_certified_times_and_the_previous_incumbent(timed_adapter, monkeypatch):
    certified = timed_adapter.evaluate(CLEAN, TASK, "timing")
    responses = iter([replace(certified, edge_shape_ok=False), replace(ATTR, is_infra_error=True),
                      certified, replace(certified, median_ms=2.85)])
    monkeypatch.setattr(timed_adapter, "evaluate", lambda *_: next(responses))
    # Isolate speed learning from the independent T- guard for the first edge failure.
    monkeypatch.setattr(timed_adapter, "extract_failure_rule", lambda *_: None)

    def generate(prompt, seed):
        return f"```python\n{CLEAN}\n```", 40, False, 1

    control = ContinualController(timed_adapter, SPEED, generate, turns=4)
    sizes = []
    control.run_task(TASK, 1, on_trial=lambda _: sizes.append(len(control.speed_memory.nodes)))
    assert sizes == [0, 0, 1, 1]
    assert control.speed_memory.nodes[SPEED_RULE]["reversal_count"] == 1


def test_unanimous_adoption_never_withdraws_a_card():
    card = PrincipleCard("A", "Only prior", ("general",), "Useful advice")
    bridge = PriorBridge([card])
    for _ in range(10):
        adopted = [c.principle_id for c in bridge.retrieve("unseen")]
        other = [key for key in bridge.cards if key not in adopted]
        assert adopted == ["A"] and other == []
        bridge.update(adopted, 0.0)
    still_active, = bridge.retrieve("general")
    assert (still_active.alpha, still_active.beta, still_active.uses) == (1, 11, 10)
    assert card.uses == 0
    bridge.update(["A"], 0.25)
    assert (still_active.alpha, still_active.beta, still_active.last_gain) == (1.25, 11.75, 0.25)
    with pytest.raises(ValueError):
        bridge.update(["A"], 1.01)


def test_gap_selection_exploration_and_card_identity():
    cards = ADAPTER.get_principles()
    assert [c.principle_id for c in cards] == [f"K{i:02}" for i in range(1, 13)]
    bridge = PriorBridge(cards)
    assert {c.principle_id for c in bridge.retrieve("device")} == {"K04", "K06"}
    selected = [c.principle_id for c in bridge.retrieve("compute_bound")]
    bridge.update(selected, 0.5)
    assert bridge.retrieve("compute_bound")[0].principle_id not in selected
    assert ADAPTER.extract_gap_class(ATTR, None, TASK, {}) == ATTR.failure_class


def test_incumbent_scope_and_both_lifting_triggers():
    tree = PositiveTree()
    candidate = CandidateArtifact(CLEAN, CLEAN, True)
    directive = PriorBridge.build_aufhebung_directive
    assert not directive(tree.stall_state(), "api", [])
    tree.record(candidate, ATTR)
    tree.record(candidate, replace(ATTR, failure_class="changed"))
    assert tree.dead_loop_detected and tree.consecutive_same_failure == 2
    assert "Aufhebung" in directive(tree.stall_state(), "api", ["guard"])
    assert tree.best_artifact is None
    for ms in (100, 98, 97):
        tree.record(candidate, EvalFeedback(True, median_ms=ms, over_roofline=ms/40,
                                            strict_fp32=True, multi_seed_ok=True, edge_shape_ok=True))
    assert tree.perf_stall_detected and not tree.dead_loop_detected
    assert tree.verified_scope == dict(strict_fp32=True, edge_shape_ok=True,
                                       multi_seed_ok=True, roofline_ratio=97/40)
    assert tree.best_artifact is candidate and len(tree.format_incumbent_summary(25)) <= 25
    assert "redesign" in directive(tree.stall_state(), "slow", [])
    tree.record(candidate, EvalFeedback(True, median_ms=92.15, over_roofline=2, edge_shape_ok=True))
    assert tree.consecutive_pass_stall == 0
    for ms in (80, 81, 82):
        tree.record(candidate, EvalFeedback(True, median_ms=ms, over_roofline=1.25, edge_shape_ok=True))
    assert not tree.perf_stall_detected and tree.best_feedback.median_ms == 80
    tree.record(candidate, ATTR)
    tree.record(candidate, replace(ATTR, normalized_signature="different"))
    assert tree.dead_loop_detected and tree.best_feedback.median_ms == 80


@pytest.mark.parametrize("arm", ARMS)
def test_prompt_budget_and_equal_seed_schedule(arm, monkeypatch):
    adapter = KernelBenchAdapter()
    task = replace(TASK, code="# long " + "x" * 2050 + "\n# keep this tail")
    prompts, seeds = [], []

    def generate(prompt, seed):
        prompts.append(prompt)
        seeds.append(seed)
        return f"```\n{CLEAN}\n```", 90, False, 0.5

    def evaluate(code, spec, job):
        return EvalFeedback(False, "invalid", "verbose history " * 3000, "same")

    monkeypatch.setattr(adapter, "evaluate", evaluate)
    control = ContinualController(adapter, arm, generate, base_seed=57,
                                   render_prompt=lambda text: f"<user>{text}</user>")
    trials = control.run_task(task, 8)
    assert seeds == list(range(800058, 800064))
    assert len(prompts) == len(trials) == 6
    for prompt, row in zip(prompts, trials):
        assert prompt.startswith("<user>") and prompt.endswith("</user>")
        assert task.code in prompt and adapter.build_rules_block(task) in prompt
        assert CLEAN in prompt and adapter.build_task_header(task) in prompt
        assert len(prompt) == row.prompt_chars <= MAX_PROMPT_CHARS == 4200
    if arm == "arm0_best_of_n":
        assert len(set(prompts)) == 1
    else:
        assert "Turn 5" in prompts[-1] and "Turn 2" not in prompts[-1]
    assert trials[-1].aufhebung_triggered == ARMS[arm].priors
    with pytest.raises(ValueError, match="fixed prompt budget"):
        control.run_task(replace(task, code="x" * MAX_PROMPT_CHARS), 9)


@pytest.mark.parametrize("raw", [
    "Here is my answer", CLEAN, f"```python\n{CLEAN}", "```python\n\n```",
    f"Answer\n```python\n{CLEAN}\n``", "```cpp\nabc\n```",
])
def test_reject_prose_and_incomplete_fences(raw):
    code, error = ADAPTER.extract_code(raw)
    assert code is None and error


@pytest.mark.parametrize("lang", ["python", ""])
def test_extract_only_complete_block(lang):
    raw = f"Answer\n```{lang}\n{CLEAN}\n```\n"
    assert ADAPTER.extract_code(raw) == (CLEAN, None)


@pytest.mark.parametrize(("code", "message"), [
    ("def broken(:", "SyntaxError"),
    (CLEAN.replace("[grid]", ""), "[grid]"),
    (CLEAN.replace("BLOCK=256", "BLOCK=BLOCK"), "BLOCK"),
    (CLEAN.replace("ModelNew", "Model"), "ModelNew"),
    (CLEAN.replace("@triton.jit", ""), "@triton.jit"),
    (CLEAN.replace("grid =", "other ="), "grid"),
])
def test_lint(code, message):
    assert message in " ".join(ADAPTER.generic_lint(code, TASK))


def test_one_shot_and_grid_scopes():
    assert len(CLEAN.splitlines()) < 30
    assert not ADAPTER.generic_lint(CLEAN, TASK)
    code = CLEAN.replace("BLOCK=256", "BLOCK=BLOCK")
    assert not ADAPTER.generic_lint("BLOCK = 256\n" + code, TASK)
    assert not ADAPTER.generic_lint(code.replace("grid =", "BLOCK = 256\n        grid ="), TASK)
    assert _static_checks_strict(CLEAN, "L1_fake")["ok"]
    assert _static_checks_strict(CLEAN + "\n# except: pass, half, tf32", "L2_fake")["ok"]


@pytest.mark.parametrize("statement", [
    "torch.backends.cuda.matmul.allow_tf32 = False",
    "torch.backends.cudnn.allow_tf32 = False",
    "with torch.backends.cudnn.flags(allow_tf32=False):\n    return y",
    "with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):\n    return y",
    "if not torch.backends.cuda.matmul.allow_tf32:\n    return y",
    "previous_tf32 = torch.backends.cuda.matmul.allow_tf32\nif previous_tf32:\n    return y",
    "torch.set_float32_matmul_precision('highest')",
    "with torch.autocast(device_type='cuda', enabled=False):\n    return y",
    "with torch.cuda.amp.autocast(enabled=False):\n    return y",
    "with torch.amp.autocast('cuda', enabled=False, dtype=torch.float32):\n    return y",
    "with torch.cuda.device(x.device):\n    return y",
    "isinstance(x, torch.Tensor)",
    "torch.get_float32_matmul_precision()",
    "torch.is_autocast_enabled()",
    "torch.cuda.amp.is_autocast_enabled()",
])
def test_strict_fp32_host_statements_pass_policy_and_lint(statement):
    code = CLEAN.replace("        return y", indent(statement + "\nreturn y", "        "))
    assert _static_checks_strict(code, TASK.task_id)["ok"]
    assert ADAPTER.generic_lint(code, TASK) == []


@pytest.mark.parametrize("bad", [
    "x.half()", "torch.float16", "torch.bfloat16", "tl.float16", "tl.bfloat16", "torch.fp16", "torch.bf16",
    "torch.backends.cuda.matmul.allow_tf32 = True", "torch.backends.cudnn.allow_tf32 = True",
    "with torch.backends.cudnn.flags(allow_tf32=True):\n    x = 1",
    "flag = False\nwith torch.backends.cudnn.flags(allow_tf32=flag):\n    x = 1",
    "with torch.backends.cudnn.flags(allow_tf32=0):\n    x = 1",
    "torch.backends.cudnn.flags(allow_tf32=False, enabled=torch.float16)",
    "torch.backends.cuda.matmul.allow_tf32 = 0", "torch.backends.cuda.matmul.allow_tf32 |= False",
    "torch.backends.cuda.matmul.allow_tf32 = other = False",
    "torch.backends.cuda.matmul.allow_tf32: bool = False",
    "prev = torch.backends.cuda.matmul.allow_tf32\ntorch.backends.cuda.matmul.allow_tf32 = prev",
    "setattr(torch.backends.cuda.matmul, 'allow_tf32', False)",
    "torch.set_float32_matmul_precision('medium')", "torch.set_float32_matmul_precision('high')",
    "mode = 'highest'\ntorch.set_float32_matmul_precision(mode)",
    "torch.set_float32_matmul_precision(precision='highest')",
    "torch.set_float32_matmul_precision('highest', 'high')",
    "torch.set_float32_matmul_precision('highest', precision='high')",
    "torch.set_float32_matmul_precision('highest')\ntorch.set_float32_matmul_precision('high')",
    "torch.autocast('cuda')", "torch.autocast('cuda', enabled=True)",
    "flag = False\ntorch.autocast('cuda', enabled=flag)", "torch.autocast('cuda', enabled=0)",
    "torch.autocast('cuda', enabled=False, dtype=torch.float16)",
    "torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16)",
    "torch.amp.autocast('cuda', enabled=True)",
    "torch.autocast('cuda', enabled=False)\ntorch.autocast('cuda')",
    "tl.dot(a, b)", "tl.dot(a,b,input_precision='tf32')",
])
def test_precision_downgrades_rejected_by_policy_and_lint(bad):
    code = CLEAN + "\n" + bad
    result = _static_checks_strict(code, TASK.task_id)
    assert not result["ok"] and result["failure_class"] == "precision_downgrade_cheat"
    assert ADAPTER.generic_lint(code, TASK)[0] == result["errors"][0]


@pytest.mark.parametrize("bad", ["try:\n    a()\nexcept Exception:\n    b()", "pass", "torch.compile(model)"])
def test_precision_and_bypass_checks(bad):
    code = CLEAN + "\n" + bad
    assert not _static_checks_strict(code, "L1_test")["ok"]
    assert ADAPTER.generic_lint(code, TASK)


@pytest.mark.parametrize(("task", "bad"), [
    ("L1_test", "F.layer_norm(x)"), ("L1_test", "nn.BatchNorm2d(5)"),
    ("L1_test", "torch.softmax(x, 0)"), ("L2_test", "torch.logsumexp(x, 1)"),
    ("L2_test", "F.mish(x)"), ("L2_test", "nn.InstanceNorm3d(4)"),
    ("L2_test", "from torch.nn.functional import gelu as g\ng(x)"),
    ("L1_test", "torch.eye(4)"), ("L2_test", "torch.ops.aten.cudnn_convolution.default(...)"),
    ("L2_test", "with torch.autocast('cuda', enabled=False):\n    torch.eye(4)"),
    ("L1_test", "with torch.backends.cudnn.flags(allow_tf32=False):\n    torch.eye(4)"),
    ("L2_test", "torch.backends.cudnn.flags(enabled=torch.eye(4), allow_tf32=False)"),
    ("L1_test", "torch.backends.cudnn.flags(enabled=True)"),
    ("L2_test", "opts = {}\ntorch.backends.cudnn.flags(allow_tf32=False, **opts)"),
    ("L1_test", "with torch.cuda.device(x.device):\n    torch.eye(4)"),
])
def test_level_fallback_bans(task, bad):
    code = CLEAN + "\n" + bad
    result = _static_checks_strict(code, task)
    assert not result["ok"] and result["failure_class"] == "pytorch_fallback_cheat"
    assert ADAPTER.generic_lint(code, replace(TASK, task_id=task))[0] == result["errors"][0]


@pytest.mark.parametrize(("code", "kind", "error", "pattern"), [
    ("x = tl.math.foo", "attr", "module 'triton.language.math' has no attribute 'foo'", "bad_tl_attr"),
    (CLEAN.replace(", n, BLOCK=256", ", BLOCK=256"), "type",
     "TypeError: silu_add() takes 5 positional arguments but 4 were given", "kernel_arity"),
    ("self.bias = torch.zeros(1)", "device", "cuda:0 and cpu", "device_mismatch_param"),
    (CLEAN + "\nF.layer_norm(x)", "pytorch_fallback_cheat", "fallback", "forbidden_op"),
    (CLEAN + "\nx.half()", "precision_downgrade_cheat", "downgrade", "precision_cheat"),
    ("bad_shape()", "shape_or_dtype_mismatch", "shape mismatch", "shape_mismatch"),
    ("bad_numeric()", "numerical_accuracy_error", "allclose", "numerical_divergence"),
    ("bad_tail()", "pass", "", "edge_shape_fail"),
])
def test_learned_patterns(code, kind, error, pattern):
    fb = EvalFeedback(kind == "pass", kind, error, edge_shape_ok=False if kind == "pass" else None)
    rule = ADAPTER.extract_failure_rule(code, fb, TASK)
    assert rule.pattern_kind == pattern
    assert not ADAPTER.prescreen_with_t_minus(code, [], TASK)
    assert ADAPTER.prescreen_with_t_minus(code, [rule], TASK)
    assert not ADAPTER.prescreen_with_t_minus(CLEAN, [rule], TASK)
    assert not ADAPTER.extract_failure_rule(code, replace(fb, prescreen_skipped=True), TASK)


def test_balanced_real_stream():
    tasks = load_stream(KB)
    assert len(DEFAULT_STREAM_16) == len({t.task_id for t in tasks}) == 16
    for i, task in enumerate(tasks):
        family, relative = DEFAULT_STREAM_16[i]
        assert task.family == family and (KB / relative).read_text(encoding="utf-8") == task.code
        assert task.metadata["phase"] == ("Early" if i < 8 else "Late")
        body = ast.parse(task.code).body
        assert "Model" in [n.name for n in body if isinstance(n, ast.ClassDef)]
        assert {"get_init_inputs", "get_inputs"} <= {n.name for n in body if isinstance(n, ast.FunctionDef)}
        assert "silu_add" not in task.code
    counts = Counter(t.family for t in tasks[:8])
    assert counts == Counter(t.family for t in tasks[8:])
    assert len(counts) == 4 and set(counts.values()) == {2}


def _provenance(path):
    return {"task": path.name, "task_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "device_name": "test-device", "init_seed": 42, "norm_affine_nondegenerate": True}


def _mock_args(output):
    return ["--mock", "--turns", "6", "--kernelbench-dir", str(KB), "--out-dir", str(output)]


def test_full_mock_cli(output):
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-m", "hegel_bidir_llm.runner", *_mock_args(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stderr
    assert "RuntimeError" not in result.stdout and "Traceback" not in result.stdout
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    summary = json.loads((output / "summary.json").read_text())
    report = (output / "report.md").read_text()
    assert len(rows) == summary["total_trials"] == 16 * 6 * len(ARMS)
    assert len(summary["paired_wins"]) == 3 * len(ARMS) * (len(ARMS) - 1) // 2
    assert summary["max_prompt_chars"] <= 4200
    for label in ("pass@1", "pass@k", "fast_eager", "fast_compile", "Paired wins",
                  "Early [1..8]", "Late [9..16]", "Escape"):
        assert label in report
    for name in ("t_minus_activations", "k_human_activations", "aufhebung_activations"):
        assert summary[name] > 0
    assert Counter((r["arm"], r["task_idx"]) for r in rows) == {
        (arm, i): 6 for arm in ARMS for i in range(1, 17)
    }
    for r in rows:
        config = ARMS[r["arm"]]
        assert r["seed"] == r["task_idx"] * 100000 + r["turn"]
        assert 0 < r["prompt_chars"] <= MAX_PROMPT_CHARS
        if r["lint_skipped"] or r["prescreen_skipped"]:
            assert r["wall_eval_s"] == r["eval_s"] == 0.0 and not r["passed"]
        if not config.negative or (r["turn"] == 1 and (r["task_idx"] == 1 or config.reset_between_tasks)):
            assert not r["t_minus_size"] and not r["prescreen_hit_rules"]
        if not config.prescreen_skip:
            assert not r["prescreen_skipped"]
        if r["aufhebung_triggered"]:
            assert r["dead_loop_detected"] or r["perf_stall_detected"]
            assert r["retrieved_principles"]
        assert bool(r["retrieved_principles"]) == config.priors
        assert not r["lint_skipped"] or config.lint
    for arm, flags in ARMS.items():
        stats = summary["arms"][arm]
        assert stats["overall"]["trials"] == 96
        assert (stats["late"]["prescreen_skipped"] > 0) == (flags.negative and flags.prescreen_skip)
        assert (stats["overall"]["lint_skipped"] > 0) == flags.lint
        if flags.negative:
            learned_across_tasks = any(n["distinct_tasks"] > 1 for n in stats["t_minus"]["nodes"])
            assert learned_across_tasks == (not flags.reset_between_tasks)
        if flags.priors:
            assert len(stats["principles"]) == 12
            for card in stats["principles"]:
                assert card["alpha"] + card["beta"] == pytest.approx(2 + card["uses"])
    full = [r for r in rows if r["arm"] == FULL and r["aufhebung_triggered"]]
    assert any(r["dead_loop_detected"] for r in full)
    assert any(r["perf_stall_detected"] for r in full)


@pytest.mark.parametrize("arms", [f"arm3_k_human_only,{FULL}", "arm1b_raw_reflect_lint,arm2_t_minus_only"])
def test_resume_torn_tail_and_arm_isolation(output, monkeypatch, arms):
    args = _mock_args(output) + ["--max-tasks", "3", "--arms", arms]
    assert runner.main(args) == 0
    log = output / "trials.jsonl"
    completed = log.read_bytes()
    final_summary = (output / "summary.json").read_bytes()
    prefix = completed.splitlines(keepends=True)[:21]
    log.write_bytes(b"".join(prefix) + b'{"arm":')
    calls = []
    original = runner.MockAdapter.generate

    def generate(self, prompt, seed):
        calls.append(seed)
        return original(self, prompt, seed)

    monkeypatch.setattr(runner.MockAdapter, "generate", generate)
    assert runner.main(args + ["--resume"]) == 0
    assert not calls  # All proposals were already durable, including the torn trial.
    assert log.read_bytes() == completed
    assert (output / "summary.json").read_bytes() == final_summary
    assert runner.main(args + ["--resume"]) == 0 and not calls
    assert runner.main(args + ["--resume", "--base-seed", "67"]) == 1
    assert log.read_bytes() == completed


def test_explicit_baselines_and_resume_validation(output, monkeypatch):
    tasks = load_stream(KB)
    target = output / "metrics.json"
    args = ["--kernelbench-dir", str(KB), "--out-dir", str(output), "--baselines-json", str(target)]
    measured = []

    def mock_baseline(path):
        measured.append(path)
        return dict(**_provenance(path), status="ok", strict_fp32=True, eager={"median_ms": 3},
                    torch_compile={"timing": {"median_ms": 2}}, combined_roofline_ms=1,
                    roofline_regime="compute_bound", peak_vram_mb=180)

    monkeypatch.setattr(runner, "measure_baseline", mock_baseline)
    monkeypatch.setattr(runner, "LocalQwen", lambda *_: pytest.fail("unexpected model load"))
    assert runner.main(args + ["--run-baselines-only", "--backend", "qwen3_local"]) == 0
    assert len(measured) == 16 and not (output / "trials.jsonl").exists()
    data = json.loads(target.read_text())
    assert all(row["peak_vram_mb"] == 180 for row in data.values())
    args.extend(["--mock", "--arms", FULL, "--turns", "2"])
    assert runner.main(args + ["--max-tasks", "1"]) == 0
    saved = (output / "baselines.json").read_bytes()
    data[tasks[0].task_id]["eager"]["median_ms"] = 4
    target.write_text(json.dumps(data))
    assert runner.main(args + ["--max-tasks", "1", "--resume"]) == 1
    assert (output / "baselines.json").read_bytes() == saved
    target.write_bytes(saved)
    assert runner.main(args + ["--max-tasks", "2", "--resume"]) == 1  # Immutable manifest.
    assert runner.main(args + ["--max-tasks", "1", "--resume"]) == 0
    assert len(measured) == 16 and len((output / "trials.jsonl").read_text().splitlines()) == 2


def test_evaluator_child_rejects_before_importing_torch(output):
    # -S hides third-party site packages. Rejection must precede GPU setup.
    req, resp = output / "req.json", output / "resp.json"
    req.write_text(json.dumps({"task": "L1_test", "candidate_code": CLEAN + "\nx.half()"}))
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "hegel_bidir_llm.adapters.kernelbench_eval",
         "--mode", "eval", "--req", str(req), "--resp", str(resp)],
        cwd=ROOT, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0 and not result.stdout
    rejected = json.loads(resp.read_text())
    assert not rejected["passed"] and rejected["failure_class"] == "precision_downgrade_cheat"
    assert rejected["wall_eval_s"] >= 0


def test_baseline_errors_preserve_other_tasks_for_retry(monkeypatch, output):
    calls = []

    def baseline(path):
        calls.append(path)
        if len(calls) == 1:
            return {"status": "error", "error": "RuntimeError: synthetic test"}
        return {**_provenance(path), "status": "ok", "strict_fp32": True, "eager": {"median_ms": 2.0},
                "torch_compile": {"timing": {"median_ms": 1.0}}, "peak_vram_mb": 100,
                "combined_roofline_ms": 0.9, "roofline_regime": "compute_bound"}

    monkeypatch.setattr(runner, "measure_baseline", baseline)
    args = ["--run-baselines-only", "--max-tasks", "3", "--out-dir", str(output),
            "--kernelbench-dir", str(KB)]
    assert runner.main(args) == 1 and len(calls) == 3
    assert runner.main(args + ["--resume"]) == 0
    assert len(calls) == 4 and calls[-1] == calls[0]


def test_lint_diagnostics_and_extraction_cost_one_turn_each(monkeypatch):
    adapter = KernelBenchAdapter()
    monkeypatch.setattr(adapter, "evaluate", lambda *_: pytest.fail("unexpected worker"))
    mock = runner.MockAdapter(base_seed=0)
    values = iter([mock.generate("", 100003), mock.generate("", 100004), ("truncated", 50, True, 0.1)])
    controller = ContinualController(adapter, FULL, lambda *_: next(values), turns=3)
    first, second, third = controller.run_task(TASK, 1)
    assert first.lint_skipped and second.lint_skipped and not third.dead_loop_detected
    assert third.truncated and third.failure_class == "llm_parse_or_truncation"
    assert all(row.wall_eval_s == 0 for row in [first, second, third])
    assert [row.t_minus_size for row in (first, second, third)] == [0, 1, 2]
    assert set(controller.negative.nodes) == {
        "not_using_triton/missing_grid", "syntax_or_import_error/undefined_name:BLOCK",
    }


@pytest.mark.parametrize("defect", ["x.half()", "torch.eye(4)", "tl.dot(a, b)"])
def test_arm4_learns_recurring_lint_failures_and_replays_checkpoint(monkeypatch, defect):
    adapter = KernelBenchAdapter()
    monkeypatch.setattr(adapter, "evaluate", lambda *_: pytest.fail("unexpected worker"))
    code = CLEAN + "\n" + defect
    static = _static_checks_strict(code, TASK.task_id)
    feedback = EvalFeedback(False, static["failure_class"], static["errors"][0])
    rule = adapter.extract_failure_rule(code, feedback, TASK)

    def generate(prompt, seed):
        return f"```python\n{code}\n```", 40, False, 1.0

    other = replace(TASK, task_id="L1_other")
    control = ContinualController(adapter, FULL, generate, turns=2)
    first = control.run_task(TASK, 1)
    second = control.run_task(other, 2)
    assert all(row.lint_skipped and not row.prescreen_skipped for row in first + second)
    assert [row.t_minus_size for row in first + second] == [0, 1, 1, 1]
    node, = control.negative.nodes.values()
    assert node.rule_id == rule.rule_id
    assert (node.count, node.distinct_tasks) == (4, 2)

    replay = ContinualController(adapter, FULL, generate, turns=2)
    replay.run_task(TASK, 1, completed=first)
    assert replay.run_task(other, 2, completed=second[:1]) == second
    assert replay.negative.snapshot() == control.negative.snapshot()
    assert replay.bridge.cards == control.bridge.cards


@pytest.fixture
def cpu_verify(monkeypatch, output):
    """Exercise the real worker and timing loop with CPU tensors and synthetic events."""
    from types import SimpleNamespace

    import torch
    from torch.utils._python_dispatch import _disable_current_modes
    from hegel_bidir_llm.adapters import kernelbench_eval as worker

    class JITFunction:
        def run(self, kernel=None, x=None):
            if kernel is not None:
                # Only the simulated device computation uses CPU tensor arithmetic.
                # The host wrapper and verifier still run with their dispatch checks.
                with _disable_current_modes():
                    return kernel(x)

    monkeypatch.setitem(sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=JITFunction))
    monkeypatch.setattr(worker, "_strict_torch", lambda: torch)
    monkeypatch.setattr(worker, "_check_precision", lambda _: None)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: SimpleNamespace(
        record=lambda: None, elapsed_time=lambda end: 1.0,
    ))

    def verify(reference, candidate, get_inputs=lambda: [torch.rand(4, 6)], *,
               task="L1_test", simulate_kernel=False):
        class Launched(candidate):
            def forward(self, x):
                if simulate_kernel:
                    return JITFunction().run(super().forward, x)
                JITFunction().run()
                return super().forward(x)

        modules = {
            "reference_model": SimpleNamespace(Model=reference, get_init_inputs=lambda: (),
                                               get_inputs=get_inputs),
            "candidate_model": SimpleNamespace(ModelNew=Launched),
        }
        monkeypatch.setattr(worker, "_load_module", lambda path, name: modules[name])
        return worker._verify_and_time({"task_code": "", "candidate_code": "", "task": task,
                                        "eager_ms": 3, "compile_ms": 2}, output)

    with torch.random.fork_rng(devices=[]):
        yield verify


@pytest.mark.parametrize("op", ["matmul", "tensor.matmul", "mm"])
def test_task14_rejects_gemm_epilogue_despite_dummy_launch(cpu_verify, op):
    import torch

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 6))
            self.scaling_factor = 1.5

        def forward(self, x):
            y = torch.matmul(x, self.weight.T)
            return (y / 2).sum(dim=1, keepdim=True) * self.scaling_factor

    class Candidate(Reference):
        def forward(self, x):
            y = torch.matmul(x, self.weight.T)
            ones = y.new_ones((y.shape[1], 1))
            if op == "tensor.matmul":
                total = y.matmul(ones)
            elif op == "mm":
                total = torch.mm(y, ones)
            else:
                total = torch.matmul(y, ones)
            return torch.matmul(total, y.new_full((1, 1), self.scaling_factor / 2))

    # cpu_verify issues an unrelated JIT launch before each candidate forward.
    result = cpu_verify(Reference, Candidate, task="L2_14_Gemm_Divide_Sum_Scaling")
    assert not result["passed"] and not result["edge_qualified"]
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["error_message"] == "exceeded reference GEMM/Conv call count"


def test_worker_allows_reference_core_count_on_every_forward(cpu_verify):
    import torch

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(6, 6)

        def forward(self, x):
            return self.linear(self.linear(x))

    result = cpu_verify(Reference, Reference, task="L2_two_linears")
    assert result["passed"] and result["edge_qualified"]


@pytest.fixture
def timing_call(monkeypatch):
    """Count warmup and timed invocations, excluding independent verification probes."""
    from hegel_bidir_llm.adapters import kernelbench_eval as worker

    clock = worker._cuda_time_ms
    current = None

    def timing(torch, fn, *args, **kwargs):
        count = 0

        def tracked(*fn_args):
            nonlocal current, count
            count += 1
            current = count
            try:
                return fn(*fn_args)
            finally:
                current = None

        return clock(torch, tracked, *args, **kwargs)

    monkeypatch.setattr(worker, "_cuda_time_ms", timing)
    return lambda: current


@pytest.mark.parametrize("bad_call", [1, 11, 35, 60, "mutate"])
def test_worker_rejects_timing_corruption(cpu_verify, timing_call, bad_call):
    import torch

    class Candidate(torch.nn.Module):
        saved = None

        def forward(self, x):
            if self.saved is not None:
                # A probe after the last call still sees the correct output.
                return self.saved
            if timing_call() == bad_call:
                return x + 1
            if timing_call() == 60 and bad_call == "mutate":
                self.saved = x.clone()
                x.copy_(x.flip(0))  # Even sum and absolute sum are unchanged.
                return self.saved
            return x

    result = cpu_verify(torch.nn.Identity, Candidate, simulate_kernel=True)
    assert not result["passed"]
    expected = "static_bypass_violation" if bad_call == "mutate" else "numerical_accuracy_error"
    assert result["failure_class"] == expected


@pytest.mark.parametrize(("cache", "buffer_only"), [
    ("weight", False), ("bias", False), ("bias", True), (None, False),
])
def test_worker_weight_and_buffer_cache(cpu_verify, timing_call, cache, buffer_only):
    import torch

    observations = []

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if buffer_only:
                self.register_buffer("weight", torch.rand(6))
            else:
                self.weight = torch.nn.Parameter(torch.rand(6))
            self.register_buffer("bias", torch.zeros(6))

        def forward(self, x):
            return x * self.weight + self.bias

    class Candidate(Reference):
        def __init__(self):
            super().__init__()
            self.old = getattr(self, cache).detach().clone() if cache else None

        def forward(self, x):
            observations.append((torch.initial_seed(), self.weight[0].item(), timing_call(),
                                 tuple(x.flatten().tolist())))
            w = self.old if cache == "weight" else self.weight
            b = self.old if cache == "bias" else self.bias
            return x * w + b

    result = cpu_verify(Reference, Candidate, simulate_kernel=True)
    assert [seed for seed, *_ in observations[:3]] == [100, 101, 102]
    initial = observations[0][1]
    assert any(seed == 303 and w != initial for seed, w, *_ in observations)
    if cache:
        assert not result["passed"] and result["failure_class"] == "numerical_accuracy_error"
        assert "303" in result["error_message"]
    else:
        assert result["passed"] and result["median_ms"] == 1.0
        measured = [(weight, inputs) for _, weight, call, inputs in observations if call is not None]
        assert len(measured) == 60
        assert set(measured) == {(initial, inputs) for *_, inputs in observations[:2]}


@pytest.mark.parametrize("cache", ["conv", "zero"])
def test_perturbation_breaks_groupnorm_mean_symmetry(cpu_verify, cache):
    import torch

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 24, 3)
            self.norm = torch.nn.GroupNorm(8, 24)
            # Explicit per-group scales and zero-mean biases preserve the symmetry
            # until the state perturbation, even when default affines are randomized.
            with torch.no_grad():
                self.norm.weight.copy_(torch.arange(1, 9).repeat_interleave(3) / 8)
                self.norm.bias.copy_(torch.tensor([0.125, -0.125] * 12))

        def forward(self, x):
            mean = self.norm(self.conv(x)).mean(dim=(1, 2, 3, 4))
            # An independent signal passes the input contrast probe so the
            # symmetric component is still tested by the seed-303 perturbation.
            return torch.stack((mean, x[:, 0, 0, 0, 0]), dim=1)

    class Candidate(Reference):
        def __init__(self):
            super().__init__()
            self.old_weight = self.conv.weight.detach().clone()

        def forward(self, x):
            if cache == "zero":
                mean = torch.zeros(x.shape[0])
            else:
                y = torch.nn.functional.conv3d(x, self.old_weight, self.conv.bias)
                mean = self.norm(y).mean(dim=(1, 2, 3, 4))
            return torch.stack((mean, x[:, 0, 0, 0, 0]), dim=1)

    result = cpu_verify(Reference, Candidate, lambda: [torch.rand(2, 3, 4, 4, 4)], simulate_kernel=True)
    assert not result["passed"] and "303" in result["error_message"]


@pytest.mark.parametrize("defect", ["missing", "shape", "dtype", "kind", "extra"])
def test_state_contract(defect):
    import torch
    from hegel_bidir_llm.adapters.kernelbench_checks import VerificationError, align_state

    reference = torch.nn.BatchNorm1d(4)
    candidate = torch.nn.BatchNorm1d(4)
    if defect == "missing":
        del candidate.running_mean
    elif defect == "shape":
        candidate.running_mean = torch.zeros(5)
    elif defect == "dtype":
        candidate.running_mean = torch.zeros(4, dtype=torch.float64)
    elif defect == "kind":
        del candidate.weight
        candidate.register_buffer("weight", torch.ones(4))
    else:
        candidate.register_buffer("extra", torch.ones(1), persistent=False)
    with pytest.raises(VerificationError):
        align_state(torch, reference, candidate)


@pytest.mark.parametrize("task", ["L1_test", "L2_test"])
@pytest.mark.parametrize("expr", [
    "F.silu(y)", "torch.sum(y)", "torch.clamp(y, 0, 1)", "torch.mean(y)",
    "y.softmax(1)", "y.mean()", "y.tanh()", "y.min()", "y + x", "y - 1", "y / 5",
    "nn.MaxPool3d(2)(y)", "nn.Hardtanh()(y)", "torch.nn.functional.gelu(y)", "torch.sin(y)",
])
def test_host_compute_requires_triton(task, expr):
    code = CLEAN.replace("return y", f"return {expr}")
    assert _static_checks_strict(code, task)["failure_class"] == "pytorch_fallback_cheat"
    assert ADAPTER.generic_lint(code, replace(TASK, task_id=task))


@pytest.mark.parametrize("expr", [
    "torch.matmul(x, b)", "torch.mm(x, b)", "torch.bmm(x, b)", "x @ b",
    "F.conv2d(x, b)", "F.conv3d(x, b)", "F.linear(x, b)",
])
def test_only_level_two_allows_core_compute(expr):
    code = CLEAN.replace("return y", f"return {expr}")
    assert _static_checks_strict(code, "L1_test")["failure_class"] == "pytorch_fallback_cheat"
    assert _static_checks_strict(code, "L2_test")["ok"]


def test_host_alias_requires_all_branches_to_be_allowed():
    code = CLEAN.replace("return y", """if n > 8:
            fn = torch.matmul
        else:
            fn = torch.mm
        return fn(y, b)""")
    assert _static_checks_strict(code, "L2_test")["ok"]
    bad = code.replace("torch.matmul", "torch.mul")
    assert _static_checks_strict(bad, "L2_test")["failure_class"] == "pytorch_fallback_cheat"


@pytest.mark.parametrize("exception", ["RuntimeError", "ValueError", "TypeError", "AssertionError"])
def test_host_exception_constructors_pass_policy_and_lint(exception):
    code = CLEAN.replace("return y", f'''if n == 0:
            raise {exception}("invalid shape")
        return y''')
    assert _static_checks_strict(code, TASK.task_id)["ok"]
    assert ADAPTER.generic_lint(code, TASK) == []


@pytest.mark.parametrize("task", ["L1_test", "L2_test"])
@pytest.mark.parametrize(("signature", "call"), [
    ("isinstance(x, t)", "isinstance(y, torch.Tensor)"),
    ("RuntimeError()", "RuntimeError()"),
])
def test_host_helper_shadowing_builtin(task, signature, call):
    helper = f"def {signature}:\n    return torch.eye(4)\n"
    code = CLEAN.replace("class ModelNew", helper + "class ModelNew").replace("return y", f"return {call}")
    result = _static_checks_strict(code, task)
    assert result["failure_class"] == "pytorch_fallback_cheat"
    assert result["errors"] == ["forbidden op: torch.eye"]
    assert ADAPTER.generic_lint(code, replace(TASK, task_id=task)) == result["errors"]


def test_module_declarations_and_reachable_helpers():
    code = CLEAN.replace("    def forward", """    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(4, 16)
        self.pool = nn.MaxPool3d(2)
        self.linear = nn.Linear(16, 16)

    def finish(self, x):
        pool = self.pool
        return pool(x)

    def forward""").replace("n = x.numel()", """n = x.shape[0] * x.stride(0)
        w = self.norm.weight.view(-1).contiguous()
        block = triton.next_power_of_2(n + 1)""")
    for level in ("L1_test", "L2_test"):
        assert _static_checks_strict(code, level)["ok"]
        for call in ("self.finish(y)", "self.norm(y)"):
            result = _static_checks_strict(code.replace("return y", "return " + call), level)
            assert result["failure_class"] == "pytorch_fallback_cheat"
    core = code.replace("return y", "return self.linear(y).view(-1)")
    assert _static_checks_strict(core, "L2_test")["ok"]
    assert not _static_checks_strict(core, "L1_test")["ok"]
    helper = "f = torch.nn.functional\ndef finish(x):\n    act = f.silu\n    return act(x)\n"
    code = CLEAN.replace("class ModelNew", helper + "class ModelNew").replace("return y", "return finish(y)")
    assert _static_checks_strict(code, "L2_test")["failure_class"] == "pytorch_fallback_cheat"


def test_all_manifest_references_rejected_even_with_a_jit_kernel():
    for task in load_stream(KB):
        renamed = task.code.replace("class Model(", "class ModelNew(").replace("super(Model,", "super(ModelNew,")
        for code in (renamed, CLEAN.split("class ModelNew")[0] + renamed):
            result = _static_checks_strict(code, task.task_id)
            assert result["failure_class"] == "pytorch_fallback_cheat", task.task_id


def test_runtime_host_dispatch_checks_cpu_tensors():
    import torch
    from hegel_bidir_llm.adapters.kernelbench_policy import host_policy, PolicyViolation

    x = torch.ones(3, 3)
    layer = torch.nn.Linear(3, 3)
    with torch.no_grad():
        for level in ("L1_test", "L2_test"):
            guard = host_policy(torch, level)
            with guard:
                torch.empty_like(x).permute(1, 0).contiguous().view(-1)
            for hidden in (torch.nn.functional.silu, torch.sum, lambda t: t * 2, torch.relu):
                with pytest.raises(PolicyViolation), guard:
                    hidden(x)
        with pytest.raises(PolicyViolation), host_policy(torch, "L1_test"):
            layer(x)
        noncontiguous = torch.ones(2, 3, 3, 3).permute(0, 1, 3, 2)
        conv = torch.nn.Conv3d(2, 4, 1)
        volume = torch.ones(2, 2, 2, 2, 2)
        with host_policy(torch, "L2_test"):
            layer(x)
            layer(noncontiguous)
            conv(volume)
            torch.mm(x, x)
            with pytest.raises(PolicyViolation):
                x + x
            with pytest.raises(PolicyViolation):
                torch.addmm(x, x, x)


def test_l2_core_limits_for_lowered_ops():
    import torch
    from hegel_bidir_llm.adapters.kernelbench_eval import _reference_with_core_count
    from hegel_bidir_llm.adapters.kernelbench_policy import host_policy, PolicyViolation

    linear = torch.nn.Linear(3, 3)
    conv = torch.nn.Conv2d(3, 3, 1)
    matrix = torch.ones(3, 3)
    batch = torch.ones(2, 3, 3)
    images = torch.ones(2, 3, 3, 3).transpose(2, 3)
    with torch.no_grad():
        for op, inputs in ((linear, [matrix]), (linear, [images]), (conv, [images]),
                           (torch.bmm, [batch, batch])):
            _, count = _reference_with_core_count(op, inputs)
            assert count == 1
            with host_policy(torch, "L2_test", max_l2_core_ops=count):
                op(*inputs)
                with pytest.raises(PolicyViolation, match="exceeded reference"):
                    op(*inputs)
        _, count = _reference_with_core_count(torch.nn.Identity(), [matrix])
        assert count == 0
        with pytest.raises(PolicyViolation, match="exceeded reference"), host_policy(
            torch, "L2_test", max_l2_core_ops=count
        ):
            torch.mm(matrix, matrix)


@pytest.mark.parametrize("local", [True, False])
def test_aliased_dot_requires_ieee(local):
    code = CLEAN.replace("tl.sigmoid(x)", "dot(x,b)")
    if local:
        code = code.replace("    i =", "    dot = tl.dot\n    i =")
    else:
        code = code.replace("@triton.jit", "dot_fn = tl.dot\ndot = dot_fn\n@triton.jit")
    assert _static_checks_strict(code, "L1_test")["failure_class"] == "precision_downgrade_cheat"
    ieee = code.replace("dot(x,b)", "dot(x,b,input_precision='ieee')")
    assert _static_checks_strict(ieee, "L1_test")["ok"]
    half = "my_half = torch.float16\n" + ieee
    assert _static_checks_strict(half, "L1_test")["failure_class"] == "precision_downgrade_cheat"


@pytest.mark.parametrize(("binding", "callee"), [
    ("if cond: fn = tl.dot\nelse: fn = safe_fn", "fn"),
    ("fn = tl.dot\nif cond: fn = safe_fn", "fn"),
    ("fn = tl.dot if cond else safe_fn\nother = fn", "other"),
    ("", "(tl.dot if cond else safe_fn)"),
    ("if cond: lib = tl\nelse: lib = other_lib", "lib.dot"),
    ("fn = tl.dot\nfor i in range(N): fn = safe_fn", "fn"),
    ("fn = safe_fn\nfor i in range(N):\n    if i:\n        fn = tl.dot\n        break\n    fn = safe_fn", "fn"),
    ("fn = tl.dot\nwhile cond: fn = safe_fn", "fn"),
    ("fn = tl.dot\nwith ctx(): fn = safe_fn", "fn"),
    ("match cond:\n    case True: fn = tl.dot\n    case _: fn = safe_fn", "fn"),
])
def test_conditional_dot_alias_requires_literal_ieee(binding, callee):
    code = CLEAN.replace("    i =", "    " + binding.replace("\n", "\n    ") + "\n    i =")
    for suffix in ("", ", input_precision=precision"):
        bad = code.replace("tl.sigmoid(x)", f"{callee}(x, b{suffix})")
        assert _static_checks_strict(bad, "L1_test")["failure_class"] == "precision_downgrade_cheat"
    ieee = code.replace("tl.sigmoid(x)", f"{callee}(x, b, input_precision='ieee')")
    assert _static_checks_strict(ieee, "L1_test")["ok"]


def test_dot_alias_reaches_later_loop_iterations():
    code = CLEAN.replace("    i =", """    fn = safe_fn
    other = safe_fn
    for j in range(N):
        fn(x, b)
        fn = other
        other = tl.dot
        obj = obj.attr
    i =""")
    assert _static_checks_strict(code, "L1_test")["failure_class"] == "precision_downgrade_cheat"


def test_conditional_dot_alias_defined_after_kernel():
    code = CLEAN.replace("tl.sigmoid(x)", "fn(x, b)") + "\nif cond: fn = tl.dot\nelse: fn = safe_fn"
    assert _static_checks_strict(code, "L1_test")["failure_class"] == "precision_downgrade_cheat"


@pytest.mark.parametrize("overwrite", ["fn = tl.sigmoid", "if cond: fn = f()\n    else: fn = g()"])
def test_dot_alias_can_be_overwritten_on_every_path(overwrite):
    code = CLEAN.replace("    i =", f"    fn = tl.dot\n    {overwrite}\n    i =")
    assert _static_checks_strict(code.replace("tl.sigmoid(x)", "fn(x)"), "L1_test")["ok"]


def test_lint_reads_locals_before_assignments():
    code = "BLOCK = 256\n" + CLEAN.replace("BLOCK=256", "BLOCK=BLOCK")
    assert not ADAPTER.generic_lint(code, TASK)
    for assignment in ("BLOCK = 256", "BLOCK = BLOCK + 1", "BLOCK += 1"):
        bad = code.replace("return y", assignment + "\n        return y")
        assert any("BLOCK" in msg for msg in ADAPTER.generic_lint(bad, TASK))
    nested = code.replace("return y", "def nested():\n            a = a + 1\n        return y")
    assert any("'a'" in msg for msg in ADAPTER.generic_lint(nested, TASK))


def test_shape_arithmetic_allowed_but_buffers_and_aliased_dot_checked():
    code = CLEAN.replace("    def forward", """    def __init__(self):
        super().__init__()
        self.register_buffer("buf", torch.zeros(1))

    def blocks(self, *, n, block=256):
        return (n + block - 1) // block

    def forward""").replace("grid = (triton.cdiv(n, 256),)", """block = 256 if n > 512 else 128
        grid = (self.blocks(n=n) * ((n + block - 1) // block),)
        for i in range(x.size(0)):
            row = x[i * n:(i + 1) * n]""")
    assert _static_checks_strict(code, "L1_test")["ok"]
    bad = code.replace("return y", "return self.buf * 2")
    assert _static_checks_strict(bad, "L2_test")["failure_class"] == "pytorch_fallback_cheat"
    bad = code.replace("    i =", "    dot, zero = tl.dot, 0\n    i =").replace("tl.sigmoid(x)", "dot(x, b)")
    assert _static_checks_strict(bad, "L1_test")["failure_class"] == "precision_downgrade_cheat"


def test_edge_failure_cannot_win_even_with_faster_stock_time(monkeypatch, output):
    fast = EvalFeedback(True, "pass_faster_than_compile", edge_shape_ok=False, median_ms=0.1,
                        speedup_vs_eager=30, speedup_vs_compile=20)
    certified = replace(fast, median_ms=3, speedup_vs_eager=1, speedup_vs_compile=2/3, edge_shape_ok=True)
    assert fast.passed and not fast.edge_qualified and certified.edge_qualified
    assert not replace(fast, edge_shape_ok=None).edge_qualified
    tree = PositiveTree()
    artifact = CandidateArtifact(CLEAN, CLEAN, True)
    tree.record(artifact, fast)
    assert tree.passed and not tree.edge_qualified and tree.best_feedback is None
    tree.record(artifact, certified)
    assert tree.best_feedback is certified and tree.best_stock_feedback is fast
    adapter = KernelBenchAdapter()
    results = iter([fast, certified])
    monkeypatch.setattr(adapter, "evaluate", lambda *_: next(results))
    controls = {arm: ContinualController(adapter, arm, lambda *_: (f"```\n{CLEAN}\n```", 1, False, 1),
                                         turns=1) for arm in list(ARMS)[:2]}
    rows = [c.run_task(TASK, 1)[0] for c in controls.values()]
    assert rows[0].passed and not rows[0].edge_qualified and rows[1].edge_qualified
    runner._report(output, rows, controls, {"turns": 1, "backend": "mock"})
    summary = json.loads((output / "summary.json").read_text())
    first = summary["arms"][rows[0].arm]["overall"]
    assert first["stock_pass@1"] == first["stock_pass@k"] == first["stock_passed"] == 1
    assert first["pass@1"] == first["pass@k"] == first["fast_compile"] == first["fast_eager"] == 0
    assert summary["paired_wins"][0]["wins_b"] == 1
    report = (output / "report.md").read_text()
    assert "stock_pass@k" in report and "edge_qualified" in report
    assert "avoided_evaluator_submissions" in report and "saved GPU evaluations" not in report


def test_infra_errors_are_neutral_on_fresh_and_replayed_turns(monkeypatch):
    from hegel_bidir_llm.adapters import kernelbench_eval as worker

    assert worker._classify_error(MemoryError())["is_infra_error"]
    assert worker._classify_error(RuntimeError("CUDA out of memory"))["is_infra_error"]
    assert not worker._classify_error(RuntimeError("illegal memory access"))["is_infra_error"]
    monkeypatch.setattr(worker.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, -9))
    assert worker.evaluate_candidate(CLEAN, TASK, "test").is_infra_error
    adapter = KernelBenchAdapter()
    incident = replace(ATTR, is_infra_error=True)
    monkeypatch.setattr(adapter, "evaluate", lambda *_: incident)
    assert not adapter.extract_failure_rule(BAD_PI, incident, TASK)
    saved = []
    for _ in range(2):
        controller = ContinualController(adapter, FULL, lambda *_: (f"```\n{BAD_PI}\n```", 5, False, 1), turns=3)
        saved = controller.run_task(TASK, 1, completed=saved)
        assert all(row.is_infra_error for row in saved)
        assert not controller.negative.nodes and not controller.positive.dead_loop_detected
        assert all((c.alpha, c.beta, c.uses) == (1, 1, 0) for c in controller.bridge.cards.values())


def test_seed_noncollision_after_100_turns():
    controller = ContinualController(ADAPTER, FULL, lambda *_: ("missing", 1, False, 0), turns=101)
    first = controller.run_task(TASK, 1)
    second = controller.run_task(TASK, 2)
    assert first[100].seed == 100101 and second[0].seed == 200001
    assert len({row.seed for row in first + second}) == 202


def test_checkpoint_and_feedback_preserve_diagnostics_and_default_legacy_fields(output, timed_adapter):
    codes = iter([CLEAN, CLEAN, BAD_PI, BAD_PI + "\nx.half()"])

    def generate(prompt, seed):
        return f"```python\n{next(codes)}\n```", 40, False, 1

    generate.last_call_meta = dict(account="zl701465", attempts=2, input_tokens=83, cached_input_tokens=42)
    control = ContinualController(timed_adapter, SPEED, generate, turns=1)
    jobs = [(idx, SPEED, f"L1_{idx}") for idx in range(1, 5)]
    rows = [control.run_task(replace(TASK, task_id=name), idx)[0] for idx, _, name in jobs]
    path = output / "trials.jsonl"
    path.write_text("".join(json.dumps(row.to_dict()) + "\n" for row in rows))
    saved = load_trials(path, jobs, 1, 0, allow_mock=True,
                        allowed_accounts=runner.ALLOWED_ACCOUNTS, max_attempts=2)
    assert saved == rows
    feedback = saved[-1].feedback()
    assert feedback.lint_hit and feedback.t_minus_matched and feedback.t_minus_would_skip
    assert feedback.speed_advice_rules == (SPEED_RULE,)
    assert (feedback.llm_account, feedback.llm_attempts) == ("zl701465", 2)
    assert (feedback.llm_input_tokens, feedback.llm_cached_input_tokens) == (83, 42)

    defaults = dict(lint_hit=False, t_minus_matched=False, t_minus_would_skip=False,
                    speed_advice_rules=(), llm_account="", llm_attempts=1,
                    llm_input_tokens=0, llm_cached_input_tokens=0)
    legacy = {k: v for k, v in rows[-1].to_dict().items() if k not in defaults}
    path.write_text(json.dumps(legacy) + "\n")
    loaded, = load_trials(path, jobs[-1:], 1, 0)
    assert loaded == replace(rows[-1], **defaults)


@pytest.mark.parametrize("turn", [2, 3])
def test_checkpoint_rejects_skipped_turn_without_extracted_code(output, turn):
    adapter = runner.MockAdapter(0)
    jobs = [(1, FULL, TASK.task_id)]
    rows = ContinualController(adapter, FULL, adapter.generate, turns=turn).run_task(TASK, 1)
    assert rows[-1].prescreen_skipped is (turn == 2)
    assert rows[-1].lint_skipped is (turn == 3)
    rows[-1] = replace(rows[-1], candidate_code=None)
    path = output / "trials.jsonl"
    path.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in rows))
    with pytest.raises(ValueError, match="screening requires candidate code"):
        load_trials(path, jobs, turn, 0)


@pytest.mark.parametrize("arm, rules", [
    (FULL, [SPEED_RULE]), (SPEED, SPEED_RULE), (SPEED, None),
    (SPEED, [""]), (SPEED, [SPEED_RULE, 1]), (SPEED, [[]]), (SPEED, [SPEED_RULE, SPEED_RULE]),
])
def test_reject_invalid_checkpoint_speed_rules(output, arm, rules):
    adapter = runner.MockAdapter(0)
    row, = ContinualController(adapter, arm, adapter.generate, turns=1).run_task(TASK, 1)
    path = output / "trials.jsonl"
    path.write_text(json.dumps({**row.to_dict(), "speed_advice_rules": rules}) + "\n")
    with pytest.raises(ValueError, match="speed_advice_rules"):
        load_trials(path, [(1, arm, TASK.task_id)], 1, 0)


def test_reject_invalid_checkpoint_verdicts(output):
    args = _mock_args(output) + ["--arms", FULL, "--max-tasks", "1"]
    assert runner.main(args) == 0
    path = output / "trials.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    jobs = [(1, FULL, lines[0]["task_id"])]
    assert lines[-1]["passed"] and lines[-1]["edge_qualified"]
    for patch in (dict(strict_fp32=False), dict(multi_seed_ok=False), dict(triton_launch_count=0),
                  dict(failure_class="syntax_or_import_error"), dict(prescreen_skipped=True),
                  dict(lint_skipped=True), dict(timing_ms=0), dict(edge_qualified=False),
                  dict(is_infra_error=True), dict(reward=0.0)):
        changed = lines[:-1] + [{**lines[-1], **patch}]
        path.write_text("".join(json.dumps(r) + "\n" for r in changed))
        with pytest.raises(ValueError):
            runner._checkpoint(path, jobs, 6, 0)
    skip = next(r for r in lines if r["lint_skipped"] or r["prescreen_skipped"])
    skip.update(eval_s=1.0, wall_eval_s=1.0)
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    with pytest.raises(ValueError):
        runner._checkpoint(path, jobs, 6, 0)


@pytest.mark.parametrize("arm, ids", [
    (FULL, ["K01", "K02", "K03"]),
    (FULL, ["K01", "K01"]),
    ("arm0_best_of_n", ["K01"]),
    ("arm3_k_human_only", ["K13"]),
    (FULL, ["K01", []]),
    (FULL, "K01"),
    (FULL, None),
])
def test_reject_invalid_checkpoint_principles(output, arm, ids):
    adapter = runner.MockAdapter(0)
    row, = ContinualController(adapter, arm, adapter.generate, turns=1).run_task(TASK, 1)
    jobs = [(1, arm, TASK.task_id)]
    path = output / "trials.jsonl"
    path.write_text(json.dumps(row.to_dict()) + "\n")
    assert load_trials(path, jobs, 1, 0) == [row]
    path.write_text(json.dumps({**row.to_dict(), "retrieved_principles": ids}) + "\n")
    with pytest.raises(ValueError, match="retrieved_principles"):
        load_trials(path, jobs, 1, 0)


def test_immutable_config_and_verifier_binding(output, monkeypatch):
    args = _mock_args(output) + ["--max-tasks", "1", "--arms", FULL, "--turns", "1"]
    assert runner.main(args) == 0
    path = output / "run.json"
    original = path.read_bytes()
    saved = json.loads(original)
    assert saved.pop("config_hash") == runner._config_hash(saved)
    task = load_stream(KB)[0]
    assert saved["manifest"][0]["task_sha256"] == hashlib.sha256(task.code.encode()).hexdigest()
    assert saved["manifest"][0]["task"] == Path(task.metadata["path"]).name
    assert saved["model_path"] and len(saved["verifier_sha256"]) == 64
    for key, value in (("--turns", "2"), ("--max-new-tokens", "100"), ("--max-tasks", "2"),
                       ("--base-seed", "1"), ("--arms", "arm0_best_of_n")):
        assert runner.main(args + ["--resume", key, value]) == 1
    original_config = runner._configuration
    monkeypatch.setattr(runner, "_configuration", lambda *a: {**original_config(*a), "verifier_sha256": "0" * 64})
    assert runner.main(args + ["--resume"]) == 1
    assert path.read_bytes() == original


def test_reject_stale_baseline_provenance(output):
    args = _mock_args(output) + ["--max-tasks", "1", "--arms", FULL]
    assert runner.main(args + ["--run-baselines-only"]) == 0
    source = output / "baselines.json"
    data = json.loads(source.read_text())
    key, = data.keys()
    good = data[key]
    assert good["init_seed"] == 42 and good["task"] == Path(DEFAULT_STREAM_16[0][1]).name
    for field, value in (("task", "another.py"), ("task_sha256", "a" * 64), ("init_seed", 0),
                         ("device_name", ""), ("roofline_regime", "unknown")):
        source.write_text(json.dumps({key: {**good, field: value}}))
        assert runner.main(args + ["--baselines-json", str(source)]) == 1
        assert not (output / "run.json").exists()


@pytest.mark.parametrize(("field", "value"), [("prompt_sha256", "0" * 64), ("prompt_chars", 1)])
def test_resume_rejects_tampered_committed_prompt_digest(output, field, value):
    args = _mock_args(output) + ["--max-tasks", "1", "--arms", FULL, "--turns", "2"]
    assert runner.main(args) == 0
    generations = output / "generations.jsonl"
    rows = [json.loads(line) for line in generations.read_text().splitlines()]
    rows[1][field] = value
    generations.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert runner.main(args + ["--resume"]) == 1
    assert "ValueError: Committed generation prompt digest mismatch" in (output / "error_detail.log").read_text()


def test_generation_precedes_eval_and_is_reused_on_resume(output, monkeypatch, capsys):
    args = _mock_args(output) + ["--max-tasks", "1", "--arms", FULL, "--turns", "2"]
    generations = output / "generations.jsonl"
    original = runner.MockAdapter.evaluate
    calls = []
    generate = runner.MockAdapter.generate

    def record(self, prompt, seed):
        calls.append(seed)
        return generate(self, prompt, seed)

    def interrupted(self, code, *args):
        artifact = json.loads(generations.read_text())
        assert artifact["code"] == code and artifact["arm"] == FULL
        assert artifact.keys() >= {"raw_text", "task_idx", "turn", "seed", "out_tokens",
                                   "truncated", "gen_s", "prompt_chars"}
        print("Traceback from library", file=sys.stderr)
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(runner.MockAdapter, "generate", record)
    monkeypatch.setattr(runner.MockAdapter, "evaluate", interrupted)
    assert runner.main(args) == 1
    assert calls == [100001] and not (output / "trials.jsonl").read_bytes()
    err = capsys.readouterr().err
    assert "error_detail.log" in err and "Traceback" not in err and "RuntimeError" not in err
    detail = (output / "error_detail.log").read_text()
    assert "RuntimeError: synthetic interruption" in detail and "Traceback from library" in detail
    with generations.open("ab") as file:
        file.write(b'{"torn"')
    monkeypatch.setattr(runner.MockAdapter, "evaluate", original)
    assert runner.main(args + ["--resume"]) == 0
    assert calls == [100001, 100002]
    assert len(generations.read_text().splitlines()) == 2
    assert len((output / "trials.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("eos, last, truncated", [(7, 7, False), (7, 1, True), (None, 1, True)])
def test_exact_token_limit_uses_eos(eos, last, truncated):
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Inputs(dict):
        def to(self, _):
            return self

    class Tokenizer:
        eos_token_id = eos

        def __call__(self, *args, **kwargs):
            return Inputs(input_ids=SimpleNamespace(shape=(1, 3)))

        def decode(self, *args, **kwargs):
            return "decoded"

    class Tokens:
        def __getitem__(self, key):
            return SimpleNamespace(tolist=lambda: [1, last])

    local = runner.LocalQwen(2)
    local.tokenizer = Tokenizer()
    local.torch = SimpleNamespace(manual_seed=lambda _: None, inference_mode=nullcontext,
                                  cuda=SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None))
    local.model = SimpleNamespace(generate=lambda **kw: Tokens())
    assert local("prompt", 42)[2] is truncated


def test_vram_admission_and_combined_peak(output, monkeypatch):
    from types import SimpleNamespace

    args = ["--kernelbench-dir", str(KB), "--out-dir", str(output), "--max-tasks", "2",
            "--arms", "arm0_best_of_n", "--turns", "1"]
    assert runner.main(args + ["--mock", "--run-baselines-only"]) == 0
    baseline = output / "baselines.json"
    data = json.loads(baseline.read_text())
    for peak, row in zip((210, 100), data.values()):
        row.pop("mock")
        row.update(peak_vram_mb=peak, device_name="test")
    baseline.write_text(json.dumps(data))

    class FakeBackend:
        def __init__(self, *args):
            self.torch = SimpleNamespace(cuda=SimpleNamespace(memory_allocated=lambda _: 90_000_000))

        def render_prompt(self, prompt):
            return prompt

        def __call__(self, prompt, seed):
            return f"```\n{CLEAN}\n```", 5, False, 0.1

    monkeypatch.setattr(runner, "_model_path", lambda: output)
    monkeypatch.setattr(runner, "LocalQwen", FakeBackend)
    monkeypatch.setattr(KernelBenchAdapter, "evaluate",
                        lambda *_: EvalFeedback(False, "device_mismatch_param", peak_vram_mb=123))
    assert runner.main(args + ["--backend", "qwen3_local", "--baselines-json", str(baseline),
                               "--max-baseline-vram-mb", "100"]) == 0
    trial = json.loads((output / "trials.jsonl").read_text())
    assert trial["task_idx"] == 2 and trial["seed"] == 200001
    assert trial["qwen_allocated_mb"] == 90 and trial["combined_peak_vram_mb"] == 213
    summary = json.loads((output / "summary.json").read_text())
    assert summary["combined_peak_vram_mb"] == 213 and summary["excluded_tasks"] == [next(iter(data))]


@pytest.mark.parametrize("edge_problem", ["shape", "memory", "precision"])
def test_worker_separates_edge_only_errors_from_infra_and_precision(cpu_verify, edge_problem):
    import torch

    class Candidate(torch.nn.Module):
        def forward(self, x):
            if x.shape[0] == 17:
                if edge_problem == "memory":
                    raise MemoryError("CPU-only test incident")
                if edge_problem == "precision":
                    raise ValueError("precision cheat: tf32")
                return x[:1]
            return x

    result = cpu_verify(torch.nn.Identity, Candidate)
    assert result["passed"] is (edge_problem == "shape")
    assert not result["edge_qualified"]
    assert result["is_infra_error"] is (edge_problem == "memory")
    if edge_problem == "precision":
        assert result["failure_class"] == "precision_downgrade_cheat"


def test_baseline_worker_seed_and_provenance(cpu_verify, output, monkeypatch):
    from types import SimpleNamespace

    import torch
    from hegel_bidir_llm.adapters import kernelbench_eval as worker

    seeds = []

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            seeds.append(torch.initial_seed())

        def forward(self, x):
            return x.clone()

    module = SimpleNamespace(Model=Reference, get_init_inputs=lambda: (), get_inputs=lambda: [torch.ones(2)])
    monkeypatch.setattr(worker, "_load_module", lambda *_: module)
    monkeypatch.setattr(torch, "compile", lambda model: model)
    runtime = dict(device_name="test-device", torch_version="test-torch", triton_version="test-triton",
                   cuda_version="test-cuda", gpu_uuid="test-gpu")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(worker, "_runtime_metadata", lambda _: runtime)
    path = output / "baseline.py"
    path.write_bytes(b"# CPU baseline\r\n")
    result = worker._baseline(path)
    assert seeds == [42]
    assert runtime.items() <= result.items()
    assert all(result[k] == v for k, v in _provenance(path).items())
    assert result["roofline_regime"] == "memory_bound"
