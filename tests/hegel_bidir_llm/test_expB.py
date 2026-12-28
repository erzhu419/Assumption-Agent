"""CPU-only regressions for Experiment B. Candidate code is never executed."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegel_bidir_llm import checkpoint, expB_runner as exp, runner
from hegel_bidir_llm.adapters import kernelbench_eval as worker
from hegel_bidir_llm.core import controller
from hegel_bidir_llm.core.controller import ContinualController
from hegel_bidir_llm.core.negative_tree import NegativeTree
from hegel_bidir_llm.core.types import EvalFeedback, FailureClassNode, TaskSpec
from hegel_bidir_llm.workers import gpu_eval_ipc_worker as ipc

C, R, D = "arm_expB_C_carry", "arm_expB_R_reset", "arm_expB_D_matched1b"
TASK = TaskSpec("L2_test", "family", 2, "reference", 3, 2, 1, "memory_bound")
RUNTIME = dict(device_name="fixture", torch_version="t", triton_version="tr",
               cuda_version="cu", gpu_uuid="gpu")
SEARCH_PIN = dict(RUNTIME, device_name="test device")
VERSIONS = ("cuda_version", "torch_version", "triton_version")


def _controller(arm=C, turns=1, **kwargs):
    adapter = runner.MockAdapter(0)
    return ContinualController(adapter, arm, adapter.generate, turns=turns, **kwargs)


def _donor_snapshot():
    donor = _controller()
    donor.run_task(replace(TASK, task_id="L2_donor"), 1)
    donor.negative.mark_all_as_donor()
    return json.loads(json.dumps(donor.negative.snapshot()))


def test_pitfall_provenance_only_counts_visible_lines():
    tree = NegativeTree()
    rule = FailureClassNode("b", "error", "old", "kind", "value", fix_hint="fix")
    tree.record_failure(rule, 1)
    tree.mark_all_as_donor()
    tree.record_failure(replace(rule, rule_id="a", signature="new"), 2)
    first = "- new — fix"
    both = first + "\n- old — fix"
    render = tree.format_top_pitfalls_with_meta
    assert render("", 0, 2) == ("", (), False, False)
    assert render("", 4, 2) == (first[:4], ("a",), False, False)
    assert render("", len(both) - 1, 2) == (first, ("a",), False, False)
    assert render("", len(first), 3) == (first, ("a",), True, False)
    assert render("", len(both), 2) == (both, ("a", "b"), True, True)
    assert tree.format_top_pitfalls("", len(both)) == both


def test_donor_handoff_and_pre_turn_replay():
    snapshot = _donor_snapshot()
    carry = _controller(initial_negative_snapshot=snapshot)
    assert carry.negative.snapshot() == snapshot
    row, = carry.run_task(TASK, 1)
    assert row.prior_task_advice_shown and row.donor_advice_shown
    assert row.displayed_rule_ids == tuple(snapshot["donor_rule_ids"])
    assert row.displayed_pitfall_chars == len(carry.negative.format_top_pitfalls(TASK.family, 300))
    assert carry.negative.nodes[row.displayed_rule_ids[0]].distinct_tasks == 2
    replay = _controller(initial_negative_snapshot=snapshot)
    replay.run_task(TASK, 1, completed=[row])
    assert replay.negative.snapshot() == carry.negative.snapshot()
    for change in (dict(prior_task_advice_shown=False), dict(donor_advice_shown=False),
                   dict(displayed_rule_ids=("other",)), dict(displayed_pitfall_chars=0)):
        with pytest.raises(ValueError, match="pre-turn"):
            _controller(initial_negative_snapshot=snapshot).run_task(
                TASK, 1, completed=[replace(row, **change)])
    for arm in (R, D):
        ctrl = _controller(arm, turns=2, initial_negative_snapshot=snapshot)
        for idx in (1, 2):
            first, second = ctrl.run_task(TASK, idx)
            assert not first.displayed_rule_ids and not first.donor_advice_shown
            assert bool(second.displayed_rule_ids) == (arm == R)
            assert not second.prior_task_advice_shown


@pytest.mark.parametrize("space", [0, 12, 25, 300, 375])
def test_neutral_stall_and_history_budget_even_without_visible_advice(space):
    stall = {"dead_loop_detected": True}
    fixed = _controller(D)._prompt(TASK, stall)[0]
    assert fixed.endswith("Dead loop detected. Change the failing approach.")
    snapshot = _donor_snapshot()
    with patch.object(controller, "_history", wraps=controller._history) as history:
        for arm, initial in ((C, snapshot), (C, None), (R, None), (D, None)):
            ctrl = _controller(arm, initial_negative_snapshot=initial, max_prompt_chars=len(fixed) + space)
            advice = {}
            prompt = ctrl._prompt(TASK, stall, 1, advice=advice)[0]
            assert prompt.startswith(fixed) and len(prompt) <= len(fixed) + space
            shown = initial is not None and space >= 300
            assert advice["donor_advice_shown"] is advice["prior_task_advice_shown"] is shown
            assert bool(advice["displayed_rule_ids"]) == shown == ("T- pitfalls" in prompt)
            assert advice["displayed_pitfall_chars"] == len(prompt.partition("\nT- pitfalls\n")[2])
        assert [call.args[1] for call in history.call_args_list] == [max(0, space - 300) - 1] * 4


@pytest.mark.parametrize("retry,recovered", [(True, True), (True, False), (False, False)])
def test_retry_same_candidate_once_and_learn_only_final_result(retry, recovered):
    initial = _donor_snapshot()
    ctrl = _controller(initial_negative_snapshot=initial, infra_retry_once=retry)
    ctrl.generate = Mock(wraps=ctrl.generate)
    failure = EvalFeedback(False, "infrastructure_error", wall_eval_s=2, is_infra_error=True)
    success = ctrl.adapter.evaluate(ctrl.adapter.one_shot_example, TASK, "fixture")
    ctrl.adapter.evaluate = Mock(side_effect=[failure, success if recovered else replace(failure)])
    row, = ctrl.run_task(TASK, 1)
    ctrl.generate.assert_called_once()
    attempts = ctrl.adapter.evaluate.call_args_list
    assert len(attempts) == 1 + int(retry)
    if retry:
        assert attempts[1].args[2] == attempts[0].args[2] + "_retry1"
    assert all(call.args[:2] == (row.candidate_code, TASK) for call in attempts)
    assert row.eval_retried is retry and row.is_infra_error is not recovered
    assert row.eval_s == (2.5 if recovered else 2 * len(attempts))
    assert row.t_minus_matched and row.t_minus_would_skip and not row.prescreen_skipped
    key, = row.prescreen_hit_rules
    assert ctrl.negative.hits[key] == ctrl.negative.nodes[key].reversal_count == int(recovered)
    assert len(ctrl.positive.history) == 1
    replay = _controller(initial_negative_snapshot=initial, infra_retry_once=retry)
    replay.generate = replay.adapter.evaluate = Mock(side_effect=AssertionError("unexpected call"))
    replay.run_task(TASK, 1, completed=[row])
    assert replay.negative.snapshot() == ctrl.negative.snapshot()


def test_prompt_ceiling_applies_to_generation_and_both_journals(tmp_path):
    assert _controller().max_prompt_chars == 4200
    fixed = _controller(D)._prompt(TASK, {})[0]
    task = replace(TASK, code=TASK.code + "x" * (5800 - len(fixed)))
    jobs = [(1, D, task.task_id)]
    trials, generations = tmp_path / "trials.jsonl", tmp_path / "generations.jsonl"
    with pytest.raises(ValueError, match="budget"):
        _controller(D).run_task(task, 1)
    ctrl = _controller(D, max_prompt_chars=5800)
    with pytest.raises(ValueError, match="budget"):
        ctrl.run_task(replace(task, code=task.code + "x"), 1)
    hook = checkpoint.GenerationLog(generations, jobs, 1, 0, [], ctrl.adapter, max_prompt_chars=5800)
    with pytest.raises(ValueError, match="budget"):
        hook(D, 1, 1, controller.generation_seed(0, 1, 1), "x" * 5801, pytest.fail)
    ctrl.generation_hook = hook
    row, = ctrl.run_task(task, 1)
    assert row.prompt_chars == 5800
    trials.write_text(json.dumps(row.to_dict()) + "\n")
    with pytest.raises(ValueError, match="budget"):
        checkpoint.load_trials(trials, jobs, 1, 0)
    with pytest.raises(ValueError, match="budget"):
        checkpoint.GenerationLog(generations, jobs, 1, 0, [row], ctrl.adapter)
    rows = checkpoint.load_trials(trials, jobs, 1, 0, max_prompt_chars=5800)
    log = checkpoint.GenerationLog(generations, jobs, 1, 0, rows, ctrl.adapter, max_prompt_chars=5800)
    replay = _controller(D, max_prompt_chars=5800, generation_hook=log)
    assert replay.run_task(task, 1, completed=rows) == [row]


def test_checkpoint_typed_advice_and_legacy_replay():
    arm = "arm2L_t_minus_lint"
    rows = _controller(arm, turns=2).run_task(TASK, 1)
    assert rows[1].displayed_rule_ids
    invalid = dict(displayed_rule_ids="id", displayed_pitfall_chars=True, eval_retried=1,
                   prior_task_advice_shown=0, donor_advice_shown="false")
    for key, bad in [*invalid.items(), ("displayed_rule_ids", [1]), ("displayed_pitfall_chars", -1)]:
        with pytest.raises(ValueError):
            checkpoint._trial_from_dict({**asdict(rows[1]), key: bad})
    restored = [checkpoint._trial_from_dict({k: v for k, v in asdict(row).items() if k not in invalid})
                for row in rows]
    assert not restored[1].displayed_rule_ids and not restored[1].eval_retried
    _controller(arm, turns=2).run_task(TASK, 1, completed=restored)


@pytest.fixture
def panel(tmp_path):
    root = tmp_path / "references"
    spec, baselines = {}, {}
    for phase in ("donor", "recipient"):
        spec[phase] = []
        spec[f"{phase}_counts"] = {"L2": 9, "L3": 5}
        for i in range(14):
            level = 2 if i < 9 else 3
            relative = f"level{level}/{i}_{phase}.py"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {phase} {i}\n")
            digest = sha256(path.read_bytes()).hexdigest()
            key = f"L{level}_{path.stem}"
            spec[phase].append(dict(task_id=key, family="gemm", relative_path=relative,
                                    level=level, task_sha256=digest, fixed_prompt_chars=1800))
            baselines[key] = {
                "task": path.name, "task_sha256": digest, "status": "ok", "init_seed": 42,
                "norm_affine_nondegenerate": True, "strict_fp32": True, "device_name": "test device",
                "eager": {"median_ms": 3.0}, "torch_compile": {"timing": {"median_ms": 2.0}},
                "combined_roofline_ms": 1.0, "roofline_regime": "memory_bound",
            }
    manifest, base = tmp_path / "panel.json", tmp_path / "baselines.json"
    manifest.write_text(json.dumps(spec))
    base.write_text(json.dumps(baselines))
    args = ["--manifest", str(manifest), "--kernelbench-dir", str(root), "--baselines-json", str(base)]
    return SimpleNamespace(args=args, manifest=manifest, base=base, root=root, spec=spec, baselines=baselines)


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("defect", ["length", "duplicate", "overlap", "level", "sha", "unknown", "norm", "path"])
def test_panel_validates_all_tasks_before_canary(panel, defect):
    donor, recipient = panel.spec["donor"], panel.spec["recipient"]
    if defect == "length":
        recipient.pop()
    elif defect == "duplicate":
        recipient[-1] = recipient[0]
    elif defect == "overlap":
        recipient[-1] = donor[-1]
    elif defect == "level":
        recipient[-1]["level"] = 2
    elif defect == "sha":
        (panel.root / recipient[-1]["relative_path"]).write_bytes(b"# drift")
    elif defect == "unknown":
        recipient[-1]["other"] = {}
    elif defect == "norm":
        panel.baselines[recipient[-1]["task_id"]]["norm_affine_nondegenerate"] = 1
    else:
        recipient[-1]["relative_path"] = "../outside.py"
    panel.manifest.write_text(json.dumps(panel.spec))
    panel.base.write_text(json.dumps(panel.baselines))
    with pytest.raises(ValueError):
        exp.load_panel(panel.manifest, panel.root, panel.base, mock=True)


def test_interleaving_and_byte_identical_resume_in_both_phases(panel, tmp_path, monkeypatch):
    runs = [tmp_path / name / "block_07" for name in ("whole", "resume")]
    args = panel.args + ["--mock", "--run-block", "7", "--max-donor-tasks", "3",
                         "--max-recipient-tasks", "4", "--turns", "4", "--base-seed", "83", "--out-dir"]
    assert exp.main(args + [str(runs[0])]) == 0
    out = runs[1]
    resume = args + [str(out)]
    original = checkpoint.append_row
    for phase, stop in (("donor", 7), ("recipient", 29)):
        count = 0

        def interrupt(stream, data):
            nonlocal count
            original(stream, data)
            if Path(stream.name) == out / phase / "generations.jsonl":
                count += 1
                if count == stop:
                    raise RuntimeError("power loss after durable generation")

        with monkeypatch.context() as mp:
            mp.setattr(checkpoint, "append_row", interrupt)
            assert exp.main(resume) == 1
        assert count == stop
        assert len(_jsonl(out / phase / "trials.jsonl")) == stop - 1
        with (out / phase / "trials.jsonl").open("ab") as stream:
            stream.write(b'{"arm":')
        if phase == "donor":
            assert not (out / "donor_t_minus.json").exists()
            resume.append("--resume")
    assert exp.main(resume) == 0
    for phase in ("donor", "recipient"):
        for name in ("trials.jsonl", "generations.jsonl", "eval_attempts.jsonl", "run.json"):
            assert (out / phase / name).read_bytes() == (runs[0] / phase / name).read_bytes()
        run = json.loads((out / phase / "run.json").read_bytes())
        assert run["start_offset"] == 1 and run["max_prompt_chars"] == 6000
        assert run["remote_timeout_s"] == 600
        tasks = list(panel.spec[phase])
        random.Random(7 * 1009 + (1 if phase == "donor" else 2)).shuffle(tasks)
        width = 1 if phase == "donor" else 3
        assert len(run["jobs"]) == (3 if phase == "donor" else 12)
        for idx, task in enumerate(tasks[:3 if phase == "donor" else 4], 1):
            chunk = run["jobs"][(idx - 1) * width:idx * width]
            arms = [C] if phase == "donor" else [C, R, D]
            assert sorted(chunk) == sorted([idx, arm, task["task_id"]] for arm in arms)
    snapshot = json.loads((out / "donor_t_minus.json").read_bytes())
    tree = NegativeTree()
    tree.load_snapshot(snapshot)
    assert tree.snapshot() == snapshot and tree.donor_rule_ids == set(tree.nodes)
    rows = _jsonl(out / "recipient/trials.jsonl")
    assert len(rows) == 4 * 3 * 4
    for row in rows:
        if row["turn"] == 1:
            assert row["prior_task_advice_shown"] == (row["arm"] == C)
        from_donor = row["arm"] == C and bool(tree.donor_rule_ids.intersection(row["displayed_rule_ids"]))
        assert row["donor_advice_shown"] is from_donor
    assert not any(row["prescreen_skipped"] for row in rows)
    assert exp.main(resume + ["--base-seed", "84"]) == 1
    donor_trials = out / "donor/trials.jsonl"
    complete = donor_trials.read_bytes()
    donor_trials.write_bytes(complete.splitlines(keepends=True)[0])
    with patch.object(runner.MockAdapter, "generate", side_effect=AssertionError("regenerated donor")):
        assert exp.main(resume) == 1
    donor_trials.write_bytes(complete)
    snapshot["donor_rule_ids"] = []
    (out / "donor_t_minus.json").write_text(json.dumps(snapshot))
    assert exp.main(resume) == 1


def test_winners_group_by_slot_then_deduplicate_only_within_task():
    row = _controller(turns=3).run_task(TASK, 2)[-1]
    assert row.edge_qualified
    slow = replace(row, timing_ms=10.0, candidate_code="slow")
    partial = replace(row, timing_ms=0.1, edge_shape_ok=False)
    another = replace(row, task_id="L2_other")
    winners = exp.select_winners({0: [slow, row, partial, another, replace(row, arm=D)], 1: [row]})
    assert len(winners) == 4 and winners[0, C, TASK.task_id] == row
    kernels, assignments = exp.deduplicate_winners(winners)
    assert len(assignments) == 4 and len(kernels) == 2
    assert {w["candidate_sha256"] for w in assignments} == {sha256(row.candidate_code.encode()).hexdigest()}


def test_full_mock_block_remeasure_analyze_and_refuse_corruption(panel, tmp_path):
    out = tmp_path / "results"
    args = panel.args + ["--out-dir", str(out), "--mock", "--num-blocks", "1"]
    assert exp.main(args + ["--run-block", "0"]) == 0
    assert exp.main(args + ["--analyze", "--num-blocks", "2"]) == 1
    with pytest.raises(SystemExit):
        exp.main(args + ["--analyze", "--max-recipient-tasks", "1"])
    trials = out / "block_00/recipient/trials.jsonl"
    data = trials.read_bytes().splitlines(keepends=True)
    assert len(data) == 14 * 3 * 5
    for corrupt in (data[:-1], [data[0], *data[:-1]]):
        trials.write_bytes(b"".join(corrupt))
        assert exp.main(args + ["--analyze"]) == 1
    trials.write_bytes(b"".join(data).replace(b'"prior_task_advice_shown": true',
                                               b'"prior_task_advice_shown": false', 1))
    assert exp.main(args + ["--analyze"]) == 1
    trials.write_bytes(b"".join(data))
    manifest = panel.manifest.read_bytes()
    panel.manifest.write_bytes(manifest + b"\n")
    assert exp.main(args + ["--analyze"]) == 1
    panel.manifest.write_bytes(manifest)
    with patch.object(worker, "remeasure_candidate", side_effect=AssertionError("GPU path")):
        assert exp.main(args + ["--remeasure-winners"]) == 0
        measures = out / "remeasure_winners.json"
        measurements = json.loads(measures.read_bytes())
        assert len(measurements["winners"]) == len(measurements["kernels"]) * 3 > 0
        measurements["kernels"].pop()
        measures.write_text(json.dumps(measurements))
        analyze = args + ["--analyze", "--remeasure-json", str(measures)]
        assert exp.main(analyze) == 1
        assert exp.main(args + ["--remeasure-winners", "--resume"]) == 0
        assert exp.main(analyze) == 0
    summary = json.loads((out / "expB_final_summary.json").read_bytes())
    for record in (measurements, summary):
        assert record["search_verifier_sha256"] == record["verifier_sha256"] == exp.compute_verifier_revision()
    assert summary["ruling"] == "FROZEN_NEGATIVE" and summary["exposure"] == 1
    assert summary["contrasts"]["C-R"]["sign_p"] == 1 and not summary["contrasts"]["C-D"]["tested"]
    assert summary["arms"][C]["tasks"] == 14 and summary["arms"][C]["trials"] == 70
    assert summary["arms"][C]["fast_110_rate"] == 0
    # Task indices 4, 8, 12 pass immediately and 2, 6, 10, 14 pass on turn three.
    assert summary["arms"][C]["certified_tasks"] == 7
    assert summary["arms"][C]["pass@1"] == 3
    assert "FROZEN_NEGATIVE" in (out / "expB_final_report.md").read_text()
    assert exp.main(analyze) == 1


def test_offline_search_verifier_sha256(panel, tmp_path, capsys):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--num-blocks", "1", "--turns", "1"]
    search_sha, current_sha = "a" * 64, exp.compute_verifier_revision()
    with patch.object(exp, "compute_verifier_revision", return_value=search_sha):
        assert exp.main(args + ["--run-block", "0"]) == 0
    pin = ["--search-verifier-sha256", search_sha]
    measures = tmp_path / "remeasure_winners.json"
    remeasure = args + ["--remeasure-winners"]
    analyze = args + ["--analyze", "--remeasure-json", str(measures)]
    assert exp.main(remeasure + pin) == 0
    recipient = tmp_path / "block_00/recipient/run.json"
    saved = recipient.read_bytes()
    for mode in (remeasure + ["--resume"], analyze):
        for missing_or_wrong in ([], ["--search-verifier-sha256", "b" * 64]):
            assert exp.main(mode + missing_or_wrong) == 1
            assert "donor configuration" in capsys.readouterr().err
        # A matching donor must not mask drift in the recipient.
        exp.write_json(recipient, dict(json.loads(saved), verifier_sha256=current_sha))
        assert exp.main(mode + pin) == 1
        assert "recipient configuration" in capsys.readouterr().err
        recipient.write_bytes(saved)
        with patch.object(exp, "compute_verifier_revision", return_value="c" * 64):
            assert exp.main(mode + pin) == 1
            assert "provenance" in capsys.readouterr().err
        assert exp.main(mode + pin) == 0
    for path in (measures, tmp_path / "expB_final_summary.json"):
        record = json.loads(path.read_bytes())
        assert record["search_verifier_sha256"] == search_sha
        assert record["verifier_sha256"] == current_sha
    report = (tmp_path / "expB_final_report.md").read_text()
    assert any(search_sha in line and current_sha in line for line in report.splitlines())


@pytest.mark.parametrize("value", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64])
def test_invalid_search_verifier_sha256(panel, tmp_path, capsys, value):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--remeasure-winners"]
    with pytest.raises(SystemExit):
        exp.main(args + ["--search-verifier-sha256", value])
    error = capsys.readouterr().err.splitlines()[-1]
    assert "--search-verifier-sha256" in error and "64" in error


def test_run_block_rejects_search_verifier_sha256(panel, tmp_path, capsys):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--run-block", "0"]
    with pytest.raises(SystemExit):
        exp.main(args + ["--search-verifier-sha256", exp.compute_verifier_revision()])
    error = capsys.readouterr().err.splitlines()[-1]
    assert "--search-verifier-sha256" in error and "--run-block" in error
    assert not (tmp_path / "block_00").exists()


def _metrics(c, r, d, exposed=14, errors=(0, 0, 0), fast=(1, 1, 1)):
    return [{arm: dict(trials=70, certified_tasks=count, prior_task_advice_shown_turn1=exposed,
                       infra_errors=error, fast_110_tasks=speed)
             for arm, count, error, speed in zip((C, R, D), (c, r, d), errors, fast)}
            for _ in range(24)]


def test_exact_sign_and_reproducible_paired_block_bootstrap():
    assert exp.sign_test(18, 6) == pytest.approx(0.02266, abs=5e-6)
    assert exp.sign_test(6, 18) == exp.sign_test(18, 6)
    assert exp.sign_test(0, 0) == 1.0
    assert (exp.BOOTSTRAP_DRAWS, exp.BOOTSTRAP_SEED) == (20_000, 20261228)
    delta = [1 / 14] * 18 + [0] * 6
    ci = exp.bootstrap_ci(delta)
    assert ci == exp.bootstrap_ci(delta)
    assert ci[0] < sum(delta) / len(delta) < ci[1]
    metrics = _metrics(8, 7, 8)
    for b in metrics[18:]:
        b[R]["certified_tasks"] = 8
    stat = exp.fixed_sequence(metrics)["contrasts"]["C-R"]
    assert stat["mean_diff"] == 18 / 336 and stat["ties"] == 6
    assert stat["sign_p"] == exp.sign_test(18, 0)
    assert stat["ci95"] == ci


@pytest.mark.parametrize("r,d,options,ruling", [
    (7, 7, {}, "CONFIRMED_TRANSFER"), (7, 8, {}, "CARRY_ONLY"),
    (8, 7, {}, "WITHIN_TASK_SUFFICIENT"), (8, 8, {}, "FROZEN_NEGATIVE"),
    (7, 7, {"exposed": 3}, "UNDEREXPOSED"),
    (7, 7, {"errors": (1, 1, 1)}, "INCONCLUSIVE"),
    (7, 7, {"fast": (1, 1, 2)}, "CARRY_ONLY"),
    (7, 7, {"fast": (1, 2, 1)}, "WITHIN_TASK_SUFFICIENT"),
])
def test_fixed_sequence_gates_and_freeze(r, d, options, ruling):
    result = exp.fixed_sequence(_metrics(8, r, d, **options))
    assert result["ruling"] == ruling
    if ruling in ("UNDEREXPOSED", "INCONCLUSIVE"):
        assert result["contrasts"] == {}
    elif ruling in ("WITHIN_TASK_SUFFICIENT", "FROZEN_NEGATIVE"):
        assert "sign_p" not in result["contrasts"]["C-D"]


def test_infra_imbalance_and_exposure_boundaries():
    metrics = _metrics(8, 7, 7, exposed=4)
    for b in metrics[:12]:
        b[C]["prior_task_advice_shown_turn1"] = 3
    for b in metrics[:8]:
        b[R]["infra_errors"] = 1
    result = exp.fixed_sequence(metrics)
    assert result["exposure"] == 0.25 and result["ruling"] == "CONFIRMED_TRANSFER"
    metrics[8][R]["infra_errors"] = 1
    result = exp.fixed_sequence(metrics)
    assert result["inconclusive_infra"] and result["ruling"] == "INCONCLUSIVE"


def test_subprocess_timeout_and_override(monkeypatch):
    run = Mock(side_effect=subprocess.TimeoutExpired("worker", 1))
    monkeypatch.setattr(worker.subprocess, "run", run)
    monkeypatch.setenv("HEGEL_EVAL_SUBPROCESS_TIMEOUT_S", "540")
    assert worker.evaluate_candidate("code", TASK, "job").is_infra_error
    assert run.call_args.kwargs["timeout"] == 540
    result = worker.remeasure_candidate("code", TASK)
    assert run.call_args.kwargs["timeout"] == 600
    assert result["is_infra_error"] and not result["fast_110"]
    monkeypatch.setenv("HEGEL_EVAL_SUBPROCESS_TIMEOUT_S", "0")
    with pytest.raises(ValueError, match="positive"):
        worker.evaluate_candidate("code", TASK, "job")


def _synthetic_worker(panel, tmp_path, monkeypatch, evaluate):
    """Exercise the live adapter's READY and response checks without a worker process."""
    ready = tmp_path / "READY.json"
    exp.write_json(ready, dict(SEARCH_PIN, verifier_sha256=exp.compute_verifier_revision()))

    def submit(self, path, payload, deadline):
        assert self.timeout_s == 600 and self.cancel_pending_on_timeout
        status = json.loads(ready.read_bytes())
        assert self.runtime_pin == {field: status[field] for field in SEARCH_PIN}
        feedback = evaluate(payload["candidate_code"], ipc._task(payload, panel.root), payload["job_id"])
        ipc._write_feedback(tmp_path / "resp" / path.name, feedback, status)

    monkeypatch.setattr(exp.RemoteKernelBenchAdapter, "_submit", submit)
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=AssertionError("unexpected subprocess")))
    return ready


@pytest.mark.parametrize("field", ["gpu_uuid", *VERSIONS])
def test_interrupted_live_block_rejects_changed_worker_on_resume(panel, tmp_path, monkeypatch, capsys, field):
    simulation = runner.MockAdapter(0)
    evaluate = Mock(wraps=simulation.evaluate)
    ready = _synthetic_worker(panel, tmp_path, monkeypatch, evaluate)
    args = panel.args + ["--backend", "codex_low", "--remote-host", "local",
                         "--remote-eval-ipc", str(tmp_path), "--out-dir", str(tmp_path), "--run-block", "0"]
    donor = tmp_path / "block_00/donor"
    pin = donor / "runtime_pin.json"
    calls = 0

    def generate(self, prompt, seed):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("power loss after the first trial")
        self.last_call_meta = dict(account=self.accounts[0], attempts=1, input_tokens=10, cached_input_tokens=0)
        return simulation.generate(prompt, seed)

    monkeypatch.setattr(exp.CodexLowGenerator, "__call__", generate)
    assert exp.main(args) == 1
    assert len(_jsonl(donor / "trials.jsonl")) == 1
    assert json.loads(pin.read_bytes()) == SEARCH_PIN
    status = json.loads(ready.read_bytes())
    exp.write_json(ready, {**status, field: "different"})
    assert exp.main(args + ["--resume"]) == 1
    assert field in capsys.readouterr().err
    evaluate.assert_called_once()
    assert json.loads(pin.read_bytes()) == SEARCH_PIN
    pin.unlink()
    assert exp.main(args + ["--resume"]) == 1
    assert "Missing runtime pin" in capsys.readouterr().err
    assert calls == 2 and not pin.exists()


def test_shared_account_rotation_survives_pending_generation(panel, tmp_path, monkeypatch):
    panel.manifest.write_text(json.dumps(dict(panel.spec, protocol=exp.CANARY)))
    out = tmp_path / "block_01"
    args = panel.args + ["--backend", "codex_low", "--remote-host", "local", "--remote-eval-ipc", str(tmp_path),
                         "--out-dir", str(out), "--run-block", "1", "--turns", "2",
                         "--max-donor-tasks", "1", "--max-recipient-tasks", "2"]
    accounts = []
    adapter = runner.MockAdapter(0)

    def generate(self, prompt, seed):
        index = (self.start_offset + self._counter) % len(self.accounts)
        self._counter += 1
        accounts.append(self.accounts[index])
        self.last_call_meta = dict(account=accounts[-1], attempts=1, input_tokens=40,
                                   cached_input_tokens=10, output_tokens=15)
        return f"```python\n{adapter.one_shot_example}\n```", 15, False, 0.2

    def evaluate(code, task, job):
        if len(accounts) == 7 and not getattr(evaluate, "stopped", False):
            evaluate.stopped = True
            raise RuntimeError("interrupted evaluation")
        return adapter.evaluate(code, task, job)

    monkeypatch.setattr(exp.CodexLowGenerator, "__call__", generate)
    _synthetic_worker(panel, tmp_path, monkeypatch, evaluate)
    assert exp.main(args) == 1
    recipient_pin = out / "recipient/runtime_pin.json"
    assert json.loads(recipient_pin.read_bytes()) == SEARCH_PIN
    exp.write_json(recipient_pin, dict(SEARCH_PIN, gpu_uuid="different"))
    assert exp.main(args + ["--resume"]) == 1
    exp.write_json(recipient_pin, SEARCH_PIN)
    assert exp.main(args + ["--resume"]) == 0
    rows = _jsonl(out / "recipient/trials.jsonl")
    expected = list(exp.ALLOWED_ACCOUNTS) * 6
    assert accounts[2:] == expected == [r["llm_account"] for r in rows]


@pytest.mark.parametrize("weighted,speed,fast", [(True, 1.21, True), (False, 1.10, False)])
def test_blind_hidden_draws_and_measurement_evidence(monkeypatch, weighted, speed, fast):
    monkeypatch.setattr(worker, "_strict_torch", lambda: None)
    monkeypatch.setattr(worker, "_runtime_metadata", lambda _: RUNTIME)
    monkeypatch.setattr(worker, "_verification_modules", lambda *_: (None, None))
    monkeypatch.setattr(worker, "_check_precision", lambda *_: None)

    def fake_draw(torch, ref, cand, task, seed, conditions):
        for shape in ("stock", "edge"):
            conditions.append(dict(weight_seed=seed, shape=shape, passed=True, warmups=10,
                                   compile_ms=speed, cand_ms=1.0, speedup=speed,
                                   compile_samples_ms=[speed] * 50, cand_samples_ms=[1.0] * 50))
        return weighted

    monkeypatch.setattr(worker, "_remeasure_draw", fake_draw)
    result = worker._remeasure({"task": TASK.task_id}, None)
    assert result["all_passed"] and result["fast_110"] is fast
    expected = [1042, 2042, 3042] if weighted else [1042]
    assert [c["weight_seed"] for c in result["conditions"][::2]] == expected
    assert result["geomean_speedup"] == pytest.approx(speed)
    panel = SimpleNamespace(device=RUNTIME["device_name"])
    task = replace(TASK, code="class Model(nn.Module):\n    layer = nn.Linear(2, 2)" if weighted
                   else "class Model(nn.Module): pass")
    exp._validate_result(result, panel, mock=False, task=task)
    result["conditions"][-1]["cand_samples_ms"].pop()
    with pytest.raises(ValueError, match="samples"):
        exp._validate_result(result, panel, mock=False, task=task)


def test_confirmation_requires_complete_speed_guard(panel, tmp_path, capsys):
    args = panel.args + ["--analyze", "--out-dir", str(tmp_path)]
    with patch.object(exp, "_completed_blocks", side_effect=AssertionError("too late")):
        assert exp.main(args) == 1
    assert "--remeasure-json" in capsys.readouterr().err
    for arm in (C, R, D):
        metrics = _metrics(8, 7, 7)
        metrics[-1][arm]["fast_110_tasks"] = None
        result = exp.fixed_sequence(metrics)
        assert not result["remeasured"] and result["ruling"] == "INCONCLUSIVE"
    assert exp.fixed_sequence(_metrics(8, 7, 7, fast=(None,) * 3))["ruling"] != "CONFIRMED_TRANSFER"


@pytest.mark.parametrize("name,value", [("num_blocks", 6), ("turns", 1), ("max_prompt_chars", 5800)])
def test_confirmation_locks_cli_and_manifest_in_all_modes(panel, tmp_path, capsys, name, value):
    panel.spec.update(protocol=exp.CONFIRMATION, **exp.LOCKED)
    panel.manifest.write_text(json.dumps(panel.spec))
    flag = "--" + name.replace("_", "-")
    args = panel.args + ["--out-dir", str(tmp_path)]
    with patch.object(exp, "run_block", side_effect=AssertionError("started live run")), \
            patch.object(exp, "_completed_blocks", side_effect=AssertionError("accepted wrong design")):
        for mode in (["--run-block", "0", "--backend", "codex_low", "--remote-eval-ipc", "/unused"],
                     ["--analyze", "--remeasure-json", "unused"], ["--remeasure-winners"]):
            assert exp.main(args + mode + [flag, str(value)]) == 1
            assert flag in capsys.readouterr().err
        panel.spec[name] = value
        panel.manifest.write_text(json.dumps(panel.spec))
        assert exp.main(args + ["--remeasure-winners"]) == 1
        assert name in capsys.readouterr().err


def test_technical_canary_run_only_and_script_isolation(panel, tmp_path, capsys):
    script = ROOT / "workflow/14_expB_run/run_canary.sh"
    text = script.read_text()
    assert script.stat().st_mode & 0o111 and b"\r" not in script.read_bytes()
    assert 'MANIFEST="$WT/workflow/14_expB_canary_panel/canary_manifest_2.json"' in text
    assert 'BASELINES="$WT/workflow/14_expB_canary_panel/canary_baselines_2.json"' in text
    assert [line for line in text.splitlines() if line.startswith("rm ")] == ['rm -rf "$OUT/block_99"']
    for option in ("--max-donor-tasks 1", "--max-recipient-tasks 1", "--turns 2", "--max-prompt-chars 6000"):
        assert text.count(option) == 2

    spec = dict(protocol="expB_technical_canary_v1", num_blocks=1, turns=2, max_prompt_chars=6000,
                donor=panel.spec["donor"][:1], recipient=panel.spec["recipient"][:1])
    panel.manifest.write_text(json.dumps(spec))
    args = panel.args + ["--mock", "--out-dir", str(tmp_path)]
    run = args + ["--run-block", "99", "--turns", "2", "--max-donor-tasks", "1", "--max-recipient-tasks", "1"]
    assert exp.main(run) == exp.main(run + ["--resume"]) == 0
    for phase, count in (("donor", 2), ("recipient", 6)):
        assert len(_jsonl(tmp_path / "block_99" / phase / "trials.jsonl")) == count
    for mode in ("--analyze", "--remeasure-winners"):
        assert exp.main(args + [mode]) == 1
        assert "canary" in capsys.readouterr().err
    for invalid in (dict(donor=[]), dict(recipient=[]), dict(recipient=spec["donor"]),
                    dict(donor=[dict(spec["donor"][0], task_sha256="a" * 64)])):
        panel.manifest.write_text(json.dumps({**spec, **invalid}))
        with pytest.raises(ValueError):
            exp.load_panel(panel.manifest, panel.root, panel.base, allow_canary=True)
    panel.manifest.write_text(json.dumps(spec))
    panel.base.write_text("{}")
    with pytest.raises(ValueError, match="baseline"):
        exp.load_panel(panel.manifest, panel.root, panel.base, allow_canary=True)


@pytest.mark.parametrize("crash", ["before_trial", "after_first", "in_flight"])
def test_resume_limits_dispatched_attempts_to_two_for_pending_proposal(panel, tmp_path, monkeypatch, crash):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--run-block", "0",
                         "--max-donor-tasks", "1", "--max-recipient-tasks", "1", "--turns", "1"]
    donor = tmp_path / "block_00/donor"
    calls = []
    original = checkpoint.append_row
    evaluate = runner.MockAdapter.evaluate

    def fail(self, code, task, job):
        if not task.task_id.endswith("_donor"):
            return evaluate(self, code, task, job)
        calls.append(job)
        assert len(calls) <= 2
        if crash == "in_flight" and len(calls) == 1:
            raise RuntimeError("power loss inside evaluator")
        return EvalFeedback(False, "infrastructure_error", f"failure {len(calls)}",
                            is_infra_error=True, wall_eval_s=len(calls) * 1.25)

    def interrupt(stream, data):
        if crash == "before_trial" and Path(stream.name).name == "trials.jsonl":
            raise RuntimeError("lost power before commit")
        original(stream, data)
        if crash == "after_first" and data.get("status") == "completed":
            raise RuntimeError("lost power after infra receipt")

    monkeypatch.setattr(runner.MockAdapter, "evaluate", fail)
    with monkeypatch.context() as mp:
        mp.setattr(exp, "append_row", interrupt)
        mp.setattr(checkpoint, "append_row", interrupt)
        assert exp.main(args) == 1
    assert not _jsonl(donor / "trials.jsonl")
    assert len(calls) == (2 if crash == "before_trial" else 1)
    assert exp.main(args + ["--resume"]) == 0
    assert exp.main(args + ["--resume"]) == 0
    assert calls == [C + "_t1_1", C + "_t1_1_retry1"]
    row, = _jsonl(donor / "trials.jsonl")
    assert row["eval_retried"] and row["is_infra_error"] and row["error_message"] == "failure 2"
    assert row["wall_eval_s"] == row["eval_s"] == (2.5 if crash == "in_flight" else 3.75)
    events = _jsonl(donor / "eval_attempts.jsonl")
    assert [e["status"] for e in events] == ["started", "completed"] * 2
    if crash == "in_flight":
        assert events[1]["feedback"]["error_message"] == "Evaluation interrupted before receipt"


def test_concurrent_resume_and_legacy_pending_turn_cannot_redispatch(panel, tmp_path, monkeypatch, capsys):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--run-block", "0", "--turns", "1"]
    calls = []

    def interrupted(self, code, task, job):
        calls.append(job)
        assert len(calls) == 1
        assert exp.main(args + ["--resume"]) == 1
        assert "active writer" in capsys.readouterr().err
        raise RuntimeError("interrupted")

    monkeypatch.setattr(runner.MockAdapter, "evaluate", interrupted)
    assert exp.main(args) == 1
    donor = tmp_path / "block_00/donor"
    run = donor / "run.json"
    # A pre-journal crash left a generated proposal with no provable budget.
    legacy = json.loads(run.read_bytes())
    legacy.pop("eval_attempts_from")
    run.write_text(json.dumps(legacy))
    (donor / "eval_attempts.jsonl").unlink()
    assert exp.main(args + ["--resume"]) == 1
    assert "Unknown evaluation budget" in capsys.readouterr().err
    assert len(calls) == 1


def test_offline_checks_every_phase_journal_and_replays_prompt_digests(panel, tmp_path, monkeypatch):
    args = panel.args + ["--mock", "--out-dir", str(tmp_path), "--num-blocks", "1", "--turns", "1"]
    run = args + ["--run-block", "0"]
    assert exp.main(run) == 0
    block = tmp_path / "block_00"
    monkeypatch.setattr(runner.MockAdapter, "evaluate", Mock(side_effect=AssertionError("evaluated")))
    monkeypatch.setattr(runner.MockAdapter, "generate", Mock(side_effect=AssertionError("generated")))
    files = [block / phase / name for phase in ("donor", "recipient")
             for name in ("run.json", "trials.jsonl", "generations.jsonl", "eval_attempts.jsonl")]
    for path in [*files, block / "donor_t_minus.json"]:
        saved = path.read_bytes()
        path.unlink()
        assert exp.main(args + ["--analyze"]) == 1
        path.write_bytes(b"{}" if path.suffix == ".json" else saved + b" ")
        assert exp.main(args + ["--analyze"]) == 1
        if path.name == "donor_t_minus.json":
            path.write_bytes(saved + b"\n")
            assert exp.main(args + ["--analyze"]) == 1
        path.write_bytes(saved)
    for phase in ("donor", "recipient"):
        root = block / phase
        config = root / "run.json"
        original = config.read_bytes()
        for name in ("generations.jsonl", "eval_attempts.jsonl"):
            path = root / name
            saved = path.read_bytes()
            records = _jsonl(path)
            if name == "generations.jsonl":
                records[0]["prompt_sha256"] = "0" * 64
            else:
                records[1]["feedback"]["error_message"] = "contradicts trial"
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            # Even a freshly computed outer digest cannot hide invalid inner evidence.
            changed = json.loads(original)
            changed["complete"] = exp._phase_receipt(root / "trials.jsonl", root / "generations.jsonl")
            config.write_text(json.dumps(changed))
            assert exp.main(args + ["--analyze"]) == 1
            assert exp.main(args + ["--remeasure-winners"]) == 1
            assert exp.main(run + ["--resume"]) == 1
            path.write_bytes(saved)
            config.write_bytes(original)
    # Complete pre-journal phases still replay without dispatching anything.
    for phase in ("donor", "recipient"):
        root = block / phase
        (root / "eval_attempts.jsonl").unlink()
        config = root / "run.json"
        legacy = json.loads(config.read_bytes())
        legacy.pop("eval_attempts_from")
        legacy["complete"].pop("eval_attempts_sha256")
        legacy["complete"].pop("donor_t_minus_sha256", None)
        config.write_text(json.dumps(legacy))
    assert exp.main(run + ["--resume"]) == 0
    assert exp.main(args + ["--analyze"]) == 0
    summary = json.loads((tmp_path / "expB_final_summary.json").read_bytes())
    assert not summary["remeasured"] and summary["ruling"] != "CONFIRMED_TRANSFER"


def _measured(*, weighted, speed=1.1, device="fixture"):
    conditions = [
        dict(weight_seed=seed, shape=shape, passed=True, warmups=10, compile_ms=speed, cand_ms=1.0,
             compile_samples_ms=[speed] * 50, cand_samples_ms=[1.0] * 50)
        for seed in ([1042, 2042, 3042] if weighted else [1042]) for shape in ("stock", "edge")
    ]
    return {**RUNTIME, "device_name": device, "all_passed": True, "is_infra_error": False,
            "needs_perturbation": weighted, "geomean_speedup": speed, "fast_110": speed > 1.10,
            "strict_fp32": True, "conditions": conditions}


def test_weighted_reference_and_strict_fast_threshold_are_independent_of_claims():
    panel = exp.load_panel(ROOT / "hegel_bidir_llm/adapters/expB_manifest_28.json",
                           ROOT / "workflow/00_gate0_preflight/KernelBench/KernelBench",
                           ROOT / "workflow/13_expB_preflight/out_preflight/baselines_expB_28.json")
    resnet, = [task for task in panel.recipient if task.task_id == "L3_9_ResNet18"]
    valid = _measured(weighted=True, device=panel.device)
    for task in panel.recipient:
        exp._validate_result(valid, panel, mock=False, task=task)
    reduced = _measured(weighted=False, device=panel.device)
    with pytest.raises(ValueError, match="reference"):
        exp._validate_result(reduced, panel, mock=False, task=resnet)
    with pytest.raises(ValueError, match="hidden weight"):
        exp._validate_result(dict(reduced, needs_perturbation=True), panel, mock=False, task=resnet)
    for speed in (1.1, 1.1000000000001):
        with pytest.raises(ValueError, match="fast@"):
            exp._validate_result(dict(valid, geomean_speedup=speed, fast_110=True), panel,
                                 mock=False, task=resnet)
    with pytest.raises(ValueError, match="geomean"):
        exp._validate_result(dict(valid, geomean_speedup=1.2), panel, mock=False, task=resnet)
    for side in ("compile", "cand"):
        for bad in (None, [1.0] * 49, [0.0] * 50, [float("inf")] * 50, [float("nan")] * 50, [3.0] * 50):
            bad_result = _measured(weighted=True, device=panel.device)
            bad_result["conditions"][0][f"{side}_samples_ms"] = bad
            with pytest.raises(ValueError, match="samples"):
                exp._validate_result(bad_result, panel, mock=False, task=resnet)


def test_remeasurement_failure_must_have_evidence_and_runtime():
    panel = SimpleNamespace(device=RUNTIME["device_name"])
    failure = dict(**RUNTIME, all_passed=False, is_infra_error=False, geomean_speedup=None,
                   fast_110=False, failure_class="verification_failed", error_message="shape mismatch")
    exp._validate_result(failure, panel, mock=False)
    for field in ("failure_class", "error_message", *RUNTIME):
        for invalid in ("", "  ", 0, None):
            with pytest.raises(ValueError):
                exp._validate_result({**failure, field: invalid}, panel, mock=False)


def test_launcher_and_full_schedule_balance_by_assigned_account(panel):
    script = ROOT / "workflow/14_expB_run/run_expB_24blocks.sh"
    assert script.stat().st_mode & 0o111 and b"\r" not in script.read_bytes()
    assert [line.split()[:2] for line in script.read_text().splitlines() if "--account-offset" in line
            ] == [["--account-offset", "0"]]
    tasks = exp.load_panel(panel.manifest, panel.root, panel.base)
    accounts = ("erzhu419-gmail", "zl701465")
    offsets = [exp.block_account_offset(b, 0, 2) for b in range(24)]
    assert offsets == [0, 0, 1, 1] * 6 and Counter(offsets[:12]) == {0: 6, 1: 6}
    exposure = {arm: Counter() for arm in exp.ARMS}
    orders = Counter()
    for block, offset in enumerate(offsets):
        _, donor = exp._phase_jobs(tasks, "donor", block, None)
        _, jobs = exp._phase_jobs(tasks, "recipient", block, None)
        rows_so_far = len(donor) * 5
        assert rows_so_far == 70 and len(jobs) == 42
        for i in range(0, len(jobs), 3):
            orders[tuple(arm for _, arm, _ in jobs[i:i + 3])] += 1
        for _, arm, _ in jobs:
            for _ in range(5):
                exposure[arm][accounts[(offset + rows_so_far) % 2]] += 1
                rows_so_far += 1
        assert rows_so_far == 280
    assert orders == {order: 56 for order in permutations(exp.ARMS)}
    assert exposure == {arm: {account: 840 for account in accounts} for arm in (C, R, D)}


def test_all_24_blocks_replay_and_report_realized_accounts(panel, tmp_path, monkeypatch):
    # Exercise the non-mock configuration and renderer entirely with local doubles.
    # Only turn one of task one produces extractable code, keeping replay inexpensive.
    simulation = runner.MockAdapter(0)

    def generate(self, prompt, seed):
        account = self.accounts[(self.start_offset + self._counter) % len(self.accounts)]
        self._counter += 1
        proposal = simulation.generate(prompt, seed) if seed == 100001 else ("", 0, False, 0.01)
        self.last_call_meta = dict(account=account, attempts=1, input_tokens=15,
                                   cached_input_tokens=0, output_tokens=proposal[1])
        return proposal

    def evaluate(code, task, job):
        if task.task_id.endswith("_recipient") and job.startswith(C):
            return simulation.evaluate(simulation.one_shot_example, task, job)
        return simulation.evaluate(code, task, job)

    monkeypatch.setattr(exp.CodexLowGenerator, "__call__", generate)
    ready = _synthetic_worker(panel, tmp_path, monkeypatch, evaluate)
    monkeypatch.setattr(worker, "remeasure_candidate", lambda *_args, **_kwargs:
                        _measured(weighted=False, speed=1.2, device="test device"))
    # This test checks scheduling, not durability of the 13,000+ synthetic writes.
    monkeypatch.setattr(checkpoint.os, "fsync", lambda _: None)
    panel.manifest.write_text(json.dumps(dict(panel.spec, protocol=exp.CONFIRMATION, **exp.LOCKED)))
    args = panel.args + ["--out-dir", str(tmp_path), "--account-offset", "0",
                         "--codex-accounts", "erzhu419-gmail,zl701465"]
    for b in range(24):
        pin = dict(SEARCH_PIN, gpu_uuid=f"gpu{b % 2}")
        exp.write_json(ready, dict(pin, verifier_sha256=exp.compute_verifier_revision()))
        assert exp.main(args + ["--run-block", str(b), "--backend", "codex_low",
                                "--remote-host", "local", "--remote-eval-ipc", str(tmp_path)]) == 0
        for phase in ("donor", "recipient"):
            root = tmp_path / f"block_{b:02d}" / phase
            assert json.loads((root / "runtime_pin.json").read_bytes()) == pin
            run = json.loads((root / "run.json").read_bytes())
            assert run["start_offset"] == (b // 2) % 2
            assert run["max_prompt_chars"] == 6000 and run["turns"] == 5
    monkeypatch.setattr(exp.CodexLowGenerator, "__call__", Mock(side_effect=AssertionError("generated")))
    monkeypatch.setattr(exp.KernelBenchAdapter, "evaluate", Mock(side_effect=AssertionError("evaluated")))
    assert exp.main(args + ["--remeasure-winners"]) == 0
    path = tmp_path / "remeasure_winners.json"
    measured = json.loads(path.read_bytes())
    assert len(measured["winners"]) == 24 and len(measured["kernels"]) > 1
    analyze = args + ["--analyze", "--remeasure-json", str(path)]
    phases = [tmp_path / "block_02" / phase / "runtime_pin.json" for phase in ("donor", "recipient")]
    pin = json.loads(phases[0].read_bytes())
    for phase in phases:
        phase.unlink()
        assert exp.main(analyze) == 1
        exp.write_json(phase, dict(pin, gpu_uuid=" "))
        assert exp.main(analyze) == 1
        exp.write_json(phase, dict(pin, gpu_uuid="gpu1"))
        assert exp.main(analyze) == 1
        exp.write_json(phase, pin)
    for field in ("gpu_uuid", *VERSIONS):
        for phase in phases:
            exp.write_json(phase, {**pin, field: "different"})
        assert exp.main(analyze) == 1
    for phase in phases:
        exp.write_json(phase, pin)

    # Reuse the validated 24-block replay while changing only the remeasurement file.
    replay = exp._completed_blocks
    evidence = None

    def replay_once(args, panel):
        nonlocal evidence
        if evidence is None:
            evidence = replay(args, panel)
        return evidence

    monkeypatch.setattr(exp, "_completed_blocks", replay_once)
    kernels = measured["kernels"]
    partial = dict(measured, kernels=kernels[:-1])
    exp.write_json(path, partial)
    with patch.object(worker, "remeasure_candidate", return_value=dict(kernels[-1], gpu_uuid="different")):
        assert exp.main(args + ["--remeasure-winners", "--resume"]) == 1
    assert json.loads(path.read_bytes()) == partial
    for field in ("gpu_uuid", *VERSIONS):
        changed = {**kernels[-1], field: "different"}
        exp.write_json(path, dict(measured, kernels=[*kernels[:-1], changed]))
        assert exp.main(analyze) == 1
        if field in VERSIONS:
            drift = [{**row, field: "different"} for row in kernels]
            exp.write_json(path, dict(measured, kernels=drift))
            assert exp.main(analyze) == 1
    exp.write_json(path, measured)
    assert exp.main(analyze) == 0
    summary = json.loads((tmp_path / "expB_final_summary.json").read_bytes())
    report = (tmp_path / "expB_final_report.md").read_text()
    assert summary["num_blocks"] == 24 and summary["remeasured"]
    assert summary["ruling"] == "CONFIRMED_TRANSFER"
    for arm in (C, R, D):
        assert summary["arms"][arm]["account_counts"] == {"erzhu419-gmail": 840, "zl701465": 840}
    for account in exp.ALLOWED_ACCOUNTS:
        assert report.count(f"{account} (840)") == 3
