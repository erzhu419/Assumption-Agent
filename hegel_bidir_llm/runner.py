"""Run the continual stream with a CPU simulation, local Qwen3 or Codex and remote evaluation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from .adapters.kernelbench_adapter import STREAMS, KernelBenchAdapter, load_stream
from .adapters.kernelbench_eval import INIT_SEED, measure_baseline
from .adapters.remote_kernelbench_adapter import RemoteKernelBenchAdapter
from .backends.codex_low import ALLOWED_ACCOUNTS, MODEL_ID, CodexLowGenerator, parse_accounts
from .checkpoint import GenerationLog, append_row, kernelbench_pass_class, load_trials as _checkpoint
from .core.controller import ARMS, SEED_STRIDE, ContinualController
from .core.types import EvalFeedback, TaskSpec, TrialRecord
from .workers import compute_verifier_revision

MODEL = "Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
MODEL_DIRS = (
    Path("/mnt/data/erzhu419/hegel_o2o_work"),
    Path("/home/zhengliang01/scheduleurm_work/hegel_o2o_work"),
)
TOTALS = ("t_minus_activations", "k_human_activations", "aufhebung_activations",
          "lint_t_minus_overlap", "t_minus_would_skip", "speed_advice_activations",
          "lint_skipped", "prescreen_skipped", "avoided_evaluator_submissions", "infra_errors")


def _model_path() -> Path:
    for root in MODEL_DIRS:
        path = root / f"hf_cache/hub/models--unsloth--{MODEL}/snapshots/pinned"
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError(f"Missing pinned snapshot for {MODEL}")


class LocalQwen:
    """Lazy, offline-only backend. Render before counting prompt characters."""

    def __init__(self, max_tokens: int, path=None, device_name=None):
        self.max_tokens = max_tokens
        self.model = None
        self.path = path
        self.device_name = device_name

    def _load(self):
        path = self.path or _model_path()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if self.device_name and torch.cuda.get_device_name(0) != self.device_name:
            raise ValueError("Baseline GPU does not match the inference device")
        options = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path), device_map="cuda:0", torch_dtype=torch.bfloat16, **options,
        ).eval()

    def render_prompt(self, text: str) -> str:
        if self.model is None:
            with redirect_stdout(sys.stderr):
                self._load()
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        )

    def __call__(self, prompt: str, seed: int) -> tuple[str, int, bool, float]:
        torch = self.torch
        torch.manual_seed(seed)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        start = time.perf_counter()
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            result = self.model.generate(
                **inputs, do_sample=True, temperature=0.6, top_p=0.95,
                max_new_tokens=self.max_tokens, pad_token_id=self.tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tokens = result[0, inputs["input_ids"].shape[1]:].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        del result, inputs
        torch.cuda.empty_cache()
        eos = self.tokenizer.eos_token_id
        truncated = len(tokens) >= self.max_tokens and (eos is None or int(tokens[-1]) != eos)
        return text, len(tokens), truncated, elapsed


class MockAdapter(KernelBenchAdapter):
    """Scripted candidate mutations and synthetic timings. Never execute generated code."""

    def __init__(self, base_seed: int):
        self.base_seed = base_seed

    def generate(self, prompt: str, seed: int) -> tuple[str, int, bool, float]:
        task_idx, turn = divmod(seed - self.base_seed, SEED_STRIDE)
        scenarios = (
            ("slow", "slow", "slow", "bool", "bool", "fast"),
            ("pi", "pi", "grid", "name", "device", "fast"),
            ("bool", "bool", "slow", "slow", "slow", "fast"),
            ("device", "grid", "name", "pi", "pi", "slow"),
        )
        fault = scenarios[task_idx % 4][(turn - 1) % 6]
        code = self.one_shot_example
        if fault in ("pi", "bool"):
            code = code.replace("tl.sigmoid(x)", f"tl.{fault}")
        elif fault == "grid":
            code = code.replace("[grid]", "")
        elif fault == "name":
            code = code.replace("BLOCK=256", "BLOCK=BLOCK")
        elif fault == "device":
            code = code.replace("silu_add[grid](x, b,", "b = torch.zeros(n)\n        silu_add[grid](x, b,")
        elif fault == "fast":
            code = code.replace("256", "512")
        raw = f"```python\n{code}\n```"
        return raw, len(raw.split()), False, 0.01

    def evaluate(self, code: str, task: TaskSpec, job_id: str) -> EvalFeedback:
        for attr in ("pi", "bool"):
            if f"tl.{attr}" in code:
                msg = f"AttributeError: module 'triton.language' has no attribute '{attr}'"
                return EvalFeedback(False, "triton_api_or_attr_error", msg, attr, wall_eval_s=0.25)
        if "[grid]" not in code:
            error = "Cannot call @triton.jit'd outside of the scope of a kernel"
            return EvalFeedback(False, "triton_compile_other", error, "grid", wall_eval_s=0.25)
        if "BLOCK=BLOCK" in code:
            return EvalFeedback(False, "syntax_or_import_error", "NameError: name 'BLOCK' is not defined",
                                "BLOCK", wall_eval_s=0.25)
        if "torch.zeros" in code:
            return EvalFeedback(False, "device_mismatch_param", "Found two devices, cuda:0 and cpu",
                                "device", wall_eval_s=0.25)
        fast = "BLOCK=512" in code
        median = task.baseline_compile_ms * (0.9 if fast else 2)
        return EvalFeedback(
            True, kernelbench_pass_class(median, task.baseline_eager_ms, task.baseline_compile_ms),
            median_ms=median, speedup_vs_eager=task.baseline_eager_ms / median,
            speedup_vs_compile=task.baseline_compile_ms / median,
            over_roofline=median / task.roofline_ms, edge_shape_ok=True,
            triton_launch_count=3, wall_eval_s=0.5, strict_fp32=True, multi_seed_ok=True,
        )


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def _reference(task):
    return {"task": Path(task.metadata["path"]).name,
            "task_sha256": hashlib.sha256(task.code.encode()).hexdigest()}


def _valid_number(value):
    return type(value) in (float, int) and math.isfinite(value)


def load_baselines(args, tasks: list[TaskSpec], previous: dict) -> dict:
    """Resolve all baselines before loading any model, persisting each completed task."""
    path = args.out_dir / "baselines.json"
    source = args.baselines_json
    if args.run_baselines_only and source:
        path = source
    if source and not args.run_baselines_only:
        data = json.loads(source.read_text(encoding="utf-8"))
    elif args.resume and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {}
    timings = {}
    failed = []
    device = None
    for task in tasks:
        key = task.task_id
        row = data.get(key) or data.get(key + ".py")
        if row is None or row.get("status") == "error":
            if key in previous or (source and not args.run_baselines_only):
                raise ValueError(f"Missing usable baseline for {key}")
            if args.mock:
                row = {
                    **_reference(task), "device_name": "mock", "init_seed": INIT_SEED,
                    "mock": True, "status": "ok", "strict_fp32": True,
                    "norm_affine_nondegenerate": True,
                    "eager": {"median_ms": 1.5}, "torch_compile": {"timing": {"median_ms": 1.0}},
                    "combined_roofline_ms": 0.6, "roofline_regime": "memory_bound",
                    "peak_vram_mb": 0.0,
                }
            else:
                row = measure_baseline(Path(task.metadata["path"]))
            data[key] = row
            _write_json(path, data)
        if row.get("status") == "error":
            failed.append(key)
            continue
        if row.get("status") != "ok" or row.get("strict_fp32") is not True:
            raise ValueError(f"Invalid strict FP32 baseline for {key}. Check {path}")
        if (not args.mock and row.get("mock") is not True
                and row.get("norm_affine_nondegenerate") is not True):
            raise ValueError(
                f"Baseline for {key} requires norm_affine_nondegenerate=true. "
                "Re-measure baselines with the repaired evaluator to avoid reusing "
                "degenerate L2_23 GroupNorm baselines."
            )
        if not args.mock and row.get("mock"):
            raise ValueError(f"Synthetic baseline supplied for {key}")
        if any(row.get(k) != v for k, v in _reference(task).items()):
            raise ValueError(f"Baseline reference filename or SHA-256 mismatch for {key}")
        if (row.get("init_seed") != INIT_SEED or not isinstance(row.get("device_name"), str)
                or not row["device_name"].strip() or (device and row["device_name"] != device)
                or row.get("roofline_regime") not in ("compute_bound", "memory_bound")):
            raise ValueError(f"Invalid baseline provenance for {key}")
        device = row["device_name"]
        peak = row.get("peak_vram_mb")
        if not _valid_number(peak) or peak < 0 or (not row.get("mock") and peak == 0):
            raise ValueError(f"Invalid baseline peak VRAM for {key}")
        task.metadata.update(device_name=device, peak_vram_mb=peak)
        task.baseline_eager_ms = row["eager"]["median_ms"]
        task.baseline_compile_ms = row["torch_compile"]["timing"]["median_ms"]
        task.roofline_ms = row["combined_roofline_ms"]
        task.roofline_regime = row["roofline_regime"]
        for ms in (task.baseline_eager_ms, task.baseline_compile_ms, task.roofline_ms):
            if not _valid_number(ms) or ms <= 0:
                raise ValueError(f"Invalid timing for {key}")
        timings[key] = [task.baseline_eager_ms, task.baseline_compile_ms, task.roofline_ms,
                        task.roofline_regime, device, peak]
        if key in previous and previous[key] != timings[key]:
            raise ValueError(f"Baseline changed for {key}")
    if failed:
        raise ValueError(f"Baseline verification failed for {', '.join(failed)}. Check {path} and retry with --resume")
    if source and source != path:
        _write_json(path, data)
    return timings


def _metrics(rows: list[TrialRecord]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row.task_id].append(row)
    best = {}
    for key, trials in groups.items():
        best[key] = min((r.timing_ms for r in trials if r.edge_qualified), default=None)
    loops = [r for r in rows if r.dead_loop_detected and not r.is_infra_error]
    return {
        "tasks": len(groups), "trials": len(rows), "best_ms": best,
        "pass@1": sum(v[0].edge_qualified for v in groups.values()),
        "stock_pass@1": sum(v[0].passed for v in groups.values()),
        "stock_pass@k": sum(any(r.passed for r in v) for v in groups.values()),
        "stock_passed": sum(r.passed for r in rows),
        "edge_qualified": sum(r.edge_qualified for r in rows),
        "infra_errors": sum(r.is_infra_error for r in rows),
        "combined_peak_vram_mb": max((r.combined_peak_vram_mb for r in rows
                                      if r.combined_peak_vram_mb is not None), default=None),
        "avoided_evaluator_submissions": sum(r.lint_skipped or r.prescreen_skipped for r in rows),
        "pass@k": sum(ms is not None for ms in best.values()),
        "fast_eager": sum(any(r.edge_qualified and (r.speedup_vs_eager or 0) > 1 for r in v)
                          for v in groups.values()),
        "fast_compile": sum(any(r.edge_qualified and (r.speedup_vs_compile or 0) > 1 for r in v)
                            for v in groups.values()),
        "lint_skipped": sum(r.lint_skipped for r in rows),
        "prescreen_skipped": sum(r.prescreen_skipped for r in rows),
        "lint_t_minus_overlap": sum(r.lint_hit and r.t_minus_matched for r in rows),
        "t_minus_would_skip": sum(r.t_minus_would_skip for r in rows),
        "speed_advice_activations": sum(bool(r.speed_advice_rules) for r in rows),
        "account_counts": dict(Counter(r.llm_account for r in rows if r.llm_account)),
        "dead_loop_turns": len(loops),
        "dead_loop_escape_rate": sum(r.edge_qualified for r in loops) / len(loops) if loops else None,
        "t_minus_activations": sum(bool(r.prescreen_hit_rules) for r in rows),
        "k_human_activations": sum(bool(r.retrieved_principles) for r in rows),
        "aufhebung_activations": sum(r.aufhebung_triggered for r in rows),
    }


def _report(out: Path, rows: list[TrialRecord], controllers: dict, config: dict) -> None:
    summary = {
        "backend": config["backend"], "turns": config["turns"], "total_trials": len(rows),
        "max_prompt_chars": max((r.prompt_chars for r in rows), default=0),
        "certification": "edge_qualified", "arms": {}, "paired_wins": [],
        "excluded_tasks": config.get("excluded_tasks", []),
        "combined_peak_vram_mb": max((r.combined_peak_vram_mb for r in rows
                                     if r.combined_peak_vram_mb is not None), default=None),
    }
    summary.update(dict.fromkeys(TOTALS, 0))
    if config["backend"] == "mock":
        generation = "CPU simulation with scripted outcomes and synthetic timings."
    elif config["backend"] == "codex_low":
        generation = "Generated with codex gpt-6.3-astra (reasoning_effort=low)."
    else:
        generation = f"Generated with the pinned {MODEL} snapshot."
    lines = [
        "# Strict FP32 continual stream", "",
        generation,
        "",
        f"Each arm used {config['turns']} calls per task. The longest prompt used "
        f"{summary['max_prompt_chars']} characters.",
        "",
        "Pass, speed and paired wins require edge_qualified results that pass both stock and "
        "batch-17 checks. Stock columns count tasks passing the stock shape alone, including "
        "edge-qualified passes. Fast means a time below the corresponding baseline. "
        "Escape measures certified passes following a detected dead loop. "
        "Overlap counts trials flagged by both lint and T-. SpeedAdv counts prompts with speed advice.",
        "",
        "Infrastructure failures do not update the learned rules or principle weights.",
    ]
    if summary["excluded_tasks"]:
        lines.extend(["", "Excluded by baseline VRAM limit", *(
            f"- {key}" for key in summary["excluded_tasks"]
        )])
    for arm, controller in controllers.items():
        trials = [r for r in rows if r.arm == arm]
        stats = {
            "overall": _metrics(trials),
            "early": _metrics([r for r in trials if r.task_idx <= 8]),
            "late": _metrics([r for r in trials if r.task_idx > 8]),
        }
        if controller.negative:
            stats["t_minus"] = controller.negative.snapshot()
        if controller.bridge:
            stats["principles"] = [asdict(c) for c in controller.bridge.cards.values()]
        if controller.speed_memory:
            stats["speed_memory"] = controller.speed_memory.snapshot()
        if controller.text_memory:
            stats["text_memory"] = sum(len(lessons) for lessons in controller.text_memory._lessons.values())
        summary["arms"][arm] = stats
        for key in TOTALS:
            summary[key] += stats["overall"][key]

    summary["stock_passed"] = sum(row.passed for row in rows)
    summary["edge_qualified"] = sum(row.edge_qualified for row in rows)
    lines.extend(["", f"Across {len(rows)} trials, {summary['stock_passed']} passed on the stock shape "
                  f"and {summary['edge_qualified']} qualified on both shapes. "
                  f"Lint and T- accounted for {summary['avoided_evaluator_submissions']} "
                  "`avoided_evaluator_submissions`."])
    peak = summary["combined_peak_vram_mb"]
    if peak is not None:
        label = "remote evaluator" if config["backend"] == "codex_low" else "combined Qwen and evaluator"
        lines.append(f"Peak {label} allocation was {peak:.1f} MB.")

    for section, title in (("overall", "Overall"), ("early", "Early [1..8]"), ("late", "Late [9..16]")):
        lines.extend([
            "", f"## {title}", "",
            "| Arm | Tasks | pass@1 | pass@k | fast_eager | fast_compile | stock_pass@1 | "
            "stock_pass@k | Lint | T- | Infra | Escape | Aufhebung | Overlap | SpeedAdv |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, stats in summary["arms"].items():
            m = stats[section]
            escape = m["dead_loop_escape_rate"]
            rate = f"{escape:.1%}" if escape is not None else "—"
            lines.append(f"| {arm} | {m['tasks']} | {m['pass@1']} | {m['pass@k']} | "
                         f"{m['fast_eager']} | {m['fast_compile']} | {m['stock_pass@1']} | "
                         f"{m['stock_pass@k']} | {m['lint_skipped']} | {m['prescreen_skipped']} | "
                         f"{m['infra_errors']} | {rate} | {m['aufhebung_activations']} | "
                         f"{m['lint_t_minus_overlap']} | {m['speed_advice_activations']} |")
        lines.extend(["", "### Paired wins", "",
                      "The fastest edge-qualified time wins. Two failures or equal times tie.", "",
                      "| Arm A | Arm B | A wins | B wins | Ties |", "|---|---|---:|---:|---:|"])
        for a, b in combinations(controllers, 2):
            x, y = (summary["arms"][arm][section]["best_ms"] for arm in (a, b))
            wins_a = sum(t is not None and (y[k] is None or t < y[k]) for k, t in x.items())
            wins_b = sum(t is not None and (x[k] is None or t < x[k]) for k, t in y.items())
            ties = len(x) - wins_a - wins_b
            lines.append(f"| {a} | {b} | {wins_a} | {wins_b} | {ties} |")
            summary["paired_wins"].append(dict(section=section, arm_a=a, arm_b=b,
                                               wins_a=wins_a, wins_b=wins_b, ties=ties))
    _write_json(out / "summary.json", summary)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _config_hash(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _configuration(args, tasks):
    adapters = Path(__file__).parent / "adapters"
    paths = sorted(adapters.glob("kernelbench_*.py"))
    extra = {}
    if args.backend == "codex_low":
        model_path = MODEL_ID
        paths.extend([
            adapters / "remote_kernelbench_adapter.py", adapters.parent / "backends/codex_low.py",
            adapters.parent / "workers/gpu_eval_ipc_worker.py", adapters.parent / "workers/__init__.py",
        ])
        extra = {"codex_accounts": list(args.codex_accounts), "remote_host": args.remote_host,
                 "remote_eval_ipc": args.remote_eval_ipc}
    else:
        model_path = "mock" if args.mock else str(_model_path())
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return {
        "backend": "mock" if args.mock else args.backend,
        "model_path": model_path, **extra,
        "arms": args.arms, "turns": args.turns, "base_seed": args.base_seed,
        "stream": args.stream, "order_mode": args.order_mode, "order_seed": args.order_seed,
        "account_offset": args.account_offset,
        "max_new_tokens": args.max_new_tokens,
        "max_baseline_vram_mb": args.max_baseline_vram_mb,
        "manifest": [{"task_id": t.task_id, "family": t.family,
                      "relative_path": t.metadata["relative_path"], **_reference(t)} for t in tasks],
        "verifier_sha256": compute_verifier_revision(),
        "verifier_sources": sources,
    }


def _bind_run(args, tasks, manifest):
    config = _configuration(args, tasks)
    previous = {}
    digest = None
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        digest = saved.pop("config_hash", None)
        if digest != _config_hash(saved) or any(saved.get(k) != v for k, v in config.items()):
            raise ValueError("Resume configuration, manifest or verifier changed")
        previous = saved["baselines"]
    config["baselines"] = load_baselines(args, tasks, previous)
    limit = args.max_baseline_vram_mb
    config["excluded_tasks"] = [
        t.task_id for t in tasks if limit is not None and t.metadata["peak_vram_mb"] > limit
    ]
    config["config_hash"] = _config_hash(config)
    if digest is not None:
        if digest != config["config_hash"]:
            raise ValueError("Resume baselines or admission changed")
    else:
        _write_json(manifest, config)
    return config


def _run(args) -> None:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log, generations, manifest = (out / name for name in ("trials.jsonl", "generations.jsonl", "run.json"))
    if log.exists() or generations.exists() or manifest.exists():
        if not args.resume or args.run_baselines_only:
            raise ValueError("Run already exists. Use --resume or another output directory.")
        if not manifest.exists():
            raise ValueError("Missing run configuration for resume")
    tasks = load_stream(args.kernelbench_dir, args.max_tasks, stream=args.stream,
                        order_mode=args.order_mode, order_seed=args.order_seed)
    if args.run_baselines_only:
        load_baselines(args, tasks, {})
        print(f"Completed baselines for {len(tasks)} tasks.")
        return

    config = _bind_run(args, tasks, manifest)
    jobs = [(idx, arm, task.task_id) for idx, task in enumerate(tasks, 1)
            if task.task_id not in config["excluded_tasks"] for arm in args.arms]
    accounts = args.codex_accounts if args.backend == "codex_low" else None
    max_attempts = min(len(accounts), 2) if accounts is not None else 1
    rows = _checkpoint(log, jobs, args.turns, args.base_seed, config["baselines"], allow_mock=args.mock,
                       allowed_accounts=accounts, max_attempts=max_attempts)
    if args.mock:
        adapter = MockAdapter(args.base_seed)
        generate, render = adapter.generate, str
    elif args.backend == "codex_low":
        adapter = RemoteKernelBenchAdapter(
            args.remote_host, args.remote_eval_ipc, allow_mock=False,
            expected_device=tasks[0].metadata["device_name"],
            expected_verifier_sha256=config["verifier_sha256"],
        )
        generate = CodexLowGenerator(accounts=args.codex_accounts, start_offset=args.account_offset)
        render = generate.render_prompt
    else:
        adapter = KernelBenchAdapter()
        generate = LocalQwen(args.max_new_tokens, config["model_path"], tasks[0].metadata["device_name"])
        render = generate.render_prompt
    journal = GenerationLog(generations, jobs, args.turns, args.base_seed, rows, adapter, generator=generate,
                            allowed_accounts=accounts, max_attempts=max_attempts)
    if args.backend == "codex_low" and args.resume:
        # Pending proposals already consumed a turn in the account rotation.
        generate.start_offset += len(rows) + len(journal.pending)
    controllers = {
        arm: ContinualController(adapter, arm, generate, turns=args.turns, base_seed=args.base_seed,
                                 render_prompt=render, generation_hook=journal) for arm in args.arms
    }
    with log.open("a", encoding="utf-8") as file:
        def checkpoint(row: TrialRecord):
            # Qwen stays resident while the isolated worker owns its own allocator.
            row.qwen_allocated_mb = (0.0 if args.mock or args.backend == "codex_low"
                                     else generate.torch.cuda.memory_allocated(0) / 1e6)
            if row.peak_vram_mb is not None:
                row.combined_peak_vram_mb = row.qwen_allocated_mb + row.peak_vram_mb
            append_row(file, row.to_dict())
            rows.append(row)

        for index, (idx, arm, _) in enumerate(jobs):
            start = index * args.turns
            controllers[arm].run_task(tasks[idx - 1], idx, completed=rows[start:start + args.turns],
                                      on_trial=checkpoint)
            if arm == args.arms[-1]:
                print(f"Completed task {idx}/{len(tasks)} across {len(controllers)} arms.", flush=True)
    _report(out, rows, controllers, config)
    print(f"Completed {len(rows)} trials. Wrote summary.json and report.md.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Use a scripted CPU-only simulation")
    mode.add_argument("--backend", choices=["qwen3_local", "codex_low"])
    parser.add_argument("--remote-eval-ipc", help="Worker IPC directory on the evaluation host")
    parser.add_argument("--remote-host", default="jtl110gpu2", help="SSH destination or 'local' for shared files")
    parser.add_argument("--codex-accounts", default=",".join(ALLOWED_ACCOUNTS), type=parse_accounts)
    parser.add_argument("--account-offset", type=int, default=0, help="Starting index for account rotation")
    parser.add_argument("--kernelbench-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), help="Arm names separated by spaces or commas")
    parser.add_argument("--stream", choices=STREAMS, default="l1_l2_16")
    parser.add_argument("--order-mode", choices=("original", "reversed", "shuffled"), default="original")
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1280)
    parser.add_argument("--baselines-json", type=Path,
                        help="Read strict baselines, or write them here with --run-baselines-only")
    parser.add_argument("--max-baseline-vram-mb", type=float,
                        help="Exclude tasks above this baseline peak across all arms")
    parser.add_argument("--run-baselines-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.arms = [arm for group in args.arms for arm in group.split(",")]
    if not (args.mock or args.backend or args.run_baselines_only):
        parser.error("Select --mock, --backend qwen3_local, --backend codex_low or --run-baselines-only")
    if args.backend == "codex_low":
        if args.run_baselines_only:
            parser.error("--backend codex_low cannot be combined with --run-baselines-only")
        if not args.remote_eval_ipc or not args.remote_eval_ipc.strip():
            parser.error("--backend codex_low requires --remote-eval-ipc")
    if len(set(args.arms)) != len(args.arms) or set(args.arms) - ARMS.keys():
        parser.error("Select unique arms from " + ", ".join(ARMS))
    if args.turns < 1 or args.max_new_tokens < 1:
        parser.error("--turns and --max-new-tokens must be positive")
    if args.max_baseline_vram_mb is not None and (
        not math.isfinite(args.max_baseline_vram_mb) or args.max_baseline_vram_mb <= 0
    ):
        parser.error("--max-baseline-vram-mb must be finite and positive")
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "error_detail.log").open("a", encoding="utf-8") as detail:
            with redirect_stderr(detail):
                try:
                    _run(args)
                except Exception:
                    traceback.print_exc(file=detail)
                    raise
    except Exception:
        print("Run stopped. Check the output directory and error_detail.log.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
