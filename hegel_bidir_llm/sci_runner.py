"""Run continual scientific equation discovery with the shared six-arm controller."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stderr
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hegel_bidir_llm.checkpoint import GenerationLog, _rows, _validate_order, append_row
from hegel_bidir_llm.core.controller import ARMS, SEED_STRIDE, ContinualController, _reward
from hegel_bidir_llm.core.types import TrialRecord


MODEL = "Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
MODEL_DIRS = (
    Path("/mnt/data/erzhu419/hegel_o2o_work"),
    Path("/home/zhengliang01/scheduleurm_work/hegel_o2o_work"),
)
SECTIONS = (("overall", "Overall"), ("early", "Early [1..8]"), ("late", "Late [9..16]"))
TOTALS = ("lint_skipped", "prescreen_skipped", "t_minus_activations", "k_human_activations",
          "aufhebung_activations", "infra_errors", "stock_passed", "edge_qualified")


def _model_path() -> Path:
    for root in MODEL_DIRS:
        for relative in (f"hf_cache/hub/models--unsloth--{MODEL}/snapshots/pinned", f"hf_models/{MODEL}"):
            path = root / relative
            if path.is_dir():
                return path.resolve()
    raise FileNotFoundError(f"No local snapshot found for {MODEL}")


def _mock_generator(base_seed):
    """Use real fits and scripted proposals shared across arms, including repeated defects."""
    def generate(prompt, seed):
        task_idx, turn = divmod(seed - base_seed, SEED_STRIDE)
        fault = "x0 / 0" if task_idx % 2 else "x0 ^ 2"
        n_vars = int(re.search(r"\bn_vars=(\d+)", prompt)[1])
        affine = "c0 + c1*x0" + (" + c2*x1" if n_vars > 1 else "")
        proposals = (fault, fault, affine, "c0", "x0", "tanh(x0)")
        code = proposals[(turn - 1) % len(proposals)]
        raw = f"```expr\n{code}\n```"
        return raw, len(raw.split()), False, 0.0

    return generate


def _backend(args):
    if args.mock:
        return _mock_generator(args.base_seed), str, "mock"
    if args.backend == "qwen3_local":
        from hegel_bidir_llm.runner import LocalQwen

        path = _model_path()
        generator = LocalQwen(args.max_new_tokens, path)
        return generator, generator.render_prompt, str(path)

    from hegel_bidir_llm.backends.codex_low import CodexLowGenerator

    generator = CodexLowGenerator(accounts=args.codex_accounts)
    return generator, generator.render_prompt, generator.model_id


def _write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def _bind_run(args, tasks, model_path, path):
    folder = Path(__file__).parent / "adapters"
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(folder.glob("scidiscovery_*.py"))}
    config = {
        "backend": "mock" if args.mock else args.backend, "model_path": model_path,
        "arms": args.arms, "turns": args.turns, "base_seed": args.base_seed,
        "max_new_tokens": args.max_new_tokens, "max_tasks": args.max_tasks,
        "manifest": [{"task_id": t.task_id, "family": t.family,
                      "data_sha256": t.metadata["data_sha256"]} for t in tasks],
        "adapter_sources": sources,
    }
    if args.backend == "codex_low":
        config["codex_accounts"] = list(args.codex_accounts)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    config["config_hash"] = hashlib.sha256(payload.encode()).hexdigest()
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration, data or adapter sources changed")
    else:
        _write_json(path, config)
    return config


def _job_key(row: TrialRecord) -> dict:
    return {"arm": row.arm, "task_idx": row.task_idx, "task_id": row.task_id, "turn": row.turn,
            "job_id": f"{row.arm}_t{row.task_idx}_{row.turn}"}


def _load_trials(path, jobs, args, adapter) -> list[TrialRecord]:
    """Use the shared log ordering with scientific verdicts and principle IDs."""
    rows = []
    cards = {card.principle_id for card in adapter.get_principles()}
    best = None
    for data in _rows(path):
        task_id = _validate_order(data, len(rows), jobs, args.turns, args.base_seed)
        qualified = data.pop("edge_qualified")
        elapsed = data.pop("wall_eval_s")
        data["prescreen_hit_rules"] = tuple(data["prescreen_hit_rules"])
        row = TrialRecord(**data)
        arm = ARMS[row.arm]
        if row.turn == 1:
            best = None
        ids = row.retrieved_principles
        if (row.task_id != task_id or qualified is not row.edge_qualified
                or any(type(flag) is not bool for flag in
                       (row.passed, row.lint_skipped, row.prescreen_skipped, row.is_infra_error))
                or elapsed != row.eval_s or not math.isfinite(elapsed) or elapsed < 0
                or row.reward != _reward(row.feedback(), best)
                or len(set(ids)) != len(ids) or len(ids) > (2 if arm.priors else 0)
                or not cards.issuperset(ids)
                or row.lint_skipped != row.failure_class.startswith("lint/")
                or (row.lint_skipped and (not arm.lint or row.prescreen_skipped))
                or (row.prescreen_skipped and (not arm.negative or not row.prescreen_hit_rules))
                or ((row.lint_skipped or row.prescreen_skipped) and (elapsed or row.is_infra_error))
                or (row.passed and (row.is_infra_error or row.timing_ms is None))
                or (row.timing_ms is not None and (
                    row.lint_skipped or row.prescreen_skipped or not row.candidate_code
                    or not math.isfinite(row.timing_ms) or row.timing_ms <= 0))):
            raise ValueError("Inconsistent scientific trial checkpoint")
        if qualified and (best is None or row.timing_ms < best.median_ms):
            best = row.feedback()
        rows.append(row)
    return rows


def _load_details(path, rows):
    """The trial append commits the preceding details append. Drop an uncommitted tail."""
    details = list(_rows(path))
    if len(details) < len(rows):
        raise ValueError("A committed trial has no evaluation details")
    for row, detail in zip(rows, details):
        checks = detail["edge_checks"]
        if (any(detail[k] != v for k, v in _job_key(row).items())
                or detail["bic_loss"] != row.timing_ms
                or (checks and all(checks.values()) is not row.edge_shape_ok)
                or row.passed != (row.timing_ms is not None and detail["val_nrmse"] <= 0.35)):
            raise ValueError("Evaluation details disagree with committed trial")
    if len(details) > len(rows):
        with path.open("r+b") as file:
            for _ in rows:
                file.readline()
            file.truncate()
            os.fsync(file.fileno())
    return details[:len(rows)]


def _metrics(entries):
    from hegel_bidir_llm.adapters.scidiscovery_eval import empty_details

    groups = defaultdict(list)
    rows = []
    for row, detail in entries:
        groups[row.task_id].append((row, detail))
        rows.append(row)

    # Select by validation loss within each pool. Only the post-hoc OOD
    # comparison takes an independent minimum.
    selected = {}
    best_ood = {}
    best_cert_bic = {}
    cert_ood = []
    for task_id, group in groups.items():
        scores = [d for _, d in group if d.get("bic_loss") is not None]
        selected[task_id] = min(scores, key=lambda d: d["bic_loss"], default=empty_details())
        best_ood[task_id] = min((d["test_ood_nrmse"] for _, d in group
                                 if d.get("test_ood_nrmse") is not None), default=None)
        certified = (d for r, d in group if r.edge_qualified
                     and d.get("bic_loss") is not None and math.isfinite(d["bic_loss"]))
        winner = min(certified, key=lambda d: d["bic_loss"], default={})
        best_cert_bic[task_id] = winner.get("bic_loss")
        ood = winner.get("test_ood_nrmse")
        if ood is not None and math.isfinite(ood):
            cert_ood.append(ood)

    def median(scores):
        values = sorted(v for v in scores if v is not None)
        if not values:
            return None
        # Avoid overflow when both middle losses are close to the float limit.
        lo, hi = values[(len(values) - 1) // 2], values[len(values) // 2]
        return lo + (hi - lo) / 2

    def typical(key):
        return median(d.get(key) for d in selected.values())

    loops = [r for r in rows if r.dead_loop_detected and not r.is_infra_error]
    return {
        "tasks": len(groups), "trials": len(rows),
        "pass@1": sum(group[0][0].edge_qualified for group in groups.values()),
        "pass@k": sum(any(r.edge_qualified for r, _ in group) for group in groups.values()),
        "stock_pass@k": sum(any(r.passed for r, _ in group) for group in groups.values()),
        "med_val_bic": typical("bic_loss"), "med_test_id": typical("test_id_nrmse"),
        "med_test_ood": typical("test_ood_nrmse"),
        "med_cert_bic": median(best_cert_bic.values()), "med_cert_ood": median(cert_ood),
        "ood_recovered_005": sum(d["ood_recovered_005"] for d in selected.values()),
        "best_bic_loss": {key: d["bic_loss"] for key, d in selected.items()},
        "best_test_ood_nrmse": best_ood,
        "best_cert_bic": best_cert_bic,
        "stock_passed": sum(r.passed for r in rows),
        "edge_qualified": sum(r.edge_qualified for r in rows),
        "lint_skipped": sum(r.lint_skipped for r in rows),
        "prescreen_skipped": sum(r.prescreen_skipped for r in rows),
        "t_minus_activations": sum(bool(r.prescreen_hit_rules) for r in rows),
        "k_human_activations": sum(bool(r.retrieved_principles) for r in rows),
        "aufhebung_activations": sum(r.aufhebung_triggered for r in rows),
        "dead_loop_turns": len(loops),
        "dead_loop_escape_rate": sum(r.edge_qualified for r in loops) / len(loops) if loops else None,
        "infra_errors": sum(r.is_infra_error for r in rows),
    }


def _paired_wins(arms, section, metric):
    for a, b in combinations(arms, 2):
        x, y = (arms[arm][section]["best_" + metric] for arm in (a, b))
        wins_a = sum(v is not None and (y[k] is None or v < y[k]) for k, v in x.items())
        wins_b = sum(v is not None and (x[k] is None or v < x[k]) for k, v in y.items())
        yield dict(section=section, metric=metric, arm_a=a, arm_b=b, wins_a=wins_a, wins_b=wins_b,
                   ties=len(x) - wins_a - wins_b)


def _report(out, rows, details, controllers, config):
    summary = {
        "backend": config["backend"], "turns": config["turns"], "total_trials": len(rows),
        "max_prompt_chars": max(r.prompt_chars for r in rows),
        "certification": "edge_qualified", "arms": {}, "paired_wins": [],
    }
    summary.update(dict.fromkeys(TOTALS, 0))
    for arm, controller in controllers.items():
        entries = [(r, d) for r, d in zip(rows, details, strict=True) if r.arm == arm]
        stats = {
            "overall": _metrics(entries),
            "early": _metrics((r, d) for r, d in entries if r.task_idx <= 8),
            "late": _metrics((r, d) for r, d in entries if r.task_idx > 8),
        }
        if controller.negative:
            stats["t_minus"] = controller.negative.snapshot()
        if controller.bridge:
            stats["principles"] = [asdict(c) for c in controller.bridge.cards.values()]
        summary["arms"][arm] = stats
        for key in TOTALS:
            summary[key] += stats["overall"][key]

    lines = [
        "# Scientific equation discovery", "",
        f"Each arm used {config['turns']} proposals per task with {config['backend']}. "
        f"The longest prompt used {summary['max_prompt_chars']} characters.",
        "Mock runs use scripted expressions and the same numerical verifier as model runs.", "",
        "Pass counts require both validation and edge checks. Stock counts require validation alone. "
        "Medians and OOD recovery counts use the lowest finite validation BIC per task. "
        "Certified medians use the BIC and OOD error of the lowest-BIC edge-qualified turn per task. "
        "Missing scores are omitted from medians. Lint and T- count skipped evaluations. "
        "Escape is the fraction of dead-loop turns that achieved an edge-qualified pass.", "",
        "Paired wins compare the lowest available score per task for each metric independently. "
        "The OOD comparison is post-hoc only. Equal scores or two missing scores tie.",
    ]

    def show(value, fmt=".5g"):
        return format(value, fmt) if value is not None else "—"

    for section, title in SECTIONS:
        lines.extend([
            "", f"## {title}", "",
            "| Arm | Tasks | pass@1 | pass@k | stock_pass@k | med_val_bic | med_test_id | "
            "med_test_ood | med_cert_bic | med_cert_ood | ood_rec(<0.05) | Lint | T- | Aufhebung | Escape | Infra |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for arm, stats in summary["arms"].items():
            m = stats[section]
            lines.append(f"| {arm} | {m['tasks']} | {m['pass@1']} | {m['pass@k']} | {m['stock_pass@k']} | "
                         f"{show(m['med_val_bic'])} | {show(m['med_test_id'])} | {show(m['med_test_ood'])} | "
                         f"{show(m['med_cert_bic'])} | {show(m['med_cert_ood'])} | "
                         f"{m['ood_recovered_005']} | {m['lint_skipped']} | {m['prescreen_skipped']} | "
                         f"{m['aufhebung_activations']} | {show(m['dead_loop_escape_rate'], '.1%')} | "
                         f"{m['infra_errors']} |")
        for metric in ("bic_loss", "test_ood_nrmse", "cert_bic"):
            lines.extend(["", f"### Paired wins on best {metric}", "",
                          "| Arm A | Arm B | A wins | B wins | Ties |", "|---|---|---:|---:|---:|"])
            for pair in _paired_wins(summary["arms"], section, metric):
                summary["paired_wins"].append(pair)
                lines.append("| {arm_a} | {arm_b} | {wins_a} | {wins_b} | {ties} |".format(**pair))
    _write_json(out / "summary.json", summary)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run(args):
    from hegel_bidir_llm.adapters.scidiscovery_adapter import SciDiscoveryAdapter
    from hegel_bidir_llm.adapters.scidiscovery_data import load_tasks
    from hegel_bidir_llm.adapters.scidiscovery_eval import empty_details

    out = args.out_dir
    manifest = out / "run.json"
    log = out / "trials.jsonl"
    generations = out / "generations.jsonl"
    detail_log = out / "sci_eval_details.jsonl"
    if any(path.exists() for path in (manifest, log, generations, detail_log)):
        if not args.resume:
            raise ValueError("Run exists. Use --resume or a different output directory.")
        if not manifest.exists():
            raise ValueError("Missing run configuration for resume")
    tasks = load_tasks(args.data_dir, args.max_tasks)
    generate, render, model_path = _backend(args)
    config = _bind_run(args, tasks, model_path, manifest)
    adapter = SciDiscoveryAdapter()
    jobs = [(i, arm, task.task_id) for i, task in enumerate(tasks, 1) for arm in args.arms]
    rows = _load_trials(log, jobs, args, adapter)
    journal = GenerationLog(generations, jobs, args.turns, args.base_seed, rows, adapter)
    details = _load_details(detail_log, rows)
    controllers = {
        arm: ContinualController(adapter, arm, generate, turns=args.turns, base_seed=args.base_seed,
                                 render_prompt=render, generation_hook=journal) for arm in args.arms
    }
    with log.open("a", encoding="utf-8") as trials, detail_log.open("a", encoding="utf-8") as evaluations:
        def checkpoint(row):
            key = _job_key(row)
            if row.lint_skipped or row.prescreen_skipped or row.candidate_code is None:
                scores = empty_details()
            else:
                scores = adapter.details_by_job.pop(key["job_id"])
            detail = {**key, **scores}
            append_row(evaluations, detail)
            append_row(trials, row.to_dict())
            rows.append(row)
            details.append(detail)

        for index, (idx, arm, _) in enumerate(jobs):
            start = index * args.turns
            controllers[arm].run_task(tasks[idx - 1], idx, completed=rows[start:start + args.turns],
                                      on_trial=checkpoint)
            if arm == args.arms[-1]:
                print(f"Completed task {idx}/{len(tasks)} across {len(controllers)} arms.", flush=True)
    _report(out, rows, details, controllers, config)
    print(f"Completed {len(rows)} trials. Wrote summary.json and report.md.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Use scripted CPU-only proposals")
    mode.add_argument("--backend", choices=("qwen3_local", "codex_low"))
    parser.add_argument("--codex-accounts", default="erzhu419-gmail,zl701465",
                        help="Comma-separated Codex accounts in rotation order")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), help="Arm names separated by spaces or commas")
    parser.add_argument("--max-tasks", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.arms = [arm for group in args.arms for arm in group.split(",")]
    if len(set(args.arms)) != len(args.arms) or set(args.arms) - ARMS.keys():
        parser.error("Select unique arms from " + ", ".join(ARMS))
    if args.turns < 1 or args.max_new_tokens < 1:
        parser.error("--turns and --max-new-tokens must be positive")
    from hegel_bidir_llm.backends.codex_low import parse_accounts

    try:
        args.codex_accounts = parse_accounts(args.codex_accounts)
    except ValueError as exc:
        parser.error(f"--codex-accounts: {exc}")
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
