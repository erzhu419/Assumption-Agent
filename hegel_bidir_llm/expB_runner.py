"""Experiment B. Run each block under OUT/block_NN, then remeasure and analyze OUT.

The manifest contains donor and recipient arrays. Each task supplies task_id,
family, relative_path and task_sha256. Optional level and task (filename) must
agree with the reference. Search uses remote IPC. Run live --remeasure-winners
on the evaluation GPU node with the same build and panel.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import fcntl
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import fmean, median, quantiles
import sys

if not __package__:  # Scheduler invocations may use the script path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hegel_bidir_llm.adapters import kernelbench_eval
from hegel_bidir_llm.adapters.kernelbench_adapter import KernelBenchAdapter
from hegel_bidir_llm.adapters.remote_kernelbench_adapter import RemoteKernelBenchAdapter, runtime_pin_from
from hegel_bidir_llm.backends.codex_low import ALLOWED_ACCOUNTS, MODEL_ID, CodexLowGenerator, parse_accounts
from hegel_bidir_llm.checkpoint import EvalAttemptLog, GenerationLog, append_row, load_trials
from hegel_bidir_llm.core.controller import EXPB_ARMS, ContinualController
from hegel_bidir_llm.core.types import TaskSpec, TrialRecord
from hegel_bidir_llm.runner import MockAdapter
from hegel_bidir_llm.workers import compute_verifier_revision, write_json

C, R, D = ARMS = tuple(EXPB_ARMS)
HALF = 14
CONFIRMATION = "expB_advisory_transfer_confirmation_v1"
CANARY = "expB_technical_canary_v1"
LOCKED = {"num_blocks": 24, "turns": 5, "max_prompt_chars": 6000}
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 20261228


@dataclass
class Panel:
    donor: list[TaskSpec]
    recipient: list[TaskSpec]
    manifest_sha256: str
    baselines_sha256: str
    device: str
    timings: dict[str, tuple[float, float, float]]
    protocol: str = CONFIRMATION


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def _read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object)


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def load_panel(manifest: Path, kernelbench_dir: Path, baselines_json: Path, *,
               mock=False, allow_canary=False) -> Panel:
    """Validate every reference before applying task limits. Never import one."""
    raw = manifest.read_bytes()
    spec = json.loads(raw, object_pairs_hook=_unique_object)
    phases_required = {"donor", "recipient"}
    preflight = {"protocol", "locked_from", "max_prompt_chars", "turns", "num_blocks",
                 "donor_counts", "recipient_counts"}
    if (not isinstance(spec, dict) or not phases_required <= spec.keys()
            or spec.keys() - phases_required - preflight):
        raise ValueError("Invalid donor and recipient manifest schema")
    protocol = spec.get("protocol", CONFIRMATION)
    if protocol == CANARY and not allow_canary:
        raise ValueError("Technical canary panels are only permitted for --run-block")
    if (protocol not in (CONFIRMATION, CANARY)
            or "locked_from" in spec and not isinstance(spec["locked_from"], str)
            or any(type(spec[k]) is not int or spec[k] < 1
                   for k in LOCKED if k in spec)):
        raise ValueError("Invalid preflight metadata")
    if not mock and protocol == CONFIRMATION:
        for name, value in LOCKED.items():
            if spec.get(name, value) != value:
                raise ValueError(f"Confirmation manifest requires {name} = {value}")
    baseline_bytes = baselines_json.read_bytes()
    baselines = json.loads(baseline_bytes, object_pairs_hook=_unique_object)
    if not isinstance(baselines, dict):
        raise ValueError("Expected baselines keyed by task ID")
    root = kernelbench_dir.resolve()
    phases = {}
    timings = {}
    device = None
    paths = set()
    for phase in ("donor", "recipient"):
        entries = spec[phase]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Expected at least one {phase} task")
        if protocol == CONFIRMATION and len(entries) != HALF:
            raise ValueError(f"Expected exactly {HALF} {phase} tasks")
        tasks = phases[phase] = []
        for item in entries:
            required = {"task_id", "family", "relative_path", "task_sha256"}
            measurements = {"peak_vram_mb", "edge_peak_vram_mb", "contrast_margin", "ref_fwd_ms",
                            "fixed_prompt_chars", "headroom_6000"}
            if (not isinstance(item, dict) or not required <= item.keys()
                    or item.keys() - required - {"level", "task"} - measurements
                    or any(type(item[k]) not in (float, int) or not math.isfinite(item[k])
                           for k in measurements & item.keys())
                    or any(not isinstance(item[k], str) or not item[k].strip() for k in required)):
                raise ValueError(f"Invalid {phase} task schema")
            key, relative = item["task_id"], item["relative_path"]
            path = (root / relative).resolve()
            if key in timings or path in paths:
                raise ValueError(f"Duplicate or overlapping task {key}")
            paths.add(path)
            if (not re.fullmatch(r"level[23]/[^/]+\.py", relative) or not path.is_relative_to(root)
                    or path.name != item.get("task", path.name)):
                raise ValueError(f"Invalid reference path for {key}")
            level = int(relative[5])
            if (key != f"L{level}_{path.stem}" or type(item.get("level", level)) is not int
                    or level != item.get("level", level)):
                raise ValueError(f"Task ID or level disagrees with path for {key}")
            code = path.read_bytes()
            digest = sha256(code).hexdigest()
            if not code.strip() or digest != item["task_sha256"]:
                raise ValueError(f"Reference SHA-256 mismatch for {key}")
            row = baselines.get(key, baselines.get(key + ".py"))
            if (not isinstance(row, dict) or row.get("status") != "ok"
                    or row.get("strict_fp32") is not True or row.get("init_seed") != kernelbench_eval.INIT_SEED
                    or row.get("task_sha256") != digest or row.get("task") != path.name
                    or (not mock and row.get("mock"))
                    or not isinstance(row.get("device_name"), str) or not row["device_name"].strip()
                    or (device and row["device_name"] != device)
                    or row.get("roofline_regime") not in ("memory_bound", "compute_bound")):
                raise ValueError(f"Invalid strict FP32 baseline or device for {key}")
            if row.get("norm_affine_nondegenerate") is not True:
                raise ValueError(f"Baseline requires norm_affine_nondegenerate=true for {key}")
            device = row["device_name"]
            times = (row["eager"]["median_ms"], row["torch_compile"]["timing"]["median_ms"],
                     row["combined_roofline_ms"])
            if not all(map(_positive, times)):
                raise ValueError(f"Invalid baseline timings for {key}")
            timings[key] = times
            tasks.append(TaskSpec(key, item["family"], level, code.decode("utf-8"), *times,
                                  row["roofline_regime"], {"relative_path": relative, "path": str(path)}))
        counts = dict(Counter(f"L{t.level}" for t in tasks))
        if spec.get(f"{phase}_counts", counts) != counts:
            raise ValueError(f"Declared level counts disagree with {phase} tasks")
    return Panel(**phases, protocol=protocol, manifest_sha256=sha256(raw).hexdigest(),
                 baselines_sha256=sha256(baseline_bytes).hexdigest(), device=device, timings=timings)


def _block_dir(out: Path, block_id: int) -> Path:
    """Accept either the entire experiment root or its explicit block_N directory."""
    match = re.fullmatch(r"block_(\d+)", out.name)
    if match:
        if int(match[1]) != block_id:
            raise ValueError("Output directory disagrees with block ID")
        return out
    return out / f"block_{block_id:02d}"


def block_account_offset(block_id: int, base_offset: int, n_accounts: int) -> int:
    return (base_offset + (block_id // 2)) % n_accounts


def _recipient_orders(block_id, count):
    # Adjacent tasks start on opposite accounts. Reversing the order preserves
    # each arm's position parity, so each pair balances every arm exactly.
    rng = random.Random(block_id * 1009 + 3)
    orders = list(permutations(ARMS))
    for _ in range(count // 6):
        pairs = [ARMS[i:] + ARMS[:i] for i in range(len(ARMS))]
        rng.shuffle(pairs)
        for order in pairs:
            if rng.randrange(2):
                order = order[::-1]
            yield order
            yield order[::-1]
    # Rotate the final pair so each permutation occurs 56 times in 24 blocks.
    for i in range(0, count % 6, 2):
        last = orders[(block_id + i) % len(orders)]
        yield last
        yield last[::-1]


def _phase_jobs(panel, phase, block_id, limit):
    donor = phase == "donor"
    tasks = list(panel.donor if donor else panel.recipient)
    seed = block_id * 1009
    random.Random(seed + (1 if donor else 2)).shuffle(tasks)
    jobs = []
    orders = _recipient_orders(block_id, len(tasks))
    for idx, task in enumerate(tasks[:limit], 1):
        arms = (C,) if donor else next(orders)
        jobs.extend((idx, arm, task.task_id) for arm in arms)
    return tasks[:limit], jobs


def _config(args, panel, block_id, phase, jobs, *, search_sha=None):
    return {
        "block_id": block_id, "phase": phase, "manifest_sha256": panel.manifest_sha256,
        "baselines_sha256": panel.baselines_sha256, "device_name": panel.device,
        "verifier_sha256": search_sha or compute_verifier_revision(), "turns": args.turns,
        "max_prompt_chars": args.max_prompt_chars, "base_seed": args.base_seed,
        "backend": "mock" if args.mock else "codex_low", "model": "mock" if args.mock else MODEL_ID,
        "codex_accounts": list(args.codex_accounts), "remote_timeout_s": args.remote_timeout_s,
        "start_offset": block_account_offset(block_id, args.account_offset, len(args.codex_accounts)),
        "donor_count": len(panel.donor[:args.max_donor_tasks]),
        "recipient_count": len(panel.recipient[:args.max_recipient_tasks]),
        "jobs": [list(job) for job in jobs],
    }


def _checkpoint_options(args):
    return dict(allowed_accounts=None if args.mock else args.codex_accounts,
                max_attempts=1 if args.mock else min(len(args.codex_accounts), 2),
                max_prompt_chars=args.max_prompt_chars)


def _phase_receipt(trials, generations):
    # Bind the complete trial sequence, including the measured exposure flags,
    # before any offline scoring. Include tokens from unsuccessful CLI attempts.
    outputs = Counter()
    with generations.open(encoding="utf-8") as stream:
        for line in stream:
            proposal = json.loads(line, object_pairs_hook=_unique_object)
            if not isinstance(proposal, dict):
                raise ValueError("Invalid generation receipt")
            meta = proposal.get("call_meta") or {}
            if not isinstance(meta, dict):
                raise ValueError("Invalid generation telemetry")
            outputs[proposal["arm"]] += meta.get("output_tokens", proposal["out_tokens"])
    receipt = {"trials_sha256": sha256(trials.read_bytes()).hexdigest(),
               "generations_sha256": sha256(generations.read_bytes()).hexdigest(),
               "output_tokens": dict(outputs)}
    attempts = trials.with_name("eval_attempts.jsonl")
    if attempts.exists():
        receipt["eval_attempts_sha256"] = sha256(attempts.read_bytes()).hexdigest()
        if trials.parent.name == "recipient":
            handoff = trials.parent.parent / "donor_t_minus.json"
            receipt["donor_t_minus_sha256"] = sha256(handoff.read_bytes()).hexdigest()
    return receipt


def _block_runtime(out, panel, *, required):
    pin = None
    for phase in ("donor", "recipient"):
        path = out / phase / "runtime_pin.json"
        if not path.exists():
            if required:
                raise ValueError(f"Missing runtime pin {path}")
            continue
        current = runtime_pin_from(_read_json(path), str(path))
        if current["device_name"] != panel.device:
            raise ValueError(f"Runtime device disagrees with baseline in {path}")
        if pin is not None and current != pin:
            raise ValueError(f"Donor and recipient runtime pins disagree in {out}")
        pin = current
    return pin


def _phase_adapter(args, panel, out, rows, *, complete):
    if args.mock:
        return MockAdapter(args.base_seed)
    if args.run_block is None:
        return KernelBenchAdapter()
    # Phase-local adapters keep retry IDs separate even when phases reuse job names.
    expected = _block_runtime(out.parent, panel, required=False) or {}
    path = out / "runtime_pin.json"
    # A phase interrupted before its first worker verdict may still have only
    # parse errors, lint skips or failed READY checks. Never re-pin earlier work.
    if not path.is_file() and (complete or any(
        r.candidate_code is not None and not (r.lint_skipped or r.prescreen_skipped or r.is_infra_error)
        for r in rows
    )):
        raise ValueError(f"Missing runtime pin {path}")
    adapter = RemoteKernelBenchAdapter(
        args.remote_host, args.remote_eval_ipc, timeout_s=args.remote_timeout_s,
        expected_device=panel.device, expected_verifier_sha256=compute_verifier_revision(),
        expected_gpu_uuid=expected.get("gpu_uuid"), expected_cuda_version=expected.get("cuda_version"),
        expected_torch_version=expected.get("torch_version"),
        expected_triton_version=expected.get("triton_version"),
        on_runtime_pin=None if path.exists() else lambda pin: write_json(path, pin),
        cancel_pending_on_timeout=True,
    )
    if args.resume and expected and not complete:
        adapter.verify_worker()
    return adapter


def _run_phase(args, panel, block_id, out, phase, donor_snapshot=None):
    """Replay the same controllers for resume, remeasurement and final analysis."""
    offline = args.run_block is None
    tasks, jobs = _phase_jobs(panel, phase, block_id, getattr(args, f"max_{phase}_tasks"))
    config = _config(args, panel, block_id, phase, jobs, search_sha=args.search_sha if offline else None)
    run, trials, generations = (out / name for name in ("run.json", "trials.jsonl", "generations.jsonl"))
    attempts = out / "eval_attempts.jsonl"
    handoff_exists = phase == "donor" and (out.parent / "donor_t_minus.json").exists()
    receipt = attempts_from = None
    if run.exists():
        if not offline and not args.resume:
            raise ValueError("Run already exists. Use --resume or a fresh output directory.")
        saved = _read_json(run)
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid {phase} run configuration")
        receipt = saved.pop("complete", None)
        attempts_from = saved.pop("eval_attempts_from", None)
        if saved != config:
            raise ValueError(f"Changed {phase} configuration, manifest or job order for block {block_id}")
    elif offline or generations.exists() or trials.exists() or attempts.exists() or handoff_exists:
        raise ValueError(f"Missing {phase} run configuration")
    if offline and receipt is None:
        raise ValueError(f"Incomplete {phase} for block {block_id}")
    if receipt is not None and receipt != _phase_receipt(trials, generations):
        raise ValueError(f"Completed {phase} journals changed for block {block_id}")

    opts = _checkpoint_options(args)
    rows = load_trials(trials, jobs, args.turns, args.base_seed, panel.timings, allow_mock=args.mock, **opts)
    if (receipt is not None or handoff_exists) and len(rows) != len(jobs) * args.turns:
        raise ValueError(f"Completed {phase} trials are missing")
    adapter = _phase_adapter(args, panel, out, rows, complete=receipt is not None)
    if args.mock:
        generate, render = adapter.generate, str
    else:
        generate = CodexLowGenerator(accounts=args.codex_accounts, start_offset=config["start_offset"])
        render = generate.render_prompt
    journal = GenerationLog(generations, jobs, args.turns, args.base_seed, rows, adapter,
                            generator=generate, **opts)
    if not attempts.exists():
        # A legacy proposal awaiting commit may already have exhausted both
        # attempts. Only a clean boundary can safely start a new journal.
        if journal.pending:
            raise ValueError(f"Unknown evaluation budget for pending {phase} proposal without attempt log")
        if attempts_from is not None and (receipt is not None or attempts_from != len(rows)):
            raise ValueError(f"Missing {phase} evaluation attempts for block {block_id}")
    # Completed historical runs have no attempt log. For a legacy prefix being
    # resumed, record the first covered trial before any new evaluation.
    if attempts_from is None and receipt is None:
        attempts_from = 0 if attempts.exists() else len(rows)
        write_json(run, {**config, "eval_attempts_from": attempts_from})
    eval_log = None
    if attempts_from is not None or attempts.exists():
        eval_log = EvalAttemptLog(attempts, rows, journal, infra_retry_once=True,
                                  legacy_trials=0 if attempts_from is None else attempts_from)
    if not args.mock:
        # A proposal awaiting evaluation has already used an account slot.
        generate.start_offset += len(rows) + len(journal.pending)
    controllers = {
        arm: ContinualController(
            adapter, arm, generate, turns=args.turns, base_seed=args.base_seed,
            render_prompt=render, generation_hook=journal, eval_attempt_hook=eval_log,
            max_prompt_chars=args.max_prompt_chars, infra_retry_once=True,
            initial_negative_snapshot=donor_snapshot if arm == C else None,
        ) for arm in ((C,) if phase == "donor" else ARMS)
    }
    with nullcontext() if offline else trials.open("a", encoding="utf-8") as stream:
        def commit(row):
            append_row(stream, row.to_dict())
            rows.append(row)

        # A complete phase has no missing turns. Replay still verifies each
        # rendered prompt digest and the trial's pre-turn screening and advice.
        for slot, (idx, arm, _) in enumerate(jobs):
            start = slot * args.turns
            controllers[arm].run_task(tasks[idx - 1], idx, completed=rows[start:start + args.turns],
                                      on_trial=None if offline else commit)
    if receipt is None:
        receipt = _phase_receipt(trials, generations)
        write_json(run, {**config, "eval_attempts_from": attempts_from, "complete": receipt})
    return controllers[C], rows, receipt["output_tokens"]


def _process_block(args, panel, block_id, out):
    offline = args.run_block is None
    handoff = out / "donor_t_minus.json"
    if (offline or (out / "recipient").exists()) and not handoff.exists():
        raise ValueError("Missing donor handoff for existing recipient run")
    donor, _, _ = _run_phase(args, panel, block_id, out / "donor", "donor")
    donor.negative.mark_all_as_donor()
    snapshot = donor.negative.snapshot()
    if not offline and not handoff.exists():
        write_json(handoff, snapshot)
    saved = _read_json(handoff)
    if saved != snapshot:
        raise ValueError("Donor handoff disagrees with replay")
    _, rows, outputs = _run_phase(args, panel, block_id, out / "recipient", "recipient", saved)
    return rows, outputs


def run_block(args, panel):
    out = _block_dir(args.out_dir, args.run_block)
    out.mkdir(parents=True, exist_ok=True)
    # A second simultaneous --resume must not dispatch the same pending turn.
    directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Block {args.run_block} already has an active writer") from exc
        _process_block(args, panel, args.run_block, out)
    finally:
        os.close(directory)


def _completed_blocks(args, panel):
    """Validate both complete phases and the donor handoff before computing outcomes."""
    dirs = {}
    for path in args.out_dir.glob("block_*"):
        match = re.fullmatch(r"block_(\d+)", path.name)
        if match and path.is_dir():
            block_id = int(match[1])
            if block_id in dirs:
                raise ValueError("Duplicate block ID")
            dirs[block_id] = path
    if not dirs or ((args.analyze or not args.mock) and set(dirs) != set(range(args.num_blocks))):
        raise ValueError(f"Expected exactly blocks 0 through {args.num_blocks - 1}")
    build = None
    if not args.mock:
        # The launcher routes even and odd blocks to two fixed GPU lanes.
        lanes = {}
        for block_id, out in dirs.items():
            pin = _block_runtime(out, panel, required=True)
            uuid = pin.pop("gpu_uuid")
            if lanes.setdefault(block_id % 2, uuid) != uuid:
                raise ValueError(f"Worker GPU changed within the lane for block {block_id}")
            if build is not None and build != pin:
                raise ValueError("Worker runtime build changed across blocks")
            build = pin
    blocks, outputs = {}, {}
    for block_id in sorted(dirs):
        blocks[block_id], outputs[block_id] = _process_block(args, panel, block_id, dirs[block_id])
    return blocks, outputs, build


def select_winners(blocks: dict[int, list[TrialRecord]]) -> dict[tuple[int, str, str], TrialRecord]:
    """First minimum wins ties. Stock-only and unresolved attempts cannot win."""
    winners = {}
    for block_id, rows in blocks.items():
        for row in rows:
            if row.edge_qualified and not row.is_infra_error:
                key = (block_id, row.arm, row.task_id)
                if key not in winners or row.timing_ms < winners[key].timing_ms:
                    winners[key] = row
    return winners


def deduplicate_winners(winners):
    """Separate blind worker inputs from the private assignment to arm slots."""
    kernels, assignments = {}, []
    for (block_id, arm, task_id), row in sorted(winners.items()):
        digest = sha256(row.candidate_code.encode()).hexdigest()
        kernels[task_id, digest] = row.candidate_code
        assignments.append(dict(block_id=block_id, arm=arm, task_id=task_id, candidate_sha256=digest))
    return kernels, assignments


def _offline_provenance(args, panel):
    return {
        "manifest_sha256": panel.manifest_sha256, "baselines_sha256": panel.baselines_sha256,
        "verifier_sha256": args.remeasure_sha, "search_verifier_sha256": args.search_sha,
        "mock": args.mock,
    }


def _measurement_plan(args, panel, blocks):
    kernels, assignments = deduplicate_winners(select_winners(blocks))
    return kernels, {
        **_offline_provenance(args, panel),
        "block_ids": sorted(blocks), "winners": assignments,
    }


@lru_cache(maxsize=HALF)
def _reference_weighted(code: str) -> bool:
    """Identify registered floating state in the SHA-checked panel without executing it."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError("Cannot inspect reference model") from exc
    aliases = kernelbench_eval._aliases(tree.body)
    # Every locked recipient has at least one of these floating constructors.
    # Match actual calls, including aliases, rather than strings or comments.
    constructors = {"torch.nn." + name for name in (
        "Parameter", "Linear", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d",
        "ConvTranspose2d", "ConvTranspose3d", "Embedding", "LSTM", "RNN", "GRU",
    )}
    calls = {kernelbench_eval._symbol(node.func, aliases)
             for node in ast.walk(tree) if isinstance(node, ast.Call)}
    if calls & constructors:
        return True
    # needs_perturbation also checks floating buffers. Never infer a stateless
    # reference from an unrecognized module or ambiguous registered state.
    if ({"self.register_buffer", "self.register_parameter"} & calls
            or any(name.startswith("torch.nn.") and name.split(".")[-1][:1].isupper()
                   for name in calls)):
        raise ValueError("Cannot determine floating state of reference model")
    return False


def _validate_result(result, panel, mock, *, task: TaskSpec | None = None, expected_runtime=None):
    if result.get("is_infra_error") is not False:
        raise ValueError("Remeasurement interrupted by infrastructure failure")
    passed, speed = result.get("all_passed"), result.get("geomean_speedup")
    if (type(passed) is not bool or (passed and not _positive(speed))
            or (not passed and speed is not None)):
        raise ValueError("Inconsistent remeasurement verdict")
    pin = None
    if not mock:
        pin = runtime_pin_from(result, "remeasurement")
        if pin["device_name"] != panel.device:
            raise ValueError("Remeasurement device disagrees with baseline")
        for field, value in (expected_runtime or {}).items():
            if pin[field] != value:
                raise ValueError(f"Remeasurement runtime mismatch for {field}")
        if not passed and any(not isinstance(result.get(k), str) or not result[k].strip()
                              for k in ("failure_class", "error_message")):
            raise ValueError("Missing remeasurement failure evidence")
    if passed and not mock:
        if task is None:
            raise ValueError("A trusted reference is required for remeasurement")
        weighted = _reference_weighted(task.code)
        if result.get("needs_perturbation") is not weighted:
            raise ValueError("Weight-draw evidence disagrees with reference")
        seeds = kernelbench_eval._REMEASURE_WEIGHT_SEEDS
        if not weighted:
            seeds = seeds[:1]
        expected = [(seed, shape) for seed in seeds for shape in ("stock", "edge")]
        rows = result.get("conditions")
        if (result.get("strict_fp32") is not True or not isinstance(rows, list)
                or any(not isinstance(c, dict) for c in rows)
                or [(c.get("weight_seed"), c.get("shape")) for c in rows] != expected
                or any(c.get("passed") is not True or c.get("warmups") != 10 for c in rows)):
            raise ValueError("Invalid hidden weight or shape evidence")
        for condition in rows:
            for side in ("compile", "cand"):
                samples = condition.get(f"{side}_samples_ms")
                timing = condition.get(f"{side}_ms")
                if (not isinstance(samples, list) or len(samples) != 50
                        or any(type(x) is not float or not _positive(x) for x in samples)
                        or not _positive(timing) or timing != median(samples)):
                    raise ValueError("Invalid CUDA event samples or median")
        ratio = math.exp(fmean(math.log(c["compile_ms"] / c["cand_ms"]) for c in rows))
        if not math.isclose(speed, ratio, rel_tol=1e-12):
            raise ValueError("Inconsistent geomean speedup")
        speed = ratio
    if result.get("fast_110") is not (passed and speed > 1.10):
        raise ValueError("Inconsistent fast@1.10 result")
    return pin


def _load_results(path, plan, kernels, panel, *, require_complete, build=None):
    data = _read_json(path)
    results = data.pop("kernels")
    if data != plan or not isinstance(results, list):
        raise ValueError("Remeasurement provenance or winners changed")
    tasks = {task.task_id: task for task in panel.recipient}
    indexed = {}
    # The first kernel must match the search build. It also fixes the single
    # physical GPU for all subsequent blind measurements, including failures.
    expected = build
    for result in results:
        key = result["task_id"], result["candidate_sha256"]
        if key not in kernels or key in indexed:
            raise ValueError("Unexpected or duplicate remeasured kernel")
        expected = _validate_result(result, panel, plan["mock"], task=tasks[key[0]], expected_runtime=expected)
        indexed[key] = result
    if require_complete and indexed.keys() != kernels.keys():
        raise ValueError("Incomplete remeasurement")
    return indexed


def remeasure_winners(args, panel, blocks, build):
    path = args.out_dir / "remeasure_winners.json"
    kernels, plan = _measurement_plan(args, panel, blocks)
    tasks = {task.task_id: task for task in panel.recipient}
    results = {}
    if path.exists():
        if not args.resume:
            raise ValueError("Remeasurement already exists. Use --resume.")
        results = _load_results(path, plan, kernels, panel, require_complete=False, build=build)
    else:
        write_json(path, {**plan, "kernels": []})
    expected = build
    if results and not args.mock:
        expected = runtime_pin_from(next(iter(results.values())), "remeasurement")
    # Digest order is independent of arm, search rank and service slot.
    for key in sorted(kernels, key=lambda k: (k[1], k[0])):
        if key in results:
            continue
        task_id, digest = key
        if args.mock:
            # Mirror the CPU fixture's synthetic fast and slow kernels.
            speed = 1 / 0.9 if "BLOCK=512" in kernels[key] else 0.5
            result = dict(all_passed=True, geomean_speedup=speed, fast_110=speed > 1.10,
                          is_infra_error=False, device_name="mock")
        else:
            result = kernelbench_eval.remeasure_candidate(
                kernels[key], tasks[task_id], timeout_s=args.remote_timeout_s,
            )
        expected = _validate_result(result, panel, args.mock, task=tasks[task_id], expected_runtime=expected)
        results[key] = dict(result, task_id=task_id, candidate_sha256=digest)
        write_json(path, {**plan, "kernels": list(results.values())})


def _fast_slots(args, panel, blocks, build):
    if args.remeasure_json is None:
        if not args.mock:
            raise ValueError("--analyze requires --remeasure-json for confirmation")
        return None
    kernels, plan = _measurement_plan(args, panel, blocks)
    results = _load_results(args.remeasure_json, plan, kernels, panel, require_complete=True, build=build)
    return {(w["block_id"], w["arm"], w["task_id"]) for w in plan["winners"]
            if results[w["task_id"], w["candidate_sha256"]]["fast_110"]}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial test at probability one half, excluding ties."""
    n = wins + losses
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def bootstrap_ci(differences) -> tuple[float, float]:
    """Percentile interval from paired whole blocks, retaining zero differences."""
    rng = random.Random(BOOTSTRAP_SEED)
    means = [fmean(rng.choices(differences, k=len(differences))) for _ in range(BOOTSTRAP_DRAWS)]
    cuts = quantiles(means, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def _metrics(rows, turns, fast_tasks):
    # Each validated, arm-filtered group of turns represents a separate
    # task appearance, including repeats of the same ID in later blocks.
    first = [
        next((r.turn for r in rows[i:i + turns] if r.edge_qualified and not r.is_infra_error), turns + 1)
        for i in range(0, len(rows), turns)
    ]
    tasks = len(first)
    certified = sum(t <= turns for t in first)
    turn1 = [r for r in rows if r.turn == 1]
    pass1 = first.count(1)
    prior = sum(r.prior_task_advice_shown for r in turn1)
    donor = sum(r.donor_advice_shown for r in turn1)
    infra = sum(r.is_infra_error for r in rows)
    return {
        "tasks": tasks, "trials": len(rows), "certified_tasks": certified,
        "certification_rate": certified / tasks, "pass@1": pass1, "pass@1_rate": pass1 / tasks,
        "capped_time_to_certificate": fmean(first),
        "prior_task_advice_shown_turn1": prior, "prior_task_advice_rate_turn1": prior / tasks,
        "donor_advice_shown_turn1": donor, "donor_advice_rate_turn1": donor / tasks,
        "displayed_pitfall_chars": sum(r.displayed_pitfall_chars for r in rows),
        "prompt_chars": sum(r.prompt_chars for r in rows),
        "max_prompt_chars": max(r.prompt_chars for r in rows),
        "lint_skipped": sum(r.lint_skipped for r in rows),
        "eval_retried": sum(r.eval_retried for r in rows),
        "infra_errors": infra, "infra_rate": infra / len(rows),
        "account_counts": dict(Counter(r.llm_account for r in rows if r.llm_account)),
        "llm_attempts": sum(r.llm_attempts for r in rows),
        "llm_tokens": sum(r.llm_tokens for r in rows),
        "llm_input_tokens": sum(r.llm_input_tokens for r in rows),
        "llm_cached_input_tokens": sum(r.llm_cached_input_tokens for r in rows),
        "gen_s": math.fsum(r.gen_s for r in rows), "eval_s": math.fsum(r.eval_s for r in rows),
        "fast_110_tasks": fast_tasks, "fast_110_rate": None if fast_tasks is None else fast_tasks / tasks,
    }


def fixed_sequence(block_metrics):
    """Make one decision on all blocks. Never compute a downstream p-value after a stop."""
    n = len(block_metrics)
    tasks = HALF * n
    trials = sum(block[C]["trials"] for block in block_metrics)
    exposed = sum(block[C]["prior_task_advice_shown_turn1"] for block in block_metrics)
    errors = [sum(block[arm]["infra_errors"] for block in block_metrics) for arm in ARMS]
    imbalance = max(errors) - min(errors)
    fast_counts = (b[arm].get("fast_110_tasks") for b in block_metrics for arm in ARMS)
    remeasured = all(type(count) is int and 0 <= count <= HALF for count in fast_counts)
    # Compare integer counts at the exact inclusive gate boundaries.
    infra = max(errors) * 100 > trials or imbalance * 200 > trials
    result = {
        "exposure": exposed / tasks, "inconclusive_infra": infra, "remeasured": remeasured,
        "max_infra_imbalance": imbalance / trials, "contrasts": {},
    }
    if exposed * 4 < tasks:
        return dict(result, ruling="UNDEREXPOSED")
    if infra or not remeasured:
        return dict(result, ruling="INCONCLUSIVE")

    def contrast(other, test):
        delta = [b[C]["certified_tasks"] - b[other]["certified_tasks"] for b in block_metrics]
        gain = sum(delta)
        fast = sum(b[C]["fast_110_tasks"] - b[other]["fast_110_tasks"] for b in block_metrics)
        stat = {
            "tested": test, "mean_diff": gain / tasks,
            "fast_110_diff": fast / tasks,
            "wins": sum(x > 0 for x in delta), "losses": sum(x < 0 for x in delta),
            "ties": delta.count(0),
        }
        if test:
            p = sign_test(stat["wins"], stat["losses"])
            stat.update(sign_p=p, ci95=bootstrap_ci([x / HALF for x in delta]),
                        passed=gain > 0 and gain * 20 >= tasks and p < 0.05
                        and fast * 50 >= -tasks)
        return stat

    carry = contrast(R, True)
    matched = contrast(D, carry["passed"])
    result["contrasts"] = {"C-R": carry, "C-D": matched}
    if carry["passed"]:
        ruling = "CONFIRMED_TRANSFER" if matched["passed"] else "CARRY_ONLY"
    else:
        ruling = "WITHIN_TASK_SUFFICIENT" if matched["mean_diff"] > 0 else "FROZEN_NEGATIVE"
    return dict(result, ruling=ruling)


def _report(summary):
    lines = [
        "# Experiment B · Transfer to the locked recipient panel", "",
        f"**{summary['ruling']}** across {summary['num_blocks']} blocks with "
        f"{summary['turns']} proposals per task.", "",
        "C carries donor and recipient advice. R resets before each recipient. "
        "D receives the matched stall cue without failure memory.", "",
        "| Arm | Certified | Pass on turn 1 | Mean capped turns | Lint skips | Retries | Unresolved | Fast at 1.10× |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if summary["search_verifier_sha256"] != summary["verifier_sha256"]:
        lines.insert(2, f"Search verifier SHA-256 `{summary['search_verifier_sha256']}` · "
                     f"Remeasurement verifier SHA-256 `{summary['verifier_sha256']}`\n")
    if summary["mock"]:
        lines.insert(2, "**CPU simulation with synthetic outcomes.**\n")
    for label, arm in zip("CRD", ARMS):
        m = summary["arms"][arm]
        fast = "—" if m["fast_110_rate"] is None else f"{m['fast_110_tasks']} ({m['fast_110_rate']:.2%})"
        lines.append(f"| {label} | {m['certified_tasks']}/{m['tasks']} ({m['certification_rate']:.2%}) "
                     f"| {m['pass@1']} ({m['pass@1_rate']:.2%}) | {m['capped_time_to_certificate']:.2f} "
                     f"| {m['lint_skipped']} | {m['eval_retried']} | {m['infra_errors']}/{m['trials']} "
                     f"({m['infra_rate']:.2%}) | {fast} |")
    carry = summary["arms"][C]
    lines.extend([
        "", f"On C’s first turns, {summary['exposure']:.2%} displayed advice from earlier tasks "
        f"and {carry['donor_advice_rate_turn1']:.2%} displayed donor advice. "
        f"The largest difference in unresolved error rates was {summary['max_infra_imbalance']:.2%}.",
        "", "Terminal infrastructure failures count as failed attempts. "
        f"Tasks without a certificate contribute {summary['turns'] + 1} turns.", "",
        "## Fixed sequence", "",
    ])
    if not summary["remeasured"]:
        lines.extend(["Independent speed measurements were unavailable. Transfer cannot be confirmed.", ""])
    elif not summary["contrasts"]:
        lines.append("The exposure or infrastructure gate stopped inference.")
    for name, stat in summary["contrasts"].items():
        lines.append(f"**{name}** averaged {stat['mean_diff']:+.2%} with {stat['wins']} wins, "
                     f"{stat['losses']} losses and {stat['ties']} ties.")
        if stat["tested"]:
            lo, hi = stat["ci95"]
            outcome = "passed" if stat["passed"] else "failed"
            lines.append(f"The test {outcome} with two-sided sign p = {stat['sign_p']:.6g} "
                         f"and a paired 95% bootstrap interval of [{lo:+.2%}, {hi:+.2%}].")
        else:
            lines.append("This comparison is descriptive because the first test failed.")
        if stat["fast_110_diff"] is not None:
            lines.append(f"The fast success rate difference was {stat['fast_110_diff']:+.2%}.")
        lines.append("")
    lines.extend([
        "", "## Recipient costs", "",
        "| Arm | Input tokens | Cached input | Output tokens | Prompt chars | Pitfall chars | Generation s | Eval s | Realized account counts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for label, arm in zip("CRD", ARMS):
        m = summary["arms"][arm]
        accounts = ", ".join(f"{k} ({v})" for k, v in m["account_counts"].items()) or "—"
        lines.append(f"| {label} | {m['llm_input_tokens']} | {m['llm_cached_input_tokens']} | {m['llm_output_tokens']} "
                     f"| {m['prompt_chars']} | {m['displayed_pitfall_chars']} | {m['gen_s']:.1f} "
                     f"| {m['eval_s']:.1f} | {accounts} |")
    lines.extend(["", "Inference is conditional on this panel. A failed test does not establish equivalence. "
                  "The speed criterion alone cannot establish a speed advantage."])
    return "\n".join(lines) + "\n"


def analyze(args, panel, blocks, outputs, build):
    out = args.out_dir
    summary_path = out / "expB_final_summary.json"
    report_path = out / "expB_final_report.md"
    if summary_path.exists():
        raise ValueError("Final analysis already exists")
    fast = _fast_slots(args, panel, blocks, build)

    def summarize(ids):
        metrics = {}
        for arm in ARMS:
            rows = [r for b in ids for r in blocks[b] if r.arm == arm]
            hits = None if fast is None else sum(a == arm and b in ids for b, a, _ in fast)
            metrics[arm] = _metrics(rows, args.turns, hits)
            metrics[arm]["llm_output_tokens"] = sum(outputs[b][arm] for b in ids)
        return metrics

    per_block = {b: summarize([b]) for b in blocks}
    summary = {
        **_offline_provenance(args, panel),
        "num_blocks": len(blocks), "turns": args.turns,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "blocks": per_block, "arms": summarize(blocks.keys()),
        **fixed_sequence(list(per_block.values())),
    }
    temporary = report_path.with_suffix(".md.tmp")
    temporary.write_text(_report(summary), encoding="utf-8")
    temporary.replace(report_path)
    write_json(summary_path, summary)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-block", type=int, metavar="ID")
    modes.add_argument("--remeasure-winners", action="store_true")
    modes.add_argument("--analyze", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--mock", action="store_true", help="Use CPU-only synthetic generation and timings")
    backend.add_argument("--backend", choices=["codex_low"])
    for name in ("manifest", "kernelbench-dir", "baselines-json", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--remeasure-json", type=Path)
    parser.add_argument("--search-verifier-sha256", type=str, default=None,
                        help="Expected verifier SHA-256 for completed search blocks during offline replay")
    parser.add_argument("--num-blocks", type=int, default=LOCKED["num_blocks"])
    parser.add_argument("--codex-accounts", type=parse_accounts, default=",".join(ALLOWED_ACCOUNTS))
    parser.add_argument("--account-offset", type=int, default=0)
    parser.add_argument("--remote-host", default="jtl110gpu2")
    parser.add_argument("--remote-eval-ipc")
    parser.add_argument("--remote-timeout-s", type=int, default=600)
    parser.add_argument("--turns", type=int, default=LOCKED["turns"])
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--max-prompt-chars", type=int, default=LOCKED["max_prompt_chars"])
    parser.add_argument("--max-donor-tasks", type=int, choices=range(1, HALF + 1))
    parser.add_argument("--max-recipient-tasks", type=int, choices=range(1, HALF + 1))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.search_verifier_sha256 is not None:
        if args.run_block is not None:
            parser.error("--search-verifier-sha256 cannot be used with --run-block")
        if not re.fullmatch(r"[0-9a-f]{64}", args.search_verifier_sha256):
            parser.error("--search-verifier-sha256 must be 64 lowercase hexadecimal characters")
    if min(args.turns, args.num_blocks, args.max_prompt_chars, args.remote_timeout_s) < 1:
        parser.error("Turns, block count, prompt ceiling and remote timeout must be positive")
    if args.run_block is not None:
        if args.run_block < 0:
            parser.error("Block IDs must be nonnegative")
        if not args.mock and (not args.backend or not (args.remote_eval_ipc or "").strip()):
            parser.error("Select --mock or --backend codex_low with --remote-eval-ipc")
    elif args.max_donor_tasks or args.max_recipient_tasks:
        parser.error("Task limits are only available for --run-block canaries")
    if args.remeasure_json and not args.analyze:
        parser.error("--remeasure-json requires --analyze")
    try:
        panel = load_panel(args.manifest, args.kernelbench_dir, args.baselines_json, mock=args.mock,
                           allow_canary=args.run_block is not None)
        if not args.mock and panel.protocol == CONFIRMATION:
            for name, value in LOCKED.items():
                if getattr(args, name) != value:
                    raise ValueError(f"Confirmation requires --{name.replace('_', '-')} {value}")
            if args.run_block is not None and args.run_block >= args.num_blocks:
                raise ValueError("Confirmation block ID must be in 0 through 23")
            if args.analyze and args.remeasure_json is None:
                raise ValueError("--analyze requires --remeasure-json for confirmation")
        if args.run_block is not None:
            run_block(args, panel)
        else:
            args.remeasure_sha = compute_verifier_revision()
            args.search_sha = args.search_verifier_sha256 or args.remeasure_sha
            blocks, outputs, build = _completed_blocks(args, panel)
            if args.remeasure_winners:
                remeasure_winners(args, panel, blocks, build)
            else:
                analyze(args, panel, blocks, outputs, build)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ArithmeticError) as exc:
        print(f"Experiment B stopped. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
