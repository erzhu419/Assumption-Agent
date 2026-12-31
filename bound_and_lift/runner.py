"""Bound-and-Lift CPU sweeps. Run with python3 -m bound_and_lift.runner --help.

Keep module imports stdlib-only. Spawn re-imports this module before running
the worker initializer, and importing even core.types would initialize NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache, partial
from itertools import product
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile
from typing import Any


DEADLINES = {"1a": 180, "1b": 600, "2": 180, "3": 2400,
             "3_14s": 90, "3_30_1": 120, "3_30_2": 120}
# Continuous dispatch coordinates followed by one setpoint per generator.
_PHASE1_GRID_SIZE = {"3_14s": 2 + 5, "3_30_1": 4 + 6, "3_30_2": 4 + 6}
SCHEMA_VERSION = 7
_PHASE1_SPLITS = ("phase1_dev", "phase1_eval")
INSTANCE_SEED = 0  # Search seeds vary independently of the physical draw.
# Fixed reference scales in native units, shared by every arm and split.
NORMALIZATION = {
    "1a": (0.0, 1200.0), "1b": (-320.0, -100.0),
    "2": (0.0, 350.0), "3": (-20000.0, -1000.0),
    "3_14s": (-20000.0, -1000.0),
    "3_30_1": (-2000.0, -400.0), "3_30_2": (-2000.0, -400.0),
}


def _single_thread() -> None:
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


@lru_cache(maxsize=1)
def _init_highs() -> None:
    """Grid bounds use HiGHS, which has its own process-wide thread pool."""
    from scipy.optimize import OptimizeWarning, linprog

    # SciPy passes solver-specific options through to HiGHS with a warning.
    # Initialize its pool before the first budgeted grid LP in this process.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads.*",
                                OptimizeWarning)
        result = linprog([1.0], bounds=[(0, 1)], method="highs", options={"threads": 1})
    if not result.success:
        raise RuntimeError(f"Cannot initialize single-threaded HiGHS: {result.message}")


def _prepare_arena(arena_id: str, constructor, instance, options: dict):
    """Measure construction and shared cache setup before the engine starts its clock."""
    start = time.process_time()
    arena = constructor(instance, **options)
    constructed = time.process_time()
    if callable(getattr(arena, "prewarm", None)):
        arena.prewarm()
    # Adapters without a hook still need the same immutable data for each arm.
    elif arena_id == "3":
        _init_highs()
    elif arena_id == "1a":
        from .arenas.arena1a_rijke import RijkeArena, _region

        if isinstance(arena, RijkeArena):
            for box in arena.get_boxes():  # Also populates the physical constants.
                _region(box.box_id)
    elif arena_id == "1b":
        from .arenas.arena1b_wing import _mesh

        _mesh(8)
        _mesh(8, exact=True)
    elif arena_id == "2":
        arena.get_boxes()  # Cached support catalogues.
    return arena, {"init_sec": constructed - start, "prewarm_sec": time.process_time() - constructed}


def _split_salt(split: str) -> str:
    return {"eval": "eval_v2", "phase1_dev": "phase1_dev_v1",
            "phase1_eval": "phase1_eval_v1"}.get(split, split)


def _opamp_instances(split: str, n: int, seed: int):
    import numpy as np
    from .arenas.arena2_opamp import generate_instance

    rng = np.random.default_rng([seed, *b"arena2_opamp", *_split_salt(split).encode()])
    return [generate_instance(rng) for _ in range(n)]


def _adapter(arena: str):
    if arena == "1a":
        from .arenas.arena1a_rijke import RijkeArena, generate_instances
        return RijkeArena, generate_instances
    if arena == "1b":
        from .arenas.arena1b_wing import WingArena, generate_instances
        return WingArena, generate_instances
    if arena == "2":
        from .arenas.arena2_opamp import Arena2Adapter
        return Arena2Adapter, _opamp_instances
    if arena == "3":
        from .arenas.arena3_grid import GridArena, generate_instances
        return GridArena, generate_instances
    if arena in _PHASE1_GRID_SIZE:
        from .arenas.arena3_multitopology import Arena3MultiTopology, generate_instances
        return Arena3MultiTopology, partial(generate_instances, arena=arena)
    raise ValueError(f"Unknown arena {arena!r}")


def _options(args) -> dict:
    if args.arena == "1b":
        return {"continuous_union": args.continuous_union}
    if args.arena == "3":
        return {"backend": args.backend, "stock_controls_fixed": args.stock_controls_fixed,
                "zero_existing_charge": args.zero_existing_charge, "cold_start": args.cold_start}
    if args.arena in _PHASE1_GRID_SIZE:
        return {"cold_start": getattr(args, "cold_start", False),
                "coverage_ranking": getattr(args, "coverage_ranking", False)}
    return {}


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique sibling names also allow independent shards to publish progress.
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                             prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with tmp:
            tmp.write(content)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _write_json(path: Path, data: dict) -> None:
    _atomic_write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _read_json(path: Path) -> dict:
    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _durations(samples: list[float]) -> dict:
    import numpy as np

    if not samples:
        return {"mean_sec": 0., "p50_sec": 0., "p95_sec": 0., "max_sec": 0.}
    p50, p95 = np.percentile(samples, [50, 95])
    return {"mean_sec": fmean(samples), "p50_sec": float(p50), "p95_sec": float(p95),
            "max_sec": max(samples)}


def _timing(args) -> int:
    import numpy as np
    from .core import CertStatus, run_arm

    constructor, generate = _adapter(args.arena)
    instance, = generate("dev", 1, args.seed)
    instance_id = getattr(instance, "instance_id", f"opamp-dev-{args.seed}-0")
    options = _options(args)
    arena, setup = _prepare_arena(args.arena, constructor, instance, options)
    start = time.process_time()
    boxes = list(arena.get_boxes())
    setup["init_sec"] += time.process_time() - start
    rng = np.random.default_rng(args.seed)
    plain, proofs, certifications = [], [], []
    failures = unknowns = witnesses = certified = verified_rows = 0
    prove = getattr(arena, "prove_resource_rows", None)
    certify = getattr(arena, "certify_witness", None)
    for i in range(args.n_evals):
        if i % len(boxes) == 0:
            rng.shuffle(boxes)
        box = boxes[i % len(boxes)]
        lifts = [s for s in box.supports if s]
        support = () if i % 2 == 0 else lifts[rng.integers(len(lifts))]
        candidate = arena.sample_candidate(box, support, rng)
        if candidate is None:
            raise ValueError(f"Exhausted support {support} in {box.box_id}")

        start = time.process_time()
        arena.evaluate(candidate, extract_cert=False)
        plain.append(time.process_time() - start)

        start = time.process_time()
        ev = arena.evaluate(candidate, extract_cert=True)
        cert = ev.violation_cert
        rows = list(cert.resource_rows) if cert else []
        if not ev.g_ok and cert is not None and prove is not None:
            rows.extend(prove(candidate, cert))
        proofs.append(time.process_time() - start)

        # Count each physical observation once, with the engine's status rules.
        if ev.status == CertStatus.UNKNOWN:
            unknowns += 1
        elif not ev.feasible:
            failures += 1
        elif ev.status == CertStatus.VERIFIED:
            witnesses += 1
        elif ev.status == CertStatus.NUMERICAL and callable(certify):
            start = time.process_time()
            status, lower, _ = certify(candidate, ev)
            certifications.append(time.process_time() - start)
            # Include on-demand verification in the proof-enabled forecast.
            proofs[-1] += certifications[-1]
            if status == CertStatus.VERIFIED and lower is not None and math.isfinite(lower):
                certified += 1
        verified_rows += sum(row.status == CertStatus.VERIFIED for row in rows)

    deadline = DEADLINES[args.arena]
    probe_sec = min(5.0, deadline / 30)
    # Do not give the rival any instance-local proof cache populated by the probes.
    rival_arena, rival_setup = _prepare_arena(args.arena, constructor, instance, options)
    rival = run_arm(rival_arena, "D_domain_rival", instance_id=instance_id, seed=args.seed,
                    cpu_deadline_sec=probe_sec)
    _write_json(args.out, {
        "arena": args.arena, "model_version": arena.model_version, "units": arena.units,
        "instance_id": instance_id, "seed": args.seed, "options": options,
        "n_evals": args.n_evals, **setup,
        "eval_no_proof": _durations(plain),
        "eval_with_proof": _durations(proofs), "n_failures": failures,
        "n_unknowns": unknowns, "n_verified_witnesses": witnesses + certified,
        "certify_witness_timing": {"n_attempted": len(certifications), "n_verified": certified,
                                   **_durations(certifications)},
        "n_verified_rows": verified_rows, "cpu_deadline_sec": deadline,
        "projected_evals_at_deadline": int(deadline / fmean(proofs)),
        "domain_rival_probe": {"deadline": probe_sec, "feasible": rival.feasible,
                               **rival_setup, "n_evals": rival.ledger.n_evals,
                               "returned_value": rival.returned_value},
    })
    return 0


@dataclass(frozen=True)
class _Task:
    arena: str
    split: str
    instance: Any
    instance_id: str
    instance_index: int
    seed: int
    arm: str
    deadline: float
    options: dict
    design: dict
    path: Path


def _instance_id(instance, split: str, index: int) -> str:
    return getattr(instance, "instance_id", f"opamp-{_split_salt(split)}-{INSTANCE_SEED}-{index}")


def _instances(arena: str, split: str, n: int):
    """Replay the same salted physical stream during generation and validation."""
    _, generate = _adapter(arena)
    if split not in _PHASE1_SPLITS:
        return generate(split, n, INSTANCE_SEED)
    salt = _split_salt(split)
    if arena == "1a":
        # Rijke only accepts its original named streams. Salt the seed instead.
        seed = int.from_bytes(f"{salt}-{INSTANCE_SEED}".encode(), "big")
        return [replace(draw, instance_id=f"rijke-{salt}-{INSTANCE_SEED}-{i}")
                for i, draw in enumerate(generate("dev", n, seed))]
    return generate(salt, n, INSTANCE_SEED)


def _tasks(args):
    instances = _instances(args.arena, args.split, args.n_instances)
    options = _options(args)
    design = {"n_instances": args.n_instances, "seeds": args.seeds, "arms": args.arms}
    combinations = product(enumerate(instances), args.seeds, args.arms)
    for index, ((i, instance), seed, arm) in enumerate(combinations):
        if index % args.num_shards != args.shard_index:
            continue
        key = _instance_id(instance, args.split, i)
        prefix = f"{args.arena}__" if args.split in _PHASE1_SPLITS else ""
        path = args.out_dir / "runs" / f"{prefix}{key}__s{seed}__{arm}.json"
        yield _Task(args.arena, args.split, instance, key, i, seed, arm,
                    args.cpu_deadline, options, design, path)


_SWEEP_FIELDS = ("schema_version", "arena", "model_version", "split", "cpu_deadline_sec", "options")
_CONFIG_FIELDS = (*_SWEEP_FIELDS, "instance_id", "instance_parameters", "seed", "arm")


def _config(task: _Task, model_version: str) -> dict:
    # The sweep can grow or be resharded without changing an individual run.
    return {
        "schema_version": SCHEMA_VERSION, "arena": task.arena, "model_version": model_version,
        "split": task.split, "instance_id": task.instance_id, "seed": task.seed,
        "instance_parameters": vars(task.instance).copy(),
        "arm": task.arm, "cpu_deadline_sec": float(task.deadline), "options": task.options,
    }


def _canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _record_sha256(record: dict) -> str:
    return _canonical_sha256({k: v for k, v in record.items() if k != "record_sha256"})


def _read_record(path: Path) -> dict:
    """Check the original record before applying any historical schema defaults."""
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("record_sha256") != _record_sha256(data):
        raise ValueError("missing or mismatched record_sha256")
    config = {k: data[k] for k in _CONFIG_FIELDS}
    if data.get("config_fingerprint") != _canonical_sha256(config):
        raise ValueError("missing or mismatched config_fingerprint")
    return data


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _count(value) -> bool:
    return type(value) is int and value >= 0


_EXTRA_DIAGNOSTICS = {
    "warm_start_evaluated": lambda v: type(v) is bool,
    "warm_start_feasible": lambda v: type(v) is bool,
    "proofs_skipped_by_gate": _count,
}
_VISIT_FIELDS = ("visited_supports", "pre_ff_support_cpu", "initial_class_order")
_AVOIDABLE_FIELDS = ("avoidable_visits", "avoidable_visits_before_ff", "avoidable_cpu_before_ff")


def _identifier(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strings(value) -> bool:
    return isinstance(value, list) and all(map(_identifier, value))


def _valid_visits(data: dict, boxes: dict, arena, mask=None) -> bool:
    """Check compact logs as unique, box-scoped support keys."""
    from .core.engine import _DELEGATED_ARMS

    strict = data["schema_version"] >= 7
    order = data.get("initial_class_order", [])
    ledger = data["ledger"]
    if strict:
        delegated = data["arm"] in _DELEGATED_ARMS
        mode = "streamed_partial" if delegated else "complete"
        order_available = not delegated
        if (not all(k in data for k in _VISIT_FIELDS)
                or data.get("support_accounting_mode") != mode
                or data.get("initial_class_order_available") is not order_available
                or (order is None) != delegated):
            return False
        if delegated:
            order = []
        uses_classes = (not delegated and data["arm"] != "B2_flat_joint"
                        and callable(getattr(arena, "refine", None)))
        # A warm start can consume the budget before the scheduler runs.
        scheduled = ledger["n_evals"] > int(data.get("warm_start_evaluated", False))
        if (uses_classes and scheduled and not order) or (not uses_classes and order):
            return False
        unavailable = data["pre_ff_support_cpu"] is None
        if (data.get("support_cpu_unavailable", False) is not unavailable
                or (unavailable and not delegated)):
            return False
    if not (_strings(order) and len(set(order)) == len(order)
            and set(order) <= {b.class_id for b in boxes.values()}):
        return False
    catalogues = {}
    keys = {}
    for field, width in (("visited_supports", 2), ("pre_ff_support_cpu", 3)):
        entries = data.get(field, [])
        if strict and field == "pre_ff_support_cpu" and entries is None:
            entries = []
        if not isinstance(entries, list):
            return False
        seen = set()
        for item in entries:
            if not (isinstance(item, list) and len(item) == width
                    and _identifier(item[0]) and item[0] in boxes and _strings(item[1])
                    and (width == 2 or (_number(item[2]) and item[2] >= 0))):
                return False
            box, support = item[0], tuple(item[1])
            if box not in catalogues:
                catalogues[box] = set(boxes[box].supports)
            if support not in catalogues[box] or (box, support) in seen:
                return False
            seen.add((box, support))
        keys[field] = seen
    before, visited = keys["pre_ff_support_cpu"], keys["visited_supports"]
    if "visited_supports" in data and not before <= visited:
        return False
    timings = data.get("pre_ff_support_cpu", [])
    total = math.fsum(item[2] for item in timings or ())
    limit = data["first_feasible_cpu_sec"] if data["feasible"] else data["cpu_deadline_sec"]
    if total > limit and not math.isclose(total, limit, rel_tol=1e-12, abs_tol=1e-9):
        return False
    if strict:
        if uses_classes:
            outside = {(b, s) for b, s in visited if boxes[b].class_id not in order}
            if outside:
                # A deadline inside evaluate() charges the warm visit before
                # the engine can mark it complete or initialize the roster.
                completed = data.get("warm_start_evaluated") is True
                interrupted = (not order and not ledger["n_evals"] and total > 0
                               and ledger["overrun_cpu_sec"] > 0
                               and "warm_start_evaluated" not in data)
                prepare = getattr(arena, "warm_start_candidate", None)
                if not callable(prepare) or not (completed or interrupted):
                    return False
                warm = prepare()
                if (warm is None or outside != {(warm.box_id, warm.support)}
                        or (data["arm"] == "B1_null_only" and not warm.is_null)
                        or data["visited_supports"][0] != [warm.box_id, list(warm.support)]):
                    return False
        if ledger["n_evals"] and not visited:
            return False
        if not delegated and data["feasible"]:
            overhead = math.fsum(ledger[k] for k in (
                "relaxation_sec", "cert_sec", "proof_sec", "opt_overhead_sec"))
            if total + overhead + 1e-5 < limit:
                return False
        if not unavailable and visited and not before:
            return False
        if total > ledger["total_cpu_sec"] + 1e-6 or (
                data["feasible"] and limit > ledger["total_cpu_sec"] + 1e-6):
            return False
        if not unavailable:
            for field in ("returned_candidate", "best_verified_candidate"):
                candidate = data[field]
                if candidate and (candidate["box_id"], tuple(candidate["support"])) not in visited:
                    return False
        for lift, field in ((False, "eval_base_sec"), (True, "eval_lift_sec")):
            charged = math.fsum(dt for _, s, dt in timings or () if bool(s) == lift)
            if charged > ledger[field] + 1e-6:
                return False
            if not delegated and not data["feasible"] and abs(charged - ledger[field]) > 1e-6:
                return False
        if not data["feasible"] and not unavailable and before != visited:
            return False
        if mask is None:
            mask = getattr(arena, "static_cut_mask", None)
        if not callable(mask):
            return "pre_dispatch_avoidable" not in data
        expected = _pre_dispatch_avoidable(mask, boxes.values(), data["visited_supports"], timings)
        metrics = data.get("pre_dispatch_avoidable")
        return metrics == expected and all(type(metrics[k]) is type(v) for k, v in expected.items())
    if "pre_dispatch_avoidable" not in data:
        return True
    if "visited_supports" not in data or "pre_ff_support_cpu" not in data:
        return False
    metrics = data["pre_dispatch_avoidable"]
    return (isinstance(metrics, dict) and metrics.keys() == set(_AVOIDABLE_FIELDS)
            and _count(metrics.get("avoidable_visits"))
            and _count(metrics.get("avoidable_visits_before_ff"))
            and metrics["avoidable_visits_before_ff"] <= metrics["avoidable_visits"] <= len(visited)
            and metrics["avoidable_visits_before_ff"] <= len(before)
            and _number(metrics.get("avoidable_cpu_before_ff"))
            and 0 <= metrics["avoidable_cpu_before_ff"] <= total)


def _candidate_from_record(value: dict):
    from .core import Candidate

    return Candidate(value["box_id"], tuple(value["support"]), tuple(value["x"]), value["z"])


def _valid_candidate(value, score: float | None, arena_id: str, boxes: dict, arena=None) -> bool:
    from .core import CertStatus

    if score is None:
        return value is None
    if not (isinstance(value, dict) and _identifier(value["box_id"])
            and _strings(value["support"]) and isinstance(value["x"], list)
            and all(map(_number, value["x"])) and isinstance(value["z"], dict)
            and all(map(_number, value["z"].values()))):
        return False
    candidate = _candidate_from_record(value)
    box = boxes.get(candidate.box_id)
    support = candidate.support
    if box is None or support not in box.supports:
        return False
    if box.upper_bound_status == CertStatus.VERIFIED and score > box.initial_upper_bound:
        return False
    if arena_id == "1a":
        from .arenas.arena1a_rijke import PARAMS

        size = 2
        keys = {f"{p}_{j}" for j in support for p in PARAMS}
    elif arena_id == "1b":
        from .arenas.arena1b_wing import PARAMETERS

        size = len(box.metadata["lo"])
        keys = {f"{p}_{j}" for j in support for p in PARAMETERS}
    elif arena_id == "2":
        size = box.metadata["n"]
        keys = set(support) | {"R" + k[1:] for k in support if k.startswith("C")}
    else:  # Grid dispatch and voltage setpoints.
        size = _PHASE1_GRID_SIZE.get(arena_id, 7)
        keys = set(support)
    if len(value["x"]) != size or value["z"].keys() != keys:
        return False
    check = getattr(arena, "is_legal_candidate", None)
    if callable(check):
        return check(candidate)
    if arena_id == "1b" and arena is not None:
        from .arenas.arena1b_wing import _devices

        return arena.candidate(candidate.x, _devices(candidate)) == candidate
    return True


def _rescore_winners(data: dict, arena) -> bool:
    """Replay each distinct design once, keeping observations and proof bounds separate."""
    from .core import CertStatus

    returned = _candidate_from_record(data["returned_candidate"])
    lower = data["best_verified_value"]
    verified = _candidate_from_record(data["best_verified_candidate"]) if lower is not None else None
    # Candidate equality compares box, support, coordinates and device settings.
    candidates = (returned,) if verified is None or returned == verified else (returned, verified)
    for candidate in candidates:
        ev = arena.evaluate(candidate, extract_cert=False)
        if not ev.feasible:
            return False
        if candidate == returned and not math.isclose(
                data["returned_value"], ev.objective, rel_tol=1e-12, abs_tol=1e-9):
            return False
        if candidate == verified or data["returned_status"] == CertStatus.VERIFIED:
            if ev.objective + 1e-9 < lower:
                return False
            if ev.status == CertStatus.NUMERICAL:
                certify = getattr(arena, "certify_witness", None)
                if not callable(certify):
                    return False
                status, bound, _ = certify(candidate, ev)
                if (status != CertStatus.VERIFIED or bound is None or not math.isfinite(bound)
                        or bound < lower - 1e-9):
                    return False
    return True


def _complete_ledger(data: dict) -> bool:
    from .core import BudgetLedger

    ledger = data["ledger"]
    if not isinstance(ledger, dict):
        return False
    charges = {f.name: ledger[f.name] for f in fields(BudgetLedger)}
    for key, value in charges.items():
        if key.startswith("n_"):
            if not _count(value):
                return False
        elif not _number(value) or value < 0:
            return False
    total = ledger["total_cpu_sec"]
    successes = ledger["n_evals"] - ledger["n_failures"] - ledger["n_unknowns"]
    return (ledger["cpu_deadline_sec"] == data["cpu_deadline_sec"]
            and _number(total) and total == BudgetLedger(**charges).total_cpu_sec
            and total <= data["cpu_deadline_sec"]
            and ledger["n_evals"] == ledger["n_base_evals"] + ledger["n_lift_evals"]
            and ledger["n_cuts_before_first_feasible"] <= ledger["n_cuts"]
            and successes >= 0 and data["feasible"] == (successes > 0))


def _valid_cut(cut: dict, data: dict) -> bool:
    from .core import CertStatus

    shadow = cut["shadow_only"]
    enclosure = cut["rounding_enclosure"]
    residual = cut["relaxation_residual"]
    witness = cut["incumbent_witness_id"]
    return (type(shadow) is bool
            and cut["status"] == (CertStatus.NUMERICAL if shadow else CertStatus.VERIFIED)
            and cut["model_version"] == data["model_version"] and cut["units"] == data["units"]
            and _identifier(cut["cut_id"]) and _identifier(cut["box_id"])
            and _strings(cut["support"]) and _strings(cut["children"])
            and isinstance(cut["scope_fingerprint"], str) and _strings(cut["proof_refs"])
            and (witness is None or _identifier(witness))
            and all(_number(cut[k]) or cut[k] == "-Infinity"
                    for k in ("upper_bound", "incumbent_value"))
            and (enclosure is None or (isinstance(enclosure, list) and len(enclosure) == 2
                                       and all(map(_number, enclosure))))
            and (residual is None or _number(residual))
            and _number(cut["timestamp_cpu_sec"])
            and 0 <= cut["timestamp_cpu_sec"] <= data["cpu_deadline_sec"]
            and isinstance(cut["proof_method"], str) and isinstance(cut["notes"], str))


def _valid_row(row: dict) -> bool:
    from .core import CertStatus

    return (_identifier(row["row_id"]) and _identifier(row["box_id"])
            and row["status"] == CertStatus.VERIFIED
            and _number(row["a0"]) and _number(row["rhs"])
            and isinstance(row["coeffs"], dict) and all(map(_number, row["coeffs"].values()))
            and _number(row["proof_sec"]) and row["proof_sec"] >= 0
            and isinstance(row["proof_method"], str) and isinstance(row["notes"], str)
            and isinstance(row["scope_fingerprint"], str) and isinstance(row["scope_meta"], dict)
            and isinstance(row["excluded_supports"], list)
            and all(map(_strings, row["excluded_supports"])))


def _support_coverage(data: dict, *, require_counts: bool = False) -> dict:
    """Older runs without support optima receive no credit for support audits."""
    total = data["ledger"]["n_support_cuts"]
    if "support_cuts" in data and total != sum(not c["shadow_only"] for c in data["support_cuts"]):
        raise ValueError("support_cuts disagree with ledger")
    audit = data["oracle_audit"]
    if audit is None:
        audit = {}
    if not isinstance(audit, dict):
        raise ValueError("invalid oracle_audit")
    checked = audit.get("n_support_checked", 0)
    if not (_count(total) and _count(checked) and checked <= total):
        raise ValueError("invalid support audit counts")
    missing = audit.get("n_unaudited_support_cuts", total - checked)
    if not _count(missing) or checked + missing != total:
        raise ValueError("support audit coverage disagrees with ledger")
    coverage = {"oracle_audited_support_cuts": checked, "unaudited_support_cuts": missing}
    # The explicit n_ counters and the fields parallel to box coverage must agree.
    for field, count in coverage.items():
        for name in (field, "n_" + field):
            value = data.get(name)
            if (require_counts or name in data) and (not _count(value) or value != count):
                raise ValueError(f"{name} disagrees with support audit coverage")
    return coverage


def _row_excludes(row: dict, supports: set, arena_id: str) -> bool:
    """Check the row itself, even if another row excludes the same support."""
    coeffs, rhs = row["coeffs"], row["rhs"]
    if not supports:
        return True
    if not coeffs and rhs <= 0:
        return False
    if arena_id == "1a":
        from .arenas.arena1a_rijke import _region

        cap = _region(row["box_id"]).b[1] ** 2
        coeffs = {k: v * cap for k, v in coeffs.items()}
    elif arena_id == "2":
        coeffs = {k: max(0., v) * (50 if k == "If" else 3) for k, v in coeffs.items()}
    # Grid exclusions compare exact MW before rounding the stored RHS down.
    tol = 1e-6 if arena_id == "3" or arena_id in _PHASE1_GRID_SIZE else 1e-9
    return all(math.fsum(coeffs.get(k, 0.) for k in s) < rhs + tol for s in supports)


def _scoped_support_evidence(data: dict, boxes: dict, mask) -> bool:
    """Index verified row exclusions by local proof identity, in both directions."""
    catalogues = {key: set(box.supports) for key, box in boxes.items()}
    coverage = {}
    for row in data["resource_rows"]:
        key = row["box_id"], row["row_id"]
        box = boxes.get(key[0])
        if (box is None or row["scope_fingerprint"] != box.scope_fingerprint
                or key in coverage):
            return False
        excluded = set(map(tuple, row["excluded_supports"]))
        if (not excluded <= catalogues[box.box_id]
                or (excluded and mask and not excluded <= mask(box))
                or not _row_excludes(row, excluded, data["arena"])):
            return False
        coverage[key] = excluded
    for cut in data["support_cuts"]:
        box = boxes.get(cut["box_id"])
        support = tuple(cut["support"])
        if (box is None or cut["scope_fingerprint"] != box.scope_fingerprint
                or support not in catalogues[box.box_id]):
            return False
        if any(support not in coverage.get((box.box_id, ref), ())
               for ref in cut["proof_refs"]):
            return False
        if (mask and not cut["shadow_only"]
                and (cut["proof_refs"] or cut["upper_bound"] == "-Infinity")
                and support not in mask(box)):
            return False
        # A finite bound may use a repair-mass floor from a row without that
        # row excluding the support. It must beat the contemporaneous witness.
        if cut["upper_bound"] != "-Infinity" and not cut["shadow_only"]:
            bounds_arms = (
                "A1_bound_only", "A1_bound_cuts", "M_full", "M_no_res_fb",
                "M_frozen_inc", "D_static", "D_static_routed",
            )
            inputs = cut.get("bound_input_refs", [])
            if (data["arm"] not in bounds_arms
                    or not _strings(inputs) or any((box.box_id, ref) not in coverage for ref in inputs)
                    or cut["incumbent_witness_id"] is None
                    or cut["incumbent_value"] == "-Infinity"
                    or cut["upper_bound"] >= cut["incumbent_value"]):
                return False
            if data["arm"] != "M_frozen_inc":
                verified = data.get("best_verified_value")
                if verified is None or cut["incumbent_value"] > verified + 1e-9:
                    return False
        elif "bound_input_refs" in cut:
            return False
    return True


def _complete_evidence(data: dict, boxes: dict, arena) -> bool:
    ledger, cuts, rows = data["ledger"], data["cuts"], data["resource_rows"]
    support_cuts = data["support_cuts"]
    # Share the independent reconstruction across diagnostics and all proofs.
    masks = {}

    def mask(box):
        if box.box_id not in masks:
            masks[box.box_id] = frozenset(arena.static_cut_mask(box))
        return masks[box.box_id]

    lookup = mask if callable(getattr(arena, "static_cut_mask", None)) else None
    if not _valid_visits(data, boxes, arena, lookup):
        return False
    cut_ids = set()
    for entries in (cuts, support_cuts):
        if not isinstance(entries, list):
            return False
        for cut in entries:
            if not _valid_cut(cut, data) or cut["cut_id"] in cut_ids:
                return False
            cut_ids.add(cut["cut_id"])
    if not isinstance(rows, list) or not all(map(_valid_row, rows)):
        return False
    if data["schema_version"] >= 7:
        for cut in cuts:
            box = boxes.get(cut["box_id"])
            if box is None or (box.scope_fingerprint
                               and cut["scope_fingerprint"] != box.scope_fingerprint):
                return False
        if not _scoped_support_evidence(data, boxes, lookup):
            return False
    support_pairs = {(c["box_id"], tuple(c["support"])) for c in support_cuts}
    if len(support_pairs) != len(support_cuts):
        return False
    if any((row["box_id"], tuple(support)) not in support_pairs
           for row in rows if row.get("status") == "VERIFIED"
           for support in row.get("excluded_supports", ())):
        return False
    box_ids = {c["box_id"] for c in cuts if not c["shadow_only"]}
    support = _support_coverage(data, require_counts=True)
    audited, unaudited = data["oracle_audited_cuts"], data["unaudited_cuts"]
    if not (_count(audited) and _count(unaudited)
            and ledger["n_resource_rows"] == len(rows)
            and ledger["n_shadow_cuts"] == sum(c["shadow_only"] for c in cuts)
            and ledger["n_cuts"] == len(box_ids)
            and ledger["n_cuts"] == len(cuts) - ledger["n_shadow_cuts"] == audited + unaudited
            and _strings(data["pruned_box_ids"])
            and _strings(data["counterfactual_pruned_box_ids"])):
        return False
    audit = data["oracle_audit"]
    if audit is None:
        return audited == ledger["n_false_cut_flags"] == 0
    checked = audited + support["oracle_audited_support_cuts"]
    return (all(_count(audit[k]) for k in ("n_checked", "n_support_checked",
                                          "n_unaudited_support_cuts", "n_invalid_bounds",
                                          "n_false_cuts"))
            and audit["n_checked"] == audited and (unaudited == 0 or audited == 0)
            and _strings(audit["invalid_bounds"]) and _strings(audit["false_cuts"])
            and _strings(audit["invalid_support_bounds"]) and _strings(audit["false_support_cuts"])
            and audit["n_invalid_bounds"] == len(audit["invalid_bounds"]) <= checked
            and audit["n_false_cuts"] == len(audit["false_cuts"]) == ledger["n_false_cut_flags"]
            and audit["n_false_cuts"] <= checked)


def _valid_outcome(data: dict) -> bool:
    """Check the reported score independently of the arena and cut evidence."""
    from .core import CertStatus

    feasible, returned = data["feasible"], data["returned_value"]
    first, verified = data["first_feasible_cpu_sec"], data["best_verified_value"]
    if not (isinstance(feasible, bool) and _number(returned)
            and (verified is None or _number(verified))):
        return False
    if feasible and not (_number(first) and 0 <= first <= data["cpu_deadline_sec"]):
        return False
    # Legacy records without a status can only be checked against the stored scores.
    if (data["schema_version"] < 6 and "returned_status" not in data
            and "best_numerical_value" not in data):
        if feasible:
            return verified is None or returned >= verified
        return (first is None and verified is None
                and ("no_solution_floor" not in data or returned == data["no_solution_floor"]))

    status, numerical = data["returned_status"], data["best_numerical_value"]
    if not feasible:
        return (status == CertStatus.UNKNOWN and first is None and verified is None
                and numerical is None and returned == data["no_solution_floor"])
    if numerical is not None and not _number(numerical):
        return False
    scores = {CertStatus.VERIFIED: verified, CertStatus.NUMERICAL: numerical}
    score = scores.get(status)
    return (score is not None and score == max(v for v in scores.values() if v is not None)
            and math.isclose(returned, score, rel_tol=1e-12, abs_tol=1e-9))


def _complete_result(data: dict, task: _Task, arena) -> bool:
    """Require even nullable fields. A matching config alone cannot certify a complete write."""
    from .core import ARM_NAMES

    design = data["design"]
    if not (_count(data["instance_index"]) and data["instance_index"] == task.instance_index
            and all(check(data[k]) for k, check in _EXTRA_DIAGNOSTICS.items() if k in data)
            and _count(design["n_instances"]) and task.instance_index < design["n_instances"]
            and _strings(design["arms"]) and task.arm in design["arms"]
            and set(design["arms"]) <= set(ARM_NAMES) and isinstance(design["seeds"], list)
            and all(map(_count, design["seeds"])) and task.seed in design["seeds"]
            and data["units"] == arena.units and _number(data["no_solution_floor"])
            and data["no_solution_floor"] == arena.no_solution_floor
            and _valid_outcome(data)
            and all(_number(data[k]) and data[k] >= 0 for k in ("init_sec", "prewarm_sec"))):
        return False
    feasible, witness = data["feasible"], data["best_verified_witness_id"]
    returned = data["returned_value"] if feasible else None
    verified = data["best_verified_value"] is not None
    boxes = {box.box_id: box for box in arena.get_boxes()}
    checker = arena if data["schema_version"] >= 7 else None
    if not (_complete_ledger(data)
            and (data["initial_upper_bound"] is None or _number(data["initial_upper_bound"]))
            and _valid_candidate(data["returned_candidate"], returned, task.arena, boxes, checker)
            and _valid_candidate(data["best_verified_candidate"], data["best_verified_value"],
                                 task.arena, boxes, checker)
            and (_identifier(witness) if verified else witness is None)):
        return False
    if data["schema_version"] >= 7:
        warm_done = data.get("warm_start_evaluated") is True
        if ("warm_start_feasible" in data) != warm_done:
            return False
        if data.get("warm_start_feasible") is True and (
                not feasible or data["ledger"]["n_evals"] < 1):
            return False
    return (_complete_evidence(data, boxes, arena)
            and (checker is None or not feasible or _rescore_winners(data, arena)))


def _valid_result(data: dict, task: _Task, *, version: int = SCHEMA_VERSION) -> bool:
    """Check the stored configuration and all evidence against the same task as resume."""
    constructor, _ = _adapter(task.arena)
    arena = constructor(task.instance, **task.options)
    expected = _config(task, arena.model_version)
    expected["schema_version"] = version
    if _canonical_sha256(expected) != data["config_fingerprint"]:
        raise ValueError("config_fingerprint disagrees with the task, including model_version "
                         "and instance_parameters")
    return _complete_result(data, task, arena)


def _resumable(task: _Task) -> bool:
    try:
        return _valid_result(_read_record(task.path), task)
    except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError, OverflowError):
        return False


def _check_resume_sweep(tasks: list[_Task]) -> None:
    """Check the whole Phase-1 namespace before writing any shard of a sweep."""
    if not tasks or tasks[0].split not in _PHASE1_SPLITS:
        return
    first = tasks[0]
    constructor, _ = _adapter(first.arena)
    model_version = constructor(first.instance, **first.options).model_version
    config = _config(first, model_version)
    expected = _canonical_sha256({k: config[k] for k in _SWEEP_FIELDS})
    by_path = {task.path: task for task in tasks}
    for path in first.path.parent.glob(f"{first.arena}__*.json"):
        try:
            row = _read_record(path)
        except (FileNotFoundError, IsADirectoryError, ValueError, KeyError, TypeError, OverflowError):
            # A truncated or corrupt result can still be retried.
            continue
        if (_canonical_sha256({k: row[k] for k in _SWEEP_FIELDS}) != expected
                or (path in by_path and row["config_fingerprint"] !=
                    _canonical_sha256(_config(by_path[path], model_version)))):
            raise ValueError(f"conflicting sweep fingerprint at {path}")


def _cut_record(cut, *, support_cut: bool = False) -> dict:
    data = asdict(cut)
    if support_cut and math.isfinite(cut.upper_bound) and not cut.shadow_only and cut.proof_refs:
        # Preserve relaxation inputs separately from direct exclusion proofs.
        data["bound_input_refs"], data["proof_refs"] = cut.proof_refs, ()
    # Preserve certified emptiness and the no-incumbent sentinel in strict JSON.
    for key in ("upper_bound", "incumbent_value"):
        if data[key] == -math.inf:
            data[key] = "-Infinity"
    return data


def _audit_cuts(arena, boxes, result) -> dict | None:
    from .core import verify_cuts_against_oracle

    box_oracle = getattr(arena, "oracle_best_for_box", None)
    support_oracle = getattr(arena, "oracle_best_for_support", None)
    if not callable(box_oracle) and not callable(support_oracle):
        return None

    values = {}
    if callable(box_oracle):
        needed = {c.box_id for c in result.cuts if not c.shadow_only}
        values = {b.box_id: box_oracle(b) for b in boxes if b.box_id in needed}
    else:
        # The verifier requires every submitted box optimum. Share the ledger so
        # support-only audits still publish their false-cut flags.
        result = replace(result, cuts=[])
    support_values = None
    if callable(support_oracle):
        by_id = {b.box_id: b for b in boxes}
        support_values = {}
        needed = {(c.box_id, c.support) for c in result.support_cuts if not c.shadow_only}
        for box_id, support in sorted(needed):
            optimum = support_oracle(by_id[box_id], support)
            if optimum is not None:
                support_values[box_id, support] = optimum
    return verify_cuts_against_oracle(result, values, oracle_support_values=support_values)


def _pre_dispatch_avoidable(mask, boxes, visits, before) -> dict:
    """Intersect both visit logs with the same independent mask for each box."""
    needed = {box for box, _ in visits}
    masks = {b.box_id: set(mask(b)) for b in boxes if b.box_id in needed}
    avoidable = {(b, tuple(s)) for b, s in visits if tuple(s) in masks[b]}
    if before is None:
        return {"avoidable_visits": len(avoidable), "avoidable_visits_before_ff": None,
                "avoidable_cpu_before_ff": None}
    cpu = [dt for b, s, dt in before if (b, tuple(s)) in avoidable]
    return {"avoidable_visits": len(avoidable), "avoidable_visits_before_ff": len(cpu),
            "avoidable_cpu_before_ff": math.fsum(cpu)}


def _run_one(task: _Task) -> None:
    from .core import run_arm

    constructor, _ = _adapter(task.arena)
    arena, setup = _prepare_arena(task.arena, constructor, task.instance, task.options)
    result = run_arm(arena, task.arm, instance_id=task.instance_id, seed=task.seed,
                     cpu_deadline_sec=task.deadline)
    # No metadata collection, oracle calls or disk I/O inside the arm budget.
    boxes = arena.get_boxes()
    upper = max((b.initial_upper_bound for b in boxes if math.isfinite(b.initial_upper_bound)),
                default=None)
    audit = _audit_cuts(arena, boxes, result)
    audited = audit["n_checked"] if audit is not None else 0
    config = _config(task, arena.model_version)
    delegated = result.extra["support_accounting_mode"] == "streamed_partial"
    record = {
        **config, "config_fingerprint": _canonical_sha256(config), **setup,
        "units": arena.units, "instance_index": task.instance_index, "design": task.design,
        "initial_upper_bound": upper, "no_solution_floor": arena.no_solution_floor,
        "returned_value": result.returned_value, "returned_status": result.extra["returned_status"],
        "returned_candidate": (asdict(result.returned_candidate)
                               if result.returned_candidate else None),
        "best_verified_value": result.best_verified_value,
        "best_verified_candidate": (asdict(result.best_verified_candidate)
                                    if result.best_verified_candidate else None),
        "best_verified_witness_id": result.best_verified_witness_id,
        "best_numerical_value": result.best_numerical_value, "feasible": result.feasible,
        "first_feasible_cpu_sec": result.first_feasible_cpu_sec,
        **{k: result.extra[k] for k in _EXTRA_DIAGNOSTICS if k in result.extra},
        "visited_supports": result.extra["visited_supports"],
        "pre_ff_support_cpu": result.extra.get("pre_ff_support_cpu"),
        "support_cpu_unavailable": result.extra.get("support_cpu_unavailable", False),
        "support_accounting_mode": result.extra["support_accounting_mode"],
        "initial_class_order": None if delegated else result.extra.get("initial_class_order", []),
        "initial_class_order_available": not delegated,
        "ledger": {**asdict(result.ledger), "total_cpu_sec": result.ledger.total_cpu_sec},
        "pruned_box_ids": result.pruned_box_ids,
        "counterfactual_pruned_box_ids": result.counterfactual_pruned_box_ids,
        "cuts": [_cut_record(c) for c in result.cuts],
        "support_cuts": [_cut_record(c, support_cut=True) for c in result.support_cuts],
        "resource_rows": [asdict(row) for row in result.resource_rows], "oracle_audit": audit,
        "oracle_audited_cuts": audited,
        "unaudited_cuts": sum(not c.shadow_only for c in result.cuts) - audited,
    }
    mask = getattr(arena, "static_cut_mask", None)
    if callable(mask):
        record["pre_dispatch_avoidable"] = _pre_dispatch_avoidable(
            mask, boxes, record["visited_supports"], record["pre_ff_support_cpu"])
    for key, count in _support_coverage(record).items():
        record[key] = record["n_" + key] = count
    record["record_sha256"] = _record_sha256(record)
    _write_json(task.path, record)


def _progress(done: int, total: int) -> None:
    message = json.dumps({"current": done, "total": total, "unit": "run"})
    if path := os.environ.get("SCHEDULEURM_PROGRESS_FILE"):
        _atomic_write(Path(path), message + "\n")
    print("SCHEDULEURM_PROGRESS", message, flush=True)


def _run(args) -> int:
    (args.out_dir / "runs").mkdir(parents=True, exist_ok=True)
    tasks = list(_tasks(args))
    if args.resume:
        _check_resume_sweep(tasks)
    pending = [task for task in tasks if not (args.resume and _resumable(task))]
    total = len(tasks)
    done = total - len(pending)
    failed = 0
    if done or not pending:
        _progress(done, total)
    if not pending:
        return 0

    def complete(task: _Task, exc: BaseException | None = None) -> None:
        nonlocal done, failed
        if exc is not None:
            failed += 1
            error = {"arena": task.arena, "instance_id": task.instance_id, "seed": task.seed,
                     "arm": task.arm, "error": repr(exc),
                     "traceback": "".join(traceback.format_exception(exc))}
            with (args.out_dir / "errors.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(error) + "\n")
            print(f"{task.path.name} failed: {exc}", file=sys.stderr, flush=True)
        done += 1
        _progress(done, total)

    if args.workers == 1:
        for task in pending:
            try:
                _run_one(task)
            except Exception as exc:
                complete(task, exc)
            else:
                complete(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_single_thread) as pool:
            futures = {}
            for task in pending:
                try:
                    futures[pool.submit(_run_one, task)] = task
                except Exception as exc:  # The pool may have broken during submission.
                    complete(task, exc)
            for future in as_completed(futures):
                complete(futures[future], future.exception())
    return int(failed > 0)


_CPU_FIELDS = ("relaxation_sec", "eval_base_sec", "eval_lift_sec", "cert_sec",
               "proof_sec", "opt_overhead_sec", "total_cpu_sec", "overrun_cpu_sec")
_COVERAGE_FIELDS = ("oracle_audited_cuts", "unaudited_cuts",
                    "oracle_audited_support_cuts", "unaudited_support_cuts")
_COUNTS = {
    "mean_cuts": "n_cuts",
    "mean_cuts_before_first_feas": "n_cuts_before_first_feasible",
    "mean_shadow_cuts": "n_shadow_cuts",
    "mean_support_cuts": "n_support_cuts",
    "mean_res_rows": "n_resource_rows",
    "mean_failures": "n_failures",
    "mean_unknowns": "n_unknowns",
}


def _read_runs(directory: Path, arena: str):
    """Group by physical instance and arm, retaining the seed for pairing."""
    from .core import ARM_NAMES

    groups = defaultdict(dict)
    ids, parameters, seeds, arms = {}, {}, set(), set()
    instances = []
    expected_n = 0
    metadata = None
    for path in sorted((directory / "runs").glob("*.json")):
        # Paired Phase-1 regimes can share a directory and RNG identities.
        namespace, _, _ = path.name.partition("__")
        if namespace in DEADLINES and namespace != arena and path.name.count("__") >= 3:
            continue
        try:
            row = _read_record(path)
            version = row["schema_version"]
            if type(version) is not int or version not in (4, 5, 6, SCHEMA_VERSION):
                raise ValueError(f"unsupported schema_version {version!r}")
            if metadata is not None and version != metadata["schema_version"]:
                raise ValueError(f"mixed schema_version {metadata['schema_version']} and {version}")
            key, i, arm, seed = (row[k] for k in ("instance_id", "instance_index", "arm", "seed"))
            if row["arena"] != arena or arm not in ARM_NAMES:
                raise ValueError("unexpected arena or arm")
            if not (_identifier(key) and _count(i) and _count(seed)):
                raise ValueError("invalid instance_id, instance_index or seed")
            deadline = row["cpu_deadline_sec"]
            if not (_number(deadline) and deadline >= 0
                    and _number(row["ledger"]["cpu_deadline_sec"])
                    and deadline == row["ledger"]["cpu_deadline_sec"]):
                raise ValueError("cpu_deadline_sec disagrees with ledger or is invalid")
            settings = {k: row[k] for k in (*_SWEEP_FIELDS, "units")}
            if "no_solution_floor" in row:
                settings["no_solution_floor"] = row["no_solution_floor"]
            if metadata is None:
                metadata = settings
                sweep_fingerprint = _canonical_sha256(settings)
            elif sweep_fingerprint != _canonical_sha256(settings):
                raise ValueError("mixed model_version, split, options, units, no_solution_floor "
                                 "or cpu_deadline_sec")
            params = row["instance_parameters"]
            if not isinstance(params, dict) or params.get("instance_id", key) != key:
                raise ValueError(f"invalid instance_parameters for {key}")
            physics = _canonical_sha256(params)
            if parameters.setdefault(key, physics) != physics:
                raise ValueError(f"conflicting instance_parameters for {key}")
            if ids.setdefault(i, key) != key or seed in groups[key, arm]:
                raise ValueError("conflicting instance index or duplicate instance/arm/seed")
            design = row.get("design", {})
            if version >= 6:
                # Replay the physical draw once per sweep, allowing later runs to extend it.
                split, n = row["split"], design["n_instances"]
                if not (_identifier(split) and _count(n) and i < n):
                    raise ValueError("invalid split or instance index for design")
                if i >= len(instances):
                    instances = _instances(arena, split, n)
                instance = instances[i]
                task = _Task(arena, split, instance, _instance_id(instance, split, i), i,
                             seed, arm, deadline, row["options"], design, path)
                if not _valid_result(row, task, version=version):
                    raise ValueError("incomplete or inconsistent run result")
            elif not _valid_outcome(row):
                raise ValueError("inconsistent returned_value or feasibility")
            # Include the planned axes so even a completely absent arm is visible.
            expected_n = max(expected_n, design.get("n_instances", 0), i + 1)
            arms.update(design.get("arms", []))
            seeds.update(design.get("seeds", []))
            arms.add(arm)
            seeds.add(seed)
            # The cut evidence can be much larger than the scalar metrics.
            run = {k: row[k] for k in (
                "returned_value", "feasible", "best_verified_value", "first_feasible_cpu_sec",
                "ledger", "oracle_audit",
            )}
            if version >= 6:
                # _complete_evidence already reconciled these totals with the cut logs.
                run.update({k: row[k] for k in _COVERAGE_FIELDS})
            else:
                if version == 4:
                    run["ledger"].setdefault("n_support_cuts", 0)
                run.update(_support_coverage(row))
                # Earlier records only stored audit coverage inside the oracle report.
                audited = row.get("oracle_audited_cuts", (row["oracle_audit"] or {}).get("n_checked", 0))
                run["oracle_audited_cuts"] = audited
                run["unaudited_cuts"] = row.get("unaudited_cuts", row["ledger"]["n_cuts"] - audited)
            run.update({k: row[k] for k in _EXTRA_DIAGNOSTICS if k in row})
            # Keep only the two sets needed for the matched observed overlap.
            if version >= 7:
                run["support_accounting_mode"] = row["support_accounting_mode"]
                if arm == "A2_cert_routing":
                    run["visited"] = {(b, tuple(s)) for b, s in row["visited_supports"]}
                if arm == "A2_routing_cuts":
                    run["excluded"] = {(c["box_id"], tuple(c["support"]))
                                       for c in row["support_cuts"] if not c["shadow_only"]}
                if "pre_dispatch_avoidable" in row:
                    metrics = row["pre_dispatch_avoidable"]
                    visited = len(row["visited_supports"])
                    before = len(row["pre_ff_support_cpu"] or ())
                    run["pre_dispatch_avoidable"] = {
                        **metrics,
                        "avoidable_visit_fraction": (
                            metrics["avoidable_visits"] / visited if visited else None),
                        "avoidable_visit_fraction_before_ff": (
                            metrics["avoidable_visits_before_ff"] / before if before else None),
                    }
            run["prewarm_sec"] = row.get("prewarm_sec")
            groups[key, arm][seed] = run
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid run {path}: {exc}") from exc

    if metadata is None:
        raise ValueError(f"No run JSON files in {directory / 'runs'}")
    if len(set(ids.values())) != len(ids):
        raise ValueError("An instance ID occurs at more than one index")
    missing = [
        {"instance_index": i, "instance_id": ids.get(i), "seed": seed, "arm": arm}
        for i, seed, arm in product(range(expected_n), sorted(seeds), sorted(arms))
        if seed not in groups.get((ids.get(i), arm), {})
    ]
    metadata["matrix"] = {
        "complete": not missing, "missing": missing, "n_instances": expected_n,
        "seeds": sorted(seeds), "arms": sorted(arms),
        "n_expected": expected_n * len(arms) * len(seeds),
        "n_runs": sum(map(len, groups.values())),
    }
    floor, ceiling = NORMALIZATION[arena]
    metadata["normalization"] = {"floor": floor, "ceiling": ceiling, "infeasible": -1.0}
    return metadata, groups


def _arm_summary(instances: list[dict], normalization: dict) -> dict:
    """Take means twice so an instance with extra seeds has no extra weight."""
    floor, ceiling = normalization["floor"], normalization["ceiling"]

    def utility(run):
        if not run["feasible"]:
            return normalization["infeasible"]
        return max(0.0, min(1.0, (run["returned_value"] - floor) / (ceiling - floor)))

    def instance_means(metric):
        for runs in instances:
            values = [v for r in runs.values() if (v := metric(r)) is not None]
            if values:
                yield fmean(values)

    def mean(metric):
        values = list(instance_means(metric))
        return fmean(values) if values else None

    returned = list(instance_means(lambda r: r["returned_value"]))
    metrics = {
        "n_instances": len(instances), "n_runs": sum(map(len, instances)),
        "mean_returned": fmean(returned), "std_returned": pstdev(returned),
        "mean_norm_u": mean(utility), "feas_rate": mean(lambda r: r["feasible"]),
        "verified_rate": mean(lambda r: r["best_verified_value"] is not None),
        "mean_first_feas_cpu": mean(lambda r: r["first_feasible_cpu_sec"]),
        "prewarm_sec": mean(lambda r: r["prewarm_sec"]),
        "false_cut_flags": sum(r["ledger"]["n_false_cut_flags"]
                               for runs in instances for r in runs.values()),
        "n_oracle_audits": sum(r["oracle_audit"] is not None
                               for runs in instances for r in runs.values()),
    }
    for key in _COVERAGE_FIELDS:
        metrics[key] = sum(r[key] for runs in instances for r in runs.values())
    modes = Counter(r["support_accounting_mode"] for runs in instances for r in runs.values()
                    if "support_accounting_mode" in r)
    if modes:
        metrics["support_accounting_counts"] = dict(modes)
    # Count warm starts and proof skips only where the engine reported them.
    for key in _EXTRA_DIAGNOSTICS:
        values = [r[key] for runs in instances for r in runs.values() if key in r]
        if values:
            metrics[key] = sum(values)
    for key, field in _COUNTS.items():
        metrics[key] = mean(lambda r: r["ledger"][field])
    for field in _CPU_FIELDS:
        metrics[field] = mean(lambda r: r["ledger"][field])
    return metrics


def _paired(groups, arms, *, metric="returned_value"):
    """Use the same seeds within each instance for every arm in a contrast family."""
    values = {a: [] for a in arms}
    failures = {a: [] for a in arms}
    counts = {"n_instances": 0, "n_matched_seeds": 0}
    for key in sorted({key for key, _ in groups}):
        cells = {a: groups.get((key, a), {}) for a in arms}
        common = set.intersection(*(set(runs) for runs in cells.values()))
        if not common:
            continue
        counts["n_instances"] += 1
        counts["n_matched_seeds"] += len(common)
        for arm, runs in cells.items():
            values[arm].append(fmean(runs[s][metric] for s in common))
            failures[arm].append(fmean(runs[s]["ledger"]["n_failures"] for s in common))
    return values, failures, counts


def _rank_overlap_diagnostics(groups) -> dict:
    """Average visit fractions within each instance before averaging instances."""
    overlaps = []
    n_pairs = n_eligible = 0
    avoidable = defaultdict(list)
    for (key, arm), runs in groups.items():
        if arm == "A2_cert_routing":
            cuts = groups.get((key, "A2_routing_cuts"), {})
            ratios = []
            for seed, run in runs.items():
                if "visited" in run and "excluded" in cuts.get(seed, {}):
                    visits = run["visited"]
                    n_pairs += 1
                    if visits:
                        ratios.append(len(visits & cuts[seed]["excluded"]) / len(visits))
            if ratios:
                overlaps.append(fmean(ratios))
                n_eligible += len(ratios)
        samples = []
        for run in runs.values():
            if "pre_dispatch_avoidable" in run:
                sample = run["pre_dispatch_avoidable"].copy()
                if run["support_accounting_mode"] != "complete":
                    sample["avoidable_cpu_before_ff"] = None
                samples.append(sample)
        if samples:
            avoidable[arm].append(samples)
    summaries = {}
    for arm, instances in avoidable.items():
        n_runs = sum(map(len, instances))
        summary = {"n_instances": len(instances), "n_runs": n_runs, "eligibility": {}}
        for field in (*_AVOIDABLE_FIELDS, "avoidable_visit_fraction",
                      "avoidable_visit_fraction_before_ff"):
            means = []
            eligible = 0
            for runs in instances:
                values = [r[field] for r in runs if r[field] is not None]
                if values:
                    means.append(fmean(values))
                    eligible += len(values)
            summary[field] = fmean(means) if means else None
            summary["eligibility"][field] = {"n_eligible": eligible, "n_missing": n_runs - eligible}
        summaries[arm] = summary
    return {"n_instances": len(overlaps), "n_matched_seeds": n_pairs,
            "n_eligible": n_eligible, "n_missing": n_pairs - n_eligible,
            "rho_trap": fmean(overlaps) if overlaps else None, "pre_dispatch_avoidable": summaries}


def _inference(stats: dict) -> dict:
    # Keep the numerical fields nullable for consumers and retain the exact sign tests.
    if not stats["inferential_valid"]:
        return {**stats, "ci": None, "p_max_t": None, "inference_note": "n/a (degenerate/n<2)"}
    return stats


def _summarize(args) -> int:
    from .core import ARM_NAMES
    from .core.stats import (
        empirical_crossover_threshold, factorial_2x2x2, factorial_interaction, paired_max_t_bootstrap,
    )
    from .core.types import PHASE1_ARM_NAMES

    report, groups = _read_runs(args.in_dir, args.arena)
    by_arm = defaultdict(list)
    for (_, arm), runs in groups.items():
        by_arm[arm].append(runs)
    report["arms"] = {
        arm: _arm_summary(by_arm[arm], report["normalization"])
        for arm in ARM_NAMES if arm in by_arm
    }

    full, rival = "M_full", "P_feasible_first"
    params = {"n_boot": 10_000, "seed": 0}
    report["contrasts"] = {}
    report["bootstrap"] = None
    contrasts = [(full, a) for a in report["arms"] if a != full] if full in by_arm else []
    for a, b in (("A2_cert_routing", "D_static_routed"), ("D_static_routed", "D_static")):
        if a in by_arm and b in by_arm:
            contrasts.append((a, b))
    if contrasts:
        scores, _, counts = _paired(groups, dict.fromkeys(a for pair in contrasts for a in pair))
        report["bootstrap"] = {**params, **counts, "critical_value": None}
        if counts["n_instances"]:
            result = paired_max_t_bootstrap(scores, contrasts, **params)
            report["bootstrap"]["critical_value"] = result["critical_value"]
            report["contrasts"] = {f"{a} vs {b}": _inference(stats)
                                   for (a, b), stats in result["contrasts"].items()}

    cube = PHASE1_ARM_NAMES[:8]
    report["factorial_2x2x2_value"] = report["factorial_2x2x2_feas"] = None
    if set(cube) <= by_arm.keys():
        values, _, counts = _paired(groups, cube)
        if counts["n_instances"]:
            # A partial flat baseline must not shrink the matched factorial sample.
            if "B2_flat_joint" in by_arm:
                extended, _, matched = _paired(groups, (*cube, "B2_flat_joint"))
                if matched == counts:
                    values = extended
            feasibility, _, _ = _paired(groups, values, metric="feasible")
            for name, data in (("value", values), ("feas", feasibility)):
                result = factorial_2x2x2(data, **params)
                report[f"factorial_2x2x2_{name}"] = {**params, **counts, **result}
    report["rank_overlap_diagnostics"] = _rank_overlap_diagnostics(groups)

    for name, treatment in (("I", full), ("I_route", "M_no_res_fb")):
        arms = (treatment, "A1_bound_only", "A2_cert_routing", "B2_flat_joint")
        scores, _, counts = _paired(groups, arms)
        report[name] = None
        if counts["n_instances"]:
            stats = factorial_interaction(*scores.values(), **params)
            report[name] = {**counts, **_inference(stats)}

    values, failures, counts = _paired(groups, (full, rival))
    report["crossover"] = counts
    report["c_fail_dagger"] = None
    if counts["n_instances"]:
        report["c_fail_dagger"] = empirical_crossover_threshold(
            values[full], failures[full], values[rival], failures[rival])
    _write_json(args.out_json, report)
    _atomic_write(args.out_md, _markdown(report))
    return 0


_PAIR_ARMS = ("A0_scheduler_only", "A0_cuts_only", "A2_cert_routing", "A2_routing_cuts")
_PAIR_METRICS = {"returned_value": "returned_value", "feas_rate": "feasible"}
_PAIR_EFFECTS = ("delta_I_RC", "delta_A2_routing_cuts_minus_A2", "delta_A2_minus_A0")


def _paired_regime_differences(groups_a, groups_b) -> dict:
    """Match all eight cells before averaging over the common seeds of an instance."""
    paired = {}
    for key in sorted({key for key, _ in groups_a} & {key for key, _ in groups_b}):
        cells = [[groups.get((key, arm), {}) for arm in _PAIR_ARMS]
                 for groups in (groups_a, groups_b)]
        seeds = sorted(set.intersection(*(set(runs) for regime in cells for runs in regime)))
        if not seeds:
            continue
        paired[key] = {"seeds": seeds}
        for metric, field in _PAIR_METRICS.items():
            # Compute B minus A for each arm first. These linear contrasts
            # commute with seed averaging and preserve the paired covariance.
            a0, a0c, a2, a2c = (
                fmean(b[s][field] - a[s][field] for s in seeds)
                for a, b in zip(*cells)
            )
            paired[key][metric] = dict(zip(_PAIR_EFFECTS, (
                (a2c - a2) - (a0c - a0), a2c - a2, a2 - a0,
            )))
    if not paired:
        raise ValueError("no shared instance_id and seed with all four routing and cut arms")
    return paired


def _summarize_pair(args) -> int:
    import numpy as np
    from .core.stats import _max_t

    meta_a, groups_a = _read_runs(args.in_dir_a, args.arena_a)
    meta_b, groups_b = _read_runs(args.in_dir_b, args.arena_b)
    # Legacy sweeps can omit the floor, but it must agree when reported.
    for field in ("options", "split", "cpu_deadline_sec", "units", "no_solution_floor"):
        if meta_a.get(field) != meta_b.get(field):
            raise ValueError(f"paired sweeps disagree on {field}")
    arms = {arm for _, arm in groups_a}
    if (meta_a["matrix"]["arms"] != meta_b["matrix"]["arms"]
            or arms != {arm for _, arm in groups_b} or not arms.issuperset(_PAIR_ARMS)):
        raise ValueError("paired sweeps require matched arms including the four routing and cut arms")
    paired = _paired_regime_differences(groups_a, groups_b)
    columns = list(product(_PAIR_METRICS, _PAIR_EFFECTS))
    differences = np.array([[row[m][k] for m, k in columns] for row in paired.values()])
    params = {"n_boot": 10_000, "alpha": .05, "seed": 0}
    critical, results = _max_t(differences, **params)
    contrasts = {metric: {} for metric in _PAIR_METRICS}
    for (metric, name), row in zip(columns, results):
        contrasts[metric][name] = {
            **_inference(row), "p_one_sided_pos": row["p_max_t_one_sided_pos"],
            "p_two_sided": row["p_max_t_two_sided"],
        }
    report = {
        "arena_a": args.arena_a, "arena_b": args.arena_b, "split": meta_a["split"],
        "cpu_deadline_sec": meta_a["cpu_deadline_sec"], "units": meta_a["units"],
        "options": meta_a["options"],
        "arms": sorted(arms), "n_instances": len(paired),
        "n_matched_seeds": sum(len(row["seeds"]) for row in paired.values()),
        "bootstrap": {**params, "critical_value": critical, "family_size": len(columns)},
        "per_instance": paired, "contrasts": contrasts,
    }
    _write_json(args.out_json, report)
    _atomic_write(args.out_md, _pair_markdown(report))
    return 0


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.6g}"


def _interval(stats: dict) -> str:
    if not stats["inferential_valid"]:
        return stats.get("inference_note", "n/a (degenerate/n<2)")
    lo, hi = stats["ci"]
    return f"[{lo:.6g}, {hi:.6g}]"


_P_HEADERS = r"p (2-sided max-\|t\|) | p (+1-sided max-t)"


def _p_values(row: dict) -> str:
    return f"{_fmt(row['p_max_t_two_sided'])} | {_fmt(row['p_max_t_one_sided_pos'])}"


def _pair_markdown(report: dict) -> str:
    lines = [
        f"# Paired regime differences · {report['arena_b']} − {report['arena_a']}", "",
        f"{report['split']} split, {report['cpu_deadline_sec']} CPU seconds per run. "
        f"The {report['n_instances']} instances have equal weight after averaging over "
        f"{report['n_matched_seeds']} matched instance-seed pairs.", "",
        f"Both regimes used options `{json.dumps(report['options'], sort_keys=True)}`.", "",
        "Δ measures the change from arena A to arena B. The interaction I_RC equals "
        "(A2_routing_cuts − A2) − (A0_cuts_only − A0). "
        f"All six effects share {report['bootstrap']['n_boot']:,} max-t bootstrap draws "
        "of whole instances. Exact sign tests omit ties and are unadjusted.", "",
        f"| Outcome | Contrast | Difference | SE | 95% CI | {_P_HEADERS} | "
        "Sign p (2-sided) | Sign p (+1-sided) |",
        "|:---|:---|---:|---:|:---|---:|---:|---:|---:|",
    ]
    for metric, effects in report["contrasts"].items():
        title = f"Returned value ({report['units']})" if metric == "returned_value" else "Feasibility"
        for name, row in effects.items():
            lines.append(f"| {title} | `{name}` | {_fmt(row['mean_diff'])} | {_fmt(row['se'])} | "
                         f"{_interval(row)} | {_p_values(row)} | {_fmt(row['p_sign_two_sided'])} | "
                         f"{_fmt(row['p_sign_one_sided'])} |")
    return "\n".join(lines) + "\n"


def _phase1_markdown(report: dict) -> list[str]:
    lines = []
    for metric, title in (("value", f"returned value ({report['units']})"), ("feas", "feasibility")):
        result = report.get(f"factorial_2x2x2_{metric}")
        if result is None:
            continue
        lines.extend([
            "", f"## 2×2×2 factorial effects on {title}", "",
            f"Paired over {result['n_instances']} instances and {result['n_matched_seeds']} "
            f"instance-seed pairs. The {result['n_boot']:,} max-t resamples cover all effects "
            "in this table. `B_given_R1C0` measures the bundled bound-policy effect of "
            "initial class sorting and the post-feasibility bonus.", "",
            f"| Effect | Contrast | Difference | SE | 95% CI | {_P_HEADERS} | Two-sided sign p |",
            "|:---|:---|---:|---:|:---|---:|---:|---:|",
        ])
        for group, label in (("conditional_effects", "Conditional"), ("main_effects", "Main"),
                             ("interactions", "Interaction")):
            for name, row in result[group].items():
                lines.append(f"| {label} | `{name}` | {_fmt(row['mean_diff'])} | {_fmt(row['se'])} | "
                             f"{_interval(row)} | {_p_values(row)} | {_fmt(row['p_sign_two_sided'])} |")
    rank = report.get("rank_overlap_diagnostics")
    if rank and (rank["n_matched_seeds"] or rank["pre_dispatch_avoidable"]):
        lines.extend(["", "## Rank overlap diagnostics", ""])
        if rank["n_matched_seeds"]:
            lines.append(f"Observed `rho_trap` = {_fmt(rank['rho_trap'])} across "
                         f"{rank['n_eligible']} eligible pairs out of {rank['n_matched_seeds']} "
                         f"matched instance-seed pairs ({rank['n_missing']} missing). "
                         "This is the mean fraction of unique `A2_cert_routing` visits excluded by "
                         "`A2_routing_cuts` in the same box.")
        if rank["pre_dispatch_avoidable"]:
            lines.extend([
                "", "Independent pre-dispatch masks give the following means across instances. "
                "Visits count unique box and support pairs. The first-feasible window ends at "
                "the deadline for unsuccessful runs. Parentheses show eligible / missing runs. "
                "Empty visit sets have undefined fractions. CPU means exclude streamed delegates "
                "with partial support accounting.", "",
                "| Arm | Runs | Avoidable visits | Fraction | Before feasible | Fraction before "
                "feasible | Avoidable CPU before feasible (s) |",
                "|:---|---:|---:|---:|---:|---:|---:|",
            ])
            for arm, row in rank["pre_dispatch_avoidable"].items():
                def estimate(field):
                    counts = row["eligibility"][field]
                    return f"{_fmt(row[field])} ({counts['n_eligible']} / {counts['n_missing']})"

                lines.append(f"| `{arm}` | {row['n_runs']} | {_fmt(row['avoidable_visits'])} | "
                             f"{estimate('avoidable_visit_fraction')} | "
                             f"{_fmt(row['avoidable_visits_before_ff'])} | "
                             f"{estimate('avoidable_visit_fraction_before_ff')} | "
                             f"{estimate('avoidable_cpu_before_ff')} |")
    return lines


def _markdown(report: dict) -> str:
    matrix, norm, units = report["matrix"], report["normalization"], report["units"]
    state = "Complete" if matrix["complete"] else "**Incomplete**"
    lines = [
        f"# Arena {report['arena']} · {report['model_version']}", "",
        f"{report['split']} split, {report['cpu_deadline_sec']:g} CPU seconds per run. "
        f"Native objective units are {units}.", "",
        f"{state} matrix with {matrix['n_runs']} of {matrix['n_expected']} runs.",
    ]
    if matrix["missing"]:
        lines.extend(["", "Missing runs by instance index, seed and arm", ""])
        for gap in matrix["missing"]:
            lines.append(f"- {gap['instance_index']}, {gap['seed']}, `{gap['arm']}`")

    def arm_table(title, headings, fields):
        lines.extend(["", f"## {title}", "", f"| Arm | {headings} |",
                      "|:---|" + "---:|" * len(fields)])
        for arm, row in report["arms"].items():
            cells = " | ".join(_fmt(row[k]) for k in fields)
            lines.append(f"| `{arm}` | {cells} |")

    arm_table("Arm summary",
              f"Instances | Runs | Mean ({units}) | SD | Mean norm. U | Feasible | Verified "
              "| First feasible (s)",
              ("n_instances", "n_runs", "mean_returned", "std_returned", "mean_norm_u",
               "feas_rate", "verified_rate", "mean_first_feas_cpu"))
    lines.extend([
        "", "Each instance has equal weight after averaging its observed seeds. "
        "SD is the population standard deviation of instance means. "
        "Verified rates count runs with a verified witness. "
        "First-feasible times include successes only.",
    ])
    lines.append(f"Feasible utility is clipped to 0 at {_fmt(norm['floor'])} and 1 at "
                 f"{_fmt(norm['ceiling'])} {units}. Infeasible runs score −1.")
    if not any(row["feas_rate"] for row in report["arms"].values()):
        lines.append("No run found a feasible design. All runs score −1.")
    arm_table("Search diagnostics",
              "Cuts | Before feasible | Shadow cuts | Support cuts | Resource rows | Failures | Unknowns "
              "| False flags | Audits | Oracle-audited cuts | Unaudited cuts "
              "| Oracle-audited support cuts | Unaudited support cuts",
              (*_COUNTS, "false_cut_flags", "n_oracle_audits", *_COVERAGE_FIELDS))
    lines.extend(["", "The last six columns are totals. Other diagnostic counts are means. "
                  "Oracle coverage excludes shadow cuts."])
    arm_table("Mean CPU time in seconds",
              "Relaxation | Base | Lift | Certificate | Proof | Overhead | Total | Overrun "
              "| Prewarm (outside budget)", (*_CPU_FIELDS, "prewarm_sec"))
    lines.extend(["", f"## Paired contrasts ({units})", "",
                  "All contrasts in this table use the same instance-seed pairs across "
                  "the participating arms."])
    if report["contrasts"]:
        boot = report["bootstrap"]
        lines.extend([
            f"Where available, simultaneous max-t intervals use {boot['n_boot']:,} resamples "
            f"with seed {boot['seed']} (matched instances = {boot['n_instances']}, "
            f"matched instance-seed pairs = {boot['n_matched_seeds']}).", "",
            f"| Contrast | Difference | SE | 95% CI | {_P_HEADERS} |",
            "|:---|---:|---:|:---|---:|---:|",
        ])
        for pair, row in report["contrasts"].items():
            lines.append(f"| `{pair}` | {row['mean_diff']:.6g} | {row['se']:.6g} | "
                         f"{_interval(row)} | {_p_values(row)} |")
    else:
        lines.append("No matched contrast is available.")
    lines.extend(_phase1_markdown(report))
    lines.extend(["", "## Interactions and Proposition C", ""])
    for name in ("I", "I_route"):
        item = report[name]
        if item is None:
            lines.append(f"- `{name}` is unavailable without all four paired arms.")
        else:
            lines.append(f"- `{name}` = {item['interaction']:.6g} {units} "
                         f"(95% CI {_interval(item)}, {item['n_instances']} instances).")
    n = report["crossover"]["n_instances"]
    crossing = report["c_fail_dagger"]
    if crossing is not None:
        lines.append(f"- c_fail† = {crossing:.6g} {units} per failure ({n} instances).")
    elif n:
        lines.append("- c_fail† is undefined because the mean failure counts are equal.")
    else:
        lines.append("- c_fail† requires paired `M_full` and `P_feasible_first` runs.")
    return "\n".join(lines) + "\n"


def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _seeds(value: str) -> list[int]:
    seeds = [int(s) for s in value.split(",")]
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("expected distinct nonnegative seeds")
    return seeds


def _arms(value: str, arena: str | None = None) -> list[str]:
    from .core.types import ARM_NAMES, PHASE1_ARM_NAMES

    # The archived wing adapter predates both static rivals.
    names = PHASE1_ARM_NAMES if value == "phase1" else ARM_NAMES
    available = [a for a in names if arena != "1b" or a not in ("D_static", "D_static_routed")]
    if value in ("all", "phase1"):
        return available
    arms = [a.strip() for a in value.split(",")]
    if len(set(arms)) != len(arms) or not set(arms).issubset(available):
        raise argparse.ArgumentTypeError("choose distinct arms from " + ", ".join(available))
    return arms


def main(argv: list[str] | None = None) -> int:
    _single_thread()  # Also inherited by spawn before it unpickles any arena instance.
    parser = argparse.ArgumentParser(description="Bound-and-Lift CPU sweeps")
    commands = parser.add_subparsers(required=True)
    timing = commands.add_parser("timing", help="measure evaluation and proof CPU on one dev draw")
    run = commands.add_parser("run", help="run an equal-budget sweep or shard")
    summary = commands.add_parser("summarize", help="report seed-averaged outcomes and paired tests")
    for command in (timing, run, summary):
        command.add_argument("--arena", required=True, choices=DEADLINES)
    for command in (timing, run):
        command.add_argument("--continuous-union", action="store_true", help="1b only")
        command.add_argument("--backend", choices=("native", "andes"), default="native",
                             help="3 only (default: native)")
        command.add_argument("--stock-controls-fixed", action="store_true", help="3 only")
        command.add_argument("--zero-existing-charge", action="store_true", help="3 only")
        command.add_argument("--cold-start", action="store_true",
                             help="grid arenas only: disable shared warm start")
        command.add_argument("--coverage-ranking", action="store_true",
                             help="Phase 1 grids only: rank supports by outage coverage")
    timing.set_defaults(action=_timing)
    timing.add_argument("--n-evals", type=_positive, default=30)
    timing.add_argument("--seed", type=int, default=0)
    timing.add_argument("--out", type=Path, required=True)

    run.set_defaults(action=_run)
    run.add_argument("--split", choices=("dev", "eval", "phase1_dev", "phase1_eval"), required=True)
    run.add_argument("--n-instances", type=_positive, required=True)
    run.add_argument("--seeds", type=_seeds, default="0", help="comma-separated search seeds")
    run.add_argument("--arms", default="all",
                     help="all, phase1 or comma-separated arm names (1b excludes both static rivals)")
    run.add_argument("--cpu-deadline", type=float, help="CPU seconds per arm (default by arena)")
    run.add_argument("--workers", type=_positive, default=1)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--resume", action="store_true",
                     help="reuse complete results with an identical run configuration")
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--num-shards", type=_positive, default=1)

    summary.set_defaults(action=_summarize)
    summary.add_argument("--in-dir", type=Path, required=True)
    pair = commands.add_parser("summarize-pair", help="compare paired routing and cut regimes")
    pair.set_defaults(action=_summarize_pair)
    for side in ("a", "b"):
        pair.add_argument(f"--in-dir-{side}", type=Path, required=True)
        pair.add_argument(f"--arena-{side}", required=True, choices=DEADLINES)
    for command in (summary, pair):
        command.add_argument("--out-json", type=Path, required=True)
        command.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == _run:
        try:
            args.arms = _arms(args.arms, args.arena)
        except argparse.ArgumentTypeError as exc:
            run.error(f"argument --arms: {exc}")
        if not 0 <= args.shard_index < args.num_shards:
            parser.error("require 0 <= shard-index < num-shards")
        if args.cpu_deadline is None:
            args.cpu_deadline = (30.0 if args.arena == "2" and args.split in _PHASE1_SPLITS
                                 else float(DEADLINES[args.arena]))
        if not 0 <= args.cpu_deadline < math.inf:
            parser.error("cpu-deadline must be finite and nonnegative")
    if args.action == _timing and args.seed < 0:
        parser.error("seed must be nonnegative")
    try:
        return args.action(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
