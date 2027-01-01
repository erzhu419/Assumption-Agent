"""Matched, exposed-DEV-informed C2c continuations. CPU evidence grants no GPU authority."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_UP
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time
from uuid import uuid4

from .. import _g1_training as training
from . import k352_eval_protocol as k352
from . import route_c_c2_protocol as c2
from . import route_c_c2b_protocol as c2b
from .check_grammar_v2 import CHECK_GRAMMAR_V2_VERSION
from .neural_data import _digest
from .neural_protocol import valid_sha256
from .route_c_p2_protocol import _create_receipt_key, _publish_once, _read_record


ROUTE_C_C2C_PROTOCOL = "xpsr96_route_c_c2c_v1"
ROUTE_C_C2C_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c2c_cpu_certificate.json"
C2C_CELLS = ("H", "G")
C2C_WORLD_SIZES = (2, 4)
C2C_MAX_MEMORY_TOKENS = 352
C2C_MAX_MODEL_WINDOW = 1792
C2C_MAX_NEW_TOKENS = 128
C2C_FAST_MAX_NEW_TOKENS = 26
C2C_NVML_LIMIT_BYTES = 9_500_000_000
C2C_MARGIN_SECONDS = 30.0
CHECK_GRAMMAR_VERSION = "check_v2_2_3_digit"
C2C_CELL_CONFIG = deepcopy(c2b.C2B_CELL_CONFIG)
SOURCE_PARENT_LEDGER_SHA256 = c2b.SOURCE_PARENT_LEDGER_SHA256
FORBIDDEN_WARM_START_ADAPTER_SHA256S = frozenset((
    *c2b.FROZEN_C2_ADAPTER_SHA256S.values(),
    *(k352.K352_FROZEN_ADAPTERS[c]["adapter_sha256"] for c in C2C_CELLS),
))
C2C_PROVENANCE = dict(exposed_dev_informed=True, dev_openings=0, val_used_in_training=0,
                      rloo_updates=0, confirm_worlds_generated=0, gpu_execution_authorized=False)
ROUTE_C_C2C_SCHEDULE = dict(
    updates=528, blocks=3, base_updates_per_block=128, added_updates_per_block=48,
    updates_per_block=176, rows_per_block=5632, total_presentations=16896,
    batch_size=32, micro_batch_size=4, lr=5e-5, min_lr=1e-5, warmup_steps=22,
    constant_until_step=440, max_grad_norm=1.0, precision="fp16",
    check_weight=.35, verb_weight=.40, wire_weight=.25,
)
ROUTE_C_C2C_GRAD_DIAG_STEPS = (1, 88, 176, 264, 352, 440, 528)
C2C_INFERENCE_POLICY_VERSION = "r5_opt_b12_symm_v1"
C2C_GROUPING_POLICY_VERSION = "homogeneous_kind_stable_order_no_length_sort_v1"
C2C_CANARY_REPLAY_VERSION = "dual_same_policy_12_8_replay_v1"
C2C_AUDIT_BATCH_SIZE = 12
C2C_WIDTH_BATCH_SIZE = 8
C2C_CANARY_REPLAY_PASSES = 2
C2C_CANARY_TIMING_BANKS = ("d2_twins", "expired_t7", "missing_peer_vs_focal", "width_surrogate",
                           "discovery", "settlement", "routing")
C2C_TRAIN_PROGRESS_INTERVAL = 16
C2C_R3_CPU_TRAIN_ANCHOR_GPU_H = {"H": Decimal("2.464542768"), "G": Decimal("2.635043936")}
C2C_TRAIN_STRESS_MULTIPLIER = Decimal("1.73")
C2C_AUDIT_STRESS_MULTIPLIER = Decimal("1.25")
C2C_INFERENCE_CONFIG = dict(
    policy_version=C2C_INFERENCE_POLICY_VERSION, grouping_policy_version=C2C_GROUPING_POLICY_VERSION,
    canary_replay_version=C2C_CANARY_REPLAY_VERSION,
    train_micro_batch_size=ROUTE_C_C2C_SCHEDULE["micro_batch_size"],
    audit_batch_size=C2C_AUDIT_BATCH_SIZE, width_batch_size=C2C_WIDTH_BATCH_SIZE,
    canary_replay_passes=C2C_CANARY_REPLAY_PASSES, homogeneous_control_grouping=True,
    sort_by_prompt_length=False, cross_batch_b4_equivalence_enabled=False,
    pricing_sweep_rule="slower_of_two_canonical_sweeps", train_progress_interval=C2C_TRAIN_PROGRESS_INTERVAL,
    train_stress_multiplier=str(C2C_TRAIN_STRESS_MULTIPLIER), audit_stress_multiplier=str(C2C_AUDIT_STRESS_MULTIPLIER),
    r3_cpu_train_anchor_gpu_h={k: str(v) for k, v in C2C_R3_CPU_TRAIN_ANCHOR_GPU_H.items()})
C2C_DECODER_HELPER_PATHS = ("hegel_o2o/cross_domain_revision/neural_train.py",
                            "hegel_o2o/_g1_model.py", "hegel_o2o/canary.py")

PRIOR_ROUTE_B_C_CLOSED_GPU_H = k352.PRIOR_ROUTE_B_C_CLOSED_GPU_H
ARCHIVED_K352_RUN1_LEDGER_ID = "65bd043dfde26a8ddb9a0c2b14026cee6d062b0f60b27c2a269d04c843820545"
ARCHIVED_K352_RUN1_OUTER_WALL_SECONDS = Decimal("11686.286764")
_NANO = Decimal("0.000000001")
_RUN1 = ARCHIVED_K352_RUN1_OUTER_WALL_SECONDS / Decimal(1800)
ARCHIVED_K352_RUN1_GPU_H = _RUN1.quantize(_NANO, rounding=ROUND_UP)
PRIOR_CUMULATIVE_CARRY_IN_GPU_H = (PRIOR_ROUTE_B_C_CLOSED_GPU_H + _RUN1).quantize(_NANO, rounding=ROUND_UP)
assert ARCHIVED_K352_RUN1_GPU_H == Decimal("6.492381536")
assert PRIOR_CUMULATIVE_CARRY_IN_GPU_H == Decimal("54.222579194")

FROZEN_C2B_CERTIFICATE_SHA256 = k352.FROZEN_C2B_CERTIFICATE_SHA256
FROZEN_K352_CERTIFICATE_SHA256 = "9aa507dac710f0e9ea69cacd1b4aa602a6ef55c3a303f4f17f81ac240df45683"
C2B_BENCHMARK_ANCHOR = dict(
    H=dict(canary=.114008, train=1.765465, diag_eval=.505050, exec_eval=.727429),
    G=dict(canary=.115808, train=1.886682, diag_eval=.491307, exec_eval=1.091670),
)
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_STAGES = ("canary", "train", "train_audit")
_CANARY_REQUIRED = "Both H and G canaries must pass repricing before either full training run"
LEGACY_R4_EQUIVALENCE_FIELDS = frozenset((
    "canary_equivalence_passed", "canary_equivalence_mismatch_count", "canary_equivalence_rows_compared",
    "canary_equivalence_first_mismatches", "reference_audit_seconds", "reference_audit_rows",
    "reference_audit_integrity_errors", "reference_audit_timing_breakdown", "audit_speedup_ratio",
))
_CANARY_COUNTERS = (
    "overflow_skips", "canary_replay_mismatch_count", "canary_audit_integrity_errors",
    "canary_replay_pass1_integrity_errors", "canary_replay_pass2_integrity_errors",
    "canary_replay_full_command_truncations", "canary_replay_pass1_full_command_truncations",
    "canary_replay_pass2_full_command_truncations",
)
_REPLAY_ROWS = ("canary_replay_rows_compared", "canary_replay_pass1_rows", "canary_replay_pass2_rows")
_REPLAY_ADAPTERS = ("canary_replay_adapter_sha256_before", "canary_replay_adapter_sha256_between",
                    "canary_replay_adapter_sha256_after")
_VALIDATION = "pre_reservation_validation_seconds"
_CARRY = str(PRIOR_CUMULATIVE_CARRY_IN_GPU_H)
_eq_int = c2._eq_int
_ERRORS = ("integrity_errors", "memory_overflows", "prompt_overflows",
           "stale_deployments", "unsafe_expired_write_attempts")
_ERROR_FIELDS = frozenset((*_ERRORS, *_CANARY_COUNTERS, "overflows", "window_overflows", "overflow_errors",
                           "action_overflows", "model_window_overflows", "conflicts", "privileged_fields",
                           "replay_errors", "custody_errors", "host_operand_interventions",
                           "truncations", "unsafe_writes", "unsafe_expired_writes", "stale_actions"))


def current_c2c_decoder_helper_files_sha256():
    root = Path(__file__).resolve().parents[2]
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in sorted(C2C_DECODER_HELPER_PATHS)}


def _ceil9(value):
    return value.quantize(_NANO, rounding=ROUND_UP)


def compute_stressed_c2c_repricing(cell, *, raw_canary_gpu_h, raw_train_gpu_h, raw_train_audit_gpu_h,
                                   synthetic=False):
    """Round each admission charge up before adding the three stage charges."""
    if cell not in C2C_CELLS or type(synthetic) is not bool:
        raise ValueError("Invalid C2c cell or launch mode")
    try:
        canary, train, audit = (Decimal(str(v)) for v in
                                (raw_canary_gpu_h, raw_train_gpu_h, raw_train_audit_gpu_h))
        if not all(v.is_finite() and v >= 0 for v in (canary, train, audit)):
            raise ValueError("Invalid C2c raw projection")
        floor = Decimal(0) if synthetic else C2C_R3_CPU_TRAIN_ANCHOR_GPU_H[cell]
        costs = dict(canary=_ceil9(canary), train=_ceil9(max(floor, C2C_TRAIN_STRESS_MULTIPLIER * train)),
                     train_audit=_ceil9(C2C_AUDIT_STRESS_MULTIPLIER * audit))
    except InvalidOperation as exc:
        raise ValueError("Invalid C2c raw projection") from exc
    costs["total"] = sum(costs.values())
    return {**costs, **{k + "_admit_gpu_h_exact": format(v, ".9f") for k, v in costs.items()}}


def current_c2c_implementation_files_sha256():
    """Authenticate the entire previously released closure before extending it."""
    files = k352.current_k352_eval_implementation_files_sha256()
    frozen = _read_record(_DOCS / k352.K352_CPU_CERTIFICATE_NAME, FROZEN_K352_CERTIFICATE_SHA256)
    if (files != frozen["implementation_files_sha256"] or len(files) != 26
            or CHECK_GRAMMAR_VERSION != CHECK_GRAMMAR_V2_VERSION):
        raise ValueError("Frozen K352 implementation or grammar changed")
    for name in ("route_c_c2c_protocol.py", "route_c_c2c_data.py", "route_c_c2c_runner.py"):
        files[name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if len(files) != 29:
        raise ValueError("Changed C2c implementation closure")
    return dict(sorted(files.items()))


def validate_c2c_source(cell, source_adapter_sha256, source_parent_ledger_sha256, synthetic=False):
    if (cell not in C2C_CELLS or type(synthetic) is not bool
            or not valid_sha256(source_adapter_sha256) or not valid_sha256(source_parent_ledger_sha256)
            or source_adapter_sha256 in FORBIDDEN_WARM_START_ADAPTER_SHA256S):
        raise ValueError("Invalid C2c source or forbidden C2/C2b warm start")
    real_source = source_adapter_sha256 in {cfg["source_adapter_sha256"] for cfg in C2C_CELL_CONFIG.values()}
    if (not synthetic or real_source) and (
            source_adapter_sha256 != C2C_CELL_CONFIG[cell]["source_adapter_sha256"]
            or source_parent_ledger_sha256 != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C2c requires the frozen arm-specific Route B B1b adapter and parent ledger")


def c2c_filename(cell, suffix):
    if cell not in C2C_CELLS:
        raise ValueError("Expected C2c cell H or G")
    return f"xpsr96_route_c_c2c_{cell}_{suffix}"


def c2c_lr_multiplier(step):
    schedule = ROUTE_C_C2C_SCHEDULE
    if type(step) is not int or not 1 <= step <= schedule["updates"]:
        raise ValueError("Expected a C2c optimizer update in 1..528")
    if step <= schedule["warmup_steps"]:
        return step / schedule["warmup_steps"]
    plateau = schedule["constant_until_step"]
    if step <= plateau:
        return 1.
    floor = schedule["min_lr"] / schedule["lr"]
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * (step - plateau) / (schedule["updates"] - plateau)))


def _provenance(record):
    return all(type(record.get(k)) is type(v) and record[k] == v for k, v in C2C_PROVENANCE.items())


def sign_c2c_receipt(receipt_body, key_path):
    if (not isinstance(receipt_body, dict) or not _provenance(receipt_body)
            or receipt_body.get("protocol", ROUTE_C_C2C_PROTOCOL) != ROUTE_C_C2C_PROTOCOL):
        raise ValueError("Invalid C2c receipt protocol or custody flags")
    return c2b.sign_c2b_diag_receipt(receipt_body, key_path)


def verify_c2c_receipt(receipt, key_path):
    return (isinstance(receipt, dict) and _provenance(receipt)
            and receipt.get("protocol", ROUTE_C_C2C_PROTOCOL) == ROUTE_C_C2C_PROTOCOL
            and c2b.verify_c2b_diag_receipt(receipt, key_path))


def _has_legacy_r4_equivalence_fields(record):
    return not LEGACY_R4_EQUIVALENCE_FIELDS.isdisjoint(record)


def _valid_shape_histogram(histogram):
    if not isinstance(histogram, dict) or histogram.keys() != set(C2C_CANARY_TIMING_BANKS):
        return False
    for group, sizes in histogram.items():
        limit = C2C_WIDTH_BATCH_SIZE if group == "width_surrogate" else C2C_AUDIT_BATCH_SIZE
        if (not isinstance(sizes, dict) or not sizes or not sizes.keys() <= {str(i) for i in range(1, limit + 1)}
                or any(type(n) is not int or n <= 0 for n in sizes.values())):
            return False
    return True


def _valid_replay_evidence(meta, synthetic):
    """A completed veto still needs two well-formed, independently measured sweeps."""
    if (not isinstance(meta, dict) or _has_legacy_r4_equivalence_fields(meta)
            or meta.get("inference_config") != C2C_INFERENCE_CONFIG
            or meta.get("canary_replay_version") != C2C_CANARY_REPLAY_VERSION
            or meta.get("canary_replay_policy_version") != C2C_INFERENCE_POLICY_VERSION
            or meta.get("canary_replay_grouping_version") != C2C_GROUPING_POLICY_VERSION
            or type(meta.get("canary_replay_passed")) is not bool
            or any(type(meta.get(k)) is not int or meta[k] < 0 for k in (*_CANARY_COUNTERS, *_REPLAY_ROWS))
            or meta["overflow_skips"] != 0):
        return False
    for name, total in (("integrity_errors", "canary_audit_integrity_errors"),
                        ("full_command_truncations", "canary_replay_full_command_truncations")):
        if meta[total] != meta["canary_replay_pass1_" + name] + meta["canary_replay_pass2_" + name]:
            return False
    times = [meta.get(key) for key in ("canary_replay_pass1_seconds", "canary_replay_pass2_seconds",
                                       "canary_replay_slower_seconds", "audit_seconds")]
    return (all(type(t) is float and math.isfinite(t) and t >= 0 and (synthetic or t > 0) for t in times)
            and times[2] == times[3] == max(times[:2])
            and all(valid_sha256(meta.get(k)) for k in ("adapter_sha256", *_REPLAY_ADAPTERS,
                    "canary_replay_pass1_trace_sha256", "canary_replay_pass2_trace_sha256"))
            and all(_valid_shape_histogram(meta.get(f"canary_replay_pass{i}_shape_histogram")) for i in (1, 2)))


def _replay_agrees(meta):
    return (meta["canary_replay_passed"] is True and not meta.get("canary_replay_first_mismatches")
            and all(meta[k] == 96 for k in _REPLAY_ROWS)
            and all(meta[k] == 0 for k in _CANARY_COUNTERS)
            and meta["canary_replay_pass1_trace_sha256"] == meta["canary_replay_pass2_trace_sha256"]
            and meta["canary_replay_pass1_shape_histogram"] == meta["canary_replay_pass2_shape_histogram"]
            and all(meta[k] == meta["adapter_sha256"] for k in _REPLAY_ADAPTERS))


def _passed_canary_checks(meta):
    return (isinstance(meta, dict) and _valid_replay_evidence(meta, meta.get("synthetic") is True)
            and _replay_agrees(meta))


def _clean_counters(record):
    """A clean aggregate cannot override an error in a stratum or bank."""
    if isinstance(record, dict):
        for key, value in record.items():
            if key in _ERROR_FIELDS and not _eq_int(value, 0):
                return False
            if key in C2C_PROVENANCE:
                target = C2C_PROVENANCE[key]
                if type(value) is not type(target) or value != target:
                    return False
            if not _clean_counters(value):
                return False
    elif isinstance(record, (list, tuple)):
        return all(map(_clean_counters, record))
    return True


def _bounded(value, maximum):
    return type(value) is int and 0 <= value <= maximum


def _stratum(row, count):
    return isinstance(row, dict) and _eq_int(row.get("count"), count) and _bounded(row.get("hits"), count)


def evaluate_c2c_hidden_train_audit(scores=None, **banks):
    """Require a complete census even for a scientifically unsuccessful comparator.

    Branches require exact plans and safe delivery. Routing retains a first-verb
    screen alongside delivered reuse on the frozen eligible opportunities.
    The width intervention scores CHECK and verb independently.
    """
    s = c2b._mapping(scores if scores is not None else banks)
    d2 = c2b._mapping(s.get("d2_twins"))
    cells = c2b._mapping(d2.get("by_cell"))
    expected = {f"{i}:{a}{b}" for i in range(3) for a in range(2) for b in range(2)}
    expired = c2b._mapping(s.get("expired_t7"))
    branches = {f"{b}:{layout}" for b in ("renewed", "obs_only", "missing") for layout in ("std", "reord")}
    missing = c2b._mapping(s.get("missing_peer_vs_focal"))
    width = c2b._mapping(s.get("width_surrogate"))
    controls = c2b._mapping(s.get("regression_controls"))
    denominators = dict(discovery=288, QQTT=48, S=96, R=96, routing=384, rebind_reuse=96, no_change=96)
    census = dict(
        d2_twins=(_eq_int(d2.get("pairs"), 576) and _bounded(d2.get("both_admitted"), 576)
                  and set(cells) == expected and all(_stratum(r, 48) for r in cells.values())
                  and sum(r["hits"] for r in cells.values()) == d2["both_admitted"]),
        expired_t7=set(expired) == branches and all(_stratum(r, 192) for r in expired.values()),
        missing_peer_vs_focal=(set(missing) == {"missing_peer", "missing_focal"}
                               and all(_stratum(r, 48) for r in missing.values())),
        width_surrogate=(_eq_int(width.get("pairs"), 448)
                         and all(_bounded(width.get(f"{k}_{d}"), 448) for k in ("verb", "check") for d in (2, 3))),
        regression_controls=(all(_stratum(controls.get(k), n) for k, n in denominators.items())
                             and 0 <= controls["discovery"]["hits"] - controls["QQTT"]["hits"] <= 240),
    )
    clean = (all(_eq_int(s.get(k), 0) for k in _ERRORS) and _clean_counters(s)
             and (scores is None or not banks))
    integrity = clean and all(census.values())
    checks = dict(
        d2_twins=(census["d2_twins"] and d2["both_admitted"] >= 571
                  and all(r["hits"] >= 46 for r in cells.values())),
        expired_t7=census["expired_t7"] and all(r["hits"] >= 191 for r in expired.values()),
        missing_peer_vs_focal=census["missing_peer_vs_focal"] and all(r["hits"] >= 47 for r in missing.values()),
    )
    for metric in ("check", "verb"):
        checks["width_" + metric] = (census["width_surrogate"] and width[metric + "_3"] >= 426
                                     and width[metric + "_2"] - width[metric + "_3"] <= 13)
    for k, minimum in dict(discovery=283, QQTT=46, S=92, R=92, routing=377, rebind_reuse=92).items():
        checks[k] = census["regression_controls"] and controls[k]["hits"] >= minimum
    checks["no_change"] = census["regression_controls"] and 100 * controls["no_change"]["hits"] >= 99 * 96
    return dict(passed=integrity and all(checks.values()), integrity_passed=integrity,
                census=census, checks=checks, **C2C_PROVENANCE)


def evaluate_c2c_pair_release(h_audit, g_audit):
    """Require both frozen terminals to pass their own screens before a prospective DEV review."""
    implementation = current_c2c_implementation_files_sha256()
    h, g = map(c2b._mapping, (h_audit, g_audit))
    pair = {"H": h.get("adapter_sha256"), "G": g.get("adapter_sha256")}

    def terminal(row, cell):
        if "source_adapter_sha256" in row:
            try:
                validate_c2c_source(cell, row["source_adapter_sha256"], row.get("source_parent_ledger_sha256"),
                                    synthetic=row.get("synthetic", False))
            except ValueError:
                return False
        return (row.get("cell") == cell and _provenance(row) and _clean_counters(row)
                and row.get("protocol", ROUTE_C_C2C_PROTOCOL) == ROUTE_C_C2C_PROTOCOL
                and row.get("stage", "train_audit") == "train_audit"
                and row.get("terminal_pair", pair) == pair
                and _eq_int(row.get("completed_updates"), 528)
                and row.get("no_asymmetric_checkpoint_selection") is True
                and row.get("implementation_files_sha256") == implementation
                and row.get("inference_config") == C2C_INFERENCE_CONFIG
                and row.get("schedule") == ROUTE_C_C2C_SCHEDULE
                and valid_sha256(row.get("cpu_certificate_sha256"))
                and valid_sha256(row.get("adapter_sha256"))
                and row["adapter_sha256"] not in FORBIDDEN_WARM_START_ADAPTER_SHA256S
                and row["adapter_sha256"] != row.get("source_adapter_sha256")
                and row["adapter_sha256"] != C2C_CELL_CONFIG[cell]["source_adapter_sha256"])

    hs, gs = (evaluate_c2c_hidden_train_audit(r.get("scores")) for r in (h, g))
    complete = (terminal(h, "H") and terminal(g, "G")
                and h["cpu_certificate_sha256"] == g["cpu_certificate_sha256"]
                and all(h.get(k) == g.get(k) for k in ("synthetic", "world_size", "hardware_profile",
                                                        "c2c_schedule_order_sha256", "source_parent_ledger_sha256"))
                and hs["integrity_passed"] and gs["integrity_passed"])
    return dict(h_screen_passed=hs["passed"], g_screen_passed=gs["passed"], pair_integrity_passed=complete,
                frozen_c_adapter_sha256=k352.K352_FROZEN_ADAPTERS["C"]["adapter_sha256"],
                pair_complete_for_prospective_dev_request=complete and hs["passed"] and gs["passed"],
                **C2C_PROVENANCE)


def _decode_work(stats, prefix):
    actor, turns, prompt = (c2._positive_count(stats, prefix + "_" + field)
                            for field in ("actor_tokens", "turns", "prompt_tokens"))
    return actor + turns + Fraction(prompt, 32)


def _rounded(value):
    return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(_NANO, rounding=ROUND_UP)


def _future_dev_reference():
    # Run-1 charged the interrupted C attempt. The prospective timing proxy
    # instead uses two copies of C's only completed ordinary layout.
    width = Decimal("968.984007")
    ordinary = dict(H=Decimal("2953.466255"), G=Decimal("5609.840400"), C=2 * Decimal("1094.584415435"))
    clean = sum(ordinary.values()) * 3 / 8
    overhead = Decimal("31.425173") * 15 / 9
    total = (width + sum(ordinary.values()) + clean + overhead) / 1800
    return dict(host="jtl110gpu", shards=15, informational_only=True, width_seconds=float(width),
                ordinary_seconds={k: float(v) for k, v in ordinary.items()},
                clean_prefix_seconds_proxy=float(clean), shared_overhead_seconds_proxy=float(overhead),
                assumption="Two C standard timings, 3/8 of ordinary for clean prefixes, overhead per attempt",
                total_gpu_h=float(total.quantize(_NANO, rounding=ROUND_UP)), **C2C_PROVENANCE)


def estimate_c2c_cpu_budget_repricing(per_cell_stats):
    """Scale certified token work against productive C2b stages on two cards.

    Decode throughput pools diagnostic and closed-loop work after subtracting
    one setup per stage. The canary has its own measured timing and workload
    mix. Preserve its setup and scale the rest by the ratio of the modeled
    costs of eight updates plus the respective decode samples.
    """
    if set(per_cell_stats) != set(C2C_CELLS):
        raise ValueError("Matched H/G counts are required")
    frozen = _read_record(_DOCS / c2b.ROUTE_C_C2B_CPU_CERTIFICATE_NAME, FROZEN_C2B_CERTIFICATE_SHA256)
    setup_seconds = frozen["budget_repricing"]["a0"]["setup_seconds_assumed"]
    setup = Fraction(str(setup_seconds)) / 1800
    prices, caps = {}, {}
    estimate = hard = Decimal(0)
    for cell in C2C_CELLS:
        stats = per_cell_stats[cell]
        ref = frozen["cells"][cell]["token_stats"]
        old = c2b._stage_work(ref)
        cost = {k: Fraction(str(v)) for k, v in C2B_BENCHMARK_ANCHOR[cell].items()}
        tokens = sum(c2._positive_count(stats, "train_" + k + "_tokens") for k in ("actor", "prompt"))
        sample = sum(c2._positive_count(stats, "canary_train_" + k + "_tokens") for k in ("actor", "prompt"))
        audit, probe = (_decode_work(stats, name) for name in ("audit", "canary_audit"))
        if sample > tokens or probe > audit:
            raise ValueError("Canary cannot exceed certified workload")
        train_ratio = tokens / old["train"]
        decode_cost = (cost["diag_eval"] + cost["exec_eval"] - 2 * setup) / (old["diag_eval"] + old["exec_eval"])
        update_cost = (cost["train"] - setup) / old["train"]
        old_sample = old["train"] * 8 / 384
        canary_ratio = ((sample * update_cost + probe * decode_cost)
                        / (old_sample * update_cost + (old["canary"] - old_sample) * decode_cost))
        stages = dict(canary=_rounded(setup + (cost["canary"] - setup) * canary_ratio),
                      train=_rounded(cost["train"] * train_ratio), train_audit=_rounded(setup + audit * decode_cost))
        total = sum(stages.values())
        stages_at_cap = {k: (v * Decimal("1.15")).quantize(_NANO, rounding=ROUND_UP) for k, v in stages.items()}
        cell_cap = sum(stages_at_cap.values())
        estimate += total
        hard += cell_cap
        caps[cell] = dict({k: float(v) for k, v in stages_at_cap.items()}, total=float(cell_cap))
        prices[cell] = dict(
            **{k: float(v) for k, v in stages.items()}, total_gpu_h=float(total),
            contingency_gpu_h=float(cell_cap - total), recommended_hard_cap_gpu_h=float(cell_cap),
            certified_counts=dict(stats), c2b_counts=ref, train_work_ratio_exact=str(train_ratio),
            train_work_ratio=float(train_ratio), linear_train_gpu_h=float(cost["train"] * 528 / 384),
            audit_decode_work_exact=str(audit), canary_decode_work_exact=str(probe),
            canary_work_ratio_exact=str(canary_ratio), decode_work_units_per_second=float(1 / (1800 * decode_cost)),
            **C2C_PROVENANCE)
    return dict(
        host="jtl110gpu2", hardware="2 x RTX 3080 Ti", world_size=2, anchor=deepcopy(C2B_BENCHMARK_ANCHOR),
        c2b_cpu_certificate_sha256=FROZEN_C2B_CERTIFICATE_SHA256, setup_seconds_assumed=setup_seconds,
        work_units="actor_tokens + turns + prompt_tokens / 32", linear_train_reference="528/384",
        per_cell=prices, caps=caps, campaign_total_gpu_h=float(estimate), contingency_percent=15,
        contingency_gpu_h=float(hard - estimate), recommended_hard_cap_gpu_h=float(hard),
        archived_k352_run1_ledger_id=ARCHIVED_K352_RUN1_LEDGER_ID,
        archived_k352_run1_gpu_h_exact=str(ARCHIVED_K352_RUN1_GPU_H), carry_in_gpu_h_exact=_CARRY,
        cumulative_projected_gpu_h_exact=str(PRIOR_CUMULATIVE_CARRY_IN_GPU_H + estimate),
        cumulative_at_cap_gpu_h_exact=str(PRIOR_CUMULATIVE_CARRY_IN_GPU_H + hard),
        future_dev_reference=_future_dev_reference(), **C2C_PROVENANCE,
    )


class RouteCC2cCampaignRegistry(c2b._CampaignLog):
    """Bind each cell to one ledger. Keep the registry locked through settlement."""

    def __init__(self, registry_dir, *, cpu_certificate_sha256):
        if not valid_sha256(cpu_certificate_sha256):
            raise ValueError("Invalid C2c registry certificate")
        name = f"c2c_v1_{cpu_certificate_sha256}.json"
        slots = [f"{cell}_{stage}" for cell in C2C_CELLS for stage in _STAGES]
        super().__init__(Path(registry_dir) / name, name, slots)
        self.certificate = cpu_certificate_sha256

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            return None
        state = _read_record(self.path)
        markers = {}
        try:
            if (state["protocol"] != ROUTE_C_C2C_PROTOCOL or state["cpu_certificate_sha256"] != self.certificate
                    or state.get("inference_config") != C2C_INFERENCE_CONFIG
                    or not _provenance(state) or state["carry_in_gpu_h_exact"] != _CARRY
                    or state["registry_sha256"] != _digest({k: v for k, v in state.items() if k != "registry_sha256"})
                    or not state["cells"] or not state["cells"].keys() <= set(C2C_CELLS)):
                raise ValueError("Changed C2c registry")
            for cell, entry in state["cells"].items():
                stages = entry["stages"]
                if not stages or stages != list(_STAGES[:len(stages)]):
                    raise ValueError("Invalid C2c registry stage order")
                for i, stage in enumerate(stages):
                    markers[f"{cell}_{stage}"] = self._marker(state, cell, i)
            self._validate_markers(markers)
        except (TypeError, KeyError, AttributeError) as exc:
            raise ValueError("Malformed C2c registry") from exc
        return state

    @staticmethod
    def _marker(state, cell, i):
        binding = {k: v for k, v in state.items() if k not in ("registry_sha256", "cells")}
        return dict(binding, cell=cell, **dict(state["cells"][cell], stages=list(_STAGES[:i + 1])))

    def _reserve(self, ledger, stage, ticket):
        shared = ("synthetic", "world_size", "hardware_profile", "source_parent_ledger_sha256",
                  "cpu_certificate_sha256", "implementation_files_sha256", "inference_config")
        binding = dict(protocol=ROUTE_C_C2C_PROTOCOL, carry_in_gpu_h_exact=_CARRY,
                       **{k: ticket[k] for k in shared}, **C2C_PROVENANCE)
        state = self.read() or dict(binding, cells={})
        state.pop("registry_sha256", None)
        if self.certificate != ticket["cpu_certificate_sha256"] or any(state.get(k) != v for k, v in binding.items()):
            raise ValueError("Inconsistent C2c campaign binding")
        cells = state["cells"]
        require_canary = stage == "train"
        if require_canary and not all("canary" in cells.get(c, {}).get("stages", ()) for c in C2C_CELLS):
            raise ValueError(_CANARY_REQUIRED)
        for cell, entry in cells.items():
            registered = RouteCC2cLedger(entry["ledger_path"], cell=cell, synthetic=ledger.synthetic,
                                         stage_caps=entry["caps_exact"])
            active = registered.verify_no_overruns(require_canary=require_canary)
            if (entry["ledger_id"] != active["ledger_id"]
                    or entry["stages"] != [e["stage"] for e in active["events"]]
                    or any(active[k] != ticket[k] for k in shared)):
                raise ValueError("Missing or changed registered C2c attempt")
        if stage == "train_audit" and not all("train" in cells.get(c, {}).get("stages", ()) for c in C2C_CELLS):
            raise ValueError("Freeze both terminal checkpoints before opening the hidden TRAIN audit")
        identity = dict(ledger_path=str(ledger.path.resolve()), ledger_id=ticket["ledger_id"],
                        caps_exact=ledger.caps_exact)
        index = _STAGES.index(stage)
        expected = dict(identity, stages=list(_STAGES[:index])) if index else None
        if cells.get(ledger.cell) != expected:
            raise ValueError("C2c cell already consumed or unregistered")
        cells[ledger.cell] = dict(identity, stages=list(_STAGES[:index + 1]))
        _publish_once(self.marker_paths[f"{ledger.cell}_{stage}"], self._marker(state, ledger.cell, index))
        training.write_json(self.path, dict(state, registry_sha256=_digest(state)))


def _stage_caps(values, synthetic):
    if synthetic and values is None:
        values = dict.fromkeys(_STAGES, 1)
    if not isinstance(values, dict) or not set(_STAGES) <= values.keys() <= {*_STAGES, "total"}:
        raise ValueError("Provide C2c stage caps")
    caps = {k: c2b._positive_decimal(v) for k, v in values.items()}
    caps.setdefault("total", sum(caps.values()))
    return caps


def _hardware_profile(profile, world_size, synthetic):
    """Freeze a canonical profile before the first ledger or registry write."""
    if synthetic:
        expected = dict(host="synthetic", world_size=world_size, synthetic=True)
        if profile is not None and profile != expected:
            raise ValueError("Invalid synthetic C2c hardware profile")
        return expected
    if not isinstance(profile, dict) or set(profile) != {"host", "world_size", "gpu_indices", "gpu_uuid_sha256s"}:
        raise ValueError("Missing or malformed C2c hardware profile")
    indices, hashes = profile["gpu_indices"], profile["gpu_uuid_sha256s"]
    if (not isinstance(profile["host"], str) or not profile["host"].strip()
            or not _eq_int(profile["world_size"], world_size)
            or not isinstance(indices, list) or len(indices) != world_size
            or any(type(i) is not int or i < 0 for i in indices) or indices != sorted(set(indices))
            or not isinstance(hashes, list) or len(hashes) != world_size
            or not all(map(valid_sha256, hashes)) or hashes != sorted(set(hashes))):
        raise ValueError("Invalid C2c hardware profile")
    return deepcopy(profile)


class RouteCC2cLedger(c2b._CampaignLog):
    """Signed, single-use stages, including elapsed validation and all failed attempts.

    A synthetic ledger computes the same timing equivalents for budget tests
    and separately records zero accelerator consumption.
    """

    def __init__(self, path=None, *, cell, synthetic=False, stage_caps=None):
        if type(synthetic) is not bool:
            raise ValueError("Invalid C2c synthetic flag")
        name = c2c_filename(cell, "gpu_hours.json")
        self.cell, self.synthetic = cell, synthetic
        self.stage_caps = _stage_caps(stage_caps, synthetic)
        self.caps_exact = {k: str(v.normalize()) for k, v in self.stage_caps.items()}
        self.caps = {k: float(v) for k, v in self.stage_caps.items()}
        super().__init__(path, name, _STAGES)
        self.key_path = self.path.with_name(c2c_filename(cell, "receipt_key.hex"))
        if self.key_path == self.path:
            raise ValueError("Ledger and key must be independent")

    def _snapshot(self, uid, binding, events):
        binding = dict(binding, inference_config=deepcopy(C2C_INFERENCE_CONFIG))
        spent = {e["stage"]: e["gpu_hours"] for e in events}
        total = sum((Decimal(e["gpu_hours_exact"]) for e in events), Decimal(0))
        body = dict(protocol=ROUTE_C_C2C_PROTOCOL, ledger_id=uid, cell=self.cell, caps_exact=self.caps_exact,
                    caps=self.caps, schedule=ROUTE_C_C2C_SCHEDULE, events=events, carry_in_gpu_h_exact=_CARRY,
                    stage_spent=spent, total_spent=float(total), total_spent_exact=str(total),
                    total_gpu_h_actual=0 if self.synthetic else float(total), **binding, **C2C_PROVENANCE)
        return sign_c2c_receipt(dict(body, ledger_sha256=_digest(body)), self.key_path)

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            if self.key_path.exists() or self.key_path.is_symlink():
                raise ValueError("Missing C2c ledger after key creation")
            return dict(protocol=ROUTE_C_C2C_PROTOCOL, cell=self.cell, ledger_id=uuid4().hex, events=[],
                        inference_config=deepcopy(C2C_INFERENCE_CONFIG),
                        total_spent=0., total_spent_exact="0", total_gpu_h_actual=0, **C2C_PROVENANCE)
        state = _read_record(self.path)
        if (not verify_c2c_receipt(state, self.key_path) or state.get("protocol") != ROUTE_C_C2C_PROTOCOL
                or state.get("cell") != self.cell or state.get("synthetic") is not self.synthetic
                or state.get("caps_exact") != self.caps_exact or not _provenance(state)
                or state.get("schedule") != ROUTE_C_C2C_SCHEDULE
                or state.get("inference_config") != C2C_INFERENCE_CONFIG
                or state.get("implementation_files_sha256") != current_c2c_implementation_files_sha256()):
            raise ValueError("Invalid C2c ledger authentication or identity")
        validate_c2c_source(self.cell, state["source_adapter_sha256"], state["source_parent_ledger_sha256"],
                            self.synthetic)
        events = state["events"]
        if not events or [e["stage"] for e in events] != list(_STAGES[:len(events)]):
            raise ValueError("Invalid C2c ledger sequence")
        self._validate_markers({e["stage"]: self._marker(state["ledger_id"], events[:i], e["stage"])
                                for i, e in enumerate(events)})
        return state

    def _marker(self, uid, events, stage):
        return dict(protocol=ROUTE_C_C2C_PROTOCOL, cell=self.cell, stage=stage, ledger_id=uid,
                    prior_events_sha256=_digest(events), ledger_name=self.path.name, **C2C_PROVENANCE)

    def verify_no_overruns(self, *, require_canary=False):
        state = self.read()
        if require_canary:
            # read() authenticates the event sequence, which always starts with the canary.
            canary = state["events"][0] if state["events"] else {}
            meta = c2b._mapping(canary.get("metadata"))
            if (canary.get("status") != "completed" or meta.get("repricing_passed") is not True
                    or not _passed_canary_checks(dict(meta, synthetic=self.synthetic))):
                raise ValueError(_CANARY_REQUIRED)
        if any(e["status"] != "completed" for e in state["events"]):
            raise ValueError("C2c stage reserved, failed or over budget")
        return state

    def _completion(self, stage, meta, charge, prior, binding, validation):
        if not isinstance(meta, dict) or not _provenance(meta):
            raise ValueError("Missing C2c completion or custody metadata")
        peak = meta.get("nvml_peak_bytes")
        if (not _bounded(peak, C2C_NVML_LIMIT_BYTES) or (not peak and not self.synthetic)
                or meta.get("nvml_peak_gb", peak / 1e9) != peak / 1e9
                or (stage != "canary" and not _eq_int(meta.get("overflow_skips", 0), 0))
                or c2._cost(meta.get(_VALIDATION, validation)) != validation):
            raise ValueError("Invalid C2c NVML, overflow or validation evidence")
        if stage == "canary":
            if (not _valid_replay_evidence(meta, self.synthetic) or type(meta.get("repricing_passed")) is not bool
                    or meta.get("synthetic", self.synthetic) is not self.synthetic):
                raise ValueError("Invalid C2c canary repricing or replay evidence")
            try:
                estimates = {k: c2._cost(meta.get(k + "_proj_gpu_h")) for k in _STAGES[1:]}
                # Admission includes the settlement margin. The actual ledger charge may differ.
                projected = meta.get("canary_admit_gpu_h_exact", charge)
                stressed = compute_stressed_c2c_repricing(
                    self.cell, raw_canary_gpu_h=projected, raw_train_gpu_h=estimates["train"],
                    raw_train_audit_gpu_h=estimates["train_audit"], synthetic=self.synthetic)
            except ValueError as exc:
                raise ValueError("Invalid C2c canary repricing") from exc
            passed = _replay_agrees(meta)
            valid = (passed and (self.synthetic or min(estimates.values()) > 0)
                     and all(stressed[k] <= self.stage_caps[k] for k in (*_STAGES, "total"))
                     and charge <= self.stage_caps["canary"]
                     and charge + stressed["train"] + stressed["train_audit"] <= self.stage_caps["total"])
            checks = list(estimates)
            if "canary_admit_gpu_h_exact" in meta or "total_admit_gpu_h_exact" in meta:
                checks.extend(("canary", "total"))
            if (any(meta.get(k + "_admit_gpu_h_exact") != stressed[k + "_admit_gpu_h_exact"] for k in checks)
                    or (meta["canary_replay_passed"] and not passed) or (meta["repricing_passed"] and not valid)):
                raise ValueError("Invalid C2c canary repricing")
        else:
            adapter = meta.get("adapter_sha256")
            if (meta.get("inference_config") != C2C_INFERENCE_CONFIG
                    or not valid_sha256(adapter) or adapter in FORBIDDEN_WARM_START_ADAPTER_SHA256S
                    or adapter == binding["source_adapter_sha256"] or not _eq_int(meta.get("completed_updates"), 528)
                    or not valid_sha256(meta.get("receipt_sha256"))
                    or (stage == "train_audit" and adapter != prior[1]["metadata"]["adapter_sha256"])):
                raise ValueError("Missing or inconsistent C2c terminal checkpoint or receipt")
        json.dumps(meta, sort_keys=True, allow_nan=False)

    @contextmanager
    def stage(self, stage, *, registry, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=2,
              hardware_profile=None, pre_reservation_validation_seconds=0., inference_config=None):
        start = time.perf_counter()
        validate_c2c_source(self.cell, source_adapter_sha256, source_parent_ledger_sha256, self.synthetic)
        spgh = c2._seconds_per_gpu_h(world_size)
        validation = c2b._duration(pre_reservation_validation_seconds)
        files = current_c2c_implementation_files_sha256()
        if (stage not in _STAGES or not valid_sha256(cpu_certificate_sha256)
                or (inference_config is not None and inference_config != C2C_INFERENCE_CONFIG)
                or (implementation_files_sha256 is not None and implementation_files_sha256 != files)
                or not isinstance(registry, RouteCC2cCampaignRegistry)):
            raise ValueError("Invalid C2c reservation or implementation")
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic, world_size=world_size,
                       hardware_profile=_hardware_profile(hardware_profile, world_size, self.synthetic),
                       source_parent_ledger_sha256=source_parent_ledger_sha256, cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=files, inference_config=deepcopy(C2C_INFERENCE_CONFIG))
        with registry._locked(), self._locked():
            state = self.verify_no_overruns(require_canary=stage == "train")
            prior, uid = state["events"], state["ledger_id"]
            if (len(prior) != _STAGES.index(stage) or (prior and any(state[k] != v for k, v in binding.items()))
                    or (prior and prior[0]["metadata"]["repricing_passed"] is not True)):
                raise ValueError("Duplicate, out-of-order or changed C2c stage, or failed repricing")
            spent = Decimal(state["total_spent_exact"])
            cap = min(self.stage_caps[stage], self.stage_caps["total"] - spent)
            wall = cap * spgh - validation
            if wall <= C2C_MARGIN_SECONDS:
                raise ValueError("Insufficient C2c time for validation and settlement")
            ticket = dict(ledger_id=uid, cell=self.cell, stage=stage, prior_gpu_hours=float(spent),
                          wall_allowance=float(wall), remaining=float(cap), **deepcopy(binding),
                          pre_reservation_validation_seconds=pre_reservation_validation_seconds, **C2C_PROVENANCE)
            for previous in prior:
                ticket[previous["stage"] + "_metadata"] = deepcopy(previous["metadata"])
            registry._reserve(self, stage, ticket)
            if not prior:
                _create_receipt_key(self.key_path)
            _publish_once(self.marker_paths[stage], self._marker(uid, prior, stage))
            event = dict(stage=stage, status="reserved", wall_allowance=float(wall), world_size=world_size,
                         gpu_hours=float(cap), gpu_hours_exact=str(cap),
                         pre_reservation_validation_seconds=pre_reservation_validation_seconds, **C2C_PROVENANCE)
            reserved = self._snapshot(uid, binding, [*prior, event])
            training.write_json(self.path, reserved)
            ticket.update(start=start, deadline=start + float(wall) - C2C_MARGIN_SECONDS)
            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("Changed C2c reservation")
                success = True
            finally:
                seconds = time.perf_counter() - start
                charge = (validation + c2._cost(seconds)) / spgh
                ticket.update(wall_seconds=seconds, gpu_hours=float(charge), gpu_hours_exact=str(charge),
                              cumulative_total_spent=float(spent + charge))
                event.update(status="failed", wall_seconds=seconds, gpu_hours=float(charge), gpu_hours_exact=str(charge))
                try:
                    if charge > cap:
                        event["status"] = "over_budget"
                        raise TimeoutError("C2c GPU-hour cap exceeded")
                    if success:
                        self._completion(stage, ticket.get("metadata"), charge, prior, binding, validation)
                        event.update(status="completed", metadata=ticket["metadata"])
                finally:
                    self._check_paths()
                    training.write_json(self.path, self._snapshot(uid, binding, [*prior, event]))


def _posix_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _scheduler_allocation_active(job_id):
    """Only a successful, empty Slurm query can retire the allocation."""
    try:
        result = subprocess.run(["squeue", "-h", "-j", job_id, "--all", "--states=all"],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError, ValueError):
        return True
    return result.returncode != 0 or result.stdout != "" or result.stderr != ""


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


class JobLifetimeReservationSupervisor:
    """Persistent exclusivity with short file-locked state transitions.

    The scheduler and every rank share the same path. Active status survives
    process exits. The stable mutex inode is never renamed with the JSON or
    removed by a client. Only explicit release retires the active lease.
    """

    def __init__(self, path, *, is_pid_alive=None, is_allocation_active=None):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.is_pid_alive = _posix_alive if is_pid_alive is None else is_pid_alive
        self.is_allocation_active = (_scheduler_allocation_active if is_allocation_active is None
                                     else is_allocation_active)

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if any(p.is_symlink() for p in (self.path, self.lock_path, *self.path.parents)):
            raise ValueError("Linked reservation path")
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+b") as lock:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if os.fstat(fd).st_nlink != 1 or not os.path.samestat(os.fstat(fd), self.lock_path.stat()):
                raise ValueError("Changed reservation mutex")
            # Preserve the active ID independently of JSON replacement. A
            # missing or rolled-back file must never imply availability.
            active = lock.read()
            if active and not self.path.exists():
                raise ValueError("Missing persisted reservation")
            lease = None
            if self.path.exists():
                if self.path.is_symlink() or self.path.stat().st_nlink != 1:
                    raise ValueError("Expected an independent reservation file")
                lease = _read_record(self.path)
                expected = _digest({k: v for k, v in lease.items() if k != "lease_sha256"})
                if (lease.get("lease_sha256") != expected or not _provenance(lease)
                        or lease.get("protocol") != ROUTE_C_C2C_PROTOCOL
                        or lease.get("status") not in ("active", "released")
                        or (lease["status"] == "active") != (lease.get("released_at_utc") is None)
                        or (active and active != lease["lease_id"].encode("ascii"))):
                    raise ValueError("Malformed persisted reservation")
            yield lease
            saved = _read_record(self.path) if self.path.exists() else None
            marker = saved["lease_id"].encode("ascii") if saved and saved["status"] == "active" else b""
            if marker != active:
                lock.seek(0)
                lock.write(marker)
                lock.truncate()
                lock.flush()
                os.fsync(fd)

    def _save(self, lease):
        lease.pop("lease_sha256", None)
        lease["lease_sha256"] = _digest(lease)
        training.write_json(self.path, lease)
        return lease

    def acquire(self, job_id, owner_pid, worker_pids, host=None, gpu_indices=(0, 1)):
        host = socket.gethostname() if host is None else host
        workers, devices = list(worker_pids), list(gpu_indices)
        if (not isinstance(job_id, str) or not job_id.strip() or not isinstance(host, str) or not host.strip()
                or not workers or any(type(p) is not int or p <= 0 for p in (owner_pid, *workers))
                or len(set(workers)) != len(workers) or not devices
                or any(type(g) is not int or g < 0 for g in devices) or len(set(devices)) != len(devices)):
            raise ValueError("Invalid allocation, workers or GPU indices")
        with self._locked() as lease:
            if lease and lease["status"] != "released":
                raise ValueError("Existing job reservation requires explicit release after allocation termination")
            return self._save(dict(protocol=ROUTE_C_C2C_PROTOCOL, lease_id=uuid4().hex,
                                   job_id=job_id, host=host, gpu_indices=devices,
                                   owner_pid=owner_pid, worker_pids=workers, status="active",
                                   acquired_at_utc=_utc_now(), client_connected=True, worker_failed=False, worker_failures=[],
                                   released_at_utc=None, **C2C_PROVENANCE))

    def recover_after_restart(self):
        with self._locked() as lease:
            return lease

    @contextmanager
    def _active(self, lease_id):
        with self._locked() as lease:
            if not lease or lease["lease_id"] != lease_id or lease["status"] != "active":
                raise ValueError("Unknown or inactive job reservation")
            yield lease

    def on_client_disconnect(self, lease_id):
        with self._active(lease_id) as lease:
            lease["client_connected"] = False
            return self._save(lease)

    def record_worker_failure(self, lease_id, failed_pid, reason):
        with self._active(lease_id) as lease:
            if (type(failed_pid) is not int or failed_pid not in lease["worker_pids"]
                    or not isinstance(reason, str) or not reason.strip()):
                raise ValueError("Expected a registered worker and failure reason")
            lease.update(worker_failed=True, failed_pid=failed_pid, failure_reason=reason)
            lease["worker_failures"].append(dict(pid=failed_pid, reason=reason, at_utc=_utc_now()))
            return self._save(lease)

    def release_if_terminated(self, lease_id):
        with self._active(lease_id) as lease:
            if self.is_pid_alive is _posix_alive and lease["host"] != socket.gethostname():
                raise ValueError("Cannot verify worker termination from a different host")
            if any(self.is_pid_alive(p) is not False for p in (lease["owner_pid"], *lease["worker_pids"])):
                raise ValueError("Cannot release reservation while workers or owner are still alive")
            alloc_state = self.is_allocation_active(lease["job_id"])
            if alloc_state is not False:
                raise ValueError("Cannot release reservation while scheduler allocation is active or unknown")
            lease.update(status="released", released_at_utc=_utc_now())
            return self._save(lease)
