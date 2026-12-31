"""Single-use matched C2b recovery after a charged, post-checkpoint interruption.

The launcher must verify exclusive scheduler ownership and idle cards, supervise
inter-stage gaps and bound the whole allocation including startup and shutdown.
The registry bounds time from first launch and each rank watches its original GPU.
"""

import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
import ctypes
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import threading
import time
from uuid import uuid4

from .. import _g1_training as training, canary
from . import neural_train as nt, route_c_c2_runner as c2
from . import route_c_c2b_protocol as protocol, route_c_c2b_runner as c2b
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import MAX_NEW_TOKENS, valid_sha256
from .route_c_c2_protocol import _cost, _seconds_per_gpu_h
from .route_c_c2b_protocol import (
    C2B_CELLS, C2B_CELL_CONFIG, ROUTE_C_C2B_MARGIN_SECONDS, ROUTE_C_C2B_PROTOCOL,
    RouteCC2bA0Ledger, RouteCC2bLedger, _CampaignLog, _VALIDATION, _validation_seconds,
    c2b_filename, current_c2b_implementation_files_sha256, evaluate_a0_screen,
    evaluate_c2b_exit_gates, sign_c2b_diag_receipt, verify_c2b_diag_receipt,
)
from .route_c_p2_protocol import _create_receipt_key, _publish_once, _read_receipt_key, _read_record


ROUTE_C_C2B_RECOVERY_PROTOCOL = "xpsr96_route_c_c2b_recovery_v1"
PARENT_CPU_CERTIFICATE_SHA256 = "5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3"
PARENT_H_LEDGER_ID = "07b588c346f5458e881e48f1ce5707fe"
PARENT_H_ADAPTER_SHA256 = "a18375e43f03629ab96108b370de6a69976a1f9de60d81e0b26156b0bf3bfe98"
PARENT_H_CHECKPOINT_FILE_SHA256 = "91c17ff7cce1ecca409288d95a8cb0df98b24d80def34274bbfdfafb669d61d9"
PARENT_H_STAMP_FILE_SHA256 = "2be86448953be2ca61a0e4ecf6fc1fded0711679273cfaa68271554686cdcfcc"
PARENT_H_LEDGER_SHA256 = "b361c10693966401a49a6899ddce16d9ed54f536f4c57199639d45819b9019b9"
PARENT_G_LEDGER_SHA256 = "c0f587a6561cbf840147ea154d184951b33e81ab54194b3ee6a90190a3a170f5"
PARENT_A0_LEDGER_SHA256 = "fc821a18a7fb058fe57053341641cdfd03bc97de264a6c34f2ff44a55bac6c61"
PARENT_OUTER_LOG_SHA256 = "852493d2d650611d203c25bf7dd70f3bdad9d3837f5e81effaa5dc96f10dd252"
PARENT_PARTIAL_DIAG_SHA256S = {
    "train_ref": "c37e132b06487ac443a5ffaf935c8e215f105939eae9b3bec7998f5a500a34df",
    "standard_val": "d4630befd66d852f954ac010e27bdd5e09ad6e2b1187abc7d10197cbb8f32039",
}
RUN1_ARCHIVED_DEBIT_GPU_H = Decimal("0.216908175")
RUN2_CONTINUOUS_WALL_SECONDS = Decimal("5074.958295")
RUN2_CONTINUOUS_DEBIT_GPU_H = Decimal("2.819421275")
IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H = Decimal("3.036329450")
assert RUN1_ARCHIVED_DEBIT_GPU_H == protocol.ARCHIVED_C2B_CAP_STOP_GPU_H
assert RUN2_CONTINUOUS_WALL_SECONDS / 1800 == RUN2_CONTINUOUS_DEBIT_GPU_H
assert IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H == RUN1_ARCHIVED_DEBIT_GPU_H + RUN2_CONTINUOUS_DEBIT_GPU_H
RECOVERY_STAGE_CAPS = dict(
    H=dict(diag_eval=Decimal("0.72"), exec_eval=Decimal("0.75"), total=Decimal("1.45")),
    G=dict(train=Decimal("1.92"), diag_eval=Decimal("0.69"), exec_eval=Decimal("1.25"), total=Decimal("3.44")),
    post_a0=dict(per_pass=Decimal("0.09"), total=Decimal("0.17")),
    recovery_total=Decimal("5.06"), combined_max_c2b=Decimal("8.096329450"),
    combined_max_cumulative=Decimal("47.232396450"), max_continuous_outer_wall_seconds=9108,
)
POST_CHECKPOINT_INCIDENT_CLASSIFICATION = "POST_CHECKPOINT_DIAG_CONTENTION_INCIDENT_CHARGED"
_STAGES = dict(H=("diag_eval", "exec_eval"), G=("train", "diag_eval", "exec_eval"),
               post_a0=("post_c2b_H", "post_c2b_G"))
_COMMANDS = ("train-recovery", "diag-eval-recovery", "exec-eval-recovery",
             "eval-post-a0-recovery", "evaluate-gates-recovery")
_MANIFEST = "xpsr96_route_c_c2b_recovery_manifest.json"
_IDENTITY = ("parent_cpu_certificate_sha256", "parent_h_ledger_sha256", "parent_g_ledger_sha256",
             "parent_a0_ledger_sha256", "parent_h_adapter_sha256", "world_size", "synthetic")
_PARTIAL = dict(train_ref=384, standard_val=1536)
_MARGINS = ("copy_t_margin", "copy_q_margin", "selected_bit_margin")
_NUMERIC_FIELDS = ("decision_nll", "probabilities", *_MARGINS)


def current_c2b_recovery_implementation_files_sha256():
    files = current_c2b_implementation_files_sha256()
    files["route_c_c2b_recovery.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return files


def recovery_filename(group, suffix):
    if group not in _STAGES:
        raise ValueError("Unknown recovery ledger")
    return f"xpsr96_route_c_c2b_recovery_{group}_{suffix}"


def _checked_file(path, digest=None):
    if not c2b._independent(path):
        raise ValueError(f"Expected an independent file for {path.name}")
    actual = c2b._file_digest(path)
    if digest is not None and actual != digest:
        raise ValueError(f"Recovery file digest mismatch for {path.name}")
    return actual


def _absent(*paths):
    if any(path.exists() or path.is_symlink() for path in paths):
        raise ValueError("Unexpected checkpoint, report or previously consumed recovery artifact")


def _expect(record, fields):
    if not isinstance(record, dict) or not fields.keys() <= record.keys() or (
            _digest({k: record[k] for k in fields}) != _digest(fields)):
        raise ValueError("Mismatched C2b evidence binding")


def _hardware(record, synthetic):
    protocol._hardware(record, synthetic)
    if synthetic and record["nvml_peak_bytes"] != 0:
        raise ValueError("Synthetic NVML peak must be zero")


def _amounts(**values):
    return {**{k: float(v) for k, v in values.items()}, **{k + "_exact": str(v) for k, v in values.items()}}


def _partial_bank(parent_dir, name, synthetic):
    path = c2b._artifact(parent_dir, "H", name + "_eval")
    digest = _checked_file(path, None if synthetic else PARENT_PARTIAL_DIAG_SHA256S[name])
    record = _read_record(path, digest)
    # The frozen writer adds the aggregate integrity field only after all five
    # banks finish. The interrupted cubes carry the two error counters instead.
    if (("integrity_errors" not in record and not {"prefix_errors", "invalid_verbs"} <= record.keys())
            or not protocol._eq_int(record.get("integrity_errors", 0), 0)
            or any(not protocol._eq_int(record.get(k, 0), 0) for k in ("prefix_errors", "invalid_verbs"))
            or not isinstance(record.get("predictions"), list)
            or len(record["predictions"]) != _PARTIAL[name]):
        raise ValueError("Incomplete or corrupt preserved H diagnostic")
    return record, digest


def _difference(left, right, *, margin=False):
    if margin and left is right is None:
        return 0.
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (left, right)):
        raise ValueError("Missing or nonfinite H diagnostic")
    difference = abs(Decimal(str(left)) - Decimal(str(right)))
    if difference > Decimal("0.01" if margin else "0.0001"):
        raise ValueError("H diagnostic exceeds numerical tolerance")
    return float(difference)


def _same_discrete(left, right):
    """Keep booleans distinct from integers even inside saved lists and mappings."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_discrete(v, right[k]) for k, v in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_discrete(a, b) for a, b in zip(left, right))
    return left == right


def verify_h_partial_diag_reproducibility(new_scores, parent_dir, *, synthetic=False):
    """Compare every observation in bank order, retaining no parent score for the gate."""
    if type(synthetic) is not bool:
        raise ValueError("Invalid recovery mode")
    banks, hashes = {}, {}
    for name, count in _PARTIAL.items():
        saved, hashes[name] = _partial_bank(_path(parent_dir), name, synthetic)
        maxima = dict.fromkeys(_NUMERIC_FIELDS, 0.)
        try:
            bank = new_scores[name]
            fresh = bank["predictions"]
            if (not isinstance(fresh, list) or len(fresh) != count or bank.get("prompts", count) != count
                    or not protocol._eq_int(bank.get("integrity_errors", 0), 0)):
                raise ValueError(f"Incomplete replay of {name}")
            for index, (old, new) in enumerate(zip(saved["predictions"], fresh, strict=True)):
                if (not isinstance(old, dict) or not isinstance(new, dict) or old.keys() != new.keys()
                        or any(not _same_discrete(old[k], new[k]) for k in old.keys() - _NUMERIC_FIELDS)):
                    raise ValueError(f"H prediction mismatch in {name} at {index}")
                for key in ("decision_nll", *_MARGINS):
                    maxima[key] = max(maxima[key], _difference(old[key], new[key], margin=key in _MARGINS))
                a, b = old["probabilities"], new["probabilities"]
                if not isinstance(a, dict) or not a or not isinstance(b, dict) or a.keys() != b.keys():
                    raise ValueError("Changed H decision vocabulary")
                for verb in a:
                    maxima["probabilities"] = max(maxima["probabilities"], _difference(a[verb], b[verb]))
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed prediction in {name}") from exc
        banks[name] = dict(prompts_checked=count, max_float_diffs=maxima)
    return dict(passed=True, total_prompts_checked=sum(_PARTIAL.values()), mismatches=0,
                per_bank=banks, parent_file_sha256s=hashes)


def _recipe(cell, evidence):
    """Select the frozen experiment fields shared by canary, checkpoint and evaluation."""
    config = C2B_CELL_CONFIG[cell]
    return dict(
        cell=cell, **{k: config[k] for k in ("arm", "source_arm", "check_enabled", "historical_memory",
                                             "loss_weights", "loss_weights_exact")},
        runtime_config=dict(micro_batch_size=c2._MICRO, effective_batch_size=c2b.SCHEDULE["batch_size"],
                            grad_diag_steps=list(c2b.ROUTE_C_C2B_GRAD_DIAG_STEPS), cube_batch_size=c2._CUBE_WIDTH,
                            parity_batch_size=c2._PARITY_WIDTH, nvml_limit_bytes=c2b.ROUTE_C_C2B_NVML_LIMIT_BYTES),
        **{k: evidence[k] for k in ("p2e_plan_sha256", "schedule_summary", "schedule_order_sha256",
                                    "total_supervised_actor_tokens", "loss_weighted_balance", "fast_max_new_tokens")},
        order_sha256=evidence["schedule_order_sha256"], max_new_tokens=MAX_NEW_TOKENS,
        dataset_sha256s=({k: v["dataset_sha256"] for k, v in evidence["datasets"].items()}
                         if "datasets" in evidence else evidence["dataset_sha256s"]), **c2b._ZERO,
    )


def authenticate_parent_run(parent_dir, *, synthetic=False):
    """Read the interrupted parent in place. Never open a writer or a lock in this tree."""
    if type(synthetic) is not bool:
        raise ValueError("Invalid parent campaign mode")
    try:
        return _authenticate_parent(_path(parent_dir), synthetic)
    except (OSError, KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError("Malformed or missing Run-2 evidence") from exc


def _authenticate_parent(root, synthetic):
    paths = {c: c2b._artifact(root, c, "gpu_hours") for c in C2B_CELLS}
    paths["a0"] = root / RouteCC2bA0Ledger.filename
    pins = dict(H=PARENT_H_LEDGER_SHA256, G=PARENT_G_LEDGER_SHA256, a0=PARENT_A0_LEDGER_SHA256)
    hashes = {k: _checked_file(path, None if synthetic else pins[k]) for k, path in paths.items()}
    checkpoint = root / "models" / "H_c2b"
    _absent(root / "models" / "G_c2b", c2b._artifact(root, "H", "diag_gate_receipt"),
            c2b._artifact(root, "H", "eval_report"))
    states = {c: RouteCC2bLedger(paths[c], cell=c, synthetic=synthetic).read() for c in C2B_CELLS}
    a0 = RouteCC2bA0Ledger(paths["a0"], synthetic=synthetic).read()
    h, g = states["H"], states["G"]
    if len({h["ledger_id"], g["ledger_id"], a0["ledger_id"]}) != 3:
        raise ValueError("Reused Run-2 ledger identity")
    expected = [("canary", "completed"), ("train", "completed"), ("diag_eval", "failed")]
    for cell, state in states.items():
        if ([(e["stage"], e["status"]) for e in state["events"]] != (expected if cell == "H" else expected[:1])
                or state["events"][0]["metadata"]["repricing_passed"] is not True):
            raise ValueError("Expected precisely the interrupted Run-2 stage history")
    train, failed = h["events"][1:]
    metadata = train["metadata"]
    if not protocol._eq_int(metadata["overflow_skips"], 0):
        raise ValueError("Run-2 H training overflow")
    campaign = {k: h[k] for k in c2b._CAMPAIGN_FIELDS}
    source = h["source_parent_ledger_sha256"]
    _expect(g, dict(campaign, source_parent_ledger_sha256=source))
    cert = None
    outer_log = root / "outer_allocation_log.jsonl"
    if not synthetic:
        _checked_file(c2b._PUBLISHED_C2B_CERTIFICATE, PARENT_CPU_CERTIFICATE_SHA256)
        cert = _read_record(c2b._PUBLISHED_C2B_CERTIFICATE, PARENT_CPU_CERTIFICATE_SHA256)
        _expect(h, dict(cpu_certificate_sha256=PARENT_CPU_CERTIFICATE_SHA256, ledger_id=PARENT_H_LEDGER_ID,
                        implementation_files_sha256=cert["implementation_files_sha256"], world_size=2))
        _expect(metadata, dict(adapter_sha256=PARENT_H_ADAPTER_SHA256,
                               checkpoint_file_sha256=PARENT_H_CHECKPOINT_FILE_SHA256))
        # The outer log can be archived separately from the immutable parent.
        if outer_log.exists() or outer_log.is_symlink():
            _checked_file(outer_log, PARENT_OUTER_LOG_SHA256)
    # A0 binds the campaign on each slot. Its frozen pre-screen schema carries
    # the C2 adapter, with no Route B source field of its own.
    if (len(a0["events"]) != 2 or {e["cell"] for e in a0["events"]} != set(C2B_CELLS)
            or any(e["phase"] != "pre_c2b" or e["status"] != "completed" for e in a0["events"])
            or any(e.get("source_parent_ledger_sha256", source) != source for e in (a0, *a0["events"]))):
        raise ValueError("Expected only two completed pre-C2b screens")
    recipes, pre_events, pre_reports, canaries, bindings = {}, {}, {}, {}, {}
    for cell, state in states.items():
        canary = state["events"][0]
        canaries[cell] = canary["metadata"]["report_sha256"]
        path = c2b._artifact(root, cell, "canary_report")
        _checked_file(path, canaries[cell])
        report = _read_record(path, canaries[cell])
        recipes[cell] = _recipe(cell, report if synthetic else cert["cells"][cell])
        base = dict(recipes[cell], **campaign, source_adapter_sha256=state["source_adapter_sha256"],
                    source_parent_ledger_sha256=source, ledger_id=state["ledger_id"], stage_caps=state["caps"],
                    protocol=ROUTE_C_C2B_PROTOCOL, archived_ledger_sha256=None)
        _expect(report, dict(base, stage="canary", adapter_sha256=state["source_adapter_sha256"]))
        _hardware(report, synthetic)
        c2b._report_seconds(report, canary)
        fields = dict(campaign, cell=cell, arm=base["arm"], protocol=ROUTE_C_C2B_PROTOCOL, **c2b._ZERO)
        event = c2b._a0_slot(a0, "pre_c2b", fields)
        path = c2b._artifact(root, cell, "a0_pre_c2b_report")
        pre_reports[cell] = event["metadata"]["report_sha256"]
        _checked_file(path, pre_reports[cell])
        pre, _ = c2b._saved_a0(path, "pre_c2b", a0, fields, base, None, None)
        if event["metadata"]["report_path"] != path.name or not protocol._eq_int(pre["integrity_errors"], 0):
            raise ValueError("Invalid pre-C2b screen evidence")
        _hardware(pre, synthetic)
        pre_events[cell] = _digest(event)
        bindings[cell] = dict(base, a0_ledger_id=a0["ledger_id"], pre_a0_event_sha256=pre_events[cell])

    file_sha = _checked_file(checkpoint / "adapter.pt", metadata["checkpoint_file_sha256"])
    sidecar_sha = _checked_file(checkpoint / "xpsr96_adapter.json", None if synthetic else PARENT_H_STAMP_FILE_SHA256)
    stamp = c2b._checkpoint_stamp(checkpoint, dict(ledger_id=h["ledger_id"], train_metadata=metadata), bindings["H"])
    _expect(stamp, dict(bindings["H"], completed_updates=384, overflow_skips=0))
    _hardware(stamp, synthetic)
    c2b._report_seconds(stamp, train)
    gpu_uuids = stamp.get("gpu_uuids")
    if not synthetic and (not isinstance(gpu_uuids, list) or len(set(gpu_uuids)) != h["world_size"]
                          or len(gpu_uuids) != h["world_size"]):
        raise ValueError("Missing original Run-2 device assignment")
    partial = {}
    for name, count in _PARTIAL.items():
        record, partial[name] = _partial_bank(root, name, synthetic)
        _expect(record, dict(bindings["H"], stage="diag_eval", bank=name, prompts=count,
                             adapter_sha256=stamp["adapter_sha256"], digests=stamp["digests"]))
    for k, path in paths.items():
        _checked_file(path, hashes[k])
    return dict(
        parent_directory_sha256=_digest(str(root.resolve())),
        parent_cpu_certificate_sha256=h["cpu_certificate_sha256"], parent_h_ledger_sha256=hashes["H"],
        parent_g_ledger_sha256=hashes["G"], parent_a0_ledger_sha256=hashes["a0"],
        parent_h_ledger_id=h["ledger_id"], parent_g_ledger_id=g["ledger_id"], parent_a0_ledger_id=a0["ledger_id"],
        parent_h_adapter_sha256=stamp["adapter_sha256"], parent_h_checkpoint_file_sha256=file_sha,
        parent_h_stamp_sha256=metadata["stamp_sha256"], parent_h_stamp_file_sha256=sidecar_sha,
        parent_h_train_metadata=metadata, parent_partial_diag_sha256s=partial,
        parent_canary_report_sha256s=canaries, pre_c2b_event_sha256s=pre_events,
        pre_c2b_report_sha256s=pre_reports, parent_gpu_uuids=gpu_uuids,
        parent_outer_log_sha256=None if synthetic else PARENT_OUTER_LOG_SHA256,
        parent_outer_log_verified=not synthetic and outer_log.is_file(),
        source_parent_ledger_sha256=source, source_adapter_sha256s={c: states[c]["source_adapter_sha256"] for c in states},
        recipes=recipes, world_size=h["world_size"], synthetic=synthetic,
        **_amounts(h_parent_settled_gpu_h=_cost(h["total_spent"]), h_parent_failed_diag_gpu_h=_cost(failed["gpu_hours"])))


def recovery_wall_allowance(group, stage, prior_wall_seconds, world_size=2):
    if group not in _STAGES or stage not in _STAGES[group]:
        raise ValueError("Stage forbidden in C2b recovery")
    caps, spgh = RECOVERY_STAGE_CAPS[group], _seconds_per_gpu_h(world_size)
    key = "per_pass" if group == "post_a0" else stage
    wall = min(caps[key] * spgh, caps["total"] * spgh - _cost(prior_wall_seconds))
    if wall <= ROUTE_C_C2B_MARGIN_SECONDS:
        raise ValueError("Insufficient recovery allowance for termination reserve")
    return wall


def _parent_amount(binding, key):
    try:
        amount = binding[key]
        value = _cost(Decimal(amount) if isinstance(amount, str) else amount)
        if key + "_exact" in binding and value != Decimal(binding[key + "_exact"]):
            raise ValueError("Inconsistent parent charge")
        return value
    except (InvalidOperation, KeyError, TypeError) as exc:
        raise ValueError("Missing or invalid parent settlement") from exc


def verify_c2b_recovery_budget(*, parent_binding, h_state, g_state, post_a0_state, world_size=2,
                               pending_allowance_seconds=0, pending_validation_seconds=0,
                               pre_reservation_validation_seconds=None, continuous_allocation_seconds=None,
                               prior_debit_gpu_h=IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H):
    """Keep stage spend separate and charge the full allocation against all campaign limits."""
    if _cost(prior_debit_gpu_h) != IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H:
        raise ValueError("Incorrect immutable prior debit")
    spgh = _seconds_per_gpu_h(world_size)
    if not isinstance(parent_binding, dict) or parent_binding.get("world_size") != world_size:
        raise ValueError("Recovery world size differs from parent")
    seconds, validation = {}, Decimal(0)
    for group, state in (("H", h_state), ("G", g_state), ("post_a0", post_a0_state)):
        if (not isinstance(state, dict) or not isinstance(state.get("events"), list)
                or state.get("world_size", world_size) != world_size):
            raise ValueError("Missing or inconsistent recovery budget evidence")
        wall = Decimal(0)
        for index, event in enumerate(state["events"]):
            if (not isinstance(event, dict) or event.get("world_size", world_size) != world_size
                    or event.get("status", "completed") not in ("completed", "failed")):
                raise ValueError("Unsettled or inconsistent recovery event")
            elapsed = _cost(event.get("wall_seconds"))
            if (index >= len(_STAGES[group]) or event.get("stage") != _STAGES[group][index]
                    or elapsed > recovery_wall_allowance(group, event["stage"], wall, world_size)):
                raise ValueError("Invalid recovery stage order or allowance")
            wall += elapsed
            validation += _validation_seconds(event)
        if wall > RECOVERY_STAGE_CAPS[group]["total"] * spgh:
            raise ValueError(f"Recovery {group} cap exceeded")
        if "total_spent" in state and state["total_spent"] != float(wall / spgh):
            raise ValueError("Inconsistent settled recovery amount")
        seconds[group] = wall
    if pre_reservation_validation_seconds is not None and _cost(pre_reservation_validation_seconds) != validation:
        raise ValueError("Validation time differs from recovery reports")
    validation += _cost(pending_validation_seconds)
    wall = sum(seconds.values()) + _cost(pending_allowance_seconds)
    # The continuous interval includes validation and gaps. Never charge validation twice
    # or let a shorter interval waive time already recorded by the child ledgers.
    allocation = wall + validation
    if continuous_allocation_seconds is not None:
        try:
            interval = Decimal(str(continuous_allocation_seconds))
        except InvalidOperation as exc:
            raise ValueError("Invalid continuous recovery allocation") from exc
        allocation = max(allocation, _cost(interval))
    prior = IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H
    base = Decimal("39.136067")
    if allocation > Decimal(RECOVERY_STAGE_CAPS["max_continuous_outer_wall_seconds"]):
        raise ValueError("Continuous recovery allocation exceeds 9108 seconds")
    if allocation > RECOVERY_STAGE_CAPS["recovery_total"] * spgh:
        raise ValueError("Recovery cap exceeded (5.06 GPU-h)")
    if allocation > (Decimal("8.10") - prior) * spgh:
        raise ValueError("Combined C2b cap exceeded (8.10 GPU-h)")
    if allocation > (Decimal("47.3000") - base - prior) * spgh:
        raise ValueError("Cumulative Route B+C ceiling exceeded (47.3000 GPU-h)")
    total = prior + allocation / spgh
    cumulative = base + total
    parent = _parent_amount(parent_binding, "h_parent_settled_gpu_h")
    incident = _parent_amount(parent_binding, "h_parent_failed_diag_gpu_h")
    if incident > parent:
        raise ValueError("Invalid parent H incident charge")
    h_recovery = seconds["H"] / spgh
    lifetime = dict(
        post_checkpoint_incident_classification=POST_CHECKPOINT_INCIDENT_CLASSIFICATION,
        **_amounts(h_parent_settled_gpu_h=parent, h_parent_failed_diag_gpu_h=incident,
                   h_recovery_spent_gpu_h=h_recovery, h_lifetime_settled_gpu_h=parent + h_recovery,
                   h_productive_settled_gpu_h=parent - incident + h_recovery))
    return dict(
        within_campaign_cap=True, within_revised_ceiling=True, h_lifetime_accounting=lifetime,
        **_amounts(prior_debit_gpu_h=prior, recovery_spent=wall / spgh, total_c2b_spent=total,
                   recovery_allocation_seconds=allocation, recovery_allocation_gpu_h=allocation / spgh,
                   pre_reservation_validation_seconds=validation, pre_reservation_validation_gpu_h=validation / spgh,
                   cumulative_with_residual_and_val=cumulative, remaining_ceiling_margin_gpu_h=Decimal("47.3000") - cumulative,
                   remaining_campaign_cap_gpu_h=Decimal("8.10") - total))


def _canonical(path):
    return Path(protocol.RouteCC2bCampaignRegistry._canonical(_path(path)))


def _separate(parent_dir, out_dir):
    parent, out = _canonical(parent_dir), _canonical(out_dir)
    if out.is_relative_to(parent) or parent.is_relative_to(out):
        raise ValueError("Recovery output must be separate from the read-only parent")
    return parent, out


def _manifest(parent):
    return dict(protocol=ROUTE_C_C2B_RECOVERY_PROTOCOL,
                implementation_files_sha256=current_c2b_recovery_implementation_files_sha256(),
                commands=list(_COMMANDS), allowed_stages={k: list(v) for k, v in _STAGES.items()},
                caps=json.loads(json.dumps(RECOVERY_STAGE_CAPS, default=str)),
                prior_debit_gpu_h=str(IMMUTABLE_COMBINED_PRIOR_DEBIT_GPU_H),
                run1_outer_log_sha256=protocol.ARCHIVED_C2B_CAP_STOP_OUTER_LOG_SHA256,
                run2_outer_log_sha256=PARENT_OUTER_LOG_SHA256,
                parent_binding=parent, post_checkpoint_incident_classification=POST_CHECKPOINT_INCIDENT_CLASSIFICATION)


class RouteCC2bRecoveryRegistry(_CampaignLog):
    """Hold the frozen campaign flock across reservation, publication and settlement."""

    def __init__(self, *, datasets_dir, parent_dir, out_dir, parent_binding, synthetic=False,
                 recovery_registry_dir=None):
        if recovery_registry_dir is not None and synthetic is not True:
            raise ValueError("Production recovery registry cannot be overridden")
        parent, out = _separate(parent_dir, out_dir)
        directory = (Path(datasets_dir) / ".c2b_recovery_registry"
                     if recovery_registry_dir is None else recovery_registry_dir)
        _, directory = _separate(parent, directory)
        _separate(out, directory)
        if (type(synthetic) is not bool or parent_binding["synthetic"] is not synthetic
                or parent_binding["parent_directory_sha256"] != _digest(str(parent))):
            raise ValueError("Recovery registry mode differs from parent")
        self.identity = {k: parent_binding[k] for k in _IDENTITY}
        name = f"recovery_{_digest(self.identity)}.json"
        super().__init__(directory / name, name, ())
        self.marker_paths["bound"] = self.path.with_suffix(".bound")
        self.out_dir = out
        self.manifest_path = out / _MANIFEST
        self.release = _manifest(parent_binding)
        self.binding = dict(parent_identity=self.identity, parent_dir=str(parent), out_dir=str(out),
                            registry_dir=str(directory), recovery_manifest_sha256=_digest(self.release))
        self._check_paths()

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            return None
        record = _read_record(self.path)
        state = {k: v for k, v in record.items() if k != "registry_sha256"}
        _expect(state, self.binding)
        ids = state.get("child_ledger_ids")
        if (record.get("registry_sha256") != _digest(state) or not isinstance(ids, dict) or set(ids) != set(_STAGES)
                or not all(isinstance(uid, str) and len(uid) == 32 for uid in ids.values())
                or len(set(ids.values())) != 3 or type(state.get("launch_ns")) is not int
                or set(state) != {*self.binding, "child_ledger_ids", "launch_ns"}):
            raise ValueError("Corrupt single-use recovery registry")
        self._validate_markers({"bound": state})
        _checked_file(self.manifest_path)
        if _digest(_read_record(self.manifest_path)) != _digest(dict(self.release, registry=record)):
            raise ValueError("Changed recovery manifest")
        # The launch binding is immutable. Rebuild the clock from the write-once
        # settlements so that a later stage or offline verdict sees the same interval.
        latest = state["launch_ns"]
        for group, stages in _STAGES.items():
            previous = latest if group == "post_a0" else state["launch_ns"]
            for stage in stages:
                path = self._claim_path(group, stage).with_suffix(".settled")
                if path.exists() or path.is_symlink():
                    settled_ns = self._read_settlement(path)["last_settled_ns"]
                    if settled_ns < previous:
                        raise ValueError("Recovery settlement clock moved backwards")
                    previous = settled_ns
                    latest = max(latest, settled_ns)
        return dict(record, last_settled_ns=latest)

    @contextmanager
    def locked(self, *, launch_ns=None):
        with self._locked():
            record = self.read()
            if record is None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                if any(self.out_dir.iterdir()):
                    raise ValueError("Recovery requires a fresh output directory")
                state = dict(self.binding, child_ledger_ids={k: uuid4().hex for k in _STAGES},
                             launch_ns=time.time_ns() if launch_ns is None else launch_ns)
                record = dict(state, registry_sha256=_digest(state))
                _publish_once(self.marker_paths["bound"], state)
                _publish_once(self.path, record)
                _publish_once(self.manifest_path, dict(self.release, registry=record))
                record = self.read()
            self.state = record
            yield self

    def reconcile(self, states):
        """An independent registry claim survives removal of an entire child ledger."""
        for group, state in states.items():
            uid = self.state["child_ledger_ids"][group]
            if state["events"] and uid != state["ledger_id"]:
                raise ValueError("Changed registered child ledger")
            for index, stage in enumerate(_STAGES[group]):
                marker = self._claim_path(group, stage)
                if index < len(state["events"]):
                    _checked_file(marker)
                    if _read_record(marker) != self._claim(group, stage):
                        raise ValueError("Changed recovery slot claim")
                else:
                    _absent(marker, marker.with_suffix(".settled"))

    def _claim_path(self, group, stage):
        return self.path.with_suffix(f".{group}.{stage}.consumed")

    def _claim(self, group, stage):
        return dict(group=group, stage=stage, ledger_id=self.state["child_ledger_ids"][group],
                    registry_sha256=self.state["registry_sha256"])

    def reserve(self, group, stage, ticket):
        if self.state["child_ledger_ids"][group] != ticket["ledger_id"]:
            raise ValueError("Unregistered recovery ledger")
        _publish_once(self._claim_path(group, stage), self._claim(group, stage))

    def settle(self, ledger, stage):
        event = ledger.verify_no_overruns()["events"][-1]
        if event["stage"] != stage:
            raise ValueError("Unexpected recovery settlement order")
        settled_ns = time.time_ns()
        if settled_ns < self.state["last_settled_ns"]:
            raise ValueError("Recovery settlement clock moved backwards")
        record = dict(self._claim(ledger.group, stage), event_sha256=_digest(event), last_settled_ns=settled_ns)
        _publish_once(self._claim_path(ledger.group, stage).with_suffix(".settled"),
                      dict(record, settlement_sha256=_digest(record)))
        self.state["last_settled_ns"] = settled_ns

    @staticmethod
    def _read_settlement(path):
        _checked_file(path)
        record = _read_record(path)
        digest = record.pop("settlement_sha256", None)
        if type(record.get("last_settled_ns")) is not int or digest != _digest(record):
            raise ValueError("Invalid recovery settlement timestamp or digest")
        return record

    def verify_settlements(self, states):
        # A subsequent reservation covers its predecessors. Independently pin
        # the terminal event as well, including time spent publishing reports.
        latest = self.state["launch_ns"]
        for group, state in states.items():
            for event in state["events"]:
                stage = event["stage"]
                path = self._claim_path(group, stage).with_suffix(".settled")
                record = self._read_settlement(path)
                latest = max(latest, record.pop("last_settled_ns"))
                if record != dict(self._claim(group, stage), event_sha256=_digest(event)):
                    raise ValueError("Recovery settlement changed after publication")
        if latest != self.state["last_settled_ns"]:
            raise ValueError("Recovery settlement clock changed during verification")


def _campaign_fields(parent):
    return dict(synthetic=parent["synthetic"], world_size=parent["world_size"],
                cpu_certificate_sha256=parent["parent_cpu_certificate_sha256"],
                implementation_files_sha256=current_c2b_recovery_implementation_files_sha256(),
                recovery_protocol=ROUTE_C_C2B_RECOVERY_PROTOCOL, parent_binding_sha256=_digest(parent),
                recovery_manifest_sha256=_digest(_manifest(parent)), **c2b._ZERO)


def _cell_binding(parent, cell):
    return dict(parent["recipes"][cell], **_campaign_fields(parent),
                stage_caps={k: float(v) for k, v in RECOVERY_STAGE_CAPS[cell].items()},
                source_adapter_sha256=parent["source_adapter_sha256s"][cell],
                source_parent_ledger_sha256=parent["source_parent_ledger_sha256"],
                a0_ledger_id=parent["parent_a0_ledger_id"], pre_a0_event_sha256=parent["pre_c2b_event_sha256s"][cell])


def _train_metadata(parent, group, events):
    if group == "H":
        return parent["parent_h_train_metadata"]
    return events[0]["metadata"]


class _RecoveryLedger(_CampaignLog):
    """Replay reservations from wall seconds and lock each slot before exposing its ticket."""

    record_key = "events"

    def __init__(self, path, group, parent_binding, synthetic, ledger_id):
        if type(synthetic) is not bool or synthetic is not parent_binding["synthetic"]:
            raise ValueError("Inconsistent child mode")
        self.parent = deepcopy(parent_binding)
        self.group, self.synthetic, self.uid = group, synthetic, ledger_id
        self.stage_caps = RECOVERY_STAGE_CAPS[group]
        self.caps = {k: float(v) for k, v in self.stage_caps.items()}
        self.fields = _campaign_fields(self.parent)
        self.spgh = _seconds_per_gpu_h(self.fields["world_size"])
        name = recovery_filename(group, "gpu_hours.json")
        super().__init__(path, name, _STAGES[group])
        if self.path.name != name:
            raise ValueError("Expected the dedicated recovery ledger filename")

    def _reservation(self, uid, stage, events, validation, adapter):
        stages = _STAGES[self.group]
        if (len(events) >= len(stages) or stage != stages[len(events)]
                or any(e["status"] != "completed" for e in events)):
            raise ValueError("Forbidden, repeated, failed or out-of-order recovery stage")
        protocol._duration(validation)
        prior = sum((_cost(e["wall_seconds"]) for e in events), Decimal(0))
        allowance = recovery_wall_allowance(self.group, stage, prior, self.fields["world_size"])
        event = dict(ledger_id=uid, stage=stage, status="reserved", world_size=self.fields["world_size"],
                     pre_reservation_validation_seconds=validation, prior_gpu_hours=float(prior / self.spgh),
                     wall_allowance=float(allowance), wall_allowance_exact=str(allowance),
                     gpu_hours=float(allowance / self.spgh))
        if self.group == "post_a0":
            cell = stage[-1]
            if not valid_sha256(adapter) or (cell == "H" and adapter != self.parent["parent_h_adapter_sha256"]):
                raise ValueError("Incorrect post-A0 adapter")
            event.update(self.fields, cell=cell, phase="post_c2b", adapter_sha256=adapter)
        return event

    def _completion(self, event, prior, metadata):
        stage = event["stage"]
        _hardware(metadata, self.synthetic)
        if _validation_seconds(metadata) != _validation_seconds(event):
            raise ValueError("Recovery validation time differs from reservation")
        adapter = metadata.get("adapter_sha256")
        if not valid_sha256(adapter):
            raise ValueError("Invalid recovery adapter digest")
        if self.group == "post_a0":
            if (adapter != event["adapter_sha256"] or not valid_sha256(metadata.get("report_sha256"))
                    or metadata.get("report_path") != c2b_filename(event["cell"], "a0_post_c2b_report.json")):
                raise ValueError("Invalid post-A0 publication")
        elif stage == "train":
            if (adapter == self.parent["source_adapter_sha256s"]["G"]
                    or not protocol._eq_int(metadata.get("overflow_skips"), 0)
                    or not all(valid_sha256(metadata.get(k)) for k in ("checkpoint_file_sha256", "stamp_sha256"))):
                raise ValueError("Missing clean recovery G checkpoint")
        elif adapter != _train_metadata(self.parent, self.group, prior)["adapter_sha256"]:
            raise ValueError("Evaluation adapter changed")
        elif stage == "diag_eval":
            if (not valid_sha256(metadata.get("diag_gate_receipt_sha256"))
                    or metadata.get("diag_completed") is not True or type(metadata.get("c2_g1_passed")) is not bool):
                raise ValueError("Missing recovery diagnostic evidence")
        elif not valid_sha256(metadata.get("report_sha256")) or type(metadata.get("c2_g2_passed")) is not bool:
            raise ValueError("Missing recovery execution evidence")

    def _snapshot(self, uid, events):
        if self.uid is not None:
            if events and self.uid != uid:
                raise ValueError("Child ledger differs from recovery registry")
            uid = self.uid
        markers, spent, wall = {}, {}, Decimal(0)
        for index, event in enumerate(events):
            stage = event["stage"]
            expected = self._reservation(uid, stage, events[:index], event.get(_VALIDATION), event.get("adapter_sha256"))
            markers[stage] = dict(ledger_id=uid, ledger_name=self.path.name, binding_sha256=_digest(self.fields),
                                  prior_events_sha256=_digest(events[:index]), reservation_sha256=_digest(expected))
            status = event["status"]
            if status != "reserved":
                seconds = _cost(event["wall_seconds"])
                if (status not in ("completed", "failed", "over_budget")
                        or (status == "over_budget") != (seconds > Decimal(expected["wall_allowance_exact"]))):
                    raise ValueError("Invalid recovery stage settlement")
                expected.update(status=status, wall_seconds=event["wall_seconds"], gpu_hours=float(seconds / self.spgh))
                if status == "completed":
                    self._completion(expected, events[:index], event["metadata"])
                    expected["metadata"] = event["metadata"]
            else:
                seconds = Decimal(expected["wall_allowance_exact"])
            if _digest(event) != _digest(expected):
                raise ValueError("Changed recovery reservation or settlement")
            spent[stage] = event["gpu_hours"]
            wall += seconds
        state = dict(self.fields, protocol=ROUTE_C_C2B_RECOVERY_PROTOCOL, ledger_id=uid, group=self.group,
                     caps=self.caps, events=events, stage_spent=spent, total_spent=float(wall / self.spgh),
                     total_wall_seconds_exact=str(wall))
        if self.group in C2B_CELLS:
            state.update(cell=self.group, source_adapter_sha256=self.parent["source_adapter_sha256s"][self.group],
                         source_parent_ledger_sha256=self.parent["source_parent_ledger_sha256"])
        return dict(state, ledger_sha256=_digest(state)), markers

    def verify_no_overruns(self):
        state = self.read()
        if any(e["status"] != "completed" for e in state["events"]):
            raise ValueError("Unsettled or failed recovery stage")
        return state

    @contextmanager
    def stage(self, stage, *, world_size=2, prior_gpu_hours=0., preflight=None, adapter_sha256=None,
              pre_reservation_validation_seconds=0., outer_deadline=None):
        if any(_digest(str(path)) == self.parent["parent_directory_sha256"] for path in self.path.resolve().parents):
            raise ValueError("Cannot reserve recovery stages inside the read-only parent")
        if (stage not in _STAGES[self.group] or self.spgh != _seconds_per_gpu_h(world_size)
                or (self.group != "post_a0" and adapter_sha256 is not None)):
            raise ValueError("Forbidden recovery stage or launch binding")
        with self._locked():
            state = self.verify_no_overruns()
            events, uid = state["events"], state["ledger_id"]
            if _cost(prior_gpu_hours) not in (0, _cost(state["total_spent"])):
                raise ValueError("Recovery prior differs from ledger")
            event = self._reservation(uid, stage, events, pre_reservation_validation_seconds, adapter_sha256)
            ticket = dict(deepcopy(event), remaining=event["gpu_hours"])
            if self.group in C2B_CELLS:
                ticket["cell"] = self.group
                if stage != "train":
                    ticket["train_metadata"] = deepcopy(_train_metadata(self.parent, self.group, events))
                if stage == "exec_eval":
                    ticket["diag_eval_metadata"] = deepcopy(events[-1]["metadata"])
                    self.verify_receipt(ticket)
            if preflight is not None:
                elapsed = preflight(deepcopy(ticket))
                if elapsed is not None:
                    protocol._duration(elapsed)
                    ticket[_VALIDATION] = event[_VALIDATION] = max(elapsed, event[_VALIDATION])
            if self.group in C2B_CELLS:
                self._keys(create=not events)
            reserved = self._append(uid, [*events, event], stage)
            start = time.perf_counter()
            deadline = start + event["wall_allowance"]
            if outer_deadline is not None:
                deadline = min(deadline, outer_deadline)
            ticket.update(start=start, deadline=deadline - ROUTE_C_C2B_MARGIN_SECONDS)
            status = "failed"
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("Recovery reservation changed during execution")
                metadata = ticket["metadata"]
                if callable(metadata):
                    seconds = time.perf_counter() - start
                    metadata = metadata(dict(ticket, preliminary_wall_seconds=seconds,
                                             preliminary_gpu_hours=seconds / self.spgh,
                                             authoritative_source="settled_ledger"))
                self._completion(event, events, metadata)
                ticket["metadata"] = metadata
                status = "completed"
            finally:
                end = time.perf_counter()
                seconds = _cost(end - start)
                if seconds > Decimal(event["wall_allowance_exact"]):
                    status = "over_budget"
                elif end > deadline:
                    status = "failed"
                event.update(status=status, wall_seconds=float(seconds), gpu_hours=float(seconds / self.spgh))
                if status == "completed":
                    event["metadata"] = metadata
                final, markers = self._snapshot(uid, [*events, event])
                self._check_paths()
                self._validate_markers(markers)
                training.write_json(self.path, final)
                ticket.update(wall_seconds=event["wall_seconds"], gpu_hours=event["gpu_hours"],
                              cumulative_total_spent=final["total_spent"])
                if status == "over_budget" or end > deadline:
                    raise TimeoutError("C2b recovery allowance exhausted")


def _check_comparative_policy(synthetic, require_g1_pass):
    if type(require_g1_pass) is not bool:
        raise ValueError("Invalid comparative policy")
    if not synthetic and require_g1_pass:
        raise ValueError("Production recovery enforces unconditional comparative execution; "
                         "--require-g1-pass is forbidden")


class RouteCC2bRecoveryCellLedger(_RecoveryLedger):
    def __init__(self, path=None, *, cell, parent_binding, synthetic=False, require_g1_pass=False, ledger_id=None):
        protocol._check_cell(cell)
        _check_comparative_policy(synthetic, require_g1_pass)
        self.cell, self.require_g1_pass = cell, require_g1_pass
        super().__init__(path, cell, parent_binding, synthetic, ledger_id)
        self.key_path = self.path.with_name(recovery_filename(cell, "receipt_key.hex"))
        self.receipt_path = self.path.with_name(recovery_filename(cell, "diag_gate_receipt.json"))
        # The certified reader looks up both names directly in the shard directory.
        self.reader_key = self.path.with_name(c2b_filename(cell, "receipt_key.hex"))
        self.reader_receipt = c2b._artifact(self.path.parent, cell, "diag_gate_receipt")

    def _keys(self, *, create=False):
        if create:
            _absent(self.key_path, self.reader_key)
            _create_receipt_key(self.key_path)
            with os.fdopen(os.open(self.reader_key, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                   0o600), "wb") as stream:
                stream.write(_read_receipt_key(self.key_path).hex().encode("ascii"))
        if _read_receipt_key(self.key_path) != _read_receipt_key(self.reader_key):
            raise ValueError("Different recovery and C2b reader keys")

    def verify_receipt(self, ticket):
        self._keys()
        meta = ticket["diag_eval_metadata"]
        digest = meta["diag_gate_receipt_sha256"]
        for path in (self.receipt_path, self.reader_receipt):
            _checked_file(path, digest)
        receipt = _read_record(self.receipt_path, digest)
        _expect(receipt, dict(_cell_binding(self.parent, self.cell), protocol=ROUTE_C_C2B_PROTOCOL,
                              stage="diag_eval", ledger_id=ticket["ledger_id"], integrity_errors=0,
                              adapter_sha256=ticket["train_metadata"]["adapter_sha256"], diag_completed=True,
                              c2_g1_passed=meta["c2_g1_passed"]))
        protocol.verify_c2b_diag_nvml(receipt, meta, self.synthetic)
        if (not verify_c2b_diag_receipt(receipt, self.key_path)
                or receipt["c2_g1"]["passed"] is not meta["c2_g1_passed"]
                or (self.require_g1_pass and not meta["c2_g1_passed"])):
            raise ValueError("Recovery diagnostic receipt does not authorize execution")
        return receipt


class RouteCC2bRecoveryPostA0Ledger(_RecoveryLedger):
    filename = recovery_filename("post_a0", "gpu_hours.json")

    def __init__(self, path=None, *, parent_binding, synthetic=False, ledger_id=None):
        super().__init__(path, "post_a0", parent_binding, synthetic, ledger_id)


def _ledgers(out, parent, ids, require_g1_pass=False):
    common = dict(parent_binding=parent, synthetic=parent["synthetic"])
    ledgers = {cell: RouteCC2bRecoveryCellLedger(
        out / recovery_filename(cell, "gpu_hours.json"), cell=cell, ledger_id=ids[cell],
        require_g1_pass=require_g1_pass, **common) for cell in C2B_CELLS}
    ledgers["post_a0"] = RouteCC2bRecoveryPostA0Ledger(
        out / RouteCC2bRecoveryPostA0Ledger.filename, ledger_id=ids["post_a0"], **common)
    return ledgers


def _checkpoint(cell, parent_dir, out, parent, state):
    """The H training identity is always the parent's, even for a child-signed evaluation."""
    if cell == "H":
        directory = parent_dir / "models" / "H_c2b"
        _checked_file(directory / "adapter.pt", parent["parent_h_checkpoint_file_sha256"])
        _checked_file(directory / "xpsr96_adapter.json", parent["parent_h_stamp_file_sha256"])
        stamp = _read_record(directory / "xpsr96_adapter.json", parent["parent_h_stamp_file_sha256"])
        if _digest(stamp) != parent["parent_h_stamp_sha256"] or stamp["adapter_sha256"] != parent["parent_h_adapter_sha256"]:
            raise ValueError("Changed frozen H checkpoint")
    else:
        if not state["events"] or state["events"][0]["status"] != "completed":
            raise ValueError("G requires settled child training")
        directory = out / "models" / "G_c2b"
        event = state["events"][0]
        ticket = dict(ledger_id=state["ledger_id"], train_metadata=event["metadata"])
        stamp = c2b._checkpoint_stamp(directory, ticket, _cell_binding(parent, cell), verify_file=True)
        _check_hardware(stamp, parent)
        c2b._report_seconds(stamp, event)
    return directory / "adapter.pt", stamp


def _check_hardware(report, parent):
    _hardware(report, parent["synthetic"])
    if not parent["synthetic"] and (report.get("gpu_uuids") != parent["parent_gpu_uuids"]
                                    or report.get("exclusive_compute_checked") is not True):
        raise ValueError("Changed rank-to-GPU assignment or missing compute process check")


def _rank_handle(nvml, uuid):
    card, = [card for card in nvml.inventory() if card["uuid"] == uuid]
    return nvml.handle(card["index"])


def _check_compute_processes(nvml, handle):
    """The frozen memory sampler does not report other compute PIDs."""
    for suffix, row in (("_v3", canary._ProcessInfoV2), ("_v2", canary._ProcessInfoV2), ("", canary._ProcessInfoV1)):
        query = "nvmlDeviceGetComputeRunningProcesses" + suffix
        if hasattr(nvml.library, query):
            processes = (row * 8)()
            count = ctypes.c_uint(len(processes))
            # An insufficient buffer also stops the run.
            nvml.call(query, handle, ctypes.byref(count), processes)
            if any(process.pid != os.getpid() for process in processes[:count.value]):
                raise ValueError("Competing GPU compute process during recovery")
            return
    raise ValueError("Missing NVML compute process evidence")


@contextmanager
def _watch_compute(uuid):
    with canary._NVML() as nvml:
        handle = _rank_handle(nvml, uuid)
        stop, errors = threading.Event(), []

        def poll():
            try:
                while not stop.wait(.1):
                    _check_compute_processes(nvml, handle)
            except Exception as error:
                errors.append(error)

        _check_compute_processes(nvml, handle)
        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
        if errors:
            raise errors[0]
        _check_compute_processes(nvml, handle)


@contextmanager
def _monitor(parent, hardware):
    synthetic = parent["synthetic"]
    with ExitStack() as stack:
        with training.sync_errors():
            if not synthetic:
                stack.enter_context(_watch_compute(parent["parent_gpu_uuids"][training.rank()]))
                hardware["exclusive_compute_checked"] = True
        with c2b._monitor(synthetic, hardware):
            with training.sync_errors():
                _check_hardware(hardware, parent)
            yield
        with training.sync_errors():
            stack.close()
            _check_hardware(hardware, parent)


def _diagnostic_evidence(parent_dir, out, ledger, ticket):
    receipt = ledger.verify_receipt(ticket)
    binding = _cell_binding(ledger.parent, ledger.cell)
    for name in c2._DIAGNOSTICS:
        path = c2b._artifact(out, ledger.cell, name + "_eval")
        if not c2b._independent(path):
            raise ValueError("Missing independent diagnostic bank")
    checked, scores = c2b._read_diagnostics(out, ticket, binding)
    if checked != receipt:
        raise ValueError("Recovery and frozen reader receipts differ")
    if ledger.cell == "H":
        check = verify_h_partial_diag_reproducibility(scores, parent_dir, synthetic=ledger.synthetic)
        if (check["parent_file_sha256s"] != ledger.parent["parent_partial_diag_sha256s"]
                or _digest(receipt.get("partial_reproducibility_check")) != _digest(check)):
            raise ValueError("Signed H partial reproducibility check differs from replay")
    return receipt, scores


def _post_fields(parent, cell):
    return dict(_campaign_fields(parent), protocol=ROUTE_C_C2B_PROTOCOL, cell=cell,
                arm=C2B_CELL_CONFIG[cell]["arm"], max_new_tokens=MAX_NEW_TOKENS,
                pre_a0_event_sha256=parent["pre_c2b_event_sha256s"][cell])


def _budget_inputs(parent, states):
    return dict(parent_binding=parent, h_state=states["H"], g_state=states["G"],
                post_a0_state=states["post_a0"], world_size=parent["world_size"])


def _states(registry, ledgers, *, complete=False):
    states = {k: ledger.verify_no_overruns() for k, ledger in ledgers.items()}
    registry.reconcile(states)
    if complete and any(len(states[k]["events"]) != len(stages) for k, stages in _STAGES.items()):
        raise ValueError("Recovery requires completed H, G comparator and both post-A0 slots")
    return states


@contextmanager
def _reservation(stage, cell, parent, parent_dir, out, registry, start, require_g1_pass):
    """Keep rank zero's registry and child locks until all ranks have settled."""
    post = stage == "post_c2b"
    group, slot = ("post_a0", f"post_c2b_{cell}") if post else (cell, stage)
    size = parent["world_size"]
    validation = c2b._agree((parent, registry.binding, cell, slot, require_g1_pass), start)
    validation_start = min(start, time.perf_counter() - validation)
    with ExitStack() as locks:
        with training.sync_errors():
            if training.rank() == 0:
                launch_ns = time.time_ns() - math.ceil((time.perf_counter() - validation_start) * 1e9)
                locks.enter_context(registry.locked(launch_ns=launch_ns))
        with training.sync_errors():
            registry.state = registry.read()
            ledgers = _ledgers(out, parent, registry.state["child_ledger_ids"], require_g1_pass)
            states = _states(registry, ledgers)
            registry.verify_settlements(states)
            ledger = ledgers[group]
            checkpoint = None
            if stage != "train":
                checkpoint = _checkpoint(cell, parent_dir, out, parent, states[cell])
            if post and any(len(states[c]["events"]) != len(_STAGES[c]) for c in C2B_CELLS):
                raise ValueError("Finish both comparative executions before post-A0")
            sources = dict(pre_reservation_validation_seconds=validation)
            if post:
                sources["adapter_sha256"] = checkpoint[1]["adapter_sha256"]
            if not parent["synthetic"]:
                elapsed_ns = time.time_ns() - registry.state["launch_ns"]
                remaining = RECOVERY_STAGE_CAPS["max_continuous_outer_wall_seconds"] - elapsed_ns / 1e9
                if elapsed_ns < 0 or remaining <= ROUTE_C_C2B_MARGIN_SECONDS:
                    raise TimeoutError("Recovery allocation exhausted or clock changed")
                sources["outer_deadline"] = time.perf_counter() + remaining

        def preflight(ticket):
            if registry.read() != registry.state or _states(registry, ledgers) != states:
                raise ValueError("Recovery ledgers changed before reservation")
            if (out / "models").is_symlink():
                raise ValueError("Linked recovery checkpoint directory")
            _absent(out / "models" / "H_c2b")
            if post:
                _absent(c2b._artifact(out, cell, "a0_post_c2b_report"))
                ledgers[cell]._keys()
            else:
                c2b._check_outputs(out, out / "models" / f"{cell}_c2b", stage, cell)
                if stage != "exec_eval":
                    _absent(ledger.receipt_path)
                else:
                    receipt, _ = _diagnostic_evidence(parent_dir, out, ledger, ticket)
                    c2b._report_seconds(receipt, states[cell]["events"][-1])
            if checkpoint and _checkpoint(cell, parent_dir, out, parent, states[cell]) != checkpoint:
                raise ValueError("Recovery checkpoint changed during validation")
            elapsed = time.perf_counter() - validation_start
            verify_c2b_recovery_budget(**_budget_inputs(parent, states), pending_validation_seconds=elapsed,
                                       pending_allowance_seconds=Decimal(ticket["wall_allowance_exact"]))
            registry.reserve(group, slot, ticket)
            return elapsed

        with c2._budget(ledger, slot, 0., sources, preflight, world_size=size) as ticket:
            yield ledgers[cell], ticket, checkpoint
        with training.sync_errors():
            if training.rank() == 0:
                registry.settle(ledger, slot)


def _publish(stage, ledger, report, ticket, out, bundle):
    cell = ledger.cell
    metadata = {k: report[k] for k in ("adapter_sha256", _VALIDATION, *c2b._NVML)}
    if stage == "train":
        destination = out / "models" / "G_c2b"
        with training.sync_errors():
            _canonical(destination)
            _absent(destination)
        c2b._save_continuation(bundle, destination, report)
        with training.sync_errors():
            if training.rank() == 0:
                ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report), overflow_skips=report["overflow_skips"],
                                          checkpoint_file_sha256=_checked_file(destination / "adapter.pt"))
    elif stage == "diag_eval":
        with training.sync_errors():
            receipt = sign_c2b_diag_receipt(report, ledger.key_path)
        digest = c2b._persist(ledger.receipt_path, receipt)
        if c2b._persist(ledger.reader_receipt, receipt) != digest:
            raise ValueError("Frozen reader receipt differs from recovery publication")
        report["diag_gate_receipt_sha256"] = digest
        ticket["metadata"] = dict(metadata, diag_completed=True, c2_g1_passed=report["c2_g1_passed"],
                                  diag_gate_receipt_sha256=digest)
    elif stage == "exec_eval":
        # The frozen publisher signs with the checked, private reader copy of the child key.
        if training.rank() == 0:
            def publish(preliminary):
                ledger._keys()
                return c2b._publish_report(out, report, preliminary, ledger.stage_caps)
            ticket["metadata"] = publish
    else:
        with training.sync_errors():
            if training.rank() == 0:
                path = c2b._artifact(out, cell, "a0_post_c2b_report")
                signed = sign_c2b_diag_receipt(report, ledger.key_path)
                ticket["metadata"] = dict(metadata, report_path=path.name, report_sha256=c2b._write_artifact(path, signed))


def _post_screen(bundle, banks, report):
    for name, key in zip(c2b.data._A0, ("discovery", "settlement"), strict=True):
        predictions = c2b._a0_predictions(bundle, banks[name], report["arm"], report["synthetic"])
        with training.sync_errors():
            report[key] = c2b.summarize_a0(predictions, settlement=key == "settlement")
    report.update(a0_screen=evaluate_a0_screen(report["discovery"], report["settlement"]),
                  integrity_errors=sum(report[k]["integrity_errors"] for k in ("discovery", "settlement")))


def _run(stage, *, cell, parent_dir, out_dir, datasets_dir, parent_ledger, source_adapter, model, bundle,
         synthetic, require_g1_pass, recovery_registry_dir, _launch_start):
    start = time.perf_counter()
    if _launch_start is not None:
        start = min(start, _launch_start)
    post = stage == "post_c2b"
    with training.sync_errors():
        _check_comparative_policy(synthetic, require_g1_pass)
        parent_dir, out = _separate(parent_dir, out_dir)
        datasets_dir = _canonical(datasets_dir)
        size = c2b._check_launch(cell, synthetic, bundle, model)
        parent = authenticate_parent_run(parent_dir, synthetic=synthetic)
        registry = RouteCC2bRecoveryRegistry(datasets_dir=datasets_dir, parent_dir=parent_dir, out_dir=out,
                                             parent_binding=parent, synthetic=synthetic,
                                             recovery_registry_dir=recovery_registry_dir)
        banks, cert, digest = c2b._checked_banks(datasets_dir, cell, "a0" if post else stage, synthetic=synthetic)
        if (size != parent["world_size"] or digest != parent["parent_cpu_certificate_sha256"]
                or _digest(_recipe(cell, cert["cells"][cell])) != _digest(parent["recipes"][cell])):
            raise ValueError("Recovery launch differs from Run-2 certificate or world size")
        if not synthetic:
            # Refuse a busy allocation before irreversibly claiming a slot.
            with canary._NVML() as nvml:
                handle = _rank_handle(nvml, parent["parent_gpu_uuids"][training.rank()])
                _check_compute_processes(nvml, handle)
        binding = _cell_binding(parent, cell)
        if not post:
            parent_ledger = _path(parent_ledger)
            if not c2b._independent(parent_ledger):
                raise ValueError("Expected independent Route B parent")
            _, sources = c2._source_event(cell, parent_ledger, synthetic)
            _expect(binding, sources)
        if stage == "train":
            if source_adapter is None:
                raise ValueError("G recovery training requires the original Route B source")
            source_adapter = _path(source_adapter)
            if source_adapter.is_dir():
                source_adapter /= "adapter.pt"
            if source_adapter.name != "adapter.pt" or not c2b._independent(source_adapter):
                raise ValueError("Expected an independent Route B adapter")

    with _reservation(stage, cell, parent, parent_dir, out, registry, start, require_g1_pass) as launch:
        ledger, ticket, checkpoint = launch
        if post:
            stamp = checkpoint[1]
            report = dict(_post_fields(parent, cell), stage="a0", phase="post_c2b",
                          adapter_stamp_sha256=_digest(stamp), training_ledger_id=stamp["ledger_id"],
                          dataset_sha256s={k: binding["dataset_sha256s"][k] for k in c2b.data._A0})
        else:
            report = dict(binding, stage=stage, protocol=ROUTE_C_C2B_PROTOCOL)
        report.update(ledger_id=ticket["ledger_id"], pre_reservation_validation_seconds=ticket[_VALIDATION])
        hardware = {}
        with _monitor(parent, hardware):
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=c2b.SCHEDULE["precision"])
            report["digests"] = bundle.digests
            if stage == "train":
                actual = c2._verify_c2_source_adapter(bundle, source_adapter, parent_ledger, cell=cell, synthetic=synthetic)
                with training.sync_errors():
                    _expect(binding, actual)
                report["adapter_sha256"] = actual["source_adapter_sha256"]
            else:
                tensor_path, stamp = checkpoint
                c2b._verify_weights(bundle, stamp, tensor_path, synthetic)
                report["adapter_sha256"] = stamp["adapter_sha256"]
            c2b._assert_unchanged(bundle, report)
            report["setup_seconds"] = max(training.gather(time.perf_counter() - ticket["start"]))
            with redirect_stdout(sys.stderr):
                if stage == "train":
                    fit = c2._fit_c2(bundle, banks, cell=cell, synthetic=synthetic, certificate=cert)
                    with training.sync_errors():
                        c2b._require_clean_updates(fit, c2b.SCHEDULE["updates"])
                        report.update(fit)
                elif stage == "diag_eval":
                    c2b._diagnostics_c2b(bundle, banks, out, report)
                    if cell == "H":
                        with training.sync_errors():
                            scores = {}
                            for name in _PARTIAL:
                                path = c2b._artifact(out, cell, name + "_eval")
                                scores[name] = _read_record(path, report["file_sha256s"][path.name])
                            check = verify_h_partial_diag_reproducibility(scores, parent_dir, synthetic=synthetic)
                            if check["parent_file_sha256s"] != parent["parent_partial_diag_sha256s"]:
                                raise ValueError("Parent H partial evidence changed during replay")
                            report["partial_reproducibility_check"] = check
                elif stage == "exec_eval":
                    c2b._execution_c2b(bundle, banks, out, report, ticket, binding)
                else:
                    _post_screen(bundle, banks, report)
            c2b._assert_unchanged(bundle, report)
        with training.sync_errors():
            report.update(hardware)
            if stage != "train" and not protocol._eq_int(report["integrity_errors"], 0):
                raise ValueError("Recovery integrity stop")
        _publish(stage, ledger, report, ticket, out, bundle)
    return c2b._settled(report, ticket)


def run_recovery_stage(stage, *, cell, parent_dir, out_dir, datasets_dir, parent_ledger, source_adapter=None,
                       model=None, bundle=None, synthetic=False, require_g1_pass=False, recovery_registry_dir=None,
                       _launch_start=None):
    if cell not in C2B_CELLS or stage not in _STAGES[cell]:
        raise ValueError("Forbidden recovery stage. H is permanently frozen and canaries are closed")
    return _run(stage, cell=cell, parent_dir=parent_dir, out_dir=out_dir, datasets_dir=datasets_dir,
                parent_ledger=parent_ledger, source_adapter=source_adapter, model=model, bundle=bundle,
                synthetic=synthetic, require_g1_pass=require_g1_pass, recovery_registry_dir=recovery_registry_dir,
                _launch_start=_launch_start)


def run_recovery_post_a0(*, cell, parent_dir, out_dir, datasets_dir, model=None, bundle=None, synthetic=False,
                         recovery_registry_dir=None, _launch_start=None):
    return _run("post_c2b", cell=cell, parent_dir=parent_dir, out_dir=out_dir, datasets_dir=datasets_dir,
                parent_ledger=None, source_adapter=None, model=model, bundle=bundle, synthetic=synthetic,
                require_g1_pass=False, recovery_registry_dir=recovery_registry_dir, _launch_start=_launch_start)


def _replay_summaries(diag, scores, worlds):
    """Reduce the five signed prediction lists again, using the frozen scoring functions."""
    for name, record in scores.items():
        rows = record["predictions"]
        _expect(record, {k: diag[k] for k in ("digests", "setup_seconds", _VALIDATION)})
        for row in rows:
            valid = row["check_syntax_valid"]
            _expect(row, c2.score_p2d_check_operands(row["copy_bits"] if valid else None, row["expected_copy_bits"],
                                                    row["operands"] if valid else None, row["expected_operands"]))
        summary = dict(prompts=len(rows), generated_actor_tokens=sum(len(r["generated_ids"]) for r in rows),
                       cube_batch_size=c2._CUBE_WIDTH, fast_max_new_tokens=diag["fast_max_new_tokens"])
        if name == "id_renaming_pairs":
            # _read_diagnostics has already re-paired these predictions by original index and hash.
            summary.update(diag["id_renaming_summary"])
        else:
            summary.update(c2._operand_metrics(rows), copy_and_selection=c2.summarize_p2d_copy_and_selection(rows),
                           exact_full_tuple_rate=fmean(r["exact_full_tuple"] for r in rows),
                           cube_diagnostics=c2.summarize_c2_cube_diagnostics(rows),
                           unordered_triples=c2.summarize_unordered_triples(rows))
            if name == "recovery_probes":
                groups = c2b._group(rows, "recovery")
                if set(groups) != set(c2.p2.RECOVERIES) or any(len(group) != 64 for group in groups.values()):
                    raise ValueError("Unbalanced saved recovery probes")
                for row in rows:
                    hit = row["first_verb"] == row["verb"]
                    _expect(row, dict(correct_check_and_verb=row["exact_operand_tuple"] and hit,
                                      correct_full_check_and_verb=row["exact_full_tuple"] and hit))
                counts = {k: sum(r["correct_full_check_and_verb"] for r in group) for k, group in groups.items()}
                summary.update(
                    by_class_full_counts=counts, by_class_full={k: n / len(groups[k]) for k, n in counts.items()},
                    by_class={k: fmean(r["correct_check_and_verb"] for r in g) for k, g in groups.items()},
                    by_class_verb_only={k: fmean(r["first_verb"] == r["verb"] for r in g) for k, g in groups.items()},
                    first_verb_accuracy=fmean(r["first_verb"] == r["verb"] for r in rows))
            else:
                cubes = c2._cube_metrics(rows)
                cubes.pop("predictions")
                unique = {}
                for row in rows:
                    unique.setdefault(row["prompt_sha256"], row)
                cubes["unique_prompt_summary"].update(c2._operand_metrics(list(unique.values())))
                summary.update(cubes, parity_batch_size=c2._PARITY_WIDTH)
        if _digest(summary) != _digest(diag[name]):
            raise ValueError(f"Recovery diagnostic summary does not replay for {name}")
    standard = scores["standard_val"]["predictions"]
    parents = {c2._orbit_key(row): worlds[row["world_id"]].parent_id for row in standard}
    paired = c2.summarize_paired_layout_equivariance(standard, scores["reordered_val"]["predictions"], parents)
    _expect(diag, dict(paired_layout_equivariance=paired))


def _replay_cell(cell, parent_dir, out, parent, ledger, state, screens, population):
    _, stamp = _checkpoint(cell, parent_dir, out, parent, state)
    diag_event, exec_event = state["events"][-2:]
    ticket = dict(ledger_id=state["ledger_id"], train_metadata=_train_metadata(parent, cell, state["events"]),
                  diag_eval_metadata=diag_event["metadata"])
    diag, scores = _diagnostic_evidence(parent_dir, out, ledger, ticket)
    _check_hardware(diag, parent)
    _expect(diag, dict(digests=stamp["digests"]))
    validation = c2b._report_seconds(diag, diag_event)
    if cell == "G":
        validation += c2b._report_seconds(stamp, state["events"][0])
    _replay_summaries(diag, scores, population[0])

    meta = exec_event["metadata"]
    path = c2b._artifact(out, cell, "eval_report")
    _checked_file(path, meta["report_sha256"])
    execution = _read_record(path, meta["report_sha256"])
    if not verify_c2b_diag_receipt(execution, ledger.key_path):
        raise ValueError("Invalid recovery execution signature")
    _check_hardware(execution, parent)
    validation += c2b._report_seconds(execution, exec_event)
    binding = dict(_cell_binding(parent, cell), protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=state["ledger_id"],
                   stage="exec_eval", adapter_sha256=stamp["adapter_sha256"],
                   diag_gate_receipt_sha256=diag_event["metadata"]["diag_gate_receipt_sha256"])
    _expect(execution, dict(binding, digests=stamp["digests"], integrity_errors=0,
                            **{k: diag[k] for k in (*c2._DIAGNOSTICS, "c2_g1", "c2_g1_passed", "diag_completed",
                                                   "paired_layout_equivariance", "id_renaming_summary")}))
    for filename in execution["file_sha256s"]:
        if Path(filename).name != filename or not c2b._independent(out / filename):
            raise ValueError("Missing or linked recovery evidence")
    result = c2b._replay_execution(out, binding, execution, diag, scores, population)
    metrics = [result[k] for k in ("standard_exec", "reordered_exec", "paid_d2_stress")]
    if (meta["c2_g2_passed"] is not result["c2_g2"]["passed"] or any(s["integrity_errors"] for s in metrics)
            or execution["generated_actor_tokens"] != sum(s["generated_actor_tokens"] for s in [*metrics, *scores.values()])):
        raise ValueError("Inconsistent recovery execution settlement")

    path = c2b._artifact(out, cell, "a0_post_c2b_report")
    if not c2b._independent(path):
        raise ValueError("Missing independent post-A0 report")
    # A0 identifies the actual training ledger, which for H predates the child.
    post, elapsed = c2b._saved_a0(path, "post_c2b", screens, _post_fields(parent, cell),
                                 dict(diag, ledger_id=stamp["ledger_id"]), ticket["train_metadata"], ledger.key_path)
    _check_hardware(post, parent)
    _expect(post, dict(digests=stamp["digests"], integrity_errors=0))
    inputs = dict(result, c2_g1=diag["c2_g1"], post_a0_discovery=post["discovery"],
                  post_a0_settlement=post["settlement"])
    return inputs, validation + elapsed, diag.get("partial_reproducibility_check")


def evaluate_recovery_gates(*, cell, parent_dir, out_dir, allow_synthetic=False):
    """Require the complete seven-stage comparison for either scientific verdict."""
    protocol._check_cell(cell)
    parent_dir, out = _separate(parent_dir, out_dir)
    _checked_file(out / _MANIFEST)
    manifest = _read_record(out / _MANIFEST)
    synthetic = protocol._mapping(manifest.get("parent_binding")).get("synthetic")
    if type(allow_synthetic) is not bool or type(synthetic) is not bool:
        raise ValueError("Invalid recovery evaluation mode")
    if synthetic and not allow_synthetic:
        raise ValueError("Synthetic recovery requires explicit --allow-synthetic")
    parent = authenticate_parent_run(parent_dir, synthetic=synthetic)
    try:
        location = _canonical(manifest["registry"]["registry_dir"])
        registry = RouteCC2bRecoveryRegistry(
            datasets_dir=location.parent, parent_dir=parent_dir, out_dir=out, parent_binding=parent,
            synthetic=synthetic, recovery_registry_dir=location if synthetic else None)
        registry.state = registry.read()
        if registry.state is None:
            raise ValueError("Missing recovery registry")
        ledgers = _ledgers(out, parent, registry.state["child_ledger_ids"])
        states = _states(registry, ledgers, complete=True)
        _absent(out / "models" / "H_c2b")
        population = c2b._replay_population()
        validation = Decimal(0)
        inputs, checks = {}, {}
        for name in C2B_CELLS:
            inputs[name], elapsed, checks[name] = _replay_cell(
                name, parent_dir, out, parent, ledgers[name], states[name], states["post_a0"], population)
            validation += elapsed
        if registry.read() != registry.state or states != _states(registry, ledgers, complete=True):
            raise ValueError("Recovery campaign changed during evaluation")
        registry.verify_settlements(states)
        continuous = None
        if not synthetic:
            continuous = Decimal(registry.state["last_settled_ns"] - registry.state["launch_ns"]) / 1_000_000_000
        budget = verify_c2b_recovery_budget(**_budget_inputs(parent, states),
                                            pre_reservation_validation_seconds=validation,
                                            continuous_allocation_seconds=continuous)
        verdict = evaluate_c2b_exit_gates(cell, **inputs[cell], comparator_g_complete=True if cell == "H" else None)
        return dict(verdict, budget=budget, h_lifetime_accounting=budget["h_lifetime_accounting"],
                    partial_reproducibility_check=checks["H"], parent_binding=parent, synthetic=synthetic,
                    production_authorized=not synthetic)
    except (KeyError, TypeError, IndexError, ArithmeticError, OSError, AttributeError) as exc:
        raise ValueError("Invalid recovery evidence") from exc


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in _COMMANDS:
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--cell", choices=("G",) if command == "train-recovery" else C2B_CELLS, required=True)
        sub.add_argument("--parent-dir", type=_path, required=True)
        sub.add_argument("--out-dir", type=_path, required=True)
        if command == "evaluate-gates-recovery":
            sub.add_argument("--allow-synthetic", action="store_true")
            continue
        sub.add_argument("--model", type=_path, required=True)
        sub.add_argument("--datasets-dir", type=_path, required=True)
        if command != "eval-post-a0-recovery":
            sub.add_argument("--parent-ledger", type=_path, required=True)
            sub.add_argument("--source-adapter", type=_path, required=command == "train-recovery")
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command == "evaluate-gates-recovery":
        with redirect_stdout(sys.stderr):
            result = evaluate_recovery_gates(**args)
        if training.rank() == 0:
            print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return int(not result["passed"])
    launch_start = time.perf_counter()
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        with redirect_stdout(sys.stderr):
            args["_launch_start"] = launch_start
            if command == "eval-post-a0-recovery":
                report = run_recovery_post_a0(**args)
            else:
                report = run_recovery_stage(command.removesuffix("-recovery").replace("-", "_"), **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("cell", "stage", "phase", "adapter_sha256", "gpu_hours", *c2b._NVML,
                        "diag_completed", "c2_g1_passed", "c2_g2", "a0_screen", "partial_reproducibility_check")
                print(json.dumps({k: report[k] for k in keys if k in report},
                                 sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
