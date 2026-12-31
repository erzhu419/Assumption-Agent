"""Single-use, evaluation-only finalization of the two frozen matched C2b adapters.

The launcher owns the exclusive allocation and its continuous 4,500 second
watchdog, including process startup, inter-stage gaps and teardown. Production
verdicts require its completed log and also charge any longer registry interval.
"""

import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
import ctypes
from decimal import Decimal, InvalidOperation, ROUND_UP
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

from .. import _g1_training as training, canary
from . import neural_train as nt, route_c_c2_runner as c2
from . import route_c_c2b_protocol as protocol, route_c_c2b_recovery as recovery, route_c_c2b_runner as c2b
from .neural_cli import _path
from .neural_data import _digest
from .route_c_c2_protocol import _cost, _seconds_per_gpu_h
from .route_c_c2b_protocol import (
    C2B_CELLS, ROUTE_C_C2B_MARGIN_SECONDS, ROUTE_C_C2B_PROTOCOL, RouteCC2bLedger,
    _CampaignLog, _VALIDATION, _validation_seconds, c2b_filename, evaluate_c2b_exit_gates,
    verify_c2b_diag_receipt,
)
from .route_c_c2b_recovery import (
    _MARGINS, _NUMERIC_FIELDS, _absent, _amounts, _canonical, _check_comparative_policy,
    _check_hardware, _checked_file, _expect, _separate,
)
from .route_c_p2_protocol import _create_receipt_key, _publish_once, _read_receipt_key, _read_record


ROUTE_C_C2B_FINAL_EVAL_PROTOCOL = "xpsr96_route_c_c2b_final_eval_v1"
POST_CHECKPOINT_G_DIAG_INCIDENT_CLASSIFICATION = "POST_CHECKPOINT_G_DIAG_CAP_TIMEOUT_CHARGED"
RUN3_RECOVERY_MODULE_SHA256 = "f6293e8ae0420bbcb24f006388b8b91f22f9612d0f2b111c7275ae5a1270214c"
RUN3_RECOVERY_MANIFEST_SHA256 = "4d4751ec4122b4fc1a94bd1e61c5993e97ed35e5f08a452c041cf9bd8e91ec1f"
RUN3_H_LEDGER_ID = "1757cc104ed34335ad383d46b1b48e86"
RUN3_H_LEDGER_SHA256 = "2d08032e54225301210cc4089d55f23b8e39ffebba8399a7823ed3a03b597424"
RUN3_H_DIAG_RECEIPT_SHA256 = "cc44a86b60f8ac273e4d16e835654ba30338d5b8e7015b26cf70cd277d9e17db"
RUN3_H_EVAL_REPORT_SHA256 = "8fc17fc07886b602696760fe8dc3b58e22494adfe5ba548ec26caa99d29e1c7b"
RUN3_G_LEDGER_ID = "75b5b6e39e704f0ba6c1f1ebcc03dcf6"
RUN3_G_LEDGER_SHA256 = "aedd61909427ac08d4241422c853515ea9739d762523ff24beba37fa31a242f5"
RUN3_G_ADAPTER_SHA256 = "fc7a48c772471c37f19fa431d4e93e7f6aaa38c8975204fee27141bbb8716d6c"
RUN3_G_CHECKPOINT_FILE_SHA256 = "c80f9398c3cb29965539a2f1e16eadf16799bca020fdd1043c9262ce083aacdf"
RUN3_G_STAMP_FILE_SHA256 = "7a93c3eea83172578228879b60bcc697424f55fa9652c6e87c1b78689b7fa916"
RUN3_G_STAMP_SHA256 = "2bb78d88a91a20912e8ecd34c47de8a8faa23152ac38a8a6a1ebc7a639932ef7"
RUN3_OUTER_LOG_SHA256 = "7d6da09046ba75066fb45fc8239380bf42a7b866b9a995caa335d11d7e379123"
RUN3_G_PARTIAL_DIAG_SHA256S = {
    "train_ref": "cf422eaec10a2820594dc99e0ef0befd287ce3df4e3cd87b4fcb580ab6d407ef",
    "standard_val": "f9fef7d755246f3d034b16b8f4f287d96a32565ee654e9529ae8851e5147d8a7",
    "reordered_val": "7af289d0ad59606d78973e0e297803f52915acb52884db71706b31c39e7c49ed",
    "recovery_probes": "953ce163c4eb9f6c104083b45e415b75e3553fc0929307af693ae27437dd13fc",
}
_G_PARTIAL = dict(train_ref=384, standard_val=1536, reordered_val=1536, recovery_probes=256)
_STAGES = dict(G=("diag_eval", "exec_eval"), post_a0=("post_c2b_H", "post_c2b_G"))
_COMMANDS = ("diag-eval-final", "exec-eval-final", "eval-post-a0-final", "evaluate-gates-final")
_MANIFEST = "xpsr96_route_c_c2b_final_eval_manifest.json"

RUN1_ARCHIVED_DEBIT_GPU_H = recovery.RUN1_ARCHIVED_DEBIT_GPU_H
RUN2_CONTINUOUS_WALL_SECONDS = recovery.RUN2_CONTINUOUS_WALL_SECONDS
RUN2_CONTINUOUS_DEBIT_GPU_H = recovery.RUN2_CONTINUOUS_DEBIT_GPU_H
RUN3_CONTINUOUS_WALL_SECONDS = Decimal("6905.073773")
RUN3_CONTINUOUS_DEBIT_GPU_H_UPPER = (RUN3_CONTINUOUS_WALL_SECONDS / 1800).quantize(
    Decimal("0.000000001"), rounding=ROUND_UP)
IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H = Decimal("6.872481547")
assert RUN3_CONTINUOUS_DEBIT_GPU_H_UPPER == Decimal("3.836152097")
assert IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H == (
    RUN1_ARCHIVED_DEBIT_GPU_H + RUN2_CONTINUOUS_DEBIT_GPU_H + RUN3_CONTINUOUS_DEBIT_GPU_H_UPPER)
assert ((Decimal("390.434715") + RUN2_CONTINUOUS_WALL_SECONDS + RUN3_CONTINUOUS_WALL_SECONDS) / 1800).quantize(
    Decimal("0.000000001"), rounding=ROUND_UP) == IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H

EVALUATION_ONLY_AMENDMENT_GPU_H = Decimal("1.3000")
AMENDED_C2B_HARD_CAP_GPU_H = Decimal("9.4000")
AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H = Decimal("48.6000")
_ROUTE_B_C_PRIOR = Decimal("39.136067")
_G_LIFETIME_LIMIT = Decimal("4.995965618")
_G_PRODUCTIVE_LIMIT = Decimal("4.322490818")
FINAL_EVAL_STAGE_CAPS = dict(
    G=dict(diag_eval=Decimal("0.95"), exec_eval=Decimal("1.45"), total=Decimal("2.32")),
    post_a0=dict(per_pass=Decimal("0.10"), total=Decimal("0.18")),
    final_eval_total=Decimal("2.50"), combined_max_c2b=Decimal("9.372481547"),
    combined_max_cumulative=Decimal("48.508548547"), max_continuous_outer_wall_seconds=4500,
)
assert (IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H + FINAL_EVAL_STAGE_CAPS["final_eval_total"]
        == FINAL_EVAL_STAGE_CAPS["combined_max_c2b"] <= AMENDED_C2B_HARD_CAP_GPU_H)
assert (_ROUTE_B_C_PRIOR + FINAL_EVAL_STAGE_CAPS["combined_max_c2b"]
        == FINAL_EVAL_STAGE_CAPS["combined_max_cumulative"] <= AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H)


def current_c2b_final_eval_implementation_files_sha256():
    return {**recovery.current_c2b_recovery_implementation_files_sha256(),
            "route_c_c2b_final_eval.py": sha256(Path(__file__).read_bytes()).hexdigest()}


def final_eval_filename(group, suffix):
    if group not in _STAGES:
        raise ValueError("Unknown final evaluation ledger")
    return f"xpsr96_route_c_c2b_final_{group}_{suffix}"


def _partial_g_bank(recovery_dir, name, synthetic):
    path = c2b._artifact(recovery_dir, "G", name + "_eval")
    digest = _checked_file(path, None if synthetic else RUN3_G_PARTIAL_DIAG_SHA256S[name])
    record = _read_record(path, digest)
    count = _G_PARTIAL[name]
    if (not protocol._eq_int(record.get("integrity_errors", 0), 0)
            or not isinstance(record.get("predictions"), list) or len(record["predictions"]) != count
            or not protocol._eq_int(record.get("prompts", count), count)):
        raise ValueError(f"Incomplete or corrupt preserved G diagnostic in {name}")
    # Interrupted banks precede the aggregate integrity field. Syntax failures
    # are scientific observations, including the two missing reordered verbs.
    for key in ("prefix_errors", "invalid_verbs"):
        value = record.get(key)
        if value is not None and (type(value) is not int or not 0 <= value <= count):
            raise ValueError(f"Invalid {key} in {name}")
    return record, digest


def verify_g_partial_diag_reproducibility(new_scores, recovery_dir, *, synthetic=False):
    """Compare in original bank and prompt order. Only fresh predictions enter the gate."""
    if type(synthetic) is not bool:
        raise ValueError("Invalid final evaluation mode")
    banks, hashes = {}, {}
    for name, count in _G_PARTIAL.items():
        saved, hashes[name] = _partial_g_bank(_path(recovery_dir), name, synthetic)
        maxima = dict.fromkeys(_NUMERIC_FIELDS, 0.)
        try:
            bank = new_scores[name]
            fresh = bank["predictions"]
            if (not isinstance(fresh, list) or len(fresh) != count
                    or not protocol._eq_int(bank.get("prompts", count), count)
                    or not protocol._eq_int(bank.get("integrity_errors", 0), 0)):
                raise ValueError(f"Incomplete G replay of {name}")
            for index, (old, new) in enumerate(zip(saved["predictions"], fresh, strict=True)):
                if (not isinstance(old, dict) or not isinstance(new, dict) or old.keys() != new.keys()
                        or any(not recovery._same_discrete(old[k], new[k]) for k in old.keys() - _NUMERIC_FIELDS)):
                    raise ValueError(f"G prediction mismatch in {name} at {index}")
                a, b = old["probabilities"], new["probabilities"]
                if not isinstance(a, dict) or not a or not isinstance(b, dict) or a.keys() != b.keys():
                    raise ValueError("Changed G decision vocabulary")
                try:
                    for key in ("decision_nll", *_MARGINS):
                        diff = recovery._difference(old[key], new[key], margin=key in _MARGINS)
                        maxima[key] = max(maxima[key], diff)
                    for verb in a:
                        maxima["probabilities"] = max(maxima["probabilities"], recovery._difference(a[verb], b[verb]))
                except ValueError as exc:
                    raise ValueError(f"G numerical mismatch in {name} at {index}") from exc
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed G prediction in {name}") from exc
        banks[name] = dict(prompts_checked=count, max_float_diffs=maxima)
    return dict(passed=True, total_prompts_checked=sum(_G_PARTIAL.values()), mismatches=0,
                per_bank=banks, recovery_file_sha256s=hashes)


def _recovery_ledger(directory, cell, parent):
    path = directory / recovery.recovery_filename(cell, "gpu_hours.json")
    return recovery.RouteCC2bRecoveryCellLedger(path, cell=cell, parent_binding=parent, synthetic=parent["synthetic"])


def _diag_ticket(state, train):
    return dict(ledger_id=state["ledger_id"], train_metadata=train, diag_eval_metadata=state["events"][0]["metadata"])


def _execution_report(directory, ledger, state, binding, diag, parent):
    """Authenticate a completed execution against its own diagnostic and training identity."""
    diag_event, event = state["events"]
    meta = event["metadata"]
    path = c2b._artifact(directory, ledger.cell, "eval_report")
    _checked_file(path, meta["report_sha256"])
    report = _read_record(path, meta["report_sha256"])
    if not verify_c2b_diag_receipt(report, ledger.key_path):
        raise ValueError("Invalid C2b execution signature")
    _check_hardware(report, parent)
    fields = dict(binding, protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=state["ledger_id"],
                  stage="exec_eval", adapter_sha256=diag["adapter_sha256"],
                  diag_gate_receipt_sha256=diag_event["metadata"]["diag_gate_receipt_sha256"])
    _expect(report, dict(fields, digests=diag["digests"], integrity_errors=0,
                         **{k: diag[k] for k in (*c2._DIAGNOSTICS, "c2_g1", "c2_g1_passed", "diag_completed",
                                                "paired_layout_equivariance", "id_renaming_summary")}))
    if meta["c2_g2_passed"] is not report["c2_g2"]["passed"]:
        raise ValueError("Inconsistent C2-G2 settlement")
    return fields, report, c2b._report_seconds(report, event)


def authenticate_recovery_chain(parent_dir, recovery_dir, *, synthetic=False):
    """Read both immutable runs in place, without acquiring a writer or creating a lock."""
    parent_dir, recovery_dir = _separate(parent_dir, recovery_dir)
    parent = recovery.authenticate_parent_run(parent_dir, synthetic=synthetic)
    try:
        return _authenticate_recovery(parent_dir, recovery_dir, parent)
    except (OSError, KeyError, TypeError, IndexError, ArithmeticError, AttributeError) as exc:
        raise ValueError("Malformed or missing Run-3 evidence") from exc


def _authenticate_recovery(parent_dir, root, parent):
    synthetic = parent["synthetic"]
    _absent(root / "models" / "H_c2b", root / recovery.recovery_filename("G", "diag_gate_receipt.json"),
            c2b._artifact(root, "G", "diag_gate_receipt"), c2b._artifact(root, "G", "eval_report"),
            root / recovery.RouteCC2bRecoveryPostA0Ledger.filename,
            *(c2b._artifact(root, cell, "a0_post_c2b_report") for cell in C2B_CELLS))
    manifest_path = root / recovery._MANIFEST
    manifest_sha = _checked_file(manifest_path, None if synthetic else RUN3_RECOVERY_MANIFEST_SHA256)
    manifest = _read_record(manifest_path, manifest_sha)
    registry = manifest.pop("registry")
    release = recovery._manifest(parent)
    if _digest(manifest) != _digest(release):
        raise ValueError("Run-3 manifest differs from Run-2 binding or recovery release")
    if not synthetic:
        _expect(release["implementation_files_sha256"], {"route_c_c2b_recovery.py": RUN3_RECOVERY_MODULE_SHA256})

    ledgers = {cell: _recovery_ledger(root, cell, parent) for cell in C2B_CELLS}
    pins = dict(H=RUN3_H_LEDGER_SHA256, G=RUN3_G_LEDGER_SHA256)
    hashes = {c: _checked_file(ledger.path, None if synthetic else pins[c]) for c, ledger in ledgers.items()}
    h, g = (ledgers[c].read() for c in C2B_CELLS)
    if ([(e["stage"], e["status"]) for e in h["events"]] != [("diag_eval", "completed"), ("exec_eval", "completed")]
            or [(e["stage"], e["status"]) for e in g["events"]] != [("train", "completed"), ("diag_eval", "failed")]):
        raise ValueError("Expected completed Run-3 H and interrupted Run-3 G")
    registry_body = {k: v for k, v in registry.items() if k != "registry_sha256"}
    _expect(registry, dict(registry_sha256=_digest(registry_body), recovery_manifest_sha256=_digest(release),
                           parent_identity={k: parent[k] for k in recovery._IDENTITY},
                           parent_dir=str(parent_dir), out_dir=str(root)))
    if not isinstance(registry.get("registry_dir"), str) or not registry["registry_dir"].strip():
        raise ValueError("Missing Run-3 registry directory")
    reg_dir = _path(registry["registry_dir"])
    if not synthetic and reg_dir.name != ".c2b_recovery_registry":
        raise ValueError("Unexpected production Run-3 registry directory")
    ids = registry["child_ledger_ids"]
    _expect(ids, dict(H=h["ledger_id"], G=g["ledger_id"]))
    if set(ids) != set(recovery._STAGES) or len(set(ids.values())) != 3:
        raise ValueError("Inconsistent Run-3 registry identities")

    h_diag, h_exec = h["events"]
    g_train, g_failed = g["events"]
    train = g_train["metadata"]
    _expect(h_diag["metadata"], dict(c2_g1_passed=True))
    _expect(h_exec["metadata"], dict(c2_g2_passed=True))
    _expect(train, dict(overflow_skips=0))
    outer = root / "outer_allocation_log.jsonl"
    if not synthetic:
        _expect(ids, dict(H=RUN3_H_LEDGER_ID, G=RUN3_G_LEDGER_ID))
        _expect(h_diag["metadata"], dict(diag_gate_receipt_sha256=RUN3_H_DIAG_RECEIPT_SHA256))
        _expect(h_exec["metadata"], dict(report_sha256=RUN3_H_EVAL_REPORT_SHA256))
        _expect(train, dict(adapter_sha256=RUN3_G_ADAPTER_SHA256, checkpoint_file_sha256=RUN3_G_CHECKPOINT_FILE_SHA256,
                            stamp_sha256=RUN3_G_STAMP_SHA256))
        if outer.exists() or outer.is_symlink():
            _checked_file(outer, RUN3_OUTER_LOG_SHA256)

    # The frozen reader checks both private key copies and both signed receipts.
    diag = ledgers["H"].verify_receipt(_diag_ticket(h, parent["parent_h_train_metadata"]))
    _check_hardware(diag, parent)
    c2b._report_seconds(diag, h_diag)
    _expect(diag["partial_reproducibility_check"], dict(passed=True, total_prompts_checked=1920, mismatches=0,
                                                       parent_file_sha256s=parent["parent_partial_diag_sha256s"]))
    _, execution, _ = _execution_report(root, ledgers["H"], h, recovery._cell_binding(parent, "H"), diag, parent)
    # Detect an incomplete archive before spending the single G replay slot.
    _expect(execution["file_sha256s"], diag["file_sha256s"])
    for filename, digest in execution["file_sha256s"].items():
        if Path(filename).name != filename or not c2b.valid_sha256(digest):
            raise ValueError("Invalid H execution file manifest")
        _checked_file(root / filename, digest)

    sidecar = root / "models" / "G_c2b" / "xpsr96_adapter.json"
    sidecar_sha = _checked_file(sidecar, None if synthetic else RUN3_G_STAMP_FILE_SHA256)
    # The recovery checkpoint reader verifies adapter.pt, the complete training
    # stamp, original device mapping and the training validation settlement.
    _, stamp = recovery._checkpoint("G", parent_dir, root, parent, g)
    partial = {}
    binding = recovery._cell_binding(parent, "G")
    for name, count in _G_PARTIAL.items():
        record, partial[name] = _partial_g_bank(root, name, synthetic)
        _expect(record, dict(binding, protocol=ROUTE_C_C2B_PROTOCOL, stage="diag_eval", ledger_id=g["ledger_id"],
                             bank=name, prompts=count, adapter_sha256=stamp["adapter_sha256"], digests=stamp["digests"]))

    parent_g_path = c2b._artifact(parent_dir, "G", "gpu_hours")
    parent_g = RouteCC2bLedger(parent_g_path, cell="G", synthetic=synthetic).read()
    _checked_file(parent_g_path, parent["parent_g_ledger_sha256"])
    spgh = _seconds_per_gpu_h(parent["world_size"])
    canary_spent = _cost(parent_g["events"][0]["wall_seconds"]) / spgh
    trained = _cost(g_train["wall_seconds"]) / spgh
    failed = _cost(g_failed["wall_seconds"]) / spgh
    h_spent = sum(_cost(e["wall_seconds"]) for e in h["events"]) / spgh
    _checked_file(manifest_path, manifest_sha)
    _checked_file(sidecar, sidecar_sha)
    for cell, ledger in ledgers.items():
        _checked_file(ledger.path, hashes[cell])
    return dict(
        parent=parent, recovery_directory_sha256=_digest(str(root)), recovery_manifest_sha256=manifest_sha,
        recovery_registry_dir=str(reg_dir), recovery_datasets_dir=str(reg_dir.parent),
        recovery_h_ledger_sha256=hashes["H"], recovery_g_ledger_sha256=hashes["G"],
        recovery_h_ledger_id=h["ledger_id"], recovery_g_ledger_id=g["ledger_id"],
        recovery_h_diag_receipt_sha256=h_diag["metadata"]["diag_gate_receipt_sha256"],
        recovery_h_eval_report_sha256=h_exec["metadata"]["report_sha256"],
        recovery_g_adapter_sha256=train["adapter_sha256"], recovery_g_checkpoint_file_sha256=train["checkpoint_file_sha256"],
        recovery_g_stamp_sha256=train["stamp_sha256"], recovery_g_stamp_file_sha256=sidecar_sha,
        recovery_g_train_metadata=train, recovery_g_partial_diag_sha256s=partial,
        recovery_outer_log_sha256=None if synthetic else RUN3_OUTER_LOG_SHA256,
        recovery_outer_log_verified=not synthetic and outer.is_file(), world_size=parent["world_size"], synthetic=synthetic,
        **_amounts(h_recovery_settled_gpu_h=h_spent, g_parent_canary_gpu_h=canary_spent,
                   g_recovery_train_gpu_h=trained, g_recovery_failed_diag_gpu_h=failed,
                   g_prior_settled_gpu_h=canary_spent + trained + failed, g_prior_productive_gpu_h=canary_spent + trained))


def final_eval_wall_allowance(group, stage, prior_wall_seconds, world_size=2):
    if group not in _STAGES or stage not in _STAGES[group]:
        raise ValueError("Stage forbidden in C2b final evaluation")
    caps, spgh = FINAL_EVAL_STAGE_CAPS[group], _seconds_per_gpu_h(world_size)
    key = "per_pass" if group == "post_a0" else stage
    wall = min(caps[key] * spgh, caps["total"] * spgh - _cost(prior_wall_seconds))
    if wall <= ROUTE_C_C2B_MARGIN_SECONDS:
        raise ValueError("Insufficient final evaluation allowance for termination reserve")
    return wall


def _settlement(chain, key):
    """Keep repeating wall/spgh decimals intact across the JSON float projection."""
    if key + "_exact" not in chain:
        return recovery._parent_amount(chain, key)
    try:
        exact = _cost(Decimal(chain[key + "_exact"]))
        if _cost(chain[key]) != _cost(float(exact)):
            raise ValueError("Inconsistent recovery settlement")
        return exact
    except (InvalidOperation, KeyError, TypeError) as exc:
        raise ValueError("Missing or invalid recovery settlement") from exc


def _lifetime_accounting(chain, g_spent):
    parent = chain.get("parent")
    if not isinstance(parent, dict):
        raise ValueError("Missing Run-2 H settlements")
    settled = recovery._parent_amount(parent, "h_parent_settled_gpu_h")
    incident = recovery._parent_amount(parent, "h_parent_failed_diag_gpu_h")
    if incident > settled:
        raise ValueError("Invalid parent H incident charge")
    h_spent = _settlement(chain, "h_recovery_settled_gpu_h")
    h = dict(post_checkpoint_incident_classification=recovery.POST_CHECKPOINT_INCIDENT_CLASSIFICATION,
             **_amounts(h_parent_settled_gpu_h=settled, h_parent_failed_diag_gpu_h=incident,
                        h_recovery_spent_gpu_h=h_spent, h_lifetime_settled_gpu_h=settled + h_spent,
                        h_productive_settled_gpu_h=settled - incident + h_spent))

    canary_spent = _settlement(chain, "g_parent_canary_gpu_h")
    train = _settlement(chain, "g_recovery_train_gpu_h")
    failed = _settlement(chain, "g_recovery_failed_diag_gpu_h")
    prior_productive = canary_spent + train
    prior = prior_productive + failed
    for key, amount in (("g_prior_productive_gpu_h", prior_productive), ("g_prior_settled_gpu_h", prior)):
        if key in chain and _settlement(chain, key) != amount:
            raise ValueError("Inconsistent prior G settlements")
    if prior + g_spent > _G_LIFETIME_LIMIT or prior_productive + g_spent > _G_PRODUCTIVE_LIMIT:
        raise ValueError("Amended G individual subcap exceeded")
    g = dict(post_checkpoint_g_diag_incident_classification=POST_CHECKPOINT_G_DIAG_INCIDENT_CLASSIFICATION,
             g_individual_subcap_amended=True,
             **_amounts(g_parent_canary_gpu_h=canary_spent, g_recovery_train_gpu_h=train,
                        g_recovery_failed_diag_gpu_h=failed, g_final_eval_spent_gpu_h=g_spent,
                        g_lifetime_settled_gpu_h=prior + g_spent,
                        g_productive_settled_gpu_h=prior_productive + g_spent,
                        original_g_individual_cap_gpu_h=Decimal("3.95")))
    return h, g


def _settled_seconds(group, state, world_size):
    if (not isinstance(state, dict) or not isinstance(state.get("events"), list)
            or state.get("world_size", world_size) != world_size):
        raise ValueError("Missing or inconsistent final evaluation budget evidence")
    wall = validation = Decimal(0)
    for index, event in enumerate(state["events"]):
        if (not isinstance(event, dict) or event.get("world_size", world_size) != world_size
                or event.get("status", "completed") not in ("completed", "failed")):
            raise ValueError("Unsettled or inconsistent final evaluation event")
        elapsed = _cost(event.get("wall_seconds"))
        if (index >= len(_STAGES[group]) or event.get("stage") != _STAGES[group][index]
                or elapsed > final_eval_wall_allowance(group, event["stage"], wall, world_size)):
            raise ValueError("Invalid final evaluation stage order or allowance")
        wall += elapsed
        validation += _validation_seconds(event)
    if "total_spent" in state and state["total_spent"] != float(wall / _seconds_per_gpu_h(world_size)):
        raise ValueError("Inconsistent settled final evaluation amount")
    return wall, validation


def verify_c2b_final_eval_budget(*, chain_binding, g_state, post_a0_state, world_size=2,
                                 pending_allowance_seconds=0, pending_validation_seconds=0,
                                 pre_reservation_validation_seconds=None, continuous_allocation_seconds=None,
                                 prior_debit_gpu_h=IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H):
    """Charge both incidents and the greater of continuous and ledger-derived Run-4 time."""
    prior = _cost(prior_debit_gpu_h)
    if prior != IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H:
        raise ValueError("Incorrect immutable three-run prior debit")
    spgh = _seconds_per_gpu_h(world_size)
    if not isinstance(chain_binding, dict) or chain_binding.get("world_size") != world_size:
        raise ValueError("Final evaluation world size differs from recovery chain")
    g_wall, validation = _settled_seconds("G", g_state, world_size)
    post_wall, post_validation = _settled_seconds("post_a0", post_a0_state, world_size)
    validation += post_validation
    if pre_reservation_validation_seconds is not None and _cost(pre_reservation_validation_seconds) != validation:
        raise ValueError("Validation time differs from final evaluation reports")
    validation += _cost(pending_validation_seconds)
    wall = g_wall + post_wall + _cost(pending_allowance_seconds)
    allocation = wall + validation
    if continuous_allocation_seconds is not None:
        try:
            interval = Decimal(str(continuous_allocation_seconds))
        except InvalidOperation as exc:
            raise ValueError("Invalid continuous final evaluation allocation") from exc
        allocation = max(allocation, _cost(interval))
    if allocation > FINAL_EVAL_STAGE_CAPS["max_continuous_outer_wall_seconds"]:
        raise ValueError("Continuous final evaluation allocation exceeds 4500 seconds")
    if allocation > FINAL_EVAL_STAGE_CAPS["final_eval_total"] * spgh:
        raise ValueError("Final evaluation cap exceeded (2.50 GPU-h)")
    if allocation > (AMENDED_C2B_HARD_CAP_GPU_H - prior) * spgh:
        raise ValueError("Combined C2b cap exceeded (9.4000 GPU-h)")
    ceiling = AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H
    if allocation > (ceiling - _ROUTE_B_C_PRIOR - prior) * spgh:
        raise ValueError("Cumulative Route B+C ceiling exceeded (48.6000 GPU-h)")
    total = prior + allocation / spgh
    cumulative = _ROUTE_B_C_PRIOR + total
    h, g = _lifetime_accounting(chain_binding, g_wall / spgh)
    return dict(
        within_campaign_cap=True, within_revised_ceiling=True, h_lifetime_accounting=h, g_lifetime_accounting=g,
        **_amounts(prior_debit_gpu_h=prior, final_eval_spent=wall / spgh, total_c2b_spent=total,
                   final_eval_allocation_seconds=allocation, final_eval_allocation_gpu_h=allocation / spgh,
                   pre_reservation_validation_seconds=validation, pre_reservation_validation_gpu_h=validation / spgh,
                   cumulative_with_residual_and_val=cumulative, remaining_ceiling_margin_gpu_h=ceiling - cumulative,
                   remaining_campaign_cap_gpu_h=AMENDED_C2B_HARD_CAP_GPU_H - total,
                   evaluation_only_amendment_gpu_h=EVALUATION_ONLY_AMENDMENT_GPU_H,
                   amended_c2b_hard_cap_gpu_h=AMENDED_C2B_HARD_CAP_GPU_H, amended_cumulative_ceiling_gpu_h=ceiling))


def _manifest(chain):
    return dict(
        protocol=ROUTE_C_C2B_FINAL_EVAL_PROTOCOL, chain_binding=chain,
        implementation_files_sha256=current_c2b_final_eval_implementation_files_sha256(),
        commands=list(_COMMANDS), allowed_stages={k: list(v) for k, v in _STAGES.items()},
        caps=json.loads(json.dumps(FINAL_EVAL_STAGE_CAPS, default=str)),
        prior_debit_gpu_h=str(IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H),
        run1_outer_log_sha256=protocol.ARCHIVED_C2B_CAP_STOP_OUTER_LOG_SHA256,
        run2_outer_log_sha256=recovery.PARENT_OUTER_LOG_SHA256, run3_outer_log_sha256=RUN3_OUTER_LOG_SHA256,
        post_checkpoint_incident_classification=recovery.POST_CHECKPOINT_INCIDENT_CLASSIFICATION,
        post_checkpoint_g_diag_incident_classification=POST_CHECKPOINT_G_DIAG_INCIDENT_CLASSIFICATION,
        evaluation_only_amendment_gpu_h=str(EVALUATION_ONLY_AMENDMENT_GPU_H),
        amended_c2b_hard_cap_gpu_h=str(AMENDED_C2B_HARD_CAP_GPU_H),
        amended_cumulative_ceiling_gpu_h=str(AMENDED_CUMULATIVE_ROUTE_B_C_CEILING_GPU_H),
        g_individual_subcap_amended=True, original_g_individual_cap_gpu_h="3.95",
        g_lifetime_limit_gpu_h=str(_G_LIFETIME_LIMIT), g_productive_limit_gpu_h=str(_G_PRODUCTIVE_LIMIT))


def _directories(parent_dir, recovery_dir, out_dir):
    parent, recovered = _separate(parent_dir, recovery_dir)
    _, out = _separate(parent, out_dir)
    _separate(recovered, out)
    return parent, recovered, out


def _no_checkpoints(out):
    if (out / "models").is_symlink():
        raise ValueError("Linked final evaluation model directory")
    _absent(out / "models" / "H_c2b", out / "models" / "G_c2b")


class RouteCC2bFinalEvalRegistry(recovery.RouteCC2bRecoveryRegistry):
    """Use the recovery claim and settlement format with a separate four-slot registry."""

    def __init__(self, *, datasets_dir, parent_dir, recovery_dir, out_dir, chain_binding,
                 synthetic=False, final_eval_registry_dir=None):
        if final_eval_registry_dir is not None and synthetic is not True:
            raise ValueError("Production final evaluation registry cannot be overridden")
        parent, recovered, out = _directories(parent_dir, recovery_dir, out_dir)
        chain = chain_binding
        datasets = _canonical(datasets_dir)
        anchored_datasets = _canonical(chain["recovery_datasets_dir"])
        if (not synthetic or final_eval_registry_dir is None) and datasets != anchored_datasets:
            raise ValueError("Final evaluation must use the authenticated Run-3 datasets directory "
                             "and anchored registry")
        directory = _canonical(datasets / ".c2b_final_eval_registry" if final_eval_registry_dir is None
                               else final_eval_registry_dir)
        for path in (parent, recovered, out, datasets / ".c2b_campaign_registry", datasets / ".c2b_recovery_registry"):
            _separate(path, directory)
        for name in (".c2b_campaign_registry", ".c2b_recovery_registry"):
            _separate(datasets / name, out)
        if (type(synthetic) is not bool or chain["synthetic"] is not synthetic
                or chain["parent"]["synthetic"] is not synthetic
                or chain["parent"]["parent_directory_sha256"] != _digest(str(parent))
                or chain["recovery_directory_sha256"] != _digest(str(recovered))):
            raise ValueError("Registry differs from immutable run directories or mode")
        self.identity = {k: chain["parent"][k] for k in recovery._IDENTITY}
        self.identity.update({k: chain[k] for k in ("recovery_manifest_sha256", "recovery_h_ledger_sha256",
                                                    "recovery_g_ledger_sha256", "recovery_g_adapter_sha256")})
        name = f"final_eval_{_digest(self.identity)}.json"
        _CampaignLog.__init__(self, directory / name, name, ())
        self.marker_paths["bound"] = self.path.with_suffix(".bound")
        self.out_dir = out
        self.manifest_path = out / _MANIFEST
        self.release = _manifest(chain)
        self.binding = dict(chain_identity=self.identity, parent_dir=str(parent), recovery_dir=str(recovered),
                            out_dir=str(out), registry_dir=str(directory), datasets_dir=str(datasets),
                            final_eval_manifest_sha256=_digest(self.release))
        self._check_paths()

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            for group, stages in _STAGES.items():
                for stage in stages:
                    marker = self._claim_path(group, stage)
                    _absent(marker, marker.with_suffix(".settled"))
            return None
        record = _read_record(self.path)
        state = {k: v for k, v in record.items() if k != "registry_sha256"}
        _expect(state, self.binding)
        ids = state.get("child_ledger_ids")
        if (record.get("registry_sha256") != _digest(state) or not isinstance(ids, dict) or set(ids) != set(_STAGES)
                or not all(isinstance(uid, str) and len(uid) == 32 for uid in ids.values())
                or len(set(ids.values())) != len(_STAGES) or type(state.get("launch_ns")) is not int
                or set(state) != {*self.binding, "child_ledger_ids", "launch_ns"}):
            raise ValueError("Corrupt single-use final evaluation registry")
        self._validate_markers({"bound": state})
        _checked_file(self.manifest_path)
        if _digest(_read_record(self.manifest_path)) != _digest(dict(self.release, registry=record)):
            raise ValueError("Changed final evaluation manifest")
        latest = state["launch_ns"]
        for group, stages in _STAGES.items():
            for stage in stages:
                path = self._claim_path(group, stage).with_suffix(".settled")
                if path.exists() or path.is_symlink():
                    settled = self._read_settlement(path)["last_settled_ns"]
                    if settled < latest:
                        raise ValueError("Final evaluation settlement clock moved backwards")
                    latest = settled
        return dict(record, last_settled_ns=latest)

    @contextmanager
    def locked(self, *, launch_ns=None):
        with self._locked():
            record = self.read()
            if record is None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                if any(self.out_dir.iterdir()):
                    raise ValueError("Final evaluation requires a fresh output directory")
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
        for group, stages in _STAGES.items():
            state = states[group]
            if state["ledger_id"] != self.state["child_ledger_ids"][group]:
                raise ValueError("Changed registered final evaluation ledger")
            for index, stage in enumerate(stages):
                marker = self._claim_path(group, stage)
                if index < len(state["events"]):
                    _checked_file(marker)
                    if _read_record(marker) != self._claim(group, stage):
                        raise ValueError("Changed final evaluation slot claim")
                else:
                    _absent(marker, marker.with_suffix(".settled"))
        if states["post_a0"]["events"] and len(states["G"]["events"]) != len(_STAGES["G"]):
            raise ValueError("Finish G execution before post-A0")

    def reserve(self, group, stage, ticket):
        if group not in _STAGES or stage not in _STAGES[group]:
            raise ValueError("Forbidden final evaluation slot")
        slots = [(g, s) for g, stages in _STAGES.items() for s in stages]
        for previous in slots[:slots.index((group, stage))]:
            path = self._claim_path(*previous)
            _expect(self._read_settlement(path.with_suffix(".settled")), self._claim(*previous))
        _absent(self._claim_path(group, stage))
        super().reserve(group, stage, ticket)


def _campaign_fields(chain):
    return dict(synthetic=chain["synthetic"], world_size=chain["world_size"],
                cpu_certificate_sha256=chain["parent"]["parent_cpu_certificate_sha256"],
                implementation_files_sha256=current_c2b_final_eval_implementation_files_sha256(),
                final_eval_protocol=ROUTE_C_C2B_FINAL_EVAL_PROTOCOL, chain_binding_sha256=_digest(chain),
                final_eval_manifest_sha256=_digest(_manifest(chain)), **c2b._ZERO)


def _cell_binding(chain):
    fields = recovery._cell_binding(chain["parent"], "G")
    fields.update(_campaign_fields(chain), stage_caps={k: float(v) for k, v in FINAL_EVAL_STAGE_CAPS["G"].items()})
    return fields


def _post_fields(chain, cell):
    return dict(recovery._post_fields(chain["parent"], cell), **_campaign_fields(chain))


def _adapter(chain, cell):
    return chain["parent"]["parent_h_adapter_sha256"] if cell == "H" else chain["recovery_g_adapter_sha256"]


class _FinalEvalLedger(recovery._RecoveryLedger):
    """Keep recovery's reservation markers, settlement replay and private file checks."""

    def __init__(self, path, group, chain_binding, synthetic, ledger_id):
        if type(synthetic) is not bool or synthetic is not chain_binding["synthetic"]:
            raise ValueError("Inconsistent final evaluation mode")
        self.chain = deepcopy(chain_binding)
        self.parent = self.chain["parent"]
        self.group, self.synthetic, self.uid = group, synthetic, ledger_id
        self.stage_caps = FINAL_EVAL_STAGE_CAPS[group]
        self.caps = {k: float(v) for k, v in self.stage_caps.items()}
        self.fields = _campaign_fields(self.chain)
        self.spgh = _seconds_per_gpu_h(self.fields["world_size"])
        name = final_eval_filename(group, "gpu_hours.json")
        _CampaignLog.__init__(self, path, name, _STAGES[group])
        if self.path.name != name:
            raise ValueError("Expected the dedicated final evaluation ledger filename")
        self.key_path = self.path.with_name(final_eval_filename(group, "receipt_key.hex"))

    def _check_destination(self):
        protected = {self.parent["parent_directory_sha256"], self.chain["recovery_directory_sha256"]}
        if any(_digest(str(path)) in protected for path in self.path.resolve().parents):
            raise ValueError("Cannot write inside either read-only parent or recovery directory")

    def _locked(self):
        self._check_destination()
        return super()._locked()

    def _reservation(self, uid, stage, events, validation, adapter):
        stages = _STAGES[self.group]
        if (len(events) >= len(stages) or stage != stages[len(events)]
                or any(e["status"] != "completed" for e in events)):
            raise ValueError("Forbidden, repeated, failed or out-of-order final evaluation stage")
        protocol._duration(validation)
        prior = sum((_cost(e["wall_seconds"]) for e in events), Decimal(0))
        size = self.fields["world_size"]
        allowance = final_eval_wall_allowance(self.group, stage, prior, size)
        if self.group == "G":
            # Keep all raw prior digits even when a nine-place individual
            # ceiling tightens the nominal G allowance by a subsecond amount.
            lifetime = _G_LIFETIME_LIMIT - _settlement(self.chain, "g_prior_settled_gpu_h")
            productive = _G_PRODUCTIVE_LIMIT - _settlement(self.chain, "g_prior_productive_gpu_h")
            allowance = min(allowance, min(lifetime, productive) * self.spgh - prior)
            if allowance <= ROUTE_C_C2B_MARGIN_SECONDS:
                raise ValueError("Amended G individual subcap exhausted")
        event = dict(ledger_id=uid, stage=stage, status="reserved", world_size=size,
                     pre_reservation_validation_seconds=validation, prior_gpu_hours=float(prior / self.spgh),
                     wall_allowance=float(allowance), wall_allowance_exact=str(allowance),
                     gpu_hours=float(allowance / self.spgh))
        if self.group == "post_a0":
            cell = stage[-1]
            if adapter != _adapter(self.chain, cell):
                raise ValueError("Incorrect frozen post-A0 adapter")
            event.update(self.fields, cell=cell, phase="post_c2b", adapter_sha256=adapter)
        return event

    def _completion(self, event, prior, metadata):
        # Recovery's G completion validator expects the training event first.
        # Supply the authenticated Run-3 metadata without adding a Run-4 event.
        if self.group == "G":
            prior = [dict(metadata=self.chain["recovery_g_train_metadata"])]
        super()._completion(event, prior, metadata)

    def _snapshot(self, uid, events):
        state, markers = super()._snapshot(uid, events)
        state.pop("ledger_sha256")
        state["protocol"] = ROUTE_C_C2B_FINAL_EVAL_PROTOCOL
        return dict(state, ledger_sha256=_digest(state)), markers

    @contextmanager
    def stage(self, stage, *, world_size=2, prior_gpu_hours=0., preflight=None, adapter_sha256=None,
              pre_reservation_validation_seconds=0., outer_deadline=None):
        if (stage not in _STAGES[self.group] or self.spgh != _seconds_per_gpu_h(world_size)
                or (self.group == "G" and adapter_sha256 is not None)):
            raise ValueError("Forbidden final evaluation stage or launch binding")
        with self._locked():
            state = self.verify_no_overruns()
            events, uid = state["events"], state["ledger_id"]
            if _cost(prior_gpu_hours) not in (0, _cost(state["total_spent"])):
                raise ValueError("Final evaluation prior differs from ledger")
            event = self._reservation(uid, stage, events, pre_reservation_validation_seconds, adapter_sha256)
            ticket = dict(deepcopy(event), remaining=event["gpu_hours"])
            if self.group == "G":
                ticket.update(cell="G", train_metadata=deepcopy(self.chain["recovery_g_train_metadata"]))
                if stage == "exec_eval":
                    ticket["diag_eval_metadata"] = deepcopy(events[-1]["metadata"])
                    self.verify_receipt(ticket)
            else:
                self._require_execution()
            if preflight is not None:
                elapsed = preflight(deepcopy(ticket))
                if elapsed is not None:
                    protocol._duration(elapsed)
                    ticket[_VALIDATION] = event[_VALIDATION] = max(elapsed, event[_VALIDATION])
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
                    raise ValueError("Final evaluation reservation changed during execution")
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
                    raise TimeoutError("C2b final evaluation allowance exhausted")


class RouteCC2bFinalEvalCellLedger(_FinalEvalLedger):
    def __init__(self, path=None, *, cell="G", chain_binding, synthetic=False, require_g1_pass=False, ledger_id=None):
        if cell != "G":
            raise ValueError("H diagnostic and execution are complete")
        _check_comparative_policy(synthetic, require_g1_pass)
        self.cell, self.require_g1_pass = cell, require_g1_pass
        super().__init__(path, cell, chain_binding, synthetic, ledger_id)
        self.receipt_path = self.path.with_name(final_eval_filename(cell, "diag_gate_receipt.json"))
        self.reader_key = self.path.with_name(c2b_filename(cell, "receipt_key.hex"))
        self.reader_receipt = c2b._artifact(self.path.parent, cell, "diag_gate_receipt")

    def _keys(self, *, create=False):
        if create:
            self._check_destination()
        recovery.RouteCC2bRecoveryCellLedger._keys(self, create=create)

    def verify_receipt(self, ticket):
        self._keys()
        meta = ticket["diag_eval_metadata"]
        digest = meta["diag_gate_receipt_sha256"]
        for path in (self.receipt_path, self.reader_receipt):
            _checked_file(path, digest)
        receipt = _read_record(self.receipt_path, digest)
        _expect(receipt, dict(_cell_binding(self.chain), protocol=ROUTE_C_C2B_PROTOCOL, stage="diag_eval",
                              ledger_id=ticket["ledger_id"], integrity_errors=0, diag_completed=True,
                              adapter_sha256=_adapter(self.chain, "G"), c2_g1_passed=meta["c2_g1_passed"]))
        _expect(receipt.get("partial_reproducibility_check"),
                dict(passed=True, total_prompts_checked=sum(_G_PARTIAL.values()), mismatches=0,
                     recovery_file_sha256s=self.chain["recovery_g_partial_diag_sha256s"]))
        _check_hardware(receipt, self.parent)
        protocol.verify_c2b_diag_nvml(receipt, meta, self.synthetic)
        if (not verify_c2b_diag_receipt(receipt, self.key_path)
                or receipt["c2_g1"]["passed"] is not meta["c2_g1_passed"]
                or (self.require_g1_pass and not meta["c2_g1_passed"])):
            raise ValueError("Final diagnostic receipt does not authorize execution")
        return receipt


class RouteCC2bFinalEvalPostA0Ledger(_FinalEvalLedger):
    filename = final_eval_filename("post_a0", "gpu_hours.json")

    def __init__(self, path=None, *, chain_binding, synthetic=False, ledger_id=None):
        super().__init__(path, "post_a0", chain_binding, synthetic, ledger_id)

    def _require_execution(self):
        path = self.path.with_name(final_eval_filename("G", "gpu_hours.json"))
        ledger = RouteCC2bFinalEvalCellLedger(path, chain_binding=self.chain, synthetic=self.synthetic)
        state = ledger.verify_no_overruns()
        if len(state["events"]) != len(_STAGES["G"]):
            raise ValueError("Finish G diagnostics and execution before post-A0")

    def _keys(self, *, create=False):
        if create:
            self._check_destination()
            _absent(self.key_path)
            _create_receipt_key(self.key_path)
        key = _read_receipt_key(self.key_path)
        if key == _read_receipt_key(self.path.with_name(final_eval_filename("G", "receipt_key.hex"))):
            raise ValueError("Post-A0 requires an independent signing key")


def _ledgers(out, chain, ids, require_g1_pass=False):
    common = dict(chain_binding=chain, synthetic=chain["synthetic"])
    g = RouteCC2bFinalEvalCellLedger(out / final_eval_filename("G", "gpu_hours.json"), ledger_id=ids["G"],
                                     require_g1_pass=require_g1_pass, **common)
    post = RouteCC2bFinalEvalPostA0Ledger(out / RouteCC2bFinalEvalPostA0Ledger.filename,
                                         ledger_id=ids["post_a0"], **common)
    return dict(G=g, post_a0=post)


def _states(registry, ledgers, *, complete=False):
    states = {group: ledger.verify_no_overruns() for group, ledger in ledgers.items()}
    registry.reconcile(states)
    if complete and any(len(states[k]["events"]) != len(stages) for k, stages in _STAGES.items()):
        raise ValueError("Final evaluation requires G diagnostics, execution and both post-A0 screens")
    return states


def _telemetry_sample(nvml, handle):
    def read(symbol, *args, counter=ctypes.c_uint):
        value = counter()
        try:
            nvml.call(symbol, handle, *args, ctypes.byref(value))
        except Exception:
            # Optional NVML counters vary by driver and card.
            return None
        return value.value

    power = read("nvmlDeviceGetPowerUsage")
    return dict(temp_c=read("nvmlDeviceGetTemperature", 0), sm_clock_mhz=read("nvmlDeviceGetClockInfo", 1),
                power_w=None if power is None else power / 1000,
                throttle=read("nvmlDeviceGetCurrentClocksThrottleReasons", counter=ctypes.c_ulonglong))


def _telemetry_summary(rows):
    reasons = sorted({row["throttle"] for row in rows if row["throttle"] is not None})
    summary = dict(samples=len(rows), throttle_reasons_seen=reasons or None)
    for name in ("temp_c", "sm_clock_mhz", "power_w"):
        values = [row[name] for row in rows if row[name] is not None]
        for key, reduce in (("min", min), ("mean", fmean), ("max", max)):
            summary[name + "_" + key] = reduce(values) if values else None
    return summary


@contextmanager
def _monitor_with_telemetry(parent, hardware):
    """Keep mandatory peak and compute checks independent of optional sensors."""
    with recovery._monitor(parent, hardware):
        if parent["synthetic"]:
            yield
            return
        rank = training.rank()
        uuid = parent["parent_gpu_uuids"][rank]
        stop, rows = threading.Event(), []

        def poll():
            try:
                with canary._NVML() as nvml:
                    handle = recovery._rank_handle(nvml, uuid)
                    while True:
                        rows.append(_telemetry_sample(nvml, handle))
                        if stop.wait(1.):
                            break
            except Exception:
                # Sensor access may be unavailable even on an admitted device.
                return

        sampler = threading.Thread(target=poll, daemon=True)
        succeeded = False
        sampler.start()
        try:
            yield
            succeeded = True
        finally:
            stop.set()
            sampler.join()
            local_summary = _telemetry_summary(rows)
            diagnostic = dict(rank=rank, succeeded=succeeded, **local_summary)
            print("[final_eval nvml_telemetry] " + json.dumps(diagnostic, separators=(",", ":")),
                  file=sys.stderr, flush=True)
            if succeeded:
                gathered = training.gather(rows)
                hardware["nvml_telemetry"] = dict(_telemetry_summary([row for group in gathered for row in group]),
                                                  by_rank=[_telemetry_summary(group) for group in gathered])


def _checkpoint(cell, parent_dir, recovery_dir, chain):
    if cell == "H":
        return recovery._checkpoint("H", parent_dir, recovery_dir, chain["parent"], None)
    directory = recovery_dir / "models" / "G_c2b"
    path = directory / "xpsr96_adapter.json"
    _checked_file(path, chain["recovery_g_stamp_file_sha256"])
    _checked_file(directory / "adapter.pt", chain["recovery_g_checkpoint_file_sha256"])
    stamp = _read_record(path, chain["recovery_g_stamp_file_sha256"])
    if (_digest(stamp) != chain["recovery_g_stamp_sha256"]
            or stamp["adapter_sha256"] != chain["recovery_g_adapter_sha256"]
            or stamp["ledger_id"] != chain["recovery_g_ledger_id"]):
        raise ValueError("Changed frozen G checkpoint")
    return directory / "adapter.pt", stamp


def _compare_g(scores, recovery_dir, chain):
    check = verify_g_partial_diag_reproducibility(scores, recovery_dir, synthetic=chain["synthetic"])
    if check["recovery_file_sha256s"] != chain["recovery_g_partial_diag_sha256s"]:
        raise ValueError("Preserved G partial evidence changed during replay")
    return check


def _g_diagnostic_evidence(recovery_dir, out, ledger, ticket):
    receipt = ledger.verify_receipt(ticket)
    for name in c2._DIAGNOSTICS:
        if not c2b._independent(c2b._artifact(out, "G", name + "_eval")):
            raise ValueError("Missing independent G diagnostic bank")
    checked, scores = c2b._read_diagnostics(out, ticket, _cell_binding(ledger.chain))
    check = _compare_g(scores, recovery_dir, ledger.chain)
    if checked != receipt or _digest(receipt["partial_reproducibility_check"]) != _digest(check):
        raise ValueError("Signed G partial reproducibility check differs from replay")
    return receipt, scores


def _budget_inputs(chain, states):
    return dict(chain_binding=chain, g_state=states["G"], post_a0_state=states["post_a0"],
                world_size=chain["world_size"])


def _outer_deadline(registry, chain):
    now = time.time_ns()
    if now < registry.state["last_settled_ns"]:
        raise ValueError("Final evaluation clock moved backwards")
    elapsed = Decimal(now - registry.state["launch_ns"]) / 1_000_000_000
    spgh = _seconds_per_gpu_h(chain["world_size"])
    remaining = min(Decimal(FINAL_EVAL_STAGE_CAPS["max_continuous_outer_wall_seconds"]),
                    FINAL_EVAL_STAGE_CAPS["final_eval_total"] * spgh) - elapsed
    if remaining <= ROUTE_C_C2B_MARGIN_SECONDS:
        raise TimeoutError("Final evaluation allocation exhausted")
    return time.perf_counter() + float(remaining)


@contextmanager
def _reservation(stage, cell, chain, parent_dir, recovery_dir, out, registry, start, require_g1_pass):
    post = stage == "post_c2b"
    group, slot = ("post_a0", f"post_c2b_{cell}") if post else ("G", stage)
    validation = c2b._agree((chain, registry.binding, cell, slot, require_g1_pass), start)
    validation_start = min(start, time.perf_counter() - validation)
    with ExitStack() as locks:
        with training.sync_errors():
            if training.rank() == 0:
                if stage != "diag_eval" and registry.read() is None:
                    raise ValueError("Final evaluation must begin with G diagnostics")
                launch_ns = time.time_ns() - math.ceil((time.perf_counter() - validation_start) * 1e9)
                locks.enter_context(registry.locked(launch_ns=launch_ns))
        with training.sync_errors():
            registry.state = registry.read()
            ledgers = _ledgers(out, chain, registry.state["child_ledger_ids"], require_g1_pass)
            states = _states(registry, ledgers)
            registry.verify_settlements(states)
            ledger = ledgers[group]
            _no_checkpoints(out)
            if post and len(states["G"]["events"]) != len(_STAGES["G"]):
                raise ValueError("Finish G diagnostics and execution before post-A0")
            checkpoint = _checkpoint(cell, parent_dir, recovery_dir, chain)
            sources = dict(pre_reservation_validation_seconds=validation)
            if post:
                sources["adapter_sha256"] = checkpoint[1]["adapter_sha256"]
            if not chain["synthetic"]:
                sources["outer_deadline"] = _outer_deadline(registry, chain)

        def preflight(ticket):
            if registry.read() != registry.state or _states(registry, ledgers) != states:
                raise ValueError("Final evaluation ledgers changed before reservation")
            _no_checkpoints(out)
            if post:
                _absent(c2b._artifact(out, cell, "a0_post_c2b_report"))
                ledgers["G"]._keys()
            else:
                c2b._check_outputs(out, out / "models" / "G_c2b", stage, cell)
                if stage == "diag_eval":
                    _absent(ledger.receipt_path)
                else:
                    receipt, _ = _g_diagnostic_evidence(recovery_dir, out, ledger, ticket)
                    c2b._report_seconds(receipt, states["G"]["events"][0])
            if _checkpoint(cell, parent_dir, recovery_dir, chain) != checkpoint:
                raise ValueError("Frozen checkpoint changed during validation")
            elapsed = time.perf_counter() - validation_start
            verify_c2b_final_eval_budget(**_budget_inputs(chain, states), pending_validation_seconds=elapsed,
                                         pending_allowance_seconds=Decimal(ticket["wall_allowance_exact"]))
            registry.reserve(group, slot, ticket)
            return elapsed

        with c2._budget(ledger, slot, 0., sources, preflight, world_size=chain["world_size"]) as ticket:
            yield ledger, ticket, checkpoint
        with training.sync_errors():
            if training.rank() == 0:
                registry.settle(ledger, slot)
                if not chain["synthetic"]:
                    settled = registry.state["last_settled_ns"] - registry.state["launch_ns"]
                    verify_c2b_final_eval_budget(**_budget_inputs(chain, _states(registry, ledgers)),
                                                 continuous_allocation_seconds=Decimal(settled) / 1_000_000_000)


def _run(stage, *, cell, parent_dir, recovery_dir, out_dir, datasets_dir, parent_ledger, model, bundle,
         synthetic, require_g1_pass, final_eval_registry_dir, _launch_start):
    start = time.perf_counter()
    if _launch_start is not None:
        start = min(start, _launch_start)
    post = stage == "post_c2b"
    with training.sync_errors():
        _check_comparative_policy(synthetic, require_g1_pass)
        parent_dir, recovery_dir, out = _directories(parent_dir, recovery_dir, out_dir)
        datasets_dir = _canonical(datasets_dir)
        size = c2b._check_launch(cell, synthetic, bundle, model)
        chain = authenticate_recovery_chain(parent_dir, recovery_dir, synthetic=synthetic)
        parent = chain["parent"]
        registry = RouteCC2bFinalEvalRegistry(
            datasets_dir=datasets_dir, parent_dir=parent_dir, recovery_dir=recovery_dir, out_dir=out,
            chain_binding=chain, synthetic=synthetic, final_eval_registry_dir=final_eval_registry_dir)
        banks, cert, digest = c2b._checked_banks(datasets_dir, cell, "a0" if post else stage, synthetic=synthetic)
        if (size != chain["world_size"] or digest != parent["parent_cpu_certificate_sha256"]
                or _digest(recovery._recipe(cell, cert["cells"][cell])) != _digest(parent["recipes"][cell])):
            raise ValueError("Final evaluation differs from Run-2 certificate or world size")
        if not synthetic:
            with canary._NVML() as nvml:
                handle = recovery._rank_handle(nvml, parent["parent_gpu_uuids"][training.rank()])
                recovery._check_compute_processes(nvml, handle)
        if not post:
            binding = _cell_binding(chain)
            parent_ledger = _path(parent_ledger)
            if not c2b._independent(parent_ledger):
                raise ValueError("Expected independent Route B parent")
            _, sources = c2._source_event(cell, parent_ledger, synthetic)
            _expect(binding, sources)

    with _reservation(stage, cell, chain, parent_dir, recovery_dir, out, registry, start, require_g1_pass) as launch:
        ledger, ticket, (tensor_path, stamp) = launch
        if post:
            datasets = parent["recipes"][cell]["dataset_sha256s"]
            report = dict(_post_fields(chain, cell), stage="a0", phase="post_c2b",
                          adapter_stamp_sha256=_digest(stamp), training_ledger_id=stamp["ledger_id"],
                          dataset_sha256s={k: datasets[k] for k in c2b.data._A0})
        else:
            report = dict(binding, stage=stage, protocol=ROUTE_C_C2B_PROTOCOL)
        report.update(ledger_id=ticket["ledger_id"], pre_reservation_validation_seconds=ticket[_VALIDATION],
                      adapter_sha256=_adapter(chain, cell))
        hardware = {}
        with _monitor_with_telemetry(parent, hardware):
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=c2b.SCHEDULE["precision"])
            report["digests"] = bundle.digests
            c2b._verify_weights(bundle, stamp, tensor_path, synthetic)
            c2b._assert_unchanged(bundle, report)
            report["setup_seconds"] = max(training.gather(time.perf_counter() - ticket["start"]))
            with redirect_stdout(sys.stderr):
                if stage == "diag_eval":
                    c2b._diagnostics_c2b(bundle, banks, out, report)
                    with training.sync_errors():
                        scores = {}
                        for name in _G_PARTIAL:
                            path = c2b._artifact(out, cell, name + "_eval")
                            scores[name] = _read_record(path, report["file_sha256s"][path.name])
                        report["partial_reproducibility_check"] = _compare_g(scores, recovery_dir, chain)
                elif stage == "exec_eval":
                    c2b._execution_c2b(bundle, banks, out, report, ticket, binding)
                else:
                    recovery._post_screen(bundle, banks, report)
            c2b._assert_unchanged(bundle, report)
        with training.sync_errors():
            _no_checkpoints(out)
            report.update(hardware)
            if not protocol._eq_int(report["integrity_errors"], 0):
                raise ValueError("Final evaluation integrity stop")
        # The frozen A0 publisher needs just the arm and its local signing key.
        publisher = SimpleNamespace(cell=cell, key_path=ledger.key_path) if post else ledger
        recovery._publish(stage, publisher, report, ticket, out, bundle)
    return c2b._settled(report, ticket)


def run_final_eval_stage(stage, *, cell, parent_dir, recovery_dir, out_dir, datasets_dir, parent_ledger,
                         model=None, bundle=None, synthetic=False, require_g1_pass=False,
                         final_eval_registry_dir=None, _launch_start=None):
    if cell != "G" or stage not in _STAGES["G"]:
        raise ValueError("H is complete and both checkpoints are permanently frozen. Training and canaries are forbidden")
    return _run(stage, cell=cell, parent_dir=parent_dir, recovery_dir=recovery_dir, out_dir=out_dir,
                datasets_dir=datasets_dir, parent_ledger=parent_ledger, model=model, bundle=bundle,
                synthetic=synthetic, require_g1_pass=require_g1_pass, final_eval_registry_dir=final_eval_registry_dir,
                _launch_start=_launch_start)


def run_final_eval_post_a0(*, cell, parent_dir, recovery_dir, out_dir, datasets_dir, model=None, bundle=None,
                           synthetic=False, final_eval_registry_dir=None, _launch_start=None):
    protocol._check_cell(cell)
    return _run("post_c2b", cell=cell, parent_dir=parent_dir, recovery_dir=recovery_dir, out_dir=out_dir,
                datasets_dir=datasets_dir, parent_ledger=None, model=model, bundle=bundle, synthetic=synthetic,
                require_g1_pass=False, final_eval_registry_dir=final_eval_registry_dir, _launch_start=_launch_start)


def _replay_cell(cell, parent_dir, recovery_dir, out, chain, ledgers, states, population):
    """Replay each arm where it was scored. Only Run-4 validation enters the new debit."""
    parent = chain["parent"]
    _, stamp = _checkpoint(cell, parent_dir, recovery_dir, chain)
    if cell == "H":
        directory = recovery_dir
        ledger = _recovery_ledger(directory, cell, parent)
        _checked_file(ledger.path, chain["recovery_h_ledger_sha256"])
        state = ledger.verify_no_overruns()
        binding = recovery._cell_binding(parent, cell)
        ticket = _diag_ticket(state, parent["parent_h_train_metadata"])
        diag, scores = recovery._diagnostic_evidence(parent_dir, directory, ledger, ticket)
    else:
        directory, ledger, state = out, ledgers["G"], states["G"]
        binding = _cell_binding(chain)
        ticket = _diag_ticket(state, chain["recovery_g_train_metadata"])
        diag, scores = _g_diagnostic_evidence(recovery_dir, directory, ledger, ticket)
    _check_hardware(diag, parent)
    _expect(diag, dict(digests=stamp["digests"]))
    diag_seconds = c2b._report_seconds(diag, state["events"][0])
    recovery._replay_summaries(diag, scores, population[0])
    fields, execution, exec_seconds = _execution_report(directory, ledger, state, binding, diag, parent)
    for filename in execution["file_sha256s"]:
        if Path(filename).name != filename or not c2b._independent(directory / filename):
            raise ValueError("Missing or linked execution evidence")
    result = c2b._replay_execution(directory, fields, execution, diag, scores, population)
    metrics = [result[k] for k in ("standard_exec", "reordered_exec", "paid_d2_stress")]
    if (any(s["integrity_errors"] for s in metrics)
            or execution["generated_actor_tokens"] != sum(s["generated_actor_tokens"] for s in [*metrics, *scores.values()])):
        raise ValueError("Inconsistent execution settlement")

    path = c2b._artifact(out, cell, "a0_post_c2b_report")
    if not c2b._independent(path):
        raise ValueError("Missing independent post-A0 report")
    post, validation = c2b._saved_a0(path, "post_c2b", states["post_a0"], _post_fields(chain, cell),
                                     dict(diag, ledger_id=stamp["ledger_id"]), ticket["train_metadata"],
                                     ledgers["post_a0"].key_path)
    _check_hardware(post, parent)
    _expect(post, dict(digests=stamp["digests"], integrity_errors=0))
    if cell == "G":
        validation += diag_seconds + exec_seconds
    inputs = dict(result, c2_g1=diag["c2_g1"], post_a0_discovery=post["discovery"],
                  post_a0_settlement=post["settlement"])
    return inputs, validation, diag["partial_reproducibility_check"]


def _read_final_outer_allocation_log(path):
    """Validate the four launcher completions and hash the exact bytes used for accounting."""
    if not c2b._independent(path):
        raise ValueError("Expected an independent final outer allocation log")
    raw = path.read_bytes()

    def invalid_constant(_):
        raise ValueError("Nonfinite JSON number in final outer allocation log")

    try:
        rows = [json.loads(line, object_pairs_hook=c2b._unique_object, parse_float=Decimal,
                           parse_constant=invalid_constant)
                for line in raw.decode("utf-8").split("\n") if line.strip()]
    except (ValueError, InvalidOperation, RecursionError) as exc:
        raise ValueError("Malformed final outer allocation log") from exc
    expected = (("G", "diag-eval-final"), ("G", "exec-eval-final"),
                ("H", "eval-post-a0-final"), ("G", "eval-post-a0-final"))
    if len(rows) != len(expected):
        raise ValueError("Expected exactly four final outer allocation stages")
    continuous = stage_sum = Decimal(0)
    for row, stage in zip(rows, expected, strict=True):
        if (not isinstance(row, dict) or (row.get("cell"), row.get("command")) != stage
                or not protocol._eq_int(row.get("exit_code"), 0)):
            raise ValueError("Incorrect or unsuccessful final outer allocation stage")
        if ("immutable_prior_debit_gpu_h" in row
                and _cost(row["immutable_prior_debit_gpu_h"]) != IMMUTABLE_THREE_RUN_PRIOR_DEBIT_GPU_H):
            raise ValueError("Incorrect immutable three-run prior debit in final outer allocation log")
        stage_sum += _cost(row.get("outer_wall_seconds"))
        elapsed = _cost(row.get("continuous_wall_since_launch_seconds"))
        if elapsed < continuous:
            raise ValueError("Final outer allocation clock moved backwards")
        continuous = elapsed
    if continuous < stage_sum:
        raise ValueError("Final outer allocation is shorter than the sum of its stages")
    return continuous, sha256(raw).hexdigest(), stage_sum


def evaluate_final_gates(*, cell, parent_dir, recovery_dir, out_dir, outer_allocation_log=None, allow_synthetic=False):
    """Both arms, four completed final slots and both reproducibility checks are mandatory."""
    protocol._check_cell(cell)
    parent_dir, recovery_dir, out = _directories(parent_dir, recovery_dir, out_dir)
    _no_checkpoints(out)
    _checked_file(out / _MANIFEST)
    manifest = _read_record(out / _MANIFEST)
    synthetic = protocol._mapping(manifest.get("chain_binding")).get("synthetic")
    if type(allow_synthetic) is not bool or type(synthetic) is not bool:
        raise ValueError("Invalid final evaluation mode")
    if synthetic and not allow_synthetic:
        raise ValueError("Synthetic final evaluation requires explicit --allow-synthetic")
    outer_path = out / "outer_allocation_log.jsonl"
    if outer_allocation_log is not None:
        outer_path = _path(outer_allocation_log)
    elif not (outer_path.exists() or outer_path.is_symlink()):
        outer_path = None
    if not synthetic and outer_path is None:
        raise ValueError("Production final evaluation verdict requires outer_allocation_log.jsonl")
    chain = authenticate_recovery_chain(parent_dir, recovery_dir, synthetic=synthetic)
    try:
        location = _canonical(manifest["registry"]["registry_dir"])
        registry = RouteCC2bFinalEvalRegistry(
            datasets_dir=manifest["registry"]["datasets_dir"], parent_dir=parent_dir, recovery_dir=recovery_dir,
            out_dir=out, chain_binding=chain, synthetic=synthetic, final_eval_registry_dir=location if synthetic else None)
        registry.state = registry.read()
        if registry.state is None:
            raise ValueError("Missing final evaluation registry")
        ledgers = _ledgers(out, chain, registry.state["child_ledger_ids"])
        states = _states(registry, ledgers, complete=True)
        ledgers["post_a0"]._keys()
        population = c2b._replay_population()
        validation = Decimal(0)
        inputs, checks = {}, {}
        for name in C2B_CELLS:
            inputs[name], elapsed, checks[name] = _replay_cell(
                name, parent_dir, recovery_dir, out, chain, ledgers, states, population)
            validation += elapsed
        if registry.read() != registry.state or states != _states(registry, ledgers, complete=True):
            raise ValueError("Final evaluation campaign changed during replay")
        registry.verify_settlements(states)
        continuous = outer_continuous = outer_sha256 = None
        if outer_path is not None:
            interval_ns = registry.state["last_settled_ns"] - registry.state["launch_ns"]
            registry_continuous = Decimal(interval_ns) / 1_000_000_000
            outer_continuous, outer_sha256, _ = _read_final_outer_allocation_log(outer_path)
            settled = sum(_cost(event["wall_seconds"]) for state in states.values() for event in state["events"])
            if outer_continuous < settled:
                raise ValueError("Final outer allocation is shorter than settled wall time")
            continuous = max(registry_continuous, outer_continuous)
        budget = verify_c2b_final_eval_budget(**_budget_inputs(chain, states),
                                              pre_reservation_validation_seconds=validation,
                                              continuous_allocation_seconds=continuous)
        verdict = evaluate_c2b_exit_gates(cell, **inputs[cell], comparator_g_complete=True if cell == "H" else None)
        return dict(verdict, budget=budget, h_lifetime_accounting=budget["h_lifetime_accounting"],
                    g_lifetime_accounting=budget["g_lifetime_accounting"], partial_reproducibility_checks=checks,
                    outer_allocation_log_sha256=outer_sha256,
                    outer_allocation_seconds=float(outer_continuous) if outer_continuous is not None else None,
                    outer_allocation_seconds_exact=str(outer_continuous) if outer_continuous is not None else None,
                    chain_binding=chain, synthetic=synthetic, production_authorized=not synthetic)
    except (KeyError, TypeError, IndexError, ArithmeticError, OSError, AttributeError) as exc:
        raise ValueError("Invalid final evaluation evidence") from exc


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in _COMMANDS:
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--cell", choices=("G",) if command in _COMMANDS[:2] else C2B_CELLS, required=True)
        for name in ("parent-dir", "recovery-dir", "out-dir"):
            sub.add_argument("--" + name, type=_path, required=True)
        if command == "evaluate-gates-final":
            sub.add_argument("--outer-allocation-log", type=_path, default=None)
            sub.add_argument("--allow-synthetic", action="store_true")
            continue
        sub.add_argument("--model", type=_path, required=True)
        sub.add_argument("--datasets-dir", type=_path, required=True)
        if command != "eval-post-a0-final":
            sub.add_argument("--parent-ledger", type=_path, required=True)
    return parser


def main(argv=None):
    launch_start = time.perf_counter()
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command == "evaluate-gates-final":
        with redirect_stdout(sys.stderr):
            result = evaluate_final_gates(**args)
        if training.rank() == 0:
            print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
        return int(not result["passed"])
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        with redirect_stdout(sys.stderr):
            args["_launch_start"] = launch_start
            if command == "eval-post-a0-final":
                report = run_final_eval_post_a0(**args)
            else:
                report = run_final_eval_stage(command.removesuffix("-final").replace("-", "_"), **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("cell", "stage", "phase", "adapter_sha256", "gpu_hours", *c2b._NVML, "nvml_telemetry",
                        "diag_completed", "c2_g1_passed", "c2_g2", "a0_screen", "partial_reproducibility_check")
                print(json.dumps({k: report[k] for k in keys if k in report},
                                 sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
