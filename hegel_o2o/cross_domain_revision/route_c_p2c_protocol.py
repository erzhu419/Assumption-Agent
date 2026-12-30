"""C3-P2c counterbalanced CHECK curriculum, frozen gates and one-attempt GPU ledger."""

from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, valid_sha256
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_GRAD_DIAG_STEPS, ROUTE_C_C3P2_SCHEDULE, SOURCE_ADAPTER_SHA256,
    SOURCE_PARENT_LEDGER_SHA256, _create_receipt_key, _publish_once, _read_receipt_key,
    _read_record, c3p2_lr_multiplier, evaluate_p2_g1, evaluate_p2_g2, evaluate_p2_g3,
    sign_c3p2_diag_receipt as sign_c3p2c_diag_receipt,
    verify_c3p2_diag_receipt as verify_c3p2c_diag_receipt,
)
from .route_c_p2b_protocol import (
    classify_check_prediction, summarize_p2b_cube_diagnostics, summarize_paired_layout_equivariance,
)


ROUTE_C_C3P2C_PROTOCOL = "xpsr96_route_c_c3p2c_v1"
ROUTE_C_C3P2C_LEDGER_NAME = "xpsr96_route_c_c3p2c_gpu_hours.json"
ROUTE_C_C3P2C_DIAG_GATE_RECEIPT_NAME = "xpsr96_route_c_c3p2c_diag_gate_receipt.json"
ROUTE_C_C3P2C_RECEIPT_KEY_NAME = "xpsr96_route_c_c3p2c_receipt_key.hex"
ROUTE_C_C3P2C_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p2c_train_consumed.json"
ROUTE_C_C3P2C_DIAG_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2c_diag_eval_consumed.json"
ROUTE_C_C3P2C_EXEC_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2c_exec_eval_consumed.json"
ROUTE_C_C3P2C_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c3p2c_cpu_certificate.json"
ROUTE_C_C3P2C_STAGE_CAPS = dict(canary=0.20, train=1.35, diag_eval=0.50, exec_eval=0.95, total=3.00)
ROUTE_C_C3P2C_MARGIN_SECONDS = 30.0
ROUTE_C_C3P2C_NVML_LIMIT_BYTES = 9_500_000_000

EXPECTED_P2C_PLAN_SHA256 = "d159d4d10ceecda4fcdbf4a277c79e1be753deed7950be527d76eb13f1803688"
FROZEN_P2_CPU_CERTIFICATE_SHA256 = "cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285"
FROZEN_P2_EVAL_DATASET_SHA256S = dict(
    train_ref_cubes="413d19fe8c65c6af447e3347eb2cbf84463eb9063daf7c3d10bbe8f972f05f3b",
    standard_val_cubes="271f182c3cc24955cb06806b97a296c6b1ce40d59692a81c1f6fad4793610836",
    reordered_val_cubes="12964d4f0bdd1ac4ff049b0b8aea43646a2ac6c312fec8c53de53a9043d98339",
    val_recovery_probes="359847425b06d44170b3722bd42df078d2a880c93430f7f67c6d74b9e59d0677",
    val_exec_subset="f26e7635f38edb5864cb698faf3ef0f1b06be6c9dd584391f1bbfb521cb04a34",
)

_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic")
_SECONDS_PER_GPU_H = 3600 / PROD_WORLD_SIZE


def current_p2c_implementation_files_sha256():
    """Bind the exact bytes of the eight deployed P2, P2b and P2c modules."""
    directory = Path(__file__).resolve().parent
    files = ("route_c_p2_data.py", "route_c_p2_protocol.py", "route_c_p2_runner.py",
             "route_c_p2b_protocol.py", "route_c_p2b_runner.py",
             "route_c_p2c_data.py", "route_c_p2c_protocol.py", "route_c_p2c_runner.py")
    return {name: sha256((directory / name).read_bytes()).hexdigest() for name in files}


def c3p2c_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h):
    """Preserve the execution reserve even if its projected cost is lower."""
    costs = (canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h)
    if not all(map(_hours, costs)):
        raise ValueError("Invalid C3-P2c projection")
    caps = ROUTE_C_C3P2C_STAGE_CAPS
    # Exact decimal comparisons admit the prospective 0.20 + 1.35 + 0.50 boundary.
    before_exec = sum(Decimal(str(value)) for value in costs[:3])
    total = before_exec + Decimal(str(exec_eval_proj_gpu_h))
    ceiling = Decimal(str(caps["total"]))
    passed = (canary_gpu_h <= caps["canary"] and train_proj_gpu_h <= caps["train"]
              and before_exec <= ceiling - Decimal(str(caps["exec_eval"])) and total <= ceiling)
    return dict(train_proj_gpu_h=train_proj_gpu_h, diag_eval_proj_gpu_h=diag_eval_proj_gpu_h,
                exec_eval_proj_gpu_h=exec_eval_proj_gpu_h, total_proj_gpu_h=float(total), repricing_passed=passed)


def check_c3p2c_budget(stage, prior_gpu_hours, pending=0.):
    """Only evaluations inherit settled underspend. Keep 0.95 GPU-h for execution."""
    if stage not in _STAGES or not _hours(prior_gpu_hours) or not _hours(pending):
        raise ValueError("Invalid C3-P2c GPU-hour reservation")
    caps = ROUTE_C_C3P2C_STAGE_CAPS
    remaining = Decimal(str(caps["total"])) - Decimal(str(prior_gpu_hours))
    if stage in ("canary", "train"):
        remaining = min(remaining, Decimal(str(caps[stage])))
    elif stage == "diag_eval":
        remaining -= Decimal(str(caps["exec_eval"]))
    if Decimal(str(pending)) > remaining:
        raise ValueError("C3-P2c GPU-hour budget exceeded")
    return float(remaining)


def _reservation(ledger_id, stage, events):
    if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Duplicate, failed or out-of-order C3-P2c stage")
    if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
        raise ValueError("C3-P2c canary repricing failed")
    if stage == "exec_eval" and events[2]["metadata"]["p2_g1_passed"] is not True:
        raise ValueError("C3-P2c execution requires a passing P2-G1 receipt")
    prior = math.fsum(e["gpu_hours"] for e in events)
    # Sum measured wall seconds before conversion to avoid rounding at the reserve boundary.
    elapsed = math.fsum(e["wall_seconds"] for e in events)
    allowance = check_c3p2c_budget(stage, elapsed / _SECONDS_PER_GPU_H)
    wall = allowance * _SECONDS_PER_GPU_H
    if wall <= ROUTE_C_C3P2C_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P2c time for settlement")
    return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                wall_allowance=wall)


def _overrun(reservation, seconds):
    return (seconds > reservation["wall_allowance"]
            or reservation["prior_gpu_hours"] + seconds / _SECONDS_PER_GPU_H
            > ROUTE_C_C3P2C_STAGE_CAPS["total"])


def _canary_prices(charge, metadata):
    return c3p2c_repricing(charge, metadata.get("train_proj_gpu_h"),
                           metadata.get("diag_eval_proj_gpu_h"), metadata.get("exec_eval_proj_gpu_h"))


def _check_metadata(stage, metadata, charge, binding, events):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P2c completion metadata")
    json.dumps(metadata, allow_nan=False, sort_keys=True)
    adapter = metadata.get("adapter_sha256")
    if stage == "canary":
        prices = _canary_prices(charge, metadata)
        if (metadata.get("repricing_passed") is not prices["repricing_passed"]
                or not _hours(metadata.get("total_proj_gpu_h"))
                or metadata["total_proj_gpu_h"] != prices["total_proj_gpu_h"]
                or metadata.get("adapter_sha256", binding["source_adapter_sha256"])
                != binding["source_adapter_sha256"]):
            raise ValueError("Inconsistent C3-P2c canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C3-P2c trained adapter")
    else:
        if "adapter_sha256" in metadata and adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C3-P2c evaluation adapter mismatch")
        if stage == "diag_eval" and (type(metadata.get("p2_g1_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C3-P2c diagnostic receipt metadata")


def _snapshot(ledger_id, binding, events):
    """Replay the entire ordered campaign, including any unfinished reservation."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_p2c_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C3-P2c ledger identity or implementation digest")
    if not binding["synthetic"] and (binding["source_adapter_sha256"] != SOURCE_ADAPTER_SHA256
                                     or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C3-P2c requires the frozen Route B source")
    spent = dict.fromkeys(_STAGES, 0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _reservation(ledger_id, stage, events[:i])
        if status != "reserved":
            seconds = event["wall_seconds"]
            if (status not in ("failed", "over_budget", "completed") or not _hours(seconds)
                    or (status == "over_budget") != _overrun(expected, seconds)):
                raise ValueError("Inconsistent C3-P2c measured status")
            charge = seconds / _SECONDS_PER_GPU_H
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_metadata(stage, event["metadata"], charge, binding, events)
                expected["metadata"] = event["metadata"]
            else:
                expected["p2_g3"] = evaluate_p2_g3(None, technical_stop=True)
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P2c reservation or settlement")
        spent[stage] = event["gpu_hours"]
    result = dict(protocol=ROUTE_C_C3P2C_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P2C_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=math.fsum(spent.values()))
    return dict(result, ledger_sha256=_digest(result))


class RouteCC3P2CLedger:
    """One locked campaign with rollback-resistant markers for the three paid continuations."""

    def __init__(self, path=ROUTE_C_C3P2C_LEDGER_NAME, *, synthetic=False):
        self.path = Path(path)
        self.synthetic = synthetic
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_",
                                              "xpsr96_route_c_c3p1_", "xpsr96_route_c_c3p2_",
                                              "xpsr96_route_c_c3p2b_"))):
            raise ValueError("Legacy, Route A, Route B, C3-P1, C3-P2 and C3-P2b records are closed")
        self.lock_path = self.path.with_name(ROUTE_C_C3P2C_LEDGER_NAME + ".lock")
        self.receipt_path = self.path.with_name(ROUTE_C_C3P2C_DIAG_GATE_RECEIPT_NAME)
        self.key_path = self.path.with_name(ROUTE_C_C3P2C_RECEIPT_KEY_NAME)
        self.marker_paths = dict(train=self.path.with_name(ROUTE_C_C3P2C_TRAIN_MARKER_NAME),
                                 diag_eval=self.path.with_name(ROUTE_C_C3P2C_DIAG_EVAL_MARKER_NAME),
                                 exec_eval=self.path.with_name(ROUTE_C_C3P2C_EXEC_EVAL_MARKER_NAME))
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C3-P2c campaign files")

    def _marker(self, stage, ledger_id, binding, events):
        return dict(stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if any(p.exists() for p in (self.key_path, self.receipt_path, *self.marker_paths.values())):
                raise ValueError("Missing C3-P2c ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C3P2C_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P2C_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = _snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P2c ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P2c ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C3-P2c {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P2c {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P2c locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        if (not verify_c3p2c_diag_receipt(receipt, self.key_path)
                or receipt.get("p2_g1_passed") is not True or receipt.get("ledger_id") != state["ledger_id"]
                or receipt.get("protocol") != ROUTE_C_C3P2C_PROTOCOL
                or not isinstance(receipt.get("p2_g1"), dict) or receipt["p2_g1"].get("passed") is not True
                or any(receipt[k] != state[k] for k in _BINDINGS if k in receipt)
                or receipt.get("adapter_sha256") != state["events"][1]["metadata"]["adapter_sha256"]):
            raise ValueError("C3-P2c diagnostic gate receipt does not authorize execution")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Validate inputs under lock, reserve, then charge through final artifact publication."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected a rank-zero C3-P2c writer and four ranks")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_p2c_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C3-P2c lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C3-P2c prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P2c source, certificate or implementation binding changed")
            event = _reservation(ledger_id, stage, events)
            reserved = _snapshot(ledger_id, binding, [*events, event])
            ticket = dict(ledger_id=ledger_id, remaining=event["gpu_hours"], **deepcopy(binding),
                          wall_allowance=event["wall_allowance"], prior_gpu_hours=state["total_spent"])
            for prior in events:
                ticket[prior["stage"] + "_metadata"] = deepcopy(prior["metadata"])
            if stage == "exec_eval":
                self._verify_gate_receipt(state)
            elif events:
                _read_receipt_key(self.key_path)
            if preflight is not None:
                preflight(deepcopy(ticket))
            if not events:
                _create_receipt_key(self.key_path)
            if stage in self.marker_paths:
                _publish_once(self.marker_paths[stage], self._marker(stage, ledger_id, binding, events))
            training.write_json(self.path, reserved)
            start = time.perf_counter()
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C3P2C_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / _SECONDS_PER_GPU_H
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _overrun(event, seconds):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P2c GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P2c reservation changed during execution")
                success = True
            finally:
                event["status"] = "failed"
                try:
                    work_charge = measure()
                    if success:
                        metadata = ticket.get("metadata", {})
                        try:
                            if callable(metadata):
                                metadata = metadata(ticket)
                            _check_metadata(stage, metadata, work_charge, binding, events)
                        finally:
                            # A failed or slow publication must still consume the measured time.
                            final_charge = measure()
                        if stage == "canary":
                            metadata = dict(metadata, **_canary_prices(final_charge, metadata))
                        event.update(status="completed", metadata=metadata)
                        ticket["metadata"] = metadata
                finally:
                    if event["status"] in ("failed", "over_budget"):
                        event["p2_g3"] = evaluate_p2_g3(None, technical_stop=True)
                    self._check_paths()
                    training.write_json(self.path, _snapshot(ledger_id, binding, [*events, event]))
