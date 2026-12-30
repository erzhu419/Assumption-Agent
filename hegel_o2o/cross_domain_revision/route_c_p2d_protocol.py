"""C3-P2d copy and selection diagnostics, conjunctive gates and single-use GPU ledger."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time
from uuid import uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, valid_sha256
from .route_c_data import RECOVERIES
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_GRAD_DIAG_STEPS, ROUTE_C_C3P2_SCHEDULE, SOURCE_ADAPTER_SHA256,
    SOURCE_PARENT_LEDGER_SHA256, _create_receipt_key, _publish_once, _read_receipt_key,
    _rate, _read_record, c3p2_lr_multiplier, evaluate_p2_g1, evaluate_p2_g2,
    sign_c3p2_diag_receipt as sign_c3p2d_diag_receipt,
    verify_c3p2_diag_receipt as verify_c3p2d_diag_receipt,
)
from .route_c_p2b_protocol import (
    classify_check_prediction, summarize_p2b_cube_diagnostics, summarize_paired_layout_equivariance,
)
from .route_c_p2c_protocol import (
    EXPECTED_P2C_PLAN_SHA256, FROZEN_P2_CPU_CERTIFICATE_SHA256, FROZEN_P2_EVAL_DATASET_SHA256S,
    current_p2c_implementation_files_sha256,
)


ROUTE_C_C3P2D_PROTOCOL = "xpsr96_route_c_c3p2d_v1"
ROUTE_C_C3P2D_LEDGER_NAME = "xpsr96_route_c_c3p2d_gpu_hours.json"
ROUTE_C_C3P2D_DIAG_GATE_RECEIPT_NAME = "xpsr96_route_c_c3p2d_diag_gate_receipt.json"
ROUTE_C_C3P2D_RECEIPT_KEY_NAME = "xpsr96_route_c_c3p2d_receipt_key.hex"
ROUTE_C_C3P2D_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p2d_train_consumed.json"
ROUTE_C_C3P2D_DIAG_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2d_diag_eval_consumed.json"
ROUTE_C_C3P2D_EXEC_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2d_exec_eval_consumed.json"
ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c3p2d_cpu_certificate.json"
ROUTE_C_C3P2D_STAGE_CAPS = dict(canary=0.20, train=1.35, diag_eval=0.60, exec_eval=0.85, total=3.00)
ROUTE_C_C3P2D_MARGIN_SECONDS = 30.0
ROUTE_C_C3P2D_NVML_LIMIT_BYTES = 9_500_000_000

EXPECTED_P2D_ORIGIN_INDICES_SHA256 = "37c0a6df7054488cc6b209cf069d23c4d8d72e5d96cd0bb7652bb854ff518209"
EXPECTED_P2D_SUPERVISED_ACTOR_TOKENS = 380622
EXPECTED_P2D_FAST_MAX_NEW_TOKENS = 24
EXPECTED_P2D_DIGIT_TOKEN_IDS = {"0": 15, "1": 16}

_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic")
_SECONDS_PER_GPU_H = 3600 / PROD_WORLD_SIZE


def current_p2d_implementation_files_sha256():
    """Bind all eleven deployed P2, P2b, P2c and P2d modules."""
    directory = Path(__file__).resolve().parent
    files = current_p2c_implementation_files_sha256()
    for name in ("route_c_p2d_data.py", "route_c_p2d_protocol.py", "route_c_p2d_runner.py"):
        files[name] = sha256((directory / name).read_bytes()).hexdigest()
    return files


def _cost(value):
    if type(value) not in (int, float, Decimal):
        raise ValueError("Invalid C3-P2d GPU-hours")
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Expected finite nonnegative C3-P2d GPU-hours")
    return cost


def c3p2d_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h):
    """Keep the execution reserve even if the measured projection is cheaper."""
    caps = ROUTE_C_C3P2D_STAGE_CAPS
    canary, train, diag, execution = map(
        _cost, (canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h))
    pre_exec = canary + train + diag
    total = pre_exec + execution
    ceiling = _cost(caps["total"])
    passed = (canary <= _cost(caps["canary"]) and train <= _cost(caps["train"])
              and pre_exec <= ceiling - _cost(caps["exec_eval"]) and total <= ceiling)
    return dict(train_proj_gpu_h=float(train), diag_eval_proj_gpu_h=float(diag),
                exec_eval_proj_gpu_h=float(execution), pre_exec_proj_gpu_h=float(pre_exec),
                total_proj_gpu_h=float(total), repricing_passed=passed)


def check_c3p2d_budget(stage, prior_gpu_hours, pending=0.):
    """Only evaluation inherits settled underspend. Keep 0.85 GPU-h for execution."""
    if stage not in _STAGES:
        raise ValueError("Invalid C3-P2d stage")
    caps = ROUTE_C_C3P2D_STAGE_CAPS
    remaining = _cost(caps["total"]) - _cost(prior_gpu_hours)
    if stage in ("canary", "train"):
        remaining = min(remaining, _cost(caps[stage]))
    elif stage == "diag_eval":
        remaining -= _cost(caps["exec_eval"])
    if _cost(pending) > remaining:
        raise ValueError("C3-P2d GPU-hour budget exceeded")
    return float(remaining)


def _reservation(ledger_id, stage, events):
    if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Duplicate, failed or out-of-order C3-P2d stage")
    if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
        raise ValueError("C3-P2d canary repricing failed")
    if stage == "exec_eval" and events[2]["metadata"]["p2d_diag_passed"] is not True:
        raise ValueError("C3-P2d execution requires a passing P2d diagnostic receipt")
    prior = math.fsum(e["gpu_hours"] for e in events)
    # Sum measured wall seconds before conversion to avoid rounding at the reserve boundary.
    elapsed = math.fsum(e["wall_seconds"] for e in events)
    allowance = check_c3p2d_budget(stage, elapsed / _SECONDS_PER_GPU_H)
    wall = allowance * _SECONDS_PER_GPU_H
    if wall <= ROUTE_C_C3P2D_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P2d time for settlement")
    return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                wall_allowance=wall)


def _overrun(reservation, seconds):
    return (seconds > reservation["wall_allowance"]
            or reservation["prior_gpu_hours"] + seconds / _SECONDS_PER_GPU_H
            > ROUTE_C_C3P2D_STAGE_CAPS["total"])


def _canary_prices(charge, metadata):
    return c3p2d_repricing(charge, metadata.get("train_proj_gpu_h"),
                           metadata.get("diag_eval_proj_gpu_h"), metadata.get("exec_eval_proj_gpu_h"))


def _check_metadata(stage, metadata, charge, binding, events):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P2d completion metadata")
    json.dumps(metadata, allow_nan=False, sort_keys=True)
    adapter = metadata.get("adapter_sha256")
    if stage == "canary":
        prices = _canary_prices(charge, metadata)
        if (metadata.get("repricing_passed") is not prices["repricing_passed"]
                or not _hours(metadata.get("total_proj_gpu_h"))
                or metadata.get("pre_exec_proj_gpu_h", prices["pre_exec_proj_gpu_h"]) != prices["pre_exec_proj_gpu_h"]
                or metadata["total_proj_gpu_h"] != prices["total_proj_gpu_h"]
                or metadata.get("adapter_sha256", binding["source_adapter_sha256"])
                != binding["source_adapter_sha256"]):
            raise ValueError("Inconsistent C3-P2d canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C3-P2d trained adapter")
    else:
        if "adapter_sha256" in metadata and adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C3-P2d evaluation adapter mismatch")
        if stage == "diag_eval" and (type(metadata.get("p2d_diag_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C3-P2d diagnostic receipt metadata")


def _snapshot(ledger_id, binding, events):
    """Replay the entire ordered campaign, including any unfinished reservation."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_p2d_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C3-P2d ledger identity or implementation digest")
    if not binding["synthetic"] and (binding["source_adapter_sha256"] != SOURCE_ADAPTER_SHA256
                                     or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C3-P2d requires the frozen Route B source")
    spent = dict.fromkeys(_STAGES, 0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _reservation(ledger_id, stage, events[:i])
        if status != "reserved":
            seconds = event["wall_seconds"]
            if (status not in ("failed", "over_budget", "completed") or not _hours(seconds)
                    or (status == "over_budget") != _overrun(expected, seconds)):
                raise ValueError("Inconsistent C3-P2d measured status")
            charge = seconds / _SECONDS_PER_GPU_H
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_metadata(stage, event["metadata"], charge, binding, events)
                expected["metadata"] = event["metadata"]
            else:
                expected["p2d_g3"] = evaluate_p2d_g3(None, technical_stop=True)
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P2d reservation or settlement")
        spent[stage] = event["gpu_hours"]
    result = dict(protocol=ROUTE_C_C3P2D_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P2D_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=math.fsum(spent.values()))
    return dict(result, ledger_sha256=_digest(result))


class RouteCC3P2DLedger:
    """One locked campaign with rollback-resistant markers for the three paid continuations."""

    def __init__(self, path=ROUTE_C_C3P2D_LEDGER_NAME, *, synthetic=False):
        self.path = Path(path)
        self.synthetic = synthetic
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_",
                                              "xpsr96_route_c_c3p1_", "xpsr96_route_c_c3p2_",
                                              "xpsr96_route_c_c3p2b_", "xpsr96_route_c_c3p2c_"))):
            raise ValueError("Legacy, Route A, Route B, C3-P1, C3-P2, C3-P2b and C3-P2c records are closed")
        self.lock_path = self.path.with_name(ROUTE_C_C3P2D_LEDGER_NAME + ".lock")
        self.receipt_path = self.path.with_name(ROUTE_C_C3P2D_DIAG_GATE_RECEIPT_NAME)
        self.key_path = self.path.with_name(ROUTE_C_C3P2D_RECEIPT_KEY_NAME)
        self.marker_paths = dict(train=self.path.with_name(ROUTE_C_C3P2D_TRAIN_MARKER_NAME),
                                 diag_eval=self.path.with_name(ROUTE_C_C3P2D_DIAG_EVAL_MARKER_NAME),
                                 exec_eval=self.path.with_name(ROUTE_C_C3P2D_EXEC_EVAL_MARKER_NAME))
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C3-P2d campaign files")

    def _marker(self, stage, ledger_id, binding, events):
        return dict(stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if any(p.exists() for p in (self.key_path, self.receipt_path, *self.marker_paths.values())):
                raise ValueError("Missing C3-P2d ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C3P2D_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P2D_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = _snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P2d ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P2d ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C3-P2d {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P2d {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P2d locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        if (not verify_c3p2d_diag_receipt(receipt, self.key_path)
                or receipt.get("p2d_diag_passed") is not True or receipt.get("ledger_id") != state["ledger_id"]
                or receipt.get("protocol") != ROUTE_C_C3P2D_PROTOCOL
                or not isinstance(receipt.get("p2d_g1"), dict) or receipt["p2d_g1"].get("passed") is not True
                or receipt["p2d_g1"].get("recovery_passed") is not True
                or any(receipt[k] != state[k] for k in _BINDINGS if k in receipt)
                or receipt.get("adapter_sha256") != state["events"][1]["metadata"]["adapter_sha256"]):
            raise ValueError("C3-P2d diagnostic gate receipt does not authorize execution")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Validate inputs under lock, reserve, then charge through final artifact publication."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected a rank-zero C3-P2d writer and four ranks")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_p2d_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C3-P2d lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C3-P2d prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P2d source, certificate or implementation binding changed")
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
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C3P2D_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / _SECONDS_PER_GPU_H
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _overrun(event, seconds):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P2d GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P2d reservation changed during execution")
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
                        event["p2d_g3"] = evaluate_p2d_g3(None, technical_stop=True)
                    self._check_paths()
                    training.write_json(self.path, _snapshot(ledger_id, binding, [*events, event]))


_MARGINS = ("copy_t_margin", "copy_q_margin", "selected_bit_margin")
_SELECTION_TARGETS = dict(train_ref=.95, standard_val=.90, reordered_val=.85)
_DISCORDANT_Q0 = frozenset({"T_T1Q0", "Q_T1Q0"})
# Frozen reordering relabels only the focal scope, so T-focal rows keep Q=0.
_DISCORDANT_REORDERED = frozenset({"T_T1Q0", "Q_T1Q0", "Q_T0Q1"})
_DISCORDANT_ALL = _DISCORDANT_REORDERED | {"T_T0Q1"}
DISCORDANT_ALL = _DISCORDANT_ALL


def required_discordant_strata(bank):
    """Keep the prospective coverage requirement independent of observed support."""
    return _DISCORDANT_REORDERED if bank == "reordered_val" else _DISCORDANT_Q0


def _margin_stats(values, bit):
    """Count every reference. Only observed logits contribute to the signed statistics."""
    observed = [x for x in values if x is not None]
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in observed):
        raise ValueError("Expected finite C3-P2d binary margins")
    return dict(count=len(values), observed=len(observed),
                mean=fmean(observed) if observed else None,
                min=min(observed, default=None), max=max(observed, default=None),
                sign_accuracy=fmean(x > 0 if bit == "1" else x < 0 for x in observed) if observed else None)


def summarize_p2d_copy_and_selection(predictions):
    """Score generated digits and the focal binding independently on all prompts."""
    counts, hits = Counter(), Counter()
    discordant, selected = Counter(), Counter()
    margins = {name: defaultdict(list) for name in _MARGINS}
    total = correct = 0
    for row in predictions:
        t, q = map(str, row["expected_copy_bits"])
        label = row["expected_operands"][0]
        if t not in ("0", "1") or q not in ("0", "1") or label not in ("T0", "T1", "Q0", "Q1"):
            raise ValueError("Invalid C3-P2d reference label")
        syntax = row["check_syntax_valid"] is True
        bits = row["copy_bits"]
        for index, digit in enumerate((t, q)):
            counts[index, digit] += 1
            if (syntax and isinstance(bits, (list, tuple)) and len(bits) == 2
                    and str(bits[index]) == digit):
                hits[index, digit] += 1
        operands = row["operands"]
        hit = (syntax and isinstance(operands, (list, tuple)) and len(operands) == 7
               and operands[0] == label)
        total += 1
        correct += int(hit)
        if t != q:
            key = f"{label[0]}_T{t}Q{q}"
            discordant[key] += 1
            selected[key] += int(hit)
        for name, bit in zip(_MARGINS, (t, q, label[1]), strict=True):
            margins[name][bit].append(row.get(name))

    def by_digit(index):
        return {bit: dict(count=counts[index, bit], accuracy=hits[index, bit] / counts[index, bit])
                for bit in ("0", "1") if counts[index, bit]}

    return dict(copy_t_by_digit=by_digit(0), copy_q_by_digit=by_digit(1),
                selected_binding_accuracy=correct / total if total else 0.,
                discordant_selection_by_stratum={
                    key: dict(count=n, correct=selected[key], accuracy=selected[key] / n)
                    for key, n in sorted(discordant.items())},
                margin_summary={name: {bit: _margin_stats(values, bit) for bit, values in groups.items()}
                                for name, groups in margins.items()})


def _cells_pass(cells, required, allowed, threshold):
    """Prevent absent, empty or unexpected cells from passing by vacuous truth."""
    if not isinstance(cells, dict) or not required <= cells.keys() <= allowed:
        return False
    return all(isinstance(cell, dict) and type(cell.get("count")) is int and cell["count"] > 0
               and _rate(cell.get("accuracy"), threshold) for cell in cells.values())


def _full_recovery_passed(probes):
    """A hit requires the complete nine-field CHECK and the next verb in one trajectory."""
    rates = probes.get("by_class_full")
    counts = probes.get("by_class_full_counts")
    if "prompts" in probes and (type(probes["prompts"]) is not int or probes["prompts"] != 256):
        return False
    if not isinstance(rates, dict) or rates.keys() != set(RECOVERIES):
        return False
    if not all(_rate(rate, 55 / 64) for rate in rates.values()):
        return False
    if "by_class_full_counts" not in probes:
        return True
    return (isinstance(counts, dict) and counts.keys() == rates.keys()
            and all(type(n) is int and 55 <= n <= 64 and n / 64 == rates[k] for k, n in counts.items()))


def evaluate_p2d_g1(train_ref, standard_val, reordered_val, recovery_probes=None):
    """Conjoin the frozen seven-field gate with all copy and local-selection tests."""
    frozen = evaluate_p2_g1(train_ref, standard_val, reordered_val)
    banks = dict(train_ref=train_ref, standard_val=standard_val, reordered_val=reordered_val)
    checks, missing = {}, {}
    for name, scores in banks.items():
        summary = scores.get("copy_and_selection", scores)
        if "copy_t_by_digit" not in summary and "predictions" in scores:
            summary = summarize_p2d_copy_and_selection(scores["predictions"])
        reordered = name == "reordered_val"
        required = required_discordant_strata(name)
        strata = summary.get("discordant_selection_by_stratum", {})
        missing[name] = sorted(required.difference(strata)) if isinstance(strata, dict) else sorted(required)
        digits = {"0", "1"}
        checks[name] = dict(
            copy_t_digits_ge_98=_cells_pass(summary.get("copy_t_by_digit"), digits, digits, .98),
            copy_q_digits_ge_98=_cells_pass(summary.get("copy_q_by_digit"), digits if reordered else {"0"},
                                           digits, .98),
            selected_binding_ge_target=_rate(summary.get("selected_binding_accuracy"), _SELECTION_TARGETS[name]),
            discordant_selection_ge_85=_cells_pass(strata, required, _DISCORDANT_ALL, .85))
    copy = all(c["copy_t_digits_ge_98"] and c["copy_q_digits_ge_98"] for c in checks.values())
    selection = all(c["selected_binding_ge_target"] and c["discordant_selection_ge_85"]
                    for c in checks.values())
    # A projection-only diagnostic may omit recovery. Such a report cannot authorize execution.
    recovery = None if recovery_probes is None else _full_recovery_passed(recovery_probes)
    return dict(passed=frozen["passed"] and copy and selection and recovery is not False,
                p2_g1=frozen, p2d_checks=checks, copy_passed=copy, selection_passed=selection,
                recovery_passed=recovery, recovery_joint_ge_55_of_64=recovery,
                missing_discordant_strata=missing)


def evaluate_p2d_g2(exec_val, recovery_probes):
    """Keep all operational checks and additionally require full joint recovery."""
    frozen = evaluate_p2_g2(exec_val, recovery_probes)
    recovery = _full_recovery_passed(recovery_probes)
    checks = dict(host_operand_interventions=frozen["checks"]["host_operand_interventions"],
                  recovery_joint_ge_55_of_64=recovery)
    return dict(passed=frozen["passed"] and all(checks.values()), p2_g2=frozen,
                p2d_checks=checks, recovery_passed=recovery)


def evaluate_p2d_g3(p2d_g1, p2d_g2=None, *, technical_stop=False):
    """Classify failures in the order that the generated fields are consumed."""
    if technical_stop or p2d_g1 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2d_g1["copy_passed"]:
        return "COPY_EXTRACTION_BOTTLENECK"
    if not p2d_g1["selection_passed"]:
        return "LOCAL_SELECTION_BOTTLENECK"
    if not p2d_g1["passed"]:
        return "GRAMMAR_INTERFERENCE"
    if p2d_g2 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2d_g2["passed"]:
        return "EXECUTION_INTEGRATION_BOTTLENECK"
    return "ADVANCE_TO_3ARM_C2"
