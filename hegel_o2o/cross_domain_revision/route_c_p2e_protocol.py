"""C3-P2e ID-renaming diagnostics, conjunctive gates and single-use four-rank accounting."""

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
import time
from uuid import uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, valid_sha256
from .route_c_p2_protocol import (
    SOURCE_ADAPTER_SHA256, SOURCE_PARENT_LEDGER_SHA256, _create_receipt_key, _publish_once,
    _rate, _read_receipt_key, _read_record,
    sign_c3p2_diag_receipt as sign_c3p2e_diag_receipt,
    verify_c3p2_diag_receipt as verify_c3p2e_diag_receipt,
)
from .route_c_p2b_protocol import (
    _index_pairs, summarize_p2b_cube_diagnostics, summarize_paired_layout_equivariance,
)
from .route_c_p2c_protocol import (
    EXPECTED_P2C_PLAN_SHA256, FROZEN_P2_CPU_CERTIFICATE_SHA256, FROZEN_P2_EVAL_DATASET_SHA256S,
)
from .route_c_p2d_protocol import (
    EXPECTED_P2D_DIGIT_TOKEN_IDS, EXPECTED_P2D_ORIGIN_INDICES_SHA256, current_p2d_implementation_files_sha256,
    evaluate_p2d_g1, evaluate_p2d_g2, summarize_p2d_copy_and_selection,
)
from .types import DOMAINS


ROUTE_C_C3P2E_PROTOCOL = "xpsr96_route_c_c3p2e_v1"
ROUTE_C_C3P2E_LEDGER_NAME = "xpsr96_route_c_c3p2e_gpu_hours.json"
ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME = "xpsr96_route_c_c3p2e_diag_gate_receipt.json"
ROUTE_C_C3P2E_RECEIPT_KEY_NAME = "xpsr96_route_c_c3p2e_receipt_key.hex"
ROUTE_C_C3P2E_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p2e_train_consumed.json"
ROUTE_C_C3P2E_DIAG_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2e_diag_eval_consumed.json"
ROUTE_C_C3P2E_EXEC_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2e_exec_eval_consumed.json"
ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c3p2e_cpu_certificate.json"
ROUTE_C_C3P2E_STAGE_CAPS = dict(canary=0.20, train=2.05, diag_eval=0.55, exec_eval=0.85, total=3.65)
ROUTE_C_C3P2E_MARGIN_SECONDS = 30.0
ROUTE_C_C3P2E_NVML_LIMIT_BYTES = 9_500_000_000

ROUTE_C_C3P2E_SCHEDULE = dict(
    updates=384, blocks=3, rows_per_block=4096, total_presentations=12288,
    batch_size=32, micro_batch_size=4, lr=5e-5, min_lr=1e-5, warmup_steps=16,
    constant_until_step=320, max_grad_norm=1.0, precision="fp16",
    check_weight=0.35, verb_weight=0.40, wire_weight=0.25)
ROUTE_C_C3P2E_GRAD_DIAG_STEPS = (1, 64, 128, 192, 256, 320, 384)

EXPECTED_P2E_PLAN_SHA256 = "90fcb007beb304ed7bc748430a529b2f9078d6f924f43e1abe8f9f77b970b904"
EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS = 571005
EXPECTED_P2E_FAST_MAX_NEW_TOKENS = 24
EXPECTED_P2D_SCHEDULE_ORDER_SHA256 = "a429f4a3e49725c1f5d54c0f103e13ad2b91b5d604888e4f4e0ba0bffe00a29c"

_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic")
_SECONDS_PER_GPU_H = 3600 // PROD_WORLD_SIZE


def c3p2e_lr_multiplier(step):
    """Use one-based update numbers, with a 64-step decay after update 320."""
    schedule = ROUTE_C_C3P2E_SCHEDULE
    if type(step) is not int or not 1 <= step <= schedule["updates"]:
        raise ValueError("Expected a C3-P2e optimizer update in 1..384")
    if step <= schedule["warmup_steps"]:
        return step / schedule["warmup_steps"]
    plateau = schedule["constant_until_step"]
    if step <= plateau:
        return 1.
    floor = schedule["min_lr"] / schedule["lr"]
    phase = math.pi * (step - plateau) / (schedule["updates"] - plateau)
    return floor + (1 - floor) * .5 * (1 + math.cos(phase))


def current_p2e_implementation_files_sha256():
    """Bind all fourteen deployed modules, including the frozen P2d implementation."""
    directory = Path(__file__).resolve().parent
    files = current_p2d_implementation_files_sha256()
    for name in ("route_c_p2e_data.py", "route_c_p2e_protocol.py", "route_c_p2e_runner.py"):
        files[name] = sha256((directory / name).read_bytes()).hexdigest()
    return files


def _cost(value):
    if type(value) not in (int, float, Decimal):
        raise ValueError("Invalid C3-P2e GPU-hours")
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Expected finite nonnegative C3-P2e GPU-hours")
    return cost


def c3p2e_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h):
    """Keep the execution reserve even if the measured projection is cheaper."""
    caps = ROUTE_C_C3P2E_STAGE_CAPS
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


def check_c3p2e_budget(stage, prior_gpu_hours, pending=0.):
    """Only evaluation inherits settled underspend. Keep 0.85 GPU-h for execution."""
    if stage not in _STAGES:
        raise ValueError("Invalid C3-P2e stage")
    caps = ROUTE_C_C3P2E_STAGE_CAPS
    remaining = _cost(caps["total"]) - _cost(prior_gpu_hours)
    if stage in ("canary", "train"):
        remaining = min(remaining, _cost(caps[stage]))
    elif stage == "diag_eval":
        remaining -= _cost(caps["exec_eval"])
    if _cost(pending) > remaining:
        raise ValueError("C3-P2e GPU-hour budget exceeded")
    return float(remaining)


def _reservation(ledger_id, stage, events):
    if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Duplicate, failed or out-of-order C3-P2e stage")
    if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
        raise ValueError("C3-P2e canary repricing failed")
    if stage == "exec_eval" and events[2]["metadata"]["p2e_diag_passed"] is not True:
        raise ValueError("C3-P2e execution requires a passing P2e diagnostic receipt")
    prior = math.fsum(e["gpu_hours"] for e in events)
    # Sum measured wall seconds before conversion to avoid rounding at the reserve boundary.
    elapsed = math.fsum(e["wall_seconds"] for e in events)
    allowance = check_c3p2e_budget(stage, elapsed / _SECONDS_PER_GPU_H)
    wall = float(_cost(allowance) * _SECONDS_PER_GPU_H)
    if wall <= ROUTE_C_C3P2E_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P2e time for settlement")
    return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                wall_allowance=wall)


def _overrun(reservation, seconds):
    return (seconds > reservation["wall_allowance"]
            or reservation["prior_gpu_hours"] + seconds / _SECONDS_PER_GPU_H
            > ROUTE_C_C3P2E_STAGE_CAPS["total"])


def _canary_prices(charge, metadata):
    return c3p2e_repricing(charge, metadata.get("train_proj_gpu_h"),
                           metadata.get("diag_eval_proj_gpu_h"), metadata.get("exec_eval_proj_gpu_h"))


def _check_metadata(stage, metadata, charge, binding, events):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P2e completion metadata")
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
            raise ValueError("Inconsistent C3-P2e canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C3-P2e trained adapter")
    else:
        if "adapter_sha256" in metadata and adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C3-P2e evaluation adapter mismatch")
        if stage == "diag_eval" and (type(metadata.get("p2e_diag_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C3-P2e diagnostic receipt metadata")


def _snapshot(ledger_id, binding, events):
    """Replay the entire ordered campaign, including any unfinished reservation."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_p2e_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C3-P2e ledger identity or implementation digest")
    if not binding["synthetic"] and (binding["source_adapter_sha256"] != SOURCE_ADAPTER_SHA256
                                     or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C3-P2e requires the frozen Route B source")
    spent = dict.fromkeys(_STAGES, 0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _reservation(ledger_id, stage, events[:i])
        if status != "reserved":
            seconds = event["wall_seconds"]
            if (status not in ("failed", "over_budget", "completed") or not _hours(seconds)
                    or (status == "over_budget") != _overrun(expected, seconds)):
                raise ValueError("Inconsistent C3-P2e measured status")
            charge = seconds / _SECONDS_PER_GPU_H
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_metadata(stage, event["metadata"], charge, binding, events)
                expected["metadata"] = event["metadata"]
            else:
                expected["p2e_g3"] = evaluate_p2e_g3(None, technical_stop=True)
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P2e reservation or settlement")
        spent[stage] = event["gpu_hours"]
    result = dict(protocol=ROUTE_C_C3P2E_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P2E_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2E_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=math.fsum(spent.values()))
    return dict(result, ledger_sha256=_digest(result))


class RouteCC3P2ELedger:
    """One locked campaign with rollback-resistant markers for the three paid continuations."""

    def __init__(self, path=ROUTE_C_C3P2E_LEDGER_NAME, *, synthetic=False):
        self.path = Path(path)
        self.synthetic = synthetic
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_",
                                              "xpsr96_route_c_c3p1_", "xpsr96_route_c_c3p2_",
                                              "xpsr96_route_c_c3p2b_", "xpsr96_route_c_c3p2c_",
                                              "xpsr96_route_c_c3p2d_"))):
            raise ValueError("Legacy, Route A, Route B and earlier Route C records are closed")
        self.lock_path = self.path.with_name(ROUTE_C_C3P2E_LEDGER_NAME + ".lock")
        self.receipt_path = self.path.with_name(ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME)
        self.key_path = self.path.with_name(ROUTE_C_C3P2E_RECEIPT_KEY_NAME)
        self.marker_paths = dict(train=self.path.with_name(ROUTE_C_C3P2E_TRAIN_MARKER_NAME),
                                 diag_eval=self.path.with_name(ROUTE_C_C3P2E_DIAG_EVAL_MARKER_NAME),
                                 exec_eval=self.path.with_name(ROUTE_C_C3P2E_EXEC_EVAL_MARKER_NAME))
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C3-P2e campaign files")

    def _marker(self, stage, ledger_id, binding, events):
        return dict(stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if any(p.exists() for p in (self.key_path, self.receipt_path, *self.marker_paths.values())):
                raise ValueError("Missing C3-P2e ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C3P2E_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P2E_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2E_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = _snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P2e ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P2e ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C3-P2e {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P2e {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P2e locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        gate = receipt.get("p2e_g1")
        if (not verify_c3p2e_diag_receipt(receipt, self.key_path)
                or receipt.get("p2e_diag_passed") is not True or receipt.get("ledger_id") != state["ledger_id"]
                or receipt.get("protocol") != ROUTE_C_C3P2E_PROTOCOL
                or not isinstance(gate, dict) or gate.get("passed") is not True
                or gate.get("id_renaming_passed") is not True
                or not isinstance(gate.get("p2d_g1"), dict)
                or gate["p2d_g1"].get("recovery_passed") is not True
                or any(receipt[k] != state[k] for k in _BINDINGS if k in receipt)
                or receipt.get("adapter_sha256") != state["events"][1]["metadata"]["adapter_sha256"]):
            raise ValueError("C3-P2e diagnostic gate receipt does not authorize execution")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Validate inputs under lock, reserve, then charge through final artifact publication."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected a rank-zero C3-P2e writer and four ranks")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_p2e_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C3-P2e lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C3-P2e prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P2e source, certificate or implementation binding changed")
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
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C3P2E_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / _SECONDS_PER_GPU_H
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _overrun(event, seconds):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P2e GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P2e reservation changed during execution")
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
                        event["p2e_g3"] = evaluate_p2e_g3(None, technical_stop=True)
                    self._check_paths()
                    training.write_json(self.path, _snapshot(ledger_id, binding, [*events, event]))


def _generated_seven(row):
    pred = row.get("operands")
    if row.get("check_syntax_valid") is True and isinstance(pred, (list, tuple)) and len(pred) == 7:
        return tuple(pred)
    return None


def summarize_unordered_triples(predictions):
    """Count an exact exchange even when the selected binding stays correct."""
    total = matches = exact = swapped = reoriented = 0
    for row in predictions:
        exp = tuple(row["expected_operands"])
        if len(exp) != 7:
            raise ValueError("Expected seven reference operands")
        total += 1
        pred = _generated_seven(row)
        if pred is None:
            continue
        exp_a, exp_b = exp[1:4], exp[4:7]
        pred_a, pred_b = pred[1:4], pred[4:7]
        direct = pred_a == exp_a and pred_b == exp_b
        exchange = pred_a == exp_b and pred_b == exp_a
        if direct or exchange:
            matches += 1
            if pred[0] != exp[0]:
                reoriented += 1
            elif direct:
                exact += 1
            else:
                swapped += 1
    return dict(prompts=total, unordered_triples_correct_count=matches,
                unordered_triples_correct_rate=matches / total if total else 0.,
                exact_7_count=exact, correct_sb_swapped_triples_count=swapped,
                wrong_sb_reoriented_triples_count=reoriented, wrong_triples_count=total - matches)


def _pair_hits(original, renamed):
    """Validate the reference intervention independently of either generated answer."""
    exp = tuple(original["expected_operands"])
    other = tuple(renamed["expected_operands"])
    copies = tuple(original["expected_copy_bits"])
    if (len(exp) != 7 or exp[0] not in ("T0", "T1", "Q0", "Q1") or exp[1] == exp[4]
            or other != (exp[0], exp[4], *exp[2:4], exp[1], *exp[5:7])
            or len(copies) != 2 or copies != tuple(renamed["expected_copy_bits"])
            or original["domain"] not in DOMAINS or original["domain"] != renamed["domain"]
            or original["verb"] != renamed["verb"]):
        raise ValueError("Invalid C3-P2e ID-renaming pair")
    left, right = _generated_seven(original), _generated_seven(renamed)

    def both_correct(i):
        return left is not None and right is not None and left[i] == exp[i] and right[i] == other[i]

    active, alt = both_correct(1), both_correct(4)
    seven = left == exp and right == other
    nine = seven and all(isinstance(p.get("copy_bits"), (list, tuple)) and tuple(p["copy_bits"]) == copies
                         for p in (original, renamed))
    return dict(count=1, both_active_id_correct=active, both_alt_id_correct=alt,
                both_id_transformed_correct=active and alt, both_selected_binding_correct=both_correct(0),
                both_verb_correct=all(p.get("first_verb") == p["verb"] for p in (original, renamed)),
                both_exact_7=seven, both_exact_9=nine)


def _pair_rates(counts):
    n = counts["count"]
    return dict(count=n, **{k + "_rate": value / n for k, value in counts.items() if k != "count"})


def summarize_p2e_id_renaming_pairs(original_predictions, renamed_predictions):
    """Match one-to-one by world, turn and mask. All malformed predictions remain in the denominator."""
    total = Counter()
    strata = {key: defaultdict(Counter) for key in ("by_domain", "by_binding", "by_scope")}
    try:
        left, right = map(_index_pairs, (original_predictions, renamed_predictions))
        if len(left) != 192 or left.keys() != right.keys():
            raise ValueError("Expected 192 matched C3-P2e ID-renaming pairs")
        for key, row in left.items():
            hits = _pair_hits(row, right[key])
            binding = row["expected_operands"][0]
            total.update(hits)
            strata["by_domain"][row["domain"]].update(hits)
            strata["by_binding"][binding].update(hits)
            strata["by_scope"][binding[0]].update(hits)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed C3-P2e ID-renaming pair") from exc
    groups = {name: {key: _pair_rates(cell) for key, cell in cells.items()} for name, cells in strata.items()}
    return dict(pairs=len(left), **_pair_rates(total), **groups)


def evaluate_p2e_g1(train_ref, standard_val, reordered_val, recovery_probes=None, id_renaming_pairs=None):
    """An omitted probe permits projection analysis only. Execution requires both probes."""
    frozen = evaluate_p2d_g1(train_ref, standard_val, reordered_val, recovery_probes=recovery_probes)
    checks, passed = {}, None
    if id_renaming_pairs is not None:
        summary = id_renaming_pairs if isinstance(id_renaming_pairs, dict) else {}
        domains = summary.get("by_domain")
        checks = dict(
            pairs_eq_192=type(summary.get("pairs")) is int and summary["pairs"] == 192,
            both_active_id_ge_90=_rate(summary.get("both_active_id_correct_rate"), .90),
            both_alt_id_ge_90=_rate(summary.get("both_alt_id_correct_rate"), .90),
            both_selected_binding_ge_95=_rate(summary.get("both_selected_binding_correct_rate"), .95),
            both_verb_ge_90=_rate(summary.get("both_verb_correct_rate"), .90),
            each_domain_id_transform_ge_80=(
                isinstance(domains, dict) and domains.keys() == set(DOMAINS)
                and all(isinstance(cell, dict) and type(cell.get("count")) is int and cell["count"] == 64
                        and _rate(cell.get("both_id_transformed_correct_rate"), .80)
                        for cell in domains.values())))
        passed = all(checks.values())
    return dict(passed=frozen["passed"] and passed is not False, p2d_g1=frozen, p2_g1=frozen["p2_g1"],
                id_renaming_checks=checks, id_renaming_passed=passed)


def evaluate_p2e_g2(exec_val, recovery_probes):
    frozen = evaluate_p2d_g2(exec_val, recovery_probes)
    return dict(passed=frozen["passed"], p2d_g2=frozen, p2_g2=frozen["p2_g2"],
                recovery_passed=frozen["recovery_passed"])


def evaluate_p2e_g3(p2e_g1, p2e_g2=None, *, technical_stop=False):
    """Classify the first failed diagnostic before considering operational performance."""
    if technical_stop or p2e_g1 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2e_g1["p2d_g1"]["copy_passed"]:
        return "COPY_EXTRACTION_BOTTLENECK"
    if not p2e_g1["p2d_g1"]["selection_passed"]:
        return "LOCAL_SELECTION_BOTTLENECK"
    if p2e_g1["id_renaming_passed"] is False:
        return "ID_GROUNDING_BOTTLENECK"
    if not p2e_g1["passed"]:
        return "GRAMMAR_INTERFERENCE"
    if p2e_g2 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2e_g2["passed"]:
        return "EXECUTION_INTEGRATION_BOTTLENECK"
    return "ADVANCE_TO_3ARM_C2"
