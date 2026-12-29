"""Prospective C3-P1 decision probe, with a separate four-rank campaign ledger."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
from pathlib import Path
import time
from uuid import uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, _unique_object, valid_sha256
from .types import DOMAINS


ROUTE_C_C3P1_PROTOCOL = "xpsr96_route_c_c3p1_v1"
ROUTE_C_C3P1_CAPS = dict(diag=0.25, train=1.50, eval=0.75, total=2.50)
ROUTE_C_C3P1_SCHEDULE = dict(
    lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=192, updates=256,
    rows=4096, epochs=2, batch_size=32, decision_weight=0.5, full_weight=0.5,
    max_grad_norm=1.0, precision="fp16")
ROUTE_C_C3P1_LEDGER_NAME = "xpsr96_route_c_c3p1_gpu_hours.json"
ROUTE_C_C3P1_MARGIN_SECONDS = 30.0
_STAGES = ("diag", "train", "eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256", "cpu_certificate_sha256")


def c3p1_lr_multiplier(step):
    """Scale the learning rate for the next one-indexed optimizer update."""
    s = ROUTE_C_C3P1_SCHEDULE
    if type(step) is not int or not 1 <= step <= s["updates"]:
        raise ValueError("Expected a C3-P1 update in 1..256")
    if step <= s["warmup_steps"]:
        return step / s["warmup_steps"]
    plateau = s["constant_until_step"]
    if step <= plateau:
        return 1.0
    floor = s["min_lr"] / s["lr"]
    phase = math.pi * (step - plateau) / (s["updates"] - plateau)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(phase))


def c3p1_repricing(diag_gpu_h, train_proj_gpu_h, eval_proj_gpu_h):
    """Freeze the diagnostic decision after measuring the entire diagnostic job."""
    if not all(map(_hours, (diag_gpu_h, train_proj_gpu_h, eval_proj_gpu_h))):
        raise ValueError("Invalid C3-P1 projection")
    total = diag_gpu_h + train_proj_gpu_h + eval_proj_gpu_h
    caps = ROUTE_C_C3P1_CAPS
    return dict(train_proj_gpu_h=train_proj_gpu_h, eval_proj_gpu_h=eval_proj_gpu_h,
                total_proj_gpu_h=total, repricing_passed=(
                    train_proj_gpu_h <= caps["train"] and eval_proj_gpu_h <= caps["eval"]
                    and total <= caps["total"]))


def check_c3p1_budget(stage, prior_gpu_hours, pending=0., *, stage_spent=0., carry_in=0.):
    """The prior includes carry-in already. Only the stage needs it added again."""
    caps = ROUTE_C_C3P1_CAPS
    if (stage not in _STAGES or not all(map(_hours, (prior_gpu_hours, pending, stage_spent, carry_in)))
            or carry_in > prior_gpu_hours or stage_spent + carry_in + pending > caps[stage]
            or prior_gpu_hours + pending > caps["total"]):
        raise ValueError("C3-P1 GPU-hour budget exceeded")
    return min(caps[stage] - (stage_spent + carry_in), caps["total"] - prior_gpu_hours)


def _allowance(stage, prior, pending, spent, total, completed):
    if len(completed) == len(_STAGES) or stage != _STAGES[len(completed)]:
        raise ValueError("Duplicate or out-of-order C3-P1 stage")
    if stage != "diag":
        diag = completed["diag"]
        if diag["repricing_passed"] is not True:
            raise ValueError("C3-P1 diagnostic repricing failed")
        projection = diag[stage + "_proj_gpu_h"]
        if pending is None:
            pending = projection
        elif not _hours(pending) or pending < projection:
            raise ValueError("C3-P1 reservation below diagnostic projection")
    carry = prior - total
    remaining = check_c3p1_budget(stage, prior, 0. if pending is None else pending,
                                 stage_spent=spent[stage], carry_in=carry)
    if remaining * 3600 / PROD_WORLD_SIZE <= ROUTE_C_C3P1_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P1 budget for settlement margin")
    return carry, remaining, remaining if pending is None else pending


def _check_metadata(stage, metadata, binding, prior, charge):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P1 completion metadata")
    if stage == "diag":
        # The cumulative diagnostic charge includes carry-in and failed launches.
        train, evaluation = metadata.get("train_proj_gpu_h"), metadata.get("eval_proj_gpu_h")
        expected = c3p1_repricing(prior + charge, train, evaluation)
        total = metadata.get("total_proj_gpu_h")
        if (not _hours(total) or total != expected["total_proj_gpu_h"]
                or metadata.get("repricing_passed") is not expected["repricing_passed"]):
            raise ValueError("Inconsistent C3-P1 diagnostic repricing")
    if stage == "train" and (not valid_sha256(metadata.get("adapter_sha256"))
                             or metadata["adapter_sha256"] == binding["source_adapter_sha256"]):
        raise ValueError("Missing or unchanged C3-P1 trained adapter")


def _snapshot(ledger_id, binding, events):
    """Replay reservations, qualification, carry-in and every measured charge."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[key]) for key in _BINDINGS)):
        raise ValueError("Malformed C3-P1 ledger identity")
    total = 0.
    spent = dict.fromkeys(_STAGES, 0.)
    completed = {}
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        prior, charge = event["prior_gpu_hours"], event["gpu_hours"]
        if (event["ledger_id"] != ledger_id or type(event["world_size"]) is not int
                or event["world_size"] != PROD_WORLD_SIZE or not _hours(charge) or not _hours(prior)
                or status not in ("reserved", "completed", "failed", "over_budget")
                or (i != len(events) - 1 and (status in ("reserved", "over_budget")
                                               or (stage == "train" and status == "failed")))
                or (status != "completed" and "metadata" in event)
                or not _hours(event["pending_gpu_hours"])):
            raise ValueError("Invalid C3-P1 event")
        carry, remaining, _ = _allowance(stage, prior, event["pending_gpu_hours"], spent, total, completed)
        if not _hours(event["carry_in_gpu_hours"]) or carry != event["carry_in_gpu_hours"]:
            raise ValueError("Inconsistent C3-P1 carry-in")
        if status == "reserved":
            if charge != remaining or "wall_seconds" in event:
                raise ValueError("Invalid C3-P1 reservation")
        elif (not _hours(event["wall_seconds"]) or charge != event["wall_seconds"] * PROD_WORLD_SIZE / 3600
              or (status == "over_budget") != _overrun(stage, prior, spent[stage] + carry, charge)):
            raise ValueError("Inconsistent C3-P1 measurement")
        if status == "completed":
            _check_metadata(stage, event["metadata"], binding, prior, charge)
            completed[stage] = event["metadata"]
        spent[stage] = spent[stage] + carry + charge
        total = prior + charge
    result = dict(protocol=ROUTE_C_C3P1_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P1_CAPS), schedule=dict(ROUTE_C_C3P1_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=total)
    return dict(result, ledger_sha256=_digest(result))


def _overrun(stage, prior, spent, charge):
    return spent + charge > ROUTE_C_C3P1_CAPS[stage] or prior + charge > ROUTE_C_C3P1_CAPS["total"]


class RouteCC3P1Ledger:
    """Rank zero reserves the full remaining allowance under a stable lock inode."""

    def __init__(self, path=ROUTE_C_C3P1_LEDGER_NAME):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        if self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_route_b_gpu_hours.json"):
            raise ValueError("Route A and B ledger filenames are closed")
        self._check_paths()

    def _check_paths(self):
        for path in (self.path, self.lock_path):
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
                raise ValueError("Expected independent C3-P1 ledger and lock files")

    def read(self):
        self._check_paths()
        if not self.path.exists():
            return dict(protocol=ROUTE_C_C3P1_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P1_CAPS), schedule=dict(ROUTE_C_C3P1_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = json.loads(self.path.read_bytes(), object_pairs_hook=_unique_object)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            expected = _snapshot(state["ledger_id"], binding, state["events"])
            if not state["events"] or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P1 ledger totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P1 ledger") from exc
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P1 locked by {event['status']} stage")
        return state

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, world_size=PROD_WORLD_SIZE, prior_gpu_hours=0., pending=None):
        """Set ticket['metadata'] to a dict or a callback accepting the settled ticket."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected rank zero, four ranks and a valid C3-P1 prior")
        binding = dict(source_adapter_sha256=source_adapter_sha256,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256)
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P1 source or CPU certificate binding changed")
            if stage == "train" and any(e["stage"] == "train" for e in events):
                raise ValueError("Second C3-P1 training attempt")
            completed = {e["stage"]: e["metadata"] for e in events if e["status"] == "completed"}
            total, spent = state["total_spent"], state["stage_spent"]
            prior = max(prior_gpu_hours, total)
            carry, remaining, pending = _allowance(stage, prior, pending, spent, total, completed)
            event = dict(stage=stage, status="reserved", ledger_id=ledger_id, world_size=world_size,
                         prior_gpu_hours=prior, carry_in_gpu_hours=carry, pending_gpu_hours=pending,
                         gpu_hours=remaining)
            events.append(event)
            reserved = _snapshot(ledger_id, binding, events)
            training.write_json(self.path, reserved)
            start = time.perf_counter()
            ticket = dict(start=start, remaining=remaining, ledger_id=ledger_id, prior_gpu_hours=prior,
                          deadline=start + remaining * 3600 / world_size - ROUTE_C_C3P1_MARGIN_SECONDS,
                          **binding)
            if stage == "eval":
                ticket["train_metadata"] = deepcopy(completed["train"])
            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P1 reservation changed during execution")
                success = True
            finally:
                seconds = time.perf_counter() - start
                charge = seconds * world_size / 3600
                ticket.update(wall_seconds=seconds, gpu_hours=charge)
                event.update(wall_seconds=seconds, gpu_hours=charge, status="failed")
                try:
                    if _overrun(stage, prior, spent[stage] + carry, charge):
                        event["status"] = "over_budget"
                        raise TimeoutError("C3-P1 GPU-hour limit reached")
                    if success:
                        metadata = ticket.get("metadata", {})
                        if callable(metadata):
                            metadata = metadata(ticket)
                        _check_metadata(stage, metadata, binding, prior, charge)
                        json.dumps(metadata, allow_nan=False, sort_keys=True)
                        event.update(status="completed", metadata=metadata)
                        ticket["metadata"] = metadata
                finally:
                    training.write_json(self.path, _snapshot(ledger_id, binding, events))


def _rate(value, threshold):
    return type(value) in (int, float) and threshold <= value <= 1


def _routing_checks(scores):
    thresholds = dict(first_verb_accuracy=.85, w_accuracy=.95, r_accuracy=.75, o_accuracy=.75,
                      active_pin_sensitivity=.70, alternate_pin_sensitivity=.70)
    checks = {k: _rate(scores.get(k), v) for k, v in thresholds.items()}
    nll = scores.get("decision_nll")
    checks["decision_nll"] = _hours(nll) and nll <= .50
    return checks


def evaluate_c3p1_probe_gate(train_ref, standard_val, reordered_val, exec_val):
    """Classify the prospective probe using unrestricted decisions and host outcomes."""
    train_checks = _routing_checks(train_ref)
    checks = _routing_checks(standard_val)
    worst = standard_val.get("worst_domain_role_accuracy")
    checks["worst_domain_role_accuracy"] = _rate(worst, .75)
    if "by_domain_role" in standard_val:
        cells = standard_val["by_domain_role"]
        checks["worst_domain_role_accuracy"] &= (
            isinstance(cells, dict) and set(cells) == {f"{d}_t{t}" for d in DOMAINS for t in (5, 6)}
            and all(_rate(v, .75) for v in cells.values()) and worst == min(cells.values()))
    checks["irrelevant_peer_invariance"] = _rate(standard_val.get("irrelevant_peer_invariance"), .90)
    checks["exec_valid_rate"] = _rate(exec_val.get("exec_valid_rate"), .95)
    checks["syntax_valid_rate"] = _rate(exec_val.get("syntax_valid_rate"), .99)
    for key in ("integrity_errors", "stale_deployments"):
        checks[key] = type(exec_val.get(key)) is int and exec_val[key] == 0
    standard_passed, train_ref_passed = all(checks.values()), all(train_checks.values())
    reordered_passed = (_rate(reordered_val.get("first_verb_accuracy"), .75)
                        and _rate(reordered_val.get("active_pin_sensitivity"), .70)
                        and _rate(reordered_val.get("alternate_pin_sensitivity"), .70))
    if not train_ref_passed:
        outcome = "PIVOT_TO_C2"
    elif not standard_passed:
        outcome = "LAYOUT_GENERALIZATION_GAP"
    elif not reordered_passed:
        outcome = "POSITIONAL_SHORTCUT_DETECTED"
    else:
        outcome = "ADVANCE_TO_3ARM_C1"
    return dict(outcome=outcome, standard_passed=standard_passed, train_ref_passed=train_ref_passed,
                reordered_passed=reordered_passed, checks=checks, train_ref_checks=train_checks,
                reordered_first_verb_accuracy=reordered_val.get("first_verb_accuracy"),
                reordered_active_sensitivity=reordered_val.get("active_pin_sensitivity"),
                reordered_alternate_sensitivity=reordered_val.get("alternate_pin_sensitivity"),
                reordered_decision_nll=reordered_val.get("decision_nll"))
