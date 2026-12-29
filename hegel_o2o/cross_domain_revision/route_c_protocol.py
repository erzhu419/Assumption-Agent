"""Prospective C3-P1 decision probe, with a separate four-rank campaign ledger."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import time
from uuid import UUID, uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, _unique_object, valid_sha256
from .types import DOMAINS


ROUTE_C_C3P1_PROTOCOL = "xpsr96_route_c_c3p1_v1"
ROUTE_C_C3P1_CAPS = dict(diag=0.50, train=1.50, eval=0.75, total=2.50)
ROUTE_C_C3P1_SCHEDULE = dict(
    lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=192, updates=256,
    rows=4096, epochs=2, batch_size=32, decision_weight=0.5, full_weight=0.5,
    max_grad_norm=1.0, precision="fp16")
ROUTE_C_C3P1_LEDGER_NAME = "xpsr96_route_c_c3p1_gpu_hours.json"
ROUTE_C_C3P1_MARGIN_SECONDS = 30.0
_STAGES = ("diag", "train", "eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256", "cpu_certificate_sha256")

ROUTE_C_C3P1_CHILD_PROTOCOL = "xpsr96_route_c_c3p1_child_continuation_v1"
ROUTE_C_C3P1_CHILD_AUTH_NAME = "xpsr96_route_c_c3p1_child_auth.json"
ROUTE_C_C3P1_CHILD_LEDGER_NAME = "xpsr96_route_c_c3p1_child_ledger.json"
ROUTE_C_C3P1_CHILD_BINDING_NAME = "xpsr96_route_c_c3p1_child_binding.json"
ROUTE_C_C3P1_CHILD_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p1_child_train_consumed.json"
ROUTE_C_C3P1_CHILD_EVAL_MARKER_NAME = "xpsr96_route_c_c3p1_child_eval_consumed.json"
APPROVED_PARENT_DIAG_LEDGER_ID = "3f6b15962c0a4d3ba0b38d355ac4ec7f"
APPROVED_PARENT_DIAG_LEDGER_FILE_SHA256 = "17c154aa4df547cf2b76e5e33b816838897ec87a84f4e7b08bd33f6c04ce9c99"
APPROVED_PARENT_DIAG_LEDGER_CANONICAL_SHA256 = "7f668840e5748e5f5ffe4e7d7cf0f29fddea0058e10acea56d5c05402c2e2a3e"
APPROVED_PARENT_DIAG_REPORT_SHA256 = "2279897589117cdee6d3780ed85694deeaf22661f74cf650948f0fa6e3eeb60c"
APPROVED_PARENT_DIAG_CARRY_IN_GPU_H = 0.4328583760044744
ROUTE_C_C3P1_CHILD_TRAIN_HARD_WALL_SECONDS = 1230
ROUTE_C_C3P1_CHILD_EVAL_RESERVED_WALL_SECONDS = 630
ROUTE_C_C3P1_CHILD_EVAL_MAX_WALL_SECONDS = 675
ROUTE_C_C3P1_GRAD_DIAG_STEPS = (1, 32, 64, 96, 128, 160, 192, 224, 256)
ROUTE_C_C3P1_NLL_PARITY_ATOL = 0.05
ROUTE_C_C3P1_CUBE_BATCH_SIZE = 8
ROUTE_C_C3P1_PARITY_BATCH_SIZE = 4
ROUTE_C_C3P1_NVML_LIMIT_BYTES = 9_500_000_000
_CERTIFICATE = "xpsr96_route_c_c3p1_cpu_certificate.json"
_CHILD_BANKS = ("train", "train_ref_cubes", "standard_val_cubes", "reordered_val_cubes", "val_exec_subset")
_CLOSED_NAMES = ("xpsr96_gpu_hours.json", "xpsr96_route_b_gpu_hours.json", ROUTE_C_C3P1_LEDGER_NAME)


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


def valid_git_sha(value):
    return (isinstance(value, str) and len(value) == 40 and len(set(value)) > 1
            and all(c in "0123456789abcdef" for c in value))


def current_implementation_files_sha256():
    """Bind the deployed source bytes even when running from a Git archive."""
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory / name).read_bytes()).hexdigest()
            for name in ("route_c_data.py", "route_c_protocol.py", "route_c_runner.py")}


def _check_child_paths(*paths):
    for path in paths:
        if (path.is_symlink() or any(p.is_symlink() for p in path.parents)
                or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))):
            raise ValueError("Expected independent regular C3-P1 child campaign records")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("C3-P1 child campaign paths collide")


def _read_record(path, expected_sha256=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or invalid C3-P1 campaign record")
    raw = path.read_bytes()
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("C3-P1 campaign record digest mismatch")
    record = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(record, dict):
        raise ValueError("Expected a C3-P1 JSON object")
    return record


def inspect_parent_diag_for_child_continuation(parent_diag_ledger_path, parent_diag_report_path, *,
                                               datasets_dir, synthetic=False):
    """Authenticate the settled, failed repricing without reopening the parent campaign."""
    path, report_path = Path(parent_diag_ledger_path), Path(parent_diag_report_path)
    certificate = Path(datasets_dir) / _CERTIFICATE
    _check_child_paths(path, report_path, certificate)
    if not path.is_file():
        raise ValueError("Missing C3-P1 diagnostic ledger")
    raw = path.read_bytes()
    state = RouteCC3P1Ledger(path).verify_no_overruns()
    events, carry = state["events"], state["total_spent"]
    if (path.read_bytes() != raw or not events
            or any(e["stage"] != "diag" or e["world_size"] != PROD_WORLD_SIZE for e in events)
            or any(e["status"] != "failed" for e in events[:-1])
            or events[-1]["status"] != "completed" or events[-1]["metadata"]["repricing_passed"] is not False
            or state["stage_spent"]["train"] != 0. or state["stage_spent"]["eval"] != 0.
            or not 0 < carry <= ROUTE_C_C3P1_CAPS["diag"]):
        raise ValueError("Expected a completed C3-P1 diagnostic with failed repricing only")
    report_sha = events[-1]["metadata"].get("report_sha256")
    if not valid_sha256(report_sha):
        raise ValueError("Missing C3-P1 diagnostic report digest")
    ledger_sha = sha256(raw).hexdigest()
    if not synthetic and (state["ledger_id"] != APPROVED_PARENT_DIAG_LEDGER_ID
                          or ledger_sha != APPROVED_PARENT_DIAG_LEDGER_FILE_SHA256
                          or state["ledger_sha256"] != APPROVED_PARENT_DIAG_LEDGER_CANONICAL_SHA256
                          or report_sha != APPROVED_PARENT_DIAG_REPORT_SHA256
                          or carry != APPROVED_PARENT_DIAG_CARRY_IN_GPU_H):
        raise ValueError("Expected the approved C3-P1 Attempt 2 diagnostic and carry-in")
    report = _read_record(report_path, report_sha)
    if (report.get("stage") != "diag" or report.get("protocol") != ROUTE_C_C3P1_PROTOCOL
            or report.get("ledger_id") != state["ledger_id"] or report.get("repricing_passed") is not False
            or type(synthetic) is not bool or report.get("synthetic") is not synthetic
            or report.get("adapter_sha256") != state["source_adapter_sha256"]
            or report.get("source_parent_ledger_sha256") != state["source_parent_ledger_sha256"]
            or report.get("cpu_certificate_sha256") != state["cpu_certificate_sha256"]
            or not isinstance(report.get("digests"), dict) or not _hours(report.get("diag_gpu_h"))
            or not math.isclose(report["diag_gpu_h"], carry, rel_tol=0., abs_tol=1e-12)):
        raise ValueError("C3-P1 diagnostic report differs from the completed parent")
    datasets = _read_record(certificate, state["cpu_certificate_sha256"]).get("datasets")
    if (not isinstance(datasets, dict) or set(datasets) != set(_CHILD_BANKS)
            or any(not isinstance(bank, dict) or not valid_sha256(bank.get("dataset_sha256"))
                   for bank in datasets.values())):
        raise ValueError("C3-P1 child CPU certificate or dataset digest mismatch")
    remaining = math.floor((ROUTE_C_C3P1_CAPS["total"] - carry) * 3600 / PROD_WORLD_SIZE)
    if remaining < ROUTE_C_C3P1_CHILD_TRAIN_HARD_WALL_SECONDS + ROUTE_C_C3P1_CHILD_EVAL_RESERVED_WALL_SECONDS:
        raise ValueError("Insufficient C3-P1 budget for training and the evaluation reservation")
    return dict(parent_diag_ledger_id=state["ledger_id"], parent_diag_ledger_sha256=ledger_sha,
                parent_diag_report_sha256=report_sha, **{k: state[k] for k in _BINDINGS},
                dataset_sha256s={k: datasets[k]["dataset_sha256"] for k in _CHILD_BANKS},
                tokenizer_digests=report["digests"], synthetic=synthetic, carry_in_gpu_h=carry,
                remaining_wall_seconds=remaining)


def _child_authorization(parent, identifier, implementation_sha):
    if (not valid_git_sha(implementation_sha) or not isinstance(identifier, str)
            or UUID(identifier, version=4).hex != identifier):
        raise ValueError("Invalid child implementation SHA or authorization ID")
    runtime = dict(cube_batch_size=ROUTE_C_C3P1_CUBE_BATCH_SIZE,
                   parity_batch_size=ROUTE_C_C3P1_PARITY_BATCH_SIZE, eval_batch_size=4, micro_batch_size=4,
                   effective_batch_size=ROUTE_C_C3P1_SCHEDULE["batch_size"],
                   grad_diag_steps=list(ROUTE_C_C3P1_GRAD_DIAG_STEPS),
                   nll_parity_atol=ROUTE_C_C3P1_NLL_PARITY_ATOL, nvml_limit_bytes=ROUTE_C_C3P1_NVML_LIMIT_BYTES)
    fields = dict(parent, protocol=ROUTE_C_C3P1_CHILD_PROTOCOL, authorization_id=identifier,
                  original_diag_completed=True, original_repricing_passed=False,
                  child_continuation_authorized=True, implementation_sha=implementation_sha,
                  implementation_files_sha256=current_implementation_files_sha256(),
                  cumulative_cap_gpu_h=ROUTE_C_C3P1_CAPS["total"],
                  train_hard_wall_seconds=ROUTE_C_C3P1_CHILD_TRAIN_HARD_WALL_SECONDS,
                  eval_reserved_wall_seconds=ROUTE_C_C3P1_CHILD_EVAL_RESERVED_WALL_SECONDS,
                  eval_max_wall_seconds=ROUTE_C_C3P1_CHILD_EVAL_MAX_WALL_SECONDS,
                  settlement_margin_seconds=ROUTE_C_C3P1_MARGIN_SECONDS, schedule=dict(ROUTE_C_C3P1_SCHEDULE),
                  runtime_config=runtime, single_use_train=True, single_use_eval=True,
                  no_third_diagnostic=True, no_cap_increase=True)
    return dict(fields, authorization_sha256=_digest(fields))


def _publish_once(path, record):
    """Make a complete campaign record visible without replacing any prior file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        json.dump(record, tmp, indent=2, sort_keys=True, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError as exc:
            raise ValueError("C3-P1 child record already exists") from exc


def _child_campaign_paths(parent):
    return (parent.with_name(parent.name + ".lock"), parent.with_name(ROUTE_C_C3P1_CHILD_BINDING_NAME),
            parent.with_name(ROUTE_C_C3P1_CHILD_TRAIN_MARKER_NAME),
            parent.with_name(ROUTE_C_C3P1_CHILD_EVAL_MARKER_NAME))


def build_c3p1_child_authorization(parent_diag_ledger_path, parent_diag_report_path, *, datasets_dir,
                                    implementation_sha, out_path=None, synthetic=False):
    parent = inspect_parent_diag_for_child_continuation(
        parent_diag_ledger_path, parent_diag_report_path, datasets_dir=datasets_dir, synthetic=synthetic)
    auth = _child_authorization(parent, uuid4().hex, implementation_sha)
    if out_path is not None:
        path, ledger = Path(out_path), Path(parent_diag_ledger_path)
        if path.name in _CLOSED_NAMES:
            raise ValueError("Legacy ledger names are closed to C3-P1 child authorizations")
        _check_child_paths(path, ledger, Path(parent_diag_report_path), Path(datasets_dir) / _CERTIFICATE,
                           *_child_campaign_paths(ledger))
        _publish_once(path, auth)
    return auth


def validate_c3p1_child_authorization(authorization, parent_diag_ledger_path, parent_diag_report_path, *,
                                      datasets_dir, synthetic=False):
    parent = inspect_parent_diag_for_child_continuation(
        parent_diag_ledger_path, parent_diag_report_path, datasets_dir=datasets_dir, synthetic=synthetic)
    if isinstance(authorization, (str, Path)):
        authorization = _read_record(Path(authorization))
    if not isinstance(authorization, dict):
        raise ValueError("Missing C3-P1 child authorization")
    expected = _child_authorization(parent, authorization.get("authorization_id"),
                                    authorization.get("implementation_sha"))
    if _digest(authorization) != _digest(expected):
        raise ValueError("C3-P1 child authorization or parent mismatch")
    return expected


def child_eval_wall_allowance(auth, train_wall_seconds):
    if not _hours(train_wall_seconds) or train_wall_seconds <= 0:
        raise ValueError("Expected a positive C3-P1 training time")
    allowance = min(auth["eval_max_wall_seconds"], auth["remaining_wall_seconds"] - math.ceil(train_wall_seconds))
    if allowance <= auth["settlement_margin_seconds"]:
        raise ValueError("Insufficient C3-P1 evaluation settlement margin")
    return allowance


def _child_reservation(auth, ledger_id, events, stage):
    """Only a completed first training attempt opens the single evaluation attempt."""
    carry = auth["carry_in_gpu_h"]
    if not events and stage == "train":
        wall = auth["train_hard_wall_seconds"]
        prior = carry
    elif (len(events) == 1 and events[0]["stage"] == "train" and events[0]["status"] == "completed"
          and stage == "eval"):
        wall = child_eval_wall_allowance(auth, events[0]["wall_seconds"])
        prior = carry + events[0]["gpu_hours"]
    else:
        raise ValueError("Duplicate or out-of-order C3-P1 child stage")
    remaining = wall * PROD_WORLD_SIZE / 3600
    if prior + remaining > auth["cumulative_cap_gpu_h"]:
        raise ValueError("C3-P1 child reservation exceeds cumulative cap")
    return dict(stage=stage, status="reserved", ledger_id=ledger_id, world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, carry_in_gpu_hours=carry if stage == "train" else 0.,
                wall_allowance=wall, pending_gpu_hours=remaining, gpu_hours=remaining)


def _child_overrun(auth, reservation, seconds, charge):
    return (seconds > reservation["wall_allowance"] or charge > reservation["pending_gpu_hours"]
            or reservation["prior_gpu_hours"] + charge > auth["cumulative_cap_gpu_h"])


def _check_child_metadata(auth, events, event, metadata):
    _check_metadata(event["stage"], metadata, auth, event["prior_gpu_hours"], event["gpu_hours"])
    if event["stage"] == "train" and event["wall_seconds"] <= 0:
        raise ValueError("Expected a positive C3-P1 training time")
    if (event["stage"] == "eval" and "adapter_sha256" in metadata
            and metadata["adapter_sha256"] != events[0]["metadata"]["adapter_sha256"]):
        raise ValueError("C3-P1 child evaluation adapter mismatch")


def _child_snapshot(auth, ledger_id, events):
    """Rebuild every reservation and settlement from the immutable grant and stage order."""
    if not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list) or len(events) > 2:
        raise ValueError("Malformed C3-P1 child ledger")
    carry = auth["carry_in_gpu_h"]
    spent = dict(diag=carry, train=0., eval=0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _child_reservation(auth, ledger_id, events[:i], stage)
        if status != "reserved":
            seconds, charge = event["wall_seconds"], event["gpu_hours"]
            if (status not in ("completed", "failed", "over_budget") or not _hours(seconds)
                    or not _hours(charge) or charge != seconds * PROD_WORLD_SIZE / 3600
                    or (status == "over_budget") != _child_overrun(auth, expected, seconds, charge)):
                raise ValueError("Inconsistent C3-P1 child measurement")
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_child_metadata(auth, events, event, event["metadata"])
                expected["metadata"] = event["metadata"]
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P1 child event")
        spent[stage] = event["gpu_hours"]
    child = spent["train"] + spent["eval"]
    # Preserve the actual charge of a terminal overrun, including any excess above the cap.
    if carry + child > auth["cumulative_cap_gpu_h"] and events[-1]["status"] != "over_budget":
        raise ValueError("C3-P1 child cumulative cap exceeded")
    result = dict(protocol=ROUTE_C_C3P1_CHILD_PROTOCOL, ledger_id=ledger_id,
                  parent_diag_ledger_id=auth["parent_diag_ledger_id"],
                  parent_diag_ledger_sha256=auth["parent_diag_ledger_sha256"],
                  parent_diag_report_sha256=auth["parent_diag_report_sha256"],
                  authorization_sha256=auth["authorization_sha256"], **{k: auth[k] for k in _BINDINGS},
                  carry_in_gpu_h=carry, cumulative_cap_gpu_h=auth["cumulative_cap_gpu_h"],
                  events=events, stage_spent=spent, child_spent=child, cumulative_total_spent=carry + child)
    return dict(result, ledger_sha256=_digest(result))


class RouteCC3P1ChildLedger:
    """One training launch and one evaluation under the frozen diagnostic's lock."""

    def __init__(self, path, *, parent_diag_ledger_path, parent_diag_report_path, authorization_path,
                 datasets_dir, synthetic=False):
        self.path = Path(path)
        self.parent_diag_ledger_path = Path(parent_diag_ledger_path)
        self.parent_diag_report_path = Path(parent_diag_report_path)
        self.authorization_path = Path(authorization_path)
        self.datasets_dir = Path(datasets_dir)
        self.synthetic = synthetic
        self.lock_path, self.binding_path, train, evaluation = _child_campaign_paths(self.parent_diag_ledger_path)
        self.marker_paths = {"train": train, "eval": evaluation}
        if self.path.name in _CLOSED_NAMES or self.authorization_path.name in _CLOSED_NAMES:
            raise ValueError("Legacy ledger names are closed to the C3-P1 child")
        self._check_paths()

    def _check_paths(self):
        _check_child_paths(self.path, self.parent_diag_ledger_path, self.parent_diag_report_path,
                           self.authorization_path, self.lock_path, self.binding_path,
                           self.datasets_dir / _CERTIFICATE, *self.marker_paths.values())

    def _authorization(self):
        self._check_paths()
        return validate_c3p1_child_authorization(
            self.authorization_path, self.parent_diag_ledger_path, self.parent_diag_report_path,
            datasets_dir=self.datasets_dir, synthetic=self.synthetic)

    def _binding(self, auth, ledger_id):
        directory = self.parent_diag_ledger_path.resolve().parent
        return dict(parent_diag_ledger_id=auth["parent_diag_ledger_id"],
                    parent_diag_ledger_sha256=auth["parent_diag_ledger_sha256"],
                    authorization_sha256=auth["authorization_sha256"], child_ledger_id=ledger_id,
                    child_ledger_name=os.path.relpath(self.path.resolve(), directory))

    @staticmethod
    def _marker(auth, ledger_id, stage):
        return dict(stage=stage, ledger_id=ledger_id, authorization_sha256=auth["authorization_sha256"])

    def _read(self, auth):
        if not any(p.exists() for p in (self.binding_path, self.path, *self.marker_paths.values())):
            return _child_snapshot(auth, uuid4().hex, [])
        binding = _read_record(self.binding_path)
        state = _read_record(self.path)
        if not state.get("events") or binding != self._binding(auth, state.get("ledger_id")):
            raise ValueError("C3-P1 parent bound to a different authorization or child ledger")
        try:
            expected = _child_snapshot(auth, state["ledger_id"], state["events"])
            if _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P1 child ledger totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P1 child ledger") from exc
        # A restored ledger must never reopen an attempt consumed under the parent lock.
        stages = {event["stage"] for event in expected["events"]}
        for stage, path in self.marker_paths.items():
            if stage in stages:
                if _read_record(path) != self._marker(auth, expected["ledger_id"], stage):
                    raise ValueError(f"C3-P1 child {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P1 child {stage} already consumed")
        return expected

    def read(self):
        return self._read(self._authorization())

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P1 child locked by {event['status']} stage")
        return state

    @contextmanager
    def stage(self, stage, *, world_size=PROD_WORLD_SIZE, prior_gpu_hours=0., **binding):
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours) or prior_gpu_hours != 0.):
            raise ValueError("Expected rank zero, four ranks and no extra C3-P1 child prior")
        self._check_paths()
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            auth = self._authorization()
            source = {k: auth[k] for k in _BINDINGS}
            if binding and binding != source:
                raise ValueError("C3-P1 child source or CPU certificate binding changed")
            state = self._read(auth)
            events, ledger_id = state["events"], state["ledger_id"]
            event = _child_reservation(auth, ledger_id, events, stage)
            events.append(event)
            reserved = _child_snapshot(auth, ledger_id, events)
            if stage == "train":
                _publish_once(self.binding_path, self._binding(auth, ledger_id))
            _publish_once(self.marker_paths[stage], self._marker(auth, ledger_id, stage))
            training.write_json(self.path, reserved)
            start = time.perf_counter()
            wall = event["wall_allowance"]
            ticket = dict(start=start, deadline=start + wall - auth["settlement_margin_seconds"],
                          wall_allowance=wall, remaining=event["gpu_hours"], ledger_id=ledger_id,
                          prior_gpu_hours=event["prior_gpu_hours"], carry_in_gpu_hours=auth["carry_in_gpu_h"],
                          child_auth=deepcopy(auth), **source)
            if stage == "eval":
                ticket["train_metadata"] = deepcopy(events[0]["metadata"])

            def measure_charge():
                seconds = time.perf_counter() - start
                charge = seconds * world_size / 3600
                spent = state["child_spent"] + charge
                ticket.update(wall_seconds=seconds, gpu_hours=charge, child_spent=spent,
                              cumulative_total_spent=auth["carry_in_gpu_h"] + spent)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _child_overrun(auth, event, seconds, charge):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P1 child GPU-hour limit reached")

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P1 child reservation changed during execution")
                success = True
            finally:
                event["status"] = "failed"
                try:
                    measure_charge()
                    if success:
                        metadata = ticket.get("metadata", {})
                        try:
                            if callable(metadata):
                                metadata = metadata(ticket)
                        finally:
                            # Reports retain their pre-publication times. Charge even a failed write.
                            measure_charge()
                        _check_child_metadata(auth, events, event, metadata)
                        json.dumps(metadata, allow_nan=False, sort_keys=True)
                        event.update(status="completed", metadata=metadata)
                        ticket["metadata"] = metadata
                finally:
                    self._check_paths()
                    training.write_json(self.path, _child_snapshot(auth, ledger_id, events))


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
