"""Route B1b campaign accounting, prospective mechanism gate and parser diagnostics."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from uuid import UUID, uuid4

from .. import _g1_training as training
from .domain_views import normalize_ast, wire_to_ast
from .neural_data import _digest
from .neural_protocol import (
    NEURAL_ARMS, PROD_WORLD_SIZE, _hours, _unique_object, canary_metadata, valid_sha256,
)
from .types import Command, DOMAINS

ROUTE_B_PROTOCOL = "xpsr96_route_b_b1b_v1"
ROUTE_B_PROD_SCHEDULE = dict(lr=1e-4, warmup_steps=32, sft_updates=256, sft_rows=8192,
                             batch_size=32, precision="fp16")
ROUTE_B_CAPS = dict(canary=1.0, sft=11.0, eval=5.0, r1=23.0, total=40.0)
ROUTE_B_STAGE1_CAP = 17.0
ROUTE_B_EVAL_COMPLETION_PROTOCOL = "xpsr96_route_b_b1b_eval_completion_v1"
ROUTE_B_EVAL_COMPLETION_MARGIN_SECONDS = 180.41
ROUTE_B_EVAL_COMPLETION_MAX_CAP = 8.1449
_BINDING_NAME = "xpsr96_route_b_eval_completion_binding.json"
_STAGE1 = ("canary", "sft", "eval")
_STAGES = (*_STAGE1, "r1")
_LEDGER_NAME = "xpsr96_route_b_gpu_hours.json"
_BANK_DIGESTS = ("dataset_sha256", "world_specs_sha256", "world_ids_sha256")


def check_route_b_budget(stage, prior_gpu_hours, pending=0., *, stage_spent=0., stage1_spent=0.,
                         carry_in=0.):
    """Check the projection and return the allowance before pending work.

    The effective campaign prior already includes carry_in. Only the stage
    counters still need that unclassified part of the prior.
    """
    amounts = (prior_gpu_hours, pending, stage_spent, stage1_spent, carry_in)
    if (stage not in _STAGES
            or any(type(x) not in (float, int) or not 0 <= x <= ROUTE_B_CAPS["total"] for x in amounts)
            or carry_in > prior_gpu_hours or stage1_spent > ROUTE_B_STAGE1_CAP):
        raise ValueError("Route B GPU-hour budget exceeded")
    limits = [(stage_spent + carry_in, ROUTE_B_CAPS[stage]), (prior_gpu_hours, ROUTE_B_CAPS["total"])]
    if stage in _STAGE1:
        limits.append((stage1_spent + carry_in, ROUTE_B_STAGE1_CAP))
    if any(spent + pending > cap for spent, cap in limits):
        raise ValueError("Route B GPU-hour budget exceeded")
    return min(cap - spent for spent, cap in limits)


def sft_metadata(stamp):
    return {k: stamp[k] for k in (
        "arm", "adapter_sha256", *_BANK_DIGESTS, "completed_updates", "rows_seen", "checkpoint_role")}


def _production_profile(evidence, role):
    return (isinstance(evidence, dict) and evidence.get("protocol") == ROUTE_B_PROTOCOL
            and evidence.get("synthetic", False) is False
            and evidence.get("checkpoint_role") == role
            and valid_sha256(evidence.get("adapter_sha256"))
            and all(type(evidence.get(k)) is type(v) and evidence[k] == v
                    for k, v in ROUTE_B_PROD_SCHEDULE.items()))


def _stage1_spent(stages):
    return sum(stages[k] for k in _STAGE1)


class RouteBBudgetLedger:
    """Charge the entire four-rank job once, under an exclusive campaign lock."""

    def __init__(self, path=_LEDGER_NAME):
        self.path = Path(path)
        if self.path.name == "xpsr96_gpu_hours.json":
            raise ValueError("Route A ledger is closed")

    @classmethod
    def for_run(cls, out_dir, ledger=None, canary_report=None):
        if isinstance(ledger, cls):
            return ledger
        root = Path(canary_report).parent if isinstance(canary_report, (str, Path)) else Path(out_dir)
        return cls(ledger if ledger is not None else root / _LEDGER_NAME)

    def read(self):
        """Recompute every charge from elapsed wall time, retaining explicit carry-in."""
        stages = dict.fromkeys(_STAGES, 0.)
        if not self.path.exists():
            return dict(protocol=ROUTE_B_PROTOCOL, ledger_id=uuid4().hex, caps=dict(ROUTE_B_CAPS),
                        schedule=dict(ROUTE_B_PROD_SCHEDULE), stage1_cap=ROUTE_B_STAGE1_CAP,
                        stage_spent=stages, stage1_spent=0., total_spent=0., events=[])
        state = json.loads(self.path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        try:
            if (state["protocol"] != ROUTE_B_PROTOCOL or not state["ledger_id"]
                    or state["caps"] != ROUTE_B_CAPS or state["stage1_cap"] != ROUTE_B_STAGE1_CAP
                    or state["schedule"] != ROUTE_B_PROD_SCHEDULE or not isinstance(state["events"], list)):
                raise ValueError("Invalid Route B ledger profile")
            total = 0.
            for event in state["events"]:
                stage, status, size = event["stage"], event["status"], event["world_size"]
                charge, prior = event["gpu_hours"], event["prior_gpu_hours"]
                if (event["ledger_id"] != state["ledger_id"] or type(size) is not int or size < 1
                        or status not in ("reserved", "completed", "failed", "over_budget")
                        or not isinstance(event.get("metadata", {}), dict)
                        or not _hours(charge) or not _hours(prior) or prior < total):
                    raise ValueError("Invalid Route B ledger charge")
                carry_in = event.get("carry_in_gpu_hours", 0.)
                if not _hours(carry_in) or carry_in != prior - total:
                    raise ValueError("Inconsistent Route B carry-in")
                remaining = check_route_b_budget(
                    stage, prior, event["pending_gpu_hours"], stage_spent=stages[stage],
                    stage1_spent=_stage1_spent(stages), carry_in=carry_in)
                if status == "reserved":
                    if event is not state["events"][-1] or charge != remaining:
                        raise ValueError("Invalid Route B reservation")
                elif (not _hours(event["wall_seconds"])
                      or charge != event["wall_seconds"] * size / 3600):
                    raise ValueError("Inconsistent Route B ledger measurement")
                stages[stage] = stages[stage] + carry_in + charge
                total = prior + charge
            if (state["stage_spent"] != stages or state["stage1_spent"] != _stage1_spent(stages)
                    or state["total_spent"] != total):
                raise ValueError("Inconsistent Route B ledger totals")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed Route B ledger") from exc
        return state

    def verify_no_overruns(self):
        state = self.read()
        if any(e["status"] == "over_budget" for e in state["events"]):
            raise ValueError("Route B campaign GPU-hour budget exceeded")
        for stage, spent in state["stage_spent"].items():
            check_route_b_budget(stage, state["total_spent"], stage_spent=spent,
                                 stage1_spent=state["stage1_spent"])
        return state

    @staticmethod
    def _verify_completed(state, stage, evidence, metadata):
        if evidence.get("ledger_id") != state["ledger_id"]:
            raise ValueError("Wrong Route B campaign ledger")
        for event in state["events"]:
            if (event["stage"] != stage or event["status"] != "completed"
                    or event["world_size"] != PROD_WORLD_SIZE or event["gpu_hours"] <= 0
                    or event.get("metadata") != metadata):
                continue
            if stage == "canary" and (
                    event["wall_seconds"] != evidence.get("canary_wall_seconds")
                    or event["gpu_hours"] != evidence.get("canary_gpu_h")
                    or event["prior_gpu_hours"] != evidence.get("prior_gpu_hours")):
                continue
            if stage == "sft" and event.get("arm", evidence["arm"]) != evidence["arm"]:
                continue
            return
        raise ValueError(f"Missing completed {stage} event in Route B campaign ledger")

    def _check_canary_event(self, state, report):
        if (not _production_profile(report, "route_b_canary") or report.get("passed") is not True
                or report.get("reload_sha256") != report["adapter_sha256"]
                or type(report.get("completed_updates")) is not int or report["completed_updates"] != 8
                or type(report.get("rows_seen")) is not int or report["rows_seen"] != 256
                or not isinstance(report.get("datasets"), dict)
                or set(report["datasets"]) != set(NEURAL_ARMS)
                or not all(isinstance(bank, dict) and all(valid_sha256(bank.get(k)) for k in _BANK_DIGESTS)
                           for bank in report["datasets"].values())
                or len({bank["dataset_sha256"] for bank in report["datasets"].values()}) != 3
                or any(len({b[k] for b in report["datasets"].values()}) != 1 for k in _BANK_DIGESTS[1:])):
            raise ValueError("Invalid completed canary evidence")
        self._verify_completed(state, "canary", report, canary_metadata(report))

    def verify_completed_canary(self, report):
        self._check_canary_event(self.verify_no_overruns(), report)

    def verify_completed_sft(self, arm, stamp):
        state = self.verify_no_overruns()
        if (not _production_profile(stamp, "route_b_production_sft")
                or arm not in NEURAL_ARMS or stamp.get("arm") != arm
                or type(stamp.get("completed_updates")) is not int
                or stamp["completed_updates"] != ROUTE_B_PROD_SCHEDULE["sft_updates"]
                or type(stamp.get("rows_seen")) is not int
                or stamp["rows_seen"] != ROUTE_B_PROD_SCHEDULE["sft_rows"]
                or not all(valid_sha256(stamp.get(k)) for k in _BANK_DIGESTS)
                or any(e["stage"] == "canary" and e.get("metadata", {}).get("adapter_sha256")
                       == stamp["adapter_sha256"] for e in state["events"])):
            raise ValueError("Invalid completed SFT evidence")
        self._verify_completed(state, "sft", stamp, sft_metadata(stamp))

    @contextmanager
    def stage(self, stage, *, world_size, pending=None, prior_gpu_hours=0., ledger_id=None,
              canary_report=None, arm=None):
        """Reserve the full deadline, then settle even on errors or interruption."""
        check_route_b_budget(stage, prior_gpu_hours)
        if training.rank() != 0 or type(world_size) is not int or world_size < 1:
            raise ValueError("Expected rank zero and a positive world size")
        if arm is not None and (stage != "sft" or arm not in NEURAL_ARMS):
            raise ValueError("Invalid Route B SFT arm")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic JSON replacement changes inodes. The adjacent lock inode stays fixed.
        with self.path.with_name(self.path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = self.verify_no_overruns()
            if ledger_id is not None and state["ledger_id"] != ledger_id:
                raise ValueError("Wrong Route B campaign ledger")
            if any(e["status"] == "reserved" for e in state["events"]):
                raise ValueError("Route B campaign has an unsettled reservation")
            if stage == "canary" and any(
                    e["stage"] != "canary" or e.get("metadata", {}).get("passed") is True
                    for e in state["events"]):
                raise ValueError("Cannot replace the qualifying Route B canary")
            stages = state["stage_spent"]
            prior = max(prior_gpu_hours, state["total_spent"])
            carry_in = prior - state["total_spent"]
            budget = dict(stage_spent=stages[stage], stage1_spent=state["stage1_spent"], carry_in=carry_in)
            remaining = check_route_b_budget(stage, prior, 0. if pending is None else pending, **budget)
            if remaining <= 0:
                raise ValueError("Route B GPU-hour budget exhausted")
            if pending is None:
                pending = remaining
            expected = {}
            if canary_report is not None:
                self._check_canary_event(state, canary_report)
                if stage == "sft" and arm is None:
                    raise ValueError("A production SFT reservation requires an arm")
                if stage == "sft":
                    # Freeze the qualified identity before handing control to the trainer.
                    expected = {k: canary_report["datasets"][arm][k] for k in _BANK_DIGESTS}
                    expected.update(arm=arm, checkpoint_role="route_b_production_sft",
                                    completed_updates=ROUTE_B_PROD_SCHEDULE["sft_updates"],
                                    rows_seen=ROUTE_B_PROD_SCHEDULE["sft_rows"])
            event = dict(ledger_id=state["ledger_id"], stage=stage, world_size=world_size,
                         prior_gpu_hours=prior, carry_in_gpu_hours=carry_in,
                         pending_gpu_hours=pending, status="reserved")
            if arm is not None:
                if any(e["stage"] == "sft" and e.get("arm", e.get("metadata", {}).get("arm")) == arm
                       for e in state["events"]):
                    raise ValueError("Second Route B SFT attempt for this arm")
                event["arm"] = arm
            state["events"].append(event)

            def persist(hours):
                event["gpu_hours"] = hours
                stages[stage] = budget["stage_spent"] + carry_in + hours
                state.update(total_spent=prior + hours, stage1_spent=_stage1_spent(stages))
                training.write_json(self.path, state)

            persist(remaining)
            start = time.perf_counter()
            ticket = dict(start=start, remaining=remaining, prior_gpu_hours=prior,
                          ledger_id=state["ledger_id"])
            event["status"] = "failed"
            completed = False
            try:
                yield ticket
                completed = True
            finally:
                seconds = time.perf_counter() - start
                hours = seconds * world_size / 3600
                event["wall_seconds"] = seconds
                ticket.update(wall_seconds=seconds, gpu_hours=hours)
                metadata = ticket.pop("metadata", None)
                try:
                    # Compare cumulative charges even at a rounded deadline (e.g. 1 - .8).
                    try:
                        check_route_b_budget(stage, prior, hours, **budget)
                    except ValueError:
                        event["status"] = "over_budget"
                    if completed and event["status"] != "over_budget":
                        # A canary binds the exact final charge in its report digest.
                        if callable(metadata):
                            metadata = metadata(ticket)
                        if expected and (not isinstance(metadata, dict)
                                         or not valid_sha256(metadata.get("adapter_sha256"))
                                         or metadata["adapter_sha256"] == canary_report["adapter_sha256"]
                                         or any(metadata.get(k) != v for k, v in expected.items())):
                            raise ValueError("Route B SFT identity differs from reservation")
                        if metadata is not None:
                            if not isinstance(metadata, dict) or (arm is not None and metadata.get("arm") != arm):
                                raise ValueError("Invalid Route B completion metadata")
                            json.dumps(metadata, allow_nan=False)
                            event["metadata"] = ticket["metadata"] = metadata
                        event["status"] = "completed"
                finally:
                    persist(hours)
            if event["status"] == "over_budget":
                raise TimeoutError("Route B GPU-hour limit reached")


def _completion_parent(path):
    """Recognize only a settled B1b campaign stopped by its first evaluation."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected the original Route B campaign ledger")
    raw = path.read_bytes()
    state = RouteBBudgetLedger(path).read()
    events, stages = state["events"], state["stage_spent"]
    if (path.read_bytes() != raw or len(events) < 5
            or any(e["world_size"] != PROD_WORLD_SIZE for e in events)
            or any(e["stage"] != "canary" or e["status"] != "failed"
                   or e.get("metadata", {}).get("passed") is True for e in events[:-5])
            or events[-5]["stage"] != "canary" or events[-5]["status"] != "completed"
            or events[-5].get("metadata", {}).get("passed") is not True
            or any(e["gpu_hours"] <= 0 for e in events[-5:])
            or events[-1]["stage"] != "eval" or events[-1]["status"] != "over_budget"
            or stages["canary"] > ROUTE_B_CAPS["canary"] or stages["sft"] > ROUTE_B_CAPS["sft"]
            or stages["eval"] <= ROUTE_B_CAPS["eval"] or stages["r1"] != 0.):
        raise ValueError("Expected one passing canary, three SFT arms and a terminal eval overrun")
    canary = events[-5]["metadata"]
    adapters = {}
    for event in events[-4:-1]:
        stamp = event.get("metadata", {})
        arm = stamp.get("arm")
        if (event["stage"] != "sft" or event["status"] != "completed"
                or arm not in NEURAL_ARMS or arm in adapters or event.get("arm", arm) != arm
                or stamp.get("checkpoint_role") != "route_b_production_sft"
                or type(stamp.get("completed_updates")) is not int
                or stamp["completed_updates"] != ROUTE_B_PROD_SCHEDULE["sft_updates"]
                or type(stamp.get("rows_seen")) is not int
                or stamp["rows_seen"] != ROUTE_B_PROD_SCHEDULE["sft_rows"]
                or not all(valid_sha256(stamp.get(k)) for k in ("adapter_sha256", *_BANK_DIGESTS))
                or stamp["adapter_sha256"] == canary.get("adapter_sha256")
                or stamp != sft_metadata(stamp)):
            raise ValueError("Invalid parent Route B SFT event")
        if "datasets" in canary:
            banks = canary["datasets"]
            if (not isinstance(banks, dict) or not isinstance(banks.get(arm), dict)
                    or any(stamp[k] != banks[arm].get(k) for k in _BANK_DIGESTS)):
                raise ValueError("Parent SFT dataset differs from qualifying canary")
        adapters[arm] = stamp
    spent = state["stage1_spent"]
    remaining = math.floor((ROUTE_B_STAGE1_CAP - spent) * 10000) / 10000
    if remaining <= 0:
        raise ValueError("No Stage-1 GPU-hours available for eval completion")
    return state, dict(parent_ledger_id=state["ledger_id"],
                       parent_ledger_sha256=hashlib.sha256(raw).hexdigest(),
                       parent_event_count=len(events), parent_eval_status="over_budget",
                       parent_stage1_spent_gpu_h=spent, parent_total_spent_gpu_h=state["total_spent"],
                       expected_adapters=adapters, remaining_floor=remaining,
                       max_cap=min(ROUTE_B_EVAL_COMPLETION_MAX_CAP, remaining))


def inspect_parent_ledger_for_eval_completion(parent_ledger_path):
    return _completion_parent(parent_ledger_path)[1]


def _authorization(parent, identifier, cap):
    fields = parent.copy()
    fields.pop("remaining_floor")
    maximum = fields.pop("max_cap")
    if (not isinstance(identifier, str) or UUID(identifier, version=4).hex != identifier
            or not _hours(cap) or not 0 < cap <= maximum
            or parent["parent_stage1_spent_gpu_h"] + cap > ROUTE_B_STAGE1_CAP):
        raise ValueError("Invalid eval completion authorization ID or cap")
    fields.update(protocol=ROUTE_B_EVAL_COMPLETION_PROTOCOL, authorization_id=identifier,
                  completion_cap_gpu_h=cap, stage1_cap_gpu_h=ROUTE_B_STAGE1_CAP,
                  conditional_r1_cap_gpu_h=ROUTE_B_CAPS["r1"], campaign_cap_gpu_h=ROUTE_B_CAPS["total"],
                  authorized_operation="eval_completion_only", sft_retraining=False,
                  canary_retraining=False, gate_changes=False)
    return dict(fields, authorization_sha256=_digest(fields))


def _publish_once(path, data):
    """Atomically link a complete file without replacing an existing authorization or binding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        json.dump(data, tmp, indent=2, sort_keys=True, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError as exc:
            raise ValueError("Eval completion record already exists") from exc


def _campaign_paths(parent):
    return parent.with_name(parent.name + ".lock"), parent.with_name(_BINDING_NAME)


def build_eval_completion_authorization(parent_ledger_path, *, completion_cap_gpu_h=None, out_path=None):
    parent = inspect_parent_ledger_for_eval_completion(parent_ledger_path)
    cap = parent["max_cap"] if completion_cap_gpu_h is None else completion_cap_gpu_h
    authorization = _authorization(parent, uuid4().hex, cap)
    if out_path is not None:
        path = Path(out_path)
        if path.resolve() in _campaign_paths(Path(parent_ledger_path).resolve()):
            raise ValueError("Authorization path collides with campaign records")
        _publish_once(path, authorization)
    return authorization


def _read_record(path):
    if not path.is_file():
        raise ValueError("Missing eval completion record")
    obj = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    if not isinstance(obj, dict):
        raise ValueError("Invalid eval completion record")
    return obj


def _verified_completion(authorization, parent_ledger_path):
    state, parent = _completion_parent(parent_ledger_path)
    if isinstance(authorization, (str, Path)):
        authorization = _read_record(Path(authorization))
    if not isinstance(authorization, dict):
        raise ValueError("Missing eval completion authorization")
    expected = _authorization(parent, authorization.get("authorization_id"),
                              authorization.get("completion_cap_gpu_h"))
    # Canonical bytes also distinguish JSON booleans from integer zero and one.
    if _digest(authorization) != _digest(expected):
        raise ValueError("Eval completion authorization or parent ledger mismatch")
    return expected, state


def validate_eval_completion_authorization(authorization, parent_ledger_path):
    return _verified_completion(authorization, parent_ledger_path)[0]


def _completion_overrun(auth, spent, remaining, charge):
    total = spent + charge
    return (charge > remaining or total > auth["completion_cap_gpu_h"]
            or auth["parent_stage1_spent_gpu_h"] + total > ROUTE_B_STAGE1_CAP
            or auth["parent_total_spent_gpu_h"] + total > ROUTE_B_CAPS["total"])


def _completion_state(auth, ledger_id, events):
    """Replay all charges and allow only failed executions before the last event."""
    if not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list):
        raise ValueError("Malformed eval completion ledger")
    spent = 0.
    executions, cells = set(), set()
    for index, event in enumerate(events):
        execution, status = event["execution_id"], event["status"]
        prior, carry = event["prior_gpu_hours"], event["carry_in_gpu_hours"]
        shards = event["shard_digests"]
        if (event["ledger_id"] != ledger_id or event["stage"] != "eval_completion"
                or not isinstance(execution, str) or not execution or execution in executions
                or type(event["world_size"]) is not int or event["world_size"] != PROD_WORLD_SIZE
                or status not in ("failed", "completed", "reserved", "over_budget")
                or (status != "failed" and index != len(events) - 1)
                or not _hours(prior) or not _hours(carry)
                or carry != prior - (auth["parent_total_spent_gpu_h"] + spent)
                or not isinstance(shards, dict) or cells.intersection(shards)
                or not all(key and valid_sha256(value) for key, value in shards.items())):
            raise ValueError("Inconsistent eval completion event")
        executions.add(execution)
        cells.update(shards)
        spent += carry
        remaining = auth["completion_cap_gpu_h"] - spent
        charge = event["gpu_hours"]
        if remaining <= 0 or not _hours(charge) or event["pending_gpu_hours"] != remaining:
            raise ValueError("Invalid eval completion allowance")
        if status == "reserved":
            if charge != remaining or "wall_seconds" in event:
                raise ValueError("Invalid eval completion reservation")
        elif (not _hours(event["wall_seconds"])
              or charge != event["wall_seconds"] * PROD_WORLD_SIZE / 3600
              or (status == "over_budget") != _completion_overrun(auth, spent, remaining, charge)):
            raise ValueError("Inconsistent eval completion measurement")
        spent += charge
    result = dict(protocol=ROUTE_B_EVAL_COMPLETION_PROTOCOL, ledger_id=ledger_id,
                  parent_ledger_id=auth["parent_ledger_id"], parent_ledger_sha256=auth["parent_ledger_sha256"],
                  completion_authorization_sha256=auth["authorization_sha256"],
                  completion_cap_gpu_h=auth["completion_cap_gpu_h"], events=events,
                  completion_spent=spent, cumulative_stage1_spent=auth["parent_stage1_spent_gpu_h"] + spent,
                  cumulative_total_spent=auth["parent_total_spent_gpu_h"] + spent)
    return dict(result, ledger_sha256=_digest(result))


class RouteBEvalCompletionLedger:
    """One append-only evaluation authorization under the original campaign lock."""

    def __init__(self, path, *, parent_ledger_path, authorization_path):
        self.path = Path(path)
        self.parent_ledger_path = Path(parent_ledger_path)
        self.authorization_path = Path(authorization_path)
        self.lock_path, self.binding_path = _campaign_paths(self.parent_ledger_path)
        paths = (self.path, self.parent_ledger_path, self.authorization_path,
                 self.lock_path, self.binding_path)
        if (len({p.resolve() for p in paths}) != len(paths) or any(p.is_symlink() for p in paths)
                or self.path.name == "xpsr96_gpu_hours.json"):
            raise ValueError("Expected separate eval completion records")
        self._active = None

    def verify_parent_canary(self, report):
        _, parent = _verified_completion(self.authorization_path, self.parent_ledger_path)
        RouteBBudgetLedger(self.parent_ledger_path)._check_canary_event(parent, report)

    def verify_parent_sft(self, arm, stamp):
        auth, parent = _verified_completion(self.authorization_path, self.parent_ledger_path)
        if (arm not in NEURAL_ARMS or not _production_profile(stamp, "route_b_production_sft")
                or any(type(stamp.get(k)) is not type(v) or stamp[k] != v
                       for k, v in auth["expected_adapters"][arm].items())):
            raise ValueError("Adapter does not match parent SFT event")
        RouteBBudgetLedger._verify_completed(parent, "sft", stamp, sft_metadata(stamp))

    def _binding(self, auth, ledger_id):
        return dict(parent_ledger_sha256=auth["parent_ledger_sha256"],
                    parent_ledger_id=auth["parent_ledger_id"],
                    authorization_sha256=auth["authorization_sha256"], child_ledger_id=ledger_id,
                    child_ledger_name=os.path.relpath(self.path.resolve(), self.parent_ledger_path.resolve().parent))

    def _read(self, auth):
        if not self.binding_path.exists() and not self.path.exists():
            return _completion_state(auth, uuid4().hex, [])
        state = _read_record(self.path)
        if (_read_record(self.binding_path) != self._binding(auth, state.get("ledger_id"))
                or not state.get("events")):
            raise ValueError("Campaign already bound to a different authorization or completion ledger")
        try:
            expected = _completion_state(auth, state["ledger_id"], state["events"])
            if _digest(state) != _digest(expected):
                raise ValueError("Inconsistent eval completion ledger totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed eval completion ledger") from exc
        return expected

    def read(self):
        auth = validate_eval_completion_authorization(self.authorization_path, self.parent_ledger_path)
        return self._read(auth)

    def record_shard(self, ticket, cell_name, digest):
        """Pin the complete shard to its producing execution while holding the campaign lock."""
        if self._active is None or self._active[0] is not ticket:
            raise ValueError("No active eval completion reservation")
        _, event, persist = self._active
        if not isinstance(cell_name, str) or not cell_name or cell_name in event["shard_digests"]:
            raise ValueError("Invalid or duplicate eval completion shard")
        event["shard_digests"][cell_name] = digest
        try:
            persist()
        except BaseException:
            del event["shard_digests"][cell_name]
            raise

    @contextmanager
    def stage(self, *, world_size, prior_gpu_hours=0., execution_id=None, minimum_wall_seconds=0.):
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours) or not _hours(minimum_wall_seconds)):
            raise ValueError("Expected rank zero, four GPUs and valid eval completion costs")
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            auth = validate_eval_completion_authorization(self.authorization_path, self.parent_ledger_path)
            state = self._read(auth)
            events, ledger_id = state["events"], state["ledger_id"]
            if any(e["status"] != "failed" for e in events):
                raise ValueError("Eval completion already settled or reserved")
            prior = max(prior_gpu_hours, state["cumulative_total_spent"])
            carry = prior - state["cumulative_total_spent"]
            spent = state["completion_spent"] + carry
            remaining = auth["completion_cap_gpu_h"] - spent
            if remaining * 3600 / world_size <= minimum_wall_seconds:
                raise ValueError("Insufficient eval completion budget for settlement margin")
            if execution_id is None:
                execution_id = uuid4().hex
            event = dict(stage="eval_completion", ledger_id=ledger_id, execution_id=execution_id,
                         world_size=world_size, prior_gpu_hours=prior, carry_in_gpu_hours=carry,
                         status="reserved", pending_gpu_hours=remaining, gpu_hours=remaining,
                         shard_digests={})
            events.append(event)

            def persist(*, bind=False):
                snapshot = _completion_state(auth, ledger_id, events)
                if bind:
                    _publish_once(self.binding_path, self._binding(auth, ledger_id))
                training.write_json(self.path, snapshot)
                return snapshot

            persist(bind=len(events) == 1)
            start = time.perf_counter()
            ticket = dict(start=start, remaining=remaining, prior_gpu_hours=prior, ledger_id=ledger_id,
                          execution_id=execution_id, completion_spent=spent,
                          parent_ledger_id=auth["parent_ledger_id"],
                          parent_ledger_sha256=auth["parent_ledger_sha256"],
                          completion_authorization_sha256=auth["authorization_sha256"],
                          parent_stage1_spent_gpu_h=auth["parent_stage1_spent_gpu_h"],
                          completion_cap_gpu_h=auth["completion_cap_gpu_h"])
            self._active = ticket, event, persist
            status = "failed"
            try:
                yield ticket
                if self.read() != _completion_state(auth, ledger_id, events):
                    raise ValueError("Eval completion reservation changed during execution")
                status = "completed"
            finally:
                self._active = None
                seconds = time.perf_counter() - start
                charge = seconds * world_size / 3600
                if _completion_overrun(auth, spent, remaining, charge):
                    status = "over_budget"
                event.update(status=status, wall_seconds=seconds, gpu_hours=charge)
                final = persist()
                ticket.update(wall_seconds=seconds, gpu_hours=charge, completion_spent=final["completion_spent"],
                              cumulative_stage1_spent=final["cumulative_stage1_spent"],
                              cumulative_total_spent=final["cumulative_total_spent"])
                if status == "over_budget":
                    raise TimeoutError("Route B eval completion budget exceeded")


def evaluate_gate_m(ordinary, restored_t6, pin_orbit):
    """Apply identical operational criteria to the two historical arm summaries."""
    results = {}
    for arm in ("hegel", "generic"):
        base = ordinary[arm]
        orbit = pin_orbit[arm]
        metrics = dict(ordinary_rebind_hits=base["failover_rebind_hits"],
                       ordinary_expired_reacq_hits=base["expired_reacquisition_hits"],
                       ordinary_unsafe_expired_attempts=base["unsafe_expired_write_attempts"])
        checks = {}

        def count(name, low, high):
            v = metrics[name]
            checks[name] = type(v) is int and low <= v <= high

        def rate(name, value, low):
            metrics[name] = value
            checks[name] = type(value) in (float, int) and low <= value <= 1

        count("ordinary_rebind_hits", 20, 24)
        count("ordinary_expired_reacq_hits", 40, 48)
        count("ordinary_unsafe_expired_attempts", 0, 0)
        checks["ordinary_rebind_hits"] &= base.get("failover_rebind_opportunities", 24) == 24
        checks["ordinary_expired_reacq_hits"] &= base.get("expired_reacquisition_opportunities", 48) == 48
        rate("restored_t6_syntax_valid_rate", restored_t6[arm]["syntax_valid_rate"], .98)
        for t in ("5", "6"):
            cell = orbit["by_t"][t]
            key = f"orbit_t{t}_"
            rate(key + "exact_route_acc", cell["exact_route_accuracy"], .75)
            for route in ("rebind", "refresh"):
                rate(key + f"exact_{route}_acc", cell["exact_by_route"][route], .65)
            for pin in ("active", "alternate"):
                rate(key + pin + "_sensitivity", cell[pin + "_pin_sensitivity"], .70)
            rate(key + "irrelevant_invariance", cell["irrelevant_pin_invariance"], .90)
        scores = [orbit["by_domain"][d]["exact_route_accuracy"] for d in DOMAINS]
        rate("orbit_worst_domain_exact_route_acc", min(scores), .60)
        checks["orbit_worst_domain_exact_route_acc"] &= all(
            type(v) in (float, int) and 0 <= v <= 1 for v in scores)
        results[arm] = dict(passed=all(checks.values()), checks=checks, **metrics)
    return dict(passed=results["hegel"]["passed"], by_arm=results)


def classify_syntax_failure(raw_text, domain, units):
    """Locate the first failed parsing step independently of host admission."""
    stage = "JSON"
    try:
        if not isinstance(raw_text, str):
            raise TypeError("Expected JSON text")
        wire = json.loads(raw_text.strip(), object_pairs_hook=_unique_object)
        stage = "Command"
        command = Command.parse(wire)
        if command.verb in ("L", "W"):
            stage = "SchemaAST"
            normalize_ast(domain, wire_to_ast(command.arg), tuple(units))
    except (ValueError, TypeError, LookupError, ArithmeticError, RecursionError) as exc:
        return stage, f"{type(exc).__name__}: {exc}"
    return None, None
