"""Route B1b campaign accounting, prospective mechanism gate and parser diagnostics."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time
from uuid import uuid4

from .. import _g1_training as training
from .domain_views import normalize_ast, wire_to_ast
from .neural_protocol import (
    NEURAL_ARMS, PROD_WORLD_SIZE, _hours, _unique_object, canary_metadata, valid_sha256,
)
from .types import Command, DOMAINS

ROUTE_B_PROTOCOL = "xpsr96_route_b_b1b_v1"
ROUTE_B_PROD_SCHEDULE = dict(lr=1e-4, warmup_steps=32, sft_updates=256, sft_rows=8192,
                             batch_size=32, precision="fp16")
ROUTE_B_CAPS = dict(canary=1.0, sft=11.0, eval=5.0, r1=23.0, total=40.0)
ROUTE_B_STAGE1_CAP = 17.0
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
