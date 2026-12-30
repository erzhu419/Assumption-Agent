"""Prospective gates and measured four-rank accounting for the Hegel CHECK probe."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
from hashlib import sha256
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import stat
import tempfile
import time
from uuid import uuid4

from .. import _g1_training as training
from .neural_data import _digest
from .neural_protocol import PROD_WORLD_SIZE, _hours, _unique_object, valid_sha256
from .route_c_data import RECOVERIES
from .types import DOMAINS


ROUTE_C_C3P2_PROTOCOL = "xpsr96_route_c_c3p2_v1"
ROUTE_C_C3P2_LEDGER_NAME = "xpsr96_route_c_c3p2_gpu_hours.json"
ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME = "xpsr96_route_c_c3p2_diag_gate_receipt.json"
ROUTE_C_C3P2_RECEIPT_KEY_NAME = "xpsr96_route_c_c3p2_receipt_key.hex"
ROUTE_C_C3P2_TRAIN_MARKER_NAME = "xpsr96_route_c_c3p2_train_consumed.json"
ROUTE_C_C3P2_DIAG_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2_diag_eval_consumed.json"
ROUTE_C_C3P2_EXEC_EVAL_MARKER_NAME = "xpsr96_route_c_c3p2_exec_eval_consumed.json"
ROUTE_C_C3P2_STAGE_CAPS = dict(canary=0.20, train=1.55, diag_eval=0.70, exec_eval=1.05, total=3.50)
ROUTE_C_C3P2_MARGIN_SECONDS = 30.0
ROUTE_C_C3P2_SCHEDULE = dict(
    lr=5e-5, min_lr=1e-5, warmup_steps=16, constant_until_step=192, updates=256,
    rows=4096, epochs=2, batch_size=32, check_weight=0.35, verb_weight=0.40,
    wire_weight=0.25, max_grad_norm=1.0, precision="fp16")
ROUTE_C_C3P2_GRAD_DIAG_STEPS = (1, 64, 128, 192, 256)
ROUTE_C_C3P2_CUBE_BATCH_SIZE = 8
ROUTE_C_C3P2_PARITY_BATCH_SIZE = 4
ROUTE_C_C3P2_EVAL_BATCH_SIZE = 4
ROUTE_C_C3P2_NLL_PARITY_ATOL = 0.05
ROUTE_C_C3P2_NVML_LIMIT_BYTES = 9_500_000_000
SOURCE_ADAPTER_SHA256 = "4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8"
SOURCE_PARENT_LEDGER_SHA256 = "904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a"

_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic")
_SECONDS_PER_GPU_H = 3600 / PROD_WORLD_SIZE


def current_implementation_files_sha256():
    """Bind the bytes of the three deployed modules, including archive deployments."""
    directory = Path(__file__).resolve().parent
    return {name: sha256((directory / name).read_bytes()).hexdigest()
            for name in ("route_c_p2_data.py", "route_c_p2_protocol.py", "route_c_p2_runner.py")}


def c3p2_lr_multiplier(step):
    """Linear warmup, plateau through update 192, then cosine decay to the floor."""
    s = ROUTE_C_C3P2_SCHEDULE
    if type(step) is not int or not 1 <= step <= s["updates"]:
        raise ValueError("Expected a C3-P2 optimizer update in 1..256")
    if step <= s["warmup_steps"]:
        return step / s["warmup_steps"]
    plateau = s["constant_until_step"]
    if step <= plateau:
        return 1.
    floor = s["min_lr"] / s["lr"]
    phase = math.pi * (step - plateau) / (s["updates"] - plateau)
    return floor + (1 - floor) * (1 + math.cos(phase)) / 2


def c3p2_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h):
    """Reserve the execution baseline even when the canary predicts a cheaper rollout."""
    costs = (canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h)
    if not all(map(_hours, costs)):
        raise ValueError("Invalid C3-P2 projection")
    caps = ROUTE_C_C3P2_STAGE_CAPS
    total = math.fsum(costs)
    passed = (canary_gpu_h <= caps["canary"] and train_proj_gpu_h <= caps["train"]
              and math.fsum(costs[:3]) <= caps["total"] - caps["exec_eval"]
              and total <= caps["total"])
    return dict(train_proj_gpu_h=train_proj_gpu_h, diag_eval_proj_gpu_h=diag_eval_proj_gpu_h,
                exec_eval_proj_gpu_h=exec_eval_proj_gpu_h, total_proj_gpu_h=total, repricing_passed=passed)


def check_c3p2_budget(stage, prior_gpu_hours, pending=0.):
    """Return the prospective allowance. Only evaluations inherit settled underspend."""
    if stage not in _STAGES or not _hours(prior_gpu_hours) or not _hours(pending):
        raise ValueError("Invalid C3-P2 GPU-hour reservation")
    caps = ROUTE_C_C3P2_STAGE_CAPS
    # Compute in four-GPU wall seconds so the exact 945-second boundary is inclusive.
    remaining = caps["total"] * _SECONDS_PER_GPU_H - prior_gpu_hours * _SECONDS_PER_GPU_H
    if stage in ("canary", "train"):
        remaining = min(remaining, caps[stage] * _SECONDS_PER_GPU_H)
    elif stage == "diag_eval":
        remaining -= caps["exec_eval"] * _SECONDS_PER_GPU_H
    allowance = remaining / _SECONDS_PER_GPU_H
    if pending > allowance:
        raise ValueError("C3-P2 GPU-hour budget exceeded")
    return allowance


def _reservation(ledger_id, stage, events):
    if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
            or any(e["status"] != "completed" for e in events)):
        raise ValueError("Duplicate, failed or out-of-order C3-P2 stage")
    if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
        raise ValueError("C3-P2 canary repricing failed")
    if stage == "exec_eval" and events[2]["metadata"]["p2_g1_passed"] is not True:
        raise ValueError("C3-P2 execution requires a passing P2-G1 receipt")
    prior = math.fsum(e["gpu_hours"] for e in events)
    allowance = check_c3p2_budget(stage, prior)
    wall = allowance * _SECONDS_PER_GPU_H
    if wall <= ROUTE_C_C3P2_MARGIN_SECONDS:
        raise ValueError("Insufficient C3-P2 time for settlement")
    return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=PROD_WORLD_SIZE,
                prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                wall_allowance=wall)


def _overrun(reservation, seconds):
    return (seconds > reservation["wall_allowance"]
            or reservation["prior_gpu_hours"] + seconds / _SECONDS_PER_GPU_H
            > ROUTE_C_C3P2_STAGE_CAPS["total"])


def _canary_prices(charge, metadata):
    return c3p2_repricing(charge, metadata.get("train_proj_gpu_h"),
                          metadata.get("diag_eval_proj_gpu_h"), metadata.get("exec_eval_proj_gpu_h"))


def _check_metadata(stage, metadata, charge, binding, events):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C3-P2 completion metadata")
    json.dumps(metadata, allow_nan=False, sort_keys=True)
    adapter = metadata.get("adapter_sha256")
    if stage == "canary":
        prices = _canary_prices(charge, metadata)
        if (metadata.get("repricing_passed") is not prices["repricing_passed"]
                or not _hours(metadata.get("total_proj_gpu_h"))
                or metadata["total_proj_gpu_h"] != prices["total_proj_gpu_h"]
                or metadata.get("adapter_sha256", binding["source_adapter_sha256"])
                != binding["source_adapter_sha256"]):
            raise ValueError("Inconsistent C3-P2 canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C3-P2 trained adapter")
    else:
        if "adapter_sha256" in metadata and adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C3-P2 evaluation adapter mismatch")
        if stage == "diag_eval" and (type(metadata.get("p2_g1_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C3-P2 diagnostic receipt metadata")


def _snapshot(ledger_id, binding, events):
    """Replay the entire ordered campaign, including any unfinished reservation."""
    if (not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list)
            or not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C3-P2 ledger identity or implementation digest")
    if not binding["synthetic"] and (binding["source_adapter_sha256"] != SOURCE_ADAPTER_SHA256
                                     or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C3-P2 requires the frozen Route B source")
    spent = dict.fromkeys(_STAGES, 0.)
    for i, event in enumerate(events):
        stage, status = event["stage"], event["status"]
        expected = _reservation(ledger_id, stage, events[:i])
        if status != "reserved":
            seconds = event["wall_seconds"]
            if (status not in ("failed", "over_budget", "completed") or not _hours(seconds)
                    or (status == "over_budget") != _overrun(expected, seconds)):
                raise ValueError("Inconsistent C3-P2 measured status")
            charge = seconds / _SECONDS_PER_GPU_H
            expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
            if status == "completed":
                _check_metadata(stage, event["metadata"], charge, binding, events)
                expected["metadata"] = event["metadata"]
            else:
                expected["p2_g3"] = evaluate_p2_g3(None, technical_stop=True)
        if _digest(event) != _digest(expected):
            raise ValueError("Inconsistent C3-P2 reservation or settlement")
        spent[stage] = event["gpu_hours"]
    result = dict(protocol=ROUTE_C_C3P2_PROTOCOL, ledger_id=ledger_id, **binding,
                  caps=dict(ROUTE_C_C3P2_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                  events=events, stage_spent=spent, total_spent=math.fsum(spent.values()))
    return dict(result, ledger_sha256=_digest(result))


def _read_record(path, digest=None):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing or invalid C3-P2 campaign record")
    raw = path.read_bytes()
    if digest is not None and not hmac.compare_digest(sha256(raw).hexdigest(), digest):
        raise ValueError("C3-P2 diagnostic gate receipt digest mismatch")
    record = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(record, dict):
        raise ValueError("Expected a C3-P2 JSON object")
    return record


def _publish_once(path, record):
    """Atomically publish a complete record without replacing an existing path."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        json.dump(record, tmp, indent=2, sort_keys=True, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name, path)


def _create_receipt_key(path):
    """Publish a complete, private key once while the campaign lock is held."""
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii") as tmp:
        os.fchmod(tmp.fileno(), 0o600)
        tmp.write(secrets.token_hex(32))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def _read_receipt_key(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_nlink != 1 or info.st_size != 64):
                raise ValueError("Expected an independent private C3-P2 receipt key")
            key = bytes.fromhex(handle.read(65).decode("ascii"))
    except OSError as exc:
        raise ValueError("Missing or inaccessible C3-P2 receipt key") from exc
    if len(key) != 32:
        raise ValueError("Invalid C3-P2 receipt key")
    return key


def sign_c3p2_diag_receipt(receipt_body: dict, key_path: Path) -> dict:
    """Bind both digests to the same unsigned diagnostic receipt body."""
    if "receipt_sha256" in receipt_body or "hmac_sha256" in receipt_body:
        raise ValueError("Expected an unsigned C3-P2 receipt body")
    raw = json.dumps(receipt_body, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    signature = hmac.new(_read_receipt_key(key_path), raw, sha256).hexdigest()
    return dict(receipt_body, receipt_sha256=_digest(receipt_body), hmac_sha256=signature)


def verify_c3p2_diag_receipt(receipt: dict, key_path: Path) -> bool:
    """Reject missing, malformed or unauthenticated receipts and unavailable keys."""
    if not isinstance(receipt, dict):
        return False
    body = receipt.copy()
    signature = body.pop("hmac_sha256", None)
    digest = body.pop("receipt_sha256", None)
    if not isinstance(signature, str) or not isinstance(digest, str):
        return False
    try:
        expected = sign_c3p2_diag_receipt(body, key_path)
        return (hmac.compare_digest(signature, expected["hmac_sha256"])
                and hmac.compare_digest(digest, expected["receipt_sha256"]))
    except (TypeError, ValueError):
        return False


class RouteCC3P2Ledger:
    """One locked campaign with rollback-resistant markers for the three paid continuations."""

    def __init__(self, path=ROUTE_C_C3P2_LEDGER_NAME, *, synthetic=False):
        self.path = Path(path)
        self.synthetic = synthetic
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_"))):
            raise ValueError("Legacy and Route A, B and C3-P1 records are closed")
        self.lock_path = self.path.with_name(ROUTE_C_C3P2_LEDGER_NAME + ".lock")
        self.receipt_path = self.path.with_name(ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME)
        self.key_path = self.path.with_name(ROUTE_C_C3P2_RECEIPT_KEY_NAME)
        self.marker_paths = dict(train=self.path.with_name(ROUTE_C_C3P2_TRAIN_MARKER_NAME),
                                 diag_eval=self.path.with_name(ROUTE_C_C3P2_DIAG_EVAL_MARKER_NAME),
                                 exec_eval=self.path.with_name(ROUTE_C_C3P2_EXEC_EVAL_MARKER_NAME))
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C3-P2 campaign files")

    def _marker(self, stage, ledger_id, binding, events):
        return dict(stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if any(p.exists() for p in self.marker_paths.values()):
                raise ValueError("Missing C3-P2 ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C3P2_PROTOCOL, ledger_id=uuid4().hex, events=[],
                        caps=dict(ROUTE_C_C3P2_STAGE_CAPS), schedule=dict(ROUTE_C_C3P2_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = _snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C3-P2 ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C3-P2 ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C3-P2 {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C3-P2 {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C3-P2 locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        if (not verify_c3p2_diag_receipt(receipt, self.key_path)
                or receipt.get("p2_g1_passed") is not True or receipt.get("ledger_id") != state["ledger_id"]
                or receipt.get("adapter_sha256") != state["events"][1]["metadata"]["adapter_sha256"]):
            raise ValueError("C3-P2 diagnostic gate receipt does not authorize execution")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Validate inputs under lock, reserve, then charge through final artifact publication."""
        if (training.rank() != 0 or type(world_size) is not int or world_size != PROD_WORLD_SIZE
                or not _hours(prior_gpu_hours)):
            raise ValueError("Expected a rank-zero C3-P2 writer and four ranks")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C3-P2 lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C3-P2 prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C3-P2 source, certificate or implementation binding changed")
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
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C3P2_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / _SECONDS_PER_GPU_H
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if _overrun(event, seconds):
                    event["status"] = "over_budget"
                    raise TimeoutError("C3-P2 GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C3-P2 reservation changed during execution")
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


def _rate(value, minimum):
    return type(value) in (float, int) and minimum <= value <= 1


def _diagnostic_checks(scores, bank):
    reordered = bank == "reordered_val"
    thresholds = dict(
        check_syntax_valid_rate=.99,
        exact_operand_tuple_rate=dict(train_ref=.95, standard_val=.90, reordered_val=.85)[bank],
        first_verb_accuracy=.75 if reordered else .85, w_accuracy=.90 if reordered else .95,
        r_accuracy=.65 if reordered else .75, o_accuracy=.65 if reordered else .75,
        active_pin_sensitivity=.70, alternate_pin_sensitivity=.70, irrelevant_peer_invariance=.90,
        worst_domain_role_accuracy=.65 if reordered else .75)
    if not reordered:
        thresholds["verb_acc_given_exact_operands"] = .95
    checks = {k: _rate(scores.get(k), v) for k, v in thresholds.items()}
    nll = scores.get("decision_nll")
    checks["decision_nll"] = _hours(nll) and nll <= (.65 if reordered else .50)
    if "by_domain_role" in scores:
        cells = scores["by_domain_role"]
        checks["worst_domain_role_accuracy"] &= (
            isinstance(cells, dict) and set(cells) == {f"{d}_t{t}" for d in DOMAINS for t in (5, 6)}
            and all(_rate(v, thresholds["worst_domain_role_accuracy"]) for v in cells.values())
            and scores.get("worst_domain_role_accuracy") == min(cells.values()))
    if "prompts" in scores:
        checks["prompts"] = (type(scores["prompts"]) is int
                             and scores["prompts"] == (384 if bank == "train_ref" else 1536))
    return checks


def evaluate_p2_g1(train_ref, standard_val, reordered_val):
    """Apply the frozen per-bank thresholds to the full prompt population."""
    banks = dict(train_ref=train_ref, standard_val=standard_val, reordered_val=reordered_val)
    checks = {name: _diagnostic_checks(scores, name) for name, scores in banks.items()}
    passed = {name: all(metrics.values()) for name, metrics in checks.items()}
    train = checks["train_ref"]
    return dict(passed=all(passed.values()), checks=checks, train_ref_passed=passed["train_ref"],
                standard_passed=passed["standard_val"], reordered_passed=passed["reordered_val"],
                train_extraction_passed=train["check_syntax_valid_rate"] and train["exact_operand_tuple_rate"])


def evaluate_p2_g2(exec_val, recovery_probes):
    """Require operational qualification and all four held-out recovery controls."""
    counts = dict(ordinary_episodes=192, pin_orbit_episodes=96, stale_deployments=0,
                  integrity_errors=0, host_operand_interventions=0)
    if "parity_count" in exec_val:
        counts["parity_count"] = 96
    checks = {k: type(exec_val.get(k)) is int and exec_val[k] == v for k, v in counts.items()}
    rates = dict(exec_valid_rate=.95, syntax_valid_rate=.99, discovery_lift_rate=.95, first_verb_parity=1.)
    checks.update({k: _rate(exec_val.get(k), v) for k, v in rates.items()})
    diff = exec_val.get("decision_nll_abs_diff_max")
    checks["decision_nll_abs_diff_max"] = _hours(diff) and diff <= ROUTE_C_C3P2_NLL_PARITY_ATOL
    recovery = recovery_probes.get("by_class", recovery_probes)
    if "prompts" in recovery_probes:
        checks["recovery_prompts"] = (type(recovery_probes["prompts"]) is int
                                      and recovery_probes["prompts"] == 256)
    for name in RECOVERIES:
        checks[name] = isinstance(recovery, dict) and _rate(recovery.get(name), .85)
    return dict(passed=all(checks.values()), checks=checks)


def evaluate_p2_g3(p2_g1, p2_g2=None, *, technical_stop=False):
    """Classify incomplete stages separately from measured policy failures."""
    if technical_stop or p2_g1 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2_g1["train_extraction_passed"]:
        return "EXTRACTION_BOTTLENECK_ON_TRAIN"
    # Use the same per-bank thresholds as P2-G1, including both conditional verb tests.
    checks = p2_g1["checks"]
    standard = checks["standard_val"]
    if (not (standard["check_syntax_valid_rate"] and standard["exact_operand_tuple_rate"])
            and checks["train_ref"]["verb_acc_given_exact_operands"]
            and standard["verb_acc_given_exact_operands"]):
        return "EXTRACTION_GENERALIZATION_GAP"
    if not p2_g1["train_ref_passed"] or not p2_g1["standard_passed"]:
        return "COMPARISON_BOTTLENECK_AFTER_EXTRACTION"
    if not p2_g1["reordered_passed"]:
        return "POSITIONAL_DEPENDENCE_PERSISTS"
    if p2_g2 is None:
        return "INCONCLUSIVE_TECHNICAL_STOP"
    if not p2_g2["passed"]:
        return "EXECUTION_INTEGRATION_BOTTLENECK"
    return "ADVANCE_TO_3ARM_C2"
