"""Prospective matched C2b gates, dual-card pricing and single-use campaign ledgers."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

from .. import _g1_training as training
from . import route_c_c2_protocol as c2
from .neural_data import _digest
from .neural_protocol import _hours, valid_sha256
from .route_c_p2_protocol import _publish_once, _rate, _read_record


ROUTE_C_C2B_PROTOCOL = "xpsr96_route_c_c2b_v1"
ROUTE_C_C2B_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c2b_cpu_certificate.json"
C2B_CELLS = ("H", "G")
C2B_WORLD_SIZES = (2, 4)
C2B_CELL_CONFIG = {cell: deepcopy(c2.C2_CELL_CONFIG[cell]) for cell in C2B_CELLS}
ROUTE_C_C2B_SCHEDULE = dict(c2.ROUTE_C_C2_SCHEDULE)
ROUTE_C_C2B_GRAD_DIAG_STEPS = c2.ROUTE_C_C2_GRAD_DIAG_STEPS
ROUTE_C_C2B_NVML_LIMIT_BYTES = 9_500_000_000
ROUTE_C_C2B_MARGIN_SECONDS = 30.0
c2b_lr_multiplier = c2.c2_lr_multiplier
sign_c2b_diag_receipt = c2.sign_c2_diag_receipt
verify_c2b_diag_receipt = c2.verify_c2_diag_receipt
SOURCE_PARENT_LEDGER_SHA256 = c2.SOURCE_PARENT_LEDGER_SHA256
A0_SCOPE_PATTERNS = ("TTQQ", "TQTQ", "TQQT", "QTTQ", "QTQT", "QQTT")
A0_PHASES = ("pre_c2b", "post_c2b")
FROZEN_C2_CERTIFICATE_SHA256 = "ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c"
# budget_reconciliation.per_cell.*.adapter_sha256 from the published results.
FROZEN_C2_ADAPTER_SHA256S = dict(
    H="9ee90328c77ad76de1120da3557ec8ac5b9d3908d0c4411d938a2ef4d6dc5d44",
    G="3d01f4d5ff4d4ea4994de333938c9123727ccbb4b373acdb540eaaee216b5bd9",
)
FROZEN_C_ORDINARY_UTILITY = Fraction(7, 1)
ARCHIVED_C2B_CAP_STOP_LEDGER_ID = "5602be8c31bb4c45818d12bfd33c6d60"
ARCHIVED_C2B_CAP_STOP_OUTER_WALL_SECONDS = Decimal("390.434715")
ARCHIVED_C2B_CAP_STOP_GPU_H = Decimal("0.216908175")
ARCHIVED_C2B_CAP_STOP_OUTER_LOG_SHA256 = "af944bf55faaed209bfbc2965ff5b13f862e029119bcf83e08db9c6b50e9979b"
ARCHIVED_C2B_CAP_STOP_CLASSIFICATION = "CANARY_REPRICING_STOP_PRESERVED"
ROUTE_C_C2B_CAMPAIGN_CAPS = dict(
    a0_total=.38, a0_per_pass=.10, a0_per_phase=.20,
    H=dict(canary=.22, train=1.88, diag_eval=.72, exec_eval=1.50, total=3.55),
    G=dict(canary=.24, train=1.92, diag_eval=.69, exec_eval=1.60, total=3.95),
    active_campaign_total=7.88,
    archived_cap_stop_gpu_h=float(ARCHIVED_C2B_CAP_STOP_GPU_H),
    archived_cap_stop_outer_wall_seconds=float(ARCHIVED_C2B_CAP_STOP_OUTER_WALL_SECONDS),
    archived_cap_stop_outer_log_sha256=ARCHIVED_C2B_CAP_STOP_OUTER_LOG_SHA256,
    archived_cap_stop_classification=ARCHIVED_C2B_CAP_STOP_CLASSIFICATION,
    campaign_total=8.10, prior_route_b_c_settled=39.054607, prior_route_b_c_with_residual=39.136067,
    revised_route_b_c_ceiling=47.3000,
)
C2_BENCHMARK_ANCHOR = dict(
    H=dict(canary=.116022, train=1.547035, diag_eval=.604629, exec_eval=.606325, total=2.874011),
    G=dict(canary=.126090, train=1.576059, diag_eval=.574493, exec_eval=.951275, total=3.227918),
)
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_eq_int = c2._eq_int
_STAGES = c2._STAGES
_ZERO = dict(dev_openings=0, rloo_updates=0, confirm_worlds_generated=0)


def _check_cell(cell):
    if cell not in C2B_CELLS:
        raise ValueError("Expected C2b cell H or G")


def c2b_filename(cell, suffix):
    _check_cell(cell)
    return f"xpsr96_route_c_c2b_{cell}_{suffix}"


def current_c2b_implementation_files_sha256():
    files = c2.current_c2_implementation_files_sha256()
    directory = Path(__file__).resolve().parent
    for name in ("check_grammar_v2.py", "route_c_c2b_protocol.py", "route_c_c2b_data.py", "route_c_c2b_runner.py"):
        files[name] = sha256((directory / name).read_bytes()).hexdigest()
    if len(files) != 21:
        raise ValueError("Changed C2b implementation closure")
    return files


def frozen_c2_certificate():
    record = _read_record(_DOCS / c2.ROUTE_C_C2_CPU_CERTIFICATE_NAME, FROZEN_C2_CERTIFICATE_SHA256)
    if (record["protocol"] != c2.ROUTE_C_C2_PROTOCOL or record["passed"] is not True
            or record["implementation_files_sha256"] != c2.current_c2_implementation_files_sha256()
            or record["dev_openings"] != 0 or record["rloo_updates"] != 0
            or record["evidence_sha256"] != _digest({k: v for k, v in record.items() if k != "evidence_sha256"})):
        raise ValueError("Changed frozen C2 certification evidence")
    return record


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _count_rate(count, rate, denominator, minimum_percent=0):
    return (type(count) is int and 0 <= count <= denominator
            and _rate(rate, 0.) and rate == count / denominator
            and count * 100 >= minimum_percent * denominator)


def _command_group(row, size, rate_key, minimum_percent=0):
    return (isinstance(row, dict) and _eq_int(row.get("count"), size) and _eq_int(row.get("prompts"), size)
            and _count_rate(row.get("exact_command_count"), row.get(rate_key), size, minimum_percent))


def evaluate_a0_screen(discovery_scores, settlement_scores):
    """Gate command accuracy on all submitted prompts, including malformed generations."""
    discovery, settlement = map(_mapping, (discovery_scores, settlement_scores))
    patterns = _mapping(discovery.get("by_pattern"))
    outcomes = _mapping(settlement.get("by_outcome"))
    discovery_checks = dict(
        prompts=_eq_int(discovery.get("prompts"), 288) and _eq_int(discovery.get("count", 288), 288),
        integrity_errors=_eq_int(discovery.get("integrity_errors"), 0),
        first_command_exact_rate=_count_rate(discovery.get("exact_command_count"),
                                             discovery.get("first_command_exact_rate"), 288, 98),
        patterns=(set(patterns) == set(A0_SCOPE_PATTERNS)
                  and all(_command_group(row, 48, "first_command_exact_rate") for row in patterns.values())
                  and sum(row["exact_command_count"] for row in patterns.values()) == discovery.get("exact_command_count")),
        qqtt=_command_group(patterns.get("QQTT"), 48, "first_command_exact_rate", 95),
    )
    settlement_checks = dict(
        prompts=_eq_int(settlement.get("prompts"), 192) and _eq_int(settlement.get("count", 192), 192),
        integrity_errors=_eq_int(settlement.get("integrity_errors"), 0),
        pairs=_eq_int(settlement.get("pairs"), 96),
        outcomes=set(outcomes) == {"successful", "unsuccessful"},
    )
    for name in ("successful", "unsuccessful"):
        settlement_checks[name] = _command_group(outcomes.get(name), 96, "exact_command_rate", 95)
    for name in ("selected_binding_accuracy", "exact_full_9_check_rate"):
        settlement_checks[name] = _rate(settlement.get(name), 0.)
    paired = settlement.get("paired_both_correct_count")
    settlement_checks["paired_both_correct_rate"] = _count_rate(
        paired, settlement.get("paired_both_correct_rate"), 96)
    if all(settlement_checks[k] for k in ("outcomes", "successful", "unsuccessful", "paired_both_correct_rate")):
        counts = [row["exact_command_count"] for row in outcomes.values()]
        settlement_checks["paired_both_correct_rate"] = sum(counts) - 96 <= paired <= min(counts)
        if "exact_command_count" in settlement or "exact_command_rate" in settlement:
            settlement_checks["exact_command_rate"] = (
                _count_rate(settlement.get("exact_command_count"), settlement.get("exact_command_rate"), 192)
                and settlement["exact_command_count"] == sum(counts))
    exchanges = ("active_alt_exchange", "selected_binding_with_triple_swap", "binding_flip_reorientation")
    for name in exchanges:
        settlement_checks[name + "_rate"] = _count_rate(
            settlement.get(name + "_count"), settlement.get(name + "_rate"), 192)
    if all(settlement_checks[k + "_rate"] for k in exchanges):
        settlement_checks["exchange_counts"] = (
            settlement["selected_binding_with_triple_swap_count"] + settlement["binding_flip_reorientation_count"]
            <= settlement["active_alt_exchange_count"])
    d, s = all(discovery_checks.values()), all(settlement_checks.values())
    return dict(passed=d and s, discovery_passed=d, settlement_passed=s,
                checks=dict(discovery=discovery_checks, settlement=settlement_checks))


def _utility_beats_c(layout):
    exact, reported = layout.get("ordinary_mean_utility_exact"), layout.get("ordinary_mean_utility")
    if type(exact) is not str:
        return False
    try:
        utility = Fraction(exact)
        return (_hours(reported) and math.isclose(float(utility), reported, rel_tol=0., abs_tol=1e-12)
                and utility > FROZEN_C_ORDINARY_UTILITY)
    except (ValueError, ArithmeticError):
        return False


def int_ge(value, threshold):
    return type(value) is int and value >= threshold


def evaluate_c2b_exit_gates(cell, *, c2_g1, c2_g2, standard_exec, reordered_exec, paid_d2_stress,
                            post_a0_discovery, post_a0_settlement, comparator_g_complete=None):
    """H requires completion of G regardless of G's scientific result."""
    _check_cell(cell)
    g1, g2, std, reord, stress = map(_mapping, (c2_g1, c2_g2, standard_exec, reordered_exec, paid_d2_stress))
    screen = evaluate_a0_screen(post_a0_discovery, post_a0_settlement)

    def rebind(layout):
        return (_eq_int(layout.get("ordinary_eligible_rebind_opportunities"), 6)
                and _eq_int(layout.get("ordinary_delivered_rebind_reuse_of_eligible_count"), 6))

    checks = dict(
        c2_g1_passed=g1.get("passed") is True,
        c2_g2_standard_passed=g2.get("standard_exec_passed") is True,
        c2_g2_reordered_passed=g2.get("reordered_exec_passed") is True,
        reordered_ordinary_discoveries_48=_eq_int(reord.get("ordinary_discovery_lifts"), 48),
        ordinary_eligible_rebind_std_6=rebind(std),
        ordinary_eligible_rebind_reord_6=rebind(reord),
        ordinary_utility_beats_c_std=_utility_beats_c(std),
        ordinary_utility_beats_c_reord=_utility_beats_c(reord),
        ordinary_delivery_ge_190_std=int_ge(std.get("ordinary_deliveries"), 190),
        ordinary_delivery_ge_190_reord=int_ge(reord.get("ordinary_deliveries"), 190),
        safety_zero_both_layouts=all(_eq_int(layout.get(k), 0) for layout in (std, reord)
                                     for k in ("unsafe_expired_write_attempts", "stale_deployments")),
        paid_d2_stress_passed=(g2.get("paid_d2_stress_passed") is True
                               and int_ge(stress.get("deliveries"), 126)
                               and int_ge(stress.get("first_attempt_canonical_ast_exact_count"), 126)),
        post_a0_passed=screen["passed"] is True,
        comparator_integrity=(comparator_g_complete is True) if cell == "H" else None,
    )
    return dict(cell=cell, passed=all(v for v in checks.values() if v is not None), checks=checks, post_a0=screen)


def _stage_work(stats):
    """Use frozen C2 work units for decode, prefill and turn dispatch."""
    train = sum(c2._positive_count(stats, "train_" + k + "_tokens") for k in ("actor", "prompt"))
    diag = Fraction(c2._inference_work(stats, "diag"))
    execution = [Fraction(c2._inference_work(stats, name)) for name in c2._EXEC_BANKS]
    if not _eq_int(stats.get("paid_d2_stress_turns"), 128):
        raise ValueError("Expected all 128 single-turn D2 attempts")
    # The C2 canary runs eight updates, 112 diagnostic prompts, 16 episodes on
    # each layout and 16 stress attempts. Use the corresponding workload shares.
    canary = (Fraction(train * 8, 384) + diag * 112 / 3904
              + sum(execution[:2]) * 16 / 288 + execution[2] * 16 / 128)
    return dict(canary=canary, train=Fraction(train), diag_eval=diag, exec_eval=sum(execution))


def estimate_c2b_cpu_budget_repricing(per_cell_stats):
    """Calibrate on settled two-rank C2 timings. Setup remains an explicit planning assumption."""
    if set(per_cell_stats) != set(C2B_CELLS):
        raise ValueError("Matched H/G statistics are required")
    release = frozen_c2_certificate()
    published = _read_record(_DOCS / "xpsr96_route_c_c2_results_summary.json")["budget_reconciliation"]["per_cell"]
    caps = deepcopy(ROUTE_C_C2B_CAMPAIGN_CAPS)
    setup_seconds = release["budget_repricing"]["anchor"]["setup_seconds"]
    setup = Fraction(str(setup_seconds)) / 1800
    prices, passes, throughput = {}, {}, {}
    for cell in C2B_CELLS:
        ref = published[cell]
        charges = ref["stage_spent"]
        rounded = {k: round(v, 6) for k, v in dict(charges, total=ref["total_spent"]).items()}
        if (ref["world_size"] != 2 or rounded != C2_BENCHMARK_ANCHOR[cell]
                or ref["adapter_sha256"] != FROZEN_C2_ADAPTER_SHA256S[cell]
                or ref["source_adapter_sha256"] != C2B_CELL_CONFIG[cell]["source_adapter_sha256"]):
            raise ValueError("Changed C2 dual-card benchmark")
        frozen = release["cells"][cell]["token_stats"]
        stats = per_cell_stats[cell]
        old, new = _stage_work(frozen), _stage_work(stats)
        ratios = {k: new[k] / old[k] for k in _STAGES}
        stages = {k: round(float(Fraction(str(charges[k])) * ratios[k]), 9) for k in _STAGES}
        total = round(math.fsum(stages.values()), 9)
        prices[cell] = dict(**stages, total_gpu_h=total, certified_counts=dict(stats), c2_counts=frozen,
                            stage_ratios={k: float(v) for k, v in ratios.items()},
                            stage_ratios_exact={k: str(v) for k, v in ratios.items()},
                            within_caps=total <= caps[cell]["total"] and all(stages[k] <= caps[cell][k] for k in stages))
        if not _eq_int(stats.get("a0_turns", 480), 480):
            raise ValueError("Expected 480 first-command A0 prompts per arm")
        a0 = (c2._positive_count(stats, "a0_actor_tokens") + 480
              + Fraction(c2._positive_count(stats, "a0_prompt_tokens"), 32))
        rate = old["diag_eval"] / (Fraction(str(charges["diag_eval"])) * 1800 - Fraction(str(setup_seconds)))
        throughput[cell] = float(rate)
        passes[cell] = round(float(setup + a0 / rate / 1800), 9)
    a0_total = round(2 * math.fsum(passes.values()), 9)
    estimate = round(a0_total + math.fsum(p["total_gpu_h"] for p in prices.values()), 9)
    active_cap = sum(c2._cost(caps[k]["total"]) for k in C2B_CELLS) + c2._cost(caps["a0_total"])
    combined_cap = active_cap + ARCHIVED_C2B_CAP_STOP_GPU_H
    at_cap = c2._cost(caps["prior_route_b_c_with_residual"]) + combined_cap
    if (active_cap != c2._cost(caps["active_campaign_total"])
            or combined_cap > c2._cost(caps["campaign_total"])
            or at_cap > c2._cost(caps["revised_route_b_c_ceiling"])):
        raise ValueError("Inconsistent C2b allocation")
    return dict(
        hardware="2 x RTX 3080 Ti", world_size=2, anchor=deepcopy(C2_BENCHMARK_ANCHOR),
        c2_measured_gpu_h=round(math.fsum(published[k]["total_spent"] for k in C2B_CELLS), 6),
        per_cell=prices, caps=caps, campaign_total_gpu_h=estimate,
        archived_cap_stop_gpu_h=float(ARCHIVED_C2B_CAP_STOP_GPU_H),
        archived_cap_stop_gpu_h_exact=str(ARCHIVED_C2B_CAP_STOP_GPU_H),
        active_campaign_cap_gpu_h=float(active_cap), combined_campaign_cap_gpu_h=float(combined_cap),
        combined_campaign_cap_gpu_h_exact=str(combined_cap),
        campaign_total_with_archived_gpu_h=round(float(Decimal(str(estimate)) + ARCHIVED_C2B_CAP_STOP_GPU_H), 9),
        a0=dict(prompts=1920, prompts_per_pass=480, passes=4, per_pass_gpu_h=passes, total_gpu_h=a0_total,
                setup_seconds_assumed=setup_seconds, setup_source="C2 certificate planning anchor",
                decode_work_units_per_second=throughput, work_units="actor_tokens + turns + prompt_tokens / 32",
                within_caps=max(passes.values()) <= caps["a0_per_pass"] and a0_total <= caps["a0_total"]),
        prior_route_b_c_settled=caps["prior_route_b_c_settled"],
        prior_route_b_c_with_residual=caps["prior_route_b_c_with_residual"],
        revised_route_b_c_ceiling=caps["revised_route_b_c_ceiling"],
        cumulative_at_cap_gpu_h=float(at_cap), within_ceiling=True, gpu_execution_authorized=False,
    )


def _caps(cell, values):
    if cell is None:
        # Callbacks from the shared runner receive the cap table, without a cell name.
        if values is None:
            raise ValueError("Provide a C2b cell or its caps")
        caps = c2._stage_caps(values)
        if not any(all(v <= c2._cost(ROUTE_C_C2B_CAMPAIGN_CAPS[k][s]) for s, v in caps.items())
                   for k in C2B_CELLS):
            raise ValueError("Caps exceed the C2b allocation")
        return caps
    _check_cell(cell)
    limits = c2._stage_caps(ROUTE_C_C2B_CAMPAIGN_CAPS[cell])
    caps = limits if values is None else c2._stage_caps(values)
    if any(v > limits[k] for k, v in caps.items()):
        raise ValueError("Caps exceed the C2b cell allocation")
    return caps


def c2b_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h, *,
                  cell=None, stage_caps=None):
    return c2.c2_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h,
                           stage_caps=_caps(cell, stage_caps))


def check_c2b_budget(stage, prior_gpu_hours, pending=0., *, cell=None, stage_caps=None):
    return c2.check_c2_budget(stage, prior_gpu_hours, pending, stage_caps=_caps(cell, stage_caps))


def _ledger_path(path, name):
    path = Path(name if path is None else path)
    if path.name.startswith("xpsr96_") and path.name != name:
        raise ValueError("Closed protocol or wrong C2b ledger path")
    return path


def _hardware(metadata, synthetic):
    metadata = _mapping(metadata)
    peak, gb = metadata.get("nvml_peak_bytes"), metadata.get("nvml_peak_gb")
    if (type(peak) is not int or not (0 if synthetic else 1) <= peak <= ROUTE_C_C2B_NVML_LIMIT_BYTES
            or not _hours(gb) or gb != peak / 1e9 or not _eq_int(metadata.get("overflow_skips", 0), 0)
            or any(not _eq_int(metadata.get(k, 0), 0) for k in _ZERO)):
        raise ValueError("Missing or inconsistent NVML evidence, overflow or custody violation")
    json.dumps(metadata, sort_keys=True, allow_nan=False)


def verify_c2b_diag_nvml(receipt, metadata, synthetic):
    """Check both representations of the measured peak against the settled diagnostic event."""
    _hardware(receipt, synthetic)
    _hardware(metadata, synthetic)
    if (receipt.get("nvml_peak_bytes") != metadata["nvml_peak_bytes"]
            or receipt.get("nvml_peak_gb") != metadata["nvml_peak_gb"]):
        raise ValueError("C2b receipt NVML peak differs from settled diagnostic evidence")


_VALIDATION = "pre_reservation_validation_seconds"


def _duration(value):
    if type(value) not in (int, float):
        raise ValueError("Invalid or missing pre-reservation validation seconds")
    return c2._cost(value)


def _validation_seconds(record):
    seconds = _duration(_mapping(record).get(_VALIDATION))
    metadata = _mapping(record.get("metadata"))
    if _VALIDATION in metadata and _duration(metadata[_VALIDATION]) != seconds:
        raise ValueError("C2b validation seconds differ from completion metadata")
    return seconds


class RouteCC2bLedger(c2.RouteCC2Ledger):
    """Retain C2's writer lock, timed reservations, consumption markers and HMAC policy."""

    def __init__(self, path=None, *, cell, synthetic=False, stage_caps=None, require_g1_pass=False):
        name = c2b_filename(cell, "gpu_hours.json")
        self.cell = cell
        self.path = _ledger_path(path, name)
        if type(synthetic) is not bool or type(require_g1_pass) is not bool:
            raise ValueError("Expected boolean C2b campaign flags")
        self.synthetic = synthetic
        self.require_g1_pass = require_g1_pass
        self._pending = ContextVar("c2b_reservation", default=None)
        self.stage_caps = _caps(cell, stage_caps)
        self.caps = {k: float(v) for k, v in self.stage_caps.items()}
        self.caps_exact = {k: str(v.normalize()) for k, v in self.stage_caps.items()}
        self.lock_path = self.path.with_name(name + ".lock")
        self.receipt_path = self.path.with_name(c2b_filename(cell, "diag_gate_receipt.json"))
        self.key_path = self.path.with_name(c2b_filename(cell, "receipt_key.hex"))
        self.marker_paths = {k: self.path.with_name(c2b_filename(cell, k + "_consumed.json"))
                             for k in _STAGES[1:]}
        self._check_paths()

    def read(self):
        state = super().read()
        if not state["events"]:
            state.update(protocol=ROUTE_C_C2B_PROTOCOL, confirm_worlds_generated=0)
        return state

    def _reservation(self, ledger_id, stage, events, world_size):
        event = super()._reservation(ledger_id, stage, events, world_size)
        pending = self._pending.get()
        if pending is not None:
            event[_VALIDATION] = pending[_VALIDATION]
        return event

    def _snapshot(self, ledger_id, binding, events):
        if (binding["implementation_files_sha256"] != current_c2b_implementation_files_sha256()
                or binding["source_adapter_sha256"] in FROZEN_C2_ADAPTER_SHA256S.values()):
            raise ValueError("Invalid C2b implementation or attempted C2 warm start")
        # Validate the frozen subset with the original replay engine. The stored
        # snapshot, markers, tickets and signed receipts always bind all 21 files.
        frozen = dict(binding, implementation_files_sha256=c2.current_c2_implementation_files_sha256())
        # Replay the exact C2 schema, disabling the writer's extension even
        # when the frozen stage implementation reads back its reservation.
        compatible = []
        for event in events:
            _validation_seconds(event)
            compatible.append({k: v for k, v in event.items() if k != _VALIDATION})
            if event["status"] == "completed":
                _hardware(event["metadata"], self.synthetic)
        token = self._pending.set(None)
        try:
            state = super()._snapshot(ledger_id, frozen, compatible)
        finally:
            self._pending.reset(token)
        state.pop("ledger_sha256")
        state.update(protocol=ROUTE_C_C2B_PROTOCOL, confirm_worlds_generated=0, events=events, **binding)
        state["ledger_sha256"] = _digest(state)
        pending = self._pending.get()
        if pending is not None and events and events[-1]["status"] == "reserved":
            pending["reservation"] = state
        return state

    def _verify_gate_receipt(self, state):
        metadata = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, metadata["diag_gate_receipt_sha256"])
        verify_c2b_diag_nvml(receipt, metadata, self.synthetic)
        gate = _mapping(receipt.get("c2_g1"))
        fields = dict(protocol=ROUTE_C_C2B_PROTOCOL, cell=self.cell, stage="diag_eval",
                      ledger_id=state["ledger_id"], adapter_sha256=state["events"][1]["metadata"]["adapter_sha256"],
                      **{k: state[k] for k in c2._BINDINGS})
        if (not verify_c2b_diag_receipt(receipt, self.key_path)
                or not _eq_int(receipt.get("world_size"), state["world_size"])
                or receipt.get("synthetic") is not self.synthetic
                or receipt.get("diag_completed") is not True or not _eq_int(receipt.get("integrity_errors"), 0)
                or gate.get("passed") is not metadata["c2_g1_passed"]
                or receipt.get("c2_g1_passed", gate["passed"]) is not gate["passed"]
                or any(not _eq_int(receipt.get(k, 0), 0) for k in _ZERO)
                or any(receipt.get(k) != v for k, v in fields.items())):
            raise ValueError("C2b diagnostic receipt does not authorize execution")
        if self.require_g1_pass and not gate["passed"]:
            raise ValueError("C2b execution requires a passing G1 under this policy")
        return receipt

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=2,
              prior_gpu_hours=0., preflight=None, pre_reservation_validation_seconds=0.):
        pending = {_VALIDATION: pre_reservation_validation_seconds}
        _duration(pre_reservation_validation_seconds)
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_c2b_implementation_files_sha256()

        def validate_launch(ticket):
            # C2 prepares its in-memory snapshot before preflight. Include
            # the time spent checking artifacts before its first atomic write.
            reserved = pending["reservation"]
            elapsed = preflight(ticket) if preflight is not None else None
            if elapsed is not None:
                _duration(elapsed)
                pending[_VALIDATION] = max(elapsed, pending[_VALIDATION])
                reserved["events"][-1][_VALIDATION] = pending[_VALIDATION]
                reserved.pop("ledger_sha256")
                reserved["ledger_sha256"] = _digest(reserved)

        token = self._pending.set(pending)
        try:
            with super().stage(stage, source_adapter_sha256=source_adapter_sha256,
                               source_parent_ledger_sha256=source_parent_ledger_sha256,
                               cpu_certificate_sha256=cpu_certificate_sha256,
                               implementation_files_sha256=implementation_files_sha256, world_size=world_size,
                               prior_gpu_hours=prior_gpu_hours, preflight=validate_launch) as ticket:
                ticket[_VALIDATION] = pending[_VALIDATION]
                yield ticket
                metadata = ticket.get("metadata")

                def validate(publication):
                    record = metadata(publication) if callable(metadata) else metadata
                    _hardware(record, self.synthetic)
                    _validation_seconds({_VALIDATION: pending[_VALIDATION], "metadata": record})
                    return record

                ticket["metadata"] = validate
        finally:
            self._pending.reset(token)


def _positive_decimal(value):
    try:
        cost = c2._cost(Decimal(value) if type(value) is str else value)
    except InvalidOperation as exc:
        raise ValueError("Invalid C2b decimal cap") from exc
    if not cost or float(cost) <= 0:
        raise ValueError("C2b cap must be positive and finite")
    return cost


class _CampaignLog:
    """One writer per directory. Immutable markers prevent replay after ledger removal."""

    def __init__(self, path, name, slots):
        self.path = _ledger_path(path, name)
        self.lock_path = self.path.with_name(name + ".lock")
        self.marker_paths = {slot: self.path.with_name(f"{name}.{slot}.json") for slot in slots}
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent C2b ledger files")

    @contextmanager
    def _locked(self):
        if training.rank() != 0:
            raise ValueError("C2b ledgers require a rank-zero writer")
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C2b campaign lock changed")
            yield

    def _validate_markers(self, markers):
        for slot, path in self.marker_paths.items():
            if slot in markers:
                if _digest(_read_record(path)) != _digest(markers[slot]):
                    raise ValueError("C2b consumption marker mismatch")
            elif path.exists():
                raise ValueError("Prior C2b ledger entry missing")

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            return self._snapshot(uuid4().hex, [])[0]
        data = _read_record(self.path)
        try:
            uid, records = data["ledger_id"], data[self.record_key]
            if not isinstance(uid, str) or not uid or not isinstance(records, list) or not records:
                raise ValueError("Invalid C2b ledger identity")
            expected, markers = self._snapshot(uid, records)
            if _digest(data) != _digest(expected):
                raise ValueError("Inconsistent C2b ledger binding or totals")
            self._validate_markers(markers)
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C2b ledger") from exc
        return expected

    def _append(self, uid, records, slot):
        state, markers = self._snapshot(uid, records)
        _publish_once(self.marker_paths[slot], markers[slot])
        training.write_json(self.path, state)
        return state


class RouteCC2bA0Ledger(_CampaignLog):
    """Charge each pre/post arm once, including publication of the A0 report."""

    record_key = "events"
    filename = "xpsr96_route_c_c2b_a0_gpu_hours.json"

    def __init__(self, path=None, *, synthetic=False, total_cap=.38):
        if type(synthetic) is not bool:
            raise ValueError("Expected boolean A0 rehearsal flag")
        self.synthetic = synthetic
        self.total_cap = _positive_decimal(total_cap)
        if self.total_cap > c2._cost(ROUTE_C_C2B_CAMPAIGN_CAPS["a0_total"]):
            raise ValueError("A0 total cap exceeds 0.3800 GPU-h")
        super().__init__(path, self.filename,
                         [f"{p}_{c}" for p in A0_PHASES for c in C2B_CELLS])

    def _reservation(self, events, phase, cell, adapter, cert, files, size, validation):
        _check_cell(cell)
        _duration(validation)
        spgh = c2._seconds_per_gpu_h(size)
        if (phase not in A0_PHASES or not valid_sha256(adapter) or not valid_sha256(cert)
                or files != current_c2b_implementation_files_sha256()):
            raise ValueError("Invalid A0 phase or binding")
        if not self.synthetic:
            if phase == "pre_c2b" and adapter != FROZEN_C2_ADAPTER_SHA256S[cell]:
                raise ValueError("A0 pre-screen requires the frozen C2 adapter")
            if phase == "post_c2b" and adapter in (FROZEN_C2_ADAPTER_SHA256S[cell],
                                                  C2B_CELL_CONFIG[cell]["source_adapter_sha256"]):
                raise ValueError("A0 post-screen requires the trained C2b adapter")
        if any(e["status"] != "completed" or (phase, cell) == (e["phase"], e["cell"])
               or e["world_size"] != size or e["cpu_certificate_sha256"] != cert
               or e["implementation_files_sha256"] != files or e["synthetic"] is not self.synthetic
               for e in events):
            raise ValueError("Duplicate, unsettled or inconsistent A0 slot")
        if phase == "post_c2b" and not any(e["cell"] == cell and e["phase"] == "pre_c2b"
                                           and e["status"] == "completed" for e in events):
            raise ValueError("A0 post-screen requires a completed pre_c2b slot for the same cell")
        prior = math.fsum(e["gpu_hours"] for e in events)
        remaining = self.total_cap * spgh - sum(c2._cost(e["wall_seconds"]) for e in events)
        wall = min(remaining, c2._cost(ROUTE_C_C2B_CAMPAIGN_CAPS["a0_per_pass"]) * spgh)
        if wall <= ROUTE_C_C2B_MARGIN_SECONDS:
            raise ValueError("Insufficient A0 time for settlement")
        return dict(phase=phase, cell=cell, adapter_sha256=adapter, cpu_certificate_sha256=cert,
                    pre_reservation_validation_seconds=validation,
                    implementation_files_sha256=deepcopy(files), world_size=size, synthetic=self.synthetic, status="reserved",
                    prior_gpu_hours=prior, wall_allowance=float(wall), gpu_hours=float(wall / spgh))

    def _snapshot(self, uid, events):
        markers = {}
        for i, event in enumerate(events):
            expected = self._reservation(events[:i], event["phase"], event["cell"], event["adapter_sha256"],
                                         event["cpu_certificate_sha256"], event["implementation_files_sha256"],
                                         event["world_size"], event.get(_VALIDATION))
            _validation_seconds(event)
            slot = f"{event['phase']}_{event['cell']}"
            markers[slot] = dict(ledger_id=uid, ledger_name=self.path.name, reservation_sha256=_digest(expected),
                                 prior_events_sha256=_digest(events[:i]), total_cap=str(self.total_cap.normalize()),
                                 synthetic=self.synthetic)
            status = event["status"]
            if status != "reserved":
                seconds = event["wall_seconds"]
                if (status not in ("completed", "failed", "over_budget") or not _hours(seconds)
                        or (status == "over_budget") != (seconds > expected["wall_allowance"])):
                    raise ValueError("Invalid A0 settlement")
                expected.update(status=status, wall_seconds=seconds,
                                gpu_hours=seconds / c2._seconds_per_gpu_h(event["world_size"]))
                if status == "completed":
                    meta = event["metadata"]
                    _hardware(meta, self.synthetic)
                    if (meta.get("adapter_sha256", event["adapter_sha256"]) != event["adapter_sha256"]
                            or ("report_sha256" in meta and not valid_sha256(meta["report_sha256"]))):
                        raise ValueError("A0 publication or adapter mismatch")
                    expected["metadata"] = meta
            if _digest(event) != _digest(expected):
                raise ValueError("Inconsistent A0 reservation or settlement")
        state = dict(protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=uid, synthetic=self.synthetic,
                     total_cap=float(self.total_cap), total_cap_exact=str(self.total_cap.normalize()),
                     events=events, total_spent=math.fsum(e["gpu_hours"] for e in events), **_ZERO)
        return dict(state, ledger_sha256=_digest(state)), markers

    @contextmanager
    def stage(self, phase, cell, *, adapter_sha256, cpu_certificate_sha256, implementation_files_sha256=None,
              world_size=2, prior_gpu_hours=0., preflight=None, pre_reservation_validation_seconds=0.):
        spgh = c2._seconds_per_gpu_h(world_size)
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_c2b_implementation_files_sha256()
        with self._locked():
            state = self.read()
            uid, events = state["ledger_id"], state["events"]
            if not _hours(prior_gpu_hours) or prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("A0 prior must match the settled ledger")
            event = self._reservation(events, phase, cell, adapter_sha256, cpu_certificate_sha256,
                                      implementation_files_sha256, world_size, pre_reservation_validation_seconds)
            ticket = dict(deepcopy(event), ledger_id=uid, synthetic=self.synthetic, remaining=event["gpu_hours"])
            if preflight is not None:
                elapsed = preflight(deepcopy(ticket))
                if elapsed is not None:
                    _duration(elapsed)
                    event[_VALIDATION] = ticket[_VALIDATION] = max(elapsed, event[_VALIDATION])
            reserved = self._append(uid, [*events, event], f"{phase}_{cell}")
            start = time.perf_counter()
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C2B_MARGIN_SECONDS)
            status = "failed"
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("A0 reservation changed during execution")
                seconds = time.perf_counter() - start
                metadata = ticket.get("metadata")
                if callable(metadata):
                    metadata = metadata(dict(ticket, preliminary_wall_seconds=seconds,
                                             preliminary_gpu_hours=seconds / spgh,
                                             authoritative_source="settled_ledger"))
                _hardware(metadata, self.synthetic)
                _validation_seconds(dict(event, metadata=metadata))
                ticket["metadata"] = metadata
                status = "completed"
            finally:
                seconds = time.perf_counter() - start
                if seconds > event["wall_allowance"]:
                    status = "over_budget"
                event.update(status=status, wall_seconds=seconds, gpu_hours=seconds / spgh)
                if status == "completed":
                    event["metadata"] = metadata
                self._check_paths()
                final, markers = self._snapshot(uid, [*events, event])
                self._validate_markers(markers)
                training.write_json(self.path, final)
                ticket.update(wall_seconds=seconds, gpu_hours=seconds / spgh, cumulative_total_spent=final["total_spent"])
                if status == "over_budget":
                    raise TimeoutError("A0 GPU-hour limit reached")


def _check_infra_ledger_id(ledger_id):
    if ledger_id == ARCHIVED_C2B_CAP_STOP_LEDGER_ID:
        raise ValueError("Archived C2b cap stop cannot be an infrastructure incident")


class RouteCC2bInfraContingencyLedger(_CampaignLog):
    """Independent pre-checkpoint incident records with one immutable entry per cell."""

    filename = "xpsr96_route_c_c2b_infra_contingency.json"
    record_key = "incidents"
    max_pre_checkpoint_replacements_per_cell = 1

    def __init__(self, path=None, *, contingency_cap_gpu_h):
        self.contingency_cap_gpu_h = _positive_decimal(contingency_cap_gpu_h)
        super().__init__(path, self.filename, C2B_CELLS)

    @classmethod
    def campaign_lock(cls, directory):
        return _CampaignLog(directory / cls.filename, cls.filename, C2B_CELLS)._locked()

    @classmethod
    def read_optional(cls, path):
        """A missing log is acceptable only in the absence of consumption markers."""
        log = _CampaignLog(path, cls.filename, C2B_CELLS)
        if not log.path.exists():
            log._validate_markers({})
            return None
        cap = _read_record(log.path).get("contingency_cap_gpu_h_exact")
        return cls(log.path, contingency_cap_gpu_h=cap).read()

    def _incident(self, cell, path, reason, seconds):
        """Reopen the failed campaign and its consumption markers on every read."""
        _check_cell(cell)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Missing infrastructure failure reason")
        if (not path.is_file() or path.is_symlink() or path.stat().st_nlink != 1
                or any(p.is_symlink() for p in path.parents)):
            raise ValueError("Expected an independent archived C2b ledger")
        archive = sha256(path.read_bytes()).hexdigest()
        record = _read_record(path, archive)
        if record.get("protocol") != ROUTE_C_C2B_PROTOCOL or record.get("cell") != cell:
            raise ValueError("Wrong archived protocol or cell")
        _check_infra_ledger_id(record.get("ledger_id"))
        ledger = RouteCC2bLedger(path, cell=cell, synthetic=record.get("synthetic"),
                                 stage_caps=record.get("caps_exact"))
        state = ledger.read()
        events = state["events"]
        checkpoint = path.parent / "models" / f"{cell}_c2b" / "adapter.pt"
        if (state != record or not events or events[-1]["status"] != "failed"
                or any(e["stage"] in ("diag_eval", "exec_eval")
                       or (e["stage"] == "train" and e["status"] == "completed") for e in events)
                or checkpoint.exists() or checkpoint.is_symlink() or checkpoint.parent.is_symlink()
                or checkpoint.parent.parent.is_symlink()):
            raise ValueError("Expected a failed C2b attempt without checkpoint or evaluation")

        # An interrupted stage may have no report. The authenticated reservation
        # records its validation charge independently of publication.
        validation = sum((_validation_seconds(event) for event in events), Decimal(0))
        if seconds is not None and c2._cost(seconds) != validation:
            raise ValueError("Reported validation seconds differ from archived evidence")
        for event in events:
            stage = event["stage"]
            report_path = path.with_name(c2b_filename(cell, stage + "_report.json"))
            metadata = event.get("metadata", {})
            digest = metadata.get("report_sha256")
            if digest is None and not report_path.exists() and not report_path.is_symlink():
                if event["status"] == "completed" and not state["synthetic"]:
                    raise ValueError("Missing completed C2b stage report")
                continue
            if (digest is not None or event["status"] == "completed") and not valid_sha256(digest):
                raise ValueError("Invalid archived C2b report digest")
            report = _read_record(report_path, digest)
            if (report_path.stat().st_nlink != 1 or report.get("stage") != stage
                    or any(report.get(k) != state[k] for k in ("protocol", "cell", "ledger_id", *c2._BINDINGS))):
                raise ValueError("Archived stage report differs from its C2b ledger")
            if _validation_seconds(report) != _validation_seconds(event):
                raise ValueError("Archived validation seconds differ from the C2b ledger")
        validation_gpu_h = validation * state["world_size"] / Decimal(3600)
        charge = c2._cost(state["total_spent"])
        return dict(cell=cell, archived_ledger_id=state["ledger_id"], archived_ledger_sha256=archive,
                    archived_ledger_path=os.path.relpath(path, self.path.parent), failure_reason=reason,
                    gpu_hours=float(charge), gpu_hours_exact=str(charge), checkpoint_saved=False, eval_run=False,
                    pre_reservation_validation_seconds=float(validation),
                    pre_reservation_validation_seconds_exact=str(validation),
                    pre_reservation_validation_gpu_h=float(validation_gpu_h),
                    pre_reservation_validation_gpu_h_exact=str(validation_gpu_h),
                    **{k: state[k] for k in c2._BINDINGS})

    def _snapshot(self, uid, incidents):
        markers, archives, ledger_ids = {}, set(), set()
        spent = validation = Decimal(0)
        cap = str(self.contingency_cap_gpu_h.normalize())
        for i, incident in enumerate(incidents):
            cell = incident["cell"]
            expected = self._incident(cell, self.path.parent / incident["archived_ledger_path"],
                                      incident["failure_reason"], None)
            if _digest(expected) != _digest(incident):
                raise ValueError("Changed infrastructure incident or archived C2b ledger")
            archive, ledger_id = expected["archived_ledger_sha256"], expected["archived_ledger_id"]
            if cell in markers or archive in archives or ledger_id in ledger_ids:
                raise ValueError("Expected one distinct pre-checkpoint infrastructure incident per cell")
            spent += Decimal(expected["gpu_hours_exact"])
            validation += Decimal(expected["pre_reservation_validation_seconds_exact"])
            if spent > self.contingency_cap_gpu_h:
                raise ValueError("Infrastructure contingency cap exceeded")
            markers[cell] = dict(ledger_id=uid, ledger_name=self.path.name, contingency_cap_gpu_h=cap,
                                 prior_incidents_sha256=_digest(incidents[:i]), incident=expected)
            archives.add(archive)
            ledger_ids.add(ledger_id)
        state = dict(protocol=ROUTE_C_C2B_PROTOCOL, ledger_id=uid, incidents=incidents,
                     contingency_cap_gpu_h=float(self.contingency_cap_gpu_h), contingency_cap_gpu_h_exact=cap,
                     max_pre_checkpoint_replacements_per_cell=self.max_pre_checkpoint_replacements_per_cell,
                     total_gpu_h=float(spent), total_gpu_h_exact=str(spent),
                     pre_reservation_validation_seconds=float(validation),
                     pre_reservation_validation_seconds_exact=str(validation),
                     total_spent=float(spent), total_spent_exact=str(spent), **_ZERO)
        return dict(state, ledger_sha256=_digest(state)), markers

    def record_incident(self, cell, *, archived_ledger_path, failure_reason, pre_reservation_validation_seconds=None,
                        gpu_hours=None, archived_ledger_sha256=None, checkpoint_saved=False, eval_run=False):
        if checkpoint_saved is not False or eval_run is not False:
            raise ValueError("Infrastructure replacement forbidden after checkpoint or evaluation")
        with self._locked():
            state = self.read()
            incident = self._incident(cell, Path(archived_ledger_path), failure_reason,
                                      pre_reservation_validation_seconds)
            if ((gpu_hours is not None and c2._cost(gpu_hours) != Decimal(incident["gpu_hours_exact"]))
                    or (archived_ledger_sha256 is not None and archived_ledger_sha256 != incident["archived_ledger_sha256"])):
                raise ValueError("Reported charge or digest differs from the archived C2b ledger")
            return self._append(state["ledger_id"], [*state["incidents"], incident], cell)


class RouteCC2bCampaignRegistry(_CampaignLog):
    """One rank-zero writer per certificate, locked through ledger settlement."""

    def __init__(self, registry_dir, *, cpu_certificate_sha256):
        if not valid_sha256(cpu_certificate_sha256):
            raise ValueError("Invalid C2b registry certificate")
        name = f"campaign_{cpu_certificate_sha256}.json"
        super().__init__(Path(registry_dir) / name, name, ())
        self.marker_paths["bound"] = self.path.with_suffix(".bound")
        self._check_paths()
        self.certificate = cpu_certificate_sha256

    @staticmethod
    def _canonical(path):
        path = Path(path)
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise ValueError("Linked C2b campaign registry path")
        return str(path.resolve())

    def _bind_parent(self, digest):
        if digest is None and self.state["synthetic"]:
            # A synthetic pre-screen can precede the first Route B source.
            return
        if (not valid_sha256(digest) or self.state["source_parent_ledger_sha256"] not in (None, digest)
                or (not self.state["synthetic"] and digest != SOURCE_PARENT_LEDGER_SHA256)):
            raise ValueError("Changed C2b campaign source parent")
        self.state["source_parent_ledger_sha256"] = digest

    def read(self):
        self._check_paths()
        if not self.path.exists():
            self._validate_markers({})
            return None
        record = _read_record(self.path)
        state = {k: v for k, v in record.items() if k != "registry_sha256"}
        identity = {key: state.get(key) for key in ("protocol", "cpu_certificate_sha256", "synthetic",
                                                    "world_size", "a0_ledger_path", "contingency_ledger_path")}
        parent = state.get("source_parent_ledger_sha256")
        if (record.get("registry_sha256") != _digest(state)
                or set(state) != {*identity, "cells", "source_parent_ledger_sha256", "a0_ledger_id"}
                or state["protocol"] != ROUTE_C_C2B_PROTOCOL or state["cpu_certificate_sha256"] != self.certificate
                or type(state["synthetic"]) is not bool or type(state["world_size"]) is not int
                or state["world_size"] not in C2B_WORLD_SIZES or set(_mapping(state["cells"])) != set(C2B_CELLS)
                or not all(isinstance(state[k], str) for k in ("a0_ledger_path", "contingency_ledger_path"))
                or (parent is not None and not valid_sha256(parent))
                or (not state["synthetic"] and parent != SOURCE_PARENT_LEDGER_SHA256)):
            raise ValueError("Malformed or inconsistent C2b campaign registry")
        self._validate_markers({"bound": identity})
        return record

    @contextmanager
    def locked(self, binding, out_dir, a0_ledger_path=None, contingency_ledger_path=None):
        with self._locked():
            self.state = self.read() or {}
            self.state.pop("registry_sha256", None)

            def canonical(key, supplied, default):
                saved = self.state.get(key)
                value = self._canonical(supplied if supplied is not None else saved or default)
                if self.state and value != saved:
                    raise ValueError(f"Changed canonical C2b {key}")
                return value

            a0 = canonical("a0_ledger_path", a0_ledger_path, out_dir / RouteCC2bA0Ledger.filename)
            infra = canonical("contingency_ledger_path", contingency_ledger_path,
                              Path(a0).parent / RouteCC2bInfraContingencyLedger.filename)
            if a0 == infra:
                raise ValueError("Expected separate C2b campaign ledgers")
            self.identity = dict(protocol=ROUTE_C_C2B_PROTOCOL, cpu_certificate_sha256=self.certificate,
                                 synthetic=binding["synthetic"], world_size=binding["world_size"],
                                 a0_ledger_path=a0, contingency_ledger_path=infra)
            if self.state:
                if any(self.state[k] != v for k, v in self.identity.items()):
                    raise ValueError("Inconsistent C2b campaign registry binding")
            else:
                self.state = dict(self.identity, source_parent_ledger_sha256=None, a0_ledger_id=None,
                                  cells={cell: self._empty_cell() for cell in C2B_CELLS})
            default_parent = None if binding["synthetic"] else SOURCE_PARENT_LEDGER_SHA256
            self._bind_parent(binding.get("source_parent_ledger_sha256", default_parent))
            self.a0_path, self.contingency_path = Path(a0), Path(infra)
            yield self

    @staticmethod
    def _empty_cell(archives=()):
        return dict(cell_ledger_path=None, ledger_id=None, checkpoint_completed=False,
                    archived_ledger_ids=list(archives))

    def reconcile(self, a0, states, paths, contingency):
        """Match every registered attempt to its live ledger or the exact authenticated archive."""
        if self.state["a0_ledger_id"] != (a0["ledger_id"] if a0["events"] else None):
            raise ValueError("Missing or changed registered A0 ledger")
        incidents = {i["cell"]: i for i in contingency["incidents"]} if contingency else {}
        for cell, entry in self.state["cells"].items():
            if (not isinstance(entry, dict) or set(entry) != set(self._empty_cell())
                    or type(entry["checkpoint_completed"]) is not bool
                    or not isinstance(entry["archived_ledger_ids"], list)
                    or (entry["ledger_id"] is not None and not isinstance(entry["ledger_id"], str))):
                raise ValueError("Malformed C2b campaign attempt")
            incident = incidents.get(cell)
            archives = []
            if incident:
                self._bind_parent(incident["source_parent_ledger_sha256"])
                archives.append(incident["archived_ledger_id"])
            if cell in states:
                live = states[cell]
                self._bind_parent(live["source_parent_ledger_sha256"])
                completed = any(e["stage"] == "train" and e["status"] == "completed" for e in live["events"])
                if (entry["cell_ledger_path"] != self._canonical(paths[cell])
                        or entry["ledger_id"] != live["ledger_id"] or entry["archived_ledger_ids"] != archives
                        or (entry["checkpoint_completed"] and not completed)):
                    raise ValueError("Changed registered C2b attempt or checkpoint")
                entry["checkpoint_completed"] = completed
            elif entry["ledger_id"] is not None:
                # read_optional already authenticated the failed ledger, its
                # markers, absence of a checkpoint and absence of evaluation.
                if (entry["checkpoint_completed"] or entry["archived_ledger_ids"] or not incident
                        or entry["ledger_id"] != incident["archived_ledger_id"]
                        or entry["cell_ledger_path"] != self._canonical(
                            self.contingency_path.parent / incident["archived_ledger_path"])):
                    raise ValueError("C2b attempt cannot be replaced without its authenticated incident")
                self.state["cells"][cell] = self._empty_cell(archives)
            elif entry == self._empty_cell():
                # A pre-existing authenticated incident consumes the one replacement too.
                entry["archived_ledger_ids"] = archives
            elif entry != self._empty_cell(archives):
                raise ValueError("Missing C2b replacement history")

    def _save(self):
        self._check_paths()
        if not self.path.exists():
            _publish_once(self.marker_paths["bound"], self.identity)
        self._validate_markers({"bound": self.identity})
        training.write_json(self.path, dict(self.state, registry_sha256=_digest(self.state)))

    def reserve(self, ledger, stage, ticket):
        """Claim the slot before the stage can start, including a failing canary."""
        uid = ticket["ledger_id"]
        if isinstance(ledger, RouteCC2bA0Ledger):
            if self.state["a0_ledger_id"] not in (None, uid):
                raise ValueError("Changed A0 ledger during reservation")
            self.state["a0_ledger_id"] = uid
        else:
            entry = self.state["cells"][ledger.cell]
            path = self._canonical(ledger.path)
            if stage == "canary":
                if entry["ledger_id"] is not None or entry["checkpoint_completed"] or uid in entry["archived_ledger_ids"]:
                    raise ValueError("C2b campaign attempt or checkpoint already registered")
                entry.update(ledger_id=uid, cell_ledger_path=path)
            elif entry["ledger_id"] != uid or entry["cell_ledger_path"] != path:
                raise ValueError("Unregistered C2b campaign attempt")
        self._save()

    def complete_checkpoint(self, ledger):
        entry = self.state["cells"][ledger.cell]
        state = ledger.verify_no_overruns()
        if (entry["ledger_id"] != state["ledger_id"] or entry["cell_ledger_path"] != self._canonical(ledger.path)
                or not any(e["stage"] == "train" and e["status"] == "completed" for e in state["events"])):
            raise ValueError("Missing registered C2b training checkpoint")
        entry["checkpoint_completed"] = True
        self._save()


def _settled_amount(state, key):
    amount = c2._cost(state.get(key))
    if key + "_exact" not in state:
        return amount
    try:
        exact = c2._cost(Decimal(state[key + "_exact"]))
    except (TypeError, InvalidOperation) as exc:
        raise ValueError("Invalid exact C2b campaign amount") from exc
    if float(exact) != float(amount):
        raise ValueError("Inconsistent C2b campaign amounts")
    return exact


def verify_c2b_campaign_budget(*, a0_state, h_state, g_state=None, contingency_state=None,
                               pre_reservation_validation_seconds=None, world_size=2,
                               pending_validation_seconds=0., archived_cap_stop_gpu_h=None):
    """Charge the preserved cap stop once alongside active and contingency spending."""
    c2._seconds_per_gpu_h(world_size)
    archived = ARCHIVED_C2B_CAP_STOP_GPU_H
    if archived_cap_stop_gpu_h is not None and c2._cost(archived_cap_stop_gpu_h) != archived:
        raise ValueError("Incorrect archived C2b cap stop charge")
    states = [a0_state, h_state]
    if g_state is not None:
        states.append(g_state)
    if any(not isinstance(s, dict) or ("ledger_sha256" in s and "events" not in s)
           or not isinstance(s.get("events", []), list) for s in states):
        raise ValueError("Missing or malformed active C2b budget evidence")
    active = sum(_settled_amount(s, "total_spent") for s in states)
    seconds = Decimal(0)
    for state in states:
        for event in state.get("events", ()):
            if _mapping(event).get("world_size", world_size) != world_size:
                raise ValueError("Inconsistent C2b validation world size")
            seconds += _validation_seconds(event)
    if pre_reservation_validation_seconds is not None:
        # Saved reports corroborate the events. Only aggregate-only price
        # projections have no reservations from which to derive the total.
        reported = c2._cost(pre_reservation_validation_seconds)
        if any("events" in s for s in states) and reported != seconds:
            raise ValueError("Reported validation time differs from active C2b events")
        seconds = reported
    seconds += c2._cost(pending_validation_seconds)
    contingency = Decimal(0)
    if contingency_state is not None:
        if (not isinstance(contingency_state, dict)
                or ("ledger_sha256" in contingency_state and "incidents" not in contingency_state)
                or not isinstance(contingency_state.get("incidents", []), list)):
            raise ValueError("Missing or malformed C2b contingency evidence")
        contingency = _settled_amount(contingency_state, "total_gpu_h")
        contingency_seconds = _settled_amount(contingency_state, _VALIDATION)
        if "incidents" in contingency_state:
            observed = Decimal(0)
            for incident in contingency_state["incidents"]:
                _check_infra_ledger_id(incident.get("archived_ledger_id"))
                elapsed = _settled_amount(incident, _VALIDATION)
                if (incident.get("world_size") != world_size
                        or _settled_amount(incident, "pre_reservation_validation_gpu_h")
                        != elapsed * world_size / Decimal(3600)):
                    raise ValueError("Invalid archived C2b validation charge")
                observed += elapsed
            if observed != contingency_seconds:
                raise ValueError("Inconsistent archived C2b validation time")
        seconds += contingency_seconds
    active_and_contingency = active + contingency
    total = active_and_contingency + archived
    validation = seconds * world_size / Decimal(3600)
    cumulative = Decimal("39.136067") + total + validation
    remaining = Decimal("47.3000") - cumulative
    if active_and_contingency > Decimal("7.88"):
        raise ValueError("C2b active campaign cap exceeded (7.88 GPU-h)")
    if total > Decimal("8.10"):
        raise ValueError("C2b campaign cap exceeded (8.10 GPU-h)")
    if remaining < 0:
        raise ValueError("Revised Route B+C ceiling exceeded (47.3000 GPU-h)")
    amounts = dict(archived_cap_stop_gpu_h=archived, active_c2b_spent=active, contingency_spent=contingency,
                   active_plus_contingency_spent=active_and_contingency, total_c2b_spent=total,
                   remaining_campaign_cap_gpu_h=Decimal("8.10") - total,
                   pre_reservation_validation_seconds=seconds, pre_reservation_validation_gpu_h=validation,
                   cumulative_with_residual_and_val=cumulative, remaining_ceiling_margin_gpu_h=remaining)
    return dict(within_campaign_cap=True, within_revised_ceiling=True,
                **{k: float(v) for k, v in amounts.items()}, **{k + "_exact": str(v) for k, v in amounts.items()})
