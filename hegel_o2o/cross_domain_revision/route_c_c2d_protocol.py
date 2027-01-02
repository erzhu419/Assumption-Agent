"""Matched TRAIN-only C2d curriculum, prospective costs and joint release gates."""

from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal, InvalidOperation
import fcntl
from hashlib import sha256
import hmac
import os
from pathlib import Path
import secrets
import time

from .. import _g1_training as training
from . import route_c_c2_protocol as c2, route_c_c2b_protocol as c2b, route_c_c2c_protocol as c2c
from .neural_data import _digest, _json
from .neural_protocol import valid_sha256
from .route_c_p2_protocol import _read_record
from .route_c_p2c_data import _require


ROUTE_C_C2D_PROTOCOL = "xpsr96_route_c_c2d_v1"
ROUTE_C_C2D_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c2d_cpu_certificate.json"
C2D_CELLS = ("H", "G")
C2D_WORLD_SIZES = (2, 4)
C2D_MAX_MEMORY_TOKENS = 352
C2D_MAX_MODEL_WINDOW = 1792
C2D_MAX_NEW_TOKENS = 128
C2D_FAST_MAX_NEW_TOKENS = 26
C2D_NVML_LIMIT_BYTES = 9_500_000_000
C2D_MARGIN_SECONDS = 30.0
CHECK_GRAMMAR_VERSION = "check_v2_2_3_digit"
C2D_PROVENANCE = dict(exposed_dev_informed=True, dev_openings=0, val_used_in_training=0,
                      rloo_updates=0, confirm_worlds_generated=0, gpu_execution_authorized=False)
C2D_CELL_CONFIG = deepcopy(c2c.C2C_CELL_CONFIG)
SOURCE_PARENT_LEDGER_SHA256 = c2c.SOURCE_PARENT_LEDGER_SHA256
FORBIDDEN_WARM_START_ADAPTER_SHA256S = c2c.FORBIDDEN_WARM_START_ADAPTER_SHA256S | frozenset((
    "fe242b4d45c766c478c5fd5dec2ef89f7fa8cc95b01896ab654bbf41770e2292",
    "82eb4a8af3a4631a4aa1674f29666519d363fc0af20e1f69df9787c3244bb51a",
    "58fc324c85a933fe2e1dcb5ffca6cc39168f57c87218b9507a407999fec4fda5",
    "38151e49aa20e6d8ad616d6e1c79d8dd417886e2ba332eadda2812589abb626d",
))
ROUTE_C_C2D_SCHEDULE = dict(
    updates=600, blocks=3, base_updates_per_block=128, c2c_added_updates_per_block=48,
    c2d_added_updates_per_block=24, updates_per_block=200, rows_per_block=6400,
    total_presentations=19200, groups_per_block=8, old_updates_per_group=22, new_updates_per_group=3,
    new_update_insert_after_old=(6, 14, 22), batch_size=32, micro_batch_size=4, lr=5e-5, min_lr=1e-5,
    warmup_steps=25, constant_until_step=500, max_grad_norm=1.0, precision="fp16",
    check_weight=.35, verb_weight=.40, wire_weight=.25,
)
ROUTE_C_C2D_GRAD_DIAG_STEPS = (1, 100, 200, 300, 400, 500, 600)
C2D_INFERENCE_POLICY_VERSION = "c2d_opt_b12_symm_v1"
C2D_GROUPING_POLICY_VERSION = "homogeneous_kind_stable_order_no_length_sort_v1"
C2D_CANARY_REPLAY_VERSION = "dual_same_policy_12_8_replay_v1"
C2D_AUDIT_BATCH_SIZE = 12
C2D_WIDTH_BATCH_SIZE = 8
C2D_CANARY_REPLAY_PASSES = 2
C2D_CANARY_TIMING_BANKS = c2c.C2C_CANARY_TIMING_BANKS
C2D_TRAIN_STRESS_MULTIPLIER = Decimal("1.73")
C2D_AUDIT_STRESS_MULTIPLIER = Decimal("1.25")
C2D_TRAIN_PROGRESS_INTERVAL = 16
C2C_R3_CPU_TRAIN_ANCHOR_GPU_H = c2c.C2C_R3_CPU_TRAIN_ANCHOR_GPU_H
C2D_INFERENCE_CONFIG = dict(deepcopy(c2c.C2C_INFERENCE_CONFIG), policy_version=C2D_INFERENCE_POLICY_VERSION)

FROZEN_C2C_CERTIFICATE_SHA256 = "4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244"
FROZEN_C2C_LAUNCHER_SHA256 = "e80dc387b9602f1bde869b4b0f038c35206767de0ec98be1b33a5ae87f3378b3"
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_STAGES = ("canary", "train", "train_audit")
_VALIDATION = "pre_reservation_validation_seconds"
_ceil9 = c2c._ceil9
_provenance = c2c._provenance
_clean_counters = c2c._clean_counters


def frozen_c2c_certificate():
    return _read_record(_DOCS / c2c.ROUTE_C_C2C_CPU_CERTIFICATE_NAME, FROZEN_C2C_CERTIFICATE_SHA256)


def current_c2d_decoder_helper_files_sha256():
    files = c2c.current_c2c_decoder_helper_files_sha256()
    _require(files == {
        "hegel_o2o/_g1_model.py": "de295100a32b74d7337df17dde5fd24e688ede5cc8725ff361f0b1c444bbe71c",
        "hegel_o2o/canary.py": "60b728d736884fdfb552de068435c2f1e4147b185964b6165dd1921975194485",
        "hegel_o2o/cross_domain_revision/neural_train.py":
            "59e35be377929ecdf36915f144c8c21702a72ef6a70c19bd9e42978dee86f05c",
    }, "Changed Run-5 decoder helpers")
    return files


def current_c2d_implementation_files_sha256():
    files = c2c.current_c2c_implementation_files_sha256()
    launcher = Path(__file__).with_name("route_c_c2c_launcher.py")
    _require(len(files) == 29 and files == frozen_c2c_certificate()["implementation_files_sha256"]
             and sha256(launcher.read_bytes()).hexdigest() == FROZEN_C2C_LAUNCHER_SHA256
             and CHECK_GRAMMAR_VERSION == c2c.CHECK_GRAMMAR_VERSION, "Changed C2c implementation or launcher")
    current_c2d_decoder_helper_files_sha256()
    for name in ("route_c_c2d_protocol.py", "route_c_c2d_data.py", "route_c_c2d_runner.py"):
        files[name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return dict(sorted(files.items()))


def validate_c2d_source(cell, source_adapter_sha256, source_parent_ledger_sha256, synthetic=False):
    c2c.validate_c2c_source(cell, source_adapter_sha256, source_parent_ledger_sha256, synthetic)
    _require(source_adapter_sha256 not in FORBIDDEN_WARM_START_ADAPTER_SHA256S, "Forbidden C2d warm start")


def c2d_filename(cell, suffix):
    _require(cell in C2D_CELLS, "Expected C2d cell H or G")
    return f"xpsr96_route_c_c2d_{cell}_{suffix}"


def matches_c2d_schedule(value):
    return _json(value) == _json(ROUTE_C_C2D_SCHEDULE)


def c2d_lr_multiplier(step):
    s = ROUTE_C_C2D_SCHEDULE
    _require(type(step) is int and 1 <= step <= s["updates"], "Expected C2d step in 1..600")
    if step <= s["constant_until_step"]:
        return min(step / s["warmup_steps"], 1.)
    floor = s["min_lr"] / s["lr"]
    return floor + (1 - floor) * (s["updates"] - step) / (s["updates"] - s["constant_until_step"])


PRIOR_CUMULATIVE_CARRY_IN_GPU_H = Decimal("54.222579194")
ARCHIVED_R1_TO_R4_DEBIT_GPU_H = Decimal("2.707788223")
ARCHIVED_RUN5_DEBIT_GPU_H = Decimal("6.521341288")
ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H = ARCHIVED_R1_TO_R4_DEBIT_GPU_H + ARCHIVED_RUN5_DEBIT_GPU_H
ARCHIVED_R1_TO_R5_EXTERNAL_RESERVES_GPU_H = Decimal("0.002808000") + Decimal("0.000067326")
ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H = ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H + ARCHIVED_R1_TO_R5_EXTERNAL_RESERVES_GPU_H
ARCHIVED_R1_TO_R5_POSTED_CUMULATIVE_GPU_H = PRIOR_CUMULATIVE_CARRY_IN_GPU_H + ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H
ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H = PRIOR_CUMULATIVE_CARRY_IN_GPU_H + ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H
R5_ACTUAL_BENCHMARK_ANCHOR = dict(
    H=dict(canary=Decimal("0.149633842"), wall_seconds=Decimal("266.630098138"),
           pre_reservation_validation_seconds=Decimal("2.710818310"), setup_seconds=Decimal("11.304747936"),
           fit_seconds=Decimal("48.416218273"), canary_replay_pass1_seconds=Decimal("102.969226542"),
           canary_replay_pass2_seconds=Decimal("102.610241029"), canary_replay_slower_seconds=Decimal("102.969226542"),
           canary_admit_gpu_h_exact=Decimal("0.166260958"), train_528u=Decimal("2.005718066"),
           train_audit_4160=Decimal("2.109559092")),
    G=dict(canary=Decimal("0.142845459"), wall_seconds=Decimal("256.249164641"),
           pre_reservation_validation_seconds=Decimal("0.872661111"), setup_seconds=Decimal("7.772922144"),
           fit_seconds=Decimal("49.925851079"), canary_replay_pass1_seconds=Decimal("99.337405322"),
           canary_replay_pass2_seconds=Decimal("97.842714488"), canary_replay_slower_seconds=Decimal("99.337405322"),
           canary_admit_gpu_h_exact=Decimal("0.159480900"), train_528u=Decimal("2.091007549"),
           train_audit_4160=None),
)


def compute_c2d_train_floor_gpu_h(cell, *, c2d_actor_tokens, c2c_actor_tokens, c2d_updates=600, c2c_updates=528):
    _require(cell in C2D_CELLS and all(type(n) is int and n > 0 for n in (
        c2d_actor_tokens, c2c_actor_tokens, c2d_updates, c2c_updates)), "Invalid C2d train workload")
    anchor = max(C2C_R3_CPU_TRAIN_ANCHOR_GPU_H[cell], R5_ACTUAL_BENCHMARK_ANCHOR[cell]["train_528u"])
    return _ceil9(anchor * max(Decimal(c2d_updates) / c2c_updates, Decimal(c2d_actor_tokens) / c2c_actor_tokens))


def _cost(value):
    try:
        return c2._cost(Decimal(str(value)))
    except InvalidOperation as exc:
        raise ValueError("Invalid C2d projection") from exc


def compute_stressed_c2d_repricing(cell, *, raw_canary_gpu_h, raw_train_gpu_h, raw_train_audit_gpu_h,
                                   train_floor_gpu_h=None, synthetic=False):
    _require(cell in C2D_CELLS and type(synthetic) is bool, "Invalid C2d cell or mode")
    floor = Decimal(0) if synthetic else compute_c2d_train_floor_gpu_h(cell, c2d_actor_tokens=1, c2c_actor_tokens=1)
    if train_floor_gpu_h is not None:
        floor = max(floor, _cost(train_floor_gpu_h))
    costs = dict(canary=_ceil9(_cost(raw_canary_gpu_h)),
                 train=_ceil9(max(floor, C2D_TRAIN_STRESS_MULTIPLIER * _cost(raw_train_gpu_h))),
                 train_audit=_ceil9(C2D_AUDIT_STRESS_MULTIPLIER * _cost(raw_train_audit_gpu_h)))
    costs["total"] = sum(costs.values())
    return {**costs, **{k + "_admit_gpu_h_exact": format(v, ".9f") for k, v in costs.items()}}


def _cpu_projection(cell, stats, reference):
    """Price the slower of the observed H audit and the arm's projected replay sweep.

    Each diagnostic makes three additional component-gradient traversals. The
    previous certificate provides mean step work, the new one measures the seven steps.
    """
    def train(s, prefix=""):
        return sum(c2._positive_count(s, prefix + "train_" + field + "_tokens") for field in ("prompt", "actor"))

    def decode(s, prefix=""):
        work = c2c._decode_work(s, prefix + "audit")
        return Decimal(work.numerator) / work.denominator

    anchor = R5_ACTUAL_BENCHMARK_ANCHOR[cell]
    ref = reference[cell]
    old = Decimal(train(ref))
    measured = Decimal(train(stats))
    diagnostic = stats.get("diagnostic_train_tokens", measured * 7 / 600)
    _require(0 < diagnostic < measured, "Invalid C2d diagnostic workload")
    work_ratio = (measured + 3 * diagnostic) / (old + 3 * old * 7 / 528)
    audit, sample = decode(stats), decode(stats, "canary_")
    old_sample = decode(ref, "canary_")
    sample_ratio = max(Decimal(train(stats, "canary_")) / train(ref, "canary_"), sample / old_sample)
    setup = anchor["setup_seconds"]
    margin = anchor[_VALIDATION] + Decimal(str(C2D_MARGIN_SECONDS))
    elapsed = setup + (anchor["wall_seconds"] - setup) * sample_ratio
    canary = max(anchor["canary_admit_gpu_h_exact"], (elapsed + margin) / 1800)

    # The observed audit already paid for all 9,113 attempts on 8,624 teacher turns.
    observed = R5_ACTUAL_BENCHMARK_ANCHOR["H"]["train_audit_4160"] * audit / decode(reference["H"])
    slower = anchor["canary_replay_slower_seconds"] * sample / old_sample
    replay = (setup + margin + slower * audit / sample) / 1800
    return dict(raw_canary_gpu_h=canary,
                raw_train_gpu_h=anchor["train_528u"] * work_ratio,
                raw_train_audit_gpu_h=max(observed, replay),
                audit_comparators=dict(observed_h_audit_scaled_gpu_h=str(observed),
                                       slower_sweep_audit_proj_gpu_h=str(replay),
                                       projected_slower_sweep_seconds=str(slower),
                                       setup_plus_margin_seconds=str(setup + margin)),
                train_floor_gpu_h=compute_c2d_train_floor_gpu_h(
                    cell, c2d_actor_tokens=stats["train_actor_tokens"],
                    c2c_actor_tokens=stats.get("c2c_actor_tokens", ref["train_actor_tokens"])))


def reprice_c2d_prospective_envelope(*, h_stats, g_stats, release_allowance_seconds=Decimal("120"),
                                     clock_uncertainty_seconds=Decimal("10")):
    """Quote six stage subcaps and one common exclusive reserve on two cards."""
    reference = frozen_c2c_certificate()["per_cell_stats"]
    caps, projections, comparators, dispersion = {}, {}, {}, {}
    for cell, stats in zip(C2D_CELLS, (h_stats, g_stats), strict=True):
        anchor = R5_ACTUAL_BENCHMARK_ANCHOR[cell]
        first, second = anchor["canary_replay_pass1_seconds"], anchor["canary_replay_pass2_seconds"]
        dispersion[cell] = dict(pass1_seconds=str(first), pass2_seconds=str(second),
                                slower_seconds=str(anchor["canary_replay_slower_seconds"]),
                                pass_spread_seconds=str(abs(first - second)))
        if "raw_train_gpu_h" in stats:
            raw = {f"raw_{stage}_gpu_h": stats[f"raw_{stage}_gpu_h"] for stage in _STAGES}
            floor = _cost(stats.get("train_floor_gpu_h", 0))
            if "c2d_actor_tokens" in stats or "train_actor_tokens" in stats:
                floor = max(floor, compute_c2d_train_floor_gpu_h(
                    cell, c2d_actor_tokens=stats.get("c2d_actor_tokens", stats.get("train_actor_tokens")),
                    c2c_actor_tokens=stats.get("c2c_actor_tokens", reference[cell]["train_actor_tokens"])))
            raw["train_floor_gpu_h"] = floor
        else:
            raw = _cpu_projection(cell, stats, reference)
            comparators[cell] = raw.pop("audit_comparators")
        costs = compute_stressed_c2d_repricing(cell, **raw)
        projections[cell] = {k: str(v) for k, v in raw.items()}
        caps[cell] = {k: costs[k + "_admit_gpu_h_exact"] for k in (*_STAGES, "total")}
    allowance, clock = map(_cost, (release_allowance_seconds, clock_uncertainty_seconds))
    reserve = _ceil9((allowance + clock) / 1800)
    total = sum(Decimal(cap["total"]) for cap in caps.values())
    gross = total + reserve
    combined = ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H + gross
    cumulative = ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H + gross
    return dict(caps=caps, raw_projections=projections, world_size=2, stages_gpu_h_exact=str(total),
                release_allowance_seconds=str(allowance), clock_uncertainty_seconds=str(clock),
                controller_cancel_timeout_seconds=70, release_reserve_gpu_h_exact=str(reserve),
                gross_exclusive_cap_gpu_h_exact=str(gross), stop_after_seconds=int(gross * 1800 - allowance - clock),
                combined_carry_in_gpu_h_exact=str(ARCHIVED_R1_TO_R5_PLANNING_DEBIT_GPU_H),
                cumulative_carry_in_gpu_h_exact=str(ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H),
                combined_at_cap_gpu_h_exact=str(combined), cumulative_at_cap_gpu_h_exact=str(cumulative),
                combined_over_current_ceiling_gpu_h_exact=str(max(Decimal(0), combined - Decimal("14.90"))),
                cumulative_over_current_ceiling_gpu_h_exact=str(max(Decimal(0), cumulative - Decimal("69.15"))),
                r5_h_teacher_turns=8624, r5_h_attempted_turns=9113, r5_g_audit_observed=False,
                r5_h_excess_turn_ratio="9113/8624", excess_turns_double_charged=False,
                canary_settlement_margin_included=len(comparators) == len(C2D_CELLS),
                audit_comparators=comparators, rollout_dispersion=dispersion,
                audit_work_reference="Maximum of scaled R5 H observed audit and arm-specific slower replay sweep",
                budget_amendment_ratified=False, **C2D_PROVENANCE)


def settle_c2d_exclusive_reservation(lease, evidence, *, common_exclusive_start_epoch, settled_gpu_h,
                                     gross_cap_gpu_h):
    """Reconcile job-bound scheduleurm evidence after release. The observed lag replaces the reserve."""
    _require(lease["protocol"] == ROUTE_C_C2D_PROTOCOL and lease["status"] == "released"
             and evidence["job_id"] == lease["job_id"] and evidence["scheduler_kind"] == "scheduleurm"
             and evidence["released"] is True and evidence["gpu_idle_verified"] is True
             and sorted(evidence["idle_gpu_indices"]) == sorted(lease["gpu_indices"])
             and len(lease["gpu_indices"]) in C2D_WORLD_SIZES
             and evidence["evidence_sha256"] == _digest({k: v for k, v in evidence.items() if k != "evidence_sha256"}),
             "Missing C2d release or idle hardware evidence")
    start, task, end, released = (_cost(evidence[k]) for k in (
        "reservation_start_epoch", "task_start_epoch", "task_end_epoch", "authoritative_released_at_epoch"))
    _require(start == _cost(common_exclusive_start_epoch) and start <= task <= end <= released
             and released - start == _cost(evidence["exclusive_reservation_seconds"]),
             "Incomplete exclusive C2d interval")
    reserved = _ceil9((released - start) * len(lease["gpu_indices"]) / 3600)
    debit = max(reserved, _ceil9(_cost(settled_gpu_h)))
    return dict(exclusive_reservation_gpu_h_exact=str(reserved), reconciled_gpu_h_exact=str(debit),
                within_gross_cap=debit <= _cost(gross_cap_gpu_h),
                posted_cumulative_gpu_h_exact=str(ARCHIVED_R1_TO_R5_POSTED_CUMULATIVE_GPU_H + debit),
                planning_cumulative_gpu_h_exact=str(ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H + debit))


_RATES = ("first_command_accuracy", "correct_slot_accuracy", "ast_validity_rate",
          "complete_safe_plan_rate", "terminal_delivery_rate")
_COUNTS = ("rejection_loop_count", "forced_termination_count")
C2D_REPORTING_KEYS = frozenset((*_RATES, *_COUNTS, "learned_t2_q_status"))


def evaluate_c2d_hidden_train_audit(scores=None, **banks):
    """Keep all five frozen censuses and twelve integer gates. Require learned trajectory reporting."""
    result = c2c.evaluate_c2c_hidden_train_audit(scores, **banks)
    report = c2b._mapping(c2b._mapping(scores if scores is not None else banks).get("reporting"))
    complete = (C2D_REPORTING_KEYS <= report.keys() and report["learned_t2_q_status"] == "unmeasured"
                and all(type(report[k]) in (int, float) and 0 <= report[k] <= 1 for k in _RATES)
                and all(type(report[k]) is int and report[k] >= 0 for k in _COUNTS))
    return dict(result, reporting_complete=complete, passed=result["passed"] and complete,
                integrity_passed=result["integrity_passed"] and complete)


def evaluate_c2d_pair_release(h_audit, g_audit):
    implementation = current_c2d_implementation_files_sha256()
    h, g = map(c2b._mapping, (h_audit, g_audit))
    pair = dict(H=h.get("adapter_sha256"), G=g.get("adapter_sha256"))

    def terminal(row, cell):
        try:
            validate_c2d_source(cell, row.get("source_adapter_sha256"), row.get("source_parent_ledger_sha256"),
                                row.get("synthetic", False))
        except ValueError:
            return False
        scores = c2b._mapping(row.get("scores"))
        return (row.get("protocol") == ROUTE_C_C2D_PROTOCOL and row.get("stage") == "train_audit"
                and row.get("cell") == cell and _provenance(row) and _clean_counters(row)
                and row.get("reporting", scores.get("reporting")) == scores.get("reporting")
                and row.get("terminal_pair") == pair and c2._eq_int(row.get("completed_updates"), 600)
                and c2._eq_int(row.get("rows_seen"), 4160) and row.get("no_asymmetric_checkpoint_selection") is True
                and row.get("implementation_files_sha256") == implementation
                and row.get("inference_config") == C2D_INFERENCE_CONFIG and matches_c2d_schedule(row.get("schedule"))
                and valid_sha256(row.get("cpu_certificate_sha256")) and valid_sha256(row.get("c2d_schedule_order_sha256"))
                and valid_sha256(pair[cell]) and pair[cell] not in FORBIDDEN_WARM_START_ADAPTER_SHA256S
                and pair[cell] != row["source_adapter_sha256"])

    shared = ("synthetic", "world_size", "hardware_profile", "cpu_certificate_sha256", "lease_id",
              "launch_manifest_sha256", "source_parent_ledger_sha256", "c2d_schedule_order_sha256")
    hs, gs = (evaluate_c2d_hidden_train_audit(row.get("scores")) for row in (h, g))
    complete = (terminal(h, "H") and terminal(g, "G") and pair["H"] != pair["G"]
                and all(h.get(k) == g.get(k) for k in shared) and hs["integrity_passed"] and gs["integrity_passed"])
    return dict(h_screen_passed=hs["passed"], g_screen_passed=gs["passed"], pair_integrity_passed=complete,
                pair_complete_for_prospective_dev_request=complete and hs["passed"] and gs["passed"],
                **C2D_PROVENANCE)


def _valid_replay_evidence(meta, synthetic):
    # Check the new policy first. The frozen validator also checks both clocks,
    # trace digests, error totals, per-kind shapes and the three adapter stamps.
    return (isinstance(meta, dict) and meta.get("inference_config") == C2D_INFERENCE_CONFIG
            and meta.get("canary_replay_policy_version") == C2D_INFERENCE_POLICY_VERSION
            and c2c._valid_replay_evidence(dict(meta, inference_config=c2c.C2C_INFERENCE_CONFIG,
                                               canary_replay_policy_version=c2c.C2C_INFERENCE_POLICY_VERSION),
                                           synthetic))


def _passed_canary_checks(meta):
    return (isinstance(meta, dict) and _valid_replay_evidence(meta, meta.get("synthetic") is True)
            and c2c._replay_agrees(meta) and _clean_counters(meta))


def require_c2d_predecessors(stage, cell, states):
    """Apply the same gate before opening private banks and under the campaign writer lock."""
    _require(stage in _STAGES and cell in C2D_CELLS, "Unknown C2d reservation")
    if stage == "canary":
        return
    for arm in C2D_CELLS:
        events = states.get(arm, {}).get("events", [])
        n = _STAGES.index(stage)
        _require([e["stage"] for e in events[:n]] == list(_STAGES[:n])
                 and all(e["status"] == "completed" for e in events), "Both completed C2d predecessors required")
        meta = events[0]["metadata"]
        _require(meta.get("repricing_passed") is True and _passed_canary_checks(meta),
                 "Both C2d canaries must pass repricing before training")
    if stage == "train_audit" and cell == "G":
        last = states["H"]["events"][-1]
        _require(last["stage"] == "train_audit" and last["metadata"]["screen"]["integrity_passed"] is True,
                 "C2d H integrity required before G audit")


def sign_c2d_receipt(receipt_body, key_path):
    """Bind C2d identity in every receipt. The private key stays binary in the campaign directory."""
    _require(isinstance(receipt_body, dict) and _provenance(receipt_body)
             and receipt_body.get("protocol", ROUTE_C_C2D_PROTOCOL) == ROUTE_C_C2D_PROTOCOL
             and not {"receipt_sha256", "hmac_sha256"}.intersection(receipt_body), "Invalid unsigned C2d receipt")
    body = dict(receipt_body, protocol=ROUTE_C_C2D_PROTOCOL)
    key = Path(key_path).read_bytes()
    _require(len(key) == 32, "Invalid C2d receipt key")
    return dict(body, receipt_sha256=_digest(body), hmac_sha256=hmac.new(key, _json(body).encode(), sha256).hexdigest())


def verify_c2d_receipt(receipt, key_path):
    if not isinstance(receipt, dict) or receipt.get("protocol") != ROUTE_C_C2D_PROTOCOL:
        return False
    try:
        body = receipt.copy()
        signature, digest = body.pop("hmac_sha256"), body.pop("receipt_sha256")
        expected = sign_c2d_receipt(body, key_path)
        return hmac.compare_digest(signature, expected["hmac_sha256"]) and digest == expected["receipt_sha256"]
    except (KeyError, OSError, TypeError, ValueError):
        return False


_CARRY = str(ARCHIVED_R1_TO_R5_PLANNING_CUMULATIVE_GPU_H)
_SHARED = ("synthetic", "world_size", "hardware_profile", "source_parent_ledger_sha256",
           "cpu_certificate_sha256", "implementation_files_sha256", "inference_config")


class C2dCampaignRegistry(c2b._CampaignLog):
    """One locked append-only register binds the paired ledgers and six single-use markers."""

    record_key = "events"

    def __init__(self, registry_dir, *, cpu_certificate_sha256):
        _require(valid_sha256(cpu_certificate_sha256), "Invalid C2d registry certificate")
        name = f"c2d_v1_{cpu_certificate_sha256}.json"
        slots = [f"{cell}_{stage}" for cell in C2D_CELLS for stage in _STAGES]
        super().__init__(Path(registry_dir) / name, name, slots)
        self.certificate = cpu_certificate_sha256

    def _snapshot(self, uid, records):
        markers, cells = {}, {}
        shared = records[0]["binding"] if records else {}
        for event in records:
            cell, stage = event["cell"], event["stage"]
            member = cells.setdefault(cell, dict(event["identity"], stages=[]))
            _require(cell in C2D_CELLS and stage in _STAGES and event["binding"] == shared
                     and shared["cpu_certificate_sha256"] == self.certificate
                     and member == dict(event["identity"], stages=list(_STAGES[:_STAGES.index(stage)])),
                     "Duplicate, unmatched or out-of-order C2d campaign event")
            member["stages"].append(stage)
            markers[f"{cell}_{stage}"] = dict(protocol=ROUTE_C_C2D_PROTOCOL, ledger_id=uid, event=event)
        return dict(protocol=ROUTE_C_C2D_PROTOCOL, ledger_id=uid, events=records, cells=cells,
                    carry_in_gpu_h_exact=_CARRY, **shared, **C2D_PROVENANCE), markers

    def _reserve(self, ledger, stage, ticket):
        registry = self.read()
        states = {}
        for cell, member in registry["cells"].items():
            registered = C2dGpuHourLedger(member["ledger_path"], cell=cell, synthetic=ledger.synthetic,
                                         stage_caps=member["caps_exact"])
            state = states[cell] = registered.verify_no_overruns()
            _require(member["ledger_id"] == state["ledger_id"]
                     and member["stages"] == [e["stage"] for e in state["events"]]
                     and all(state[k] == ticket[k] for k in _SHARED), "Unmatched C2d registered attempt")
        require_c2d_predecessors(stage, ledger.cell, states)
        event = dict(cell=ledger.cell, stage=stage, binding={k: ticket[k] for k in _SHARED},
                     identity=dict(ledger_path=str(ledger.path.resolve()), ledger_id=ticket["ledger_id"],
                                   caps_exact=ledger.caps_exact))
        self._append(registry["ledger_id"], [*registry["events"], event], f"{ledger.cell}_{stage}")


class C2dGpuHourLedger(c2b._CampaignLog):
    """Reserve before work. Charge failed and interrupted stages, including validation."""

    record_key = "events"

    def __init__(self, path=None, *, cell, synthetic=False, stage_caps=None):
        _require(type(synthetic) is bool, "Invalid C2d mode")
        super().__init__(path, c2d_filename(cell, "gpu_hours.json"), _STAGES)
        self.cell, self.synthetic = cell, synthetic
        self.stage_caps = c2c._stage_caps(stage_caps, synthetic)
        self.caps_exact = {k: str(v.normalize()) for k, v in self.stage_caps.items()}
        self.caps = {k: float(v) for k, v in self.stage_caps.items()}
        self.key_path = self.path.with_name(c2d_filename(cell, "receipt.key"))

    def _snapshot(self, uid, events):
        body = dict(protocol=ROUTE_C_C2D_PROTOCOL, cell=self.cell, ledger_id=uid, events=events,
                    caps_exact=self.caps_exact, caps=self.caps, carry_in_gpu_h_exact=_CARRY,
                    schedule=ROUTE_C_C2D_SCHEDULE, **C2D_PROVENANCE)
        if not events:
            _require(not self.key_path.exists(), "Missing C2d ledger after key creation")
            return dict(body, total_spent=0., total_spent_exact="0", total_gpu_h_actual=0), {}
        binding = events[0]["binding"]
        validate_c2d_source(self.cell, binding["source_adapter_sha256"], binding["source_parent_ledger_sha256"],
                            self.synthetic)
        _require(binding["synthetic"] is self.synthetic and binding["inference_config"] == C2D_INFERENCE_CONFIG
                 and binding["implementation_files_sha256"] == current_c2d_implementation_files_sha256()
                 and [e["stage"] for e in events] == list(_STAGES[:len(events)]), "Changed C2d ledger identity")
        markers = {e["stage"]: dict(protocol=ROUTE_C_C2D_PROTOCOL, ledger_id=uid, stage=e["stage"],
                                    cell=self.cell, prior_events_sha256=_digest(events[:i]))
                   for i, e in enumerate(events)}
        total = sum(Decimal(e["gpu_hours_exact"]) for e in events)
        body.update(binding, total_spent=float(total), total_spent_exact=str(total),
                    stage_spent={e["stage"]: e["gpu_hours"] for e in events},
                    total_gpu_h_actual=0 if self.synthetic else float(total))
        return sign_c2d_receipt(body, self.key_path), markers

    def verify_no_overruns(self, *, require_canary=False):
        state = self.read()
        events = state["events"]
        _require(all(e["status"] == "completed" for e in events), "C2d stage reserved, failed or over budget")
        if require_canary:
            _require(events and events[0]["metadata"]["repricing_passed"] is True
                     and _passed_canary_checks(events[0]["metadata"]), "Failed C2d canary")
        return state

    def _completion(self, stage, meta, charge, prior, binding, validation):
        _require(isinstance(meta, dict) and _provenance(meta) and meta.get("inference_config") == C2D_INFERENCE_CONFIG
                 and meta.get("synthetic") is self.synthetic and valid_sha256(meta.get("adapter_sha256"))
                 and valid_sha256(meta.get("receipt_sha256")) and c2._eq_int(meta.get("overflow_skips"), 0)
                 and c2b._duration(meta.get(_VALIDATION)) == validation, "Invalid C2d completion evidence")
        peak = meta.get("nvml_peak_bytes")
        _require(c2c._bounded(peak, C2D_NVML_LIMIT_BYTES) and (self.synthetic or peak > 0)
                 and meta["nvml_peak_gb"] == peak / 1e9, "Invalid C2d NVML evidence")
        counts = {"canary": (8, 256), "train": (600, 19200), "train_audit": (600, 4160)}
        _require((meta["completed_updates"], meta["rows_seen"]) == counts[stage], "Incomplete C2d stage")
        if stage == "canary":
            _require(_valid_replay_evidence(meta, self.synthetic) and type(meta.get("repricing_passed")) is bool,
                     "Invalid C2d replay evidence")
            stressed = compute_stressed_c2d_repricing(
                self.cell, raw_canary_gpu_h=meta["canary_admit_gpu_h_exact"], raw_train_gpu_h=meta["train_proj_gpu_h"],
                raw_train_audit_gpu_h=meta["train_audit_proj_gpu_h"], train_floor_gpu_h=meta["train_floor_gpu_h"],
                synthetic=self.synthetic)
            passed = _passed_canary_checks(meta)
            fits = (all(stressed[k] <= self.stage_caps[k] for k in (*_STAGES, "total"))
                    and charge + stressed["train"] + stressed["train_audit"] <= self.stage_caps["total"])
            _require(all(meta.get(k) == v for k, v in stressed.items() if k.endswith("_admit_gpu_h_exact"))
                     and (not meta["canary_replay_passed"] or passed)
                     and (not meta["repricing_passed"] or (passed and fits)), "Invalid C2d canary repricing")
            return
        adapter = meta["adapter_sha256"]
        _require(adapter not in FORBIDDEN_WARM_START_ADAPTER_SHA256S and adapter != binding["source_adapter_sha256"],
                 "Invalid C2d terminal")
        if stage == "train_audit":
            _require(adapter == prior[1]["metadata"]["adapter_sha256"]
                     and meta["screen"] == evaluate_c2d_hidden_train_audit(meta["scores"]),
                     "C2d screen or adapter differs from terminal")

    @contextmanager
    def stage(self, stage, *, registry, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=2,
              hardware_profile=None, pre_reservation_validation_seconds=0., inference_config=None):
        start = time.perf_counter()
        validate_c2d_source(self.cell, source_adapter_sha256, source_parent_ledger_sha256, self.synthetic)
        spgh = c2._seconds_per_gpu_h(world_size)
        validation = c2b._duration(pre_reservation_validation_seconds)
        files = current_c2d_implementation_files_sha256()
        _require(stage in _STAGES and isinstance(registry, C2dCampaignRegistry)
                 and cpu_certificate_sha256 == registry.certificate
                 and (implementation_files_sha256 is None or files == implementation_files_sha256)
                 and (inference_config is None or inference_config == C2D_INFERENCE_CONFIG), "Invalid C2d reservation")
        binding = dict(source_adapter_sha256=source_adapter_sha256, source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256, synthetic=self.synthetic, world_size=world_size,
                       hardware_profile=c2c._hardware_profile(hardware_profile, world_size, self.synthetic),
                       inference_config=C2D_INFERENCE_CONFIG, implementation_files_sha256=files)
        with registry._locked(), self._locked():
            state = self.verify_no_overruns(require_canary=stage != "canary")
            prior, uid = state["events"], state["ledger_id"]
            _require(len(prior) == _STAGES.index(stage) and (not prior or prior[0]["binding"] == binding),
                     "Out-of-order or changed C2d reservation")
            spent = Decimal(state["total_spent_exact"])
            cap = min(self.stage_caps[stage], self.stage_caps["total"] - spent)
            wall = float(cap * spgh - validation)
            _require(wall > C2D_MARGIN_SECONDS, "Insufficient C2d time for validation and settlement")
            ticket = dict(ledger_id=uid, cell=self.cell, stage=stage, start=start, prior_gpu_hours=float(spent),
                          wall_allowance=wall, remaining=float(cap), deadline=start + wall - C2D_MARGIN_SECONDS,
                          pre_reservation_validation_seconds=pre_reservation_validation_seconds,
                          **deepcopy(binding), **C2D_PROVENANCE)
            for event in prior:
                ticket[event["stage"] + "_metadata"] = deepcopy(event["metadata"])
            registry._reserve(self, stage, ticket)
            if not prior:
                with os.fdopen(os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                    stream.write(secrets.token_bytes(32))
            event = dict(stage=stage, status="reserved", world_size=world_size, wall_allowance=wall,
                         pre_reservation_validation_seconds=pre_reservation_validation_seconds,
                         gpu_hours=float(cap), gpu_hours_exact=str(cap), **C2D_PROVENANCE)
            if not prior:
                event["binding"] = binding
            events = [*prior, event]
            self._append(uid, events, stage)
            success = False
            try:
                yield ticket
                _require(self.read()["events"] == events, "Changed C2d reservation")
                success = True
            finally:
                seconds = time.perf_counter() - start
                charge = (validation + c2._cost(seconds)) / spgh
                ticket.update(wall_seconds=seconds, gpu_hours=float(charge), gpu_hours_exact=str(charge),
                              cumulative_total_spent=float(spent + charge))
                event.update(status="failed", wall_seconds=seconds, gpu_hours=float(charge), gpu_hours_exact=str(charge))
                try:
                    if charge > cap:
                        event["status"] = "over_budget"
                        raise TimeoutError("C2d stage cap exceeded")
                    if success:
                        self._completion(stage, ticket.get("metadata"), charge, prior, binding, validation)
                        event.update(status="completed", metadata=ticket["metadata"])
                finally:
                    training.write_json(self.path, self._snapshot(uid, events)[0])


class JobLifetimeReservationSupervisor(c2c.JobLifetimeReservationSupervisor):
    """Keep Run-5 owner, worker and scheduler termination rules with independent C2d persistence."""

    def _save(self, lease):
        lease["protocol"] = ROUTE_C_C2D_PROTOCOL
        return super()._save(lease)

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            active = lock.read()
            lease = _read_record(self.path) if self.path.exists() else None
            if lease is not None:
                _require(lease.get("protocol") == ROUTE_C_C2D_PROTOCOL and _provenance(lease)
                         and lease.get("lease_sha256") == _digest({k: v for k, v in lease.items() if k != "lease_sha256"})
                         and lease.get("status") in ("active", "released")
                         and (lease["status"] == "active") == (lease.get("released_at_utc") is None),
                         "Invalid C2d reservation")
            _require(not active or (lease and lease["status"] == "active" and active == lease["lease_id"].encode()),
                     "Missing or changed active C2d reservation")
            yield lease
            saved = _read_record(self.path) if self.path.exists() else None
            marker = saved["lease_id"].encode() if saved and saved["status"] == "active" else b""
            if marker != active:
                lock.truncate(0)
                lock.write(marker)
                lock.flush()
                os.fsync(lock.fileno())
