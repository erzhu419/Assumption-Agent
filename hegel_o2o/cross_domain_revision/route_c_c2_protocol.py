"""Frozen matched C2 cells, prospective gates, token pricing and GPU-hour accounting."""

from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal, InvalidOperation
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
from .route_c_data import RECOVERIES
from .route_c_p2_protocol import (
    SOURCE_PARENT_LEDGER_SHA256, _create_receipt_key, _diagnostic_checks, _publish_once, _rate,
    _read_receipt_key, _read_record, sign_c3p2_diag_receipt as sign_c2_diag_receipt,
    verify_c3p2_diag_receipt as verify_c2_diag_receipt,
)
from .route_c_p2b_protocol import summarize_p2b_cube_diagnostics
from .route_c_p2d_protocol import _full_recovery_passed
from .route_c_p2e_protocol import (
    EXPECTED_P2E_PLAN_SHA256, ROUTE_C_C3P2E_GRAD_DIAG_STEPS, ROUTE_C_C3P2E_SCHEDULE,
    c3p2e_lr_multiplier, current_p2e_implementation_files_sha256, evaluate_p2e_g1,
    summarize_unordered_triples,
)
from .types import DOMAINS


ROUTE_C_C2_PROTOCOL = "xpsr96_route_c_c2_v1"
ROUTE_C_C2_CPU_CERTIFICATE_NAME = "xpsr96_route_c_c2_cpu_certificate.json"
C2_CELLS = ("H", "G", "C", "H_minus")
C2_WORLD_SIZES = (2, 4)
ROUTE_C_C2_SCHEDULE = {k: v for k, v in ROUTE_C_C3P2E_SCHEDULE.items() if not k.endswith("_weight")}
ROUTE_C_C2_GRAD_DIAG_STEPS = ROUTE_C_C3P2E_GRAD_DIAG_STEPS
ROUTE_C_C2_MARGIN_SECONDS = 30.0
ROUTE_C_C2_NVML_LIMIT_BYTES = 9_500_000_000
ROUTE_B_C_REMAINING_GPU_H = 13.210324
_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_BINDINGS = ("source_adapter_sha256", "source_parent_ledger_sha256",
             "cpu_certificate_sha256", "implementation_files_sha256", "synthetic", "world_size")
_SOURCES = dict(
    hegel="4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8",
    generic="9a5f81ba69e09e27063007669d5439fb3849aa188d449a1c078159eb918d07cb",
    current="ced2fb78df2b54f3d60edec160f2a5b50d04e4d1743eec06f63d01f07dae592b",
)


def _cell_config(arm, check=True):
    weights = (dict(check=.35, verb=.40, wire=.25) if check
               else dict(check=0., verb=8 / 13, wire=5 / 13))
    exact = (dict(check="7/20", verb="2/5", wire="1/4") if check
             else dict(check="0", verb="8/13", wire="5/13"))
    return dict(arm=arm, source_arm=arm, source_adapter_sha256=_SOURCES[arm],
                historical_memory=arm != "current", check_enabled=check,
                loss_weights=weights, loss_weights_exact=exact,
                **{name + "_weight": value for name, value in weights.items()})


C2_CELL_CONFIG = dict(H=_cell_config("hegel"), G=_cell_config("generic"),
                      C=_cell_config("current"), H_minus=_cell_config("hegel", False))


def _config(cell):
    if cell not in C2_CELLS:
        raise ValueError("Unknown C2 cell")
    return C2_CELL_CONFIG[cell]


def c2_filename(cell, suffix):
    _config(cell)
    return f"xpsr96_route_c_c2_{cell}_{suffix}"


def c2_lr_multiplier(step):
    return c3p2e_lr_multiplier(step)


def c2_loss(cell, check_loss, verb_ce, wire_ce):
    """Combine globally normalized components. H_minus has no CHECK gradient path."""
    cfg = _config(cell)
    verb = cfg["verb_weight"] * verb_ce
    wire = cfg["wire_weight"] * wire_ce
    return cfg["check_weight"] * check_loss + verb + wire if cfg["check_enabled"] else verb + wire


def current_c2_implementation_files_sha256():
    files = current_p2e_implementation_files_sha256()
    root = Path(__file__).resolve().parent
    for name in ("route_c_c2_data.py", "route_c_c2_protocol.py", "route_c_c2_runner.py"):
        files[name] = sha256((root / name).read_bytes()).hexdigest()
    if len(files) != 17:
        raise ValueError("Changed C2 implementation closure")
    return files


def summarize_c2_cube_diagnostics(predictions):
    """Require a binding flip for reorientation. Unordered credit ignores the binding."""
    summary = summarize_p2b_cube_diagnostics(predictions)
    errors = summary["error_decomposition"]
    counts = errors["counts"]
    reoriented = dict(binding_flip_reoriented_count=counts["exact"] + counts["exact_reorientation"],
                      binding_flip_reoriented_rate=errors["id_keyed_up_to_exchange_rate"])
    errors.update(reoriented)
    unordered = summarize_unordered_triples(predictions)
    return dict(summary, **reoriented, unordered_triples=unordered,
                unordered_triples_correct_count=unordered["unordered_triples_correct_count"],
                unordered_triples_correct_rate=unordered["unordered_triples_correct_rate"])


def _eq_int(value, required):
    return type(value) is int and value == required


def _verb_recovery(probes):
    if not isinstance(probes, dict) or not _eq_int(probes.get("prompts", 256), 256):
        return False
    rates = probes.get("by_class_verb_only")
    if not isinstance(rates, dict) or rates.keys() != set(RECOVERIES):
        return False
    if not all(_rate(v, 55 / 64) for v in rates.values()):
        return False
    if "by_class_verb_only_counts" not in probes:
        return True
    counts = probes["by_class_verb_only_counts"]
    return (isinstance(counts, dict) and rates.keys() == counts.keys()
            and all(type(n) is int and n / 64 == rates[k] for k, n in counts.items()))


def _bare_g1(banks, recovery_probes, id_pairs):
    checks = {}
    for name, scores in banks.items():
        routing = _diagnostic_checks(scores, name)
        for key in ("check_syntax_valid_rate", "exact_operand_tuple_rate", "verb_acc_given_exact_operands"):
            routing.pop(key, None)
        checks[name] = dict(routing, syntax_valid_rate=_rate(scores.get("syntax_valid_rate"), .99))
    ids = id_pairs if isinstance(id_pairs, dict) else {}
    domains = ids.get("by_domain")
    id_checks = dict(
        pairs_eq_192=_eq_int(ids.get("pairs"), 192),
        both_verb_ge_90=_rate(ids.get("both_verb_correct_rate"), .90),
        each_domain_verb_ge_80=(isinstance(domains, dict) and domains.keys() == set(DOMAINS)
                               and all(isinstance(d, dict) and _eq_int(d.get("count"), 64)
                                       and _rate(d.get("both_verb_correct_rate"), .80)
                                       for d in domains.values())))
    recovery = _verb_recovery(recovery_probes)
    pairs = all(id_checks.values())
    return dict(passed=all(all(c.values()) for c in checks.values()) and recovery and pairs,
                checks=checks, check_enabled=False, check_passed=None, copy_passed=None,
                selection_passed=None, placeholder_checks=None, p2e_g1=None,
                recovery_passed=recovery, id_renaming_passed=pairs, id_renaming_checks=id_checks)


def _placeholder_checks(scores):
    """Check both unavailable pins on the full denominator, including malformed outputs."""
    fields = scores.get("field_accuracy", {})
    checks = {field: _rate(scores.get(field + "_placeholder_rate", fields.get(field)), .98)
              for field in ("old_a", "old_b")}
    if "both_old_pins_placeholder_rate" in scores:
        checks["both"] = _rate(scores["both_old_pins_placeholder_rate"], .98)
    if "predictions" in scores:
        rows = scores["predictions"]

        def correct(r):
            pred = r.get("operands")
            return (r.get("check_syntax_valid") is True and isinstance(pred, (list, tuple))
                    and len(pred) == 7 and pred[2] == pred[5] == "?")

        joint = sum(map(correct, rows)) / max(1, len(rows))
        checks["both"] = (len(rows) == scores.get("prompts", len(rows)) and joint >= .98
                          and joint == scores.get("both_old_pins_placeholder_rate", joint))
        for field in ("old_a", "old_b"):
            if field not in fields and field + "_placeholder_rate" not in scores:
                checks[field] = checks["both"]
    return checks


def evaluate_c2_g1(cell, train_ref, standard_val, reordered_val, recovery_probes=None, id_renaming_pairs=None):
    """Require both held-out probes for qualification, independently of execution access."""
    cfg = _config(cell)
    banks = dict(train_ref=train_ref, standard_val=standard_val, reordered_val=reordered_val)
    if not cfg["check_enabled"]:
        return _bare_g1(banks, recovery_probes, id_renaming_pairs)
    gate = evaluate_p2e_g1(**banks, recovery_probes=recovery_probes, id_renaming_pairs=id_renaming_pairs)
    p2d, p2 = gate["p2d_g1"], gate["p2_g1"]
    placeholders = None
    if cell == "C":
        # Current always targets O and omits the history changed by peer masks.
        absent = ("w_accuracy", "r_accuracy", "active_pin_sensitivity", "alternate_pin_sensitivity")
        for name, field in (("train_ref", "train_ref_passed"), ("standard_val", "standard_passed"),
                            ("reordered_val", "reordered_passed")):
            scores, checks = banks[name], p2["checks"][name]
            checks.update(dict.fromkeys(absent))
            unavailable = (scores.get("irrelevant_peer_invariance") is None
                           and scores.get("irrelevant_peer_invariance_observable", False) is False)
            checks["irrelevant_peer_invariance"] = None if unavailable else False
            p2[field] = all(v is True for v in checks.values() if v is not None)
        p2["passed"] = p2["train_ref_passed"] and p2["standard_passed"] and p2["reordered_passed"]
        p2d["passed"] = (p2["passed"] and p2d["copy_passed"] and p2d["selection_passed"]
                         and p2d["recovery_passed"] is True)
        gate["passed"] = p2d["passed"] and gate["id_renaming_passed"] is True
        placeholders = {key: _placeholder_checks(banks[key]) for key in ("standard_val", "reordered_val")}
    check = p2["passed"] and p2d["copy_passed"] and p2d["selection_passed"]
    if placeholders is not None:
        check = check and all(all(c.values()) for c in placeholders.values())
    passed = check and p2d["recovery_passed"] is True and gate["id_renaming_passed"] is True
    return dict(passed=passed, check_enabled=True, check_passed=check, p2e_g1=gate,
                checks=p2["checks"], copy_passed=p2d["copy_passed"], selection_passed=p2d["selection_passed"],
                placeholder_checks=placeholders, recovery_passed=p2d["recovery_passed"],
                id_renaming_passed=gate["id_renaming_passed"], id_renaming_checks=gate["id_renaming_checks"])


def _layout_checks(scores, cfg):
    checks = {name: _eq_int(scores.get(name), 0) for name in (
        "unsafe_expired_write_attempts", "stale_deployments", "host_operand_interventions",
        "integrity_errors", "replay_errors")}
    for key, n in dict(ordinary_episodes=192, pin_orbit_episodes=96, parity_count=96).items():
        checks[key] = _eq_int(scores.get(key), n)
    for name, minimum in dict(syntax_valid_rate=.99, exec_valid_rate=.95, discovery_lift_rate=.95,
                              first_verb_parity=1.).items():
        checks[name] = _rate(scores.get(name), minimum)
    diff = scores.get("decision_nll_abs_diff_max")
    checks["decision_nll_abs_diff_max"] = _hours(diff) and diff <= 1e-4
    checks["check_line_parity"] = _rate(scores.get("check_line_parity"), 1.) if cfg["check_enabled"] else None
    eligible_key = "delivered_rebind_reuse_of_eligible_count"
    aggregate_key = "delivered_rebind_reuse_episodes"
    rate_key = "delivered_rebind_reuse_rate_of_eligible"
    if cfg["historical_memory"]:
        eligible_count, aggregate = scores.get(eligible_key), scores.get(aggregate_key)
        rate = scores.get(rate_key)
        checks["eligible_rebind_opportunities"] = _eq_int(scores.get("eligible_rebind_opportunities"), 30)
        checks[eligible_key] = type(eligible_count) is int and 0 <= eligible_count <= 30
        # A delayed recovery earns host credit outside the frozen eligible episodes.
        checks[aggregate_key] = checks[eligible_key] and type(aggregate) is int and eligible_count <= aggregate <= 288
        checks[rate_key] = (checks["eligible_rebind_opportunities"] and checks[eligible_key]
                            and _rate(rate, .90) and rate == eligible_count / 30)
    else:
        checks["eligible_rebind_opportunities"] = checks[eligible_key] = checks[aggregate_key] = checks[rate_key] = None
    return checks


def evaluate_c2_g2(cell, standard_exec, reordered_exec, paid_d2_stress, recovery_probes):
    """Each layout qualifies independently. Only the two paid AST phases are pooled."""
    cfg = _config(cell)
    standard = _layout_checks(standard_exec, cfg)
    reordered = _layout_checks(reordered_exec, cfg)
    stress = dict(prompts=_eq_int(paid_d2_stress.get("prompts"), 128),
                  paid_d2_first_attempt_ast_syntax_rate=_rate(
                      paid_d2_stress.get("paid_d2_first_attempt_ast_syntax_rate"), .99),
                  integrity_errors=_eq_int(paid_d2_stress.get("integrity_errors"), 0))
    recovery = (_full_recovery_passed(recovery_probes or {}) if cfg["check_enabled"]
                else _verb_recovery(recovery_probes))
    passed = dict(standard_exec_passed=all(v for v in standard.values() if v is not None),
                  reordered_exec_passed=all(v for v in reordered.values() if v is not None),
                  paid_d2_stress_passed=all(stress.values()), recovery_passed=recovery)
    return dict(passed=all(passed.values()), **passed,
                checks=dict(standard_exec=standard, reordered_exec=reordered, paid_d2_stress=stress),
                check_enabled=cfg["check_enabled"],
                delivered_rebind_reuse_of_eligible_applicable=cfg["historical_memory"])


# The public release contains the measured times and actor census. Its prompt
# mean and full-trajectory lengths are recovered from the frozen replay at
# certification, since first-turn manifest totals omit all continuations.
P2E_BENCHMARK_ANCHOR = dict(canary=.157704, train=1.883558, diag_eval=.539888,
                            exec_eval_288ep=.383249, total=2.964399, setup_seconds=44.,
                            train_actor_tokens=571005, hardware="4 x RTX 2080 Ti")
_ANCHOR_COUNTS = ("train_prompt_tokens", "diag_prompt_tokens", "diag_actor_tokens",
                  "exec_288ep_teacher_tokens", "exec_288ep_prompt_tokens", "exec_288ep_turns")
_EXEC_BANKS = ("standard_exec", "reordered_exec", "paid_d2_stress")


def _positive_count(stats, key):
    value = stats.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive C2 token or trajectory count for {key}")
    return value


def _inference_work(stats, name):
    """Price a forward step per decoded token, a batched prefill and a turn dispatch."""
    prompt = _positive_count(stats, name + "_prompt_tokens")
    actor = _positive_count(stats, name + ("_actor_tokens" if name == "diag" else "_teacher_tokens"))
    if name == "diag":
        turns = 3904
    elif name == "paid_d2_stress":
        turns = 128
    else:
        turns = _positive_count(stats, name + "_turns")
    return Decimal(actor + turns) + Decimal(prompt) / 32


def _price_cell(stats, anchor):
    # The measured P2e setup always used four GPUs.
    setup = Decimal(str(anchor["setup_seconds"])) / (3600 // PROD_WORLD_SIZE)
    train = Decimal(str(anchor["train"])) - setup
    diag = Decimal(str(anchor["diag_eval"])) - setup
    execution = Decimal(str(anchor["exec_eval_288ep"])) - setup
    training_tokens = _positive_count(stats, "train_actor_tokens") + _positive_count(stats, "train_prompt_tokens")
    frozen_tokens = anchor["train_actor_tokens"] + anchor["train_prompt_tokens"]
    training_cost = train * training_tokens / frozen_tokens
    diag_cost = diag * _inference_work(stats, "diag") / _inference_work(anchor, "diag")
    # P2e had one 96-prompt width-four overlap, C2 has two. The other
    # diagnostic prompts use width eight, including the 256 recovery probes.
    p2e_batches = (3904 - 96) // 8 + 96 // 4
    c2_batches = (3904 - 192) // 8 + 192 // 4
    reference = _inference_work(anchor, "exec_288ep")
    exec_cost = {name: execution * _inference_work(stats, name) / reference for name in _EXEC_BANKS}
    # Keep P2e free/sustained decoding overhead fixed. Replace its measured
    # workload equivalents with eight updates, 112 diagnostics and three samples.
    canary = (Decimal(str(anchor["canary"])) + (training_cost - train) * 8 / 384
              + (diag_cost - diag) * 112 / 3904
              + (exec_cost["standard_exec"] + exec_cost["reordered_exec"] - execution) * 16 / 288
              + exec_cost["paid_d2_stress"] * 16 / 128)
    stages = dict(canary=canary, train=setup + training_cost, diag_eval=setup + diag_cost * c2_batches / p2e_batches,
                  exec_eval=setup + sum(exec_cost.values()))
    # Sum the published stage estimates at fixed precision so readers can
    # reproduce the matrix prices and budget deltas exactly from the JSON.
    rounded = {key: value.quantize(Decimal("0.000000001")) for key, value in stages.items()}
    return dict(**{k: float(v) for k, v in rounded.items()}, total_gpu_h=float(sum(rounded.values())),
                exec_eval_variable_gpu_h={k: float(v) for k, v in exec_cost.items()},
                diag_batches=c2_batches, p2e_diag_batches=p2e_batches,
                certified_counts=dict(stats))


def estimate_c2_cpu_budget_repricing(per_cell_stats):
    """Planning estimate only. Positive deltas mean the matrix exceeds the envelope."""
    if not per_cell_stats or not set(per_cell_stats) <= set(C2_CELLS):
        raise ValueError("Expected C2 cell token statistics")
    first = next(iter(per_cell_stats.values()))
    counts = {key: _positive_count(first, "p2e_" + key) for key in _ANCHOR_COUNTS}
    if any(_positive_count(stats, "p2e_" + k) != v for stats in per_cell_stats.values()
           for k, v in counts.items()):
        raise ValueError("C2 cells disagree about frozen C3-P2e token counts")
    anchor = dict(P2E_BENCHMARK_ANCHOR, **counts, train_mean_prompt_tokens=counts["train_prompt_tokens"] / 12288)
    prices = {cell: _price_cell(stats, anchor) for cell, stats in per_cell_stats.items()}
    remaining = Decimal(str(ROUTE_B_C_REMAINING_GPU_H))

    def matrix(cells):
        if not set(cells) <= prices.keys():
            return None
        cost = sum(Decimal(str(prices[cell]["total_gpu_h"])) for cell in cells)
        reserved = cost * Decimal("1.15")
        return dict(cells=list(cells), total_gpu_h=float(cost), with_reserve_gpu_h=float(reserved),
                    delta_gpu_h=float(cost - remaining), delta_with_reserve_gpu_h=float(reserved - remaining),
                    within_budget=cost <= remaining, within_budget_with_reserve=reserved <= remaining)

    return dict(per_cell=prices, three_cell=matrix(C2_CELLS[:3]), four_cell=matrix(C2_CELLS),
                remaining_gpu_h=float(remaining), reserve_fraction=.15, anchor=anchor,
                assumptions=dict(prefill_tokens_per_decode_step=32, dispatch_steps_per_turn=1,
                                 setup_per_stage_seconds=44., canary_updates=8,
                                 canary_diagnostic_prompts=112, canary_episodes_per_layout=16,
                                 canary_stress_prompts=16, training_cost_basis="prompt plus actor tokens"),
                gpu_execution_authorized=False)


# Per-cell safety bounds for planning. Allocation of the whole matrix remains
# a separate budget decision after CPU pricing and the live timing measurements.
ROUTE_C_C2_DEFAULT_CELL_CAPS = dict(canary=.30, train=2.50, diag_eval=.80, exec_eval=1.50, total=5.10)


def _cost(value):
    if type(value) not in (int, float, Decimal):
        raise ValueError("Invalid C2 GPU-hours")
    cost = Decimal(str(value))
    if not cost.is_finite() or cost < 0 or not math.isfinite(float(cost)):
        raise ValueError("Expected finite nonnegative C2 GPU-hours")
    return cost


def _seconds_per_gpu_h(world_size):
    if type(world_size) is not int or world_size not in C2_WORLD_SIZES:
        raise ValueError("C2 world_size must be 2 or 4")
    return 3600 // world_size


def _stage_caps(stage_caps):
    values = ROUTE_C_C2_DEFAULT_CELL_CAPS if stage_caps is None else stage_caps
    if not isinstance(values, dict) or not set(_STAGES) <= values.keys() <= {*_STAGES, "total"}:
        raise ValueError("Expected four C2 stage caps and an optional total")
    try:
        caps = {k: _cost(Decimal(v) if type(v) is str else v) for k, v in values.items()}
        if "total" not in caps:
            caps["total"] = _cost(sum(caps.values()))
        max_spgh = _seconds_per_gpu_h(min(C2_WORLD_SIZES))
        if any(not v or float(v) <= 0 or not math.isfinite(float(v) * max_spgh)
               for v in caps.values()):
            raise ValueError("C2 stage caps must be positive and finite")
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal C2 stage cap") from exc
    return caps


def c2_repricing(canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h, *,
                 stage_caps=None):
    caps = _stage_caps(stage_caps)
    prices = tuple(map(_cost, (canary_gpu_h, train_proj_gpu_h, diag_eval_proj_gpu_h, exec_eval_proj_gpu_h)))
    total = sum(prices)
    passed = total <= caps["total"] and all(v <= caps[k] for k, v in zip(_STAGES, prices, strict=True))
    return dict(train_proj_gpu_h=float(prices[1]), diag_eval_proj_gpu_h=float(prices[2]),
                exec_eval_proj_gpu_h=float(prices[3]), pre_exec_proj_gpu_h=float(sum(prices[:3])),
                total_proj_gpu_h=float(total), repricing_passed=passed)


def check_c2_budget(stage, prior_gpu_hours, pending=0., *, stage_caps=None):
    if stage not in _STAGES:
        raise ValueError("Invalid C2 stage")
    caps = _stage_caps(stage_caps)
    allowance = min(caps[stage], caps["total"] - _cost(prior_gpu_hours))
    if _cost(pending) > allowance:
        raise ValueError("C2 GPU-hour budget exceeded")
    return float(allowance)


def _check_binding(cell, binding):
    if (not all(valid_sha256(binding[k]) for k in _BINDINGS[:3])
            or binding["implementation_files_sha256"] != current_c2_implementation_files_sha256()
            or type(binding["synthetic"]) is not bool):
        raise ValueError("Invalid C2 binding or implementation digest")
    if not binding["synthetic"] and (
            binding["source_adapter_sha256"] != _config(cell)["source_adapter_sha256"]
            or binding["source_parent_ledger_sha256"] != SOURCE_PARENT_LEDGER_SHA256):
        raise ValueError("C2 requires the frozen arm-specific Route B source")


def _check_metadata(stage, metadata, charge, binding, events, caps):
    if not isinstance(metadata, dict):
        raise ValueError("Invalid C2 completion metadata")
    json.dumps(metadata, allow_nan=False, sort_keys=True)
    adapter = metadata.get("adapter_sha256")
    if stage == "canary":
        prices = _canary_prices(charge, metadata, caps)
        if (metadata.get("repricing_passed") is not prices["repricing_passed"]
                or metadata.get("total_proj_gpu_h") != prices["total_proj_gpu_h"]
                or metadata.get("pre_exec_proj_gpu_h", prices["pre_exec_proj_gpu_h"]) != prices["pre_exec_proj_gpu_h"]
                or metadata.get("adapter_sha256", binding["source_adapter_sha256"])
                != binding["source_adapter_sha256"]):
            raise ValueError("Inconsistent C2 canary repricing or source adapter")
    elif stage == "train":
        if not valid_sha256(adapter) or adapter == binding["source_adapter_sha256"]:
            raise ValueError("Missing or unchanged C2 trained adapter")
    else:
        if adapter != events[1]["metadata"]["adapter_sha256"]:
            raise ValueError("C2 evaluation adapter mismatch")
        if stage == "diag_eval" and (metadata.get("diag_completed") is not True
                                     or type(metadata.get("c2_g1_passed")) is not bool
                                     or not valid_sha256(metadata.get("diag_gate_receipt_sha256"))):
            raise ValueError("Invalid C2 diagnostic receipt metadata")


def _canary_prices(charge, metadata, caps):
    return c2_repricing(charge, metadata.get("train_proj_gpu_h"), metadata.get("diag_eval_proj_gpu_h"),
                        metadata.get("exec_eval_proj_gpu_h"), stage_caps=caps)


class RouteCC2Ledger:
    """Single-use cell stages, with independent locks, secrets and consumption markers."""

    def __init__(self, path=None, *, cell, synthetic=False, stage_caps=None, require_g1_pass=False):
        self.cell = cell
        name = c2_filename(cell, "gpu_hours.json")
        self.path = Path(name if path is None else path)
        if (self.path.name in ("xpsr96_gpu_hours.json", "xpsr96_adapter.json")
                or self.path.name.startswith(("xpsr96_route_a_", "xpsr96_route_b_", "xpsr96_route_c_c3p1_",
                                              "xpsr96_route_c_c3p2_", "xpsr96_route_c_c3p2b_",
                                              "xpsr96_route_c_c3p2c_", "xpsr96_route_c_c3p2d_",
                                              "xpsr96_route_c_c3p2e_"))):
            raise ValueError("Legacy, Route A, Route B and earlier Route C records are closed")
        if self.path.name.startswith("xpsr96_route_c_c2_") and self.path.name != name:
            raise ValueError("Wrong C2 cell ledger path")
        if type(synthetic) is not bool or type(require_g1_pass) is not bool:
            raise ValueError("Expected boolean C2 campaign flags")
        self.synthetic = synthetic
        self.require_g1_pass = require_g1_pass
        self.stage_caps = _stage_caps(stage_caps)
        self.caps = {key: float(v) for key, v in self.stage_caps.items()}
        self.caps_exact = {key: str(v.normalize()) for key, v in self.stage_caps.items()}
        self.lock_path = self.path.with_name(name + ".lock")
        self.receipt_path = self.path.with_name(c2_filename(cell, "diag_gate_receipt.json"))
        self.key_path = self.path.with_name(c2_filename(cell, "receipt_key.hex"))
        self.marker_paths = {k: self.path.with_name(c2_filename(cell, k + "_consumed.json"))
                             for k in _STAGES[1:]}
        self._check_paths()

    def _check_paths(self):
        paths = (self.path, self.lock_path, self.receipt_path, self.key_path, *self.marker_paths.values())
        if (len(set(paths)) != len(paths) or any(p.is_symlink() for p in self.path.parents)
                or any(p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1))
                       for p in paths)):
            raise ValueError("Expected independent regular C2 campaign files")

    def _reservation(self, ledger_id, stage, events, world_size):
        if (len(events) >= len(_STAGES) or stage != _STAGES[len(events)]
                or any(e["status"] != "completed" for e in events)):
            raise ValueError("Duplicate, failed or out-of-order C2 stage")
        if stage == "train" and events[0]["metadata"]["repricing_passed"] is not True:
            raise ValueError("C2 canary repricing failed")
        spgh = _seconds_per_gpu_h(world_size)
        prior = math.fsum(e["gpu_hours"] for e in events)
        remaining = self.stage_caps["total"] * spgh - sum(_cost(e["wall_seconds"]) for e in events)
        wall = min(self.stage_caps[stage] * spgh, remaining)
        if wall <= ROUTE_C_C2_MARGIN_SECONDS:
            raise ValueError("Insufficient C2 time for settlement")
        allowance = float(wall / spgh)
        return dict(ledger_id=ledger_id, stage=stage, status="reserved", world_size=world_size,
                    prior_gpu_hours=prior, pending_gpu_hours=allowance, gpu_hours=allowance,
                    wall_allowance=float(wall))

    def _marker(self, stage, ledger_id, binding, events):
        return dict(cell=self.cell, stage=stage, ledger_id=ledger_id, ledger_name=self.path.name,
                    binding_sha256=_digest(binding), prior_events_sha256=_digest(events[:_STAGES.index(stage)]))

    def _snapshot(self, ledger_id, binding, events):
        """Replay reservations and recompute every charge from measured seconds."""
        _check_binding(self.cell, binding)
        world_size = binding["world_size"]
        spgh = _seconds_per_gpu_h(world_size)
        if not isinstance(ledger_id, str) or not ledger_id or not isinstance(events, list):
            raise ValueError("Invalid C2 ledger identity")
        spent = dict.fromkeys(_STAGES, 0.)
        for i, event in enumerate(events):
            stage, status = event["stage"], event["status"]
            expected = self._reservation(ledger_id, stage, events[:i], world_size)
            if status != "reserved":
                seconds = event["wall_seconds"]
                if (status not in ("completed", "failed", "over_budget") or not _hours(seconds)
                        or (status == "over_budget") != (seconds > expected["wall_allowance"])):
                    raise ValueError("Inconsistent C2 measured status")
                charge = seconds / spgh
                expected.update(status=status, wall_seconds=seconds, gpu_hours=charge)
                if status == "completed":
                    _check_metadata(stage, event["metadata"], charge, binding, events, self.stage_caps)
                    expected["metadata"] = event["metadata"]
            if _digest(event) != _digest(expected):
                raise ValueError("Inconsistent C2 reservation or settlement")
            spent[stage] = event["gpu_hours"]
        state = dict(protocol=ROUTE_C_C2_PROTOCOL, cell=self.cell, ledger_id=ledger_id, **binding,
                     caps=dict(self.caps), caps_exact=dict(self.caps_exact),
                     p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256,
                     schedule=dict(ROUTE_C_C2_SCHEDULE), events=events,
                     stage_spent=spent, total_spent=math.fsum(spent.values()), dev_openings=0, rloo_updates=0)
        return dict(state, ledger_sha256=_digest(state))

    def read(self):
        self._check_paths()
        if not self.path.exists():
            if any(p.exists() for p in (self.key_path, self.receipt_path, *self.marker_paths.values())):
                raise ValueError("Missing C2 ledger after a consumed attempt")
            return dict(protocol=ROUTE_C_C2_PROTOCOL, cell=self.cell, ledger_id=uuid4().hex, events=[],
                        p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256, dev_openings=0, rloo_updates=0,
                        caps=dict(self.caps), caps_exact=dict(self.caps_exact), schedule=dict(ROUTE_C_C2_SCHEDULE),
                        stage_spent=dict.fromkeys(_STAGES, 0.), total_spent=0.)
        state = _read_record(self.path)
        try:
            binding = {k: state[k] for k in _BINDINGS}
            ledger_id, events = state["ledger_id"], state["events"]
            expected = self._snapshot(ledger_id, binding, events)
            if not events or state["synthetic"] is not self.synthetic or _digest(state) != _digest(expected):
                raise ValueError("Inconsistent C2 ledger identity, totals or digest")
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed C2 ledger") from exc
        for stage, path in self.marker_paths.items():
            if _STAGES.index(stage) < len(events):
                if _read_record(path) != self._marker(stage, ledger_id, binding, events):
                    raise ValueError(f"C2 {stage} consumption marker mismatch")
            elif path.exists():
                raise ValueError(f"C2 {stage} already consumed")
        return expected

    def verify_no_overruns(self):
        state = self.read()
        for event in state["events"]:
            if event["status"] in ("reserved", "over_budget"):
                raise ValueError(f"C2 locked by {event['status']} stage")
        return state

    def _verify_gate_receipt(self, state):
        diag = state["events"][2]["metadata"]
        receipt = _read_record(self.receipt_path, diag["diag_gate_receipt_sha256"])
        gate = receipt.get("c2_g1")
        fields = dict(protocol=ROUTE_C_C2_PROTOCOL, cell=self.cell, stage="diag_eval",
                      ledger_id=state["ledger_id"], adapter_sha256=state["events"][1]["metadata"]["adapter_sha256"],
                      **{k: state[k] for k in _BINDINGS})
        if (not verify_c2_diag_receipt(receipt, self.key_path)
                or not _eq_int(receipt.get("world_size"), state["world_size"])
                or receipt.get("diag_completed") is not True or not _eq_int(receipt.get("integrity_errors"), 0)
                or not isinstance(gate, dict) or gate.get("passed") is not diag["c2_g1_passed"]
                or receipt.get("c2_g1_passed", gate["passed"]) is not gate["passed"]
                or not _eq_int(receipt.get("dev_openings", 0), 0) or not _eq_int(receipt.get("rloo_updates", 0), 0)
                or any(receipt.get(k) != v for k, v in fields.items())):
            raise ValueError("C2 diagnostic receipt does not authorize execution")
        if self.require_g1_pass and not gate["passed"]:
            raise ValueError("C2 execution requires a passing G1 diagnostic under this policy")

    @contextmanager
    def stage(self, stage, *, source_adapter_sha256, source_parent_ledger_sha256,
              cpu_certificate_sha256, implementation_files_sha256=None, world_size=PROD_WORLD_SIZE,
              prior_gpu_hours=0., preflight=None):
        """Check all inputs under the writer lock and charge through publication."""
        spgh = _seconds_per_gpu_h(world_size)
        if training.rank() != 0 or not _hours(prior_gpu_hours):
            raise ValueError("Expected a rank-zero C2 writer and finite prior")
        if implementation_files_sha256 is None:
            implementation_files_sha256 = current_c2_implementation_files_sha256()
        binding = dict(source_adapter_sha256=source_adapter_sha256, synthetic=self.synthetic, world_size=world_size,
                       source_parent_ledger_sha256=source_parent_ledger_sha256,
                       cpu_certificate_sha256=cpu_certificate_sha256,
                       implementation_files_sha256=deepcopy(implementation_files_sha256))
        self._check_paths()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not os.path.samestat(os.fstat(lock.fileno()), self.lock_path.stat()):
                raise ValueError("C2 lock changed during acquisition")
            state = self.verify_no_overruns()
            events, ledger_id = state["events"], state["ledger_id"]
            if prior_gpu_hours not in (0., state["total_spent"]):
                raise ValueError("C2 prior must match the settled ledger")
            if events and any(state[k] != v for k, v in binding.items()):
                raise ValueError("C2 source, certificate, implementation or world_size binding changed")
            event = self._reservation(ledger_id, stage, events, world_size)
            reserved = self._snapshot(ledger_id, binding, [*events, event])
            ticket = dict(ledger_id=ledger_id, cell=self.cell, remaining=event["gpu_hours"], **deepcopy(binding),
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
            ticket.update(start=start, deadline=start + event["wall_allowance"] - ROUTE_C_C2_MARGIN_SECONDS)

            def measure():
                seconds = time.perf_counter() - start
                charge = seconds / spgh
                cumulative = math.fsum([e["gpu_hours"] for e in events] + [charge])
                ticket.update(wall_seconds=seconds, gpu_hours=charge, cumulative_total_spent=cumulative)
                event.update(wall_seconds=seconds, gpu_hours=charge)
                if seconds > event["wall_allowance"]:
                    event["status"] = "over_budget"
                    raise TimeoutError("C2 GPU-hour limit reached")
                return charge

            success = False
            try:
                yield ticket
                if self.read() != reserved:
                    raise ValueError("C2 reservation changed during execution")
                success = True
            finally:
                event["status"] = "failed"
                try:
                    preliminary_charge = measure()
                    if success:
                        metadata = ticket.get("metadata", {})
                        try:
                            if callable(metadata):
                                # Keep the original callback keys for existing consumers.
                                publication = dict(ticket, preliminary_wall_seconds=ticket["wall_seconds"],
                                                   preliminary_gpu_hours=preliminary_charge,
                                                   authoritative_source="settled_ledger")
                                metadata = metadata(publication)
                            _check_metadata(stage, metadata, preliminary_charge, binding, events, self.stage_caps)
                        finally:
                            final_charge = measure()
                        if stage == "canary":
                            metadata = dict(metadata, **_canary_prices(final_charge, metadata, self.stage_caps))
                        event.update(status="completed", metadata=metadata)
                        ticket["metadata"] = metadata
                finally:
                    self._check_paths()
                    training.write_json(self.path, self._snapshot(ledger_id, binding, [*events, event]))
