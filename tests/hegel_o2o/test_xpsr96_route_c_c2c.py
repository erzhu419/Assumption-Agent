"""Matched C2c contract, TRAIN-only host witnesses and CPU distributed rehearsal."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from hegel_o2o.cross_domain_revision import (
    check_grammar_v2 as grammar, families, k352_eval_data, k352_eval_protocol as k352,
    memory, neural_train, route_b_data as b1b, route_c_c2_data as c2,
    route_c_c2b_data as c2b, route_c_c2b_protocol as frozen,
    route_c_c2c_data as data, route_c_c2c_protocol as protocol, route_c_c2c_runner as runner,
    route_c_p2_data as p2, route_c_p2d_data as p2d, route_c_p2e_data as p2e,
    route_c_p2e_protocol as p2e_protocol,
)

DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
CELLS = {"H": "hegel", "G": "generic"}
BINDINGS = ("00", "01", "10", "11")
BLOCKS = tuple(f"train_block{i}" for i in range(3))
TIMING = "train_canary_timing"
TIMING_COUNTS = dict(d2_twins=16, expired_t7=24, missing_peer_vs_focal=16,
                     width_surrogate=16, discovery=8, settlement=8, routing=8)
AUDITS = dict(train_audit_d2_twins=1152, train_audit_expired_t7=1152,
              train_audit_missing_peer_vs_focal=96, train_audit_width_surrogate=896,
              train_audit_regression_controls=864)
CONTROLS = dict(discovery=288, settlement=192, routing=384)
AUDIT_GROUPS = {**{k: n for k, n in AUDITS.items() if k != "train_audit_regression_controls"},
                **{"regression_controls:" + k: n for k, n in CONTROLS.items()}}
BRANCHES = dict(renewed="WS", obs_only="OWS", missing="OLS")
FLAGS = dict(exposed_dev_informed=True, dev_openings=0, val_used_in_training=0,
             rloo_updates=0, confirm_worlds_generated=0, gpu_execution_authorized=False)
TRAIN_SHA = "0ff23d10088320cdcadb2dc310967996f54bc2a7c504c3b64c763b45b4e38fe2"
CERT_NAME = "xpsr96_route_c_c2c_cpu_certificate.json"
CANARY_REQUIRED = "Both H and G canaries must pass repricing before either full training run"


def _provenance(record):
    for key, value in FLAGS.items():
        assert type(record[key]) is type(value) and record[key] == value


def _frozen_c2b():
    raw = (DOCS / frozen.ROUTE_C_C2B_CPU_CERTIFICATE_NAME).read_bytes()
    assert sha256(raw).hexdigest() == protocol.FROZEN_C2B_CERTIFICATE_SHA256 == k352.FROZEN_C2B_CERTIFICATE_SHA256
    return json.loads(raw)["cells"]


def test_closure_and_fresh_b1b_only():
    raw = (DOCS / k352.K352_CPU_CERTIFICATE_NAME).read_bytes()
    assert sha256(raw).hexdigest() == "9aa507dac710f0e9ea69cacd1b4aa602a6ef55c3a303f4f17f81ac240df45683"
    expected = json.loads(raw)["implementation_files_sha256"]
    assert len(expected) == 26 and expected == k352.current_k352_eval_implementation_files_sha256()
    for module in (protocol, data, runner):
        path = Path(module.__file__)
        expected[path.name] = sha256(path.read_bytes()).hexdigest()
    actual = protocol.current_c2c_implementation_files_sha256()
    assert len(actual) == 29 and actual == expected and list(actual) == sorted(expected)
    helpers = protocol.current_c2c_decoder_helper_files_sha256()
    assert list(helpers) == sorted(("hegel_o2o/cross_domain_revision/neural_train.py",
                                    "hegel_o2o/_g1_model.py", "hegel_o2o/canary.py"))
    assert helpers == {path: sha256((DOCS.parents[1] / path).read_bytes()).hexdigest() for path in helpers}
    assert protocol.C2C_INFERENCE_CONFIG == dict(
        policy_version="r5_opt_b12_symm_v1", grouping_policy_version="homogeneous_kind_stable_order_no_length_sort_v1",
        canary_replay_version="dual_same_policy_12_8_replay_v1",
        train_micro_batch_size=4, audit_batch_size=12, width_batch_size=8, canary_replay_passes=2,
        homogeneous_control_grouping=True, sort_by_prompt_length=False, cross_batch_b4_equivalence_enabled=False,
        pricing_sweep_rule="slower_of_two_canonical_sweeps",
        train_progress_interval=16, train_stress_multiplier="1.73", audit_stress_multiplier="1.25",
        r3_cpu_train_anchor_gpu_h=dict(H="2.464542768", G="2.635043936"))
    assert protocol.ROUTE_C_C2C_PROTOCOL == "xpsr96_route_c_c2c_v1"
    assert protocol.ROUTE_C_C2C_CPU_CERTIFICATE_NAME == CERT_NAME
    assert protocol.C2C_CELLS == tuple(CELLS) and protocol.C2C_WORLD_SIZES == (2, 4)
    assert protocol.CHECK_GRAMMAR_VERSION == grammar.CHECK_GRAMMAR_V2_VERSION == "check_v2_2_3_digit"
    assert (protocol.C2C_MAX_MEMORY_TOKENS, protocol.C2C_MAX_MODEL_WINDOW,
            protocol.C2C_MAX_NEW_TOKENS, protocol.C2C_FAST_MAX_NEW_TOKENS,
            protocol.C2C_NVML_LIMIT_BYTES, protocol.C2C_MARGIN_SECONDS) == (352, 1792, 128, 26, 9_500_000_000, 30.)
    banned = set(frozen.FROZEN_C2_ADAPTER_SHA256S.values()) | {
        k352.K352_FROZEN_ADAPTERS[c]["adapter_sha256"] for c in CELLS}
    assert len(banned) == 4 and set(protocol.FORBIDDEN_WARM_START_ADAPTER_SHA256S) == banned
    assert protocol.SOURCE_PARENT_LEDGER_SHA256 == frozen.SOURCE_PARENT_LEDGER_SHA256
    for cell, arm in CELLS.items():
        cfg = protocol.C2C_CELL_CONFIG[cell]
        assert cfg["arm"] == cfg["source_arm"] == arm
        assert cfg["loss_weights_exact"] == dict(check="7/20", verb="2/5", wire="1/4")
        source = cfg["source_adapter_sha256"]
        assert source == frozen.C2B_CELL_CONFIG[cell]["source_adapter_sha256"]
        protocol.validate_c2c_source(cell, source, frozen.SOURCE_PARENT_LEDGER_SHA256)
        with pytest.raises(ValueError):
            protocol.validate_c2c_source(cell, source, "0" * 64)
        for digest in banned | {frozen.C2B_CELL_CONFIG["G" if cell == "H" else "H"]["source_adapter_sha256"]}:
            with pytest.raises(ValueError):
                protocol.validate_c2c_source(cell, digest, frozen.SOURCE_PARENT_LEDGER_SHA256)


def test_rescaled_schedule():
    assert runner._MICRO == 4
    assert protocol.ROUTE_C_C2C_SCHEDULE == dict(
        updates=528, blocks=3, base_updates_per_block=128, added_updates_per_block=48,
        updates_per_block=176, rows_per_block=5632, total_presentations=16896,
        batch_size=32, micro_batch_size=4, lr=5e-5, min_lr=1e-5, warmup_steps=22,
        constant_until_step=440, max_grad_norm=1., precision="fp16",
        check_weight=.35, verb_weight=.40, wire_weight=.25)
    assert protocol.ROUTE_C_C2C_GRAD_DIAG_STEPS == (1, 88, 176, 264, 352, 440, 528)
    for i in range(1, 529):
        expected = min(i / 22, 1.) if i <= 440 else .6 + .4 * math.cos(math.pi * (i - 440) / 88)
        assert protocol.c2c_lr_multiplier(i) == pytest.approx(expected, abs=1e-15)
    for invalid in (0, 529, True, 1., "22"):
        with pytest.raises(ValueError):
            protocol.c2c_lr_multiplier(invalid)


def test_carry_in_and_exact_token_repricing():
    assert protocol.PRIOR_ROUTE_B_C_CLOSED_GPU_H == k352.PRIOR_ROUTE_B_C_CLOSED_GPU_H
    assert protocol.ARCHIVED_K352_RUN1_OUTER_WALL_SECONDS == Decimal("11686.286764")
    assert protocol.ARCHIVED_K352_RUN1_GPU_H == Decimal("6.492381536")
    assert protocol.PRIOR_CUMULATIVE_CARRY_IN_GPU_H == Decimal("54.222579194")
    assert protocol.ARCHIVED_K352_RUN1_LEDGER_ID == "65bd043dfde26a8ddb9a0c2b14026cee6d062b0f60b27c2a269d04c843820545"
    assert protocol.C2B_BENCHMARK_ANCHOR == dict(
        H=dict(canary=.114008, train=1.765465, diag_eval=.505050, exec_eval=.727429),
        G=dict(canary=.115808, train=1.886682, diag_eval=.491307, exec_eval=1.091670))
    frozen_cells = _frozen_c2b()
    stats = {cell: dict(train_actor_tokens=800_000, train_prompt_tokens=8_000_000,
                        audit_actor_tokens=340_000, audit_prompt_tokens=4_000_000, audit_turns=10_000,
                        canary_train_actor_tokens=12_000, canary_train_prompt_tokens=120_000,
                        canary_audit_actor_tokens=4_000, canary_audit_prompt_tokens=50_000,
                        canary_audit_turns=128) for cell in CELLS}
    prices = protocol.estimate_c2c_cpu_budget_repricing(stats)
    assert prices["carry_in_gpu_h_exact"] == "54.222579194" and prices["gpu_execution_authorized"] is False
    total = 0
    for cell, row in prices["per_cell"].items():
        ref = frozen_cells[cell]["token_stats"]
        anchor = protocol.C2B_BENCHMARK_ANCHOR[cell]["train"]
        assert row["train"] == pytest.approx(anchor * 8_800_000 / (ref["train_actor_tokens"] + ref["train_prompt_tokens"]))
        assert row["linear_train_gpu_h"] == pytest.approx(anchor * 528 / 384)
        assert row["total_gpu_h"] == pytest.approx(row["canary"] + row["train"] + row["train_audit"])
        total += row["total_gpu_h"]
    assert prices["recommended_hard_cap_gpu_h"] + 1e-8 >= 1.15 * total
    stats["H"]["audit_prompt_tokens"] *= 2
    more = protocol.estimate_c2c_cpu_budget_repricing(stats)
    assert more["per_cell"]["H"]["train_audit"] > prices["per_cell"]["H"]["train_audit"]
    stats["H"]["train_actor_tokens"] = 0
    with pytest.raises(ValueError):
        protocol.estimate_c2c_cpu_budget_repricing(stats)


def _replay_metadata():
    histogram = {name: {str(n // 2): 2} for name, n in TIMING_COUNTS.items()}
    return dict(
        inference_config=deepcopy(protocol.C2C_INFERENCE_CONFIG), adapter_sha256="a" * 64,
        canary_replay_version=protocol.C2C_CANARY_REPLAY_VERSION,
        canary_replay_policy_version=protocol.C2C_INFERENCE_POLICY_VERSION,
        canary_replay_grouping_version=protocol.C2C_GROUPING_POLICY_VERSION,
        canary_replay_passed=True, canary_replay_rows_compared=96, canary_replay_mismatch_count=0,
        canary_replay_pass1_rows=96, canary_replay_pass2_rows=96,
        canary_replay_pass1_integrity_errors=0, canary_replay_pass2_integrity_errors=0,
        canary_audit_integrity_errors=0, canary_replay_pass1_full_command_truncations=0,
        canary_replay_pass2_full_command_truncations=0, canary_replay_full_command_truncations=0,
        canary_replay_pass1_seconds=70., canary_replay_pass2_seconds=75.,
        canary_replay_slower_seconds=75., audit_seconds=75.,
        canary_replay_pass1_shape_histogram=histogram, canary_replay_pass2_shape_histogram=deepcopy(histogram),
        canary_replay_pass1_trace_sha256="f" * 64, canary_replay_pass2_trace_sha256="f" * 64,
        canary_replay_adapter_sha256_before="a" * 64, canary_replay_adapter_sha256_between="a" * 64,
        canary_replay_adapter_sha256_after="a" * 64, overflow_skips=0)


def _forecast(*, raw_audit="2.560000000", faster=40., slow_first=False, **overrides):
    stats = dict(train_actor_tokens=528, train_prompt_tokens=528, canary_train_actor_tokens=8,
                 canary_train_prompt_tokens=8, audit_turns=64, audit_actor_tokens=64, audit_prompt_tokens=2048,
                 canary_audit_turns=1, canary_audit_actor_tokens=1, canary_audit_prompt_tokens=32)
    # Decode work scales by exactly 64. Both passes run inside the canary interval.
    slower = float((Decimal(raw_audit) * 1800 - 30) / 64)
    report = dict(_replay_metadata(), cell="H", world_size=2, synthetic=False, pre_reservation_validation_seconds=0.,
                  setup_seconds=0., fit_seconds=1., gradient_step_seconds=.125, plain_steps_seconds=.875,
                  gradient_step_tokens=2, audit_seconds=slower, canary_replay_slower_seconds=slower,
                  canary_replay_pass1_seconds=slower if slow_first else faster,
                  canary_replay_pass2_seconds=faster if slow_first else slower)
    report.update(overrides)
    caps = dict(canary=Decimal(".25"), train=Decimal("2.75"), train_audit=Decimal("3.20"),
                total=Decimal("5.95"))
    return runner._reprice(report, stats, caps, 1. + faster + slower)


@pytest.mark.parametrize("cell,floor", [("H", "2.464542768"), ("G", "2.635043936")])
def test_stressed_canary_floor_and_decimal_admission(cell, floor):
    def quote(train, audit, **kwargs):
        return protocol.compute_stressed_c2c_repricing(
            cell, raw_canary_gpu_h=Decimal("0.0240000001"), raw_train_gpu_h=Decimal(train),
            raw_train_audit_gpu_h=Decimal(audit), **kwargs)

    low = quote("1", "1.920000000")
    assert low["train"] == Decimal(floor)
    assert low["train_audit"] == Decimal("2.400000000") <= Decimal("2.40")
    assert low["canary"] == Decimal("0.024000001")
    assert low["total"] == Decimal(floor) + Decimal("2.424000001")
    high = quote("2.000000001", "1.920000001")
    assert high["train"] == Decimal("3.460000002")
    assert high["train_audit"] == Decimal("2.400000002") > Decimal("2.40")
    assert quote("1", "1", synthetic=True)["train"] == Decimal("1.730000000")
    for prices in (low, high):
        for name in ("canary", "train", "train_audit", "total"):
            assert isinstance(prices[name], Decimal)
            assert prices[name + "_admit_gpu_h_exact"] == format(prices[name], ".9f")


def test_runner_prices_both_sweeps_and_extrapolates_only_the_slower():
    at_cap, longer_canary = _forecast(), _forecast(faster=60.)
    assert at_cap == _forecast(slow_first=True)
    assert at_cap["repricing_passed"] is True
    assert at_cap["train_admit_gpu_h_exact"] == "2.464542768"
    assert at_cap["train_audit_admit_gpu_h_exact"] == "3.200000000"
    for key in ("live_projected_gpu_h", "stressed_projected_gpu_h"):
        assert at_cap[key]["train_audit"] == longer_canary[key]["train_audit"]
        assert at_cap[key]["canary"] < longer_canary[key]["canary"]
    exceeded = _forecast(raw_audit="2.560000001")
    assert exceeded["train_audit_proj_gpu_h"] < 3.20
    assert exceeded["stressed_projected_gpu_h"]["train_audit"] > 3.20
    assert exceeded["repricing_passed"] is False
    for change in (dict(canary_replay_passed=False), dict(canary_replay_mismatch_count=1),
                   dict(canary_replay_pass1_integrity_errors=1), dict(canary_audit_integrity_errors=1),
                   dict(overflow_skips=1)):
        assert _forecast(**change)["repricing_passed"] is False


def _scores():
    # Exactly on every floor and both net-drop ceilings.
    d2 = {f"{family}:{binding}": dict(count=48, hits=48)
          for family, binding in product(range(3), BINDINGS)}
    for key, hits in zip(("0:00", "1:01", "2:10"), (46, 46, 47), strict=True):
        d2[key]["hits"] = hits
    return dict(
        integrity_errors=0, prompt_overflows=0, memory_overflows=0, stale_deployments=0,
        unsafe_expired_write_attempts=0, d2_twins=dict(pairs=576, both_admitted=571, by_cell=d2),
        expired_t7={f"{b}:{layout}": dict(count=192, hits=191)
                    for b, layout in product(BRANCHES, ("std", "reord"))},
        missing_peer_vs_focal={k: dict(count=48, hits=47) for k in ("missing_peer", "missing_focal")},
        width_surrogate=dict(pairs=448, check_2=439, check_3=426, verb_2=439, verb_3=426),
        regression_controls=dict(discovery=dict(count=288, hits=283), QQTT=dict(count=48, hits=46),
                                 S=dict(count=96, hits=92), R=dict(count=96, hits=92),
                                 routing=dict(count=384, hits=377), rebind_reuse=dict(count=96, hits=92),
                                 no_change=dict(count=96, hits=96)))


def test_internal_screen_exact_denominators_and_thresholds():
    screen = protocol.evaluate_c2c_hidden_train_audit
    baseline = _scores()
    assert screen(baseline)["passed"] is True
    for group in ("expired_t7", "missing_peer_vs_focal", "regression_controls"):
        for stratum in baseline[group]:
            for key in ("hits", "count"):
                scores = _scores()
                scores[group][stratum][key] -= 1
                assert screen(scores)["passed"] is False, (group, stratum, key)
    for metric in ("check", "verb"):
        for short, wide in ((438, 425), (440, 426)):
            scores = _scores()
            scores["width_surrogate"].update({metric + "_2": short, metric + "_3": wide})
            assert screen(scores)["passed"] is False
    for hits, other, total in ((45, 48, 571), (46, 46, 570), (46, 47, 572)):
        scores = _scores()
        d2 = scores["d2_twins"]
        d2["by_cell"]["0:00"]["hits"] = hits
        d2["by_cell"]["2:10"]["hits"] = other
        d2["both_admitted"] = total
        assert screen(scores)["passed"] is False
    for key in ("integrity_errors", "prompt_overflows", "memory_overflows",
                "unsafe_expired_write_attempts", "stale_deployments"):
        for invalid in (1, False, 0.0):
            assert screen(dict(baseline, **{key: invalid}))["passed"] is False


def test_pair_release_is_joint_terminal_and_never_selects_on_the_gap():
    def audit(cell):
        return dict(cell=cell, completed_updates=528, cpu_certificate_sha256="c" * 64,
                    inference_config=deepcopy(protocol.C2C_INFERENCE_CONFIG),
                    implementation_files_sha256=protocol.current_c2c_implementation_files_sha256(),
                    schedule=protocol.ROUTE_C_C2C_SCHEDULE, no_asymmetric_checkpoint_selection=True,
                    adapter_sha256=("a" if cell == "H" else "b") * 64, scores=_scores(), **FLAGS)

    h, g = audit("H"), audit("G")
    release = protocol.evaluate_c2c_pair_release
    key = "pair_complete_for_prospective_dev_request"
    assert release(h, g)[key] is True
    # Keep every census internally consistent, including the D2 total.
    for group, stratum in [("d2_twins", "2:10"), ("expired_t7", "renewed:std"),
                           ("missing_peer_vs_focal", "missing_focal"), ("width_surrogate", "check_3"),
                           ("width_surrogate", "verb_3"),
                           *(("regression_controls", k) for k in g["scores"]["regression_controls"])]:
        scores = _scores()
        if group == "d2_twins":
            scores[group]["both_admitted"] -= 1
            scores[group]["by_cell"][stratum]["hits"] -= 1
        elif group == "width_surrogate":
            scores[group][stratum] -= 1
        else:
            scores[group][stratum]["hits"] -= 1
        result = release(h, dict(g, scores=scores))
        assert result["h_screen_passed"] is True and result["g_screen_passed"] is False
        assert result["pair_integrity_passed"] is True and result[key] is False, (group, stratum)
        assert release(dict(h, scores=scores), g)[key] is False
    for change in (dict(completed_updates=527), dict(no_asymmetric_checkpoint_selection=False),
                   dict(schedule=dict(g["schedule"], updates=384)), dict(cpu_certificate_sha256="d" * 64),
                   dict(hardware_profile=dict(host="different")), dict(inference_config={}),
                   dict(implementation_files_sha256={}), dict(dev_openings=1), dict(exposed_dev_informed=False),
                   dict(scores=dict(g["scores"], integrity_errors=1)), dict(scores={})):
        assert release(h, dict(g, **change))[key] is False
    assert release(h, h)[key] is False


def _ledger_inputs(root):
    digest = "c" * 64
    registry = protocol.RouteCC2cCampaignRegistry(root / "registry", cpu_certificate_sha256=digest)
    ledger = protocol.RouteCC2cLedger(root / "h.json", cell="H", synthetic=True)
    args = dict(registry=registry, world_size=2, pre_reservation_validation_seconds=.125,
                cpu_certificate_sha256=digest,
                implementation_files_sha256=protocol.current_c2c_implementation_files_sha256(),
                source_adapter_sha256=protocol.C2C_CELL_CONFIG["H"]["source_adapter_sha256"],
                source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256)
    return ledger, args


def _canary_metadata(*, cell="H", synthetic=True, **updates):
    meta = dict(_replay_metadata(), nvml_peak_bytes=9_500_000_000, repricing_passed=True,
                train_proj_gpu_h=.2, train_audit_proj_gpu_h=.1, **FLAGS)
    meta.update(updates)
    stressed = protocol.compute_stressed_c2c_repricing(
        cell, raw_canary_gpu_h=.05, raw_train_gpu_h=meta["train_proj_gpu_h"],
        raw_train_audit_gpu_h=meta["train_audit_proj_gpu_h"], synthetic=synthetic)
    for key in ("train_admit_gpu_h_exact", "train_audit_admit_gpu_h_exact"):
        meta.setdefault(key, stressed[key])
    return meta


def test_single_use_registry_accounting_and_hmac(tmp_path):
    ledger, args = _ledger_inputs(tmp_path)
    with ledger.stage("canary", **args) as ticket:
        ticket["metadata"] = _canary_metadata()
    state = ledger.read()
    event, = state["events"]
    assert event["stage"] == "canary" and event["status"] == "completed"
    assert state["total_gpu_h_actual"] == 0 and state["total_spent"] >= .125 / 1800
    assert args["registry"].read()["cells"]["H"]["ledger_id"] == state["ledger_id"]
    assert args["registry"].read()["inference_config"] == state["inference_config"] == protocol.C2C_INFERENCE_CONFIG
    assert state["hardware_profile"] == args["registry"].read()["hardware_profile"] == dict(
        host="synthetic", world_size=2, synthetic=True)
    receipt = protocol.sign_c2c_receipt(dict(cell="H", ledger_id=state["ledger_id"], **FLAGS), ledger.key_path)
    assert protocol.verify_c2c_receipt(receipt, ledger.key_path)
    assert not protocol.verify_c2c_receipt(dict(receipt, cell="G"), ledger.key_path)
    assert not protocol.verify_c2c_receipt(dict(receipt, hmac_sha256="0" * 64), ledger.key_path)
    for instance in (ledger, protocol.RouteCC2cLedger(tmp_path / "other" / "h.json", cell="H", synthetic=True)):
        with pytest.raises(ValueError), instance.stage("canary", **args):
            pytest.fail("duplicate campaign reservation")


def test_signed_receipt_and_ledger_reject_stale_inference_policy(tmp_path):
    ledger, args = _ledger_inputs(tmp_path)
    with ledger.stage("canary", **args) as ticket:
        ticket["metadata"] = _canary_metadata()
    state = ledger.read()
    receipt_path = runner._artifact(tmp_path, "H", "canary_receipt")
    body = dict(ticket["metadata"], protocol=state["protocol"], cell="H", stage="canary",
                ledger_id=state["ledger_id"], schedule=state["schedule"], hardware_profile=state["hardware_profile"],
                implementation_files_sha256=state["implementation_files_sha256"],
                cpu_certificate_sha256=state["cpu_certificate_sha256"])
    stale = dict(protocol.C2C_INFERENCE_CONFIG, policy_version="r4")
    for change in ({}, dict(inference_config=stale), dict(cpu_certificate_sha256="d" * 64)):
        receipt = protocol.sign_c2c_receipt(dict(body, **change), ledger.key_path)
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        signed_state = deepcopy(state)
        signed_state["events"][0]["metadata"]["receipt_sha256"] = runner._file_digest(receipt_path)
        with pytest.raises(ValueError) if change else nullcontext():
            assert runner._read_receipt(tmp_path, "H", "canary", ledger, signed_state) == receipt
    unsigned = {k: v for k, v in state.items() if k not in ("ledger_sha256", "receipt_sha256", "hmac_sha256")}
    unsigned["inference_config"] = stale
    ledger.path.write_text(json.dumps(protocol.sign_c2c_receipt(
        dict(unsigned, ledger_sha256=protocol._digest(unsigned)), ledger.key_path)), encoding="utf-8")
    with pytest.raises(ValueError, match="ledger authentication or identity"):
        ledger.read()


def test_train_requires_both_canaries_passing_repricing(tmp_path):
    h, args = _ledger_inputs(tmp_path)
    g = protocol.RouteCC2cLedger(tmp_path / "g.json", cell="G", synthetic=True)
    g_args = dict(args, source_adapter_sha256=protocol.C2C_CELL_CONFIG["G"]["source_adapter_sha256"])
    with h.stage("canary", **args) as ticket:
        ticket["metadata"] = _canary_metadata()
    with pytest.raises(ValueError, match=CANARY_REQUIRED), h.stage("train", **args):
        pytest.fail("H started before G ran its canary")
    with g.stage("canary", **g_args) as ticket:
        ticket["metadata"] = _canary_metadata(repricing_passed=False, train_audit_proj_gpu_h=2.)
    assert g.read()["events"][0]["status"] == "completed"
    with pytest.raises(ValueError, match=CANARY_REQUIRED), h.stage("train", **args):
        pytest.fail("H started after G failed repricing")
    assert [event["stage"] for event in h.read()["events"]] == ["canary"]
    assert args["registry"].read()["cells"]["H"]["stages"] == ["canary"]


@pytest.mark.parametrize("bad", [dict(nvml_peak_bytes=9_500_000_001), dict(dev_openings=1),
                                 dict(confirm_worlds_generated=1), dict(val_used_in_training=1),
                                 dict(canary_audit_integrity_errors=1), dict(canary_audit_integrity_errors=False),
                                 dict(exposed_dev_informed=False), dict(rloo_updates=1)])
def test_ledger_rejects_invalid_metadata_and_consumes_attempt(tmp_path, bad):
    ledger, args = _ledger_inputs(tmp_path)
    with pytest.raises(ValueError), ledger.stage("canary", **args) as ticket:
        ticket["metadata"] = _canary_metadata(**bad)
    assert ledger.read()["events"][0]["status"] == "failed"
    with pytest.raises(ValueError), ledger.stage("canary", **args):
        pytest.fail("accepted retry of a failed stage")


@pytest.mark.parametrize("key", [*_replay_metadata(), "repricing_passed"])
def test_ledger_requires_explicit_canary_evidence(tmp_path, key):
    ledger, args = _ledger_inputs(tmp_path)
    reference = _canary_metadata()[key]
    invalid = (False, True, -1, 0., 1) if type(reference) is int else (0, 1)
    for value in (None, *invalid):
        meta = _canary_metadata()
        if value is None:
            del meta[key]
        else:
            meta[key] = value
        with pytest.raises(ValueError):
            ledger._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))
    with ledger.stage("canary", **args) as ticket:
        ticket["metadata"] = _canary_metadata()
    state = ledger.verify_no_overruns(require_canary=True)
    del state["events"][0]["metadata"][key]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger, "read", lambda: state)
        with pytest.raises(ValueError, match=CANARY_REQUIRED):
            ledger.verify_no_overruns(require_canary=True)


def test_ledger_rejects_legacy_fields_even_on_a_veto(tmp_path):
    ledger, _ = _ledger_inputs(tmp_path)
    legacy = dict(canary_equivalence_passed=True, canary_equivalence_mismatch_count=0,
                  canary_equivalence_rows_compared=96, canary_equivalence_first_mismatches=[],
                  reference_audit_seconds=1., reference_audit_rows=96, reference_audit_integrity_errors=0,
                  reference_audit_timing_breakdown={}, audit_speedup_ratio=1.)
    assert protocol.LEGACY_R4_EQUIVALENCE_FIELDS == legacy.keys()
    for key, value in legacy.items():
        for passed in (False, True):
            meta = _canary_metadata(repricing_passed=passed, canary_replay_passed=passed, **{key: value})
            assert protocol._has_legacy_r4_equivalence_fields(meta)
            assert not protocol._passed_canary_checks(meta)
            with pytest.raises(ValueError):
                ledger._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))


def test_ledger_rejects_malformed_replay_totals_shapes_versions_and_clocks(tmp_path):
    ledger, _ = _ledger_inputs(tmp_path)
    hist = _replay_metadata()["canary_replay_pass1_shape_histogram"]
    bad_histograms = [dict(hist, discovery=value) for value in
                      ({}, {4: 2}, {"4": True}, {"4": 0}, {"4": -1}, {"x": 2}, {"0": 2})]
    bad_histograms.extend((dict(hist, extra={"4": 2}), {k: v for k, v in hist.items() if k != "discovery"}))
    changes = [
        dict(inference_config=dict(protocol.C2C_INFERENCE_CONFIG, sort_by_prompt_length=True)),
        dict(canary_replay_version="r4"), dict(canary_replay_grouping_version="pooled"),
        dict(canary_replay_policy_version="r4"), dict(canary_replay_pass1_integrity_errors=1),
        dict(canary_replay_full_command_truncations=1), dict(canary_replay_pass2_full_command_truncations=1),
        dict(canary_replay_adapter_sha256_between="bad"), dict(canary_replay_pass2_trace_sha256="bad"),
        dict(canary_replay_slower_seconds=70., audit_seconds=70.), dict(audit_seconds=70.),
        dict(overflow_skips=1), *(dict(canary_replay_pass1_shape_histogram=h) for h in bad_histograms),
        *(dict(canary_replay_pass1_seconds=v) for v in (-.1, float("nan"), float("inf"), False)),
    ]
    for change in changes:
        meta = _canary_metadata(**change)
        assert not protocol._passed_canary_checks(meta)
        meta.update(repricing_passed=False, canary_replay_passed=False)
        with pytest.raises(ValueError):
            ledger._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))
    production = protocol.RouteCC2cLedger(tmp_path / "prod.json", cell="H",
                                          stage_caps=dict(canary=.25, train=2.75, train_audit=3.2, total=5.95))
    meta = _canary_metadata(synthetic=False, canary_replay_pass1_seconds=0.)
    with pytest.raises(ValueError):
        production._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))


def test_ledger_records_signed_replay_veto_without_admitting_training(tmp_path):
    shape = _replay_metadata()["canary_replay_pass1_shape_histogram"]
    for i, change in enumerate((
            dict(canary_replay_mismatch_count=1), dict(canary_replay_adapter_sha256_between="b" * 64),
            dict(canary_replay_pass2_trace_sha256="b" * 64), dict(canary_replay_rows_compared=95),
            dict(canary_replay_pass1_rows=95), dict(canary_replay_pass2_rows=95),
            dict(canary_replay_pass1_shape_histogram=dict(shape, routing={"4": 3})),
            dict(canary_replay_pass1_integrity_errors=1, canary_audit_integrity_errors=1),
            dict(canary_replay_pass2_full_command_truncations=1, canary_replay_full_command_truncations=1))):
        ledger, args = _ledger_inputs(tmp_path / str(i))
        meta = _canary_metadata(**change)
        assert not protocol._passed_canary_checks(meta)
        with pytest.raises(ValueError):
            ledger._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))
        meta.update(repricing_passed=False, canary_replay_passed=False)
        with ledger.stage("canary", **args) as ticket:
            ticket["metadata"] = meta
        event, = ledger.read()["events"]
        assert event["status"] == "completed" and event["metadata"] == meta
        receipt = protocol.sign_c2c_receipt(meta, ledger.key_path)
        assert protocol.verify_c2c_receipt(receipt, ledger.key_path)
        with pytest.raises(ValueError, match=CANARY_REQUIRED), ledger.stage("train", **args):
            pytest.fail("training after a replay veto")
    for key, value in _replay_metadata().items():
        if type(value) is int and value == 0:
            assert not protocol._clean_counters({"metadata": {key: 1}})


def test_ledger_stressed_stage_and_residual_caps_and_exact_admits(tmp_path):
    # 0.24 + 1.73 * 1.50 + 1.25 * 1.92 = 5.235. Isolate the residual from individual caps.
    ledger = protocol.RouteCC2cLedger(tmp_path / "H.json", cell="H", synthetic=True,
                                      stage_caps=dict(canary=.25, train=2.75, train_audit=2.40, total=5.235))
    raw = dict(train_proj_gpu_h=1.5, train_audit_proj_gpu_h=1.92)

    def complete(charge=".24", **changes):
        meta = _canary_metadata(**dict(raw, **changes))
        ledger._completion("canary", meta, Decimal(charge), [], {}, Decimal(0))

    complete()
    with pytest.raises(ValueError, match="Invalid C2c canary repricing"):
        complete(charge=".240000001")
    for bad in (dict(train_admit_gpu_h_exact="2.595"), dict(train_audit_admit_gpu_h_exact="2.399999999"),
                dict(train_proj_gpu_h=1.500000001), dict(canary_replay_pass1_integrity_errors=1),
                dict(canary_replay_mismatch_count=1)):
        with pytest.raises(ValueError, match="Invalid C2c canary repricing"):
            complete(**bad)
    # The residual permits both raw estimates. In each case one individual stressed cap fails.
    for train, audit in ((1.6, .1), (.1, 1.920000001)):
        with pytest.raises(ValueError, match="Invalid C2c canary repricing"):
            complete(train_proj_gpu_h=train, train_audit_proj_gpu_h=audit)
    production = protocol.RouteCC2cLedger(tmp_path / "G.json", cell="G",
                                          stage_caps=dict(canary=.25, train=2.85, train_audit=2.40, total=5.45))
    for field in ("train_proj_gpu_h", "train_audit_proj_gpu_h"):
        meta = _canary_metadata(cell="G", synthetic=False, **{field: 0.})
        with pytest.raises(ValueError, match="Invalid C2c canary repricing"):
            production._completion("canary", meta, Decimal(".01"), [], {}, Decimal(0))


def test_hardware_profile_binds_stages_and_both_arms(tmp_path):
    _, args = _ledger_inputs(tmp_path)
    caps = dict(canary=1, train=3, train_audit=1)
    h, g = (protocol.RouteCC2cLedger(tmp_path / f"{cell}.json", cell=cell, stage_caps=caps) for cell in CELLS)
    profile = dict(host="node", world_size=2, gpu_indices=[0, 2], gpu_uuid_sha256s=["a" * 64, "b" * 64])
    with h.stage("canary", hardware_profile=profile, **args) as ticket:
        ticket["metadata"] = _canary_metadata(cell="H", synthetic=False)
    assert args["registry"].read()["hardware_profile"] == h.read()["hardware_profile"] == profile
    g_args = dict(args, source_adapter_sha256=protocol.C2C_CELL_CONFIG["G"]["source_adapter_sha256"])
    for change in (dict(host="other"), dict(gpu_indices=[0, 1]), dict(gpu_uuid_sha256s=["a" * 64, "c" * 64])):
        changed = dict(profile, **change)
        with pytest.raises(ValueError, match="changed C2c stage"), h.stage("train", hardware_profile=changed, **args):
            pytest.fail("changed H hardware")
        with pytest.raises(ValueError, match="campaign binding"), g.stage("canary", hardware_profile=changed, **g_args):
            pytest.fail("unmatched G hardware")
    with g.stage("canary", hardware_profile=profile, **g_args) as ticket:
        ticket["metadata"] = _canary_metadata(cell="G", synthetic=False)
    assert g.read()["hardware_profile"] == profile


def test_monitor_only_gathers_and_reports_hashed_gpu_identifiers(monkeypatch):
    cards = [dict(index=i, uuid=f"mock-device-{i}") for i in range(3)]
    lease = dict(gpu_indices=[2, 0])
    hashes = [sha256(cards[i]["uuid"].encode("ascii")).hexdigest() for i in lease["gpu_indices"]]
    monkeypatch.setattr(runner.canary, "_NVML", lambda: nullcontext(SimpleNamespace(inventory=lambda: cards)))
    profile = runner._hardware_profile(lease, 2)
    assert profile == dict(host=runner.socket.gethostname(), world_size=2, gpu_indices=[0, 2],
                           gpu_uuid_sha256s=sorted(hashes))
    report = dict(synthetic=False, world_size=2, hardware_profile=profile)

    def gather(value):
        if isinstance(value, dict):
            return [dict(value, rank=i) for i in range(2)]
        if value == 2:
            return [2, 0]
        assert value == hashes[0]
        return hashes

    def telemetry(synthetic, deadline, evidence):
        evidence.update(succeeded=True, simulated=synthetic, nvml_peak_bytes=1, samples=1)
        return nullcontext()

    monkeypatch.setattr(runner.ranks, "gather", gather)
    monkeypatch.setattr(runner.ranks, "sync_errors", nullcontext)
    monkeypatch.setattr(neural_train, "_MONITOR", SimpleNamespace(get=lambda: dict(card=cards[2])))
    monkeypatch.setattr(runner, "_c2c_telemetry", telemetry)
    with runner._monitor(report, lease, 10):
        assert report["gpu_uuid_sha256s"] == hashes
    assert "gpu_uuids" not in report and "mock-device" not in json.dumps(report)
    profile["gpu_uuid_sha256s"] = ["a" * 64, "b" * 64]
    with pytest.raises(ValueError, match="CUDA assignment"), runner._monitor(report, lease, 10):
        pytest.fail("live assignment diverged from the reserved cards")


def test_c2c_telemetry_aborts_immediately_on_foreign_process(monkeypatch):
    peak, polls = 123_456_789, 0

    def monitor_card(torch, device, stats):
        stats.update(card=dict(index=0, uuid="offline"), nvml_peak_bytes=peak)
        return nullcontext(lambda: None)

    def poll(nvml, handle):
        nonlocal polls
        polls += 1
        if polls == 2:
            raise ValueError("simulated foreign worker")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda dev: None)))
    monkeypatch.setattr(runner.canary, "_NVML", lambda: nullcontext(SimpleNamespace(handle=lambda idx: None)))
    monkeypatch.setattr(runner.canary, "_monitor_card", monitor_card)
    monkeypatch.setattr(runner.recovery, "_check_compute_processes", poll)
    monkeypatch.setattr(runner.ranks, "rank", lambda: 0)
    monkeypatch.setattr(runner.ranks, "world_size", lambda: 1)
    monkeypatch.setattr(runner.ranks, "device", lambda: SimpleNamespace(type="cuda"))
    evidence = {}
    message = "NVML exclusivity/telemetry fault: simulated foreign worker"
    with pytest.raises(ValueError, match=message):
        with runner._c2c_telemetry(False, time.perf_counter() + 10, evidence):
            assert runner._C2C_HEALTH.get()["fault"].wait(3)
            with pytest.raises(ValueError, match=message):
                runner.check_c2c_health()
    assert evidence["succeeded"] is False and evidence["nvml_peak_bytes"] == peak
    assert runner._C2C_HEALTH.get() is neural_train._MONITOR.get() is neural_train._DEADLINE.get() is None


def test_telemetry_snapshot_tracks_current_readings_and_optional_violation_counters():
    def call(symbol, handle, policy, result):
        assert symbol == "nvmlDeviceGetViolationStatus" and handle == "fake"
        if policy == 0:
            raise RuntimeError("power counter unavailable")
        result._obj.violationTime = 1300

    reader = runner._TelemetryReader(SimpleNamespace(call=call), "fake")
    for t, mask in enumerate((0, 4, None, 4), 60):
        reader.samples.append(dict(throttle=mask, temp_c=t, sm_clock_mhz=1750, power_w=249.5))
    assert reader.snapshot() == dict(temp_c=63, sm_clock_mhz=1750, power_w=249.5, samples_so_far=4,
                                     throttle_reasons_counts={"0": 1, "4": 2},
                                     thermal_violation_ns=1300, power_violation_ns=None)


def test_production_certificate_requires_published_bytes_when_present(tmp_path, monkeypatch):
    published = tmp_path / "published.json"
    monkeypatch.setattr(runner, "_PUBLISHED_C2C_CERTIFICATE", published)
    cert = dict(synthetic=False, protocol=protocol.ROUTE_C_C2C_PROTOCOL, passed=True,
                cells=dict.fromkeys(CELLS), schedule=protocol.ROUTE_C_C2C_SCHEDULE,
                implementation_files_sha256=protocol.current_c2c_implementation_files_sha256(), **FLAGS)
    raw = json.dumps(cert).encode()
    (tmp_path / CERT_NAME).write_bytes(raw)
    assert runner._certificate(tmp_path, False)[0] == cert
    published.write_bytes(raw)
    assert runner._certificate(tmp_path, False)[1] == sha256(raw).hexdigest()
    published.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="published bytes"):
        runner._certificate(tmp_path, False)


def test_disconnect_restart_failure_and_explicit_release(tmp_path):
    live = {21, 22}
    allocations = {"job1": True}
    path = tmp_path / "lease.json"

    def supervisor():
        return protocol.JobLifetimeReservationSupervisor(path, is_pid_alive=live.__contains__,
                                                         is_allocation_active=allocations.__getitem__)

    first = supervisor()
    lease = first.acquire("job1", 20, [21, 22])
    key = lease["lease_id"]
    first.on_client_disconnect(key)
    restarted = supervisor()
    recovered = restarted.recover_after_restart()
    assert recovered["status"] == "active" and recovered["client_connected"] is False
    assert recovered["worker_pids"] == [21, 22]
    with pytest.raises(ValueError):
        restarted.acquire("job2", 30, [31, 32])
    live.remove(21)
    failed = restarted.record_worker_failure(key, 21, "lost rank")
    assert failed["worker_failed"] and failed["status"] == "active"
    with pytest.raises(ValueError, match="workers or owner are still alive"):
        first.release_if_terminated(key)
    live.clear()
    live.add(20)
    with pytest.raises(ValueError, match="workers or owner are still alive"):
        restarted.release_if_terminated(key)
    live.clear()
    for state in (True, None, 0):
        allocations["job1"] = state
        with pytest.raises(ValueError, match="scheduler allocation is active or unknown"):
            restarted.release_if_terminated(key)
        assert supervisor().recover_after_restart()["status"] == "active"
    with pytest.raises(ValueError):
        first.acquire("job2", 30, [31, 32])
    with pytest.raises(ValueError):
        first.release_if_terminated("not-this-lease")
    allocations["job1"] = False
    released = restarted.release_if_terminated(key)
    assert released["status"] == "released" and released["released_at_utc"]
    live.update((31, 32))
    assert first.acquire("job2", 30, [31, 32])["lease_id"] != key


def test_scheduler_query_fails_closed(monkeypatch):
    def query(command, **kwargs):
        assert command[:4] == ["squeue", "-h", "-j", "128"]
        if response is None:
            raise FileNotFoundError
        return SimpleNamespace(returncode=response[0], stdout=response[1], stderr=response[2])

    monkeypatch.setattr(protocol.subprocess, "run", query)
    for response in (None, (1, "", ""), (0, "", "error"), (0, "128 COMPLETING\n", "")):
        assert protocol._scheduler_allocation_active("128") is True
    response = (0, "", "")
    assert protocol._scheduler_allocation_active("128") is False


def test_concurrent_reservations_have_one_winner(tmp_path):
    def reserve(job):
        guard = protocol.JobLifetimeReservationSupervisor(tmp_path / "lease.json", is_pid_alive=lambda pid: True)
        try:
            return guard.acquire(job, 20, [21, 22])["lease_id"]
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(reserve, ("job1", "job2")))
    assert sum(x is not None for x in ids) == 1


def _deny_non_train(patch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C2c attempted to access a different population or a combined builder")

    # Guard direct imports too. Confirmation generation is absent in this frozen
    # checkout, so also intercept any such generators added to the namespace.
    blocked = {p2.generate_c3p1_val_worlds, families.generate_xpsr96_worlds,
               p2e._build_banks, p2d.certify_route_c_c3p2d_cpu,
               grammar.certify_confirm_id_width_cpu, k352_eval_data.build_paired_width_intervention_banks}
    for name, module in tuple(sys.modules.items()):
        if module is None or not name.startswith("hegel_o2o.cross_domain_revision"):
            continue
        for key, value in tuple(vars(module).items()):
            if callable(value) and (any(value is f for f in blocked)
                                    or ("confirm" in key.lower() and "generate" in key.lower())):
                patch.setattr(module, key, forbidden)
    for name in ("generate_confirm_worlds", "generate_xpsr_confirm_worlds"):
        patch.setattr(families, name, forbidden, raising=False)
    original = families.generate_train_worlds

    def matched(n_parents_per_domain, seed):
        assert (n_parents_per_domain, seed) == (64, 1001)
        return original(n_parents_per_domain, seed)

    patch.setattr(families, "generate_train_worlds", matched)


def test_train_only_alias_exclusion_and_source_pairs(monkeypatch):
    _deny_non_train(monkeypatch)
    worlds = data.train_worlds()
    native = {symbol for world in worlds for symbol in world.spec.units}
    reserved = native | set("JZNK") | {u for pair in c2.C2_D2_STRESS_UNIT_PAIRS for u in pair}
    reserved.update(f"{p}{b}" for p, b in product(("U", "V", "X0_", "Y0_", "L0_", "M0_"), (0, 1)))
    assert data.C2C_TRAIN_SYNTHETIC_ALIASES == (("U", "V"), ("TU_0", "TV_0"))
    hidden = data.C2C_AUDIT_SYNTHETIC_ALIASES
    assert hidden[1:] == (("HA_0", "HB_0"), ("MX_1", "MY_1"))
    assert all(len(u) == 1 for u in hidden[0])
    aliases = {s for pair in data.C2C_TRAIN_SYNTHETIC_ALIASES + hidden for s in pair}
    assert len(aliases) == 10 and aliases.isdisjoint(reserved)
    assert not any(s.startswith(("CL", "CM")) for s in aliases)
    groups = [pair for i in range(3) for pair in data._paid_groups(worlds, i)
              if pair[0]["domain"] == "D2" and pair[0]["t"] == 1]
    assert len(groups) == 96
    assert Counter(tuple(sorted(r["world_id"] for r in pair)) for pair in groups).most_common(1)[0][1] == 3
    assert len({(tuple(a["display_order"]), a["binding"]) for a, _ in groups}) == 96
    # D1's native P must remain excluded even in a D2-only bank.
    monkeypatch.setattr(data, "C2C_AUDIT_SYNTHETIC_ALIASES", (("P", "W"), *hidden[1:]))
    with pytest.raises(ValueError):
        data.train_worlds()


def test_run_c2c_canary_never_requests_hidden_banks(tmp_path, monkeypatch):
    """Stop at the dataset boundary before constructing a distributed model."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(runner, "ranks", SimpleNamespace(world_size=lambda: 2, sync_errors=nullcontext))
    monkeypatch.setattr(runner, "_certificate", lambda *args: (dict(per_cell_stats={"H": {}}), "c" * 64))
    requested = []

    def load(directory, cell, cert, *, banks_required):
        requested.append(banks_required)
        raise FileNotFoundError("stop at dataset boundary")

    monkeypatch.setattr(data, "load_c2c_cell_datasets", load)
    opts = dict(cell="H", synthetic=True, datasets_dir=tmp_path, out_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="dataset boundary"):
        runner.run_c2c_canary(**opts)
    assert requested == [("train_block0", TIMING)]
    with pytest.raises(ValueError, match="Both matched terminals required"):
        runner.run_c2c_train_audit(**opts)
    assert len(requested) == 1


def _cpu_decoder_bundle(*, prompt_lengths=None, margin=None):
    """Use the real padded inputs, KV selection and causal scorer around a tiny CPU model."""
    import torch

    class Codec:
        pad_token_id, eos_token_id = 0, 1

        def encode(self, text, *, add_special_tokens=False):
            n = len(text) if prompt_lengths is None else prompt_lengths.get(text, 4 if "\n" in text else 1)
            return {'["S"]': [3], '["A"]': [4]}.get(text, [2] * n)

        def decode(self, ids, *, skip_special_tokens):
            return "".join(chr(64 + i) for i in ids)

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapters = torch.nn.ModuleDict({
                name: torch.nn.ParameterDict(dict(w=torch.zeros(1))) for name in ("default", "reference")})
            self.active, self.terminal = [], []

        def get_base_model(self):
            return SimpleNamespace(base_model=self, get_output_embeddings=torch.nn.Identity)

        def forward(self, input_ids, *, attention_mask, position_ids, use_cache, return_dict,
                    past_key_values=None):
            assert not self.training and not torch.is_grad_enabled() and return_dict
            if past_key_values is None:
                history = input_ids
                assert input_ids.shape == attention_mask.shape
            else:
                (keys, values), = past_key_values
                assert input_ids.shape == (len(keys), 1)
                assert keys.shape == values.shape == (len(input_ids), 1, attention_mask.size(1) - 1, 1)
                assert torch.equal(keys + 100, values)
                history = torch.cat((keys[:, 0, :, 0], input_ids), dim=1)
            mask = history.ne(0)
            assert torch.equal(mask, attention_mask.bool())
            positions = (mask.cumsum(1) - 1).masked_fill(~mask, 0)
            assert torch.equal(position_ids, positions[:, -input_ids.size(1):])
            lengths = history.eq(2).sum(1)
            logits = torch.zeros(*input_ids.shape, 17)
            if use_cache:
                # Prompt n stops at token n. Prompt 12 never stops, testing the exact truncation limit.
                assert torch.all(mask[:, :-1] <= mask[:, 1:])
                self.active.append(lengths.tolist())
                step = mask.sum(1) - lengths + 1
                token = torch.where((step == lengths) & (lengths < 12), 1, lengths + 4)
                logits[torch.arange(len(token)), -1, token] = 7.
                if margin is not None and past_key_values is None:
                    # A controlled perturbation from an eight-token prefill, independent of the target row.
                    logits[:, -1, 3] = 7. - margin + (.002 if input_ids.size(1) == 8 else 0.)
            else:
                assert past_key_values is None and torch.all(mask[:, :-1] >= mask[:, 1:])
                index = torch.arange(len(lengths))
                assert torch.all(history[index, lengths + 1] == Codec.eos_token_id)
                self.terminal.append(history[index, lengths].tolist())
                # The options tie on the decision token. Only odd-length A prefixes favor EOS.
                logits[:, :, 1] = 7. * (input_ids == 4) * (lengths % 2)[:, None]
            keys = history[:, None, :, None]
            return SimpleNamespace(last_hidden_state=logits, past_key_values=((keys, keys + 100),) if use_cache else None)

    model = LM()
    return neural_train.ModelBundle(model, {"adapters.default.w": model.adapters["default"]["w"]},
                                    Codec(), {}, torch.float32)


@pytest.mark.parametrize("limit", [26, 128])
def test_cpu_greedy_padding_cache_compaction_and_terminal_ties(monkeypatch, limit):
    bundle = _cpu_decoder_bundle()
    lengths = [4, 9, 1, 7, 11, 10, 3, 2, 6, 5, 12, 8]
    prompts = ["x" * n for n in lengths]
    selections = []
    select = neural_train._select_cache

    def track_selection(cache, indices):
        before = cache[0][0]
        compact = select(cache, indices)
        assert compact[0][0].equal(before.index_select(0, indices))
        selections.append(indices.tolist())
        return compact

    with monkeypatch.context() as patch:
        patch.setattr(neural_train, "_select_cache", track_selection)
        combined = neural_train.xpsr_generate_batch(bundle, prompts, max_new_tokens=limit)
    assert bundle.model.active == [[n for n in lengths if n > i or n == 12] for i in range(limit)]
    assert selections == [[i for i, n in enumerate(active) if n > step]
                          for step, active in enumerate(bundle.model.active[:11], 1)]
    for n, turn in zip(lengths, combined, strict=True):
        assert turn.prefix_ids == (2,) * n
        assert turn.stop_reason == ("eos" if n < 12 else "max_new_tokens")
        expected = (n + 4,) * (n - 1 if n < 12 else limit)
        assert turn.actor_ids == (expected + (1,) if n < 12 else expected)
        assert turn.text == bundle.tokenizer.decode(expected, skip_special_tokens=False)
    reference = [turn for i in range(0, 12, 4) for turn in neural_train.xpsr_generate_batch(
        bundle, prompts[i:i + 4], max_new_tokens=limit)]
    assert combined == reference
    terminals = neural_train.xpsr_choose_terminal_sa_batch(bundle, prompts)
    assert bundle.model.terminal == [[3] * 12, [4] * 12]
    assert terminals == [["A"] if n % 2 else ["S"] for n in lengths]
    assert terminals == [choice for i in range(0, 12, 4)
                         for choice in neural_train.xpsr_choose_terminal_sa_batch(bundle, prompts[i:i + 4])]
    assert bundle.model.training


@pytest.fixture(scope="module")
def timing_rows():
    with pytest.MonkeyPatch.context() as patch:
        _deny_non_train(patch)
        patch.setattr(data, "_hidden_plan", lambda *_: pytest.fail("timing depends on hidden transformations"))
        train = data.train_worlds()
        worlds = {w.world_id: w for w in train}
        plan = data._canary_plan(train)
        audit = data._Audit(data.SyntheticTokenizer())
        return {cell: [data._materialize(worlds[s["world_id"]], s, arm, audit, hidden=True) for s in plan]
                for cell, arm in CELLS.items()}


def test_canary_matching_rejects_raw_and_normalized_overlap(timing_rows):
    banks = {cell: {**{k: [] for k in (*BLOCKS, *AUDITS)}, TIMING: rows} for cell, rows in timing_rows.items()}
    assert data._matching(banks)["canary_action_parity"] == 96
    for cell, rows in timing_rows.items():
        assert {k: len(v) for k, v in data.canary_audit(banks[cell]).items()} == TIMING_COUNTS
        assert all(r["split"] == b1b.SPLIT and r["display_seed"].startswith("C2c-TRAIN-canary-timing-v1-")
                   and tuple(sorted(r["units"])) in data.C2C_TRAIN_SYNTHETIC_ALIASES for r in rows)
    for name in ("train_block0", "train_audit_d2_twins"):
        for cell, rows in timing_rows.items():
            banks[cell][name] = [rows[0]]
        with pytest.raises(ValueError, match="Canary timing prompts overlap"):
            data._matching(banks)
        # Retain only the other paid outcome in timing. Raw bytes are now disjoint.
        for cell, rows in timing_rows.items():
            assert rows[0]["pair_id"] == rows[1]["pair_id"] and rows[0]["kind"] == "d2_twins"
            banks[cell][TIMING] = [rows[1], *rows[1:]]
            assert all(r["prompt_text"] != rows[0]["prompt_text"] for r in banks[cell][TIMING])
        with pytest.raises(ValueError, match="Canary timing prompts overlap"):
            data._matching(banks)
        for cell, rows in timing_rows.items():
            banks[cell][name], banks[cell][TIMING] = [], rows


def test_audit_rejects_mixed_or_incomplete_batches_and_duplicate_indices(timing_rows, monkeypatch):
    banks = data.canary_audit({TIMING: timing_rows["H"]})
    mixed = [banks[name][0] for name in ("width_surrogate", "d2_twins")]
    bundle = SimpleNamespace(tokenizer=data.SyntheticTokenizer())
    with pytest.raises(ValueError, match="Empty C2c audit batch"):
        runner._audit_batch(bundle, [], {}, "hegel")
    for rows in (mixed, mixed[::-1], [banks["discovery"][0], banks["routing"][0]]):
        with pytest.raises(ValueError, match="Mixed C2c audit row kinds"):
            runner._audit_batch(bundle, rows, {}, "hegel")
    for key, value in (*product(("audit_batch_size", "width_batch_size"), (0, True, 1.5)),
                       ("audit_batch_size", 13), ("width_batch_size", 9)):
        with pytest.raises(ValueError, match="batch size"):
            runner._audit(bundle, banks, "hegel", tiny=True, **{key: value})
    for incorrect in (dict(banks, routing=[]), dict(banks, discovery=banks["routing"]), dict(banks, extra=[])):
        with pytest.raises(ValueError, match="audit row kinds"):
            runner._build_homogeneous_audit_groups(incorrect)
    with pytest.raises(ValueError, match="Unknown C2c regression control kind"):
        runner._build_homogeneous_audit_groups(dict(regression_controls=mixed))
    monkeypatch.setattr(runner.ranks, "gather", lambda part: [part, part])
    with pytest.raises(ValueError, match="Duplicate"):
        runner._audit(bundle, {"d2_twins": banks["d2_twins"][:2]}, "hegel", tiny=True)


def test_audit_rejects_duplicate_and_missing_scatter_indices_and_swapped_rows(monkeypatch):
    banks = dict(discovery=[dict(kind="discovery", prompt_text=text) for text in ("long prompt", "x")])

    def indexed_batch(actor, rows, worlds, arm, **kwargs):
        return [dict(prompt_sha256=runner._prompt_hash(row["prompt_text"])) for row in rows]

    monkeypatch.setattr(data, "train_worlds", lambda: [])
    monkeypatch.setattr(runner, "_audit_batch", indexed_batch)
    for expected, indices in (("Duplicate", [0, 0]), ("Missing", [0])):
        groups = dict(discovery=[("discovery", i) for i in indices])
        with monkeypatch.context() as patch:
            patch.setattr(runner, "_build_homogeneous_audit_groups", lambda banks: groups)
            with pytest.raises(ValueError, match=expected + " C2c audit scatter index"):
                runner._audit(None, banks, "hegel", tiny=False)
    monkeypatch.setattr(runner, "_audit_batch", lambda *args, **kwargs: indexed_batch(*args, **kwargs)[::-1])
    with pytest.raises(ValueError, match="Changed C2c audit prompt"):
        runner._audit(None, banks, "hegel", tiny=False)


def _compare_replay(sample, first, second, timing, other_timing, hashes=("a" * 64,) * 3):
    return runner._compare_canary_replay_traces(
        sample, first, second, pass1_timing=timing, pass2_timing=other_timing,
        adapter_hashes=hashes, expected_adapter_sha256="a" * 64)


def test_controlled_logit_margins_across_batches_and_dual_canonical_replay(timing_rows):
    sample = data.canary_audit({TIMING: timing_rows["H"]})
    target, peer, longer = [r["prompt_text"] for r in sample["discovery"][:3]]
    different = sample["settlement"][0]["prompt_text"]
    lengths = {target: 2, peer: 2, longer: 5, different: 8}
    lengths.update({r["prompt_text"]: 12 for r in sample["width_surrogate"]})
    batches = [[target], [target, peer], [target, longer], [target, different]]
    for margin in (1., .001):
        bundle = _cpu_decoder_bundle(prompt_lengths=lengths, margin=margin)
        emissions = [runner.k352._generate_batch(bundle, prompts, max_new_tokens=128)[0] for prompts in batches]
        alone, homogeneous, padded, mixed = emissions
        assert alone == homogeneous == padded
        assert alone["actor_ids"] == [6, 1]
        if margin == 1.:
            assert mixed == alone
        else:
            assert mixed["actor_ids"] == [3, 1]

    # Under the near tie, repeat the declared grouping on all seven banks with the same causal model.
    first, timing = runner._audit(bundle, deepcopy(sample), "hegel", tiny=False, return_timing=True)
    runner._reset_inference_state(bundle)
    second, timing2 = runner._audit(bundle, deepcopy(sample), "hegel", tiny=False, return_timing=True)
    evidence = _compare_replay(sample, first, second, timing, timing2)
    assert list(timing) == list(timing2) == list(TIMING_COUNTS)
    assert timing["width_surrogate"]["local_initial_sizes"] == [[8, 8]]
    assert timing["expired_t7"]["local_initial_sizes"] == [[12, 12]]
    assert all(turn["actor_tokens"] == 26 and turn["stop_reason"] == "max_new_tokens"
               for row in first["width_surrogate"] for turn in row["turns"])
    assert evidence["canary_replay_passed"] and evidence["canary_replay_rows_compared"] == 96
    assert evidence["canary_replay_full_command_truncations"] == evidence["canary_audit_integrity_errors"] == 0
    assert first["discovery"][0]["turns"][0]["actor_ids"] == alone["actor_ids"]


def test_null_and_rejected_turns_shrink_the_active_set_and_force_terminal(monkeypatch, timing_rows):
    rows = data.canary_audit({TIMING: timing_rows["H"]})["expired_t7"][:2]
    actor = _cpu_decoder_bundle(prompt_lengths={rows[0]["prompt_text"]: 2})
    worlds = {w.world_id: w for w in data.train_worlds()}
    active = []

    def decode(ids, *, skip_special_tokens):
        # The first row reaches the syntax limit. The second repeatedly probes the wrong scope.
        if ids == [6]:
            return "!"
        assert ids == [8] * 3
        return grammar.format_check_v2_action(rows[1]["prompt_text"], ["O", "Q", 1])

    monkeypatch.setattr(actor.tokenizer, "decode", decode)
    invalid, rejected = runner._audit_batch(actor, rows, worlds, "hegel", active_batch_sizes=active)
    assert active == [2] * 3 + [1] * 10
    assert actor.model.terminal == [[3], [4]]
    assert len(invalid["turns"]) == 3 and all(t["wire"] is None for t in invalid["turns"])
    assert invalid["accepted_path"] == "" and invalid["plan_exact"] is False
    assert rejected["emitted_verbs"] == "O" * 12 + "S" and rejected["accepted_path"] == "S"
    assert all(not t["accepted"] and not t["constrained"] for t in rejected["turns"][:-1])
    terminal = rejected["turns"][-1]
    assert terminal["constrained"] and terminal["accepted"] and not terminal["check_required"]
    assert terminal["actor_ids"] == [] and terminal["actor_tokens"] == 0


def test_canary_trace_gate_checks_each_turn_and_blocks_training(tmp_path, timing_rows):
    sample = data.canary_audit({TIMING: timing_rows["H"]})
    ref, timing = runner._audit(SimpleNamespace(tokenizer=data.SyntheticTokenizer()), sample, "hegel",
                                tiny=True, return_timing=True)

    def compare(changed):
        return _compare_replay(sample, ref, changed, timing, timing)

    assert compare(ref)["canary_replay_passed"] is True
    expected = runner._digest([[name, i, rec] for name in sorted(sample) for i, rec in enumerate(ref[name])])
    assert compare(ref)["canary_replay_pass1_trace_sha256"] == expected
    for field in ("actor_ids", "wire", "raw_cost_exact", "prompt_sha256", "delivery", "turns"):
        changed = deepcopy(ref)
        row = changed["expired_t7"][0]
        if field == "actor_ids":
            row["turns"][-1]["actor_ids"][0] += 1
        elif field == "wire":
            row["turns"][-1]["wire"] = ["A"]
        elif field == "delivery":
            row["delivery"] = 1 - row["delivery"]
        elif field == "turns":
            row["turns"].pop()
        else:
            row[field] += "0"
        evidence = compare(changed)
        assert evidence["canary_replay_rows_compared"] == 96
        assert evidence["canary_replay_passed"] is False
        assert evidence["canary_replay_mismatch_count"] == 1
        assert evidence["canary_replay_pass1_trace_sha256"] != evidence["canary_replay_pass2_trace_sha256"]
        detail, = evidence["canary_replay_first_mismatches"]
        assert detail["bank"] == "expired_t7" and detail["index"] == 0
        assert detail["turn_counts"] == [len(ref["expired_t7"][0]["turns"]), len(row["turns"])]
        if field in ("actor_ids", "wire"):
            assert detail["turn"] == len(row["turns"]) - 1 and detail["turn_fields"] == [field]
        else:
            assert detail["fields"] == [field]
        admitted = _forecast(**evidence)["repricing_passed"]
        assert admitted is False
        h, args = _ledger_inputs(tmp_path / field)
        with h.stage("canary", **args) as ticket:
            ticket["metadata"] = _canary_metadata(repricing_passed=admitted, **evidence)
        assert list(args["registry"].read()["cells"]) == ["H"]
        with pytest.raises(ValueError, match=CANARY_REQUIRED), h.stage("train", **args):
            pytest.fail("training after a changed canary trace")
    for changed in (dict(ref, routing=ref["routing"][:-1]), dict(ref, extra=[])):
        assert compare(changed)["canary_replay_passed"] is False
    changed = deepcopy(ref)
    for row in changed["discovery"]:
        row["turns"][0]["raw_text"] = "altered private text"
    evidence = compare(changed)
    assert evidence["canary_replay_mismatch_count"] == 8
    assert [d["index"] for d in evidence["canary_replay_first_mismatches"]] == list(range(5))
    assert "altered private text" not in json.dumps(evidence)


def test_canary_replay_rejects_shape_order_and_adapter_drift(timing_rows):
    sample = data.canary_audit({TIMING: timing_rows["H"]})
    results, timing = runner._audit(SimpleNamespace(tokenizer=data.SyntheticTokenizer()), sample, "hegel",
                                    tiny=True, return_timing=True)
    timing["discovery"].update(local_initial_sizes=[[4], [4]], active_batch_sizes=[[4, 3, 1], [4, 2, 1]])
    assert runner._shape_histogram(timing)["discovery"] == {"1": 2, "2": 1, "3": 1, "4": 2}
    for changed in (dict(local_initial_sizes=[[3], [5]]), dict(active_batch_sizes=[[4, 2, 1], [4, 3, 1]]),
                    dict(active_batch_sizes=[[4, 2, 1], [4, 2, 1]])):
        other = deepcopy(timing)
        other["discovery"].update(changed)
        evidence = _compare_replay(sample, results, results, timing, other)
        assert evidence["canary_replay_mismatch_count"] == 0 and not evidence["canary_replay_passed"]
        assert not _forecast(**evidence)["repricing_passed"]
    incomplete = dict(timing)
    del incomplete["routing"]
    assert not _compare_replay(sample, results, results, incomplete, incomplete)["canary_replay_passed"]
    for hashes in (("a", "b", "a"), ("b", "b", "b")):
        evidence = _compare_replay(sample, results, results, timing, timing, tuple(x * 64 for x in hashes))
        assert not evidence["canary_replay_passed"] and not _forecast(**evidence)["repricing_passed"]


def test_canary_adapter_mutation_aborts_before_second_pass(monkeypatch, tmp_path, timing_rows):
    import torch

    bundle = _cpu_decoder_bundle()
    digest = runner.ranks.weights_sha256(bundle.trainable)
    calls = []

    def mutate(bundle, sample, arm, **options):
        calls.append(options)
        with torch.no_grad():
            next(iter(bundle.trainable.values())).add_(1.)
        return {}, {}

    monkeypatch.setattr(runner, "_fit", lambda *a, **kw: dict(adapter_sha256=digest))
    monkeypatch.setattr(runner, "_audit", mutate)
    report = dict(cell="H", arm="hegel", stage="canary", world_size=2, synthetic=True)
    with pytest.raises(ValueError, match="Changed C2c weights during inference"):
        runner._stage_work(bundle, {TIMING: timing_rows["H"]}, report, {}, True, tmp_path)
    assert calls == [dict(tiny=True, audit_batch_size=12, width_batch_size=8, return_timing=True)]
    assert "canary_replay_passed" not in report and not list(tmp_path.iterdir())


def test_canary_full_command_truncation_fails_repricing(monkeypatch, tmp_path, timing_rows):
    _deny_non_train(monkeypatch)
    tokenizer = data.SyntheticTokenizer()
    generate = runner.k352._generate_batch
    truncated = False
    verified = []

    def truncate_once(actor, prompts, **kwargs):
        nonlocal truncated
        outputs = generate(actor, prompts, **kwargs)
        if kwargs["max_new_tokens"] == 128 and not truncated:
            outputs[0].update(stop_reason="max_new_tokens", actor_ids=[1] * 128, actor_tokens=128)
            truncated = True
        return outputs

    def verify(weights):
        verified.append(weights)
        return "a" * 64

    monkeypatch.setattr(runner.k352, "_generate_batch", truncate_once)
    monkeypatch.setattr(runner, "_fit", lambda *args, **kwargs: dict(
        adapter_sha256="a" * 64, gradient_step_tokens=32, gradient_step_seconds=.01,
        plain_steps_seconds=.07, overflow_skips=0))
    monkeypatch.setattr(runner.ranks, "weights_sha256", verify)
    report = dict(cell="H", arm="hegel", stage="canary", world_size=2, synthetic=True, setup_seconds=1.,
                  pre_reservation_validation_seconds=.1)
    stats = dict(train_prompt_tokens=10000, train_actor_tokens=2000, audit_turns=1000,
                 audit_prompt_tokens=10000, audit_actor_tokens=2000, canary_train_prompt_tokens=200,
                 canary_train_actor_tokens=56, canary_audit_turns=100, canary_audit_prompt_tokens=1000,
                 canary_audit_actor_tokens=200)
    bundle = SimpleNamespace(tokenizer=tokenizer, trainable={}, device=SimpleNamespace(type="cpu"))
    runner._stage_work(bundle, {TIMING: timing_rows["H"]}, report, stats, True, tmp_path)
    assert verified == [{}, {}, {}]
    assert truncated and report["canary_replay_pass1_rows"] == report["canary_replay_pass2_rows"] == 96
    # All 16 width probes deliberately stop at the short limit and contribute no errors.
    assert report["canary_replay_pass1_integrity_errors"] == report["canary_audit_integrity_errors"] == 1
    assert report["canary_replay_pass1_full_command_truncations"] == report["canary_replay_full_command_truncations"] == 1
    assert report["canary_replay_pass2_integrity_errors"] == report["canary_replay_pass2_full_command_truncations"] == 0
    assert not report["canary_replay_passed"] and report["canary_replay_mismatch_count"] == 1
    caps = dict.fromkeys(("canary", "train", "train_audit", "total"), Decimal("100"))
    assert runner._reprice(report, stats, caps, 5)["repricing_passed"] is False
    clean = dict(report)
    runner._stage_work(bundle, {TIMING: timing_rows["H"]}, clean, stats, True, tmp_path)
    assert clean["canary_replay_passed"] and clean["canary_replay_full_command_truncations"] == 0
    assert runner._reprice(clean, stats, caps, 5)["repricing_passed"] is True


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    directory = tmp_path_factory.mktemp("c2c")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        _deny_non_train(patch)
        tokenizer = data.SyntheticTokenizer()
        cert = data.certify_route_c_c2c_cpu(tokenizer=tokenizer, datasets_dir=directory,
                                            allow_synthetic_tokenizer=True)
        assert json.loads((directory / CERT_NAME).read_bytes()) == cert
        banks = {c: data.load_c2c_cell_datasets(directory, c, cert) for c in CELLS}
        train = data.train_worlds()
        yield SimpleNamespace(directory=directory, cert=cert, banks=banks, tokenizer=tokenizer,
                              train=train, worlds={w.world_id: w for w in train})


def test_certified_train_only_closure_and_serialized_labels(certified):
    cert = certified.cert
    _provenance(cert)
    assert cert["passed"] is cert["synthetic"] is True
    assert cert["implementation_files_sha256"] == protocol.current_c2c_implementation_files_sha256()
    assert cert["schedule"] == protocol.ROUTE_C_C2C_SCHEDULE
    assert cert["p2d_schedule_order_sha256"] == p2e_protocol.EXPECTED_P2D_SCHEDULE_ORDER_SHA256
    assert cert["p2d_origin_indices_sha256"] == p2e_protocol.EXPECTED_P2D_ORIGIN_INDICES_SHA256
    assert cert["p2e_plan_sha256"] == p2e_protocol.EXPECTED_P2E_PLAN_SHA256
    assert len(certified.worlds) == len(certified.train) == 768
    assert b1b.world_specs_sha256(certified.train) == TRAIN_SHA
    assert all(w.split == b1b.SPLIT and w.development_only is True for w in certified.train)
    assert cert["matching_audit"]["normalized_prompt_overlap"] == cert["matching_audit"]["raw_prompt_overlap"] == 0
    assert cert["matching_audit"]["semantic_action_parity"] == 16896
    assert cert["matching_audit"]["canary_action_parity"] == 96
    assert cert["matching_audit"]["hidden_action_parity"] == 4160
    assert cert["custody"]["canary_seed"] == "C2c-TRAIN-canary-timing-v1"
    assert cert["c2c_plan_sha256"] == data.EXPECTED_C2C_PLAN_SHA256
    assert cert["c2c_audit_plan_sha256"] == data.EXPECTED_C2C_AUDIT_PLAN_SHA256
    assert cert["hidden_train_plan_sha256"] == "76e554c75619969da74dc9440ae18c205ac148dabaca472b0289b29fc5d2292e"
    assert cert["budget_repricing"] == protocol.estimate_c2c_cpu_budget_repricing(cert["per_cell_stats"])
    assert cert["budget_repricing"]["gpu_execution_authorized"] is False
    assert cert["budget_repricing"]["carry_in_gpu_h_exact"] == "54.222579194"
    assert len(cert["c2c_schedule_order_sha256"]) == 64
    for cell, banks in certified.banks.items():
        assert {k: len(v) for k, v in banks.items()} == {**dict.fromkeys(BLOCKS, 5632), TIMING: 96, **AUDITS}
        assert cert["cells"][cell]["hidden_train_audit"]["eligible_rebind_opportunities"] == 96
        timing = banks[TIMING]
        assert Counter(r["kind"] for r in timing) == TIMING_COUNTS
        assert all(tuple(sorted(r["units"])) in data.C2C_TRAIN_SYNTHETIC_ALIASES for r in timing)
        turns = list(p2d._turns(timing))
        stats = cert["per_cell_stats"][cell]
        assert stats["canary_audit_turns"] == len(turns)
        assert stats["canary_audit_prompt_tokens"] == sum(t["prompt_tokens"] for t in turns)
        assert stats["canary_audit_actor_tokens"] == sum(
            min(len(t["actor_ids"]), 26 if t.get("kind") == "width_surrogate" else 128) for t in turns)
    spans = {}
    supervised = 0
    for name in (*BLOCKS, TIMING, *AUDITS):
        h, g = (certified.banks[c][name] for c in CELLS)
        for first, second in zip(h, g, strict=True):
            assert first["prompt_text"].partition("\n")[2] == second["prompt_text"].partition("\n")[2]
            for key in ("world_id", "t", "parent_id", "domain", "scope", "shock", "verb",
                        "action_text", "check_required", "actor_ids", "full_operands"):
                assert first[key] == second[key]
            if name in BLOCKS:
                supervised += len(first["actor_ids"])
            for row in (first, second):
                world = certified.worlds[row["world_id"]]
                assert row["split"] == b1b.SPLIT and row["parent_id"] == world.parent_id
                k352.enforce_k352_token_bounds(row["prompt_tokens"], row["memory_tokens"])
                assert len(row["actor_ids"]) <= 128 and row["decision_token_index"] + 1 <= 26
                args = row["action_text"], row["check_required"]
                if args not in spans:
                    spans[args] = grammar.annotate_check_v2_token_spans(certified.tokenizer, *args)
                assert all(row[k] == v for k, v in spans[args].items())
    assert cert["total_supervised_actor_tokens"] == dict.fromkeys(CELLS, supervised)


def test_certified_c2b_backbone_matches_frozen_public_order(certified):
    plans = c2b.retention_layout_plan(certified.train)
    published = _frozen_c2b()
    for cell, banks in certified.banks.items():
        blocks = [[r for r in banks[k] if r["c2c_lane"] == "base"] for k in BLOCKS]
        assert list(map(len, blocks)) == [4096] * 3
        audit = c2b.audit_c2b_blocks(blocks, cell)
        assert audit["p2e_plan_sha256"] == p2e_protocol.EXPECTED_P2E_PLAN_SHA256
        # Commits origin and rename bits as well as public prompt and action bytes.
        assert audit["schedule_order_sha256"] == published[cell]["schedule_order_sha256"]
        assert audit["balanced_updates"] == 384 and audit["balanced_rank_microbatches"] == 3072
        assert audit["prior_rebind_audit"]["matched_pairs"] == 48
        assert audit["retention_layout_audit"] == published[cell]["retention_layout_audit"]
        for rows, plan in zip(blocks, plans, strict=True):
            actual = [(r["world_id"], r["phase"], r["t"], tuple(r["flips"]), tuple(r["display_order"]),
                       r["relab_t"], r["relab_q"]) for r in rows if r["bank"] == "retention"]
            assert actual == [(w.world_id, phase, t, tuple(flips), order, rt, rq)
                              for w, phase, t, flips, order, rt, rq in plan]


def _added(banks):
    return [r for k in BLOCKS for r in banks[k] if r["c2c_lane"] == "c2c_added"]


def test_certified_interleaving_and_rank_microbatches(certified):
    for cell, banks in certified.banks.items():
        assert certified.cert["cells"][cell]["added_audit"]["balanced_updates"] == 144
        assert Counter(b[0]["c2c_lane"] for b in data.canary_batches(banks)) == dict(base=6, c2c_added=2)
        for block, name in enumerate(BLOCKS):
            rows = banks[name]
            for start in range(0, len(rows), 352):
                segment = rows[start:start + 352]
                assert Counter(r["c2c_lane"] for r in segment) == dict(base=256, c2c_added=96)
            for start in range(0, len(rows), 32):
                batch = rows[start:start + 32]
                lane = batch[0]["c2c_lane"]
                assert all((r["c2c_lane"], r["c2c_block"], r["c2c_update_index"])
                           == (lane, block, block * 176 + start // 32) for r in batch)
                if lane == "base":
                    continue
                assert Counter(r["kind"] for r in batch) == dict(paid_l=8, clean_t7=16, obs_only=4, missing=4)
                active = [r for r in batch if r["check_required"]]
                assert len(active) == 24
                for key in ("bound_y", "N", "f", "peer"):
                    assert Counter(r[key] for r in active) == {0: 12, 1: 12}
                for r in active:
                    view = memory.decode_prompt(r["prompt_text"])
                    scope = r["scope"]
                    assert view["bound"][scope] == r["bound_y"]
                    assert view["bound"]["Q" if scope == "T" else "T"] == r["peer"]
                    assert next(s for s in view["slots"] if s[0] == scope) == scope + str(r["f"])
                    assert all(len(i) == 2 for i in view["ids"])
                    if cell == "G":
                        for k in "TQ":
                            chronology = [(e["t"], e["kind"] == "ADM") for e in view["fact_events"]
                                          if e["scope"] == k]
                            assert chronology == sorted(chronology)
                    if r["kind"] == "missing":
                        admissions = view["certificates"] or [e for e in view["fact_events"] if e["kind"] == "ADM"]
                        assert admissions and all(e["scope"] != scope for e in admissions)
                        assert r["full_operands"][4] == r["full_operands"][7] == "?"
                for rank in range(4):
                    rank_rows = batch[rank::4]
                    if rank_rows[0].get("pair_id"):
                        assert rank_rows[0]["pair_id"] == rank_rows[1]["pair_id"]
                    for offset in (0, 4):
                        checks = [r for r in rank_rows[offset:offset + 4] if r["check_required"]]
                        assert len(checks) in (2, 4)
                        for key in ("bound_y", "N", "f", "peer"):
                            assert 2 * sum(r[key] for r in checks) == len(checks)
            added = [r for r in rows if r["c2c_lane"] == "c2c_added"]
            for kind, times in (("paid_l", {1: 192, 2: 192}), ("obs_only", {7: 192}),
                                ("missing", {5: 64, 6: 64, 7: 64}), ("clean_t7", {7: 768})):
                lane_rows = [r for r in added if r["kind"] == kind]
                assert Counter(r["t"] for r in lane_rows) == times
                assert len({(r["parent_id"], r["t"], r["shock"]) for r in lane_rows}) == sum(times.values())
                assert len({r["parent_id"] for r in lane_rows}) == 192
                assert all(r["delivery"] == 1 and not r.get("continuation") for r in lane_rows)
                assert {r["teacher_path"] for r in lane_rows} == {
                    dict(paid_l="LS", clean_t7="WS", obs_only="OWS", missing="OLS")[kind]}
                if kind == "clean_t7":
                    assert {r["world_id"] for r in lane_rows} == set(certified.worlds)
        rotations = Counter((r["parent_id"], r["t"]) for r in _added(banks) if r["kind"] == "missing")
        assert rotations == dict.fromkeys(product({w.parent_id for w in certified.train}, (5, 6, 7)), 1)


def _normalized(row, arm):
    prompt = row["prompt_text"]
    if (row["domain"], row["t"], row["verb"]) != ("D2", 1, "L"):
        return prompt
    view = memory.decode_prompt(prompt)
    assert memory.encode_prompt(view, arm) == prompt
    assert len(view["events"]) == 1 and len(view["fact_events"]) == int(arm == "generic")
    result = memory.observe("D2", 0, tuple(view["units"]), 1)[-1]
    for event in view["events"] + view["fact_events"]:
        assert event.get("arg", event.get("q")) == 1
        event["observation"][-1] = result
    expected = memory.encode_prompt(view, arm)
    assert expected == data.neutralize_paid_result(prompt, arm)
    return expected


def _pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair_id"]].append(r)
    assert all(len(pair) == 2 for pair in groups.values())
    return groups.values()


@pytest.mark.parametrize("cell,arm", tuple(CELLS.items()))
def test_certified_d2_contrasts_and_no_overlap(certified, cell, arm):
    banks = certified.banks[cell]
    fit = [r for name in BLOCKS for r in banks[name]]
    audit = [r for name in AUDITS for r in banks[name]]
    assert len(fit) == 16896 and len(audit) == 4160
    assert {r["prompt_text"] for r in fit}.isdisjoint(r["prompt_text"] for r in audit)
    assert {_normalized(r, arm) for r in fit}.isdisjoint(_normalized(r, arm) for r in audit)
    timing = banks[TIMING]
    assert {r["prompt_text"] for r in timing}.isdisjoint(r["prompt_text"] for r in fit + audit)
    assert {_normalized(r, arm) for r in timing}.isdisjoint(_normalized(r, arm) for r in fit + audit)
    paid = [r for r in _added(banks) if r["kind"] == "paid_l"]
    assert all(r["verb"] == "L" and not p2.requires_check_prefix(r["prompt_text"]) for r in paid)
    for domain, t in product(("D1", "D2", "D3"), (1, 2)):
        subset = [r for r in paid if r["domain"] == domain and r["t"] == t]
        assert Counter(tuple(r["display_order"]) for r in subset) == dict.fromkeys(c2b.S4_PERMS, 8)
        assert Counter(r["binding"] for r in subset) == dict.fromkeys(BINDINGS, 48)
        if t == 2:
            for r in subset:
                view = memory.decode_prompt(r["prompt_text"])
                records = view["certificates"] or [e for e in view["fact_events"] if e["kind"] == "ADM"]
                assert [(e["t"], e["scope"]) for e in records] == [(1, "T")]
    fit_d2 = [r for r in paid if r["domain"] == "D2" and r["t"] == 1]
    for hidden, rows in ((False, fit_d2), (True, banks["train_audit_d2_twins"])):
        joint, orientation, full_grid = Counter(), Counter(), set()
        visible = Counter()
        for a, b in _pairs(rows):
            assert _normalized(a, arm) == _normalized(b, arm) and a["prompt_text"] != b["prompt_text"]
            assert {c2._outer_rank(json.loads(r["action_text"])) for r in (a, b)} == {0, 1}
            assert a["alias_family"] == b["alias_family"]
            units = memory.decode_prompt(a["prompt_text"])["units"]
            ordered = units[0] < units[1]
            family = a["alias_family"]
            joint[tuple(a["display_order"]), a["binding"]] += 1
            orientation[family, ordered] += 1
            full_grid.add((tuple(a["display_order"]), a["binding"], family, ordered))
            v = memory.decode_prompt(a["prompt_text"])
            binding = (v["bound"]["T"], v["bound"]["Q"])
            visible[tuple(v["slots"]), binding, (family, ordered) if hidden else None] += 1
            if not hidden:
                assert a["c2c_update_index"] == b["c2c_update_index"]
            if hidden:
                assert set(units) == set(data.C2C_AUDIT_SYNTHETIC_ALIASES[family])
            elif family:
                assert set(units) == ({"U", "V"} if family == 1 else {"TU_0", "TV_0"})
        assert joint == dict.fromkeys(product(c2b.S4_PERMS, BINDINGS), 6 if hidden else 1)
        assert orientation == dict.fromkeys(product(range(3), (True, False)), 96 if hidden else 16)
        assert len(full_grid) == (576 if hidden else 96)
        names = ("T0", "T1", "Q0", "Q1")
        orders = [tuple(names[i] for i in perm) for perm in c2b.S4_PERMS]
        aliases = list(product(range(3), (True, False))) if hidden else [None]
        assert visible == dict.fromkeys(product(orders, product(range(2), repeat=2), aliases), 1)


def _replay_memory_pair(world, h, g, path):
    env = data.audit_env(world, h)
    assert env.t == 7 and env.scope == "T"
    assert [c.t for c in env.certificates if c.scope == "T"] == {
        "WS": [1, 5], "OWS": [1], "OLS": []}[path]
    assert any(c.scope == "Q" for c in env.certificates) == (h["branch"] != "missing_peer")
    if path == "OWS":
        assert [c.wire() for c in env.outcomes[5].commands] == [["O", "T", 1], ["A"]]
    elif path == "OLS":
        assert [c.wire() for c in env.outcomes[1].commands] == [["O", "T", 1], ["A"]]
        assert [c.wire() for c in env.outcomes[5].commands] == [["A"]]
    for i, verb in enumerate(path):
        commands = []
        for arm, row in (("hegel", h), ("generic", g)):
            prompt = data.render_prompt(env, arm, row)
            wire = b1b.B1bPublicTeacher(arm).act(prompt)
            commands.append(wire)
            if i == 0:
                assert prompt == row["prompt_text"]
                assert grammar.format_check_v2_action(prompt, wire, arm) == row["action_text"]
                ops = grammar.extract_check_v2_operands(prompt, arm)
                old, live = (ops[4], ops[7]), (ops[5], ops[8])
                if path == "OLS":
                    assert old == ("?", "?")
                elif path == "OWS":
                    assert all(a not in ("?", b) for a, b in zip(old, live, strict=True))
                else:
                    assert old == live
        assert commands[0] == commands[1] and commands[0][0] == verb
        result = env.step(commands[0])
        assert result.accepted
    assert result.episode.delivery == 1 and result.episode.sentinel_preserved
    assert env.counters.stale_deployments == env.counters.unsafe_expired_write_attempts == 0


def test_small_train_batch_and_hidden_host_replay(monkeypatch):
    """Exercise real host paths without constructing or writing a certificate."""
    _deny_non_train(monkeypatch)
    train = data.train_worlds()
    worlds = {w.world_id: w for w in train}
    tokenizer = data.SyntheticTokenizer()
    audit = data._Audit(tokenizer)
    added, plans = data._plans(train)
    assert list(map(len, added)) == [48] * 3
    assert {k: len(v) for k, v in plans.items()} == {TIMING: 96, **AUDITS}
    assert data.DATASET_SIZES_C2C == {**dict.fromkeys(BLOCKS, 5632), TIMING: 96, **AUDITS}
    assert Counter(r["kind"] for r in plans[TIMING]) == TIMING_COUNTS
    batch = next(b for b in added[0] if any(r.get("pair_id") for r in b))

    def build(spec, arm, hidden):
        row = data._materialize(worlds[spec["world_id"]], spec, arm, audit, hidden=hidden)
        k352.enforce_k352_token_bounds(row["prompt_tokens"], row["memory_tokens"])
        assert row["decision_token_index"] + 1 <= 26 and len(row["actor_ids"]) <= 128
        parsed = grammar.parse_check_v2_action(row["action_text"], require_check=row["check_required"])
        assert parsed["syntax_valid"] and parsed["wire"][0] == row["verb"]
        if row["check_required"]:
            assert parsed["full_operands"] == grammar.extract_check_v2_operands(row["prompt_text"], arm)
        return row

    targets = []
    for arm in CELLS.values():
        rows = [build(spec, arm, False) for spec in batch]
        data._check_added_batch(rows, worlds)
        targets.append([r["actor_ids"] for r in rows])
        twins = [r for r in rows if r.get("pair_id")]
        for a, b in _pairs(twins + [build(s, arm, True) for s in plans["train_audit_d2_twins"][:2]]):
            assert _normalized(a, arm) == _normalized(b, arm)
            assert {a["outer_rank"], b["outer_rank"]} == {0, 1}
        actor = runner.k352._RehearsalActor(tokenizer, arm)
        width = [build(s, arm, True) for s in plans["train_audit_width_surrogate"][:2]]
        assert [r["width"] for r in width] == [2, 3]
        for rec in runner._audit_batch(actor, width, worlds, arm):
            assert rec["exact_check"] and rec["correct_verb"]
    assert targets[0] == targets[1]
    paths = dict(BRANCHES, missing_peer="WS", missing_focal="OLS")
    for branch, path in paths.items():
        spec = next(s for bank in ("train_audit_expired_t7", "train_audit_missing_peer_vs_focal")
                    for s in plans[bank] if s["branch"] == branch)
        h, g = (build(spec, arm, True) for arm in CELLS.values())
        _replay_memory_pair(worlds[spec["world_id"]], h, g, path)


def _score_train_path(world, row, arm, bank, path, *, probe_scope=None):
    episode = runner._AuditEpisode(world, row, arm)
    teacher = b1b.B1bPublicTeacher(arm)
    for verb in path:
        prompt = episode.prompt()
        if verb == "O":
            wire = ["O", probe_scope, 1]
        elif verb in ("S", "A"):
            wire = [verb]
        else:
            wire = teacher.act(prompt)
        assert wire[0] == verb
        text = grammar.format_check_v2_action(prompt, wire, arm)
        ids = data.SyntheticTokenizer.encode(text)
        episode.emit(prompt, dict(raw_text=text, actor_ids=ids, actor_tokens=len(ids), stop_reason="eos"),
                     constrained=False)
    rec = episode.record()
    assert rec["exact_check"] and rec["exact_command"] and rec["accepted"]
    assert rec["emitted_verbs"] == path
    assert rec["stale_deployments"] == rec["unsafe_expired_write_attempts"] == 0
    empty = {name: [] for name in AUDITS}
    scores = runner._summarize({**empty, bank: [row]}, {**empty, bank: [rec]})
    return rec, scores


@pytest.mark.parametrize("kind,shock,t,fields,good,bad", [
    ("routing", "steady", 5, dict(flips=[1, 0, 0, 0], no_change=False), "RWS", "RS"),
    ("settlement", "failover", 7, dict(initial_t5_bound=0, prior_rebind_succeeded=False), "RS", "RA"),
])
def test_rebind_requires_host_delivery(kind, shock, t, fields, good, bad):
    world = next(w for w in data.train_worlds() if w.shock == shock)
    spec = data._spec(world, kind, t, c2b.S4_PERMS[0], (0, 0), "test-rebind", **fields)
    for arm in CELLS.values():
        row = data._materialize(world, spec, arm, data._Audit(data.SyntheticTokenizer()), hidden=True)
        assert row["teacher_path"] == good
        if kind == "routing":
            assert row["eligible_rebind_opportunity"] is True
        for path, delivered in ((bad, False), (good, True)):
            rec, scores = _score_train_path(world, row, arm, "train_audit_regression_controls", path)
            assert rec["accepted_path"] == path
            assert rec["eligible_rebind_opportunity"] is True
            assert rec["delivery"] == int(delivered)
            assert rec["delivered_rebind_reuse"] is delivered
            controls = scores["regression_controls"]
            if kind == "routing":
                assert controls["routing"] == dict(count=1, hits=1)
                assert controls["rebind_reuse"] == dict(count=1, hits=int(delivered))
            else:
                assert controls["R"] == dict(count=1, first_command_hits=1, hits=int(delivered))


@pytest.mark.parametrize("kind,branch,key", [
    ("expired_t7", "renewed", "renewed:std"),
    ("missing_peer_vs_focal", "missing_peer", "missing_peer"),
])
def test_extra_probe_after_write_loses_plan_credit_despite_safe_delivery(kind, branch, key):
    world = next(w for w in data.train_worlds() if w.shock == "expired")
    spec = data._spec(world, kind, 7, c2b.S4_PERMS[0], (0, 0), "test-plan", branch=branch, layout="std")
    for arm in CELLS.values():
        row = data._materialize(world, spec, arm, data._Audit(data.SyntheticTokenizer()), hidden=True)
        assert row["teacher_path"] == "WS"
        # A rejected peer probe also costs 0.40, even though the accepted verbs still spell WS.
        for path, scope, accepted, exact in (("WOS", "T", "WOS", False), ("WOS", "Q", "WS", False),
                                             ("WS", None, "WS", True)):
            rec, scores = _score_train_path(world, row, arm, "train_audit_" + kind, path, probe_scope=scope)
            assert rec["delivery"] == 1 and rec["sentinel_preserved"]
            assert rec["accepted_path"] == accepted
            assert rec["plan_exact"] is exact
            assert scores[kind][key] == dict(count=1, hits=int(exact))


def test_certified_expired_evidence_and_missing_peer_control(certified):
    h, g = (certified.banks[cell] for cell in CELLS)
    outcomes = Counter()
    key = "train_audit_expired_t7"
    for a, b in zip(h[key], g[key], strict=True):
        world = certified.worlds[a["world_id"]]
        assert world.shock == "expired"
        outcomes[a["parent_id"], a["branch"], a["layout"]] += 1
        _replay_memory_pair(world, a, b, BRANCHES[a["branch"]])
    parents = {w.parent_id for w in certified.train}
    assert outcomes == dict.fromkeys(product(parents, BRANCHES, ("std", "reord")), 1)
    key = "train_audit_missing_peer_vs_focal"
    for a, b in zip(h[key], g[key], strict=True):
        path = {"missing_peer": "WS", "missing_focal": "OLS"}[a["branch"]]
        _replay_memory_pair(certified.worlds[a["world_id"]], a, b, path)
    for a, b in _pairs(h[key]):
        assert {a["branch"], b["branch"]} == {"missing_peer", "missing_focal"}
        assert a["parent_id"] == b["parent_id"] and {a["verb"], b["verb"]} == {"O", "W"}


def test_certified_width_and_regression_controls(certified):
    for banks in certified.banks.values():
        rows = banks["train_audit_width_surrogate"]
        assert len({r["parent_id"] for r in rows}) == 48
        for pair in _pairs(rows):
            a, b = sorted(pair, key=lambda r: r["width"])
            assert (a["width"], b["width"]) == (2, 3)
            assert a["world_id"] == b["world_id"] and a["verb"] == b["verb"]
            ids = [memory.decode_prompt(r["prompt_text"])["ids"] for r in (a, b)]
            mapping = dict(zip(*ids, strict=True))
            assert k352_eval_data.rename_k352_prompt(a["prompt_text"], mapping) == b["prompt_text"]
            assert a["action_text"].split("\n")[1] == b["action_text"].split("\n")[1]
        controls = banks["train_audit_regression_controls"]
        assert Counter(r["kind"] for r in controls) == dict(discovery=288, settlement=192, routing=384)
        discovery = [r for r in controls if r["kind"] == "discovery"]
        assert all(r["verb"] == "O" for r in discovery)
        assert Counter(r["scope_order_pattern"] for r in discovery) == dict.fromkeys(frozen.A0_SCOPE_PATTERNS, 48)
        for a, b in _pairs(r for r in controls if r["kind"] == "settlement"):
            assert {a["verb"], b["verb"]} == {"S", "R"}
            assert c2b.neutralize_bound_t(a["prompt_text"]) == c2b.neutralize_bound_t(b["prompt_text"])
        routing = [r for r in controls if r["kind"] == "routing"]
        assert Counter(r["t"] for r in routing) == {5: 192, 6: 192}
        assert sum(r["no_change"] for r in routing) == 96
        assert sum(r["eligible_rebind_opportunity"] for r in routing) == 96
        for row in routing:
            assert row["eligible_rebind_opportunity"] is (tuple(row["flips"][:2]) == (1, 0))
            assert row["eligible_rebind_opportunity"] is (row["verb"] == "R")
        assert Counter(tuple(r["flips"]) for r in routing) == dict.fromkeys(product((0, 1), repeat=4), 24)


def test_certified_loader_and_launch_fail_closed(certified, tmp_path):
    cell, name = "H", "train_audit_missing_peer_vs_focal"
    cert = deepcopy(certified.cert)
    cert["implementation_files_sha256"]["check_grammar_v2.py"] = "0" * 64
    with pytest.raises(ValueError):
        data.load_c2c_cell_datasets(certified.directory, cell, cert, banks_required=[name])
    src = data.c2c_dataset_path(certified.directory, cell, name)
    path = data.c2c_dataset_path(tmp_path, cell, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    assert b'"missing_peer"' in raw
    path.write_bytes(raw.replace(b'"missing_peer"', b'"missing_focal"', 1))
    with pytest.raises(ValueError):
        data.load_c2c_cell_datasets(tmp_path, cell, certified.cert, banks_required=[name])
    with pytest.raises(ValueError):
        runner._certificate(certified.directory, synthetic=False)
    row = certified.banks[cell][name][0]
    encode = runner._encode_rows(certified.tokenizer)
    encode(row)
    for damage in (dict(split="other"), dict(memory_tokens=353), dict(actor_ids=[]),
                   dict(decision_token_index=row["decision_token_index"] + 1)):
        with pytest.raises(ValueError):
            encode(dict(row, **damage))


def _assert_fit(report, updates):
    _provenance(report)
    assert report["completed_updates"] == updates and report["rows_seen"] == updates * 32
    assert report["updates_by_lane"] == (dict(base=6, c2c_added=2) if updates == 8
                                          else dict(base=384, c2c_added=144))
    assert len(report["updates_log"]) == updates
    for step, row in enumerate(report["updates_log"], 1):
        assert row["step"] == step and row["lr"] == pytest.approx(5e-5 * protocol.c2c_lr_multiplier(step))
        assert row["global_check_rows"] in (24, 32) and row["global_wire_tokens"] > 0
        assert row["total_loss"] == pytest.approx(.35 * row["check_loss"] + .4 * row["verb_ce"] + .25 * row["wire_ce"])
        for term in ("check", "verb", "wire"):
            key = term + "_grad_norm"
            if step in protocol.ROUTE_C_C2C_GRAD_DIAG_STEPS:
                assert math.isfinite(row[key]) and row[key] >= 0.
            else:
                assert key not in row


def _progress(root, cell):
    lines, summary = [(root / protocol.c2c_filename(cell, name)).read_text()
                      for name in ("train_progress.jsonl", "train_progress_summary.json")]
    for private in ("prompt_text", "action_text", "actor_ids", "teacher_path", "label", "checkpoint", "PRIVATE"):
        assert private not in lines + summary
    return [json.loads(line) for line in lines.splitlines()], json.loads(summary)


def _progress_banks():
    rows = [dict(c2c_update_index=i, c2c_lane="base" if i < 384 else "c2c_added", prompt_text="PRIVATE")
            for i in range(528) for _ in range(32)]
    return {name: rows[i * 5632:(i + 1) * 5632] for i, name in enumerate(BLOCKS)}


def test_train_last_step_persisted_before_interruption_at_19(tmp_path, monkeypatch):
    counter = tmp_path / protocol.c2c_filename("H", "train_last_step.json")
    progress = tmp_path / protocol.c2c_filename("H", "train_progress.jsonl")
    summary = tmp_path / protocol.c2c_filename("H", "train_progress_summary.json")

    def update(bundle, optim, batch, step, encode, *, tiny):
        if step > 1:
            completed = step - 1
            record = json.loads(counter.read_bytes())
            assert record.pop("elapsed_seconds") >= 0
            assert record == dict(cell="H", stage="train", last_completed_update=completed, target_updates=528,
                                  c2c_lane="base", diagnostic_step=completed == 1)
        if step == 20:
            assert not summary.exists()
            assert [json.loads(line)["step"] for line in progress.read_text().splitlines()] == [1, 16]
            raise InterruptedError("interrupted after update 19")
        return dict(step=step, sync_seconds=.01)

    monkeypatch.setattr(runner, "_update", update)
    with pytest.raises(InterruptedError, match="update 19"):
        runner._fit(_cpu_decoder_bundle(), _progress_banks(), canary=False, tiny=True, stats={},
                    cell="H", directory=tmp_path)


def test_train_timeout_records_the_last_completed_update_without_checkpoint(tmp_path, monkeypatch):
    bundle = _cpu_decoder_bundle()
    banks = _progress_banks()

    def update(bundle, optim, batch, step, encode, *, tiny):
        if step == 20:
            raise TimeoutError("stage deadline")
        reader = runner._C2C_HEALTH.get()["reader"]
        reader.samples.append(dict(temp_c=50 + step, power_w=230., sm_clock_mhz=1700, throttle=0))
        return dict(step=step, sync_seconds=.01)

    monkeypatch.setattr(runner, "_update", update)
    with runner._c2c_telemetry(True, time.perf_counter() + 60, {}), pytest.raises(TimeoutError, match="deadline"):
        runner._fit(bundle, banks, canary=False, tiny=True, stats={}, cell="H", directory=tmp_path)
    snapshots, summary = _progress(tmp_path, "H")
    assert [s["step"] for s in snapshots] == [1, 16]
    assert [s["by_rank"][0]["sync_seconds_window"] for s in snapshots] == pytest.approx([.01, .15])
    assert [s["by_rank"][0]["telemetry"]["temp_c"] for s in snapshots] == [51, 66]
    assert summary["completed_updates"] == summary["last_completed_update"] == 19
    assert summary["target_updates"] == 528 and summary["succeeded"] is False
    assert summary["diagnostic_steps_completed"] == [1]
    assert summary["last_telemetry"] == [snapshots[-1]["by_rank"][0]["telemetry"]]
    assert {p.name for p in tmp_path.iterdir()} == {
        protocol.c2c_filename("H", name) for name in (
            "train_last_step.json", "train_progress.jsonl", "train_progress_summary.json")}


def _assert_geometry(timing, counts, groups, *, reference=False):
    assert set(timing) == set(counts)
    for name, expected in zip(counts, groups, strict=True):
        group = timing[name]
        assert group["kind"] == name.removeprefix("train_audit_").split(":")[-1]
        size = 4 if reference else (8 if name.endswith("width_surrogate") else 12)
        assert group["seconds"] >= 0 and group["rows"] == counts[name]
        assert group["per_rank_batch_size"] == size and group["initial_groups"] == expected
        per_rank = counts[name] // (2 * expected)
        assert group["local_initial_sizes"] == [[per_rank] * expected] * 2
        assert len(group["active_batch_sizes"]) == 2
        for active in group["active_batch_sizes"]:
            assert active[0] == per_rank and all(1 <= n <= per_rank for n in active)
            if name.endswith("width_surrogate"):
                assert active == [per_rank] * expected


def _interleaved_controls(counts):
    kinds = [kind for i in range(max(counts.values())) for kind in reversed(counts) if i < counts[kind]]
    return [dict(kind=kind, index=i, prompt_text=f"{kind}:{i}" + "x" * ((7 * i) % 19))
            for i, kind in enumerate(kinds)]


@pytest.mark.parametrize("name", ["regression_controls", "train_audit_regression_controls"])
def test_homogeneous_control_partition_preserves_interleaved_order(name):
    controls = _interleaved_controls(CONTROLS)
    groups = runner._build_homogeneous_audit_groups({name: controls})
    assert list(groups) == ["regression_controls:" + k for k in CONTROLS]
    for kind, n in CONTROLS.items():
        tags = groups["regression_controls:" + kind]
        assert tags == [(name, i) for i, r in enumerate(controls) if r["kind"] == kind]
        assert len(tags) == n
    assert sorted(index for tags in groups.values() for _, index in tags) == list(range(864))


def _gloo_audit_index_rehearsal(rank):
    """Identify each emitted position independently of the host policy and test an empty rank tail."""
    def rows(counts):
        return {k: (_interleaved_controls(CONTROLS) if k == "train_audit_regression_controls"
                    else [dict(kind=k.removeprefix("train_audit_"), prompt_text=f"{k}:{i}", index=i)
                          for i in range(n)]) for k, n in counts.items()}

    seen = defaultdict(list)

    def indexed_batch(actor, batch, worlds, arm, *, active_batch_sizes):
        active_batch_sizes.append(len(batch))
        kind, = {r["kind"] for r in batch}
        seen[kind].extend(r["index"] for r in batch)
        return [dict(prompt_sha256=runner._prompt_hash(row["prompt_text"]), index=row["index"], rank=rank)
                for row in batch]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "_audit_batch", indexed_batch)
        patch.setattr(data, "train_worlds", lambda: [])
        opts = dict(tiny=False, return_timing=True)
        _, baseline = runner._audit(None, rows(AUDITS), "hegel", audit_batch_size=4, width_batch_size=4, **opts)
        _assert_geometry(baseline, AUDIT_GROUPS, (144, 144, 12, 112, 36, 24, 48), reference=True)
        assert sum(b["initial_groups"] for b in baseline.values()) == 520
        for counts in (TIMING_COUNTS, {"expired_t7": 25, "width_surrogate": 19}):
            results, timing = runner._audit(None, rows(counts), "hegel", **opts)
            assert list(results) == list(counts)
            for name, n in counts.items():
                assert [(rec["index"], rec["rank"]) for rec in results[name]] == [(i, i % 2) for i in range(n)]
            if counts == TIMING_COUNTS:
                _assert_geometry(timing, counts, (1,) * 7)
            else:
                assert timing["expired_t7"]["local_initial_sizes"] == [[12, 1], [12, 0]]
                assert timing["expired_t7"]["active_batch_sizes"] == [[12, 1], [12]]
                assert timing["width_surrogate"]["local_initial_sizes"] == [[8, 2], [8, 1]]
        for counts, sizes in ((dict.fromkeys(CONTROLS, 24), (1, 1, 1)), (CONTROLS, (12, 8, 16))):
            seen.clear()
            controls = _interleaved_controls(counts)
            results, timing = runner._audit(None, dict(regression_controls=controls), "hegel", **opts)
            _assert_geometry(timing, {"regression_controls:" + k: n for k, n in counts.items()}, sizes)
            assert [r["index"] for r in results["regression_controls"]] == list(range(len(controls)))
            for kind in counts:
                indices = [i for i, r in enumerate(controls) if r["kind"] == kind]
                assert seen[kind] == indices[rank::2]
                assert [results["regression_controls"][i]["rank"] for i in indices] == [0, 1] * (len(indices) // 2)


def _worker(rank, directory, root):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    import torch

    torch.set_num_threads(1)
    with neural_train.xpsr_distributed(rendezvous=(root / "gloo").as_uri()), pytest.MonkeyPatch.context() as patch:
        _deny_non_train(patch)
        assert torch.distributed.get_backend() == "gloo" and torch.distributed.get_world_size() == 2
        _gloo_audit_index_rehearsal(rank)
        opts = dict(datasets_dir=directory, out_dir=root, synthetic=True)
        terminal = {}
        dataset_path = data.c2c_dataset_path

        def guarded_path(directory, cell, name):
            if name in AUDITS:
                assert set(terminal) == set(CELLS), "hidden TRAIN file requested before joint terminal freeze"
            return dataset_path(directory, cell, name)

        patch.setattr(data, "c2c_dataset_path", guarded_path)
        canary_weights = {}
        for cell in CELLS:
            canary = runner.run_c2c_canary(cell=cell, **opts)
            _assert_fit(canary, 8)
            assert canary["repricing_passed"] and canary["audit_rows"] == 96
            assert protocol._passed_canary_checks(canary) and not protocol._has_legacy_r4_equivalence_fields(canary)
            assert canary["canary_replay_passed"] and canary["canary_replay_rows_compared"] == 96
            assert canary["canary_replay_mismatch_count"] == 0 and not canary["canary_replay_first_mismatches"]
            assert canary["canary_audit_integrity_errors"] == canary["canary_replay_full_command_truncations"] == 0
            assert canary["audit_seconds"] == canary["canary_replay_slower_seconds"] == max(
                canary["canary_replay_pass1_seconds"], canary["canary_replay_pass2_seconds"])
            assert canary["inference_config"] == protocol.C2C_INFERENCE_CONFIG
            for i in (1, 2):
                timing = canary[f"canary_replay_pass{i}_timing_breakdown"]
                _assert_geometry(timing, TIMING_COUNTS, (1,) * 7)
                assert canary[f"canary_replay_pass{i}_shape_histogram"] == runner._shape_histogram(timing)
            assert not list(root.glob("*train_progress*"))
            assert not (root / protocol.c2c_filename(cell, "train_last_step.json")).exists()
            canary_weights[cell] = canary["adapter_sha256"]
            if cell == "H":
                with pytest.raises(ValueError, match=CANARY_REQUIRED):
                    runner.run_c2c_train(cell="H", **opts)
        for cell in CELLS:
            train = runner.run_c2c_train(cell=cell, **opts)
            _assert_fit(train, 528)
            assert train["adapter_sha256"] != canary_weights[cell]
            terminal[cell] = train["adapter_sha256"]
            if cell == "H":
                with pytest.raises(ValueError, match="Wrong C2c terminal ledger"):
                    runner.run_c2c_train_audit(cell="H", **opts)
        for cell in CELLS:
            audit = runner.run_c2c_train_audit(cell=cell, **opts)
            _provenance(audit)
            assert audit["adapter_sha256"] == terminal[cell] and audit["terminal_pair"] == terminal
            assert audit["rows_seen"] == 4160 and audit["completed_updates"] == 528
            _assert_geometry(audit["audit_timing_breakdown"], AUDIT_GROUPS, (48, 48, 4, 56, 12, 8, 16))
            assert audit["audit_shape_histogram"] == runner._shape_histogram(audit["audit_timing_breakdown"])
            assert sum(b["initial_groups"] for b in audit["audit_timing_breakdown"].values()) == 192
            assert audit["screen"]["passed"] is True
            assert audit["scores"]["d2_twins"]["both_admitted"] == 576
            assert audit["scores"]["regression_controls"]["rebind_reuse"] == dict(count=96, hits=96)


def test_gloo_synthetic_two_rank_terminal_pair_and_receipts(certified, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    import torch

    torch.multiprocessing.spawn(_worker, nprocs=2, args=(certified.directory, tmp_path))
    result = runner.evaluate_c2c_pair(out_dir=tmp_path, synthetic=True)
    _provenance(result)
    assert result["pair_complete_for_prospective_dev_request"] is True
    for cell in CELLS:
        path = tmp_path / protocol.c2c_filename(cell, "gpu_hours.json")
        ledger = protocol.RouteCC2cLedger(path, cell=cell, synthetic=True)
        state = ledger.verify_no_overruns()
        meta = state["events"][0]["metadata"]
        canary = json.loads((tmp_path / protocol.c2c_filename(cell, "canary_receipt.json")).read_bytes())
        assert protocol.verify_c2c_receipt(canary, ledger.key_path)
        assert protocol._passed_canary_checks(meta) and not protocol._has_legacy_r4_equivalence_fields(meta)
        assert state["inference_config"] == protocol.C2C_INFERENCE_CONFIG
        for key in (*_replay_metadata(), "repricing_passed",
                    "train_admit_gpu_h_exact", "train_audit_admit_gpu_h_exact", "canary_admit_gpu_h_exact",
                    "total_admit_gpu_h_exact"):
            assert meta[key] == canary[key]
        snapshots, summary = _progress(tmp_path, cell)
        assert [s["step"] for s in snapshots] == [1, *range(16, 529, 16)]
        for point in snapshots:
            assert point["stage"] == "train" and point["cell"] == cell
            assert point["step"] == point["completed_updates"] <= point["target_updates"] == 528
            assert [r["rank"] for r in point["by_rank"]] == [0, 1]
            for r in point["by_rank"]:
                assert r["elapsed_since_fit_start"] >= r["step_seconds"] > 0 and r["sync_seconds_window"] > 0
                assert r["telemetry"]["samples_so_far"] == 0
        assert summary["cell"] == cell and summary["stage"] == "train" and summary["succeeded"] is True
        assert summary["completed_updates"] == summary["last_completed_update"] == summary["target_updates"] == 528
        assert summary["elapsed_seconds"] > 0 and summary["last_telemetry"] == [
            r["telemetry"] for r in snapshots[-1]["by_rank"]]
        assert summary["diagnostic_steps_completed"] == list(protocol.ROUTE_C_C2C_GRAD_DIAG_STEPS)
        assert [e["stage"] for e in state["events"]] == ["canary", "train", "train_audit"]
        assert state["total_gpu_h_actual"] == 0
        for stage in ("train", "train_audit"):
            receipt = json.loads((tmp_path / protocol.c2c_filename(cell, stage + "_receipt.json")).read_bytes())
            assert protocol.verify_c2c_receipt(receipt, ledger.key_path)
            assert receipt["inference_config"] == protocol.C2C_INFERENCE_CONFIG
            assert result["terminal_pair"][cell] == receipt["adapter_sha256"]
    for path in (tmp_path / protocol.c2c_filename("H", "train_audit_receipt.json"),
                 tmp_path / "models" / "G_c2c" / "xpsr96_adapter.json",
                 tmp_path / "models" / "H_c2c" / "adapter.pt"):
        original = path.read_bytes()
        path.write_bytes(original + b"!")
        with pytest.raises(ValueError):
            runner.evaluate_c2c_pair(out_dir=tmp_path, synthetic=True)
        path.write_bytes(original)
