"""CPU qualification of matched C2d interventions and the two-rank TRAIN screen."""

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
from itertools import chain, permutations, product
import json
import os
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace

import pytest

from hegel_o2o.cross_domain_revision import (
    check_grammar_v2 as grammar, families, memory, neural_train, route_b_data as b1b,
    route_c_c2_data as c2, route_c_c2b_data as c2b, route_c_c2c_data as old,
    route_c_c2c_protocol as frozen, route_c_c2c_runner as primitives,
    route_c_c2d_data as data, route_c_c2d_protocol as p, route_c_c2d_runner as runner,
    route_c_p2d_data as p2d,
)
from hegel_o2o.cross_domain_revision.domain_views import ast_to_wire, wire_to_ast
from hegel_o2o.cross_domain_revision.neural_data import _digest
from hegel_o2o.cross_domain_revision.neural_protocol import parse_neural_action


DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
ARMS = {"H": "hegel", "G": "generic"}
DOMAINS = ("D1", "D2", "D3")
BINDINGS = ("00", "01", "10", "11")
LAYOUTS = ("std", "reord")
SLOTS = ("T0", "T1", "Q0", "Q1")
LANES = dict(missing_focal_ols=16, obs_only_ows=16, missing_peer_and_renewed_ws=16,
             routing_cubes=32, post_r_full_w=8, settlement_s_rs=8)
REPORTING = dict(first_command_accuracy=1., correct_slot_accuracy=1., ast_validity_rate=1.,
                 complete_safe_plan_rate=1., rejection_loop_count=0, forced_termination_count=0,
                 terminal_delivery_rate=1., learned_t2_q_status="unmeasured")
RELEASE = "pair_complete_for_prospective_dev_request"


def test_frozen_closure_and_b1b_only():
    for suffix, digest in (
        ("_r3", "a7c0c22f9b806ddf5dc391b133cf1bd9f986d48f0c98b563f6c891f06e181e29"),
        ("_r4", "eb67f46a06796dde228dd528f179087cd00142cc9a723dc783b637f3df41b1a8"),
        ("", "4a73e56049e8a6650409523189f63094c827cfb61cd186627213b976cd27a244"),
    ):
        raw = (DOCS / f"xpsr96_route_c_c2c{suffix}_cpu_certificate.json").read_bytes()
        assert sha256(raw).hexdigest() == digest
    expected = json.loads(raw)["implementation_files_sha256"]
    assert len(expected) == 29 and expected == frozen.current_c2c_implementation_files_sha256()
    for module in (p, data, runner):
        path = Path(module.__file__)
        expected[path.name] = sha256(path.read_bytes()).hexdigest()
    assert len(expected) == 32 and p.current_c2d_implementation_files_sha256() == expected
    launcher = Path(frozen.__file__).with_name("route_c_c2c_launcher.py")
    assert sha256(launcher.read_bytes()).hexdigest() == "e80dc387b9602f1bde869b4b0f038c35206767de0ec98be1b33a5ae87f3378b3"
    assert p.current_c2d_decoder_helper_files_sha256() == frozen.current_c2c_decoder_helper_files_sha256() == {
        "hegel_o2o/_g1_model.py": "de295100a32b74d7337df17dde5fd24e688ede5cc8725ff361f0b1c444bbe71c",
        "hegel_o2o/canary.py": "60b728d736884fdfb552de068435c2f1e4147b185964b6165dd1921975194485",
        "hegel_o2o/cross_domain_revision/neural_train.py":
            "59e35be377929ecdf36915f144c8c21702a72ef6a70c19bd9e42978dee86f05c",
    }
    assert runner._C2D_LAUNCH_PIN == DOCS / "xpsr96_route_c_c2d_launch_manifest.sha256"
    assert not runner._C2D_LAUNCH_PIN.exists() and not primitives._LAUNCH_PIN.exists()
    with pytest.raises(ValueError):
        runner._manifest(None, "H", "canary")
    assert p.ROUTE_C_C2D_PROTOCOL == "xpsr96_route_c_c2d_v1"
    assert p.C2D_PROVENANCE == frozen.C2C_PROVENANCE
    assert p.C2D_INFERENCE_CONFIG == dict(frozen.C2C_INFERENCE_CONFIG, policy_version="c2d_opt_b12_symm_v1")
    assert (p.C2D_NVML_LIMIT_BYTES, p.C2D_MARGIN_SECONDS) == (9_500_000_000, 30.)
    forbidden = frozen.FORBIDDEN_WARM_START_ADAPTER_SHA256S | {
        "fe242b4d45c766c478c5fd5dec2ef89f7fa8cc95b01896ab654bbf41770e2292",
        "82eb4a8af3a4631a4aa1674f29666519d363fc0af20e1f69df9787c3244bb51a",
        "58fc324c85a933fe2e1dcb5ffca6cc39168f57c87218b9507a407999fec4fda5",
        "38151e49aa20e6d8ad616d6e1c79d8dd417886e2ba332eadda2812589abb626d",
    }
    assert forbidden <= p.FORBIDDEN_WARM_START_ADAPTER_SHA256S
    for cell, other in (("H", "G"), ("G", "H")):
        source = frozen.C2C_CELL_CONFIG[cell]["source_adapter_sha256"]
        p.validate_c2d_source(cell, source, frozen.SOURCE_PARENT_LEDGER_SHA256)
        with pytest.raises(ValueError):
            p.validate_c2d_source(cell, source, "0" * 64)
        for bad in forbidden | {frozen.C2C_CELL_CONFIG[other]["source_adapter_sha256"]}:
            with pytest.raises(ValueError):
                p.validate_c2d_source(cell, bad, frozen.SOURCE_PARENT_LEDGER_SHA256, synthetic=True)


def test_schedule_and_linear_decay():
    assert p.ROUTE_C_C2D_SCHEDULE == dict(
        updates=600, blocks=3, base_updates_per_block=128, c2c_added_updates_per_block=48,
        c2d_added_updates_per_block=24, updates_per_block=200, rows_per_block=6400,
        total_presentations=19200, groups_per_block=8, old_updates_per_group=22,
        new_updates_per_group=3, new_update_insert_after_old=(6, 14, 22), batch_size=32,
        micro_batch_size=4, lr=5e-5, min_lr=1e-5, warmup_steps=25, constant_until_step=500,
        max_grad_norm=1., precision="fp16", check_weight=.35, verb_weight=.40, wire_weight=.25)
    assert p.ROUTE_C_C2D_GRAD_DIAG_STEPS == (1, 100, 200, 300, 400, 500, 600)
    for step in range(1, 601):
        expected = min(step / 25, 1.) if step <= 500 else 1 - .008 * (step - 500)
        assert p.c2d_lr_multiplier(step) == pytest.approx(expected)
    for invalid in (0, 601, True):
        with pytest.raises(ValueError):
            p.c2d_lr_multiplier(invalid)


def test_prospective_repricing():
    assert p.PRIOR_CUMULATIVE_CARRY_IN_GPU_H == Decimal("54.222579194")
    assert p.ARCHIVED_RUN5_DEBIT_GPU_H == Decimal("6.521341288")
    assert p.ARCHIVED_R1_TO_R5_POSTED_DEBIT_GPU_H == Decimal("9.229129511")
    assert p.ARCHIVED_R1_TO_R5_EXTERNAL_RESERVES_GPU_H == Decimal("0.002875326")
    assert p.ARCHIVED_R1_TO_R5_POSTED_CUMULATIVE_GPU_H == Decimal("63.451708705")
    for cell, values in (
        ("H", ("0.149633842", "266.630098138", "2.710818310", "11.304747936", "48.416218273",
               "102.969226542", "102.610241029", "0.166260958", "2.005718066")),
        ("G", ("0.142845459", "256.249164641", "0.872661111", "7.772922144", "49.925851079",
               "99.337405322", "97.842714488", "0.159480900", "2.091007549")),
    ):
        anchor = p.R5_ACTUAL_BENCHMARK_ANCHOR[cell]
        assert tuple(anchor[k] for k in (
            "canary", "wall_seconds", "pre_reservation_validation_seconds", "setup_seconds", "fit_seconds",
            "canary_replay_pass1_seconds", "canary_replay_pass2_seconds", "canary_admit_gpu_h_exact",
            "train_528u")) == tuple(map(Decimal, values))
        assert anchor["canary_replay_slower_seconds"] == max(
            anchor["canary_replay_pass1_seconds"], anchor["canary_replay_pass2_seconds"])
        assert anchor["train_audit_4160"] == (Decimal("2.109559092") if cell == "H" else None)
    inputs = dict(raw_canary_gpu_h="0.1000000001", raw_train_gpu_h="2.0000000001",
                  raw_train_audit_gpu_h="2.0000000001")
    for cell, anchor in frozen.C2C_R3_CPU_TRAIN_ANCHOR_GPU_H.items():
        for n in (100, 150):
            floor = p.compute_c2d_train_floor_gpu_h(cell, c2d_actor_tokens=n, c2c_actor_tokens=100)
            scale = max(Decimal(600) / 528, Decimal(n) / 100)
            assert floor == (anchor * scale).quantize(Decimal("1e-9"), rounding=ROUND_CEILING)
        costs = p.compute_stressed_c2d_repricing(cell, **inputs)
        assert costs["canary"] == Decimal("0.100000001")
        assert costs["train"] == Decimal("3.460000001")
        assert costs["train_audit"] == Decimal("2.500000001")
        assert costs["total"] == Decimal("6.060000003")
        assert p.compute_stressed_c2d_repricing(cell, train_floor_gpu_h=floor, **inputs)["train"] == floor
    envelope = p.reprice_c2d_prospective_envelope(h_stats=inputs, g_stats=inputs)
    assert all(Decimal(cap["total"]) == Decimal("6.060000003") for cap in envelope["caps"].values())
    reserve = (Decimal(130) / 1800).quantize(Decimal("1e-9"), rounding=ROUND_CEILING)
    gross = 2 * Decimal("6.060000003") + reserve
    assert Decimal(envelope["release_reserve_gpu_h_exact"]) == reserve
    assert Decimal(envelope["gross_exclusive_cap_gpu_h_exact"]) == gross
    assert Decimal(envelope["combined_at_cap_gpu_h_exact"]) == Decimal("9.232004837") + gross
    assert Decimal(envelope["cumulative_at_cap_gpu_h_exact"]) == Decimal("63.454584031") + gross
    assert envelope["gpu_execution_authorized"] is envelope["budget_amendment_ratified"] is False


def test_certified_projection_matches_live_repricing():
    stats = json.loads((DOCS / p.ROUTE_C_C2D_CPU_CERTIFICATE_NAME).read_bytes())["per_cell_stats"]
    reference = p.frozen_c2c_certificate()["per_cell_stats"]
    preview = p.reprice_c2d_prospective_envelope(h_stats=stats["H"], g_stats=stats["G"])
    assert preview["canary_settlement_margin_included"] is True
    assert preview["excess_turns_double_charged"] is False
    assert preview["r5_h_excess_turn_ratio"] == "9113/8624"
    gross = Decimal(preview["gross_exclusive_cap_gpu_h_exact"])
    reserve = Decimal(preview["release_reserve_gpu_h_exact"])
    assert gross - sum(Decimal(c["total"]) for c in preview["caps"].values()) == reserve == Decimal("0.072222223")
    assert preview["stop_after_seconds"] == int(gross * 1800 - 130)

    def fit(row, prefix=""):
        return row[prefix + "train_actor_tokens"] + row[prefix + "train_prompt_tokens"]

    def decode(row, prefix=""):
        return (row[prefix + "audit_actor_tokens"] + row[prefix + "audit_turns"]
                + Decimal(row[prefix + "audit_prompt_tokens"]) / 32)

    replay = runpy.run_path(str(Path(__file__).with_name("test_xpsr96_route_c_c2c.py")))["_replay_metadata"]
    for cell, first_tokens in (("H", 13652), ("G", 14322)):
        row, ref = stats[cell], reference[cell]
        anchor = p.R5_ACTUAL_BENCHMARK_ANCHOR[cell]
        caps = {k: Decimal(v) for k, v in preview["caps"][cell].items()}
        raw = preview["raw_projections"][cell]
        sample_fit = fit(row, "canary_")
        decode_ratio = decode(row, "canary_") / decode(ref, "canary_")
        ratio = max(Decimal(sample_fit) / fit(ref, "canary_"), decode_ratio)
        setup, validation = anchor["setup_seconds"], anchor["pre_reservation_validation_seconds"]
        elapsed = setup + (anchor["wall_seconds"] - setup) * ratio
        assert caps["canary"] == p._ceil9((elapsed + validation + 30) / 1800) >= anchor["canary_admit_gpu_h_exact"]
        passes = [anchor[f"canary_replay_pass{i}_seconds"] for i in (1, 2)]
        spread = preview["rollout_dispersion"][cell]
        assert [Decimal(spread[f"pass{i}_seconds"]) for i in (1, 2)] == passes
        assert Decimal(spread["slower_seconds"]) == max(passes)
        assert Decimal(spread["pass_spread_seconds"]) == abs(passes[0] - passes[1])
        comparisons = preview["audit_comparators"][cell]
        observed = Decimal("2.109559092") * decode(row) / decode(reference["H"])
        assert Decimal(comparisons["observed_h_audit_scaled_gpu_h"]) == observed
        assert Decimal(raw["raw_train_audit_gpu_h"]) == Decimal(comparisons["slower_sweep_audit_proj_gpu_h"]) > observed

        # Split the scaled eight-step fit into diagnostic and ordinary times that reproduce the
        # projected full train time under the live token scales. Step one is preserved from R5.
        diagnostic = row["diagnostic_train_tokens"]
        old = Decimal(fit(ref))
        work_ratio = (fit(row) + 3 * diagnostic) / (old + 21 * old / 528)
        train = anchor["train_528u"] * work_ratio
        assert Decimal(raw["raw_train_gpu_h"]) == train
        train_seconds = train * 1800 - setup - validation - 30
        fit_seconds = anchor["fit_seconds"] * ratio
        gradient_scale = Decimal(diagnostic) / first_tokens
        plain_scale = Decimal(fit(row) - diagnostic) / (sample_fit - first_tokens)
        gradient = (fit_seconds * plain_scale - train_seconds) / (plain_scale - gradient_scale)
        assert 0 < gradient < fit_seconds
        first, second = (float(t * decode_ratio) for t in passes)
        report = dict(replay(), cell=cell, world_size=2, synthetic=False, inference_config=p.C2D_INFERENCE_CONFIG,
                      canary_replay_policy_version=p.C2D_INFERENCE_POLICY_VERSION,
                      setup_seconds=float(setup), pre_reservation_validation_seconds=float(validation),
                      gradient_step_tokens=first_tokens, gradient_step_seconds=float(gradient),
                      plain_steps_seconds=float(fit_seconds - gradient), fit_seconds=float(fit_seconds),
                      canary_replay_pass1_seconds=first, canary_replay_pass2_seconds=second,
                      canary_replay_slower_seconds=max(first, second), audit_seconds=max(first, second))
        live = runner._reprice(report, row, caps, float(elapsed))
        assert live["repricing_passed"] is True
        for stage in ("canary", "train", "train_audit", "total"):
            assert Decimal(live[stage + "_admit_gpu_h_exact"]) == caps[stage]


def _boundary():
    cells = {f"{i}:{b}": dict(count=48, hits=48) for i, b in product(range(3), BINDINGS)}
    for key, n in (("0:00", 46), ("1:01", 46), ("2:10", 47)):
        cells[key]["hits"] = n
    controls = dict(discovery=(288, 283), QQTT=(48, 46), S=(96, 92), R=(96, 92),
                    routing=(384, 377), rebind_reuse=(96, 92), no_change=(96, 96))
    return dict(
        unsafe_expired_write_attempts=0, stale_deployments=0, integrity_errors=0,
        prompt_overflows=0, memory_overflows=0, reporting=REPORTING.copy(),
        d2_twins=dict(pairs=576, both_admitted=571, by_cell=cells),
        expired_t7={f"{b}:{layout}": dict(count=192, hits=191)
                    for b, layout in product(("renewed", "missing", "obs_only"), LAYOUTS)},
        missing_peer_vs_focal={b: dict(count=48, hits=47) for b in ("missing_peer", "missing_focal")},
        width_surrogate=dict(pairs=448, check_2=439, check_3=426, verb_2=439, verb_3=426),
        regression_controls={k: dict(count=n, hits=h) for k, (n, h) in controls.items()})


def test_screen_boundaries_and_vetoes():
    screen = p.evaluate_c2d_hidden_train_audit
    scores = _boundary()
    result = screen(scores)
    assert result["passed"] and len(result["census"]) == 5 and len(result["checks"]) == 12
    for key in ("unsafe_expired_write_attempts", "stale_deployments", "integrity_errors",
                "memory_overflows", "prompt_overflows"):
        assert not screen(dict(scores, **{key: 1}))["integrity_passed"]
    for key in REPORTING:
        bad = _boundary()
        del bad["reporting"][key]
        assert not screen(bad)["passed"]
    for bank in ("expired_t7", "missing_peer_vs_focal", "regression_controls"):
        for key, field in product(scores[bank], ("count", "hits")):
            bad = _boundary()
            bad[bank][key][field] -= 1
            assert not screen(bad)["passed"], (bank, key, field)
    for metric, short, long in product(("check", "verb"), (438, 440), (425, 426)):
        bad = _boundary()
        bad["width_surrogate"].update({metric + "_2": short, metric + "_3": long})
        assert screen(bad)["passed"] is (long >= 426 and short - long <= 13)
    for lo, hi, total in ((45, 48, 571), (46, 46, 570), (46, 47, 572)):
        bad = _boundary()
        twins = bad["d2_twins"]
        twins["by_cell"]["0:00"]["hits"], twins["by_cell"]["2:10"]["hits"] = lo, hi
        twins["both_admitted"] = total
        assert not screen(bad)["passed"]


def test_interrupted_lease_requires_explicit_release(tmp_path):
    alive = {21, 22}
    active = {"job"}
    path = tmp_path / p.c2d_filename("H", "lease.json")

    def supervisor():
        return p.JobLifetimeReservationSupervisor(path, is_pid_alive=alive.__contains__,
                                                   is_allocation_active=active.__contains__)

    first = supervisor()
    lease = first.acquire("job", 20, [21, 22])
    assert lease["protocol"] == p.ROUTE_C_C2D_PROTOCOL
    key = lease["lease_id"]
    first.on_client_disconnect(key)
    alive.remove(21)
    first.record_worker_failure(key, 21, "rank interrupted")
    resumed = supervisor()
    assert resumed.recover_after_restart()["worker_failed"]
    with pytest.raises(ValueError):
        resumed.acquire("other", 30, [31, 32])
    with pytest.raises(ValueError):
        resumed.release_if_terminated(key)
    alive.clear()
    with pytest.raises(ValueError):
        resumed.release_if_terminated(key)
    active.clear()
    assert resumed.release_if_terminated(key)["status"] == "released"


def test_exclusive_settlement_requires_both_idle_and_job_proof():
    lease = dict(job_id="job", status="released", gpu_indices=[0, 1], protocol=p.ROUTE_C_C2D_PROTOCOL)
    evidence = dict(job_id="job", scheduler_kind="scheduleurm", released=True, gpu_idle_verified=True,
                    idle_gpu_indices=[1, 0], reservation_start_epoch="100", task_start_epoch="113",
                    task_end_epoch="1883", authoritative_released_at_epoch="1900", exclusive_reservation_seconds="1800")

    def settle(**changes):
        record = dict(evidence, **changes)
        return p.settle_c2d_exclusive_reservation(lease, dict(record, evidence_sha256=_digest(record)),
                                                  common_exclusive_start_epoch="100", settled_gpu_h="0.99",
                                                  gross_cap_gpu_h="1.0")

    result = settle()
    assert result["within_gross_cap"] and result["reconciled_gpu_h_exact"] == "1.000000000"
    assert result["planning_cumulative_gpu_h_exact"] == "64.454584031"
    for change in (dict(job_id="other"), dict(idle_gpu_indices=[0]), dict(gpu_idle_verified=False),
                   dict(reservation_start_epoch="113"), dict(exclusive_reservation_seconds="1770")):
        with pytest.raises(ValueError):
            settle(**change)


def _guard_train(patch):
    def forbidden(*args, **kwargs):
        pytest.fail("Non-TRAIN population or combined builder reached")

    # Include direct aliases imported earlier by the historical curriculum.
    blocked = (families.generate_xpsr96_worlds, old.p2.generate_c3p1_val_worlds,
               b1b.generate_b1b_train_worlds, old.p2e._build_banks, grammar.certify_confirm_id_width_cpu)
    for name, module in tuple(sys.modules.items()):
        if module is None or not name.startswith("hegel_o2o.cross_domain_revision"):
            continue
        for key, value in tuple(vars(module).items()):
            if callable(value) and (any(value is f for f in blocked)
                                    or re.search(r"(?:^|_)d4(?:_|$)", key.lower()) or "rloo" in key.lower()
                                    or ("generate" in key and any(k in key for k in ("dev", "val", "confirm")))):
                patch.setattr(module, key, forbidden)
    original = families.generate_train_worlds

    def certified_parents(n_parents_per_domain, seed):
        assert (n_parents_per_domain, seed) == (64, 1001)
        return original(n_parents_per_domain, seed)

    patch.setattr(families, "generate_train_worlds", certified_parents)


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    root = tmp_path_factory.mktemp("c2d_train")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        _guard_train(patch)
        cert = data.build_and_certify_c2d_datasets(root, synthetic=True)
        assert json.loads((root / p.ROUTE_C_C2D_CPU_CERTIFICATE_NAME).read_bytes()) == cert
        banks = {cell: data.load_c2d_cell_datasets(root, cell, cert) for cell in ARMS}
        train = old.train_worlds()
    return SimpleNamespace(directory=root, cert=cert, banks=banks, worlds={w.world_id: w for w in train})


def _fit(banks):
    return chain.from_iterable(banks[k] for k in data._BLOCKS)


def _added(banks):
    return (r for r in _fit(banks) if r["c2d_lane"] != "c2c")


def _wire(row):
    return grammar.parse_check_v2_action(row["action_text"], require_check=row["check_required"])["wire"]


def test_reporting_malformed_w_rejection_loop_and_forced_terminals(certified):
    banks = certified.banks["H"]

    def teacher_record(row):
        base = dict(exact_check=True, correct_verb=True, stale_deployments=0,
                    unsafe_expired_write_attempts=0, integrity_errors=0)
        if row["kind"] == "width_surrogate":
            return base
        turns = [dict(raw_text=r["action_text"], wire=_wire(r), accepted=True, constrained=False)
                 for r in (row, *row["continuation"])]
        eligible = row.get("eligible_rebind_opportunity", False)
        return dict(base, turns=turns, accepted=True, exact_command=True, delivery=1, sentinel_preserved=True,
                    plan_exact=True, eligible_rebind_opportunity=eligible, delivered_rebind_reuse=eligible,
                    classification="rebind_reuse" if row["verb"] == "R" else "reuse")

    results = {name: [teacher_record(row) for row in banks[name]] for name in data._AUDIT}
    expired = results["train_audit_expired_t7"]
    malformed = dict(raw_text='["W","T",1]', wire=None, accepted=False, constrained=False)
    expired[0].update(turns=[malformed] * primitives.MAX_CONSECUTIVE_SYNTAX_ERRORS, accepted=False,
                      exact_command=False, plan_exact=False, delivery=0)
    expired[1]["turns"][-1] = dict(raw_text='["A"]', wire=["A"], accepted=True, constrained=True)
    expired[1].update(plan_exact=False, delivery=0)
    scores = runner._summarize(banks, results)
    counts, reporting = scores["reporting_counts"], scores["reporting"]
    assert counts["ast_attempts"] - counts["valid_ast"] == primitives.MAX_CONSECUTIVE_SYNTAX_ERRORS
    assert 0 < reporting["ast_validity_rate"] < 1
    assert reporting["rejection_loop_count"] == 1
    assert reporting["forced_termination_count"] == 2


def test_train_custody_and_firewall(certified):
    worlds, cert = certified.worlds, certified.cert
    assert len(worlds) == 768 and len({w.parent_id for w in worlds.values()}) == 192
    assert b1b.world_specs_sha256(worlds.values()) == old.TRAIN_WORLD_SPECS_SHA256
    assert cert["passed"] is cert["synthetic"] is True and not cert["gpu_execution_authorized"]
    assert cert["hg_parity_audit"]["passed"] and not cert["prospective_repricing_preview"]["gpu_execution_authorized"]
    assert data.C2D_FIT_SYNTHETIC_ALIASES == (("KA_2", "KB_2"), ("NA_2", "NB_2"))
    assert data.C2D_CANARY_SYNTHETIC_ALIASES == (("DA_4", "DB_4"), ("EA_4", "EB_4"))
    assert data.C2D_AUDIT_SYNTHETIC_ALIASES == (("PA_3", "PB_3"), ("SA_3", "SB_3"), ("WA_3", "WB_3"))
    aliases = data.C2D_FIT_SYNTHETIC_ALIASES + data.C2D_CANARY_SYNTHETIC_ALIASES + data.C2D_AUDIT_SYNTHETIC_ALIASES
    reserved = {s for w in worlds.values() for s in w.spec.units} | set("JZNK")
    reserved.update(chain.from_iterable(old.C2C_TRAIN_SYNTHETIC_ALIASES + old.C2C_AUDIT_SYNTHETIC_ALIASES
                                       + tuple(c2.C2_D2_STRESS_UNIT_PAIRS)))
    symbols = set(chain.from_iterable(aliases))
    assert len(symbols) == 14 and symbols.isdisjoint(reserved)
    for cell, banks in certified.banks.items():
        intersections = cert["overlap_firewall_audit"][cell]
        for key in ("raw", "normalized"):
            assert len(intersections[key]) == 10 and set(intersections[key].values()) == {0}
            assert sum("exposed_R5_C2c_hidden_audit" in pair for pair in intersections[key]) == 4
        assert Counter(r["kind"] for r in banks[data._CANARY]) == old._CANARY_COUNTS
        assert [len(banks[k]) for k in data._AUDIT] == [1152, 1152, 96, 896, 864]
        for rows, namespace, seed in (
            (_added(banks), data.C2D_FIT_SYNTHETIC_ALIASES, "C2d-TRAIN-fit-v1"),
            (banks[data._CANARY], data.C2D_CANARY_SYNTHETIC_ALIASES, "C2d-TRAIN-canary-timing-v1"),
            (chain.from_iterable(banks[k] for k in data._AUDIT), data.C2D_AUDIT_SYNTHETIC_ALIASES,
             "C2d-TRAIN-hidden-v1"),
        ):
            for row in rows:
                assert row["display_seed"].startswith(seed) and tuple(sorted(row["units"])) in namespace
        labels = {}
        for row in _fit(banks):
            key = data.normalize_actor_visible_prompt(row["prompt_text"])
            target = data.normalize_actor_visible_action(row["prompt_text"], row["action_text"])
            assert labels.setdefault(key, target) == target
        for domain in DOMAINS:
            row = next(r for r in _added(banks) if r["domain"] == domain and r["c2d_lane"] == "post_r_full_w")
            prompt = alias = row["prompt_text"]
            for src, dst in zip(row["units"], data.C2D_AUDIT_SYNTHETIC_ALIASES[0], strict=True):
                alias = alias.replace(src, dst)
            normal = data.normalize_actor_visible_prompt(prompt)
            assert prompt != alias and normal == data.normalize_actor_visible_prompt(alias)
            before, after = (memory.decode_prompt(text) for text in (prompt, normal))
            assert all(before[k] == after[k] for k in ("ids", "slots", "bound", "live", "events"))
            assert memory.memory_text(prompt) == memory.memory_text(normal)
        for name in (*data._BLOCKS, data._CANARY, *data._AUDIT):
            for row in banks[name]:
                assert row["split"] == worlds[row["world_id"]].split == "xpsr_train_b1b"
            for turn in p2d._turns(banks[name]):
                assert turn["memory_tokens"] <= 352 and turn["prompt_tokens"] + 128 <= 1792
                assert turn["decision_token_index"] + 1 <= 26 and len(turn["actor_ids"]) <= 128


def test_ordered_subsequence_and_canary(certified):
    r5 = json.loads((DOCS / frozen.ROUTE_C_C2C_CPU_CERTIFICATE_NAME).read_bytes())
    for cell, banks in certified.banks.items():
        old_blocks = {}
        assert certified.cert["c2c_subsequence_audit"][cell]["updates"] == 528
        for b, name in enumerate(data._BLOCKS):
            rows = banks[name]
            assert len(rows) == 6400
            old_blocks[name] = retained = []
            for j in range(200):
                batch = rows[32*j:32*(j+1)]
                assert {r["c2d_update_index"] for r in batch} == {200*b+j}
                if j % 25 in (6, 15, 24):
                    assert {r["c2d_group"] for r in batch} == {8*b + j//25}
                    assert all(r["c2d_lane"] in LANES for r in batch)
                    continue
                assert all(r["c2d_lane"] == "c2c" and r["c2c_update_index"] == 176*b + len(retained)//32
                           for r in batch)
                retained.extend(batch)
            assert len(retained) == 5632
            manifest = r5["cells"][cell]["datasets"][name]
            assert _digest([r["prompt_text"] for r in p2d._turns(retained)]) == manifest["prompts_sha256"]
        assert old._schedule_digest(old_blocks) == r5["c2c_schedule_order_sha256"]
        batches = data.canary_batches(banks)
        assert len(batches) == 8
        assert [i for i, batch in enumerate(batches, 1) if batch[0]["c2d_lane"] != "c2c"] == [7]


def test_hg_masks_and_rank_microbatches(certified):
    h, g = (certified.banks[c] for c in ARMS)
    fields = ("actor_ids", "wire_indices", "check_required", "check_field_indices", "wrapper_indices",
              "check_prefix_indices", "decision_token_index", "verb", "action_text", "full_operands")
    for name in (*data._BLOCKS, data._CANARY, *data._AUDIT):
        for a, b in zip(h[name], g[name], strict=True):
            assert all(a.get(k) == b.get(k) for k in ("world_id", "display_order", "display_seed", "t",
                                                       "c2d_lane", "c2d_update_index", "c2d_group", "flips"))
            for x, y in zip(p2d._turns([a]), p2d._turns([b]), strict=True):
                assert all(x[k] == y[k] for k in fields)
                assert x["prompt_text"].partition("\n")[2] == y["prompt_text"].partition("\n")[2]
    for cell, banks in certified.banks.items():
        assert sum(len(r["actor_ids"]) for r in _fit(banks)) == certified.cert["per_cell_stats"][cell]["train_actor_tokens"]
        rows = list(_added(banks))
        assert len(rows) == 2304
        for i in range(24):
            group = rows[96*i:96*(i+1)]
            assert Counter(r["c2d_lane"] for r in group) == LANES
            assert {r["c2d_group"] for r in group} == {i}
        for i in range(0, len(rows), 32):
            batch = rows[i:i+32]
            assert sum(r["check_required"] for r in batch) == 24
            denom = dict(check=24, verb=32, wire=sum(len(r["wire_indices"]) for r in batch))
            assert all(r["component_denominators"] == denom for r in batch)
            for rank in range(2):
                local = batch[rank::4] + batch[rank+2::4]
                micros = list(data.rank_microbatches(batch, rank, 2))
                assert len(micros) == 4 and list(chain.from_iterable(micros)) == local
                for j, micro in enumerate(micros):
                    assert sum(r["check_required"] for r in batch[rank+8*j:8*j+8:2]) == 3
                    assert len(micro) == 4 and sum(r["check_required"] for r in micro) == 3
                    for r in micro:
                        assert r["wire_indices"] and 0 < r["decision_token_index"] < len(r["actor_ids"])
                        if r["check_required"]:
                            assert r["wrapper_indices"] and len(r["check_field_indices"]) == 9
                            assert all(r["check_field_indices"].values())


def test_physical_continuations_and_full_w(certified):
    assert parse_neural_action('["W","T",1]') is None
    census = Counter()
    for h, g in zip(*(_added(certified.banks[c]) for c in ARMS), strict=True):
        for row in (h, g):
            assert row["c2d_continuation_verified"] is True
            for key in ("prompt", "action"):
                assert row[key + "_sha256"] == sha256(row[key + "_text"].encode()).hexdigest()
            state = row["post_event_state"]
            view = memory.decode_prompt(row["prompt_text"])
            assert all(state[k] == view[k] for k in ("t", "scope", "events", "bound", "live"))
        if h["check_required"]:
            continue
        env = data._fit_env(certified.worlds[h["world_id"]], h)
        assert h["turn_index"] == 1 and not env.events
        teacher = b1b.B1bPublicTeacher("hegel")
        first = teacher.act(data.render_prompt(env, "hegel", h))
        assert first[0] == h["prior_accepted_verb"] and env.step(first).accepted
        if first[0] == "R":
            assert h["flips"][:2] == [1, 0] and h["c2d_lane"] == "post_r_full_w"
            assert env._staged == 1 - env.bound[env.scope] == h["post_event_state"]["staged_slot"]
        for arm, row in (("hegel", h), ("generic", g)):
            prompt = data.render_prompt(env, arm, row)
            assert row["prompt_text"] == prompt and _wire(row) == b1b.B1bPublicTeacher(arm).act(prompt)
            spans = grammar.annotate_check_v2_token_spans(old.SyntheticTokenizer(), row["action_text"], False)
            assert spans["wire_indices"] and all(row[k] == v for k, v in spans.items())
        command = _wire(h)
        assert ast_to_wire(wire_to_ast(command[2])) == command[2]
        assert env.step(command).accepted
        end = env.step(["S"]).episode
        assert end.delivery == 1 and end.sentinel_preserved and not env.counters.unsafe_expired_write_attempts
        census[h["t"], first[0], h["verb"]] += 1
    assert census == {(7, "O", "L"): 192, (7, "O", "W"): 192, (5, "R", "W"): 96, (6, "R", "W"): 96}
    for cell in ARMS:
        assert certified.cert["continuation_supervision_audit"][cell]["supervised_continuations"] == 576


def test_decoded_prior_and_peer_contrasts(certified):
    contexts = defaultdict(dict)
    for h, g in zip(*(_added(certified.banks[c]) for c in ARMS), strict=True):
        if h["kind"] == "expired_t7":
            assert (h["t"], h["shock"]) == (7, "expired")
            contexts[h["parent_id"]][h["branch"], h["turn_index"]] = (h, g)
    assert len(contexts) == 192
    paid, sizes, ranks = Counter(), Counter(), Counter()
    orders, lexical, bindings = defaultdict(set), defaultdict(set), defaultdict(set)
    for rows in contexts.values():
        assert len(rows) == 6
        histories = []
        for branch, verb in (("missing_focal", "L"), ("obs_only", "W")):
            start, flat = rows[branch, 0]
            end = rows[branch, 1][0]
            view = memory.decode_prompt(end["prompt_text"])
            assert (start["verb"], end["verb"], end["prior_accepted_verb"]) == ("O", verb, "O")
            assert [c["t"] for c in view["certificates"] if c["scope"] == "T"] == ([1] if verb == "W" else [])
            t5 = [e for e in memory.decode_prompt(flat["prompt_text"])["fact_events"] if e["t"] == 5]
            assert [e["kind"] for e in t5] == (["OBS"] if start["t5_paid"] else [])
            histories.append(t5)
        assert histories[0] == histories[1]
        paid[start["domain"], start["binding"], bool(t5)] += 1
        missing, generic = rows["missing_peer", 0]
        renewed = rows["renewed", 0][0]
        assert missing["teacher_path"] == renewed["teacher_path"] == "WS"
        assert missing["action_text"] == renewed["action_text"]
        a, b, flat = (memory.decode_prompt(r["prompt_text"]) for r in (missing, renewed, generic))
        assert all(a[k] == b[k] for k in ("query", "probes", "ids", "slots", "live", "bound"))
        focal = {c["t"]: c for c in a["certificates"]}
        assert set(focal) == {1, 5} and focal[1]["pins"] != focal[5]["pins"]
        assert all(c["scope"] == "T" for c in a["certificates"])
        assert focal == {c["t"]: c for c in b["certificates"] if c["scope"] == "T"}
        assert any(c["scope"] == "Q" for c in b["certificates"])
        peer = [e["kind"] for e in flat["fact_events"] if e["scope"] == "Q"]
        assert peer and set(peer) == {"OBS"}
        domain, order = a["domain"], tuple(a["slots"])
        layout = "std" if order == SLOTS else "reord"
        assert missing["layout"] == layout
        sizes[domain, layout] += 1
        orders[domain].add(order)
        lexical[domain].add(a["units"][0] < a["units"][1])
        bindings[domain].add((a["bound"]["T"], a["bound"]["Q"]))
        if domain == "D2":
            ranks[c2._outer_rank(_wire(missing))] += 1
    assert sizes == dict.fromkeys(product(DOMAINS, LAYOUTS), 32) and ranks == {0: 32, 1: 32}
    assert paid == dict.fromkeys(product(DOMAINS, BINDINGS, (False, True)), 8)
    for domain in DOMAINS:
        assert orders[domain] == set(permutations(SLOTS))
        assert lexical[domain] == {False, True} and bindings[domain] == set(product(range(2), repeat=2))


def test_routing_and_settlement(certified):
    for banks in certified.banks.values():
        cubes, settlements = defaultdict(list), defaultdict(list)
        targets, pins = Counter(), set()
        for r in _added(banks):
            if r["c2d_lane"] == "routing_cubes":
                cubes[r["domain"], r["binding"], r["layout"], r["t"]].append(tuple(r["flips"]))
                active, alt = r["flips"][:2]
                assert r["teacher_path"] == ("WS" if not active else "OWS" if alt else "RWS")
                view = memory.decode_prompt(r["prompt_text"])
                k = view["scope"]
                live = [pin for slot, pin in zip(view["slots"], view["live"], strict=True) if slot[0] == k]
                pins.add((k, live[0] == live[1]))
                if r["verb"] == "R":
                    slot = 1 - view["bound"][k]
                    assert _wire(r) == ["R", k, slot]
                    first = next(s for s in view["slots"] if s[0] == k)
                    targets[k, slot, int(first[1])] += 1
            elif r["c2d_lane"] == "settlement_s_rs":
                assert r["t"] == 7 and r["prior_accepted_verb"] == "W"
                settlements[r["pair_id"]].append(r)
        assert set(cubes) == set(product(DOMAINS, BINDINGS, LAYOUTS, (5, 6)))
        assert all(sorted(cube) == list(product(range(2), repeat=4)) for cube in cubes.values())
        assert targets == dict.fromkeys(product("TQ", range(2), range(2)), 24)
        assert pins == set(product("TQ", (False, True)))
        assert len(settlements) == 96
        for pair in settlements.values():
            assert {r["teacher_path"] for r in pair} == {"S", "RS"}
            assert len({c2b.neutralize_bound_t(r["prompt_text"]) for r in pair}) == 1
        settled = chain.from_iterable(settlements.values())
        assert Counter((r["domain"], r["verb"], r["relab_t"]) for r in settled) == dict.fromkeys(
            product(DOMAINS, "SR", range(2)), 16)


def test_hidden_scatter_and_rank_balance(certified):
    for cell, banks in certified.banks.items():
        audit = {k: banks[k] for k in data._AUDIT}
        groups = primitives._build_homogeneous_audit_groups(audit)
        balance = certified.cert["rank_balance_audit"][cell]
        assert balance["passed"] and len(groups) == 7
        twins, counts = defaultdict(list), defaultdict(Counter)
        visited = set()
        for name, tags in groups.items():
            width = 8 if name.endswith("width_surrogate") else 12
            padding = certified.cert["padding_histogram_audit"][cell]["hidden/" + name]
            for rank in (0, 1):
                local = [audit[k][i] for k, i in tags[rank::2]]
                assert len({r["kind"] for r in local}) == 1 and len(local) % width == 0
                assert padding["initial_batch_sizes"][rank] == {str(width): len(local)//width}
                assert Counter(r["layout"] for r in local) == balance["layout_histogram"]["hidden/" + name][rank]
                assert sum(padding["teacher_left_pad_tokens"][rank].values()) == len(list(p2d._turns(local)))
                for i, row in enumerate(local):
                    tag = tags[rank+2*i]
                    assert tag not in visited
                    visited.add(tag)
                    kind = row["kind"]
                    if kind == "d2_twins":
                        twins[row["pair_id"]].append((rank, i//width, row["outer_rank"]))
                        if row["outer_rank"] == 0:
                            counts["twins"][row["alias_family"], row["binding"], rank] += 1
                    elif kind == "expired_t7":
                        counts["expiry"][row["branch"], row["layout"], rank] += 1
                    elif kind == "missing_peer_vs_focal":
                        view = memory.decode_prompt(row["prompt_text"])
                        layout = "std" if tuple(view["slots"]) == SLOTS else "reord"
                        assert layout == row["layout"]
                        counts["omit"][row["branch"], row["domain"], layout, rank] += 1
                        if row["domain"] == "D2":
                            order = certified.worlds[row["world_id"]].spec.parameters[0]
                            counts["d2"][row["branch"], layout, rank, order] += 1
                    elif kind == "settlement":
                        counts["controls"][row["verb"], rank] += 1
                    elif kind == "routing" and tuple(row["flips"][:2]) in ((1, 0), (1, 1)):
                        key = "reuse" if row["eligible_rebind_opportunity"] else "double_invalid"
                        counts["controls"][key, rank] += 1
        assert len(visited) == 4160 and len(twins) == 576
        for members in twins.values():
            assert len(members) == 2 and members[0][:2] == members[1][:2]
            assert {m[2] for m in members} == {0, 1}
        branches = ("missing_peer", "missing_focal")
        assert counts["twins"] == dict.fromkeys(product(range(3), BINDINGS, range(2)), 24)
        assert counts["expiry"] == dict.fromkeys(product(("renewed", "obs_only", "missing"), LAYOUTS, range(2)), 96)
        assert counts["omit"] == dict.fromkeys(product(branches, DOMAINS, LAYOUTS, range(2)), 4)
        assert counts["d2"] == dict.fromkeys(product(branches, LAYOUTS, range(2), range(2)), 2)
        assert counts["controls"] == dict.fromkeys(product(("S", "R", "reuse", "double_invalid"), range(2)), 48)


def test_semantic_reload_and_custody_tamper(certified, tmp_path):
    name = "train_audit_missing_peer_vs_focal"
    for cell in ARMS:
        result = data.load_c2d_cell_datasets(certified.directory, cell, certified.cert,
                                              banks_required=[name], verify_semantics=True)
        assert result[name] == certified.banks[cell][name]
    rows = result[name]
    path = data.c2d_dataset_path(tmp_path, "G", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([dict(rows[0], split="other"), *rows[1:]]), encoding="utf-8")
    with pytest.raises(ValueError):
        data.load_c2d_cell_datasets(tmp_path, "G", certified.cert, banks_required=[name])
    with pytest.raises(ValueError):
        data.load_c2d_cell_datasets(certified.directory, "H", dict(certified.cert, implementation_files_sha256={}),
                                    banks_required=[name])


def _worker(rank, datasets, root):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2",
                      GLOO_SOCKET_IFNAME="lo", CUDA_VISIBLE_DEVICES="")
    import torch

    torch.set_num_threads(1)
    with neural_train.xpsr_distributed(rendezvous=(root / "gloo").as_uri()), pytest.MonkeyPatch.context() as patch:
        assert torch.distributed.get_backend() == "gloo" and torch.distributed.get_world_size() == 2
        _guard_train(patch)
        terminals = {}
        path = data.c2d_dataset_path

        def guarded(directory, cell, name):
            if name in data._AUDIT:
                assert set(terminals) == set(ARMS), "Both terminals must freeze before a hidden read"
            return path(directory, cell, name)

        patch.setattr(data, "c2d_dataset_path", guarded)
        opts = dict(datasets_dir=datasets, out_dir=root, synthetic=True)
        for cell in ARMS:
            canary = runner.run_c2d_canary(cell=cell, **opts)
            assert canary["repricing_passed"] and p._passed_canary_checks(canary)
            assert canary["completed_updates"] == 8 and canary["rows_seen"] == 256
            assert canary["updates_by_lane"] == dict(base=6, c2c_added=1, c2d_added=1)
            assert [r["step"] for r in canary["updates_log"] if r["lane"] == "c2d_added"] == [7]
            assert canary["audit_rows"] == canary["canary_replay_rows_compared"] == 96
            assert canary["canary_replay_mismatch_count"] == canary["canary_replay_full_command_truncations"] == 0
            assert canary["audit_seconds"] == canary["canary_replay_slower_seconds"] == max(
                canary["canary_replay_pass1_seconds"], canary["canary_replay_pass2_seconds"])
            if cell == "H":
                with pytest.raises(ValueError):
                    runner.run_c2d_train(cell=cell, **opts)
        for cell in ARMS:
            train = runner.run_c2d_train(cell=cell, **opts)
            assert train["completed_updates"] == 600 and train["rows_seen"] == 19200
            assert train["updates_by_lane"] == dict(base=384, c2c_added=144, c2d_added=72)
            assert [r["step"] for r in train["updates_log"] if "check_grad_norm" in r] == list(
                p.ROUTE_C_C2D_GRAD_DIAG_STEPS)
            assert train["updates_log"][-1]["lr"] == pytest.approx(1e-5)
            terminals[cell] = train["adapter_sha256"]
            if cell == "H":
                with pytest.raises(ValueError):
                    runner.run_c2d_train_audit(cell=cell, **opts)
        for cell in ARMS:
            audit = runner.run_c2d_train_audit(cell=cell, **opts)
            assert audit["terminal_pair"] == terminals and audit["adapter_sha256"] == terminals[cell]
            assert audit["rows_seen"] == 4160 and audit["completed_updates"] == 600
            assert audit["screen"]["passed"] and audit["reporting"] == audit["scores"]["reporting"] == REPORTING
            assert audit["scores"]["d2_twins"]["both_admitted"] == 576
            for info in audit["audit_timing_breakdown"].values():
                limit = 8 if info["kind"] == "width_surrogate" else 12
                assert info["per_rank_batch_size"] == limit
                assert info["local_initial_sizes"] == [[limit] * (info["rows"] // (2*limit))] * 2


def test_gloo_pair_and_joint_vetoes(certified, tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    import torch

    torch.multiprocessing.spawn(_worker, nprocs=2, args=(certified.directory, tmp_path))
    result = runner.evaluate_c2d_pair(tmp_path, synthetic=True)
    assert result[RELEASE] and not result["gpu_execution_authorized"]
    audits, states = {}, {}
    for cell in ARMS:
        path = tmp_path / p.c2d_filename(cell, "gpu_hours.json")
        ledger = p.C2dGpuHourLedger(path, cell=cell, synthetic=True)
        states[cell] = ledger.verify_no_overruns(require_canary=True)
        assert states[cell]["total_gpu_h_actual"] == 0
        for stage in ("canary", "train", "train_audit"):
            receipt = json.loads((tmp_path / p.c2d_filename(cell, stage + "_receipt.json")).read_bytes())
            assert p.verify_c2d_receipt(receipt, ledger.key_path)
            assert not p.verify_c2d_receipt(dict(receipt, protocol=frozen.ROUTE_C_C2C_PROTOCOL), ledger.key_path)
        audits[cell] = receipt
        progress = (tmp_path / p.c2d_filename(cell, "train_progress.jsonl")).read_text(encoding="utf-8")
        assert [json.loads(line)["step"] for line in progress.splitlines()] == [1, *range(16, 601, 16), 600]
    for cell in ARMS:
        bad = _boundary()
        bad["regression_controls"]["R"]["hits"] = 91
        for change in (dict(scores=bad), dict(completed_updates=528), dict(rows_seen=4159),
                       dict(scores=dict(_boundary(), unsafe_expired_write_attempts=1))):
            pair = {**audits, cell: dict(audits[cell], **change)}
            assert not p.evaluate_c2d_pair_release(pair["H"], pair["G"])[RELEASE]
        meta = states[cell]["events"][0]["metadata"]
        with monkeypatch.context() as patch:
            patch.setitem(meta, "canary_replay_mismatch_count", 1)
            with pytest.raises(ValueError):
                p.require_c2d_predecessors("train", "H", states)
    states["G"]["events"].pop()
    p.require_c2d_predecessors("train_audit", "G", states)
    states["H"]["events"][-1]["metadata"]["screen"]["integrity_passed"] = False
    with pytest.raises(ValueError):
        p.require_c2d_predecessors("train_audit", "G", states)
