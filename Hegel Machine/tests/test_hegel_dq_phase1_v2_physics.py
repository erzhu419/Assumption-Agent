"""Phase 1 v2 contracts for the physical bank, solve counters and unopened archives."""

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_machine.hegel_dq import v2_external_seal as seal
from hegel_machine.hegel_dq import v2_pybamm_bank as bank_module
from hegel_machine.hegel_dq import v2_upstream_renewal as renewal


@pytest.fixture(scope="module")
def bank():
    # Exercise every model on every test run, even on hosts with a populated
    # shared cache. Keep the shared bank untouched by round-trip/corruption tests.
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(bank_module, "CACHE_DIR", Path(directory))
        yield bank_module.build_or_load_pybamm_v2_dev_bank(force_rebuild=True)


def _grid(row):
    return row["temperature_k"], row["rate_c"], row["initial_soc"]


def _regime(bank, number):
    return [r for r in bank["trajectories"] if r["regime"] == bank_module.REGIMES[number]]


def _complex(values):
    x, y = np.asarray(values).T
    return x + 1j * y


def test_deterministic_disk_cache_and_checksum(bank, monkeypatch):
    root = bank_module.CACHE_DIR
    path = root / "dev_v2_bank.npz"
    manifest = json.loads((root / "dev_v2_manifest.json").read_text())
    assert manifest["npz_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["summary"] == bank_module.summarize_pybamm_v2_bank(bank)

    def no_pool(*args, **kwargs):
        pytest.fail("The cache hit attempted to run a physical solver")

    monkeypatch.setattr(bank_module, "ProcessPoolExecutor", no_pool)
    assert bank_module.build_or_load_pybamm_v2_dev_bank() == bank
    with TemporaryDirectory() as other:
        monkeypatch.setattr(bank_module, "CACHE_DIR", Path(other))
        bank_module._write_cache(bank, manifest["fingerprint"])
        duplicate = Path(other) / path.name
        assert duplicate.read_bytes() == path.read_bytes()
        duplicate.write_bytes(b"truncated")
        with pytest.raises(ValueError, match="integrity"):
            bank_module.build_or_load_pybamm_v2_dev_bank()


def test_crossed_grid_and_transparent_solver_yields(bank):
    assert bank["pybamm_version"] == "26.12.0.0"
    assert bank["parameter_set"] == "OKane2022"
    grid = set(product((288.15, 298.15, 308.15), (0.25, 0.75, 1.2), (0.4, 0.65)))
    runs = bank["physical_runs"]
    assert len(runs) == len({r["physical_state_hash"] for r in runs}) == 14 * len(grid)
    assert all(r["options"]["heat of mixing"] == "false" for r in runs)
    for model in {r["model"] for r in runs}:
        assert {_grid(r) for r in runs if r["model"] == model} == grid
    summary = bank_module.summarize_pybamm_v2_bank(bank)
    json.dumps(summary, allow_nan=False)
    counts = summary["solver_yield"]
    assert counts["failed"] == 0
    assert counts["early_termination"] > 0
    assert counts["attempted"] == counts["converged"] + counts["early_termination"]
    assert counts["feasible_yield"] == counts["converged"] / len(runs)
    for i, multiplicity in enumerate((5, 4, 1, 9, 4, 1, 2, 2)):
        rows = _regime(bank, i)
        assert Counter(map(_grid, rows)) == dict.fromkeys(grid, multiplicity)
        assert summary["regime_counts"][bank_module.REGIMES[i]] == len(rows)
    for r in runs:
        events = [s for s in r["solver_log"] if s["termination"].startswith("event:")]
        assert bool(events) == (r["status"] == "early_termination")
        assert all(s["elapsed_s"] < s["requested_s"] for s in events)
        assert all(s.get("handoff_error", 0) < 1e-9 for s in r["solver_log"])


def test_failed_model_keeps_all_attempts(monkeypatch):
    def fail(*args):
        raise RuntimeError("test convergence failure")

    monkeypatch.setattr(bank_module, "_build", fail)
    pb = SimpleNamespace(SolverError=ValueError)
    rows = bank_module._run_grid_point(pb, bank_module._MODELS[0], 288.15, 0.65)
    assert {r["rate_c"] for r in rows} == {0.25, 0.75, 1.2}
    assert all(r["status"] == "failed" and "convergence failure" in r["error"] for r in rows)


def test_forward_only_branches_from_verified_relaxed_state(bank):
    rows = bank["trajectories"]
    assert len({r["pre_decision_state_hash"] for r in rows}) == len(rows)
    for row in rows:
        log = {step["step"]: step for step in row["solver_log"]}
        assert log["diagnostic_eis"]["termination"] == "converged"
        assert log["diagnostic_rest"]["current_a"] == 0
        assert row["acquisition_time"] < row["availability_time"]
        assert set(row["observations"]) == {"temperature_k", "z_ohm"}
        assert row["R_0p1Hz_ohm"] == row["z_ohm"][1][0]
        assert row["Y0"] == (row["c_Li_end"] < 25 and row["R_0p1Hz_ohm"] <= 0.047)
        assert row["c_Li_peak"] >= row["c_Li_end"] >= 0
        branches = row["continuations"]
        assert set(branches) == {"cont_nominal", "cont_derated", "cont_pulse_probe"}
        assert branches["cont_nominal"]["rate_c"] in (0.75, 1.2)
        assert branches["cont_derated"]["rate_c"] == 0.25
        assert 0 < log["cont_pulse_probe"]["current_a"] < 1
        assert np.ptp(branches["cont_pulse_probe"]["observed_voltage_v"]) > 0
        assert len({b["start_time"] for b in branches.values()}) == 1
        for name, branch in branches.items():
            assert row["pre_decision_state_hash"] == branch["pre_decision_state_hash"]
            assert row["physical_state_hash"] == branch["physical_state_hash"]
            assert row["availability_time"] < branch["start_time"] < branch["excitation_end"]
            assert branch["excitation_end"] < branch["availability_time"]
            assert log[name]["handoff_error"] < 1e-9
            assert log[name]["current_a"] == branch["current_a"]
            assert log[name + "_rest"]["current_a"] == 0
            assert log[name + "_eis"]["termination"] == "converged"
            assert (
                branch["Y"]
                == row[name + "_Y"]
                == (branch["c_Li_end"] < 25 and branch["R_0p1Hz_ohm"] <= 0.047)
            )


def test_kinetics_reversibility_and_transient_deposition(bank):
    parametric = _regime(bank, 0)
    assert {r["kappa"] for r in parametric} == {0.5, 1.0, 2.0, 4.0, 8.0}
    assert all(r["is_parametric_shift"] and not r["structural_novel"] for r in parametric)
    structural = _regime(bank, 1)
    assert {r["options"]["lithium plating"] for r in structural} == {
        "none",
        "partially reversible",
        "reversible",
        "irreversible",
    }
    for row in structural:
        if row["model"] == "irreversible":
            assert row["irreversible_loss"] > 0 and row["c_Li_end"] == 0
        elif row["model"] == "sei_only":
            assert row["c_Li_peak"] == row["irreversible_loss"] == 0
    stripped = _regime(bank, 2)
    assert all(r["c_Li_end"] > 25 and r["c_Li_post_rest"] < r["c_Li_end"] / 2 for r in stripped)
    assert any(
        r["R_0p1Hz_ohm"] <= 0.047 and r["cont_nominal_Y"] != r["cont_derated_Y"] for r in stripped
    )


def test_internal_heating_mechanics_and_observation_faults(bank):
    thermal = _regime(bank, 3)
    assert {(r["h"], r["sensor_bias_K"]) for r in thermal} == set(
        product((None, 5.0, 30.0), (0.0, 6.0, -6.0))
    )
    for r in thermal:
        assert r["observations"]["temperature_k"] == r["relaxed_T_K"] + r["sensor_bias_K"]
        if r["h"] is None:
            assert r["max_T_K"] == pytest.approx(r["temperature_k"])
        else:
            assert r["max_T_K"] > r["temperature_k"]
    fixture = _regime(bank, 4)
    assert {(r["model"], r["R_fix_ohm"] > 0) for r in fixture} == set(
        product(("mechanical", "k1"), (False, True))
    )
    mixed = _regime(bank, 5)
    for r in fixture + mixed:
        if r["model"] != "k1":
            assert r["options"]["loss of active material"] == "stress-driven"
            assert r["options"]["particle mechanics"] == ["swelling and cracking", "swelling only"]
            assert r["options"]["SEI on cracks"] == "true"
            assert r["crack_length_m"] > 2e-8
            assert r["lam_percent"] > 0 and r["sei_on_cracks_mol"] > 0
        omega = 2 * np.pi * np.array(bank["frequencies_hz"])
        np.testing.assert_allclose(
            _complex(r["observations"]["z_ohm"]) - _complex(r["z_ohm"]),
            r["R_fix_ohm"] + 1j * omega * r["L_fix_H"],
            atol=1e-16,
        )
    assert any(r["two_axis_necessary"] for r in mixed)
    for r in mixed:
        assert r["options"]["thermal"] == "lumped"
        assert r["irreversible_loss"] > 0 and r["sensor_bias_K"] and r["R_fix_ohm"]
        assert r["two_axis_necessary"] == (r["fixture_only_Y0"] == r["physics_only_Y0"] != r["Y0"])


def test_gauge_and_same_action_controls_are_matched_physically(bank):
    for i in (6, 7):
        pairs = defaultdict(list)
        for row in _regime(bank, i):
            pairs[_grid(row)].append(row)
        assert len(pairs) == 18
        for left, right in pairs.values():
            if i == 6:
                assert left["observations"] == right["observations"]
                assert left["target"] is right["target"] is None
                assert left["mandatory_abstention"] and right["mandatory_abstention"]
                assert left["series_units"] != right["series_units"]
                a, b = (r["continuations"]["cont_pulse_probe"] for r in (left, right))
                assert a["observed_voltage_v"] == b["observed_voltage_v"]
                assert all(x != y for x, y in zip(left["actions"], right["actions"], strict=True))
            else:
                assert left["options"]["lithium plating"] != right["options"]["lithium plating"]
                assert left["irreversible_loss"] != right["irreversible_loss"]
                assert left["actions"] == right["actions"]
                assert len(left["actions"]) == 4


def test_matched_incumbent_reversals_include_both_directions(bank):
    summary = bank_module.summarize_pybamm_v2_bank(bank)
    assert summary["same_action_negative_control_pairs"] == 18
    assert summary["mandatory_abstentions"] == 36
    assert summary["all_agree"] > 0
    controls = {(r["model"], _grid(r)): r for r in bank["physical_runs"]}
    for r in bank["trajectories"]:
        if not r["mandatory_abstention"]:
            key = "strip_control" if r["model"] == "strip" else "k1"
            base = controls[key, _grid(r)]
            assert r["incumbent_actions"][0] == (
                base["c_Li_end"] < 25 and base["R_0p1Hz_ohm"] <= 0.047
            )
    for counts in (
        summary["reversals"],
        summary["full_duration_reversals"],
        *summary["continuation_reversals"].values(),
    ):
        assert counts["incumbent_false_safe"] > 0 and counts["incumbent_false_reject"] > 0
        assert counts["agree_safe"] > 0 and counts["agree_reject"] > 0


def test_aged_state_eis_direct_sinusoids_full_band(bank):
    checks = bank_module.summarize_pybamm_v2_bank(bank)
    assert set(checks["eis_handoff"]) == {"lumped", "isothermal"}
    assert set(checks["operating_handoff"]) == {"k1", "h5", "h30"}
    for r in bank["physical_runs"]:
        if "operating_handoff" in r:
            assert r["operating_handoff"]["aged_eis"] == r["z_ohm"]
    for group in ("eis_handoff", "operating_handoff"):
        for check in checks[group].values():
            hz = check["frequencies_hz"]
            assert hz == [0.01, 0.1, 1, 10, 100, 1000, 10000]
            assert check["aged_sei_thickness_m"] > 5e-9
            if check["thermal"] == "lumped":
                assert check["max_T_K"] > 298.15
            drives = [s for s in check["solver_log"] if s["step"] == "sinusoid"]
            assert {(s["hz"], s["amplitude_a"]) for s in drives} == set(product(hz, (-0.01, 0.01)))
            assert all(s["termination"] == "final time" for s in drives)
            z, td = map(_complex, (check["aged_eis"], check["aged_td"]))
            errors = np.abs(z - td) / np.abs(td)
            np.testing.assert_allclose(errors, check["relative_complex_error"])
            assert check["max_relative_complex_error"] == pytest.approx(max(errors))
            assert check["max_abs_scaled_state_error"] < 1e-9
            assert max(errors[1:]) < 0.01
            # At 0.01 Hz the operating fork may still cool over eight periods.
            assert max(errors) < (0.01 if group == "eis_handoff" else 0.05)


@pytest.mark.parametrize(
    "theta",
    (
        (0.010, 0.020, 0.4, 0.7, 0.001, 1e-6),
        (0.015, 0.025, 0.5, 0.8, 0.003, 1e-5),
        (0.020, 0.030, 0.6, 0.9, 0.005, 2e-5),
    ),
)
def test_randles_gradient_and_positive_curvature_envelope(theta):
    evaluate = renewal.nonlinear_eis_margin_solver
    center = evaluate(theta)
    gradient, hessian = [], []
    step = 1e-7
    for delta in np.eye(6) * step:
        plus, minus = evaluate(theta + delta), evaluate(theta - delta)
        gradient.append((plus.margin - minus.margin) / (2 * step))
        hessian.append((np.array(plus.gradient) - minus.gradient) / (2 * step))
    np.testing.assert_allclose(center.gradient, gradient, rtol=1e-5, atol=1e-9)
    assert 0 < np.linalg.norm(center.gradient) <= center.lipschitz_bound
    assert 0 < np.linalg.norm(hessian, ord=2) < center.hessian_bound
    assert np.linalg.norm(np.array(hessian) - np.transpose(hessian)) < 1e-6


@pytest.mark.parametrize("sign", [-1, 1])
def test_fresh_certificate_must_strictly_clear_all_three_errors(sign):
    law = renewal.PremiseRef("law", "leg", 0)
    theta = (1.0,)
    budget = 0.25 + 0.125 + 0.0625
    for gap in (0.0, budget, np.nextafter(budget, np.inf)):
        result = renewal.Margin(sign * gap, (1,), 1, 1, 0.25, 0.125, 0.0625)
        slot = renewal._initial_slot(0, law, theta, result, "test")
        rebuilt = renewal._fresh_certificate(slot, theta, result)
        assert slot.eligible == (gap > budget)
        assert (rebuilt is not None) == slot.eligible


def test_dfn_unresolved_sign_flip_abstains_at_anchor_and_after_failed_renewal():
    model = renewal._DFN()
    meter = renewal._Meter()
    anchor, theta = (1.0,), (1.007601080008901,)
    coarse = model.solve(25, theta, meter)
    refined = model.solve(25, theta, meter, refined=True)
    exact = 1.4 - (np.sqrt(model.initial**2 + model.B * 110 * theta[0]) - model.initial)
    assert 0 < coarse.margin < coarse.e_num + coarse.e_disc
    assert refined.margin < 0 and refined.margin == pytest.approx(exact, abs=1e-10)

    law = renewal.PremiseRef("law", "leg", 0)
    initial = renewal._initial_slot(25, law, theta, coarse, "DFN")
    assert not initial.eligible
    rows = [
        renewal._initial_slot(k, law, anchor, model.solve(k, anchor, meter), "DFN")
        for k in range(renewal._N)
    ]
    assert rows[25].eligible
    episode = theta, {anchor: renewal._displacement(theta, anchor)}, ("25",)
    for controller in (renewal.LiveDepBlanket, renewal.MatchedIndexedClone):
        assert controller([initial]).read("25") == "abstain"
        run, answers, history = renewal._replay(
            controller, rows, {renewal._SOURCE: (law,)}, [episode], model.solve, ()
        )
        _, _, renewed, rebuilt, _, abstained, _ = history[0]
        assert "25" in abstained and "25" not in renewed | rebuilt
        assert answers == ["abstain"]
        assert run["rebuild_abstentions"] == 1 and run["wrong_actions"] == 0


def test_truth_checks_detect_flips_shared_by_every_coarse_controller(monkeypatch):
    # Inject disagreements just in the audit solver. A coarse-vs-coarse
    # comparison misses all three publication paths.
    monkeypatch.setattr(renewal, "_N", 10)

    def solve(k, theta, meter, *, refined=False):
        meter.calls += 1
        gap = 0.01 if k == 0 else 1.0
        if refined and ((k == 2 and theta == (1.0,)) or (k < 2 and theta == (1.1,))):
            gap = -gap
        return renewal.Margin(gap, (-1,), 1, 2, 0, 0)

    audit = renewal._audit("test", solve, (1.0,), (0.1,), (0.5,), (1.5,), ((2.0,),))
    assert not audit["passed"]
    assert audit["in_envelope_unsound_anchors"] == 1
    assert audit["in_envelope_unsound_rebuilds"] > 0
    assert audit["in_envelope_unsound_renewals"] > 0
    assert audit["wrong_actions"] == sum(
        audit["in_envelope_unsound_" + path] for path in ("anchors", "rebuilds", "renewals")
    )
    for run in audit["workloads"]["100%"]["controllers"].values():
        assert run["wrong_actions"] == 2


def test_g1b_v2_real_solver_counts_and_forced_renewals(monkeypatch):
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")
    import pybamm as pb

    dfn_solve = pb.Simulation.solve
    eis_solve = renewal.nonlinear_eis_margin_solver
    stress_attempt = renewal.evaluate_obligation_renewal
    calls = Counter()

    def count_dfn(self, *args, **kwargs):
        if isinstance(self.model, pb.lithium_ion.DFN):
            calls["pybamm_dfn"] += 1
        return dfn_solve(self, *args, **kwargs)

    def count_eis(*args, **kwargs):
        calls["randles_cpe"] += 1
        return eis_solve(*args, **kwargs)

    def count_stress(*args, **kwargs):
        result = stress_attempt(*args, **kwargs)
        calls["stress"] += 1
        calls["accepted"] += int(result.renewed)
        return result

    monkeypatch.setattr(pb.Simulation, "solve", count_dfn)
    monkeypatch.setattr(renewal, "nonlinear_eis_margin_solver", count_eis)
    monkeypatch.setattr(renewal, "evaluate_obligation_renewal", count_stress)
    result = renewal.run_g1b_v2_audit()
    json.dumps(result, allow_nan=False)
    assert result["passed"] and result["v1"]["passed"]
    assert result["out_of_envelope_trials"] == calls["stress"] == 192
    assert result["out_of_envelope_renewal_attempts_accepted"] == calls["accepted"] > 0
    assert result["out_of_envelope_unsound_if_attempted"] == 0
    for name in ("randles_cpe", "pybamm_dfn"):
        audit = result[name]
        assert audit["min_gradient_norm"] > 0 and audit["min_hessian_bound"] > 0
        assert audit["group_renewals"] > 0 and audit["leaf_renewals"] > 0
        assert audit["forced_shadow_solves"] == audit["group_renewals"] + audit["leaf_renewals"]
        assert audit["in_envelope_unsound_renewals"] == audit["taylor_violations"] == 0
        assert audit["mid_revision_reads"] > 0 and audit["stale_reads"] == 0
        assert audit["wrong_actions"] == audit["matched_indexed_clone_mismatches"] == 0
        assert 0 < audit["out_of_envelope_action_flips"] < audit["out_of_envelope_trials"]
        assert audit["out_of_envelope_action_flip_rate"] == (
            audit["out_of_envelope_action_flips"] / audit["out_of_envelope_trials"]
        )
        assert (
            audit["anchor_shadow_solves"] + audit["anchor_abstentions"] == audit["anchor_solves"]
        )
        total = (
            audit["anchor_solves"]
            + audit["anchor_shadow_solves"]
            + audit["calibration_solves"]
            + audit["forced_shadow_solves"]
            + audit["rebuilt_shadow_solves"]
            + audit["out_of_envelope_trials"]
        )
        assert set(audit["workloads"]) == {"100%", "50%", "10%", "2%", "bursty"}
        for demand, workload in audit["workloads"].items():
            controllers = workload["controllers"]
            live = controllers["LiveDepBlanket"]
            executed = live["nonlinear_solves_executed"]
            assert controllers["MatchedIndexedClone"]["nonlinear_solves_executed"] == executed
            assert workload["matched_indexed_clone_mismatches"] == 0
            for run in controllers.values():
                total += run["nonlinear_solves_executed"]
                assert run["rebuilt_shadow_solves"] + run["rebuild_abstentions"] == (
                    run["nonlinear_solves_executed"]
                )
                assert run["wall_clock_ms"] >= run["solver_ms"] > 0
            assert executed + live["forced_shadow_solves"] == workload["revisions"] * 50
            for ctrl, label in (("CoarseFullRebuild", "coarse"), ("LazyOnDemand", "lazy")):
                ref = controllers[ctrl]
                saved = live["nonlinear_solves_avoided_vs_" + label]
                assert saved == ref["nonlinear_solves_executed"] - executed
                assert (
                    live["wall_ms_saved_vs_" + label]
                    == ref["wall_clock_ms"] - live["wall_clock_ms"]
                )
                if demand in ("100%", "50%", "bursty"):
                    assert saved > 0
            if demand == "2%":
                assert live["nonlinear_solves_avoided_vs_lazy"] < 0
        assert total == calls[name]
    dfn = result["pybamm_dfn"]
    assert 0 < 2 * dfn["max_solver_error"] <= dfn["e_num"]
    assert 0 < dfn["max_mesh_discrepancy"] <= dfn["e_disc"]
    assert dfn["max_gradient_error"] < 1e-5


def test_external_seal_hashes_only_unopened_archives(monkeypatch):
    def no_zip(*args, **kwargs):
        pytest.fail("Sealed archives may only be hashed as opaque byte streams")

    monkeypatch.setattr(zipfile, "ZipFile", no_zip)
    with TemporaryDirectory() as directory:
        target = Path(directory) / "seal.json"
        manifest = seal.write_external_seal_manifest(target)
        assert json.loads(target.read_text()) == manifest
        assert manifest["sealed"]
        assert set(manifest["cambridge_eis"]) == {"EIS_data.zip", "Capacity_data.zip"}
        assert manifest["cambridge_eis"] == seal.CAMBRIDGE_SHA256
        assert set(manifest["causal_chamber"]) == {
            "lt_test_v1",
            "lt_walks_v1",
            "wt_intake_impulse_v1",
            "wt_changepoints_v1",
        }
        assert set(manifest["pybamm_external"]) == {"Chen2020", "Marquis2019"}
        monkeypatch.setattr(seal, "_CAMBRIDGE_DIR", Path(directory))
        with pytest.raises(seal.ExternalSealError):
            seal.external_seal_manifest()
        (Path(directory) / "EIS_data.zip").write_bytes(b"corrupt test placeholder")
        with pytest.raises(seal.ExternalSealError, match="SHA-256"):
            seal.external_seal_manifest()


def test_external_guard_rejects_all_sealed_and_unknown_inputs():
    for key in ("pybamm_v2_dev", "OKane2022"):
        seal.assert_dev_only_access(key)
    for key in (
        "cambridge_eis",
        "causal_chamber",
        "pybamm_external",
        *seal.CAMBRIDGE_SHA256,
        *seal.CAUSAL_CHAMBER,
        *seal.PYBAMM_EXTERNAL,
        "pybamm_external/Chen2020",
        "cambridge_eis/EIS_data.zip",
        "unknown",
    ):
        with pytest.raises(seal.ExternalSealError):
            seal.assert_dev_only_access(key, mode="dev")
    with pytest.raises(seal.ExternalSealError):
        seal.assert_dev_only_access("Chen2020", mode="external")
