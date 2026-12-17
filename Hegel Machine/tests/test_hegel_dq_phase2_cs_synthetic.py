"""Pre-release, generated fixtures only. No archive loader, downloads or live calls."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

# The standalone verification command runs in an uninstalled worktree.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hegel_machine.hegel_dq import phase2_custodian as custody
from hegel_machine.hegel_dq import phase2_track_c as c
from hegel_machine.hegel_dq import phase2_track_s as s
from hegel_machine.hegel_dq import v2_upstream_renewal as frozen

CELLS = c.SOURCE_CELLS + c.AMBIENT_CELLS + c.HOT_CELLS


@pytest.fixture(autouse=True)
def no_archives(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No ZIP API is permitted during prerelease tests")

    monkeypatch.setattr(zipfile, "ZipFile", forbidden)
    monkeypatch.setattr(custody, "_CAMBRIDGE_DIR", None)


def _cells(n=17):
    records = {}
    for number, cell in enumerate(CELLS):
        spectra = {}
        q0 = 100 + number
        capacities = {1: q0}
        for i in range(n):
            t = 2 * i + 2
            spectra[t] = c.Spectrum([0.1, 1000], [1 + i, 2 + i], [-0.5, -1])
            offset = {"25C": 0, "35C": 0.04, "45C": 0.06}[cell[:3]]
            capacities[t + 1] = q0 * (0.985 - 0.008 * i - offset)
        records[cell] = c.CellRecord(spectra, capacities, 2 * n)
    return records


def _rows(result, cell="35C01"):
    return [row for row in result["rows"] if row["cell"] == cell]


def test_c_grid_sign_duplicate_mean_no_extrapolation():
    x = c.Spectrum([1000, 0.1, 0.1], [5000, 500, 1500], [9000, 600, 1400], "mohm", -1)
    np.testing.assert_allclose(c.GRID_HZ, 10 ** np.linspace(-1, 3, 12), rtol=1e-14)
    z = c.interpolate_spectrum(x)
    np.testing.assert_allclose(z.real, np.linspace(1, 5, 12))
    np.testing.assert_allclose(z.imag, -np.linspace(1, 9, 12))
    for freq in ([999.99, 0.1, 0.1], [1000, 0.10001, 0.2], [1000, 0.1, 0]):
        with pytest.raises(ValueError):
            c.interpolate_spectrum(replace(x, frequency_hz=freq))


def test_c_equal_cell_ridge_and_crossfit_order_statistic():
    records = _cells()
    source = records["25C01"]
    for k in list(source.spectra)[3:]:
        source.spectra.pop(k)
    for k in source.capacities:
        if k > 1:
            source.capacities[k] *= 0.9
    result = c.run_track_c(records)
    assert result["source_support"] == dict(zip(c.SOURCE_CELLS, (3, 17, 17, 17)))
    X, Y, W = [], [], []
    for cell in c.SOURCE_CELLS:
        record = records[cell]
        for t, spectrum in record.spectra.items():
            z = c.interpolate_spectrum(spectrum)
            X.append(np.r_[z.real, z.imag])
            Y.append(record.capacities[t + 1] / record.capacities[1])
            W.append(0.25 / len(record.spectra))
    # Check the weighted first-order conditions independently of the normal-equation solve.
    model = result["model"]["base"]
    assert len(model["beta"]) == 24
    assert len(result["model"]["pooled_ridge_with_cycle"]["beta"]) == 25
    z = (np.array(X) - model["center"]) / model["scale"]
    residual = z @ model["beta"] + model["intercept"] - Y
    assert abs(residual @ W) < 1e-12
    np.testing.assert_allclose(z.T @ (residual * W), -0.01 * np.array(model["beta"]), atol=1e-12)
    errors = sorted(result["held_out_residuals"])
    assert len(errors) == 54
    assert result["radius"] == errors[math.ceil((len(errors) - 1) * 0.75)]


def test_c_forced_blocks_persistence_and_finite_case_summary():
    result = c.run_track_c(_cells())
    json.dumps(result, allow_nan=False)
    assert result["status"] == "pass" and result["prefix_verified"]
    assert set(result["cells"]) == set(c.HOT_CELLS + c.AMBIENT_CELLS)
    assert len(result["rows"]) == 8 * 17
    assert result["primary_pp"] == pytest.approx(5, abs=0.01)
    assert result["ambient_pp"] == pytest.approx(0, abs=0.01)
    for temp, expected in (("35C", 4), ("45C", 6)):
        assert result["temperature_pp"][temp] == pytest.approx(expected, abs=0.01)
    for cell in c.HOT_CELLS:
        rows = _rows(result, cell)
        stats = result["cells"][cell]
        assert stats["complete_blocks"] == 3 and stats["short_tail"] == 2
        assert stats["attempted_accesses"] == 4
        assert stats["branches"]["update"]["scheduled"] == 12
        assert stats["one_step_branches"]["update"]["scheduled"] == 17
        assert set(stats["by_lag_pp"]) == {"1", "2", "3", "4"}
        gains, vs_persistence = [], []
        for n, row in enumerate(rows):
            pred = row["predictions"]
            assert (row["block"], row["lag"]) == divmod(n, 5)
            if n % 5 == 0:
                assert row["access_attempted"] and len(set(pred.values())) == 1
                anchor, f0 = row["y"], pred["no_update"]
            else:
                y, f = row["y"], pred["no_update"]
                assert pred["update"] == pytest.approx(f + anchor - f0)
                assert pred["persistence"] == anchor
                gain = 100 * (abs(y - f) - abs(y - pred["update"]))
                assert row["gain_pp"] == pytest.approx(gain)
                if n < 15:
                    gains.append(gain)
                    vs_persistence.append(100 * (abs(y - anchor) - abs(y - pred["update"])))
        assert stats["gain_pp"] == pytest.approx(np.mean(gains))
        assert stats["persistence_contrast_pp"] == pytest.approx(np.mean(vs_persistence))
        assert stats["correct_pilot_carryover"]["adjudicated"] > 0
    assert result["beats_persistence"] and result["initially_correct_pp"] > 0
    audit = s.audit_native_replay(result["native_events"])
    assert audit["passed"] and audit["invalidations"] == audit["scalar_updates"] == 32
    assert audit["physical_solves_avoided"] == audit["nonlinear_forward_calls"] == 0


def test_c_masked_permutations_and_future_nan_preserve_commitments():
    records = _cells()
    expected = c.run_track_c(records)
    original = _rows(expected)
    rec = records["35C01"]
    hidden = [t + 1 for n, t in enumerate(rec.visits) if n % 5]
    shuffled = np.random.default_rng(20261218).permutation(hidden)
    rec.capacities.update({k: rec.capacities[j] for k, j in zip(hidden, shuffled)})
    result = c.run_track_c(dict(reversed(records.items())))
    assert [r["commitment_sha256"] for r in result["rows"]] == [
        r["commitment_sha256"] for r in expected["rows"]
    ]
    assert [r["y"] for r in _rows(result)] != [r["y"] for r in original]
    rec.capacities[13] = math.nan  # Second pilot, disclosed only after common action.
    for t in list(rec.visits)[6:]:
        rec.spectra[t] = c.Spectrum([0.1, 1000], [math.nan, 1], [1, 1])
        rec.capacities[t + 1] = math.nan
    future = _rows(c.run_track_c(records))
    assert [r["commitment_sha256"] for r in future[:6]] == [
        r["commitment_sha256"] for r in original[:6]
    ]
    assert not future[5]["anchor_available"] and future[5]["access_attempted"]
    assert future[6]["actions"]["update"] == "defer" and future[6]["probabilities"]["update"] == 0.5


def test_c_missing_pairs_bounds_and_anchor_reset():
    records = _cells()
    rec = records["35C01"]
    del rec.capacities[3]
    del rec.capacities[17]
    del rec.spectra[20]
    records["35C01"] = replace(rec, early_end_of_life=True)
    result = c.run_track_c(records)
    rows, stats = _rows(result), result["cells"]["35C01"]
    assert result["status"] == "insufficient_support"
    assert stats["complete_blocks"] == 1
    assert rows[0]["access_attempted"] and not rows[0]["anchor_available"]
    for row in rows[1:5]:
        assert row["predictions"]["update"] == row["predictions"]["no_update"]
    assert rows[5]["anchor_available"] and rows[7]["y"] is None
    assert rows[9]["absolute_errors"]["update"] == rows[9]["absolute_errors"]["no_update"] == 1
    assert rows[9]["losses"]["update"] == 0.25 and rows[10]["lag"] == 0
    assert stats["missing_target_bounds_pp"]["lower"] < stats["missing_target_bounds_pp"]["upper"]
    for label in (0.5, 0.99):
        rec.capacities[17] = rec.capacities[1] * label
        known = c.run_track_c(records)["cells"]["35C01"]
        bounds = stats["missing_target_bounds_pp"]
        assert bounds["lower"] <= known["gain_pp"] <= bounds["upper"]
        binary = stats["missing_target_loss_bounds"]
        arms = known["branches"]
        diff = arms["no_update"]["action_loss"] - arms["update"]["action_loss"]
        assert binary["lower"] - 1e-12 <= diff <= binary["upper"] + 1e-12
    for needle in ("absent spectrum", "incomplete", "missing", "early end of life"):
        assert any(needle in entry for entry in result["diagnostics"])
    assert s.audit_native_replay(result["native_events"])["passed"]


def test_c_ambient_controls_require_two_complete_blocks():
    records = _cells(10)
    records["25C05"] = _cells(5)["25C05"]
    result = c.run_track_c(records)
    assert not result["ambient_support"] and not result["passed"]
    assert result["status"] == "insufficient_support"


def test_c_adverse_missing_targets_preclude_persistence_superiority():
    records = _cells(15)
    for cell in c.HOT_CELLS:
        record = records[cell]
        for cycle in list(record.visits)[-4:]:
            del record.capacities[cycle + 1]
            record.spectra[cycle] = record.spectra[2]
    result = c.run_track_c(records)
    assert result["persistence_contrast_pp"] == pytest.approx(1.99833, abs=1e-5)
    assert result["persistence_bounds_pp"]["lower"] < 0
    assert result["beats_persistence"] is False
    for cell in c.HOT_CELLS:
        record = records[cell]
        for cycle in list(record.visits)[-4:]:
            record.capacities[cycle + 1] = record.capacities[23]
    adverse = c.run_track_c(records)
    assert adverse["persistence_contrast_pp"] == pytest.approx(-1.33222, abs=1e-5)
    assert result["persistence_bounds_pp"]["lower"] == pytest.approx(
        adverse["persistence_contrast_pp"]
    )


def test_c_end_of_life_and_observed_endpoint_provenance():
    records = _cells(15)
    ref = records["35C01"].capacities[1]
    records["35C01"].capacities[31] = 0.79 * ref
    del records["25C05"].spectra[30]
    result = c.run_track_c(records)
    observed = result["cells"]["35C01"]
    assert observed["early_end_of_life"] and observed["first_eol_cycle"] == 31
    assert not observed["truncated"] and observed["last_even_cycle"] == 30
    short = result["cell_provenance"]["25C05"]
    assert (
        short["truncated"] and short["first_eol_cycle"] is None and not short["early_end_of_life"]
    )
    assert short["observed_last_even_cycle"] == 28 and short["last_even_cycle"] == 30
    assert not result["cell_provenance"]["25C01"]["early_end_of_life"]


def test_c_registered_endpoint_keeps_missing_suffix_and_explicit_eol():
    cell = "35C01"
    records = _cells(10)
    spectra = records[cell].spectra
    rising = {t: 100 + t for t in range(1, 22, 2)}
    layout = {"truncated": True, "early_end_of_life": False}
    metadata = {"cycle_ids_reset": True, "cells": {cell: layout}}
    with pytest.raises(
        ValueError, match="35C01: truncated cell requires registered last_even_cycle"
    ):
        c._scheduled_record(cell, spectra, rising, metadata)
    layout["last_even_cycle"] = 30
    records[cell] = c._scheduled_record(cell, spectra, rising, metadata)
    result = c.run_track_c(records)
    info = result["cell_provenance"][cell]
    assert info["schedule_source"] == info["eol_source"] == "registered"
    assert info["last_even_cycle"] == 30 and info["observed_last_even_cycle"] == 20
    assert info["truncated"] and info["early_end_of_life"] is False
    assert len(_rows(result)) == 15 and all(row["y"] is None for row in _rows(result)[10:])
    assert result["cells"][cell]["branches"]["update"]["scheduled"] == 12
    assert s.audit_native_replay(result["native_events"])["passed"]
    layout["early_end_of_life"] = True
    assert c._scheduled_record(cell, spectra, rising, metadata).early_end_of_life is True
    metadata["scheduled_last_even_cycle"] = {cell: 20}
    with pytest.raises(ValueError, match="conflicting scheduled ends"):
        c._scheduled_record(cell, spectra, rising, metadata)


@pytest.mark.parametrize("final,early", [(79, True), (80, False), (101, False)])
def test_c_observed_span_uses_only_strict_final_retention(final, early):
    eis, cap, md = _tables()
    layout = md["cells"]["25C01"]
    del layout["last_even_cycle"], layout["early_end_of_life"]
    cap[layout["capacity_member"]] = f"t\tQ\n1\t100\n3\t70\n5\t{final}\n".encode()
    record = c.parse_cambridge_records(eis, cap, md)["cell_records"]["25C01"]
    info = c.cell_provenance(record)
    assert info["schedule_source"] == "observed_archive_span" and record.last_even_cycle == 4
    assert info["truncated"] and info["first_eol_cycle"] == 3
    assert info["final_retention"] == final / 100
    assert record.early_end_of_life is info["early_end_of_life"] is early


def test_c_retention_threshold_strict_and_errors_capped():
    assert c._action(0.90, 0) == c._action(1, 0.10) == "defer"
    assert c._action(0.91, 0) == "accept" and c._action(0.89, 0) == "reject"
    records = _cells()
    rec = records["45C02"]
    rec.capacities[5] = 3 * rec.capacities[1]
    result = c.run_track_c(records)
    row = _rows(result, "45C02")[1]
    assert row["gain_pp"] == 0 and row["absolute_errors"]["update"] > 1
    arm = result["cells"]["45C02"]["branches"]["update"]
    assert arm["uncapped_mae"] > arm["capped_mae"]


def _tables():
    eis, cap, cells = {}, {}, {}
    for i, cell in enumerate(CELLS):
        a, b = f"sweep{12-i}", f"cap{(i*7)%12}"
        cells[cell] = dict(
            eis_member=a, capacity_member=b, last_even_cycle=2, early_end_of_life=False
        )
        eis[a] = b"t\tf\tx\ty\n2\t1000\t500\t400\n2\t0.1\t300\t500\n"
        cap[b] = f"t\tQ\n1\t{100+i}\n3\t80\n".encode()
    md = dict(
        provenance="synthetic cycle schedule",
        state="V",
        conditioning_cycles=30,
        cycle_ids_reset=True,
        frequency_unit="Hz",
        impedance_unit="mohm",
        imaginary_sign=-1,
        capacity_unit="mAh",
        discharge_definition="odd_cycle_discharge_capacity",
        eis_columns=dict(cycle="t", frequency="f", real="x", imaginary="y"),
        capacity_columns=dict(cycle="t", discharge="Q"),
        cells=cells,
    )
    return eis, cap, md


def test_c_pure_decoder_filename_order_and_unreset_conditioning():
    eis, cap, md = _tables()
    a = c.parse_cambridge_records(eis, cap, md)
    b = c.parse_cambridge_records(dict(reversed(eis.items())), dict(reversed(cap.items())), md)
    assert a == b and a["status"] == "ok"
    for i, cell in enumerate(CELLS):
        assert a["cell_records"][cell].capacities[1] == 100 + i
        assert a["cell_records"][cell].early_end_of_life is False  # Explicit registration.
    for layout in md["cells"].values():
        layout["last_even_cycle"] = 32
    md["cycle_ids_reset"] = False
    for name in eis:
        eis[name] += b"32\t0.1\t200\t10\n32\t1000\t300\t20\n"
    for name in cap:
        cap[name] += b"31\t50\n33\t40\n"
    rec = c.parse_cambridge_records(eis, cap, md)["cell_records"]["25C01"]
    assert rec.first_odd_cycle == 31 and rec.capacities == {31: 50, 33: 40}
    assert list(rec.spectra) == [32]


@pytest.mark.parametrize(
    "field",
    [
        "cycle_ids_reset",
        "state",
        "impedance_unit",
        "imaginary_sign",
        "discharge_definition",
        "frequency_unit",
        "capacity_unit",
    ],
)
def test_c_unsupported_without_metadata(field):
    eis, cap, md = _tables()
    del md[field]
    result = c.parse_cambridge_records(eis, cap, md)
    assert result["status"] == "unsupported" and result["diagnostics"]


def test_c_no_guessing_pair_or_reference():
    eis, cap, md = _tables()
    cap["cap0"] += b"3\t81\n"
    assert "duplicate discharge" in c.parse_cambridge_records(eis, cap, md)["diagnostics"][0]
    records = _cells()
    del records["45C02"].capacities[1]
    result = c.run_track_c(records)
    assert result["status"] == "unsupported" and any("Q0" in d for d in result["diagnostics"])


def test_c_loader_guard_order_without_invoking_loader():
    # The prerelease firewall excludes *all* invocations, even with a bogus token.
    tree = ast.parse(inspect.getsource(c.load_cambridge_state_v_records))
    calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)), key=lambda n: n.lineno)
    assert ast.unparse(calls[0].func) == "require_custodian_token"
    for token in (None, object(), "placeholder", True, {}):
        with pytest.raises(custody.CustodyViolationError, match="token"):
            c.require_custodian_token(token, None, None)


def _l2_events(n, routes, before=0, after=0):
    events, previous = [], ""
    k = len(routes)
    for epoch in range(n):
        key = dict(track="L", scope="L2", epoch=epoch)
        actions = {"never": [before] * k, "always": [after] * k}
        for action, request in (([before] * k, {"always": [True, routes]}), (actions, "none")):
            body = dict(
                scope={"K": k}, action=action, diagnostic_request=request, prev_hash=previous
            )
            previous = hashlib.sha256(s._canonical(body)).hexdigest()
            events.append(
                dict(key, event="issue", receipt_id=previous, commitment=body, action=action)
            )
        for j, route in enumerate(routes):
            dwell = dict(key, receipt_id=previous, dwell=j)
            events.append(
                dict(
                    dwell, event="update", before=before, after=after, setting_used=bool(route & 2)
                )
            )
            if route & 2:
                events.append(dict(dwell, event="read"))
        events.append(dict(key, event="expire"))
    return events


def test_s_native_replay_expiry_siblings_revised_receipts():
    key = {"scope": "session", "epoch": 0}
    w = [dict(key, event=op) for op in ("update", "read", "expire")]
    light = _l2_events(1, [0], "defer", "reject")
    panel = dict(scope="L2", epoch=0, receipt_id=light[1]["receipt_id"])
    light[-1] = dict(panel, event="forward")
    records = _cells(1)
    records["25C05"].spectra.clear()  # A missing pilot cannot install a correction.
    cap = [r for r in c.run_track_c(records)["native_events"] if r["scope"] == "25C05"]
    result = s.audit_native_replay({"W": w, "L": light, "C": cap}, expected_cells={"25C05"})
    assert result["passed"] and result["events_by_track"]["L"]["threshold_changes"] == 1
    assert result["scalar_updates"] == 2 and result["physical_solves_avoided"] == 0
    assert result["nonlinear_forward_calls"] == 1
    w.append(dict(key, event="read"))
    light.append(dict(panel, event="read", source_scope="sibling"))
    light.append(dict(panel, event="read", source_epoch=1))
    cap.append(dict(key, event="issue", receipt_id="one", action="reject"))
    cap.append(dict(key, event="predict", input_id="fresh", reused_prediction=True))
    bad = s.audit_native_replay({"W": w, "L": light, "C": cap}, expected_cells={"25C05"})
    assert not bad["passed"] and bad["receipt_violations"] > 0
    assert bad["out_of_scope_reads"] == 3 and bad["stale_reads"] == 1


@pytest.mark.parametrize("tamper", ["action", "correction", "omitted_issue", "short_tail", "cell"])
def test_s_rejects_tampered_c_replay_without_external_digest(tamper):
    events = c.run_track_c(_cells(12))["native_events"]
    assert s.audit_native_replay(events)["passed"]
    issues = [e for e in events if e["event"] == "issue"]
    if tamper == "action":
        issues[1]["action"] = issues[1]["issued_action"] = "disagrees"
    elif tamper == "correction":
        for event in events:
            if event["event"] == "update":
                event["correction"] = 99
    elif tamper == "omitted_issue":
        events.remove(issues[1])
    elif tamper == "cell":
        events = [event for event in events if event["scope"] != "35C01"]
        assert len(issues) == 96 and sum(event["event"] == "issue" for event in events) == 84
    else:
        events.remove(issues[-1])
    result = s.audit_native_replay(events)
    assert not result["passed"] and result["receipt_violations"]


def test_s_l2_updates_must_reproduce_each_committed_dwell_once():
    events = _l2_events(96, [0, 1, 0, 1])
    audit = s.audit_native_replay(events)
    assert audit["passed"] and audit["events_by_track"]["L"]["threshold_changes"] == 0
    assert audit["events_by_track"]["L"]["update"] == 384
    for field in ("before", "after"):
        forged = [dict(e, **{field: 1}) if e["event"] == "update" else e for e in events]
        bad = s.audit_native_replay(forged)
        assert not bad["passed"] and bad["receipt_violations"] == 384
    assert not s.audit_native_replay(events[:2] + events[3:])["passed"]
    assert not s.audit_native_replay(events[:3] + events[2:])["passed"]


@pytest.mark.parametrize(
    "tamper",
    [
        "invert_setting",
        "integer_setting",
        "missing_setting",
        "foreign_dwell",
        "missing_dwell",
        "bool_dwell",
        "unused_dwell",
        "duplicate_read",
        "missing_reads",
        "rehash_first",
        "rehash_last",
    ],
)
def test_s_l2_binds_routes_reads_and_chain(tamper):
    events = _l2_events(2, [2, 3, 0, 1])
    issues = [e for e in events if e["event"] == "issue"]
    heads = {"L2": issues[-1]["receipt_id"]}
    assert s.audit_native_replay(events, expected_ledger_heads=heads)["passed"]
    updates = [e for e in events if e["event"] == "update"]
    read = next(e for e in events if e["event"] == "read")
    if tamper == "invert_setting":
        for update in updates:
            update["setting_used"] = not update["setting_used"]
    elif tamper == "integer_setting":
        updates[0]["setting_used"] = 1
    elif tamper == "missing_setting":
        del updates[2]["setting_used"]
    elif tamper == "foreign_dwell":
        read["dwell"] = 999
    elif tamper == "missing_dwell":
        del read["dwell"]
    elif tamper == "bool_dwell":
        read["dwell"] = False
    elif tamper == "unused_dwell":
        read["dwell"] = 2
    elif tamper == "duplicate_read":
        events.insert(events.index(read), read.copy())
    elif tamper == "missing_reads":
        events = [e for e in events if e["event"] != "read"]
    else:
        issue = issues[1 if tamper == "rehash_first" else -1]
        old = issue["receipt_id"]
        issue["commitment"]["action"]["always"][0] = 1
        new = hashlib.sha256(s._canonical(issue["commitment"])).hexdigest()
        for event in events:
            if event.get("receipt_id") == old:
                event["receipt_id"] = new
                if event["event"] == "update" and event["dwell"] == 0:
                    event["after"] = 1
        # An interior edit breaks the next link. A tail edit needs the pinned head.
        assert s.audit_native_replay(events)["passed"] is (tamper == "rehash_last")
    result = s.audit_native_replay(events, expected_ledger_heads=heads)
    assert result["passed"] is False and result["receipt_violations"] > 0


def _z(s0=0.03, r=0.18, tau=0.47, p=0.78):
    return s0 + r / (1 + (2j * np.pi * c.GRID_HZ * tau) ** p)


def test_s_circuit_fit_all_starts_and_tie_order(monkeypatch):
    actual = s.fit_randles_cpe(_z(0.13, 0.6, 0.2, 0.67))
    assert actual["status"] == "ok" and actual["rmse_ohm"] < 1e-10
    assert actual["theta"] == pytest.approx((0.13, 0.6, 0.2, 0.67))
    assert [log["tau"] for log in actual["starts"]] == [0.01, 1, 100]
    original = s.least_squares

    def tie(fun, x, **options):
        assert options["method"] == "trf" and options["max_nfev"] == 2000
        assert options["ftol"] == options["gtol"] == options["xtol"] == 1e-10
        np.testing.assert_allclose(options["bounds"][0], [*np.log([1e-6, 1e-6, 1e-5]), 0.2])
        np.testing.assert_allclose(options["bounds"][1], [*np.log([100, 100, 1e4]), 1])
        assert fun(x).shape == (24,)
        return original(fun, np.log([0.1, 0.1, 1.0, np.exp(0.8)]), **options)

    monkeypatch.setattr(s, "least_squares", tie)
    assert s.fit_randles_cpe(_z())["chosen_start"] == 0


def test_s_enclosure_across_box_and_frozen_forward():
    a = (0.04, 0.12, 0.7, 0.8)
    b = (0.03, 0.24, 0.1, 0.92)
    current = s.CURRENTS_A[-1]
    M = s.curvature_bound(a, b, current)
    assert M == s.curvature_bound(b, a, current) > s.curvature_bound(a, a, current) > 0
    with pytest.raises(ValueError):
        s.curvature_bound(a, (1, 2, -1, 0.7), current)

    def gradient(x):
        return np.asarray(
            frozen.nonlinear_eis_margin_solver((*x, 0, 0), current, refined=True).gradient[:4]
        )

    for point in np.linspace(a, b, 9):
        hessian = np.array(
            [(gradient(point + h) - gradient(point - h)) / 2e-6 for h in 1e-6 * np.eye(4)]
        )
        assert np.linalg.norm(hessian.astype(float), ord=2) <= M
    for theta in (a, b, (1e-6, 100.0, 1e-5, 1.0), (100.0, 1e-6, 1e4, 0.2)):
        for current in (s.CURRENTS_A[0], s.CURRENTS_A[-1]):
            hi = frozen.nonlinear_eis_margin_solver((*theta, 0, 0), current, refined=True)
            live = s._forward(theta, current)
            assert abs(hi.margin - live.margin) <= live.e_num / 2
            np.testing.assert_allclose(live.gradient, hi.gradient[:4], rtol=1e-8, atol=1e-12)


def test_s_rotating_indices_and_bursts():
    assert len(s.CURRENTS_A) == 50
    assert s.CURRENTS_A == tuple(0.045 * (0.1 + 1.9 * k / 49) for k in range(50))
    for r in range(13):
        for demand, n in zip(s.DEMANDS, (50, 25, 5, 1, 50 if r % 4 == 0 else 0)):
            assert s.demand_indices(demand, r) == tuple((17 * j + 7 * r) % 50 for j in range(n))
    with pytest.raises(ValueError):
        s.demand_indices("10%", -1)


def test_s_direct_near_zero_disagreement_is_not_a_certificate_failure():
    spectrum = _z(8.18665092233654, 0.19, 0.34, 0.76)
    result = s.run_track_s_cambridge_nonlinear({"cell": [spectrum, spectrum]})
    assert result["wrong_certified_signs"] == 0 and result["renewal_valid"]
    assert result["direct_sign_discrepancies"] > 0
    for work in result["workloads"].values():
        direct = work["controllers"]["direct"]
        assert "wrong_certified_signs" not in direct
        assert direct["direct_sign_discrepancies"] > 0


def test_s_mixed_signs_dynamic_anchors_costs_and_revocation(monkeypatch):
    z = _z()
    spectra = [z, _z(0.0301), _z(0.0302), _z(2.0), None, np.full(12, np.nan), z, z]
    original = s._box_bounds
    pairs = set()

    def observe(a, b, current):
        if tuple(a) != tuple(b):
            pairs.add((tuple(a), tuple(b)))
        return original(a, b, current)

    monkeypatch.setattr(s, "_box_bounds", observe)
    report = s.run_track_s_cambridge_nonlinear({"synthetic": spectra})
    json.dumps(report, allow_nan=False)
    assert report["passed"] and report["action_flips"] > 0
    assert not report["cost_microbenchmark_only"]
    assert report["wrong_certified_signs"] == report["clone_mismatches"] == 0
    assert report["out_of_scope_reads"] == report["stale_reads"] == 0
    assert report["fit_attempts"] == 18 and report["shadow_calls"] == 300
    assert report["failed_fits"] == report["missing_spectra"] == 1
    logs = report["fit_log"]["synthetic"]
    assert (logs[0]["theta"], logs[2]["theta"]) in pairs
    assert set(report["workloads"]) == set(s.DEMANDS)
    for name, work in report["workloads"].items():
        assert not work["clone_mismatches"]
        arms = work["controllers"]
        assert set(arms) == {"lazy", "full", "indexed", "live", "direct"}
        live = arms["live"]
        assert live["renewed"] > 0 and live["online_calls"] >= 50
        assert live["min_M"] > 0 and live["max_M"] > live["min_M"]
        assert live["revocations"] == 2 and live["expired_reads"] == 150
        assert live["shadow_checks"] >= 300
        assert live["barrier_checks"] == live["online_calls"]
        assert (
            live["initial_calls"] == 50 and live["online_calls"] == arms["indexed"]["online_calls"]
        )
        assert arms["full"]["online_calls"] == 250
        assert arms["lazy"]["online_calls"] == sum(
            len(s.demand_indices(name, r)) for r in (0, 1, 2, 5, 6)
        )
        for base in ("lazy", "full"):
            net = arms[base]["online_calls"] - live["online_calls"]
            assert net == work[f"net_calls_avoided_vs_{base}"]
            if name == "100%":
                assert net > 0
    assert report["workloads"]["2%"]["net_calls_avoided_vs_lazy"] < 0


def test_s_nonconverged_fit_and_no_valid_anchor(monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("synthetic nonconvergence")

    monkeypatch.setattr(s, "least_squares", failed)
    report = s.run_track_s_cambridge_nonlinear({"a": [None, _z()]})
    assert not report["passed"] and not report["renewal_valid"]
    assert report["failed_fits"] == 1 and report["fit_attempts"] == 3
    assert not report["shadow_calls"]


def test_s_proof_unavailable_rebuilds_all(monkeypatch):
    original = s._box_bounds

    def fail_joint(a, b, current):
        if tuple(a) != tuple(b):
            raise ArithmeticError("synthetic domain failure")
        return original(a, b, current)

    monkeypatch.setattr(s, "_box_bounds", fail_joint)
    report = s.run_track_s_cambridge_nonlinear({"cell": [_z(), _z(0.0301)]})
    dense = report["workloads"]["100%"]
    live = dense["controllers"]["live"]
    assert live["failed_enclosures"] == live["online_calls"] == 50 and live["renewed"] == 0
    assert report["renewal_valid"] and not report["passed"]
    assert dense["net_calls_avoided_vs_lazy"] == dense["net_calls_avoided_vs_full"] == 0


def test_s_native_pybamm_dfn_portability(monkeypatch):
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")
    import pybamm as pb

    assert pb.__version__ == "26.12.0.0"
    called = []
    original = pb.ParameterValues.__init__

    def native_only(self, values=None, *args, **kwargs):
        if isinstance(values, str):
            called.append(values)
            assert values in ("Chen2020", "Marquis2019")
        original(self, values, *args, **kwargs)

    monkeypatch.setattr(pb.ParameterValues, "__init__", native_only)
    results = s.run_track_s_dfn_portability()
    json.dumps(results, allow_nan=False)
    assert set(called) == set(results) == {"Chen2020", "Marquis2019"}
    chen = results["Chen2020"]
    assert chen["exposure"] == "v2_holdout" and chen["status"] == "complete"
    assert chen["nominal_capacity_ah"] == 5 and chen["numerical_enclosures_supported"]
    assert chen["dfn_calls"] == chen["analytic_sqrt"]["scalar_evaluations"] == 3174
    audit = chen["audit"]
    assert (
        audit["wrong_actions"]
        == audit["stale_reads"]
        == audit["matched_indexed_clone_mismatches"]
        == 0
    )
    assert audit["group_renewals"] == 1200 and audit["leaf_renewals"] == 0
    assert not chen["passed"]  # The frozen gate requires both kinds of proof.
    for work in audit["workloads"].values():
        assert work["analytic_sqrt"]["dfn_calls"] == 0
        assert (
            work["analytic_sqrt"]["scalar_evaluations"]
            == work["controllers"]["LiveDepBlanket"]["queries"]
        )
    marquis = results["Marquis2019"]
    assert marquis["exposure"] == "newly_evaluated_after_exposure_check"
    assert marquis["nominal_capacity_ah"] == pytest.approx(0.680616)
    assert marquis["status"] == "cutoff" and "Maximum voltage" in marquis["reason"]
    assert marquis["failed_leg"]["index"] == 36 and marquis["failed_leg"]["duration_s"] == 132
    assert marquis["dfn_calls"] == 37 and marquis["analytic_sqrt"]["scalar_evaluations"] == 36
    for case in results.values():
        assert case["analytic_sqrt"]["dfn_calls"] == case["analytic_sqrt"]["sign_differences"] == 0


@pytest.fixture
def registration(tmp_path, monkeypatch):
    class RegistrationClock(datetime):
        instant = datetime(2026, 12, 18, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz):
            return cls.instant.astimezone(tz)

    monkeypatch.setattr(custody, "datetime", RegistrationClock)
    # Raw fake bytes intentionally have no possible ZIP directory.
    pins = {}
    for name in custody.CAMBRIDGE_SHA256:
        data = b"opaque synthetic bytes " + name.encode()
        (tmp_path / name).write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(custody, "_CAMBRIDGE_DIR", tmp_path)
    monkeypatch.setattr(custody, "CAMBRIDGE_SHA256", pins)
    monkeypatch.setattr(custody, "_GRANTS", {})
    monkeypatch.setenv("HEGEL_DQ_REGISTRATION_KEY", "12" * 32)
    monkeypatch.setenv("HEGEL_DQ_REGISTRY_ROOT", str(tmp_path / "registry"))
    monkeypatch.setattr(custody, "_environment_lock", lambda: {"python": "fixture"})
    # Use a synthetic checkout. Dirty-tree refusal is exercised separately.
    monkeypatch.setattr(custody, "_clean_commit", lambda root: "1" * 40)
    monkeypatch.setattr(custody, "_code_paths", lambda root: [root / "phase2_stub.py"])
    monkeypatch.setattr(custody, "_git", lambda root, *args: custody._PROTOCOL)
    (tmp_path / "phase2_stub.py").write_text("pass")
    protocol = tmp_path / custody._PROTOCOL
    protocol.parent.mkdir(parents=True)
    protocol.write_text("synthetic protocol")
    receipt = tmp_path / "registration.json"
    nodes = custody._synthetic_nodeids()
    progress = "".join(
        f"{node} PASSED [{100 * i // len(nodes):3}%]\n" for i, node in enumerate(nodes, 1)
    )
    fields = dict(
        protocol_path=protocol,
        authors=["test lead"],
        custodian="test custodian",
        registry_id="synthetic",
        marquis2019_exposure="synthetic exposure declaration",
        synthetic_test_output=(
            f"=== test session starts ===\nrootdir: {Path(__file__).resolve().parents[1]}\n"
            f"collecting ... collected {len(nodes)} items\n\n{progress}\n"
            f"=== {len(nodes)} passed in 0.5s ===\n"
        ),
        scoring_command=f'score --receipt "{receipt}" --output "{tmp_path / "confirmation.json"}"',
        cambridge_metadata=dict(
            provenance="synthetic",
            state="V",
            conditioning_cycles=30,
            cycle_ids_reset=True,
            discharge_definition="terminal_discharge_capacity",
        ),
        eth_catalogue_revision="test-revision",
        source_urls={
            k: f"https://test.invalid/{k}" for k in (*pins, *custody.ALLOWED_ETH_DATASETS)
        },
    )
    return receipt, tmp_path, fields


def test_registration_missing_incomplete_and_unsigned(registration, monkeypatch):
    path, root, fields = registration
    with pytest.raises(custody.CustodyViolationError, match="Missing"):
        custody.verify_registration_receipt(path, root)
    for field, invalid in (
        ("authors", []),
        ("marquis2019_exposure", ""),
        ("scoring_command", ""),
        ("synthetic_test_output", "1 failed, 3 passed"),
        ("source_urls", {}),
    ):
        with pytest.raises(custody.CustodyViolationError):
            custody.build_registration_receipt(path, root, **{**fields, field: invalid})
    monkeypatch.delenv("HEGEL_DQ_REGISTRATION_KEY")
    with pytest.raises(custody.CustodyViolationError, match="key"):
        custody.build_registration_receipt(path, root, **fields)
    assert not path.exists()


def test_registration_rejects_partial_or_failed_transcripts(registration):
    path, root, fields = registration
    transcript = fields["synthetic_test_output"]
    n = len(custody._synthetic_nodeids())
    statuses = ("error", "failed", "skipped", "deselected", "xfailed", "xpassed")
    for invalid in (
        "1 passed",
        f"{n} passed",
        transcript.replace(f"collected {n}", "collected 99"),
        transcript.replace(f"{n} passed", f"{n-1} passed"),
        *(transcript.replace("passed", f"passed, 1 {status}") for status in statuses),
        *(transcript.replace(name, "other.py") for name in custody._SUITES),
    ):
        with pytest.raises(custody.CustodyViolationError, match="transcript"):
            custody.build_registration_receipt(
                path, root, **dict(fields, synthetic_test_output=invalid)
            )


def test_registration_rejects_quiet_transcript_even_with_command_and_complete_progress():
    command = "+ /bin/pytest -W error -p no:cacheprovider " + " ".join(
        f"'Hegel Machine/tests/{name}'" for name in custody._SUITES
    )
    n = len(custody._synthetic_nodeids())
    progress = f"{'.' * 72} [{7200 // n:3}%]\n{'.' * (n-72)}     [100%]\n{n} passed in 3.00s"
    for invalid in (
        progress,
        command + "\n" + progress,
        command + "\n" + progress[1:],
        command + "\n" + "." * 100 + " [100%]\n100 passed in 3.00s",
        command.replace("wl_synthetic", "cs_synthetic") + "\n" + progress,
    ):
        with pytest.raises(custody.CustodyViolationError, match="transcript"):
            custody._check_transcript(invalid)


def test_registration_scoring_paths_checked_before_consumption(registration):
    path, root, fields = registration
    receipt = custody.build_registration_receipt(path, root, **fields)
    command = fields["scoring_command"]
    output = root / "confirmation.json"
    for actual, target, expected in (
        (root / "elsewhere", output, command),
        (path, root / "wrong", command),
        (path, output, command + " --repeat"),
    ):
        with pytest.raises(custody.CustodyViolationError, match="scoring paths|Scoring command"):
            custody.issue_custodian_token(
                actual,
                root,
                execute_one_shot=True,
                expected_command=expected,
                output_path=target,
            )
        assert not Path(receipt["one_shot_lock"]).exists()
        assert not Path(receipt["registry_lock"]).exists()


def test_registration_requires_tracked_protocol(registration, monkeypatch):
    path, root, fields = registration
    other = root / "protocol.md"
    other.write_bytes(fields["protocol_path"].read_bytes())
    with pytest.raises(custody.CustodyViolationError, match="protocol"):
        custody.build_registration_receipt(path, root, **dict(fields, protocol_path=other))
    monkeypatch.setattr(custody, "_git", lambda *args: "")
    with pytest.raises(custody.CustodyViolationError, match="protocol"):
        custody.build_registration_receipt(path, root, **fields)


def test_registration_requires_chronology_metadata(registration):
    path, root, fields = registration
    for key in ("provenance", "cycle_ids_reset", "discharge_definition"):
        metadata = fields["cambridge_metadata"].copy()
        del metadata[key]
        with pytest.raises(custody.CustodyViolationError, match="metadata"):
            custody.build_registration_receipt(
                path, root, **dict(fields, cambridge_metadata=metadata)
            )


def test_registration_manifest_covers_only_phase2():
    root = Path(custody.__file__).resolve().parents[4]
    project = root / "Hegel Machine"
    expected = {
        project / "src/hegel_machine/hegel_dq" / f"phase2_{module}.py"
        for module in (
            "common",
            "custodian",
            "external_runner",
            "track_c",
            "track_s",
            "track_l",
            "track_w",
        )
    }
    expected.update(project / "tests" / name for name in custody._SUITES)
    assert set(custody._code_paths(root)) == expected


def test_registry_id_is_one_shot_across_receipt_directories(registration):
    path, root, fields = registration
    other = root / "other" / path.name
    other.parent.mkdir()
    a = custody.build_registration_receipt(path, root, **fields)
    b = custody.build_registration_receipt(
        other,
        root,
        **dict(fields, scoring_command=fields["scoring_command"].replace(str(path), str(other))),
    )
    assert a["one_shot_lock"] != b["one_shot_lock"]
    assert a["registry_lock"] == b["registry_lock"]
    custody.issue_custodian_token(path, root, execute_one_shot=True)
    assert Path(a["registry_lock"]).is_file()
    with pytest.raises(custody.CustodyViolationError, match="One-shot"):
        custody.issue_custodian_token(other, root, execute_one_shot=True)
    assert not Path(b["one_shot_lock"]).exists()


def test_registration_rejects_registry_relocation(registration, monkeypatch):
    path, root, fields = registration
    custody.build_registration_receipt(path, root, **fields)
    monkeypatch.setenv("HEGEL_DQ_REGISTRY_ROOT", str(root / "other"))
    with pytest.raises(custody.CustodyViolationError, match="registry_lock"):
        custody.issue_custodian_token(path, root, execute_one_shot=True)


def test_registration_opaque_pins_and_single_execution(registration):
    path, root, fields = registration
    receipt = custody.build_registration_receipt(path, root, **fields)
    assert receipt == custody.verify_registration_receipt(path, root)
    assert (
        receipt["study_seed"] == 20261218
        and receipt["cambridge_sha256"] == custody.CAMBRIDGE_SHA256
    )
    assert (
        receipt["synthetic_test_sha256"]
        == hashlib.sha256(fields["synthetic_test_output"].encode()).hexdigest()
    )
    assert receipt["code_sha256"]["phase2_stub.py"] == hashlib.sha256(b"pass").hexdigest()
    assert receipt["protocol_sha256"] == hashlib.sha256(b"synthetic protocol").hexdigest()
    with pytest.raises(custody.CustodyViolationError):
        custody.build_registration_receipt(path, root, **fields)
    with pytest.raises(custody.CustodyViolationError, match="execute_one_shot"):
        custody.issue_custodian_token(path, root)
    token = custody.issue_custodian_token(path, root, execute_one_shot=True)
    assert Path(receipt["one_shot_lock"]).is_file()
    for verify in (
        custody.verify_registration_receipt,
        lambda p, r: custody.issue_custodian_token(p, r, execute_one_shot=True),
    ):
        with pytest.raises(custody.CustodyViolationError, match="One-shot"):
            verify(path, root)
    paths = (root / "EIS_data.zip", root / "Capacity_data.zip")
    with pytest.raises(custody.CustodyViolationError):
        custody.require_custodian_token(token, *reversed(paths))
    assert custody.require_custodian_token(token, *paths) == fields["cambridge_metadata"]
    with pytest.raises(custody.CustodyViolationError):
        custody.require_custodian_token(token, *paths)


@pytest.mark.parametrize("release", ["wt_pressure_control_v1", "lt_proximal_v1", "wt_unknown_v1"])
def test_registration_excluded_ids(registration, release):
    path, root, fields = registration
    with pytest.raises(custody.CustodyViolationError, match="Excluded"):
        custody.build_registration_receipt(
            path, root, **dict(fields, scoring_command=f"score {release}")
        )
    custody.build_registration_receipt(path, root, **fields)
    with pytest.raises(custody.CustodyViolationError, match="Excluded"):
        custody.verify_registration_receipt(path, root, requested_eth_datasets=[release])
    with pytest.raises(custody.CustodyViolationError, match="Excluded"):
        custody.issue_custodian_token(
            path, root, execute_one_shot=True, requested_eth_datasets=release
        )


@pytest.mark.parametrize(
    "name", ["phase2_stub.py", custody._PROTOCOL, "EIS_data.zip", "Capacity_data.zip"]
)
def test_registration_rejects_changed_inputs(registration, name):
    path, root, fields = registration
    custody.build_registration_receipt(path, root, **fields)
    custody.datetime.instant += timedelta(seconds=1)
    (root / name).write_bytes(b"changed")
    with pytest.raises(custody.CustodyViolationError, match="mismatch"):
        custody.verify_registration_receipt(path, root)


def test_registration_rejects_future_timestamp(registration):
    path, root, fields = registration
    custody.build_registration_receipt(path, root, **fields)
    custody.datetime.instant -= timedelta(seconds=1)
    with pytest.raises(custody.CustodyViolationError, match="Future registration timestamp"):
        custody.verify_registration_receipt(path, root)


def test_registration_tamper_and_preexisting_lock(registration):
    path, root, fields = registration
    receipt = custody.build_registration_receipt(path, root, **fields)
    Path(receipt["one_shot_lock"]).write_text("completed")
    with pytest.raises(custody.CustodyViolationError, match="One-shot"):
        custody.verify_registration_receipt(path, root)
    receipt["protocol_sha256"] = "a" * 64
    path.chmod(0o600)
    path.write_text(json.dumps(receipt))
    with pytest.raises(custody.CustodyViolationError, match="signature"):
        custody.verify_registration_receipt(path, root)


def test_dirty_checkout_refused_before_hashing(monkeypatch):
    root = Path(custody.__file__).resolve().parents[4]

    def dirty(checkout, *args):
        return str(root) if "rev-parse" in args else " M changed.py"

    monkeypatch.setattr(custody, "_git", dirty)
    with pytest.raises(custody.CustodyViolationError, match="Dirty code"):
        custody._clean_commit(root)


def test_signed_first_release_pins_no_replacement(registration):
    path, root, fields = registration
    a, b = custody.ALLOWED_ETH_DATASETS[:2]
    blob = b"synthetic bytes"
    fields["published_eth_sha256"] = {a: hashlib.sha256(blob).hexdigest(), b: "f" * 64}
    custody.build_registration_receipt(path, root, **fields)
    token = custody.issue_custodian_token(
        path, root, execute_one_shot=True, requested_eth_datasets=[a, b]
    )

    def pin(name):
        checks = dict.fromkeys(
            ("provenance", "release", "no_prior_duplicates", "schema", "units", "chronology"), True
        )
        return custody.pin_eth_release(
            token,
            name,
            blob,
            source_url=fields["source_urls"][name],
            catalogue_revision=fields["eth_catalogue_revision"],
            checks=checks,
        )

    assert pin(a)["sha256"] == fields["published_eth_sha256"][a]
    with pytest.raises(custody.CustodyViolationError, match="checksum"):
        pin(b)
    for name in (a, b, custody.ALLOWED_ETH_DATASETS[2]):
        with pytest.raises(custody.CustodyViolationError):
            pin(name)


def test_native_digest_tamper_and_supersession():
    events = c.run_track_c(_cells(10))["native_events"]
    sealed = s.audit_native_replay(events)
    issue = next(row for row in events if row["event"] == "issue")
    issue["commitment"]["predictions"]["update"] = 99
    assert not s.audit_native_replay(events)["passed"]
    assert not s.audit_native_replay(events[:-1], expected_log_sha256=sealed["event_log_sha256"])[
        "passed"
    ]
    key = {"track": "W", "scope": "rpm", "epoch": 0}
    stale = s.audit_native_replay(
        [
            dict(key, event="update", revision=0),
            dict(key, event="update", revision=1),
            dict(key, event="read", revision=0),
        ]
    )
    assert not stale["passed"] and stale["stale_reads"] == 1


def test_c_terminal_discharge_uses_final_sample_and_rejects_multiple_legs():
    eis, cap, md = _tables()
    md.update(discharge_definition="terminal_discharge_capacity", discharge_step="D")
    md["capacity_columns"].update(step="step", time="seconds")
    for name in cap:
        cap[name] = (
            b"t\tQ\tstep\tseconds\n1\t100\tD\t1\n" b"3\t101\tC\t1\n3\t90\tD\t2\n3\t80\tD\t3\n"
        )
    records = c.parse_cambridge_records(eis, cap, md)
    assert records["cell_records"]["25C01"].capacities == {1: 100, 3: 80}
    cap["cap0"] += b"3\t0\tC\t4\n3\t105\tD\t5\n"
    result = c.parse_cambridge_records(eis, cap, md)
    assert result["status"] == "unsupported" and "multiple discharge" in result["diagnostics"][0]


def test_c_adverse_carryover_and_temperature_gate():
    records = _cells(10)
    for cell in c.HOT_CELLS[2:]:
        record = records[cell]
        for i, t in enumerate(record.visits):
            # A correct high pilot followed by high labels that the correction wrongly rejects.
            record.capacities[t + 1] = record.capacities[1] * (0.902 if i % 5 == 0 else 0.99)
    report = c.run_track_c(records)
    assert report["status"] == "fail" and report["temperature_pp"]["45C"] < 0
    carry = report["cells"]["45C02"]["correct_pilot_carryover"]
    assert carry["update"] == carry["paired_excess"] == 1
    assert carry["no_update"] == 0


def test_s_timing_randomized_pairs_and_warmup(monkeypatch):
    order = []
    values = iter(i for j in (999, 4, 1, 5, 3, 2) for _ in range(5) for i in (0, j))
    clocks = iter(list(values) * 5)
    monkeypatch.setattr(s, "perf_counter", lambda: next(clocks))
    monkeypatch.setattr(s, "_execute", lambda name, demand, fits: order.append((demand, name)))
    times = s._timing({})
    assert len(order) == 5 * 6 * 5
    for demand in s.DEMANDS:
        assert set(times[demand].values()) == {3}
        arms = [arm for d, arm in order if d == demand]
        rounds = [tuple(arms[i : i + 5]) for i in range(0, 30, 5)]
        assert len(set(rounds)) > 1
        assert all(set(row) == {"direct", "full", "lazy", "live", "indexed"} for row in rounds)
