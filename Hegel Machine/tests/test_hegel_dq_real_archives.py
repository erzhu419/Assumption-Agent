"""Offline contracts for the staged V2 MCOS tables and physical light tunnel."""

import builtins
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hegel_machine.hegel_dq import (
    audit_causal_chamber,
    audit_libforsecuse,
    load_libforsecuse_raw,
    load_metas_csv,
    real_signal_audit as audit,
    verify_metas,
)

DATA = Path(
    os.environ.get("HEGEL_DQ_DATA_DIR", "/home/erzhu419/mine_code/Asumption Agent/data/hegel_dq")
)
MAT = DATA / "libforsecuse_raw_v2/LCT_Data.mat"
METAS = DATA / "metas_processed/frequency-space_spline-interp_v1-3.txt"
CHAMBER = DATA / "causal_chamber"


def _require_files(*paths):
    for path in paths:
        if not path.is_file():
            pytest.skip(f"Staged archive file absent at {path}")


@pytest.fixture(autouse=True)
def read_only(monkeypatch):
    """Forbid writes through ordinary Python, pathlib, pandas and low-level file opens."""

    def guard(opener):
        def checked(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                pytest.fail(f"Unexpected write to {file}")
            return opener(file, mode, *args, **kwargs)

        return checked

    os_open = os.open

    def checked_os_open(path, flags, *args, **kwargs):
        if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND):
            pytest.fail(f"Unexpected write to {path}")
        return os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    monkeypatch.setattr(os, "open", checked_os_open)


def test_mcos_relationships_and_preserved_source_discrepancies():
    _require_files(MAT)
    tables = load_libforsecuse_raw(MAT)
    assert {key: len(frame) for key, frame in tables.items()} == {
        "metadata": 13,
        "exps": 5479,
        "data_EIS": 317152,
        "data_NFRA": 26586,
    }
    meta, ex = tables["metadata"], tables["exps"]
    assert set(meta.Institution) == {f"Institution {i}" for i in range(1, 7)}
    assert ex.Cell_ID.nunique() == 34
    assert (ex.Qcap_mAh > 0).sum() == 5422
    assert (ex.nFreqExp_EIS > 0).sum() == 5479
    assert (ex.nFreqExp_NFRA > 0).sum() == 986
    assert (ex.Qcap_mAh == -1).sum() == 57
    for kind in ("EIS", "NFRA"):
        data = tables["data_" + kind]
        counts = ex["nFreqExp_" + kind]
        assert len(data) == counts.sum()
        grouped = data.groupby(["LCT_ID", "Cell_ID", "nCycle", "SOC"], sort=False)
        np.testing.assert_array_equal(grouped.size(), counts[counts > 0])
        np.testing.assert_array_equal(data.SOH, ex.SOH.repeat(counts))
        delta = data.Qcap_mAh.to_numpy() - ex.Qcap_mAh.repeat(counts).to_numpy()
        if kind == "EIS":
            assert not delta.any()
        else:
            assert np.count_nonzero(delta) == 8603
            assert abs(delta).max() == pytest.approx(154.296)
            assert set(data.loc[delta != 0, "Cell_ID"]) == {"Inst2-06", "Inst2-07"}


def test_metas_matching_is_keyed_and_corruption_fails():
    _require_files(MAT, METAS)
    tables, metas = load_libforsecuse_raw(MAT), load_metas_csv(METAS)
    check = verify_metas(tables, metas.sample(frac=1, random_state=31))
    assert check["matched_rows"] == 4297 and check["matched_cells"] == 26
    external = check["raw_checks"]["external_sites"]
    fifth, sixth = external["Institution 5"], external["Institution 6"]
    assert fifth["cells"] == sixth["cells"] == 4
    assert fifth["EIS_hardware"] == "Gamry Ref 3000"
    assert fifth["cycling_hardware"] == "BaSyTec XCTS"
    assert fifth["cycle_zero_capacity_missing"]
    assert fifth["log_linear_2kHz_imag_shift_vs_1_to_4_ohm"] > 0
    assert sixth["EIS_hardware"] == sixth["cycling_hardware"] == "BioLogic VMP3"
    assert sixth["cycle_zero_capacity_shift_vs_1_to_4_mAh"] == pytest.approx(-204.3595605)
    assert check["exact_frequency_pairs"] == 11579
    assert check["frequency_pairs"] == 261397
    assert check["max_exact_complex_diff_ohm"] < 1e-12
    for key in ("max_abs_Qcap_mAh_diff", "max_abs_SOH_diff"):
        assert check[key] < 1e-4
    for stats in check["by_institution"].values():
        for key in (
            "median_abs_Zreal_ohm_diff",
            "median_abs_Zimag_ohm_diff",
            "max_row_median_complex_diff_ohm",
        ):
            assert stats[key] < 1e-4
    altered = metas.copy()
    altered.loc[1, "Qcap_mAh"] += 0.001
    with pytest.raises(ValueError, match="Qcap_mAh"):
        verify_metas(tables, altered)
    altered = metas.copy()
    altered.iloc[0, 12:] += 0.01
    with pytest.raises(ValueError, match="METAS"):
        verify_metas(tables, altered)
    tables["data_EIS"].loc[1234, "SOC"] = 99
    with pytest.raises(ValueError, match="EIS.SOC"):
        verify_metas(tables, metas)


def test_external_site_metadata_swap_fails_verification():
    """P2-01. METAS has no rows for the 1,146 spectra affected by this swap."""
    _require_files(MAT, METAS)
    tables, metas = load_libforsecuse_raw(MAT), load_metas_csv(METAS)
    meta = tables["metadata"]
    swap = {"Institution 5": "Institution 6", "Institution 6": "Institution 5"}
    external = meta.loc[meta.Institution.isin(swap), "LCT_ID"]
    assert tables["exps"].LCT_ID.isin(external).sum() == 1146
    assert not metas.LCT_ID.isin(external).any()
    meta["Institution"] = meta.Institution.replace(swap)
    with pytest.raises(ValueError, match="Institution 5 metadata"):
        verify_metas(tables, metas)


def test_external_site_measurements_must_support_ptb_assignment():
    _require_files(MAT, METAS)
    tables, metas = load_libforsecuse_raw(MAT), load_metas_csv(METAS)
    eis = tables["data_EIS"]
    fifth = eis.Cell_ID.str.startswith("Inst5-")
    eis.loc[fifth, "Zimag_ohm"] *= -1
    with pytest.raises(ValueError, match="Institution 5.*2 kHz"):
        verify_metas(tables, metas)
    eis.loc[fifth, "Zimag_ohm"] *= -1
    # Preserve SOH ratios and agreement across tables while reversing the capacity shift.
    for frame in (tables["exps"], eis):
        sixth = frame.Cell_ID.str.startswith("Inst6-") & frame.Qcap_mAh.gt(0)
        frame.loc[sixth, "Qcap_mAh"] *= 2
    with pytest.raises(ValueError, match="Institution 6.*cycle-zero"):
        verify_metas(tables, metas)


def _check_score(stats):
    for target in ("Qcap_mAh", "SOH"):
        score = stats[target]
        assert score["rmse"] + 1e-12 >= score["mae"] >= 0
        assert 0 <= score["decision_accuracy"] <= 1
        assert set(score["models"]) == {"ridge", "random_forest", "extra_trees"}
        agreed = score["unanimous_n"]
        wrong = score["unanimous_wrong_n"]
        assert 0 <= wrong <= agreed <= stats["n"]
        assert score["unanimity"] == agreed / stats["n"]
        assert score["unanimous_wrong_rate"] == wrong / stats["n"]
        assert score["error_given_unanimity"] == (wrong / agreed if agreed else None)


def test_six_lab_blind_transfer_and_triplet_coverage():
    _require_files(MAT, METAS)
    result = audit_libforsecuse(MAT, METAS)
    json.dumps(result, allow_nan=False)
    assert result["leakage_checks"]["disjoint_cells_checked"]
    assert result["leakage_checks"]["predictors"] == ["real(Z)", "imag(Z)"]
    inventory = result["inventory"]
    assert [inventory[str(i)]["cells"] for i in range(1, 7)] == [10, 6, 6, 4, 4, 4]
    assert inventory["5"]["initial_capacity_mAh_median"] is None
    assert inventory["5"]["first_measured_cycle_range"] == [2, 2]
    assert inventory["6"]["shift_from_pooled_1_to_4"]["initial_capacity_mAh"] == pytest.approx(
        -204.3595605
    )
    assert len(result["protocol"]["excluded_incomplete_spectra"]) == 2
    adversary = result["grid_adversary"]
    assert adversary["native"]["balanced_accuracy"] > 0.95
    assert adversary["aligned"]["balanced_accuracy"] == pytest.approx(1 / 6)
    assert adversary["aligned"]["distinct_grids"] == 1
    boundary = result["boundary"]
    assert (boundary["triplets"], boundary["labeled_triplets"]) == (904, 895)
    assert boundary["triplets_by_soc"]["20/50/80"] == 870
    assert set(boundary["bands"]) == {"low", "mid", "high"}
    for site in inventory:
        train = result["protocol"]["training_sites"][site]
        assert set(train) == {1, 2, 3, 4} - {int(site)}
        _check_score(result["raw_loio"][site])
        for band in boundary["bands"].values():
            guard = band["guard_by_site"][site]
            assert guard["abstention_rate"] == guard["abstained"] / guard["labeled"]
            assert set(band["methods"]) == {"raw", "middle", "two_state", "anchored", "invariant"}
            for name, estimates in band["methods"].items():
                _check_score(estimates[site])
                n = guard["labeled"] - (guard["abstained"] if name == "invariant" else 0)
                assert estimates[site]["n"] == n
            raw = band["methods"]["raw"][site]
            paired = raw.get("on_ratio_support", raw)
            invariant = band["methods"]["invariant"][site]
            assert paired["n"] == invariant["n"]
            delta = band["invariant_minus_raw_matched"][site]["SOH"]["rmse"]
            assert delta == pytest.approx(invariant["SOH"]["rmse"] - paired["SOH"]["rmse"])
    assert result["raw_loio"]["pooled_clean"]["n"] == 4298
    assert boundary["bands"]["high"]["guard_by_site"]["5"]["abstained"] == 44


def test_held_out_targets_site_numbers_and_identifiers_cannot_change_predictions():
    rng = np.random.default_rng(390)
    sites = np.repeat(np.arange(1, 7), 10)
    rows = pd.DataFrame(
        {
            "site": sites,
            "Cell_ID": np.repeat(np.arange(12), 5),
            "Qcap_mAh": rng.normal(2400, 120, len(sites)),
            "SOH": rng.uniform(0.6, 1, len(sites)),
        }
    )
    z = rng.normal(size=(len(sites), 4)) + 1j * rng.normal(size=(len(sites), 4))
    expected = audit._blind_predictions(z, rows)
    altered = rows.copy()
    altered["Cell_ID"] = 100 - rows.Cell_ID
    altered["site"] = rows.site.map({1: 3, 2: 1, 3: 4, 4: 2, 5: 6, 6: 5})
    # No capacity model can see either external target, even in another fold.
    altered.loc[sites >= 5, ["Qcap_mAh", "SOH"]] = np.nan
    np.testing.assert_array_equal(expected, audit._blind_predictions(z, altered))
    altered.loc[sites == 1, ["Qcap_mAh", "SOH"]] = -100
    np.testing.assert_array_equal(
        expected[sites == 1], audit._blind_predictions(z, altered)[sites == 1]
    )
    rows.loc[0, "Cell_ID"] = rows.Cell_ID.iloc[-1]
    with pytest.raises(ValueError, match="overlap"):
        audit._blind_predictions(z, rows)


def test_guard_is_per_triplet_and_rejects_the_entire_band():
    z = np.array([[[1j, 2], [0, 0], [1e-5, 1]], [[1, 2j], [0, 0], [2j, 4]]])
    valid, ratio = audit._ratio(z)
    np.testing.assert_array_equal(valid, [False, True])
    np.testing.assert_allclose(ratio, [[-0.5j, 0.5j]])


def _require_chamber():
    for dataset in audit._CC_DATASETS:
        if not any((CHAMBER / dataset).glob("*.csv")):
            pytest.skip(f"Staged CSV archive absent for {dataset}")


def test_optical_physical_checks_and_matched_controls():
    _require_chamber()
    result = audit_causal_chamber(CHAMBER)
    json.dumps(result, allow_nan=False)
    assert result["leakage_checks"]["label_permutation_invariant"]
    assert sum(group["experiments"] for group in result["archive"].values()) == 100
    assert result["missing_requested_experiments"] == ["uniform_diode_vis_3_strong"]
    assert result["saturation"]["rows"] == 84300
    assert result["saturation"]["rate"] == {"vis_1": 0, "vis_2": 0, "vis_3": 0}
    assert result["malus"]["n"] == 22000
    assert result["malus"]["r2"] == pytest.approx(0.9705218209138127)
    assert result["malus"]["rmse"] == pytest.approx(22.50001872466213)
    cross = result["cross_axis"]
    for scores in cross["methods"].values():
        matrix = np.asarray(scores["confusion_matrix"])
        np.testing.assert_array_equal(matrix.sum(1), [20, 80, 80])
        assert scores["n"] == 180
        assert scores["accuracy"] == np.trace(matrix) / 180
        assert scores["false_law_revision_rate"] == scores["false_law_revision_count"] / 180
    assert cross["methods"]["crossed_angle"]["accuracy"] == 1
    assert cross["methods"]["passive_vis_3"]["accuracy"] == 94 / 180
    assert cross["scrambled_angle_control"]["accuracy"] < 0.8
    assert cross["encoder_adjudication"]["movement_vs_experiment"]["accuracy"] == 179 / 180
    gain = result["common_gain"]
    fixed = gain["fixed_angles"]
    assert fixed["pairs"] == 3257 and fixed["max_abs_delta_difference_deg"] == 0
    assert fixed["downstream_only"]["accuracy"] == 6240 / 6514
    assert fixed["with_vis_1"]["accuracy"] == 6430 / 6514
    for name, pairs in (("identical_downstream", 2), ("identical_relative_angle", 35)):
        assert gain[name]["pairs"] == pairs
        assert gain[name]["downstream_only"]["accuracy"] == 0.5
        assert gain[name]["with_vis_1"]["accuracy"] > 0.95


def test_calibrated_noise_floor_and_control_cutoff_exclude_test_windows(monkeypatch):
    _require_chamber()
    loaded = audit._cc_read(CHAMBER)
    monkeypatch.setattr(audit, "_cc_read", lambda root: loaded)
    cross = audit_causal_chamber(CHAMBER)["cross_axis"]
    baseline = cross["methods"]["crossed_with_reference"]
    assert baseline["noise_floor_counts"] == 1
    assert (baseline["false_law_revision_count"], baseline["n"]) == (83, 180)
    calibrated = cross["calibrated_noise_floor"]
    assert calibrated["method"] == "crossed_with_reference"
    assert (calibrated["calibration_rows"], calibrated["control_windows"]) == (6000, 60)
    assert calibrated["noise_floor_counts"] == pytest.approx(4.136, abs=0.001)
    assert calibrated["false_law_revision_cutoff"] == pytest.approx(1.31478, abs=0.0001)
    assert (calibrated["false_law_revision_count"], calibrated["n"]) == (0, 180)
    assert calibrated["false_law_revision_rate"] == 0

    # Distort the clean and intervened test episodes, leaving both reference splits intact.
    standard = loaded[0]["lt_interventions_standard_v1"]
    for rows in standard.values():
        rows.iloc[-1000:, rows.columns.get_loc("vis_3")] += 500
    changed = audit_causal_chamber(CHAMBER)["cross_axis"]["calibrated_noise_floor"]
    for key in ("noise_floor_counts", "fractional_noise", "false_law_revision_cutoff"):
        assert changed[key] == calibrated[key]
    assert changed["false_law_revision_count"] == 180


def test_optical_projection_removes_absolute_commands_and_forbidden_columns():
    rng = np.random.default_rng(17)
    n = audit._CC_BLOCK * 3
    allowed = ["vis_1", "vis_2", "vis_3", "pol_1", "pol_2"]
    frame = pd.DataFrame(rng.integers(0, 91, (n, len(allowed))), columns=allowed)
    altered = frame.copy()
    altered["pol_1"] += np.repeat([80, 40, 0], audit._CC_BLOCK)
    altered["pol_2"] -= np.repeat([0, 40, 80], audit._CC_BLOCK)
    for col in (
        "intervention",
        "experiment",
        "flag",
        "angle_1",
        "angle_2",
        "t_vis_3",
        "diode_vis_3",
    ):
        altered[col] = rng.permutation(n)
    for crossed in (True, False):
        original = audit._cc_blind(frame, crossed=crossed)
        projected = audit._cc_blind(altered, crossed=crossed)
        for expected, actual in zip(original, projected, strict=True):
            np.testing.assert_array_equal(expected, actual)


def test_cli_writes_only_the_three_named_reports(monkeypatch):
    # Exercise the writer in memory. The separate simulation report must be left alone.
    out = Path("phase0-in-memory")
    captured = {}
    monkeypatch.setattr(audit, "audit_libforsecuse", lambda *args: {"battery": 1})
    monkeypatch.setattr(audit, "audit_causal_chamber", lambda *args: {"chamber": 2})
    monkeypatch.setattr(audit, "_provenance", lambda *args: {})
    monkeypatch.setattr(audit, "_g0_summary", lambda *args: {"gate": "G0"})
    monkeypatch.setattr(Path, "mkdir", lambda path, **kwargs: None)
    monkeypatch.setattr(Path, "is_file", lambda path: False)

    def capture(path, text, encoding):
        assert encoding == "utf-8"
        assert path not in captured
        captured[path] = json.loads(text)

    monkeypatch.setattr(Path, "write_text", capture)
    assert audit.main(["--data-dir", str(DATA), "--out-dir", str(out)]) == 0
    assert captured == {
        out / "libforsecuse_signal_audit.json": {"battery": 1},
        out / "causal_chamber_signal_audit.json": {"chamber": 2},
        out / "phase0_g0_summary.json": {"gate": "G0", "provenance": {}},
    }
