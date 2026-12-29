"""Offline O2 LP contract tests, including a complete Turn-15 CLI replay."""

from fractions import Fraction
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
from scipy.sparse import csr_matrix

PROJECT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT / "scripts/hegel_contingency/compute_o2_shared_lp.py"
DEV = (PROJECT / "docs/hegel_contingency/turn15_receipts"
       / "t15_o2_v2_shared_frontier_dev_crit_receipt.json")
PIN = "e5b2500855c2648b65e378353e9ebf77bffe105e58808ca328531f9bedecc8ee"
with patch.object(sys, "path", [str(PROJECT / "src"), str(SCRIPT.parent), *sys.path]):
    import compute_o2_shared_lp as cli
    from hegel_contingency import causal_frontier_o2 as o2
    from hegel_contingency import shared_lower_bound_o2 as lp
    from hegel_contingency.canonical import canonical_digest
    from hegel_contingency.causal_frontier_o2 import (
        _history_split, pre_decision_info_key, root_from_receipt,
    )


def _record(i, *, gear_tick=None):
    gears = [1] * 157
    if gear_tick is not None:
        gears[gear_tick] = 0
    # Only the first root has an occupied interval. The others can cruise freely.
    return dict(
        root_id=i, root_uid=f"r{i}", variant_uid=f"v{i}", family_uid="family",
        criticality_stratum="S0", gear=0 if i == 0 else 1, mechanism="occ_ped_dart",
        v_ref=12.0, m_safe=False, b0_safe=False, m_er_safe=False,
        obs_delay_s=0.0, sightline_m=50.0, hazard_near_m=61.0, hazard_far_m=67.0,
        hazard_onset_tick=95, hazard_radius_m=0.4,
        hazard_y_m=[0.0 if i == 0 and 105 <= t <= 115 else 3.0 for t in range(157)],
        occ_near_m=None, occ_y_m=3.0, follower_gap_m=25.0, follower_speed_mps=12.0,
        follower_delay_s=1.3, completion_m=101.0, prehistory_s=3.5,
        b0_speed_mps=[12.0] * 157, b0_brake=[0.0] * 157, b0_steer=[0.0] * 157,
        b0_accel_mps2=[0.0] * 157, metadata=dict(b0_gears=gears))


@pytest.mark.parametrize("count", [2, 3])
def test_shared_constraints_and_gear_sensitivity(count):
    roots = [root_from_receipt(_record(i, gear_tick=t))
             for i, t in enumerate([None, 80, 44][:count])]
    row = lp.solve_class(roots)
    assert row["independent_loose_sum"] < row["shared_loose_sum"]
    assert row["independent_tight_sum"] < row["shared_tight_sum"]
    assert row["shared_tight_gear_free_sum"] < row["shared_tight_sum"]
    for name, check in row["dual_verification"].items():
        primal = row[name + "_sum"]
        dual = Fraction(check["dual_fraction_str"])
        delta = dual - Fraction.from_float(primal)
        assert check["absolute_duality_gap"] == float(abs(delta)) < 1e-13
        assert check["dual_minus_solver_primal_excess"] == float(max(0, delta))

    # Full braking in every gear must reproduce the gear-free sensitivity.
    full = root_from_receipt(dict(_record(0), gear=1))
    assert lp.solve_class([full, *roots[1:]])["shared_tight_sum"] == pytest.approx(
        row["shared_tight_gear_free_sum"], abs=1e-12, rel=0)


@pytest.mark.parametrize("count", [2, 3])
def test_exact_dual_below_known_feasible_primal(count):
    # One unavoidable 0.5 speed deficit in the preloaded FIFO. Coasting
    # realizes the optimum, and the objective coefficient is exactly 1/2048.
    roots = []
    for i in range(count):
        record = dict(_record(i), v_ref=2048 / 157, hazard_y_m=[3.0] * 157)
        record["b0_speed_mps"][1] = 12.5
        roots.append(root_from_receipt(record))
    row = lp.solve_class(roots)
    for name, check in row["dual_verification"].items():
        primal = row[name + "_sum"]
        assert primal == Fraction(count, 4096)
        dual = Fraction(check["dual_fraction_str"])
        assert dual <= primal
        assert abs(primal - float(dual)) < 1e-12


def test_applied_gear_80_cannot_split_at_issue_80():
    hazard = root_from_receipt(_record(0))
    free = root_from_receipt(_record(1, gear_tick=80))
    assert pre_decision_info_key(hazard, (), 80) == pre_decision_info_key(free, (), 80)
    assert _history_split(hazard, free) == 81
    assert pre_decision_info_key(hazard, (), 81) != pre_decision_info_key(free, (), 81)

    # A contemporaneous observation has to change at 81 to give the same LP.
    # The extra root splits at 45 and cannot release this pair early.
    early = root_from_receipt(_record(2, gear_tick=44))

    def shared(other):
        return lp.solve_class([hazard, early, other])["shared_tight_sum"]

    def observed_at(t):
        other = _record(1)
        other["b0_accel_mps2"][t] = 0.1
        return root_from_receipt(other)

    assert shared(observed_at(80)) < shared(free) == shared(observed_at(81))


def test_dual_sign_projection_and_exact_reduced_costs():
    # A float dot product would round the first reduced cost to zero.
    matrix = csr_matrix([[-0.1, 0.2], [1.0, -1.0]])
    dual = lp._exact_dual(matrix, [0.3, 10.0], [0.1 * 0.1, -0.1],
                          [(-2.0, 3.0), (0.0, 4.0)], [-0.1, 1.0])
    tenth = Fraction.from_float(0.1)
    residual = Fraction.from_float(0.1 * 0.1) - tenth * tenth
    assert residual > 0
    assert dual == -tenth * Fraction.from_float(0.3) - 2 * residual + 4 * (2 * tenth**2 - tenth)


def test_solver_rounding_can_hide_a_positive_dual_excess():
    # The exact product of two adjacent-to-one binary64 numbers rounds down.
    number = 1.0 + 2**-52
    problem = lp._LP()
    problem.variables(1, (number, number), cost=number)
    with patch.object(lp, "linprog", wraps=lp.linprog) as solver:
        primal, check = problem.solve()
    options = solver.call_args.kwargs["options"]
    assert options["primal_feasibility_tolerance"] == lp.SOLVER_PRIMAL_TOLERANCE
    dual = Fraction(check["dual_fraction_str"])
    assert dual == Fraction.from_float(number) ** 2
    assert float(dual) == primal < dual
    assert check["absolute_duality_gap"] == check["dual_minus_solver_primal_excess"] == 2**-104


@pytest.mark.parametrize("marker", [
    "replication_sealed", "unopened_confirmation", "cert_cohort", "fresh_selection",
    "selection", "selection_v3", "selection_v4", "certification", "town11",
    "sealed_T", "Track N", "Bench2Drive 220", "Halos", "town%2531%2531",
    "CERT-COHORT", "track%2520N", "Bench2Drive_0.0.4_val", "selectionHoldout",
], ids=lambda _: "blocked")
def test_firewall_precedes_open(tmp_path, marker):
    target = tmp_path / marker / "example.jsonl"
    alias = tmp_path / "dev.json"
    assert lp.validate_dev_path is cli.validate_dev_path is o2.validate_dev_path
    assert lp.validate_dev_path(alias) == alias
    alias.symlink_to(target)
    with patch.object(Path, "open") as opened, patch("builtins.open") as builtin:
        for source in (target, alias):
            with pytest.raises(ValueError, match="FIREWALL"):
                lp.compute_shared_lp(source, expected_input_sha256=PIN)
            with pytest.raises(ValueError, match="FIREWALL"):
                cli.main(["--input-receipt", str(source), "--expected-input-sha256", PIN,
                          "--output", str(tmp_path / "new.json")])
        opened.assert_not_called()
        builtin.assert_not_called()


@pytest.mark.parametrize("args,missing", [
    ([], "--expected-input-sha256"),
    (["--historical-reproduction"], "--expected-input-sha256"),
    (["--expected-input-sha256", PIN, "--allow-synthetic"], "--allow-synthetic"),
])
def test_cli_requires_pin_and_excludes_synthetic_mode(tmp_path, capsys, args, missing):
    output = tmp_path / "bound.json"
    with pytest.raises(SystemExit) as error:
        cli.main(["--input-receipt", str(DEV), "--output", str(output), *args])
    assert error.value.code == 2
    assert missing in capsys.readouterr().err
    assert not output.exists()


def test_cli_refuses_overwrite_and_checks_pin_before_decode(tmp_path):
    source, out = tmp_path / "dev.json", tmp_path / "bound.json"
    source.write_bytes(b"invalid")
    args = ["--input-receipt", str(source), "--output", str(out)]
    with pytest.raises(ValueError, match="SHA-256"):
        cli.main([*args, "--expected-input-sha256", PIN])
    assert not out.exists()
    source.write_text('{"N": 2, "N": 2}', encoding="utf-8")
    args.extend(["--expected-input-sha256", sha256(source.read_bytes()).hexdigest()])
    with pytest.raises(ValueError, match="duplicate JSON key"):
        cli.main(args)
    assert not out.exists()
    out.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert out.read_bytes() == b"original"


@pytest.fixture
def reduced_panel():
    records = [_record(0), _record(1)]
    info = canonical_digest(pre_decision_info_key(root_from_receipt(records[0]), (), 40))
    group = dict(root_ids=[0, 1], pre_decision_info_digest=info)
    primary = {b: dict(equivalence_classes=[dict(group)]) for b in ("with_ER", "without_ER")}
    return dict(schema="o2-causal-frontier/2", version="o2-longitudinal/2", N=2,
                roots=records, archive=dict(partition="dev_criticality", roots=2),
                primary_regime=o2.R7, regimes={o2.R7: primary})


def _write_panel(path, panel):
    raw = json.dumps(panel, allow_nan=False).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


@pytest.fixture
def commit_pins():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    return dict(expected_archive_commit=o2.TURN12, expected_analysis_commit=head)


@pytest.fixture
def publication_panel(commit_pins):
    """Attach current provenance to all 84 archived roots and all 161 actions."""
    panel = json.loads(DEV.read_bytes())
    panel["provenance"] = o2._v2_provenance(
        panel["roots"], panel["actions"], panel["archive"],
        analysis_commit=commit_pins["expected_analysis_commit"])
    return panel


def test_publication_requires_byte_pin_and_rejects_reduced_panel(tmp_path, reduced_panel, commit_pins):
    path = tmp_path / "dev.json"
    pin = _write_panel(path, reduced_panel)
    with patch.object(lp, "solve_class") as solve:
        with pytest.raises(ValueError, match="expected_input_sha256"):
            lp.compute_shared_lp(path)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            lp.compute_shared_lp(path, expected_input_sha256="0" * 64)
        with pytest.raises(ValueError, match="provenance"):
            lp.compute_shared_lp(path, expected_input_sha256=pin, **commit_pins)

        # Even correct provenance and the complete action bank cannot certify two roots.
        reduced_panel["actions"] = [a.record() for a in o2.action_bank()]
        reduced_panel["archive"]["code_commit"] = o2.TURN12
        reduced_panel["provenance"] = o2._v2_provenance(
            reduced_panel["roots"], reduced_panel["actions"], reduced_panel["archive"],
            analysis_commit=commit_pins["expected_analysis_commit"])
        with pytest.raises(ValueError, match="84-root"):
            lp.compute_shared_lp(path, expected_input_sha256=_write_panel(path, reduced_panel),
                                 **commit_pins)
        solve.assert_not_called()


@pytest.mark.parametrize("missing", ["expected_archive_commit", "expected_analysis_commit"])
def test_publication_requires_both_commit_pins(tmp_path, publication_panel, commit_pins, missing):
    path = tmp_path / "dev.json"
    digest = _write_panel(path, publication_panel)
    del commit_pins[missing]
    with pytest.raises(ValueError, match=missing):
        lp.compute_shared_lp(path, expected_input_sha256=digest, **commit_pins)


@pytest.mark.parametrize("pin,field", [
    ("expected_analysis_commit", "analysis_executable_commit"),
    ("expected_archive_commit", "source_archive_executable_commit"),
])
@pytest.mark.parametrize("revision,reason", [
    ("f" * 40, "invalid O2"),
    ("0" * 40, "invalid O2"),
    ("Aa" * 20, "invalid O2"),
    ("0123456789abcdef" * 2 + "01234567", "cannot verify O2 Git object"),
])
def test_publication_rejects_forged_revision_even_when_pinned(
        tmp_path, publication_panel, commit_pins, pin, field, revision, reason):
    # Match both the external revision pin and the byte hash to the forged receipt.
    commit_pins[pin] = revision
    publication_panel["provenance"][field] = revision
    if pin == "expected_archive_commit":
        publication_panel["archive"]["code_commit"] = revision
    path = tmp_path / "dev.json"
    digest = _write_panel(path, publication_panel)
    with pytest.raises(ValueError, match=reason):
        lp.compute_shared_lp(path, expected_input_sha256=digest, **commit_pins)


def test_publication_rejects_real_commit_with_different_sources(
        tmp_path, publication_panel, commit_pins):
    stale = "1b09a35e53b0768cf0d82ea09f813c6ec8095867"
    commit_pins["expected_analysis_commit"] = stale
    publication_panel["provenance"]["analysis_executable_commit"] = stale
    path = tmp_path / "dev.json"
    digest = _write_panel(path, publication_panel)
    with pytest.raises(ValueError, match="analysis_module_sha256 differs from committed"):
        lp.compute_shared_lp(path, expected_input_sha256=digest, **commit_pins)


def test_publication_requires_measured_factorial_attribution(
        tmp_path, publication_panel, commit_pins, dev_result):
    audit = o2.m_safe_discrepancy_audit(o2.root_from_receipt(r) for r in publication_panel["roots"])
    assert audit["n_discrepancy_roots"] == 20
    assert audit["n_measured_attribution_roots"] == 0
    assert audit["factorial_attribution_summary"]["total_replays"] == 0
    publication_panel["m_safe_discrepancy_audit"] = audit
    path = tmp_path / "dev.json"
    digest = _write_panel(path, publication_panel)
    with pytest.raises(ValueError, match="complete measured factorial attribution"):
        lp.compute_shared_lp(path, expected_input_sha256=digest, **commit_pins)
    # Historical reproduction succeeds only on the original, byte-pinned export.
    assert dev_result["input_receipt_sha256"] == PIN
    assert dev_result["mode"] == "historical_stale_clock_reproduction"


@pytest.mark.parametrize("problem,reason", [
    ("wrong_archive", "source_archive_executable_commit"),
    ("bad_analysis", "analysis_executable_commit"),
    ("empty_plans", "selected class witness"),
])
def test_publication_replays_provenance_and_witnesses_before_solving(
        tmp_path, publication_panel, commit_pins, problem, reason):
    panel = publication_panel
    if problem == "wrong_archive":
        commit_pins["expected_archive_commit"] = commit_pins["expected_analysis_commit"]
    if problem == "bad_analysis":
        panel["provenance"]["analysis_executable_commit"] = "invalid"
    if problem == "empty_plans":
        # Reach the real witness check with current class digests on the archived worlds.
        roots = {r["root_id"]: root_from_receipt(r) for r in panel["roots"]}
        primary = panel["regimes"][o2.R7]
        for branch in ("without_ER", "with_ER"):
            for item in primary[branch]["equivalence_classes"]:
                key = pre_decision_info_key(roots[item["root_ids"][0]], (), 40)
                item["pre_decision_info_digest"] = canonical_digest(key)
        primary["without_ER"]["equivalence_classes"][0]["options"].clear()
    path = tmp_path / "dev.json"
    pin = _write_panel(path, panel)
    with patch.object(lp, "solve_class") as solve, pytest.raises(ValueError, match=reason):
        lp.compute_shared_lp(path, expected_input_sha256=pin, **commit_pins)
    solve.assert_not_called()


@pytest.mark.parametrize("override", [False, True])
def test_cli_forwards_publication_commit_pins(tmp_path, monkeypatch, commit_pins, override):
    head = commit_pins["expected_analysis_commit"]
    monkeypatch.setenv("HEGEL_CODE_COMMIT", head)
    output = tmp_path / "bound.json"
    args = ["--input-receipt", str(DEV), "--expected-input-sha256", PIN, "--output", str(output)]
    if override:
        args.extend(["--expected-archive-commit", head, "--expected-analysis-commit", o2.TURN12])
    # A correct byte pin on the stale export alone cannot authorize publication.
    with patch.object(lp, "verify_o2_v2_receipt_consistency",
                      wraps=o2.verify_o2_v2_receipt_consistency) as verify:
        with pytest.raises(ValueError, match="provenance"):
            cli.main(args)
    verify.assert_called_once()
    assert verify.call_args.kwargs == dict(
        strict_publication=True, expected_archive_commit=head if override else o2.TURN12,
        expected_analysis_commit=o2.TURN12 if override else head, require_clean_commit_blob=True)
    assert not output.exists()


@pytest.mark.parametrize("revision,reason", [
    (None, "expected_analysis_commit"),
    ("not-a-commit", "analysis_executable_commit"),
    ("f" * 40, "analysis_executable_commit"),
])
def test_cli_rejects_missing_or_invalid_analysis_default(
        tmp_path, monkeypatch, publication_panel, revision, reason):
    if revision is None:
        monkeypatch.delenv("HEGEL_CODE_COMMIT", raising=False)
    else:
        monkeypatch.setenv("HEGEL_CODE_COMMIT", revision)
        publication_panel["provenance"]["analysis_executable_commit"] = revision
    path, output = tmp_path / "dev.json", tmp_path / "bound.json"
    digest = _write_panel(path, publication_panel)
    with pytest.raises(ValueError, match=reason):
        cli.main(["--input-receipt", str(path), "--expected-input-sha256", digest,
                  "--output", str(output)])
    assert not output.exists()


def test_historical_exception_is_exclusive_and_byte_exact(tmp_path):
    path = tmp_path / "modified.json"
    path.write_bytes(DEV.read_bytes() + b"\n")
    with patch.object(lp, "solve_class") as solve:
        with pytest.raises(ValueError, match="Turn-15"):
            lp.compute_shared_lp(path, historical_reproduction=True,
                                 expected_input_sha256=sha256(path.read_bytes()).hexdigest())
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            lp.compute_shared_lp(DEV, historical_reproduction=True, expected_input_sha256="0" * 64)
        with pytest.raises(ValueError, match="mutually exclusive"):
            lp.compute_shared_lp(DEV, historical_reproduction=True, allow_synthetic=True)
        with pytest.raises(ValueError, match="digest mismatch"):
            lp.compute_shared_lp(DEV, allow_synthetic=True)
        solve.assert_not_called()


def test_synthetic_mode_requires_current_classes_and_dev_partition(tmp_path, reduced_panel):
    path = tmp_path / "dev.json"
    panel = reduced_panel
    records = panel["roots"]
    primary = panel["regimes"][o2.R7]

    def run():
        _write_panel(path, panel)
        return lp.compute_shared_lp(path, allow_synthetic=True)

    result = run()
    assert result["mode"] == "synthetic_non_publication"
    assert result["input_consistency_verification"] is None
    assert result["input_class_audit"]["matching_input_digests"] == {"with_ER": 1, "without_ER": 1}
    panel["N"] = 2.0
    with pytest.raises(ValueError, match="DEV roots"):
        run()
    panel["N"] = 2
    records[0]["metadata"]["partition"] = "selection"
    with pytest.raises(ValueError, match="FIREWALL"):
        run()
    records[0]["metadata"].pop("partition")
    primary["with_ER"]["equivalence_classes"][0]["pre_decision_info_digest"] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        run()
    primary["without_ER"]["equivalence_classes"][0]["root_ids"] = [0]
    with pytest.raises(ValueError, match="membership mismatch"):
        run()
    panel["archive"]["partition"] = "selection_v4"
    with pytest.raises(ValueError, match="FIREWALL"):
        run()


@pytest.fixture(scope="module")
def dev_result(tmp_path_factory):
    output = tmp_path_factory.mktemp("o2_shared_lp") / "bound.json"
    run = subprocess.run([sys.executable, str(SCRIPT), "--input-receipt", str(DEV),
                          "--historical-reproduction", "--expected-input-sha256", PIN,
                          "--output", str(output)],
                         text=True, stdout=subprocess.PIPE, check=True)
    text = output.read_text(encoding="utf-8")
    receipt = json.loads(text)
    assert text == json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    assert receipt["sha256"] in run.stdout
    assert receipt["mode"] == "historical_stale_clock_reproduction"
    assert receipt["mode"] in run.stdout
    assert "primal feasibility tolerance" in run.stdout
    assert all(name in run.stdout for name in receipt["variants"])
    return receipt


def test_seal_and_corrected_class_digests(dev_result):
    result = dev_result
    assert result["schema"] == "o2-shared-lp-lower-bound/1"
    assert result["sha256"] == canonical_digest({k: v for k, v in result.items() if k != "sha256"})
    assert result["input_receipt_sha256"] == PIN
    assert result["module_sha256"] == sha256(Path(lp.__file__).read_bytes()).hexdigest()
    assert result["input_world_digest"] == "5dcfe50e694174a5c527a66020b3d406a746554da17f436c357b43e6e7132ea7"
    assert lp.INFORMATION_CLOCK_VERSION == o2.INFORMATION_CLOCK_VERSION
    assert result["information_clock_version"] == o2.INFORMATION_CLOCK_VERSION
    assert result["input_consistency_verification"] is None
    assert result["input_class_audit"]["legacy_clock"] is True
    assert result["input_class_audit"]["matching_input_digests"] == {"with_ER": 0, "without_ER": 0}
    assert result["model_embedding_assumptions"]["scope"] == (
        "Model-specific longitudinal lower bound only; does not transfer automatically "
        "to the 2D/lateral CARLA plant or prove empirical CARLA infeasibility.")
    assert result["N"] == 84
    assert result["class_count"] == len(result["per_class"]) == 43
    worlds = json.loads(DEV.read_bytes())["roots"]
    normalized = [{k: v for k, v in record.items() if k != "relaxation"}
                  for record in sorted(worlds, key=lambda r: r["root_id"])]
    producer_digest, lp_digest = canonical_digest(worlds), canonical_digest(normalized)
    assert result["world_digest_mapping"] == dict(
        producer_input_world_digest=producer_digest,
        producer_digest_source="canonical_digest(roots)",
        normalized_lp_input_world_digest=lp_digest)
    assert result["input_world_digest"] == lp_digest != producer_digest
    roots = {r["root_id"]: root_from_receipt(r) for r in worlds}
    assert sorted(i for row in result["per_class"] for i in row["root_ids"]) == sorted(roots)
    for row in result["per_class"]:
        for i in row["root_ids"]:
            expected = canonical_digest(pre_decision_info_key(roots[i], (), 40))
            assert row["pre_decision_info_digest"] == expected


def test_turn15_all_class_duals_and_root_weighted_means(dev_result):
    expected = dict(independent_loose=0.025112967551, shared_loose=0.038758677283,
                    independent_tight=0.027441834883, shared_tight=0.040851534616,
                    shared_tight_gear_free=0.040456644990)
    variants, rows = dev_result["variants"], dev_result["per_class"]
    assert variants.keys() == expected.keys()
    assumptions = dev_result["model_embedding_assumptions"]
    assert "fractions.Fraction" in assumptions["arithmetic"]
    assert "binary64" in assumptions["arithmetic"]
    assert "HiGHS" in assumptions["solver_objective"]
    assert "solver_primal_mean" in assumptions["solver_objective"]
    for name, target in expected.items():
        summary = variants[name]
        primals = [row[name + "_sum"] for row in rows]
        checks = [row["dual_verification"][name] for row in rows]
        duals = [Fraction(c["dual_fraction_str"]) for c in checks]
        deltas = [d - Fraction.from_float(p) for p, d in zip(primals, duals, strict=True)]
        gaps = [float(abs(delta)) for delta in deltas]
        excesses = [float(max(0, delta)) for delta in deltas]
        assert gaps == [c["absolute_duality_gap"] for c in checks]
        assert max(gaps) == summary["max_class_duality_gap"] < 1e-13
        assert excesses == [c["dual_minus_solver_primal_excess"] for c in checks]
        assert max(excesses) == summary["dual_minus_solver_primal_max_excess"]
        assert fsum(primals) / 84 == summary["solver_primal_mean"]
        assert summary["solver_primal_tolerance"] == lp.SOLVER_PRIMAL_TOLERANCE == 1e-8
        assert sum(duals) / 84 == Fraction(summary["dual_fraction_str"])
        assert float(sum(duals) / 84) == summary["rational_dual_lower_bound_mean"]
        assert round(summary["solver_primal_mean"], 12) == target
        assert round(summary["rational_dual_lower_bound_mean"], 12) == target
    assert dev_result["dual_minus_solver_primal_max_excess"] == max(
        v["dual_minus_solver_primal_max_excess"] for v in variants.values()) < 1e-13
    assert dev_result["max_class_duality_gap"] == max(
        v["max_class_duality_gap"] for v in variants.values()) < 1e-13
    assert variants["shared_tight_gear_free"]["role"] == "sensitivity"
    bound = "rational_dual_lower_bound_mean"
    assert variants["shared_tight_gear_free"][bound] < variants["shared_tight"][bound]


def test_turn15_pass_before_and_shared_class_totals(dev_result):
    rows = dev_result["per_class"]
    group, = [r for r in rows if r["root_ids"] == [20, 21, 23]]
    assert group["pass_before_skipped_roots"] == {"loose": [20], "tight": []}
    assert all(not any(r["pass_before_skipped_roots"].values()) for r in rows if r is not group)
    assert [round(group[name + "_sum"], 6) for name in
            ("independent_loose", "shared_loose", "independent_tight", "shared_tight")] == [
                0.150626, 0.314594, 0.308803, 0.414170]
    assert group["shared_tight_dual_sum"] == float(Fraction(
        group["dual_verification"]["shared_tight"]["dual_fraction_str"]))
    assert round(group["shared_tight_sum"], 12) == 0.414170265836
    assert round(group["shared_tight_dual_sum"], 12) == 0.414170265836


@pytest.fixture(scope="module")
def r4_round4_source():
    import os

    path = os.environ.get("O2_R4_RECEIPT")
    if not path:
        pytest.skip("Set O2_R4_RECEIPT to the unbundled Round-4 DEV receipt")
    return o2.validate_dev_path(path).read_bytes()


@pytest.mark.parametrize("change,reason", [
    ("r1_one_bit", "measured channels differ from the full DEV archive"),
    ("r1_fabricated", "measured channels differ from the full DEV archive"),
    ("missing_measurement", "b0_emg_trace"),
    ("fabricated_measurement", "b0_emg_trace"),
    ("missing_null", "b0_emg_trace"),
    ("feasible_count", "feasible_roots_count"),
    ("one_certificate", "livelock certificates"),
    ("all_certificates", "livelock certificates"),
    ("configured_rear_margin", "follower_sensitivity roots"),
])
def test_r4_strict_o2_and_lp_reject_rehashed_round4_receipt(r4_round4_source, tmp_path, change, reason):
    panel = json.loads(r4_round4_source)
    pins = dict(expected_archive_commit=o2.TURN12, expected_analysis_commit=o2._analysis_commit())
    provenance = panel["provenance"]
    provenance.update(analysis_executable_commit=pins["expected_analysis_commit"],
                      analysis_module_sha256={p.name: sha256(p.read_bytes()).hexdigest()
                                              for p in o2._analysis_files()})
    roots = {r["root_id"]: r for r in panel["roots"]}
    assert len(roots) == 84 and sum(r["m_safe"] for r in roots.values()) == 51
    assert roots[1]["m_safe"]
    assert 1 not in {r["root_id"] for r in panel["m_safe_discrepancy_audit"]["roots"]}
    trace = roots[1]["b0_emg_trace"]
    assert trace["actual_ego_length_m"] == 4.800828936734309
    if change == "r1_one_bit":
        trace["actual_ego_length_m"] = 4.80082893673431
    elif change == "r1_fabricated":
        trace.update(actual_ego_length_m=40., actual_min_speed_mps=19.856371)
    elif change == "missing_measurement":
        roots[1]["b0_emg_trace"] = None
    elif change in ("fabricated_measurement", "missing_null"):
        assert not roots[4]["m_safe"] and roots[4]["b0_emg_trace"] is None
        if change == "missing_null":
            del roots[4]["b0_emg_trace"]
        else:
            roots[4]["b0_emg_trace"] = trace
    elif change == "feasible_count":
        branch = panel["regimes"][o2.R7]["without_ER"]
        assert branch["feasible_roots_count"] == 84
        branch["feasible_roots_count"] = 0
    elif change in ("one_certificate", "all_certificates"):
        proofs = panel["regimes"][o2.R8][o2.STRICT]["livelock_certificates"]
        assert len(proofs) == 63
        if change == "one_certificate":
            proofs.pop()
        else:
            proofs.clear()
    else:
        follower = panel["follower_sensitivity"]["roots"][0]
        assert round(follower["configured_cruise_target"], 6) == 2.448608
        follower["configured_cruise_target"] = -1.

    provenance["input_world_digest"] = o2.canonical_digest(panel["roots"])
    raw = json.dumps(panel, allow_nan=False).encode()
    path = tmp_path / "dev.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=reason):
        o2.verify_o2_v2_receipt_consistency(panel, strict_publication=True, **pins)
    with pytest.raises(ValueError, match=reason):
        lp.compute_shared_lp(path, expected_input_sha256=sha256(raw).hexdigest(), **pins)
