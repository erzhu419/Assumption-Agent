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
        # The numerical objective can undershoot by a few ulps.
        assert dual <= primal + 1e-8
        assert check["absolute_duality_gap"] == abs(primal - float(dual)) < 1e-12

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


@pytest.mark.parametrize("marker", [
    "replication_sealed", "unopened_confirmation", "cert_cohort", "fresh_selection",
    "selection", "selection_v3", "selection_v4", "certification", "town11",
    "sealed_T", "Track N", "Bench2Drive 220", "Halos", "town%2531%2531",
    "CERT-COHORT", "track%2520N", "Bench2Drive_0.0.4_val",
], ids=lambda _: "blocked")
def test_firewall_precedes_open(tmp_path, marker):
    target = tmp_path / marker / "input.json"
    alias = tmp_path / "dev.json"
    assert lp.validate_dev_path(alias) == alias
    alias.symlink_to(target)
    with patch.object(Path, "open") as opened, patch("builtins.open") as builtin:
        for source in (target, alias):
            with pytest.raises(ValueError, match="FIREWALL"):
                cli.main(["--input-receipt", str(source), "--output", str(tmp_path / "new.json")])
        opened.assert_not_called()
        builtin.assert_not_called()


def test_cli_refuses_overwrite_and_checks_pin_before_decode(tmp_path):
    source, out = tmp_path / "dev.json", tmp_path / "bound.json"
    source.write_bytes(b"invalid")
    args = ["--input-receipt", str(source), "--output", str(out)]
    with pytest.raises(ValueError, match="SHA-256"):
        cli.main([*args, "--expected-input-sha256", PIN])
    assert not out.exists()
    source.write_text('{"N": 2, "N": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        cli.main(args)
    assert not out.exists()
    out.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert out.read_bytes() == b"original"


def test_unpinned_v2_must_match_current_classes_and_dev_partition(tmp_path):
    records = [_record(0), _record(1)]
    info = canonical_digest(pre_decision_info_key(root_from_receipt(records[0]), (), 40))
    group = dict(root_ids=[0, 1], pre_decision_info_digest=info)
    primary = {b: dict(equivalence_classes=[dict(group)]) for b in ("with_ER", "without_ER")}
    panel = dict(schema="o2-causal-frontier/2", version="o2-longitudinal/2", N=2,
                 roots=records, archive=dict(partition="dev_criticality", roots=2),
                 primary_regime="r7_a_honest_physics", regimes={"r7_a_honest_physics": primary})
    path = tmp_path / "dev.json"

    def run():
        path.write_text(json.dumps(panel), encoding="utf-8")
        return lp.compute_shared_lp(path)

    assert run()["input_class_audit"]["matching_input_digests"] == {"with_ER": 1, "without_ER": 1}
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
                          "--expected-input-sha256", PIN, "--output", str(output)],
                         text=True, stdout=subprocess.PIPE, check=True)
    text = output.read_text(encoding="utf-8")
    receipt = json.loads(text)
    assert text == json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n"
    assert receipt["sha256"] in run.stdout
    assert all(name in run.stdout for name in receipt["variants"])
    return receipt


def test_seal_and_corrected_class_digests(dev_result):
    result = dev_result
    assert result["schema"] == "o2-shared-lp-lower-bound/1"
    assert result["sha256"] == canonical_digest({k: v for k, v in result.items() if k != "sha256"})
    assert result["input_receipt_sha256"] == PIN
    assert result["module_sha256"] == sha256(Path(lp.__file__).read_bytes()).hexdigest()
    assert result["input_world_digest"] == "5dcfe50e694174a5c527a66020b3d406a746554da17f436c357b43e6e7132ea7"
    assert result["information_clock_version"] == "o2-pre-decision-applied-feedback-lag-1/1"
    assert result["input_class_audit"]["matching_input_digests"] == {"with_ER": 0, "without_ER": 0}
    assert result["model_embedding_assumptions"]["scope"] == (
        "Model-specific longitudinal lower bound only; does not transfer automatically "
        "to the 2D/lateral CARLA plant or prove empirical CARLA infeasibility.")
    assert result["N"] == 84
    assert result["class_count"] == len(result["per_class"]) == 43
    worlds = json.loads(DEV.read_bytes())["roots"]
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
    for name, target in expected.items():
        summary = variants[name]
        primals = [row[name + "_sum"] for row in rows]
        checks = [row["dual_verification"][name] for row in rows]
        duals = [Fraction(c["dual_fraction_str"]) for c in checks]
        gaps = [abs(p - float(d)) for p, d in zip(primals, duals, strict=True)]
        assert gaps == [c["absolute_duality_gap"] for c in checks]
        assert max(gaps) == summary["max_class_duality_gap"] < 1e-13
        assert fsum(primals) / 84 == summary["primal_mean"]
        assert sum(duals) / 84 == Fraction(summary["dual_fraction_str"])
        assert float(sum(duals) / 84) == summary["dual_mean"]
        assert abs(summary["primal_mean"] - target) < 1e-12
        assert abs(summary["dual_mean"] - target) < 1e-12
    assert dev_result["max_class_duality_gap"] == max(
        v["max_class_duality_gap"] for v in variants.values()) < 1e-13
    assert variants["shared_tight_gear_free"]["role"] == "sensitivity"
    assert variants["shared_tight_gear_free"]["dual_mean"] < variants["shared_tight"]["dual_mean"]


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
    assert abs(group["shared_tight_dual_sum"] - 0.41417026583641525) < 1e-12
