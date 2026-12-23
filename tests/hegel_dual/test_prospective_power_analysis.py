"""Offline checks for the Cycle 37 paper frame and synthetic power model."""

from dataclasses import astuple
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
import re

import pytest

from hegel_dual.stage0 import prospective_power_analysis as power


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/architecture"
PAPER = DOCS / "HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md"
TURN17 = ROOT / "workflow/05_handoff/attachments_turn17_cycle36"
RULING = TURN17 / "Hegel_Dual_T17_Independent_Ruling.md"
WIN_RATES = (0.85, 0.90, 0.95, 0.98)
CORRELATIONS = (0, 0.25, 0.50, 0.75, 0.90, 0.95, 1)


@pytest.mark.parametrize("groups, thresholds", [
    (5, (None, 5)), (6, (6, 6)), (7, (7, 7)), (8, (8, 7)),
])
def test_exact_holm_thresholds(groups, thresholds):
    assert power.exact_sign_gate_thresholds(groups) == thresholds


@pytest.mark.parametrize("p, coincident, independent", [
    (0.95, 0.8107596527795684, 0.0027930023189876563),
    (0.90, 0.5147278302366225, 8.28347132777647e-07),
])
def test_turn17_fraction_results(p, coincident, independent):
    result = power.exact_extreme_sign_power(p)
    assert all(type(value) is Fraction for value in result)
    assert tuple(map(float, result)) == (coincident, independent)
    assert result == power.exact_extreme_sign_power(Fraction(str(p)))


@pytest.mark.parametrize("contrasts", [1, 2, 14, 19])
def test_arbitrary_family_size_and_both_holm_orders(contrasts):
    p = Fraction(2, 3)
    for g in (6, 7):
        assert power.exact_extreme_sign_power(p, g, contrasts) == (
            p**(2 * g), p**(2 * g * contrasts),
        )
    a, b = p**8, p**8 + 8 * (1 - p) * p**7
    expected = tuple(a**(2 * c) + 2 * a**c * (b**c - a**c) for c in (1, contrasts))
    assert power.exact_extreme_sign_power(p, 8, contrasts) == expected
    assert power.exact_extreme_sign_power(1, 5, contrasts) == (0, 0)


@pytest.mark.parametrize("rho, expected_count", [(0, 25), (1, 8078)])
def test_default_simulation_matches_published_endpoint_within_one_mc_se(rho, expected_count):
    exact = float(power.exact_extreme_sign_power(0.95)[1 - rho])
    result = power.simulate_joint_power(0.95, rho)
    assert result.trials == 10_000
    assert result.joint_passes == result.sign_passes == expected_count
    assert result.blocked_trials == 0
    assert abs(result.joint_power - exact) <= sqrt(exact * (1 - exact) / result.trials)
    assert result.standard_error == sqrt(result.joint_power * (1 - result.joint_power) / 10_000)


def test_interior_copula_against_two_contrast_geometry():
    # At p=rho=1/2, the two unit projections form a 60 degree angle.
    # Both win or both lose in sectors of 120 degrees each. A particular
    # single miss spans 60 degrees. Count shared and distinct miss groups.
    both, single = Fraction(1, 3), Fraction(1, 6)
    strict = both**8
    relaxed = strict + 8 * (both + 2 * single) * both**7 + 8 * 7 * single**2 * both**6
    expected = float(strict * (2 * relaxed - strict))
    assert power.integrated_joint_power(0.5, 0.5, C=2) == pytest.approx(expected, rel=1e-10, abs=0)


def test_seeded_correlated_simulation_and_monotonic_sensitivities():
    def sample(p, rho):
        return power.simulate_joint_power(p, rho, seed=37, trials=1500).sign_power

    by_win = [sample(p, 0.90) for p in WIN_RATES]
    by_rho = [sample(0.98, rho) for rho in (0, 0.50, 0.90, 1)]
    assert by_win[-1] == by_rho[2]
    for series in (by_win, by_rho):
        assert all(x < y for x, y in zip(series, series[1:]))
    target = power.integrated_joint_power(0.98, 0.90)
    assert abs(by_win[-1] - target) < 4 * sqrt(target * (1 - target) / 1500)


def test_ties_and_cost_failures_remove_disjoint_win_mass():
    assert [power._sign(x, 1, 0) for x in (2, 1, 0)] == [1, 0, -1]
    args = dict(rho=0.75, G=7, C=3, trials=500, seed=41)
    penalized = power.simulate_joint_power(1, p_tie=0.03, p_cost=0.02, **args)
    assert penalized == power.simulate_joint_power(0.95, **args)
    assert 0 < penalized.sign_power < 1
    assert power.simulate_joint_power(1, p_tie=1, **args).sign_power == 0
    assert power.simulate_joint_power(1, p_cost=1, **args).sign_power == 0


def test_missing_anything_blocks_both_and_engineering_must_pass_twice():
    blocked = power.simulate_joint_power(1, 1, p_missing_block=1, trials=50)
    assert blocked.blocked_trials == blocked.trials == blocked.sign_passes
    assert blocked.joint_power == 0
    assert power.simulate_joint_power(1, 1, p_eng_pass=0, trials=50).joint_power == 0
    result = power.simulate_joint_power(1, 1, p_eng_pass=0.9, p_missing_block=0.2)
    assert result.sign_power == 1
    assert result.blocked_trials / result.trials == pytest.approx(0.2, abs=0.02)
    assert result.joint_power == pytest.approx(0.9**2 * 0.8, abs=0.02)
    assert power.integrated_joint_power(1, 0.25, p_missing_block=1) == 0


def test_shared_fit_bit_inflates_null_unanimity():
    proof = power.shared_fit_null_counterexample()
    assert proof.marginal_win == proof.shared_unanimity == Fraction(1, 2)
    assert proof.independent_unanimity == Fraction(1, 256)
    # The two arenas still draw their development bits independently.
    result = power.simulate_joint_power(0.5, 1, shared_fit_share=1)
    assert result.joint_power == pytest.approx(0.25, abs=0.02)


def test_two_unit_k2_gain_parity_and_noninferiority_are_distinct():
    k2 = power.k2_discrete_increment_check()
    assert k2.differences_pp == (-100, -50, 0, 50, 100)
    assert k2.gain_pp == (50, 100)
    assert k2.parity_pp == (0,)
    assert k2.noninferiority_pp == (0, 50, 100)


@pytest.mark.parametrize("bad_input", [
    {"p_win": float("nan")}, {"rho": -0.01}, {"rho": 1.1}, {"p_tie": 0.7, "p_cost": 0.2},
    {"p_cost": -0.1}, {"p_eng_pass": 2}, {"p_missing_block": -1}, {"shared_fit_share": 1.1},
    {"trials": 0}, {"G": 5}, {"C": 0}, {"C": True}, {"seed": None},
])
def test_invalid_simulation_inputs(bad_input):
    arguments = {"p_win": 0.8, "rho": 0.5, "trials": 1, **bad_input}
    with pytest.raises(ValueError):
        power.simulate_joint_power(**arguments)


def test_complete_grid_reproduces_paper_and_decision_boundary():
    paper = PAPER.read_text(encoding="utf-8")
    grid = paper.split("### 3.3 Complete grid")[1].split("### 3.4")[0]
    published = [line for line in grid.splitlines() if line.startswith("| 0.")]
    expected = []
    passing = set()
    values = {}
    for p, rho, tie in product(WIN_RATES, CORRELATIONS, (0, 0.05)):
        row = []
        for g, eng in product((6, 7, 8), (1, 0.9)):
            args = dict(p_win=p, rho=rho, G=g, p_tie=tie, p_eng_pass=eng)
            value = power.integrated_joint_power(**args)
            assert abs(value - power.integrated_joint_power(**args, steps=2048)) < 2e-12
            row.append(f"{value:.7g}")
            if value >= 0.8:
                passing.add((g, p, rho, tie, eng))
            if g == 8 and eng == 1 and tie == 0:
                values[p, rho] = value
        expected.append(f"| {p:.2f} | {rho:.2f} | {tie:.2f} | " + " | ".join(row) + " |")
    assert published == expected
    assert passing == {(8, 0.95, 1, 0, 1), (8, 0.98, 0.95, 0, 1), (8, 0.98, 1, 0, 1)}
    for p in WIN_RATES:
        assert all(values[p, a] < values[p, b] for a, b in zip(CORRELATIONS, CORRELATIONS[1:]))
    for rho in CORRELATIONS:
        assert all(values[a, rho] < values[b, rho] for a, b in zip(WIN_RATES, WIN_RATES[1:]))


def test_cost_and_attrition_sensitivities_and_crossings():
    paper = PAPER.read_text(encoding="utf-8")
    f = power.integrated_joint_power
    for p, rho in ((0.95, 1), (0.98, 0.95), (0.98, 1)):
        cost = f(p, rho, p_cost=0.01)
        block = f(p, rho, p_missing_block=0.05)
        both = f(p, rho, p_cost=0.01, p_missing_block=0.05, p_eng_pass=0.9)
        assert both == pytest.approx(cost * 0.95 * 0.81)
        assert f"| {p:.2f} | {rho:.2f} | {cost:.6f} | {block:.6f} | {both:.6f} |" in paper
    line = next(line for line in paper.splitlines() if line.startswith("| Required net p |"))
    crossings = [float(cell) for cell in line.split("|")[2:-1]]
    for p, rho in zip(crossings, CORRELATIONS, strict=True):
        assert f(p - 5e-7, rho) < 0.8 < f(p + 5e-7, rho)
    for p, rho in ((0.95, 0.999893), (0.98, 0.904360)):
        assert f(p, rho - 5e-7) < 0.8 < f(p, rho + 5e-7)


def test_frozen_frame_has_no_archived_id_or_slug_even_ignoring_case():
    archived = {
        "PX4_AUTOPILOT": "PX4/PX4-Autopilot",
        "OPENPILOT": "commaai/openpilot",
        "NAVIGATION2": "ros-navigation/navigation2",
        "JMRI": "JMRI/JMRI",
        "LINUXCNC": "LinuxCNC/linuxcnc",
        "ESPHOME": "esphome/esphome",
        "FOXBMS_2": "foxBMS/foxbms-2",
        "EVEREST": "EVerest/EVerest",
    }
    frame = power.A1_PROSPECTIVE_32_NOMINEES
    assert len(frame) == 32
    assert [n.slot for n in frame] == [f"N{i:02}" for i in range(1, 33)]
    names = {n.nominee_id.casefold() for n in frame}
    slugs = {n.repo_slug.casefold() for n in frame}
    assert len(names) == len(slugs) == 32
    assert len({slug.split("/")[0] for slug in slugs}) == 32
    assert (names | slugs).isdisjoint(s.casefold() for s in (*archived, *archived.values()))
    for row in frame:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", row.repo_slug)
        assert row.nominee_id.strip() and row.control_domain.strip()
        assert row.independent_org_claim.strip() and row.known_dependency_or_overlap_notes.strip()
        assert row.declared_pre_screen_status == "UNVERIFIED_PRE_SCREEN"
    paper = PAPER.read_text(encoding="utf-8")
    published = [line for line in paper.splitlines() if re.match(r"^\| N\d+ \|", line)]
    assert published == ["| " + " | ".join(astuple(row)) + " |" for row in frame]


def test_published_development_schedules_preserve_loads_and_causal_separation():
    paper = PAPER.read_text(encoding="utf-8")
    schedules = paper.split("| Development plan |")[1].split("\n\n")[0].splitlines()[2:]
    for row, classes in zip(schedules, (4, 4, 6, 8), strict=True):
        _, _, plan, positions, releases, supply, _ = row.split("|")
        folds = plan.strip(" `").split()
        labels = sorted(set("".join(folds)))
        assert len(folds) == 8 and len(labels) == classes
        assert all(len(f) == len(set(f)) == 4 for f in folds)
        assert set(folds[0][:2]).isdisjoint(folds[3][:2])
        assert supply.strip() == f"{20 + classes} / {12 - classes}"
        for field, weights, total in ((positions, (20, 20, 1, 1), 336), (releases, (2, 1, 1, 1), 40)):
            counts = [sum(weights[f.index(c)] for f in folds if c in f) for c in labels]
            assert counts == list(map(int, field.split(",")))
            assert sum(counts) == total


def test_complete_turn17_status_is_verbatim_including_the_closing_fence():
    source = RULING.read_bytes()
    section = source[source.index(b"## Machine-readable Turn 17 status"):]
    lines = section.split(b"```text\n", 1)[1].splitlines()
    assert len(lines) == 52 and lines[-1] == b"```"
    assert all(b" = " in line for line in lines[:-1])
    assert PAPER.read_bytes().count(section) == 1


def test_preserved_authorities_and_current_implementation_are_pinned():
    pins = {
        RULING: "e05b7705f6e0d352da79542d74217ad282b25c2a6f8baa06ca31718361e65d55",
        TURN17 / "Hegel_Dual_T17_Evidence_Check.py":
            "d5d0555b7a9734907b24962494ef2baabfcebc2879153f6f15dcafd9e518c321",
        DOCS / "HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md":
            "6e6b2385adaea2289cef6fc88b882b4207dc5c4ba5f5b43e07bd20853c2bb196",
        DOCS / "HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md":
            "3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f",
        DOCS / "HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md":
            "cc1ce8556b7d86467c7947061580d3904d4db46091ed9a6d80e7fb6ac8e0c92a",
    }
    paper = PAPER.read_text(encoding="utf-8")
    for source, pin in pins.items():
        assert sha256(source.read_bytes()).hexdigest() == pin
        assert f"{source.name}) | `{pin}` |" in paper
    implementation = Path(power.__file__)
    digest = sha256(implementation.read_bytes()).hexdigest()
    assert f"{implementation.name}) | `{digest}` |" in paper
