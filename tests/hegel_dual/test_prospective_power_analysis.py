"""Offline checks for the Cycle 37 frame and Cycle 38 planning amendment."""

from dataclasses import astuple
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, sqrt
from pathlib import Path
from random import Random
import re
from statistics import NormalDist

import pytest

from hegel_dual.stage0 import prospective_power_analysis as power


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/architecture"
PAPER = DOCS / "HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md"
TURN17 = ROOT / "workflow/05_handoff/attachments_turn17_cycle36"
RULING = TURN17 / "Hegel_Dual_T17_Independent_Ruling.md"
AMENDMENT = DOCS / "HEGEL_DUAL_STAGE0_STATISTICAL_AMENDMENT_V2_6_DRAFT.md"
TURN18 = ROOT / "workflow/05_handoff/attachments_turn18_cycle37"
DECISION = TURN18 / "Hegel_Dual_T18_Independent_Ruling.md"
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
    # v2.5 permanently identifies the reviewed Cycle 37 implementation.
    old = "68da7fc92504d6cec3957781fabfef12777e9034e1de9668fb327b836135de78"
    assert f"{implementation.name}) | `{old}` |" in paper
    assert f"Power engine | `{old}` |" in DECISION.read_text(encoding="utf-8")
    digest = sha256(implementation.read_bytes()).hexdigest()
    assert f"{implementation.name}) | `{digest}` |" in AMENDMENT.read_text(encoding="utf-8")


# The following anchors use the independent Turn 18 remedies() calculation.
TURN18_RESIZING = (
    (8, 8, 7, 0.0027930023189876372, 0.19194294523483496, 0.624010710747774),
    (9, 8, 8, 0.1263783217124796, 0.1263783217124796, 0.5537771398358557),
    (10, 9, 9, 0.08028836155734163, 0.08028836155734163, 0.4864560383982059),
    (11, 10, 9, 0.3089805628485854, 0.6505928127807588, 0.8844225127969272),
    (12, 10, 10, 0.5750242013589553, 0.5750242013589553, 0.8537660722607644),
    (13, 11, 10, 0.8537140873022181, 0.916659704227414, 0.975443964377006),
)
MODES = ("holm", "global_iut")
TRIALS = 20_000


def _published(header):
    text = AMENDMENT.read_text(encoding="utf-8")
    assert text.count(header) == 1
    return text.split(header)[1].split("\n\n", 1)[0].splitlines()[2:]


def _row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


@pytest.mark.parametrize("g,strict,relaxed,holm,full,four", TURN18_RESIZING)
def test_exact_turn18_resizing(g, strict, relaxed, holm, full, four):
    assert power.exact_sign_gate_thresholds(g) == (strict, relaxed)
    for c, mode, target in ((14, "holm", holm), (14, "global_iut", full), (4, "global_iut", four)):
        independent = power.exact_extreme_sign_power(.95, g, c, claim_mode=mode)[1]
        assert type(independent) is Fraction
        assert abs(float(independent) - target) < 1e-12
        assert power.integrated_joint_power(.95, 0, G=g, C=c, claim_mode=mode) == float(independent)


@pytest.mark.parametrize("g", [*range(6, 15), 20])
def test_general_count_state_against_labeled_pairs_and_exact_endpoints(g):
    # Independent oracle for C=2, p=rho=1/2. The four labeled outcomes
    # (both miss, left misses, right misses, neither) have masses 2,1,1,2 / 6.
    def pair_pass(k):
        good = 0
        for both in range(g - k + 1):
            for left, right in product(range(g - k - both + 1), repeat=2):
                good += (comb(g, both) * comb(g - both, left) * comb(g - both - left, right)
                         * 2**(g - left - right))
        return Fraction(good, 6**g)

    strict, relaxed = power.exact_sign_gate_thresholds(g)
    a, b = pair_pass(strict), pair_pass(relaxed)
    for mode, expected in zip(MODES, (a * (2 * b - a), b**2)):
        actual = power.integrated_joint_power(.5, .5, G=g, C=2, claim_mode=mode)
        assert abs(actual - float(expected)) < 1e-12

    p = Fraction(19, 20)
    a, b = (sum(comb(g, j) * p**(g-j) * (1-p)**j for j in range(g-k+1))
            for k in (strict, relaxed))
    for mode in MODES:
        exact = power.exact_extreme_sign_power(p, g, claim_mode=mode)
        for rho, count in ((1, 1), (0, 14)):
            expected = (2 * (a*b)**count - a**(2*count) if mode == "holm" else b**(2*count))
            assert exact[1-rho] == expected
            assert power.integrated_joint_power(p, rho, G=g, claim_mode=mode) == float(expected)


@pytest.mark.parametrize("g,c,rho,mode", product((8, 11, 13), (4, 14), CORRELATIONS[1:-1], MODES))
def test_independent_interior_quadratures(g, c, rho, mode):
    options = dict(G=g, C=c, claim_mode=mode)
    simpson = power.integrated_joint_power(.95, rho, **options)
    midpoint = power.integrated_joint_power(.95, rho, **options, quadrature="midpoint", steps=4096)
    assert abs(simpson - midpoint) < 1e-12  # Tighter bound reported in the draft.
    assert abs(simpson - power.integrated_joint_power(.95, rho, **options, quadrature="midpoint")) < 1e-10


def test_almost_coincident_quadrature_resolves_narrow_transition():
    for rho in (0.9999, 0.99999999):
        simpson = power.integrated_joint_power(.95, rho)
        midpoint = power.integrated_joint_power(.95, rho, quadrature="midpoint", steps=1025)
        assert abs(simpson - midpoint) < 1e-10


def test_wilcoxon_skew_sign_null_and_union_sufficiency():
    ranks = [sum(i for i, neg in enumerate(bits, 1) if neg)
             for bits in product((0, 1), repeat=8)]
    assert [sum(v <= k for v in ranks) for k in (0, 1, 2, 3, 6)] == [1, 2, 3, 5, 14]
    assert power.wilcoxon_skew_sign_null_counterexample() == {
        Fraction(1, 40): Fraction(37, 256), Fraction(1, 20): Fraction(37, 256),
    }
    assert power.wilcoxon_skew_sign_null_counterexample(5) == {
        Fraction(1, 40): 0, Fraction(1, 20): Fraction(1, 32),
    }
    lower = power.union_bound_global_iut_lower_bound(.95)
    assert lower == Fraction(411195446934131, 512000000000000) > Fraction(8031, 10000)
    assert lower == power.union_bound_global_iut_lower_bound(Fraction(19, 20), 13, 14, .05, .01)
    assert power.union_bound_global_iut_lower_bound(1, 8, 4, 0, 0) == 1
    assert power.union_bound_global_iut_lower_bound(0, 13, 1, 0, 0) == -1


def test_wilson_interval_uses_complete_denominator():
    result = power.SimulationResult(100, 100, 8, 80)
    assert result.wilson_lower_bound() == pytest.approx(.7111708344068411, abs=1e-14)
    assert power.SimulationResult(100, 50, 100, 0).wilson_lower_bound() == 0
    assert power.SimulationResult(100, 100, 0, 100).wilson_lower_bound(2) == 100/104
    with pytest.raises(ValueError):
        result.wilson_lower_bound(float("nan"))


def _grid_simulations(rho):
    """Independent conditional Monte Carlo. Reuse prefixes across G and C."""
    rng = Random(38000 + round(100 * rho))
    normal = NormalDist()
    offset = normal.inv_cdf(.95)
    shared, noise = sqrt(rho), sqrt(1 - rho)
    thresholds = {g: power.exact_sign_gate_thresholds(g) for g in (8, 11, 13)}

    def arena():
        wins = [0] * 14
        minima = {}
        for g in range(1, 14):
            score = offset + shared * rng.gauss(0, 1)
            q = normal.cdf(score / noise) if noise else float(score > 0)
            for j in range(14):
                wins[j] += rng.random() < q
            if g in thresholds:
                minima[g, 4] = min(wins[:4])
                minima[g, 14] = min(wins)
        return minima

    counts = dict.fromkeys(product(thresholds, (4, 14), MODES), 0)
    for _ in range(TRIALS):
        a, b = arena(), arena()
        for g, c in a:
            strict, relaxed = thresholds[g]
            if min(a[g, c], b[g, c]) >= relaxed:
                counts[g, c, "global_iut"] += 1
                counts[g, c, "holm"] += max(a[g, c], b[g, c]) >= strict
    return {k: power.SimulationResult(TRIALS, n, 0, n) for k, n in counts.items()}


def _grid_rows():
    simulated = {rho: _grid_simulations(rho) for rho in CORRELATIONS}
    for g, c, rho in product((8, 11, 13), (4, 14), CORRELATIONS):
        cells = [g, c, f"{rho:.2f}"]
        for mode in MODES:
            model = power.integrated_joint_power(.95, rho, G=g, C=c, claim_mode=mode)
            sample = simulated[rho][g, c, mode]
            assert abs(sample.joint_power - model) < 4 * sqrt(model * (1-model) / TRIALS)
            cells.extend((f"{model:.9f}", sample.joint_passes, f"{sample.wilson_lower_bound():.6f}"))
        yield _row(*cells)


def test_published_interior_and_endpoint_grid_with_independent_monte_carlo():
    assert _published("| G | C | rho | Holm |") == list(_grid_rows())


def test_heterogeneous_simulation_uses_each_cut_and_keeps_default_holm():
    opts = dict(G=13, C=3, trials=1500, seed=38187, rho=.5)
    net = (.97, .92, .85)
    base = power.simulate_joint_power(1, **opts, comparator_net_wins=net)
    assert base == power.simulate_joint_power(
        1, **opts, claim_mode="holm", comparator_gross_wins=(.97, .97, .93),
        comparator_ties=(0, .05, .05), comparator_costs=(0, 0, .03),
    )
    full = power.simulate_joint_power(1, **opts, claim_mode="global_iut", comparator_net_wins=net)
    assert base.joint_power < full.joint_power < power.simulate_joint_power(
        .97, **opts, claim_mode="global_iut",
    ).joint_power
    # Perfect latent correlation does not remove a weak column.
    opts.update(rho=1, claim_mode="global_iut")
    assert power.simulate_joint_power(1, **opts, comparator_net_wins=net) == (
        power.simulate_joint_power(.85, **opts)
    )
    assert power.simulate_joint_power(1, **opts, group_ties=(.05,)*13) == (
        power.simulate_joint_power(.95, **opts)
    )
    assert power.simulate_joint_power(1, **opts, group_ties=(1,)*4 + (0,)*9).joint_passes == 0


@pytest.mark.parametrize("fields", [
    {"comparator_net_wins": (.9, .9)}, {"comparator_net_wins": (.9,)*14, "p_cost": .03},
    {"comparator_gross_wins": (.1,)*14, "comparator_ties": (.2,)*14},
    {"comparator_costs": (.03,)*13 + (-.1,)}, {"group_ties": (.05,)*7},
    {"comparator_ties": (.05,)*14, "group_ties": (.05,)*8},
])
def test_invalid_vectors(fields):
    with pytest.raises(ValueError):
        power.simulate_joint_power(.95, .5, trials=1, **fields)


def test_invalid_design_arguments():
    with pytest.raises(ValueError):
        power.exact_extreme_sign_power(.95, claim_mode="best")
    with pytest.raises(ValueError):
        power.simulate_joint_power(.95, 0, claim_mode="best", trials=1)
    for kwargs in ({"G": 5}, {"claim_mode": "best"}, {"quadrature": "other"}, {"steps": 3}):
        with pytest.raises(ValueError):
            power.integrated_joint_power(.95, .5, **kwargs)
    with pytest.raises(ValueError):
        power.strict_supply_accounting(13, 3)
    with pytest.raises(ValueError):
        power.union_bound_global_iut_lower_bound(.95, p_block_risk=1.1)


@pytest.mark.parametrize("g,positions,peak", [(8, 550, 84), (11, 730, 125), (13, 850, 146)])
@pytest.mark.parametrize("d", [4, 6, 8])
def test_strict_supply(g, positions, peak, d):
    sizes = power.strict_supply_accounting(g, d)
    assert sizes.min_classes_per_arena == 12 + g + d
    assert sizes.min_classes_both_arenas == 24 + 2*(g+d)
    assert sizes.losses_allowed_per_arena == 20 - g - d
    assert sizes.native_positions_per_arena == positions
    assert sizes.native_positions_both_arenas == 2 * positions
    assert sizes.c1_positions_per_arena == 8 * g
    assert sizes.dev_releases_min_per_arena == 5 * g
    assert sizes.peak_dev_positions_d4 == (peak if d == 4 else None)
    assert (sizes.json_requests_min, sizes.json_requests_max_2page) == (96, 128)
    if (g, d) == (13, 8):
        assert sizes.losses_allowed_per_arena == -1
        assert sizes.frame_survival_probability(1) == 0


@pytest.mark.parametrize("protected", [11, 10, 0, 12.0, True])
def test_strict_supply_rejects_invalid_protected_counts(protected):
    with pytest.raises(ValueError, match="^Turn 18 requires at least 12 protected classes$"):
        power.strict_supply_accounting(13, d=8, protected=protected)


def test_strict_supply_protected_class_floor():
    default = power.strict_supply_accounting(13, d=8)
    assert default == power.strict_supply_accounting(13, d=8, protected=12)
    extra = power.strict_supply_accounting(13, d=8, protected=13)
    assert (default.min_classes_per_arena, extra.min_classes_per_arena) == (33, 34)
    assert default.frame_survival_probability(1) == extra.frame_survival_probability(1) == 0


def test_frame_survival_includes_exactly_29_and_custom_frame_counts():
    frame = power.strict_supply_accounting(13)
    expected = sum(comb(32, j) * 17**(32-j) * 3**j for j in range(4))
    assert frame.frame_survival_probability(.85) == Fraction(expected, 20**32)
    assert float(frame.frame_survival_probability(.85)**2) == pytest.approx(.0740313775944943)
    other = power.strict_supply_accounting(11, frame_slots=30, protected=15)
    assert other.frame_survival_probability(.9) == Fraction(9, 10)**30
    assert (other.json_requests_min, other.json_requests_max_2page) == (90, 120)


def test_turn18_lineage_status_and_nominee_source_are_verbatim():
    doc = AMENDMENT.read_bytes()
    pins = {
        DECISION: "0557dacc39d28d0e2d04ba3596957408b7acd9c0da0cf4e7d102de80f3b9b3c3",
        TURN18 / "Hegel_Dual_T18_Evidence_Check.py":
            "77cec35169a803390abbbad7f88164c8d643f16c8371512e22e119a2b8d50e54",
        PAPER: "e17596f16dc62c08caab538e3bb1680a07754ad8bec695575ba651dcf3f37526",
        DOCS / "HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md":
            "cc1ce8556b7d86467c7947061580d3904d4db46091ed9a6d80e7fb6ac8e0c92a",
    }
    for path, digest in pins.items():
        assert sha256(path.read_bytes()).hexdigest() == digest
        assert f"{path.name}) | `{digest}` |".encode() in doc
    source = Path(power.__file__).read_bytes()
    nominee = source[source.index(b"@dataclass(frozen=True, slots=True)\nclass Nominee:"):]
    assert sha256(nominee).hexdigest() == "43b21e3d3aab8cfd9b361715d872351ca63f969209f26543cfa902d0f7f9946d"
    ruling = DECISION.read_bytes()
    marker = b"## Machine-readable Turn 18 status"
    status = ruling[ruling.index(marker):]
    keys = re.findall(rb"^([A-Z0-9_]+) = .+$", status, re.M)
    assert len(keys) == len(set(keys)) == 59
    assert doc.count(marker) == 1 and doc.endswith(status)


def _resizing_rows():
    for g in range(8, 14):
        strict, relaxed = power.exact_sign_gate_thresholds(g)
        probs = (power.exact_extreme_sign_power(.95, g, c, claim_mode=mode)[1]
                 for c, mode in ((14, "holm"), (14, "global_iut"), (4, "global_iut")))
        sizes = power.strict_supply_accounting(g)
        yield _row(g, f"{strict} / {relaxed}", *(f"{float(p):.13f}" for p in probs),
                   sizes.min_classes_per_arena, sizes.native_positions_per_arena,
                   sizes.losses_allowed_per_arena)


def _supply_rows():
    for g, d in product((8, 11, 13), (4, 6, 8)):
        s = power.strict_supply_accounting(g, d)
        yield _row(g, d, s.min_classes_per_arena, s.min_classes_both_arenas,
                   s.losses_allowed_per_arena, s.native_positions_per_arena,
                   s.native_positions_both_arenas, s.c1_positions_per_arena,
                   s.dev_releases_min_per_arena, s.peak_dev_positions_d4 or "—",
                   s.json_requests_min, s.json_requests_max_2page)


def _independent(p=.95, c=14):
    return power.exact_extreme_sign_power(p, 13, c, claim_mode="global_iut")[1]


def _independent_rows():
    # The two heterogeneous cases factor into disjoint independent families.
    for gross, tie, cost, e, m in (
        (.95, 0, 0, 1, 0), (.95, 0, 0, .95, .01), (.95, 0, 0, .95, .05),
        (.95, 0, 0, .90, 0), (1, 0, 0, .90, .05), (.95, .05, 0, 1, 0),
        (.95, 0, .03, .95, .01), (.95, .05, .03, .95, .01),
        ((.97, .90), 0, 0, .95, .01), ((.97, .85), 0, 0, .95, .01),
    ):
        if isinstance(gross, tuple):
            easy, tight = gross
            sign = _independent(easy, 10) * _independent(tight, 4)
            label = f"10×{easy:.2f} + 4×{tight:.2f}"
        else:
            sign = _independent(Fraction(str(gross)) - Fraction(str(tie)) - Fraction(str(cost)))
            label = f"{gross:.2f}"
        joint = sign * Fraction(str(e))**2 * (1 - Fraction(str(m)))
        yield _row(label, *(f"{x:.2f}" for x in (tie, cost, e, m)),
                   f"{float(sign):.8f}", f"{float(joint):.8f}")


def _frame_rows():
    s = power.strict_supply_accounting(13)
    for q in (.95, .90, .85, .80):
        single = s.frame_survival_probability(q)
        signs = single**2 * _independent()
        complete = signs * Fraction(19, 20)**2 * Fraction(99, 100)
        yield _row(f"{q:.2f}", *(f"{float(x):.8f}" for x in (single, single**2, signs, complete)))


def _stress_rows():
    common = dict(G=13, C=14, claim_mode="global_iut", trials=TRIALS, p_win=.95)
    combined = dict(comparator_gross_wins=(.97,)*10 + (.90,)*4,
                    group_ties=(.05, 0)*6 + (.05,), comparator_costs=(0, .03)*7)
    supply = float(power.strict_supply_accounting(13).frame_survival_probability(.95)**2)
    for seed, name, rho, share, eng, block, columns in (
        (381800, "Tight", 0, 0, .95, .01, dict(comparator_net_wins=(.97,)*10 + (.90,)*4)),
        (381801, "Shared", .50, .25, .95, .01, {}),
        (381802, "Combined", .50, .25, .95, .01, combined),
        (381803, "Combined", .50, .25, .90, .05, combined),
    ):
        sim = power.simulate_joint_power(**common, **columns, rho=rho, shared_fit_share=share,
                                         seed=seed, p_eng_pass=eng, p_missing_block=block)
        if name == "Tight":
            exact = float(_independent(.97, 10) * _independent(.90, 4)) * eng**2 * (1-block)
            assert abs(sim.joint_power - exact) < 4 * sim.standard_error
        assert 0 < sim.wilson_lower_bound() < sim.joint_power < .80
        yield _row(seed, name, *(f"{x:.2f}" for x in (rho, share, eng, block)),
                   sim.sign_passes, sim.blocked_trials, sim.joint_passes,
                   f"{sim.joint_power:.5f}", f"{sim.wilson_lower_bound():.6f}",
                   f"{supply * sim.joint_power:.6f}", f"{supply * sim.wilson_lower_bound():.6f}")


def test_all_published_resizing_supply_and_stress_cells():
    assert _published("| G | Wins .025 / .05 |") == list(_resizing_rows())
    assert _published("| G | d |") == list(_supply_rows())
    assert _published("| Gross wins |") == list(_independent_rows())
    assert _published("| q | One frame |") == list(_frame_rows())
    assert _published("| Seed | Scenario |") == list(_stress_rows())


def test_published_risk_bound_and_stoppage_breakpoints():
    doc = AMENDMENT.read_text(encoding="utf-8")
    bound = power.union_bound_global_iut_lower_bound(.95)
    assert f"{bound}\\approx{float(bound):.10f}" in doc
    assert f"{float(_independent()) * .90**2:.2%}" in doc
    assert f"{.90**2 * .95:.2%}" in doc
    supply = power.strict_supply_accounting(13)

    def decision(p=.95, e=.95, m=.01, q=1):
        signs = power.integrated_joint_power(p, 0, G=13, claim_mode="global_iut",
                                             p_eng_pass=e, p_missing_block=m)
        return signs * float(supply.frame_survival_probability(q)**2)

    for key, crossing in (("e", .938909), ("m", .032982), ("p", .946592), ("q", .972104)):
        assert f"{crossing:.6f}" in doc
        delta = -5e-7 if key == "m" else 5e-7
        assert decision(**{key: crossing - delta}) < .80 < decision(**{key: crossing + delta})
