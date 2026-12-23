"""Offline checks for the paper frame, sizing, and Turn 18 stoppage memo."""

import ast
from dataclasses import FrozenInstanceError, asdict, astuple, fields, replace
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
# The standalone pytest launcher may omit the worktree from its import path.
with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(ROOT))
    from hegel_dual.stage0 import arena_b_cfg_paper_roster as cfg
    from hegel_dual.stage0.prospective_power_analysis import A1_PROSPECTIVE_32_NOMINEES


ARCH = ROOT / "docs/architecture"
A1_PAPER = ARCH / "HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md"
PAPER = ARCH / "HEGEL_DUAL_STAGE0_ARENA_B_V2_6_CFG_ROSTER_AND_FEASIBILITY.md"
RULING = (
    ROOT / "workflow/05_handoff/attachments_turn18_cycle37/Hegel_Dual_T18_Independent_Ruling.md"
)
TEXT = PAPER.read_text(encoding="utf-8")
FRAME = cfg.B_CFG_PROSPECTIVE_32_NOMINEES
TRIAGE = "TRIAGE_ONLY_CANNOT_CERTIFY_SUPPLY_OR_UPPER_BOUND"


def _table(header):
    """Read a single Markdown table in order, preserving duplicate rows."""
    lines = TEXT.splitlines()
    (start,) = (i for i, line in enumerate(lines) if line.startswith(f"| {header} |"))
    result = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        result.append(tuple(cell.strip() for cell in line.strip("|").split("|")))
    return result


def test_frozen_paper_frame_and_hypotheses():
    assert isinstance(FRAME, tuple)
    assert [row.slot for row in FRAME] == [f"B{i:02}" for i in range(1, 33)]
    with pytest.raises(FrozenInstanceError):
        FRAME[0].slot = "B99"
    for key in ("nominee_id", "repo_slug", "model_owner_claim", "demand_stream_origin_claim"):
        assert len({getattr(row, key).casefold() for row in FRAME}) == 32
    assert len({row.repo_slug.split("/")[0].casefold() for row in FRAME}) == 32
    origins = set()
    for row in FRAME:
        assert isinstance(row, cfg.BCfgPaperNominee)
        assert all(value.strip() for value in astuple(row))
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", row.nominee_id)
        assert re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", row.repo_slug)
        assert row.declared_pre_screen_status == "UNVERIFIED_PRE_SCREEN"
        assert row.demand_provenance_status == "UNKNOWN_PRE_SCREEN"
        origin, issuer_stream = row.demand_stream_origin_claim.split(" — ")
        origins.add(origin)
        issuer, request = issuer_stream.split(" dated ")
        assert issuer and request and issuer_stream != row.model_owner_claim
        note = row.cross_arena_and_within_b_overlap_notes
        specific, scope = note.split(" Check B01..B32, N01..N32, F1..F6, T1..T2 ")
        assert re.search(r"B[0-9]{2}", specific) and re.search(r"N[0-9]{2}", specific)
        assert re.search(r"[FT][1-6]", specific)
        for topic in ("publishers", "generators", "templates", "inherited builds",
                      "firmware", "RTOS", "kernel", "Kconfig"):
            assert topic in scope
    assert origins == {
        "INDEPENDENT_ISSUER_HYPOTHESIS", "SAME_PUBLISHER_VERSIONED_STREAM_UNVERIFIED",
    }


def test_roster_json_roundtrip_is_canonical_and_ordered():
    rebuilt = cfg.b_cfg_roster_schema_roundtrip()
    assert rebuilt == FRAME
    assert all(a is not b for a, b in zip(FRAME, rebuilt, strict=True))
    raw = cfg._canonical_roster(rebuilt)
    expected = [asdict(row) for row in FRAME]
    assert json.loads(raw) == expected
    assert raw == json.dumps(expected, separators=(",", ":"), sort_keys=True).encode("ascii")
    assert raw == cfg._canonical_roster(cfg.b_cfg_roster_schema_roundtrip())
    assert sha256(raw).hexdigest() in TEXT


def _archived_exclusions():
    # Read only the custodian's two constant declarations without loading its transport.
    custodian = ROOT / "hegel_dual/stage0/arena_a1_json_metadata_custodian.py"
    declarations = {}
    for node in ast.parse(custodian.read_bytes()).body:
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name in {"ARCHIVED_ORIGINAL_NOMINEE_SLUGS", "ARCHIVED_ORIGINAL_NOMINEE_IDS"}:
            assert isinstance(node.value, ast.Call) and node.value.func.id == "frozenset"
            declarations[name] = ast.literal_eval(node.value.args[0])
    return (declarations["ARCHIVED_ORIGINAL_NOMINEE_IDS"],
            declarations["ARCHIVED_ORIGINAL_NOMINEE_SLUGS"])


def test_audit_compares_the_unchanged_a1_v25_frame():
    lines = A1_PAPER.read_text(encoding="utf-8").splitlines()
    published = [line for line in lines if re.match(r"^\| N\d\d \|", line)]
    assert published == [
        "| " + " | ".join(astuple(row)) + " |" for row in A1_PROSPECTIVE_32_NOMINEES
    ]


def test_literal_audit_against_both_a1_lists():
    archived_ids, archived_slugs = _archived_exclusions()
    assert len(archived_ids) == len(archived_slugs) == 8
    assert {key for key, _ in cfg._ARCHIVED_A1} == archived_ids
    assert {slug for _, slug in cfg._ARCHIVED_A1} == archived_slugs
    a1 = A1_PROSPECTIVE_32_NOMINEES
    assert [row.slot for row in a1] == [f"N{i:02}" for i in range(1, 33)]
    combined = (*FRAME, *a1)
    ids = [row.nominee_id for row in combined] + list(archived_ids)
    slugs = [row.repo_slug for row in combined] + list(archived_slugs)
    owners = [slug.split("/")[0] for slug in slugs]
    stewards = ([row.model_owner_claim for row in FRAME] +
                [row.independent_org_claim for row in a1] +
                [slug.split("/")[0] for slug in archived_slugs])
    for values in (ids, slugs, owners, stewards):
        assert len(values) == len(set(map(str.casefold, values))) == 72
    result = cfg.cross_arena_literal_audit()
    assert result == cfg.cross_arena_literal_audit()
    assert result.rows_compared == 72 and result.archived_owner_proxies == 8
    assert result.slug_collisions == result.owner_collisions == 0
    assert result.nominee_id_collisions == result.steward_collisions == 0
    assert result.verified_real_independence_count == 0


def test_audit_detects_cross_frame_and_archived_collisions_in_mixed_case(monkeypatch):
    a1 = A1_PROSPECTIVE_32_NOMINEES[0]
    archived_id, archived_slug = cfg._ARCHIVED_A1[0]
    same_a1 = replace(FRAME[0], nominee_id=a1.nominee_id.lower(), repo_slug=a1.repo_slug.upper(),
                      model_owner_claim=a1.independent_org_claim.upper())
    same_old = replace(FRAME[1], nominee_id=archived_id.lower(), repo_slug=archived_slug.upper(),
                       model_owner_claim=archived_slug.split("/")[0].lower())
    owner_only = replace(FRAME[2], repo_slug=FRAME[3].repo_slug.split("/")[0].upper() + "/other")
    changed = (same_a1, same_old, owner_only, *FRAME[3:])
    monkeypatch.setattr(cfg, "B_CFG_PROSPECTIVE_32_NOMINEES", changed)
    audit = cfg.cross_arena_literal_audit()
    assert audit.slug_collisions == audit.nominee_id_collisions == audit.steward_collisions == 2
    assert audit.owner_collisions == 3
    assert audit.verified_real_independence_count == 0


# G, d, per-arena classes, losses, native positions, C1, dev uses, balanced uses, peak
CASES = (
    (8, 4, 24, 8, 550, 64, 40, 10, 84),
    (8, 6, 26, 6, 550, 64, 40, 7, None),
    (8, 8, 28, 4, 550, 64, 40, 5, None),
    (11, 4, 27, 5, 730, 88, 55, 14, 125),
    (11, 6, 29, 3, 730, 88, 55, 10, None),
    (11, 8, 31, 1, 730, 88, 55, 7, None),
    (13, 4, 29, 3, 850, 104, 65, 17, 146),
    (13, 6, 31, 1, 850, 104, 65, 11, None),
    (13, 8, 33, -1, 850, 104, 65, 9, None),
)


@pytest.mark.parametrize("g,d,classes,losses,native,c1,uses,balanced,peak", CASES)
def test_strict_capacity_and_count_stop(g, d, classes, losses, native, c1, uses, balanced, peak):
    floor = cfg.strict_capacity_floor(g, d)
    assert floor.min_classes_per_arena == classes == 12 + g + d
    assert floor.min_classes_both_arenas == 2 * classes
    assert floor.losses_allowed_per_arena == losses
    assert floor.native_positions_per_arena == native
    assert floor.c1_positions_per_arena == c1
    assert floor.dev_releases_min_per_arena == uses
    assert floor.dev_releases_per_class_balanced == balanced
    assert floor.peak_dev_positions_d4 == peak
    for bound in range(35):
        assert floor.optimistic_stop_triggered(bound) is (bound < 12 + g + d)


@pytest.mark.parametrize("protected", [11, 10, 0, 12.0, True])
@pytest.mark.parametrize("helper", [cfg.strict_capacity_floor, cfg.pagination_triage_coverage])
def test_strict_counts_reject_invalid_protected_counts(helper, protected):
    with pytest.raises(ValueError, match="^Turn 18 requires at least 12 protected classes$"):
        helper(13, d=8, protected=protected)


def test_protected_class_floor_for_capacity_and_pagination():
    floor = cfg.strict_capacity_floor(13, d=8)
    assert floor == cfg.strict_capacity_floor(13, d=8, protected=12)
    extra = cfg.strict_capacity_floor(13, d=8, protected=13)
    assert (floor.min_classes_per_arena, extra.min_classes_per_arena) == (33, 34)
    assert floor.optimistic_stop_triggered(32) and extra.optimistic_stop_triggered(32)

    page = cfg.pagination_triage_coverage(13)
    assert page == cfg.pagination_triage_coverage(13, protected=12)
    smaller = cfg.pagination_triage_coverage(13, protected=13)
    assert (page.max_observed_release_uses, smaller.max_observed_release_uses) == (56, 48)


def test_nonstandard_frame_and_protected_reserve_change_stop():
    floor = cfg.strict_capacity_floor(9, protected=14, frame_slots=36)
    assert floor.min_classes_per_arena == 27
    assert floor.losses_allowed_per_arena == 9
    assert floor.optimistic_stop_triggered(26)
    assert not floor.optimistic_stop_triggered(27)
    with pytest.raises(ValueError):
        floor.optimistic_stop_triggered(-1)


@pytest.mark.parametrize("kwargs", [
    dict(G=0), dict(G=True), dict(G=8, d=3), dict(G=8, d=4.0),
    dict(G=13, protected=-1), dict(G=13, frame_slots=0),
])
def test_invalid_strict_counts(kwargs):
    with pytest.raises(ValueError):
        cfg.strict_capacity_floor(**kwargs)
    with pytest.raises(ValueError):
        cfg.pagination_triage_coverage(**kwargs)


def test_first_page_shortfalls_and_optimistic_g13_limit():
    eight = cfg.pagination_triage_coverage(8, d=4)
    assert eight.dev_classes_observable == 4
    assert eight.releases_per_page == 8 < eight.dev_releases_per_class_balanced == 10
    assert eight.max_observed_release_uses == 32 < eight.dev_releases_min_per_arena == 40
    thirteen = cfg.pagination_triage_coverage(13)
    assert thirteen.max_dev_classes == thirteen.dev_classes_observable == 7
    assert thirteen.max_observed_release_uses == 56 < thirteen.dev_releases_min_per_arena == 65
    for report in (eight, thirteen):
        assert report.status == TRIAGE and report.certifiable is False


def test_page_never_certifies_and_does_not_create_classes():
    full = cfg.pagination_triage_coverage(8, d=4, releases_per_page=12)
    assert full.max_observed_release_uses == 48 > full.dev_releases_min_per_arena
    assert full.status == TRIAGE and full.certifiable is False
    over = cfg.pagination_triage_coverage(13, d=8)
    assert over.dev_releases_per_class_balanced == 9
    assert over.dev_classes_observable == 7 and over.max_observed_release_uses == 56
    empty = cfg.pagination_triage_coverage(13, frame_slots=25)
    assert empty.dev_releases_per_class_balanced is None
    assert empty.max_observed_release_uses == 0 and empty.certifiable is False
    with pytest.raises(ValueError):
        cfg.pagination_triage_coverage(8, releases_per_page=0)


def test_memo_frame_matches_all_fields_in_order():
    names = [field.name for field in fields(cfg.BCfgPaperNominee)]
    assert "| " + " | ".join(names) + " |" in TEXT
    assert _table("slot") == [astuple(row) for row in FRAME]
    assert len(re.findall(r"^\| B\d\d \|", TEXT, re.MULTILINE)) == 32


def test_memo_capacity_both_frames_and_totals():
    expected = []
    for g, d, classes, losses, native, c1, uses, balanced, peak in CASES:
        for arena, count in (("A-1", 1), ("B-CFG", 1), ("Both", 2)):
            expected.append(tuple(map(str, (
                g, d, arena, count * classes, count * losses, f"{count * native:,}",
                count * c1, count * uses, balanced, peak or "—", count * 32, 0,
            ))))
    assert _table("G") == expected


def _survival(q: Fraction, max_losses: int) -> Fraction:
    """Sum the lower tail of losses to check the memo's upper tail of survivors."""
    return sum(comb(32, k) * (1 - q)**k * q**(32 - k) for k in range(max_losses + 1))


def test_memo_single_and_dual_survival_exact_binomial_tails():
    rows = _table("q")
    assert [row[0] for row in rows] == ["0.95", "0.90", "0.85", "0.80", "0.75"]
    for q, *percentages in rows:
        expected = []
        for losses in (8, 5, 3):
            p = _survival(Fraction(q), losses)
            expected.extend((p, p**2))
        for displayed, exact in zip(percentages, expected, strict=True):
            assert re.fullmatch(r"\d+\.\d{6}%", displayed)
            assert Fraction(displayed[:-1]) / 100 == Fraction(round(exact * 10**8), 10**8)


def test_g13_count_breakpoint_and_conditional_burden():
    target = Fraction(4, 5)
    assert _survival(Fraction("0.94324"), 3)**2 < target < _survival(Fraction("0.94325"), 3)**2
    remaining = target / _survival(Fraction("0.95"), 3)**2
    assert round(remaining * 10_000) == 9326
    for phrase in ("0.94324", "0.94325", "93.26", "60.0% per arena and 36.0% across both",
                   "27.2% per arena and 7.4% across both"):
        assert phrase in TEXT


def test_g13_count_and_sign_sensitivity_before_and_after_additional_gates():
    q = Fraction(19, 20)
    sign = sum(comb(13, wins) * q**wins * (1 - q)**(13 - wins) for wins in range(10, 14))
    count_and_sign = _survival(q, 3)**2 * sign**28
    complete = count_and_sign * Fraction(95, 100)**2 * Fraction(99, 100)
    assert complete < count_and_sign < Fraction(4, 5)
    assert round(count_and_sign * 10_000) == 7863 and "78.63%" in TEXT
    assert round(complete * 10_000) == 7026 and "70.26%" in TEXT


def test_memo_holds_both_screens_and_limits_triage():
    for phrase in (
        "VERDICT = REASONED_PRE_SCREEN_HOLD_FEASIBILITY_UNESTABLISHED",
        "verified_supply_A1 = 0", "verified_supply_B = 0", "Zero B screen authority",
        "verified_real_independence_count = 0", "B-CT remains in reserve",
        "optimistic_class_bound < 12 + G + d", "optimistic simultaneous role matching",
        "8 < 10", "7 × 8 = 56 < 65", TRIAGE, ">= 80% across all gates",
        "0/8 immediate clearances and 4/8 single-SPDX",
    ):
        assert phrase in TEXT


@pytest.mark.parametrize("source,digest", [
    (RULING, "0557dacc39d28d0e2d04ba3596957408b7acd9c0da0cf4e7d102de80f3b9b3c3"),
    (ARCH / "HEGEL_DUAL_STAGE0_ARENA_B_V2_5_DOMAIN_COMPARISON.md",
     "de161840f6296d771f65818046548fb56d1b49faac031cd98ea88a80d40a3dac"),
    (ARCH / "HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md",
     "3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f"),
    (A1_PAPER, "e17596f16dc62c08caab538e3bb1680a07754ad8bec695575ba651dcf3f37526"),
])
def test_immutable_authority_pins(source, digest):
    assert sha256(source.read_bytes()).hexdigest() == digest
    assert source.name in TEXT and digest in TEXT


def test_terminal_turn18_status_matches_verbatim():
    header = b"## Machine-readable Turn 18 status\n\n```text\n"
    source = RULING.read_bytes()
    section = source[source.index(header):]
    assert section.endswith(b"```\n")
    lines = section.removeprefix(header).removesuffix(b"```\n").splitlines()
    assert all(line.count(b" = ") == 1 for line in lines)
    assert len(lines) == len({line.split(b" = ")[0] for line in lines}) == 59
    paper = PAPER.read_bytes()
    assert paper.count(header) == 1 and paper.endswith(section)


def test_offline_module_has_no_network_or_subprocess_imports():
    tree = ast.parse(Path(cfg.__file__).read_bytes())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots.isdisjoint({"network", "urllib", "http", "socket", "subprocess",
                             "requests", "httpx", "aiohttp", "ftplib"})
    assert roots <= {"dataclasses", "json", "prospective_power_analysis"}
