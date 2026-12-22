"""Offline Turn 12 tests. All three FCC inputs are invented in memory."""

import csv
import io
import json
import signal
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha1, sha256
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import pytest

from hegel_dual.stage0 import arena_b_v22_fcc_topology_probe as probe


CENTERS = (
    ("SEATTLE", "WA"), ("MIAMI", "FL"), ("DENVER", "CO"), ("BOSTON", "MA"),
    ("PHOENIX", "AZ"), ("MINNEAPOLIS", "MN"), ("ATLANTA", "GA"), ("PORTLAND", "OR"),
    ("DALLAS", "TX"), ("DETROIT", "MI"), ("SALT LAKE CITY", "UT"), ("NEW ORLEANS", "LA"),
)
REGIONS = [f"region_{i:02d}" for i in range(1, 13)]
INPUTS = ("domain", "interference", "station_info")
HEADER = ("FacID", "Call", "Country", "City", "Lat", "DMA", "Lon", "Eligible",
          "Population", "Channel", "secret_header")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("The topology tests must stay offline")

    monkeypatch.setattr(probe, "build_opener", deny)


def _csv(rows):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue().encode()


def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _digests(data):
    return dict(file_bytes=len(data), file_sha256=sha256(data).hexdigest(),
                git_blob_sha1=sha1(f"blob {len(data)}\0".encode() + data).hexdigest())


class Tables:
    def __init__(self):
        self.domains = []
        self.rules = []
        self.info = [HEADER]

    def add(self, station, channels=(14,), *, rank=None, city=None, dma=None, country="US",
            eligible=True, home=14):
        name, state = CENTERS[rank - 1] if rank else ("UNLISTED", "WA")
        self.domains.append((station, *channels))
        self.info.append((station, "private-call", country, city or name, "private-lat",
                          dma or f"{name.title()}, {state}", "private-lon", eligible,
                          "private-population", home, "private-extra"))

    def ban(self, u, v, left=14, right=14):
        for a, b, x, y in ((u, v, left, right), (v, u, right, left)):
            self.rules.append(("CO" if x == y else f"ADJ{y - x:+d}", x, y, a, b))

    def raw(self):
        return _csv(self.domains), _csv(self.rules), _csv(self.info)

    def evaluate(self):
        return probe.evaluate_fcc_static_topology(*self.raw(), enforce_pinned_digests=False)


def _roster():
    tables = Tables()
    for rank in range(1, 13):
        tables.add(rank, rank=rank)
    return tables


def _decision(receipt, expected):
    assert receipt["disposition"] == expected
    authorized = receipt["enforce_pinned_digests"] and expected in {
        "DECISIVE_GEOGRAPHIC_STOP", "DECISIVE_RESOURCE_STOP"}
    assert receipt["cudf_fallback_authorized"] is authorized
    assert receipt["negative_result_credit"] == int(authorized)


def test_common_filters_before_two_distinct_city_passes():
    assert probe.UHF_CHANNELS == set(range(14, 52)) - {37}
    tables = Tables()
    tables.add(1, (2, 14, 38), rank=1, home=51)
    tables.add(2, (14, 38), home=7)
    tables.add(3, (14, 38), home=0)
    tables.add(4, country="CA", home=52)
    tables.add(5, eligible=False)
    for station, dma in enumerate(("Honolulu, HI", "Virgin Islands", "Anchorage, AK",
                                   "Fairbanks, AK", "Juneau, AK", "Puerto Rico"), 6):
        tables.add(station, dma=dma)
    tables.add(12, country="CA", dma="Honolulu, HI", home=37)
    tables.add(13, (6,), eligible=False, home=6)
    tables.add(14, (7, 13), home=13)
    tables.add(15, (37,), home=7)
    for neighbor in [2, *range(4, 13)]:
        tables.ban(1, neighbor)
    tables.ban(1, 3, 38, 38)
    tables.ban(2, 3)
    receipt = tables.evaluate()
    assert not receipt["input_integrity_errors"]
    assert receipt["exclusions"] == {
        "disjoint": dict(non_mainland=7, ineligible_us=2, canada=1, no_uhf=2),
        "overlapping": dict(non_mainland=7, ineligible_us=2, canada=2, no_uhf=3),
    }
    for stage, entries, edges in [(1, 6, 3), (2, 3, 2)]:
        national = receipt[f"national_stage{stage}"]
        assert national["stations"] == 3
        assert national["total_domain_entries"] == entries
        assert national["station_edges"] == national["active_channel_bans"] == edges
    region = receipt["regions"][0]
    assert region["stage1"]["seed_count"] == region["stage2"]["seed_count"] == 1
    assert region["stage1"]["station_count"] == 3
    assert region["stage1"]["internal_station_edges"] == region["stage1"]["internal_channel_bans"] == 3
    assert region["stage1"]["outside_partner_count"] == region["stage1"]["crossing_channel_bans"] == 0
    assert region["stage1_to_stage2_dropped_stations"] == 1
    assert region["n"] == region["V"] == 2
    assert region["stage2"]["internal_station_edges"] == region["stage2"]["crossing_channel_bans"] == 1
    assert region["stage2"]["outside_partner_count"] == 1


def test_channel_37_ban_is_counted_as_unsupported_without_creating_a_stage1_edge():
    tables = Tables()
    for station in (1, 2):
        tables.add(station, (14, 37), rank=1)
    tables.ban(1, 2, 37, 37)
    receipt = tables.evaluate()
    assert receipt["complete"] and receipt["fcc_tables"]["unique_undirected_pairs"] == 1
    first, seattle = receipt["national_stage1"], receipt["regions"][0]
    assert first["total_domain_entries"] == 2
    assert first["station_edges"] == first["active_channel_bans"] == 0
    assert seattle["stage1"]["internal_station_edges"] == seattle["stage1"]["internal_channel_bans"] == 0
    assert first["unsupported_domain_channel_count"] == seattle["unsupported_domain_channel_count"] == 2
    assert seattle["uncertain"] is True


def test_empty_postcap_domains_preserved_and_flagged_even_if_second_pass_loses_neighbor():
    tables = Tables()
    tables.add(1, (14, 40), rank=1)
    tables.add(2, (40, 42), home=40)
    tables.ban(1, 2, 40, 40)
    tables.add(3, (40, 42), home=42, rank=2)
    tables.add(4, (40,), home=2, rank=2)
    tables.add(5, (14, 37), rank=3)
    receipt = tables.evaluate()
    assert not receipt["input_integrity_errors"]
    assert receipt["national_stage1"]["unsupported_domain_channel_count"] == 1
    national = receipt["national_stage2"]
    assert national["stations"] == 5
    assert national["empty_postcap_home_uhf_stations"] == 2
    assert national["empty_postcap_domain_stations"] == 3
    first, second, third = receipt["regions"][:3]
    assert first["stage1"]["empty_postcap_home_uhf_count"] == 1
    assert first["stage2"]["empty_postcap_home_uhf_count"] == 0
    for stage in ("stage1", "stage2"):
        assert second[stage]["empty_postcap_home_uhf_count"] == 1
        assert second[stage]["empty_postcap_domain_count"] == 2
    assert (second["n"], second["V"], second["C"]) == (2, 0, 2)
    assert second["domain_size_histogram"] == {"0": 2}
    assert third["unsupported_domain_channel_count"] == 1
    assert first["uncertain"] and second["uncertain"] and third["uncertain"]


def test_national_boundaries_reciprocal_bans_and_brute_force_template_dimensions():
    tables = Tables()
    domains = {1: (14, 15, 16), 2: (15, 16), 3: (14, 15), 4: (14, 15, 16)}
    for station, channels in domains.items():
        tables.add(station, channels, rank=1 if station == 1 else None)
    tables.domains.insert(0, ("station_id", "ch1", "ch2", "ch3"))
    tables.rules.append(("type", "ch1", "ch2", "st1", "st2"))
    for ban in ((1, 2, 14, 15), (1, 2, 15, 15), (1, 3, 16, 14),
                (2, 4, 16, 15), (2, 4, 16, 16), (3, 4, 14, 14)):
        tables.ban(*ban)
    tables.rules.extend([("CO", 15, 15, 1, 2), ("CO", 14, 14, 1, 2),
                         ("CO", 51, 51, 4), ("CO", 16, 16, 1)])
    receipt = tables.evaluate()
    assert not receipt["input_integrity_errors"]
    stats = receipt["fcc_tables"]
    assert stats["domain_format"] == stats["interference_format"] == "headered"
    assert stats["asymmetric_pair_count"] == stats["unknown_station_references"] == 0
    assert stats["unique_undirected_pairs"] == 6
    assert stats["zero_neighbor_interference_rows"] == stats["out_of_domain_channel_references"] == 2
    region = receipt["regions"][0]
    for stage in ("stage1", "stage2"):
        assert region[stage]["station_count"] == 3
        assert region[stage]["internal_station_edges"] == 2
        assert region[stage]["internal_channel_bans"] == 3
        assert region[stage]["outside_partner_count"] == 1
        assert region[stage]["crossing_channel_bans"] == 3
    assert region["domain_size_histogram"] == {"2": 2, "3": 1}
    coordinates = [(s, c) for s in (1, 2, 3) for c in domains[s]]
    forbidden = {((u, x), (v, y)) for _, x, y, u, *others in tables.rules[1:] for v in others}
    negative = sum(u == v or ((u, x), (v, y)) in forbidden
                   for (u, x), (v, y) in combinations(coordinates, 2))
    assert region["V"] == len(coordinates) == 7
    assert region["C"] == 3 + negative == 11


def test_exact_city_seed_sets_and_ambiguity_diagnostics():
    tables = Tables()
    tables.add(1, city="Seattle", rank=1)
    tables.add(2, city="Seattle WA", rank=1)
    tables.add(3, rank=8)
    tables.add(4, rank=8, dma="Portland, ME")
    tables.add(5, rank=3, dma="Denver, NC")
    tables.add(6, rank=4, city="BOSTON ")
    tables.add(7, rank=4)
    receipt = tables.evaluate()
    seattle, miami, denver, boston = receipt["regions"][:4]
    assert seattle["case_mismatch"] and not seattle["absent_seed"] and seattle["uncertain"]
    assert seattle["partial_case_variant_excluded"] is False
    assert seattle["title_case_matches"] == seattle["title_with_state_matches"] == 1
    assert miami["absent_seed"] and not miami["case_mismatch"] and miami["uncertain"]
    assert seattle["seed_count"] == miami["seed_count"] == seattle["n"] == miami["n"] == 0
    assert boston["seed_count"] == boston["n"] == 1 and not boston["uncertain"]
    portland = receipt["regions"][7]
    assert portland["seed_count"] == portland["n"] == portland["seed_distinct_dma_count"] == 2
    assert portland["matches_multiple_dmas"] and not denver["matches_multiple_dmas"]
    for region in (portland, denver):
        assert region["contains_non_nominal_state_dma"]
        assert region["homonym_ambiguous"] and region["uncertain"]
    assert b"Portland, ME" not in _canonical(receipt)


def test_partial_case_variant_exclusion_marks_exact_city_seed_uncertain():
    tables = Tables()
    tables.add(1, rank=1, city="SEATTLE")
    tables.add(2, rank=1, city="Seattle")
    receipt = tables.evaluate()
    seattle = receipt["regions"][0]
    assert seattle["seed_count"] == seattle["n"] == 1
    assert seattle["casefold_matches"] == 2
    assert seattle["case_mismatch"] is False
    assert seattle["partial_case_variant_excluded"] is True
    assert seattle["uncertain"] is True
    seattle["partial_case_variant_excluded"] = False
    _reject_after_rehash(receipt)


def test_a_single_dma_can_still_span_states():
    tables = Tables()
    tables.add(1, rank=8, dma="Portland, ME, OR")
    portland = tables.evaluate()["regions"][7]
    assert portland["seed_distinct_dma_count"] == 1 and not portland["matches_multiple_dmas"]
    assert portland["contains_multiple_states_in_seed_dmas"] and portland["homonym_ambiguous"]
    assert portland["uncertain"] and portland["n"] == 1


def _check_graph(receipt, members, outside, clauses, uncertain):
    """Reconstruct the ledger from fixture sets, then test every subset directly."""
    assert [r["region_id"] for r in receipt["regions"]] == REGIONS
    assert [r["roster_rank"] for r in receipt["regions"]] == list(range(1, 13))
    assert receipt["uncertain_regions"] == [REGIONS[i] for i in sorted(uncertain)]
    sizes = list(map(len, members))
    assert [r["n"] for r in receipt["regions"]] == sizes
    assert [r["C"] for r in receipt["regions"]] == clauses
    large = {i for i in range(12) if sizes[i] >= 200 and clauses[i] >= 20_000}
    assert [r["exceeds_200_stations_and_20000_clauses"] for r in receipt["regions"]] == [
        i in large for i in range(12)]
    expected, conflicts = [], []
    for i, j in combinations(range(12), 2):
        shared = members[i] & members[j]
        forward, reverse = members[i] & outside[j], members[j] & outside[i]
        reasons = []
        if forward or reverse:
            reasons.append("ACTIVE_OUTSIDE_BOUNDARY_PARTNER")
        if shared:
            reasons.append("SHARED_STATION")
        if reasons:
            conflicts.append({i, j})
        expected.append(dict(region_a=REGIONS[i], region_b=REGIONS[j],
                             shared_station_count=len(shared),
                             a_in_b_outside_partners_count=len(forward),
                             b_in_a_outside_partners_count=len(reverse),
                             conflict_reasons=reasons, conflicts=bool(reasons)))
    assert len(expected) == 66 and receipt["pairs"] == expected
    exact, optimistic = [], []
    for included in product([False, True], repeat=12):
        subset = {i for i, present in enumerate(included) if present}
        if all(members[i] for i in subset) and not any(edge <= subset for edge in conflicts):
            exact.append(subset)
        if not any(edge <= (subset - uncertain) for edge in conflicts):
            optimistic.append(subset)
    five = [s for s in exact if len(s) == 5]
    hopeful = [s for s in optimistic if len(s) == 5]
    hit = sum(bool(s & large) for s in five)
    stats = receipt["enumeration"]
    assert stats["subsets_enumerated"] == 4096 and stats["five_subsets_enumerated"] == 792
    assert stats["exact_independence_number"] == max(map(len, exact))
    assert stats["exact_independent_subset_count"] == len(exact)
    assert stats["exact_compatible_5_subset_count"] == len(five)
    assert stats["compatible_5_subsets_hitting_resource_cutoff"] == hit
    assert stats["compatible_5_subsets_below_resource_cutoff"] == len(five) - hit
    assert stats["all_compatible_5_subsets_hit_resource_cutoff"] is (0 < hit == len(five))
    assert stats["min_over_5_subsets_of_max_n"] == min(
        (max(sizes[i] for i in s) for s in five), default=None)
    assert stats["min_over_5_subsets_of_max_C"] == min(
        (max(clauses[i] for i in s) for s in five), default=None)
    assert stats["min_over_5_subsets_of_max_joint_exceeding_count"] == min(
        (len(s & large) for s in five), default=None)
    assert stats["optimistic_independence_number"] == max(map(len, optimistic))
    assert stats["optimistic_compatible_5_subset_count"] == len(hopeful)
    assert stats["optimistic_all_5_subsets_hit_resource_cutoff"] is (
        bool(hopeful) and all(s & (large - uncertain) for s in hopeful))


def test_pairs_with_both_reasons_one_reason_and_zeroes_against_subset_oracle():
    tables = _roster()
    members = [{i, i + 100} for i in range(1, 13)]
    outside = [set() for _ in range(12)]
    for i in range(1, 13):
        tables.add(i + 100)
        tables.ban(i, i + 100)
    # Edges between nonseed neighbors affect the boundary only.
    for i, j in [(1, 2), (2, 3), (2, 5), (6, 8), (7, 11)]:
        tables.ban(100 + i, 100 + j)
        outside[i - 1].add(100 + j)
        outside[j - 1].add(100 + i)
    for node, (i, j) in enumerate([(1, 2), (3, 4), (3, 5)], 200):
        tables.add(node)
        for u, v in [(i, j), (j, i)]:
            tables.ban(u, node)
            members[u - 1].add(node)
            outside[u - 1].add(v)
    receipt = tables.evaluate()
    _check_graph(receipt, members, outside, [2 * len(m) - 1 for m in members], set())
    _decision(receipt, "SURVIVES_GEOGRAPHIC_SCREEN")


@pytest.mark.parametrize("ambiguous,expected", [
    (1, "DECISIVE_GEOGRAPHIC_STOP"), (2, "INCONCLUSIVE"),
])
def test_optimistic_graph_removes_disputed_edges_and_keeps_missing_vertices(ambiguous, expected):
    tables = Tables()
    groups = [set(range(1, 5)), set(range(5, 9)), set(range(9, 12))]
    members = []
    for group in groups:
        for i in sorted(group):
            tables.add(i, rank=i, dma="Elsewhere, OH" if i < ambiguous else None)
            members.append(group)
        for u, v in combinations(group, 2):
            tables.ban(u, v)
    members.append(set())  # Missing twelfth seed.
    receipt = tables.evaluate()
    _check_graph(receipt, members, [set()] * 12, [10] * 8 + [6] * 3 + [0],
                 {11} if ambiguous == 1 else {0, 11})
    assert receipt["enumeration"]["exact_independence_number"] == 3
    assert receipt["enumeration"]["optimistic_independence_number"] == 3 + ambiguous
    _decision(receipt, expected)


@pytest.mark.parametrize("variant,expected", [
    ("joint", "DECISIVE_RESOURCE_STOP"),
    ("disputed", "INCONCLUSIVE"),
    ("only_disputed_below", "INCONCLUSIVE"),
    ("199_stations", "SCALE_HOLD"),
    ("19999_clauses", "SCALE_HOLD"),
])
def test_joint_portfolio_cutoff_inclusive_and_optimistic_resource_bound(variant, expected):
    tables = Tables()
    members, clauses, uncertain = [], [], set()
    for i in range(12):
        base = 1000 * (i + 1)
        if i < 4:
            tables.add(base, rank=i + 1)
            members.append({base})
            clauses.append(1)
            continue
        if i == 4 and variant in ("disputed", "only_disputed_below"):
            uncertain.add(i)
        # 114 domains of size 15, 86 of size 14 and four bans give exactly 20,000.
        count = 199 if variant == "199_stations" else 200
        wide = 199 if count == 199 else 114
        bans = 3 if variant == "19999_clauses" or (
            i == 4 and variant == "only_disputed_below") else 4
        members.append(set(range(base, base + count)))
        for offset in range(count):
            tables.add(base + offset, range(14, 29 if offset < wide else 28), rank=i + 1,
                       dma="Elsewhere, OH" if i in uncertain else None)
        for channel in range(14, 14 + bans):
            tables.ban(base, base + 1, channel, channel)
        clauses.append(106 * wide + 92 * (count - wide) + bans)
    receipt = tables.evaluate()
    _check_graph(receipt, members, [set()] * 12, clauses, uncertain)
    _decision(receipt, expected)


@pytest.mark.parametrize("count,bans,expected", [
    (8, 12, "SURVIVES_GEOGRAPHIC_SCREEN"), (8, 13, "SCALE_HOLD"), (9, 0, "SCALE_HOLD"),
])
def test_direct_ladder_requires_both_limits(count, bans, expected):
    tables = Tables()
    for i in range(1, 13):
        if i < 5:
            tables.add(i, rank=i)
            continue
        stations = range(100 * i, 100 * i + count)
        for station in stations:
            tables.add(station, (14, 15, 16, 17) if count == 8 else (14,), rank=i)
        for u, v in list(combinations(stations, 2))[:bans]:
            tables.ban(u, v)
    _decision(tables.evaluate(), expected)


@pytest.mark.parametrize("singletons,expected", [
    (3, "SCALE_HOLD"), (4, "INCONCLUSIVE"), (5, "SURVIVES_GEOGRAPHIC_SCREEN"),
])
def test_uncertain_twelfth_vertex_matters_only_if_it_can_change_scale(singletons, expected):
    tables = Tables()
    for rank in range(1, 12):
        for offset in range(1 if rank <= singletons else 9):
            tables.add(100 * rank + offset, rank=rank)
    _decision(tables.evaluate(), expected)


def test_table_errors_are_distinct_and_one_sided_bans_are_still_counted():
    tables = _roster()
    tables.domains.extend([(1, 14), (13, 14, 14), (14,), ("bad", 14)])
    tables.rules.extend([("CO", 14, 14, 1, 1, 2, 999), ("ADJ", 14, 14, 2, 1)])
    receipt = tables.evaluate()
    stats = receipt["fcc_tables"]
    for key in ("duplicate_station_rows", "empty_domain_stations", "duplicate_domain_channels",
                "malformed_domain_rows", "malformed_interference_rows", "self_interference_count",
                "unknown_station_references", "asymmetric_pair_count"):
        assert stats[key] == 1
    assert stats["out_of_domain_channel_references"] == 0
    assert receipt["national_stage2"]["active_channel_bans"] == 1
    assert receipt["national_stage2"]["active_asymmetric_channel_bans"] == 1
    assert receipt["input_integrity_errors"] and not receipt["complete"]
    _decision(receipt, "INCONCLUSIVE")


def test_one_sided_external_report_survives_boundary_accounting():
    tables = _roster()
    tables.add(13)
    tables.add(14)
    tables.ban(1, 13)
    tables.rules.append(("CO", 14, 14, 14, 13))
    receipt = tables.evaluate()
    for stage in ("stage1", "stage2"):
        footprint = receipt["regions"][0][stage]
        assert footprint["outside_partner_count"] == footprint["crossing_channel_bans"] == 1
    assert receipt["input_integrity_errors"]
    _decision(receipt, "INCONCLUSIVE")


def test_inconsistent_city_expansion_cannot_authorize_a_stop(monkeypatch):
    expand = probe._Graph.expand

    def lose_induced_neighbor(self, seeds, within=None):
        return seeds if within is not None else expand(self, seeds)

    tables = _roster()
    tables.ban(1, 2)
    monkeypatch.setattr(probe._Graph, "expand", lose_induced_neighbor)
    receipt = tables.evaluate()
    assert not receipt["complete"] and receipt["failure_reason"] == "ANALYSIS_ERROR"
    assert receipt["enumeration"] is None and receipt["negative_result_credit"] == 0
    _decision(receipt, "INCONCLUSIVE")


def test_join_integrity_errors_override_a_decisive_topology():
    tables = _roster()
    for u, v in combinations(range(1, 13), 2):
        tables.ban(u, v)
    _decision(tables.evaluate(), "DECISIVE_GEOGRAPHIC_STOP")
    tables.info.extend([tables.info[1], ("truncated",)])
    tables.add(13, country="XX")
    tables.add(14, home=37)
    tables.add(15, eligible="maybe")
    tables.add(16)
    tables.domains.pop()
    receipt = tables.evaluate()
    for key in ("duplicate_station_info_facids", "station_info_missing_from_domain",
                "malformed_station_info_rows", "unsupported_countries", "unsupported_home_channels",
                "invalid_eligible_flags"):
        assert receipt["station_info"][key] == 1
    assert receipt["input_integrity_errors"] and not receipt["complete"]
    _decision(receipt, "INCONCLUSIVE")


@pytest.mark.parametrize("channel,affects", [(7, False), (51, True)])
def test_missing_mapping_coverage_is_not_assumed_canadian(channel, affects):
    tables = _roster()
    tables.domains.append((75, channel))
    receipt = tables.evaluate()
    assert receipt["station_info"]["domain_missing_from_station_info"] == 1
    assert receipt["station_info"]["domain_missing_could_affect_mainland_eligible_us"] is affects
    assert receipt["input_integrity_errors"] is affects
    _decision(receipt, "INCONCLUSIVE" if affects else "SURVIVES_GEOGRAPHIC_SCREEN")


def test_byte_projection_seals_unknown_columns_and_opaque_station_values():
    tables = _roster()
    tables.add(932740562, rank=1)
    domain, interference, info = tables.raw()
    info = b"\xef\xbb\xbf" + info.replace(b"private-call", b'"\xff,\n""private-call"""')
    receipt = probe.evaluate_fcc_static_topology(domain, interference, info, enforce_pinned_digests=False)
    assert receipt["complete"] and receipt["regions"][0]["seed_count"] == 2
    assert set(receipt["station_info"]["sealed_columns"]) == {
        "Call", "Lat", "Lon", "Population", "sealed_column_11"}
    payload = _canonical(receipt)
    for token in (b"private-", b"secret_header", b"932740562", b"SEATTLE", b"Seattle, WA", b"FacID"):
        assert token not in payload


@pytest.mark.parametrize("old,new", [
    (b"FacID", b"Missing"), (b"secret_header", b"City"), (b"SEATTLE", b"\xff"),
    (b"private-call", b'"unterminated'), (b"\n1,", b"\ninvalid,"),
])
def test_malformed_station_csv_or_duplicate_header_does_not_pass(old, new):
    domain, interference, info = _roster().raw()
    bad = info.replace(old, new, 1)
    receipt = probe.evaluate_fcc_static_topology(domain, interference, bad, enforce_pinned_digests=False)
    assert receipt["station_info"]["malformed_station_info_rows"] > 0
    _decision(receipt, "INCONCLUSIVE")


def test_frozen_policy_and_receipt_bindings():
    policy = probe.frozen_policy()
    assert [(r["query"], r["nominal_state"]) for r in policy["roster"]] == list(CENTERS)
    assert policy["max_stations_cutoff"] == 200 and policy["max_template_clauses_cutoff"] == 20_000
    assert policy["required_compatible_regions"] == 5 and policy["zero_valuation_drops_assumption"]
    assert policy["upstream_flags"]["city_links"] == 1 and not policy["upstream_flags"]["state_predicate"]
    tables = _roster()
    receipt = tables.evaluate()
    assert receipt["schema_version"] == "hegel_dual.b_v22.fcc_static_topology_receipt.v1"
    assert receipt["authorization_scope"] == "TURN12_B2_FCC_REGIONAL_OUTCOME_FREE_STATIC_TOPOLOGY_KILLSCREEN"
    assert receipt["reviewed_git_head"] == "1ebc0a7d30ad896753b3f86e0df53c73c491f9a4"
    assert receipt["doc_successor_git_head"] == "66d85d88e316fa055882aeea2df63da02f86d1f7"
    assert receipt["turn12_ruling_sha256"] == "dac7265ee3f384d99c85f7671439f3b121121681ec1dd58702e3f28a29743e49"
    assert receipt["v22_spec_sha256"] == "fb8d57c3263c4ba84cb5909506511d2b32eaf505a018bb2d21c931c13170b6af"
    assert receipt["satfc_repo_url"] == "https://github.com/newmanne/SATFC"
    assert receipt["satfc_pinned_commit"] == "13d57ca964a0f255550d654e5c567a5953e4791c"
    base = "simulator/src/dist/simulator_data"
    nov = f"{base}/interference_data/nov2015"
    assert receipt["pinned_inputs"] == policy["pinned_inputs"] == {
        "domain": dict(path=f"{nov}/Domain.csv", file_bytes=326806,
                       git_blob_sha1="ef8deaeaa397218568004647595028e0e5727be7",
                       file_sha256="a27d424585b66fe3941c1dcca41caff41bbe9862ec16202bcb1288470670386c"),
        "interference": dict(path=f"{nov}/Interference_Paired.csv", file_bytes=36700958,
                             git_blob_sha1="3667ba2ef2d2167104d9ec4be79a5001a24ff1e1",
                             file_sha256="6ecd6cf78a56720ae65409e931a7bca7ba5bf9942a610dd564fd3f6057499078"),
        "station_info": dict(path=f"{base}/station_info.csv", file_bytes=234166,
                             git_blob_sha1="941cb67b12ea5a5b9758e6d3da6676fa1721a018",
                             file_sha256="15fac0678d5f7021e2d1c9be98c3307da117f826b438ec3ee9ada84b34578ff1"),
    }
    assert receipt["max_wall_seconds"] == 300.0 and 0 <= receipt["elapsed_seconds"] < 300
    assert receipt["reader_sha256"] == sha256(Path(probe.__file__).read_bytes()).hexdigest()
    assert receipt["policy_sha256"] == sha256(_canonical(policy)).hexdigest()
    assert receipt["source_digests"] == dict(zip(INPUTS, map(_digests, tables.raw())))
    assert receipt["rights"] == dict(code_license="GPL-3.0", data_redistribution_rights="UNRESOLVED",
                                     code_license_does_not_confer_data_rights=True,
                                     permitted_private_use="TURN12_OUTCOME_FREE_STATIC_TOPOLOGY_SCREEN_ONLY")
    assert "SATFC_VALUE_FILE" in receipt["pre_generation_valuation_dependency"]
    assert receipt["prohibited_actions_confirmed_zero"] == dict.fromkeys((
        "java_invocations", "gradle_invocations", "simulator_runs", "solver_calls", "lean_calls",
        "valuation_files_read", "historical_participation_files_read", "cnfs_emitted",
        "live_llm_calls", "custody_reservations"), 0)
    probe.verify_export_sanitization(json.loads(_canonical(receipt)))
    assert receipt.pop("body_sha256") == sha256(_canonical(receipt)).hexdigest()


def test_timeout_and_default_digest_rejection_are_incomplete():
    raw = _roster().raw()
    expired = probe.evaluate_fcc_static_topology(*raw, enforce_pinned_digests=False,
                                                 max_wall_seconds=0.0)
    mismatch = probe.evaluate_fcc_static_topology(*raw)
    assert expired["timed_out"] and not mismatch["timed_out"]
    for receipt in (expired, mismatch):
        assert not receipt["complete"]
        _decision(receipt, "INCONCLUSIVE")
        probe.verify_export_sanitization(receipt)


@pytest.fixture(scope="module")
def clean_receipt():
    return _roster().evaluate()


@pytest.mark.parametrize("change", [
    lambda r: r.update(FacID=123),
    lambda r: r["regions"][0].update(Call="forbidden"),
    lambda r: r["pairs"][0].update(Population=9),
    lambda r: r["national_stage1"].update(Lat=1),
    lambda r: r["station_info"].update(Lon=1),
    lambda r: r["station_info"]["sealed_columns"].append("secret"),
    lambda r: r["station_info"]["sealed_columns"].append("sealed_column_93333"),
    lambda r: r["prohibited_actions_confirmed_zero"].update(solver_calls=1),
    lambda r: r["prohibited_actions_confirmed_zero"].update(java_invocations=False),
    lambda r: r["regions"].pop(),
    lambda r: r["regions"][0].update(C=2),
    lambda r: r["regions"][0].update(n=True),
    lambda r: r["regions"][0].update(casefold_matches=2),
    lambda r: r["regions"][0]["domain_size_histogram"].update({"123456789": 1}),
    lambda r: r["pairs"].pop(),
    lambda r: r["pairs"][0].update(shared_station_count=1),
    lambda r: r["enumeration"].update(exact_compatible_5_subset_count=791),
    lambda r: r.update(policy_sha256="0" * 64),
    lambda r: r.update(reader_sha256="0" * 64),
    lambda r: r.update(clock_basis="wall clock"),
    lambda r: r.update(cudf_fallback_authorized=True),
    lambda r: r.update(disposition="DECISIVE_RESOURCE_STOP"),
])
def test_unsafe_receipts_rejected_even_after_rehash(clean_receipt, change):
    receipt = deepcopy(clean_receipt)
    change(receipt)
    _reject_after_rehash(receipt)


def _reject_after_rehash(receipt):
    receipt.pop("body_sha256")
    receipt["body_sha256"] = sha256(_canonical(receipt)).hexdigest()
    with pytest.raises(ValueError):
        probe.verify_export_sanitization(receipt)


def test_disjoint_regions_cannot_report_a_crossing_in_only_one_direction():
    tables = _roster()
    tables.add(101)
    tables.add(102)
    tables.ban(1, 101)
    tables.ban(101, 102)
    tables.ban(102, 2)
    receipt = tables.evaluate()
    pair = receipt["pairs"][0]
    assert pair["shared_station_count"] == 0
    assert pair["a_in_b_outside_partners_count"] == pair["b_in_a_outside_partners_count"] == 1
    pair["a_in_b_outside_partners_count"] = 0
    _reject_after_rehash(receipt)


def test_bad_body_sha256_rejected(clean_receipt):
    with pytest.raises(ValueError):
        probe.verify_export_sanitization(dict(clean_receipt, body_sha256="0" * 64))


def _pin_tables(monkeypatch, tables):
    sources = dict(zip(INPUTS, tables.raw()))
    pins = {key: dict(path=probe.PINNED_INPUTS[key]["path"], **_digests(data))
            for key, data in sources.items()}
    monkeypatch.setattr(probe, "PINNED_INPUTS", pins)
    return sources


@pytest.fixture
def synthetic_pins(monkeypatch):
    tables = _roster()
    tables.ban(1, 2)
    return _pin_tables(monkeypatch, tables)


def test_unpinned_decisive_stop_cannot_authorize_cudf_or_earn_credit(monkeypatch):
    tables = _roster()
    for u, v in combinations(range(1, 13), 2):
        tables.ban(u, v)
    receipt = tables.evaluate()
    assert receipt["disposition"] == "DECISIVE_GEOGRAPHIC_STOP"
    assert receipt["enforce_pinned_digests"] is False
    assert receipt["cudf_fallback_authorized"] is False
    assert receipt["negative_result_credit"] == 0
    _reject_after_rehash(dict(receipt, cudf_fallback_authorized=True))
    _reject_after_rehash(dict(receipt, negative_result_credit=1))

    sources = _pin_tables(monkeypatch, tables)
    pinned = probe.evaluate_fcc_static_topology(*sources.values())
    assert pinned["enforce_pinned_digests"] is True
    _decision(pinned, "DECISIVE_GEOGRAPHIC_STOP")


@pytest.mark.parametrize("name,field", tuple(product(INPUTS, ("file_bytes", "git_blob_sha1", "file_sha256"))))
def test_each_pin_is_mandatory(synthetic_pins, name, field):
    pin = probe.PINNED_INPUTS[name]
    pin[field] = pin[field] + 1 if field == "file_bytes" else "0" * len(pin[field])
    receipt = probe.evaluate_fcc_static_topology(*synthetic_pins.values())
    assert not receipt["complete"] and receipt["failure_reason"] == "PIN_MISMATCH"
    assert not probe._pins_match(receipt["source_digests"], probe.PINNED_INPUTS)
    pin[field] = None
    assert not probe._pins_match(receipt["source_digests"], probe.PINNED_INPUTS)
    del pin[field]
    assert not probe._pins_match(receipt["source_digests"], probe.PINNED_INPUTS)
    _decision(receipt, "INCONCLUSIVE")


@pytest.mark.parametrize("field", ["file_sha256", "git_blob_sha1"])
def test_rehashed_receipt_cannot_substitute_a_station_digest(synthetic_pins, field):
    receipt = probe.evaluate_fcc_static_topology(*synthetic_pins.values())
    assert receipt["complete"] and receipt["enforce_pinned_digests"]
    station = receipt["source_digests"]["station_info"]
    station[field] = "0" * len(station[field])
    assert not probe._pins_match(receipt["source_digests"], probe.PINNED_INPUTS)
    _reject_after_rehash(receipt)


@pytest.mark.parametrize("one_shot", [True, False])
def test_cli_canonical_receipt_and_detached_signature(synthetic_pins, monkeypatch, tmp_path,
                                                      capsys, one_shot):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

    monkeypatch.setattr(probe, "fetch_pinned_sources", lambda deadline: synthetic_pins)
    output, signature, key = (tmp_path / name for name in ("receipt", "signature", "key"))
    args = ["--output", str(output), "--timeout-seconds", "300"]
    if not one_shot:
        key.write_bytes(bytes(range(32)))
        args += ["--signature-output", str(signature), "--signing-key", str(key)]
    assert probe.main(args) == 0
    payload = output.read_bytes()
    receipt = json.loads(payload)
    assert payload == _canonical(receipt)
    assert receipt["complete"] and receipt["enforce_pinned_digests"]
    _decision(receipt, "SURVIVES_GEOGRAPHIC_SCREEN")
    probe.verify_export_sanitization(receipt)
    assert receipt["source_digests"] == {k: _digests(v) for k, v in synthetic_pins.items()}
    detached = json.loads(capsys.readouterr().out if one_shot else signature.read_bytes())
    assert set(detached) == {"algorithm", "receipt_sha256", "signature_hex", "public_key_hex", "one_shot_key"}
    assert detached["receipt_sha256"] == sha256(payload).hexdigest()
    assert detached["algorithm"] == "Ed25519" and detached["one_shot_key"] is one_shot
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"]))
    signed = bytes.fromhex(detached["signature_hex"])
    public.verify(signed, payload)
    if not one_shot:
        assert signature.read_bytes() == _canonical(detached)
        Ed25519PrivateKey.from_private_bytes(key.read_bytes()).public_key().verify(signed, payload)
    with pytest.raises(InvalidSignature):
        public.verify(signed, payload[:-1] + bytes([payload[-1] ^ 1]))
    with pytest.raises(SystemExit):
        probe.main(args)
    assert output.read_bytes() == payload


@pytest.mark.parametrize("location", [
    "workflow/key", "stage0_k0/key", "stage0_k0_v2/key", "stage0_k0_v21/key", "stage0_k0_v22/key",
    "raw_cache/key", "key.CSV", "key.zip", "key.json", "key.jsonl",
    "symlink", "hardlink", "oversized", "directory",
])
def test_cli_rejects_unsafe_signing_keys_before_open_or_acquisition(tmp_path, monkeypatch, location):
    path = tmp_path / location
    path.parent.mkdir(parents=True, exist_ok=True)
    if location in ("symlink", "hardlink"):
        target = tmp_path / "operator.key"
        target.write_bytes(bytes(32))
        if location == "symlink":
            path.symlink_to(target)
        else:
            path.hardlink_to(target)
    elif location == "directory":
        path.mkdir()
    else:
        path.write_bytes(bytes(33 if location == "oversized" else 32))
    monkeypatch.setattr(probe, "open", lambda *a, **kw: pytest.fail("key opened"), raising=False)
    monkeypatch.setattr(probe, "fetch_pinned_sources", lambda deadline: pytest.fail("acquisition reached"))
    output = tmp_path / "receipt"
    with pytest.raises(ValueError, match="signing key"):
        probe.main(["--output", str(output), "--signing-key", str(path)])
    assert not output.exists()


def test_signing_key_must_match_the_file_checked_before_open(tmp_path, monkeypatch):
    path, other = tmp_path / "operator.key", tmp_path / "other.key"
    path.write_bytes(bytes(32))
    other.write_bytes(bytes(range(32)))

    def open_other(name, *args, **kwargs):
        assert name == path
        return open(other, *args, **kwargs)

    monkeypatch.setattr(probe, "open", open_other, raising=False)
    with pytest.raises(ValueError, match="signing key changed"):
        probe._read_signing_key(path)


@pytest.mark.parametrize("error", [TimeoutError, OSError])
def test_cli_acquisition_failure_is_sanitized(monkeypatch, tmp_path, error):
    def fail(deadline):
        raise error("secret transport detail")

    monkeypatch.setattr(probe, "fetch_pinned_sources", fail)
    path = tmp_path / "receipt"
    assert probe.main(["--output", str(path)]) == 1
    assert b"secret" not in path.read_bytes()
    receipt = json.loads(path.read_bytes())
    assert receipt["timed_out"] is (error is TimeoutError)
    assert not receipt["complete"]
    _decision(receipt, "INCONCLUSIVE")
    probe.verify_export_sanitization(receipt)


def test_existing_signature_path_refused_before_acquisition(tmp_path):
    output = tmp_path / "receipt"
    with pytest.raises(SystemExit):
        probe.main(["--output", str(output), "--signature-output", __file__])
    assert not output.exists()


@pytest.mark.parametrize("seconds", ["-1", "300.01", "nan", "inf"])
def test_invalid_timeouts_refused_before_access(tmp_path, seconds):
    with pytest.raises(ValueError):
        probe.evaluate_fcc_static_topology(*_roster().raw(), max_wall_seconds=float(seconds))
    with pytest.raises(SystemExit):
        probe.main(["--output", str(tmp_path / "receipt"), "--timeout-seconds", seconds])


def test_finish_uses_monotonic_microseconds_and_rejects_one_microsecond_of_drift(monkeypatch):
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz):
            assert tz == timezone.utc
            return started

    ticks = iter((10_000_000_000, 11_234_567_999))
    monkeypatch.setattr(probe, "datetime", FrozenClock)
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: 10.0, monotonic_ns=lambda: next(ticks)))
    receipt = _roster().evaluate()
    assert receipt["clock_basis"] == "UTC start plus monotonic elapsed time"
    assert receipt["started_at_utc"] == started.isoformat(timespec="microseconds")
    finished = datetime.fromisoformat(receipt["finished_at_utc"])
    assert (finished - started).total_seconds() == receipt["elapsed_seconds"] == 1.234567
    receipt["finished_at_utc"] = (finished + timedelta(microseconds=1)).isoformat(timespec="microseconds")
    _reject_after_rehash(receipt)


@pytest.mark.parametrize("cli", [False, True])
def test_analysis_expires_on_the_original_deadline(synthetic_pins, monkeypatch, tmp_path, cli):
    now = 0.0

    def tick():
        nonlocal now
        now += 1.0
        return now

    def slow_fetch(deadline):
        nonlocal now
        now = deadline - 20.0
        return synthetic_pins

    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=tick, monotonic_ns=lambda: int(tick() * 1e9)))
    if cli:
        monkeypatch.setattr(probe, "fetch_pinned_sources", slow_fetch)
        path = tmp_path / "receipt"
        assert probe.main(["--output", str(path)]) == 1
        receipt = json.loads(path.read_bytes())
    else:
        receipt = probe.evaluate_fcc_static_topology(*synthetic_pins.values(), max_wall_seconds=20.0)
    assert receipt["source_digests"].keys() == synthetic_pins.keys()
    assert receipt["elapsed_seconds"] >= receipt["timeout_seconds"] == (300.0 if cli else 20.0)
    assert receipt["timed_out"] and not receipt["complete"]
    assert receipt["negative_result_credit"] == 0 and receipt["enumeration"] is None
    _decision(receipt, "INCONCLUSIVE")


def test_cli_alarm_interrupts_blocked_fetch_and_restores_previous_handler(monkeypatch, tmp_path):
    previous = signal.getsignal(signal.SIGALRM)

    def stalled_fetch(deadline):
        handler = signal.getsignal(signal.SIGALRM)
        assert handler is not previous
        try:
            handler(signal.SIGALRM, None)
        except OSError:
            pytest.fail("A socket retry could swallow a wall alarm raised as an OSError")

    monkeypatch.setattr(probe, "fetch_pinned_sources", stalled_fetch)
    path = tmp_path / "receipt"
    assert probe.main(["--output", str(path)]) == 1
    receipt = json.loads(path.read_bytes())
    assert receipt["timed_out"] and not receipt["complete"]
    assert signal.getsignal(signal.SIGALRM) is previous
    _decision(receipt, "INCONCLUSIVE")


@pytest.mark.parametrize("fault", [None, "redirect", "compressed", "oversize", "truncated"])
def test_http_acquisition_is_pinned_bounded_and_unencoded(synthetic_pins, monkeypatch, tmp_path, fault):
    responses = []

    def fake_open(request, timeout):
        name = INPUTS[len(responses)]
        pin = probe.PINNED_INPUTS[name]
        url = f"https://raw.githubusercontent.com/newmanne/SATFC/{probe.SATFC_PINNED_COMMIT}/{pin['path']}"
        assert request.full_url == url and 0 < timeout <= 300
        assert request.get_header("Accept-encoding") == "identity"
        data = synthetic_pins[name]

        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": str(len(data))}

            def geturl(self):
                return "https://invalid.example/redirect" if fault == "redirect" else url

            def read(self, size=-1):
                assert 0 < size <= pin["file_bytes"] + 1
                return super().read(size)

        response = Response(data + b"x" * 1024 if fault == "oversize" else data)
        if fault == "compressed":
            response.headers["Content-Encoding"] = "gzip"
        elif fault == "truncated":
            response.truncate(len(data) - 1)
        responses.append(response)
        return response

    monkeypatch.setattr(probe, "build_opener", lambda handler: SimpleNamespace(open=fake_open))
    path = tmp_path / "receipt"
    assert probe.main(["--output", str(path)]) == int(bool(fault))
    assert len(responses) == (1 if fault else 3) and all(r.closed for r in responses)
    _decision(json.loads(path.read_bytes()), "INCONCLUSIVE" if fault else "SURVIVES_GEOGRAPHIC_SCREEN")
