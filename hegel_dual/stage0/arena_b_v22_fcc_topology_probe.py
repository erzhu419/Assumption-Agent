"""Turn 12 section 2. Static, outcome-free FCC geographic screening only.

Only the CLI acquires the three pinned inputs. The byte API is offline. Disabling
pin enforcement is reserved for synthetic fixtures. No subset is nominated.
The default detached signature uses an ephemeral key with no prior identity.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import stat
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha1, sha256
from http.client import HTTPException
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from . import arena_b_v21_admission_custodian as _v21

SCHEMA_VERSION = "hegel_dual.b_v22.fcc_static_topology_receipt.v1"
AUTHORIZATION_SCOPE = "TURN12_B2_FCC_REGIONAL_OUTCOME_FREE_STATIC_TOPOLOGY_KILLSCREEN"
REVIEWED_GIT_HEAD = "1ebc0a7d30ad896753b3f86e0df53c73c491f9a4"
DOC_SUCCESSOR_GIT_HEAD = "66d85d88e316fa055882aeea2df63da02f86d1f7"
TURN12_RULING_SHA256 = "dac7265ee3f384d99c85f7671439f3b121121681ec1dd58702e3f28a29743e49"
V22_SPEC_SHA256 = "fb8d57c3263c4ba84cb5909506511d2b32eaf505a018bb2d21c931c13170b6af"
SATFC_REPO_URL = "https://github.com/newmanne/SATFC"
SATFC_PINNED_COMMIT = "13d57ca964a0f255550d654e5c567a5953e4791c"
MAX_WALL_SECONDS = 300.0
_CLOCK_BASIS = "UTC start plus monotonic elapsed time"
MAX_STATIONS_CUTOFF = 200
MAX_TEMPLATE_CLAUSES_CUTOFF = 20_000
REQUIRED_COMPATIBLE_REGIONS = 5
LADDER_STATIONS = 8
LADDER_CLAUSES = 68
MAX_CHANNEL = 36
UHF_CHANNELS = frozenset(range(14, 52)) - {37}
NON_MAINLAND_DMAS = frozenset({
    "Honolulu, HI", "Virgin Islands", "Anchorage, AK", "Fairbanks, AK", "Juneau, AK", "Puerto Rico",
})
_CENTERS = (
    ("SEATTLE", "WA"), ("MIAMI", "FL"), ("DENVER", "CO"), ("BOSTON", "MA"),
    ("PHOENIX", "AZ"), ("MINNEAPOLIS", "MN"), ("ATLANTA", "GA"), ("PORTLAND", "OR"),
    ("DALLAS", "TX"), ("DETROIT", "MI"), ("SALT LAKE CITY", "UT"), ("NEW ORLEANS", "LA"),
)
_IDS = tuple(f"region_{i:02d}" for i in range(1, len(_CENTERS) + 1))
_INPUT_DIR = "simulator/src/dist/simulator_data"
_NOVEMBER = f"{_INPUT_DIR}/interference_data/nov2015"
PINNED_INPUTS = MappingProxyType({
    "domain": MappingProxyType(dict(
        path=f"{_NOVEMBER}/Domain.csv", file_bytes=326806,
        git_blob_sha1="ef8deaeaa397218568004647595028e0e5727be7",
        file_sha256="a27d424585b66fe3941c1dcca41caff41bbe9862ec16202bcb1288470670386c")),
    "interference": MappingProxyType(dict(
        path=f"{_NOVEMBER}/Interference_Paired.csv", file_bytes=36700958,
        git_blob_sha1="3667ba2ef2d2167104d9ec4be79a5001a24ff1e1",
        file_sha256="6ecd6cf78a56720ae65409e931a7bca7ba5bf9942a610dd564fd3f6057499078")),
    "station_info": MappingProxyType(dict(
        path=f"{_INPUT_DIR}/station_info.csv", file_bytes=234166,
        git_blob_sha1="941cb67b12ea5a5b9758e6d3da6676fa1721a018",
        file_sha256="15fac0678d5f7021e2d1c9be98c3307da117f826b438ec3ee9ada84b34578ff1")),
})
_ALLOWED = ("FacID", "Country", "City", "DMA", "Eligible", "Channel")
_SEALED = frozenset({"Call", "Population", "Lat", "Lon"})
_EXCLUSIONS = ("non_mainland", "ineligible_us", "canada", "no_uhf")
_PROHIBITED = (
    "java_invocations", "gradle_invocations", "simulator_runs", "solver_calls", "lean_calls",
    "valuation_files_read", "historical_participation_files_read", "cnfs_emitted",
    "live_llm_calls", "custody_reservations",
)
_STOPS = ("DECISIVE_GEOGRAPHIC_STOP", "DECISIVE_RESOURCE_STOP")
_VALUATIONS = (
    "SimulatorParameters.java:107-129 and SimulatorUtils.java:244-275,370-377. With population "
    "mode off, unpublished SATFC_VALUE_FILE or max-CF/stick valuation parameters can be needed. "
    "Unvalued stations can be removed before geographic selection. SimulatorParameters.java:423-435 "
    "also initializes historical data. Static footprints assume zero valuation drops."
)


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return sha256(raw).hexdigest()


def frozen_policy() -> dict:
    """Construct a fresh snapshot before acquisition. Only its digest binds the private roster."""
    return {
        "schema_version": SCHEMA_VERSION, "authorization_scope": AUTHORIZATION_SCOPE,
        "reviewed_git_head": REVIEWED_GIT_HEAD, "doc_successor_git_head": DOC_SUCCESSOR_GIT_HEAD,
        "turn12_ruling_sha256": TURN12_RULING_SHA256, "v22_spec_sha256": V22_SPEC_SHA256,
        "satfc_repo_url": SATFC_REPO_URL, "satfc_pinned_commit": SATFC_PINNED_COMMIT,
        "reader_sha256": _sha(Path(__file__).read_bytes()),
        "csv_reader_sha256": _sha(Path(_v21.__file__).read_bytes()),
        "pinned_inputs": {name: dict(pin) for name, pin in PINNED_INPUTS.items()},
        "rights": {
            "code_license": "GPL-3.0", "data_redistribution_rights": "UNRESOLVED",
            "code_license_does_not_confer_data_rights": True,
            "permitted_private_use": "TURN12_OUTCOME_FREE_STATIC_TOPOLOGY_SCREEN_ONLY",
        },
        "pre_generation_valuation_dependency": _VALUATIONS,
        "zero_valuation_drops_assumption": True,
        "upstream_flags": dict(city_links=1, ignore_canada=True, constraint_set="nov2015",
                               uhf_only=True, include_vhf_bands=False, min_channel=14,
                               max_channel=MAX_CHANNEL, pop_values=False, state_predicate=False),
        "max_wall_seconds": MAX_WALL_SECONDS,
        "max_stations_cutoff": MAX_STATIONS_CUTOFF,
        "max_template_clauses_cutoff": MAX_TEMPLATE_CLAUSES_CUTOFF,
        "required_compatible_regions": REQUIRED_COMPATIBLE_REGIONS,
        "direct_ladder_max_stations": LADDER_STATIONS, "direct_ladder_max_clauses": LADDER_CLAUSES,
        "roster": [dict(region_id=rid, roster_rank=i, query=query, nominal_state=state)
                   for i, (rid, (query, state)) in enumerate(zip(_IDS, _CENTERS), 1)],
        "non_mainland_dmas": sorted(NON_MAINLAND_DMAS), "uhf_channels": sorted(UHF_CHANNELS),
        "permitted_station_columns": list(_ALLOWED),
    }


def _bindings():
    policy = frozen_policy()
    private = {"roster", "non_mainland_dmas", "uhf_channels", "permitted_station_columns"}
    return {**{k: v for k, v in policy.items() if k not in private},
            "policy_sha256": _sha(canonical_json(policy)),
            "prohibited_actions_confirmed_zero": dict.fromkeys(_PROHIBITED, 0)}


def _digest(raw):
    blob = sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0")
    blob.update(raw)
    return dict(file_bytes=len(raw), file_sha256=_sha(raw), git_blob_sha1=blob.hexdigest())


def _pins_match(digests, pins):
    return digests.keys() == pins.keys() == PINNED_INPUTS.keys() and all(
        pin.get("path") is not None and all(
            pin.get(field) is not None and digests[name].get(field) == pin[field]
            for field in ("file_bytes", "git_blob_sha1", "file_sha256"))
        for name, pin in pins.items())


class _DeadlineExpired(Exception):
    """Escape transport retries that catch socket timeouts and other OS errors."""


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _DeadlineExpired
    return remaining


# Scan CSV boundaries on bytes. Only header and projected fields are sliced,
# unquoted and decoded. Sealed payloads need not even be valid UTF-8.
_FIELD = re.compile(rb'(?:"[^"]*(?:""[^"]*)*"|[^",\r\n]*)(,|\r\n?|\n|\Z)')


def _project_station_rows(raw, stats, deadline):
    pos = 3 if raw.startswith(b"\xef\xbb\xbf") else 0
    projection = None
    while pos < len(raw):
        _remaining(deadline)
        fields = {}
        column = 0
        invalid = False
        while True:
            match = _FIELD.match(raw, pos)
            if not match:
                # A broken quote can obscure all subsequent record boundaries.
                stats["malformed_station_info_rows"] += 1
                return
            if projection is None or column in projection:
                token = raw[pos:match.start(1)]
                if token.startswith(b'"'):
                    token = token[1:-1].replace(b'""', b'"')
                try:
                    fields[column] = token.decode("utf-8")
                except UnicodeError:
                    invalid = True
            column += 1
            pos = match.end()
            if match[1] != b",":
                break
        if projection is None:
            header = list(fields.values())
            if invalid or len(set(header)) != column or not set(_ALLOWED) <= set(header):
                stats["malformed_station_info_rows"] += 1
                return
            projection = tuple(header.index(name) for name in _ALLOWED)
            stats["sealed_columns"] = [
                name if name in _SEALED else f"sealed_column_{i + 1:02d}"
                for i, name in enumerate(header) if i not in projection]
        elif invalid or column != len(header):
            stats["malformed_station_info_rows"] += 1
        else:
            yield tuple(fields[i] for i in projection)
    if projection is None:
        stats["malformed_station_info_rows"] += 1


@dataclass(frozen=True)
class _Station:
    country: str
    city: str
    dma: str
    eligible: bool
    home_band: str


def _home_band(country, channel):
    if channel == 0:
        return "OFF"
    if 2 <= channel <= 6:
        return "LVHF"
    if 7 <= channel <= 13:
        return "HVHF"
    if channel in UHF_CHANNELS or (country == "CA" and channel >= 14):
        return "UHF"
    raise ValueError("unsupported home channel")


_JOIN_ERRORS = ("duplicate_station_info_facids", "station_info_missing_from_domain",
                "malformed_station_info_rows", "unsupported_countries", "unsupported_home_channels",
                "invalid_eligible_flags")
_ELIGIBLE = {"1": True, "0": False, "true": True, "false": False,
             "yes": True, "no": False, "y": True, "n": False}


def _station_info(raw, domains, deadline):
    stats = dict.fromkeys(_JOIN_ERRORS, 0)
    stats["sealed_columns"] = []
    seen = set()
    stations = {}
    for facid, country, city, dma, eligible, channel in _project_station_rows(raw, stats, deadline):
        try:
            station = _v21._positive(facid)
        except ValueError:
            stats["malformed_station_info_rows"] += 1
            continue
        if station in seen:
            stats["duplicate_station_info_facids"] += 1
            continue
        seen.add(station)
        flag = _ELIGIBLE.get(eligible.lower())
        bad_country = country not in ("CA", "US")
        stats["unsupported_countries"] += int(bad_country)
        stats["invalid_eligible_flags"] += int(flag is None)
        if country == "US" and (not city.strip() or not dma.strip()):
            stats["malformed_station_info_rows"] += 1
            continue
        try:
            band = _home_band(country, 0 if channel == "0" else _v21._positive(channel))
        except ValueError:
            stats["unsupported_home_channels"] += 1
            continue
        if not bad_country and flag is not None and station in domains:
            stations[station] = _Station(country, city, dma, flag, band)
    missing = domains.keys() - seen
    # With no mapping we cannot assume Canadian nationality. A domain
    # disjoint from UHF cannot enter either pass, regardless of nationality.
    possible = sum(not domains[s].isdisjoint(UHF_CHANNELS) for s in missing)
    stats.update(unique_facids=len(seen), joined_stations=len(stations),
                 station_info_missing_from_domain=len(seen - domains.keys()),
                 domain_missing_from_station_info=len(missing),
                 domain_missing_with_uhf=possible,
                 domain_missing_could_affect_mainland_eligible_us=bool(possible))
    return stations, stats


_TABLE_COUNTS = (*_v21._FCC_ERRORS, *_v21._FCC_INFORMATIONAL, "station_count", "domain_entry_count",
                 "interference_row_count", "interference_constraint_pairs_count", "unique_undirected_pairs")


def _tables(domain_bytes, interference_bytes, deadline):
    """Use the v2.1 grammar and orientation audit, interning coordinate tuples."""
    stats = dict.fromkeys(_TABLE_COUNTS, 0)
    stats["domain_has_prefix_column"] = False
    domains = {}
    for row in _v21._fcc_rows(domain_bytes, "domain", stats):
        _remaining(deadline)
        try:
            station = _v21._positive(row[0])
            channels = [_v21._positive(token) for token in row[1:]]
        except ValueError:
            stats["malformed_domain_rows"] += 1
            continue
        if station in domains:
            stats["duplicate_station_rows"] += 1
            continue
        domains[station] = frozenset(channels)
        stats["empty_domain_stations"] += int(not channels)
        stats["duplicate_domain_channels"] += len(channels) - len(domains[station])
    coordinates = {s: {c: (s, c) for c in d} for s, d in domains.items()}

    def reference(s, c):
        if s not in coordinates:
            stats["unknown_station_references"] += 1
        elif c not in coordinates[s]:
            stats["out_of_domain_channel_references"] += 1
        else:
            return coordinates[s][c]
        return None

    directions = {}
    for row in _v21._fcc_rows(interference_bytes, "interference", stats):
        _remaining(deadline)
        stats["interference_row_count"] += 1
        try:
            ch1, ch2, anchor, *others = map(_v21._positive, row[1:])
            if ch2 - ch1 not in _v21._DELTAS.get(row[0].upper(), ()):
                raise ValueError
        except ValueError:
            stats["malformed_interference_rows"] += 1
            continue
        left = reference(anchor, ch1)
        stats["zero_neighbor_interference_rows"] += int(not others)
        stats["interference_constraint_pairs_count"] += len(others)
        for other in others:
            right = reference(other, ch2)
            if anchor == other:
                stats["self_interference_count"] += 1
            elif left is not None and right is not None:
                key, bit = ((left, right), 1) if left < right else ((right, left), 2)
                directions[key] = directions.get(key, 0) | bit
    stats.update(station_count=len(domains), domain_entry_count=sum(map(len, domains.values())),
                 unique_undirected_pairs=len(directions),
                 asymmetric_pair_count=sum(bits != 3 for bits in directions.values()))
    return domains, directions, stats


class _Graph:
    """National adjacency weighted by distinct active channel-specific bans."""

    def __init__(self, domains):
        self.domains = domains
        self.neighbors = {s: Counter() for s in domains}
        self.asymmetric = 0

    def add(self, u, v, bits):
        self.neighbors[u][v] += 1
        self.neighbors[v][u] += 1
        self.asymmetric += int(bits != 3)

    def totals(self):
        return dict(stations=len(self.domains), total_domain_entries=sum(map(len, self.domains.values())),
                    station_edges=sum(map(len, self.neighbors.values())) // 2,
                    active_channel_bans=sum(sum(row.values()) for row in self.neighbors.values()) // 2,
                    active_asymmetric_channel_bans=self.asymmetric)

    def expand(self, seeds, within=None):
        return seeds | {v for u in seeds for v in self.neighbors[u] if within is None or v in within}

    def footprint(self, members, seeds, empty, empty_home):
        edges = bans = crossing = 0
        outside = set()
        for u in members:
            for v, weight in self.neighbors[u].items():
                if v not in members:
                    outside.add(v)
                    crossing += weight
                elif u < v:
                    edges += 1
                    bans += weight
        return dict(seed_count=len(seeds), station_count=len(members),
                    internal_station_edges=edges, internal_channel_bans=bans,
                    outside_partner_count=len(outside), crossing_channel_bans=crossing,
                    empty_postcap_domain_count=len(members & empty),
                    empty_postcap_home_uhf_count=len(members & empty_home)), outside


def _national(stations, domains, directions, deadline):
    disjoint = dict.fromkeys(_EXCLUSIONS, 0)
    overlapping = dict.fromkeys(_EXCLUSIONS, 0)
    unsupported = {}
    pre = {}
    post = {}
    for s, info in stations.items():
        domain = domains[s]
        flags = (info.dma in NON_MAINLAND_DMAS, info.country == "US" and not info.eligible,
                 info.country == "CA", domain.isdisjoint(UHF_CHANNELS))
        reasons = [name for name, excluded in zip(_EXCLUSIONS, flags) if excluded]
        if reasons:
            disjoint[reasons[0]] += 1
            for reason in reasons:
                overlapping[reason] += 1
            continue
        # Count unsupported channels in the original band before filtering both graphs.
        unsupported[s] = sum(14 <= c <= 51 and c not in UHF_CHANNELS for c in domain)
        pre[s] = domain & UHF_CHANNELS
        post[s] = frozenset(c for c in pre[s] if c <= MAX_CHANNEL)

    first, second = _Graph(pre), _Graph(post)
    for i, (((u, cu), (v, cv)), bits) in enumerate(directions.items()):
        if i % 8192 == 0:
            _remaining(deadline)
        if u in pre and v in pre and cu in pre[u] and cv in pre[v]:
            first.add(u, v, bits)
            if cu in post[u] and cv in post[v]:
                second.add(u, v, bits)
    return first, second, dict(disjoint=disjoint, overlapping=overlapping), unsupported


def _seed_diagnostics(stations, universe, query, state, seeds):
    dmas = {stations[s].dma for s in seeds}
    # Geography is diagnostic only. Unrecognizable state suffixes cannot
    # certify that an exact string identified the nominal center.
    states = [set(re.findall(r"\b[A-Z]{2}\b", dma.split(",", 1)[-1].upper())) for dma in dmas]
    non_nominal = any(group != {state} for group in states)
    cities = [stations[s].city for s in universe]
    folded = sum(city.casefold() == query.casefold() for city in cities)
    return dict(seed_count=len(seeds), exact_upper_matches=len(seeds), casefold_matches=folded,
                title_case_matches=cities.count(query.title()),
                title_with_state_matches=cities.count(f"{query.title()} {state}"),
                case_mismatch=not seeds and folded > 0,
                partial_case_variant_excluded=0 < len(seeds) < folded,
                absent_seed=not seeds and folded == 0,
                seed_distinct_dma_count=len(dmas), matches_multiple_dmas=len(dmas) > 1,
                contains_non_nominal_state_dma=non_nominal,
                contains_multiple_states_in_seed_dmas=len(set().union(*states)) > 1,
                homonym_ambiguous=len(dmas) > 1 or non_nominal)


def _uncertain(region):
    return bool(region["case_mismatch"] or region["partial_case_variant_excluded"]
                or region["absent_seed"] or region["homonym_ambiguous"]
                or region["stage1"]["empty_postcap_home_uhf_count"]
                or region["unsupported_domain_channel_count"])


def _dimensions(histogram, bans):
    n = sum(histogram.values())
    variables = sum(int(d) * count for d, count in histogram.items())
    clauses = n + sum(math.comb(int(d), 2) * count for d, count in histogram.items()) + bans
    return dict(n=n, V=variables, C=clauses, exceeds_200_stations_and_20000_clauses=(
        n >= MAX_STATIONS_CUTOFF and clauses >= MAX_TEMPLATE_CLAUSES_CUTOFF))


def _pair(a, b, shared, a_in_b, b_in_a):
    reasons = []
    if shared:
        reasons.append("SHARED_STATION")
    if a_in_b or b_in_a:
        reasons.append("ACTIVE_OUTSIDE_BOUNDARY_PARTNER")
    return dict(region_a=a, region_b=b, shared_station_count=shared,
                a_in_b_outside_partners_count=a_in_b, b_in_a_outside_partners_count=b_in_a,
                conflict_reasons=sorted(reasons), conflicts=bool(reasons))


def _analyze(sources, deadline):
    domains, directions, tables = _tables(sources["domain"], sources["interference"], deadline)
    stations, info = _station_info(sources["station_info"], domains, deadline)
    first, second, exclusions, unsupported = _national(stations, domains, directions, deadline)
    del directions
    empty = {s for s, d in second.domains.items() if not d}
    empty_home = {s for s in empty if stations[s].home_band == "UHF"}
    pre_empty_home = sum(stations[s].home_band == "UHF" and d.isdisjoint(UHF_CHANNELS)
                         for s, d in first.domains.items())
    national1 = dict(first.totals(), unsupported_domain_channel_count=sum(unsupported.values()),
                     empty_stage1_home_uhf_stations=pre_empty_home)
    national2 = dict(second.totals(), empty_postcap_home_uhf_stations=len(empty_home),
                     empty_postcap_domain_stations=len(empty))
    regions = []
    members, outside = {}, {}
    for rank, (rid, (query, state)) in enumerate(zip(_IDS, _CENTERS), 1):
        _remaining(deadline)
        seeds = {s for s in first.domains if stations[s].city == query}
        diagnostic = _seed_diagnostics(stations, first.domains, query, state, seeds)
        r1 = first.expand(seeds)
        seeds2 = {s for s in r1 if stations[s].city == query}
        r2 = second.expand(seeds2, within=r1)
        if r2 != second.expand(seeds2):
            raise AssertionError("post-cap expansion escaped the first pass")
        stage1, _ = first.footprint(r1, seeds, empty, empty_home)
        stage2, outside[rid] = second.footprint(r2, seeds2, empty, empty_home)
        members[rid] = r2
        sizes = Counter(len(second.domains[s]) for s in r2)
        histogram = {str(d): sizes[d] for d in sorted(sizes)}
        region = dict(region_id=rid, roster_rank=rank, **diagnostic, stage1=stage1, stage2=stage2,
                      unsupported_domain_channel_count=sum(unsupported[s] for s in r1),
                      stage1_to_stage2_dropped_stations=len(r1) - len(r2),
                      domain_size_histogram=histogram,
                      **_dimensions(histogram, stage2["internal_channel_bans"]))
        region["uncertain"] = _uncertain(region)
        regions.append(region)
    pairs = [_pair(a, b, len(members[a] & members[b]), len(members[a] & outside[b]),
                   len(members[b] & outside[a])) for a, b in combinations(_IDS, 2)]
    return dict(fcc_tables=tables, station_info=info, exclusions=exclusions,
                national_stage1=national1, national_stage2=national2, regions=regions, pairs=pairs)


def _enumerate(regions, pairs):
    """Test every roster mask. Removing uncertain vertices from an edge
    check is equivalent to retaining those vertices and deleting incident edges.
    """
    bit = {rid: 1 << i for i, rid in enumerate(_IDS)}
    edges = [bit[p["region_a"]] | bit[p["region_b"]] for p in pairs if p["conflicts"]]
    valid = sum(bit[r["region_id"]] for r in regions if r["n"])
    uncertain = sum(bit[r["region_id"]] for r in regions if r["uncertain"])
    large = sum(bit[r["region_id"]] for r in regions if r["exceeds_200_stations_and_20000_clauses"])
    above = sum(bit[r["region_id"]] for r in regions if r["n"] > LADDER_STATIONS or r["C"] > LADDER_CLAUSES)

    def independent(mask):
        return all(mask & edge != edge for edge in edges)

    exact_alpha = optimistic_alpha = exact_count = fives = 0
    optimistic_five = optimistic_below = optimistic_ladder = 0
    clean_below = clean_ladder = 0
    maxima = []
    for mask in range(1 << len(regions)):
        size = mask.bit_count()
        five = size == REQUIRED_COMPATIBLE_REGIONS
        fives += int(five)
        certain = mask & ~uncertain
        if not independent(certain):
            continue
        optimistic_alpha = max(optimistic_alpha, size)
        if five:
            optimistic_five += 1
            optimistic_below += int(not (certain & large))
            optimistic_ladder += int(not (certain & above))
        if mask & ~valid or not independent(mask):
            continue
        exact_alpha = max(exact_alpha, size)
        exact_count += 1
        if five:
            chosen = [r for r in regions if mask & bit[r["region_id"]]]
            maxima.append((max(r["n"] for r in chosen), max(r["C"] for r in chosen),
                           (mask & large).bit_count()))
            if mask == certain and not (mask & large):
                clean_below += 1
                clean_ladder += int(not (mask & above))
    below = sum(count == 0 for _, _, count in maxima)
    return dict(
        subsets_enumerated=1 << len(regions), five_subsets_enumerated=fives,
        exact_independence_number=exact_alpha, exact_independent_subset_count=exact_count,
        exact_compatible_5_subset_count=len(maxima),
        compatible_5_subsets_hitting_resource_cutoff=len(maxima) - below,
        compatible_5_subsets_below_resource_cutoff=below,
        all_compatible_5_subsets_hit_resource_cutoff=bool(maxima) and below == 0,
        min_over_5_subsets_of_max_n=min((n for n, _, _ in maxima), default=None),
        min_over_5_subsets_of_max_C=min((c for _, c, _ in maxima), default=None),
        min_over_5_subsets_of_max_joint_exceeding_count=min((k for _, _, k in maxima), default=None),
        certain_5_subsets_below_resource_cutoff=clean_below,
        certain_5_subsets_within_ladder=clean_ladder,
        optimistic_independence_number=optimistic_alpha,
        optimistic_compatible_5_subset_count=optimistic_five,
        optimistic_5_subsets_below_resource_cutoff=optimistic_below,
        optimistic_5_subsets_within_ladder=optimistic_ladder,
        optimistic_all_5_subsets_hit_resource_cutoff=optimistic_five > 0 and optimistic_below == 0)


def _disposition(stats):
    if stats["optimistic_independence_number"] < REQUIRED_COMPATIBLE_REGIONS:
        return "DECISIVE_GEOGRAPHIC_STOP"
    if stats["exact_independence_number"] < REQUIRED_COMPATIBLE_REGIONS:
        return "INCONCLUSIVE"
    if stats["all_compatible_5_subsets_hit_resource_cutoff"]:
        return ("DECISIVE_RESOURCE_STOP" if stats["optimistic_all_5_subsets_hit_resource_cutoff"]
                else "INCONCLUSIVE")
    if stats["certain_5_subsets_within_ladder"]:
        return "SURVIVES_GEOGRAPHIC_SCREEN"
    # A hold needs a known below-cutoff portfolio, and even the optimistic
    # allowance of zero-sized uncertain footprints must leave it above the ladder.
    if stats["certain_5_subsets_below_resource_cutoff"] and not stats["optimistic_5_subsets_within_ladder"]:
        return "SCALE_HOLD"
    return "INCONCLUSIVE"


def _integrity_errors(analysis):
    tables, info = analysis["fcc_tables"], analysis["station_info"]
    return (not tables["domain_entry_count"] or any(tables[k] for k in _v21._FCC_ERRORS)
            or any(info[k] for k in _JOIN_ERRORS) or info["domain_missing_could_affect_mainland_eligible_us"]
            or bool(analysis["national_stage1"]["empty_stage1_home_uhf_stations"]))


def _summary(analysis):
    if analysis is None:
        return dict(input_integrity_errors=False, enumeration=None, uncertain_regions=[],
                    disposition="INCONCLUSIVE")
    errors = _integrity_errors(analysis)
    stats = _enumerate(analysis["regions"], analysis["pairs"])
    uncertain = [r["region_id"] for r in analysis["regions"] if r["uncertain"]]
    return dict(input_integrity_errors=errors, enumeration=stats, uncertain_regions=uncertain,
                disposition="INCONCLUSIVE" if errors else _disposition(stats))


def _receipt(bindings, digests, enforced, timing, failure, analysis, summary):
    decisive = summary["disposition"] in _STOPS
    if summary["input_integrity_errors"]:
        failure = "INPUT_INTEGRITY"
    body = dict(**bindings, **timing, enforce_pinned_digests=enforced, source_digests=digests,
                timed_out=failure == "TIMEOUT", complete=failure is None, failure_reason=failure,
                **(analysis or {}), **summary, cudf_fallback_authorized=bool(decisive and enforced),
                negative_result_credit=int(decisive and enforced))
    return dict(body, body_sha256=_sha(canonical_json(body)))


@contextmanager
def _wall_alarm(deadline):
    """Bound even a blocked DNS lookup or a response trickling one byte at a time."""
    def expire(signum, frame):
        raise _DeadlineExpired

    if not hasattr(signal, "setitimer") or signal.getitimer(signal.ITIMER_REAL)[0]:
        raise OSError("wall timer unavailable")
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, _remaining(deadline))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def fetch_pinned_sources(deadline) -> dict[str, bytes]:
    """CLI acquisition only. Allow exactly three bounded HTTPS GETs and no redirects."""
    opener = build_opener(_v21._NoRedirect())
    sources = {}
    for name, pin in PINNED_INPUTS.items():
        url = f"https://raw.githubusercontent.com/newmanne/SATFC/{SATFC_PINNED_COMMIT}/{pin['path']}"
        request = Request(url, headers={"Accept-Encoding": "identity"})
        try:
            with opener.open(request, timeout=_remaining(deadline)) as response:
                if (response.status != 200 or response.geturl() != url
                        or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                        or response.headers.get("Content-Range") is not None):
                    raise OSError("unexpected response")
                _remaining(deadline)
                sources[name] = response.read(pin["file_bytes"] + 1)
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != len(sources[name]):
                    raise OSError("incomplete response")
        except HTTPError as error:
            error.close()
            raise
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError from None
            raise
    return sources


def _run(sources, enforced, seconds):
    if type(enforced) is not bool or (sources is None and not enforced):
        raise ValueError("only synthetic inputs may disable pin enforcement")
    if type(seconds) not in (int, float) or not 0 <= seconds <= MAX_WALL_SECONDS:
        raise ValueError("the time budget must be between 0 and 300 seconds")
    bindings = _bindings()
    started = datetime.now(timezone.utc)
    tick = time.monotonic_ns()
    deadline = tick / 1_000_000_000 + seconds
    digests = {}
    failure = analysis = None
    try:
        _remaining(deadline)
        with _wall_alarm(deadline) if sources is None else nullcontext():
            if sources is None:
                sources = fetch_pinned_sources(deadline)
            _remaining(deadline)
            pins = bindings["pinned_inputs"]
            if (not isinstance(sources, dict) or sources.keys() != pins.keys()
                    or any(type(raw) is not bytes for raw in sources.values())):
                failure = "FETCH_ERROR"
            else:
                for name, raw in sources.items():
                    _remaining(deadline)
                    digests[name] = _digest(raw)
                if enforced and not _pins_match(digests, pins):
                    failure = "PIN_MISMATCH"
                else:
                    _remaining(deadline)
                    try:
                        analysis = _analyze(sources, deadline)
                    except (ValueError, AssertionError):
                        # A failed reconstruction cannot certify either stop.
                        failure = "ANALYSIS_ERROR"
            summary = _summary(analysis)
            _remaining(deadline)
    except (_DeadlineExpired, TimeoutError):
        failure = "TIMEOUT"
    except (HTTPException, OSError, ValueError):
        failure = "FETCH_ERROR"
    elapsed_us = (time.monotonic_ns() - tick) // 1000
    elapsed = elapsed_us / 1_000_000
    finished = started + timedelta(microseconds=elapsed_us)
    if elapsed >= seconds:
        failure = "TIMEOUT"
    if failure:
        analysis, summary = None, _summary(None)
    timing = dict(clock_basis=_CLOCK_BASIS, started_at_utc=started.isoformat(timespec="microseconds"),
                  finished_at_utc=finished.isoformat(timespec="microseconds"),
                  elapsed_seconds=elapsed, timeout_seconds=float(seconds))
    result = _receipt(bindings, digests, enforced, timing, failure, analysis, summary)
    verify_export_sanitization(result)
    return result


def evaluate_fcc_static_topology(domain_bytes: bytes, interference_bytes: bytes, station_info_bytes: bytes,
                                 *, enforce_pinned_digests=True, max_wall_seconds=MAX_WALL_SECONDS) -> dict:
    """Evaluate only the supplied bytes. No file or network acquisition of data."""
    return _run(dict(domain=domain_bytes, interference=interference_bytes, station_info=station_info_bytes),
                enforce_pinned_digests, max_wall_seconds)


class TopologySanitizationError(ValueError):
    """The aggregate receipt cannot be released."""


def _require(ok):
    if not ok:
        raise TopologySanitizationError("unsafe topology receipt")


def _counts(record, keys, extra=()):
    _require(type(record) is dict and set(record) == set(keys).union(extra))
    _require(all(type(record[k]) is int and record[k] >= 0 for k in keys))


def _check_sources(digests, enforced, failure):
    _require(type(enforced) is bool and type(digests) is dict and digests.keys() <= PINNED_INPUTS.keys())
    for item in digests.values():
        _counts(item, ("file_bytes",), ("file_sha256", "git_blob_sha1"))
        _require(re.fullmatch("[0-9a-f]{64}", item["file_sha256"])
                 and re.fullmatch("[0-9a-f]{40}", item["git_blob_sha1"]))
    if failure in ("TIMEOUT", "FETCH_ERROR"):
        return
    _require(digests.keys() == PINNED_INPUTS.keys())
    _require((failure == "PIN_MISMATCH") == (enforced and not _pins_match(digests, PINNED_INPUTS)))


def _check_tables(tables, info):
    _counts(tables, _TABLE_COUNTS, ("domain_format", "domain_has_prefix_column", "interference_format"))
    _require(type(tables["domain_has_prefix_column"]) is bool)
    for key in ("domain_format", "interference_format"):
        _require(tables[key] in ("headered", "headerless"))
    rows = tables["interference_row_count"]
    pairs = tables["interference_constraint_pairs_count"]
    _require(tables["zero_neighbor_interference_rows"] <= rows
             and tables["out_of_domain_channel_references"] + tables["unknown_station_references"]
             <= rows + pairs and tables["empty_domain_stations"] <= tables["station_count"])
    unique, asymmetric = tables["unique_undirected_pairs"], tables["asymmetric_pair_count"]
    _require(asymmetric <= unique and 2 * unique - asymmetric + tables["self_interference_count"] <= pairs)

    _counts(info, (*_JOIN_ERRORS, "unique_facids", "joined_stations", "domain_missing_from_station_info",
                   "domain_missing_with_uhf"), ("sealed_columns", "domain_missing_could_affect_mainland_eligible_us"))
    labels = info["sealed_columns"]
    _require(type(labels) is list and len(labels) == len(set(labels)))
    for i, label in enumerate(labels, 1):
        # At most the six projected columns can precede this sealed field
        # in addition to the i - 1 preceding sealed fields.
        _require(label in _SEALED or label in {
            f"sealed_column_{j:02d}" for j in range(i, i + len(_ALLOWED) + 1)})
    missing = info["domain_missing_from_station_info"]
    _require(info["domain_missing_with_uhf"] <= missing <= tables["station_count"]
             and info["domain_missing_could_affect_mainland_eligible_us"] is bool(info["domain_missing_with_uhf"]))
    matched = info["unique_facids"] - info["station_info_missing_from_domain"]
    _require(info["joined_stations"] <= matched == tables["station_count"] - missing)
    if not any(info[k] for k in _JOIN_ERRORS):
        _require(info["joined_stations"] == matched)


_NATIONAL_COUNTS = ("stations", "total_domain_entries", "station_edges", "active_channel_bans",
                    "active_asymmetric_channel_bans")
_FOOTPRINT_COUNTS = ("seed_count", "station_count", "internal_station_edges", "internal_channel_bans",
                     "outside_partner_count", "crossing_channel_bans", "empty_postcap_domain_count",
                     "empty_postcap_home_uhf_count")


def _check_national(first, second, exclusions, info, tables):
    _counts(first, (*_NATIONAL_COUNTS, "unsupported_domain_channel_count", "empty_stage1_home_uhf_stations"))
    _counts(second, (*_NATIONAL_COUNTS, "empty_postcap_home_uhf_stations", "empty_postcap_domain_stations"))
    _require(type(exclusions) is dict and set(exclusions) == {"disjoint", "overlapping"})
    for record in exclusions.values():
        _counts(record, _EXCLUSIONS)
    removed = sum(exclusions["disjoint"].values())
    _require(all(exclusions["disjoint"][k] <= exclusions["overlapping"][k] <= removed for k in _EXCLUSIONS))
    n = first["stations"]
    _require(n == second["stations"] == info["joined_stations"] - removed)
    _require(all(second[k] <= first[k] for k in _NATIONAL_COUNTS))
    _require(first["unsupported_domain_channel_count"] <= n
             and first["empty_stage1_home_uhf_stations"] <= n
             and n <= first["total_domain_entries"] <= len(UHF_CHANNELS) * n
             and first["total_domain_entries"] + first["unsupported_domain_channel_count"]
             <= tables["domain_entry_count"]
             and first["active_channel_bans"] <= tables["unique_undirected_pairs"]
             and first["active_asymmetric_channel_bans"] <= tables["asymmetric_pair_count"])
    empty = second["empty_postcap_domain_stations"]
    _require(second["empty_postcap_home_uhf_stations"] <= empty <= n
             and n - empty <= second["total_domain_entries"] <= (n - empty) * 23)
    for stage in (first, second):
        _require(stage["station_edges"] <= min(math.comb(n, 2), stage["active_channel_bans"])
                 and stage["active_asymmetric_channel_bans"] <= stage["active_channel_bans"]
                 and bool(stage["station_edges"]) == bool(stage["active_channel_bans"]))


def _check_footprint(stage, national, post, seeds):
    _counts(stage, _FOOTPRINT_COUNTS)
    size = stage["station_count"]
    _require(stage["seed_count"] == seeds <= size <= national["stations"] and bool(seeds) == bool(size))
    _require(size - seeds <= stage["internal_station_edges"] <= min(math.comb(size, 2), stage["internal_channel_bans"])
             and bool(stage["internal_station_edges"]) == bool(stage["internal_channel_bans"])
             and stage["internal_station_edges"] + stage["outside_partner_count"] <= national["station_edges"]
             and stage["internal_channel_bans"] + stage["crossing_channel_bans"] <= national["active_channel_bans"]
             and stage["outside_partner_count"] <= min(national["stations"] - size, stage["crossing_channel_bans"])
             and bool(stage["outside_partner_count"]) == bool(stage["crossing_channel_bans"])
             and (size > seeds or not stage["outside_partner_count"]))
    _require(stage["empty_postcap_home_uhf_count"] <= stage["empty_postcap_domain_count"] <= size
             and stage["empty_postcap_domain_count"] <= post["empty_postcap_domain_stations"]
             and stage["empty_postcap_home_uhf_count"] <= post["empty_postcap_home_uhf_stations"])


def _check_region(region, rank, first, second):
    flags = ("case_mismatch", "partial_case_variant_excluded", "absent_seed",
             "matches_multiple_dmas", "homonym_ambiguous",
             "contains_non_nominal_state_dma", "contains_multiple_states_in_seed_dmas",
             "uncertain", "exceeds_200_stations_and_20000_clauses")
    _counts(region, ("roster_rank", "seed_count", "exact_upper_matches", "casefold_matches",
                     "title_case_matches", "title_with_state_matches", "seed_distinct_dma_count",
                     "unsupported_domain_channel_count", "stage1_to_stage2_dropped_stations", "n", "V", "C"),
            (*flags, "region_id", "stage1", "stage2", "domain_size_histogram"))
    _require(all(type(region[k]) is bool for k in flags))
    _require(region["roster_rank"] == rank and region["region_id"] == _IDS[rank - 1])
    s1, s2 = region["stage1"], region["stage2"]
    seeds, folded = region["seed_count"], region["casefold_matches"]
    _check_footprint(s1, first, second, seeds)
    _check_footprint(s2, second, second, seeds)
    dmas = region["seed_distinct_dma_count"]
    _require(region["exact_upper_matches"] == seeds and seeds + region["title_case_matches"] <= folded
             and folded + region["title_with_state_matches"] <= first["stations"]
             and region["case_mismatch"] == (not seeds and folded > 0)
             and region["partial_case_variant_excluded"] == (0 < seeds < folded)
             and region["absent_seed"] == (not seeds and not folded)
             and bool(dmas) == bool(seeds) and dmas <= seeds
             and region["matches_multiple_dmas"] == (dmas > 1)
             and region["homonym_ambiguous"] == (dmas > 1 or region["contains_non_nominal_state_dma"])
             and (seeds or not region["homonym_ambiguous"])
             and (not region["contains_multiple_states_in_seed_dmas"] or region["homonym_ambiguous"]))
    _require(region["n"] == s2["station_count"]
             and region["stage1_to_stage2_dropped_stations"] == s1["station_count"] - region["n"]
             and region["unsupported_domain_channel_count"]
             <= min(s1["station_count"], first["unsupported_domain_channel_count"])
             and region["uncertain"] == _uncertain(region))
    for key in ("internal_station_edges", "internal_channel_bans",
                "empty_postcap_domain_count", "empty_postcap_home_uhf_count"):
        _require(s2[key] <= s1[key])
    histogram = region["domain_size_histogram"]
    _require(type(histogram) is dict and set(histogram) <= {str(i) for i in range(24)})
    _require(all(type(count) is int and count > 0 for count in histogram.values()))
    _require(histogram.get("0", 0) == s2["empty_postcap_domain_count"] <= seeds)
    _require(region["V"] <= second["total_domain_entries"])
    for field, value in _dimensions(histogram, s2["internal_channel_bans"]).items():
        _require(region[field] == value)


def _check_analysis(analysis):
    tables, info = analysis["fcc_tables"], analysis["station_info"]
    first, second = analysis["national_stage1"], analysis["national_stage2"]
    _check_tables(tables, info)
    _check_national(first, second, analysis["exclusions"], info, tables)
    regions, pairs = analysis["regions"], analysis["pairs"]
    _require(type(regions) is list and len(regions) == 12 and type(pairs) is list and len(pairs) == 66)
    for rank, region in enumerate(regions, 1):
        _check_region(region, rank, first, second)
    _require(sum(r["seed_count"] for r in regions) <= first["stations"])
    for pair, (a, b) in zip(pairs, combinations(regions, 2)):
        _counts(pair, ("shared_station_count", "a_in_b_outside_partners_count",
                       "b_in_a_outside_partners_count"), ("region_a", "region_b", "conflict_reasons", "conflicts"))
        shared = pair["shared_station_count"]
        ab, ba = pair["a_in_b_outside_partners_count"], pair["b_in_a_outside_partners_count"]
        _require(shared + ab <= a["n"] and shared + ba <= b["n"]
                 and a["n"] + b["n"] - shared <= second["stations"]
                 and shared <= a["n"] - a["seed_count"] + b["n"] - b["seed_count"]
                 and (shared or bool(ab) == bool(ba))
                 and ab <= b["stage2"]["outside_partner_count"] and ba <= a["stage2"]["outside_partner_count"])
        _require(type(pair["conflicts"]) is bool and pair == _pair(a["region_id"], b["region_id"], shared, ab, ba))


_ANALYSIS_KEYS = ("fcc_tables", "station_info", "exclusions", "national_stage1", "national_stage2",
                  "regions", "pairs")


def verify_export_sanitization(receipt) -> None:
    """Check the closed aggregate grammar, regenerate decisions and authenticate the body digest."""
    try:
        _require(type(receipt) is dict)
        timing = {k: receipt[k] for k in ("clock_basis", "started_at_utc", "finished_at_utc",
                                          "elapsed_seconds", "timeout_seconds")}
        _require(timing["clock_basis"] == _CLOCK_BASIS)
        started = datetime.fromisoformat(timing["started_at_utc"])
        finished = datetime.fromisoformat(timing["finished_at_utc"])
        for stamp, key in ((started, "started_at_utc"), (finished, "finished_at_utc")):
            _require(stamp.tzinfo == timezone.utc and stamp.isoformat(timespec="microseconds") == timing[key])
        budget, elapsed = timing["timeout_seconds"], timing["elapsed_seconds"]
        _require(type(budget) is float and 0 <= budget <= MAX_WALL_SECONDS
                 and type(elapsed) is float and (finished - started).total_seconds() == elapsed >= 0)
        failure = receipt["failure_reason"]
        _require(failure in (None, "INPUT_INTEGRITY", "ANALYSIS_ERROR", "TIMEOUT", "FETCH_ERROR", "PIN_MISMATCH"))
        _require(elapsed < budget or failure == "TIMEOUT")
        digests, enforced = receipt["source_digests"], receipt["enforce_pinned_digests"]
        _check_sources(digests, enforced, failure)
        _require(receipt["cudf_fallback_authorized"] is (receipt["disposition"] in _STOPS and enforced))
        analysis = None
        if failure in (None, "INPUT_INTEGRITY"):
            analysis = {k: receipt[k] for k in _ANALYSIS_KEYS}
            _check_analysis(analysis)
            _require(_integrity_errors(analysis) == (failure == "INPUT_INTEGRITY"))
        expected = _receipt(_bindings(), digests, enforced, timing, failure, analysis, _summary(analysis))
        _require(canonical_json(receipt) == canonical_json(expected))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, RecursionError):
        raise TopologySanitizationError("unsafe topology receipt") from None


def _read_signing_key(path):
    """Only read a 32-byte operator key with a single link outside data custody."""
    path = Path(path).absolute()
    custody = {"workflow", "stage0_k0", "stage0_k0_v2", "stage0_k0_v21", "stage0_k0_v22", "raw_cache"}
    if custody.intersection(path.parts) or path.name.lower().endswith((".csv", ".zip", ".json", ".jsonl")):
        raise ValueError("signing keys must be outside data custody")
    if path.resolve(strict=True) != path:
        raise ValueError("signing key links prohibited")

    def check_file(info):
        if not stat.S_ISREG(info.st_mode) or info.st_size != 32 or info.st_nlink != 1:
            raise ValueError("expected a single regular 32-byte signing key file")

    info = path.lstat()
    check_file(info)
    with open(path, "rb", buffering=0,
              opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        opened = os.fstat(stream.fileno())
        check_file(opened)
        if not os.path.samestat(info, opened):
            raise ValueError("signing key changed before opening")
        key = stream.read(33)
        if len(key) != 32:
            raise ValueError("signing key size changed")
        return key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Turn-12 static FCC topology screen")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--signature-output", type=Path)
    parser.add_argument("--signing-key", type=Path, help="operator's raw 32-byte Ed25519 private key")
    parser.add_argument("--timeout-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args(argv)
    if not 0 <= args.timeout_seconds <= MAX_WALL_SECONDS:
        parser.error("timeout must be between 0 and 300 seconds")
    paths = [args.output] + ([args.signature_output] if args.signature_output else [])
    if (any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in paths)
            or len({p.resolve() for p in paths}) != len(paths)):
        parser.error("each output requires a distinct new file in an existing directory")

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = (Ed25519PrivateKey.from_private_bytes(_read_signing_key(args.signing_key))
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    receipt = _run(None, True, args.timeout_seconds)
    payload = canonical_json(receipt)
    signature = canonical_json(dict(algorithm="Ed25519", public_key_hex=public.hex(),
                                    signature_hex=key.sign(payload).hex(), receipt_sha256=_sha(payload),
                                    one_shot_key=args.signing_key is None))
    with args.output.open("xb") as output:
        output.write(payload)
    if args.signature_output:
        with args.signature_output.open("xb") as detached:
            detached.write(signature)
    else:
        print(signature.decode("ascii"))
    return int(receipt["disposition"] == "INCONCLUSIVE")


if __name__ == "__main__":
    raise SystemExit(main())
