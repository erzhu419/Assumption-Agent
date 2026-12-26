"""Read a pre-assigned certification cohort without consulting any trial outcomes.

The OpenDRIVE builder supplies ranked corridors. Synthetic designs supply
primary_slots and reserves with explicit mechanism instances. Only assigned
primary families are projected into matrix corridors and scenarios.
"""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path
import re
from sys import float_info

from . import dev_criticality_v1, dev_manifest_v2
from .dev_criticality_v1 import MECHANISMS, STRATA
from .firewall import _bounds, _distance, _segments, assert_no_forbidden_eval_path, normalize_town
from .ipc_protocol import decode_msg, make_packet_digest


SCHEMA = "cert-cohort-unopened/1"
ALLOWED_QC_CODES = frozenset({"spawn_blocked", "floor_drop", "geometry_invalid",
                              "visibility_invalid", "map_load_invalid"})
_EXCLUSIONS = ("excluded_dev_v2_sha256", "excluded_dev_crit_v1_sha256")
_STRATA = tuple(STRATA)
_SPEEDS = ("ego_speed_mps", "rear_speed_mps", "ped_speed_mps", "cross_speed_mps", "lead_speed_mps")
_TIMES = ("obs_delay_s", "prehistory_s")
_MIN_CORRIDOR_SEPARATION_M = 10.
_CORRIDOR_FIELDS = ("route", "upstream_extension", "rotations", "lane_widths", "road_ids",
                    "sign", "adjacent_m", "emergence_m", "firewall")


def _name(value):
    return type(value) is str and value.strip() == value and bool(value) and value.isprintable()


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _on_tick_grid(seconds):
    ticks = seconds * 20.
    return isfinite(ticks) and abs(ticks - round(ticks)) <= 1e-8


def validate_cert_profile(profile, stratum):
    """Bind speeds and observation timing to the assigned stratum."""
    if stratum not in _STRATA or not isinstance(profile, dict):
        raise ValueError("invalid certification criticality_profile or stratum")
    for key in profile.keys() - STRATA[stratum].keys() - {"actuation_delay_s"}:
        if key.endswith(("_speed_mps", "_delay_s")):
            raise ValueError("unregistered criticality_profile field " + key)
    for key in _SPEEDS + _TIMES:
        value = profile.get(key)
        if type(value) not in (int, float) or value != STRATA[stratum][key]:
            raise ValueError("missing or invalid criticality_profile field " + key)
    if "actuation_delay_s" in profile:
        value = profile["actuation_delay_s"]
        if type(value) not in (int, float) or not 0 <= value <= float_info.max or not _on_tick_grid(value):
            raise ValueError("invalid criticality_profile field actuation_delay_s")
    return dict(profile)


def _check_firewall(slot):
    """Accept a digest receipt or the builder's town-specific OfficialFirewall receipt."""
    receipt = slot.get("firewall")
    if not isinstance(receipt, dict):
        raise ValueError("missing certification firewall receipt")
    clearance = receipt.get("min_clearance_m")
    if (type(clearance) not in (float, int) or not 150. <= clearance <= float_info.max
            or receipt.get("passed", True) is not True):
        raise ValueError("invalid certification firewall clearance")
    if "official_routes_sha256" in receipt:
        if not _digest(receipt["official_routes_sha256"]):
            raise ValueError("invalid firewall official_routes_sha256")
    elif (receipt.get("passed") is not True or receipt.get("town") != slot["town"]
          or receipt.get("normalized_town") != normalize_town(slot["town"])
          or type(receipt.get("official_routes_checked")) is not int
          or receipt["official_routes_checked"] <= 0):
        raise ValueError("invalid certification firewall receipt")


def _physical_route(slot):
    """Validate the entire approach, including the join to the main route."""
    extension, main = slot.get("upstream_extension", {}), slot.get("route")
    if not isinstance(extension, dict) or not isinstance(main, (list, tuple)) or not main:
        raise ValueError("missing physical corridor geometry")
    upstream = extension.get("route", ())
    if not isinstance(upstream, (list, tuple)):
        raise ValueError("invalid physical corridor geometry")
    route = tuple(upstream) + tuple(main)
    for point in route:
        if (not isinstance(point, (list, tuple)) or len(point) not in (2, 3)
                or any(type(c) not in (int, float) or not -float_info.max <= c <= float_info.max
                       for c in point)):
            raise ValueError("invalid physical corridor geometry")
    return route, len(upstream)


def _ego_launch_xy(route, extension_points, profile):
    """Mirror _episode and _ego_station, measuring the offset in 3-D from sample 9."""
    remaining = 5. * extension_points - profile["ego_speed_mps"] * profile["prehistory_s"]
    if remaining < 0:
        raise ValueError("insufficient upstream geometry for ego launch")
    index = min(9, len(route) - 1)
    while remaining > 0:
        if index + 1 == len(route):
            raise ValueError("ego launch outside sampled route")
        a, b = route[index], route[index + 1]
        length = dist(a, b)
        if not isfinite(length):
            raise ValueError("invalid ego launch geometry")
        if remaining < length:
            return tuple(u + (v - u) * remaining / length for u, v in zip(a[:2], b[:2]))
        remaining -= length
        index += 1
    return tuple(route[index][:2])


def _excluded_corridors(cohort, discover_manifest, dev_criticality_manifest):
    """Resolve each supplied design against its canonical pin, including the v2 witness."""
    if discover_manifest is not None:
        design = (dev_manifest_v2._verify(discover_manifest) if isinstance(discover_manifest, dict)
                  else dev_manifest_v2.load_manifest_v2(discover_manifest))
        if design["sha256"] != cohort["excluded_dev_v2_sha256"]:
            raise ValueError("excluded DEV-v2 manifest digest mismatch")
        yield from design["corridors"]
    if dev_criticality_manifest is not None:
        design = (dev_criticality_v1._verify(dev_criticality_manifest)
                  if isinstance(dev_criticality_manifest, dict)
                  else dev_criticality_v1.load_manifest_criticality_v1(dev_criticality_manifest))
        if (design["sha256"] != cohort["excluded_dev_crit_v1_sha256"]
                or design["excluded_manifest_sha256"] != cohort["excluded_dev_v2_sha256"]):
            raise ValueError("excluded DEV-Criticality manifest digest mismatch")
        yield from design["corridors"]
        if discover_manifest is None:
            yield from design["exclusion_geometry"]["corridors"]


def _check_physical_corridor(slot, signatures, launches, routes_by_town):
    """Road labels, elevation and upstream padding cannot establish independence."""
    town = normalize_town(slot["town"])
    route, n = _physical_route(slot)
    points = tuple((p[0], p[1]) for p in route)
    signature = town, tuple((round(x, 3), round(y, 3)) for x, y in points[n:])
    if signature in signatures:
        raise ValueError("duplicate physical corridor geometry")
    # Unassigned reserves receive their stratum at QC. Every possible launch
    # is covered by the continuous clearance check even before assignment.
    if slot.get("instances"):
        profile = slot["instances"][0]["criticality_profile"]
        launch = town, _ego_launch_xy(route, n, profile)
        if launch in launches:
            raise ValueError("duplicate ego launch position")
        launches.add(launch)

    # Use the firewall's continuous segment distances on unrounded XY points.
    # Skip route pairs whose bounding boxes already guarantee clearance.
    bounds = _bounds(points)
    left, right, bottom, top = bounds
    clearance = _MIN_CORRIDOR_SEPARATION_M
    for (x0, x1, y0, y1), other in routes_by_town[town]:
        if max(x0 - right, left - x1, y0 - top, bottom - y1) >= clearance:
            continue
        for a, b in _segments(points):
            for c, d in _segments(other):
                distance = _distance(a, b, c, d)
                if not isfinite(distance) or distance < clearance:
                    raise ValueError(f"physical corridor separation below {clearance} m in {town} "
                                     "on launch approach or main route")
    signatures.add(signature)
    routes_by_town[town].append((bounds, points))


def _corridor_slots(rows):
    """Use selection rank for primary order and retain the sealed reserve order."""
    if not isinstance(rows, list):
        raise ValueError("expected certification corridors")
    primary, reserves = [], []
    for row in rows:
        if not isinstance(row, dict) or "instances" in row:
            raise ValueError("expected a certification corridor without instances")
        if row.get("partition") == "certification_primary_sealed":
            if type(row.get("selection_rank")) is not int:
                raise ValueError("missing or invalid selection_rank")
            primary.append(row)
        elif row.get("partition") == "certification_reserve_sealed":
            reserves.append(row)
        else:
            raise ValueError("invalid certification corridor partition")
        row["partition"] = "certification"
    primary.sort(key=lambda row: row["selection_rank"])
    if [row["selection_rank"] for row in primary] != list(range(1, 121)):
        raise ValueError("expected primary selection_rank 1..120")
    return primary, reserves


def _bind_instances(slot, primary_index, *, from_corridor):
    """Expand an assigned corridor or validate the synthetic instance list."""
    fields = ("family_uid", "corridor_uid", "town", "criticality_stratum")
    if from_corridor:
        if "criticality_stratum" not in slot or "criticality_profile" not in slot:
            raise ValueError("expected explicit criticality_stratum and criticality_profile")
        if primary_index is None and slot["criticality_stratum"] is None:
            if slot["criticality_profile"] is not None or "instances" in slot:
                raise ValueError("unassigned reserve cannot specify a criticality_profile or instances")
            return
        slot["instances"] = [dict(mechanism=m, criticality_profile=slot["criticality_profile"])
                             for m in MECHANISMS]
    elif "criticality_profile" in slot:
        validate_cert_profile(slot["criticality_profile"], slot.get("criticality_stratum"))
    instances = slot.get("instances")
    if (not isinstance(instances, list) or len(instances) != len(MECHANISMS)
            or any(not isinstance(r, dict) or r.get("mechanism") not in MECHANISMS for r in instances)
            or {r["mechanism"] for r in instances} != set(MECHANISMS)):
        raise ValueError("expected four distinct mechanism instances per family")
    # In-memory synthetic designs can share template dictionaries between
    # slots. Bind derived identifiers independently for each assignment.
    slot["instances"] = [dict(row) for row in instances]
    for i, row in enumerate(slot["instances"]):
        # _partition_roots overlays scenario fields onto the checked corridor.
        if any(k in row and (k not in slot or row[k] != slot[k]) for k in _CORRIDOR_FIELDS):
            raise ValueError("mechanism instance overrides certification corridor geometry or firewall")
        profile = validate_cert_profile(row.get("criticality_profile"), slot.get("criticality_stratum"))
        row["criticality_profile"] = profile
        if (any(row.get(k, slot[k]) != slot[k] for k in fields)
                or any(row.get(flag, False) is not False for flag in ("pre_inspected_smoke", "reopened_confirmation"))
                or row.get("partition", "certification") != "certification"
                or row.get("prehistory_s", profile["prehistory_s"]) != profile["prehistory_s"]):
            raise ValueError("mechanism instance disagrees with its assigned certification slot")
        if "root_id" in row and (type(row["root_id"]) is not int or
                primary_index is not None and row["root_id"] != primary_index * len(MECHANISMS) + i):
            raise ValueError("root_id disagrees with certification slot order")
        if primary_index is not None:
            row["root_id"] = primary_index * len(MECHANISMS) + i
        variant = row.setdefault("variant_uid", "variant-" + make_packet_digest(
            [SCHEMA, slot["family_uid"], slot["corridor_uid"], row["mechanism"], profile]))
        row.setdefault("twin_uid", "twin-" + make_packet_digest([variant, "timing"]))


def _assignment_digest(cohort):
    """Detect edits to the assigned slots or reserve order between loading and QC."""
    return make_packet_digest({k: v for k, v in cohort.items()
                               if k not in ("scenarios", "corridors", "assignment_digest")})


def _project(cohort):
    """Preserve assignment order and keep reserve geometry out of runnable roots."""
    corridors, scenarios = [], []
    for slot in cohort["primary_slots"]:
        corridor = {k: v for k, v in slot.items() if k != "instances"}
        corridor["partition"] = "certification"
        corridors.append(corridor)
        identity = {k: corridor[k] for k in ("family_uid", "corridor_uid", "town",
                                             "criticality_stratum", "partition")}
        for instance in slot["instances"]:
            profile = instance["criticality_profile"]
            scenario = dict(instance, **identity)
            scenario.update(root_id=len(scenarios), prehistory_s=profile["prehistory_s"])
            scenarios.append(scenario)
    cohort.update(corridors=corridors, scenarios=scenarios)
    if "qc_failures" in cohort:
        # The source's runtime pins no longer identify this assignment. Bind
        # the entire serialized replacement, including the runnable projection.
        for key in ("sha256", "canonical_sha256", "file_sha256", "assignment_digest"):
            cohort.pop(key, None)
        cohort["sha256"] = make_packet_digest(cohort)
    else:
        cohort["assignment_digest"] = _assignment_digest(cohort)
    return cohort


def _qc_reserve_orders(cohort, max_order):
    """Replacements and retired reserves leave gaps in the original sealed order."""
    failures, replacements = cohort.get("qc_failures"), cohort.get("qc_replacements")
    if (not _digest(cohort.get("source_sha256")) or not isinstance(failures, dict) or not failures
            or any(not _name(uid) or not isinstance(code, str) or code not in ALLOWED_QC_CODES
                   for uid, code in failures.items())
            or not isinstance(replacements, list)):
        raise ValueError("invalid certification QC provenance")
    consumed, replaced = set(), set()
    primary = cohort["primary_slots"]
    for row in replacements:
        if (not isinstance(row, dict) or type(row.get("reserve_order")) is not int
                or not 1 <= row["reserve_order"] <= max_order
                or row["reserve_order"] in consumed or not _name(row.get("family_uid"))
                or row["family_uid"] in replaced or row["family_uid"] not in failures
                or row.get("reason") != failures[row["family_uid"]]
                or type(row.get("slot_index")) is not int or not 0 <= row["slot_index"] < len(primary)):
            raise ValueError("invalid certification QC replacement")
        slot = primary[row["slot_index"]]
        if (not isinstance(slot, dict) or not _name(row.get("replacement_uid"))
                or row["replacement_uid"] != slot.get("family_uid")
                or row.get("criticality_stratum") != slot.get("criticality_stratum")):
            raise ValueError("invalid certification QC replacement")
        consumed.add(row["reserve_order"])
        replaced.add(row["family_uid"])
    if "retired_reserve_orders" in cohort:
        retired = cohort["retired_reserve_orders"]
        if (not isinstance(retired, list) or len(retired) != len(failures) - len(replaced)
                or any(type(order) is not int or not 1 <= order <= max_order for order in retired)
                or retired != sorted(set(retired))):
            raise ValueError("invalid retired reserve orders")
        if consumed.intersection(retired):
            raise ValueError("QC replacement reuses a retired reserve of the original unopened cohort")
        consumed.update(retired)
    return consumed


def validate_cert_cohort_manifest(data, *, expected_sampling_frame_digest=None,
                                  excluded_family_uids=(), excluded_dev_digests=(),
                                  discover_manifest=None, dev_criticality_manifest=None,
                                  expected_reserve_count=None, source_cohort=None):
    """Validate a JSON design in memory. File loading binds its exact byte digest."""
    if (not isinstance(data, dict) or data.get("schema") != SCHEMA
            or data.get("status") not in ("UNOPENED", "100_PERCENT_UNOPENED_PROSPECTIVE_ONLY")
            or not _name(data.get("protocol_seed_tag"))):
        raise ValueError("expected an unopened certification cohort and protocol_seed_tag")
    canonical = make_packet_digest({k: v for k, v in data.items() if k != "sha256"})
    if data.get("sha256") != canonical:
        raise ValueError("certification assignment canonical sha256 mismatch")
    frame = data.get("sampling_frame_digest")
    if not _digest(frame) or expected_sampling_frame_digest not in (None, frame):
        raise ValueError("invalid sampling_frame_digest")
    if isinstance(excluded_dev_digests, Mapping):
        if excluded_dev_digests and set(excluded_dev_digests) != set(_EXCLUSIONS):
            raise ValueError("expected both excluded DEV digests")
        expected = excluded_dev_digests
    else:
        values = tuple(excluded_dev_digests)
        if values and len(values) != len(_EXCLUSIONS):
            raise ValueError("expected DEV-v2 and DEV-criticality-v1 digests in order")
        expected = dict(zip(_EXCLUSIONS, values))
    for key in _EXCLUSIONS:
        if not _digest(data.get(key)) or key in expected and data[key] != expected[key]:
            raise ValueError("invalid " + key)
    cohort = deepcopy(data)
    qc = any(key in cohort for key in ("source_sha256", "qc_failures", "qc_replacements",
                                       "retired_reserve_orders"))
    from_corridors = "corridors" in cohort and "primary_slots" not in cohort
    if not from_corridors and "corridors" in cohort and not qc:
        raise ValueError("ambiguous certification cohort layout")
    if from_corridors:
        cohort["primary_slots"], cohort["reserves"] = _corridor_slots(cohort.pop("corridors"))
    primary, reserves = cohort.get("primary_slots"), cohort.get("reserves")
    if not isinstance(primary, list) or len(primary) != 120 or not isinstance(reserves, list):
        raise ValueError("expected 120 primary family slots and ordered reserves")
    if qc and not isinstance(cohort.get("qc_failures"), dict):
        raise ValueError("invalid certification QC provenance")
    failures = cohort.get("qc_failures", {})
    max_order = len(reserves) + len(failures)
    if not max_order or (expected_reserve_count is not None
                         and (type(expected_reserve_count) is not int or max_order != expected_reserve_count)):
        raise ValueError("expected nonempty ordered reserves matching the registered count")
    consumed = _qc_reserve_orders(cohort, max_order) if qc else set()
    if isinstance(excluded_family_uids, str):
        raise ValueError("expected a collection of excluded family UIDs")
    families, corridors = set(excluded_family_uids), set()
    signatures, launches, routes_by_town = set(), set(), defaultdict(list)
    for row in _excluded_corridors(cohort, discover_manifest, dev_criticality_manifest):
        families.add(row["family_uid"])
        corridors.add(row["corridor_uid"])
        route, _ = _physical_route(row)
        points = tuple((p[0], p[1]) for p in route)
        routes_by_town[normalize_town(row["town"])].append((_bounds(points), points))
    variants, twins = set(), set()
    # A serialized builder assignment carries ranked primary slots as well
    # as their projected corridors. Rebuild its instances from the slot profiles.
    builder = from_corridors or (qc and any(isinstance(s, dict) and "selection_rank" in s for s in primary))
    # Only the wholly profile-only synthetic layout has no runnable geometry.
    physical = builder or bool(routes_by_town) or any(
        isinstance(s, dict) and ("route" in s or "upstream_extension" in s) for s in primary + reserves)
    previous_order = 0
    for index, slot in enumerate(primary + reserves):
        if (not isinstance(slot, dict) or slot.get("partition", "certification") != "certification"
                or not all(_name(slot.get(k)) for k in ("family_uid", "corridor_uid", "town"))):
            raise ValueError("missing certification family or corridor identity")
        if any(slot.get(flag, False) is not False for flag in ("pre_inspected_smoke", "reopened_confirmation")):
            raise ValueError("certification requires unopened geometry")
        if physical or "firewall" in slot:
            _check_firewall(slot)
        if builder:
            if index < len(primary) and (type(slot.get("selection_rank")) is not int
                                         or slot["selection_rank"] != index + 1):
                raise ValueError("invalid certification selection_rank")
        if slot["family_uid"] in failures:
            raise ValueError("failed QC family still present in certification assignment")
        if slot["family_uid"] in families or slot["corridor_uid"] in corridors:
            raise ValueError("duplicate or excluded certification family or corridor")
        families.add(slot["family_uid"])
        corridors.add(slot["corridor_uid"])
        if index >= len(primary):
            order = slot.get("reserve_order")
            if type(order) is not int or not previous_order < order <= max_order or order in consumed:
                raise ValueError("invalid certification reserve_order")
            previous_order = order
        _bind_instances(slot, index if index < len(primary) else None, from_corridor=builder)
        if physical:
            _check_physical_corridor(slot, signatures, launches, routes_by_town)
        for instance in slot.get("instances", ()):
            variant, twin = instance["variant_uid"], instance["twin_uid"]
            if not _name(variant) or not _name(twin) or variant in variants or twin in twins:
                raise ValueError("invalid or duplicate variant_uid or twin_uid")
            variants.add(variant)
            twins.add(twin)
    if Counter(s["criticality_stratum"] for s in primary) != {s: 40 for s in _STRATA}:
        raise ValueError("expected 40 primary families per criticality_stratum")
    cohort["canonical_sha256"] = canonical
    if _project(cohort)["sha256"] != canonical:
        raise ValueError("inconsistent certification QC assignment projection")
    if source_cohort is not None:
        if not qc or not isinstance(source_cohort, dict) or "qc_failures" in source_cohort:
            raise ValueError("expected original unopened source for a QC assignment")
        # Replay allocation in the sealed order, including retirement of failed
        # reserves. This binds every unchanged slot as well as every replacement.
        replay = apply_preoutcome_qc_replacements(source_cohort, failures)
        # In-memory QC pins the canonical source, while file-based QC pins its
        # exact bytes. Both identities are verified by the source loader.
        if source_cohort.get("canonical_sha256") == cohort["source_sha256"]:
            replay["source_sha256"] = cohort["source_sha256"]
        if "retired_reserve_orders" not in cohort:
            # Older QC documents omit this list. Replay still checks each order.
            replay.pop("retired_reserve_orders", None)
        if _project(replay) != cohort:
            raise ValueError("certification QC replacements disagree with original unopened cohort")
    return cohort


def load_cert_cohort_manifest(path, *, expected_sha256=None, expected_file_sha256=None,
                              expected_canonical_sha256=None, expected_sampling_frame_digest=None,
                              excluded_family_uids=(), excluded_dev_digests=(), expected_reserve_count=None,
                              discover_manifest=None, dev_criticality_manifest=None, source_cohort=None):
    """Check byte and canonical pins independently. The legacy pin may identify either."""
    assert_no_forbidden_eval_path(path)
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_file_sha256 is not None and (type(expected_file_sha256) is not str
                                             or expected_file_sha256.lower() != digest):
        raise ValueError("certification manifest file sha256 mismatch")
    data = decode_msg(raw)
    cohort = validate_cert_cohort_manifest(
        data, expected_sampling_frame_digest=expected_sampling_frame_digest,
        excluded_family_uids=excluded_family_uids, excluded_dev_digests=excluded_dev_digests,
        discover_manifest=discover_manifest, dev_criticality_manifest=dev_criticality_manifest,
        expected_reserve_count=expected_reserve_count, source_cohort=source_cohort)
    if expected_canonical_sha256 is not None and (type(expected_canonical_sha256) is not str
                                                  or expected_canonical_sha256.lower() != data["sha256"]):
        raise ValueError("certification manifest canonical sha256 mismatch")
    if expected_sha256 is not None and (type(expected_sha256) is not str
                                        or expected_sha256.lower() not in (digest, data.get("sha256"))):
        raise ValueError("certification manifest sha256 mismatch")
    # The matrix uses sha256 for byte-level provenance even with a canonical pin.
    cohort.update(sha256=digest, file_sha256=digest, canonical_sha256=data["sha256"])
    cohort["assignment_digest"] = _assignment_digest(cohort)
    return cohort


def build_cert_expected_assignment_map(cohort) -> "dict[str, tuple]":
    """Freeze each exogenous cell's physical assignment independently of shard data."""
    from .certification import REGIMES

    if "assignment_digest" not in cohort:
        cohort = validate_cert_cohort_manifest(cohort)
    elif cohort["assignment_digest"] != _assignment_digest(cohort):
        raise ValueError("certification assignment changed after validation")
    # The cached runnable projection is outside assignment_digest. Rebuild it from
    # the sealed primary slots so a changed scenario cannot redefine its own key.
    scenarios = _project(deepcopy(cohort))["scenarios"]
    if scenarios != cohort["scenarios"]:
        raise ValueError("certification assignment projection changed after validation")
    expected = {}
    for row in scenarios:
        root = str(row["root_id"])
        profile_digest = make_packet_digest(row["criticality_profile"])
        for regime in REGIMES:
            expected[f"{root}/{regime}/exogenous"] = (
                row["family_uid"], row["corridor_uid"], root, row["mechanism"], regime,
                "exogenous", row["criticality_stratum"], profile_digest)
    if len(expected) != 120 * len(MECHANISMS) * len(REGIMES):
        raise ValueError("incomplete certification assignment")
    return expected


def apply_preoutcome_qc_replacements(cohort, failed_qc_reasons):
    """Use the earliest eligible reserves for failed slots in primary order.

    Input is a family UID to physical failure code mapping. Failed reserves
    are retired. The returned assignment has a distinct, reproducible digest.
    """
    if (not isinstance(failed_qc_reasons, Mapping)
            or any(not isinstance(code, str) or code not in ALLOWED_QC_CODES
                   for code in failed_qc_reasons.values())):
        raise ValueError("expected policy-independent pre-outcome physical QC codes")
    if "assignment_digest" not in cohort:
        cohort = validate_cert_cohort_manifest(cohort)
    elif cohort["assignment_digest"] != _assignment_digest(cohort):
        raise ValueError("certification assignment or reserve_order changed after validation")
    result = deepcopy(cohort)
    primary, reserves = result["primary_slots"], result["reserves"]
    if set(failed_qc_reasons) - {s["family_uid"] for s in primary + reserves}:
        raise ValueError("unknown failed QC family")
    if not failed_qc_reasons:
        return _project(result)
    pending = defaultdict(deque)
    for index, slot in enumerate(primary):
        if slot["family_uid"] in failed_qc_reasons:
            pending[slot["criticality_stratum"]].append(index)
    replacements, remaining = [], []
    for reserve in reserves:
        if reserve["family_uid"] in failed_qc_reasons:
            result.setdefault("retired_reserve_orders", []).append(reserve["reserve_order"])
            continue
        stratum = reserve["criticality_stratum"]
        if stratum is None:
            # Each queue is in primary order, so the earliest head is the
            # earliest failed slot still pending across all strata.
            queue = min((q for q in pending.values() if q), key=lambda q: q[0], default=None)
        else:
            queue = pending[stratum]
        if not queue:
            remaining.append(reserve)
            continue
        index = queue.popleft()
        slot = primary[index]
        order = reserve.pop("reserve_order")
        replacements.append(dict(slot_index=index, reserve_order=order,
                                 family_uid=slot["family_uid"], replacement_uid=reserve["family_uid"],
                                 criticality_stratum=slot["criticality_stratum"],
                                 reason=failed_qc_reasons[slot["family_uid"]]))
        if "selection_rank" in slot:
            reserve["selection_rank"] = slot["selection_rank"]
        if stratum is None:
            reserve.update(criticality_stratum=slot["criticality_stratum"],
                           criticality_profile=deepcopy(slot["criticality_profile"]))
            _bind_instances(reserve, index, from_corridor=True)
        else:
            by_mechanism = {i["mechanism"]: i for i in reserve["instances"]}
            reserve["instances"] = [by_mechanism[i["mechanism"]] for i in slot["instances"]]
            for i, row in enumerate(reserve["instances"]):
                row["root_id"] = index * len(MECHANISMS) + i
        primary[index] = reserve
    if any(pending.values()):
        raise ValueError("reserve_exhausted")
    if "retired_reserve_orders" in result:
        result["retired_reserve_orders"].sort()
    result["reserves"] = remaining
    result.setdefault("qc_replacements", []).extend(replacements)
    result.setdefault("qc_failures", {}).update(failed_qc_reasons)
    result.setdefault("source_sha256", cohort["sha256"])
    return _project(result)
