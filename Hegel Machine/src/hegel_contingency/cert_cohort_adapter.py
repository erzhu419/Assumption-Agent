"""Read a pre-assigned certification cohort without consulting any trial outcomes.

The OpenDRIVE builder supplies ranked corridors. Synthetic designs supply
primary_slots and reserves with explicit mechanism instances. Only assigned
primary families are projected into matrix corridors and scenarios.
"""
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from sys import float_info

from .dev_criticality_v1 import MECHANISMS, STRATA
from .firewall import assert_no_forbidden_eval_path, normalize_town
from .ipc_protocol import decode_msg, make_packet_digest


SCHEMA = "cert-cohort-unopened/1"
ALLOWED_QC_CODES = frozenset({"spawn_blocked", "floor_drop", "geometry_invalid",
                              "visibility_invalid", "map_load_invalid"})
_EXCLUSIONS = ("excluded_dev_v2_sha256", "excluded_dev_crit_v1_sha256")
_STRATA = tuple(STRATA)
_SPEEDS = ("ego_speed_mps", "rear_speed_mps", "ped_speed_mps", "cross_speed_mps", "lead_speed_mps")
_TIMES = ("obs_delay_s", "prehistory_s")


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
        if not _name(receipt["official_routes_sha256"]):
            raise ValueError("empty firewall official_routes_sha256")
    elif (receipt.get("passed") is not True or receipt.get("town") != slot["town"]
          or receipt.get("normalized_town") != normalize_town(slot["town"])
          or type(receipt.get("official_routes_checked")) is not int
          or receipt["official_routes_checked"] <= 0):
        raise ValueError("invalid certification firewall receipt")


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


def _qc_reserve_orders(cohort):
    """Replacements and retired reserves leave gaps in the original sealed order."""
    failures, replacements = cohort.get("qc_failures"), cohort.get("qc_replacements")
    if (not _digest(cohort.get("source_sha256")) or not isinstance(failures, dict) or not failures
            or any(not _name(uid) or not isinstance(code, str) or code not in ALLOWED_QC_CODES
                   for uid, code in failures.items())
            or not isinstance(replacements, list)):
        raise ValueError("invalid certification QC provenance")
    consumed = set()
    for row in replacements:
        if (not isinstance(row, dict) or type(row.get("reserve_order")) is not int
                or row["reserve_order"] in consumed or not _name(row.get("family_uid"))
                or row["family_uid"] not in failures or row.get("reason") != failures[row["family_uid"]]):
            raise ValueError("invalid certification QC replacement")
        consumed.add(row["reserve_order"])
    return consumed


def validate_cert_cohort_manifest(data, *, expected_sampling_frame_digest=None,
                                  excluded_family_uids=(), excluded_dev_digests=()):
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
    qc = any(key in cohort for key in ("source_sha256", "qc_failures", "qc_replacements"))
    consumed = _qc_reserve_orders(cohort) if qc else set()
    from_corridors = "corridors" in cohort and "primary_slots" not in cohort
    if not from_corridors and "corridors" in cohort and not qc:
        raise ValueError("ambiguous certification cohort layout")
    if from_corridors:
        cohort["primary_slots"], cohort["reserves"] = _corridor_slots(cohort.pop("corridors"))
    primary, reserves = cohort.get("primary_slots"), cohort.get("reserves")
    if not isinstance(primary, list) or len(primary) != 120 or not isinstance(reserves, list) or not reserves:
        raise ValueError("expected 120 primary family slots and nonempty ordered reserves")
    if isinstance(excluded_family_uids, str):
        raise ValueError("expected a collection of excluded family UIDs")
    families, corridors = set(excluded_family_uids), set()
    variants, twins = set(), set()
    # A serialized builder assignment carries ranked primary slots as well
    # as their projected corridors. Rebuild its instances from the slot profiles.
    builder = from_corridors or (qc and any(isinstance(s, dict) and "selection_rank" in s for s in primary))
    previous_order = 0
    max_order = len(reserves) + len(cohort.get("qc_failures", {}))
    for index, slot in enumerate(primary + reserves):
        if (not isinstance(slot, dict) or slot.get("partition", "certification") != "certification"
                or not all(_name(slot.get(k)) for k in ("family_uid", "corridor_uid", "town"))):
            raise ValueError("missing certification family or corridor identity")
        if any(slot.get(flag, False) is not False for flag in ("pre_inspected_smoke", "reopened_confirmation")):
            raise ValueError("certification requires unopened geometry")
        if builder or "firewall" in slot:
            _check_firewall(slot)
        if builder:
            if index < len(primary) and (type(slot.get("selection_rank")) is not int
                                         or slot["selection_rank"] != index + 1):
                raise ValueError("invalid certification selection_rank")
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
    return cohort


def load_cert_cohort_manifest(path, *, expected_sha256=None, expected_file_sha256=None,
                              expected_sampling_frame_digest=None, excluded_family_uids=(), excluded_dev_digests=()):
    """Accept a verified builder seal or file pin. expected_file_sha256 pins bytes only."""
    assert_no_forbidden_eval_path(path)
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_file_sha256 is not None and (type(expected_file_sha256) is not str
                                             or expected_file_sha256.lower() != digest):
        raise ValueError("certification manifest file sha256 mismatch")
    data = decode_msg(raw)
    cohort = validate_cert_cohort_manifest(
        data, expected_sampling_frame_digest=expected_sampling_frame_digest,
        excluded_family_uids=excluded_family_uids, excluded_dev_digests=excluded_dev_digests)
    if expected_sha256 is not None and (type(expected_sha256) is not str
                                        or expected_sha256.lower() not in (digest, data.get("sha256"))):
        raise ValueError("certification manifest sha256 mismatch")
    # The matrix uses sha256 for byte-level provenance even with a canonical pin.
    cohort.update(sha256=digest, file_sha256=digest, canonical_sha256=data["sha256"])
    cohort["assignment_digest"] = _assignment_digest(cohort)
    return cohort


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
    if any(pending.values()) or not remaining:
        raise ValueError("reserve_exhausted")
    result["reserves"] = remaining
    result.setdefault("qc_replacements", []).extend(replacements)
    result.setdefault("qc_failures", {}).update(failed_qc_reasons)
    result.setdefault("source_sha256", cohort["sha256"])
    return _project(result)
