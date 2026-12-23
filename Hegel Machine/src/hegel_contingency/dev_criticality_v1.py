"""Prospective DEV-Criticality-v1 corridor design. No outcomes or policy inputs.

The exclusion witness is geometry from the sealed v2 manifest, never episode
data. It lets an offline reader reproduce the v2 identity and replay *both*
firewalls without needing a mutable path to the original design.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import dev_manifest_v2 as dev2
from .firewall import assert_no_forbidden_eval_path, normalize_town
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest


SCHEMA = "dev-criticality/1"
TOWNS = dev2.TOWNS
MECHANISMS = dev2.MECHANISMS
PARTITIONS = ("dev_criticality", "replication_sealed")
GEOMETRY_PREHISTORY_S = 4.5
PREHISTORY_S = 3.5
STRATA = {
    "S0": dict(label="mild_baseline", ego_speed_mps=13., rear_speed_mps=14., obs_delay_s=0.,
               ped_speed_mps=2.4, cross_speed_mps=6., lead_speed_mps=13., prehistory_s=PREHISTORY_S),
    "S1": dict(label="boundary_moderate", ego_speed_mps=15., rear_speed_mps=16., obs_delay_s=.15,
               ped_speed_mps=2.8, cross_speed_mps=7., lead_speed_mps=15., prehistory_s=PREHISTORY_S),
    "S2": dict(label="deep_negative", ego_speed_mps=16., rear_speed_mps=17., obs_delay_s=.30,
               ped_speed_mps=3.2, cross_speed_mps=8., lead_speed_mps=16., prehistory_s=PREHISTORY_S),
}
_STRATUM_ORDER = tuple(STRATA)
_FROZEN_SPEC = encode_msg(STRATA)


def validate_criticality_profile(profile, stratum):
    """Accept only the exact pre-registered profile, including JSON types."""
    if (encode_msg(STRATA) != _FROZEN_SPEC or stratum not in _STRATUM_ORDER
            or encode_msg(profile) != encode_msg(STRATA[stratum])):
        raise ValueError("invalid criticality profile or stratum")
    return dict(profile)


def assert_partition_allowed(partition, *, allow_sealed_replication=False):
    if partition not in PARTITIONS:
        raise ValueError("expected a dev-criticality/1 partition")
    if partition == "replication_sealed" and allow_sealed_replication is not True:
        raise ValueError("replication_sealed requires --allow-sealed-replication")


def _eligible(rows, excluded_manifest):
    """Join before deduplication so a discarded sliding window cannot hide a bridge."""
    excluded = dev2._verify(excluded_manifest)["corridors"]
    official = excluded[0]["firewall"]["official_routes_sha256"]
    if any(r["firewall"]["official_routes_sha256"] != official for r in rows):
        raise ValueError("inconsistent official routes across the two designs")
    blocked = {r["corridor_uid"] for r in excluded}
    result = []
    for group in dev2._components(rows + excluded):
        if any(r["corridor_uid"] in blocked or r["pre_inspected_smoke"]
               or r["reopened_confirmation"] for r in group):
            continue
        representative = min(group, key=lambda r: r["corridor_uid"])
        roads = sorted(set().union(*(dev2._roads(r) for r in group)))
        uid = "family-" + make_packet_digest([representative["town"], roads])
        result.append(dict(representative, family_uid=uid, family_road_ids=roads))
    return sorted(result, key=lambda r: r["corridor_uid"])


def discover_corridors_criticality_v1(road_maps, official_xmls, *, candidate_fn, excluded_manifest,
                                      allow_synthetic_xml=False):
    """Check every sampled lane and its edges before forming same-town components."""
    firewall = dev2._firewall(official_xmls, allow_synthetic_xml=allow_synthetic_xml)
    points = dev2._extension_points(GEOMETRY_PREHISTORY_S)
    accepted, seen = [], set()
    for town, road_map in road_maps:
        town = normalize_town(town)
        if town not in TOWNS or town in seen:
            raise ValueError("expected distinct supported DEV towns")
        seen.add(town)
        for candidate in candidate_fn(road_map, points):
            try:
                accepted.append(dev2._checked_corridor(dict(candidate, town=town),
                                                       GEOMETRY_PREHISTORY_S, firewall))
            except ValueError as exc:
                if not str(exc).startswith(("FIREWALL_VIOLATION:", "insufficient straight upstream")):
                    raise
    return _eligible(accepted, excluded_manifest)


def _partition(rows, n_dev, n_replication):
    if (any(type(n) is not int or n < 0 or n % 3 for n in (n_dev, n_replication)) or not n_dev):
        raise ValueError("counts must be multiples of 3 with a positive dev count")
    total = n_dev + n_replication
    if len(rows) < total:
        raise ValueError("insufficient disjoint firewalled families: %d of %d" % (len(rows), total))
    selected = dev2._balanced(rows, total)
    dev = dev2._balanced(selected, n_dev)
    taken = {r["family_uid"] for r in dev}
    replication = [r for r in selected if r["family_uid"] not in taken]
    result = []
    for name, group in zip(PARTITIONS, (dev, replication)):
        ordered = sorted(group, key=lambda r: (r["town"], r["corridor_uid"]))
        for i, row in enumerate(ordered):
            result.append(dict(row, partition=name, criticality_stratum=_STRATUM_ORDER[i % 3]))
    return result


def build_crossed_scenarios_criticality_v1(corridors):
    scenarios = []
    for row in corridors:
        stratum = row["criticality_stratum"]
        profile = validate_criticality_profile(STRATA.get(stratum), stratum)
        extension = len(row["upstream_extension"]["route"])
        start_m = 5. * extension - profile["ego_speed_mps"] * profile["prehistory_s"]
        if start_m < 0. or extension < dev2._extension_points(GEOMETRY_PREHISTORY_S):
            raise ValueError("insufficient upstream extension for criticality launch")
        for mechanism in MECHANISMS:
            variant = "variant-" + make_packet_digest(
                [SCHEMA, row["corridor_uid"], mechanism, stratum, profile, GEOMETRY_PREHISTORY_S])
            scenarios.append(dict(root_id=len(scenarios), town=row["town"], family_uid=row["family_uid"],
                                  corridor_uid=row["corridor_uid"], partition=row["partition"],
                                  mechanism=mechanism, variant_uid=variant, prehistory_s=PREHISTORY_S,
                                  geometry_prehistory_s=GEOMETRY_PREHISTORY_S, criticality_stratum=stratum,
                                  criticality_profile=dict(profile),
                                  twin_uid="twin-" + make_packet_digest([variant, "timing"])))
    return scenarios


def build_manifest_criticality_v1(corridors, *, excluded_manifest, n_dev=24, n_replication=12,
                                  official_xmls=None, allow_synthetic_xml=False):
    firewall = (dev2._firewall(official_xmls, allow_synthetic_xml=allow_synthetic_xml)
                if official_xmls is not None else None)
    checked = [dev2._checked_corridor(row, GEOMETRY_PREHISTORY_S, firewall) for row in corridors]
    rows = _partition(_eligible(checked, excluded_manifest), n_dev, n_replication)
    excluded = excluded_manifest["corridors"]
    data = dict(schema=SCHEMA, geometry_prehistory_s=GEOMETRY_PREHISTORY_S, prehistory_s=PREHISTORY_S,
                strata_spec=deepcopy(STRATA), n_dev=n_dev, n_replication=n_replication,
                excluded_manifest_sha256=excluded_manifest["sha256"],
                excluded_family_uids=sorted(r["family_uid"] for r in excluded),
                exclusion_geometry=dict(prehistory_s=excluded_manifest["prehistory_s"], corridors=excluded),
                corridors=rows)
    data["corridor_sha256"] = make_packet_digest(data)
    scenarios = build_crossed_scenarios_criticality_v1(rows)
    data.update(scenarios=scenarios, scenario_sha256=make_packet_digest(
        dict(corridor_sha256=data["corridor_sha256"], scenarios=scenarios)))
    data["sha256"] = make_packet_digest(data)
    return decode_msg(encode_msg(data))


def _verify(data, official_xmls=None, *, allow_synthetic_xml=False):
    if (data.get("schema") != SCHEMA
            or data.get("sha256") != make_packet_digest({k: v for k, v in data.items() if k != "sha256"})):
        raise ValueError("invalid dev-criticality/1 manifest seal")
    try:
        witness = data["exclusion_geometry"]
        excluded = dev2.build_manifest_v2(witness["corridors"], prehistory_s=witness["prehistory_s"],
                                          max_corridors=len(witness["corridors"]))
        expected = build_manifest_criticality_v1(
            data["corridors"], excluded_manifest=excluded, n_dev=data["n_dev"],
            n_replication=data["n_replication"], official_xmls=official_xmls,
            allow_synthetic_xml=allow_synthetic_xml)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("invalid criticality manifest") from exc
    if data["sha256"] != expected["sha256"]:
        raise ValueError("invalid exclusion, corridor or crossed scenario seal")
    return data


def load_manifest_criticality_v1(path, *, official_xmls=None, allow_synthetic_xml=False):
    assert_no_forbidden_eval_path(path)
    return _verify(decode_msg(Path(path).read_text(encoding="utf-8")), official_xmls,
                   allow_synthetic_xml=allow_synthetic_xml)


def save_manifest_criticality_v1(path, manifest):
    """Publish once, allowing only an identical design at an existing path."""
    assert_no_forbidden_eval_path(path)
    path = Path(path)
    _verify(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with dev2._save_lock(path.parent):
        if path.exists():
            if load_manifest_criticality_v1(path)["sha256"] != manifest["sha256"]:
                raise ValueError("cannot replace a frozen criticality design")
            return
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(encode_msg(manifest).encode("utf-8"))
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
