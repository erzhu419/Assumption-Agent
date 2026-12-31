"""Prospective Bench2Drive V6 registration, evidence audits and paired estimates.

Run from Hegel Machine with PYTHONPATH=src:scripts. For example,

    python3 scripts/hegel_contingency/b2d_v6_prospective_eval.py summarize \
        --campaign-dir RUN --route-xml routes.xml --family-map families.json \
        --json-out report.json --markdown-out report.md

The optional --attempts JSONL is in acquisition order. Pin result_digest to
the canonical record or the checkpoint file, and telemetry_digest to the
sidecar file or its canonical JSON. Without a ledger, scores are descriptive
and no first-attempt or acquisition claim is made. Only a verified /2 child
passed via --registration-manifest with verified --dispatch-records can
authorize a prospective report. For official_220, pass the completed
Lockbox evaluation JSON via --predecessor-receipt.
Use build-registration CONFIG --v2 first for a common parent, then for
each track/stage child with parent_manifest set to that JSON path.
Run preflight_prospective_campaign before acquisition. No simulator is needed.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean
from types import MappingProxyType
from typing import Optional, Union
import xml.etree.ElementTree as ET

from hegel_contingency.canonical import canonical_digest as agent_config_digest
from hegel_contingency.v6 import OPPORTUNITY_STAGES, PREPARATION_STAGES


PROTOCOL = "bench2drive-v6-prospective/1"
PROTOCOL_V2 = "bench2drive-v6-prospective/2"
TRACK_ARMS = {
    "B2D-S": ("B0", "B0_V6_emg", "B0_V6_full"),
    "B2D-N": ("VAD", "VAD_V6_emg", "VAD_V6_full"),
}
PRIMARY_ARMS = ("VAD", "VAD_V6_emg", "VAD_V6_full", "VAD_V5_full")
PRIMARY_CONTRASTS = {
    "Delta_1": ("VAD_V6_full", "VAD"),
    "Delta_2": ("VAD_V6_full", "VAD_V6_emg"),
    "Delta_3": ("VAD_V6_emg", "VAD"),
}
STAGES = OPPORTUNITY_STAGES + PREPARATION_STAGES
FUNNEL_STAGES = (
    "perception_supported", "occlusion_locus_detected", "conflict_reachable",
    "waiting_loses_feasibility", "preparation_feasible", "preparation_preferred",
    "proposed", "verified", "selected", "issued", "feedback",
)
METRICS = ("DS", "SR", "RC", "IP")
INFRACTIONS = dict(ped="collisions_pedestrian", veh="collisions_vehicle",
                   lay="collisions_layout", rl="red_light", stp="stop_infraction",
                   blk="vehicle_blocked", tmo="route_timeout", dev="route_dev")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def canonical_digest(value):
    return sha256(_canonical(value)).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key " + key)
        result[key] = value
    return result


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_unique_object)


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing or invalid " + field)
    return value


def _count(value, field):
    if type(value) is not int or value < 0:
        raise ValueError("invalid " + field)
    return value


def _number(value, field):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("invalid " + field)
    return value


def _digest(value, field):
    if not re.fullmatch("[a-f0-9]{64}", _text(value, field)):
        raise ValueError("invalid SHA-256 for " + field)


def _route_id(raw):
    rid = str(raw) if type(raw) is int else _text(raw, "route_id")
    match = re.fullmatch(r"RouteScenario_(.+)_rep0", rid)
    return match[1] if match else rid


def classify_failure(terminal_status):
    """Only explicit simulator failures qualify for a retry."""
    status = _text(terminal_status, "terminal_status").strip().lower().replace("_", " ")
    if status in ("completed", "perfect", "success"):
        return "none"
    if re.search(r"blocked|deviat|tick ?runtime|(?:controller|agent) (?:exception|crashed|error)"
                 r"|route (?:timed? ?out|timeout)", status):
        return "driving_failure"
    # A trailing crash message must never reopen a scored terminal state.
    if re.search(r"\b(?:completed|perfect|success)\b", status):
        raise ValueError("ambiguous terminal_status " + terminal_status)
    if re.search(r"timed? ?out|timeout", re.sub(r"rpc (?:timeout|timed out)", "", status)):
        return "driving_failure"
    if re.search(r"(?:simulation|simulator|carla) crash|signal\s*11\b|sigsegv"
                 r"|rpc (?:timeout|timed out)", status):
        return "infra_crash"
    raise ValueError("unrecognized terminal_status " + terminal_status)


@dataclass(frozen=True)
class AttemptRecord:
    campaign_uid: str
    arm: str
    route_id: str
    attempt_uid: str
    attempt_ordinal: int
    shard: Union[str, int]
    seed: int
    node: str
    renderer_digest: str
    start_frame: int
    last_frame: int
    first_contact_frame: Optional[int]
    terminal_status: str
    failure_class: str
    result_digest: str
    telemetry_digest: Optional[str]

    def __post_init__(self):
        for name in ("campaign_uid", "arm", "attempt_uid", "node"):
            _text(getattr(self, name), name)
        object.__setattr__(self, "route_id", _route_id(self.route_id))
        if isinstance(self.shard, str):
            _text(self.shard, "shard")
        else:
            _count(self.shard, "shard")
        for name in ("attempt_ordinal", "seed", "start_frame", "last_frame"):
            _count(getattr(self, name), name)
        if self.last_frame < self.start_frame:
            raise ValueError("last_frame precedes start_frame")
        if self.first_contact_frame is not None:
            contact = _count(self.first_contact_frame, "first_contact_frame")
            if not self.start_frame <= contact <= self.last_frame:
                raise ValueError("first_contact_frame outside attempt")
        for name in ("renderer_digest", "result_digest"):
            _digest(getattr(self, name), name)
        if self.telemetry_digest is not None or self.failure_class != "infra_crash":
            _digest(self.telemetry_digest, "telemetry_digest")
        if self.failure_class != classify_failure(self.terminal_status):
            raise ValueError("failure_class contradicts terminal_status for " + self.attempt_uid)


def _attempt(row):
    if isinstance(row, AttemptRecord):
        return row
    try:
        return AttemptRecord(**row)
    except TypeError as exc:
        raise ValueError("invalid attempt fields: " + str(exc)) from exc


def _attempt_rows(records):
    if isinstance(records, (str, Path)):
        return read_attempt_ledger(records)
    return tuple(_attempt(r) for r in records)


def _reconcile(dispatch_records, attempts, tombstones):
    if len({r.campaign_uid for r in attempts}) != 1:
        raise ValueError("expected exactly one campaign_uid")
    terminals = {r.attempt_uid: r for r in attempts}
    if len(terminals) != len(attempts):
        raise ValueError("duplicate attempt_uid")

    def matched_uids(rows, kind):
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("invalid " + kind)
            uid = _text(row.get("attempt_uid"), "attempt_uid")
            attempt = terminals.get(uid)
            if (attempt is None or attempt.arm != row.get("arm")
                    or attempt.route_id != _route_id(row.get("route_id"))
                    or row.get("campaign_uid", attempt.campaign_uid) != attempt.campaign_uid):
                raise ValueError(f"{kind} without matching terminal attempt: {uid}")
            if uid in seen:
                raise ValueError(f"duplicate {kind}: {uid}")
            if kind == "tombstone":
                if row.get("schema") != "hc-tombstone/1" or attempt.failure_class != "infra_crash":
                    raise ValueError("invalid crash tombstone for " + uid)
            seen.add(uid)
        return seen

    if dispatch_records is not None:
        missing = terminals.keys() - matched_uids(dispatch_records, "dispatch")
        if missing:
            raise ValueError(f"orphan attempts without dispatch: {sorted(missing)}")
    covered = matched_uids(tombstones or (), "tombstone")
    for r in attempts:
        if r.telemetry_digest is None and r.attempt_uid not in covered:
            raise ValueError("missing crash telemetry or tombstone for " + r.attempt_uid)
    return dict(dispatch_verified=dispatch_records is not None, tombstones=sorted(covered))


def validate_dispatch_reconciliation(dispatch_records, attempt_records, tombstones=None):
    """Require a bijection between dispatches and terminals, including crashes.

    A crash without a sidecar uses an explicit null telemetry_digest and a
    matching hc-tombstone/1. A tombstone never substitutes for a terminal.
    """
    if dispatch_records is None:
        raise ValueError("missing dispatch records")
    return _reconcile(dispatch_records, _attempt_rows(attempt_records), tombstones)


def validate_attempt_ledger(records, max_infra_retries=1, *, dispatch_records=None,
                            tombstones=None, strict_one_indexed=False):
    """Validate the entire history before releasing any selection."""
    _count(max_infra_retries, "max_infra_retries")
    attempts = _attempt_rows(records)
    reconciliation = _reconcile(dispatch_records, attempts, tombstones)
    groups = defaultdict(list)
    for record in attempts:
        groups[record.arm, record.route_id].append(record)
    selected, crashes, contact_crashes, recovered, unscored = {}, [], [], [], []
    for (arm, rid), group in groups.items():
        group.sort(key=lambda r: r.attempt_ordinal)
        start = group[0].attempt_ordinal
        if strict_one_indexed and start != 1:
            raise ValueError(f"expected one-indexed attempt_ordinal on {arm}/{rid}")
        if start > 1 or any(r.attempt_ordinal != start + i for i, r in enumerate(group)):
            raise ValueError(f"duplicate or missing attempt_ordinal on {arm}/{rid}")
        chosen = None
        for record in group:
            if chosen is not None:
                raise ValueError(f"retry after first valid scored attempt {chosen.attempt_uid} "
                                 f"({chosen.failure_class}) on {arm}/{rid}")
            if record.failure_class == "infra_crash":
                crashes.append(record.attempt_uid)
                if record.first_contact_frame is not None:
                    contact_crashes.append(record.attempt_uid)
                    if record is not group[-1]:
                        raise ValueError("contact-bearing infra_crash cannot be silently replaced by retry "
                                         + record.attempt_uid)
            else:
                chosen = record
        if len(group) - 1 > max_infra_retries:
            raise ValueError(f"max_infra_retries exceeded on {arm}/{rid}")
        if chosen is None:
            unscored.append(dict(arm=arm, route_id=rid))
        else:
            selected.setdefault(arm, {})[rid] = chosen.attempt_uid
            if len(group) > 1:
                recovered.append(chosen.attempt_uid)
    return dict(campaign_uid=attempts[0].campaign_uid, max_infra_retries=max_infra_retries,
                attempts=[asdict(r) for r in attempts], selected=selected,
                infra_crashes=crashes, contact_crashes=contact_crashes, reconciliation=reconciliation,
                recovered=recovered, unscored=unscored, complete=not (unscored or contact_crashes))


def read_attempt_ledger(path):
    return tuple(_attempt(row) for row in _read_jsonl(path))


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return tuple(_decode(line) for line in source if line.strip())


def write_attempt_ledger(path, records, max_infra_retries=1, *, dispatch_records=None,
                         tombstones=None, strict_one_indexed=False):
    """Create a validated JSONL snapshot exclusively. Never replace evidence."""
    audit = validate_attempt_ledger(records, max_infra_retries, dispatch_records=dispatch_records,
                                    tombstones=tombstones, strict_one_indexed=strict_one_indexed)
    with Path(path).open("xb") as target:
        for record in audit["attempts"]:
            target.write(_canonical(record) + b"\n")


def check_comparable_acquisition(attempt_records_by_arm):
    """Compare first acquisition order within arms, also checking retry settings."""
    issues, route_sets, orders = [], {}, {}
    settings = {}
    campaigns = set()
    for arm, rows in attempt_records_by_arm.items():
        first = {}
        for row in rows:
            record = _attempt(row)
            if record.arm != arm:
                raise ValueError("wrong acquisition arm " + record.arm)
            campaigns.add(record.campaign_uid)
            rid = record.route_id
            first.setdefault(rid, record)
            ref = settings.setdefault(rid, record)
            for key in ("renderer_digest", "seed", "shard"):
                if getattr(ref, key) != getattr(record, key):
                    issues.append(f"{key} mismatch on {arm}/{rid} vs {ref.attempt_uid}")
        route_sets[arm] = sorted(first)
        orders[arm] = list(first)
    if len(campaigns) != 1:
        issues.append("missing or mixed campaign_uid")
    if len(orders) < 2:
        issues.append("need at least two arms")
    if len({tuple(routes) for routes in route_sets.values()}) > 1:
        issues.append("route set mismatch")
    elif len({tuple(order) for order in orders.values()}) > 1:
        issues.append("route order mismatch")
    return dict(comparable=not issues, issues=issues, route_order=orders)


def _statistics(B, seed):
    if not _count(B, "B"):
        raise ValueError("B must be positive")
    return dict(primary_metric="DS", method="paired scenario-family bootstrap",
                B=B, seed=_count(seed, "seed"), fallback_unit="route",
                estimand="route-weighted mean difference (first arm minus second)", ci="95% percentile",
                alternative="greater", p_value="plus-one bootstrap tails",
                sensitivity="town leave-one-out", multiplicity="Holm",
                joint="Intersection-Union Test (max raw one-sided p)")


def build_prospective_registration(*, controller_commit, adapter_commit, vad_ckpt_sha256,
                                   resolved_inference_only_pipeline, carla_binary_and_renderer_flags,
                                   sensor_protocol, route_xml_sha256, route_order_manifest, seeds,
                                   scorer_version, max_infra_retries, outcome_embargo_policy,
                                   B=4000, seed=419):
    """Digest compact sorted UTF-8 JSON, excluding only the manifest's own hash."""
    for field, value in (("controller_commit", controller_commit), ("adapter_commit", adapter_commit)):
        if not re.fullmatch(r"[a-f0-9]{7,40}|[a-f0-9]{64}", _text(value, field)):
            raise ValueError("expected commit hash for " + field)
    _digest(vad_ckpt_sha256, "vad_ckpt_sha256")
    _digest(route_xml_sha256, "route_xml_sha256")
    for field, value in (("resolved_inference_only_pipeline", resolved_inference_only_pipeline),
                         ("route_order_manifest", route_order_manifest)):
        if not isinstance(value, (dict, list)) or not value:
            raise ValueError("invalid " + field)
    for field, value in (("carla_binary_and_renderer_flags", carla_binary_and_renderer_flags),
                         ("sensor_protocol", sensor_protocol), ("outcome_embargo_policy", outcome_embargo_policy)):
        if not isinstance(value, (str, dict, list)) or not value:
            raise ValueError("invalid " + field)
        if isinstance(value, str):
            _text(value, field)
    if not isinstance(seeds, dict) or set(seeds) != {"traffic_manager_seed", "model_seed", "weather_seed"}:
        raise ValueError("expected traffic_manager_seed, model_seed and weather_seed")
    for field, value in seeds.items():
        _count(value, field)
    manifest = dict(
        protocol=PROTOCOL, controller_commit=controller_commit, adapter_commit=adapter_commit,
        vad_ckpt_sha256=vad_ckpt_sha256, resolved_inference_only_pipeline=resolved_inference_only_pipeline,
        resolved_inference_only_pipeline_sha256=canonical_digest(resolved_inference_only_pipeline),
        carla_binary_and_renderer_flags=carla_binary_and_renderer_flags, sensor_protocol=sensor_protocol,
        route_xml_sha256=route_xml_sha256, route_order_manifest=route_order_manifest, seeds=seeds,
        scorer_version=_text(scorer_version, "scorer_version"),
        max_infra_retries=_count(max_infra_retries, "max_infra_retries"),
        primary_arms=PRIMARY_ARMS, primary_contrasts=PRIMARY_CONTRASTS,
        statistical_procedure=_statistics(B, seed), outcome_embargo_policy=outcome_embargo_policy)
    manifest["manifest_sha256"] = canonical_digest(manifest)
    return _decode(_canonical(manifest))


_COMMON_PINS = {
    "controller_commit", "adapter_commit", "scorer_commit", "dependency_pins",
    "seeds", "max_infra_retries", "endpoints_and_thresholds", "outcome_embargo_policy",
}
_CHILD_PINS = {
    "route_xml_sha256", "family_map_sha256", "route_order_manifest", "schedule",
    "carla_binary_and_renderer_flags", "runtime_pins", "arm_configs",
}


def _registered_order(manifest):
    order = manifest["route_order_manifest"]
    if isinstance(order, dict):
        order = order.get("route_ids", order.get("route_order"))
    if not isinstance(order, (list, tuple)) or not order:
        raise ValueError("route_order_manifest must specify ordered route IDs")
    ids = [_route_id(rid) for rid in order]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate route in route_order_manifest")
    return ids


def _registered_renderer(manifest):
    flags = manifest["carla_binary_and_renderer_flags"]
    pins = [source["renderer_digest"] for source in (manifest["runtime_pins"], flags)
            if isinstance(source, dict) and "renderer_digest" in source]
    for digest in pins:
        _digest(digest, "renderer_digest")
    if len(set(pins)) > 1:
        raise ValueError("conflicting renderer_digest pins")
    return pins[0] if pins else canonical_digest(flags)


def _validate_registration_v2(manifest):
    parent = manifest.get("track") is None and manifest.get("stage") is None
    parent_fields = _COMMON_PINS | {"protocol", "analysis"}
    fields = parent_fields.copy()
    if not parent:
        fields |= _CHILD_PINS | {"track", "stage", "primary_arms", "secondary_arms",
                                 "descriptive_bridge_arms", "parent_digest", "predecessor_receipt_digest"}
    if manifest.get("protocol") != PROTOCOL_V2 or set(manifest) != fields:
        raise ValueError(f"invalid /2 protocol or registration fields: {sorted(fields ^ set(manifest))}")
    for key in ("controller_commit", "adapter_commit", "scorer_commit"):
        if not re.fullmatch(r"[a-f0-9]{7,40}|[a-f0-9]{64}", _text(manifest[key], key)):
            raise ValueError("expected commit hash for " + key)
    for key in ("dependency_pins", "endpoints_and_thresholds", "seeds", "analysis"):
        if not isinstance(manifest[key], dict) or not manifest[key]:
            raise ValueError("invalid " + key)
    for key in ("outcome_embargo_policy", "schedule", "carla_binary_and_renderer_flags"):
        if key in manifest:
            value = manifest[key]
            if isinstance(value, str):
                _text(value, key)
            elif not isinstance(value, (dict, list)) or not value:
                raise ValueError("invalid " + key)
    _count(manifest["max_infra_retries"], "max_infra_retries")
    seeds = manifest["seeds"]
    if set(seeds) != {"traffic_manager_seed", "model_seed", "weather_seed", "analysis_seed"}:
        raise ValueError("invalid registered seeds")
    for key, value in seeds.items():
        _count(value, key)
    analysis = manifest["analysis"]
    _statistics(analysis.get("B"), analysis.get("seed"))
    if (analysis["seed"] != seeds["analysis_seed"]
            or analysis.get("two_way_iut") != ["Delta_1", "Delta_2"]
            or analysis.get("three_way_iut") != list(PRIMARY_CONTRASTS)):
        raise ValueError("invalid registered analysis seed or IUT contrasts")
    if parent:
        return

    track, stage = manifest["track"], manifest["stage"]
    if track not in ("B2D-S", "B2D-N") or stage not in ("lockbox_63", "official_220"):
        raise ValueError("invalid registration track or stage")
    for key in ("parent_digest", "route_xml_sha256", "family_map_sha256"):
        _digest(manifest[key], key)
    if manifest["parent_digest"] != canonical_digest({key: manifest[key] for key in parent_fields}):
        raise ValueError("parent_digest does not bind the common registration pins")
    if stage == "official_220" or manifest["predecessor_receipt_digest"] is not None:
        _digest(manifest["predecessor_receipt_digest"], "predecessor_receipt_digest")
    _registered_order(manifest)
    schedule = manifest["schedule"]
    if isinstance(schedule, dict) and "shard" in schedule:
        shard = schedule["shard"]
        if isinstance(shard, str):
            _text(shard, "shard")
        else:
            _count(shard, "shard")
    primary = manifest["primary_arms"]
    secondary, bridge = manifest["secondary_arms"], manifest["descriptive_bridge_arms"]
    if primary != list(TRACK_ARMS[track]) or not isinstance(secondary, list) or not isinstance(bridge, list):
        raise ValueError("invalid registered arms")
    if (track == "B2D-S" and bridge) or (track == "B2D-N" and (secondary or bridge not in ([], ["VAD_V5_full"]))):
        raise ValueError("invalid secondary or descriptive bridge arms for " + track)
    arms = [_text(a, "arm") for a in primary + secondary + bridge]
    configs = manifest["arm_configs"]
    if (len(set(arms)) != len(arms) or not isinstance(configs, dict) or set(configs) != set(arms)
            or not all(isinstance(config, dict) for config in configs.values())):
        raise ValueError("arm_configs must cover exactly the registered arms")
    runtime = manifest["runtime_pins"]
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("invalid runtime_pins")
    _registered_renderer(manifest)
    if track == "B2D-N":
        _text(runtime.get("perception_adapter_version"), "perception_adapter_version")
        _digest(runtime.get("vad_ckpt_sha256"), "vad_ckpt_sha256")
        pipeline = runtime.get("resolved_inference_only_pipeline")
        if not isinstance(pipeline, (list, dict)) or not pipeline:
            raise ValueError("invalid resolved_inference_only_pipeline")


def _read_registration_v2(manifest, *, parent=False):
    if isinstance(manifest, (str, Path)):
        manifest = _decode(Path(manifest).read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("expected a /2 registration manifest")
    body = _decode(_canonical(manifest))
    digest = body.pop("manifest_sha256", None)
    if digest != canonical_digest(body):
        raise ValueError("registration manifest_sha256 mismatch")
    _validate_registration_v2(body)
    if ("track" not in body) != parent:
        raise ValueError("expected a common parent" if parent else "expected a track/stage child manifest")
    return dict(body, manifest_sha256=digest)


def build_prospective_registration_v2(*, track=None, stage=None, parent_manifest=None,
                                      parent_digest=None, predecessor_receipt_digest=None,
                                      primary_arms=None, secondary_arms=(), descriptive_bridge_arms=(),
                                      analysis=None, B=None, seed=None, **pins):
    """Omit both track and stage to register _COMMON_PINS and analysis.

    A child supplies _CHILD_PINS and inherits the common fields from
    parent_manifest, or repeats them alongside their parent_digest. The
    official stage also binds its predecessor's receipt. Route order is a
    list of IDs. Each attempt's seed represents traffic_manager_seed.
    Set renderer_digest in runtime_pins or the renderer flags, or use the
    canonical digest of the binary and flags object. Hash the entire family
    map as canonical JSON, and the XML as raw bytes.
    """
    if pins.pop("protocol", PROTOCOL_V2) != PROTOCOL_V2:
        raise ValueError("expected " + PROTOCOL_V2)
    if parent_manifest is not None:
        parent = _read_registration_v2(parent_manifest, parent=True)
        if parent_digest is not None and parent_digest != parent["manifest_sha256"]:
            raise ValueError("parent_digest mismatch")
        parent_digest = parent["manifest_sha256"]
        for key in _COMMON_PINS:
            pins.setdefault(key, parent[key])
        if analysis is None:
            analysis = parent["analysis"]
    if analysis is not None and not isinstance(analysis, dict):
        raise ValueError("invalid analysis")
    analysis = dict(analysis or {})
    for key, value, default in (("B", B, 4000), ("seed", seed, 419)):
        if value is not None and key in analysis and value != analysis[key]:
            raise ValueError("conflicting analysis " + key)
        analysis.setdefault(key, default if value is None else value)
    analysis.setdefault("two_way_iut", ("Delta_1", "Delta_2"))
    analysis.setdefault("three_way_iut", tuple(PRIMARY_CONTRASTS))
    manifest = dict(pins, protocol=PROTOCOL_V2, analysis=analysis)
    if track is None and stage is None:
        if (parent_digest is not None or predecessor_receipt_digest is not None
                or primary_arms is not None or secondary_arms or descriptive_bridge_arms):
            raise ValueError("child pins require track and stage")
    else:
        if track not in ("B2D-S", "B2D-N"):
            raise ValueError("invalid registration track")
        manifest.update(track=track, stage=stage, parent_digest=parent_digest,
                        predecessor_receipt_digest=predecessor_receipt_digest,
                        primary_arms=TRACK_ARMS[track] if primary_arms is None else primary_arms,
                        secondary_arms=secondary_arms, descriptive_bridge_arms=descriptive_bridge_arms)
    manifest = _decode(_canonical(manifest))
    _validate_registration_v2(manifest)
    manifest["manifest_sha256"] = canonical_digest(manifest)
    return manifest


def _verify_lockbox_evaluation(manifest, predecessor):
    if isinstance(predecessor, (str, Path)):
        predecessor = _decode(Path(predecessor).read_bytes())
    if (not isinstance(predecessor, dict) or "arms" not in predecessor
            or predecessor.get("prospective_authorized") is not True):
        raise ValueError("official_220 requires a completed, authorized Lockbox evaluation as predecessor_receipt")
    # The evaluator stores the stage and track in the embedded preflight receipt.
    origin = predecessor.get("preflight_receipt", predecessor)
    if (not isinstance(origin, dict) or origin.get("stage") != "lockbox_63"
            or origin.get("track", manifest["track"]) != manifest["track"]):
        raise ValueError("predecessor_receipt must be a lockbox_63 evaluation for the registered track")
    if canonical_digest(predecessor) != manifest["predecessor_receipt_digest"]:
        raise ValueError("predecessor_receipt_digest mismatch")


def _preflight(manifest, xml_digest, routes, family_map, predecessor_receipt=None):
    if xml_digest != manifest["route_xml_sha256"]:
        raise ValueError("route_xml_sha256 mismatch")
    if set(_registered_order(manifest)) != set(routes):
        raise ValueError("route_order_manifest does not cover the XML routes")
    if family_map is None or canonical_digest(family_map) != manifest["family_map_sha256"]:
        raise ValueError("missing family_map or family_map_sha256 mismatch")
    _family_ids(routes, family_map)
    if manifest["stage"] == "official_220":
        _verify_lockbox_evaluation(manifest, predecessor_receipt)
    receipt = {key: manifest[key] for key in ("protocol", "manifest_sha256", "track", "stage",
                                              "route_xml_sha256", "family_map_sha256")}
    receipt["receipt_sha256"] = canonical_digest(receipt)
    return MappingProxyType(receipt)


def preflight_prospective_campaign(manifest, route_xml_path, family_map_path, predecessor_receipt=None):
    """Verify inputs before tick zero, including the pinned Lockbox report for official_220."""
    manifest = _read_registration_v2(manifest)
    raw = Path(route_xml_path).read_bytes()
    return _preflight(manifest, sha256(raw).hexdigest(), _parse_routes(raw),
                      _decode(Path(family_map_path).read_bytes()), predecessor_receipt)


def _routes(path):
    return _parse_routes(Path(path).read_bytes())


def _parse_routes(raw):
    routes = {}
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("invalid route XML") from exc
    for route in root.iter("route"):
        rid = _route_id(route.get("id"))
        if rid in routes:
            raise ValueError("duplicate XML route " + rid)
        types = [_text(s.get("type"), "scenario type") for s in route.findall("scenarios/scenario")]
        routes[rid] = dict(town=route.get("town"), scenario_types=types)
    if not routes:
        raise ValueError("empty route XML")
    return routes


_REMOVED = re.compile(
    r"failed to (?:initialize|initialise|set ?up|create) (?:the )?scenario|removing scenario|"
    r"couldn['’]t find|scenario setup failed|\bSETUP_FAILED\b|scenario .+? (?:will be|was) removed|"
    r"(?:skipping|ignoring) scenario .*(?:exception|fail|error)|"
    r"scenario .*(?:could not be initialized|failed to initialize)", re.I)
_CONSTRUCTED = re.compile(r"scenario (?:constructed|initialized|setup succeeded)|"
                          r"successfully (?:initialized|constructed) scenario", re.I)
_TRIGGERED = re.compile(r"\b(?:scenario triggered|trigger reached)\b", re.I)
_NOT_TRIGGERED = re.compile(r"\b(?:trigger (?:was )?not reached|before (?:the )?trigger)\b", re.I)


_SCENARIO_TRANSITIONS = {
    None: ("REQUESTED",),
    "REQUESTED": ("CONSTRUCTED", "SETUP_FAILED"),
    "CONSTRUCTED": ("TRIGGER_REACHED", "ROUTE_ENDED_BEFORE_TRIGGER"),
    "TRIGGER_REACHED": ("FINISHED",),
    "SETUP_FAILED": (),
    "ROUTE_ENDED_BEFORE_TRIGGER": (),
    "FINISHED": (),
}


@dataclass(frozen=True)
class ScenarioEvent:
    event_type: str
    instance_id: str
    route_id: str
    arm: str
    attempt_uid: str
    frame: int
    terminal_reason: Optional[str] = None

    def __post_init__(self):
        for key in ("event_type", "instance_id", "arm", "attempt_uid"):
            _text(getattr(self, key), key)
        if self.event_type not in _SCENARIO_TRANSITIONS:
            raise ValueError("unknown scenario event " + self.event_type)
        object.__setattr__(self, "route_id", _route_id(self.route_id))
        _count(self.frame, "frame")
        if self.terminal_reason is not None:
            _text(self.terminal_reason, "terminal_reason")
            if _SCENARIO_TRANSITIONS[self.event_type]:
                raise ValueError("terminal_reason on nonterminal scenario event")


def validate_scenario_events(events):
    """Validate interleaved, complete lifecycles in recorded order per instance."""
    histories = defaultdict(list)
    for row in events:
        try:
            event = row if isinstance(row, ScenarioEvent) else ScenarioEvent(**row)
        except TypeError as exc:
            raise ValueError("invalid scenario event fields") from exc
        history = histories[event.arm, event.route_id, event.attempt_uid, event.instance_id]
        previous = history[-1].event_type if history else None
        if event.event_type not in _SCENARIO_TRANSITIONS[previous]:
            raise ValueError(f"invalid scenario transition {previous} -> {event.event_type}")
        if history and event.frame < history[-1].frame:
            raise ValueError("scenario event frame moved backwards")
        history.append(event)
    instances = []
    for history in histories.values():
        terminal = history[-1]
        if _SCENARIO_TRANSITIONS[terminal.event_type]:
            raise ValueError("incomplete scenario lifecycle for " + terminal.instance_id)
        instances.append(dict(arm=terminal.arm, route_id=terminal.route_id,
                              attempt_uid=terminal.attempt_uid, instance_id=terminal.instance_id,
                              terminal_event=terminal.event_type, events=[asdict(e) for e in history]))
    return instances


def _scored_event_types(instances, arms, routes, ledger):
    """Only merge lifecycle evidence from the selected attempt into each audit row."""
    by_uid = {a["attempt_uid"]: a for a in ledger["attempts"]} if ledger else {}
    types = defaultdict(set)
    for instance in instances:
        arm, rid = instance["arm"], instance["route_id"]
        if (arm not in arms or rid not in routes
                or ledger and instance["attempt_uid"] != ledger["selected"][arm][rid]):
            raise ValueError("scenario event does not match a scored attempt")
        events = instance["events"]
        if ledger:
            attempt = by_uid[instance["attempt_uid"]]
            if events[0]["frame"] < attempt["start_frame"] or events[-1]["frame"] > attempt["last_frame"]:
                raise ValueError("scenario event frame outside scored attempt")
        types[arm, rid].update(e["event_type"] for e in events)
    return types


def _scenario_evidence(record):
    """Read explicit scenario evidence only. Shield proposals are unrelated."""
    yield record
    for key in ("debug", "_checkpoint", "checkpoint", "meta", "summary", "telemetry"):
        if isinstance(record.get(key), dict):
            yield from _scenario_evidence(record[key])
    scenario = record.get("scenario")
    if isinstance(scenario, dict):
        yield dict(scenario, scenario_status=scenario.get("scenario_status", scenario.get("status")))
    for step in record.get("steps", ()):
        if isinstance(step, dict):
            yield step


def _scenario_flags(record, log):
    removed = bool(_REMOVED.search(log))
    built = bool(_CONSTRUCTED.search(log))
    reached = bool(_TRIGGERED.search(log))
    before = bool(_NOT_TRIGGERED.search(log))
    absent = False
    explicitly_constructed = False
    for item in _scenario_evidence(record):
        status = str(item.get("scenario_status", "")).lower().replace("_", " ")
        removed |= (item.get("scenario_removed_on_setup_failure") is True
                    or status in ("setup failed", "removed", "initialization failed"))
        explicitly_constructed |= item.get("scenario_constructed") is True
        built |= (item.get("scenario_constructed") is True
                  or status in ("initialized", "constructed", "waiting", "ready"))
        absent |= item.get("scenario_constructed") is False
        reached |= (item.get("trigger_reached") is True
                    or status in ("triggered", "running", "active", "success", "completed"))
        before |= (item.get("trigger_reached") is False or item.get("route_ended_before_trigger") is True
                   or status in ("not triggered", "not started", "waiting", "not reached"))
    if removed and (reached or explicitly_constructed):
        raise ValueError("contradictory scenario evidence: setup failure with construction/trigger")
    trigger = True if reached else False if before else None
    built = (built or reached) and not removed
    # Absence of a trigger alone is not evidence of setup failure.
    return dict(scenario_constructed=built, scenario_removed_on_setup_failure=removed,
                construction_unknown=not (built or removed or absent), trigger_reached=trigger)


def _log_for(logs, arm, rid):
    if (arm, rid) in logs:
        return logs[arm, rid]
    if isinstance(logs.get(arm), dict):
        return logs[arm].get(rid, "")
    return logs.get(rid, "")


def _scenario_row(arm, rid, requested, record, log, event_types=()):
    flags = _scenario_flags(record, log)
    if event_types:
        # Independent instances on one route can both succeed and fail at setup.
        # Every validated lifecycle contains either CONSTRUCTED or SETUP_FAILED.
        flags["scenario_removed_on_setup_failure"] |= "SETUP_FAILED" in event_types
        flags["scenario_constructed"] |= "CONSTRUCTED" in event_types
        flags["construction_unknown"] = False
        if "TRIGGER_REACHED" in event_types:
            flags["trigger_reached"] = True
        elif "ROUTE_ENDED_BEFORE_TRIGGER" in event_types and flags["trigger_reached"] is None:
            flags["trigger_reached"] = False
    status = record.get("status", record.get("terminal_status"))
    failure = record.get("failure_class")
    if status and not flags["scenario_removed_on_setup_failure"]:
        failure = classify_failure(status)
    flags["route_ended_before_trigger"] = (
        "ROUTE_ENDED_BEFORE_TRIGGER" in event_types or
        (bool(requested) and failure == "driving_failure" and flags["trigger_reached"] is False
         and (flags["scenario_constructed"] or flags["construction_unknown"])))
    return dict(arm=arm, route_id=rid, scenario_requested=requested, **flags)


def _scenario_report(rows):
    by_arm = defaultdict(Counter)
    for row in rows:
        counts = by_arm[row["arm"]]
        counts["routes"] += 1
        counts["scenario_requested"] += bool(row["scenario_requested"])
        counts["trigger_unknown"] += row["trigger_reached"] is None
        for key in ("scenario_constructed", "scenario_removed_on_setup_failure", "construction_unknown",
                    "trigger_reached", "route_ended_before_trigger"):
            counts[key] += row[key] is True
    return dict(rows=rows, by_arm={arm: dict(counts) for arm, counts in by_arm.items()})


def _scenario_records(records):
    """Unpack leaderboard debug checkpoints without treating route status as scenario status."""
    if isinstance(records, dict):
        if "route_id" in records or "_checkpoint" in records:
            records = [records]
        else:
            for arm, batch in records.items():
                if isinstance(batch, dict) and "_checkpoint" not in batch and "route_id" not in batch:
                    batch = [dict(row, route_id=rid) for rid, row in batch.items()]
                for row in _scenario_records(batch):
                    if row.get("arm", arm) != arm or row.get("arm_name", arm) != arm:
                        raise ValueError("scenario checkpoint arm mismatch")
                    yield dict(row, arm=arm)
            return
    for record in records:
        checkpoint = record.get("_checkpoint", {})
        if "route_id" not in record and "records" in checkpoint:
            arm = record.get("arm", record.get("arm_name"))
            for row in checkpoint["records"]:
                if arm is not None and (row.get("arm", arm) != arm or row.get("arm_name", arm) != arm):
                    raise ValueError("scenario checkpoint arm mismatch")
                yield row if arm is None else dict(row, arm=arm)
        else:
            yield record


def audit_scenario_construction(route_xml_path, result_records, log_texts_by_route=None):
    """Return a separate evidence ledger. Logs may be keyed by (arm, id), arm then id, or id."""
    routes = _routes(route_xml_path)
    rows, seen = [], set()
    for record in _scenario_records(result_records):
        arm = _text(record.get("arm", record.get("arm_name")), "arm")
        rid = _route_id(record.get("route_id"))
        if rid not in routes or (arm, rid) in seen:
            raise ValueError(f"unexpected or duplicate scenario record {arm}/{rid}")
        seen.add((arm, rid))
        log = _log_for(log_texts_by_route or {}, arm, rid)
        rows.append(_scenario_row(arm, rid, routes[rid]["scenario_types"], record, log))
    return _scenario_report(rows)


def _timings(plans, n):
    if not n or len(plans) != n:
        return dict(mean_plan_ms=None, p95_plan_ms=None)
    return dict(mean_plan_ms=fmean(plans), p95_plan_ms=sorted(plans)[math.ceil(.95 * n) - 1])


def _command(row, key):
    cmd = row.get(key)
    if not isinstance(cmd, dict):
        raise ValueError("missing or invalid " + key)
    for field in ("throttle", "brake", "steer"):
        _number(cmd.get(field), key + "." + field)
    return cmd


def _telemetry(data, legacy=False, allow_empty=False):
    """Return recomputed counters and raw plan samples for correct step pooling."""
    if not legacy and data.get("schema") != "hc-ipc/2":
        raise ValueError("expected telemetry schema hc-ipc/2")
    steps, summary = data.get("steps"), data.get("summary")
    if not isinstance(steps, list) or (not steps and not allow_empty) or not isinstance(summary, dict):
        raise ValueError("missing telemetry steps or summary")
    stages = dict.fromkeys(STAGES, 0)
    nested = dict.fromkeys(FUNNEL_STAGES, 0)
    plans = []
    overrides = preventive = pulses = 0
    for i, row in enumerate(steps):
        if not isinstance(row, dict) or _count(row.get("step", i), "step") != i:
            raise ValueError(f"noncontiguous step {i}")
        if legacy:
            if "u_applied" in row and row["u_applied"] is not None:
                changed = row["u_base"] != row["u_applied"]
            else:
                changed = bool(row.get("overlay_override", False))
        else:
            applied = _command(row, "u_applied")
            changed = applied != _command(row, "u_base")
            for key in ("u_verified", "u_issued", "u_feedback"):
                if _command(row, key) != applied:
                    raise ValueError(f"{key} differs from u_applied at step {i}")
            if row.get("feedback_ok") is not True or row.get("feedback_failed") is True:
                raise ValueError(f"missing or failed feedback_ok at step {i}")
            if _count(row.get("feedback_failures", 0), "feedback_failures"):
                raise ValueError(f"feedback_failures at step {i}")
            chain = row.get("opportunity_chain")
            if not isinstance(chain, dict):
                raise ValueError(f"missing opportunity_chain at step {i}")
            for stage in STAGES:
                if stage not in chain or (type(chain[stage]) is not bool
                                          and not (stage == "paired_closed_loop_outcome" and chain[stage] is None)):
                    raise ValueError(f"invalid opportunity_chain.{stage} at step {i}")
                stages[stage] += chain[stage] is True
            selected = chain["selected"]
            has_contract = row.get("selected_contract_id") is not None
            if "contract_mapped" in row and type(row["contract_mapped"]) is not bool:
                raise ValueError(f"invalid contract_mapped at step {i}")
            if row.get("contract_mapped") is False and (has_contract or selected):
                raise ValueError("unmapped contract selected")
            if selected != chain["issued"] or selected != chain["feedback"]:
                raise ValueError(f"selected/issued/feedback mismatch at step {i}")
            if "selected_contract_id" in row and has_contract != selected:
                raise ValueError(f"selected_contract_id disagrees with selection at step {i}")
            if selected and not (chain["proposed"] and chain["verified"]):
                raise ValueError(f"selected without proposal and verification at step {i}")
            preventive += selected
            for stage in FUNNEL_STAGES:
                if not chain[stage]:
                    break
                nested[stage] += 1
        if row.get("overlay_override") is not changed:
            raise ValueError(f"overlay_override disagrees with controls at step {i}")
        overrides += changed
        if row.get("plan_ms") is not None:
            plan = _number(row["plan_ms"], "plan_ms")
            if plan < 0:
                raise ValueError("negative plan_ms")
            plans.append(plan)
        if legacy:
            preventive += str(row.get("arbitration_reason", "")).startswith("preventive_contract:")
        pulses += row.get("shield_status") == "VERIFIED_PULSE"

    counts = dict(total_steps=len(steps), override_steps=overrides, preventive_steps=preventive,
                  pulse_steps=pulses)
    for key, expected in counts.items():
        if key in summary or (not legacy and key == "override_steps"):
            if _count(summary.get(key), key) != expected:
                raise ValueError("telemetry summary disagrees with " + key)
    if not legacy:
        for source in (summary, data):
            if _count(source.get("feedback_failures", 0), "feedback_failures"):
                raise ValueError("nonzero feedback_failures")
        chain = summary.get("opportunity_chain")
        if not isinstance(chain, dict) or chain.keys() != stages.keys():
            raise ValueError("incomplete opportunity_chain summary")
        for stage, expected in stages.items():
            if _count(chain[stage], stage) != expected:
                raise ValueError("opportunity_chain summary disagrees with " + stage)
    return dict(**counts, override_rate=overrides / len(steps) if steps else None,
                opportunity_chain=None if legacy else stages,
                opportunity_funnel_nested=None if legacy else nested,
                **_timings(plans, len(steps))), plans


def validate_telemetry(data):
    """Validate one V6 trace and return counters derived from its individual ticks."""
    if isinstance(data, (str, Path)):
        data = _decode(Path(data).read_bytes())
    return _telemetry(data)[0]


def _family_ids(rids, family_map):
    if family_map is None:
        return {rid: rid for rid in rids}
    if not isinstance(family_map, dict):
        raise ValueError("expected a route-to-family or family-to-routes object")
    mapping = family_map.get("route_to_family", family_map.get("families", family_map))
    if not isinstance(mapping, dict):
        raise ValueError("expected a mapping of route or family IDs")
    families = {}
    for key, value in mapping.items():
        pairs = [(rid, key) for rid in value] if isinstance(value, list) else [(key, value)]
        for rid, family in pairs:
            rid = _route_id(rid)
            if rid in families or not (type(family) is int or isinstance(family, str) and family.strip()):
                raise ValueError("duplicate route or invalid family on " + rid)
            families[rid] = str(family)
    missing = {_route_id(rid) for rid in rids} - families.keys()
    if missing:
        raise ValueError(f"missing family assignments for {sorted(missing)}")
    return {rid: families[_route_id(rid)] for rid in rids}


def _quantile(ordered, probability):
    index = (len(ordered) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired_cluster_bootstrap(differences, family_map=None, B=4000, seed=419, *, extended=False):
    """Resample whole families with replacement, keeping each sampled route's vote.

    Form differences before drawing. Use plus-one lower and upper percentile
    tails at zero and double the smaller tail for the two-sided test.
    """
    _statistics(B, seed)
    if not differences:
        raise ValueError("empty paired sample")
    families = _family_ids(differences, family_map)
    groups = defaultdict(list)
    for rid in sorted(differences):
        groups[families[rid]].append(_number(differences[rid], "paired difference"))
    units = [(math.fsum(values), len(values)) for _, values in sorted(groups.items())]
    rng = random.Random(seed)
    replicates = []
    for _ in range(B):
        draw = [rng.choice(units) for _ in units]
        replicates.append(math.fsum(total for total, n in draw) / sum(n for total, n in draw))
    replicates.sort()
    lower = (1 + sum(x <= 0 for x in replicates)) / (B + 1)
    upper = (1 + sum(x >= 0 for x in replicates)) / (B + 1)
    result = dict(estimate=fmean(differences.values()), n_routes=len(differences), n_clusters=len(units),
                  ci95=[_quantile(replicates, p) for p in (.025, .975)], p_one_sided=lower,
                  p_two_sided=min(1., 2 * min(lower, upper)))
    if extended:
        values = differences.values()
        nonzero = [total for total, _ in units if total != 0]
        # Conditional sensitivity under sign exchangeability of whole families.
        sign_flip_p = None
        if 0 < len(nonzero) <= 16:
            observed = math.fsum(nonzero)
            tail = sum(math.fsum(s * x for s, x in zip(signs, nonzero)) >= observed - 1e-10
                       for signs in product((-1, 1), repeat=len(nonzero)))
            sign_flip_p = tail / (2 ** len(nonzero))
        result.update(wlt=[sum(x > 0 for x in values), sum(x < 0 for x in values),
                           sum(x == 0 for x in values)],
                      nonzero_families=len(nonzero), sign_flip_p=sign_flip_p,
                      ci95_lower_one_sided=_quantile(replicates, .05))
    return result


def holm_adjust(p_values):
    ordered = sorted(p_values, key=p_values.get)
    adjusted, high = {}, 0.
    for i, name in enumerate(ordered):
        p = _number(p_values[name], "p-value")
        if not 0 <= p <= 1:
            raise ValueError("p-value out of range")
        high = max(high, (len(ordered) - i) * p)
        adjusted[name] = min(1., high)
    return adjusted


def _leave_one_out(diff, groups, key):
    values = {}
    for label, excluded in groups.items():
        retained = [value for rid, value in diff.items() if rid not in excluded]
        if retained:
            values[label] = fmean(retained)
    return {key: values, "min": min(values.values(), default=None), "max": max(values.values(), default=None)}


def _scores(rows):
    return dict(route_count=len(rows),
                infractions={k: sum(r.get("infractions", {}).get(k, 0) for r in rows) for k in INFRACTIONS},
                **{k: fmean(r[k] for r in rows) for k in METRICS})


def _contrast_arms(arms):
    bases = [base for base in ("B0", "VAD") if base + "_V6_full" in arms]
    if len(bases) != 1:
        raise ValueError("expected a single B0 or VAD V6_full campaign")
    base = bases[0]
    pairs = {name: tuple(arm.replace("VAD", base) for arm in pair)
             for name, pair in PRIMARY_CONTRASTS.items()}
    for suffix, label in (
        ("V6_viscap", "V6_viscap"),
        ("V6_geom", "V6_geom"),
        ("V6_full_fixed_delay", "V6_full_fixed_delay"),
        ("V6_full_shuffled", "V6_full_shuffled"),
        ("V5_full", "V5"),
        ("emg", "B0_emg_v5_frozen" if base == "B0" else "V5_frozen"),
    ):
        pairs["V6_full - " + label] = (base + "_V6_full", base + "_" + suffix)
    return {name: (a, b) for name, (a, b) in pairs.items() if a in arms and b in arms}


def paired_evaluation(per_arm, family_map=None, B=4000, seed=419, *, extended=False):
    """Exact route pairing. Apply Holm and IUT separately per metric for the three primary contrasts."""
    procedure = _statistics(B, seed)
    if not per_arm or not all(per_arm.values()):
        raise ValueError("missing paired observations")
    reference = next(iter(per_arm.values()))
    routes = sorted(reference)
    towns = {rid: reference[rid].get("town") for rid in routes}
    for arm, rows in per_arm.items():
        if sorted(rows) != routes or any(rows[rid].get("town") != towns[rid] for rid in routes):
            raise ValueError("unmatched route sets or towns on " + arm)
    families = _family_ids(routes, family_map)
    pairs = _contrast_arms(per_arm)
    if not pairs:
        raise ValueError("no paired contrasts")
    by_type, by_town = defaultdict(list), defaultdict(set)
    for rid in routes:
        by_town[towns[rid]].add(rid)
        for scenario in sorted(set(reference[rid].get("scenario_types") or ["unknown"])):
            by_type[scenario].append(rid)
    contrasts, loo, iut = {}, {}, {}
    scenario_loo, two_way_iut = {}, {}
    for name, (left, right) in pairs.items():
        contrasts[name] = dict(left=left, right=right)
        if name in PRIMARY_CONTRASTS:
            loo[name] = {}
        if extended:
            scenario_loo[name] = {}
        for metric in METRICS:
            diff = {rid: per_arm[left][rid][metric] - per_arm[right][rid][metric] for rid in routes}
            contrasts[name][metric] = paired_cluster_bootstrap(diff, families, B, seed, extended=extended)
            if name in loo:
                loo[name][metric] = _leave_one_out(diff, by_town if all(by_town) else {}, "by_town")
            if extended:
                scenario_loo[name][metric] = _leave_one_out(diff, by_type, "by_scenario_type")
    if PRIMARY_CONTRASTS.keys() <= contrasts.keys():
        for metric in METRICS:
            raw = {name: contrasts[name][metric]["p_one_sided"] for name in PRIMARY_CONTRASTS}
            iut[metric] = max(raw.values())
            two_way_iut[metric] = max(raw["Delta_1"], raw["Delta_2"])
            for name, adjusted in holm_adjust(raw).items():
                contrasts[name][metric]["p_holm"] = adjusted

    breakdown = {}
    for scenario, ids in by_type.items():
        arms = {arm: _scores([rows[rid] for rid in ids]) for arm, rows in per_arm.items()}
        deltas = {name: {k: arms[a][k] - arms[b][k] for k in METRICS} for name, (a, b) in pairs.items()}
        breakdown[scenario] = dict(arms=arms, contrasts=deltas)
    result = dict(contrasts=contrasts, iut_p=iut, town_loo=loo, per_scenario_type=breakdown,
                  statistical_procedure=procedure, sampling_unit="family" if family_map is not None else "route",
                  family_assignments=families)
    if extended:
        result.update(two_way_iut_p=two_way_iut, scenario_loo=scenario_loo)
    return result


def extended_statistics(per_arm, family_map=None, B=4000, seed=419):
    return paired_evaluation(per_arm, family_map, B, seed, extended=True)


def _ledger_audit(records, max_infra_retries, **options):
    audit = validate_attempt_ledger(records, max_infra_retries, **options)
    by_arm = defaultdict(list)
    for row in audit["attempts"]:
        by_arm[row["arm"]].append(row)
    audit["acquisition"] = check_comparable_acquisition(by_arm)
    return audit


def _check_identity(record, arm, rid):
    if (record.get("arm", arm) != arm or record.get("arm_name", arm) != arm
            or _route_id(record.get("route_id", rid)) != rid):
        raise ValueError(f"wrong arm or route identity on {arm}/{rid}")


def _matches(record, raw_digest, attempt, field):
    expected = attempt[field]
    return (record.get("attempt_uid", attempt["attempt_uid"]) == attempt["attempt_uid"]
            and (expected == raw_digest or expected == canonical_digest(record)))


def _results(directory, routes, attempts):
    arm, results = directory.name, {}
    for path in sorted(directory.glob("*.json")):
        raw = path.read_bytes()
        batch = _decode(raw)
        checkpoint = batch.get("_checkpoint", {})
        records = checkpoint.get("records")
        digest = sha256(raw).hexdigest()
        if records == [] and any(a["failure_class"] == "infra_crash" and a["result_digest"] == digest
                                 for group in attempts.values() for a in group):
            continue
        if not isinstance(records, list) or not records:
            raise ValueError(f"missing _checkpoint.records in {path}")
        finished = (batch.get("entry_status", "Finished") == "Finished"
                    and checkpoint.get("progress", [len(records)] * 2) == [len(records)] * 2)
        for record in records:
            rid = _route_id(record.get("route_id"))
            if rid not in routes:
                raise ValueError(f"unexpected route {rid} in {path}")
            _check_identity(record, arm, rid)
            failure = classify_failure(record.get("status"))
            if attempts:
                if not any(a["terminal_status"] == record["status"]
                           and _matches(record, digest, a, "result_digest") for a in attempts[rid]):
                    raise ValueError(f"result_digest or terminal_status mismatch on {arm}/{rid}")
                if failure == "infra_crash":
                    continue
            if not finished or failure == "infra_crash":
                raise ValueError(f"incomplete result on {arm}/{rid}")
            if rid in results:
                raise ValueError(f"duplicate scored route {arm}/{rid}")
            results[rid] = record
    if results.keys() != routes.keys():
        raise ValueError(f"missing results on {arm}: {sorted(routes.keys() - results.keys())}")
    return results


def _route_scores(record, strict_schema=False):
    """Match Bench2Drive external scoring, including its minimum-speed SR exception."""
    scores, events = record.get("scores"), record.get("infractions")
    if (not isinstance(scores, dict) or not isinstance(events, dict)
            or not all(isinstance(v, list) for v in events.values())):
        raise ValueError("invalid scores or infractions on " + str(record.get("route_id")))
    ds = _number(scores.get("score_composed"), "score_composed")
    rc = _number(scores.get("score_route"), "score_route")
    ip = _number(scores.get("score_penalty"), "score_penalty")
    if not (0 <= ds <= 100 and 0 <= rc <= 100 and 0 <= ip <= 1 and ds <= rc + 1e-6):
        raise ValueError(f"invalid score domain: DS={ds}, RC={rc}, IP={ip}")
    status = _text(record.get("status"), "status")
    if (strict_schema and status == "Completed"
            and any(INFRACTIONS[k] not in events for k in ("ped", "veh", "lay"))):
        raise ValueError("missing core collision infractions on completed route")
    counts = {key: len(events.get(field, [])) for key, field in INFRACTIONS.items()}
    if strict_schema or "outside_route_lanes" in events:
        counts["out"] = len(events.get("outside_route_lanes", []))
    tick_runtime = int(status == "Failed - TickRuntime")
    progress_failure = int(tick_runtime or any(counts[k] for k in ("blk", "tmo", "dev")))
    clean = not any(v for k, v in events.items() if k != "min_speed_infractions")
    return dict(status=status, DS=ds, SR=int(clean and classify_failure(status) == "none"),
                RC=rc, IP=ip, infractions=counts, tick_runtime=tick_runtime,
                progress_failure=progress_failure)


def _route_metadata(route, name, trace):
    # Usual sidecar suffixes include a town, the scenario type and a date.
    tokens = name.split("_rep0_", 1)[-1].split("_")
    town = route["town"] or trace.get("town") or next(
        (s for s in tokens if re.fullmatch(r"Town\d+(?:HD)?", s)), None)
    types = route["scenario_types"]
    if not types:
        scenario = trace.get("scenario_type") or next(
            (s for s in tokens if re.fullmatch(r"[A-Z][a-zA-Z0-9]+", s)
             and not s.startswith(("Town", "RouteScenario", "Weather"))), None)
        types = [scenario] if scenario else []
    return dict(town=town, scenario_types=types)


def _pool(rows, plans):
    totals = {key: sum(row[key] for row in rows) for key in
              ("total_steps", "override_steps", "preventive_steps", "pulse_steps",
               "tick_runtime", "progress_failure")}
    scores = _scores(rows)
    if any("out" in row["infractions"] for row in rows):
        scores["infractions"]["out"] = sum(row["infractions"].get("out", 0) for row in rows)
    stages = nested = None
    if all(row["opportunity_chain"] is not None for row in rows):
        stages = {k: sum(row["opportunity_chain"][k] for row in rows) for k in STAGES}
        nested = {k: sum(row["opportunity_funnel_nested"][k] for row in rows) for k in FUNNEL_STAGES}
    n = totals["total_steps"]
    return dict(**scores, **totals, override_rate=totals["override_steps"] / n,
                opportunity_chain=stages, opportunity_funnel_nested=nested, **_timings(plans, n))


def _registered_config_digests(config):
    if "config_digest" in config:
        return (config["config_digest"],)
    # The live agents tag binary64 values and arrays. Registration JSON uses
    # plain numbers and arrays. Both digests here bind the same config object.
    return canonical_digest(config), agent_config_digest(config)


def _summarize_arm(root, arm, routes, ledger, logs, event_types, registered_config=None):
    strict_schema = registered_config is not None
    if strict_schema:
        registered_digests = _registered_config_digests(registered_config)
    attempts = defaultdict(list)
    if ledger:
        for attempt in ledger["attempts"]:
            if attempt["arm"] == arm:
                attempts[attempt["route_id"]].append(attempt)
    results = _results(root / "results" / arm, routes, attempts)
    names = {}
    for rid, record in results.items():
        if "save_name" in record:
            name = _text(record["save_name"], "save_name")
            if name in names:
                raise ValueError(f"duplicate save_name {name}")
            names[name] = rid

    rows, plans, evidence, extras = {}, [], [], []
    crash_traces = set()
    for path in sorted((root / "telemetry" / arm).glob("*_telemetry.json")):
        raw = path.read_bytes()
        trace = _decode(raw)
        name = path.name[:-len("_telemetry.json")]
        if trace.get("save_name", name) != name:
            raise ValueError(f"wrong save_name in {path}")
        match = re.fullmatch(r"RouteScenario_(.+?)_rep0(?:_.*)?", name)
        rid = _route_id(names.get(name, trace.get("route_id", match[1] if match else None)))
        if rid not in routes or (match and match[1] != rid):
            raise ValueError(f"wrong route in {path}")
        _check_identity(trace, arm, rid)
        record = results[rid]
        selected = record.get("save_name", name) == name
        crash = False
        if ledger:
            digest = sha256(raw).hexdigest()
            matched = [a for a in attempts[rid] if _matches(trace, digest, a, "telemetry_digest")]
            if not matched:
                raise ValueError(f"telemetry_digest mismatch on {arm}/{rid}")
            if strict_schema and len(matched) != 1:
                raise ValueError(f"ambiguous telemetry attempt on {arm}/{rid}")
            crash = all(a["failure_class"] == "infra_crash" for a in matched)
            if crash:
                crash_traces.update(a["attempt_uid"] for a in matched)
            selected = selected and any(a["attempt_uid"] == ledger["selected"][arm][rid] for a in matched)

        # A simulator crash can flush a zero-tick sidecar before the first command.
        # Always validate the file, including traces excluded from the pooled metrics.
        legacy = ("_V5_" in arm or arm == "B0_emg") and trace.get("schema") in (None, "hc-ipc/1")
        try:
            metrics, samples = _telemetry(trace, legacy, allow_empty=crash)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if not selected:
            extras.append(name)
            continue
        if rid in rows:
            raise ValueError(f"duplicate scored telemetry for {arm}/{rid}")
        if strict_schema:
            observed = trace.get("config_digest")
            if not isinstance(observed, str) or not observed.strip() or observed not in registered_digests:
                raise ValueError(f"registered arm config_digest mismatch on {arm}/{rid}")
            # The first scored route fixes the encoding for the whole arm.
            registered_digests = (observed,)
        rows[rid] = dict(route_id=rid, save_name=name, **_route_metadata(routes[rid], name, trace),
                         **_route_scores(record, strict_schema=strict_schema), **metrics)
        plans.extend(samples)
        evidence.append(_scenario_row(arm, rid, routes[rid]["scenario_types"], dict(record, telemetry=trace),
                                      _log_for(logs, arm, rid), event_types.get((arm, rid), ())))
    if rows.keys() != routes.keys():
        raise ValueError(f"missing selected telemetry on {arm}: {sorted(routes.keys() - rows.keys())}")
    if ledger and (strict_schema or ledger["reconciliation"]["dispatch_verified"]):
        crashes = {a["attempt_uid"] for group in attempts.values() for a in group
                   if a["failure_class"] == "infra_crash"}
        missing = crashes - crash_traces - set(ledger["reconciliation"]["tombstones"])
        if missing:
            raise ValueError(f"missing crash telemetry or tombstone for {sorted(missing)}")
    return dict(per_route=rows, unscored_telemetry=extras, **_pool(list(rows.values()), plans)), evidence


def _check_registered_acquisition(manifest, arms, ledger, B, seed):
    if set(arms) != set(manifest["arm_configs"]):
        raise ValueError("observed arms do not match registered arms")
    if not ledger or not ledger["complete"] or not ledger["acquisition"]["comparable"]:
        raise ValueError("registered campaign requires a complete, comparable attempt ledger")
    if ledger["max_infra_retries"] != manifest["max_infra_retries"]:
        raise ValueError("registered max_infra_retries mismatch")
    order = _registered_order(manifest)
    if any(observed != order for observed in ledger["acquisition"]["route_order"].values()):
        raise ValueError("registered route_order_manifest mismatch")
    schedule = manifest["schedule"]
    if isinstance(schedule, dict) and "shard" in schedule:
        if any(a["shard"] != schedule["shard"] for a in ledger["attempts"]):
            raise ValueError("registered schedule shard mismatch")
    observed_seeds = {a["seed"] for a in ledger["attempts"]}
    if observed_seeds != {manifest["seeds"]["traffic_manager_seed"]}:
        raise ValueError("registered traffic_manager_seed mismatch")
    observed_renderers = {a["renderer_digest"] for a in ledger["attempts"]}
    if observed_renderers != {_registered_renderer(manifest)}:
        raise ValueError("registered renderer_digest mismatch")
    if (B, seed) != (manifest["analysis"]["B"], manifest["analysis"]["seed"]):
        raise ValueError("registered analysis B or seed mismatch")


def _sensitivity_contrasts(per_arm, paired, keep, B, seed):
    contrasts = {}
    if not keep:
        return contrasts
    for name in PRIMARY_CONTRASTS:
        pair = paired["contrasts"][name]
        a, b = pair["left"], pair["right"]
        contrasts[name] = dict(left=a, right=b)
        for metric in ("DS", "SR"):
            if len(keep) == len(per_arm[a]):
                stats = pair[metric]
            else:
                diff = {rid: per_arm[a][rid][metric] - per_arm[b][rid][metric] for rid in keep}
                stats = paired_cluster_bootstrap(diff, paired["family_assignments"], B, seed,
                                                 extended="two_way_iut_p" in paired)
            contrasts[name][metric] = {k: v for k, v in stats.items() if k != "p_holm"}
    return contrasts


def _common_constructed_sensitivity(per_arm, scenarios, paired, B, seed):
    """Require affirmative evidence in every primary arm. Report log-only exclusions separately."""
    primary = next(group for group in TRACK_ARMS.values() if group[-1] in per_arm)
    if not set(primary) <= set(per_arm):
        return dict(available=False, reason="missing primary arms", contrasts={})
    rows = {(r["arm"], r["route_id"]): r for r in scenarios["rows"]}
    routes = per_arm[primary[0]]
    positive, no_removal = [], []
    for rid in sorted(routes):
        evidence = [rows[arm, rid] for arm in primary]
        if all(r["scenario_removed_on_setup_failure"] is False for r in evidence):
            no_removal.append(rid)
            if all(r["scenario_constructed"] is True and r["construction_unknown"] is False for r in evidence):
                positive.append(rid)
    contrasts = _sensitivity_contrasts(per_arm, paired, positive, B, seed)
    legacy = contrasts if positive == no_removal else _sensitivity_contrasts(per_arm, paired, no_removal, B, seed)
    return dict(available=bool(positive), n_routes=len(positive), route_ids=positive,
                excluded_route_ids=sorted(set(routes) - set(positive)), contrasts=contrasts,
                common_positively_constructed_routes=positive,
                common_positively_constructed_route_count=len(positive),
                common_no_setup_removal_routes=no_removal,
                common_no_setup_removal_route_count=len(no_removal),
                common_no_setup_removal_contrasts=legacy)


def summarize_campaign(campaign_dir, route_xml_path, family_map=None, *, attempt_records=None,
                       max_infra_retries=None, log_texts_by_route=None, B=4000, seed=419,
                       registration_manifest=None, extended=False, dispatch_records=None,
                       tombstones=None, scenario_events=None, predecessor_receipt=None):
    """Score complete, strictly matched B0 or VAD arms. Never drop an unmatched route."""
    root = Path(campaign_dir)
    raw = Path(route_xml_path).read_bytes()
    xml_digest = sha256(raw).hexdigest()
    routes = _parse_routes(raw)
    registered = registration_manifest is not None
    receipt = None
    if registered:
        manifest = _read_registration_v2(registration_manifest)
        receipt = _preflight(manifest, xml_digest, routes, family_map, predecessor_receipt)
    if max_infra_retries is None:
        max_infra_retries = manifest["max_infra_retries"] if registered else 1
    arms = sorted(d.name for d in (root / "results").iterdir() if d.is_dir())
    telemetry_arms = {d.name for d in (root / "telemetry").iterdir() if d.is_dir()}
    if not arms or set(arms) != telemetry_arms:
        raise ValueError("unmatched results and telemetry arm directories")
    ledger = None
    if attempt_records is not None:
        ledger = _ledger_audit(attempt_records, max_infra_retries, strict_one_indexed=registered,
                               dispatch_records=dispatch_records, tombstones=tombstones)
        if (not ledger["complete"] or set(ledger["selected"]) != set(arms)
                or any(selected.keys() != routes.keys() for selected in ledger["selected"].values())):
            raise ValueError("attempt ledger does not cover the complete campaign")
    elif dispatch_records is not None or tombstones is not None:
        raise ValueError("dispatch and tombstone reconciliation requires attempt records")
    if registered:
        if (dispatch_records is None or not ledger
                or ledger["reconciliation"]["dispatch_verified"] is not True):
            raise ValueError("prospective /2 authorization requires verified dispatch_records")
        _check_registered_acquisition(manifest, arms, ledger, B, seed)
    instances = validate_scenario_events(scenario_events) if scenario_events is not None else []
    event_types = _scored_event_types(instances, arms, routes, ledger)
    summaries, scenarios = {}, []
    for arm in arms:
        config = manifest["arm_configs"][arm] if registered else None
        summary, evidence = _summarize_arm(root, arm, routes, ledger, log_texts_by_route or {},
                                           event_types, config)
        summaries[arm] = summary
        scenarios.extend(evidence)
    audit = _scenario_report(scenarios)
    if scenario_events is not None:
        audit["instances"] = instances
    per_arm = {arm: summary["per_route"] for arm, summary in summaries.items()}
    paired = paired_evaluation(per_arm, family_map, B, seed, extended=extended or registered)
    sensitivity = _common_constructed_sensitivity(per_arm, audit, paired, B, seed)
    report = dict(protocol=PROTOCOL_V2 if registered else PROTOCOL, route_xml_sha256=xml_digest,
                  attempt_ledger=ledger, attempt_selection_verified=ledger is not None,
                  prospective_authorized=registered, scenario_audit=audit, arms=summaries,
                  common_constructed_sensitivity=sensitivity, **paired)
    if registered:
        report["preflight_receipt"] = dict(receipt)
        report["statistical_procedure"]["fallback_unit"] = None
    return report


def _table(lines, headers, rows):
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    lines.append("")


def _ledger_markdown(lines, audit):
    if audit is None:
        lines.append("No attempt ledger supplied. First-attempt selection and acquisition are unverified.")
        return
    acquisition = audit["acquisition"]
    lines.extend([f"Campaign {audit['campaign_uid']} has {len(audit['attempts'])} attempts, "
                  f"{len(audit['infra_crashes'])} crashes, {len(audit['recovered'])} recoveries "
                  f"and {len(audit['unscored'])} unscored routes.",
                  "", "Acquisition checks " + ("passed." if acquisition["comparable"] else "failed.")])
    lines.extend("- " + issue for issue in acquisition["issues"])


def markdown_report(report):
    """Concise companion to the full machine-readable evidence."""
    if "manifest_sha256" in report:
        lines = ["# Bench2Drive V6 registration", "", report["protocol"], "",
                 "Manifest SHA-256 " + report["manifest_sha256"]]
        _table(lines, ("Field", "Registered value"),
               ((key, _canonical(value).decode("utf-8")) for key, value in report.items()
                if key not in ("manifest_sha256", "protocol")))
    elif "arms" not in report:
        lines = ["# Attempt verification", ""]
        _ledger_markdown(lines, report)
        _table(lines, ("Arm", "Route", "Ordinal", "Attempt", "Terminal status", "Class", "Scored"),
               ((r["arm"], r["route_id"], r["attempt_ordinal"], r["attempt_uid"],
                 r["terminal_status"], r["failure_class"],
                 report["selected"].get(r["arm"], {}).get(r["route_id"]) == r["attempt_uid"])
                for r in report["attempts"]))
    else:
        lines = ["# Bench2Drive V6 evaluation", ""]
        lines.append("Prospective authorization " + ("verified." if report.get("prospective_authorized")
                                                      else "absent. Descriptive results only."))
        if report.get("preflight_receipt"):
            lines.append("Preflight SHA-256 " + report["preflight_receipt"]["receipt_sha256"])
        _ledger_markdown(lines, report["attempt_ledger"])
        arms = report["arms"]
        fields = ("route_count",) + METRICS + ("mean_plan_ms", "p95_plan_ms", "override_rate",
                                              "preventive_steps", "pulse_steps", "tick_runtime", "progress_failure")
        lines.extend(["", "## Driving outcomes", "", "SR and override rate are fractions."])
        _table(lines, ("Arm",) + fields, ([a] + [row.get(k) for k in fields] for a, row in arms.items()))
        infraction_keys = tuple(INFRACTIONS) + ("out",)
        _table(lines, ("Arm",) + infraction_keys,
               ([a] + [row["infractions"].get(k) for k in infraction_keys] for a, row in arms.items()))
        procedure = report["statistical_procedure"]
        lines.extend(["## Paired differences", "",
                      f"Resampled by {report['sampling_unit']} with {procedure['B']} draws and seed "
                      f"{procedure['seed']}. Holm and IUT use one-sided p-values within each metric."])
        _table(lines, ("Contrast", "Metric", "Estimate", "95% low", "95% high", "p greater",
                       "p two-sided", "Holm p", "Town LOO min", "Town LOO max"),
               ((name, k, stats["estimate"], *stats["ci95"], stats["p_one_sided"],
                 stats["p_two_sided"], stats.get("p_holm"), loo.get("min"), loo.get("max"))
                for name, results in report["contrasts"].items() for k in METRICS
                for stats in [results[k]] for loo in [report["town_loo"].get(name, {}).get(k, {})]))
        _table(lines, ("Metric", "Two-way IUT p", "Three-way IUT p"),
               ((k, report.get("two_way_iut_p", {}).get(k), p) for k, p in report["iut_p"].items()))
        lines.append("## Common construction sensitivity")
        sensitivity = report.get("common_constructed_sensitivity", {})
        if "common_positively_constructed_route_count" in sensitivity:
            for label, count, contrasts in (
                ("Confirmed construction in all primary arms", sensitivity["common_positively_constructed_route_count"],
                 sensitivity["contrasts"]),
                ("No recorded setup removal in any primary arm", sensitivity["common_no_setup_removal_route_count"],
                 sensitivity["common_no_setup_removal_contrasts"]),
            ):
                lines.append(f"### {label} ({count} routes)")
                if contrasts:
                    _table(lines, ("Contrast", "DS difference", "SR difference"),
                           ((name, row["DS"]["estimate"], row["SR"]["estimate"])
                            for name, row in contrasts.items()))
        else:
            lines.append("Construction evidence is unavailable for the full set of primary arms.")
        lines.append("## Scenario construction")
        audit = report["scenario_audit"]["by_arm"]
        keys = tuple(next(iter(audit.values())))
        _table(lines, ("Arm",) + keys, ([a] + [counts[k] for k in keys] for a, counts in audit.items()))
        lines.append("## Opportunity counts")
        _table(lines, ("Stage",) + tuple(arms),
               ([k] + [(row["opportunity_chain"] or {}).get(k) for row in arms.values()] for k in STAGES))
        lines.append("## Nested opportunity funnel")
        _table(lines, ("Stage",) + tuple(arms),
               ([k] + [(row.get("opportunity_funnel_nested") or {}).get(k) for row in arms.values()]
                for k in FUNNEL_STAGES))
        lines.append("## Outcomes by scenario type")
        _table(lines, ("Scenario", "Arm", "Routes") + METRICS,
               ([s, a, row["route_count"]] + [row[k] for k in METRICS]
                for s, subset in report["per_scenario_type"].items() for a, row in subset["arms"].items()))
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("summarize", aliases=["evaluate-dev", "summarize-campaign"],
                                help="evaluate a complete campaign")
    score.add_argument("--campaign-dir", required=True, type=Path)
    score.add_argument("--route-xml", required=True, type=Path)
    score.add_argument("--family-map", "--families", type=Path, help="JSON route-to-family assignments")
    score.add_argument("--logs", type=Path, help="JSON logs keyed by arm then route ID")
    score.add_argument("--attempts", type=Path, help="attempt ledger JSONL")
    score.add_argument("--registration-manifest", type=Path, help="require a matching /2 child registration")
    score.add_argument("--predecessor-receipt", type=Path, help="completed Lockbox evaluation for official_220")
    score.add_argument("--extended", action="store_true", help="include extended paired statistics")
    score.add_argument("--scenario-events", type=Path, help="scenario lifecycle JSONL")
    score.add_argument("--bootstrap-samples", "--B", type=int, default=4000)
    score.add_argument("--seed", type=int, default=419)
    verify = commands.add_parser("verify-attempts", help="validate a JSONL ledger")
    verify.add_argument("ledger", type=Path)
    verify.add_argument("--strict-one-indexed", action="store_true")
    register = commands.add_parser("build-registration", help="pin a prospective protocol")
    register.add_argument("config", type=Path, help="JSON object of registration builder arguments")
    register.add_argument("--v2", action="store_true", help="build a common parent or track/stage child")
    for command in (score, verify):
        command.add_argument("--max-infra-retries", type=int, default=1 if command is verify else None)
        command.add_argument("--dispatch-records", type=Path, help="dispatch JSONL")
        command.add_argument("--tombstones", type=Path, help="hc-tombstone/1 JSONL")
    for command in (score, verify, register):
        command.add_argument("--json-out", "--output-json", type=Path, help="default stdout")
        command.add_argument("--markdown-out", "--output-md", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build-registration":
            builder = build_prospective_registration_v2 if args.v2 else build_prospective_registration
            result = builder(**_decode(args.config.read_bytes()))
        elif args.command == "verify-attempts":
            result = _ledger_audit(read_attempt_ledger(args.ledger), args.max_infra_retries,
                                   strict_one_indexed=args.strict_one_indexed,
                                   dispatch_records=_read_jsonl(args.dispatch_records) if args.dispatch_records else None,
                                   tombstones=_read_jsonl(args.tombstones) if args.tombstones else None)
        else:
            result = summarize_campaign(
                args.campaign_dir, args.route_xml,
                family_map=_decode(args.family_map.read_bytes()) if args.family_map else None,
                attempt_records=read_attempt_ledger(args.attempts) if args.attempts else None,
                registration_manifest=args.registration_manifest, extended=args.extended,
                predecessor_receipt=args.predecessor_receipt,
                dispatch_records=_read_jsonl(args.dispatch_records) if args.dispatch_records else None,
                tombstones=_read_jsonl(args.tombstones) if args.tombstones else None,
                scenario_events=_read_jsonl(args.scenario_events) if args.scenario_events else None,
                log_texts_by_route=_decode(args.logs.read_bytes()) if args.logs else None,
                max_infra_retries=args.max_infra_retries, B=args.bootstrap_samples, seed=args.seed)
        output = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        if args.json_out:
            args.json_out.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
        if args.markdown_out:
            args.markdown_out.write_text(markdown_report(result), encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
