"""Prospective Bench2Drive V6 registration, evidence audits and paired estimates.

Run from Hegel Machine with PYTHONPATH=src:scripts. For example,

    python3 scripts/hegel_contingency/b2d_v6_prospective_eval.py summarize \
        --campaign-dir RUN --route-xml routes.xml --family-map families.json \
        --json-out report.json --markdown-out report.md

The optional --attempts JSONL is in acquisition order. Pin result_digest to
the canonical record or the checkpoint file, and telemetry_digest to the
sidecar file or its canonical JSON. Without a ledger, scores are descriptive
and no first-attempt or acquisition claim is made. No simulator is needed.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean
from typing import Optional, Union
import xml.etree.ElementTree as ET

from hegel_contingency.v6 import OPPORTUNITY_STAGES, PREPARATION_STAGES


PROTOCOL = "bench2drive-v6-prospective/1"
PRIMARY_ARMS = ("VAD", "VAD_V6_emg", "VAD_V6_full", "VAD_V5_full")
PRIMARY_CONTRASTS = {
    "Delta_1": ("VAD_V6_full", "VAD"),
    "Delta_2": ("VAD_V6_full", "VAD_V6_emg"),
    "Delta_3": ("VAD_V6_emg", "VAD"),
}
STAGES = OPPORTUNITY_STAGES + PREPARATION_STAGES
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
    telemetry_digest: str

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
        for name in ("renderer_digest", "result_digest", "telemetry_digest"):
            _digest(getattr(self, name), name)
        if self.failure_class != classify_failure(self.terminal_status):
            raise ValueError("failure_class contradicts terminal_status for " + self.attempt_uid)


def _attempt(row):
    if isinstance(row, AttemptRecord):
        return row
    try:
        return AttemptRecord(**row)
    except TypeError as exc:
        raise ValueError("invalid attempt fields: " + str(exc)) from exc


def validate_attempt_ledger(records, max_infra_retries=1):
    """Validate the entire history before releasing any selection."""
    _count(max_infra_retries, "max_infra_retries")
    if isinstance(records, (str, Path)):
        records = read_attempt_ledger(records)
    attempts = [_attempt(r) for r in records]
    if len({r.campaign_uid for r in attempts}) != 1:
        raise ValueError("expected exactly one campaign_uid")
    if len({r.attempt_uid for r in attempts}) != len(attempts):
        raise ValueError("duplicate attempt_uid")
    groups = defaultdict(list)
    for record in attempts:
        groups[record.arm, record.route_id].append(record)
    selected, crashes, recovered, unscored = {}, [], [], []
    for (arm, rid), group in groups.items():
        group.sort(key=lambda r: r.attempt_ordinal)
        start = group[0].attempt_ordinal
        if start > 1 or any(r.attempt_ordinal != start + i for i, r in enumerate(group)):
            raise ValueError(f"duplicate or missing attempt_ordinal on {arm}/{rid}")
        chosen = None
        for record in group:
            if chosen is not None:
                raise ValueError(f"retry after first valid scored attempt {chosen.attempt_uid} "
                                 f"({chosen.failure_class}) on {arm}/{rid}")
            if record.failure_class == "infra_crash":
                crashes.append(record.attempt_uid)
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
                infra_crashes=crashes, recovered=recovered, unscored=unscored, complete=not unscored)


def read_attempt_ledger(path):
    with Path(path).open(encoding="utf-8") as source:
        return tuple(_attempt(_decode(line)) for line in source if line.strip())


def write_attempt_ledger(path, records, max_infra_retries=1):
    """Create a validated JSONL snapshot exclusively. Never replace evidence."""
    audit = validate_attempt_ledger(records, max_infra_retries)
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


def _routes(path):
    routes = {}
    for route in ET.parse(path).iter("route"):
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
    r"couldn['’]t find|scenario setup failed|scenario .+? (?:will be|was) removed|"
    r"(?:skipping|ignoring) scenario .*(?:exception|fail|error)|"
    r"scenario .*(?:could not be initialized|failed to initialize)", re.I)
_CONSTRUCTED = re.compile(r"scenario (?:constructed|initialized|setup succeeded)|"
                          r"successfully (?:initialized|constructed) scenario", re.I)
_TRIGGERED = re.compile(r"\b(?:scenario triggered|trigger reached)\b", re.I)
_NOT_TRIGGERED = re.compile(r"\b(?:trigger (?:was )?not reached|before (?:the )?trigger)\b", re.I)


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
    for item in _scenario_evidence(record):
        status = str(item.get("scenario_status", "")).lower().replace("_", " ")
        removed |= (item.get("scenario_removed_on_setup_failure") is True
                    or status in ("setup failed", "removed", "initialization failed"))
        built |= (item.get("scenario_constructed") is True
                  or status in ("initialized", "constructed", "waiting", "ready"))
        absent |= item.get("scenario_constructed") is False
        reached |= (item.get("trigger_reached") is True
                    or status in ("triggered", "running", "active", "success", "completed"))
        before |= (item.get("trigger_reached") is False or item.get("route_ended_before_trigger") is True
                   or status in ("not triggered", "not started", "waiting", "not reached"))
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


def _scenario_row(arm, rid, requested, record, log):
    flags = _scenario_flags(record, log)
    status = record.get("status", record.get("terminal_status"))
    failure = record.get("failure_class")
    if status and not flags["scenario_removed_on_setup_failure"]:
        failure = classify_failure(status)
    flags["route_ended_before_trigger"] = (
        bool(requested) and failure == "driving_failure" and flags["trigger_reached"] is False
        and (flags["scenario_constructed"] or flags["construction_unknown"]))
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
        if row.get("overlay_override") is not changed:
            raise ValueError(f"overlay_override disagrees with controls at step {i}")
        overrides += changed
        if row.get("plan_ms") is not None:
            plan = _number(row["plan_ms"], "plan_ms")
            if plan < 0:
                raise ValueError("negative plan_ms")
            plans.append(plan)
        if legacy or "selected_contract_id" not in row:
            preventive += str(row.get("arbitration_reason", "")).startswith("preventive_contract:")
        else:
            preventive += row["selected_contract_id"] is not None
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
                opportunity_chain=None if legacy else stages, **_timings(plans, len(steps))), plans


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


def paired_cluster_bootstrap(differences, family_map=None, B=4000, seed=419):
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
    return dict(estimate=fmean(differences.values()), n_routes=len(differences), n_clusters=len(units),
                ci95=[_quantile(replicates, p) for p in (.025, .975)], p_one_sided=lower,
                p_two_sided=min(1., 2 * min(lower, upper)))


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


def _leave_one_out(diff, towns):
    values = {}
    if all(towns.values()):
        for town in sorted(set(towns.values())):
            retained = [value for rid, value in diff.items() if towns[rid] != town]
            if retained:
                values[town] = fmean(retained)
    return dict(by_town=values, min=min(values.values(), default=None),
                max=max(values.values(), default=None))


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


def paired_evaluation(per_arm, family_map=None, B=4000, seed=419):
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
    contrasts, loo, iut = {}, {}, {}
    for name, (left, right) in pairs.items():
        contrasts[name] = dict(left=left, right=right)
        if name in PRIMARY_CONTRASTS:
            loo[name] = {}
        for metric in METRICS:
            diff = {rid: per_arm[left][rid][metric] - per_arm[right][rid][metric] for rid in routes}
            contrasts[name][metric] = paired_cluster_bootstrap(diff, families, B, seed)
            if name in loo:
                loo[name][metric] = _leave_one_out(diff, towns)
    if PRIMARY_CONTRASTS.keys() <= contrasts.keys():
        for metric in METRICS:
            raw = {name: contrasts[name][metric]["p_one_sided"] for name in PRIMARY_CONTRASTS}
            iut[metric] = max(raw.values())
            for name, adjusted in holm_adjust(raw).items():
                contrasts[name][metric]["p_holm"] = adjusted

    by_type = defaultdict(list)
    for rid in routes:
        for scenario in sorted(set(reference[rid].get("scenario_types") or ["unknown"])):
            by_type[scenario].append(rid)
    breakdown = {}
    for scenario, ids in by_type.items():
        arms = {arm: _scores([rows[rid] for rid in ids]) for arm, rows in per_arm.items()}
        deltas = {name: {k: arms[a][k] - arms[b][k] for k in METRICS} for name, (a, b) in pairs.items()}
        breakdown[scenario] = dict(arms=arms, contrasts=deltas)
    return dict(contrasts=contrasts, iut_p=iut, town_loo=loo, per_scenario_type=breakdown,
                statistical_procedure=procedure, sampling_unit="family" if family_map is not None else "route",
                family_assignments=families)


def _ledger_audit(records, max_infra_retries):
    audit = validate_attempt_ledger(records, max_infra_retries)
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


def _route_scores(record):
    """Match Bench2Drive external scoring, including its minimum-speed SR exception."""
    scores, events = record.get("scores"), record.get("infractions")
    if (not isinstance(scores, dict) or not isinstance(events, dict)
            or not all(isinstance(v, list) for v in events.values())):
        raise ValueError("invalid scores or infractions on " + str(record["route_id"]))
    clean = not any(v for k, v in events.items() if k != "min_speed_infractions")
    return dict(status=record["status"], DS=_number(scores.get("score_composed"), "score_composed"),
                SR=int(clean and classify_failure(record["status"]) == "none"),
                RC=_number(scores.get("score_route"), "score_route"),
                IP=_number(scores.get("score_penalty"), "score_penalty"),
                infractions={key: len(events.get(field, [])) for key, field in INFRACTIONS.items()})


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
              ("total_steps", "override_steps", "preventive_steps", "pulse_steps")}
    stages = None
    if all(row["opportunity_chain"] is not None for row in rows):
        stages = {k: sum(row["opportunity_chain"][k] for row in rows) for k in STAGES}
    n = totals["total_steps"]
    return dict(**_scores(rows), **totals, override_rate=totals["override_steps"] / n,
                opportunity_chain=stages, **_timings(plans, n))


def _summarize_arm(root, arm, routes, ledger, logs):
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
            crash = all(a["failure_class"] == "infra_crash" for a in matched)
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
        rows[rid] = dict(route_id=rid, save_name=name, **_route_metadata(routes[rid], name, trace),
                         **_route_scores(record), **metrics)
        plans.extend(samples)
        evidence.append(_scenario_row(arm, rid, routes[rid]["scenario_types"], dict(record, telemetry=trace),
                                      _log_for(logs, arm, rid)))
    if rows.keys() != routes.keys():
        raise ValueError(f"missing selected telemetry on {arm}: {sorted(routes.keys() - rows.keys())}")
    return dict(per_route=rows, unscored_telemetry=extras, **_pool(list(rows.values()), plans)), evidence


def summarize_campaign(campaign_dir, route_xml_path, family_map=None, *, attempt_records=None,
                       max_infra_retries=1, log_texts_by_route=None, B=4000, seed=419):
    """Score complete, strictly matched B0 or VAD arms. Never drop an unmatched route."""
    root = Path(campaign_dir)
    routes = _routes(route_xml_path)
    arms = sorted(d.name for d in (root / "results").iterdir() if d.is_dir())
    telemetry_arms = {d.name for d in (root / "telemetry").iterdir() if d.is_dir()}
    if not arms or set(arms) != telemetry_arms:
        raise ValueError("unmatched results and telemetry arm directories")
    ledger = None
    if attempt_records is not None:
        ledger = _ledger_audit(attempt_records, max_infra_retries)
        if (not ledger["complete"] or set(ledger["selected"]) != set(arms)
                or any(selected.keys() != routes.keys() for selected in ledger["selected"].values())):
            raise ValueError("attempt ledger does not cover the complete campaign")
    summaries, scenarios = {}, []
    for arm in arms:
        summary, evidence = _summarize_arm(root, arm, routes, ledger, log_texts_by_route or {})
        summaries[arm] = summary
        scenarios.extend(evidence)
    paired = paired_evaluation({arm: summary["per_route"] for arm, summary in summaries.items()},
                               family_map, B, seed)
    return dict(protocol=PROTOCOL, route_xml_sha256=sha256(Path(route_xml_path).read_bytes()).hexdigest(),
                attempt_ledger=ledger, attempt_selection_verified=ledger is not None,
                scenario_audit=_scenario_report(scenarios), arms=summaries, **paired)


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
        _ledger_markdown(lines, report["attempt_ledger"])
        arms = report["arms"]
        fields = ("route_count",) + METRICS + ("mean_plan_ms", "p95_plan_ms", "override_rate",
                                              "preventive_steps", "pulse_steps")
        lines.extend(["", "## Driving outcomes", "", "SR and override rate are fractions."])
        _table(lines, ("Arm",) + fields, ([a] + [row[k] for k in fields] for a, row in arms.items()))
        _table(lines, ("Arm",) + tuple(INFRACTIONS),
               ([a] + [row["infractions"][k] for k in INFRACTIONS] for a, row in arms.items()))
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
        _table(lines, ("Metric", "IUT p"), report["iut_p"].items())
        lines.append("## Scenario construction")
        audit = report["scenario_audit"]["by_arm"]
        keys = tuple(next(iter(audit.values())))
        _table(lines, ("Arm",) + keys, ([a] + [counts[k] for k in keys] for a, counts in audit.items()))
        lines.append("## Opportunity counts")
        _table(lines, ("Stage",) + tuple(arms),
               ([k] + [(row["opportunity_chain"] or {}).get(k) for row in arms.values()] for k in STAGES))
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
    score.add_argument("--bootstrap-samples", "--B", type=int, default=4000)
    score.add_argument("--seed", type=int, default=419)
    verify = commands.add_parser("verify-attempts", help="validate a JSONL ledger")
    verify.add_argument("ledger", type=Path)
    register = commands.add_parser("build-registration", help="pin a prospective protocol")
    register.add_argument("config", type=Path, help="JSON object of build_prospective_registration arguments")
    for command in (score, verify):
        command.add_argument("--max-infra-retries", type=int, default=1)
    for command in (score, verify, register):
        command.add_argument("--json-out", "--output-json", type=Path, help="default stdout")
        command.add_argument("--markdown-out", "--output-md", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build-registration":
            result = build_prospective_registration(**_decode(args.config.read_bytes()))
        elif args.command == "verify-attempts":
            result = _ledger_audit(read_attempt_ledger(args.ledger), args.max_infra_retries)
        else:
            result = summarize_campaign(
                args.campaign_dir, args.route_xml,
                family_map=_decode(args.family_map.read_bytes()) if args.family_map else None,
                attempt_records=read_attempt_ledger(args.attempts) if args.attempts else None,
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
