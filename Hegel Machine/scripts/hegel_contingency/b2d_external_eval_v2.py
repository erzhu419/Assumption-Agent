"""Read-only Bench2Drive ability reconciliation and registered sensor-track scoring.

The Traffic_Signs rule follows Thinklab-SJTU/Bench2Drive at
c10a3a91aef3625852a9ea58c0f13ecb327dcbe5, tools/ability_benchmark.py
(SHA-256 5175baabc114e5afe537893ab1a39a69bbc42b451833195337f6bfd0c0380b51).
Scores and deltas are fractions, as in v1. CLI results go to stdout.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
import re
from statistics import fmean
import xml.etree.ElementTree as ET

if __package__:
    from . import b2d_external_eval as v1
else:
    import b2d_external_eval as v1


SCHEMA = "bench2drive-external-eval/2"
_WORKERS = {"VAD": None, "VAD_DISABLED": None, "VAD_B0_emg": "B0_emg", "VAD_V5_full": "HEGEL_TREE"}
_COMPLETED = {"Completed", "Perfect"}
_DRIVING_FAILURES = v1.VALID_ROUTE_STATUSES - _COMPLETED
_INFRA_FAILURES = {
    "Failed - Simulation crashed", "Failed - Agent couldn't be set up", "Failed - Agent crashed",
}
_PREVENTIVE = "preventive_contract:"


def score_ability_upstream(rows) -> dict:
    """Score v1-style per_route rows, with one vote per route on each eligible axis.

    A missing threshold matters only when it could change a vote. In that
    case use scenario success throughout the sign axis, without mixing rules
    across routes. An axis with no eligible routes has no score.
    """
    eligible, successes = Counter(), Counter()
    extra, missing = 0, []
    for rid, row in rows.items():
        scenario = next(iter(row["scenario_types"]), None)
        success = row["success"]
        if type(success) is not bool:
            raise ValueError(f"invalid success on route {rid}")
        for axis, scenarios in v1.ABILITY.items():
            if scenario in scenarios:
                eligible[axis] += 1
                successes[axis] += success
        if success or scenario not in v1.ABILITY["Traffic_Signs"]:
            continue
        violations = row["collision_breakdown"]
        if violations["stop_infraction"] or violations["red_light"]:
            continue
        threshold = row.get("junction_completion")
        if threshold is None:
            missing.append(rid)
        else:
            completion = v1._number(row["route_completion"], "route_completion")
            extra += completion / 100.0 > v1._number(threshold, "junction_completion")

    breakdown = dict(route_successes=successes["Traffic_Signs"], junction_extra_credits=0 if missing else extra,
                     eligible_total=eligible["Traffic_Signs"])
    successes["Traffic_Signs"] += breakdown["junction_extra_credits"]
    scores = {axis: successes[axis] / eligible[axis] if eligible[axis] else None for axis in v1.ABILITY}
    scores["mean"] = fmean(scores.values()) if None not in scores.values() else None
    return dict(ability_scores=scores, signs_breakdown=breakdown, missing_junction_route_ids=sorted(missing),
                traffic_signs_scoring="scenario_only" if missing else "scenario_and_junction",
                ability_scores_exact=not missing and scores["mean"] is not None)


def _driving_metrics(rows):
    """Rebuild the five v1 aggregates from the same route-level evidence."""
    def mean(key):
        return fmean(row[key] for row in rows.values()) if rows else None

    return dict(driving_score=mean("driving_score"), success_rate=mean("success"),
                route_completion=mean("route_completion"), infraction_penalty=mean("infraction_penalty"),
                collision_breakdown={k: sum(r["collision_breakdown"][k] for r in rows.values())
                                     for k in v1.INFRACTIONS} if rows else None)


def reconcile_v1_report(v1_report_path) -> dict:
    """Fail on any drift in DS, SR, RC, IP or the infraction totals, including signed zero."""
    report = v1._read(v1_report_path)
    rows = report["per_route"]
    if (not rows or report["route_count"] != len(rows)
            or any(r["route_id"] != rid for rid, r in rows.items())):
        raise ValueError("inconsistent v1 route IDs or route_count")
    for key, value in _driving_metrics(rows).items():
        if v1.canonical_digest(value) != v1.canonical_digest(report[key]):
            raise ValueError(f"v1 {key} disagrees with per_route evidence")
    result = score_ability_upstream(rows)
    scores = result.pop("ability_scores")
    keys = ("Traffic_Signs", "mean")
    original = {k: report["ability_scores"][k] for k in keys}
    corrected = {k: scores[k] for k in keys}
    delta = {k: corrected[k] - original[k] if None not in (corrected[k], original[k]) else None for k in keys}
    return dict(schema=SCHEMA, arm_name=report["arm_name"], route_count=len(rows),
                original=original, corrected=corrected, delta=delta, non_ability_metrics_verified=True, **result)


def _verify_telemetry(data, name, arm, entry):
    for key, expected in (("track", "B2D-N"), ("arm_name", arm), ("save_name", name),
                          ("config_digest", entry["config_digest"]),
                          ("perception_adapter_version", entry["perception_adapter_version"]),
                          ("perception_adapter_digest", entry["perception_adapter_digest"])):
        if data.get(key) != expected:
            raise ValueError(f"wrong {key} for {name}")
    summary = data.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError(f"malformed telemetry summary for {name}")
    ack = data.get("worker_ack")
    if summary.get("worker_ack", ack) != ack:
        raise ValueError(f"inconsistent worker_ack for {name}")
    worker = _WORKERS[arm]
    if worker is None:
        if ack is not None:
            raise ValueError(f"unexpected worker_ack for {name}")
        return
    if (not isinstance(ack, dict) or ack.get("ok") is not True or ack.get("arm") != worker
            or ack.get("schema") != "hc-ipc/1"
            or ack.get("settings_digest") != entry["settings_digest"]):
        raise ValueError(f"missing worker_ack or worker arm/settings_digest mismatch for {name}")
    if "tree_sha256" in entry and (ack.get("tree_sha256") != entry["tree_sha256"]
                                  or ack.get("tree_file_sha256", entry["tree_sha256"]) != entry["tree_sha256"]):
        raise ValueError(f"worker_ack tree_sha256 mismatch for {name}")


def _count(value, key):
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {key}")
    return value


class _ContractAudit:
    """Accumulate all distinct attempts, including partial traces from crashed runs."""

    def __init__(self):
        self.selected = Counter()
        self.recognized = Counter()
        self.ignored = Counter()
        self.totals = Counter()

    def add(self, data):
        steps = data.get("steps")
        if not isinstance(steps, list):
            raise ValueError("missing telemetry steps")
        counts = Counter(total_steps=len(steps))
        for i, step in enumerate(steps):
            if not isinstance(step, dict) or step.get("step", i) != i:
                raise ValueError("noncontiguous telemetry steps")
            reason, selected = step.get("arbitration_reason"), step.get("selected_contract_id")
            if not v1._text(reason) or (selected is not None and not v1._text(selected)):
                raise ValueError("invalid arbitration_reason or selected_contract_id")
            for key in ("overlay_override", "contract_mapped", "emergency_active", "trigger_activate",
                        "feedback_ok", "feedback_failed"):
                if key in step and type(step[key]) is not bool:
                    raise ValueError(f"invalid {key}")
            emergency = reason == "visible_emergency"
            if step.get("emergency_active", emergency) != emergency:
                raise ValueError("emergency_active disagrees with arbitration_reason")
            if not emergency and selected and step.get("phase") in ("PREPARING", "COMMITTED"):
                self.selected[selected] += 1
                if reason == "base" or step.get("contract_mapped") is False:
                    self.ignored[selected] += 1
                    counts["unmapped_contract_steps"] += 1
            if "u_base" not in step or "u_applied" not in step or "overlay_override" not in step:
                raise ValueError("missing telemetry controls or overlay_override")
            actual = step["u_base"] != step["u_applied"]
            override = step["overlay_override"]
            counts["actual_override_steps"] += actual
            counts["override_steps"] += override
            counts["emergency_steps"] += emergency
            if reason.startswith(_PREVENTIVE):
                contract = reason[len(_PREVENTIVE):]
                if not contract or selected is not None and selected != contract:
                    raise ValueError("preventive arbitration disagrees with selected_contract_id")
                self.recognized[contract] += 1
                counts["preventive_steps"] += 1
                counts["preventive_override_steps"] += override
            if "n_traffic_cone_raw" in step:
                counts["n_traffic_cone_raw"] += _count(step["n_traffic_cone_raw"], "n_traffic_cone_raw")
            counts["trigger_activate_steps"] += step.get("trigger_activate", False)
            failed = step.get("feedback_failed", False) or step.get("feedback_ok") is False
            counts["feedback_failures"] += _count(step.get("feedback_failures", int(failed)), "feedback_failures")

        summary = data.get("summary", {})
        for key in ("total_steps", "override_steps", "emergency_steps", "preventive_steps",
                    "preventive_override_steps", "unmapped_contract_steps", "trigger_activate_steps"):
            if key in summary and _count(summary[key], key) != counts[key]:
                raise ValueError(f"telemetry {key} disagrees with steps")
        if "n_traffic_cone_raw" in summary:
            cones = _count(summary["n_traffic_cone_raw"], "n_traffic_cone_raw")
            if counts.get("n_traffic_cone_raw", cones) != cones:
                raise ValueError("telemetry n_traffic_cone_raw disagrees with steps")
            counts["n_traffic_cone_raw"] = cones
        # A failure may have aborted before the next step could be logged.
        # A file-level count includes any failures already visible in the steps.
        failures = data.get("feedback_failures", summary.get("feedback_failures", counts["feedback_failures"]))
        if (_count(failures, "feedback_failures") < counts["feedback_failures"]
                or summary.get("feedback_failures", failures) != failures):
            raise ValueError("inconsistent feedback_failures")
        counts["feedback_failures"] = failures
        self.totals.update(counts)
        return counts

    def report(self):
        c = self.totals
        return dict(total_steps=c["total_steps"], worker_selected_preventive_by_id=dict(self.selected),
                    adapter_recognized_by_id=dict(self.recognized), unmapped_or_ignored_contracts=dict(self.ignored),
                    unmapped_yield_contracts={k: n for k, n in self.ignored.items() if k.endswith("/yield")},
                    emergency_arbitration_steps=c["emergency_steps"], actual_override_steps=c["actual_override_steps"],
                    preventive_override_steps=c["preventive_override_steps"], feedback_failures=c["feedback_failures"],
                    n_traffic_cone_raw_total=c.get("n_traffic_cone_raw"))


class _StepMetrics:
    """Pool final driving traces by step. Never impute an unmeasured sample."""

    def __init__(self):
        self.counts = Counter()
        self.samples = defaultdict(list)

    def add(self, row, steps, counts):
        if not steps:
            raise ValueError(f"missing telemetry steps on route {row['route_id']}")
        self.counts.update(counts)
        row["total_steps"] = len(steps)
        self.counts["trigger_samples"] += sum("trigger_activate" in s for s in steps)
        for key in ("speed_mps", "plan_ms", "step_ms", "vad_infer_ms"):
            values = [v1._number(s[key], key) for s in steps if s.get(key) is not None]
            self.samples[key].extend(values)
            if key == "speed_mps" and len(values) == len(steps):
                row["mean_speed_mps"] = fmean(values)

    def report(self):
        counts = self.counts
        n, overrides = counts["total_steps"], counts["override_steps"]
        plans = self.samples["plan_ms"]
        result = dict(total_steps=n, override_steps=overrides,
                      overlay_activation_rate=overrides / n if n else None,
                      emergency_rate=counts["emergency_steps"] / n if n else None,
                      trigger_rate=counts["trigger_activate_steps"] / n if n and counts["trigger_samples"] == n else None,
                      p95_plan_ms=sorted(plans)[ceil(.95 * n) - 1] if n and len(plans) == n else None)
        for key in ("speed_mps", "plan_ms", "step_ms", "vad_infer_ms"):
            values = self.samples[key]
            result["mean_" + key] = fmean(values) if n and len(values) == n else None
        return result


def _inputs(items):
    return (items,) if isinstance(items, (str, Path, dict)) else items or ()


def _attempt_records(attempt_logs):
    """Accept attempt dicts, JSON arrays, JSONL, or archived leaderboard checkpoints."""
    for item in _inputs(attempt_logs):
        if isinstance(item, (str, Path)):
            path = Path(item)
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".jsonl":
                yield from (v1.decode_msg(line) for line in text.splitlines() if line.strip())
                continue
            item = json.loads(text)
        if isinstance(item, list):
            yield from item
        elif "_checkpoint" in item:
            yield from item["_checkpoint"]["records"]
        elif "attempts" in item:
            yield from item["attempts"]
        else:
            yield item


def _route_id(raw, routes):
    match = re.fullmatch(r"RouteScenario_(.+)_rep0", str(raw))
    rid = match[1] if match else str(raw)
    if rid not in routes:
        raise ValueError(f"extra or invalid attempt route ID {raw}")
    return rid


def _index_results(result_jsons, routes, require_complete):
    """Like v1, but a preview can have zero records and still have crash evidence."""
    records, unfinished = {}, []
    for path in _inputs(result_jsons):
        shard = v1._read(path)
        checkpoint = shard.get("_checkpoint")
        batch = checkpoint.get("records") if isinstance(checkpoint, dict) else None
        if not isinstance(batch, list):
            raise ValueError(f"missing _checkpoint.records in {path}")
        if (shard.get("entry_status", "Finished") != "Finished"
                or "progress" in checkpoint and checkpoint["progress"] != [len(batch), len(batch)]):
            unfinished.append(str(path))
        for record in batch:
            if not isinstance(record, dict) or not v1._text(record.get("route_id")):
                raise ValueError("missing route ID")
            rid = _route_id(record["route_id"], routes)
            if rid in records:
                raise ValueError(f"duplicate route ID {rid}")
            status = record.get("status")
            if status not in v1.VALID_ROUTE_STATUSES and status not in _INFRA_FAILURES:
                raise ValueError(f"unknown route status {status!r} on route {rid}")
            if require_complete and status in _INFRA_FAILURES:
                raise ValueError(f"infrastructure failure on route {rid}")
            records[rid] = record
    missing = sorted(routes.keys() - records.keys())
    if require_complete and (missing or unfinished):
        raise ValueError(f"incomplete evaluation: missing route IDs {missing}, unfinished shards {unfinished}")
    return records, missing, unfinished


def _attempt_ledger(routes, records, attempts, attempt_logs, arm):
    statuses = {rid: record["status"] for rid, record in records.items()}
    logged, crashes = set(), set()
    for attempt in _attempt_records(attempt_logs):
        rid = _route_id(attempt["route_id"], routes)
        if attempt.get("arm_name", arm) != arm or attempt.get("track", "B2D-N") != "B2D-N":
            raise ValueError(f"wrong attempt identity on route {rid}")
        if "save_name" in attempt:
            v1._sidecar_name(attempt, rid)
        logged.add(rid)
        if attempt["status"] in _INFRA_FAILURES:
            crashes.add(rid)
    completed = {rid for rid, status in statuses.items() if status in _COMPLETED}
    failed = {rid for rid, status in statuses.items() if status in _DRIVING_FAILURES}
    infra = {rid for rid, status in statuses.items() if status in _INFRA_FAILURES}
    # A crash may be logged before any leaderboard record was written.
    infra.update(crashes - statuses.keys())
    recovered = {rid for rid, n in attempts.items() if n > 1} | (crashes & (completed | failed))
    return dict(attempted_routes=sorted(statuses.keys() | logged | attempts.keys()),
                completed_routes=sorted(completed), driving_failed_routes=sorted(failed),
                infrastructure_failed_routes=sorted(infra), recovered_routes=sorted(recovered),
                unavailable_routes=sorted(routes.keys() - statuses.keys() - infra),
                telemetry_attempts_by_route=dict(attempts), final_status_by_route=statuses)


def _missing_metrics(report, declared):
    reasons = {}
    for key in declared:
        if key not in report:
            reasons[key] = "requires a paired arm comparison"
        elif key == "ability_scores" and not report["ability_scores_exact"]:
            reasons[key] = "missing junction evidence or an empty ability axis"
        elif report[key] is None:
            if not report["route_count"]:
                reasons[key] = "no scored driving outcomes"
            elif key == "driving_smoothness":
                reasons[key] = "missing or insufficient metric frames"
            elif key == "driving_efficiency":
                reasons[key] = "no usable min_speed_infractions percentages"
            else:
                reasons[key] = "missing one or more telemetry samples"
    return reasons


def _add_route_evidence(row, data, name, metric_dir, junctions):
    rid = row["route_id"]
    for threshold in (data.get("junction_completion"), junctions.get(rid)):
        if threshold is not None:
            if row["junction_completion"] not in (None, threshold):
                raise ValueError(f"inconsistent junction evidence for route {rid}")
            row["junction_completion"] = threshold
    if metric_dir is not None:
        path = Path(metric_dir) / name / "metric_info.json"
        if path.is_file():
            metrics = v1._read(path)
            if len(metrics) != row["total_steps"]:
                raise ValueError(f"metric and telemetry length mismatch on route {rid}")
            vectors = {"acceleration", "forward_vector", "right_vector", "angular_velocity"}
            if len(metrics) >= 3 and all(vectors <= frame.keys() for frame in metrics.values()):
                row["driving_smoothness"] = v1._smoothness(metrics)


def merge_and_score_b2d_n_arm(result_jsons, official_xml_path, *, telemetry_dir, registration, arm_name,
                              metric_dir=None, public_key_hex=None, junction_completions=None,
                              require_complete=False, attempt_logs=None, raw_telemetry_files=None) -> dict:
    """Join one signed B2D-N arm without writing to any evidence directory.

    Only final completed and driving-failed records enter scores and pooled
    telemetry metrics. Supply earlier {route_id, status} attempts via attempt_logs
    and any additional telemetry paths via raw_telemetry_files. By default
    inspect all *_telemetry.json in the arm's directory. All distinct traces,
    including crash traces, enter the contract audit exactly once.
    """
    routes = v1._official(official_xml_path, require_complete=require_complete)
    xml_sha = v1._sha(official_xml_path)
    reg = v1._bind_registration(registration, public_key_hex, routes, xml_sha)
    if not reg or reg["track"] != "B2D-N" or len(routes) != reg["expected_route_count"]:
        raise ValueError("expected a signed B2D-N registration for this XML")
    entry = reg["comparator_roster"].get(arm_name)
    if arm_name not in _WORKERS or not entry:
        raise ValueError("expected a registered B2D-N arm_name")
    if not v1._text(entry.get("perception_adapter_version")):
        raise ValueError("registration missing perception_adapter_version")
    v1._digest(entry.get("perception_adapter_digest"))
    records, missing, unfinished = _index_results(result_jsons, routes, require_complete)
    junctions = junction_completions or {}
    if junctions.keys() - routes.keys():
        raise ValueError("junction evidence outside official XML")
    rows, names, traces = {}, {}, {}
    attempts = Counter()
    audit, pooled = _ContractAudit(), _StepMetrics()

    def add_trace(path, data, name, rid):
        _verify_telemetry(data, name, arm_name, entry)
        if "route_id" in data and _route_id(data["route_id"], routes) != rid:
            raise ValueError(f"telemetry route ID disagrees with {name}")
        if name in traces:
            if traces[name] != path and v1._sha(traces[name]) != v1._sha(path):
                raise ValueError(f"conflicting telemetry for save_name {name}")
            return
        traces[name] = path
        attempts[rid] += 1
        return audit.add(data)

    for rid in sorted(records):
        record = records[rid]
        name = v1._sidecar_name(record, rid)
        if name in names:
            raise ValueError(f"duplicate save_name {name}")
        names[name] = rid
        path = Path(telemetry_dir) / f"{name}_telemetry.json"
        if record["status"] in _INFRA_FAILURES:
            if path.is_file():
                add_trace(path, v1._read(path), name, rid)
            continue
        if not path.is_file():
            raise ValueError(f"missing telemetry for route {rid}")
        data = v1._read(path)
        counts = add_trace(path, data, name, rid)
        row = v1._route_result(routes[rid], record)
        pooled.add(row, data["steps"], counts)
        _add_route_evidence(row, data, name, metric_dir, junctions)
        rows[rid] = row

    if raw_telemetry_files is None:
        raw_telemetry_files = sorted(Path(telemetry_dir).glob("*_telemetry.json"))
    joined_paths = set(traces.values())
    for raw in _inputs(raw_telemetry_files):
        path = Path(raw)
        if path in joined_paths:
            continue
        data = v1._read(path)
        name = data.get("save_name")
        if not v1._text(name) or path.name != f"{name}_telemetry.json":
            raise ValueError(f"wrong save_name for raw telemetry {path}")
        match = re.fullmatch(r"RouteScenario_(.+)_rep0(?:_.*)?", name)
        rid = _route_id(match[1] if match else names.get(name, data.get("route_id")), routes)
        v1._sidecar_name(dict(route_id=rid, save_name=name), rid)
        add_trace(path, data, name, rid)

    ledger = _attempt_ledger(routes, records, attempts, attempt_logs, arm_name)
    efficiencies = [r["driving_efficiency"] for r in rows.values() if r["driving_efficiency"] is not None]
    smoothness = [r["driving_smoothness"] for r in rows.values() if "driving_smoothness" in r]
    report = dict(
        schema=SCHEMA, track=reg["track"], arm_name=arm_name, official_xml_sha256=xml_sha,
        registration_digest=v1.canonical_digest(reg), route_count=len(rows), missing_route_ids=missing,
        unfinished_shards=unfinished, complete=not unfinished and len(rows) == len(routes),
        per_route=rows, attempt_ledger=ledger, contract_execution_audit=audit.report(),
        driving_efficiency=fmean(efficiencies) if efficiencies else None, efficiency_route_count=len(efficiencies),
        driving_smoothness=fmean(smoothness) if rows and len(smoothness) == len(rows) else None,
        smoothness_route_count=len(smoothness),
        **_driving_metrics(rows), **score_ability_upstream(rows), **pooled.report(),
    )
    report["missing_metrics_ledger"] = _missing_metrics(report, reg["predeclared_metrics"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    reconcile = modes.add_parser("reconcile-v1", help="compare original and corrected ability scores")
    reconcile.add_argument("report", type=Path)
    score = modes.add_parser("score-b2d-n", help="audit and score a registered sensor arm")
    score.add_argument("result_jsons", nargs="+")
    for key in ("official-xml", "telemetry-dir", "registration", "arm-name"):
        score.add_argument("--" + key, required=True)
    score.add_argument("--public-key-hex")
    score.add_argument("--metric-dir")
    score.add_argument("--junction-completions")
    score.add_argument("--attempt-logs", nargs="+")
    score.add_argument("--raw-telemetry-files", nargs="+")
    score.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.mode == "reconcile-v1":
            result = reconcile_v1_report(args.report)
        else:
            result = merge_and_score_b2d_n_arm(
                args.result_jsons, args.official_xml, telemetry_dir=args.telemetry_dir, metric_dir=args.metric_dir,
                registration=args.registration, arm_name=args.arm_name, public_key_hex=args.public_key_hex,
                junction_completions=v1._read(args.junction_completions) if args.junction_completions else None,
                attempt_logs=args.attempt_logs, raw_telemetry_files=args.raw_telemetry_files,
                require_complete=args.require_complete)
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
