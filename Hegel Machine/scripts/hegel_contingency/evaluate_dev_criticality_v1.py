"""Read-only analysis of one paired DEV-Criticality-v1 timing and partition.

Each named arm has its own shard group and policy seal, so different trees
can share the native HEGEL_TREE worker name. No model or server is required.
"""
import argparse
from collections import defaultdict
from collections.abc import Mapping
import json
from pathlib import Path
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_carla_dev12_matrix as matrix
import run_v4_online_hegel_loop as loop
from hegel_contingency import dev_criticality_v1 as criticality, tree_telemetry as telemetry
from hegel_contingency.contact_adjudication import compare_contact_profiles
from hegel_contingency.firewall import assert_no_forbidden_eval_path
from hegel_contingency.ipc_protocol import encode_msg, make_packet_digest


REGIMES = ("E", "E_R", "N", "R")
REFERENCES = ("B0", "B0_emg")
EPS_N = (.01, .025, .05, .075, .10)
EPS_R = .05
DT = matrix.fixtures.DT


def _los_delay(run, profile):
    """A lead already visible at bootstrap is delivered immediately. A late
    reveal can be right-censored by the end of the episode.
    """
    timeline = run["timeline"]
    delay = round(profile["obs_delay_s"] / DT)
    start = timeline["observation_start_frame"]
    end = start + len(run["decisions"])
    raw = timeline["first_los_frame"]
    if delay and not {"obs_delay_ticks", "obs_delay_s", "first_delivered_los_frame"} <= timeline.keys():
        raise ValueError("missing perception delay evidence")
    delivered = timeline.get("first_delivered_los_frame", raw)
    if (timeline.get("obs_delay_ticks", 0) != delay or timeline.get("obs_delay_s", 0.) != profile["obs_delay_s"]
            or any(f is not None and (type(f) is not int or not start <= f < end) for f in (raw, delivered))):
        raise ValueError("invalid perception delay clock")
    expected = raw if raw is None or raw == start else raw + delay
    if delivered != (expected if expected is not None and expected < end else None):
        raise ValueError("delivered LOS disagrees with perception delay")
    return dict(ticks=None if delivered is None else delivered - raw,
                bootstrap=raw == start, censored=raw is not None and delivered is None)


def _selected_roots(manifest, partition, exclude_roots):
    roots = {r["root_id"]: r for r in matrix._partition_roots(manifest, partition)}
    if not roots:
        raise ValueError("empty criticality partition")
    excluded = set()
    if isinstance(exclude_roots, str):
        parts = exclude_roots.split(",") if exclude_roots.strip() else ()
        for part in parts:
            match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part.strip())
            if not match:
                raise ValueError("invalid excluded root range")
            first, last = int(match[1]), int(match[2] or match[1])
            if first > last or last not in roots:
                raise ValueError("invalid range or unknown excluded root")
            excluded.update(range(first, last + 1))
    elif exclude_roots:
        excluded.update(exclude_roots)
    if any(type(i) is not int or i not in roots for i in excluded):
        raise ValueError("unknown excluded root in selected partition")
    if len(excluded) == len(roots):
        raise ValueError("excluding all roots leaves an empty criticality partition")
    fields = ("root_id", "family_uid", "town", "criticality_stratum", "mechanism")
    metadata = [{k: roots[i][k] for k in fields} for i in sorted(excluded)]
    return {str(i): r for i, r in roots.items() if i not in excluded}, metadata


def _check_ego_snapshots(run):
    """Reject free fall before impact, retaining clocked crash dynamics."""
    first_contact = min((event["frame"] for event in run.get("collisions", ())
                         if type(event.get("frame")) is int and event["frame"] >= 0), default=None)
    prev_frame = prev_z = None
    for index, snapshot in enumerate(run.get("snapshots", ())):
        frame = snapshot.get("frame", index)
        if first_contact is not None and "frame" in snapshot and frame >= first_contact:
            continue
        for actor in snapshot["actors"]:
            if actor["actor_id"] != run["actors"]["ego"]:
                continue
            z = actor.get("z")
            if (actor.get("vz", 0.) < -5.
                    or prev_z is not None and z is not None and frame == prev_frame + 1 and prev_z - z > 2.):
                raise ValueError("ego floor-drop free-fall detected")
            prev_frame, prev_z = frame, z


def _load_groups(manifest, partition, groups, allow_sealed_replication, roots):
    panels, policies, stack, drift = defaultdict(dict), {}, None, []

    def verify(row):
        nonlocal stack
        root = roots.get(str(row["root_id"]))
        if (root is None or row["root_id"] != root["root_id"]
                or row["status"] != "PASS" or row["regime"] not in REGIMES
                or row.get("partition", partition) != partition or row["mechanism"] != root["mechanism"]
                or encode_msg(row["root"]) != encode_msg(root)):
            raise ValueError("failed or unexpected criticality episode or root")
        run, seal, metrics = row["run"], row["seal"], row["metrics"]
        _check_ego_snapshots(run)
        speed = root["criticality_profile"]["ego_speed_mps"]
        if (not isinstance(seal["sources"], dict) or not seal["sources"]
                or run["source_manifest_digest"] != manifest["sha256"]
                or run["seed"] != matrix.fixtures.SEED + root["root_id"]
                or run["prehistory_s"] != root["prehistory_s"]
                or run["controller_speed_limit_mps"] != speed):
            raise ValueError("unbound criticality stack or scenario")
        identity = (seal["sources"], seal["code_commit"], run["versions"], run["follower_cohort"], row["timing"])
        if stack is None:
            stack = identity
        elif stack != identity:
            raise ValueError("inconsistent sources, commit, CARLA versions, follower or timing across shards")
        loop._verify_trajectory(root, run, metrics, partition)
        for tick in run["decisions"]:
            step = tick["observation"]
            if (step["ego"]["speed_limit_mps"] != speed or any(
                    p["capture_ns"] != step["decision_ns"] or p["arrival_ns"] != step["decision_ns"]
                    for p in step["packets"] if p["sensor"] == "front")):
                raise ValueError("criticality speed ceiling or front packet clock mismatch")
        if (metrics["script_executed"] is not True or metrics["follower_tracking_ok"] is not True
                or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
                or row["safe"] != matrix._adjudicate(run, metrics, seal["settings"])):
            raise ValueError("unverified criticality outcome")
        key = (str(row["root_id"]), row["regime"], row["timing"])
        sc = run.get("scene_contacts", [])
        evidence[key, row["arm"]] = dict(
            los=_los_delay(run, root["criticality_profile"]), scene_contacts=sc,
            non_ego_scene_contact=any(c.get("actor_role") == "rear" and c.get("other_role") != "ego" for c in sc))

    for label, native, paths in groups:
        evidence = {}
        loaded, seals, _, failed = matrix._load_panels(
            paths, on_row=verify, retain_traces=True, allow_sealed_replication=allow_sealed_replication,
            require_decision_frames=True)
        if label is not None:
            if len(seals) != 1 or set(seals).intersection(("B0", "B5", "B0_emg")):
                raise ValueError("expected a single candidate policy for " + label)
            native = tuple(seals)
        if not loaded:
            raise ValueError("incomplete paired panel")
        expected = {(rid, regime, stack[-1]) for rid in roots for regime in REGIMES}
        if failed or set(loaded) != expected or any(set(p) != set(native) for p in loaded.values()):
            raise ValueError("incomplete or unexpected paired panel for " + (label or ",".join(native)))
        for arm in native:
            name = label or arm
            if name in policies:
                raise ValueError("duplicate arm " + name)
            policies[name] = dict(worker_arm=arm, seal_digest=seals[arm].digest())
            for key, panel in loaded.items():
                trial = panel[arm]
                trial.update(evidence[key, arm])
                if trial["contact_profile"] is None:
                    raise ValueError("missing full-horizon contact evidence")
                panels[key][name] = trial
        # References arrive first. Free each candidate's tick receipts before
        # loading another tree, retaining only outcomes and motion for scoring.
        if "B0_emg" in native:
            drift.extend(_couple_panel(panels, require_clocks=True))
        elif label is not None:
            drift.extend(_couple_panel(panels, names=[label], require_clocks=True))
    for panel in panels.values():
        for ref in REFERENCES:
            del panel[ref]["trace"]
    metadata = dict(sources_sha256=make_packet_digest(stack[0]), code_commit=stack[1],
                    carla_versions=stack[2], follower_cohort=stack[3], timing=stack[4])
    return panels, policies, metadata, drift


def _couple_panel(panels, names=None, *, allow_diagnostic_f10=False, require_clocks=True):
    """Require both direct pairs. Only offline forensic callers can inspect failed F10 pairs."""
    audit = []
    for key, panel in sorted(panels.items()):
        base, emergency = panel["B0"], panel["B0_emg"]
        if require_clocks:
            for arm in panel if names is None else ("B0", "B0_emg", *names):
                row = panel[arm]
                for field, offset in (("decision_rel_frames", 0), ("applied_rel_frames", 1)):
                    frames = row.get(field)
                    if (row.get("reconstructed_frames") or not isinstance(frames, (list, tuple))
                            or len(frames) != len(row["trace"])
                            or any(type(f) is not int or f != i for i, f in enumerate(frames, offset))):
                        raise ValueError(f"missing or invalid measured {field} for {arm} {key}")
        for name in panel if names is None else names:
            if name == "B0":
                continue
            trial = panel[name]
            coupling = matrix._couple(base, trial.copy())
            if not coupling.coupled_through_divergence:
                raise ValueError(f"uncoupled B0 vs {name} {key}: {coupling.reason}")
            trial["diverged_vs_ref"] = {"B0": coupling.diverged}
            trial["coupling_vs_ref"] = {"B0": coupling}
            if name == "B0_emg":
                base["diverged_vs_ref"] = {"B0": False, "B0_emg": coupling.diverged}
                base["coupling_vs_ref"] = {"B0_emg": coupling}
                trial["diverged_vs_ref"]["B0_emg"] = False
                continue
            direct = matrix._couple(emergency, trial.copy())
            drift = None
            if not direct.coupled_through_divergence and key[1] == "E_R":
                direct, drift = loop._reconcile_post_emergency_physx_drift(
                    base, emergency, trial, coupling, direct, regime=key[1])
                if drift:
                    audit.append(dict(episode_id="/".join(key), arm=name, **drift))
            if not direct.coupled_through_divergence:
                trial["diverged_vs_ref"]["B0_emg"] = False
                if drift and allow_diagnostic_f10 is True:
                    continue
                raise ValueError(f"uncoupled B0_emg vs {name} {key}: {direct.reason}")
            trial["diverged_vs_ref"]["B0_emg"] = direct.diverged
            trial["coupling_vs_ref"]["B0_emg"] = direct
            del trial["trace"]
    return audit


def _classify(panel):
    if panel["B0"]["safe"]:
        return "R0"
    return "R1" if panel["B0_emg"]["safe"] else "R2"


def _headroom(panels, regime):
    scenarios, families, delays = {}, {}, []
    for (rid, r, _), panel in panels.items():
        if r == regime:
            family = panel["B0"]["family_uid"]
            delays.extend(t["los"] for t in panel.values())
            scenarios[rid] = _classify(panel)
            families[family] = max(scenarios[rid], families.get(family, "R0"))

    def counts(values):
        return {k: sum(v == k for v in values) for k in ("R0", "R1", "R2")}

    return dict(scenarios=counts(scenarios.values()), families=counts(families.values()),
                by_scenario=scenarios, by_family=families, los_delay=_delay_summary(delays))


def _comparison(panels, arm, reference, *, require_clocks: bool = False):
    from hegel_contingency.receipts import EpisodeCouplingOutcome

    def prior_intervention(trial, first_tick):
        edges = trial.get("diverged_vs_ref")
        if not isinstance(edges, Mapping) or type(first_tick) is not int:
            return False
        evidence = edges.get(reference)
        if evidence is True and require_clocks:
            receipts = trial.get("coupling_vs_ref")
            if not isinstance(receipts, Mapping):
                return False
            evidence = receipts.get(reference)
        if type(evidence) is EpisodeCouplingOutcome:
            receipt = evidence
        else:
            # Boolean-only attestations are for historical direct callers.
            if evidence is True and not require_clocks:
                clocks = {"first_divergence_tick", "first_divergence_applied_frame"}
                source = trial if clocks.isdisjoint(edges) else edges
                if clocks.isdisjoint(source):
                    return True
            elif isinstance(evidence, Mapping) and evidence.get("diverged") is True:
                source = evidence
                if require_clocks and source.get("coupled_through_divergence") is not True:
                    return False
            else:
                return False
            try:
                receipt = EpisodeCouplingOutcome(
                    source.get("coupled_through_divergence", True), True,
                    source.get("first_divergence_tick"), source.get("coupling_failure_tick"),
                    source.get("reason", "applied_divergence"), source.get("first_divergence_applied_frame"))
            except ValueError:
                return False
        return receipt.reason == "applied_divergence" and receipt.precedes_contact(first_tick)

    wins = losses = primary = secondary = 0
    outcome_reversals, outcome_families = [], set()
    contact_rescues, contact_families = [], set()
    for key, panel in panels.items():
        ref, trial = panel[reference], panel[arm]
        change = compare_contact_profiles(ref["contact_profile"], trial["contact_profile"],
                                          ref_safe=ref["safe"], cand_safe=trial["safe"])
        # Assign a mixed regression to primary once, as in tree_promotion.
        primary += change.primary_regression
        secondary += change.secondary_regression and not change.primary_regression
        losses += change.safe_loss
        if ref["safe"] or not trial["safe"]:
            continue
        wins += 1
        if key[1] not in ("E", "E_R") or _classify(panel) != "R2":
            continue
        episode_id = "/".join(key)
        outcome_reversals.append(episode_id)
        outcome_families.add(ref["family_uid"])
        if (ref.get("rescue_eligible") is True and ref["contact_profile"].all_roles
                and not change.full_horizon_regression
                and not (ref.get("reconstructed_frames") or trial.get("reconstructed_frames"))
                and prior_intervention(trial, ref["contact_profile"].first_tick)):
            contact_rescues.append(episode_id)
            contact_families.add(ref["family_uid"])
    return dict(wins=wins, losses=losses, H_full=primary + secondary,
                primary_harms=primary, secondary_harms=secondary,
                r2_rescues=len(contact_rescues), r2_families=len(contact_families),
                r2_episode_ids=sorted(contact_rescues),
                r2_by_regime={r: sum(k.split("/")[1] == r for k in contact_rescues) for r in ("E", "E_R")},
                r2_outcome_reversals=len(outcome_reversals), r2_outcome_reversal_families=len(outcome_families),
                r2_outcome_reversal_ids=sorted(outcome_reversals))


def _burdens(roots, panels, arm, regime):
    legacy, vectors = [], []
    for (rid, r, _), panel in panels.items():
        if r != regime:
            continue
        speed = roots[rid]["criticality_profile"]["ego_speed_mps"]
        base, trial = panel["B0"]["motion"], panel[arm]["motion"]
        legacy.append(telemetry.compute_legacy_profile_burden(base, trial, v_ref=speed))
        vectors.append(telemetry.compute_full_horizon_burden(base, trial, v_ref=speed))
    return mean(legacy), {k: mean(v[k] for v in vectors) for k in vectors[0]}


def _delay_summary(samples):
    measured = [s["ticks"] for s in samples if s["ticks"] is not None]
    revealed = [s["ticks"] for s in samples if s["ticks"] is not None and not s["bootstrap"]]
    return dict(measured=len(measured), bootstrap=sum(s["bootstrap"] for s in samples),
                censored=sum(s["censored"] for s in samples),
                mean_ticks=mean(measured) if measured else None,
                mean_seconds=mean(measured) * DT if measured else None,
                post_bootstrap_mean_ticks=mean(revealed) if revealed else None,
                post_bootstrap_mean_seconds=mean(revealed) * DT if revealed else None)


def _arm_report(roots, panels, name):
    safety = {}
    for regime in REGIMES:
        values = [p[name]["safe"] for k, p in panels.items() if k[1] == regime]
        safety[regime] = dict(safe=sum(values), total=len(values), rate=sum(values) / len(values))
    c_n, n = _burdens(roots, panels, name, "N")
    c_r, r = _burdens(roots, panels, name, "R")
    contacts = {"/".join(k): p[name] for k, p in panels.items() if p[name].get("scene_contacts")}
    scene = dict(episodes=len(contacts), non_ego_episodes=sum(t["non_ego_scene_contact"] for t in contacts.values()),
                 total_events=sum(len(t["scene_contacts"]) for t in contacts.values()), episode_ids=sorted(contacts))
    return dict(safety=safety, c_n=c_n, c_r=c_r, full_horizon_burden=dict(N=n, R=r),
                scene_contacts=scene,
                los_delay=_delay_summary([p[name]["los"] for p in panels.values()]),
                vs_b0=_comparison(panels, name, "B0", require_clocks=True),
                vs_b0_emg=_comparison(panels, name, "B0_emg", require_clocks=True))


def _frontier(arms, comparator):
    rows = []
    for eps in EPS_N:
        entries = {}
        for name, arm in arms.items():
            comparison = arm[comparator]
            admissible = arm["c_n"] <= eps and arm["c_r"] <= EPS_R and comparison["H_full"] == 0
            entries[name] = dict(admissible=admissible, E=arm["safety"]["E"]["rate"],
                                 E_R=arm["safety"]["E_R"]["rate"], r2_rescues=comparison["r2_rescues"],
                                 r2_families=comparison["r2_families"], H_full=comparison["H_full"])

        def rank(name):
            row = entries[name]
            return (-(row["E"] + row["E_R"]), -row["r2_rescues"], arms[name]["c_n"], arms[name]["c_r"], name)

        winner = min((k for k, v in entries.items() if v["admissible"]), key=rank, default=None)
        rows.append(dict(eps_n=eps, eps_r=EPS_R, arms=entries, winner=winner))
    return rows


def _summary(roots, panels, names):
    arms = {name: _arm_report(roots, panels, name) for name in names}
    return dict(scenarios=len({k[0] for k in panels}), families=len({p["B0"]["family_uid"] for p in panels.values()}),
                headroom={r: _headroom(panels, r) for r in ("E", "E_R")}, arms=arms,
                los_delay=_delay_summary([t["los"] for p in panels.values() for t in p.values()]),
                frontier={k: _frontier(arms, k) for k in ("vs_b0_emg", "vs_b0")})


def evaluate(manifest_criticality_v1, *, b0_emg_shards=None, b0_b5_shards=None, b0_shards=None, b5_shards=None,
             b0_b5_emg_shards=None, exclude_roots=None, arms=None, partition="dev_criticality",
             allow_sealed_replication=False, strict_no_f10: bool = False):
    criticality.assert_partition_allowed(partition, allow_sealed_replication=allow_sealed_replication)
    manifest = criticality.load_manifest_criticality_v1(manifest_criticality_v1)
    roots, excluded = _selected_roots(manifest, partition, exclude_roots)
    if b0_b5_emg_shards:
        if b0_b5_shards or b0_shards or b5_shards or b0_emg_shards:
            raise ValueError("combined B0/B5/B0_emg shards must be the only baseline group")
        groups = [(None, ("B0", "B5", "B0_emg"), b0_b5_emg_shards)]
    else:
        if not b0_emg_shards or bool(b0_b5_shards) == bool(b0_shards) or (b0_b5_shards and b5_shards):
            raise ValueError("choose combined or separate B0/B5 shards and provide B0_emg shards")
        groups = [(None, ("B0", "B5"), b0_b5_shards)] if b0_b5_shards else [(None, ("B0",), b0_shards)]
        if b5_shards:
            groups.append((None, ("B5",), b5_shards))
        groups.append((None, ("B0_emg",), b0_emg_shards))
    for label, paths in (arms or {}).items():
        if label in ("B0", "B5", "B0_emg") or not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            raise ValueError("invalid or reserved arm name")
        groups.append((label, None, paths))
    panels, policies, stack, drift = _load_groups(manifest, partition, groups, allow_sealed_replication, roots)
    if strict_no_f10 and drift:
        raise ValueError(f"--strict-no-f10 rejected {len(drift)} post-emergency F10 drift reconciliations")
    strata = {}
    for stratum in criticality.STRATA:
        subset = {k: p for k, p in panels.items() if roots[k[0]]["criticality_stratum"] == stratum}
        if subset:
            strata[stratum] = _summary(roots, subset, policies)
    report = dict(benchmark="DEV-Criticality-v1", partition=partition, manifest_sha256=manifest["sha256"],
                  stack=stack, policies=policies, post_emergency_physx_drift_count=len(drift),
                  post_emergency_physx_drift=drift, overall=_summary(roots, panels, policies), strata=strata,
                  family_rule="Highest reactive class across the four mechanisms, separately per regime",
                  winner_rule="Maximize mean E and E_R safety, then R2 contact rescues, "
                              "then minimize c_n, c_r, and arm name")
    if excluded:
        report["family_rule"] = "Highest reactive class across retained mechanisms, separately per regime"
        report.update(excluded_roots=[r["root_id"] for r in excluded], excluded_metadata=excluded)
    return report


def _markdown(report):
    lines = [f"# DEV-Criticality-v1 · {report['partition']}", "", f"Manifest `{report['manifest_sha256']}`",
             "", f"Post-emergency E_R drift reconciliations against B0_emg: {report['post_emergency_physx_drift_count']}",
             "", report["family_rule"] + ".", "", report["winner_rule"] + "."]

    if report.get("excluded_roots"):
        lines.extend(["", "Roots excluded before rollout: " + ", ".join(map(str, report["excluded_roots"]))])

    def table(headers, rows):
        lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        for row in rows:
            lines.append("| " + " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + " |")

    for title, summary in [("Overall", report["overall"]), *report["strata"].items()]:
        lines.extend(["", f"## {title} · {summary['scenarios']} scenarios in {summary['families']} families"])
        table(["Regime", "Unit", "R0", "R1", "R2"],
              ([r, unit, *h[unit].values()] for r, h in summary["headroom"].items()
               for unit in ("scenarios", "families")))
        arms = summary["arms"]
        table(["Arm", "Measured LOS", "Bootstrap", "Censored", "Mean ticks", "Mean seconds", "Ticks after bootstrap"],
              ([name, d["measured"], d["bootstrap"], d["censored"], d["mean_ticks"], d["mean_seconds"],
                d["post_bootstrap_mean_ticks"]] for name, a in arms.items() for d in [a["los_delay"]]))
        table(["Arm", *REGIMES, "c_n", "c_r"],
              ([name, *[f"{s['safe']}/{s['total']} ({s['rate']:.2%})" for s in a["safety"].values()],
                a["c_n"], a["c_r"]] for name, a in arms.items()))
        table(["Arm", "Scene contacts (episodes)", "Non-ego episodes", "Scene events", "Episode IDs"],
              ([name, sc["episodes"], sc["non_ego_episodes"], sc["total_events"], ", ".join(sc["episode_ids"]) or "—"]
               for name, a in arms.items() for sc in [a["scene_contacts"]]))
        table(["Arm", "Reference", "Wins", "Losses", "R2 outcome reversals", "R2 contact rescues",
               "R2 rescue families", "H_full", "Primary", "Secondary"],
              ([name, ref, c["wins"], c["losses"], c["r2_outcome_reversals"], c["r2_rescues"], c["r2_families"],
                c["H_full"], c["primary_harms"], c["secondary_harms"]] for name, a in arms.items()
               for ref in REFERENCES for c in [a["vs_" + ref.lower()]]))
        fields = ("C_progress", "C_brake", "C_steer", "C_jerk", "C_lateral", "C_completion", "full_horizon_scalar")
        table(["Arm", "Regime", *fields],
              ([name, regime, *(v[k] for k in fields)] for name, a in arms.items()
               for regime, v in a["full_horizon_burden"].items()))
        for ref, frontier in summary["frontier"].items():
            lines.extend(["", f"### Frontier {ref} · H_full = 0 and c_r ≤ {EPS_R}"])
            table(["eps_n", "Arm", "Admissible", "E", "E_R", "R2 rescues", "R2 families", "Winner"],
                  ([row["eps_n"], name, v["admissible"], v["E"], v["E_R"], v["r2_rescues"],
                    v["r2_families"], row["winner"] or "—"] for row in frontier for name, v in row["arms"].items()))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-criticality-v1", type=Path, required=True)
    parser.add_argument("--partition", choices=criticality.PARTITIONS, default="dev_criticality")
    parser.add_argument("--allow-sealed-replication", action="store_true")
    parser.add_argument("--strict-no-f10", action="store_true",
                        help="reject any post-emergency PhysX drift reconciliation")
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--b0-b5-shards", type=Path, nargs="+")
    baseline.add_argument("--b0-shards", type=Path, nargs="+")
    baseline.add_argument("--b0-b5-emg-shards", type=Path, nargs="+")
    parser.add_argument("--b5-shards", type=Path, nargs="+")
    parser.add_argument("--b0-emg-shards", type=Path, nargs="+")
    parser.add_argument("--exclude-roots", metavar="SPEC", help="pre-rollout root IDs, e.g. 16-19,52-55")
    parser.add_argument("--arm", action="append", default=[], metavar="NAME=PATH[,PATH...]")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args(argv)
    criticality.assert_partition_allowed(args.partition, allow_sealed_replication=args.allow_sealed_replication)
    if args.b0_b5_emg_shards:
        if args.b0_emg_shards or args.b5_shards:
            parser.error("--b0-b5-emg-shards cannot be combined with separate baseline shards")
    elif not args.b0_emg_shards:
        parser.error("--b0-emg-shards is required with --b0-b5-shards or --b0-shards")
    arms = {}
    for spec in args.arm:
        label, _, paths = spec.partition("=")
        if not label or label in arms or not all(paths.split(",")):
            parser.error("expected a unique --arm NAME=PATH[,PATH...]")
        arms[label] = [Path(p) for p in paths.split(",")]
    inputs = [args.manifest_criticality_v1, *(args.b0_b5_emg_shards or args.b0_b5_shards or args.b0_shards),
              *(args.b5_shards or ()), *(args.b0_emg_shards or ()), *(p for paths in arms.values() for p in paths)]
    outputs = [p for p in (args.out_json, args.out_md) if p]
    for path in inputs + outputs:
        assert_no_forbidden_eval_path(path)
    if len({p.resolve() for p in inputs + outputs}) != len(inputs + outputs):
        parser.error("manifest, shards and reports must have distinct paths")
    if any(p.exists() and any(p.samefile(src) for src in inputs) for p in outputs):
        parser.error("reports cannot overwrite inputs")
    report = evaluate(args.manifest_criticality_v1, b0_b5_shards=args.b0_b5_shards, b0_shards=args.b0_shards,
                      b0_b5_emg_shards=args.b0_b5_emg_shards, exclude_roots=args.exclude_roots,
                      b5_shards=args.b5_shards, b0_emg_shards=args.b0_emg_shards, arms=arms,
                      partition=args.partition, allow_sealed_replication=args.allow_sealed_replication,
                      strict_no_f10=args.strict_no_f10)
    result = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result + "\n" if path == args.out_json else _markdown(report), encoding="utf-8")
    if not args.out_json and not args.out_md:
        print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
